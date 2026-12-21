"""Background Qt workers and lifecycle manager with isolated thread retirement."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
import threading

import numpy as np
from PySide6.QtCore import QObject, Qt, QThread, QTimer, Signal, Slot

from muzhen.core.models import (
    ExtractConfig,
    ExtractionCancelled,
    RoiRect,
)
from muzhen.core.pipeline import ExtractionPipeline
from muzhen.core.updater import UpdateInfo

_CLOSE_RETIRING_WAIT_MS = 1500
_UPDATE_RETIRING_WAIT_MS = 300
_DETACHED_THREADS: set[QThread] = set()
_DETACHED_WORKERS: dict[QThread, QObject | None] = {}


def _finalize_detached_thread(thread: QThread) -> None:
    if thread not in _DETACHED_THREADS:
        return
    try:
        running = thread.isRunning()
    except RuntimeError:
        _DETACHED_THREADS.discard(thread)
        _DETACHED_WORKERS.pop(thread, None)
        return
    if running:
        thread.wait(200)
        if thread.isRunning():
            QTimer.singleShot(50, lambda t=thread: _finalize_detached_thread(t))
            return
    _DETACHED_THREADS.discard(thread)
    worker = _DETACHED_WORKERS.pop(thread, None)
    if worker is not None:
        try:
            worker.deleteLater()
        except RuntimeError:
            pass
    try:
        thread.deleteLater()
    except RuntimeError:
        pass


def _detach_running_thread(thread: QThread, worker: QObject | None) -> None:
    thread.setParent(None)
    _DETACHED_THREADS.add(thread)
    if worker is not None:
        _DETACHED_WORKERS[thread] = worker
    thread.finished.connect(
        lambda t=thread: _finalize_detached_thread(t),
        Qt.ConnectionType.QueuedConnection,
    )
    if not thread.isRunning():
        _finalize_detached_thread(thread)


class _ExtractionWorker(QObject):
    """Runs single-episode ExtractionPipeline inside a dedicated QThread."""

    progress = Signal(str, int, int)
    finished = Signal(object)
    cancelled = Signal()
    failed = Signal(str)

    def __init__(
        self,
        pipeline: ExtractionPipeline,
        video_path: Path,
        roi: RoiRect,
        config: ExtractConfig,
        cancel_event: threading.Event,
    ) -> None:
        super().__init__()
        self._pipeline = pipeline
        self._video_path = video_path
        self._roi = roi
        self._config = config
        self._cancel_event = cancel_event

    @Slot()
    def run(self) -> None:
        try:
            result = self._pipeline.run(
                self._video_path,
                self._roi,
                self._config,
                progress_cb=lambda stage, cur, tot: self.progress.emit(stage, cur, tot),
                cancel_check=self._cancel_event.is_set,
            )
        except ExtractionCancelled:
            self.cancelled.emit()
        except Exception as exc:
            self.failed.emit(str(exc))
        else:
            self.finished.emit(result)


class FrameTestWorker(QObject):
    """Runs single-frame stroke-mask + OCR preview inside a dedicated QThread."""

    finished = Signal(object)
    failed = Signal(str)

    def __init__(
        self,
        pipeline: ExtractionPipeline,
        frame_bgr: np.ndarray,
        frame_index: int,
        pts_ms: int,
        roi: RoiRect,
        config: ExtractConfig,
    ) -> None:
        super().__init__()
        self._pipeline = pipeline
        self._frame_bgr = frame_bgr
        self._frame_index = frame_index
        self._pts_ms = pts_ms
        self._roi = roi
        self._config = config

    @Slot()
    def run(self) -> None:
        try:
            result = self._pipeline.test_frame_bgr(
                self._frame_bgr,
                self._frame_index,
                self._pts_ms,
                self._roi,
                self._config,
            )
        except Exception as exc:
            self.failed.emit(str(exc))
        else:
            self.finished.emit(result)


class _UpdateCheckWorker(QObject):
    """Runs GitHub Releases update lookup off the Qt UI thread."""

    finished = Signal(object, bool)
    failed = Signal(str, bool)

    def __init__(
        self,
        check_fn: Callable[[str], UpdateInfo | None],
        current_version: str,
        manual: bool,
    ) -> None:
        super().__init__()
        self._check_fn = check_fn
        self._current_version = current_version
        self._manual = manual

    @Slot()
    def run(self) -> None:
        try:
            info = self._check_fn(self._current_version)
        except Exception as exc:
            self.failed.emit(str(exc), self._manual)
        else:
            self.finished.emit(info, self._manual)


class WorkerManager(QObject):
    """Encapsulates extraction, frame-test, and update-check worker threads."""

    extraction_progress = Signal(str, int, int)
    extraction_finished = Signal(object)
    extraction_cancelled = Signal()
    extraction_failed = Signal(str)
    frame_test_finished = Signal(object, object)
    frame_test_failed = Signal(str)
    update_check_finished = Signal(object, bool)
    update_check_failed = Signal(str, bool)
    cleaning_started = Signal()
    cleaning_finished = Signal()
    state_changed = Signal()

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.worker_thread: QThread | None = None
        self.worker: _ExtractionWorker | None = None
        self.cancel_event: threading.Event | None = None
        self.frame_test_thread: QThread | None = None
        self.frame_test_worker: FrameTestWorker | None = None
        self.frame_test_bgr: np.ndarray | None = None
        self.update_thread: QThread | None = None
        self.update_worker: _UpdateCheckWorker | None = None
        self.retiring_threads: list[QThread] = []
        self.retiring_workers: dict[QThread, QObject | None] = {}
        self.retiring_update_threads: list[QThread] = []
        self.retiring_update_workers: dict[QThread, QObject | None] = {}

    def is_extracting(self) -> bool:
        """Return True while an extraction worker thread is active."""
        return self.worker_thread is not None

    def is_frame_testing(self) -> bool:
        """Return True while a single-frame OCR test thread is active."""
        return self.frame_test_thread is not None

    def has_retiring_threads(self) -> bool:
        """Return True while extraction or frame-test threads are retiring."""
        return bool(self.retiring_threads)

    def is_running(self) -> bool:
        """Return True while any workbench-locking background task is active."""
        return (
            self.is_extracting()
            or self.is_frame_testing()
            or self.has_retiring_threads()
        )

    def start_extraction(
        self,
        *,
        pipeline: ExtractionPipeline,
        video_path: Path,
        roi: RoiRect,
        config: ExtractConfig,
    ) -> bool:
        """Start an extraction worker in a dedicated QThread."""
        if self.is_running():
            return False
        cancel_event = threading.Event()
        thread = QThread(self)
        worker = _ExtractionWorker(
            pipeline=pipeline,
            video_path=video_path,
            roi=roi,
            config=config,
            cancel_event=cancel_event,
        )
        worker.moveToThread(thread)

        thread.started.connect(worker.run)
        worker.progress.connect(self._on_extraction_progress)
        worker.finished.connect(self._on_extraction_finished)
        worker.finished.connect(thread.quit)
        worker.cancelled.connect(self._on_extraction_cancelled)
        worker.cancelled.connect(thread.quit)
        worker.failed.connect(self._on_extraction_failed)
        worker.failed.connect(thread.quit)

        self.cancel_event = cancel_event
        self.worker_thread = thread
        self.worker = worker
        thread.start()
        self.state_changed.emit()
        return True

    def cancel_extraction(self) -> bool:
        """Signal cooperative cancellation to the active extraction worker."""
        if self.cancel_event is None:
            return False
        self.cancel_event.set()
        return True

    def start_frame_test(
        self,
        *,
        pipeline: ExtractionPipeline,
        frame_bgr: np.ndarray,
        frame_index: int,
        pts_ms: int,
        roi: RoiRect,
        config: ExtractConfig,
    ) -> bool:
        """Start single-frame mask + OCR preview in a dedicated QThread."""
        if self.is_running():
            return False
        thread = QThread(self)
        worker = FrameTestWorker(
            pipeline=pipeline,
            frame_bgr=frame_bgr,
            frame_index=frame_index,
            pts_ms=pts_ms,
            roi=roi,
            config=config,
        )
        worker.moveToThread(thread)

        thread.started.connect(worker.run)
        worker.finished.connect(self._on_frame_test_finished)
        worker.finished.connect(thread.quit)
        worker.failed.connect(self._on_frame_test_failed)
        worker.failed.connect(thread.quit)

        self.frame_test_thread = thread
        self.frame_test_worker = worker
        self.frame_test_bgr = frame_bgr
        thread.start()
        self.state_changed.emit()
        return True

    def start_update_check(
        self,
        *,
        check_fn: Callable[[str], UpdateInfo | None],
        current_version: str,
        manual: bool,
    ) -> bool:
        """Start GitHub release check in a dedicated QThread."""
        if self.update_thread is not None:
            return False
        thread = QThread(self)
        worker = _UpdateCheckWorker(
            check_fn=check_fn,
            current_version=current_version,
            manual=manual,
        )
        worker.moveToThread(thread)

        thread.started.connect(worker.run)
        worker.finished.connect(self._on_update_check_finished)
        worker.finished.connect(thread.quit)
        worker.failed.connect(self._on_update_check_failed)
        worker.failed.connect(thread.quit)

        self.update_thread = thread
        self.update_worker = worker
        thread.start()
        return True

    @Slot(str, int, int)
    def _on_extraction_progress(self, stage: str, current: int, total: int) -> None:
        if self.sender() is not self.worker:
            return
        self.extraction_progress.emit(stage, current, total)

    @Slot(object)
    def _on_extraction_finished(self, result: object) -> None:
        if self.sender() is not self.worker:
            return
        self.cleanup_worker()
        self.extraction_finished.emit(result)

    @Slot()
    def _on_extraction_cancelled(self) -> None:
        if self.sender() is not self.worker:
            return
        self.cleanup_worker()
        self.extraction_cancelled.emit()

    @Slot(str)
    def _on_extraction_failed(self, message: str) -> None:
        if self.sender() is not self.worker:
            return
        self.cleanup_worker()
        self.extraction_failed.emit(message)

    @Slot(object)
    def _on_frame_test_finished(self, result: object) -> None:
        if self.sender() is not self.frame_test_worker:
            return
        frame_bgr = self.frame_test_bgr
        self.cleanup_frame_test_worker()
        self.frame_test_finished.emit(result, frame_bgr)

    @Slot(str)
    def _on_frame_test_failed(self, message: str) -> None:
        if self.sender() is not self.frame_test_worker:
            return
        self.cleanup_frame_test_worker()
        self.frame_test_failed.emit(message)

    @Slot(object, bool)
    def _on_update_check_finished(self, info: object, manual: bool) -> None:
        if self.sender() is not self.update_worker:
            return
        self.cleanup_update_worker()
        self.update_check_finished.emit(info, manual)

    @Slot(str, bool)
    def _on_update_check_failed(self, message: str, manual: bool) -> None:
        if self.sender() is not self.update_worker:
            return
        self.cleanup_update_worker()
        self.update_check_failed.emit(message, manual)

    def _disconnect_worker_slots(self, worker: _ExtractionWorker) -> None:
        for sig, slot in (
            (worker.progress, self._on_extraction_progress),
            (worker.finished, self._on_extraction_finished),
            (worker.cancelled, self._on_extraction_cancelled),
            (worker.failed, self._on_extraction_failed),
        ):
            try:
                sig.disconnect(slot)
            except (RuntimeError, TypeError):
                pass

    def _disconnect_frame_test_slots(self, worker: FrameTestWorker) -> None:
        for sig, slot in (
            (worker.finished, self._on_frame_test_finished),
            (worker.failed, self._on_frame_test_failed),
        ):
            try:
                sig.disconnect(slot)
            except (RuntimeError, TypeError):
                pass

    def _disconnect_update_slots(self, worker: _UpdateCheckWorker) -> None:
        for sig, slot in (
            (worker.finished, self._on_update_check_finished),
            (worker.failed, self._on_update_check_failed),
        ):
            try:
                sig.disconnect(slot)
            except (RuntimeError, TypeError):
                pass

    def retire_thread(self, thread: QThread) -> None:
        """Delete a finished retiring extraction/frame-test thread and notify listeners."""
        if thread not in self.retiring_threads or thread.isRunning():
            return
        self.retiring_threads.remove(thread)
        worker = self.retiring_workers.pop(thread, None)
        if worker is not None:
            worker.deleteLater()
        thread.deleteLater()
        if not self.retiring_threads and not self.is_running():
            self.cleaning_finished.emit()
        self.state_changed.emit()

    def finalize_retiring_thread(self, thread: QThread) -> None:
        """Poll a retiring thread until fully stopped before scheduling deletion."""
        if thread not in self.retiring_threads:
            return
        if thread.isRunning():
            thread.wait(200)
        if thread.isRunning():
            QTimer.singleShot(50, self, lambda t=thread: self.finalize_retiring_thread(t))
            return
        self.retire_thread(thread)

    @Slot()
    def _on_retiring_thread_finished(self) -> None:
        sender = self.sender()
        if isinstance(sender, QThread):
            self.finalize_retiring_thread(sender)

    def _retire_update_thread(self, thread: QThread) -> None:
        if thread not in self.retiring_update_threads or thread.isRunning():
            return
        self.retiring_update_threads.remove(thread)
        worker = self.retiring_update_workers.pop(thread, None)
        if worker is not None:
            worker.deleteLater()
        thread.deleteLater()

    def _finalize_retiring_update_thread(self, thread: QThread) -> None:
        if thread not in self.retiring_update_threads:
            return
        if thread.isRunning():
            thread.wait(200)
        if thread.isRunning():
            QTimer.singleShot(
                50,
                self,
                lambda t=thread: self._finalize_retiring_update_thread(t),
            )
            return
        self._retire_update_thread(thread)

    @Slot()
    def _on_retiring_update_thread_finished(self) -> None:
        sender = self.sender()
        if isinstance(sender, QThread):
            self._finalize_retiring_update_thread(sender)

    def cleanup_frame_test_worker(self) -> None:
        """Stop and clean up the active frame-test worker or move it to retirement."""
        thread = self.frame_test_thread
        worker = self.frame_test_worker
        self.frame_test_thread = None
        self.frame_test_worker = None
        self.frame_test_bgr = None

        if worker is not None:
            self._disconnect_frame_test_slots(worker)

        if thread is not None:
            thread.quit()
            finished = thread.wait(5000)
            if finished and not thread.isRunning():
                if worker is not None:
                    worker.deleteLater()
                thread.deleteLater()
            else:
                self.retiring_threads.append(thread)
                self.retiring_workers[thread] = worker
                thread.finished.connect(self._on_retiring_thread_finished)
                if thread.isFinished() and not thread.isRunning():
                    self.retire_thread(thread)
                else:
                    self.cleaning_started.emit()
                    self.state_changed.emit()
        elif worker is not None:
            worker.deleteLater()

    def cleanup_worker(self) -> None:
        """Stop and clean up the active extraction worker or move it to retirement."""
        thread = self.worker_thread
        worker = self.worker
        self.worker_thread = None
        self.worker = None
        self.cancel_event = None

        if worker is not None:
            self._disconnect_worker_slots(worker)

        if thread is not None:
            thread.quit()
            finished = thread.wait(5000)
            if finished and not thread.isRunning():
                if worker is not None:
                    worker.deleteLater()
                thread.deleteLater()
            else:
                self.retiring_threads.append(thread)
                self.retiring_workers[thread] = worker
                thread.finished.connect(self._on_retiring_thread_finished)
                if thread.isFinished() and not thread.isRunning():
                    self.retire_thread(thread)
                else:
                    self.cleaning_started.emit()
                    self.state_changed.emit()
        elif worker is not None:
            worker.deleteLater()

    def cleanup_update_worker(self, *, wait_ms: int = _UPDATE_RETIRING_WAIT_MS) -> None:
        """Stop and clean up the update-check worker without locking workbench controls."""
        thread = self.update_thread
        worker = self.update_worker
        self.update_thread = None
        self.update_worker = None

        if worker is not None:
            self._disconnect_update_slots(worker)

        if thread is not None:
            thread.quit()
            finished = thread.wait(wait_ms)
            if finished and not thread.isRunning():
                if worker is not None:
                    worker.deleteLater()
                thread.deleteLater()
            else:
                self.retiring_update_threads.append(thread)
                self.retiring_update_workers[thread] = worker
                thread.finished.connect(self._on_retiring_update_thread_finished)
                if thread.isFinished() and not thread.isRunning():
                    self._retire_update_thread(thread)
        elif worker is not None:
            worker.deleteLater()

    def stop_and_wait_workers(self) -> None:
        """Cancel and wait for active extraction and frame-test workers."""
        if self.cancel_event is not None:
            self.cancel_event.set()
        self.cleanup_worker()
        self.cleanup_frame_test_worker()

    def shutdown_all(self) -> None:
        """Perform bounded shutdown of all active and retiring threads before window close."""
        self.cleanup_update_worker(wait_ms=0)
        for retiring in list(self.retiring_update_threads):
            retiring.quit()
            retiring.wait(_UPDATE_RETIRING_WAIT_MS)
            if not retiring.isRunning():
                self._retire_update_thread(retiring)
            else:
                try:
                    retiring.finished.disconnect(self._on_retiring_update_thread_finished)
                except (RuntimeError, TypeError):
                    pass
                if retiring in self.retiring_update_threads:
                    self.retiring_update_threads.remove(retiring)
                worker = self.retiring_update_workers.pop(retiring, None)
                _detach_running_thread(retiring, worker)

        self.stop_and_wait_workers()
        for retiring in list(self.retiring_threads):
            retiring.quit()
            retiring.wait(_CLOSE_RETIRING_WAIT_MS)
            if not retiring.isRunning():
                self.retire_thread(retiring)
            else:
                try:
                    retiring.finished.disconnect(self._on_retiring_thread_finished)
                except (RuntimeError, TypeError):
                    pass
                if retiring in self.retiring_threads:
                    self.retiring_threads.remove(retiring)
                worker = self.retiring_workers.pop(retiring, None)
                _detach_running_thread(retiring, worker)
