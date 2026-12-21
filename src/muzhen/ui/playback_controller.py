"""Off-main-thread sequential video frame prefetch controller with A/V clock sync."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterator
from pathlib import Path
import threading
import time
from typing import Any

import numpy as np
from PySide6.QtCore import QObject, QTimer, Signal, Slot

from muzhen.core.audio_player import AudioPreviewPlayer
from muzhen.core.video_reader import VideoReader

_MAX_PREFETCH_FRAMES = 8
_PREBUFFER_WAIT_SEC = 0.15
_TICK_WAIT_SEC = 0.05


def _default_frame_stream(
    video_path: Path, start_raw_ms: int
) -> Iterator[tuple[int, int, np.ndarray]]:
    """Open a dedicated VideoReader and stream full BGR frames from ``start_raw_ms``."""
    reader = VideoReader(video_path)
    try:
        yield from reader.iter_full_frames_from_ms(start_raw_ms)
    finally:
        reader.close()


class PlaybackController(QObject):
    """Prefetches sequential video frames off the GUI thread and presents on A/V clock."""

    frame_ready = Signal(int, int, object)
    playback_state_changed = Signal(bool)
    playback_error = Signal(str)
    eof_reached = Signal()

    def __init__(
        self,
        audio_player: AudioPreviewPlayer,
        parent: QObject | None = None,
        *,
        frame_stream_factory: Callable[
            [Path, int], Iterator[tuple[int, int, np.ndarray]]
        ]
        | None = None,
    ) -> None:
        super().__init__(parent)
        self._audio_player = audio_player
        self._frame_stream_factory = (
            frame_stream_factory
            if frame_stream_factory is not None
            else _default_frame_stream
        )
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._on_timer_tick)

        self._cond = threading.Condition()
        self._generation_id: int = 0
        self._queue: deque[tuple[int, int, int, np.ndarray]] = deque()
        self._pending_frame: tuple[int, int, int, np.ndarray] | None = None
        self._prefetch_eof: bool = False
        self._prefetch_error: Exception | None = None
        self._stop_event = threading.Event()
        self._prefetch_thread: threading.Thread | None = None

        self._is_playing: bool = False
        self._fps: float = 25.0

    @property
    def generation_id(self) -> int:
        """Return the current monotonic playback session generation token."""
        with self._cond:
            return self._generation_id

    @property
    def is_playing(self) -> bool:
        """Return True while preview playback is actively running."""
        return self._is_playing

    def _video_interval_ms(self) -> int:
        return max(16, int(round(1000.0 / max(1.0, self._fps))))

    def bump_generation(self) -> int:
        """Invalidate any queued or in-flight frames by advancing the generation token."""
        if self._is_playing or self._prefetch_thread is not None:
            self.stop()
            return self.generation_id
        with self._cond:
            self._generation_id += 1
            gen = self._generation_id
            self._queue.clear()
            self._pending_frame = None
            self._cond.notify_all()
            return gen

    def reset(self) -> None:
        """Stop playback, bump generation, and release all prefetch state."""
        self.stop()

    def start(self, video_path: Path, start_raw_ms: int, fps: float) -> bool:
        """Start off-main-thread frame prefetching and synchronized audio playback."""
        self.stop()

        safe_fps = max(1.0, float(fps))
        self._fps = safe_fps
        stop_event = threading.Event()
        ready_event = threading.Event()

        with self._cond:
            self._generation_id += 1
            gen = self._generation_id
            self._queue.clear()
            self._pending_frame = None
            self._prefetch_eof = False
            self._prefetch_error = None
            self._stop_event = stop_event
            self._cond.notify_all()

        thread = threading.Thread(
            target=self._prefetch_worker,
            args=(Path(video_path), int(start_raw_ms), gen, stop_event, ready_event),
            name="muzhen-preview-decode",
            daemon=True,
        )
        self._prefetch_thread = thread
        try:
            thread.start()
        except Exception as exc:
            self._prefetch_thread = None
            self.stop()
            self.playback_error.emit(str(exc))
            return False

        ready_event.wait(timeout=_PREBUFFER_WAIT_SEC)

        startup_error: Exception | None = None
        with self._cond:
            if gen == self._generation_id:
                startup_error = self._prefetch_error
        if startup_error is not None:
            self.stop()
            self.playback_error.emit(str(startup_error))
            return False

        audio_started = bool(self._audio_player.start(Path(video_path), int(start_raw_ms)))
        self._is_playing = True
        self.playback_state_changed.emit(True)
        interval_ms = 15 if audio_started else self._video_interval_ms()
        if self._is_playing and self.generation_id == gen:
            self._timer.start(interval_ms)
        return True

    def stop(self) -> None:
        """Stop timer, audio output, and prefetch worker while invalidating stale frames."""
        if self._timer.isActive():
            self._timer.stop()
        self._audio_player.stop()

        was_playing = self._is_playing
        self._is_playing = False
        stop_event = self._stop_event
        stop_event.set()
        with self._cond:
            self._generation_id += 1
            self._queue.clear()
            self._pending_frame = None
            self._prefetch_eof = False
            self._prefetch_error = None
            self._cond.notify_all()

        thread = self._prefetch_thread
        self._prefetch_thread = None
        if thread is not None and thread.is_alive():
            thread.join(timeout=1.0)

        if was_playing:
            self.playback_state_changed.emit(False)

    def _prefetch_worker(
        self,
        video_path: Path,
        start_raw_ms: int,
        gen: int,
        stop_event: threading.Event,
        ready_event: threading.Event,
    ) -> None:
        stream: Iterator[tuple[int, int, np.ndarray]] | None = None
        try:
            stream = self._frame_stream_factory(video_path, start_raw_ms)
            for frame_idx, pts_ms, full_bgr in stream:
                if stop_event.is_set():
                    break
                with self._cond:
                    while (
                        not stop_event.is_set()
                        and gen == self._generation_id
                        and len(self._queue) >= _MAX_PREFETCH_FRAMES
                    ):
                        self._cond.wait(timeout=0.05)
                    if stop_event.is_set() or gen != self._generation_id:
                        break
                    self._queue.append((gen, int(frame_idx), int(pts_ms), full_bgr))
                    ready_event.set()
                    self._cond.notify_all()
        except Exception as exc:
            if not stop_event.is_set():
                with self._cond:
                    if gen == self._generation_id:
                        self._prefetch_error = exc
                        self._prefetch_eof = True
                        self._cond.notify_all()
        finally:
            if stream is not None:
                close_fn = getattr(stream, "close", None)
                if callable(close_fn):
                    try:
                        close_fn()
                    except Exception:
                        pass
            with self._cond:
                if gen == self._generation_id:
                    self._prefetch_eof = True
                    self._cond.notify_all()
            ready_event.set()

    def _pull_prefetched_frame(
        self, gen: int, wait_sec: float = _TICK_WAIT_SEC
    ) -> tuple[str, Any]:
        deadline = time.monotonic() + max(0.0, wait_sec)
        with self._cond:
            while True:
                if gen != self._generation_id:
                    return ("stale", None)
                while self._queue:
                    item_gen, frame_idx, pts_ms, full_bgr = self._queue.popleft()
                    if item_gen == self._generation_id:
                        self._cond.notify_all()
                        return ("frame", (frame_idx, pts_ms, full_bgr))
                if self._prefetch_error is not None:
                    return ("error", self._prefetch_error)
                if self._prefetch_eof:
                    return ("eof", None)
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    return ("pending", None)
                self._cond.wait(timeout=remaining)

    @Slot()
    def _on_timer_tick(self) -> None:
        self.tick()

    def tick(self) -> bool:
        """Advance presentation by one timer tick or catch up to the audio clock."""
        if not self._is_playing:
            return False

        gen = self.generation_id
        audio_pts = self._audio_player.playback_pts_ms()
        if audio_pts is None:
            video_interval = self._video_interval_ms()
            if self._timer.isActive() and self._timer.interval() != video_interval:
                self._timer.setInterval(video_interval)
            if self._pending_frame is not None:
                p_gen, frame_idx, pts_ms, full_bgr = self._pending_frame
                self._pending_frame = None
                if p_gen == gen and self._is_playing and self.generation_id == gen:
                    self.frame_ready.emit(frame_idx, pts_ms, full_bgr)
                    return True

            status, payload = self._pull_prefetched_frame(gen, _TICK_WAIT_SEC)
            if status == "frame":
                if self._is_playing and self.generation_id == gen:
                    self.frame_ready.emit(*payload)
                    return True
                return False
            if status == "error":
                self.stop()
                self.playback_error.emit(str(payload))
                return False
            if status == "eof":
                self.stop()
                self.eof_reached.emit()
                return False
            return False

        if self._timer.isActive() and self._timer.interval() != 15:
            self._timer.setInterval(15)

        frame_ms = max(1, round(1000.0 / max(1.0, self._fps)))
        half_frame_ms = max(1, frame_ms // 2)
        latest_due: tuple[int, int, np.ndarray] | None = None

        for _ in range(6):
            if self._pending_frame is not None and self._pending_frame[0] != self.generation_id:
                self._pending_frame = None
            if self._pending_frame is None:
                status, payload = self._pull_prefetched_frame(gen, _TICK_WAIT_SEC)
                if status == "frame":
                    self._pending_frame = (gen, payload[0], payload[1], payload[2])
                elif status == "error":
                    if latest_due is not None and self._is_playing and self.generation_id == gen:
                        self.frame_ready.emit(*latest_due)
                    if self.generation_id != gen:
                        return False
                    self.stop()
                    self.playback_error.emit(str(payload))
                    return False
                elif status == "eof":
                    if latest_due is not None and self._is_playing and self.generation_id == gen:
                        self.frame_ready.emit(*latest_due)
                    if self.generation_id != gen:
                        return False
                    self.stop()
                    self.eof_reached.emit()
                    return False
                elif status == "pending":
                    break
                else:
                    return False

            _, frame_idx, pts_ms, full_bgr = self._pending_frame
            if pts_ms > audio_pts + half_frame_ms:
                break
            latest_due = (frame_idx, pts_ms, full_bgr)
            self._pending_frame = None
            if pts_ms + frame_ms >= audio_pts:
                break

        if latest_due is not None and self._is_playing and self.generation_id == gen:
            self.frame_ready.emit(*latest_due)
            return True
        return False
