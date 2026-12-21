"""Unit tests for the off-main-thread preview PlaybackController."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
import threading

import numpy as np


class _StubAudioPlayer:
    """Minimal audio player stub allowing deterministic clock-driven tests."""

    def __init__(self, *, start_result: bool = False) -> None:
        self._start_result = start_result
        self.pts_ms: int | None = None
        self.start_calls: list[tuple[Path, int]] = []
        self.stop_calls: int = 0

    def start(self, video_path: Path | str, start_raw_ms: int) -> bool:
        self.start_calls.append((Path(video_path), int(start_raw_ms)))
        return self._start_result

    def stop(self) -> None:
        self.stop_calls += 1

    def playback_pts_ms(self) -> int | None:
        return self.pts_ms


def test_playback_controller_drops_stale_frames_after_rapid_seek(qtbot) -> None:
    from muzhen.ui.playback_controller import PlaybackController

    audio = _StubAudioPlayer(start_result=False)
    gen1_entered = threading.Event()
    release_gen1 = threading.Event()
    gen1_finished = threading.Event()
    call_count = 0

    def stream_factory(_video_path: Path, start_raw_ms: int) -> Iterator[tuple[int, int, np.ndarray]]:
        nonlocal call_count
        call_count += 1
        session_num = call_count
        if session_num == 1:
            gen1_entered.set()
            try:
                release_gen1.wait(timeout=5.0)
                yield (1, 1001, np.full((16, 16, 3), 11, dtype=np.uint8))
                yield (2, 1002, np.full((16, 16, 3), 22, dtype=np.uint8))
            finally:
                gen1_finished.set()
            return

        for idx, pts in enumerate((start_raw_ms, start_raw_ms + 40, start_raw_ms + 80)):
            yield (idx, pts, np.full((16, 16, 3), 50 + idx, dtype=np.uint8))

    controller = PlaybackController(audio, frame_stream_factory=stream_factory)
    emitted: list[tuple[int, int]] = []
    eof_hits: list[bool] = []
    controller.frame_ready.connect(
        lambda frame_idx, pts_ms, _bgr: emitted.append((frame_idx, pts_ms))
    )
    controller.eof_reached.connect(lambda: eof_hits.append(True))

    try:
        started_1 = controller.start(Path("dummy.mp4"), 1000, 25.0)
        assert started_1 is True
        assert gen1_entered.wait(timeout=2.0)
        gen1_id = controller.generation_id

        bumped_id = controller.bump_generation()
        assert bumped_id > gen1_id

        release_timer = threading.Timer(0.05, release_gen1.set)
        release_timer.start()
        try:
            started_2 = controller.start(Path("dummy.mp4"), 5000, 25.0)
        finally:
            release_timer.cancel()
            release_gen1.set()

        assert started_2 is True
        assert controller.generation_id > bumped_id
        assert gen1_finished.wait(timeout=2.0)

        for _ in range(10):
            if not controller.is_playing:
                break
            controller.tick()

        assert controller.is_playing is False
        assert emitted == [(0, 5000), (1, 5040), (2, 5080)]
        assert all(pts not in (1001, 1002) for _, pts in emitted)
        assert len(eof_hits) == 1
    finally:
        release_gen1.set()
        controller.stop()


def test_playback_controller_decodes_off_main_thread_and_stops_cleanly_at_eof(qtbot) -> None:
    from muzhen.ui.playback_controller import PlaybackController

    audio = _StubAudioPlayer(start_result=False)
    main_tid = threading.get_ident()
    worker_tids: list[int] = []
    stream_closed = threading.Event()

    def stream_factory(_video_path: Path, _start_raw_ms: int) -> Iterator[tuple[int, int, np.ndarray]]:
        worker_tids.append(threading.get_ident())
        try:
            yield (0, 0, np.zeros((16, 16, 3), dtype=np.uint8))
            yield (1, 40, np.ones((16, 16, 3), dtype=np.uint8))
            yield (2, 80, np.full((16, 16, 3), 2, dtype=np.uint8))
        finally:
            stream_closed.set()

    controller = PlaybackController(audio, frame_stream_factory=stream_factory)
    emitted: list[tuple[int, int]] = []
    states: list[bool] = []
    eof_hits: list[bool] = []
    controller.frame_ready.connect(
        lambda frame_idx, pts_ms, _bgr: emitted.append((frame_idx, pts_ms))
    )
    controller.playback_state_changed.connect(states.append)
    controller.eof_reached.connect(lambda: eof_hits.append(True))

    try:
        assert controller.start(Path("dummy.mp4"), 0, 25.0) is True
        assert controller.is_playing is True

        for _ in range(10):
            if not controller.is_playing:
                break
            controller.tick()

        assert worker_tids
        assert all(tid != main_tid for tid in worker_tids)
        assert emitted == [(0, 0), (1, 40), (2, 80)]
        assert eof_hits == [True]
        assert controller.is_playing is False
        assert states == [True, False]
        assert stream_closed.wait(timeout=2.0)
    finally:
        controller.stop()
