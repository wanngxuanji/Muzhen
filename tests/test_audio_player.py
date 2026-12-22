from __future__ import annotations

from fractions import Fraction
import logging
import math
from pathlib import Path
import threading
import time

import av
import numpy as np
from PySide6.QtMultimedia import QAudio, QAudioDevice, QAudioFormat

from muzhen.core.audio_player import AudioPreviewPlayer, _select_audio_format


def _make_av_mp4(path: Path, *, with_audio: bool = True, duration_sec: float = 1.2) -> Path:
    fps = 25
    sample_rate = 48000
    container = av.open(str(path), mode="w")
    try:
        vstream = container.add_stream("mpeg4", rate=fps)
        vstream.width = 160
        vstream.height = 90
        vstream.pix_fmt = "yuv420p"

        astream = None
        if with_audio:
            astream = container.add_stream("aac", rate=sample_rate)
            astream.layout = "stereo"

        total_frames = int(round(fps * duration_sec))
        for i in range(total_frames):
            img = np.zeros((90, 160, 3), dtype=np.uint8)
            img[:, :, 1] = (i * 7) % 255
            vf = av.VideoFrame.from_ndarray(img, format="bgr24")
            for pkt in vstream.encode(vf):
                container.mux(pkt)

        if astream is not None:
            chunk = 1024
            total_samples = int(round(sample_rate * duration_sec))
            t_idx = 0
            while t_idx < total_samples:
                n = min(chunk, total_samples - t_idx)
                t = (np.arange(t_idx, t_idx + n, dtype=np.float32)) / float(sample_rate)
                wave = (0.25 * np.sin(2.0 * math.pi * 440.0 * t)).astype(np.float32)
                stereo = np.stack([wave, wave], axis=0)
                af = av.AudioFrame.from_ndarray(stereo, format="fltp", layout="stereo")
                af.sample_rate = sample_rate
                af.pts = t_idx
                for pkt in astream.encode(af):
                    container.mux(pkt)
                t_idx += n

        for pkt in vstream.encode():
            container.mux(pkt)
        if astream is not None:
            for pkt in astream.encode():
                container.mux(pkt)
    finally:
        container.close()
    return path


class _FakeAudioDevice:
    def isNull(self) -> bool:
        return False

    def isFormatSupported(self, fmt: QAudioFormat) -> bool:
        return (
            fmt.sampleRate() == 48000
            and fmt.channelCount() == 2
            and fmt.sampleFormat() == QAudioFormat.SampleFormat.Int16
        )

    def preferredFormat(self) -> QAudioFormat:
        fmt = QAudioFormat()
        fmt.setSampleRate(48000)
        fmt.setChannelCount(2)
        fmt.setSampleFormat(QAudioFormat.SampleFormat.Int16)
        return fmt


class _FakeIODevice:
    def __init__(self, sink: _FakeAudioSink) -> None:
        self._sink = sink

    def write(self, data: bytes) -> int:
        self._sink.written_chunks.append(bytes(data))
        self._sink.total_written += len(data)
        return len(data)


class _FakeAudioSink:
    def __init__(self, device, fmt: QAudioFormat, parent=None) -> None:
        self.device = device
        self.fmt = fmt
        self.parent = parent
        self._buffer_size = 48000
        self.volume = 1.0
        self.stopped = False
        self.deleted = False
        self.processed_us = 0
        self.total_written = 0
        self.written_chunks: list[bytes] = []
        self._io = _FakeIODevice(self)

    def setBufferSize(self, size: int) -> None:
        self._buffer_size = int(size)

    def bufferSize(self) -> int:
        return self._buffer_size

    def bytesFree(self) -> int:
        return self._buffer_size

    def setVolume(self, vol: float) -> None:
        self.volume = float(vol)

    def start(self) -> _FakeIODevice:
        return self._io

    def stop(self) -> None:
        self.stopped = True

    def deleteLater(self) -> None:
        self.deleted = True

    def processedUSecs(self) -> int:
        return self.processed_us


def test_audio_player_handles_missing_device_and_silent_video(qtbot, tmp_path: Path, monkeypatch):
    import muzhen.core.audio_player as ap_mod

    silent_mp4 = _make_av_mp4(tmp_path / "silent.mp4", with_audio=False, duration_sec=0.5)
    sound_mp4 = _make_av_mp4(tmp_path / "sound.mp4", with_audio=True, duration_sec=0.6)

    player = AudioPreviewPlayer()

    monkeypatch.setattr(ap_mod.QMediaDevices, "defaultAudioOutput", lambda: QAudioDevice())
    assert player.start(sound_mp4, 0) is False
    assert player.is_active is False
    assert player.playback_pts_ms() is None

    monkeypatch.setattr(ap_mod.QMediaDevices, "defaultAudioOutput", lambda: _FakeAudioDevice())
    assert player.start(silent_mp4, 0) is False
    assert player.is_active is False
    assert player.playback_pts_ms() is None
    player.stop()


def test_audio_player_streams_pcm_tracks_clock_mute_and_releases_file(
    qtbot, tmp_path: Path, monkeypatch
):
    import muzhen.core.audio_player as ap_mod

    sound_mp4 = _make_av_mp4(tmp_path / "episode_audio.mp4", with_audio=True, duration_sec=1.2)
    created_sinks: list[_FakeAudioSink] = []

    def _make_sink(device, fmt, parent=None):
        sink = _FakeAudioSink(device, fmt, parent)
        created_sinks.append(sink)
        return sink

    monkeypatch.setattr(ap_mod.QMediaDevices, "defaultAudioOutput", lambda: _FakeAudioDevice())
    monkeypatch.setattr(ap_mod, "QAudioSink", _make_sink)

    player = AudioPreviewPlayer()
    assert player.is_muted() is False
    assert player.start(sound_mp4, 400) is True
    assert player.is_active is True
    assert len(created_sinks) == 1
    sink = created_sinks[0]

    qtbot.waitUntil(lambda: sink.total_written > 0, timeout=3000)
    assert sink.volume == 1.0

    sink.processed_us = 250_000
    pts = player.playback_pts_ms()
    assert pts is not None
    assert 600 <= pts <= 700

    player.set_muted(True)
    assert player.is_muted() is True
    assert sink.volume == 0.0

    player.set_muted(False)
    assert player.is_muted() is False
    assert sink.volume == 1.0

    player.stop()
    assert player.is_active is False
    assert player.playback_pts_ms() is None
    assert sink.stopped is True
    assert sink.deleted is True

    sound_mp4.unlink()
    assert not sound_mp4.exists()


class _FakeAudioStream:
    def __init__(self, sample_rate: int = 48000) -> None:
        self.time_base = Fraction(1, sample_rate)


class _FakeStreams:
    def __init__(self, stream: _FakeAudioStream) -> None:
        self.audio = [stream]


class _BlockingAudioContainer:
    def __init__(
        self,
        *,
        sample_rate: int = 48000,
        entered_event: threading.Event,
        release_event: threading.Event,
        first_pts: int = 0,
        second_pts: int = 1024,
        yield_second: bool = True,
    ) -> None:
        self._sample_rate = sample_rate
        self._entered_event = entered_event
        self._release_event = release_event
        self._first_pts = first_pts
        self._second_pts = second_pts
        self._yield_second = yield_second
        self.closed = False
        self.streams = _FakeStreams(_FakeAudioStream(sample_rate))

    def seek(self, *args, **kwargs) -> None:
        return None

    def _make_frame(self, pts: int, value: float) -> av.AudioFrame:
        samples = np.full((2, 1024), value, dtype=np.float32)
        frame = av.AudioFrame.from_ndarray(samples, format="fltp", layout="stereo")
        frame.sample_rate = self._sample_rate
        frame.pts = pts
        return frame

    def decode(self, _stream):
        yield self._make_frame(self._first_pts, 0.25)
        self._entered_event.set()
        self._release_event.wait(timeout=3.0)
        if self._yield_second:
            yield self._make_frame(self._second_pts, 0.5)

    def close(self) -> None:
        self.closed = True


def test_stale_decoder_thread_cannot_poison_new_session_eof(qtbot, monkeypatch):
    import muzhen.core.audio_player as ap_mod

    s1_entered = threading.Event()
    s1_release = threading.Event()
    s2_entered = threading.Event()
    s2_release = threading.Event()

    c1 = _BlockingAudioContainer(
        entered_event=s1_entered,
        release_event=s1_release,
        first_pts=0,
        second_pts=1024,
    )
    c2 = _BlockingAudioContainer(
        entered_event=s2_entered,
        release_event=s2_release,
        first_pts=96000,
        second_pts=97024,
    )
    containers = [c1, c2]

    def _fake_av_open(_path: str):
        return containers.pop(0)

    monkeypatch.setattr(ap_mod.QMediaDevices, "defaultAudioOutput", lambda: _FakeAudioDevice())
    monkeypatch.setattr(ap_mod, "QAudioSink", _FakeAudioSink)
    monkeypatch.setattr(ap_mod.av, "open", _fake_av_open)

    player = AudioPreviewPlayer()
    try:
        assert player.start("session1.mp4", 0) is True
        assert s1_entered.wait(timeout=2.0) is True
        player._feed_timer.stop()

        stale_thread = player._decoder_thread
        assert stale_thread is not None
        stale_thread.join = lambda timeout=None: None

        assert player.start("session2.mp4", 2000) is True
        assert s2_entered.wait(timeout=2.0) is True
        player._feed_timer.stop()

        with player._cond:
            assert player._decoder_eof is False
            assert player._audio_origin_ms == 2000
            session2_queue_before = list(player._queue)

        s1_release.set()
        threading.Thread.join(stale_thread, timeout=2.0)
        assert not stale_thread.is_alive()

        with player._cond:
            assert player._decoder_eof is False
            assert player._audio_origin_ms == 2000
            assert list(player._queue) == session2_queue_before

        stale_direct_entered = threading.Event()
        stale_direct_release = threading.Event()
        stale_direct_release.set()
        c_stale = _BlockingAudioContainer(
            entered_event=stale_direct_entered,
            release_event=stale_direct_release,
            first_pts=0,
            yield_second=False,
        )
        stale_sid = player._session_id - 1
        player._decode_worker(
            c_stale,
            c_stale.streams.audio[0],
            500,
            "s16",
            "stereo",
            48000,
            4,
            threading.Event(),
            threading.Event(),
            stale_sid,
        )

        with player._cond:
            assert player._decoder_eof is False
            assert player._audio_origin_ms == 2000
            assert list(player._queue) == session2_queue_before
    finally:
        s1_release.set()
        s2_release.set()
        player.stop()


class _ControllableIODevice:
    def __init__(self, sink: _ControllableAudioSink) -> None:
        self._sink = sink

    def write(self, data: bytes) -> int:
        payload = bytes(data)
        if self._sink.write_exception is not None:
            raise self._sink.write_exception
        if self._sink.write_return is not None:
            ret = int(self._sink.write_return)
            self._sink.write_log.append((payload, ret))
            return ret
        if self._sink.partial_write_limit is not None:
            ret = min(len(payload), self._sink.partial_write_limit)
        else:
            ret = len(payload)
        self._sink.write_log.append((payload, ret))
        self._sink.written_chunks.append(payload[:ret])
        self._sink.total_written += ret
        return ret


class _ControllableAudioSink(_FakeAudioSink):
    def __init__(self, device, fmt: QAudioFormat, parent=None) -> None:
        super().__init__(device, fmt, parent)
        self.free_bytes = self._buffer_size
        self.write_return: int | None = None
        self.write_exception: Exception | None = None
        self.partial_write_limit: int | None = None
        self.write_log: list[tuple[bytes, int]] = []
        self.error_state: QAudio.Error = QAudio.Error.NoError
        self._io = _ControllableIODevice(self)

    def bytesFree(self) -> int:
        return self.free_bytes

    def error(self) -> QAudio.Error:
        return self.error_state


def test_io_write_error_deactivates_audio_instead_of_stalling_clock(
    qtbot, tmp_path: Path, monkeypatch, caplog
):
    import muzhen.core.audio_player as ap_mod

    sound_mp4 = _make_av_mp4(tmp_path / "err_audio.mp4", with_audio=True, duration_sec=0.8)
    clock = [100.0]
    monkeypatch.setattr(ap_mod.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(ap_mod.QMediaDevices, "defaultAudioOutput", lambda: _FakeAudioDevice())

    created_sinks: list[_ControllableAudioSink] = []

    def _make_sink(device, fmt, parent=None):
        sink = _ControllableAudioSink(device, fmt, parent)
        created_sinks.append(sink)
        return sink

    monkeypatch.setattr(ap_mod, "QAudioSink", _make_sink)

    player = AudioPreviewPlayer()
    try:
        assert player.start(sound_mp4, 0) is True
        player._feed_timer.stop()
        sink1 = created_sinks[-1]
        assert player.is_active is True
        assert player.playback_pts_ms() is not None

        sink1.write_return = -1
        player._pending_chunk = b"\x01\x02\x03\x04"
        with caplog.at_level(logging.WARNING, logger="muzhen.core.audio_player"):
            player._feed_audio()
        assert player.is_active is False
        assert player.playback_pts_ms() is None
        assert sink1.stopped is True
        assert any(record.levelno >= logging.WARNING for record in caplog.records)

        caplog.clear()
        clock[0] = 200.0
        assert player.start(sound_mp4, 0) is True
        player._feed_timer.stop()
        sink2 = created_sinks[-1]
        sink2.free_bytes = 0
        sink2.processed_us = 0

        clock[0] = 200.8
        player._feed_audio()
        assert player.is_active is True

        clock[0] = 202.0
        with caplog.at_level(logging.WARNING, logger="muzhen.core.audio_player"):
            player._feed_audio()
        assert player.is_active is False
        assert player.playback_pts_ms() is None
        assert sink2.stopped is True
        assert any(record.levelno >= logging.WARNING for record in caplog.records)

        caplog.clear()
        clock[0] = 300.0
        assert player.start(sound_mp4, 0) is True
        player._feed_timer.stop()
        sink3 = created_sinks[-1]
        sink3.error_state = QAudio.Error.UnderrunError
        player._feed_audio()
        assert player.is_active is True

        sink3.error_state = QAudio.Error.IOError
        with caplog.at_level(logging.WARNING, logger="muzhen.core.audio_player"):
            player._feed_audio()
        assert player.is_active is False
        assert player.playback_pts_ms() is None
        assert any(record.levelno >= logging.WARNING for record in caplog.records)

        caplog.clear()
        clock[0] = 400.0
        assert player.start(sound_mp4, 0) is True
        player._feed_timer.stop()
        sink4 = created_sinks[-1]
        sink4.write_return = 0
        player._pending_chunk = b"\x01\x02\x03\x04"
        clock[0] = 400.5
        player._feed_audio()
        assert player.is_active is True
        assert player._pending_chunk.startswith(b"\x01\x02\x03\x04")
        clock[0] = 402.0
        with caplog.at_level(logging.WARNING, logger="muzhen.core.audio_player"):
            player._feed_audio()
        assert player.is_active is False
        assert player.playback_pts_ms() is None
        assert any(record.levelno >= logging.WARNING for record in caplog.records)

        caplog.clear()
        clock[0] = 500.0
        assert player.start(sound_mp4, 0) is True
        player._feed_timer.stop()
        sink5 = created_sinks[-1]
        sink5.write_exception = RuntimeError("device removed")
        player._pending_chunk = b"\x01\x02\x03\x04"
        with caplog.at_level(logging.WARNING, logger="muzhen.core.audio_player"):
            player._feed_audio()
        assert player.is_active is False
        assert player.playback_pts_ms() is None
        assert any(record.levelno >= logging.WARNING for record in caplog.records)

        def _failing_initial_sink(device, fmt, parent=None):
            sink = _ControllableAudioSink(device, fmt, parent)
            sink.write_return = -1
            created_sinks.append(sink)
            return sink

        monkeypatch.setattr(ap_mod, "QAudioSink", _failing_initial_sink)
        caplog.clear()
        clock[0] = 600.0
        with caplog.at_level(logging.WARNING, logger="muzhen.core.audio_player"):
            assert player.start(sound_mp4, 0) is False
        assert player.is_active is False
        assert player._feed_timer.isActive() is False
        assert player.playback_pts_ms() is None
    finally:
        player.stop()


def test_feed_audio_aligns_writes_to_frame_size_and_requeues_partial_write(qtbot):
    player = AudioPreviewPlayer()
    device = _FakeAudioDevice()
    sink = _ControllableAudioSink(device, device.preferredFormat(), player)
    sink.free_bytes = 10
    sink.partial_write_limit = 4

    player._sink = sink
    player._io_device = sink._io
    player._active = True
    player._bytes_per_frame = 4
    player._max_queue_bytes = 4096
    player._wall_start = time.monotonic()
    player._last_progress_wall = player._wall_start
    player._last_processed_us = 0

    expected = bytes(range(20))
    with player._cond:
        player._queue.append(expected[:7])
        player._queue.append(expected[7:])
        player._queued_bytes = len(expected)
        player._decoder_eof = False

    for _ in range(10):
        if not player._queue and not player._pending_chunk:
            break
        player._feed_audio()
        if len(sink.write_log) == 1:
            sink.partial_write_limit = None

    assert not player._queue
    assert player._pending_chunk == b""
    assert len(sink.write_log) >= 3
    assert len(sink.write_log[0][0]) == 8
    assert sink.write_log[0][1] == 4
    for payload, _ret in sink.write_log:
        assert len(payload) % 4 == 0
        assert len(payload) <= 8

    delivered = b"".join(payload[:ret] for payload, ret in sink.write_log)
    assert delivered == expected

    sink.write_log.clear()
    sink.free_bytes = 10
    sink.partial_write_limit = 3
    odd_partial_expected = bytes(range(100, 116))
    with player._cond:
        player._queue.append(odd_partial_expected)
        player._queued_bytes = len(odd_partial_expected)
        player._decoder_eof = False

    for _ in range(12):
        if not player._queue and not player._pending_chunk:
            break
        player._feed_audio()
        if len(sink.write_log) == 1:
            sink.partial_write_limit = None

    assert not player._queue
    assert player._pending_chunk == odd_partial_expected[-1:]
    assert sink.write_log[0][1] == 3
    for payload, _ret in sink.write_log:
        assert len(payload) % 4 == 0
        assert len(payload) <= 8
    odd_delivered = b"".join(payload[:ret] for payload, ret in sink.write_log)
    assert odd_delivered + player._pending_chunk == odd_partial_expected

    tail_bytes = bytes(range(116, 119))
    with player._cond:
        player._queue.append(tail_bytes)
        player._queued_bytes = len(tail_bytes)
    player._feed_audio()
    assert not player._queue
    assert player._pending_chunk == b""
    for payload, _ret in sink.write_log:
        assert len(payload) % 4 == 0
        assert len(payload) <= 8
    assert (
        b"".join(payload[:ret] for payload, ret in sink.write_log)
        == odd_partial_expected + tail_bytes
    )

    sink.write_log.clear()
    sink.free_bytes = sink.bufferSize()
    with player._cond:
        player._queue.append(b"ABCDEF")
        player._queued_bytes = 6
        player._decoder_eof = True

    player._feed_audio()
    assert len(sink.write_log) == 1
    assert sink.write_log[0][0] == b"ABCD"
    assert player._pending_chunk == b""

    player._feed_audio()
    assert player._eof_drain_pts_ms is not None
    player.stop()


class _CustomFormatDevice:
    def __init__(
        self,
        *,
        supported_predicate,
        preferred: QAudioFormat,
    ) -> None:
        self._supported_predicate = supported_predicate
        self._preferred = preferred

    def isNull(self) -> bool:
        return False

    def isFormatSupported(self, fmt: QAudioFormat) -> bool:
        return bool(self._supported_predicate(fmt))

    def preferredFormat(self) -> QAudioFormat:
        return self._preferred


def test_select_audio_format_fallback_chain_and_eof_drain_clock(qtbot, monkeypatch):
    import muzhen.core.audio_player as ap_mod

    float_dev = _CustomFormatDevice(
        supported_predicate=lambda fmt: (
            fmt.sampleRate() == 48000
            and fmt.channelCount() == 2
            and fmt.sampleFormat() == QAudioFormat.SampleFormat.Float
        ),
        preferred=QAudioFormat(),
    )
    res = _select_audio_format(float_dev)
    assert res is not None
    assert res[1:] == ("flt", "stereo", 48000, 2, 4)

    pref_mono_int16 = QAudioFormat()
    pref_mono_int16.setSampleRate(32000)
    pref_mono_int16.setChannelCount(1)
    pref_mono_int16.setSampleFormat(QAudioFormat.SampleFormat.Int16)
    fallback_int16_dev = _CustomFormatDevice(
        supported_predicate=lambda _fmt: False,
        preferred=pref_mono_int16,
    )
    res_int16 = _select_audio_format(fallback_int16_dev)
    assert res_int16 is not None
    assert res_int16[1:] == ("s16", "mono", 32000, 1, 2)

    pref_stereo_float = QAudioFormat()
    pref_stereo_float.setSampleRate(96000)
    pref_stereo_float.setChannelCount(2)
    pref_stereo_float.setSampleFormat(QAudioFormat.SampleFormat.Float)
    fallback_float_dev = _CustomFormatDevice(
        supported_predicate=lambda _fmt: False,
        preferred=pref_stereo_float,
    )
    res_flt = _select_audio_format(fallback_float_dev)
    assert res_flt is not None
    assert res_flt[1:] == ("flt", "stereo", 96000, 2, 4)

    invalid_dev = _CustomFormatDevice(
        supported_predicate=lambda _fmt: False,
        preferred=QAudioFormat(),
    )
    assert _select_audio_format(invalid_dev) is None

    pref_uint8 = QAudioFormat()
    pref_uint8.setSampleRate(48000)
    pref_uint8.setChannelCount(2)
    pref_uint8.setSampleFormat(QAudioFormat.SampleFormat.UInt8)
    assert (
        _select_audio_format(
            _CustomFormatDevice(supported_predicate=lambda _fmt: False, preferred=pref_uint8)
        )
        is None
    )

    pref_surround = QAudioFormat()
    pref_surround.setSampleRate(48000)
    pref_surround.setChannelCount(6)
    pref_surround.setSampleFormat(QAudioFormat.SampleFormat.Int16)
    assert (
        _select_audio_format(
            _CustomFormatDevice(supported_predicate=lambda _fmt: False, preferred=pref_surround)
        )
        is None
    )

    clock = [10.0]
    monkeypatch.setattr(ap_mod.time, "monotonic", lambda: clock[0])

    player = AudioPreviewPlayer()
    device = _FakeAudioDevice()
    sink = _ControllableAudioSink(device, device.preferredFormat(), player)
    sink.setBufferSize(48000)
    sink.free_bytes = 24000
    sink.processed_us = 300_000

    player._sink = sink
    player._io_device = sink._io
    player._active = True
    player._bytes_per_frame = 4
    player._wall_start = 10.0
    player._last_progress_wall = 10.0
    player._last_processed_us = 0
    with player._cond:
        player._audio_origin_ms = 1000
        player._decoder_eof = True

    player._feed_audio()
    assert player._eof_drain_pts_ms is None
    assert player.playback_pts_ms() == 1300

    sink.free_bytes = 48000
    sink.processed_us = 500_000
    clock[0] = 10.5
    player._feed_audio()
    assert player._eof_drain_pts_ms == 1500
    assert player.playback_pts_ms() == 1500

    clock[0] = 10.75
    pts_mid = player.playback_pts_ms()
    assert pts_mid == 1750

    clock[0] = 11.0
    pts_later = player.playback_pts_ms()
    assert pts_later == 2000
    assert pts_later > pts_mid
    player.stop()


def test_audio_player_accepts_native_pyside6_qtaudio_error_enum(qtbot, monkeypatch):
    from PySide6.QtMultimedia import QAudioSink, QMediaDevices, QtAudio
    import muzhen.core.audio_player as ap_mod

    class _NativeEnumSink(_FakeAudioSink):
        def __init__(self, device, fmt, parent=None) -> None:
            super().__init__(device, fmt, parent)
            self._err = QtAudio.Error.NoError

        def error(self):
            return self._err

    player = AudioPreviewPlayer()
    device = _FakeAudioDevice()
    sink = _NativeEnumSink(device, device.preferredFormat(), player)
    player._sink = sink
    player._io_device = sink._io
    player._active = True
    player._bytes_per_frame = 4
    player._wall_start = time.monotonic()
    player._last_progress_wall = player._wall_start

    with player._cond:
        player._queue.append(b"\x01\x02\x03\x04" * 16)
        player._queued_bytes = 64

    player._feed_audio()
    assert player.is_active is True
    assert sink.total_written == 64

    sink._err = QtAudio.Error.UnderrunError
    with player._cond:
        player._queue.append(b"\x05\x06\x07\x08" * 8)
        player._queued_bytes = 32
    player._feed_audio()
    assert player.is_active is True
    assert sink.total_written == 96

    sink._err = QtAudio.Error.IOError
    player._feed_audio()
    assert player.is_active is False

    real_dev = QMediaDevices.defaultAudioOutput()
    if not real_dev.isNull():
        selected = _select_audio_format(real_dev)
        if selected is not None:
            real_sink = QAudioSink(real_dev, selected[0])
            try:
                assert ap_mod._is_benign_audio_error(real_sink.error()) is True
            finally:
                real_sink.stop()
    player.stop()
