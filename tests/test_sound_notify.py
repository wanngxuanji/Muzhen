"""Unit tests for built-in marimba completion chime synthesis and QAudioSink playback."""

from __future__ import annotations

import io
import struct
import wave

import pytest
from PySide6.QtCore import QBuffer, QObject, Signal
from PySide6.QtMultimedia import QAudio, QAudioFormat

from muzhen.core import sound_notify


def test_build_completion_chime_pcm_and_wav_are_valid_cached_marimba() -> None:
    pcm_a = sound_notify.build_completion_chime_pcm(48000, 2, "s16")
    pcm_b = sound_notify.build_completion_chime_pcm(48000, 2, "s16")
    assert pcm_a is pcm_b

    wav_a = sound_notify.build_completion_chime_wav()
    wav_b = sound_notify.build_completion_chime_wav()
    assert wav_a is wav_b
    assert wav_a[:4] == b"RIFF"
    assert wav_a[8:12] == b"WAVE"

    with wave.open(io.BytesIO(wav_a), "rb") as wf:
        assert wf.getnchannels() == 2
        assert wf.getsampwidth() == 2
        assert wf.getframerate() == 48000
        n_frames = wf.getnframes()
        duration_sec = n_frames / float(wf.getframerate())
        assert 0.45 <= duration_sec <= 0.60
        raw = wf.readframes(n_frames)

    assert raw == pcm_a
    samples = struct.unpack(f"<{n_frames * 2}h", raw)
    peak = max(abs(s) for s in samples)
    assert 3000 <= peak <= 22000
    assert abs(samples[0]) <= 32
    assert abs(samples[-1]) <= 32

    pcm_flt = sound_notify.build_completion_chime_pcm(48000, 1, "flt")
    n_flt = len(pcm_flt) // 4
    flt_samples = struct.unpack(f"<{n_flt}f", pcm_flt)
    assert 0.10 <= max(abs(s) for s in flt_samples) <= 0.75
    assert abs(flt_samples[0]) <= 0.005
    assert abs(flt_samples[-1]) <= 0.005


def test_completion_sound_player_headless_guard_format_selection_and_cleanup(
    qtbot,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created_sinks: list[_FakeAudioSink] = []

    class _FakeDevice:
        def __init__(self, *, is_null: bool = False) -> None:
            self._is_null = is_null

        def isNull(self) -> bool:
            return self._is_null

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
            fmt.setSampleFormat(QAudioFormat.SampleFormat.Float)
            return fmt

    class _FakeAudioSink(QObject):
        stateChanged = Signal(object)

        def __init__(self, device: object, fmt: QAudioFormat, parent: QObject | None = None) -> None:
            super().__init__(parent)
            self.device = device
            self.fmt = fmt
            self.started_buf: QBuffer | None = None
            self.started_bytes: int = 0
            self.stopped: bool = False
            created_sinks.append(self)

        def start(self, buf: QBuffer) -> None:
            self.started_buf = buf
            self.started_bytes = int(buf.bytesAvailable())

        def stop(self) -> None:
            self.stopped = True

    fake_dev = _FakeDevice()
    monkeypatch.setattr(sound_notify.QMediaDevices, "defaultAudioOutput", staticmethod(lambda: fake_dev))
    monkeypatch.setattr(sound_notify, "QAudioSink", _FakeAudioSink)

    player = sound_notify.CompletionSoundPlayer()

    monkeypatch.setenv("PYTEST_CURRENT_TEST", "test_case")
    monkeypatch.delenv("QT_QPA_PLATFORM", raising=False)
    assert player.play() is False
    assert created_sinks == []

    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    assert player.play() is False
    assert created_sinks == []

    assert player.play(force=True) is True
    assert len(created_sinks) == 1
    first = created_sinks[0]
    assert first.started_buf is not None
    assert first.started_bytes == len(sound_notify.build_completion_chime_pcm(48000, 2, "s16"))
    assert first.stopped is False

    assert player.play(force=True) is True
    assert first.stopped is True
    assert len(created_sinks) == 2
    second = created_sinks[1]
    assert second.stopped is False

    second.stateChanged.emit(QAudio.State.IdleState)
    qtbot.waitUntil(lambda: second.stopped, timeout=1000)

    monkeypatch.setattr(
        sound_notify.QMediaDevices,
        "defaultAudioOutput",
        staticmethod(lambda: _FakeDevice(is_null=True)),
    )
    assert player.play(force=True) is False
    player.stop()
