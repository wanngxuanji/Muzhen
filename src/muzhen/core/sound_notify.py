"""Built-in asynchronous marimba completion chime via PySide6 QAudioSink."""

from __future__ import annotations

from functools import lru_cache
import io
import logging
import math
import os
import struct
import wave

from PySide6.QtCore import QBuffer, QCoreApplication, QIODevice, QObject, QTimer
from PySide6.QtMultimedia import (
    QAudio,
    QAudioDevice,
    QAudioFormat,
    QAudioSink,
    QMediaDevices,
)

logger = logging.getLogger(__name__)

_DEFAULT_SAMPLE_RATE = 48000
_DURATION_SEC = 0.52
_MASTER_GAIN = 0.34
_TAIL_FADE_SEC = 0.025
_CLEANUP_MARGIN_MS = 280
_NOTES: tuple[tuple[float, float, float, float, float, float, float, float], ...] = (
    (0.000, 0.220, 523.25, 0.22, 0.04, 0.003, 16.0, 0.85),
    (0.070, 0.240, 659.25, 0.20, 0.04, 0.003, 15.0, 0.90),
    (0.140, 0.340, 783.99, 0.18, 0.03, 0.003, 11.0, 1.00),
)
_FINISHED_STATE_VALUES: frozenset[int] = frozenset(
    {
        int(QAudio.State.IdleState.value),
        int(QAudio.State.StoppedState.value),
    }
)


def _is_finished_audio_state(state: object) -> bool:
    if state in (QAudio.State.IdleState, QAudio.State.StoppedState):
        return True
    state_name = getattr(state, "name", None)
    state_val = getattr(state, "value", None)
    if isinstance(state_name, str) and isinstance(state_val, int):
        return (
            state_name in ("IdleState", "StoppedState")
            and state_val in _FINISHED_STATE_VALUES
        )
    return False


@lru_cache(maxsize=6)
def build_completion_chime_pcm(
    sample_rate: int = _DEFAULT_SAMPLE_RATE,
    channels: int = 2,
    sample_format: str = "s16",
) -> bytes:
    """Synthesize and cache the three-note marimba completion chime as raw PCM."""
    if sample_rate <= 0:
        raise ValueError(f"Invalid sample_rate: {sample_rate}")
    if channels not in (1, 2):
        raise ValueError(f"Unsupported channel count: {channels}")
    if sample_format not in ("s16", "flt"):
        raise ValueError(f"Unsupported sample_format: {sample_format!r}")

    total_frames = int(round(sample_rate * _DURATION_SEC))
    tail_frames = max(1, int(round(sample_rate * _TAIL_FADE_SEC)))
    two_pi = 2.0 * math.pi
    out = bytearray()
    pack_i16 = struct.Struct("<hh" if channels == 2 else "<h").pack
    pack_f32 = struct.Struct("<ff" if channels == 2 else "<f").pack

    for idx in range(total_frames):
        t = idx / float(sample_rate)
        sample = 0.0
        for onset, dur, freq, h2, h3, atk, dec, weight in _NOTES:
            dt = t - onset
            if dt < 0.0 or dt >= dur:
                continue
            if dt < atk:
                attack = 0.5 - 0.5 * math.cos(math.pi * dt / atk)
            else:
                attack = 1.0
            env = attack * math.exp(-dec * dt)
            wave_val = (
                math.sin(two_pi * freq * dt)
                + h2 * math.sin(two_pi * (2.0 * freq) * dt)
                + h3 * math.sin(two_pi * (3.0 * freq) * dt)
            )
            sample += weight * env * wave_val

        frames_left = total_frames - 1 - idx
        if frames_left < tail_frames:
            tail = 0.5 - 0.5 * math.cos(math.pi * frames_left / float(tail_frames))
            sample *= tail

        scaled = max(-1.0, min(1.0, sample * _MASTER_GAIN))
        if sample_format == "s16":
            val_i16 = int(round(scaled * 32767.0))
            out += pack_i16(val_i16, val_i16) if channels == 2 else pack_i16(val_i16)
        else:
            out += pack_f32(scaled, scaled) if channels == 2 else pack_f32(scaled)

    return bytes(out)


@lru_cache(maxsize=1)
def build_completion_chime_wav() -> bytes:
    """Build and cache a standard 48 kHz stereo 16-bit PCM WAV of the chime."""
    pcm = build_completion_chime_pcm(_DEFAULT_SAMPLE_RATE, 2, "s16")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(_DEFAULT_SAMPLE_RATE)
        wf.writeframes(pcm)
    return buf.getvalue()


def _select_chime_format(
    device: QAudioDevice,
) -> tuple[QAudioFormat, int, int, str] | None:
    candidates: tuple[tuple[int, int, QAudioFormat.SampleFormat, str], ...] = (
        (48000, 2, QAudioFormat.SampleFormat.Int16, "s16"),
        (44100, 2, QAudioFormat.SampleFormat.Int16, "s16"),
        (48000, 2, QAudioFormat.SampleFormat.Float, "flt"),
        (44100, 2, QAudioFormat.SampleFormat.Float, "flt"),
        (48000, 1, QAudioFormat.SampleFormat.Int16, "s16"),
        (44100, 1, QAudioFormat.SampleFormat.Int16, "s16"),
    )
    for rate, channels, qt_fmt, fmt_code in candidates:
        fmt = QAudioFormat()
        fmt.setSampleRate(rate)
        fmt.setChannelCount(channels)
        fmt.setSampleFormat(qt_fmt)
        if device.isFormatSupported(fmt):
            return (fmt, rate, channels, fmt_code)

    pref = device.preferredFormat()
    if not pref.isValid():
        return None
    rate = int(pref.sampleRate())
    channels = int(pref.channelCount())
    qt_fmt = pref.sampleFormat()
    if rate <= 0 or channels not in (1, 2):
        return None
    if qt_fmt == QAudioFormat.SampleFormat.Int16:
        return (pref, rate, channels, "s16")
    if qt_fmt == QAudioFormat.SampleFormat.Float:
        return (pref, rate, channels, "flt")
    return None


def _is_headless_or_test_env() -> bool:
    if os.environ.get("PYTEST_CURRENT_TEST"):
        return True
    qpa = os.environ.get("QT_QPA_PLATFORM", "").strip().lower()
    return qpa == "offscreen"


class CompletionSoundPlayer(QObject):
    """Plays the cached marimba completion chime asynchronously on QAudioSink."""

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._sink: QAudioSink | None = None
        self._buffer: QBuffer | None = None
        self._cleanup_timer = QTimer(self)
        self._cleanup_timer.setSingleShot(True)
        self._cleanup_timer.timeout.connect(self.stop)

    def stop(self) -> None:
        """Stop any in-flight completion chime and release Qt audio handles."""
        if self._cleanup_timer.isActive():
            self._cleanup_timer.stop()
        sink = self._sink
        buf = self._buffer
        self._sink = None
        self._buffer = None
        if sink is not None:
            try:
                sink.stateChanged.disconnect(self._on_sink_state_changed)
            except (RuntimeError, TypeError):
                pass
            try:
                sink.stop()
            except RuntimeError:
                pass
            sink.deleteLater()
        if buf is not None:
            try:
                buf.close()
            except RuntimeError:
                pass
            buf.deleteLater()

    def _on_sink_state_changed(self, state: object) -> None:
        if self._sink is not None and _is_finished_audio_state(state):
            QTimer.singleShot(0, self, self.stop)

    def play(self, *, force: bool = False) -> bool:
        """Start asynchronous playback of the completion chime; return False if skipped."""
        if not force and _is_headless_or_test_env():
            return False
        if QCoreApplication.instance() is None:
            return False

        self.stop()
        try:
            device = QMediaDevices.defaultAudioOutput()
            if device.isNull():
                return False
            selected = _select_chime_format(device)
            if selected is None:
                return False
            qt_fmt, rate, channels, fmt_code = selected
            pcm = build_completion_chime_pcm(rate, channels, fmt_code)

            sink = QAudioSink(device, qt_fmt, self)
            buf = QBuffer(self)
            buf.setData(pcm)
            if not buf.open(QIODevice.OpenModeFlag.ReadOnly):
                sink.deleteLater()
                buf.deleteLater()
                return False

            sink.stateChanged.connect(self._on_sink_state_changed)
            self._sink = sink
            self._buffer = buf
            sink.start(buf)
            self._cleanup_timer.start(int(round(_DURATION_SEC * 1000.0)) + _CLEANUP_MARGIN_MS)
            return True
        except Exception as exc:
            logger.debug("Completion sound playback failed: %s", exc)
            self.stop()
            return False
