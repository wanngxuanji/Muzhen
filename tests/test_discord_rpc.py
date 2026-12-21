from __future__ import annotations

import builtins
import inspect
import json
import os
import struct
import sys
import threading
import time
from types import SimpleNamespace
from typing import Any

import pytest

from muzhen import __version__
from muzhen.core import discord_rpc
from muzhen.core.discord_rpc import (
    DISCORD_CLIENT_ID,
    DISCORD_GITHUB_BUTTON_LABEL,
    DISCORD_GITHUB_BUTTON_URL,
    DISCORD_LARGE_IMAGE_KEY,
    DiscordRpcClient,
    PresenceState,
    _MAX_PAYLOAD_BYTES,
    build_activity_payload,
    encode_ipc_frame,
    read_ipc_frame,
)


class _FakeIpcTransport:
    def __init__(
        self,
        *,
        fail_after_writes: int | None = None,
        queued_replies: list[bytes] | None = None,
        block_after_handshake: bool = False,
    ) -> None:
        self._lock = threading.Lock()
        self.frames: list[tuple[int, dict[str, Any]]] = []
        self.closed = False
        self._fail_after_writes = fail_after_writes
        self._queued_replies = list(queued_replies) if queued_replies is not None else None
        self._block_after_handshake = block_after_handshake
        self._handshake_seen = False
        self.entered_blocking_read = threading.Event()
        self._unblock_event = threading.Event()
        self._pending_reply: bytes = b""
        self._read_pos = 0

    def write(self, data: bytes) -> None:
        with self._lock:
            if self.closed:
                raise OSError("transport closed")
            if self._fail_after_writes is not None and len(self.frames) >= self._fail_after_writes:
                raise OSError("simulated broken pipe")
            opcode, length = struct.unpack("<II", data[:8])
            payload = json.loads(data[8 : 8 + length].decode("utf-8")) if length else {}
            self.frames.append((opcode, payload))
            if opcode == 0:
                self._handshake_seen = True
                reply = encode_ipc_frame(1, {"cmd": "DISPATCH", "evt": "READY", "data": {}})
            elif self._queued_replies is not None and opcode in (1, 4):
                reply = self._queued_replies.pop(0) if self._queued_replies else b""
            elif opcode == 1:
                if self._block_after_handshake and self._handshake_seen:
                    reply = b""
                else:
                    reply = encode_ipc_frame(
                        1,
                        {
                            "cmd": payload.get("cmd", ""),
                            "nonce": payload.get("nonce", ""),
                            "evt": None,
                            "data": {},
                        },
                    )
            else:
                reply = b""
            self._pending_reply = reply
            self._read_pos = 0

    def read_exact(self, count: int) -> bytes:
        with self._lock:
            should_block = self._block_after_handshake and self._handshake_seen and not self._pending_reply
            if self.closed:
                raise OSError("transport closed")
        if should_block:
            self.entered_blocking_read.set()
            self._unblock_event.wait(timeout=5.0)
            raise OSError("pipe closed")
        with self._lock:
            if self.closed:
                raise OSError("transport closed")
            end = self._read_pos + count
            if end > len(self._pending_reply):
                raise OSError("unexpected EOF")
            chunk = self._pending_reply[self._read_pos : end]
            self._read_pos = end
            return chunk

    def close(self) -> None:
        with self._lock:
            self.closed = True
        self._unblock_event.set()


class _RawBufferTransport:
    def __init__(self, data: bytes) -> None:
        self._data = data
        self._pos = 0

    def write(self, data: bytes) -> None:
        raise NotImplementedError

    def read_exact(self, count: int) -> bytes:
        end = self._pos + count
        if end > len(self._data):
            raise OSError("unexpected EOF")
        chunk = self._data[self._pos : end]
        self._pos = end
        return chunk

    def close(self) -> None:
        pass


def _wait_until(predicate, timeout: float = 2.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.01)
    assert predicate()


def test_build_activity_payload_covers_modes_privacy_and_github_button() -> None:
    idle = build_activity_payload(
        PresenceState(mode="idle", started_at=1700000000),
        hide_filename=True,
        show_github_button=True,
        app_version=__version__,
    )
    assert idle["details"] == "Idle"
    assert idle["state"] == "Ready to extract subtitles"
    assert idle["assets"]["large_image"] == DISCORD_LARGE_IMAGE_KEY
    assert idle["assets"]["large_text"] == f"Muzhen v{__version__}"
    assert idle["timestamps"] == {"start": 1700000000}
    assert idle["buttons"] == [
        {"label": DISCORD_GITHUB_BUTTON_LABEL, "url": DISCORD_GITHUB_BUTTON_URL}
    ]

    preview_hidden = build_activity_payload(
        PresenceState(
            mode="preview",
            filename="Secret_EP01.mp4",
            width=1920,
            height=1080,
            fps=25.0,
            started_at=1700000000,
        ),
        hide_filename=True,
        show_github_button=False,
    )
    assert preview_hidden["details"] == "Previewing video"
    assert preview_hidden["state"] == "1920×1080 · 25 fps"
    assert "Secret_EP01" not in json.dumps(preview_hidden)
    assert "buttons" not in preview_hidden

    preview_shown = build_activity_payload(
        PresenceState(
            mode="preview",
            filename="Episode_01.mp4",
            width=1920,
            height=1080,
            fps=23.976,
            started_at=1700000000,
        ),
        hide_filename=False,
        show_github_button=True,
    )
    assert preview_shown["details"] == "Previewing Episode_01.mp4"
    assert preview_shown["state"] == "1920×1080 · 23.98 fps"

    ext_scan = build_activity_payload(
        PresenceState(
            mode="extracting",
            filename="Secret_EP01.mp4",
            provider="directml",
            ocr_model="accurate",
            stage="scan",
            progress_current=42,
            progress_total=100,
            started_at=1700000100,
        ),
        hide_filename=True,
        show_github_button=True,
    )
    assert ext_scan["details"] == "Extracting subtitles (GPU · Precision)"
    assert ext_scan["state"] == "Scanning 42%"
    assert ext_scan["timestamps"] == {"start": 1700000100}

    ext_ocr_named = build_activity_payload(
        PresenceState(
            mode="extracting",
            filename="Episode_01.mp4",
            provider="cpu",
            ocr_model="fast",
            stage="ocr",
            progress_current=18,
            progress_total=64,
            started_at=1700000100,
        ),
        hide_filename=False,
        show_github_button=True,
    )
    assert ext_ocr_named["details"] == "Extracting Episode_01.mp4"
    assert ext_ocr_named["state"] == "CPU · Turbo · OCR 18/64 cues"

    review_flagged = build_activity_payload(
        PresenceState(
            mode="reviewing",
            filename="Episode_01.mp4",
            total_cues=142,
            flagged_cues=3,
            started_at=1700000000,
        ),
        hide_filename=True,
        show_github_button=True,
    )
    assert review_flagged["details"] == "Editing subtitles"
    assert review_flagged["state"] == "142 cues (3 flagged)"

    review_clean_named = build_activity_payload(
        PresenceState(
            mode="reviewing",
            filename="A" * 200 + ".mp4",
            total_cues=22,
            flagged_cues=0,
            started_at=1700000000,
        ),
        hide_filename=False,
        show_github_button=False,
    )
    assert len(review_clean_named["details"]) <= 128
    assert review_clean_named["details"].endswith("…")
    assert review_clean_named["state"] == "22 cues"


def test_discord_rpc_client_handshake_throttling_toggles_and_reconnect() -> None:
    transports: list[_FakeIpcTransport] = []
    allow_connect = {"value": False}
    fake_time = {"now": 100.0}

    def factory() -> _FakeIpcTransport | None:
        if not allow_connect["value"]:
            return None
        tr = _FakeIpcTransport()
        transports.append(tr)
        return tr

    client = DiscordRpcClient(
        app_version=__version__,
        enabled=True,
        hide_filename=True,
        show_github_button=True,
        progress_throttle_sec=15.0,
        reconnect_interval_sec=0.05,
        transport_factory=factory,
        clock_fn=lambda: fake_time["now"],
    )
    client.start()
    time.sleep(0.05)
    assert transports == []

    allow_connect["value"] = True
    fake_time["now"] += 1.0
    _wait_until(lambda: len(transports) == 1 and len(transports[0].frames) >= 2)

    tr0 = transports[0]
    assert tr0.frames[0] == (0, {"v": 1, "client_id": DISCORD_CLIENT_ID})
    assert tr0.frames[1][0] == 1
    assert tr0.frames[1][1]["cmd"] == "SET_ACTIVITY"
    assert tr0.frames[1][1]["args"]["activity"]["details"] == "Idle"

    client.update(
        PresenceState(
            mode="extracting",
            filename="EP01.mp4",
            provider="directml",
            ocr_model="accurate",
            stage="scan",
            progress_current=10,
            progress_total=100,
            started_at=1700000000,
        ),
        urgent=True,
    )
    _wait_until(
        lambda: tr0.frames[-1][1].get("args", {}).get("activity", {}).get("state")
        == "Scanning 10%"
    )
    count_after_10 = len(tr0.frames)

    client.update(
        PresenceState(
            mode="extracting",
            filename="EP01.mp4",
            provider="directml",
            ocr_model="accurate",
            stage="scan",
            progress_current=20,
            progress_total=100,
            started_at=1700000000,
        ),
        urgent=False,
    )
    time.sleep(0.06)
    assert len(tr0.frames) == count_after_10

    fake_time["now"] += 16.0
    _wait_until(
        lambda: tr0.frames[-1][1].get("args", {}).get("activity", {}).get("state")
        == "Scanning 20%"
    )

    client.configure(hide_filename=False, show_github_button=False)
    _wait_until(
        lambda: tr0.frames[-1][1].get("args", {}).get("activity", {}).get("details")
        == "Extracting EP01.mp4"
    )
    assert "buttons" not in tr0.frames[-1][1]["args"]["activity"]

    client.configure(enabled=False)
    _wait_until(lambda: tr0.closed is True)
    clear_frames = [
        payload
        for op, payload in tr0.frames
        if op == 1 and payload.get("cmd") == "SET_ACTIVITY" and payload["args"]["activity"] is None
    ]
    assert len(clear_frames) == 1

    client.configure(enabled=True)
    _wait_until(lambda: len(transports) == 2 and len(transports[1].frames) >= 2)
    tr1 = transports[1]
    assert tr1.frames[1][1]["args"]["activity"]["details"] == "Extracting EP01.mp4"

    client.stop()
    assert client.is_running is False
    assert tr1.closed is True
    stop_clears = [
        payload
        for op, payload in tr1.frames
        if op == 1 and payload.get("cmd") == "SET_ACTIVITY" and payload["args"]["activity"] is None
    ]
    assert len(stop_clears) == 1


def test_worker_does_not_busy_spin_when_urgent_update_arrives_during_reconnect_backoff() -> None:
    clock_calls = {"count": 0}
    connect_attempts = {"count": 0}

    def counting_clock() -> float:
        clock_calls["count"] += 1
        return 1.0

    def factory() -> None:
        connect_attempts["count"] += 1
        return None

    client = DiscordRpcClient(
        enabled=True,
        reconnect_interval_sec=15.0,
        transport_factory=factory,
        clock_fn=counting_clock,
    )
    client.start()
    _wait_until(lambda: connect_attempts["count"] == 1)

    for mode in ("preview", "extracting", "reviewing", "idle", "preview"):
        client.update(PresenceState(mode=mode, started_at=1700000000), urgent=True)
        time.sleep(0.005)

    time.sleep(0.08)
    client.stop()

    assert connect_attempts["count"] == 1
    assert clock_calls["count"] < 50


def test_broken_pipe_triggers_disconnect_and_auto_reconnect() -> None:
    transports: list[_FakeIpcTransport] = []
    fake_time = {"now": 100.0}

    def factory() -> _FakeIpcTransport:
        fail_after = 2 if not transports else None
        tr = _FakeIpcTransport(fail_after_writes=fail_after)
        transports.append(tr)
        return tr

    client = DiscordRpcClient(
        enabled=True,
        hide_filename=True,
        show_github_button=True,
        progress_throttle_sec=0.0,
        reconnect_interval_sec=5.0,
        transport_factory=factory,
        clock_fn=lambda: fake_time["now"],
    )
    client.start()
    _wait_until(lambda: len(transports) == 1 and len(transports[0].frames) >= 2)
    tr0 = transports[0]

    client.update(
        PresenceState(mode="preview", filename="A.mp4", started_at=1700000000),
        urgent=True,
    )
    _wait_until(lambda: tr0.closed is True)
    assert len(transports) == 1

    fake_time["now"] += 5.1
    _wait_until(
        lambda: len(transports) == 2
        and len(transports[1].frames) >= 2
        and transports[1].frames[-1][1].get("args", {}).get("activity", {}).get("details")
        == "Previewing video"
    )
    tr1 = transports[1]
    assert tr1.frames[0] == (0, {"v": 1, "client_id": DISCORD_CLIENT_ID})

    client.stop()
    assert tr1.closed is True


def test_stop_closes_blocking_transport_promptly() -> None:
    tr = _FakeIpcTransport(block_after_handshake=True)
    client = DiscordRpcClient(
        enabled=True,
        reconnect_interval_sec=15.0,
        transport_factory=lambda: tr,
    )
    client.start()
    assert tr.entered_blocking_read.wait(timeout=1.0)
    worker = client._thread
    assert worker is not None

    started = time.monotonic()
    client.stop()
    elapsed = time.monotonic() - started

    assert elapsed < 0.8
    assert not worker.is_alive()
    assert tr.closed is True


def test_set_activity_handles_multiple_pings_and_rejects_error_event() -> None:
    client = DiscordRpcClient(enabled=True)
    tr_ping = _FakeIpcTransport(
        queued_replies=[
            encode_ipc_frame(3, {"nonce": "p1"}),
            encode_ipc_frame(3, {"nonce": "p2"}),
            encode_ipc_frame(1, {"cmd": "SET_ACTIVITY", "evt": None, "data": {}}),
        ]
    )
    client._send_set_activity(tr_ping, {"details": "Idle"})
    assert [op for op, _ in tr_ping.frames] == [1, 4, 4]
    assert tr_ping.frames[1] == (4, {"nonce": "p1"})
    assert tr_ping.frames[2] == (4, {"nonce": "p2"})

    tr_err = _FakeIpcTransport(
        queued_replies=[
            encode_ipc_frame(
                1,
                {"cmd": "SET_ACTIVITY", "evt": "ERROR", "data": {"message": "bad payload"}},
            )
        ]
    )
    with pytest.raises(OSError, match="bad payload"):
        client._send_set_activity(tr_err, {"details": "Idle"})
    assert client._last_sent_payload is None

    tr_worker_err = _FakeIpcTransport(
        queued_replies=[
            encode_ipc_frame(
                1,
                {"cmd": "SET_ACTIVITY", "evt": "ERROR", "data": {"message": "bad payload"}},
            )
        ]
    )
    worker_client = DiscordRpcClient(
        enabled=True,
        reconnect_interval_sec=15.0,
        transport_factory=lambda: tr_worker_err,
    )
    worker_client.start()
    _wait_until(lambda: tr_worker_err.closed is True)
    assert worker_client._last_sent_payload is None
    worker_client.stop()


def test_read_ipc_frame_rejects_oversized_and_non_dict_payloads() -> None:
    oversized = struct.pack("<II", 1, _MAX_PAYLOAD_BYTES + 1)
    with pytest.raises(ValueError, match="too large"):
        read_ipc_frame(_RawBufferTransport(oversized))

    with pytest.raises(OSError, match="EOF"):
        read_ipc_frame(_RawBufferTransport(b"\x01\x00\x00"))

    truncated_payload = struct.pack("<II", 1, 10) + b'{"a":'
    with pytest.raises(OSError, match="EOF"):
        read_ipc_frame(_RawBufferTransport(truncated_payload))

    list_body = b"[1, 2, 3]"
    list_frame = struct.pack("<II", 1, len(list_body)) + list_body
    with pytest.raises(ValueError, match="JSON object"):
        read_ipc_frame(_RawBufferTransport(list_frame))


def test_default_app_version_matches_package_version() -> None:
    payload = build_activity_payload(PresenceState())
    client = DiscordRpcClient()
    assert payload["assets"]["large_text"] == f"Muzhen v{__version__}"
    assert client.current_activity_payload()["assets"]["large_text"] == f"Muzhen v{__version__}"
    assert inspect.signature(build_activity_payload).parameters["app_version"].default == __version__
    assert inspect.signature(DiscordRpcClient.__init__).parameters["app_version"].default == __version__


def test_open_default_transport_unix_skips_foreign_uid_socket(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    base_dir = "/tmp/muzhen-ipc-uid-test"
    foreign_sock = os.path.join(base_dir, "discord-ipc-0")
    owned_sock = os.path.join(base_dir, "discord-ipc-1")
    opened: list[str] = []

    real_exists = os.path.exists
    real_stat = os.stat

    monkeypatch.setattr(discord_rpc.sys, "platform", "linux")
    monkeypatch.setenv("XDG_RUNTIME_DIR", base_dir)
    for key in ("TMPDIR", "TMP", "TEMP"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(os, "getuid", lambda: 1000, raising=False)
    monkeypatch.setattr(
        os.path,
        "exists",
        lambda path: True if path in (foreign_sock, owned_sock) else real_exists(path),
    )

    def fake_stat(path: Any, *args: Any, **kwargs: Any) -> Any:
        if path == foreign_sock:
            return SimpleNamespace(st_uid=999)
        if path == owned_sock:
            return SimpleNamespace(st_uid=1000)
        return real_stat(path, *args, **kwargs)

    monkeypatch.setattr(os, "stat", fake_stat)

    def fake_unix_transport(sock_path: str) -> str:
        opened.append(sock_path)
        return sock_path

    monkeypatch.setattr(discord_rpc, "_UnixSocketTransport", fake_unix_transport)

    result = discord_rpc._open_default_transport()
    assert result == owned_sock
    assert opened == [owned_sock]


def test_windows_pipe_transport_close_cancels_win32_io_before_closing_handle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str, Any]] = []
    pipe_path = r"\\.\pipe\muzhen-test-cancel"
    in_close = {"active": False}

    class _FakeHandle:
        def fileno(self) -> int:
            if in_close["active"]:
                raise AssertionError("fileno() must not be called during close()")
            return 4242

        def close(self) -> None:
            calls.append(("close", None))

    real_open = builtins.open

    def fake_open(path: Any, *args: Any, **kwargs: Any) -> Any:
        if path == pipe_path:
            return _FakeHandle()
        return real_open(path, *args, **kwargs)

    fake_msvcrt = SimpleNamespace(
        get_osfhandle=lambda fd: 98765 if fd == 4242 else -1,
    )

    monkeypatch.setattr(discord_rpc.sys, "platform", "win32")
    monkeypatch.setattr(builtins, "open", fake_open)
    monkeypatch.setitem(sys.modules, "msvcrt", fake_msvcrt)
    monkeypatch.setattr(
        discord_rpc,
        "_cancel_win32_io",
        lambda osfhandle: (calls.append(("cancel", osfhandle)) or True),
    )

    transport = discord_rpc._WindowsPipeTransport(pipe_path)
    in_close["active"] = True
    transport.close()
    transport.close()

    assert calls == [("cancel", 98765), ("close", None)]


def test_cancel_win32_io_ignores_invalid_handles() -> None:
    assert discord_rpc._cancel_win32_io(0) is False
    assert discord_rpc._cancel_win32_io(-1) is False
