"""Tests for Windows 11 native DWM Mica/Acrylic backdrop helpers."""

from __future__ import annotations

import ctypes
import logging
import types
from typing import Any

import pytest

from muzhen.ui import win32_backdrop
from muzhen.ui.win32_backdrop import (
    DWMSBT_MAINWINDOW,
    DWMSBT_NONE,
    DWMSBT_TABBEDWINDOW,
    DWMSBT_TRANSIENTWINDOW,
    DWMWA_SYSTEMBACKDROP_TYPE,
    DWMWA_USE_IMMERSIVE_DARK_MODE,
    DWMWA_WINDOW_CORNER_PREFERENCE,
    DWMWCP_ROUND,
    MARGINS,
    MIN_WIN11_BACKDROP_BUILD,
    SM_REMOTESESSION,
    SPI_GETCLIENTAREAANIMATION,
    VALID_BACKDROP_MODES,
    apply_window_backdrop,
    is_os_animations_enabled,
    is_win11_backdrop_supported,
)


class _FakeDwmapi:
    """In-memory fake dwmapi.dll recording typed ctypes arguments."""

    def __init__(
        self,
        *,
        fail_attr: int | None = None,
        fail_attr_hr: int = -2147024809,
        fail_extend_hr: int = 0,
        raise_error: Exception | None = None,
    ) -> None:
        self.fail_attr = fail_attr
        self.fail_attr_hr = fail_attr_hr
        self.fail_extend_hr = fail_extend_hr
        self.raise_error = raise_error
        self.attr_calls: list[tuple[int, int]] = []
        self.margin_calls: list[tuple[int, int, int, int]] = []
        self.hwnd_args: list[ctypes.c_void_p] = []

    def DwmSetWindowAttribute(
        self,
        hwnd: ctypes.c_void_p,
        attr: ctypes.c_uint,
        pv_attribute: Any,
        cb_attribute: ctypes.c_uint,
    ) -> int:
        assert isinstance(hwnd, ctypes.c_void_p)
        assert isinstance(attr, ctypes.c_uint)
        assert isinstance(cb_attribute, ctypes.c_uint)
        assert cb_attribute.value == ctypes.sizeof(ctypes.c_int)
        self.hwnd_args.append(hwnd)

        attr_id = int(attr.value)
        attr_val = int(pv_attribute._obj.value)
        self.attr_calls.append((attr_id, attr_val))

        if self.raise_error is not None:
            raise self.raise_error
        if (
            self.fail_attr is not None
            and attr_id == self.fail_attr
            and attr_val != DWMSBT_NONE
        ):
            return self.fail_attr_hr
        return 0

    def DwmExtendFrameIntoClientArea(
        self,
        hwnd: ctypes.c_void_p,
        p_mar_inset: Any,
    ) -> int:
        assert isinstance(hwnd, ctypes.c_void_p)
        self.hwnd_args.append(hwnd)

        margins_obj = p_mar_inset._obj
        assert isinstance(margins_obj, MARGINS)
        margins_tuple = (
            int(margins_obj.cxLeftWidth),
            int(margins_obj.cxRightWidth),
            int(margins_obj.cyTopHeight),
            int(margins_obj.cyBottomHeight),
        )
        self.margin_calls.append(margins_tuple)

        if self.raise_error is not None:
            raise self.raise_error
        if self.fail_extend_hr != 0 and margins_tuple == (-1, -1, -1, -1):
            return self.fail_extend_hr
        return 0


class _FakeUser32:
    """In-memory fake user32.dll for SystemParametersInfoW tests."""

    def __init__(
        self,
        *,
        enabled_value: int = 1,
        return_code: int = 1,
        raise_error: Exception | None = None,
    ) -> None:
        self.enabled_value = enabled_value
        self.return_code = return_code
        self.raise_error = raise_error
        self.actions: list[int] = []

    def SystemParametersInfoW(
        self,
        ui_action: ctypes.c_uint,
        ui_param: ctypes.c_uint,
        pv_param: Any,
        f_win_ini: ctypes.c_uint,
    ) -> int:
        assert isinstance(ui_action, ctypes.c_uint)
        assert isinstance(ui_param, ctypes.c_uint)
        assert isinstance(f_win_ini, ctypes.c_uint)
        self.actions.append(int(ui_action.value))
        if self.raise_error is not None:
            raise self.raise_error
        pv_param._obj.value = self.enabled_value
        return self.return_code


def test_public_constants_and_margins_structure() -> None:
    assert VALID_BACKDROP_MODES == ("mica", "mica_alt", "acrylic", "solid")
    assert MIN_WIN11_BACKDROP_BUILD == 22621
    assert DWMWA_USE_IMMERSIVE_DARK_MODE == 20
    assert DWMWA_WINDOW_CORNER_PREFERENCE == 33
    assert DWMWA_SYSTEMBACKDROP_TYPE == 38
    assert DWMWCP_ROUND == 2
    assert DWMSBT_NONE == 1
    assert DWMSBT_MAINWINDOW == 2
    assert DWMSBT_TRANSIENTWINDOW == 3
    assert DWMSBT_TABBEDWINDOW == 4
    assert SPI_GETCLIENTAREAANIMATION == 0x1042
    assert SM_REMOTESESSION == 0x1000

    margins = MARGINS(-1, -1, -1, -1)
    assert ctypes.sizeof(margins) == 4 * ctypes.sizeof(ctypes.c_int)
    assert (
        margins.cxLeftWidth,
        margins.cxRightWidth,
        margins.cyTopHeight,
        margins.cyBottomHeight,
    ) == (-1, -1, -1, -1)


@pytest.mark.parametrize(
    (
        "platform",
        "build_number",
        "qpa_platform",
        "transparency_enabled",
        "remote_session",
        "expected",
    ),
    [
        ("win32", 22621, "windows", True, False, True),
        ("win32", 26100, "windows", True, False, True),
        ("win32", 19045, "windows", True, False, False),
        ("win32", 22000, "windows", True, False, False),
        ("win32", 22620, "windows", True, False, False),
        ("win32", 22621, "offscreen", True, False, False),
        ("win32", 22621, " OFFSCREEN ", True, False, False),
        ("linux", 22621, "windows", True, False, False),
        ("darwin", 22621, "windows", True, False, False),
        ("win32", 22621, "windows", False, False, False),
        ("win32", 22621, "windows", True, True, False),
    ],
)
def test_is_win11_backdrop_supported_matrix(
    platform: str,
    build_number: int,
    qpa_platform: str,
    transparency_enabled: bool,
    remote_session: bool,
    expected: bool,
) -> None:
    assert (
        is_win11_backdrop_supported(
            platform=platform,
            build_number=build_number,
            qpa_platform=qpa_platform,
            transparency_enabled=transparency_enabled,
            remote_session=remote_session,
        )
        is expected
    )


def test_apply_window_backdrop_invokes_expected_dwm_attributes_and_margins() -> None:
    large_hwnd = 0x00000001_23456789

    mica_dwm = _FakeDwmapi()
    assert (
        apply_window_backdrop(large_hwnd, "mica", dwmapi=mica_dwm, supported=True)
        is True
    )
    assert mica_dwm.attr_calls == [
        (DWMWA_USE_IMMERSIVE_DARK_MODE, 1),
        (DWMWA_WINDOW_CORNER_PREFERENCE, DWMWCP_ROUND),
        (DWMWA_SYSTEMBACKDROP_TYPE, DWMSBT_MAINWINDOW),
    ]
    assert mica_dwm.margin_calls == [(-1, -1, -1, -1)]
    assert all(arg.value == large_hwnd for arg in mica_dwm.hwnd_args)

    mica_alt_dwm = _FakeDwmapi()
    assert (
        apply_window_backdrop(
            12345, " Mica_Alt ", dwmapi=mica_alt_dwm, supported=True
        )
        is True
    )
    assert (DWMWA_SYSTEMBACKDROP_TYPE, DWMSBT_TABBEDWINDOW) in mica_alt_dwm.attr_calls
    assert mica_alt_dwm.margin_calls == [(-1, -1, -1, -1)]

    acrylic_dwm = _FakeDwmapi()
    assert (
        apply_window_backdrop(
            12345, "acrylic", dwmapi=acrylic_dwm, supported=True
        )
        is True
    )
    assert (
        DWMWA_SYSTEMBACKDROP_TYPE,
        DWMSBT_TRANSIENTWINDOW,
    ) in acrylic_dwm.attr_calls
    assert acrylic_dwm.margin_calls == [(-1, -1, -1, -1)]

    solid_dwm = _FakeDwmapi()
    assert (
        apply_window_backdrop(12345, "solid", dwmapi=solid_dwm, supported=True)
        is False
    )
    assert solid_dwm.attr_calls == [
        (DWMWA_USE_IMMERSIVE_DARK_MODE, 1),
        (DWMWA_WINDOW_CORNER_PREFERENCE, DWMWCP_ROUND),
        (DWMWA_SYSTEMBACKDROP_TYPE, DWMSBT_NONE),
    ]
    assert solid_dwm.margin_calls == [(0, 0, 0, 0)]

    unknown_dwm = _FakeDwmapi()
    assert (
        apply_window_backdrop(
            12345,
            "unknown_mode",
            dwmapi=unknown_dwm,
            supported=True,
        )
        is False
    )
    assert (DWMWA_SYSTEMBACKDROP_TYPE, DWMSBT_NONE) in unknown_dwm.attr_calls
    assert unknown_dwm.margin_calls == [(0, 0, 0, 0)]

    for bad_hwnd in (0, -1, True, False, "123", None):
        invalid_dwm = _FakeDwmapi()
        assert (
            apply_window_backdrop(
                bad_hwnd,
                "mica",
                dwmapi=invalid_dwm,
                supported=True,
            )
            is False
        )
        assert invalid_dwm.attr_calls == []
        assert invalid_dwm.margin_calls == []

    unsupported_dwm = _FakeDwmapi()
    assert (
        apply_window_backdrop(
            12345, "mica", dwmapi=unsupported_dwm, supported=False
        )
        is False
    )
    assert unsupported_dwm.attr_calls == [(DWMWA_USE_IMMERSIVE_DARK_MODE, 1)]
    assert unsupported_dwm.margin_calls == []

    unsupported_solid_dwm = _FakeDwmapi()
    assert (
        apply_window_backdrop(
            12345, "solid", dwmapi=unsupported_solid_dwm, supported=False
        )
        is False
    )
    assert unsupported_solid_dwm.attr_calls == [
        (DWMWA_USE_IMMERSIVE_DARK_MODE, 1)
    ]
    assert unsupported_solid_dwm.margin_calls == []


def test_apply_window_backdrop_returns_false_gracefully_on_dwm_error(
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    invalid_arg_dwm = _FakeDwmapi(
        fail_attr=DWMWA_SYSTEMBACKDROP_TYPE,
        fail_attr_hr=-2147024809,
    )
    with caplog.at_level(logging.WARNING):
        ok = apply_window_backdrop(
            12345, "mica", dwmapi=invalid_arg_dwm, supported=True
        )
    assert ok is False
    assert any(rec.levelno >= logging.WARNING for rec in caplog.records)
    assert invalid_arg_dwm.margin_calls == [(-1, -1, -1, -1), (0, 0, 0, 0)]
    assert invalid_arg_dwm.attr_calls[-1] == (
        DWMWA_SYSTEMBACKDROP_TYPE,
        DWMSBT_NONE,
    )

    caplog.clear()
    extend_fail_dwm = _FakeDwmapi(fail_extend_hr=-2147467259)
    with caplog.at_level(logging.WARNING):
        ok_extend = apply_window_backdrop(
            12345, "acrylic", dwmapi=extend_fail_dwm, supported=True
        )
    assert ok_extend is False
    assert any(rec.levelno >= logging.WARNING for rec in caplog.records)
    assert extend_fail_dwm.margin_calls == [(-1, -1, -1, -1), (0, 0, 0, 0)]
    assert extend_fail_dwm.attr_calls[-1] == (
        DWMWA_SYSTEMBACKDROP_TYPE,
        DWMSBT_NONE,
    )

    caplog.clear()
    raising_dwm = _FakeDwmapi(raise_error=OSError("dwm unavailable"))
    with caplog.at_level(logging.WARNING):
        ok_err = apply_window_backdrop(
            12345, "mica", dwmapi=raising_dwm, supported=True
        )
    assert ok_err is False
    assert any(rec.levelno >= logging.WARNING for rec in caplog.records)

    monkeypatch.setattr(win32_backdrop.sys, "platform", "linux")
    assert apply_window_backdrop(12345, "mica", dwmapi=None, supported=True) is False


def test_is_os_animations_enabled_returns_false_in_offscreen_tests(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    assert is_os_animations_enabled() is False
    assert is_os_animations_enabled(qpa_platform="offscreen") is False

    enabled_user32 = _FakeUser32(enabled_value=1, return_code=1)
    assert (
        is_os_animations_enabled(
            platform="win32",
            qpa_platform="windows",
            user32=enabled_user32,
        )
        is True
    )
    assert enabled_user32.actions == [SPI_GETCLIENTAREAANIMATION]

    disabled_user32 = _FakeUser32(enabled_value=0, return_code=1)
    assert (
        is_os_animations_enabled(
            platform="win32",
            qpa_platform="windows",
            user32=disabled_user32,
        )
        is False
    )
    assert disabled_user32.actions == [SPI_GETCLIENTAREAANIMATION]

    failed_user32 = _FakeUser32(enabled_value=1, return_code=0)
    assert (
        is_os_animations_enabled(
            platform="win32",
            qpa_platform="windows",
            user32=failed_user32,
        )
        is False
    )

    raising_user32 = _FakeUser32(raise_error=OSError("spi unavailable"))
    assert (
        is_os_animations_enabled(
            platform="win32",
            qpa_platform="windows",
            user32=raising_user32,
        )
        is False
    )

    assert (
        is_os_animations_enabled(
            platform="linux",
            qpa_platform="xcb",
            user32=None,
        )
        is True
    )


def test_os_transparency_registry_probe_handles_values_and_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _DummyKey:
        def __enter__(self) -> _DummyKey:
            return self

        def __exit__(self, *args: object) -> bool:
            return False

    def _make_fake_winreg(
        *,
        value: int | None = None,
        open_exc: Exception | None = None,
        query_exc: Exception | None = None,
    ) -> types.SimpleNamespace:
        def _open_key(*args: object) -> _DummyKey:
            if open_exc is not None:
                raise open_exc
            return _DummyKey()

        def _query_value(*args: object) -> tuple[Any, int]:
            if query_exc is not None:
                raise query_exc
            return (value, 4)

        return types.SimpleNamespace(
            HKEY_CURRENT_USER=0x80000001,
            OpenKey=_open_key,
            QueryValueEx=_query_value,
        )

    monkeypatch.setattr(win32_backdrop.sys, "platform", "win32")

    monkeypatch.setitem(
        win32_backdrop.sys.modules, "winreg", _make_fake_winreg(value=1)
    )
    assert win32_backdrop._is_os_transparency_enabled() is True

    monkeypatch.setitem(
        win32_backdrop.sys.modules, "winreg", _make_fake_winreg(value=0)
    )
    assert win32_backdrop._is_os_transparency_enabled() is False

    monkeypatch.setitem(
        win32_backdrop.sys.modules,
        "winreg",
        _make_fake_winreg(query_exc=FileNotFoundError()),
    )
    assert win32_backdrop._is_os_transparency_enabled() is True

    monkeypatch.setitem(
        win32_backdrop.sys.modules,
        "winreg",
        _make_fake_winreg(open_exc=FileNotFoundError()),
    )
    assert win32_backdrop._is_os_transparency_enabled() is True

    monkeypatch.setitem(
        win32_backdrop.sys.modules,
        "winreg",
        _make_fake_winreg(open_exc=OSError("access denied")),
    )
    assert win32_backdrop._is_os_transparency_enabled() is False


def test_resolve_qpa_platform_and_remote_session_fallbacks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from PySide6 import QtGui

    assert win32_backdrop._resolve_qpa_platform("  Windows ") == "windows"

    monkeypatch.setenv("QT_QPA_PLATFORM", " Offscreen ")

    class _NoApp:
        @staticmethod
        def instance() -> None:
            return None

    class _WindowsApp:
        @staticmethod
        def instance() -> types.SimpleNamespace:
            return types.SimpleNamespace(platformName=lambda: "  Windows ")

    class _EmptyNameApp:
        @staticmethod
        def instance() -> types.SimpleNamespace:
            return types.SimpleNamespace(platformName=lambda: "   ")

    with monkeypatch.context() as mp:
        mp.setattr(QtGui, "QGuiApplication", _NoApp)
        assert win32_backdrop._resolve_qpa_platform() == "offscreen"

        mp.setattr(QtGui, "QGuiApplication", _WindowsApp)
        assert win32_backdrop._resolve_qpa_platform() == "windows"

        mp.setattr(QtGui, "QGuiApplication", _EmptyNameApp)
        assert win32_backdrop._resolve_qpa_platform() == "offscreen"

    monkeypatch.setattr(win32_backdrop.sys, "platform", "linux")
    assert win32_backdrop._is_remote_session() is False
    assert win32_backdrop._is_os_transparency_enabled() is False
