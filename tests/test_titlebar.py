"""Tests for the custom frameless Fluent titlebar and Win32 Snap Layout helpers."""

from __future__ import annotations

import ctypes
from ctypes import wintypes
from pathlib import Path
from typing import Any

import pytest
from PySide6.QtCore import QByteArray, QPoint, Qt
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import QMainWindow, QPushButton

from muzhen import __version__
from muzhen.core.presets import PresetStore
from muzhen.core.settings import AppSettingsStore
from muzhen.ui.icons import ICON_NAMES, make_icon
from muzhen.ui.titlebar import (
    HTBOTTOM,
    HTBOTTOMLEFT,
    HTBOTTOMRIGHT,
    HTCAPTION,
    HTCLIENT,
    HTLEFT,
    HTMAXBUTTON,
    HTRIGHT,
    HTTOP,
    HTTOPLEFT,
    HTTOPRIGHT,
    MONITORINFO,
    NCCALCSIZE_PARAMS,
    RECT,
    RESIZE_BORDER_PX,
    SM_CXFRAME,
    SM_CXPADDEDBORDER,
    SM_CYFRAME,
    SWP_FRAMECHANGED,
    SWP_NOACTIVATE,
    SWP_NOMOVE,
    SWP_NOSIZE,
    SWP_NOZORDER,
    TITLEBAR_HEIGHT,
    WM_NCCALCSIZE,
    WM_NCHITTEST,
    WM_NCLBUTTONDOWN,
    WM_NCLBUTTONUP,
    WM_NCMOUSELEAVE,
    FluentTitleBar,
    apply_maximized_nc_rect,
    compute_edge_hit_test,
    compute_maximized_frame_insets,
    handle_win32_frameless_native_event,
    sync_win32_frameless_frame,
)


def _pack_lparam(x: int, y: int) -> int:
    return ((y & 0xFFFF) << 16) | (x & 0xFFFF)


def _icon_bytes(icon: QIcon) -> bytes:
    image = icon.pixmap(14, 14).toImage()
    return bytes(image.constBits())


class _FakeUser32:
    """In-memory fake user32.dll for Win32 frameless message and frame tests."""

    def __init__(
        self,
        *,
        window_rect: tuple[int, int, int, int] = (100, 50, 1000, 650),
        work_rect: tuple[int, int, int, int] = (0, 0, 1920, 1032),
        monitor_rect: tuple[int, int, int, int] = (0, 0, 1920, 1080),
        zoomed: bool = False,
        dpi: int = 96,
        frame_x: int = 4,
        frame_y: int = 4,
        padded_border: int = 4,
        client_origin: tuple[int, int] | None = None,
    ) -> None:
        self.window_rect = window_rect
        self.work_rect = work_rect
        self.monitor_rect = monitor_rect
        self.zoomed = zoomed
        self.dpi = dpi
        self.frame_x = frame_x
        self.frame_y = frame_y
        self.padded_border = padded_border
        self.client_origin = client_origin
        self.set_window_pos_calls: list[tuple[int, int]] = []
        self.dpi_metric_queries: list[tuple[int, int]] = []

    def IsZoomed(self, hwnd: ctypes.c_void_p) -> int:
        assert isinstance(hwnd, ctypes.c_void_p)
        return 1 if self.zoomed else 0

    def MonitorFromWindow(
        self, hwnd: ctypes.c_void_p, flags: ctypes.c_uint
    ) -> int:
        assert isinstance(hwnd, ctypes.c_void_p)
        assert isinstance(flags, ctypes.c_uint)
        return 0x10001

    def GetMonitorInfoW(self, hmonitor: ctypes.c_void_p, lp_mi: Any) -> int:
        assert isinstance(hmonitor, ctypes.c_void_p)
        mi = lp_mi._obj
        assert isinstance(mi, MONITORINFO)
        assert mi.cbSize == ctypes.sizeof(MONITORINFO)
        mi.rcMonitor = RECT(*self.monitor_rect)
        mi.rcWork = RECT(*self.work_rect)
        mi.dwFlags = 1
        return 1

    def GetDpiForWindow(self, hwnd: ctypes.c_void_p) -> int:
        assert isinstance(hwnd, ctypes.c_void_p)
        return self.dpi

    def GetSystemMetricsForDpi(
        self, index: ctypes.c_int, dpi: ctypes.c_uint
    ) -> int:
        idx = int(index.value)
        self.dpi_metric_queries.append((idx, int(dpi.value)))
        return self._metric_value(idx)

    def GetSystemMetrics(self, index: ctypes.c_int) -> int:
        return self._metric_value(int(index.value))

    def _metric_value(self, idx: int) -> int:
        if idx == SM_CXFRAME:
            return self.frame_x
        if idx == SM_CYFRAME:
            return self.frame_y
        if idx == SM_CXPADDEDBORDER:
            return self.padded_border
        return 0

    def GetWindowRect(self, hwnd: ctypes.c_void_p, lp_rect: Any) -> int:
        assert isinstance(hwnd, ctypes.c_void_p)
        rect = lp_rect._obj
        assert isinstance(rect, RECT)
        rect.left, rect.top, rect.right, rect.bottom = self.window_rect
        return 1

    def ClientToScreen(self, hwnd: ctypes.c_void_p, lp_pt: Any) -> int:
        assert isinstance(hwnd, ctypes.c_void_p)
        if self.client_origin is None:
            return 0
        pt = lp_pt._obj
        pt.x, pt.y = self.client_origin
        return 1

    def SetWindowPos(
        self,
        hwnd: ctypes.c_void_p,
        hwnd_after: Any,
        x: ctypes.c_int,
        y: ctypes.c_int,
        cx: ctypes.c_int,
        cy: ctypes.c_int,
        flags: ctypes.c_uint,
    ) -> int:
        assert isinstance(hwnd, ctypes.c_void_p)
        self.set_window_pos_calls.append((int(hwnd.value or 0), int(flags.value)))
        return 1


def test_titlebar_hit_test_identifies_caption_max_button_and_interactive_controls(
    qtbot,
) -> None:
    for icon_name in ("win_minimize", "win_maximize", "win_restore", "win_close"):
        assert icon_name in ICON_NAMES
        icon = make_icon(icon_name, size=14)
        assert not icon.isNull()
        assert not icon.pixmap(14, 14).isNull()

    titlebar = FluentTitleBar(version=__version__)
    qtbot.addWidget(titlebar)
    titlebar.resize(900, TITLEBAR_HEIGHT)
    titlebar.show()

    assert TITLEBAR_HEIGHT == 32
    assert titlebar.height() == 32
    assert titlebar.objectName() == "fluentTitleBar"
    assert titlebar.title_label.objectName() == "titleBarName"
    assert titlebar.title_label.text() == "Muzhen"
    assert titlebar.version_badge.objectName() == "titleBarVersionBadge"
    assert titlebar.version_badge.text() == f"V{__version__}"

    for btn, obj_name in (
        (titlebar.btn_minimize, "titleBarMinBtn"),
        (titlebar.btn_maximize, "titleBarMaxBtn"),
        (titlebar.btn_close, "titleBarCloseBtn"),
    ):
        assert btn.objectName() == obj_name
        assert btn.size().width() == 46
        assert btn.size().height() == 32
        assert btn.focusPolicy() == Qt.FocusPolicy.NoFocus
        assert btn.isFlat() is True

    assert titlebar.hit_test_region(QPoint(450, 16)) == "caption"
    assert titlebar.hit_test_region(titlebar.icon_label.geometry().center()) == "caption"
    assert titlebar.hit_test_region(titlebar.title_label.geometry().center()) == "caption"
    assert (
        titlebar.hit_test_region(titlebar.version_badge.geometry().center()) == "caption"
    )
    assert (
        titlebar.hit_test_region(titlebar.btn_maximize.geometry().center())
        == "max_button"
    )
    assert (
        titlebar.hit_test_region(titlebar.btn_minimize.geometry().center()) == "client"
    )
    assert titlebar.hit_test_region(titlebar.btn_close.geometry().center()) == "client"

    for outside in (
        QPoint(-1, 16),
        QPoint(905, 16),
        QPoint(450, -2),
        QPoint(450, TITLEBAR_HEIGHT + 4),
    ):
        assert titlebar.hit_test_region(outside) == "client"

    extra_btn = QPushButton("Extra", titlebar)
    extra_btn.setGeometry(380, 4, 60, 24)
    extra_btn.show()
    assert titlebar.hit_test_region(QPoint(410, 16)) == "client"
    extra_btn.hide()
    assert titlebar.hit_test_region(QPoint(410, 16)) == "caption"


def test_titlebar_caption_buttons_minimize_toggle_maximize_and_close_window(
    qtbot,
) -> None:
    host = QMainWindow()
    qtbot.addWidget(host)
    titlebar = FluentTitleBar(version=__version__, parent=host)
    host.setMenuWidget(titlebar)
    host.resize(900, 500)
    host.show()

    events: list[str] = []

    def on_minimize() -> None:
        events.append("minimize")
        host.showMinimized()

    def on_toggle_maximize() -> None:
        events.append("maximize")
        if host.isMaximized():
            host.showNormal()
            titlebar.set_maximized(False)
        else:
            host.showMaximized()
            titlebar.set_maximized(True)

    def on_close() -> None:
        events.append("close")
        host.close()

    titlebar.minimize_requested.connect(on_minimize)
    titlebar.maximize_requested.connect(on_toggle_maximize)
    titlebar.close_requested.connect(on_close)

    normal_glyph = _icon_bytes(titlebar.btn_maximize.icon())

    titlebar.btn_minimize.click()
    assert events[-1] == "minimize"
    assert host.isMinimized() is True

    host.showNormal()
    titlebar.btn_maximize.click()
    assert events[-1] == "maximize"
    assert host.isMaximized() is True
    assert titlebar._is_maximized is True
    restore_glyph = _icon_bytes(titlebar.btn_maximize.icon())
    assert restore_glyph != normal_glyph

    qtbot.mouseDClick(
        titlebar,
        Qt.MouseButton.LeftButton,
        pos=QPoint(450, 16),
    )
    assert events[-1] == "maximize"
    assert host.isMaximized() is False
    assert titlebar._is_maximized is False
    assert _icon_bytes(titlebar.btn_maximize.icon()) == normal_glyph

    qtbot.mouseDClick(
        titlebar,
        Qt.MouseButton.RightButton,
        pos=QPoint(450, 16),
    )
    assert host.isMaximized() is False

    titlebar.set_maximize_hovered(True)
    assert titlebar.btn_maximize.property("hovered") is True
    titlebar.set_maximize_hovered(True)
    assert titlebar.btn_maximize.property("hovered") is True
    titlebar.set_maximize_hovered(False)
    assert titlebar.btn_maximize.property("hovered") is False

    titlebar.btn_close.click()
    assert events[-1] == "close"
    assert host.isVisible() is False


def test_compute_maximized_frame_insets_prevents_taskbar_overflow() -> None:
    bottom_work = (0, 0, 1920, 1032)
    bottom_mon = (0, 0, 1920, 1080)
    insets = compute_maximized_frame_insets(bottom_work, bottom_mon, 4, 4, 4)
    assert insets == (8, 8, 8, 8)
    assert all(val >= 0 for val in insets)

    assert (
        apply_maximized_nc_rect(
            (-8, -8, 1928, 1040), bottom_work, bottom_mon, 4, 4, 4
        )
        == bottom_work
    )
    assert (
        apply_maximized_nc_rect(
            (-8, -8, 1928, 1088), bottom_work, bottom_mon, 4, 4, 4
        )
        == bottom_work
    )

    left_work = (64, 0, 1920, 1080)
    left_mon = (0, 0, 1920, 1080)
    assert (
        apply_maximized_nc_rect((56, -8, 1928, 1088), left_work, left_mon, 4, 4, 4)
        == left_work
    )
    assert (
        apply_maximized_nc_rect((-8, -8, 1928, 1088), left_work, left_mon, 4, 4, 4)
        == left_work
    )

    neg_work = (-1920, 0, 0, 1040)
    neg_mon = (-1920, 0, 0, 1080)
    assert (
        apply_maximized_nc_rect((-1928, -8, 8, 1048), neg_work, neg_mon, 4, 4, 4)
        == neg_work
    )
    assert (
        apply_maximized_nc_rect((-1928, -8, 8, 1088), neg_work, neg_mon, 4, 4, 4)
        == neg_work
    )

    assert (
        apply_maximized_nc_rect((100, 100, 102, 102), bottom_work, bottom_mon, 8, 8, 4)
        == bottom_work
    )
    assert compute_maximized_frame_insets(bottom_work, bottom_mon, -4, -2, 0) == (
        0,
        0,
        0,
        0,
    )

    win_rect = (100, 50, 1100, 650)
    b = RESIZE_BORDER_PX
    assert compute_edge_hit_test(100, 50, win_rect, b) == HTTOPLEFT
    assert compute_edge_hit_test(1099, 50, win_rect, b) == HTTOPRIGHT
    assert compute_edge_hit_test(100, 649, win_rect, b) == HTBOTTOMLEFT
    assert compute_edge_hit_test(1099, 649, win_rect, b) == HTBOTTOMRIGHT
    assert compute_edge_hit_test(102, 300, win_rect, b) == HTLEFT
    assert compute_edge_hit_test(1096, 300, win_rect, b) == HTRIGHT
    assert compute_edge_hit_test(500, 52, win_rect, b) == HTTOP
    assert compute_edge_hit_test(500, 646, win_rect, b) == HTBOTTOM
    assert compute_edge_hit_test(500, 300, win_rect, b) is None
    assert compute_edge_hit_test(99, 300, win_rect, b) is None
    assert compute_edge_hit_test(100, 50, win_rect, b, maximized=True) is None

    neg_rect = (-1800, 20, -800, 620)
    assert compute_edge_hit_test(-1798, 22, neg_rect, b) == HTTOPLEFT
    assert compute_edge_hit_test(-802, 618, neg_rect, b) == HTBOTTOMRIGHT
    assert compute_edge_hit_test(-1300, 300, neg_rect, b) is None


def test_handle_win32_frameless_native_event_handles_nc_messages_and_sync(
    qtbot,
) -> None:
    host = QMainWindow()
    qtbot.addWidget(host)
    titlebar = FluentTitleBar(version=__version__, parent=host)
    host.setMenuWidget(titlebar)
    host.resize(900, 600)
    host.show()

    toggled: list[int] = []
    fake_user32 = _FakeUser32(
        window_rect=(100, 50, 1000, 650),
        work_rect=(0, 0, 1920, 1032),
        monitor_rect=(0, 0, 1920, 1080),
        zoomed=True,
        dpi=144,
        frame_x=6,
        frame_y=6,
        padded_border=6,
    )

    params = NCCALCSIZE_PARAMS()
    params.rgrc[0] = RECT(-12, -12, 1932, 1092)
    calc_msg = wintypes.MSG()
    calc_msg.hWnd = 0x12345
    calc_msg.message = WM_NCCALCSIZE
    calc_msg.wParam = 1
    calc_msg.lParam = ctypes.addressof(params)

    assert (
        handle_win32_frameless_native_event(
            host,
            titlebar,
            b"unknown_MSG",
            ctypes.addressof(calc_msg),
            toggle_maximize_cb=lambda: toggled.append(1),
            user32=fake_user32,
            platform="win32",
        )
        is None
    )
    assert (
        handle_win32_frameless_native_event(
            host,
            titlebar,
            QByteArray(b"windows_generic_MSG"),
            ctypes.addressof(calc_msg),
            toggle_maximize_cb=lambda: toggled.append(1),
            user32=fake_user32,
            platform="linux",
        )
        is None
    )

    res_calc = handle_win32_frameless_native_event(
        host,
        titlebar,
        QByteArray(b"windows_generic_MSG"),
        ctypes.addressof(calc_msg),
        toggle_maximize_cb=lambda: toggled.append(1),
        user32=fake_user32,
        platform="win32",
    )
    assert res_calc == (True, 0)
    assert (
        params.rgrc[0].left,
        params.rgrc[0].top,
        params.rgrc[0].right,
        params.rgrc[0].bottom,
    ) == (0, 0, 1920, 1032)
    assert (SM_CXFRAME, 144) in fake_user32.dpi_metric_queries

    fake_user32.zoomed = False
    dpr = max(1.0, float(host.devicePixelRatioF()))
    max_center = titlebar.btn_maximize.geometry().center()
    tb_origin = titlebar.mapTo(host, QPoint(0, 0))
    phys_max_x = 100 + int(round((tb_origin.x() + max_center.x()) * dpr))
    phys_max_y = 50 + int(round((tb_origin.y() + max_center.y()) * dpr))

    ht_msg = wintypes.MSG()
    ht_msg.hWnd = 0x12345
    ht_msg.message = WM_NCHITTEST
    ht_msg.lParam = _pack_lparam(phys_max_x, phys_max_y)
    assert handle_win32_frameless_native_event(
        host,
        titlebar,
        b"windows_generic_MSG",
        ctypes.addressof(ht_msg),
        toggle_maximize_cb=lambda: toggled.append(1),
        user32=fake_user32,
        platform="win32",
    ) == (True, HTMAXBUTTON)
    assert titlebar.btn_maximize.property("hovered") is True

    down_msg = wintypes.MSG()
    down_msg.hWnd = 0x12345
    down_msg.message = WM_NCLBUTTONDOWN
    down_msg.wParam = HTMAXBUTTON
    assert handle_win32_frameless_native_event(
        host,
        titlebar,
        b"windows_generic_MSG",
        ctypes.addressof(down_msg),
        toggle_maximize_cb=lambda: toggled.append(1),
        user32=fake_user32,
        platform="win32",
    ) == (True, 0)

    up_msg = wintypes.MSG()
    up_msg.hWnd = 0x12345
    up_msg.message = WM_NCLBUTTONUP
    up_msg.wParam = HTMAXBUTTON
    assert handle_win32_frameless_native_event(
        host,
        titlebar,
        b"windows_generic_MSG",
        ctypes.addressof(up_msg),
        toggle_maximize_cb=lambda: toggled.append(1),
        user32=fake_user32,
        platform="win32",
    ) == (True, 0)
    assert toggled == [1]
    assert titlebar.btn_maximize.property("hovered") is False

    phys_cap_x = 100 + int(round((tb_origin.x() + 400) * dpr))
    phys_cap_y = 50 + int(round((tb_origin.y() + 16) * dpr))
    ht_msg.lParam = _pack_lparam(phys_cap_x, phys_cap_y)
    assert handle_win32_frameless_native_event(
        host,
        titlebar,
        b"windows_dispatcher_MSG",
        ctypes.addressof(ht_msg),
        toggle_maximize_cb=lambda: toggled.append(1),
        user32=fake_user32,
        platform="win32",
    ) == (True, HTCAPTION)

    close_center = titlebar.btn_close.geometry().center()
    phys_close_x = 100 + int(round((tb_origin.x() + close_center.x()) * dpr))
    phys_close_y = 50 + int(round((tb_origin.y() + close_center.y()) * dpr))
    ht_msg.lParam = _pack_lparam(phys_close_x, phys_close_y)
    assert handle_win32_frameless_native_event(
        host,
        titlebar,
        b"windows_generic_MSG",
        ctypes.addressof(ht_msg),
        toggle_maximize_cb=lambda: toggled.append(1),
        user32=fake_user32,
        platform="win32",
    ) == (True, HTCLIENT)

    fake_user32.window_rect = (-1800, 50, -900, 650)
    ht_msg.lParam = _pack_lparam(-1798, 52)
    assert handle_win32_frameless_native_event(
        host,
        titlebar,
        b"windows_generic_MSG",
        ctypes.addressof(ht_msg),
        toggle_maximize_cb=lambda: toggled.append(1),
        user32=fake_user32,
        platform="win32",
    ) == (True, HTTOPLEFT)

    ht_msg.lParam = _pack_lparam(-1350, 400)
    assert (
        handle_win32_frameless_native_event(
            host,
            titlebar,
            b"windows_generic_MSG",
            ctypes.addressof(ht_msg),
            toggle_maximize_cb=lambda: toggled.append(1),
            user32=fake_user32,
            platform="win32",
        )
        is None
    )

    fake_user32.zoomed = True
    fake_user32.window_rect = (-8, -8, 908, 608)
    fake_user32.client_origin = (0, 0)
    phys_corner_x = int(round((tb_origin.x() + close_center.x()) * dpr))
    phys_corner_y = int(round((tb_origin.y() + 1) * dpr))
    ht_msg.lParam = _pack_lparam(phys_corner_x, phys_corner_y)
    assert handle_win32_frameless_native_event(
        host,
        titlebar,
        b"windows_generic_MSG",
        ctypes.addressof(ht_msg),
        toggle_maximize_cb=lambda: toggled.append(1),
        user32=fake_user32,
        platform="win32",
    ) == (True, HTCLIENT)

    titlebar.set_maximize_hovered(True)
    leave_msg = wintypes.MSG()
    leave_msg.hWnd = 0x12345
    leave_msg.message = WM_NCMOUSELEAVE
    assert (
        handle_win32_frameless_native_event(
            host,
            titlebar,
            b"windows_generic_MSG",
            ctypes.addressof(leave_msg),
            toggle_maximize_cb=lambda: toggled.append(1),
            user32=fake_user32,
            platform="win32",
        )
        is None
    )
    assert titlebar.btn_maximize.property("hovered") is False

    expected_flags = (
        SWP_NOMOVE | SWP_NOSIZE | SWP_NOZORDER | SWP_NOACTIVATE | SWP_FRAMECHANGED
    )
    assert (
        sync_win32_frameless_frame(0x12345, user32=fake_user32, platform="win32")
        is True
    )
    assert fake_user32.set_window_pos_calls == [(0x12345, expected_flags)]
    assert sync_win32_frameless_frame(0, user32=fake_user32, platform="win32") is False
    assert (
        sync_win32_frameless_frame(-1, user32=fake_user32, platform="win32") is False
    )
    assert (
        sync_win32_frameless_frame(True, user32=fake_user32, platform="win32") is False
    )
    assert (
        sync_win32_frameless_frame(0x12345, user32=None, platform="linux") is False
    )


def test_main_window_preserves_window_title_and_min_size_hint_with_titlebar(
    qtbot, tmp_path: Path
) -> None:
    from muzhen.app import load_app_icon
    from muzhen.ui.main_window import MainWindow

    window = MainWindow(
        preset_store=PresetStore(config_dir=tmp_path / "presets"),
        settings_store=AppSettingsStore(tmp_path / "settings.json"),
        auto_check_updates=False,
        enable_discord_rpc=False,
        language="en",
    )
    qtbot.addWidget(window)
    window.show()

    assert isinstance(window.titlebar, FluentTitleBar)
    assert window.titlebar.height() == 32
    assert window.windowTitle() == f"Muzhen - V{__version__}"
    assert window.titlebar.title_label.text() == "Muzhen"
    assert window.titlebar.version_badge.text() == f"V{__version__}"
    assert window._custom_frame_enabled is False

    app_icon = load_app_icon()
    assert not app_icon.isNull()
    window.setWindowIcon(app_icon)
    assert not window.titlebar.icon_label.pixmap().isNull()

    for lang_code in ("en", "vi", "zh"):
        window.set_language(lang_code, persist=False)
        window.btn_toggle_settings.setChecked(True)
        expanded = window.minimumSizeHint()
        assert expanded.width() <= 1280, f"{lang_code} expanded w={expanded.width()}"
        assert expanded.height() <= 672, f"{lang_code} expanded h={expanded.height()}"

        window.btn_toggle_settings.setChecked(False)
        collapsed = window.minimumSizeHint()
        assert collapsed.width() <= 1280, f"{lang_code} collapsed w={collapsed.width()}"
        assert collapsed.height() <= 672, f"{lang_code} collapsed h={collapsed.height()}"

    window.btn_toggle_settings.setChecked(True)
    normal_glyph = _icon_bytes(window.titlebar.btn_maximize.icon())
    window.titlebar.btn_maximize.click()
    assert window.isMaximized() is True
    assert _icon_bytes(window.titlebar.btn_maximize.icon()) != normal_glyph

    window.titlebar.btn_maximize.click()
    assert window.isMaximized() is False
    assert _icon_bytes(window.titlebar.btn_maximize.icon()) == normal_glyph

    window.titlebar.btn_minimize.click()
    assert window.isMinimized() is True
    window.showNormal()

    window.titlebar.btn_close.click()
    assert window.isVisible() is False


def test_titlebar_followup_dblclk_fractional_dpi_hidden_and_sync_backdrop_flag(
    qtbot, monkeypatch: pytest.MonkeyPatch
) -> None:
    import muzhen.ui.titlebar as tb_mod
    from muzhen.ui.titlebar import WM_NCLBUTTONDBLCLK, _query_frame_metrics

    assert WM_NCLBUTTONDBLCLK == 0x00A3

    host = QMainWindow()
    qtbot.addWidget(host)
    titlebar = FluentTitleBar(version=__version__, parent=host)
    host.setMenuWidget(titlebar)
    host.resize(900, 600)
    host.show()

    toggled: list[int] = []
    fake_user32 = _FakeUser32(window_rect=(100, 50, 1225, 800))

    dbl_max = wintypes.MSG()
    dbl_max.hWnd = 0x12345
    dbl_max.message = WM_NCLBUTTONDBLCLK
    dbl_max.wParam = HTMAXBUTTON
    assert handle_win32_frameless_native_event(
        host,
        titlebar,
        b"windows_generic_MSG",
        ctypes.addressof(dbl_max),
        toggle_maximize_cb=lambda: toggled.append(1),
        user32=fake_user32,
        platform="win32",
    ) == (True, 0)
    assert toggled == []

    dbl_cap = wintypes.MSG()
    dbl_cap.hWnd = 0x12345
    dbl_cap.message = WM_NCLBUTTONDBLCLK
    dbl_cap.wParam = HTCAPTION
    assert (
        handle_win32_frameless_native_event(
            host,
            titlebar,
            b"windows_generic_MSG",
            ctypes.addressof(dbl_cap),
            toggle_maximize_cb=lambda: toggled.append(1),
            user32=fake_user32,
            platform="win32",
        )
        is None
    )

    monkeypatch.setattr(host, "devicePixelRatioF", lambda: 1.25)
    tb_origin = titlebar.mapTo(host, QPoint(0, 0))
    max_rect = titlebar.btn_maximize.geometry()
    phys_x = 100 + int((tb_origin.x() + max_rect.left()) * 1.25) + 1
    phys_y = 50 + int((tb_origin.y() + 16) * 1.25)

    ht_msg = wintypes.MSG()
    ht_msg.hWnd = 0x12345
    ht_msg.message = WM_NCHITTEST
    ht_msg.lParam = _pack_lparam(phys_x, phys_y)
    assert handle_win32_frameless_native_event(
        host,
        titlebar,
        b"windows_generic_MSG",
        ctypes.addressof(ht_msg),
        toggle_maximize_cb=lambda: toggled.append(1),
        user32=fake_user32,
        platform="win32",
    ) == (True, HTMAXBUTTON)

    titlebar.hide()
    assert (
        handle_win32_frameless_native_event(
            host,
            titlebar,
            b"windows_generic_MSG",
            ctypes.addressof(ht_msg),
            toggle_maximize_cb=lambda: toggled.append(1),
            user32=fake_user32,
            platform="win32",
        )
        is None
    )
    titlebar.show()

    class _FailingDpiUser32(_FakeUser32):
        def GetSystemMetricsForDpi(
            self, index: ctypes.c_int, dpi: ctypes.c_uint
        ) -> int:
            raise OSError("GetSystemMetricsForDpi failed")

    failing_user32 = _FailingDpiUser32(dpi=144, frame_x=5, frame_y=6, padded_border=7)
    assert _query_frame_metrics(failing_user32, 0x12345) == (5, 6, 7)

    backdrop_calls: list[tuple[int, str]] = []

    def spy_backdrop(hwnd: int, mode: str, *, dwmapi: Any = None) -> bool:
        backdrop_calls.append((hwnd, mode))
        return False

    monkeypatch.setattr(tb_mod, "apply_window_backdrop", spy_backdrop)
    dummy_dwm = object()
    assert (
        sync_win32_frameless_frame(
            0x12345,
            apply_default_backdrop=False,
            user32=fake_user32,
            dwmapi=dummy_dwm,
            platform="win32",
        )
        is True
    )
    assert backdrop_calls == []

    assert (
        sync_win32_frameless_frame(
            0x12345,
            apply_default_backdrop=True,
            user32=fake_user32,
            dwmapi=dummy_dwm,
            platform="win32",
        )
        is True
    )
    assert backdrop_calls == [(0x12345, "solid")]


def test_main_window_deactivate_clears_max_hover_and_native_event_dispatches(
    qtbot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from PySide6.QtCore import QEvent, QRect
    from PySide6.QtGui import QScreen
    from PySide6.QtWidgets import QApplication
    import muzhen.ui.main_window as mw_mod
    from muzhen.ui.main_window import MainWindow
    from muzhen.ui.theme import apply_studio_theme

    store = AppSettingsStore(tmp_path / "settings.json")
    store.update(backdrop_mode="acrylic")

    window = MainWindow(
        preset_store=PresetStore(config_dir=tmp_path / "presets"),
        settings_store=store,
        auto_check_updates=False,
        enable_discord_rpc=False,
        language="en",
    )
    qtbot.addWidget(window)
    window.show()

    window.titlebar.set_maximize_hovered(True)
    assert window.titlebar.btn_maximize.property("hovered") is True
    window.changeEvent(QEvent(QEvent.Type.WindowDeactivate))
    assert window.titlebar.btn_maximize.property("hovered") is False

    dispatched: list[tuple[bytes, int]] = []

    def fake_native_handler(
        win, tb, event_type, message, *, toggle_maximize_cb
    ):
        dispatched.append((bytes(event_type), int(message)))
        return (True, HTCAPTION)

    monkeypatch.setattr(mw_mod, "handle_win32_frameless_native_event", fake_native_handler)
    window._custom_frame_enabled = True
    try:
        assert window.nativeEvent(b"windows_generic_MSG", 999) == (True, HTCAPTION)
        assert dispatched == [(b"windows_generic_MSG", 999)]
    finally:
        window._custom_frame_enabled = False

    sync_calls: list[tuple[int, bool]] = []
    dwm_calls: list[tuple[int, str]] = []

    def fake_sync(hwnd: int, *, apply_default_backdrop: bool = True) -> bool:
        sync_calls.append((hwnd, apply_default_backdrop))
        return True

    def fake_backdrop(hwnd: int, mode: str) -> bool:
        dwm_calls.append((hwnd, mode))
        return mode != "solid"

    monkeypatch.setattr(mw_mod, "sync_win32_frameless_frame", fake_sync)
    monkeypatch.setattr(mw_mod, "apply_window_backdrop", fake_backdrop)
    monkeypatch.setattr(QScreen, "availableGeometry", lambda _self: QRect(0, 0, 1280, 672))

    app = QApplication.instance()
    assert isinstance(app, QApplication)
    window.hide()
    window.resize(1600, 900)
    window._custom_frame_enabled = True
    window._native_frame_synced = False
    try:
        window.show()
        assert len(sync_calls) == 1
        assert sync_calls[0][1] is False
        assert len(dwm_calls) == 1
        assert dwm_calls[0][1] == "acrylic"
        assert window.width() <= 1280
        assert window.height() <= 672
    finally:
        window._custom_frame_enabled = False
        window.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, False)
        apply_studio_theme(app, translucent=False)
        window.close()


def test_handle_win32_frameless_native_event_suppresses_wm_ncpaint_ghost_chrome(
    qtbot,
) -> None:
    from muzhen.ui.titlebar import WM_NCPAINT

    host = QMainWindow()
    qtbot.addWidget(host)
    titlebar = FluentTitleBar(version=__version__, parent=host)
    host.setMenuWidget(titlebar)
    host.resize(900, 600)
    host.show()

    fake_user32 = _FakeUser32(
        window_rect=(100, 50, 1000, 650),
        work_rect=(0, 0, 1920, 1032),
        monitor_rect=(0, 0, 1920, 1080),
        zoomed=False,
    )
    ncpaint_msg = wintypes.MSG()
    ncpaint_msg.hWnd = 0x12345
    ncpaint_msg.message = WM_NCPAINT
    ncpaint_msg.wParam = 1
    ncpaint_msg.lParam = 0

    assert WM_NCPAINT == 0x0085
    assert (
        handle_win32_frameless_native_event(
            host,
            titlebar,
            b"windows_generic_MSG",
            ctypes.addressof(ncpaint_msg),
            toggle_maximize_cb=lambda: None,
            user32=fake_user32,
            platform="win32",
        )
        == (True, 0)
    )
