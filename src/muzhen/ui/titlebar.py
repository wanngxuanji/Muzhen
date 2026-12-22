"""Custom frameless Windows 11 Fluent titlebar and native Snap Layout hit-testing."""

from __future__ import annotations

from collections.abc import Callable
import ctypes
from ctypes import wintypes
import math
import sys
from typing import Any, Literal

from PySide6.QtCore import QByteArray, QPoint, QRect, QSize, Qt, Signal
from PySide6.QtGui import QIcon, QMouseEvent
from PySide6.QtWidgets import (
    QAbstractButton,
    QAbstractSpinBox,
    QComboBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QWidget,
)

from muzhen.core import paths as runtime_paths
from muzhen.ui.icons import make_icon
from muzhen.ui.win32_backdrop import apply_window_backdrop

TITLEBAR_HEIGHT = 32
RESIZE_BORDER_PX = 6

WM_NCCALCSIZE = 0x0083
WM_NCHITTEST = 0x0084
WM_NCPAINT = 0x0085
WM_NCLBUTTONDOWN = 0x00A1
WM_NCLBUTTONUP = 0x00A2
WM_NCLBUTTONDBLCLK = 0x00A3
WM_NCMOUSELEAVE = 0x02A2

HTCLIENT = 1
HTCAPTION = 2
HTMAXBUTTON = 9
HTLEFT = 10
HTRIGHT = 11
HTTOP = 12
HTTOPLEFT = 13
HTTOPRIGHT = 14
HTBOTTOM = 15
HTBOTTOMLEFT = 16
HTBOTTOMRIGHT = 17

SM_CXFRAME = 32
SM_CYFRAME = 33
SM_CXPADDEDBORDER = 92

MONITOR_DEFAULTTONEAREST = 0x00000002

SWP_NOSIZE = 0x0001
SWP_NOMOVE = 0x0002
SWP_NOZORDER = 0x0004
SWP_NOACTIVATE = 0x0010
SWP_FRAMECHANGED = 0x0020

HitTestRegion = Literal["caption", "max_button", "client"]

_WINDOWS_MSG_EVENT_TYPES: tuple[bytes, ...] = (
    b"windows_generic_MSG",
    b"windows_dispatcher_MSG",
)

_TITLEBAR_QSS = """
QWidget#fluentTitleBar {
    background: transparent;
    border: none;
}

QLabel#titleBarName {
    color: #E6E6E6;
    font-size: 9pt;
    font-weight: 600;
    background: transparent;
}

QLabel#titleBarVersionBadge {
    color: #A0A0A0;
    background-color: rgba(255, 255, 255, 0.06);
    border: 1px solid rgba(255, 255, 255, 0.10);
    border-radius: 3px;
    padding: 1px 6px;
    font-size: 8pt;
    font-weight: 600;
}

QPushButton#titleBarMinBtn,
QPushButton#titleBarMaxBtn,
QPushButton#titleBarCloseBtn {
    background: transparent;
    border: none;
    border-radius: 0px;
    padding: 0px;
    margin: 0px;
    min-height: 0px;
}

QPushButton#titleBarMinBtn:hover,
QPushButton#titleBarMaxBtn:hover,
QPushButton#titleBarMaxBtn[hovered="true"] {
    background-color: rgba(255, 255, 255, 0.08);
}

QPushButton#titleBarMinBtn:pressed,
QPushButton#titleBarMaxBtn:pressed {
    background-color: rgba(255, 255, 255, 0.05);
}

QPushButton#titleBarCloseBtn:hover {
    background-color: #C42B1C;
}

QPushButton#titleBarCloseBtn:pressed {
    background-color: #A62317;
}
"""

_USER32_HANDLE: Any = None


class RECT(ctypes.Structure):
    """Win32 RECT structure with signed 32-bit screen coordinates."""

    _fields_ = (
        ("left", ctypes.c_long),
        ("top", ctypes.c_long),
        ("right", ctypes.c_long),
        ("bottom", ctypes.c_long),
    )


class POINT(ctypes.Structure):
    """Win32 POINT structure with signed 32-bit screen coordinates."""

    _fields_ = (
        ("x", ctypes.c_long),
        ("y", ctypes.c_long),
    )


class MONITORINFO(ctypes.Structure):
    """Win32 MONITORINFO structure describing monitor and work-area bounds."""

    _fields_ = (
        ("cbSize", ctypes.c_uint),
        ("rcMonitor", RECT),
        ("rcWork", RECT),
        ("dwFlags", ctypes.c_uint),
    )


class NCCALCSIZE_PARAMS(ctypes.Structure):
    """Win32 NCCALCSIZE_PARAMS structure passed with WM_NCCALCSIZE."""

    _fields_ = (
        ("rgrc", RECT * 3),
        ("lppos", ctypes.c_void_p),
    )


def _get_user32() -> Any:
    """Return a lazily configured 64-bit-safe user32.dll handle on Windows."""
    global _USER32_HANDLE
    if _USER32_HANDLE is not None:
        return _USER32_HANDLE
    if sys.platform != "win32":
        return None
    try:
        dll = ctypes.WinDLL("user32")
        dll.IsZoomed.argtypes = [ctypes.c_void_p]
        dll.IsZoomed.restype = ctypes.c_int
        dll.MonitorFromWindow.argtypes = [ctypes.c_void_p, ctypes.c_uint]
        dll.MonitorFromWindow.restype = ctypes.c_void_p
        dll.GetMonitorInfoW.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        dll.GetMonitorInfoW.restype = ctypes.c_int
        dll.GetSystemMetrics.argtypes = [ctypes.c_int]
        dll.GetSystemMetrics.restype = ctypes.c_int
        dll.GetWindowRect.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        dll.GetWindowRect.restype = ctypes.c_int
        dll.ClientToScreen.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        dll.ClientToScreen.restype = ctypes.c_int
        dll.SetWindowPos.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_uint,
        ]
        dll.SetWindowPos.restype = ctypes.c_int
        if hasattr(dll, "GetDpiForWindow"):
            dll.GetDpiForWindow.argtypes = [ctypes.c_void_p]
            dll.GetDpiForWindow.restype = ctypes.c_uint
        if hasattr(dll, "GetSystemMetricsForDpi"):
            dll.GetSystemMetricsForDpi.argtypes = [ctypes.c_int, ctypes.c_uint]
            dll.GetSystemMetricsForDpi.restype = ctypes.c_int
        _USER32_HANDLE = dll
        return dll
    except (AttributeError, OSError):
        return None


def compute_maximized_frame_insets(
    work_rect: tuple[int, int, int, int],
    monitor_rect: tuple[int, int, int, int],
    frame_x: int,
    frame_y: int,
    padded_border: int,
) -> tuple[int, int, int, int]:
    """Compute non-negative frame insets for a maximized frameless Win32 window."""
    base_x = max(0, int(frame_x) + int(padded_border))
    base_y = max(0, int(frame_y) + int(padded_border))

    eff_left = max(int(work_rect[0]), int(monitor_rect[0]))
    eff_top = max(int(work_rect[1]), int(monitor_rect[1]))
    eff_right = min(int(work_rect[2]), int(monitor_rect[2]))
    eff_bottom = min(int(work_rect[3]), int(monitor_rect[3]))

    if eff_right > eff_left and eff_bottom > eff_top:
        avail_w = eff_right - eff_left
        avail_h = eff_bottom - eff_top
    else:
        avail_w = max(0, int(work_rect[2]) - int(work_rect[0]))
        avail_h = max(0, int(work_rect[3]) - int(work_rect[1]))

    inset_x = min(base_x, avail_w // 2) if avail_w > 0 else 0
    inset_y = min(base_y, avail_h // 2) if avail_h > 0 else 0
    return (inset_x, inset_y, inset_x, inset_y)


def apply_maximized_nc_rect(
    nc_rect: tuple[int, int, int, int],
    work_rect: tuple[int, int, int, int],
    monitor_rect: tuple[int, int, int, int],
    frame_x: int,
    frame_y: int,
    padded_border: int,
) -> tuple[int, int, int, int]:
    """Inset and clamp a maximized WM_NCCALCSIZE rect inside the monitor work area."""
    il, it, ir, ib = compute_maximized_frame_insets(
        work_rect, monitor_rect, frame_x, frame_y, padded_border
    )
    w_left, w_top, w_right, w_bottom = (
        int(work_rect[0]),
        int(work_rect[1]),
        int(work_rect[2]),
        int(work_rect[3]),
    )
    left = max(int(nc_rect[0]) + il, w_left)
    top = max(int(nc_rect[1]) + it, w_top)
    right = min(int(nc_rect[2]) - ir, w_right)
    bottom = min(int(nc_rect[3]) - ib, w_bottom)
    if right < left or bottom < top:
        return (w_left, w_top, w_right, w_bottom)
    return (left, top, right, bottom)


def compute_edge_hit_test(
    x: int,
    y: int,
    win_rect: tuple[int, int, int, int],
    border_px: int,
    *,
    maximized: bool = False,
) -> int | None:
    """Return a Win32 HT* resize edge constant for physical screen coordinates, or None."""
    if maximized:
        return None
    border = max(0, int(border_px))
    if border == 0:
        return None
    left, top, right, bottom = (
        int(win_rect[0]),
        int(win_rect[1]),
        int(win_rect[2]),
        int(win_rect[3]),
    )
    if right <= left or bottom <= top:
        return None
    px = int(x)
    py = int(y)
    if px < left or px >= right or py < top or py >= bottom:
        return None

    on_left = px < left + border
    on_right = px >= right - border
    on_top = py < top + border
    on_bottom = py >= bottom - border

    if on_top and on_left:
        return HTTOPLEFT
    if on_top and on_right:
        return HTTOPRIGHT
    if on_bottom and on_left:
        return HTBOTTOMLEFT
    if on_bottom and on_right:
        return HTBOTTOMRIGHT
    if on_left:
        return HTLEFT
    if on_right:
        return HTRIGHT
    if on_top:
        return HTTOP
    if on_bottom:
        return HTBOTTOM
    return None


def _load_default_app_icon() -> QIcon:
    """Load the bundled application icon from the UI assets directory if present."""
    assets_dir = runtime_paths.get_ui_assets_dir()
    for filename in ("muzhen_icon.png", "muzhen.ico"):
        candidate = assets_dir / filename
        if candidate.is_file():
            icon = QIcon(str(candidate))
            if not icon.isNull():
                return icon
    return QIcon()


class FluentTitleBar(QWidget):
    """Translucent 32px Windows 11 Fluent titlebar with Snap-Layout-aware caption controls."""

    minimize_requested = Signal()
    maximize_requested = Signal()
    close_requested = Signal()

    def __init__(self, version: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._is_maximized: bool = False
        self._maximize_hovered: bool = False
        self._icon_size = QSize(14, 14)

        self.setObjectName("fluentTitleBar")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setFixedHeight(TITLEBAR_HEIGHT)
        self.setStyleSheet(_TITLEBAR_QSS)

        root_layout = QHBoxLayout(self)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)

        left_cluster = QHBoxLayout()
        left_cluster.setContentsMargins(10, 0, 8, 0)
        left_cluster.setSpacing(6)

        self.icon_label = QLabel()
        self.icon_label.setFixedSize(16, 16)
        self.icon_label.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self.title_label = QLabel("Muzhen")
        self.title_label.setObjectName("titleBarName")

        self.version_badge = QLabel(f"V{version}")
        self.version_badge.setObjectName("titleBarVersionBadge")

        left_cluster.addWidget(self.icon_label, 0, Qt.AlignmentFlag.AlignVCenter)
        left_cluster.addWidget(self.title_label, 0, Qt.AlignmentFlag.AlignVCenter)
        left_cluster.addWidget(self.version_badge, 0, Qt.AlignmentFlag.AlignVCenter)

        root_layout.addLayout(left_cluster)
        root_layout.addStretch(1)

        self._icon_minimize = make_icon("win_minimize", color="#E6E6E6", size=14)
        self._icon_maximize = make_icon("win_maximize", color="#E6E6E6", size=14)
        self._icon_restore = make_icon("win_restore", color="#E6E6E6", size=14)
        self._icon_close = make_icon("win_close", color="#E6E6E6", size=14)

        self.btn_minimize = self._make_caption_button(
            "titleBarMinBtn", self._icon_minimize
        )
        self.btn_maximize = self._make_caption_button(
            "titleBarMaxBtn", self._icon_maximize
        )
        self.btn_maximize.setProperty("hovered", False)
        self.btn_close = self._make_caption_button("titleBarCloseBtn", self._icon_close)

        self.btn_minimize.clicked.connect(self.minimize_requested.emit)
        self.btn_maximize.clicked.connect(self.maximize_requested.emit)
        self.btn_close.clicked.connect(self.close_requested.emit)

        root_layout.addWidget(self.btn_minimize)
        root_layout.addWidget(self.btn_maximize)
        root_layout.addWidget(self.btn_close)

        default_icon = _load_default_app_icon()
        if not default_icon.isNull():
            self.set_app_icon(default_icon)

    def _make_caption_button(self, object_name: str, icon: QIcon) -> QPushButton:
        btn = QPushButton()
        btn.setObjectName(object_name)
        btn.setFlat(True)
        btn.setFixedSize(46, TITLEBAR_HEIGHT)
        btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        btn.setCursor(Qt.CursorShape.PointingHandCursor)
        btn.setIcon(icon)
        btn.setIconSize(self._icon_size)
        return btn

    def set_app_icon(self, icon: QIcon) -> None:
        """Update the 16x16 application icon displayed on the left of the titlebar."""
        if icon.isNull():
            self.icon_label.clear()
            return
        pixmap = icon.pixmap(QSize(16, 16))
        if pixmap.isNull():
            self.icon_label.clear()
            return
        self.icon_label.setPixmap(pixmap)

    def set_maximized(self, maximized: bool) -> None:
        """Sync the maximize/restore caption glyph with the host window state."""
        state = bool(maximized)
        self._is_maximized = state
        self.btn_maximize.setIcon(
            self._icon_restore if state else self._icon_maximize
        )

    def set_maximize_hovered(self, hovered: bool) -> None:
        """Toggle the Fluent hover state on the maximize button during HTMAXBUTTON."""
        state = bool(hovered)
        if self._maximize_hovered == state and (
            bool(self.btn_maximize.property("hovered")) == state
        ):
            return
        self._maximize_hovered = state
        self.btn_maximize.setProperty("hovered", state)
        style = self.btn_maximize.style()
        if style is not None:
            style.unpolish(self.btn_maximize)
            style.polish(self.btn_maximize)
        self.btn_maximize.update()

    def _button_rect_in_self(self, widget: QWidget) -> QRect:
        return QRect(widget.mapTo(self, QPoint(0, 0)), widget.size())

    def hit_test_region(self, local_pos: QPoint) -> HitTestRegion:
        """Classify a titlebar-local coordinate as 'caption', 'max_button', or 'client'."""
        if not self.rect().contains(local_pos):
            return "client"
        if self.btn_maximize.isVisibleTo(self) and self._button_rect_in_self(
            self.btn_maximize
        ).contains(local_pos):
            return "max_button"
        for btn in (self.btn_minimize, self.btn_close):
            if btn.isVisibleTo(self) and self._button_rect_in_self(btn).contains(
                local_pos
            ):
                return "client"
        child = self.childAt(local_pos)
        while child is not None and child is not self:
            if child.isVisibleTo(self) and isinstance(
                child,
                (QAbstractButton, QLineEdit, QComboBox, QAbstractSpinBox),
            ):
                return "client"
            child = child.parentWidget()
        return "caption"

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:
        """Toggle maximize/restore when double-clicking the caption drag area."""
        if (
            event.button() == Qt.MouseButton.LeftButton
            and self.hit_test_region(event.position().toPoint()) == "caption"
        ):
            self.maximize_requested.emit()
            event.accept()
            return
        super().mouseDoubleClickEvent(event)


def _normalize_event_type(event_type: bytes | QByteArray) -> bytes:
    """Convert Qt native eventType bytes or QByteArray to plain bytes."""
    if isinstance(event_type, QByteArray):
        return bytes(event_type.data())
    if isinstance(event_type, (bytes, bytearray, memoryview)):
        return bytes(event_type)
    return b""


def _query_frame_metrics(user32: Any, hwnd: int) -> tuple[int, int, int]:
    """Query SM_CXFRAME, SM_CYFRAME, and SM_CXPADDEDBORDER with per-window DPI awareness."""
    dpi = 0
    if hasattr(user32, "GetDpiForWindow") and hasattr(
        user32, "GetSystemMetricsForDpi"
    ):
        try:
            dpi = int(user32.GetDpiForWindow(ctypes.c_void_p(hwnd)))
        except (AttributeError, OSError, TypeError, ValueError, ctypes.ArgumentError):
            dpi = 0
    if dpi > 0:
        try:
            frame_x = int(
                user32.GetSystemMetricsForDpi(
                    ctypes.c_int(SM_CXFRAME), ctypes.c_uint(dpi)
                )
            )
            frame_y = int(
                user32.GetSystemMetricsForDpi(
                    ctypes.c_int(SM_CYFRAME), ctypes.c_uint(dpi)
                )
            )
            padded = int(
                user32.GetSystemMetricsForDpi(
                    ctypes.c_int(SM_CXPADDEDBORDER), ctypes.c_uint(dpi)
                )
            )
            return (frame_x, frame_y, padded)
        except (AttributeError, OSError, TypeError, ValueError, ctypes.ArgumentError):
            pass
    frame_x = int(user32.GetSystemMetrics(ctypes.c_int(SM_CXFRAME)))
    frame_y = int(user32.GetSystemMetrics(ctypes.c_int(SM_CYFRAME)))
    padded = int(user32.GetSystemMetrics(ctypes.c_int(SM_CXPADDEDBORDER)))
    return (frame_x, frame_y, padded)


def handle_win32_frameless_native_event(
    window: QWidget,
    titlebar: FluentTitleBar,
    event_type: bytes | QByteArray,
    message: int,
    *,
    toggle_maximize_cb: Callable[[], None],
    user32: Any = None,
    platform: str | None = None,
) -> tuple[bool, int] | None:
    """Handle Win32 non-client messages for a frameless window with Snap Layouts."""
    resolved_platform = platform if platform is not None else sys.platform
    if resolved_platform != "win32":
        return None
    if _normalize_event_type(event_type) not in _WINDOWS_MSG_EVENT_TYPES:
        return None

    try:
        msg_addr = int(message)
    except (TypeError, ValueError):
        return None
    if msg_addr <= 0:
        return None

    resolved_user32 = user32 if user32 is not None else _get_user32()
    if resolved_user32 is None:
        return None

    try:
        msg = wintypes.MSG.from_address(msg_addr)
    except (OSError, TypeError, ValueError):
        return None

    msg_id = int(msg.message)
    hwnd = int(msg.hWnd) if msg.hWnd else int(window.winId())
    if hwnd <= 0:
        return None

    if msg_id == WM_NCPAINT:
        return (True, 0)

    if msg_id == WM_NCCALCSIZE:
        if int(msg.wParam) != 0 and int(msg.lParam) != 0:
            try:
                if bool(resolved_user32.IsZoomed(ctypes.c_void_p(hwnd))):
                    hmonitor = resolved_user32.MonitorFromWindow(
                        ctypes.c_void_p(hwnd),
                        ctypes.c_uint(MONITOR_DEFAULTTONEAREST),
                    )
                    if hmonitor:
                        mi = MONITORINFO()
                        mi.cbSize = ctypes.sizeof(MONITORINFO)
                        if resolved_user32.GetMonitorInfoW(
                            ctypes.c_void_p(hmonitor), ctypes.byref(mi)
                        ):
                            frame_x, frame_y, padded = _query_frame_metrics(
                                resolved_user32, hwnd
                            )
                            params = NCCALCSIZE_PARAMS.from_address(int(msg.lParam))
                            nc = params.rgrc[0]
                            new_l, new_t, new_r, new_b = apply_maximized_nc_rect(
                                (nc.left, nc.top, nc.right, nc.bottom),
                                (
                                    mi.rcWork.left,
                                    mi.rcWork.top,
                                    mi.rcWork.right,
                                    mi.rcWork.bottom,
                                ),
                                (
                                    mi.rcMonitor.left,
                                    mi.rcMonitor.top,
                                    mi.rcMonitor.right,
                                    mi.rcMonitor.bottom,
                                ),
                                frame_x,
                                frame_y,
                                padded,
                            )
                            nc.left = new_l
                            nc.top = new_t
                            nc.right = new_r
                            nc.bottom = new_b
            except (
                AttributeError,
                OSError,
                TypeError,
                ValueError,
                ctypes.ArgumentError,
            ):
                pass
        return (True, 0)

    if msg_id == WM_NCHITTEST:
        lparam = int(msg.lParam)
        x = ctypes.c_short(lparam & 0xFFFF).value
        y = ctypes.c_short((lparam >> 16) & 0xFFFF).value

        win_rect = RECT()
        try:
            ok = resolved_user32.GetWindowRect(
                ctypes.c_void_p(hwnd), ctypes.byref(win_rect)
            )
        except (AttributeError, OSError, TypeError, ValueError, ctypes.ArgumentError):
            ok = 0
        if not ok:
            titlebar.set_maximize_hovered(False)
            return None

        dpr = max(1.0, float(window.devicePixelRatioF()))
        border_px = max(RESIZE_BORDER_PX, int(round(RESIZE_BORDER_PX * dpr)))
        maximized = bool(window.isMaximized())
        if not maximized:
            try:
                maximized = bool(resolved_user32.IsZoomed(ctypes.c_void_p(hwnd)))
            except (
                AttributeError,
                OSError,
                TypeError,
                ValueError,
                ctypes.ArgumentError,
            ):
                maximized = False
        edge_ht = compute_edge_hit_test(
            x,
            y,
            (win_rect.left, win_rect.top, win_rect.right, win_rect.bottom),
            border_px,
            maximized=maximized,
        )
        if edge_ht is not None:
            titlebar.set_maximize_hovered(False)
            return (True, edge_ht)

        origin_x = int(win_rect.left)
        origin_y = int(win_rect.top)
        if maximized and hasattr(resolved_user32, "ClientToScreen"):
            pt = POINT(0, 0)
            try:
                if resolved_user32.ClientToScreen(
                    ctypes.c_void_p(hwnd), ctypes.byref(pt)
                ):
                    origin_x = int(pt.x)
                    origin_y = int(pt.y)
            except (
                AttributeError,
                OSError,
                TypeError,
                ValueError,
                ctypes.ArgumentError,
            ):
                pass

        win_local_x = math.floor((x - origin_x) / dpr)
        win_local_y = math.floor((y - origin_y) / dpr)
        tb_origin = titlebar.mapTo(window, QPoint(0, 0))
        tb_pos = QPoint(win_local_x - tb_origin.x(), win_local_y - tb_origin.y())
        if titlebar.isVisibleTo(window) and titlebar.rect().contains(tb_pos):
            region = titlebar.hit_test_region(tb_pos)
            if region == "max_button":
                titlebar.set_maximize_hovered(True)
                return (True, HTMAXBUTTON)
            titlebar.set_maximize_hovered(False)
            if region == "caption":
                return (True, HTCAPTION)
            return (True, HTCLIENT)

        titlebar.set_maximize_hovered(False)
        return None

    if msg_id == WM_NCLBUTTONDOWN:
        if int(msg.wParam) == HTMAXBUTTON:
            return (True, 0)
        return None

    if msg_id == WM_NCLBUTTONUP:
        if int(msg.wParam) == HTMAXBUTTON:
            titlebar.set_maximize_hovered(False)
            toggle_maximize_cb()
            return (True, 0)
        return None

    if msg_id == WM_NCLBUTTONDBLCLK:
        if int(msg.wParam) == HTMAXBUTTON:
            return (True, 0)
        return None

    if msg_id == WM_NCMOUSELEAVE:
        titlebar.set_maximize_hovered(False)
        return None

    return None


def sync_win32_frameless_frame(
    hwnd: int,
    *,
    apply_default_backdrop: bool = True,
    user32: Any = None,
    dwmapi: Any = None,
    platform: str | None = None,
) -> bool:
    """Trigger a Win32 non-client frame recalculation and default dark frame setup."""
    if isinstance(hwnd, bool) or not isinstance(hwnd, int) or hwnd <= 0:
        return False
    resolved_platform = platform if platform is not None else sys.platform
    if resolved_platform != "win32":
        return False

    resolved_user32 = user32 if user32 is not None else _get_user32()
    if resolved_user32 is None:
        return False

    flags = SWP_NOMOVE | SWP_NOSIZE | SWP_NOZORDER | SWP_NOACTIVATE | SWP_FRAMECHANGED
    try:
        ok = resolved_user32.SetWindowPos(
            ctypes.c_void_p(hwnd),
            None,
            ctypes.c_int(0),
            ctypes.c_int(0),
            ctypes.c_int(0),
            ctypes.c_int(0),
            ctypes.c_uint(flags),
        )
    except (AttributeError, OSError, TypeError, ValueError, ctypes.ArgumentError):
        return False

    if apply_default_backdrop and (user32 is None or dwmapi is not None):
        apply_window_backdrop(hwnd, "solid", dwmapi=dwmapi)

    return bool(ok != 0)


__all__ = [
    "FluentTitleBar",
    "HTBOTTOM",
    "HTBOTTOMLEFT",
    "HTBOTTOMRIGHT",
    "HTCAPTION",
    "HTCLIENT",
    "HTLEFT",
    "HTMAXBUTTON",
    "HTRIGHT",
    "HTTOP",
    "HTTOPLEFT",
    "HTTOPRIGHT",
    "HitTestRegion",
    "MONITORINFO",
    "MONITOR_DEFAULTTONEAREST",
    "NCCALCSIZE_PARAMS",
    "POINT",
    "RECT",
    "RESIZE_BORDER_PX",
    "SM_CXFRAME",
    "SM_CXPADDEDBORDER",
    "SM_CYFRAME",
    "SWP_FRAMECHANGED",
    "SWP_NOACTIVATE",
    "SWP_NOMOVE",
    "SWP_NOSIZE",
    "SWP_NOZORDER",
    "TITLEBAR_HEIGHT",
    "WM_NCCALCSIZE",
    "WM_NCHITTEST",
    "WM_NCPAINT",
    "WM_NCLBUTTONDBLCLK",
    "WM_NCLBUTTONDOWN",
    "WM_NCLBUTTONUP",
    "WM_NCMOUSELEAVE",
    "apply_maximized_nc_rect",
    "compute_edge_hit_test",
    "compute_maximized_frame_insets",
    "handle_win32_frameless_native_event",
    "sync_win32_frameless_frame",
]
