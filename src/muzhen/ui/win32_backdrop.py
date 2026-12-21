"""Pure-ctypes Windows 11 DWM Mica/Acrylic backdrop and motion capability helpers."""

from __future__ import annotations

import ctypes
import logging
import os
import sys
from typing import Any, Literal

logger = logging.getLogger(__name__)

BackdropMode = Literal["mica", "mica_alt", "acrylic", "solid"]

VALID_BACKDROP_MODES: tuple[str, ...] = ("mica", "mica_alt", "acrylic", "solid")

MIN_WIN11_BACKDROP_BUILD = 22621

DWMWA_USE_IMMERSIVE_DARK_MODE = 20
DWMWA_WINDOW_CORNER_PREFERENCE = 33
DWMWA_SYSTEMBACKDROP_TYPE = 38

DWMWCP_ROUND = 2

DWMSBT_NONE = 1
DWMSBT_MAINWINDOW = 2
DWMSBT_TRANSIENTWINDOW = 3
DWMSBT_TABBEDWINDOW = 4

SPI_GETCLIENTAREAANIMATION = 0x1042
SM_REMOTESESSION = 0x1000

_PERSONALIZE_KEY_PATH = (
    r"Software\Microsoft\Windows\CurrentVersion\Themes\Personalize"
)

_BACKDROP_TO_DWMSBT: dict[str, int] = {
    "mica": DWMSBT_MAINWINDOW,
    "mica_alt": DWMSBT_TABBEDWINDOW,
    "acrylic": DWMSBT_TRANSIENTWINDOW,
    "solid": DWMSBT_NONE,
}


class MARGINS(ctypes.Structure):
    """Win32 MARGINS structure passed to DwmExtendFrameIntoClientArea."""

    _fields_ = (
        ("cxLeftWidth", ctypes.c_int),
        ("cxRightWidth", ctypes.c_int),
        ("cyTopHeight", ctypes.c_int),
        ("cyBottomHeight", ctypes.c_int),
    )


def _resolve_qpa_platform(qpa_platform: str | None = None) -> str:
    """Return the active Qt QPA platform name in lowercase."""
    if qpa_platform is not None:
        return qpa_platform.strip().lower()
    try:
        from PySide6.QtGui import QGuiApplication

        instance = QGuiApplication.instance()
        if instance is not None:
            platform_name = instance.platformName().strip().lower()
            if platform_name:
                return platform_name
    except (ImportError, AttributeError, RuntimeError):
        pass
    return os.environ.get("QT_QPA_PLATFORM", "").strip().lower()


def _is_os_transparency_enabled() -> bool:
    """Return True when Windows transparency effects are enabled for the user."""
    if sys.platform != "win32":
        return False
    try:
        import winreg

        with winreg.OpenKey(
            winreg.HKEY_CURRENT_USER,
            _PERSONALIZE_KEY_PATH,
        ) as key:
            value, _ = winreg.QueryValueEx(key, "EnableTransparency")
        return bool(int(value) != 0)
    except FileNotFoundError:
        return True
    except (ImportError, OSError, TypeError, ValueError):
        return False


def _is_remote_session() -> bool:
    """Return True when the current process runs inside a Windows RDP session."""
    if sys.platform != "win32":
        return False
    try:
        return bool(
            ctypes.windll.user32.GetSystemMetrics(
                ctypes.c_int(SM_REMOTESESSION)
            )
            != 0
        )
    except (AttributeError, OSError, TypeError, ValueError, ctypes.ArgumentError):
        return False


def _resolve_windows_build(build_number: int | None) -> int:
    """Return the resolved Windows OS build number, or 0 if unavailable."""
    if build_number is not None:
        if isinstance(build_number, bool):
            return 0
        return int(build_number)
    get_windows_version = getattr(sys, "getwindowsversion", None)
    if get_windows_version is None:
        return 0
    try:
        return int(get_windows_version().build)
    except (AttributeError, OSError, TypeError, ValueError):
        return 0


def is_win11_backdrop_supported(
    *,
    platform: str | None = None,
    build_number: int | None = None,
    qpa_platform: str | None = None,
    transparency_enabled: bool | None = None,
    remote_session: bool | None = None,
) -> bool:
    """Return True only when native Windows 11 DWM system backdrops are supported."""
    resolved_platform = platform if platform is not None else sys.platform
    if resolved_platform != "win32":
        return False
    if _resolve_qpa_platform(qpa_platform) == "offscreen":
        return False
    if _resolve_windows_build(build_number) < MIN_WIN11_BACKDROP_BUILD:
        return False
    resolved_remote = (
        remote_session if remote_session is not None else _is_remote_session()
    )
    if resolved_remote:
        return False
    resolved_transparency = (
        transparency_enabled
        if transparency_enabled is not None
        else _is_os_transparency_enabled()
    )
    return bool(resolved_transparency)


def is_os_animations_enabled(
    *,
    platform: str | None = None,
    qpa_platform: str | None = None,
    user32: Any = None,
) -> bool:
    """Return True when OS client-area animations are enabled outside offscreen tests."""
    if _resolve_qpa_platform(qpa_platform) == "offscreen":
        return False
    resolved_platform = platform if platform is not None else sys.platform
    if resolved_platform != "win32" and user32 is None:
        return True
    try:
        resolved_user32 = (
            user32 if user32 is not None else ctypes.windll.user32
        )
        enabled = ctypes.c_int(1)
        ok = resolved_user32.SystemParametersInfoW(
            ctypes.c_uint(SPI_GETCLIENTAREAANIMATION),
            ctypes.c_uint(0),
            ctypes.byref(enabled),
            ctypes.c_uint(0),
        )
        if not ok:
            return False
        return bool(enabled.value != 0)
    except (AttributeError, OSError, TypeError, ValueError, ctypes.ArgumentError):
        return False


def _normalize_backdrop_mode(mode: Any) -> str:
    """Normalize a backdrop mode string, defaulting unknown values to ``solid``."""
    if isinstance(mode, str):
        cleaned = mode.strip().lower()
        if cleaned in _BACKDROP_TO_DWMSBT:
            return cleaned
    return "solid"


def _set_dwm_int_attribute(
    dwmapi: Any, hwnd: int, attribute: int, value: int
) -> int:
    """Invoke DwmSetWindowAttribute with a 64-bit-safe HWND and 32-bit int value."""
    c_value = ctypes.c_int(value)
    hr = dwmapi.DwmSetWindowAttribute(
        ctypes.c_void_p(hwnd),
        ctypes.c_uint(attribute),
        ctypes.byref(c_value),
        ctypes.c_uint(ctypes.sizeof(c_value)),
    )
    return ctypes.c_long(int(hr)).value


def _extend_frame_into_client_area(
    dwmapi: Any,
    hwnd: int,
    left: int,
    right: int,
    top: int,
    bottom: int,
) -> int:
    """Invoke DwmExtendFrameIntoClientArea with a 64-bit-safe HWND and MARGINS."""
    margins = MARGINS(left, right, top, bottom)
    hr = dwmapi.DwmExtendFrameIntoClientArea(
        ctypes.c_void_p(hwnd),
        ctypes.byref(margins),
    )
    return ctypes.c_long(int(hr)).value


def _try_set_dwm_int_attribute(
    dwmapi: Any, hwnd: int, attribute: int, value: int
) -> bool:
    """Best-effort wrapper around _set_dwm_int_attribute."""
    try:
        return _set_dwm_int_attribute(dwmapi, hwnd, attribute, value) == 0
    except (AttributeError, OSError, TypeError, ValueError, ctypes.ArgumentError):
        return False


def _try_extend_frame_into_client_area(
    dwmapi: Any,
    hwnd: int,
    left: int,
    right: int,
    top: int,
    bottom: int,
) -> bool:
    """Best-effort wrapper around _extend_frame_into_client_area."""
    try:
        return (
            _extend_frame_into_client_area(
                dwmapi, hwnd, left, right, top, bottom
            )
            == 0
        )
    except (AttributeError, OSError, TypeError, ValueError, ctypes.ArgumentError):
        return False


def _rollback_backdrop(dwmapi: Any, hwnd: int) -> None:
    """Best-effort reset of extended frame margins and system backdrop type."""
    _try_extend_frame_into_client_area(dwmapi, hwnd, 0, 0, 0, 0)
    _try_set_dwm_int_attribute(
        dwmapi, hwnd, DWMWA_SYSTEMBACKDROP_TYPE, DWMSBT_NONE
    )


def apply_window_backdrop(
    hwnd: int,
    mode: BackdropMode,
    *,
    dwmapi: Any = None,
    supported: bool | None = None,
) -> bool:
    """Apply a Windows 11 DWM backdrop or clean dark fallback to ``hwnd``."""
    if isinstance(hwnd, bool) or not isinstance(hwnd, int) or hwnd <= 0:
        return False

    normalized = _normalize_backdrop_mode(mode)

    if dwmapi is None:
        if sys.platform != "win32":
            return False
        try:
            resolved_dwmapi = ctypes.windll.dwmapi
        except (AttributeError, OSError):
            return False
    else:
        resolved_dwmapi = dwmapi

    is_supported = (
        is_win11_backdrop_supported() if supported is None else bool(supported)
    )

    if normalized == "solid":
        _try_set_dwm_int_attribute(
            resolved_dwmapi, hwnd, DWMWA_USE_IMMERSIVE_DARK_MODE, 1
        )
        if is_supported:
            _try_set_dwm_int_attribute(
                resolved_dwmapi,
                hwnd,
                DWMWA_WINDOW_CORNER_PREFERENCE,
                DWMWCP_ROUND,
            )
            _try_set_dwm_int_attribute(
                resolved_dwmapi,
                hwnd,
                DWMWA_SYSTEMBACKDROP_TYPE,
                DWMSBT_NONE,
            )
            _try_extend_frame_into_client_area(
                resolved_dwmapi, hwnd, 0, 0, 0, 0
            )
        return False

    if not is_supported:
        _try_set_dwm_int_attribute(
            resolved_dwmapi, hwnd, DWMWA_USE_IMMERSIVE_DARK_MODE, 1
        )
        return False

    _try_set_dwm_int_attribute(
        resolved_dwmapi, hwnd, DWMWA_USE_IMMERSIVE_DARK_MODE, 1
    )
    _try_set_dwm_int_attribute(
        resolved_dwmapi,
        hwnd,
        DWMWA_WINDOW_CORNER_PREFERENCE,
        DWMWCP_ROUND,
    )

    try:
        hr_extend = _extend_frame_into_client_area(
            resolved_dwmapi, hwnd, -1, -1, -1, -1
        )
        if hr_extend != 0:
            logger.warning(
                "DwmExtendFrameIntoClientArea failed for mode=%s (hr=0x%08X); falling back to solid dark",
                normalized,
                hr_extend & 0xFFFFFFFF,
            )
            _rollback_backdrop(resolved_dwmapi, hwnd)
            return False

        backdrop_value = _BACKDROP_TO_DWMSBT[normalized]
        hr_backdrop = _set_dwm_int_attribute(
            resolved_dwmapi,
            hwnd,
            DWMWA_SYSTEMBACKDROP_TYPE,
            backdrop_value,
        )
        if hr_backdrop != 0:
            logger.warning(
                "DwmSetWindowAttribute(DWMWA_SYSTEMBACKDROP_TYPE=%d) failed for mode=%s (hr=0x%08X); falling back to solid dark",
                backdrop_value,
                normalized,
                hr_backdrop & 0xFFFFFFFF,
            )
            _rollback_backdrop(resolved_dwmapi, hwnd)
            return False
    except (
        AttributeError,
        OSError,
        TypeError,
        ValueError,
        ctypes.ArgumentError,
    ) as exc:
        logger.warning(
            "Windows DWM backdrop '%s' failed with %s; falling back to solid dark",
            normalized,
            exc,
        )
        _rollback_backdrop(resolved_dwmapi, hwnd)
        return False

    return True


__all__ = [
    "BackdropMode",
    "DWMSBT_MAINWINDOW",
    "DWMSBT_NONE",
    "DWMSBT_TABBEDWINDOW",
    "DWMSBT_TRANSIENTWINDOW",
    "DWMWA_SYSTEMBACKDROP_TYPE",
    "DWMWA_USE_IMMERSIVE_DARK_MODE",
    "DWMWA_WINDOW_CORNER_PREFERENCE",
    "DWMWCP_ROUND",
    "MARGINS",
    "MIN_WIN11_BACKDROP_BUILD",
    "SM_REMOTESESSION",
    "SPI_GETCLIENTAREAANIMATION",
    "VALID_BACKDROP_MODES",
    "apply_window_backdrop",
    "is_os_animations_enabled",
    "is_win11_backdrop_supported",
]
