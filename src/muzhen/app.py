from __future__ import annotations

import ctypes
from datetime import datetime
import importlib
import os
from pathlib import Path
import sys
import traceback

from PySide6.QtGui import QIcon
from PySide6.QtWidgets import QApplication, QMessageBox

from muzhen.core import paths as runtime_paths
from muzhen.ui.main_window import MainWindow
from muzhen.ui.theme import apply_studio_theme

_SMOKE_TEST_REQUIRED_MODULES: tuple[str, ...] = (
    "rapidocr",
    "omegaconf",
    "yaml",
    "pyclipper",
    "shapely",
    "colorlog",
    "cv2",
    "PySide6.QtMultimedia",
)
_SMOKE_TEST_RAPIDOCR_CONFIGS: tuple[str, ...] = (
    "default_models.yaml",
    "config.yaml",
)


def _verify_smoke_test_runtime() -> None:
    rapidocr_mod = None
    cv2_mod = None
    qt_multimedia_mod = None
    for mod_name in _SMOKE_TEST_REQUIRED_MODULES:
        mod = importlib.import_module(mod_name)
        if mod_name == "rapidocr":
            rapidocr_mod = mod
        elif mod_name == "cv2":
            cv2_mod = mod
        elif mod_name == "PySide6.QtMultimedia":
            qt_multimedia_mod = mod
    rapidocr_file = getattr(rapidocr_mod, "__file__", None)
    if not isinstance(rapidocr_file, str) or not rapidocr_file.strip():
        raise RuntimeError("RapidOCR module path (__file__) could not be resolved")
    rapidocr_dir = Path(rapidocr_file).resolve().parent
    for cfg_name in _SMOKE_TEST_RAPIDOCR_CONFIGS:
        cfg_path = rapidocr_dir / cfg_name
        if not cfg_path.is_file():
            raise RuntimeError(f"RapidOCR config file not found: {cfg_path}")

    np_mod = importlib.import_module("numpy")
    probe_img = np_mod.zeros((4, 4, 3), dtype=np_mod.uint8)
    ok, encoded = cv2_mod.imencode(".png", probe_img)
    if not ok or encoded is None or len(encoded) == 0:
        raise RuntimeError("cv2.imencode('.png', ...) failed in smoke-test runtime")
    if hasattr(cv2_mod, "resize"):
        resized = cv2_mod.resize(probe_img, (8, 8))
        if tuple(getattr(resized, "shape", ()))[:2] != (8, 8):
            raise RuntimeError("cv2.resize() produced unexpected output shape in smoke-test runtime")

    for attr_name in ("QAudioFormat", "QAudioSink", "QMediaDevices"):
        if not hasattr(qt_multimedia_mod, attr_name):
            raise RuntimeError(f"PySide6.QtMultimedia missing required symbol: {attr_name}")
    audio_outputs = qt_multimedia_mod.QMediaDevices.audioOutputs()
    if not isinstance(audio_outputs, list):
        raise RuntimeError("QMediaDevices.audioOutputs() did not return a list")


def _crash_log_path() -> Path:
    return runtime_paths.get_app_data_dir() / "crash.log"


def _write_startup_crash_log(tb_text: str) -> Path | None:
    log_path = _crash_log_path()
    try:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(f"=== Muzhen startup crash ({timestamp}) ===\n{tb_text}\n")
        return log_path
    except Exception:
        return None


def _set_windows_app_id() -> None:
    if sys.platform != "win32":
        return
    try:
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("Muzhen.Desktop.App")
    except Exception:
        pass


def load_app_icon() -> QIcon:
    icon_path = runtime_paths.get_ui_assets_dir() / "muzhen.ico"
    if icon_path.is_file():
        return QIcon(str(icon_path))
    return QIcon()


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    smoke_test = "--smoke-test" in args
    app: QApplication | None = None
    try:
        if smoke_test:
            os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        _set_windows_app_id()
        existing = QApplication.instance()
        if isinstance(existing, QApplication):
            app = existing
        else:
            qt_argv = [sys.argv[0], *args] if argv is not None else sys.argv
            app = QApplication(qt_argv)
        app.setApplicationName("Muzhen")
        app.setOrganizationName("Muzhen")
        apply_studio_theme(app)

        icon = load_app_icon()
        if not icon.isNull():
            app.setWindowIcon(icon)

        if smoke_test:
            _verify_smoke_test_runtime()
            assets_dir = runtime_paths.get_ui_assets_dir()
            if not assets_dir.is_dir():
                raise RuntimeError(f"UI assets directory not found: {assets_dir}")
            runtime_paths.get_models_dir()
            window = MainWindow(auto_check_updates=False, enable_discord_rpc=False)
            if not icon.isNull():
                window.setWindowIcon(icon)
            if not app.styleSheet().strip():
                raise RuntimeError("Application stylesheet is empty")
            window.close()
            return 0

        window = MainWindow()
        if not icon.isNull():
            window.setWindowIcon(icon)
        window.show()
        return app.exec()
    except Exception as exc:
        tb_text = traceback.format_exc()
        log_path = _write_startup_crash_log(tb_text)
        if smoke_test:
            sys.stderr.write(tb_text)
            return 1
        try:
            if app is None:
                existing = QApplication.instance()
                app = existing if isinstance(existing, QApplication) else QApplication(sys.argv)
            if log_path is not None:
                body = (
                    "Muzhen encountered an unexpected startup error.\n\n"
                    f"Details were saved to:\n{log_path}\n\n{exc}"
                )
            else:
                body = f"Muzhen encountered an unexpected startup error.\n\n{exc}"
            QMessageBox.critical(
                None,
                "Muzhen — Startup Error",
                body,
            )
        except Exception:
            pass
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
