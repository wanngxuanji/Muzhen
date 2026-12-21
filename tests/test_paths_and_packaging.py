from __future__ import annotations

from pathlib import Path
import sys

import pytest


def test_get_ui_assets_dir_resolves_dev_and_frozen_meipass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from muzhen.core import paths
    from muzhen.ui.theme import build_studio_dark_qss

    monkeypatch.delattr(sys, "frozen", raising=False)
    monkeypatch.delattr(sys, "_MEIPASS", raising=False)

    assert paths.is_frozen() is False
    dev_dir = paths.get_ui_assets_dir()
    assert dev_dir.is_dir()
    for asset_name in (
        "muzhen.ico",
        "muzhen_icon.png",
        "chevron_down.svg",
        "chevron_up.svg",
        "check.svg",
    ):
        assert (dev_dir / asset_name).is_file()

    frozen_assets = tmp_path / "muzhen" / "ui" / "assets"
    frozen_assets.mkdir(parents=True)
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(tmp_path), raising=False)

    assert paths.is_frozen() is True
    assert paths.get_ui_assets_dir() == frozen_assets

    frozen_qss = build_studio_dark_qss()
    assert (frozen_assets / "chevron_down.svg").as_posix() in frozen_qss
    assert (frozen_assets / "chevron_up.svg").as_posix() in frozen_qss
    assert (frozen_assets / "check.svg").as_posix() in frozen_qss

    monkeypatch.delattr(sys, "_MEIPASS", raising=False)
    assert paths.get_ui_assets_dir() == dev_dir


def test_get_app_data_dir_env_override_localappdata_and_home_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from muzhen.core import paths

    custom_dir = tmp_path / "custom_data"
    monkeypatch.setenv("MUZHEN_DATA_DIR", str(custom_dir))
    assert paths.get_app_data_dir() == custom_dir
    assert custom_dir.is_dir()

    monkeypatch.delenv("MUZHEN_DATA_DIR", raising=False)
    local_dir = tmp_path / "local_appdata"
    monkeypatch.setenv("LOCALAPPDATA", str(local_dir))
    assert paths.get_app_data_dir() == local_dir / "Muzhen"
    assert (local_dir / "Muzhen").is_dir()

    monkeypatch.delenv("LOCALAPPDATA", raising=False)
    assert paths.get_app_data_dir(create=False) == Path.home() / ".muzhen"


def test_get_models_dir_portable_beside_exe_fallback_and_env_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from muzhen.core import paths

    monkeypatch.delenv("MUZHEN_MODELS_DIR", raising=False)
    monkeypatch.delenv("MUZHEN_DATA_DIR", raising=False)
    monkeypatch.delattr(sys, "frozen", raising=False)
    assert paths.get_models_dir() is None

    env_dir = tmp_path / "override_models"
    monkeypatch.setenv("MUZHEN_MODELS_DIR", str(env_dir))
    assert paths.get_models_dir() == env_dir
    assert env_dir.is_dir()

    monkeypatch.delenv("MUZHEN_MODELS_DIR", raising=False)
    exe_dir = tmp_path / "portable_dist"
    exe_dir.mkdir()
    fake_exe = exe_dir / "Muzhen.exe"
    fake_exe.write_bytes(b"")
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(fake_exe))

    portable_models = paths.get_models_dir()
    assert portable_models == exe_dir / "models"
    assert portable_models.is_dir()
    assert list(portable_models.iterdir()) == []

    readonly_exe_dir = tmp_path / "program_files_app"
    readonly_exe_dir.mkdir()
    readonly_exe = readonly_exe_dir / "Muzhen.exe"
    readonly_exe.write_bytes(b"")
    local_appdata = tmp_path / "local_appdata"
    monkeypatch.setattr(sys, "executable", str(readonly_exe))
    monkeypatch.setenv("LOCALAPPDATA", str(local_appdata))

    orig_write_bytes = Path.write_bytes

    def deny_program_files_write(self: Path, data: bytes) -> int:
        if readonly_exe_dir in self.parents:
            raise PermissionError("Access is denied")
        return orig_write_bytes(self, data)

    monkeypatch.setattr(Path, "write_bytes", deny_program_files_write)

    fallback_models = paths.get_models_dir()
    assert fallback_models == local_appdata / "Muzhen" / "models"
    assert fallback_models.is_dir()


def test_ocr_params_include_model_root_dir_when_models_dir_resolved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import rapidocr
    from muzhen.core import ocr_engine, paths

    monkeypatch.setattr(paths, "get_models_dir", lambda: None)
    dev_rec = ocr_engine._build_rapidocr_params("accurate", use_dml=False)
    dev_det = ocr_engine._build_det_mobile_params(use_dml=False)
    assert "Global.model_root_dir" not in dev_rec
    assert "Det.model_root_dir" not in dev_rec
    assert "Rec.model_root_dir" not in dev_rec
    assert "Global.model_root_dir" not in dev_det
    assert "Det.model_root_dir" not in dev_det
    assert "Rec.model_root_dir" not in dev_det

    custom_models = tmp_path / "portable_models"
    monkeypatch.setattr(paths, "get_models_dir", lambda: custom_models)

    frozen_rec = ocr_engine._build_rapidocr_params("accurate", use_dml=False)
    assert frozen_rec["Global.model_root_dir"] == str(custom_models)
    assert frozen_rec["Det.model_root_dir"] == str(custom_models)
    assert frozen_rec["Rec.model_root_dir"] == str(custom_models)

    frozen_fast = ocr_engine._build_rapidocr_params("fast", use_dml=True)
    assert frozen_fast["Global.model_root_dir"] == str(custom_models)
    assert frozen_fast["Det.model_root_dir"] == str(custom_models)
    assert frozen_fast["Rec.model_root_dir"] == str(custom_models)

    frozen_det = ocr_engine._build_det_mobile_params(use_dml=False)
    assert frozen_det["Global.model_root_dir"] == str(custom_models)
    assert frozen_det["Det.model_root_dir"] == str(custom_models)
    assert "Rec.model_root_dir" not in frozen_det

    engine_instance = rapidocr.RapidOCR(params=frozen_rec)
    assert Path(engine_instance.cfg.Global.model_root_dir) == custom_models
    assert Path(engine_instance.cfg.Det.model_root_dir) == custom_models
    assert Path(engine_instance.cfg.Rec.model_root_dir) == custom_models


def test_app_smoke_test_flag_boots_and_exits_zero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from PySide6.QtWidgets import QApplication
    import muzhen.app as app_mod

    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "smoke_appdata"))
    monkeypatch.delenv("MUZHEN_MODELS_DIR", raising=False)
    monkeypatch.delenv("MUZHEN_DATA_DIR", raising=False)

    def fail_if_exec_called(_self: QApplication) -> int:
        raise AssertionError("QApplication.exec must not be called in --smoke-test mode")

    monkeypatch.setattr(QApplication, "exec", fail_if_exec_called)

    rc = app_mod.main(["--smoke-test"])
    assert rc == 0

    app = QApplication.instance()
    assert isinstance(app, QApplication)
    assert len(app.styleSheet().strip()) > 200


def test_pytest_isolates_app_data_dir_from_host_localappdata() -> None:
    from muzhen.core import paths

    data_dir = paths.get_app_data_dir(create=False)
    assert "muzhen_test_appdata" in str(data_dir).lower()


def test_package_version_parity_across_pyproject_init_and_discord_rpc() -> None:
    import tomllib
    import muzhen
    from muzhen.core.discord_rpc import DiscordRpcClient, PresenceState, build_activity_payload

    repo_root = Path(__file__).resolve().parent.parent
    pyproject_data = tomllib.loads((repo_root / "pyproject.toml").read_text(encoding="utf-8"))
    pyproject_version = pyproject_data["project"]["version"]

    assert muzhen.__version__ == pyproject_version
    client = DiscordRpcClient(transport_factory=lambda: None)
    assert client._app_version == pyproject_version
    payload = build_activity_payload(PresenceState())
    assert payload["assets"]["large_text"] == f"Muzhen v{pyproject_version}"


def test_smoke_test_verifies_rapidocr_imports_and_skips_discord_rpc(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import importlib
    from types import SimpleNamespace
    from PySide6.QtWidgets import QApplication
    import muzhen.app as app_mod

    monkeypatch.setenv("MUZHEN_DATA_DIR", str(tmp_path / "smoke_data"))
    monkeypatch.delenv("MUZHEN_MODELS_DIR", raising=False)

    def fail_if_exec_called(_self: QApplication) -> int:
        raise AssertionError("QApplication.exec must not be called in --smoke-test mode")

    monkeypatch.setattr(QApplication, "exec", fail_if_exec_called)

    init_kwargs: list[dict[str, object]] = []
    real_main_window = app_mod.MainWindow

    class _SpyMainWindow(real_main_window):
        def __init__(self, *args, **kwargs) -> None:
            init_kwargs.append(dict(kwargs))
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(app_mod, "MainWindow", _SpyMainWindow)

    imported_modules: list[str] = []
    real_import_module = importlib.import_module

    def tracking_import(name: str, package: str | None = None):
        imported_modules.append(name)
        return real_import_module(name, package)

    monkeypatch.setattr(importlib, "import_module", tracking_import)

    rc = app_mod.main(["--smoke-test"])
    assert rc == 0
    assert len(init_kwargs) == 1
    assert init_kwargs[0].get("auto_check_updates") is False
    assert init_kwargs[0].get("enable_discord_rpc") is False
    for required_mod in (
        "rapidocr",
        "omegaconf",
        "yaml",
        "pyclipper",
        "shapely",
        "colorlog",
        "PySide6.QtMultimedia",
    ):
        assert required_mod in imported_modules

    def missing_pyclipper_import(name: str, package: str | None = None):
        if name == "pyclipper":
            raise ModuleNotFoundError("No module named 'pyclipper'")
        return real_import_module(name, package)

    monkeypatch.setattr(importlib, "import_module", missing_pyclipper_import)
    capsys.readouterr()
    rc_missing_mod = app_mod.main(["--smoke-test"])
    err_missing_mod = capsys.readouterr().err
    assert rc_missing_mod == 1
    assert "pyclipper" in err_missing_mod

    fake_rapidocr_dir = tmp_path / "fake_rapidocr"
    fake_rapidocr_dir.mkdir()
    fake_init = fake_rapidocr_dir / "__init__.py"
    fake_init.write_text("", encoding="utf-8")
    (fake_rapidocr_dir / "default_models.yaml").write_text("", encoding="utf-8")

    def fake_rapidocr_import(name: str, package: str | None = None):
        if name == "rapidocr":
            return SimpleNamespace(__file__=str(fake_init))
        return real_import_module(name, package)

    monkeypatch.setattr(importlib, "import_module", fake_rapidocr_import)
    rc_missing_cfg = app_mod.main(["--smoke-test"])
    err_missing_cfg = capsys.readouterr().err
    assert rc_missing_cfg == 1
    assert "config.yaml" in err_missing_cfg

    (fake_rapidocr_dir / "config.yaml").write_text("", encoding="utf-8")
    (fake_rapidocr_dir / "default_models.yaml").unlink()
    rc_missing_default = app_mod.main(["--smoke-test"])
    err_missing_default = capsys.readouterr().err
    assert rc_missing_default == 1
    assert "default_models.yaml" in err_missing_default


def test_startup_crash_writes_crash_log_and_returns_nonzero_in_smoke_test(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import muzhen.app as app_mod

    crash_data_dir = tmp_path / "crash_data"
    monkeypatch.setenv("MUZHEN_DATA_DIR", str(crash_data_dir))
    monkeypatch.delenv("MUZHEN_MODELS_DIR", raising=False)

    def fail_window(*_args, **_kwargs):
        raise RuntimeError("injected smoke startup crash")

    monkeypatch.setattr(app_mod, "MainWindow", fail_window)

    rc = app_mod.main(["--smoke-test"])
    err_text = capsys.readouterr().err

    assert rc == 1
    assert "Traceback" in err_text
    assert "injected smoke startup crash" in err_text
    crash_log = crash_data_dir / "crash.log"
    assert crash_log.is_file()
    log_text = crash_log.read_text(encoding="utf-8")
    assert "Muzhen startup crash" in log_text
    assert "injected smoke startup crash" in log_text
