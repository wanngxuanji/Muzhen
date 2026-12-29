"""Unit tests for unified AppSettingsStore persistence and migration."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pytest

from muzhen.core import paths as runtime_paths
from muzhen.core import settings as settings_mod
from muzhen.core.settings import (
    VALID_BACKDROP_MODES,
    VALID_EXPORT_FORMATS,
    VALID_LANGUAGE_PREFS,
    VALID_OCR_MODELS,
    VALID_OUTPUT_MODES,
    VALID_RENDER_PROVIDERS,
    AppSettings,
    AppSettingsStore,
)
from muzhen.core.updater import UpdatePrefsStore


def test_app_settings_store_migrates_legacy_update_prefs_json(tmp_path: Path) -> None:
    legacy_path = tmp_path / "update_prefs.json"
    legacy_payload = {
        "skipped_version": "v2.2.0",
        "language": "vi",
        "discord_rpc_enabled": False,
        "discord_rpc_hide_filename": False,
        "discord_rpc_show_github_button": False,
        "future_flag": "preserve_me",
    }
    legacy_raw = json.dumps(legacy_payload, ensure_ascii=False, indent=2).encode("utf-8")
    legacy_path.write_bytes(legacy_raw)

    settings_path = tmp_path / "settings.json"
    store = AppSettingsStore(settings_path)

    loaded = store.load()
    assert loaded.skipped_version == "v2.2.0"
    assert loaded.language == "vi"
    assert loaded.discord_rpc_enabled is False
    assert loaded.discord_rpc_hide_filename is False
    assert loaded.discord_rpc_show_github_button is False
    assert loaded.backdrop_mode == "mica"
    assert loaded.muted is False
    assert loaded.completion_sound_enabled is True
    assert store.is_version_skipped("2.2.0") is True
    assert store.is_version_skipped("V2.2.0") is True
    assert store.is_version_skipped("v2.3.0") is False
    assert not settings_path.exists()
    assert legacy_path.read_bytes() == legacy_raw

    updated = store.update(backdrop_mode="acrylic", muted=True)
    assert settings_path.exists()
    assert legacy_path.read_bytes() == legacy_raw
    assert updated.skipped_version == "v2.2.0"
    assert updated.language == "vi"
    assert updated.discord_rpc_enabled is False
    assert updated.discord_rpc_hide_filename is False
    assert updated.discord_rpc_show_github_button is False
    assert updated.backdrop_mode == "acrylic"
    assert updated.muted is True

    written_raw = json.loads(settings_path.read_text(encoding="utf-8"))
    assert written_raw["skipped_version"] == "v2.2.0"
    assert written_raw["language"] == "vi"
    assert written_raw["discord_rpc_enabled"] is False
    assert written_raw["discord_rpc_hide_filename"] is False
    assert written_raw["discord_rpc_show_github_button"] is False
    assert written_raw["backdrop_mode"] == "acrylic"
    assert written_raw["muted"] is True
    assert written_raw["future_flag"] == "preserve_me"

    legacy_path.write_text(json.dumps({"language": "zh"}), encoding="utf-8")
    reloaded = AppSettingsStore(settings_path).load()
    assert reloaded.language == "vi"
    assert reloaded.backdrop_mode == "acrylic"
    assert reloaded.muted is True

    corrupt_dir = tmp_path / "corrupt_legacy"
    corrupt_dir.mkdir()
    corrupt_legacy = corrupt_dir / "update_prefs.json"
    corrupt_legacy_raw = b"{broken legacy"
    corrupt_legacy.write_bytes(corrupt_legacy_raw)
    corrupt_store = AppSettingsStore(corrupt_dir / "settings.json")
    assert corrupt_store.load() == AppSettings()
    corrupt_store.update(muted=True)
    assert corrupt_store.load().muted is True
    assert corrupt_legacy.read_bytes() == corrupt_legacy_raw
    assert not (corrupt_dir / "settings.json.corrupt").exists()

    empty_dir = tmp_path / "empty_existing"
    empty_dir.mkdir()
    (empty_dir / "update_prefs.json").write_text(json.dumps({"language": "zh"}), encoding="utf-8")
    (empty_dir / "settings.json").write_text("   ", encoding="utf-8")
    empty_store = AppSettingsStore(empty_dir / "settings.json")
    assert empty_store.load().language == "auto"


def test_app_settings_store_update_coalesces_multiple_fields_into_one_atomic_write(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings_path = tmp_path / "cfg" / "settings.json"
    store = AppSettingsStore(settings_path)

    write_calls: list[tuple[Path, str]] = []
    real_write_text_atomic = settings_mod.write_text_atomic

    def _spy_write_text_atomic(
        path: Path,
        content: str,
        *,
        encoding: str = "utf-8",
        newline: str = "\n",
    ) -> None:
        write_calls.append((Path(path), content))
        real_write_text_atomic(path, content, encoding=encoding, newline=newline)

    monkeypatch.setattr(settings_mod, "write_text_atomic", _spy_write_text_atomic)

    returned = store.update(
        discord_rpc_enabled=False,
        discord_rpc_hide_filename=False,
        discord_rpc_show_github_button=False,
        ocr_model="fast",
        conf_threshold=0.90,
        splitter_sizes=[320, 680],
    )

    assert len(write_calls) == 1
    assert write_calls[0][0] == settings_path
    assert returned.discord_rpc_enabled is False
    assert returned.discord_rpc_hide_filename is False
    assert returned.discord_rpc_show_github_button is False
    assert returned.ocr_model == "fast"
    assert returned.conf_threshold == pytest.approx(0.90)
    assert returned.splitter_sizes == [320, 680]

    reloaded = AppSettingsStore(settings_path).load()
    assert reloaded == returned

    reloaded.splitter_sizes.append(999)
    fresh = AppSettingsStore(settings_path).load()
    assert fresh.splitter_sizes == [320, 680]


def test_app_settings_store_validates_and_clamps_invalid_values(tmp_path: Path) -> None:
    assert VALID_LANGUAGE_PREFS == ("auto", "en", "vi", "zh")
    assert VALID_RENDER_PROVIDERS == ("directml", "cpu")
    assert VALID_OCR_MODELS == ("accurate", "fast")
    assert VALID_EXPORT_FORMATS == ("ass", "srt", "vtt", "txt")
    assert VALID_OUTPUT_MODES == ("same", "custom")
    assert VALID_BACKDROP_MODES == ("mica", "mica_alt", "acrylic", "solid")

    settings_path = tmp_path / "settings.json"
    store = AppSettingsStore(settings_path)

    with pytest.raises(ValueError, match="nonexistent"):
        store.update(nonexistent=1)
    assert not settings_path.exists()

    settings_path.write_text(
        json.dumps(
            {
                "skipped_version": "   ",
                "language": "fr",
                "discord_rpc_enabled": "yes",
                "discord_rpc_hide_filename": 0,
                "discord_rpc_show_github_button": None,
                "render_provider": "cuda",
                "ocr_model": "turbo",
                "conf_threshold": -0.5,
                "export_formats": [],
                "output_mode": "invalid",
                "custom_output_dir": 123,
                "muted": "true",
                "completion_sound_enabled": "no",
                "backdrop_mode": "glass",
                "window_geometry_b64": 999,
                "splitter_sizes": [260, -10, 0, "x", True, False, 440],
                "settings_visible": 0,
            }
        ),
        encoding="utf-8",
    )

    loaded = store.load()
    assert loaded.skipped_version is None
    assert loaded.language == "auto"
    assert loaded.discord_rpc_enabled is True
    assert loaded.discord_rpc_hide_filename is True
    assert loaded.discord_rpc_show_github_button is True
    assert loaded.render_provider is None
    assert loaded.ocr_model == "accurate"
    assert loaded.conf_threshold == 0.0
    assert loaded.export_formats == ("ass", "srt")
    assert loaded.output_mode == "same"
    assert loaded.custom_output_dir == ""
    assert loaded.muted is False
    assert loaded.completion_sound_enabled is True
    assert loaded.backdrop_mode == "mica"
    assert loaded.window_geometry_b64 == ""
    assert loaded.splitter_sizes == [260, 440]
    assert loaded.settings_visible is True

    assert store.update(conf_threshold=1.8).conf_threshold == 1.0
    assert store.update(conf_threshold=-0.5).conf_threshold == 0.0
    assert store.update(conf_threshold=float("nan")).conf_threshold == pytest.approx(0.85)
    assert store.update(conf_threshold=float("inf")).conf_threshold == pytest.approx(0.85)
    assert store.update(conf_threshold="bad").conf_threshold == pytest.approx(0.85)
    assert store.update(conf_threshold=True).conf_threshold == pytest.approx(0.85)

    assert store.update(export_formats=[".VTT", "srt", "srt", "invalid"]).export_formats == (
        "vtt",
        "srt",
    )
    assert store.update(export_formats=["invalid"]).export_formats == ("ass", "srt")
    assert store.update(export_formats="srt").export_formats == ("ass", "srt")

    normalized = store.update(
        backdrop_mode="  MICA_ALT ",
        ocr_model="  FAST ",
        render_provider="  DirectML ",
        output_mode="  CUSTOM ",
        custom_output_dir="  D:/subs  ",
        window_geometry_b64="  YWJj  ",
        language="  ZH ",
        splitter_sizes=[260, -10, "x", True, 440],
        settings_visible=False,
        completion_sound_enabled=False,
    )
    assert normalized.backdrop_mode == "mica_alt"
    assert normalized.ocr_model == "fast"
    assert normalized.render_provider == "directml"
    assert normalized.output_mode == "custom"
    assert normalized.custom_output_dir == "D:/subs"
    assert normalized.window_geometry_b64 == "YWJj"
    assert normalized.language == "zh"
    assert normalized.splitter_sizes == [260, 440]
    assert normalized.settings_visible is False
    assert normalized.completion_sound_enabled is False

    assert store.update(backdrop_mode="glass").backdrop_mode == "mica"
    assert store.update(ocr_model="bad").ocr_model == "accurate"
    assert store.update(render_provider="vulkan").render_provider is None
    assert store.update(output_mode="bad").output_mode == "same"
    assert store.update(splitter_sizes="not-a-list").splitter_sizes == []


def test_app_settings_store_backs_up_corrupt_json_instead_of_silent_wipe(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings_path = tmp_path / "prefs" / "settings.json"
    settings_path.parent.mkdir(parents=True, exist_ok=True)
    backup_path = settings_path.with_name("settings.json.corrupt")
    store = AppSettingsStore(settings_path)

    for corrupt_raw in (b"{corrupt json bytes", b'["not", "a", "dict"]', b"\xff\xfe"):
        if backup_path.exists():
            backup_path.unlink()
        settings_path.write_bytes(corrupt_raw)
        assert store.load() == AppSettings()
        store.update(language="vi")
        assert backup_path.exists()
        assert backup_path.read_bytes() == corrupt_raw
        assert store.load().language == "vi"

    store.update(language="vi", skipped_version="v2.1.0", discord_rpc_enabled=False)

    orig_read_bytes = Path.read_bytes

    def _failing_read_bytes(self: Path) -> bytes:
        if self == settings_path:
            raise PermissionError("transient lock")
        return orig_read_bytes(self)

    monkeypatch.setattr(Path, "read_bytes", _failing_read_bytes)
    assert store.load() == AppSettings()
    with pytest.raises(PermissionError):
        store.update(language="zh")

    monkeypatch.setattr(Path, "read_bytes", orig_read_bytes)
    preserved = store.load()
    assert preserved.language == "vi"
    assert preserved.skipped_version == "v2.1.0"
    assert preserved.discord_rpc_enabled is False

    def _failing_replace(src: Any, dst: Any) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(os, "replace", _failing_replace)
    with pytest.raises(OSError, match="disk full"):
        store.update(language="en")

    assert list(settings_path.parent.glob("*.tmp")) == []
    assert store.load().language == "vi"
    assert store.load().skipped_version == "v2.1.0"
    assert store.load().discord_rpc_enabled is False


def test_app_settings_store_default_path_is_lazy_and_update_prefs_is_subclass(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data_dir = tmp_path / "lazy_appdata"
    monkeypatch.setenv("MUZHEN_DATA_DIR", str(data_dir))

    default_settings_store = AppSettingsStore()
    assert default_settings_store.path == runtime_paths.get_app_data_dir(create=False) / "settings.json"
    assert not data_dir.exists()

    default_prefs_store = UpdatePrefsStore()
    assert default_prefs_store.path == runtime_paths.get_app_data_dir(create=False) / "update_prefs.json"
    assert not data_dir.exists()

    assert issubclass(UpdatePrefsStore, AppSettingsStore)

    scoped = AppSettingsStore(tmp_path / "convenience" / "settings.json")
    assert scoped.get_language() == "auto"
    assert scoped.get_skipped_version() is None
    assert scoped.get_discord_rpc_enabled() is True
    assert scoped.get_discord_rpc_hide_filename() is True
    assert scoped.get_discord_rpc_show_github_button() is True

    scoped.set_language("zh")
    scoped.set_skipped_version("v2.3.0")
    scoped.set_discord_rpc_enabled(False)
    scoped.set_discord_rpc_hide_filename(False)
    scoped.set_discord_rpc_show_github_button(False)

    assert scoped.get_language() == "zh"
    assert scoped.get_skipped_version() == "v2.3.0"
    assert scoped.is_version_skipped("2.3.0") is True
    assert scoped.get_discord_rpc_enabled() is False
    assert scoped.get_discord_rpc_hide_filename() is False
    assert scoped.get_discord_rpc_show_github_button() is False
