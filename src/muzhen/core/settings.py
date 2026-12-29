"""Unified application settings storage with legacy preference migration."""

from __future__ import annotations

from dataclasses import dataclass, field, fields
import json
import logging
import math
from pathlib import Path
from typing import Any

from muzhen.core import paths as runtime_paths
from muzhen.core.fs_utils import write_bytes_atomic, write_text_atomic

logger = logging.getLogger(__name__)

VALID_LANGUAGE_PREFS: tuple[str, ...] = ("auto", "en", "vi", "zh")
VALID_RENDER_PROVIDERS: tuple[str, ...] = ("directml", "cpu")
VALID_OCR_MODELS: tuple[str, ...] = ("accurate", "fast")
VALID_EXPORT_FORMATS: tuple[str, ...] = ("ass", "srt", "vtt", "txt")
VALID_OUTPUT_MODES: tuple[str, ...] = ("same", "custom")
VALID_BACKDROP_MODES: tuple[str, ...] = ("mica", "mica_alt", "acrylic", "solid")

_DEFAULT_CONF_THRESHOLD = 0.85
_DEFAULT_EXPORT_FORMATS: tuple[str, ...] = ("ass", "srt")


@dataclass(slots=True)
class AppSettings:
    """Persistent application configuration loaded from ``settings.json``."""

    skipped_version: str | None = None
    language: str = "auto"
    discord_rpc_enabled: bool = True
    discord_rpc_hide_filename: bool = True
    discord_rpc_show_github_button: bool = True
    render_provider: str | None = None
    ocr_model: str = "accurate"
    conf_threshold: float = _DEFAULT_CONF_THRESHOLD
    export_formats: tuple[str, ...] = _DEFAULT_EXPORT_FORMATS
    output_mode: str = "same"
    custom_output_dir: str = ""
    muted: bool = False
    completion_sound_enabled: bool = True
    backdrop_mode: str = "mica"
    window_geometry_b64: str = ""
    splitter_sizes: list[int] = field(default_factory=list)
    settings_visible: bool = True


_APP_SETTINGS_FIELD_NAMES: frozenset[str] = frozenset(f.name for f in fields(AppSettings))


def _normalize_version_tag(version: str) -> str:
    cleaned = version.strip()
    if cleaned[:1] in ("v", "V"):
        return cleaned[1:]
    return cleaned


def _sanitize_optional_str(value: Any) -> str | None:
    if isinstance(value, str):
        cleaned = value.strip()
        if cleaned:
            return cleaned
    return None


def _sanitize_str(value: Any) -> str:
    if isinstance(value, str):
        return value.strip()
    return ""


def _sanitize_enum(value: Any, valid: tuple[str, ...], default: str) -> str:
    if isinstance(value, str):
        cleaned = value.strip().lower()
        if cleaned in valid:
            return cleaned
    return default


def _sanitize_optional_enum(value: Any, valid: tuple[str, ...]) -> str | None:
    if isinstance(value, str):
        cleaned = value.strip().lower()
        if cleaned in valid:
            return cleaned
    return None


def _sanitize_bool(value: Any, default: bool) -> bool:
    return value if isinstance(value, bool) else default


def _sanitize_conf_threshold(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return _DEFAULT_CONF_THRESHOLD
    parsed = float(value)
    if not math.isfinite(parsed):
        return _DEFAULT_CONF_THRESHOLD
    return min(1.0, max(0.0, parsed))


def _sanitize_export_formats(value: Any) -> tuple[str, ...]:
    if isinstance(value, (list, tuple)):
        normalized: list[str] = []
        seen: set[str] = set()
        for item in value:
            if not isinstance(item, str):
                continue
            cleaned = item.strip().lower().lstrip(".")
            if cleaned in VALID_EXPORT_FORMATS and cleaned not in seen:
                seen.add(cleaned)
                normalized.append(cleaned)
        if normalized:
            return tuple(normalized)
    return _DEFAULT_EXPORT_FORMATS


def _sanitize_splitter_sizes(value: Any) -> list[int]:
    if not isinstance(value, (list, tuple)):
        return []
    result: list[int] = []
    for item in value:
        if isinstance(item, int) and not isinstance(item, bool) and item > 0:
            result.append(item)
    return result


def _normalize_field_for_storage(key: str, value: Any) -> Any:
    if key == "skipped_version":
        return _sanitize_optional_str(value)
    if key == "language":
        return _sanitize_enum(value, VALID_LANGUAGE_PREFS, "auto")
    if key in (
        "discord_rpc_enabled",
        "discord_rpc_hide_filename",
        "discord_rpc_show_github_button",
        "settings_visible",
        "completion_sound_enabled",
    ):
        return _sanitize_bool(value, True)
    if key == "muted":
        return _sanitize_bool(value, False)
    if key == "render_provider":
        return _sanitize_optional_enum(value, VALID_RENDER_PROVIDERS)
    if key == "ocr_model":
        return _sanitize_enum(value, VALID_OCR_MODELS, "accurate")
    if key == "conf_threshold":
        return _sanitize_conf_threshold(value)
    if key == "export_formats":
        return list(_sanitize_export_formats(value))
    if key == "output_mode":
        return _sanitize_enum(value, VALID_OUTPUT_MODES, "same")
    if key in ("custom_output_dir", "window_geometry_b64"):
        return _sanitize_str(value)
    if key == "backdrop_mode":
        return _sanitize_enum(value, VALID_BACKDROP_MODES, "mica")
    if key == "splitter_sizes":
        return _sanitize_splitter_sizes(value)
    raise ValueError(f"Unknown setting field: {key!r}")


def _sanitize_settings_dict(raw: dict[str, Any]) -> AppSettings:
    """Normalize and clamp a raw JSON mapping into a validated ``AppSettings`` instance."""
    return AppSettings(
        skipped_version=_sanitize_optional_str(raw.get("skipped_version")),
        language=_sanitize_enum(raw.get("language"), VALID_LANGUAGE_PREFS, "auto"),
        discord_rpc_enabled=_sanitize_bool(raw.get("discord_rpc_enabled"), True),
        discord_rpc_hide_filename=_sanitize_bool(raw.get("discord_rpc_hide_filename"), True),
        discord_rpc_show_github_button=_sanitize_bool(
            raw.get("discord_rpc_show_github_button"), True
        ),
        render_provider=_sanitize_optional_enum(
            raw.get("render_provider"), VALID_RENDER_PROVIDERS
        ),
        ocr_model=_sanitize_enum(raw.get("ocr_model"), VALID_OCR_MODELS, "accurate"),
        conf_threshold=_sanitize_conf_threshold(raw.get("conf_threshold")),
        export_formats=_sanitize_export_formats(raw.get("export_formats")),
        output_mode=_sanitize_enum(raw.get("output_mode"), VALID_OUTPUT_MODES, "same"),
        custom_output_dir=_sanitize_str(raw.get("custom_output_dir")),
        muted=_sanitize_bool(raw.get("muted"), False),
        completion_sound_enabled=_sanitize_bool(
            raw.get("completion_sound_enabled"), True
        ),
        backdrop_mode=_sanitize_enum(raw.get("backdrop_mode"), VALID_BACKDROP_MODES, "mica"),
        window_geometry_b64=_sanitize_str(raw.get("window_geometry_b64")),
        splitter_sizes=_sanitize_splitter_sizes(raw.get("splitter_sizes")),
        settings_visible=_sanitize_bool(raw.get("settings_visible"), True),
    )


class AppSettingsStore:
    """Coalesced atomic JSON settings store with transparent ``update_prefs.json`` migration."""

    def __init__(
        self,
        path: Path | None = None,
        *,
        legacy_path: Path | None = None,
    ) -> None:
        self.path = (
            Path(path)
            if path is not None
            else runtime_paths.get_app_data_dir(create=False) / "settings.json"
        )
        self._legacy_path: Path | None = (
            self.path.with_name("update_prefs.json")
            if (legacy_path is None and self.path.name != "update_prefs.json")
            else (
                Path(legacy_path)
                if legacy_path is not None and Path(legacy_path) != self.path
                else None
            )
        )

    def _parse_settings_bytes(
        self,
        file_path: Path,
        raw_bytes: bytes,
    ) -> tuple[dict[str, Any], bytes | None]:
        try:
            raw = raw_bytes.decode("utf-8")
        except UnicodeDecodeError as exc:
            logger.warning("Failed to decode settings file %s: %s", file_path, exc)
            return {}, raw_bytes
        if not raw.strip():
            return {}, None
        try:
            data = json.loads(raw)
        except json.JSONDecodeError as exc:
            logger.warning("Corrupt settings JSON in %s: %s", file_path, exc)
            return {}, raw_bytes
        if not isinstance(data, dict):
            logger.warning(
                "Invalid settings payload in %s: expected JSON object", file_path
            )
            return {}, raw_bytes
        return dict(data), None

    def _read_raw_file_with_state(
        self,
        file_path: Path,
        *,
        strict_oserror: bool = False,
    ) -> tuple[dict[str, Any], bytes | None]:
        try:
            raw_bytes = file_path.read_bytes()
        except FileNotFoundError:
            return {}, None
        except OSError as exc:
            logger.warning("Failed to read settings file %s: %s", file_path, exc)
            if strict_oserror:
                raise
            return {}, None
        return self._parse_settings_bytes(file_path, raw_bytes)

    def _read_effective_with_state(
        self,
        *,
        strict_oserror: bool = False,
    ) -> tuple[dict[str, Any], bytes | None]:
        try:
            raw_bytes = self.path.read_bytes()
        except FileNotFoundError:
            if self._legacy_path is not None:
                legacy_data, _ = self._read_raw_file_with_state(
                    self._legacy_path,
                    strict_oserror=strict_oserror,
                )
                return legacy_data, None
            return {}, None
        except OSError as exc:
            logger.warning("Failed to read settings file %s: %s", self.path, exc)
            if strict_oserror:
                raise
            return {}, None
        return self._parse_settings_bytes(self.path, raw_bytes)

    def load(self) -> AppSettings:
        """Load and validate effective settings without creating files on disk."""
        data, _ = self._read_effective_with_state(strict_oserror=False)
        return _sanitize_settings_dict(data)

    def update(self, **changes: Any) -> AppSettings:
        """Apply one or more validated field updates in a single atomic write."""
        for key in changes:
            if key not in _APP_SETTINGS_FIELD_NAMES:
                raise ValueError(f"Unknown setting field: {key!r}")
        if not changes:
            return self.load()

        data, corrupt_bytes = self._read_effective_with_state(strict_oserror=True)
        if corrupt_bytes is not None:
            backup_path = self.path.with_name(f"{self.path.name}.corrupt")
            write_bytes_atomic(backup_path, corrupt_bytes)

        for key, value in changes.items():
            data[key] = _normalize_field_for_storage(key, value)

        payload = json.dumps(data, ensure_ascii=False, indent=2)
        write_text_atomic(self.path, payload)
        return _sanitize_settings_dict(data)

    def get_skipped_version(self) -> str | None:
        return self.load().skipped_version

    def set_skipped_version(self, tag_name: str | None) -> None:
        self.update(skipped_version=tag_name)

    def is_version_skipped(self, tag_name: str) -> bool:
        if not isinstance(tag_name, str) or not tag_name.strip():
            return False
        skipped = self.get_skipped_version()
        if not skipped:
            return False
        return _normalize_version_tag(skipped).lower() == _normalize_version_tag(tag_name).lower()

    def get_language(self) -> str:
        return self.load().language

    def set_language(self, code: str) -> None:
        self.update(language=code)

    def get_discord_rpc_enabled(self) -> bool:
        return self.load().discord_rpc_enabled

    def set_discord_rpc_enabled(self, enabled: bool) -> None:
        self.update(discord_rpc_enabled=bool(enabled))

    def get_discord_rpc_hide_filename(self) -> bool:
        return self.load().discord_rpc_hide_filename

    def set_discord_rpc_hide_filename(self, hide_filename: bool) -> None:
        self.update(discord_rpc_hide_filename=bool(hide_filename))

    def get_discord_rpc_show_github_button(self) -> bool:
        return self.load().discord_rpc_show_github_button

    def set_discord_rpc_show_github_button(self, show_button: bool) -> None:
        self.update(discord_rpc_show_github_button=bool(show_button))
