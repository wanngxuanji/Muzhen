from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any
import urllib.error
from urllib.request import Request

import pytest

from muzhen.core import updater
from muzhen.core.settings import AppSettingsStore
from muzhen.core.updater import (
    GITHUB_REPO,
    RELEASES_API_URL,
    RELEASES_PAGE_URL,
    UpdateInfo,
    UpdatePrefsStore,
    check_for_updates,
    is_newer_version,
    parse_semver,
    select_release_download_url,
)


class _FakeHttpResponse:
    def __init__(
        self,
        payload: Any,
        *,
        raw_bytes: bytes | None = None,
        final_url: str | None = None,
    ) -> None:
        self._raw = (
            raw_bytes
            if raw_bytes is not None
            else json.dumps(payload).encode("utf-8")
        )
        self._offset = 0
        self._final_url = final_url

    def geturl(self) -> str:
        return self._final_url or RELEASES_API_URL

    def read(self, size: int = -1) -> bytes:
        if size is None or size < 0:
            chunk = self._raw[self._offset :]
            self._offset = len(self._raw)
            return chunk
        chunk = self._raw[self._offset : self._offset + size]
        self._offset += len(chunk)
        return chunk

    def __enter__(self) -> _FakeHttpResponse:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        return False


def test_parse_semver_and_is_newer_version() -> None:
    assert parse_semver("2.0.0") == (2, 0, 0)
    assert parse_semver("v2.1.0") == (2, 1, 0)
    assert parse_semver("V2.10.3") == (2, 10, 3)
    assert parse_semver("v2.1.0-rc.1+build.42") == (2, 1, 0)
    assert parse_semver("2.1.0+20261128") == (2, 1, 0)
    assert parse_semver("v2.1") == (2, 1, 0)

    for invalid in ("", "   ", "v", "not-a-version", "2.x.0", "2..0", "-1.0.0"):
        with pytest.raises(ValueError):
            parse_semver(invalid)

    assert is_newer_version("v2.1.0", "2.0.0") is True
    assert is_newer_version("2.0.1", "v2.0.0") is True
    assert is_newer_version("v2.1.0-beta.1", "2.0.0") is True
    assert is_newer_version("v2.0.0", "2.0.0") is False
    assert is_newer_version("v2.0.0-beta.1", "2.0.0") is False
    assert is_newer_version("v1.9.9", "2.0.0") is False
    assert is_newer_version("invalid", "2.0.0") is False
    assert is_newer_version("v2.1.0", "invalid") is False


def test_check_for_updates_parses_release_selects_portable_zip_and_ignores_drafts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert GITHUB_REPO == "wanngxuanji/Muzhen"
    assert RELEASES_API_URL == "https://api.github.com/repos/wanngxuanji/Muzhen/releases/latest"
    assert RELEASES_PAGE_URL == "https://github.com/wanngxuanji/Muzhen/releases"

    captured: dict[str, Any] = {}
    current_payload: dict[str, Any] = {}

    def _fake_urlopen(request: Request, timeout: float = 0.0) -> _FakeHttpResponse:
        captured["url"] = request.full_url
        captured["headers"] = {k.lower(): v for k, v in request.header_items()}
        captured["timeout"] = timeout
        return _FakeHttpResponse(current_payload)

    monkeypatch.setattr(updater.urllib.request, "urlopen", _fake_urlopen)

    portable_url = "https://github.com/wanngxuanji/Muzhen/releases/download/v2.1.0/Muzhen-v2.1.0-win64-portable.zip"
    generic_zip_url = "https://github.com/wanngxuanji/Muzhen/releases/download/v2.1.0/source-bundle.zip"
    release_html_url = "https://github.com/wanngxuanji/Muzhen/releases/tag/v2.1.0"

    current_payload = {
        "tag_name": "v2.1.0",
        "draft": False,
        "prerelease": False,
        "html_url": release_html_url,
        "body": "  - Faster OCR batching\n  - Bug fixes  ",
        "published_at": "2026-12-01T10:00:00Z",
        "assets": [
            {"name": "source-bundle.zip", "browser_download_url": generic_zip_url},
            {"name": "SHA256SUMS.txt", "browser_download_url": "https://example.invalid/SHA256SUMS.txt"},
            {"name": "Muzhen-v2.1.0-win64-portable.zip", "browser_download_url": portable_url},
        ],
    }

    info = check_for_updates("2.0.0", timeout=3.5)
    assert info == UpdateInfo(
        current_version="2.0.0",
        latest_version="2.1.0",
        tag_name="v2.1.0",
        release_url=release_html_url,
        download_url=portable_url,
        changelog="- Faster OCR batching\n  - Bug fixes",
        published_at="2026-12-01T10:00:00Z",
    )
    assert captured["url"] == RELEASES_API_URL
    assert captured["timeout"] == 3.5
    assert captured["headers"]["accept"] == "application/vnd.github+json"
    assert captured["headers"]["user-agent"] == "Muzhen/2.0.0"

    current_payload = {
        "tag_name": "v2.1.0",
        "draft": False,
        "prerelease": False,
        "html_url": release_html_url,
        "body": "",
        "published_at": "2026-12-01T10:00:00Z",
        "assets": [
            {"name": "Muzhen-v2.1.0-win64-portable.zip", "browser_download_url": ""},
            {"name": "custom-package.ZIP", "browser_download_url": generic_zip_url},
        ],
    }
    fallback_zip_info = check_for_updates("2.0.0")
    assert fallback_zip_info is not None
    assert fallback_zip_info.download_url == generic_zip_url

    current_payload = {
        "tag_name": "v2.1.0",
        "draft": False,
        "prerelease": False,
        "html_url": release_html_url,
        "body": None,
        "published_at": None,
        "assets": [
            {"name": "SHA256SUMS.txt", "browser_download_url": "https://example.invalid/SHA256SUMS.txt"},
        ],
    }
    fallback_html_info = check_for_updates("2.0.0")
    assert fallback_html_info is not None
    assert fallback_html_info.release_url == release_html_url
    assert fallback_html_info.download_url == release_html_url
    assert fallback_html_info.changelog == ""
    assert fallback_html_info.published_at == ""

    assert select_release_download_url([], RELEASES_PAGE_URL) == RELEASES_PAGE_URL

    current_payload = {
        "tag_name": "v2.0.0",
        "draft": False,
        "prerelease": False,
        "html_url": release_html_url,
        "assets": [],
    }
    assert check_for_updates("2.0.0") is None

    current_payload = {
        "tag_name": "v2.2.0",
        "draft": True,
        "prerelease": False,
        "html_url": release_html_url,
        "assets": [],
    }
    assert check_for_updates("2.0.0") is None

    current_payload = {
        "tag_name": "v2.2.0",
        "draft": False,
        "prerelease": True,
        "html_url": release_html_url,
        "assets": [],
    }
    assert check_for_updates("2.0.0") is None

    current_payload = {
        "draft": False,
        "prerelease": False,
        "html_url": release_html_url,
        "assets": [],
    }
    assert check_for_updates("2.0.0") is None


def test_update_prefs_store_persists_skipped_version_atomically(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prefs_path = tmp_path / "nested" / "update_prefs.json"
    store = UpdatePrefsStore(prefs_path)

    assert store.get_skipped_version() is None
    assert store.is_version_skipped("v2.1.0") is False

    store.set_skipped_version("v2.1.0")
    assert prefs_path.exists()
    leftover_tmps = list(prefs_path.parent.glob("*.tmp"))
    assert leftover_tmps == []

    reloaded = UpdatePrefsStore(prefs_path)
    assert reloaded.get_skipped_version() == "v2.1.0"
    assert reloaded.is_version_skipped("v2.1.0") is True
    assert reloaded.is_version_skipped("2.1.0") is True
    assert reloaded.is_version_skipped("V2.1.0") is True
    assert reloaded.is_version_skipped("v2.2.0") is False

    reloaded.set_skipped_version(None)
    assert reloaded.get_skipped_version() is None
    assert reloaded.is_version_skipped("v2.1.0") is False

    prefs_path.write_text("{corrupt json", encoding="utf-8")
    assert reloaded.get_skipped_version() is None
    assert reloaded.is_version_skipped("v2.1.0") is False

    prefs_path.write_text('["not", "an", "object"]', encoding="utf-8")
    assert reloaded.get_skipped_version() is None

    monkeypatch.setenv("MUZHEN_DATA_DIR", str(tmp_path / "appdata"))
    default_store = UpdatePrefsStore()
    assert issubclass(UpdatePrefsStore, AppSettingsStore)
    assert default_store.path == tmp_path / "appdata" / "update_prefs.json"
    assert not (tmp_path / "appdata").exists()


def test_update_prefs_store_persists_language_and_preserves_skipped_version(
    tmp_path: Path,
) -> None:
    prefs_path = tmp_path / "nested" / "update_prefs.json"
    store = UpdatePrefsStore(prefs_path)

    assert store.get_language() == "auto"

    store.set_skipped_version("v2.1.0")
    assert store.get_language() == "auto"

    store.set_language("vi")
    assert list(prefs_path.parent.glob("*.tmp")) == []

    reloaded = UpdatePrefsStore(prefs_path)
    assert reloaded.get_language() == "vi"
    assert reloaded.get_skipped_version() == "v2.1.0"
    assert reloaded.is_version_skipped("v2.1.0") is True

    reloaded.set_skipped_version("v2.2.0")
    assert reloaded.get_skipped_version() == "v2.2.0"
    assert reloaded.get_language() == "vi"

    reloaded.set_skipped_version(None)
    assert reloaded.get_skipped_version() is None
    assert reloaded.get_language() == "vi"

    reloaded.set_language("  ZH  ")
    assert reloaded.get_language() == "zh"

    reloaded.set_language("en")
    assert reloaded.get_language() == "en"

    reloaded.set_language("fr")
    assert reloaded.get_language() == "auto"

    prefs_path.write_text('{"language": "invalid", "skipped_version": "v2.3.0"}', encoding="utf-8")
    assert reloaded.get_language() == "auto"
    assert reloaded.get_skipped_version() == "v2.3.0"

    prefs_path.write_text("{corrupt json", encoding="utf-8")
    assert reloaded.get_language() == "auto"

    prefs_path.write_text('["not", "an", "object"]', encoding="utf-8")
    assert reloaded.get_language() == "auto"


def test_update_prefs_store_persists_discord_rpc_flags_and_preserves_other_keys(
    tmp_path: Path,
) -> None:
    prefs_path = tmp_path / "prefs" / "update_prefs.json"
    store = UpdatePrefsStore(prefs_path)

    assert store.get_discord_rpc_enabled() is True
    assert store.get_discord_rpc_hide_filename() is True
    assert store.get_discord_rpc_show_github_button() is True

    store.set_language("vi")
    store.set_skipped_version("v2.1.0")
    store.set_discord_rpc_enabled(False)
    store.set_discord_rpc_hide_filename(False)
    store.set_discord_rpc_show_github_button(False)

    reloaded = UpdatePrefsStore(prefs_path)
    assert reloaded.get_language() == "vi"
    assert reloaded.get_skipped_version() == "v2.1.0"
    assert reloaded.get_discord_rpc_enabled() is False
    assert reloaded.get_discord_rpc_hide_filename() is False
    assert reloaded.get_discord_rpc_show_github_button() is False

    prefs_path.write_text(
        '{"discord_rpc_enabled": "yes", "discord_rpc_hide_filename": 0}',
        encoding="utf-8",
    )
    assert reloaded.get_discord_rpc_enabled() is True
    assert reloaded.get_discord_rpc_hide_filename() is True
    assert reloaded.get_discord_rpc_show_github_button() is True


def test_check_for_updates_rejects_non_https_and_untrusted_download_urls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    safe_urls = (
        "https://github.com/wanngxuanji/Muzhen/releases",
        "  https://github.com/wanngxuanji/Muzhen/releases  ",
        "https://api.github.com/repos/wanngxuanji/Muzhen/releases/latest",
        "https://objects.githubusercontent.com/github-production-release-asset/1/Muzhen.zip",
        "https://release-assets.githubusercontent.com/assets/Muzhen.zip",
        "https://github-releases.githubusercontent.com/1/Muzhen.zip",
        "https://github.com:443/wanngxuanji/Muzhen/releases",
    )
    for url in safe_urls:
        assert updater.is_safe_update_url(url) is True

    unsafe_urls = (
        "",
        "   ",
        "file:///C:/Windows/System32/calc.exe",
        "http://github.com/wanngxuanji/Muzhen/releases",
        "javascript:alert(1)",
        "https://evil.example/payload.zip",
        "https://github.com.evil.com/payload.zip",
        "https://user@github.com/wanngxuanji/Muzhen",
        "https://user:pass@github.com/wanngxuanji/Muzhen",
        "https://github.com:8443/wanngxuanji/Muzhen",
        "https://github.com/wanngxuanji/Muzhen\r\n",
        "https://github.com/wanngxuanji/Muzhen\r\nX-Injected: 1",
        "https://github.com/wanngxuanji/Muzhen with space",
        "https://[invalid",
        "https://[::1]/",
        "https://github.com./",
        "https://github.com\\@evil.example/a",
        "\xa0https://github.com/a",
    )
    for url in unsafe_urls:
        assert updater.is_safe_update_url(url) is False
    assert updater.is_safe_update_url(None) is False

    def _forbidden_urlopen(request: Request, timeout: float = 0.0) -> _FakeHttpResponse:
        raise AssertionError(f"urlopen must not be called for {request.full_url!r}")

    monkeypatch.setattr(updater.urllib.request, "urlopen", _forbidden_urlopen)
    for bad_api in (
        "http://api.github.com/repos/wanngxuanji/Muzhen/releases/latest",
        "file:///C:/Windows/win.ini",
        "https://evil.example/releases/latest",
    ):
        with pytest.raises(ValueError):
            check_for_updates("2.0.0", api_url=bad_api)

    monkeypatch.setattr(
        updater.urllib.request,
        "urlopen",
        lambda _req, timeout=0.0: _FakeHttpResponse(
            {"tag_name": "v2.2.0"},
            final_url="https://evil.example/redirected",
        ),
    )
    with pytest.raises(ValueError):
        check_for_updates("2.0.0")

    oversized = b" " * (1_048_576 + 1)
    monkeypatch.setattr(
        updater.urllib.request,
        "urlopen",
        lambda _req, timeout=0.0: _FakeHttpResponse(None, raw_bytes=oversized),
    )
    with pytest.raises(ValueError):
        check_for_updates("2.0.0")

    safe_asset_url = "https://objects.githubusercontent.com/github-production-release-asset/safe.zip"
    payload_mixed = {
        "tag_name": "v2.2.0",
        "draft": False,
        "prerelease": False,
        "html_url": "file:///C:/Windows/System32/calc.exe",
        "body": "Security release",
        "published_at": "2026-12-21T00:00:00Z",
        "assets": [
            {
                "name": "Muzhen-v2.2.0-win64-portable.zip",
                "browser_download_url": "https://evil.example/payload.zip",
            },
            {
                "name": "http-bundle.zip",
                "browser_download_url": "http://github.com/wanngxuanji/Muzhen/releases/download/v2.2.0/http-bundle.zip",
            },
            {
                "name": "file-bundle.zip",
                "browser_download_url": "file:///C:/evil.zip",
            },
            {
                "name": "safe-bundle.zip",
                "browser_download_url": safe_asset_url,
            },
        ],
    }
    monkeypatch.setattr(
        updater.urllib.request,
        "urlopen",
        lambda _req, timeout=0.0: _FakeHttpResponse(payload_mixed),
    )
    info = check_for_updates("2.0.0")
    assert info is not None
    assert info.release_url == RELEASES_PAGE_URL
    assert info.download_url == safe_asset_url

    payload_all_unsafe = {
        "tag_name": "v2.2.0",
        "draft": False,
        "prerelease": False,
        "html_url": "http://github.com/wanngxuanji/Muzhen/releases/tag/v2.2.0",
        "assets": [
            {
                "name": "Muzhen-v2.2.0-win64-portable.zip",
                "browser_download_url": "file:///C:/payload.zip",
            },
            {
                "name": "other.zip",
                "browser_download_url": "https://evil.example/payload.zip",
            },
        ],
    }
    monkeypatch.setattr(
        updater.urllib.request,
        "urlopen",
        lambda _req, timeout=0.0: _FakeHttpResponse(payload_all_unsafe),
    )
    info_fallback = check_for_updates("2.0.0")
    assert info_fallback is not None
    assert info_fallback.release_url == RELEASES_PAGE_URL
    assert info_fallback.download_url == RELEASES_PAGE_URL

    assert select_release_download_url([], "https://evil.example/bad") == RELEASES_PAGE_URL

    payload_malformed_ipv6 = {
        "tag_name": "v2.2.0",
        "draft": False,
        "prerelease": False,
        "html_url": "https://[invalid",
        "assets": [
            {
                "name": "Muzhen-v2.2.0-win64-portable.zip",
                "browser_download_url": "https://[invalid",
            },
        ],
    }
    monkeypatch.setattr(
        updater.urllib.request,
        "urlopen",
        lambda _req, timeout=0.0: _FakeHttpResponse(payload_malformed_ipv6),
    )
    info_ipv6 = check_for_updates("2.0.0")
    assert info_ipv6 is not None
    assert info_ipv6.release_url == RELEASES_PAGE_URL
    assert info_ipv6.download_url == RELEASES_PAGE_URL


def test_safe_redirect_handler_validates_hops_before_connecting() -> None:
    handler = updater._SafeRedirectHandler()
    base_req = Request(RELEASES_API_URL, headers={"User-Agent": "Muzhen/2.2.0"})

    allowed_abs = "https://objects.githubusercontent.com/github-production-release-asset/1/Muzhen.zip"
    redirected_abs = handler.redirect_request(
        base_req, None, 302, "Found", {}, allowed_abs
    )
    assert redirected_abs is not None
    assert redirected_abs.full_url == allowed_abs

    redirected_rel = handler.redirect_request(
        base_req, None, 301, "Moved Permanently", {}, "/repos/wanngxuanji/Muzhen/releases/123"
    )
    assert redirected_rel is not None
    assert redirected_rel.full_url == "https://api.github.com/repos/wanngxuanji/Muzhen/releases/123"

    for bad_target in (
        "http://github.com/wanngxuanji/Muzhen/releases",
        "https://evil.example/payload.zip",
        "file:///C:/Windows/win.ini",
        "//evil.example/payload.zip",
        "https://[invalid",
    ):
        with pytest.raises(ValueError):
            handler.redirect_request(base_req, None, 302, "Found", {}, bad_target)

    redirect_handlers = [
        h
        for h in updater._SAFE_OPENER.handlers
        if isinstance(h, updater.urllib.request.HTTPRedirectHandler)
    ]
    assert len(redirect_handlers) == 1
    assert isinstance(redirect_handlers[0], updater._SafeRedirectHandler)


def test_is_newer_version_treats_final_release_as_newer_than_prerelease() -> None:
    assert is_newer_version("2.2.0", "2.2.0-rc1") is True
    assert is_newer_version("2.2.0-rc1", "2.2.0") is False
    assert is_newer_version("2.2.0-rc.10", "2.2.0-rc.2") is True
    assert is_newer_version("2.2.0-rc.2", "2.2.0-rc.10") is False
    assert is_newer_version("2.1.0-beta.1", "2.0.0") is True
    assert is_newer_version("2.0.0-beta.1", "2.0.0") is False
    assert is_newer_version("2.2.0+build.2", "2.2.0+build.1") is False
    assert is_newer_version("2.2.0-rc.1+build.2", "2.2.0-rc.1+build.1") is False
    assert is_newer_version("1.0.0-alpha", "1.0.0-1") is True
    assert is_newer_version("1.0.0-1", "1.0.0-alpha") is False
    assert parse_semver("2.2.0-rc.10+build.9") == (2, 2, 0)
    assert updater.parse_semver_key("2.2.0") > updater.parse_semver_key("2.2.0-rc1")

    for bad in ("2.2.0-", "2.2.0-rc..1", "2.2.0-.rc", "2.2.0-rc.", "2.2.0-+build"):
        with pytest.raises(ValueError):
            updater.parse_semver_key(bad)
        with pytest.raises(ValueError):
            parse_semver(bad)


def test_check_for_updates_handles_network_error_and_non_dict_json(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _raise_url_error(_req: Request, timeout: float = 0.0) -> _FakeHttpResponse:
        raise urllib.error.URLError("network unreachable")

    monkeypatch.setattr(updater.urllib.request, "urlopen", _raise_url_error)
    with pytest.raises(urllib.error.URLError):
        check_for_updates("2.0.0")

    monkeypatch.setattr(
        updater.urllib.request,
        "urlopen",
        lambda _req, timeout=0.0: _FakeHttpResponse(["list"]),
    )
    assert check_for_updates("2.0.0") is None

    monkeypatch.setattr(
        updater.urllib.request,
        "urlopen",
        lambda _req, timeout=0.0: _FakeHttpResponse(None, raw_bytes=b"{malformed"),
    )
    with pytest.raises(json.JSONDecodeError):
        check_for_updates("2.0.0")


def test_update_prefs_store_atomic_failure_and_corrupt_backup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prefs_path = tmp_path / "prefs" / "update_prefs.json"
    prefs_path.parent.mkdir(parents=True, exist_ok=True)
    corrupt_raw = b"{corrupt json bytes"
    prefs_path.write_bytes(corrupt_raw)

    store = UpdatePrefsStore(prefs_path)
    store.set_language("vi")

    backup_path = prefs_path.with_name("update_prefs.json.corrupt")
    assert backup_path.exists()
    assert backup_path.read_bytes() == corrupt_raw
    assert store.get_language() == "vi"

    non_dict_raw = b'["not", "a", "dict"]'
    prefs_path.write_bytes(non_dict_raw)
    store.set_skipped_version("v2.3.0")
    assert backup_path.read_bytes() == non_dict_raw
    assert store.get_skipped_version() == "v2.3.0"

    invalid_utf8_raw = b"\xff\xfe"
    prefs_path.write_bytes(invalid_utf8_raw)
    store.set_language("en")
    assert backup_path.read_bytes() == invalid_utf8_raw
    assert store.get_language() == "en"

    store.set_language("vi")
    store.set_skipped_version("v2.1.0")
    store.set_discord_rpc_enabled(False)

    orig_read_bytes = Path.read_bytes

    def _failing_read_bytes(self: Path) -> bytes:
        if self == prefs_path:
            raise PermissionError("transient lock")
        return orig_read_bytes(self)

    monkeypatch.setattr(Path, "read_bytes", _failing_read_bytes)
    assert store.get_language() == "auto"
    with pytest.raises(PermissionError):
        store.set_language("zh")
    with pytest.raises(PermissionError):
        store.set_skipped_version("v2.9.0")
    with pytest.raises(PermissionError):
        store.set_discord_rpc_enabled(True)

    monkeypatch.setattr(Path, "read_bytes", orig_read_bytes)
    assert store.get_language() == "vi"
    assert store.get_skipped_version() == "v2.1.0"
    assert store.get_discord_rpc_enabled() is False

    def _failing_replace(src: Any, dst: Any) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(os, "replace", _failing_replace)
    with pytest.raises(OSError):
        store.set_language("en")

    assert list(prefs_path.parent.glob("*.tmp")) == []
    assert store.get_language() == "vi"
    assert store.get_skipped_version() == "v2.1.0"
    assert store.get_discord_rpc_enabled() is False
