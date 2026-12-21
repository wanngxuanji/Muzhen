"""GitHub Releases auto-update checker and local preference storage."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re
from typing import Any
import urllib.parse
import urllib.request

from muzhen.core import paths as runtime_paths
from muzhen.core.settings import AppSettingsStore

GITHUB_REPO = "wanngxuanji/Muzhen"
RELEASES_API_URL = f"https://api.github.com/repos/{GITHUB_REPO}/releases/latest"
RELEASES_PAGE_URL = f"https://github.com/{GITHUB_REPO}/releases"

_SEMVER_CORE_RE = re.compile(r"^\d+(?:\.\d+){0,2}$")
_MAX_RESPONSE_BYTES = 1_048_576
_ALLOWED_UPDATE_HOSTS: frozenset[str] = frozenset(
    {
        "github.com",
        "api.github.com",
        "objects.githubusercontent.com",
        "release-assets.githubusercontent.com",
        "github-releases.githubusercontent.com",
    }
)


@dataclass(frozen=True, slots=True)
class UpdateInfo:
    current_version: str
    latest_version: str
    tag_name: str
    release_url: str
    download_url: str
    changelog: str
    published_at: str


def _normalize_version_tag(version: str) -> str:
    cleaned = version.strip()
    if cleaned[:1] in ("v", "V"):
        return cleaned[1:]
    return cleaned


def is_safe_update_url(url: str) -> bool:
    """Return True only for HTTPS URLs on allowlisted GitHub hosts without credentials."""
    if not isinstance(url, str):
        return False
    cleaned = url.strip(" ")
    if not cleaned:
        return False
    if any(ch.isspace() or ord(ch) < 0x20 or ord(ch) == 0x7F for ch in cleaned):
        return False
    try:
        parsed = urllib.parse.urlsplit(cleaned)
        port = parsed.port
    except ValueError:
        return False
    if parsed.scheme.lower() != "https":
        return False
    if parsed.username is not None or parsed.password is not None:
        return False
    hostname = parsed.hostname
    if hostname is None or hostname.lower() not in _ALLOWED_UPDATE_HOSTS:
        return False
    if port not in (None, 443):
        return False
    return True


class _SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Validate every redirect hop against the GitHub HTTPS allowlist before connecting."""

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> urllib.request.Request | None:
        try:
            resolved_url = urllib.parse.urljoin(req.full_url, newurl)
        except ValueError as exc:
            raise ValueError(f"Unsafe redirect update URL: {newurl!r}") from exc
        if not is_safe_update_url(resolved_url):
            raise ValueError(f"Unsafe redirect update URL: {resolved_url!r}")
        return super().redirect_request(req, fp, code, msg, headers, resolved_url)


_STDLIB_URLOPEN = urllib.request.urlopen
_SAFE_OPENER = urllib.request.build_opener(_SafeRedirectHandler())


def parse_semver_key(
    version: str,
) -> tuple[int, int, int, int, tuple[tuple[int, int | str], ...]]:
    """Parse SemVer 2.0.0 ordering key where final releases sort above pre-releases."""
    if not isinstance(version, str):
        raise ValueError("Version must be a string")
    normalized = _normalize_version_tag(version)
    without_build = normalized.split("+", 1)[0]
    if "-" in without_build:
        core, prerelease = without_build.split("-", 1)
    else:
        core, prerelease = without_build, None
    if not _SEMVER_CORE_RE.fullmatch(core):
        raise ValueError(f"Invalid semantic version: {version!r}")
    parts = [int(part) for part in core.split(".")]
    while len(parts) < 3:
        parts.append(0)
    major, minor, patch = parts[0], parts[1], parts[2]
    if prerelease is None:
        return (major, minor, patch, 1, ())
    if not prerelease:
        raise ValueError(f"Invalid semantic version prerelease: {version!r}")
    identifiers = prerelease.split(".")
    encoded: list[tuple[int, int | str]] = []
    for ident in identifiers:
        if not ident:
            raise ValueError(f"Invalid semantic version prerelease: {version!r}")
        if ident.isascii() and ident.isdigit():
            encoded.append((0, int(ident)))
        else:
            encoded.append((1, ident))
    return (major, minor, patch, 0, tuple(encoded))


def parse_semver(version: str) -> tuple[int, int, int]:
    """Parse major, minor, patch numeric tuple from a semantic version string."""
    major, minor, patch, _, _ = parse_semver_key(version)
    return (major, minor, patch)


def is_newer_version(latest: str, current: str) -> bool:
    """Return True when ``latest`` has strictly higher SemVer precedence than ``current``."""
    try:
        return parse_semver_key(latest) > parse_semver_key(current)
    except ValueError:
        return False


def select_release_download_url(assets: list[dict[str, Any]], fallback_url: str) -> str:
    """Select the safest matching release ZIP download URL or a validated fallback URL."""
    safe_fallback = (
        fallback_url.strip(" ") if is_safe_update_url(fallback_url) else RELEASES_PAGE_URL
    )
    any_zip_url: str | None = None
    for asset in assets:
        if not isinstance(asset, dict):
            continue
        raw_name = asset.get("name")
        raw_url = asset.get("browser_download_url")
        if not isinstance(raw_name, str) or not isinstance(raw_url, str):
            continue
        if not is_safe_update_url(raw_url):
            continue
        url = raw_url.strip(" ")
        name_lower = raw_name.strip().lower()
        if name_lower.startswith("muzhen") and name_lower.endswith("-win64-portable.zip"):
            return url
        if any_zip_url is None and name_lower.endswith(".zip"):
            any_zip_url = url
    return any_zip_url or safe_fallback


def check_for_updates(
    current_version: str,
    *,
    timeout: float = 4.5,
    api_url: str = RELEASES_API_URL,
) -> UpdateInfo | None:
    """Query GitHub Releases API over HTTPS and return validated update metadata if newer."""
    if not is_safe_update_url(api_url):
        raise ValueError(f"Unsafe update API URL: {api_url!r}")
    request = urllib.request.Request(
        api_url.strip(" "),
        headers={
            "Accept": "application/vnd.github+json",
            "User-Agent": f"Muzhen/{current_version}",
        },
    )
    open_fn = (
        _SAFE_OPENER.open
        if urllib.request.urlopen is _STDLIB_URLOPEN
        else urllib.request.urlopen
    )
    with open_fn(request, timeout=timeout) as response:
        geturl = getattr(response, "geturl", None)
        if callable(geturl):
            final_url = geturl()
            if not is_safe_update_url(final_url):
                raise ValueError(f"Unsafe update redirect URL: {final_url!r}")
        raw_bytes = response.read(_MAX_RESPONSE_BYTES + 1)
        if len(raw_bytes) > _MAX_RESPONSE_BYTES:
            raise ValueError("Update metadata response exceeded maximum size")
        payload = json.loads(raw_bytes.decode("utf-8"))

    if not isinstance(payload, dict):
        return None
    if payload.get("draft") or payload.get("prerelease"):
        return None

    raw_tag = payload.get("tag_name")
    if not isinstance(raw_tag, str) or not raw_tag.strip():
        return None
    tag_name = raw_tag.strip()

    if not is_newer_version(tag_name, current_version):
        return None

    raw_html_url = payload.get("html_url")
    release_url = (
        raw_html_url.strip(" ")
        if isinstance(raw_html_url, str) and is_safe_update_url(raw_html_url)
        else RELEASES_PAGE_URL
    )
    raw_assets = payload.get("assets")
    assets = raw_assets if isinstance(raw_assets, list) else []
    download_url = select_release_download_url(assets, release_url)
    if not is_safe_update_url(download_url):
        download_url = release_url
    changelog = str(payload.get("body") or "").strip()
    published_at = str(payload.get("published_at") or "").strip()

    return UpdateInfo(
        current_version=_normalize_version_tag(current_version),
        latest_version=_normalize_version_tag(tag_name),
        tag_name=tag_name,
        release_url=release_url,
        download_url=download_url,
        changelog=changelog,
        published_at=published_at,
    )


class UpdatePrefsStore(AppSettingsStore):
    """Backward-compatible single-file preference store backed by ``update_prefs.json``."""

    def __init__(self, path: Path | None = None) -> None:
        resolved = (
            Path(path)
            if path is not None
            else runtime_paths.get_app_data_dir(create=False) / "update_prefs.json"
        )
        super().__init__(resolved, legacy_path=None)
        self._legacy_path = None
