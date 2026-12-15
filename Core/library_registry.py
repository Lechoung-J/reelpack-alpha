#!/usr/bin/env python3
"""Persistent cross-session library discovery, URL source registry, and exact SHA-256 lookup.

Design invariants:
- Standard library only; never imports heavy ML models or downloads media.
- Read-only queries NEVER create config directories, registry files, or libraries,
  and NEVER modify analysis.json, analysis.md, asset.json, or supplements/.
- Index and registry files are rebuildable locators; actual package directories
  and full 64-hex SHA-256 digests on disk are the source of truth.
- Auth tokens, cookies, signatures, userinfo, and tracking params are stripped
  before storing URLs or emitting logs.
"""
from __future__ import annotations

from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from asset_store import INDEX_VERSION, SCHEMA_VERSION, AssetStoreError, _atomic_json_write, sha256_file
from global_board import load_valid_package_overview
from pipeline_state import REQUIRED_CAPABILITIES, reusable


REGISTRY_SCHEMA_VERSION = 1
DEFAULT_OUTPUT_ROOT_FALLBACK = "~/Downloads/Reelpack"
_HEX_RE = re.compile(r"^[0-9a-f]{6,64}$")

# Sensitive auth/session parameters that must NEVER be persisted or logged.
_SECRET_QUERY_KEYS = frozenset({
    "token", "access_token", "refresh_token", "id_token", "auth", "auth_key",
    "authorization", "signature", "sig", "x-amz-signature", "x-amz-security-token",
    "x-amz-credential", "x-amz-date", "x-amz-expires", "x-amz-signedheaders",
    "x-amz-algorithm", "x-oss-signature", "x-oss-security-token", "ossaccesskeyid",
    "cookie", "cookies", "session", "session_id", "sessionid", "api_key", "apikey",
    "secret", "password", "passwd", "xsec_token", "xsec_source", "hdntl", "hdnts",
    "policy", "key-pair-id", "expires", "exp", "credential", "security-token",
})

# Non-identity tracking parameters safely removed during URL normalization.
_TRACKING_QUERY_KEYS = frozenset({
    "fbclid", "gclid", "spm", "spm_id_from", "vd_source", "share_source",
    "share_medium", "share_plat", "share_session_id", "share_from",
    "from_spmid", "buvid", "is_story_h5", "mid", "p2p_type", "unique_k",
    "share_copy_link", "share_tag", "source", "feature",
})


class RegistryError(RuntimeError):
    """User-actionable discovery/registry error."""


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def config_dir() -> Path:
    explicit = os.environ.get("REELPACK_CONFIG_DIR")
    if explicit:
        return Path(explicit).expanduser().resolve()
    xdg = os.environ.get("XDG_CONFIG_HOME")
    if xdg:
        return (Path(xdg).expanduser() / "reelpack").resolve()
    return (Path.home() / ".config" / "reelpack").resolve()


def registry_path() -> Path:
    return config_dir() / "registry.json"


def _empty_registry() -> dict[str, Any]:
    return {
        "schema_version": REGISTRY_SCHEMA_VERSION,
        "default_output_root": None,
        "default_library_root": None,
        "libraries": [],
        "sources": {},
    }


def load_registry() -> dict[str, Any]:
    """Read-only registry load; creates nothing on disk."""
    path = registry_path()
    if not path.exists():
        return _empty_registry()
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RegistryError(f"发现索引损坏，无法读取: {path}") from exc
    if not isinstance(value, dict):
        raise RegistryError(f"发现索引格式无效: {path}")
    value.setdefault("schema_version", REGISTRY_SCHEMA_VERSION)
    value.setdefault("default_output_root", None)
    value.setdefault("default_library_root", None)
    if not isinstance(value.get("libraries"), list):
        value["libraries"] = []
    if not isinstance(value.get("sources"), dict):
        value["sources"] = {}
    return value


def _locked_registry_update(mutator, *, backup: bool = False) -> Any:
    cfg = config_dir()
    cfg.mkdir(parents=True, exist_ok=True)
    lock_path = cfg / ".registry.lock"
    fd = os.open(lock_path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        path = registry_path()
        if backup and path.is_file():
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            backup_path = cfg / f"registry.json.bak.{stamp}"
            if not backup_path.exists():
                shutil.copy2(path, backup_path)
        reg = load_registry()
        result = mutator(reg)
        _atomic_json_write(path, reg)
        return result
    finally:
        os.close(fd)


def normalize_source_url(raw_url: str) -> tuple[str, list[str]]:
    """Normalize a source URL while keeping content-identifying params and stripping secrets."""
    if not isinstance(raw_url, str) or not raw_url.strip():
        raise RegistryError("来源 URL 不能为空")
    text = raw_url.strip()
    parts = urlsplit(text)
    scheme = parts.scheme.lower()
    if scheme not in ("http", "https"):
        raise RegistryError(f"仅支持 http/https 来源 URL: {text}")
    if not parts.hostname:
        raise RegistryError(f"来源 URL 缺少主机名: {text}")

    host = parts.hostname.lower()
    try:
        port = parts.port
    except ValueError as exc:
        raise RegistryError(f"来源 URL 端口无效: {text}") from exc
    if port is None or (scheme == "http" and port == 80) or (scheme == "https" and port == 443):
        netloc = host
    else:
        netloc = f"{host}:{port}"

    stripped: list[str] = []
    if parts.username or parts.password:
        stripped.append("userinfo")

    kept_params: list[tuple[str, str]] = []
    for key, val in parse_qsl(parts.query, keep_blank_values=True):
        low = key.lower()
        if low in _SECRET_QUERY_KEYS or low in _TRACKING_QUERY_KEYS or low.startswith("utm_"):
            stripped.append(key)
            continue
        kept_params.append((key, val))
    kept_params.sort(key=lambda pair: (pair[0], pair[1]))

    path = parts.path or "/"
    if len(path) > 1 and path.endswith("/"):
        path = path.rstrip("/")
    query = urlencode(kept_params, doseq=True)
    normalized = urlunsplit((scheme, netloc, path, query, ""))
    return normalized, stripped


def _canonical_library_and_output(path: str | Path, *, as_library_root: bool | None = None) -> tuple[Path, Path]:
    resolved = Path(path).expanduser().resolve()
    if as_library_root is True:
        return resolved, (resolved.parent if resolved.name == "library" else resolved)
    if as_library_root is False:
        return (resolved / "library").resolve(), resolved
    # Auto-detect whether user passed a library dir or an output dir.
    if resolved.name == "library" or (resolved / "packages").is_dir() or (resolved / "index.json").is_file():
        return resolved, (resolved.parent if resolved.name == "library" else resolved)
    return (resolved / "library").resolve(), resolved


def resolve_default_paths(
    *,
    explicit_output_dir: str | Path | None = None,
    explicit_library_root: str | Path | None = None,
) -> dict[str, Any]:
    """Resolve output_root and library_root strictly by priority (read-only)."""
    if explicit_library_root:
        lib = Path(explicit_library_root).expanduser().resolve()
        out = Path(explicit_output_dir).expanduser().resolve() if explicit_output_dir else (
            lib.parent if lib.name == "library" else lib
        )
        return {"output_root": str(out), "library_root": str(lib), "source": "explicit_library_root"}

    if explicit_output_dir:
        out = Path(explicit_output_dir).expanduser().resolve()
        return {"output_root": str(out), "library_root": str((out / "library").resolve()), "source": "explicit_output_dir"}

    env_lib = os.environ.get("REELPACK_LIBRARY_ROOT")
    env_out = os.environ.get("REELPACK_OUTPUT_ROOT")
    if env_lib:
        lib = Path(env_lib).expanduser().resolve()
        out = Path(env_out).expanduser().resolve() if env_out else (lib.parent if lib.name == "library" else lib)
        return {"output_root": str(out), "library_root": str(lib), "source": "env"}
    if env_out:
        out = Path(env_out).expanduser().resolve()
        return {"output_root": str(out), "library_root": str((out / "library").resolve()), "source": "env"}

    try:
        reg = load_registry()
    except RegistryError:
        reg = _empty_registry()
    if reg.get("default_library_root"):
        lib = Path(reg["default_library_root"]).expanduser().resolve()
        out = Path(reg["default_output_root"]).expanduser().resolve() if reg.get("default_output_root") else (
            lib.parent if lib.name == "library" else lib
        )
        return {"output_root": str(out), "library_root": str(lib), "source": "registry_default"}

    fallback_out = Path(DEFAULT_OUTPUT_ROOT_FALLBACK).expanduser().resolve()
    return {
        "output_root": str(fallback_out),
        "library_root": str((fallback_out / "library").resolve()),
        "source": "fallback_default",
    }


def _upsert_library_entry(reg: dict[str, Any], lib_root: Path, out_root: Path, *, label: str | None = None, primary: bool | None = None) -> dict[str, Any]:
    now = _utc_now()
    lib_str = str(lib_root)
    out_str = str(out_root)
    entry = next((item for item in reg["libraries"] if item.get("library_root") == lib_str), None)
    if entry is None:
        entry = {
            "library_root": lib_str,
            "output_root": out_str,
            "label": label or out_root.name or "library",
            "primary": bool(primary),
            "added_at": now,
            "last_seen_at": now,
        }
        reg["libraries"].append(entry)
    else:
        entry["output_root"] = out_str
        entry["last_seen_at"] = now
        if label:
            entry["label"] = label
        if primary is not None:
            entry["primary"] = bool(primary)
    if primary:
        for item in reg["libraries"]:
            item["primary"] = (item.get("library_root") == lib_str)
        reg["default_library_root"] = lib_str
        reg["default_output_root"] = out_str
    return entry


def set_default_library(path: str | Path, *, label: str | None = None, as_library_root: bool | None = None) -> dict[str, Any]:
    lib_root, out_root = _canonical_library_and_output(path, as_library_root=as_library_root)

    def _mutate(reg: dict[str, Any]):
        entry = _upsert_library_entry(reg, lib_root, out_root, label=label, primary=True)
        return {
            "status": "complete",
            "registry_path": str(registry_path()),
            "default_output_root": reg["default_output_root"],
            "default_library_root": reg["default_library_root"],
            "library": entry,
        }

    return _locked_registry_update(_mutate, backup=True)


def touch_library(library_root: str | Path, *, output_root: str | Path | None = None, label: str | None = None) -> None:
    """Record a library in registry.json after a real write/analysis (best-effort)."""
    lib_root = Path(library_root).expanduser().resolve()
    out_root = Path(output_root).expanduser().resolve() if output_root else (
        lib_root.parent if lib_root.name == "library" else lib_root
    )

    def _mutate(reg: dict[str, Any]):
        is_first = not reg.get("default_library_root") and not reg.get("libraries")
        _upsert_library_entry(reg, lib_root, out_root, label=label, primary=True if is_first else None)

    try:
        _locked_registry_update(_mutate, backup=False)
    except OSError:
        pass


def candidate_libraries(extra_library_roots: list[str | Path] | None = None) -> list[Path]:
    """Deduplicated canonical library roots in discovery priority order (read-only)."""
    ordered: list[Path] = []
    seen: set[str] = set()

    def _add(raw: str | Path | None):
        if not raw:
            return
        try:
            resolved = Path(raw).expanduser().resolve()
        except OSError:
            return
        key = str(resolved)
        if key not in seen:
            seen.add(key)
            ordered.append(resolved)

    for extra in extra_library_roots or []:
        _add(extra)

    defaults = resolve_default_paths()
    _add(defaults["library_root"])

    try:
        reg = load_registry()
    except RegistryError:
        reg = _empty_registry()
    for item in reg.get("libraries") or []:
        if isinstance(item, dict):
            _add(item.get("library_root"))

    # Always include the conventional default library if it already exists on disk.
    conventional = (Path(DEFAULT_OUTPUT_ROOT_FALLBACK).expanduser() / "library")
    if conventional.exists():
        _add(conventional)
    return ordered


def _read_json_obj(path: Path) -> tuple[dict[str, Any] | None, str | None]:
    if not path.is_file() or path.is_symlink():
        return None, "missing"
    try:
        val = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return None, f"corrupt: {exc}"
    if not isinstance(val, dict):
        return None, "invalid_top_level"
    return val, None


def _core_capabilities_usable(analysis: dict[str, Any] | None) -> tuple[bool, list[str]]:
    if not isinstance(analysis, dict):
        return False, ["missing_analysis"]
    if (analysis.get("execution") or {}).get("status", "complete") != "complete":
        return False, [f"execution_status:{(analysis.get('execution') or {}).get('status')}"]
    caps = analysis.get("capabilities") or {}
    sections = {"transcription": "transcript", "shots": "shots", "ocr": "ocr"}
    missing: list[str] = []
    for name in REQUIRED_CAPABILITIES:
        cap = caps.get(name) or {}
        sec = analysis.get(sections[name]) or {}
        if cap.get("status") == sec.get("status") == "complete":
            continue
        if name == "transcription" and cap.get("status") == sec.get("status") == "not_run":
            track = (analysis.get("video") or {}).get("audio_track") or {}
            if (
                track.get("status") == "complete"
                and track.get("present") is False
                and cap.get("outcome") == sec.get("outcome") == "no_audio_track"
            ):
                continue
        missing.append(f"{name}:{cap.get('status', 'unknown')}")
    return (len(missing) == 0), missing


def _source_aliases_for(reg: dict[str, Any], content_sha256: str | None, asset_id: str) -> list[str]:
    urls: list[str] = []
    for norm_url, rec in (reg.get("sources") or {}).items():
        if not isinstance(rec, dict):
            continue
        if (content_sha256 and rec.get("content_sha256") == content_sha256) or rec.get("asset_id") == asset_id:
            if norm_url not in urls:
                urls.append(norm_url)
            for alias in rec.get("aliases") or []:
                if isinstance(alias, str) and alias not in urls:
                    urls.append(alias)
    return urls


def inspect_package_on_disk(
    library_root: Path,
    asset_id: str,
    *,
    expected_sha256: str | None = None,
    run_signature_obj: dict[str, Any] | None = None,
    registry_snapshot: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Authoritative read-only inspection of one package on disk."""
    lib = Path(library_root).expanduser().resolve()
    pkg = lib / "packages" / asset_id
    warnings: list[str] = []

    if not pkg.is_dir() or pkg.is_symlink():
        return {
            "exists": False,
            "reusable": False,
            "action": "reanalyze_needed",
            "asset_id": asset_id,
            "library_root": str(lib),
            "package_dir": str(pkg),
            "warnings": ["资产包目录不存在"],
        }

    asset, asset_err = _read_json_obj(pkg / "asset.json")
    if asset is None:
        return {
            "exists": False,
            "reusable": False,
            "action": "reanalyze_needed",
            "asset_id": asset_id,
            "library_root": str(lib),
            "package_dir": str(pkg),
            "warnings": [f"asset.json 不可读 ({asset_err})"],
        }

    actual_sha256 = (asset.get("content") or {}).get("sha256")
    if expected_sha256 and actual_sha256 != expected_sha256:
        return {
            "exists": True,
            "reusable": False,
            "action": "sha256_mismatch",
            "asset_id": asset_id,
            "content_sha256": actual_sha256,
            "expected_sha256": expected_sha256,
            "library_root": str(lib),
            "package_dir": str(pkg),
            "warnings": ["磁盘资产的完整 SHA-256 与索引/目标不一致，拒绝错误复用"],
        }

    rel_media = (asset.get("media") or {}).get("relative_path")
    media_path = (lib / rel_media).resolve() if rel_media else None
    media_available = bool(media_path and media_path.is_file())
    if not media_available:
        warnings.append("归档原片缺失或离线（media_offline）")

    analysis, analysis_err = _read_json_obj(pkg / "analysis.json")
    if analysis is None:
        warnings.append(f"analysis.json 不可读 ({analysis_err})")

    overview = load_valid_package_overview(pkg)
    overview_ready = overview is not None

    if run_signature_obj is not None:
        analysis_reusable = bool(analysis is not None and reusable(analysis, run_signature_obj))
        unmet = [] if analysis_reusable else ["run_signature_or_required_capability_mismatch"]
    else:
        analysis_reusable, unmet = _core_capabilities_usable(analysis)

    if unmet:
        warnings.append("必需能力或运行状态未满足复用条件: " + ", ".join(unmet))

    if analysis_reusable and overview_ready:
        action = "reuse_existing"
    elif analysis_reusable and not overview_ready:
        action = "backfill_overview_only" if media_available else "reuse_existing"
        if not media_available:
            warnings.append("缺少新版 1 FPS 总览且归档原片离线；可读已有分析，无法补总览")
        else:
            warnings.append("已有分析可复用，仅缺少新版 1 FPS 总览，可原地补齐而不重算转录/OCR/镜头")
    else:
        action = "reanalyze_needed"

    md_path = pkg / "analysis.md"
    reg = registry_snapshot if registry_snapshot is not None else {}
    capabilities = {}
    if isinstance(analysis, dict):
        for k, v in (analysis.get("capabilities") or {}).items():
            if isinstance(v, dict):
                capabilities[k] = v.get("status", "unknown")

    return {
        "exists": True,
        "reusable": analysis_reusable,
        "action": action,
        "asset_id": asset_id,
        "short_id": (actual_sha256[:12] if isinstance(actual_sha256, str) else asset_id),
        "content_sha256": actual_sha256,
        "display_name": (asset.get("source") or {}).get("display_name"),
        "created_at": asset.get("created_at"),
        "library_root": str(lib),
        "package_dir": str(pkg),
        "analysis_path": str(pkg / "analysis.json") if (pkg / "analysis.json").is_file() else None,
        "markdown_path": str(md_path) if md_path.is_file() else None,
        "media_status": "available" if media_available else "offline",
        "media_path": str(media_path) if media_available else None,
        "analysis_status": analysis.get("status") if isinstance(analysis, dict) else "missing",
        "analysis_version": analysis.get("analysis_version") if isinstance(analysis, dict) else None,
        "engine": analysis.get("engine") if isinstance(analysis, dict) else None,
        "capabilities": capabilities,
        "overview_ready": overview_ready,
        "overview": overview,
        "source_aliases": _source_aliases_for(reg, actual_sha256, asset_id),
        "warnings": warnings,
    }


def _iter_library_asset_records(library_root: Path) -> tuple[list[tuple[str, str | None]], list[str]]:
    """List (asset_id, content_sha256) from a library's index and packages/ directory (read-only)."""
    lib = Path(library_root).expanduser().resolve()
    warnings: list[str] = []
    found: dict[str, str | None] = {}

    index_path = lib / "index.json"
    if index_path.exists():
        idx, err = _read_json_obj(index_path)
        if idx is None or not isinstance(idx.get("assets"), dict):
            warnings.append(f"资产库索引损坏（{index_path}）: {err or 'invalid assets map'}")
        else:
            for aid, rec in idx["assets"].items():
                if isinstance(rec, dict):
                    found[aid] = rec.get("content_sha256")

    # Also scan packages/ directly so unindexed or index-corrupt packages are still discoverable.
    packages_dir = lib / "packages"
    if packages_dir.is_dir():
        for folder in sorted(packages_dir.iterdir()):
            if not folder.is_dir() or folder.is_symlink() or not folder.name.startswith("asset_"):
                continue
            aid = folder.name
            if aid not in found:
                asset, _ = _read_json_obj(folder / "asset.json")
                sha = (asset.get("content") or {}).get("sha256") if isinstance(asset, dict) else None
                found[aid] = sha
    return sorted(found.items()), warnings


def lookup_by_sha256(
    content_sha256: str,
    *,
    extra_library_roots: list[str | Path] | None = None,
    run_signature_obj: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Exact full 64-hex SHA-256 lookup across target and all registered libraries (read-only)."""
    sha = content_sha256.strip().lower()
    if len(sha) != 64 or not _HEX_RE.match(sha):
        raise RegistryError("完整 SHA-256 必须是 64 位十六进制字符串")

    reg = _empty_registry()
    reg_warnings: list[str] = []
    try:
        reg = load_registry()
    except RegistryError as exc:
        reg_warnings.append(str(exc))

    matches: list[dict[str, Any]] = []
    warnings: list[str] = list(reg_warnings)
    for lib in candidate_libraries(extra_library_roots):
        if not lib.is_dir():
            continue
        entries, lib_warns = _iter_library_asset_records(lib)
        warnings.extend(lib_warns)
        for aid, rec_sha in entries:
            if rec_sha is not None and rec_sha.lower() != sha:
                continue
            inspected = inspect_package_on_disk(
                lib, aid, expected_sha256=sha, run_signature_obj=run_signature_obj, registry_snapshot=reg
            )
            if inspected.get("exists") and inspected.get("content_sha256") == sha:
                matches.append(inspected)

    if not matches:
        return {
            "found": False,
            "reusable": False,
            "status": "not_found",
            "action": "analyze_needed",
            "query": {"kind": "sha256", "value": sha},
            "matches": [],
            "warnings": warnings,
            "analysis_run": False,
            "network_used": False,
        }

    # Prefer reusable + overview_ready match first, then reusable, then newest existing.
    def _rank(item: dict[str, Any]) -> tuple[int, int, int]:
        return (
            1 if item.get("reusable") else 0,
            1 if item.get("overview_ready") else 0,
            1 if item.get("media_status") == "available" else 0,
        )

    matches.sort(key=_rank, reverse=True)
    best = matches[0]
    reuse_reason = (
        f"按完整 SHA-256 找回已有资产包（位于 {best['library_root']}），无需重复分析"
        if best["reusable"]
        else f"在 {best['library_root']} 找到同字节资产，但需要补算或重跑（{best['action']}）"
    )
    return {
        "found": True,
        "reusable": best["reusable"],
        "status": "found",
        "action": best["action"],
        "reuse_reason": reuse_reason,
        "query": {"kind": "sha256", "value": sha},
        "asset_id": best["asset_id"],
        "short_id": best["short_id"],
        "content_sha256": best["content_sha256"],
        "library_root": best["library_root"],
        "package_dir": best["package_dir"],
        "analysis_path": best["analysis_path"],
        "markdown_path": best["markdown_path"],
        "media_status": best["media_status"],
        "media_path": best["media_path"],
        "analysis_status": best["analysis_status"],
        "analysis_version": best["analysis_version"],
        "engine": best["engine"],
        "capabilities": best["capabilities"],
        "overview_ready": best["overview_ready"],
        "overview": best["overview"],
        "source_aliases": best["source_aliases"],
        "duplicate_locations": [m["library_root"] for m in matches[1:]],
        "matches": matches,
        "warnings": warnings + best.get("warnings", []),
        "analysis_run": False,
        "network_used": False,
    }


def lookup_by_file(
    file_path: str | Path,
    *,
    extra_library_roots: list[str | Path] | None = None,
    run_signature_obj: dict[str, Any] | None = None,
) -> dict[str, Any]:
    path = Path(file_path).expanduser()
    if not path.is_file():
        raise RegistryError(f"本地文件不存在或不是普通文件: {path}")
    sha = sha256_file(path)
    result = lookup_by_sha256(
        sha, extra_library_roots=extra_library_roots, run_signature_obj=run_signature_obj
    )
    result["query"] = {"kind": "file", "path": str(path.resolve()), "content_sha256": sha}
    return result


def lookup_by_url(
    raw_url: str,
    *,
    extra_library_roots: list[str | Path] | None = None,
    run_signature_obj: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Pre-download URL lookup: normalize, strip secrets, verify target asset on disk."""
    norm_url, stripped = normalize_source_url(raw_url)
    reg = load_registry()

    matched_key = None
    record = None
    sources = reg.get("sources") or {}
    if norm_url in sources and isinstance(sources[norm_url], dict):
        matched_key = norm_url
        record = sources[norm_url]
    else:
        for key, rec in sources.items():
            if not isinstance(rec, dict):
                continue
            aliases = rec.get("aliases") or []
            if norm_url in aliases:
                matched_key = key
                record = rec
                break

    if record is None:
        return {
            "found": False,
            "reusable": False,
            "status": "not_found",
            "action": "download_needed",
            "reuse_reason": "本地来源登记中未找到该链接；请先由 Agent 取到本地视频文件后再分析并登记来源",
            "query": {"kind": "url", "normalized_url": norm_url, "stripped_params": stripped},
            "warnings": [],
            "analysis_run": False,
            "network_used": False,
        }

    sha = record.get("content_sha256")
    recorded_lib = record.get("library_root")
    extras = list(extra_library_roots or [])
    if recorded_lib:
        extras.insert(0, recorded_lib)

    verified = lookup_by_sha256(
        sha, extra_library_roots=extras, run_signature_obj=run_signature_obj
    ) if isinstance(sha, str) and len(sha) == 64 else {"found": False, "reusable": False, "warnings": ["来源登记缺少完整 SHA-256"]}

    if not verified.get("found"):
        return {
            "found": False,
            "reusable": False,
            "status": "stale_source_record",
            "action": "download_needed",
            "reuse_reason": "已找到来源登记，但对应资产包在磁盘上已缺失或 SHA-256 不一致，不能直接复用",
            "query": {"kind": "url", "normalized_url": norm_url, "stripped_params": stripped},
            "recorded_source": {
                "normalized_url": matched_key,
                "asset_id": record.get("asset_id"),
                "content_sha256": sha,
                "library_root": recorded_lib,
            },
            "warnings": verified.get("warnings", []) + ["来源登记指向的资产包不存在或不可读"],
            "analysis_run": False,
            "network_used": False,
        }

    verified["query"] = {"kind": "url", "normalized_url": norm_url, "stripped_params": stripped}
    verified["matched_source"] = {
        "normalized_url": matched_key,
        "aliases": list(record.get("aliases") or []),
        "title": record.get("title"),
        "platform": record.get("platform"),
        "registered_at": record.get("registered_at"),
        "updated_at": record.get("updated_at"),
    }
    if verified["reusable"]:
        verified["reuse_reason"] = (
            f"下载前命中已登记来源（{matched_key}），并已核验磁盘资产与完整 SHA-256，"
            f"可直接打开原包与总览帧板，无需重新下载或分析"
        )
    else:
        verified["reuse_reason"] = (
            f"命中已登记来源（{matched_key}），但对应资产包当前不可直接复用（{verified['action']}）"
        )
    return verified


def lookup_by_id(
    query_id: str,
    *,
    extra_library_roots: list[str | Path] | None = None,
    run_signature_obj: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Lookup by full asset_id, full 64-hex SHA-256, or short hex prefix (>=6 hex chars)."""
    raw = query_id.strip()
    if not raw:
        raise RegistryError("查询 ID 不能为空")

    hex_part = raw[6:].lower() if raw.lower().startswith("asset_") else raw.lower()
    if len(hex_part) == 64 and _HEX_RE.match(hex_part):
        res = lookup_by_sha256(
            hex_part, extra_library_roots=extra_library_roots, run_signature_obj=run_signature_obj
        )
        res["query"] = {"kind": "id", "value": raw}
        return res

    if not _HEX_RE.match(hex_part):
        raise RegistryError(f"无效的资产 ID 或短哈希前缀（至少 6 位十六进制）: {raw}")

    reg = _empty_registry()
    warnings: list[str] = []
    try:
        reg = load_registry()
    except RegistryError as exc:
        warnings.append(str(exc))

    by_sha: dict[str, list[dict[str, Any]]] = {}
    for lib in candidate_libraries(extra_library_roots):
        if not lib.is_dir():
            continue
        entries, lib_warns = _iter_library_asset_records(lib)
        warnings.extend(lib_warns)
        for aid, rec_sha in entries:
            aid_hex = aid[6:].lower() if aid.lower().startswith("asset_") else aid.lower()
            sha_low = (rec_sha or "").lower()
            if not (aid_hex.startswith(hex_part) or sha_low.startswith(hex_part) or aid == raw):
                continue
            inspected = inspect_package_on_disk(
                lib, aid, run_signature_obj=run_signature_obj, registry_snapshot=reg
            )
            if not inspected.get("exists"):
                continue
            full_sha = (inspected.get("content_sha256") or "").lower()
            if not full_sha:
                continue
            if not (full_sha.startswith(hex_part) or aid == raw):
                continue
            by_sha.setdefault(full_sha, []).append(inspected)

    if not by_sha:
        return {
            "found": False,
            "reusable": False,
            "collision": False,
            "status": "not_found",
            "query": {"kind": "id", "value": raw},
            "candidates": [],
            "warnings": warnings,
            "analysis_run": False,
            "network_used": False,
        }

    if len(by_sha) > 1:
        candidates = []
        for full_sha, items in sorted(by_sha.items()):
            first = items[0]
            candidates.append({
                "asset_id": first["asset_id"],
                "content_sha256": full_sha,
                "display_name": first["display_name"],
                "library_root": first["library_root"],
                "package_dir": first["package_dir"],
            })
        return {
            "found": False,
            "reusable": False,
            "collision": True,
            "status": "ambiguous_short_hash",
            "reason": f"短哈希前缀 '{raw}' 命中 {len(by_sha)} 个不同完整 SHA-256 资产，请提供完整 SHA-256 或更长前缀确认",
            "query": {"kind": "id", "value": raw},
            "candidates": candidates,
            "warnings": warnings,
            "analysis_run": False,
            "network_used": False,
        }

    only_sha = next(iter(by_sha))
    res = lookup_by_sha256(
        only_sha, extra_library_roots=extra_library_roots, run_signature_obj=run_signature_obj
    )
    res["collision"] = False
    res["query"] = {"kind": "id", "value": raw}
    return res


def register_source_url(
    raw_url: str,
    asset_id: str,
    library_root: str | Path,
    *,
    aliases: list[str] | None = None,
    title: str | None = None,
    platform: str | None = None,
    refresh: bool = False,
) -> dict[str, Any]:
    """Explicitly associate a normalized URL (and optional aliases) with a verified asset."""
    norm_url, stripped = normalize_source_url(raw_url)
    norm_aliases: list[str] = []
    for alias in aliases or []:
        if alias and alias.strip():
            a_norm, a_stripped = normalize_source_url(alias)
            stripped.extend(a_stripped)
            if a_norm != norm_url and a_norm not in norm_aliases:
                norm_aliases.append(a_norm)

    lib = Path(library_root).expanduser().resolve()
    inspected = inspect_package_on_disk(lib, asset_id)
    if not inspected.get("exists") or not inspected.get("content_sha256"):
        raise RegistryError(f"找不到有效资产包或缺少完整 SHA-256: {asset_id} @ {lib}")
    content_sha256 = inspected["content_sha256"]

    def _mutate(reg: dict[str, Any]):
        _upsert_library_entry(reg, lib, lib.parent if lib.name == "library" else lib)
        sources = reg["sources"]
        existing = sources.get(norm_url)
        now = _utc_now()

        if isinstance(existing, dict) and existing.get("content_sha256") != content_sha256:
            if not refresh:
                return {
                    "status": "source_content_changed",
                    "conflict": True,
                    "updated": False,
                    "reason": "该来源 URL 已关联到不同完整 SHA-256 的资产；如需确认来源已更新，请显式传入 --refresh",
                    "normalized_url": norm_url,
                    "stripped_params": sorted(set(stripped)),
                    "previous": {
                        "asset_id": existing.get("asset_id"),
                        "content_sha256": existing.get("content_sha256"),
                        "library_root": existing.get("library_root"),
                        "updated_at": existing.get("updated_at"),
                    },
                    "proposed": {
                        "asset_id": asset_id,
                        "content_sha256": content_sha256,
                        "library_root": str(lib),
                    },
                }
            history = list(existing.get("history") or [])
            history.append({
                "asset_id": existing.get("asset_id"),
                "content_sha256": existing.get("content_sha256"),
                "library_root": existing.get("library_root"),
                "recorded_at": existing.get("updated_at") or existing.get("registered_at") or now,
                "reason": "superseded_by_refresh",
            })
            merged_aliases = list(dict.fromkeys([*(existing.get("aliases") or []), *norm_aliases]))
            sources[norm_url] = {
                "normalized_url": norm_url,
                "aliases": merged_aliases,
                "asset_id": asset_id,
                "content_sha256": content_sha256,
                "library_root": str(lib),
                "title": title or existing.get("title") or inspected.get("display_name"),
                "platform": platform or existing.get("platform"),
                "registered_at": existing.get("registered_at") or now,
                "updated_at": now,
                "history": history,
            }
            return {
                "status": "refreshed",
                "conflict": False,
                "updated": True,
                "normalized_url": norm_url,
                "stripped_params": sorted(set(stripped)),
                "record": sources[norm_url],
            }

        merged_aliases = list(dict.fromkeys([*((existing or {}).get("aliases") or []), *norm_aliases]))
        history = list((existing or {}).get("history") or [])
        sources[norm_url] = {
            "normalized_url": norm_url,
            "aliases": merged_aliases,
            "asset_id": asset_id,
            "content_sha256": content_sha256,
            "library_root": str(lib),
            "title": title or (existing or {}).get("title") or inspected.get("display_name"),
            "platform": platform or (existing or {}).get("platform"),
            "registered_at": (existing or {}).get("registered_at") or now,
            "updated_at": now,
            "history": history,
        }
        return {
            "status": "registered",
            "conflict": False,
            "updated": True,
            "normalized_url": norm_url,
            "stripped_params": sorted(set(stripped)),
            "record": sources[norm_url],
        }

    return _locked_registry_update(_mutate, backup=False)


def register_library(path: str | Path, *, label: str | None = None) -> dict[str, Any]:
    """Register an existing library in place (no move/delete/merge of packages or supplements)."""
    lib_root, out_root = _canonical_library_and_output(path)
    if not lib_root.is_dir() or not ((lib_root / "packages").is_dir() or (lib_root / "index.json").is_file()):
        raise RegistryError(f"找不到已有 Reelpack 资产库（缺少 packages/ 或 index.json）: {lib_root}")

    entries, scan_warnings = _iter_library_asset_records(lib_root)
    verified_assets = []
    for aid, _ in entries:
        info = inspect_package_on_disk(lib_root, aid)
        if info.get("exists"):
            verified_assets.append({
                "asset_id": info["asset_id"],
                "content_sha256": info["content_sha256"],
                "display_name": info["display_name"],
                "analysis_status": info["analysis_status"],
                "media_status": info["media_status"],
                "overview_ready": info["overview_ready"],
            })

    def _mutate(reg: dict[str, Any]):
        # Detect cross-library duplicate content before adding, without moving or deleting anything.
        other_by_sha: dict[str, list[dict[str, Any]]] = {}
        for existing_lib in reg.get("libraries") or []:
            other_root = Path(existing_lib["library_root"])
            if other_root == lib_root or not other_root.is_dir():
                continue
            other_entries, _ = _iter_library_asset_records(other_root)
            for other_aid, other_sha in other_entries:
                if other_sha:
                    other_by_sha.setdefault(other_sha, []).append({
                        "library_root": str(other_root),
                        "asset_id": other_aid,
                        "primary_library": bool(existing_lib.get("primary")),
                    })

        duplicates = []
        for item in verified_assets:
            sha = item.get("content_sha256")
            if sha and sha in other_by_sha:
                existing_locs = other_by_sha[sha]
                primary_candidate = next((x for x in existing_locs if x["primary_library"]), existing_locs[0])
                duplicates.append({
                    "content_sha256": sha,
                    "candidate_primary": primary_candidate,
                    "alias_locations": [
                        {"library_root": str(lib_root), "asset_id": item["asset_id"]},
                        *[x for x in existing_locs if x is not primary_candidate],
                    ],
                    "action_taken": "recorded_in_place_no_delete_or_merge",
                })

        is_first = not reg.get("default_library_root") and not reg.get("libraries")
        entry = _upsert_library_entry(reg, lib_root, out_root, label=label, primary=True if is_first else None)
        return {
            "status": "registered",
            "moved_or_deleted": False,
            "registry_path": str(registry_path()),
            "library": entry,
            "asset_count": len(verified_assets),
            "assets": verified_assets,
            "duplicates": duplicates,
            "warnings": scan_warnings,
        }

    return _locked_registry_update(_mutate, backup=True)


def verify_library(library_root: str | Path, *, rebuild_index: bool = False) -> dict[str, Any]:
    """Verify index vs real packages on disk; optionally rebuild corrupt index after backup."""
    lib = Path(library_root).expanduser().resolve()
    if not lib.is_dir():
        raise RegistryError(f"资产库目录不存在: {lib}")

    index_path = lib / "index.json"
    packages_dir = lib / "packages"
    issues: list[dict[str, Any]] = []
    index_corrupt = False
    indexed_assets: dict[str, Any] = {}

    if index_path.exists():
        idx, err = _read_json_obj(index_path)
        if idx is None or not isinstance(idx.get("assets"), dict):
            index_corrupt = True
            issues.append({"kind": "corrupt_index", "path": str(index_path), "detail": err or "invalid assets map"})
        else:
            indexed_assets = idx["assets"]
    else:
        issues.append({"kind": "missing_index", "path": str(index_path), "detail": "index.json 缺失"})

    disk_packages: dict[str, dict[str, Any]] = {}
    if packages_dir.is_dir():
        for folder in sorted(packages_dir.iterdir()):
            if not folder.is_dir() or folder.is_symlink() or not folder.name.startswith("asset_"):
                continue
            aid = folder.name
            info = inspect_package_on_disk(lib, aid)
            disk_packages[aid] = info
            if not info.get("exists"):
                issues.append({"kind": "corrupt_package", "asset_id": aid, "detail": "; ".join(info.get("warnings", []))})
                continue
            if info["media_status"] != "available":
                issues.append({"kind": "media_offline", "asset_id": aid, "detail": "归档原片缺失"})
            if info["analysis_status"] in ("missing", "failed"):
                issues.append({"kind": "analysis_unavailable", "asset_id": aid, "detail": f"status={info['analysis_status']}"})
            elif not info["reusable"]:
                issues.append({"kind": "analysis_incomplete", "asset_id": aid, "detail": "; ".join(info.get("warnings", []))})
            if not info["overview_ready"]:
                issues.append({"kind": "missing_overview", "asset_id": aid, "detail": "缺少 1 FPS 总览，可单独补齐"})
            if not index_corrupt and aid not in indexed_assets:
                issues.append({"kind": "unindexed_package", "asset_id": aid, "detail": "磁盘有包但 index.json 未登记"})

    for aid, rec in indexed_assets.items():
        if aid not in disk_packages:
            issues.append({"kind": "missing_package", "asset_id": aid, "detail": "index.json 登记了不存在的资产包"})
        elif isinstance(rec, dict) and rec.get("content_sha256") and disk_packages[aid].get("content_sha256"):
            if rec["content_sha256"] != disk_packages[aid]["content_sha256"]:
                issues.append({"kind": "sha256_mismatch", "asset_id": aid, "detail": "索引 SHA-256 与 asset.json 不一致"})

    rebuilt = False
    backup_path = None
    if rebuild_index:
        lock_file = lib / ".index.lock"
        if lock_file.is_symlink():
            raise RegistryError(f"资产导入锁为符号链接，拒绝写入: {lock_file}")
        fd = os.open(lock_file, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            if index_path.exists():
                stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
                backup_path = lib / f"index.json.bak.{stamp}"
                shutil.copy2(index_path, backup_path)
            new_assets = {}
            for aid, info in sorted(disk_packages.items()):
                if not info.get("exists") or not info.get("content_sha256"):
                    continue
                new_assets[aid] = {
                    "asset_id": aid,
                    "content_sha256": info["content_sha256"],
                    "created_at": info.get("created_at") or _utc_now(),
                    "package_relative_path": str(Path("packages") / aid),
                }
            _atomic_json_write(index_path, {
                "index_version": INDEX_VERSION,
                "schema_version": SCHEMA_VERSION,
                "assets": new_assets,
            })
            rebuilt = True
        finally:
            os.close(fd)

    return {
        "library_root": str(lib),
        "index_corrupt": index_corrupt,
        "rebuilt_index": rebuilt,
        "index_backup_path": str(backup_path) if backup_path else None,
        "healthy": (not index_corrupt and not any(i["kind"] in ("corrupt_index", "corrupt_package", "missing_package", "sha256_mismatch") for i in issues)),
        "package_count": len(disk_packages),
        "issue_count": len(issues),
        "issues": issues,
        "packages": list(disk_packages.values()),
    }


def list_history(
    *,
    query: str = "",
    limit: int = 50,
    extra_library_roots: list[str | Path] | None = None,
) -> dict[str, Any]:
    """Read-only cross-library history catalog searchable by URL, short ID, SHA-256, or title."""
    reg = _empty_registry()
    warnings: list[str] = []
    try:
        reg = load_registry()
    except RegistryError as exc:
        warnings.append(str(exc))

    needle = query.strip().casefold()
    norm_needle = None
    if needle.startswith(("http://", "https://")):
        try:
            norm_needle, _ = normalize_source_url(query.strip())
            norm_needle = norm_needle.casefold()
        except RegistryError:
            norm_needle = None

    items: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, str]] = set()
    libs = candidate_libraries(extra_library_roots)
    for lib in libs:
        if not lib.is_dir():
            continue
        entries, lib_warns = _iter_library_asset_records(lib)
        warnings.extend(lib_warns)
        for aid, _ in entries:
            key = (str(lib), aid)
            if key in seen_keys:
                continue
            seen_keys.add(key)
            info = inspect_package_on_disk(lib, aid, registry_snapshot=reg)
            if not info.get("exists"):
                continue
            haystack = [
                info["asset_id"],
                info.get("short_id") or "",
                info.get("content_sha256") or "",
                info.get("display_name") or "",
                info.get("library_root") or "",
                *(info.get("source_aliases") or []),
            ]
            if needle:
                matched = any(needle in str(val).casefold() for val in haystack)
                if not matched and norm_needle:
                    matched = any(norm_needle in str(val).casefold() for val in haystack)
                if not matched:
                    continue
            items.append({
                "asset_id": info["asset_id"],
                "short_id": info["short_id"],
                "content_sha256": info["content_sha256"],
                "display_name": info["display_name"],
                "created_at": info["created_at"],
                "library_root": info["library_root"],
                "package_dir": info["package_dir"],
                "markdown_path": info["markdown_path"],
                "analysis_status": info["analysis_status"],
                "analysis_version": info["analysis_version"],
                "media_status": info["media_status"],
                "overview_ready": info["overview_ready"],
                "source_aliases": info["source_aliases"],
            })

    items.sort(key=lambda x: (x.get("created_at") or "", x["asset_id"]), reverse=True)
    defaults = resolve_default_paths()
    return {
        "query": query,
        "registry_path": str(registry_path()),
        "default_output_root": defaults["output_root"],
        "default_library_root": defaults["library_root"],
        "libraries_checked": [str(lib) for lib in libs],
        "total_matched": len(items),
        "count": min(len(items), limit),
        "items": items[:limit],
        "warnings": warnings,
        "analysis_run": False,
        "network_used": False,
    }


def library_info() -> dict[str, Any]:
    """Read-only summary of persistent library configuration and registered libraries."""
    defaults = resolve_default_paths()
    warnings: list[str] = []
    try:
        reg = load_registry()
    except RegistryError as exc:
        reg = _empty_registry()
        warnings.append(str(exc))
    return {
        "registry_path": str(registry_path()),
        "registry_exists": registry_path().is_file(),
        "default_output_root": defaults["output_root"],
        "default_library_root": defaults["library_root"],
        "resolution_source": defaults["source"],
        "registered_libraries": reg.get("libraries") or [],
        "registered_sources_count": len(reg.get("sources") or {}),
        "warnings": warnings,
        "analysis_run": False,
        "network_used": False,
    }
