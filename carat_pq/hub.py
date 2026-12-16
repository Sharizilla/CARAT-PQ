"""Hugging Face Hub client utilities for pulling & verifying pre-calibrated CARAT-PQ operators."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
from typing import Any, Dict, List, Optional, Tuple
import urllib.error
import urllib.parse
import urllib.request

DEFAULT_HF_REPO_ID = "Sanicee/CARAT-PQ"
DEFAULT_HF_ENDPOINT = "https://huggingface.co"


def sha256_file(path: str | Path) -> str:
    """Compute hex SHA-256 digest of a local file in 1 MiB streaming chunks."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _default_hub_cache_dir() -> Path:
    custom = os.environ.get("CARAT_HUB_CACHE", "").strip()
    if custom:
        return Path(custom).expanduser()
    hf_home = os.environ.get("HF_HOME", "").strip()
    base = Path(hf_home).expanduser() if hf_home else (Path.home() / ".cache" / "huggingface")
    return base / "carat_pq_hub"


def _resolve_endpoint(endpoint: Optional[str] = None) -> str:
    raw = (endpoint or os.environ.get("HF_ENDPOINT", "") or DEFAULT_HF_ENDPOINT).strip().rstrip("/")
    if not raw:
        return DEFAULT_HF_ENDPOINT
    return raw


def _resolve_auth_headers(url: str, token: Optional[str] = None) -> Dict[str, str]:
    headers: Dict[str, str] = {"User-Agent": "carat-pq-hub/1.0.1"}
    tok = token if token is not None else (
        os.environ.get("HF_TOKEN", "").strip() or os.environ.get("HUGGING_FACE_HUB_TOKEN", "").strip()
    )
    if not tok:
        return headers
    host = (urllib.parse.urlparse(url).hostname or "").strip().lower()
    if host in ("huggingface.co", "hf.co") or host.endswith(".huggingface.co") or host.endswith(".hf.co"):
        headers["Authorization"] = f"Bearer {tok}"
    return headers


def parse_hf_operator_spec(
    operator_id_or_path: str,
    default_repo_id: str = DEFAULT_HF_REPO_ID,
) -> Tuple[str, str]:
    """Parse a suite ID, relative repo path, or ``hf://[owner/repo/]<suite_or_path>`` URI."""
    raw = str(operator_id_or_path).strip()
    if not raw:
        raise ValueError("operator_id_or_path must be a non-empty suite ID, relative path, or hf:// URI")
    if not raw.startswith("hf://"):
        return default_repo_id, raw.lstrip("/")

    rest = raw[len("hf://") :].strip("/")
    if not rest:
        raise ValueError(f"Invalid empty hf:// operator URI: {operator_id_or_path!r}")
    parts = rest.split("/")
    known_subdirs = {"beir_rag", "vision_crossmodal", "million_scale"}
    if len(parts) >= 3 and parts[0] not in known_subdirs:
        repo_id = f"{parts[0]}/{parts[1]}"
        spec = "/".join(parts[2:])
        return repo_id, spec
    return default_repo_id, rest


def _download_url_to_path(
    url: str,
    dst_path: Path,
    token: Optional[str] = None,
    timeout: int = 120,
) -> Path:
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dst_path.with_name(f".{dst_path.name}.{os.getpid()}.part")
    req = urllib.request.Request(url, headers=_resolve_auth_headers(url, token=token), method="GET")
    host = (urllib.parse.urlparse(url).hostname or "").strip().lower()
    opener = (
        urllib.request.build_opener(urllib.request.ProxyHandler({}))
        if host in ("localhost", "::1")
        else urllib.request.build_opener()
    )
    try:
        with opener.open(req, timeout=timeout) as resp, open(tmp_path, "wb") as out_f:
            shutil.copyfileobj(resp, out_f, length=1024 * 1024)
        tmp_path.replace(dst_path)
    except urllib.error.HTTPError as exc:
        tmp_path.unlink(missing_ok=True)
        raise FileNotFoundError(f"Failed to download {url} (HTTP {exc.code} {exc.reason})") from exc
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return dst_path


def _fetch_repo_file(
    rel_path: str,
    *,
    repo_id: str = DEFAULT_HF_REPO_ID,
    revision: str = "main",
    cache_dir: Optional[str | Path] = None,
    force_download: bool = False,
    token: Optional[str] = None,
    endpoint: Optional[str] = None,
    timeout: int = 120,
) -> Path:
    clean_rel = rel_path.strip().lstrip("/")
    if not clean_rel or ".." in Path(clean_rel).parts:
        raise ValueError(f"Unsafe relative repository path: {rel_path!r}")

    resolved_ep = _resolve_endpoint(endpoint)
    root_cache = Path(cache_dir).expanduser() if cache_dir is not None else _default_hub_cache_dir()
    repo_slug = repo_id.replace("/", "__")
    rev_slug = revision.replace("/", "__")
    local_target = root_cache / repo_slug / rev_slug / clean_rel

    if local_target.is_file() and not force_download:
        return local_target

    # Use huggingface_hub when targeting the standard Hub without a custom mock/mirror endpoint
    if endpoint is None and resolved_ep == DEFAULT_HF_ENDPOINT:
        try:
            non_tty = (not sys.stderr.isatty()) or (
                os.environ.get("NO_TQDM", "").strip().lower() in {"1", "true", "yes"}
            )
            if non_tty:
                os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
                os.environ.setdefault("HF_XET_PRINT_PROGRESS", "0")
            import huggingface_hub  # type: ignore[import-not-found]

            if non_tty and hasattr(huggingface_hub, "utils") and hasattr(
                huggingface_hub.utils, "disable_progress_bars"
            ):
                huggingface_hub.utils.disable_progress_bars()
            dl_path = Path(
                huggingface_hub.hf_hub_download(
                    repo_id=repo_id,
                    filename=clean_rel,
                    repo_type="model",
                    revision=revision,
                    cache_dir=str(root_cache / "hf_cache"),
                    force_download=force_download,
                    token=token,
                )
            )
            return dl_path
        except ImportError:
            pass

    q_rev = urllib.parse.quote(revision, safe="")
    q_rel = "/".join(urllib.parse.quote(seg, safe="") for seg in clean_rel.split("/"))
    url = f"{resolved_ep}/{repo_id}/resolve/{q_rev}/{q_rel}"
    return _download_url_to_path(url, local_target, token=token, timeout=timeout)


def fetch_hub_manifest(
    repo_id: str = DEFAULT_HF_REPO_ID,
    *,
    revision: str = "main",
    cache_dir: Optional[str | Path] = None,
    force_download: bool = False,
    token: Optional[str] = None,
    endpoint: Optional[str] = None,
) -> Dict[str, Any]:
    """Download and parse ``MANIFEST.json`` from the CARAT-PQ Hugging Face repository."""
    mf_path = _fetch_repo_file(
        "MANIFEST.json",
        repo_id=repo_id,
        revision=revision,
        cache_dir=cache_dir,
        force_download=force_download,
        token=token,
        endpoint=endpoint,
    )
    data = json.loads(mf_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("operators"), list):
        raise ValueError(f"Malformed CARAT-PQ MANIFEST.json downloaded from {repo_id}")
    return data


def list_hub_operators(
    repo_id: str = DEFAULT_HF_REPO_ID,
    *,
    domain: Optional[str] = None,
    revision: str = "main",
    cache_dir: Optional[str | Path] = None,
    token: Optional[str] = None,
    endpoint: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """List pre-calibrated CARAT-PQ operators indexed in ``MANIFEST.json`` on Hugging Face Hub."""
    manifest = fetch_hub_manifest(
        repo_id=repo_id,
        revision=revision,
        cache_dir=cache_dir,
        token=token,
        endpoint=endpoint,
    )
    ops: List[Dict[str, Any]] = list(manifest["operators"])
    if domain:
        needle = domain.strip().lower()
        ops = [
            op
            for op in ops
            if needle in str(op.get("domain", "")).lower()
            or needle in str(op.get("path", "")).lower()
            or needle in str(op.get("suite_id", "")).lower()
        ]
    return ops


def resolve_hub_operator_entry(
    operator_id_or_path: str,
    manifest: Dict[str, Any],
) -> Dict[str, Any]:
    """Resolve a suite ID, filename, or relative path against ``MANIFEST.json``."""
    _, spec = parse_hf_operator_spec(operator_id_or_path)
    norm = spec.strip().lstrip("/")
    stem = norm[: -len(".safetensors")] if norm.endswith(".safetensors") else norm
    base_stem = Path(stem).name

    ops: List[Dict[str, Any]] = list(manifest.get("operators", []))
    for op in ops:
        op_id = str(op.get("suite_id", ""))
        op_path = str(op.get("path", ""))
        op_base = Path(op_path).name
        op_stem = op_base[: -len(".safetensors")] if op_base.endswith(".safetensors") else op_base
        if norm in (op_id, op_path, op_base) or stem in (op_id, op_stem) or base_stem in (op_id, op_stem):
            return dict(op)

    low = base_stem.lower()
    partial = [op for op in ops if low in str(op.get("suite_id", "")).lower()]
    if len(partial) == 1:
        return dict(partial[0])

    avail = [str(op.get("suite_id", "")) for op in ops]
    hint = partial[:5] if partial else avail[:6]
    hint_ids = ", ".join(str(x["suite_id"] if isinstance(x, dict) else x) for x in hint)
    raise ValueError(
        f"Unknown CARAT-PQ Hub operator {operator_id_or_path!r} (total available={len(avail)}; "
        f"examples: {hint_ids}). Run `carat-pq hub-list` to view all suite IDs."
    )


def download_hub_operator(
    operator_id_or_path: str,
    *,
    repo_id: str = DEFAULT_HF_REPO_ID,
    revision: str = "main",
    cache_dir: Optional[str | Path] = None,
    verify_sha256: bool = True,
    force_download: bool = False,
    token: Optional[str] = None,
    endpoint: Optional[str] = None,
) -> Tuple[Path, Optional[Dict[str, Any]]]:
    """Download a pre-calibrated ``.safetensors`` operator from Hugging Face Hub and verify its SHA-256."""
    parsed_repo, spec = parse_hf_operator_spec(operator_id_or_path, default_repo_id=repo_id)
    entry: Optional[Dict[str, Any]] = None
    rel_path = spec

    try:
        manifest = fetch_hub_manifest(
            repo_id=parsed_repo,
            revision=revision,
            cache_dir=cache_dir,
            force_download=force_download,
            token=token,
            endpoint=endpoint,
        )
        entry = resolve_hub_operator_entry(spec, manifest)
        rel_path = str(entry["path"])
    except FileNotFoundError:
        if not rel_path.endswith(".safetensors"):
            raise
        if verify_sha256:
            raise ValueError(
                f"MANIFEST.json not found in {parsed_repo}; pass verify_sha256=False to load unindexed .safetensors"
            )

    local_path = _fetch_repo_file(
        rel_path,
        repo_id=parsed_repo,
        revision=revision,
        cache_dir=cache_dir,
        force_download=force_download,
        token=token,
        endpoint=endpoint,
    )

    if verify_sha256 and entry is not None and entry.get("sha256"):
        expected = str(entry["sha256"]).strip().lower()
        actual = sha256_file(local_path).lower()
        if actual != expected and not force_download:
            local_path = _fetch_repo_file(
                rel_path,
                repo_id=parsed_repo,
                revision=revision,
                cache_dir=cache_dir,
                force_download=True,
                token=token,
                endpoint=endpoint,
            )
            actual = sha256_file(local_path).lower()
        if actual != expected:
            try:
                local_path.unlink(missing_ok=True)
            except OSError:
                pass
            raise ValueError(
                f"SHA-256 integrity check failed for {rel_path}: expected {expected}, got {actual}"
            )

    return local_path, entry
