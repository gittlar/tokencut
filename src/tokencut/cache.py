"""Local compression cache for fast repeat Q&A and re-runs."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path
from typing import Any

from tokencut.config import CompressionConfig
from tokencut.pipeline import CompressionResult, ProgressCallback, compress_video
from tokencut.remote import is_url

_RESULT_FILENAME = "result.json"


def get_cache_root(cache_root: Path | None = None) -> Path:
    """Return cache directory (`cache_root`, `$TOKENCUT_CACHE_DIR`, or `~/.cache/tokencut`)."""
    if cache_root is not None:
        return Path(cache_root).resolve()
    env_dir = os.environ.get("TOKENCUT_CACHE_DIR", "").strip()
    if env_dir:
        return Path(env_dir).resolve()
    return (Path.home() / ".cache" / "tokencut").resolve()


def build_cache_key(source: str | Path, config: CompressionConfig) -> str:
    """Compute a deterministic 16-char SHA-256 cache key from source + compression config."""
    if is_url(source):
        source_payload: dict[str, Any] = {"url": str(source).strip()}
    else:
        src_path = Path(source).resolve()
        st = src_path.stat()
        source_payload = {
            "path": str(src_path),
            "size": st.st_size,
            "mtime_ns": st.st_mtime_ns,
        }

    cfg_dict = config.model_dump(mode="json")
    # `keep_download` does not affect compressed output; `workers` only affects execution parallelism
    cfg_dict.pop("keep_download", None)
    cfg_dict.pop("workers", None)

    if config.subtitles_path is not None and config.subtitles_path.is_file():
        sub_st = config.subtitles_path.resolve().stat()
        cfg_dict["subtitles_meta"] = {
            "path": str(config.subtitles_path.resolve()),
            "mtime_ns": sub_st.st_mtime_ns,
        }

    raw = json.dumps({"source": source_payload, "config": cfg_dict}, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def load_cached_result(cache_dir: Path) -> CompressionResult | None:
    """Load and validate a cached CompressionResult if all referenced artifacts still exist."""
    result_file = Path(cache_dir) / _RESULT_FILENAME
    if not result_file.is_file():
        return None
    try:
        result = CompressionResult.model_validate_json(result_file.read_text(encoding="utf-8"))
    except Exception:
        return None

    required_paths: list[Path] = [result.manifest_path, *result.grid_paths]
    for opt_path in (result.pdf_path, result.mp4_path, result.prompt_path, result.transcript_path):
        if opt_path is not None:
            required_paths.append(opt_path)

    if not all(Path(p).is_file() for p in required_paths):
        return None
    return result


def save_cached_result(cache_dir: Path, result: CompressionResult) -> None:
    """Persist `CompressionResult` metadata inside `cache_dir/result.json`."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    (cache_dir / _RESULT_FILENAME).write_text(result.model_dump_json(indent=2), encoding="utf-8")


def compress_video_cached(
    video_path: Path | str,
    config: CompressionConfig | None = None,
    cache_root: Path | None = None,
    use_cache: bool = True,
    progress_cb: ProgressCallback | None = None,
) -> tuple[CompressionResult, bool]:
    """Compress video or return cached `CompressionResult` `(result, cache_hit)`."""
    cfg = config or CompressionConfig()
    key = build_cache_key(video_path, cfg)
    cache_dir = get_cache_root(cache_root) / key

    if use_cache:
        cached = load_cached_result(cache_dir)
        if cached is not None:
            if progress_cb is not None:
                progress_cb("compose", 1.0, f"Loaded from cache ({key})")
            return cached, True

    result = compress_video(
        video_path=video_path,
        output_dir=cache_dir,
        config=cfg,
        progress_cb=progress_cb,
    )
    save_cached_result(cache_dir, result)
    return result, False


def _dir_size_bytes(directory: Path) -> int:
    return sum(f.stat().st_size for f in directory.rglob("*") if f.is_file())


def list_cache_entries(cache_root: Path | None = None) -> list[dict[str, Any]]:
    """List valid cached TokenCut compression entries sorted by modification time."""
    root = get_cache_root(cache_root)
    if not root.is_dir():
        return []

    entries: list[dict[str, Any]] = []
    dirs = sorted(
        (d for d in root.iterdir() if d.is_dir()),
        key=lambda d: d.stat().st_mtime,
        reverse=True,
    )
    for d in dirs:
        res = load_cached_result(d)
        if res is None:
            continue
        entries.append(
            {
                "key": d.name,
                "video_name": res.video_name,
                "duration_sec": round(res.duration_sec, 1),
                "keyframes_count": res.keyframes_count,
                "grids_count": res.grids_count,
                "size_mb": round(_dir_size_bytes(d) / (1024.0 * 1024.0), 2),
                "path": str(d),
            }
        )
    return entries


def clear_cache(cache_root: Path | None = None) -> int:
    """Remove all cached entries under `cache_root` and return count removed."""
    root = get_cache_root(cache_root)
    if not root.is_dir():
        return 0
    removed = 0
    for item in list(root.iterdir()):
        if item.is_dir():
            shutil.rmtree(item, ignore_errors=True)
            removed += 1
    return removed
