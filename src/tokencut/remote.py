"""Remote video URL probing and downloading via yt-dlp."""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tokencut.media import Chapter, VideoInfo, get_ffmpeg_binary

_MEDIA_EXTENSIONS = (".mp4", ".mkv", ".webm", ".mov", ".m4v")
_SUB_EXTENSIONS = (".vtt", ".srt")


@dataclass(frozen=True)
class RemoteDownload:
    """Artifacts downloaded from a remote video URL."""

    video_path: Path
    subtitle_path: Path | None
    title: str
    video_id: str
    chapters: tuple[Chapter, ...] = ()


def is_url(source: str | Path) -> bool:
    """Return True if `source` looks like an HTTP(S) URL."""
    text = str(source).strip().lower()
    return text.startswith("http://") or text.startswith("https://")


def sanitize_filename(name: str, fallback: str = "remote_video") -> str:
    """Sanitize a remote video title into a safe local filename stem."""
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", name).strip(" ._")
    cleaned = re.sub(r"\s+", "_", cleaned)
    return (cleaned[:80].strip("._") or fallback)


def _import_yt_dlp() -> Any:
    try:
        import yt_dlp

        return yt_dlp
    except ImportError as exc:
        raise ImportError(
            "yt-dlp is not installed. Install it with `pip install tokencut[youtube]` "
            "or `pip install tokencut[all]`."
        ) from exc


def _extract_chapters(info: dict[str, Any]) -> tuple[Chapter, ...]:
    """Parse yt-dlp chapter dicts into sorted Chapter objects."""
    raw = info.get("chapters") or []
    chapters: list[Chapter] = []
    for idx, ch in enumerate(raw):
        if not isinstance(ch, dict):
            continue
        start = ch.get("start_time")
        end = ch.get("end_time")
        if start is None or end is None:
            continue
        start_f = float(start)
        end_f = float(end)
        if end_f < start_f:
            continue
        title = str(ch.get("title") or f"Chapter {idx + 1}").strip()
        chapters.append(Chapter(start=start_f, end=end_f, title=title))
    chapters.sort(key=lambda c: c.start)
    return tuple(chapters)


def probe_remote_video(url: str, proxy: str | None = None) -> VideoInfo:
    """Fetch remote video metadata via yt-dlp without downloading the video."""
    yt_dlp = _import_yt_dlp()
    ydl_opts: dict[str, Any] = {
        "quiet": True,
        "no_warnings": True,
        "nocolor": True,
        "skip_download": True,
        "noplaylist": True,
    }
    if proxy:
        ydl_opts["proxy"] = proxy
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=False)

    title = str(info.get("title") or info.get("id") or "remote_video")
    safe_title = sanitize_filename(title)
    duration = float(info.get("duration") or 0.0)
    fps = float(info.get("fps") or 30.0)
    width = int(info.get("width") or 1280)
    height = int(info.get("height") or 720)
    filesize = int(info.get("filesize") or info.get("filesize_approx") or 0)
    frame_count = int(round(duration * fps)) if duration > 0 else 0
    chapters = _extract_chapters(info)

    return VideoInfo(
        path=Path(f"{safe_title}.mp4"),
        duration_sec=duration,
        fps=fps,
        width=width,
        height=height,
        frame_count=frame_count,
        has_audio=True,
        file_size_bytes=filesize,
        chapters=chapters,
    )


def _pick_best_subtitle(dest_dir: Path, preferred_langs: list[str]) -> Path | None:
    """Select the best downloaded subtitle file in `dest_dir`."""
    candidates = [
        p for p in sorted(dest_dir.iterdir()) if p.is_file() and p.suffix.lower() in _SUB_EXTENSIONS
    ]
    if not candidates:
        return None

    for lang in preferred_langs:
        lang_lower = lang.lower()
        for cand in candidates:
            # yt-dlp names subtitles `<name>.<lang>.vtt`
            parts = [part.lower() for part in cand.stem.split(".")]
            if lang_lower in parts[1:]:
                return cand
    return candidates[0]


def _pick_downloaded_video(dest_dir: Path) -> Path | None:
    """Find the downloaded video file in `dest_dir`."""
    candidates = [
        p
        for p in sorted(dest_dir.iterdir(), key=lambda f: f.stat().st_size, reverse=True)
        if p.is_file() and p.suffix.lower() in _MEDIA_EXTENSIONS
    ]
    return candidates[0] if candidates else None


def download_remote_video(
    url: str,
    dest_dir: Path,
    language: str | None = None,
    fetch_subtitles: bool = True,
    proxy: str | None = None,
    progress_cb: Callable[[float, str], None] | None = None,
) -> RemoteDownload:
    """Download a remote video (<=720p) and optional subtitles into `dest_dir`."""
    yt_dlp = _import_yt_dlp()
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)

    preferred_langs: list[str] = []
    for lang in (language, "en", "ru"):
        if lang and lang not in preferred_langs:
            preferred_langs.append(lang)

    def _hook(data: dict[str, Any]) -> None:
        if progress_cb is None:
            return
        status = data.get("status")
        if status == "downloading":
            total = float(data.get("total_bytes") or data.get("total_bytes_estimate") or 0.0)
            downloaded = float(data.get("downloaded_bytes") or 0.0)
            frac = min(0.95, downloaded / total) if total > 0 else 0.3
            progress_cb(frac, "Downloading remote video")
        elif status == "finished":
            progress_cb(0.96, "Processing downloaded media")

    ydl_opts: dict[str, Any] = {
        "quiet": True,
        "no_warnings": True,
        "nocolor": True,
        "noplaylist": True,
        "ffmpeg_location": get_ffmpeg_binary(),
        "format": "bestvideo[height<=720][ext=mp4]+bestaudio[ext=m4a]/best[height<=720][ext=mp4]/best[height<=720]/best",
        "merge_output_format": "mp4",
        "outtmpl": str(dest_dir / "%(id)s.%(ext)s"),
        "progress_hooks": [_hook],
    }
    if proxy:
        ydl_opts["proxy"] = proxy

    if fetch_subtitles:
        ydl_opts.update(
            {
                "writesubtitles": True,
                "writeautomaticsub": True,
                "subtitlesformat": "vtt/srt/best",
                "subtitleslangs": preferred_langs,
            }
        )

    if progress_cb:
        progress_cb(0.05, "Resolving remote video URL")

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)

    video_id = str(info.get("id") or "video")
    title = str(info.get("title") or video_id)
    video_path = _pick_downloaded_video(dest_dir)
    if video_path is None:
        raise RuntimeError(f"yt-dlp completed without producing a video file in {dest_dir}.")

    subtitle_path = _pick_best_subtitle(dest_dir, preferred_langs) if fetch_subtitles else None
    if progress_cb:
        sub_note = f" + subtitles ({subtitle_path.name})" if subtitle_path else ""
        progress_cb(1.0, f"Downloaded {video_path.name}{sub_note}")

    return RemoteDownload(
        video_path=video_path,
        subtitle_path=subtitle_path,
        title=title,
        video_id=video_id,
        chapters=_extract_chapters(info),
    )
