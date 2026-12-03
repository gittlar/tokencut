"""Media probing and FFmpeg binary integration."""

from __future__ import annotations

import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import cv2

_DURATION_RE = re.compile(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)")
_AUDIO_RE = re.compile(r"Stream\s+#\d+:\d+.*:\s+Audio:")
_VIDEO_RES_RE = re.compile(r"Stream\s+#\d+:\d+.*:\s+Video:.*?(\d{2,5})x(\d{2,5})")


@dataclass(frozen=True)
class VideoInfo:
    """Metadata describing a source video file."""

    path: Path
    duration_sec: float
    fps: float
    width: int
    height: int
    frame_count: int
    has_audio: bool
    file_size_bytes: int


def get_ffmpeg_binary() -> str:
    """Return path to an ffmpeg executable (system PATH first, then imageio-ffmpeg)."""
    system_ffmpeg = shutil.which("ffmpeg")
    if system_ffmpeg:
        return system_ffmpeg

    try:
        import imageio_ffmpeg

        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if exe and Path(exe).exists():
            return exe
    except Exception as exc:  # pragma: no cover - defensive fallback
        raise RuntimeError(
            "ffmpeg not found on PATH and imageio-ffmpeg could not provide a binary."
        ) from exc

    raise RuntimeError("ffmpeg binary could not be located.")


def format_timestamp(seconds: float) -> str:
    """Format seconds as HH:MM:SS."""
    total_sec = max(0, int(round(seconds)))
    hours, rem = divmod(total_sec, 3600)
    minutes, secs = divmod(rem, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def _parse_ffmpeg_metadata(video_path: Path) -> tuple[float | None, bool, tuple[int, int] | None]:
    """Run `ffmpeg -i` (without ffprobe) to inspect duration, audio presence, and dimensions."""
    ffmpeg = get_ffmpeg_binary()
    proc = subprocess.run(
        [ffmpeg, "-hide_banner", "-i", str(video_path)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    stderr = proc.stderr or ""

    duration_sec: float | None = None
    dur_match = _DURATION_RE.search(stderr)
    if dur_match:
        h = int(dur_match.group(1))
        m = int(dur_match.group(2))
        s = float(dur_match.group(3))
        duration_sec = h * 3600.0 + m * 60.0 + s

    has_audio = bool(_AUDIO_RE.search(stderr))

    dims: tuple[int, int] | None = None
    res_match = _VIDEO_RES_RE.search(stderr)
    if res_match:
        dims = (int(res_match.group(1)), int(res_match.group(2)))

    return duration_sec, has_audio, dims


def probe_video(path: Path) -> VideoInfo:
    """Probe video dimensions, FPS, duration, and audio stream availability."""
    video_path = Path(path).resolve()
    if not video_path.is_file():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video file with OpenCV: {video_path}")

    try:
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    finally:
        cap.release()

    ff_duration, has_audio, ff_dims = _parse_ffmpeg_metadata(video_path)

    if (width <= 0 or height <= 0) and ff_dims:
        width, height = ff_dims

    cv_duration = (frame_count / fps) if (fps > 0 and frame_count > 0) else 0.0
    duration_sec = ff_duration if (ff_duration is not None and ff_duration > 0) else cv_duration

    if fps <= 0:
        fps = (frame_count / duration_sec) if (frame_count > 0 and duration_sec > 0) else 1.0
    if frame_count <= 0 and duration_sec > 0:
        frame_count = int(round(duration_sec * fps))

    return VideoInfo(
        path=video_path,
        duration_sec=duration_sec,
        fps=fps,
        width=width,
        height=height,
        frame_count=frame_count,
        has_audio=has_audio,
        file_size_bytes=video_path.stat().st_size,
    )


def extract_audio_wav(video_path: Path, output_wav: Path) -> Path:
    """Extract mono 16kHz PCM WAV audio from video for speech transcription."""
    ffmpeg = get_ffmpeg_binary()
    output_wav = Path(output_wav)
    output_wav.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        ffmpeg,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(video_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-c:a",
        "pcm_s16le",
        str(output_wav),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", check=False)
    if proc.returncode != 0 or not output_wav.is_file():
        raise RuntimeError(f"Failed to extract audio with ffmpeg: {proc.stderr.strip()}")
    return output_wav
