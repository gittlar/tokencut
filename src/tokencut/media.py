"""Media probing, timestamp parsing, chapters extraction, and FFmpeg integration."""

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
_CHAPTER_LINE_RE = re.compile(r"Chapter\s+#\d+:\d+:\s*start\s+(\d+(?:\.\d+)?),\s*end\s+(\d+(?:\.\d+)?)")
_CHAPTER_TITLE_RE = re.compile(r"^\s*title\s*:\s*(.+)$", re.IGNORECASE)
_SHORTHAND_TS_RE = re.compile(
    r"^(?:(\d+(?:\.\d+)?)h)?\s*(?:(\d+(?:\.\d+)?)m)?\s*(?:(\d+(?:\.\d+)?)s)?$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Chapter:
    """Video chapter marker."""

    start: float
    end: float
    title: str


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
    chapters: tuple[Chapter, ...] = ()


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


def parse_timestamp(value: str | float | int) -> float:
    """Parse seconds, `MM:SS`, `HH:MM:SS`, or shorthand like `1h20m30s` into float seconds."""
    if isinstance(value, bool):
        raise ValueError("Timestamp cannot be a boolean.")
    if isinstance(value, (int, float)):
        sec = float(value)
        if sec < 0:
            raise ValueError(f"Timestamp must be non-negative, got {value!r}.")
        return sec

    text = str(value).strip()
    if not text:
        raise ValueError("Timestamp cannot be empty.")

    if ":" in text:
        parts = text.split(":")
        if len(parts) not in (2, 3):
            raise ValueError(f"Invalid timestamp {value!r}; expected MM:SS or HH:MM:SS.")
        try:
            nums = [float(p) for p in parts]
        except ValueError as exc:
            raise ValueError(f"Invalid timestamp {value!r}.") from exc
        if any(n < 0 for n in nums):
            raise ValueError(f"Timestamp must be non-negative, got {value!r}.")
        if len(nums) == 2:
            return nums[0] * 60.0 + nums[1]
        return nums[0] * 3600.0 + nums[1] * 60.0 + nums[2]

    try:
        sec = float(text)
        if sec < 0:
            raise ValueError(f"Timestamp must be non-negative, got {value!r}.")
        return sec
    except ValueError:
        pass

    m = _SHORTHAND_TS_RE.fullmatch(text)
    if m and any(m.groups()):
        hours = float(m.group(1) or 0.0)
        minutes = float(m.group(2) or 0.0)
        secs = float(m.group(3) or 0.0)
        return hours * 3600.0 + minutes * 60.0 + secs

    raise ValueError(f"Invalid timestamp {value!r}; expected seconds, HH:MM:SS, or 1h20m30s.")


def _parse_ffmpeg_chapters(stderr: str) -> tuple[Chapter, ...]:
    """Extract embedded chapter markers from `ffmpeg -i` stderr output."""
    lines = stderr.splitlines()
    chapters: list[Chapter] = []
    idx = 0
    while idx < len(lines):
        m = _CHAPTER_LINE_RE.search(lines[idx])
        if m:
            start = float(m.group(1))
            end = float(m.group(2))
            title = f"Chapter {len(chapters) + 1}"
            for lookahead in range(idx + 1, min(idx + 5, len(lines))):
                if _CHAPTER_LINE_RE.search(lines[lookahead]):
                    break
                tm = _CHAPTER_TITLE_RE.match(lines[lookahead])
                if tm:
                    title = tm.group(1).strip() or title
                    break
            if end >= start:
                chapters.append(Chapter(start=start, end=end, title=title))
        idx += 1
    chapters.sort(key=lambda c: c.start)
    return tuple(chapters)


def _parse_ffmpeg_metadata(
    video_path: Path,
) -> tuple[float | None, bool, tuple[int, int] | None, tuple[Chapter, ...]]:
    """Run `ffmpeg -i` (without ffprobe) to inspect duration, audio presence, dimensions, and chapters."""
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

    chapters = _parse_ffmpeg_chapters(stderr)
    return duration_sec, has_audio, dims, chapters


def probe_video(path: Path) -> VideoInfo:
    """Probe video dimensions, FPS, duration, audio availability, and chapters."""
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

    ff_duration, has_audio, ff_dims, chapters = _parse_ffmpeg_metadata(video_path)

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
        chapters=chapters,
    )


def extract_audio_wav(
    video_path: Path,
    output_wav: Path,
    start_sec: float | None = None,
    end_sec: float | None = None,
) -> Path:
    """Extract mono 16kHz PCM WAV audio (optionally sliced to [start_sec, end_sec])."""
    ffmpeg = get_ffmpeg_binary()
    output_wav = Path(output_wav)
    output_wav.parent.mkdir(parents=True, exist_ok=True)

    cmd: list[str] = [
        ffmpeg,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
    ]
    if start_sec is not None and start_sec > 0:
        cmd.extend(["-ss", f"{start_sec:.3f}"])
    cmd.extend(["-i", str(video_path)])
    if end_sec is not None:
        clip_dur = max(0.1, end_sec - (start_sec or 0.0))
        cmd.extend(["-t", f"{clip_dur:.3f}"])
    cmd.extend(
        [
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-c:a",
            "pcm_s16le",
            str(output_wav),
        ]
    )

    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", check=False)
    if proc.returncode != 0 or not output_wav.is_file():
        raise RuntimeError(f"Failed to extract audio with ffmpeg: {proc.stderr.strip()}")
    return output_wav
