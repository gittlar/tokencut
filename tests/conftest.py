"""Pytest fixtures generating deterministic synthetic lecture & coding videos."""

from __future__ import annotations

import subprocess
from pathlib import Path

import cv2
import numpy as np
import pytest

from tokencut.media import get_ffmpeg_binary


def _draw_slide(
    bg_bgr: tuple[int, int, int],
    title: str,
    shape: str,
    seed: int,
    extra_terminal: bool = False,
) -> np.ndarray:
    """Render a 640x360 synthetic slide with subtle deterministic background texture."""
    img = np.full((360, 640, 3), bg_bgr, dtype=np.uint8)
    rng = np.random.default_rng(seed)
    noise = rng.integers(-3, 4, size=img.shape, dtype=np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    cv2.putText(img, title, (40, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)

    if shape == "circle":
        cv2.circle(img, (320, 210), 75, (235, 235, 235), -1)
    elif shape == "rect":
        cv2.rectangle(img, (180, 130), (460, 290), (240, 240, 240), -1)
    elif shape == "triangle":
        pts = np.array([[320, 120], [200, 290], [440, 290]], dtype=np.int32)
        cv2.fillPoly(img, [pts], (0, 230, 255))
    elif shape == "ide":
        # Dark editor pane on left, empty terminal area on bottom-right
        cv2.rectangle(img, (30, 100), (380, 330), (50, 55, 65), -1)
        for line_i in range(6):
            y = 125 + line_i * 30
            cv2.line(img, (50, y), (290 - line_i * 20, y), (180, 220, 180), 4)
        if extra_terminal:
            # Localized terminal popup in bottom-right (~18% area)
            cv2.rectangle(img, (395, 190), (620, 340), (245, 245, 245), -1)
            cv2.putText(
                img, "TESTS PASSED", (410, 270), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (20, 120, 20), 2
            )
    elif shape == "summary":
        cv2.rectangle(img, (80, 120), (560, 300), (255, 255, 255), 4)
        cv2.putText(img, "KEY TAKEAWAYS", (165, 220), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 3)

    return img


@pytest.fixture(scope="session")
def synthetic_lecture_bundle(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    """Generate a 60-second synthetic MP4 (with audio) and matching SRT file."""
    tmp_dir = tmp_path_factory.mktemp("synthetic_media")
    raw_video = tmp_dir / "raw_no_audio.mp4"
    final_video = tmp_dir / "lecture_60s.mp4"
    srt_path = tmp_dir / "lecture_60s.srt"

    fps = 10
    duration_sec = 60
    total_frames = fps * duration_sec

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(raw_video), fourcc, float(fps), (640, 360))
    if not writer.isOpened():
        raise RuntimeError("OpenCV VideoWriter failed to open.")

    try:
        for frame_idx in range(total_frames):
            sec = frame_idx / fps
            # Tiny jitter seed per frame to verify noise rejection inside static segments
            jitter = frame_idx % 2
            if sec < 12.0:
                frame = _draw_slide((140, 50, 20), "SLIDE 1: INTRO", "circle", seed=10 + jitter)
            elif sec < 24.0:
                frame = _draw_slide((25, 110, 35), "SLIDE 2: ARCHITECTURE", "rect", seed=20 + jitter)
            elif sec < 36.0:
                frame = _draw_slide((120, 30, 110), "SLIDE 3: BENCHMARK", "triangle", seed=30 + jitter)
            elif sec < 48.0:
                frame = _draw_slide(
                    (30, 32, 38),
                    "SLIDE 4: LIVE CODE",
                    "ide",
                    seed=40 + jitter,
                    extra_terminal=(sec >= 42.0),
                )
            else:
                frame = _draw_slide((20, 75, 200), "SLIDE 5: SUMMARY", "summary", seed=50 + jitter)
            writer.write(frame)
    finally:
        writer.release()

    # Mux a synthetic sine-wave audio track with ffmpeg so has_audio=True is tested end-to-end
    ffmpeg = get_ffmpeg_binary()
    proc = subprocess.run(
        [
            ffmpeg,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(raw_video),
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency=440:duration={duration_sec}",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-shortest",
            str(final_video),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0 or not final_video.is_file():
        raise RuntimeError(f"Failed to mux synthetic audio: {proc.stderr}")

    srt_content = """1
00:00:01,000 --> 00:00:08,000
Welcome everyone to the architecture overview.

2
00:00:18,000 --> 00:00:22,000
Look at this chart carefully to see the latency drop.

3
00:00:38,000 --> 00:00:46,000
Now running the test suite in the bottom-right terminal.

4
00:00:50,000 --> 00:00:58,000
And here are our final takeaways.
"""
    srt_path.write_text(srt_content, encoding="utf-8")
    return final_video, srt_path
