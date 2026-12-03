"""Two-stage high-resolution frame extraction and interval zooming with crop support."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from tokencut.composer import compose_grids
from tokencut.config import CompressionConfig
from tokencut.media import format_timestamp, probe_video
from tokencut.ocr import enhance_frame_for_ocr
from tokencut.sampler import Keyframe, _encode_frame_jpeg, _read_frame_at_timestamp, compute_dhash


@dataclass(frozen=True)
class CropBox:
    """Normalized `[0.0, 1.0]` region-of-interest crop rectangle `(x, y, w, h)`."""

    x: float
    y: float
    w: float
    h: float

    def __post_init__(self) -> None:
        if (
            self.x < 0.0
            or self.y < 0.0
            or self.w <= 0.0
            or self.h <= 0.0
            or (self.x + self.w) > 1.001
            or (self.y + self.h) > 1.001
        ):
            raise ValueError(
                f"Invalid crop box ({self.x}, {self.y}, {self.w}, {self.h}); "
                "values must be normalized in [0, 1] with x+w <= 1 and y+h <= 1."
            )

    @classmethod
    def parse(cls, spec: str) -> CropBox:
        """Parse `'x,y,w,h'` normalized crop string."""
        parts = [p.strip() for p in spec.split(",")]
        if len(parts) != 4:
            raise ValueError(f"Invalid crop spec {spec!r}; expected 'x,y,w,h', e.g. '0.5,0.5,0.5,0.5'.")
        try:
            x, y, w, h = (float(p) for p in parts)
        except ValueError as exc:
            raise ValueError(f"Invalid numeric values in crop spec {spec!r}.") from exc
        return cls(x=x, y=y, w=w, h=h)

    def apply(self, bgr_frame: np.ndarray) -> np.ndarray:
        """Slice pixel ROI from `bgr_frame` cleanly."""
        h_px, w_px = bgr_frame.shape[:2]
        x0 = max(0, min(w_px - 2, int(round(self.x * w_px))))
        y0 = max(0, min(h_px - 2, int(round(self.y * h_px))))
        x1 = max(x0 + 2, min(w_px, int(round((self.x + self.w) * w_px))))
        y1 = max(y0 + 2, min(h_px, int(round((self.y + self.h) * h_px))))
        return bgr_frame[y0:y1, x0:x1]


def extract_hq_frame(
    video_path: Path,
    timestamp_sec: float,
    output_path: Path,
    max_width: int = 1920,
    crop: CropBox | None = None,
    ocr_enhance: bool = False,
) -> dict[str, Any]:
    """Extract a single high-resolution frame at `timestamp_sec`, optionally cropped and OCR-enhanced."""
    src_path = Path(video_path).resolve()
    info = probe_video(src_path)
    clamped_ts = max(0.0, min(float(timestamp_sec), max(0.0, info.duration_sec - 0.05)))

    cap = cv2.VideoCapture(str(src_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {src_path}")

    try:
        ok, frame, _, _ = _read_frame_at_timestamp(
            cap=cap,
            target_sec=clamped_ts,
            use_seek=True,
            fps=info.fps if info.fps > 0 else 25.0,
            current_frame_idx=0,
        )
    finally:
        cap.release()

    if not ok or frame is None:
        raise RuntimeError(f"Could not decode frame near {format_timestamp(clamped_ts)} in {src_path.name}.")

    if crop is not None:
        frame = crop.apply(frame)
    if ocr_enhance:
        frame = cv2.cvtColor(enhance_frame_for_ocr(frame), cv2.COLOR_BGR2GRAY)

    h_px, w_px = frame.shape[:2]
    if w_px > max_width > 0:
        scale = max_width / float(w_px)
        new_h = max(2, int(round(h_px * scale)))
        frame = cv2.resize(frame, (max_width, new_h), interpolation=cv2.INTER_AREA)
        h_px, w_px = frame.shape[:2]

    out_path = Path(output_path).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ok_enc, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    if not ok_enc:
        raise RuntimeError("Failed to encode high-resolution frame as JPEG.")
    out_path.write_bytes(buf.tobytes())

    return {
        "path": str(out_path),
        "timestamp_sec": round(clamped_ts, 3),
        "timestamp_hms": format_timestamp(clamped_ts),
        "width": w_px,
        "height": h_px,
        "cropped": crop is not None,
        "ocr_enhanced": ocr_enhance,
    }


def zoom_video_interval(
    video_path: Path,
    start_sec: float,
    end_sec: float,
    output_dir: Path,
    max_frames: int = 16,
    grid: str = "2x2",
    tile_width: int = 768,
    crop: CropBox | None = None,
    ocr_enhance: bool = False,
) -> dict[str, Any]:
    """Capture densely spaced high-res frames inside `[start_sec, end_sec]` into contact sheets."""
    if end_sec <= start_sec:
        raise ValueError(f"end_sec ({end_sec}) must be greater than start_sec ({start_sec}).")
    if max_frames < 1:
        raise ValueError("max_frames must be at least 1.")

    src_path = Path(video_path).resolve()
    info = probe_video(src_path)
    clamped_start = max(0.0, float(start_sec))
    clamped_end = min(float(end_sec), info.duration_sec) if info.duration_sec > 0 else float(end_sec)
    if clamped_end <= clamped_start:
        clamped_end = min(info.duration_sec, clamped_start + 0.5) if info.duration_sec > 0 else clamped_start + 0.5

    timestamps = np.linspace(clamped_start, clamped_end, num=max_frames).tolist()

    cap = cv2.VideoCapture(str(src_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {src_path}")

    fps = info.fps if info.fps > 0 else 25.0
    current_idx = 0
    use_seek = True
    keyframes: list[Keyframe] = []

    try:
        for ts in timestamps:
            ok, frame, current_idx, use_seek = _read_frame_at_timestamp(
                cap=cap,
                target_sec=float(ts),
                use_seek=use_seek,
                fps=fps,
                current_frame_idx=current_idx,
            )
            if not ok or frame is None:
                continue
            if crop is not None:
                frame = crop.apply(frame)

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            jpeg_bytes = _encode_frame_jpeg(
                frame,
                tile_width=tile_width,
                jpeg_quality=90,
                ocr_enhance=ocr_enhance,
            )
            keyframes.append(
                Keyframe(
                    timestamp=float(ts),
                    score=1.0,
                    jpeg_bytes=jpeg_bytes,
                    reason="zoom",
                    dhash=compute_dhash(gray),
                )
            )
    finally:
        cap.release()

    if not keyframes:
        raise RuntimeError(
            f"No frames could be decoded in interval {format_timestamp(clamped_start)} -> {format_timestamp(clamped_end)}."
        )

    cfg = CompressionConfig(
        grid=grid,
        tile_width=tile_width,
        jpeg_quality=90,
        ocr_enhance=ocr_enhance,
        show_timestamps=True,
    )
    out_dir = Path(output_dir).resolve()
    grids = compose_grids(keyframes=keyframes, output_dir=out_dir, config=cfg)

    return {
        "output_dir": str(out_dir),
        "start_sec": round(clamped_start, 3),
        "end_sec": round(clamped_end, 3),
        "start_hms": format_timestamp(clamped_start),
        "end_hms": format_timestamp(clamped_end),
        "frames_count": len(keyframes),
        "grids_count": len(grids),
        "grid_paths": [str(g.path) for g in grids],
    }
