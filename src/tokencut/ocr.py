"""Visual OCR contrast enhancement and optional local text extraction via RapidOCR."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np

from tokencut.media import format_timestamp

if TYPE_CHECKING:
    from tokencut.sampler import Keyframe


@dataclass(frozen=True)
class OcrEntry:
    """Extracted on-screen text anchored to a keyframe timestamp."""

    timestamp: float
    frame_index: int
    text: str


def enhance_frame_for_ocr(bgr_frame: np.ndarray) -> np.ndarray:
    """Convert frame to sharpened high-contrast grayscale (returned as 3-channel BGR)."""
    gray = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    contrasted = clahe.apply(gray)
    blurred = cv2.GaussianBlur(contrasted, (0, 0), 1.0)
    sharpened = cv2.addWeighted(contrasted, 1.35, blurred, -0.35, 0)
    return cv2.cvtColor(sharpened, cv2.COLOR_GRAY2BGR)


def format_ocr_entries(entries: Sequence[OcrEntry]) -> str:
    """Format OCR entries into compact `[HH:MM:SS] (#N) ...` blocks."""
    if not entries:
        return ""
    return "\n".join(
        f"[{format_timestamp(e.timestamp)}] (#{e.frame_index}) {e.text}" for e in entries
    )


def _load_ocr_engine() -> Any:
    """Lazily instantiate a RapidOCR engine."""
    try:
        from rapidocr import RapidOCR

        return RapidOCR()
    except ImportError:
        try:
            from rapidocr_onnxruntime import RapidOCR as LegacyRapidOCR  # type: ignore[import-not-found]

            return LegacyRapidOCR()
        except ImportError as exc:
            raise ImportError(
                "rapidocr is not installed. Install it with `pip install tokencut[ocr]` "
                "or `pip install tokencut[all]`."
            ) from exc


def _extract_text_from_result(result: Any) -> str:
    """Normalize text output across RapidOCR 3.x (RapidOCROutput) and legacy tuples."""
    if result is None:
        return ""

    # RapidOCR 3.x object with `.txts`
    txts = getattr(result, "txts", None)
    if txts is not None:
        lines = [" ".join(str(t).split()) for t in txts if str(t).strip()]
        return " | ".join(lines)

    # Legacy tuple `(list_of_items, elapsed)` or direct list of `[box, text, score]`
    items = result[0] if (isinstance(result, tuple) and len(result) > 0) else result
    if isinstance(items, (list, tuple)):
        lines = []
        for item in items:
            if isinstance(item, (list, tuple)) and len(item) >= 2:
                txt = " ".join(str(item[1]).split())
                if txt:
                    lines.append(txt)
        return " | ".join(lines)

    return ""


def extract_keyframes_ocr(
    keyframes: Sequence[Keyframe],
    progress_cb: Callable[[float, str], None] | None = None,
) -> list[OcrEntry]:
    """Run local RapidOCR on selected keyframes and deduplicate consecutive identical text."""
    if not keyframes:
        return []

    engine = _load_ocr_engine()
    entries: list[OcrEntry] = []
    prev_norm = ""
    total = len(keyframes)

    for idx, kf in enumerate(keyframes):
        arr = np.frombuffer(kf.jpeg_bytes, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is not None:
            raw_res = engine(img)
            text = _extract_text_from_result(raw_res)
            norm = " ".join(text.lower().split())
            if norm and norm != prev_norm:
                entries.append(
                    OcrEntry(
                        timestamp=kf.timestamp,
                        frame_index=idx + 1,
                        text=text,
                    )
                )
                prev_norm = norm

        if progress_cb:
            progress_cb((idx + 1) / total, f"OCR frame {idx + 1}/{total}")

    return entries
