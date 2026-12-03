"""Configuration models and built-in presets for TokenCut."""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, field_validator, model_validator


class OutputMode(str, Enum):
    """Supported output artifact formats."""

    BUNDLE = "bundle"
    PDF = "pdf"
    MP4 = "mp4"
    BOTH = "both"
    ALL = "all"


class JobCancelledError(RuntimeError):
    """Raised when a compression job is cancelled by the user."""


class TargetModel(str, Enum):
    """Target multimodal model for token-budget optimization."""

    GEMINI = "gemini"
    CLAUDE = "claude"
    OPENAI = "openai"


def parse_token_budget(value: str | int) -> int:
    """Parse a token budget string like '150k', '1.5m', '50000' into an integer >= 500."""
    if isinstance(value, bool):
        raise ValueError("Token budget cannot be a boolean.")
    if isinstance(value, int):
        budget = value
    else:
        text = str(value).strip().lower().replace(",", "").replace("_", "")
        match = re.fullmatch(r"(\d+(?:\.\d+)?)\s*([km])?", text)
        if not match:
            raise ValueError(
                f"Invalid token budget {value!r}; expected e.g. '150k', '1.5m', or '50000'."
            )
        num = float(match.group(1))
        suffix = match.group(2)
        mult = 1_000 if suffix == "k" else (1_000_000 if suffix == "m" else 1)
        budget = int(round(num * mult))
    if budget < 500:
        raise ValueError(f"Token budget must be at least 500 tokens, got {budget}.")
    return budget


class PresetName(str, Enum):
    """Built-in compression presets tuned for different video genres."""

    BALANCED = "balanced"
    LECTURE = "lecture"
    CODING = "coding"
    PODCAST = "podcast"
    DYNAMIC = "dynamic"
    OCR = "ocr"


def align_tile_width(tile_width: int, target_model: TargetModel) -> int:
    """Snap `tile_width` down to a native patch multiple for Claude (28px) or OpenAI (32px)."""
    tw = int(tile_width)
    if target_model == TargetModel.CLAUDE:
        aligned = (tw // 28) * 28
        return max(252, aligned)
    if target_model == TargetModel.OPENAI:
        aligned = (tw // 32) * 32
        return max(256, aligned)
    return tw


@dataclass(frozen=True)
class GridLayout:
    """Contact-sheet grid dimensions."""

    cols: int
    rows: int

    @property
    def capacity(self) -> int:
        """Total number of tiles per contact sheet."""
        return self.cols * self.rows

    @classmethod
    def parse(cls, value: str) -> GridLayout:
        """Parse a layout string like '3x3' or '2x2' into a GridLayout."""
        match = re.fullmatch(r"\s*(\d+)\s*[xX]\s*(\d+)\s*", value)
        if not match:
            raise ValueError(f"Invalid grid format {value!r}; expected '<cols>x<rows>', e.g. '3x3'.")
        cols, rows = int(match.group(1)), int(match.group(2))
        if cols < 1 or rows < 1 or cols > 8 or rows > 8:
            raise ValueError(f"Grid dimensions must be between 1x1 and 8x8, got {cols}x{rows}.")
        return cls(cols=cols, rows=rows)


PRESET_DESCRIPTIONS: dict[PresetName, str] = {
    PresetName.BALANCED: "General-purpose preset balancing visual detail and compression.",
    PresetName.LECTURE: "Optimized for slides, presentations, and whiteboards.",
    PresetName.CODING: "High readability for small IDE text and localized terminal changes.",
    PresetName.PODCAST: "Aggressive frame deduplication focused primarily on spoken transcript.",
    PresetName.DYNAMIC: "Higher sampling rate for fast-paced tutorials, demos, or action.",
    PresetName.OCR: "Grayscale high-contrast enhancement tuned for sharp screen text & code.",
}


PRESETS: dict[PresetName, dict[str, Any]] = {
    PresetName.BALANCED: {
        "sample_fps": 1.0,
        "change_threshold": 0.12,
        "region_weight": 0.45,
        "min_interval_sec": 2.0,
        "max_gap_sec": 60.0,
        "dedup_window": 2,
        "grid": "3x3",
        "tile_width": 480,
        "ignore_webcam": True,
        "ocr_enhance": False,
    },
    PresetName.LECTURE: {
        "sample_fps": 0.5,
        "change_threshold": 0.08,
        "region_weight": 0.55,
        "min_interval_sec": 3.0,
        "max_gap_sec": 90.0,
        "dedup_window": 2,
        "grid": "2x2",
        "tile_width": 640,
        "ignore_webcam": True,
        "ocr_enhance": False,
    },
    PresetName.CODING: {
        "sample_fps": 1.0,
        "change_threshold": 0.06,
        "region_weight": 0.70,
        "min_interval_sec": 2.0,
        "max_gap_sec": 60.0,
        "dedup_window": 1,
        "grid": "2x2",
        "tile_width": 768,
        "ignore_webcam": True,
        "ocr_enhance": False,
    },
    PresetName.PODCAST: {
        "sample_fps": 0.25,
        "change_threshold": 0.22,
        "region_weight": 0.25,
        "min_interval_sec": 10.0,
        "max_gap_sec": 180.0,
        "dedup_window": 5,
        "grid": "3x3",
        "tile_width": 384,
        "ignore_webcam": True,
        "ocr_enhance": False,
    },
    PresetName.DYNAMIC: {
        "sample_fps": 2.0,
        "change_threshold": 0.14,
        "region_weight": 0.35,
        "min_interval_sec": 1.0,
        "max_gap_sec": 20.0,
        "dedup_window": 1,
        "grid": "3x3",
        "tile_width": 480,
        "ignore_webcam": False,
        "ocr_enhance": False,
    },
    PresetName.OCR: {
        "sample_fps": 0.5,
        "change_threshold": 0.06,
        "region_weight": 0.70,
        "min_interval_sec": 2.0,
        "max_gap_sec": 60.0,
        "dedup_window": 1,
        "grid": "2x2",
        "tile_width": 784,
        "ignore_webcam": True,
        "ocr_enhance": True,
    },
}


class CompressionConfig(BaseModel):
    """Full configuration for a TokenCut video compression run."""

    preset: PresetName = PresetName.BALANCED
    mode: OutputMode = OutputMode.BUNDLE
    sample_fps: float = Field(default=1.0, gt=0.0, le=30.0)
    change_threshold: float = Field(default=0.12, ge=0.0, le=1.0)
    region_weight: float = Field(default=0.45, ge=0.0, le=1.0)
    min_interval_sec: float = Field(default=2.0, ge=0.0)
    max_gap_sec: float = Field(default=60.0, gt=0.0)
    dedup_window: int = Field(default=2, ge=1, le=20)
    max_frames: int | None = Field(default=None, ge=2)
    grid: str = "3x3"
    tile_width: int = Field(default=480, ge=128, le=1920)
    jpeg_quality: int = Field(default=82, ge=30, le=100)
    ignore_webcam: bool = True
    ocr_enhance: bool = False
    extract_ocr: bool = False
    transcribe: bool = True
    whisper_model: str = "base"
    whisper_device: str = "auto"
    language: str | None = None
    subtitles_path: Path | None = None
    force_whisper: bool = False
    keep_download: bool = False
    proxy: str | None = None
    speech_cues: bool = True
    show_timestamps: bool = True
    start_sec: float | None = Field(default=None, ge=0.0)
    end_sec: float | None = Field(default=None, gt=0.0)
    token_budget: int | None = Field(default=None, ge=500)
    target_model: TargetModel = TargetModel.GEMINI
    workers: int = Field(default=0, ge=0, le=16)

    @field_validator("grid")
    @classmethod
    def _validate_grid(cls, value: str) -> str:
        GridLayout.parse(value)
        return value.strip().lower()

    @model_validator(mode="after")
    def _validate_time_range(self) -> CompressionConfig:
        if self.start_sec is not None and self.end_sec is not None and self.end_sec <= self.start_sec:
            raise ValueError(
                f"end_sec ({self.end_sec}) must be greater than start_sec ({self.start_sec})."
            )
        return self

    @property
    def grid_layout(self) -> GridLayout:
        """Parsed grid layout."""
        return GridLayout.parse(self.grid)

    @classmethod
    def from_preset(cls, preset: PresetName = PresetName.BALANCED, **overrides: Any) -> CompressionConfig:
        """Build a CompressionConfig starting from a named preset plus optional overrides."""
        params: dict[str, Any] = {"preset": preset, **PRESETS[preset]}
        for key, value in overrides.items():
            if value is not None:
                params[key] = value
        return cls(**params)
