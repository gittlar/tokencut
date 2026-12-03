"""Token and cost estimation across Gemini 3/4, Claude Vision, and OpenAI models."""

from __future__ import annotations

import math
from typing import Any

from pydantic import BaseModel

from tokencut.config import CompressionConfig, GridLayout, TargetModel, align_tile_width
from tokencut.media import VideoInfo

# Gemini 3 / 4 media_resolution token rates per second of source video
GEMINI_VIDEO_TOKENS_PER_SEC_STANDARD = 280
GEMINI_VIDEO_TOKENS_PER_SEC_LOW = 70
GEMINI_AUDIO_TOKENS_PER_SEC = 25
GEMINI_IMAGE_TOKENS_STANDARD = 280

# Reference pricing: Gemini Pro input rates (transparent estimate)
_PRICE_UNDER_200K_PER_M = 1.25
_PRICE_OVER_200K_PER_M = 2.50


class TokenStats(BaseModel):
    """Comparison of original vs TokenCut-compressed token counts."""

    original_video_tokens_standard: int
    original_video_tokens_low: int
    compressed_image_tokens_gemini: int
    compressed_image_tokens_claude: int
    compressed_image_tokens_openai: int
    transcript_tokens: int
    ocr_tokens: int = 0
    compressed_total_gemini: int
    compressed_total_claude: int
    compressed_total_openai: int
    compression_ratio_standard: float
    savings_percent_standard: float
    compression_ratio_low: float
    savings_percent_low: float
    estimated_cost_original_usd: float
    estimated_cost_compressed_usd: float


def estimate_text_tokens(text: str) -> int:
    """Estimate LLM tokens for text, accounting for Latin vs denser non-ASCII BPE (e.g. Cyrillic)."""
    if not text:
        return 0
    ascii_chars = sum(1 for ch in text if ord(ch) < 128)
    non_ascii_chars = len(text) - ascii_chars
    estimated = (ascii_chars / 4.0) + (non_ascii_chars / 2.2)
    return max(1, math.ceil(estimated))


def estimate_claude_image_tokens(width: int, height: int) -> int:
    """Claude Vision 28x28 patch token formula, capped at 1568 tokens on standard resolution."""
    if width <= 0 or height <= 0:
        return 0
    return min(1568, max(1, math.ceil(width / 28.0) * math.ceil(height / 28.0)))


def estimate_openai_image_tokens(width: int, height: int) -> int:
    """OpenAI GPT-4o/4.1 high-detail vision token formula: 85 + 170 * 512x512 tiles."""
    if width <= 0 or height <= 0:
        return 85
    w, h = float(width), float(height)
    # Fit inside 2048x2048
    if max(w, h) > 2048.0:
        scale = 2048.0 / max(w, h)
        w *= scale
        h *= scale
    # Scale shortest side to <= 768
    if min(w, h) > 768.0:
        scale = 768.0 / min(w, h)
        w *= scale
        h *= scale
    tiles_w = math.ceil(w / 512.0)
    tiles_h = math.ceil(h / 512.0)
    return 85 + 170 * (tiles_w * tiles_h)


def estimate_openai_patch_tokens(width: int, height: int) -> int:
    """OpenAI 32x32 patch vision token formula (`ceil(W/32) * ceil(H/32) * 1.2`)."""
    if width <= 0 or height <= 0:
        return 0
    return max(1, math.ceil(math.ceil(width / 32.0) * math.ceil(height / 32.0) * 1.2))


def _estimate_gemini_input_cost(tokens: int) -> float:
    """Estimate input USD using Gemini Pro reference tier (<200k vs >=200k tokens)."""
    rate = _PRICE_UNDER_200K_PER_M if tokens <= 200_000 else _PRICE_OVER_200K_PER_M
    return round((tokens / 1_000_000.0) * rate, 4)


def calculate_token_stats(
    info: VideoInfo,
    grid_dimensions: list[tuple[int, int]],
    transcript_text: str,
    ocr_text: str = "",
) -> TokenStats:
    """Compute exact token and cost metrics for a compressed video bundle."""
    duration = max(info.duration_sec, 0.0)
    audio_rate = GEMINI_AUDIO_TOKENS_PER_SEC if info.has_audio else 0

    orig_std = max(1, int(round(duration * (GEMINI_VIDEO_TOKENS_PER_SEC_STANDARD + audio_rate))))
    orig_low = max(1, int(round(duration * (GEMINI_VIDEO_TOKENS_PER_SEC_LOW + audio_rate))))

    img_gemini = len(grid_dimensions) * GEMINI_IMAGE_TOKENS_STANDARD
    img_claude = sum(estimate_claude_image_tokens(w, h) for w, h in grid_dimensions)
    img_openai = sum(estimate_openai_image_tokens(w, h) for w, h in grid_dimensions)

    txt_tokens = estimate_text_tokens(transcript_text)
    ocr_tok = estimate_text_tokens(ocr_text)
    text_total = txt_tokens + ocr_tok

    total_gemini = img_gemini + text_total
    total_claude = img_claude + text_total
    total_openai = img_openai + text_total

    ratio_std = round(orig_std / max(1, total_gemini), 2)
    savings_std = round((1.0 - (total_gemini / orig_std)) * 100.0, 2)

    ratio_low = round(orig_low / max(1, total_gemini), 2)
    savings_low = round((1.0 - (total_gemini / orig_low)) * 100.0, 2)

    return TokenStats(
        original_video_tokens_standard=orig_std,
        original_video_tokens_low=orig_low,
        compressed_image_tokens_gemini=img_gemini,
        compressed_image_tokens_claude=img_claude,
        compressed_image_tokens_openai=img_openai,
        transcript_tokens=txt_tokens,
        ocr_tokens=ocr_tok,
        compressed_total_gemini=total_gemini,
        compressed_total_claude=total_claude,
        compressed_total_openai=total_openai,
        compression_ratio_standard=ratio_std,
        savings_percent_standard=savings_std,
        compression_ratio_low=ratio_low,
        savings_percent_low=savings_low,
        estimated_cost_original_usd=_estimate_gemini_input_cost(orig_std),
        estimated_cost_compressed_usd=_estimate_gemini_input_cost(total_gemini),
    )


def solve_frame_budget(
    token_budget: int,
    target_model: TargetModel,
    transcript_tokens: int,
    grid_layout: GridLayout,
    tile_width: int,
    aspect_ratio: float,
) -> tuple[int, int]:
    """Compute `(max_frames, aligned_tile_width)` to stay within `token_budget` for `target_model`."""
    remaining_visual = max(0, token_budget - max(0, transcript_tokens))
    aspect = aspect_ratio if aspect_ratio > 0 else (9.0 / 16.0)

    def _grid_cost(tw: int) -> int:
        if target_model == TargetModel.GEMINI:
            return GEMINI_IMAGE_TOKENS_STANDARD
        grid_w = grid_layout.cols * tw
        grid_h = grid_layout.rows * max(2, int(round(tw * aspect)))
        if target_model == TargetModel.CLAUDE:
            return estimate_claude_image_tokens(grid_w, grid_h)
        return estimate_openai_image_tokens(grid_w, grid_h)

    tw = align_tile_width(int(tile_width), target_model)
    min_tw = 252 if target_model == TargetModel.CLAUDE else 256
    if target_model in (TargetModel.CLAUDE, TargetModel.OPENAI) and remaining_visual > 0:
        while _grid_cost(tw) > remaining_visual and tw > min_tw:
            tw = align_tile_width(max(min_tw, int(tw * 0.75)), target_model)

    cost_per_grid = max(1, _grid_cost(tw))
    max_grids = max(1, remaining_visual // cost_per_grid)
    max_frames = max(2, max_grids * grid_layout.capacity)
    return max_frames, tw


def estimate_dry_run(info: VideoInfo, config: CompressionConfig) -> dict[str, Any]:
    """Fast pre-compression token estimate based on preset heuristics, time range, and token budget."""
    win_start = max(0.0, config.start_sec or 0.0)
    win_end = min(info.duration_sec, config.end_sec) if config.end_sec is not None else info.duration_sec
    duration = max(0.0, win_end - win_start)

    sliced_info = VideoInfo(
        path=info.path,
        duration_sec=duration,
        fps=info.fps,
        width=info.width,
        height=info.height,
        frame_count=int(round(duration * info.fps)),
        has_audio=info.has_audio,
        file_size_bytes=info.file_size_bytes,
        chapters=info.chapters,
    )

    avg_interval_by_preset = {
        "balanced": 20.0,
        "lecture": 30.0,
        "coding": 18.0,
        "podcast": 60.0,
        "dynamic": 8.0,
        "ocr": 18.0,
    }
    avg_interval = avg_interval_by_preset.get(config.preset.value, 20.0)
    est_keyframes = max(1, int(math.ceil(duration / avg_interval)))

    layout = config.grid_layout
    aspect = (info.height / info.width) if info.width > 0 else (9.0 / 16.0)
    effective_tile_w = config.tile_width

    # Russian BPE text runs ~5.5 tok/s vs ~3.0 tok/s for English speech
    speech_rate = 5.5 if (config.language and config.language.lower().startswith("ru")) else 3.0
    est_transcript_tokens = int(round(duration * speech_rate)) if (info.has_audio and config.transcribe) else 0

    if config.token_budget is not None:
        budget_frames, effective_tile_w = solve_frame_budget(
            token_budget=config.token_budget,
            target_model=config.target_model,
            transcript_tokens=est_transcript_tokens,
            grid_layout=layout,
            tile_width=effective_tile_w,
            aspect_ratio=aspect,
        )
        est_keyframes = min(est_keyframes, budget_frames)

    if config.max_frames is not None:
        est_keyframes = min(est_keyframes, config.max_frames)

    est_grids = max(1, int(math.ceil(est_keyframes / layout.capacity)))
    tile_h = max(2, int(round(effective_tile_w * aspect)))
    grid_w = layout.cols * effective_tile_w
    grid_h = layout.rows * tile_h

    fake_transcript = "word " * max(0, est_transcript_tokens)

    stats = calculate_token_stats(
        info=sliced_info,
        grid_dimensions=[(grid_w, grid_h)] * est_grids,
        transcript_text=fake_transcript[: est_transcript_tokens * 4] if est_transcript_tokens else "",
    )
    # Override transcript_tokens with exact heuristic count for consistent dry-run output
    stats.transcript_tokens = est_transcript_tokens
    stats.compressed_total_gemini = stats.compressed_image_tokens_gemini + est_transcript_tokens
    stats.compressed_total_claude = stats.compressed_image_tokens_claude + est_transcript_tokens
    stats.compressed_total_openai = stats.compressed_image_tokens_openai + est_transcript_tokens
    stats.compression_ratio_standard = round(
        stats.original_video_tokens_standard / max(1, stats.compressed_total_gemini), 2
    )
    stats.savings_percent_standard = round(
        (1.0 - (stats.compressed_total_gemini / stats.original_video_tokens_standard)) * 100.0, 2
    )
    stats.compression_ratio_low = round(
        stats.original_video_tokens_low / max(1, stats.compressed_total_gemini), 2
    )
    stats.savings_percent_low = round(
        (1.0 - (stats.compressed_total_gemini / stats.original_video_tokens_low)) * 100.0, 2
    )
    stats.estimated_cost_compressed_usd = _estimate_gemini_input_cost(stats.compressed_total_gemini)

    return {
        "duration_sec": duration,
        "estimated_keyframes": est_keyframes,
        "estimated_grids": est_grids,
        "grid_dimensions": f"{grid_w}x{grid_h}",
        "tile_width": effective_tile_w,
        "token_stats": stats,
    }
