"""Tests for token estimation math across Gemini, Claude, and GPT-4o."""

from __future__ import annotations

from pathlib import Path

from tokencut.config import CompressionConfig, PresetName
from tokencut.media import VideoInfo
from tokencut.tokens import (
    calculate_token_stats,
    estimate_claude_image_tokens,
    estimate_dry_run,
    estimate_openai_image_tokens,
    estimate_text_tokens,
)


def test_12_hour_video_token_savings() -> None:
    info_12h = VideoInfo(
        path=Path("course_12h.mp4"),
        duration_sec=12 * 3600.0,
        fps=30.0,
        width=1920,
        height=1080,
        frame_count=12 * 3600 * 30,
        has_audio=True,
        file_size_bytes=5_000_000_000,
    )
    # Suppose 12 hours -> 1,080 unique keyframes -> 120 3x3 grids (1440x810) + ~400k chars transcript
    grid_dims = [(1440, 810)] * 120
    transcript_text = "This is a sample spoken lecture sentence. " * 9000  # ~378k chars (~94.5k tokens)

    stats = calculate_token_stats(info_12h, grid_dims, transcript_text)

    # 43,200s * (258 + 32) = 12,528,000 tokens
    assert stats.original_video_tokens_standard == 43200 * 290
    # 120 * 258 = 30,960 image tokens
    assert stats.compressed_image_tokens_gemini == 30960
    assert stats.compression_ratio_standard > 20.0
    assert stats.savings_percent_standard > 95.0
    assert stats.compressed_total_claude > 0
    assert stats.compressed_total_openai > 0
    assert stats.estimated_cost_compressed_usd < stats.estimated_cost_original_usd


def test_vision_provider_formulas() -> None:
    # 1280x720 -> (1280*720)/750 = 1228.8 -> 1229 Claude tokens
    assert estimate_claude_image_tokens(1280, 720) == 1229
    # Huge image capped at 1600
    assert estimate_claude_image_tokens(4000, 4000) == 1600
    # GPT-4o 1024x1024 -> scaled shortest side to 768 -> 768x768 -> 2x2 tiles -> 85 + 170*4 = 765
    assert estimate_openai_image_tokens(1024, 1024) == 765
    # Cyrillic text produces slightly denser tokens per char than ASCII
    assert estimate_text_tokens("Привет мир") > estimate_text_tokens("Hello wld")


def test_estimate_dry_run_respects_max_frames() -> None:
    info = VideoInfo(
        path=Path("talk.mp4"),
        duration_sec=3600.0,
        fps=30.0,
        width=1920,
        height=1080,
        frame_count=108000,
        has_audio=True,
        file_size_bytes=500_000_000,
    )
    cfg = CompressionConfig.from_preset(PresetName.BALANCED, max_frames=36)
    est = estimate_dry_run(info, cfg)
    assert est["estimated_keyframes"] == 36
    assert est["estimated_grids"] == 4  # 36 frames / 3x3 (9) = 4
