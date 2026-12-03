"""Tests for 2026 token estimation math across Gemini, Claude, and OpenAI."""

from __future__ import annotations

from pathlib import Path

import pytest

from tokencut.config import (
    CompressionConfig,
    GridLayout,
    PresetName,
    TargetModel,
    align_tile_width,
    parse_token_budget,
)
from tokencut.media import VideoInfo
from tokencut.tokens import (
    calculate_token_stats,
    estimate_claude_image_tokens,
    estimate_dry_run,
    estimate_openai_image_tokens,
    estimate_openai_patch_tokens,
    estimate_text_tokens,
    solve_frame_budget,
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
    # Suppose 12 hours -> 1,080 unique keyframes -> 120 3x3 grids (1440x810) + ~378k chars transcript
    grid_dims = [(1440, 810)] * 120
    transcript_text = "This is a sample spoken lecture sentence. " * 9000

    stats = calculate_token_stats(info_12h, grid_dims, transcript_text, ocr_text="def hello(): pass")

    # Gemini 3/4 High Res: 43,200s * (280 + 25) = 13,176,000 tokens
    assert stats.original_video_tokens_standard == 43200 * 305
    # 120 * 280 = 33,600 image tokens
    assert stats.compressed_image_tokens_gemini == 33600
    assert stats.ocr_tokens > 0
    assert stats.compression_ratio_standard > 20.0
    assert stats.savings_percent_standard > 95.0
    assert stats.compressed_total_claude > 0
    assert stats.compressed_total_openai > 0
    assert stats.estimated_cost_compressed_usd < stats.estimated_cost_original_usd


def test_vision_provider_formulas() -> None:
    # Claude 28x28 patches: ceil(1280/28) * ceil(720/28) = 46 * 26 = 1196
    assert estimate_claude_image_tokens(1280, 720) == 1196
    # Huge image capped at 1568 on Claude standard
    assert estimate_claude_image_tokens(4000, 4000) == 1568
    # GPT-4o 1024x1024 -> scaled shortest side to 768 -> 768x768 -> 2x2 tiles -> 85 + 170*4 = 765
    assert estimate_openai_image_tokens(1024, 1024) == 765
    # OpenAI 32x32 patch formula: ceil(1920/32) * ceil(1080/32) * 1.2 = 60 * 34 * 1.2 = 2448
    assert estimate_openai_patch_tokens(1920, 1080) == 2448
    # Cyrillic text produces ~2x denser BPE tokens than ASCII
    assert estimate_text_tokens("Привет мир") > estimate_text_tokens("Hello wld")


def test_align_tile_width() -> None:
    assert align_tile_width(640, TargetModel.CLAUDE) == 616  # 22 * 28
    assert align_tile_width(784, TargetModel.CLAUDE) == 784  # 28 * 28
    assert align_tile_width(768, TargetModel.OPENAI) == 768  # 24 * 32
    assert align_tile_width(500, TargetModel.OPENAI) == 480  # 15 * 32
    assert align_tile_width(500, TargetModel.GEMINI) == 500


def test_estimate_dry_run_respects_max_frames_and_russian_rate() -> None:
    info = VideoInfo(
        path=Path("talk.mp4"),
        duration_sec=100.0,
        fps=30.0,
        width=1920,
        height=1080,
        frame_count=3000,
        has_audio=True,
        file_size_bytes=50_000_000,
    )
    cfg_en = CompressionConfig.from_preset(PresetName.BALANCED, max_frames=36, language="en")
    est_en = estimate_dry_run(info, cfg_en)
    assert est_en["token_stats"].transcript_tokens == 300

    cfg_ru = CompressionConfig.from_preset(PresetName.BALANCED, max_frames=36, language="ru")
    est_ru = estimate_dry_run(info, cfg_ru)
    assert est_ru["token_stats"].transcript_tokens == 550


def test_parse_token_budget() -> None:
    assert parse_token_budget("150k") == 150_000
    assert parse_token_budget("1.5m") == 1_500_000
    assert parse_token_budget("50_000") == 50_000
    assert parse_token_budget(12000) == 12_000
    with pytest.raises(ValueError):
        parse_token_budget("200")
    with pytest.raises(ValueError):
        parse_token_budget("abc")


def test_solve_frame_budget_and_sliced_estimate() -> None:
    layout = GridLayout.parse("3x3")
    # Gemini: 280 tokens/grid -> remaining 5000 - 1000 = 4000 -> 14 grids -> 126 frames
    max_frames_gem, tw_gem = solve_frame_budget(
        token_budget=5000,
        target_model=TargetModel.GEMINI,
        transcript_tokens=1000,
        grid_layout=layout,
        tile_width=480,
        aspect_ratio=9.0 / 16.0,
    )
    assert tw_gem == 480
    assert max_frames_gem == 14 * 9

    # Claude aligns tile_width to 28px multiple and shrinks if needed
    max_frames_claude, tw_claude = solve_frame_budget(
        token_budget=2500,
        target_model=TargetModel.CLAUDE,
        transcript_tokens=500,
        grid_layout=layout,
        tile_width=640,
        aspect_ratio=9.0 / 16.0,
    )
    assert max_frames_claude >= 9
    assert tw_claude % 28 == 0

    # Transcript exceeding budget still returns >= 1 grid cleanly
    min_frames, _ = solve_frame_budget(
        token_budget=1000,
        target_model=TargetModel.GEMINI,
        transcript_tokens=5000,
        grid_layout=layout,
        tile_width=480,
        aspect_ratio=9.0 / 16.0,
    )
    assert min_frames == 9

    # Sliced dry run estimate uses [600s, 1800s] = 1200s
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
    cfg = CompressionConfig.from_preset(
        PresetName.BALANCED,
        start_sec=600.0,
        end_sec=1800.0,
        token_budget=6000,
        target_model=TargetModel.GEMINI,
    )
    est = estimate_dry_run(info, cfg)
    assert est["duration_sec"] == 1200.0
    assert est["token_stats"].original_video_tokens_standard == 1200 * 305
    assert est["token_stats"].compressed_total_gemini <= 6000
