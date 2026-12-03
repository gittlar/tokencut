"""Tests for contact-sheet composition, 1-FPS MP4 encoding, and bundle docs."""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image

from tokencut.composer import compose_ai_mp4, compose_ai_pdf, compose_grids, write_bundle_docs
from tokencut.config import CompressionConfig, OutputMode, PresetName
from tokencut.media import Chapter, probe_video
from tokencut.sampler import sample_keyframes
from tokencut.tokens import calculate_token_stats
from tokencut.transcriber import Transcript, TranscriptSegment, load_subtitles


def test_compose_grids_and_mp4(
    synthetic_lecture_bundle: tuple[Path, Path],
    tmp_path: Path,
) -> None:
    video_path, srt_path = synthetic_lecture_bundle
    info = probe_video(video_path)
    transcript = load_subtitles(srt_path)
    cfg = CompressionConfig.from_preset(
        PresetName.LECTURE,
        mode=OutputMode.BOTH,
        grid="2x2",
        tile_width=320,
    )

    keyframes = sample_keyframes(video_path, info, cfg, transcript.extract_visual_cue_timestamps())
    grids = compose_grids(keyframes=keyframes, output_dir=tmp_path, config=cfg)

    assert len(grids) >= 2
    first_grid = grids[0]
    assert first_grid.path.is_file()
    with Image.open(first_grid.path) as img:
        # 2 cols * 320px + 2px divider = 642px width
        assert img.size[0] == 642
        assert img.size == (first_grid.width, first_grid.height)

    mp4_path = compose_ai_mp4(grids, tmp_path / "out_tokencut.mp4")
    assert mp4_path.is_file()
    mp4_info = probe_video(mp4_path)
    assert abs(mp4_info.fps - 1.0) < 0.05
    assert mp4_info.width % 2 == 0 and mp4_info.height % 2 == 0

    stats = calculate_token_stats(
        info=info,
        grid_dimensions=[(g.width, g.height) for g in grids],
        transcript_text=transcript.to_compact_text(),
    )
    t_path, p_path, m_path = write_bundle_docs(
        output_dir=tmp_path,
        info=info,
        keyframes=keyframes,
        grids=grids,
        transcript=transcript,
        stats=stats,
        config=cfg,
        mp4_path=mp4_path,
    )

    assert t_path and t_path.is_file()
    assert p_path and p_path.is_file()
    assert m_path.is_file()

    prompt_text = p_path.read_text(encoding="utf-8")
    assert "How to Read These Visual Grids" in prompt_text
    assert "Speech Transcript" in prompt_text
    assert "Look at this chart" in prompt_text

    manifest = json.loads(m_path.read_text(encoding="utf-8"))
    assert manifest["source"]["filename"] == "lecture_60s.mp4"
    assert len(manifest["outputs"]["grids"]) == len(grids)
    assert manifest["token_stats"]["savings_percent_standard"] > 80.0


def test_compose_ai_pdf_unicode_and_layout(
    synthetic_lecture_bundle: tuple[Path, Path],
    tmp_path: Path,
) -> None:
    video_path, _ = synthetic_lecture_bundle
    info = probe_video(video_path)
    transcript = Transcript(
        segments=[
            TranscriptSegment(1.0, 5.0, "Hello everyone — welcome to the architecture overview."),
            TranscriptSegment(19.0, 23.0, "Посмотрите на этот график и снижение задержки."),
            TranscriptSegment(49.0, 55.0, "Итоговые выводы и сравнение токенов."),
        ],
        language="ru",
        source="whisper",
    )
    cfg = CompressionConfig.from_preset(
        PresetName.LECTURE,
        mode=OutputMode.PDF,
        grid="2x2",
        tile_width=320,
    )
    keyframes = sample_keyframes(video_path, info, cfg)
    grids = compose_grids(keyframes=keyframes, output_dir=tmp_path, config=cfg)
    stats = calculate_token_stats(
        info=info,
        grid_dimensions=[(g.width, g.height) for g in grids],
        transcript_text=transcript.to_compact_text(),
    )

    chapters = (
        Chapter(0.0, 24.0, "Introduction & Architecture"),
        Chapter(24.0, 60.0, "Benchmarks & Summary"),
    )

    pdf_out = compose_ai_pdf(
        output_pdf=tmp_path / "lecture_tokencut.pdf",
        info=info,
        keyframes=keyframes,
        grids=grids,
        transcript=transcript,
        stats=stats,
        config=cfg,
        chapters=chapters,
    )
    assert pdf_out.is_file()
    raw = pdf_out.read_bytes()
    assert raw.startswith(b"%PDF-")
    assert len(raw) > 10_000

    _, prompt_p, manifest_p = write_bundle_docs(
        output_dir=tmp_path,
        info=info,
        keyframes=keyframes,
        grids=grids,
        transcript=transcript,
        stats=stats,
        config=CompressionConfig.from_preset(PresetName.LECTURE, mode=OutputMode.ALL),
        pdf_path=pdf_out,
        chapters=chapters,
    )
    assert prompt_p is not None
    assert "## Chapters" in prompt_p.read_text(encoding="utf-8")
    assert "Introduction & Architecture" in prompt_p.read_text(encoding="utf-8")
    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    assert len(manifest["chapters"]) == 2


