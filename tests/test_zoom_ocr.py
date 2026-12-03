"""Tests for two-stage zoom/crop, grayscale OCR enhancement, and local OCR integration."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image
from typer.testing import CliRunner

from tokencut import ocr as ocr_mod
from tokencut.cli import app
from tokencut.composer import compose_ai_pdf, compose_grids, write_bundle_docs
from tokencut.config import CompressionConfig, OutputMode, PresetName
from tokencut.media import probe_video
from tokencut.ocr import OcrEntry, enhance_frame_for_ocr, extract_keyframes_ocr, format_ocr_entries
from tokencut.sampler import Keyframe, _encode_frame_jpeg, sample_keyframes
from tokencut.tokens import calculate_token_stats
from tokencut.transcriber import Transcript, TranscriptSegment
from tokencut.zoom import CropBox, extract_hq_frame, zoom_video_interval

runner = CliRunner()


def test_crop_box_parse_and_apply() -> None:
    box = CropBox.parse("0.5, 0.25, 0.5, 0.5")
    frame = np.zeros((200, 400, 3), dtype=np.uint8)
    cropped = box.apply(frame)
    assert cropped.shape == (100, 200, 3)


def test_enhance_frame_for_ocr_reduces_size() -> None:
    # Saturated colored UI/slide image with text
    color = np.zeros((360, 640, 3), dtype=np.uint8)
    color[:, :, 0] = np.linspace(40, 220, 640, dtype=np.uint8)
    color[:, :, 1] = np.linspace(200, 40, 360, dtype=np.uint8)[:, None]
    color[:, :, 2] = 180
    cv2.rectangle(color, (40, 40), (300, 320), (30, 180, 240), -1)
    cv2.rectangle(color, (330, 60), (600, 300), (220, 50, 160), -1)
    cv2.putText(color, "def hello(x): return x * 2", (55, 180), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    enhanced = enhance_frame_for_ocr(color)
    assert enhanced.shape == color.shape
    # All 3 channels are identical grayscale
    assert np.array_equal(enhanced[:, :, 0], enhanced[:, :, 1])
    assert np.array_equal(enhanced[:, :, 1], enhanced[:, :, 2])

    bytes_color = _encode_frame_jpeg(color, tile_width=640, jpeg_quality=82, ocr_enhance=False)
    bytes_ocr = _encode_frame_jpeg(color, tile_width=640, jpeg_quality=82, ocr_enhance=True)
    assert len(bytes_ocr) < len(bytes_color)


def test_extract_hq_frame_and_zoom_interval(
    synthetic_lecture_bundle: tuple[Path, Path],
    tmp_path: Path,
) -> None:
    video_path, _ = synthetic_lecture_bundle

    hq_out = tmp_path / "hq_crop.jpg"
    res_frame = extract_hq_frame(
        video_path=video_path,
        timestamp_sec=43.0,
        output_path=hq_out,
        max_width=1920,
        crop=CropBox.parse("0.5,0.5,0.5,0.5"),
        ocr_enhance=True,
    )
    assert hq_out.is_file()
    assert res_frame["cropped"] is True
    assert res_frame["ocr_enhanced"] is True
    with Image.open(hq_out) as im:
        assert im.size == (320, 180)  # half of 640x360

    zoom_dir = tmp_path / "zoom_out"
    res_zoom = zoom_video_interval(
        video_path=video_path,
        start_sec=40.0,
        end_sec=46.0,
        output_dir=zoom_dir,
        max_frames=4,
        grid="2x2",
        tile_width=400,
        ocr_enhance=True,
    )
    assert res_zoom["frames_count"] == 4
    assert res_zoom["grids_count"] == 1
    assert Path(res_zoom["grid_paths"][0]).is_file()


def test_extract_keyframes_ocr_mocked_and_bundle_rendering(
    synthetic_lecture_bundle: tuple[Path, Path],
    monkeypatch: Any,
    tmp_path: Path,
) -> None:
    video_path, _ = synthetic_lecture_bundle
    info = probe_video(video_path)
    cfg = CompressionConfig.from_preset(PresetName.OCR, mode=OutputMode.ALL, tile_width=392)
    keyframes = sample_keyframes(video_path, info, cfg)

    class FakeOcrResult:
        def __init__(self, txts: list[str]) -> None:
            self.txts = txts

    call_counter = {"n": 0}

    class FakeEngine:
        def __call__(self, img: np.ndarray) -> FakeOcrResult:
            call_counter["n"] += 1
            # Duplicate first two outputs to verify consecutive deduplication
            if call_counter["n"] <= 2:
                return FakeOcrResult(["SLIDE 1: INTRO"])
            return FakeOcrResult([f"SLIDE #{call_counter['n']}", "TESTS PASSED"])

    monkeypatch.setattr(ocr_mod, "_load_ocr_engine", lambda: FakeEngine())
    entries = extract_keyframes_ocr(keyframes)
    assert len(entries) == len(keyframes) - 1
    formatted = format_ocr_entries(entries)
    assert "SLIDE 1: INTRO" in formatted
    assert "TESTS PASSED" in formatted

    grids = compose_grids(keyframes, tmp_path, cfg)
    transcript = Transcript(segments=[TranscriptSegment(1.0, 4.0, "Hello world")], source="subtitles")
    stats = calculate_token_stats(info, [(g.width, g.height) for g in grids], transcript.to_compact_text(), formatted)
    assert stats.ocr_tokens > 0

    pdf_path = compose_ai_pdf(
        output_pdf=tmp_path / "ocr_test.pdf",
        info=info,
        keyframes=keyframes,
        grids=grids,
        transcript=transcript,
        stats=stats,
        config=cfg,
        ocr_entries=entries,
    )
    assert pdf_path.is_file() and pdf_path.read_bytes().startswith(b"%PDF-")

    _, prompt_p, manifest_p = write_bundle_docs(
        output_dir=tmp_path,
        info=info,
        keyframes=keyframes,
        grids=grids,
        transcript=transcript,
        stats=stats,
        config=cfg,
        pdf_path=pdf_path,
        ocr_entries=entries,
    )
    assert prompt_p is not None
    assert "## On-Screen Text (OCR)" in prompt_p.read_text(encoding="utf-8")
    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    assert len(manifest["ocr"]) == len(entries)
    assert isinstance(entries[0], OcrEntry)
    assert isinstance(keyframes[0], Keyframe)


def test_cli_frame_zoom_and_ocr_preset(
    synthetic_lecture_bundle: tuple[Path, Path],
    tmp_path: Path,
) -> None:
    video_path, srt_path = synthetic_lecture_bundle

    frame_out = tmp_path / "cli_frame.jpg"
    res_f = runner.invoke(
        app,
        ["frame", str(video_path), "43", "-o", str(frame_out), "--crop", "0.5,0.5,0.5,0.5", "--ocr-enhance"],
    )
    assert res_f.exit_code == 0, res_f.stdout
    assert frame_out.is_file()

    zoom_out = tmp_path / "cli_zoom"
    res_z = runner.invoke(
        app,
        ["zoom", str(video_path), "40", "46", "-o", str(zoom_out), "--max-frames", "4", "--grid", "2x2"],
    )
    assert res_z.exit_code == 0, res_z.stdout
    assert (zoom_out / "grids" / "grid_0001.jpg").is_file()

    ocr_out = tmp_path / "cli_ocr_preset"
    res_c = runner.invoke(
        app,
        [
            "compress",
            str(video_path),
            "-o",
            str(ocr_out),
            "--preset",
            "ocr",
            "--mode",
            "pdf",
            "--subtitles",
            str(srt_path),
        ],
    )
    assert res_c.exit_code == 0, res_c.stdout
    assert (ocr_out / "lecture_60s_tokencut.pdf").is_file()
