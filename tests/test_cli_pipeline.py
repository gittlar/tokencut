"""End-to-end CLI and MCP server smoke tests."""

from __future__ import annotations

import json
from pathlib import Path

from typer.testing import CliRunner

from tokencut.cli import app
from tokencut.mcp_server import create_mcp_server

runner = CliRunner()


def test_cli_presets() -> None:
    res = runner.invoke(app, ["presets"])
    assert res.exit_code == 0
    for name in ("balanced", "lecture", "coding", "podcast", "dynamic", "ocr"):
        assert name in res.stdout


def test_cli_estimate(synthetic_lecture_bundle: tuple[Path, Path]) -> None:
    video_path, _ = synthetic_lecture_bundle
    res = runner.invoke(app, ["estimate", str(video_path), "--preset", "lecture"])
    assert res.exit_code == 0
    assert "lecture_60s.mp4" in res.stdout
    assert "Projected Compression" in res.stdout


def test_cli_compress_end_to_end(
    synthetic_lecture_bundle: tuple[Path, Path],
    tmp_path: Path,
) -> None:
    video_path, srt_path = synthetic_lecture_bundle
    out_dir = tmp_path / "cli_out"
    res = runner.invoke(
        app,
        [
            "compress",
            str(video_path),
            "-o",
            str(out_dir),
            "--preset",
            "lecture",
            "--mode",
            "both",
            "--subtitles",
            str(srt_path),
        ],
    )
    assert res.exit_code == 0, res.stdout
    assert (out_dir / "grids" / "grid_0001.jpg").is_file()
    assert (out_dir / "prompt.md").is_file()
    assert (out_dir / "transcript.txt").is_file()
    assert (out_dir / "manifest.json").is_file()
    assert (out_dir / "lecture_60s_tokencut.mp4").is_file()


def test_mcp_server_instantiation() -> None:
    server = create_mcp_server()
    assert server is not None
    # Verify all 5 tools (including Stage-2 zoom & frame) are registered
    import asyncio

    tools = asyncio.run(server.list_tools())
    tool_names = {t.name for t in tools}
    assert {
        "compress_video_for_llm",
        "estimate_video_tokens",
        "extract_hq_frame",
        "zoom_video_interval",
        "list_presets",
    }.issubset(tool_names)


def test_cli_compress_all_mode(
    synthetic_lecture_bundle: tuple[Path, Path],
    tmp_path: Path,
) -> None:
    video_path, srt_path = synthetic_lecture_bundle
    out_dir = tmp_path / "cli_all_out"
    res = runner.invoke(
        app,
        [
            "compress",
            str(video_path),
            "-o",
            str(out_dir),
            "--preset",
            "lecture",
            "--mode",
            "all",
            "--subtitles",
            str(srt_path),
        ],
    )
    assert res.exit_code == 0, res.stdout
    assert (out_dir / "grids" / "grid_0001.jpg").is_file()
    assert (out_dir / "prompt.md").is_file()
    assert (out_dir / "transcript.txt").is_file()
    assert (out_dir / "manifest.json").is_file()
    assert (out_dir / "lecture_60s_tokencut.mp4").is_file()
    assert (out_dir / "lecture_60s_tokencut.pdf").is_file()


def test_cli_compress_standalone_pdf(
    synthetic_lecture_bundle: tuple[Path, Path],
    tmp_path: Path,
) -> None:
    video_path, srt_path = synthetic_lecture_bundle
    out_dir = tmp_path / "cli_pdf_only"
    res = runner.invoke(
        app,
        [
            "compress",
            str(video_path),
            "-o",
            str(out_dir),
            "--preset",
            "lecture",
            "--mode",
            "pdf",
            "--subtitles",
            str(srt_path),
        ],
    )
    assert res.exit_code == 0, res.stdout
    assert (out_dir / "lecture_60s_tokencut.pdf").is_file()
    assert (out_dir / "manifest.json").is_file()
    assert not (out_dir / "grids").exists()
    assert not (out_dir / "prompt.md").exists()


def test_cli_compress_time_range_budget_and_workers(
    synthetic_lecture_bundle: tuple[Path, Path],
    tmp_path: Path,
) -> None:
    video_path, srt_path = synthetic_lecture_bundle
    out_dir = tmp_path / "cli_sliced_budget"
    res = runner.invoke(
        app,
        [
            "compress",
            str(video_path),
            "-o",
            str(out_dir),
            "--preset",
            "lecture",
            "--mode",
            "all",
            "--start",
            "00:00:12",
            "--end",
            "00:00:48",
            "--token-budget",
            "1500",
            "--target",
            "gemini",
            "--workers",
            "2",
            "--subtitles",
            str(srt_path),
        ],
    )
    assert res.exit_code == 0, res.stdout
    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["time_range"]["start_sec"] == 12.0
    assert manifest["time_range"]["end_sec"] == 48.0
    assert manifest["token_stats"]["compressed_total_gemini"] <= 1500
    assert all(12.0 <= kf["timestamp"] <= 48.0 for kf in manifest["keyframes"])


