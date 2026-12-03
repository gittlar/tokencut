"""MCP server exposing TokenCut video compression and two-stage zoom tools for AI agents."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any

from tokencut.config import (
    PRESET_DESCRIPTIONS,
    PRESETS,
    CompressionConfig,
    OutputMode,
    PresetName,
    TargetModel,
    parse_token_budget,
)
from tokencut.media import format_timestamp, parse_timestamp, probe_video
from tokencut.pipeline import compress_video
from tokencut.remote import is_url, probe_remote_video
from tokencut.tokens import estimate_dry_run
from tokencut.zoom import CropBox
from tokencut.zoom import extract_hq_frame as run_extract_hq_frame
from tokencut.zoom import zoom_video_interval as run_zoom_video_interval

try:
    from mcp.server.mcpserver import MCPServer
except ImportError:  # pragma: no cover - fallback for mcp<2
    from mcp.server.fastmcp import FastMCP as MCPServer  # type: ignore[no-redef]


def create_mcp_server() -> MCPServer:
    """Create and configure the TokenCut MCPServer instance."""
    mcp = MCPServer(
        name="tokencut",
        instructions=(
            "Two-stage multimodal video workflow: "
            "(1) Start with `compress_video_for_llm` (or `estimate_video_tokens`) to get "
            "token-efficient contact-sheet grids, speech transcripts, and optional OCR text. "
            "(2) If tiny code, UI text, or fast motion needs closer inspection at a specific "
            "timestamp, call `extract_hq_frame` or `zoom_video_interval` (both support ROI crop)."
        ),
    )

    @mcp.tool(
        description=(
            "Compress a long local video or remote URL (e.g. YouTube) into an LLM-ready "
            "contact-sheet bundle, single-file AI PDF, and/or 1-FPS MP4. Supports time "
            "slicing (start/end), strict token_budget targeting, chapters, local OCR, and parallel workers."
        )
    )
    def compress_video_for_llm(
        video_path: str,
        output_dir: str | None = None,
        preset: str = "balanced",
        mode: str = "bundle",
        max_frames: int | None = None,
        token_budget: str | None = None,
        target_model: str = "gemini",
        start: str | None = None,
        end: str | None = None,
        workers: int = 0,
        subtitles_path: str | None = None,
        transcribe: bool = True,
        ignore_webcam: bool | None = None,
        extract_ocr: bool = False,
        ocr_enhance: bool | None = None,
    ) -> str:
        preset_enum = PresetName(preset.lower())
        mode_enum = OutputMode(mode.lower())
        target_enum = TargetModel(target_model.lower())
        cfg = CompressionConfig.from_preset(
            preset=preset_enum,
            mode=mode_enum,
            max_frames=max_frames,
            token_budget=parse_token_budget(token_budget) if token_budget is not None else None,
            target_model=target_enum,
            start_sec=parse_timestamp(start) if start is not None else None,
            end_sec=parse_timestamp(end) if end is not None else None,
            workers=workers,
            subtitles_path=Path(subtitles_path) if subtitles_path else None,
            transcribe=transcribe,
            ignore_webcam=ignore_webcam,
            extract_ocr=extract_ocr,
            ocr_enhance=ocr_enhance,
        )
        source: str | Path = video_path if is_url(video_path) else Path(video_path)
        result = compress_video(
            video_path=source,
            output_dir=Path(output_dir) if output_dir else None,
            config=cfg,
        )
        payload: dict[str, Any] = {
            "output_dir": str(result.output_dir),
            "video_name": result.video_name,
            "duration_sec": round(result.duration_sec, 2),
            "duration_hms": format_timestamp(result.duration_sec),
            "chapters_count": result.chapters_count,
            "ocr_entries_count": result.ocr_entries_count,
            "keyframes_count": result.keyframes_count,
            "grids_count": result.grids_count,
            "grid_paths": [str(p) for p in result.grid_paths],
            "pdf_path": str(result.pdf_path) if result.pdf_path else None,
            "mp4_path": str(result.mp4_path) if result.mp4_path else None,
            "prompt_path": str(result.prompt_path) if result.prompt_path else None,
            "transcript_path": str(result.transcript_path) if result.transcript_path else None,
            "manifest_path": str(result.manifest_path),
            "elapsed_sec": result.elapsed_sec,
            "token_stats": result.token_stats.model_dump(mode="json"),
        }
        return json.dumps(payload, indent=2, ensure_ascii=False)

    @mcp.tool(
        description=(
            "Estimate original vs compressed LLM token usage and cost for a local video "
            "or remote URL (e.g. YouTube) without downloading or encoding."
        )
    )
    def estimate_video_tokens(
        video_path: str,
        preset: str = "balanced",
        token_budget: str | None = None,
        target_model: str = "gemini",
        start: str | None = None,
        end: str | None = None,
    ) -> str:
        preset_enum = PresetName(preset.lower())
        target_enum = TargetModel(target_model.lower())
        info = probe_remote_video(video_path) if is_url(video_path) else probe_video(Path(video_path))
        cfg = CompressionConfig.from_preset(
            preset=preset_enum,
            token_budget=parse_token_budget(token_budget) if token_budget is not None else None,
            target_model=target_enum,
            start_sec=parse_timestamp(start) if start is not None else None,
            end_sec=parse_timestamp(end) if end is not None else None,
        )
        est = estimate_dry_run(info, cfg)
        payload = {
            "video_name": info.path.name,
            "duration_sec": round(est["duration_sec"], 2),
            "duration_hms": format_timestamp(est["duration_sec"]),
            "chapters_count": len(info.chapters),
            "resolution": f"{info.width}x{info.height}",
            "fps": round(info.fps, 2),
            "has_audio": info.has_audio,
            "preset": preset_enum.value,
            "estimated_keyframes": est["estimated_keyframes"],
            "estimated_grids": est["estimated_grids"],
            "grid_dimensions": est["grid_dimensions"],
            "token_stats": est["token_stats"].model_dump(mode="json"),
        }
        return json.dumps(payload, indent=2, ensure_ascii=False)

    @mcp.tool(
        description=(
            "Stage-2 close-up: extract a single high-resolution JPEG frame at `timestamp` "
            "(with optional normalized ROI `crop='x,y,w,h'` and `ocr_enhance`) to inspect tiny text or UI."
        )
    )
    def extract_hq_frame(
        video_path: str,
        timestamp: str,
        output_path: str | None = None,
        max_width: int = 1920,
        crop: str | None = None,
        ocr_enhance: bool = False,
    ) -> str:
        src = Path(video_path)
        ts_sec = parse_timestamp(timestamp)
        crop_box = CropBox.parse(crop) if crop else None
        out = (
            Path(output_path)
            if output_path
            else Path(tempfile.gettempdir()) / f"{src.stem}_hq_{int(round(ts_sec))}s.jpg"
        )
        res = run_extract_hq_frame(
            video_path=src,
            timestamp_sec=ts_sec,
            output_path=out,
            max_width=max_width,
            crop=crop_box,
            ocr_enhance=ocr_enhance,
        )
        return json.dumps(res, indent=2, ensure_ascii=False)

    @mcp.tool(
        description=(
            "Stage-2 close-up: sample up to `max_frames` densely inside `[start, end]` "
            "into high-res contact sheets (with optional normalized ROI `crop='x,y,w,h'` and `ocr_enhance`)."
        )
    )
    def zoom_video_interval(
        video_path: str,
        start: str,
        end: str,
        output_dir: str | None = None,
        max_frames: int = 16,
        grid: str = "2x2",
        tile_width: int = 768,
        crop: str | None = None,
        ocr_enhance: bool = False,
    ) -> str:
        src = Path(video_path)
        s_sec = parse_timestamp(start)
        e_sec = parse_timestamp(end)
        crop_box = CropBox.parse(crop) if crop else None
        out_dir = (
            Path(output_dir)
            if output_dir
            else Path(tempfile.gettempdir()) / f"{src.stem}_zoom_{int(s_sec)}_{int(e_sec)}"
        )
        res = run_zoom_video_interval(
            video_path=src,
            start_sec=s_sec,
            end_sec=e_sec,
            output_dir=out_dir,
            max_frames=max_frames,
            grid=grid,
            tile_width=tile_width,
            crop=crop_box,
            ocr_enhance=ocr_enhance,
        )
        return json.dumps(res, indent=2, ensure_ascii=False)

    @mcp.tool(description="List all built-in TokenCut compression presets and their parameters.")
    def list_presets() -> str:
        payload = {
            name.value: {
                "description": PRESET_DESCRIPTIONS[name],
                **PRESETS[name],
            }
            for name in PresetName
        }
        return json.dumps(payload, indent=2, ensure_ascii=False)

    return mcp


def run_mcp_server() -> None:
    """Run the TokenCut MCP server over stdio."""
    server = create_mcp_server()
    server.run(transport="stdio")
