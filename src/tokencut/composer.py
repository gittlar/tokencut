"""Contact-sheet grid rendering, 1-FPS AI MP4 assembly, and bundle documentation."""

from __future__ import annotations

import io
import json
import math
import subprocess
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from fpdf import FPDF
from PIL import Image, ImageDraw, ImageFont

from tokencut.config import CompressionConfig
from tokencut.media import Chapter, VideoInfo, format_timestamp, get_ffmpeg_binary
from tokencut.ocr import OcrEntry, format_ocr_entries
from tokencut.sampler import Keyframe
from tokencut.tokens import TokenStats
from tokencut.transcriber import Transcript, TranscriptSegment

_DIVIDER_PX = 2
_BG_COLOR = (24, 24, 24)
_DIVIDER_COLOR = (40, 40, 40)

_FONT_CANDIDATES: tuple[tuple[str, str | None], ...] = (
    # Windows
    ("C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/arialbd.ttf"),
    ("C:/Windows/Fonts/calibri.ttf", "C:/Windows/Fonts/calibrib.ttf"),
    # Linux
    ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
    ("/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf", "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"),
    # macOS
    ("/System/Library/Fonts/Supplemental/Arial.ttf", "/System/Library/Fonts/Supplemental/Arial Bold.ttf"),
)


@dataclass(frozen=True)
class GridArtifact:
    """Generated contact-sheet image metadata."""

    path: Path
    index: int
    start_ts: float
    end_ts: float
    frame_count: int
    width: int
    height: int


def _load_badge_font(font_size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    """Load a crisp scalable font with safe fallback across Pillow versions."""
    try:
        return ImageFont.load_default(size=font_size)
    except TypeError:  # Pillow < 10.1 fallback
        return ImageFont.load_default()


def render_timestamp_badge(
    img: Image.Image,
    timestamp_str: str,
    cell_num: int | None = None,
) -> Image.Image:
    """Draw a high-contrast timestamp badge in the top-left corner of an image tile."""
    label = f"#{cell_num} {timestamp_str}" if cell_num is not None else timestamp_str
    rgba = img.convert("RGBA")
    overlay = Image.new("RGBA", rgba.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    font_size = max(12, min(22, int(rgba.width * 0.036)))
    font = _load_badge_font(font_size)

    bbox = draw.textbbox((0, 0), label, font=font)
    text_w = bbox[2] - bbox[0]
    text_h = bbox[3] - bbox[1]

    pad_x = max(6, font_size // 2)
    pad_y = max(3, font_size // 4)
    margin = max(4, font_size // 3)

    x0, y0 = margin, margin
    x1 = x0 + text_w + pad_x * 2
    y1 = y0 + text_h + pad_y * 2

    draw.rounded_rectangle(
        [(x0, y0), (x1, y1)],
        radius=max(4, font_size // 3),
        fill=(12, 12, 14, 210),
        outline=(255, 255, 255, 90),
        width=1,
    )
    draw.text(
        (x0 + pad_x - bbox[0], y0 + pad_y - bbox[1]),
        label,
        font=font,
        fill=(255, 255, 255, 255),
    )

    combined = Image.alpha_composite(rgba, overlay)
    return combined.convert("RGB")


def compose_grids(
    keyframes: list[Keyframe],
    output_dir: Path,
    config: CompressionConfig,
) -> list[GridArtifact]:
    """Pack keyframes into contact-sheet grid JPEG images."""
    if not keyframes:
        raise ValueError("Cannot compose grids from an empty keyframe list.")

    grids_dir = Path(output_dir) / "grids"
    grids_dir.mkdir(parents=True, exist_ok=True)

    layout = config.grid_layout
    cols, rows = layout.cols, layout.rows
    per_grid = layout.capacity

    # Determine tile size from the first keyframe
    with Image.open(io.BytesIO(keyframes[0].jpeg_bytes)) as first_img:
        tile_w, tile_h = first_img.size

    canvas_w = cols * tile_w + max(0, cols - 1) * _DIVIDER_PX
    canvas_h = rows * tile_h + max(0, rows - 1) * _DIVIDER_PX

    artifacts: list[GridArtifact] = []
    total_grids = math.ceil(len(keyframes) / per_grid)

    for grid_idx in range(total_grids):
        chunk = keyframes[grid_idx * per_grid : (grid_idx + 1) * per_grid]
        canvas = Image.new("RGB", (canvas_w, canvas_h), _DIVIDER_COLOR)

        for local_idx in range(per_grid):
            col = local_idx % cols
            row = local_idx // cols
            x = col * (tile_w + _DIVIDER_PX)
            y = row * (tile_h + _DIVIDER_PX)

            if local_idx < len(chunk):
                kf = chunk[local_idx]
                global_cell_num = grid_idx * per_grid + local_idx + 1
                with Image.open(io.BytesIO(kf.jpeg_bytes)) as tile:
                    tile_rgb = tile.convert("RGB")
                    if tile_rgb.size != (tile_w, tile_h):
                        tile_rgb = tile_rgb.resize((tile_w, tile_h), Image.Resampling.LANCZOS)
                if config.show_timestamps:
                    tile_rgb = render_timestamp_badge(
                        tile_rgb,
                        format_timestamp(kf.timestamp),
                        cell_num=global_cell_num,
                    )
                canvas.paste(tile_rgb, (x, y))
            else:
                empty_tile = Image.new("RGB", (tile_w, tile_h), _BG_COLOR)
                canvas.paste(empty_tile, (x, y))

        out_path = grids_dir / f"grid_{grid_idx + 1:04d}.jpg"
        out_img = canvas.convert("L") if config.ocr_enhance else canvas
        out_img.save(out_path, format="JPEG", quality=config.jpeg_quality, optimize=True)

        artifacts.append(
            GridArtifact(
                path=out_path,
                index=grid_idx + 1,
                start_ts=chunk[0].timestamp,
                end_ts=chunk[-1].timestamp,
                frame_count=len(chunk),
                width=canvas_w,
                height=canvas_h,
            )
        )

    return artifacts


def compose_ai_mp4(grids: list[GridArtifact], output_mp4: Path) -> Path:
    """Encode contact-sheet grid images into a 1.0 FPS H.264 MP4 for video-native LLMs."""
    if not grids:
        raise ValueError("Cannot build MP4 from empty grid list.")

    ffmpeg = get_ffmpeg_binary()
    output_mp4 = Path(output_mp4)
    output_mp4.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.NamedTemporaryFile(
        mode="w",
        suffix=".txt",
        prefix="tokencut_concat_",
        delete=False,
        encoding="utf-8",
    ) as concat_file:
        concat_path = Path(concat_file.name)
        for grid in grids:
            safe_path = grid.path.resolve().as_posix().replace("'", "'\\''")
            concat_file.write(f"file '{safe_path}'\n")
            concat_file.write("duration 1\n")
        # FFmpeg concat demuxer requires the last image repeated without duration
        last_safe = grids[-1].path.resolve().as_posix().replace("'", "'\\''")
        concat_file.write(f"file '{last_safe}'\n")

    try:
        cmd = [
            ffmpeg,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat_path),
            "-r",
            "1",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            "-vf",
            "pad=ceil(iw/2)*2:ceil(ih/2)*2",
            str(output_mp4),
        ]
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        if proc.returncode != 0 or not output_mp4.is_file():
            raise RuntimeError(f"FFmpeg MP4 composition failed: {proc.stderr.strip()}")
    finally:
        concat_path.unlink(missing_ok=True)

    return output_mp4


def _configure_pdf_font(pdf: FPDF) -> tuple[str, bool]:
    """Register a Unicode TTF font if available on the host OS, else fallback to Helvetica."""
    for regular_str, bold_str in _FONT_CANDIDATES:
        regular_path = Path(regular_str)
        if regular_path.is_file():
            pdf.add_font("UniFont", "", str(regular_path))
            bold_path = Path(bold_str) if bold_str and Path(bold_str).is_file() else regular_path
            pdf.add_font("UniFont", "B", str(bold_path))
            return "UniFont", True
    return "Helvetica", False


def _pdf_safe_text(text: str, is_unicode: bool) -> str:
    if is_unicode:
        return text
    return text.encode("latin-1", "replace").decode("latin-1")


def _format_segment_window(segments: list[TranscriptSegment], start_ts: float, end_ts: float) -> str:
    """Format transcript segments within `[start_ts, end_ts)` into compact `[HH:MM:SS]` lines."""
    window_segs = [s for s in segments if start_ts <= s.start < end_ts]
    if not window_segs:
        return ""
    return Transcript(segments=window_segs).to_compact_text(merge_window_sec=15.0)


def _chapter_for_timestamp(chapters: Sequence[Chapter], ts: float) -> str | None:
    """Return the chapter title containing `ts`, if any."""
    for ch in chapters:
        if ch.start <= ts <= ch.end:
            return ch.title
    return None


def compose_ai_pdf(
    output_pdf: Path,
    info: VideoInfo,
    keyframes: list[Keyframe],
    grids: list[GridArtifact],
    transcript: Transcript,
    stats: TokenStats,
    config: CompressionConfig,
    chapters: Sequence[Chapter] = (),
    ocr_entries: Sequence[OcrEntry] = (),
) -> Path:
    """Create a single-file AI-ready PDF combining contact sheets and time-aligned transcript."""
    if not grids:
        raise ValueError("Cannot build PDF from empty grid list.")

    output_pdf = Path(output_pdf)
    output_pdf.parent.mkdir(parents=True, exist_ok=True)

    pdf = FPDF(orientation="P", unit="mm", format="A4")
    pdf.set_margins(12, 12, 12)
    pdf.set_auto_page_break(auto=True, margin=12)
    font_name, is_unicode = _configure_pdf_font(pdf)

    layout = config.grid_layout
    usable_w = pdf.w - 24.0  # 186mm on A4

    # Page 1: Overview, reading instructions, chapters, and grid index
    pdf.add_page()
    pdf.set_font(font_name, "B", 16)
    pdf.cell(0, 9, _pdf_safe_text("TokenCut Compressed Video Document", is_unicode), new_x="LMARGIN", new_y="NEXT")
    pdf.ln(2)

    pdf.set_font(font_name, "", 10)
    meta_lines = [
        f"Source video: {info.path.name}",
        f"Duration: {format_timestamp(info.duration_sec)} ({info.duration_sec:.1f}s) | Resolution: {info.width}x{info.height}",
        f"Preset: {config.preset.value} | Grid layout: {layout.cols}x{layout.rows} | Keyframes: {len(keyframes)} across {len(grids)} grid(s)",
        (
            f"Gemini tokens: {stats.original_video_tokens_standard:,} -> {stats.compressed_total_gemini:,} "
            f"({stats.compression_ratio_standard}x, {stats.savings_percent_standard}% saved)"
        ),
        f"Claude Vision: ~{stats.compressed_total_claude:,} tokens | GPT-4o: ~{stats.compressed_total_openai:,} tokens",
    ]
    for line in meta_lines:
        pdf.multi_cell(usable_w, 5.5, _pdf_safe_text(line, is_unicode))
    pdf.ln(3)

    pdf.set_font(font_name, "B", 11)
    pdf.cell(0, 7, _pdf_safe_text("Instructions for AI Model", is_unicode), new_x="LMARGIN", new_y="NEXT")
    pdf.set_font(font_name, "", 9.5)
    instructions = (
        f"Each following page contains one {layout.cols}x{layout.rows} visual contact sheet "
        "followed by the spoken transcript for that time span. Read grid tiles left-to-right, "
        "top-to-bottom. Each tile displays a #N HH:MM:SS timestamp badge from the original video."
    )
    pdf.multi_cell(usable_w, 5, _pdf_safe_text(instructions, is_unicode))
    pdf.ln(3)

    if chapters:
        pdf.set_font(font_name, "B", 11)
        pdf.cell(0, 7, _pdf_safe_text("Chapters", is_unicode), new_x="LMARGIN", new_y="NEXT")
        pdf.set_font(font_name, "", 9.5)
        for ch in chapters:
            ch_line = f"{format_timestamp(ch.start)} - {format_timestamp(ch.end)}  {ch.title}"
            pdf.cell(0, 5.2, _pdf_safe_text(ch_line, is_unicode), new_x="LMARGIN", new_y="NEXT")
        pdf.ln(3)

    pdf.set_font(font_name, "B", 11)
    pdf.cell(0, 7, _pdf_safe_text("Grid Index", is_unicode), new_x="LMARGIN", new_y="NEXT")
    pdf.set_font(font_name, "", 9.5)

    frame_cursor = 1
    grid_ranges: list[tuple[int, int]] = []
    for g in grids:
        start_num = frame_cursor
        end_num = frame_cursor + g.frame_count - 1
        frame_cursor = end_num + 1
        grid_ranges.append((start_num, end_num))
        row_text = (
            f"Grid {g.index}/{len(grids)}  |  Frames #{start_num}-#{end_num}  |  "
            f"{format_timestamp(g.start_ts)} -> {format_timestamp(g.end_ts)}"
        )
        pdf.cell(0, 5.5, _pdf_safe_text(row_text, is_unicode), new_x="LMARGIN", new_y="NEXT")

    # Pages 2..N: One page per contact-sheet grid + aligned transcript window
    max_img_w = usable_w
    max_img_h = 150.0

    for idx, g in enumerate(grids):
        pdf.add_page()
        start_num, end_num = grid_ranges[idx]
        header = (
            f"Grid #{g.index} / {len(grids)}  |  "
            f"{format_timestamp(g.start_ts)} -> {format_timestamp(g.end_ts)}  "
            f"(frames #{start_num} - #{end_num})"
        )
        chap_title = _chapter_for_timestamp(chapters, g.start_ts)
        if chap_title:
            short_title = chap_title if len(chap_title) <= 45 else f"{chap_title[:42]}..."
            header = f"{header}  |  {short_title}"
        pdf.set_font(font_name, "B", 11)
        pdf.cell(0, 7, _pdf_safe_text(header, is_unicode), new_x="LMARGIN", new_y="NEXT")
        pdf.ln(2)

        aspect = (g.height / g.width) if g.width > 0 else (9.0 / 16.0)
        draw_w = max_img_w
        draw_h = draw_w * aspect
        if draw_h > max_img_h:
            draw_h = max_img_h
            draw_w = draw_h / max(aspect, 1e-6)
        x_centered = pdf.l_margin + (usable_w - draw_w) / 2.0

        pdf.image(str(g.path), x=x_centered, y=pdf.get_y(), w=draw_w, h=draw_h)
        pdf.set_y(pdf.get_y() + draw_h + 4.0)

        window_start = 0.0 if idx == 0 else g.start_ts
        window_end = grids[idx + 1].start_ts if (idx + 1) < len(grids) else float("inf")
        segment_text = _format_segment_window(transcript.segments, window_start, window_end)

        pdf.set_font(font_name, "B", 9.5)
        pdf.cell(0, 6, _pdf_safe_text("Transcript (Time-Aligned)", is_unicode), new_x="LMARGIN", new_y="NEXT")
        pdf.set_font(font_name, "", 9)
        body = segment_text if segment_text else "[No spoken dialogue in this window]"
        pdf.multi_cell(usable_w, 4.8, _pdf_safe_text(body, is_unicode))

        if ocr_entries:
            window_ocr = [
                e for e in ocr_entries if start_num <= e.frame_index <= end_num
            ]
            if window_ocr:
                pdf.ln(2)
                pdf.set_font(font_name, "B", 9.5)
                pdf.cell(0, 6, _pdf_safe_text("On-Screen Text (OCR)", is_unicode), new_x="LMARGIN", new_y="NEXT")
                pdf.set_font(font_name, "", 8.5)
                pdf.multi_cell(usable_w, 4.4, _pdf_safe_text(format_ocr_entries(window_ocr), is_unicode))

    pdf.output(str(output_pdf))
    return output_pdf


def write_bundle_docs(
    output_dir: Path,
    info: VideoInfo,
    keyframes: list[Keyframe],
    grids: list[GridArtifact],
    transcript: Transcript,
    stats: TokenStats,
    config: CompressionConfig,
    mp4_path: Path | None = None,
    pdf_path: Path | None = None,
    grids_kept: bool = True,
    chapters: Sequence[Chapter] = (),
    ocr_entries: Sequence[OcrEntry] = (),
) -> tuple[Path | None, Path | None, Path]:
    """Write `transcript.txt`, `prompt.md`, and `manifest.json` in `output_dir`."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    compact_transcript = transcript.to_compact_text()
    is_bundle_mode = config.mode.value in ("bundle", "both", "all")

    transcript_path: Path | None = None
    if compact_transcript or is_bundle_mode:
        transcript_path = output_dir / "transcript.txt"
        transcript_path.write_text(
            compact_transcript if compact_transcript else "[No speech transcript available]",
            encoding="utf-8",
        )

    prompt_path: Path | None = None
    if is_bundle_mode:
        prompt_path = output_dir / "prompt.md"
        layout = config.grid_layout
        lines: list[str] = [
            "# TokenCut Compressed Video Context",
            "",
            f"- **Source video**: `{info.path.name}`",
            f"- **Duration**: `{format_timestamp(info.duration_sec)}` ({info.duration_sec:.1f}s)",
            f"- **Preset**: `{config.preset.value}` | **Grid layout**: `{layout.cols}x{layout.rows}`",
            f"- **Keyframes selected**: `{len(keyframes)}` across `{len(grids)}` contact-sheet grid(s)",
            f"- **Token compression (Gemini standard)**: `{stats.original_video_tokens_standard:,}` -> `{stats.compressed_total_gemini:,}` tokens (`{stats.compression_ratio_standard}x`, `{stats.savings_percent_standard}%` saved)",
            "",
            "## How to Read These Visual Grids",
            f"Each attached image (`grids/grid_XXXX.jpg`) is a `{layout.cols}x{layout.rows}` contact sheet of deduplicated video frames.",
            "Read frames **left-to-right, top-to-bottom**. Each tile has a `#N HH:MM:SS` badge showing its exact timestamp in the original video.",
            "Cross-reference visual changes with the timestamped speech transcript below.",
            "",
        ]
        if chapters:
            lines.extend(
                [
                    "## Chapters",
                    "| Start | End | Title |",
                    "| --- | --- | --- |",
                ]
            )
            for ch in chapters:
                lines.append(
                    f"| `{format_timestamp(ch.start)}` | `{format_timestamp(ch.end)}` | {ch.title} |"
                )
            lines.append("")

        lines.extend(
            [
                "## Grid Index",
                "| Grid File | Frame Range | Timestamp Span |",
                "| --- | --- | --- |",
            ]
        )
        frame_cursor = 1
        for g in grids:
            start_num = frame_cursor
            end_num = frame_cursor + g.frame_count - 1
            frame_cursor = end_num + 1
            lines.append(
                f"| `{g.path.name}` | `#{start_num}` - `#{end_num}` | `{format_timestamp(g.start_ts)}` -> `{format_timestamp(g.end_ts)}` |"
            )

        lines.extend(
            [
                "",
                "## Speech Transcript",
                "```text",
                compact_transcript if compact_transcript else "[No speech transcript available]",
                "```",
                "",
            ]
        )
        if ocr_entries:
            lines.extend(
                [
                    "## On-Screen Text (OCR)",
                    "```text",
                    format_ocr_entries(ocr_entries),
                    "```",
                    "",
                ]
            )
        prompt_path.write_text("\n".join(lines), encoding="utf-8")

    manifest_path = output_dir / "manifest.json"
    manifest_data = {
        "source": {
            "path": str(info.path),
            "filename": info.path.name,
            "duration_sec": round(info.duration_sec, 3),
            "duration_hms": format_timestamp(info.duration_sec),
            "fps": round(info.fps, 3),
            "resolution": f"{info.width}x{info.height}",
            "has_audio": info.has_audio,
            "file_size_bytes": info.file_size_bytes,
        },
        "time_range": {
            "start_sec": config.start_sec,
            "end_sec": config.end_sec,
        },
        "chapters": [
            {
                "start": round(ch.start, 3),
                "end": round(ch.end, 3),
                "start_hms": format_timestamp(ch.start),
                "title": ch.title,
            }
            for ch in chapters
        ],
        "config": config.model_dump(mode="json"),
        "outputs": {
            "output_dir": str(output_dir.resolve()),
            "grids": [
                {
                    "index": g.index,
                    "path": str(g.path.resolve()) if grids_kept else None,
                    "start_ts": round(g.start_ts, 3),
                    "end_ts": round(g.end_ts, 3),
                    "frame_count": g.frame_count,
                    "width": g.width,
                    "height": g.height,
                }
                for g in grids
            ],
            "pdf_path": str(pdf_path.resolve()) if pdf_path else None,
            "mp4_path": str(mp4_path.resolve()) if mp4_path else None,
            "prompt_path": str(prompt_path.resolve()) if prompt_path else None,
            "transcript_path": str(transcript_path.resolve()) if transcript_path else None,
        },
        "keyframes": [
            {
                "index": i + 1,
                "timestamp": round(kf.timestamp, 3),
                "timestamp_hms": format_timestamp(kf.timestamp),
                "reason": kf.reason,
                "score": round(kf.score, 4),
            }
            for i, kf in enumerate(keyframes)
        ],
        "transcript": {
            "source": transcript.source,
            "language": transcript.language,
            "segment_count": len(transcript.segments),
        },
        "ocr": [
            {
                "frame_index": e.frame_index,
                "timestamp": round(e.timestamp, 3),
                "timestamp_hms": format_timestamp(e.timestamp),
                "text": e.text,
            }
            for e in ocr_entries
        ],
        "token_stats": stats.model_dump(mode="json"),
    }
    manifest_path.write_text(json.dumps(manifest_data, indent=2, ensure_ascii=False), encoding="utf-8")

    return transcript_path, prompt_path, manifest_path
