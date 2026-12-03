"""Typer CLI for TokenCut."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.panel import Panel
from rich.progress import BarColumn, Progress, SpinnerColumn, TextColumn, TimeElapsedColumn
from rich.table import Table

from tokencut.ask import AskProvider, ask_video
from tokencut.cache import clear_cache, compress_video_cached, list_cache_entries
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
from tokencut.pipeline import CompressionResult, compress_video
from tokencut.remote import is_url, probe_remote_video
from tokencut.tokens import estimate_dry_run
from tokencut.zoom import CropBox, extract_hq_frame, zoom_video_interval

app = typer.Typer(
    name="tokencut",
    help="Compress long videos for multimodal LLMs by 10-30x in token usage.",
    no_args_is_help=True,
)
cache_app = typer.Typer(help="Inspect or clear the local TokenCut compression cache.")
app.add_typer(cache_app, name="cache")
console = Console()


def _print_result_report(result: CompressionResult) -> None:
    """Render an ASCII-safe Rich summary table for compression output."""
    s = result.token_stats
    table = Table(title=f"TokenCut Summary: {result.video_name}", show_header=True, header_style="bold cyan")
    table.add_column("Metric", style="bold")
    table.add_column("Original", justify="right")
    table.add_column("Compressed", justify="right", style="green")
    table.add_column("Savings", justify="right", style="bold yellow")

    table.add_row(
        "Gemini (High 1 FPS)",
        f"{s.original_video_tokens_standard:,} tok",
        f"{s.compressed_total_gemini:,} tok",
        f"{s.compression_ratio_standard}x ({s.savings_percent_standard}%)",
    )
    table.add_row(
        "Gemini (Low/Med)",
        f"{s.original_video_tokens_low:,} tok",
        f"{s.compressed_total_gemini:,} tok",
        f"{s.compression_ratio_low}x ({s.savings_percent_low}%)",
    )
    table.add_row(
        "Claude Vision (Images + Text)",
        "N/A (no native video)",
        f"{s.compressed_total_claude:,} tok",
        "Unlocked",
    )
    table.add_row(
        "GPT-4o High-Detail (Images + Text)",
        "N/A (no native video)",
        f"{s.compressed_total_openai:,} tok",
        "Unlocked",
    )
    table.add_row(
        "Est. Gemini Pro Input Cost",
        f"${s.estimated_cost_original_usd:.4f}",
        f"${s.estimated_cost_compressed_usd:.4f}",
        f"-${max(0.0, s.estimated_cost_original_usd - s.estimated_cost_compressed_usd):.4f}",
    )

    console.print()
    console.print(table)

    slice_info = ""
    if result.start_sec is not None or result.end_sec is not None:
        s_str = format_timestamp(result.start_sec or 0.0)
        e_str = format_timestamp(result.end_sec) if result.end_sec is not None else "END"
        slice_info = f" | [bold]Range:[/bold] {s_str} -> {e_str}"

    chap_info = f" | [bold]Chapters:[/bold] {result.chapters_count}" if result.chapters_count > 0 else ""
    ocr_info = f" | [bold]OCR tokens:[/bold] {s.ocr_tokens:,}" if result.ocr_entries_count > 0 else ""

    details = [
        (
            f"[bold]Duration:[/bold] {format_timestamp(result.duration_sec)} ({result.duration_sec:.1f}s)"
            f"{slice_info}{chap_info} | [bold]Elapsed:[/bold] {result.elapsed_sec}s"
        ),
        f"[bold]Keyframes:[/bold] {result.keyframes_count} frames -> {result.grids_count} contact-sheet grid(s)",
        f"[bold]Transcript tokens:[/bold] {s.transcript_tokens:,}{ocr_info} | [bold]Grid image tokens (Gemini):[/bold] {s.compressed_image_tokens_gemini:,}",
        f"[bold]Output dir:[/bold] {result.output_dir}",
    ]
    if result.pdf_path:
        details.append(f"[bold]AI PDF (single file):[/bold] {result.pdf_path}")
    if result.prompt_path:
        details.append(f"[bold]Prompt bundle:[/bold] {result.prompt_path}")
    if result.transcript_path:
        details.append(f"[bold]Transcript:[/bold] {result.transcript_path}")
    if result.mp4_path:
        details.append(f"[bold]AI MP4 (1 FPS):[/bold] {result.mp4_path}")
    details.append(f"[bold]Manifest:[/bold] {result.manifest_path}")

    console.print(Panel("\n".join(details), title="Artifacts", border_style="cyan"))


@app.command()
def compress(
    source: Annotated[str, typer.Argument(help="Local video file path or remote URL (e.g. YouTube).")],
    output_dir: Annotated[Path | None, typer.Option("-o", "--output", help="Output directory.")] = None,
    preset: Annotated[PresetName, typer.Option("--preset", help="Compression preset.")] = PresetName.BALANCED,
    mode: Annotated[
        OutputMode, typer.Option("--mode", help="Output mode: bundle, pdf, mp4, both, or all.")
    ] = OutputMode.BUNDLE,
    grid: Annotated[str | None, typer.Option("--grid", help="Contact-sheet layout, e.g. 2x2 or 3x3.")] = None,
    tile_width: Annotated[
        int | None, typer.Option("--tile-width", min=128, max=1920, help="Tile width in pixels.")
    ] = None,
    max_frames: Annotated[
        int | None, typer.Option("--max-frames", min=2, help="Hard limit on kept keyframes.")
    ] = None,
    token_budget: Annotated[
        str | None,
        typer.Option("--token-budget", help="Target total token budget, e.g. '150k' or '50000'."),
    ] = None,
    target: Annotated[
        TargetModel,
        typer.Option("--target", help="Target model for --token-budget: gemini, claude, or openai."),
    ] = TargetModel.GEMINI,
    start: Annotated[
        str | None,
        typer.Option("--start", help="Start timestamp (e.g. 01:15:00, 15m, or seconds)."),
    ] = None,
    end: Annotated[
        str | None,
        typer.Option("--end", help="End timestamp (e.g. 02:40:00, 45m, or seconds)."),
    ] = None,
    workers: Annotated[
        int,
        typer.Option("--workers", min=0, max=16, help="Parallel sampling workers (0 = auto)."),
    ] = 0,
    subtitles: Annotated[
        Path | None, typer.Option("--subtitles", exists=True, dir_okay=False, help="Existing .srt or .vtt file.")
    ] = None,
    whisper_model: Annotated[str, typer.Option("--whisper-model", help="faster-whisper model size.")] = "base",
    language: Annotated[
        str | None, typer.Option("--language", help="Spoken language code (e.g. en, ru).")
    ] = None,
    no_audio: Annotated[bool, typer.Option("--no-audio", help="Skip audio transcription.")] = False,
    ignore_webcam: Annotated[
        bool | None,
        typer.Option(
            "--ignore-webcam/--no-ignore-webcam",
            help="Suppress persistent corner webcam motion (defaults to preset setting).",
        ),
    ] = None,
    ocr: Annotated[
        bool,
        typer.Option("--ocr", help="Extract on-screen text from keyframes using local RapidOCR."),
    ] = False,
    ocr_enhance: Annotated[
        bool | None,
        typer.Option(
            "--ocr-enhance/--no-ocr-enhance",
            help="Apply grayscale + contrast + sharpen preprocessing to frames.",
        ),
    ] = None,
    force_whisper: Annotated[
        bool, typer.Option("--force-whisper", help="Run local Whisper even when remote subtitles exist.")
    ] = False,
    keep_download: Annotated[
        bool, typer.Option("--keep-download", help="Keep downloaded remote video inside output directory.")
    ] = False,
    proxy: Annotated[
        str | None, typer.Option("--proxy", help="HTTP/SOCKS proxy URL for remote downloads.")
    ] = None,
    cache: Annotated[
        bool, typer.Option("--cache", help="Reuse or populate local compression cache (when -o is omitted).")
    ] = False,
) -> None:
    """Compress a long video or URL into an LLM-ready bundle, PDF, and/or 1-FPS MP4."""
    remote = is_url(source)
    if not remote:
        local_path = Path(source)
        if not local_path.is_file():
            console.print(f"[red]Error:[/red] Video file not found: {source}")
            raise typer.Exit(code=2)

    try:
        parsed_start = parse_timestamp(start) if start is not None else None
        parsed_end = parse_timestamp(end) if end is not None else None
        parsed_budget = parse_token_budget(token_budget) if token_budget is not None else None
        cfg = CompressionConfig.from_preset(
            preset=preset,
            mode=mode,
            grid=grid,
            tile_width=tile_width,
            max_frames=max_frames,
            token_budget=parsed_budget,
            target_model=target,
            start_sec=parsed_start,
            end_sec=parsed_end,
            workers=workers,
            subtitles_path=subtitles,
            whisper_model=whisper_model,
            language=language,
            transcribe=not no_audio,
            ignore_webcam=ignore_webcam,
            extract_ocr=ocr,
            ocr_enhance=ocr_enhance,
            force_whisper=force_whisper,
            keep_download=keep_download,
            proxy=proxy,
        )
    except Exception as exc:
        console.print(f"[red]Configuration error:[/red] {exc}")
        raise typer.Exit(code=2) from exc

    with Progress(
        SpinnerColumn(spinner_name="line"),
        TextColumn("[bold cyan]{task.description}"),
        BarColumn(bar_width=28),
        TextColumn("{task.percentage:>3.0f}%"),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        task_id = progress.add_task("Starting...", total=100)

        if remote:
            stage_weights = {
                "download": (0, 22),
                "probe": (22, 27),
                "transcribe": (27, 50),
                "sample": (50, 78),
                "ocr": (78, 88),
                "compose": (88, 100),
            }
        else:
            stage_weights = {
                "probe": (0, 5),
                "transcribe": (5, 42),
                "sample": (42, 76),
                "ocr": (76, 86),
                "compose": (86, 100),
            }

        def _on_progress(stage: str, frac: float, message: str) -> None:
            start_pct, end_pct = stage_weights.get(stage, (0, 100))
            overall = start_pct + (end_pct - start_pct) * max(0.0, min(1.0, frac))
            progress.update(task_id, completed=overall, description=message)

        try:
            src_arg = source if remote else Path(source)
            if cache and output_dir is None:
                result, _ = compress_video_cached(
                    video_path=src_arg,
                    config=cfg,
                    use_cache=True,
                    progress_cb=_on_progress,
                )
            else:
                result = compress_video(
                    video_path=src_arg,
                    output_dir=output_dir,
                    config=cfg,
                    progress_cb=_on_progress,
                )
        except Exception as exc:
            console.print(f"\n[red]Compression failed:[/red] {exc}")
            raise typer.Exit(code=1) from exc

    _print_result_report(result)


@app.command()
def frame(
    video: Annotated[Path, typer.Argument(exists=True, dir_okay=False, readable=True, help="Local video file.")],
    timestamp: Annotated[str, typer.Argument(help="Timestamp (e.g. 01:23:45, 5m, or seconds).")],
    output: Annotated[Path | None, typer.Option("-o", "--output", help="Output JPEG file path.")] = None,
    max_width: Annotated[int, typer.Option("--max-width", min=128, max=4096, help="Maximum width in pixels.")] = 1920,
    crop: Annotated[str | None, typer.Option("--crop", help="Normalized ROI 'x,y,w,h', e.g. '0.5,0.5,0.5,0.5'.")] = None,
    ocr_enhance: Annotated[bool, typer.Option("--ocr-enhance", help="Apply high-contrast grayscale sharpening.")] = False,
) -> None:
    """Extract a single high-resolution frame (with optional ROI crop) for close-up inspection."""
    try:
        ts_sec = parse_timestamp(timestamp)
        crop_box = CropBox.parse(crop) if crop else None
        out_path = output or (video.parent / f"{video.stem}_frame_{int(round(ts_sec))}s.jpg")
        res = extract_hq_frame(
            video_path=video,
            timestamp_sec=ts_sec,
            output_path=out_path,
            max_width=max_width,
            crop=crop_box,
            ocr_enhance=ocr_enhance,
        )
    except Exception as exc:
        console.print(f"[red]Frame extraction failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    console.print(
        f"[green]Saved HQ frame:[/green] {res['path']} "
        f"({res['width']}x{res['height']} @ {res['timestamp_hms']})"
    )


@app.command()
def zoom(
    video: Annotated[Path, typer.Argument(exists=True, dir_okay=False, readable=True, help="Local video file.")],
    start: Annotated[str, typer.Argument(help="Interval start timestamp (e.g. 00:05:00 or seconds).")],
    end: Annotated[str, typer.Argument(help="Interval end timestamp (e.g. 00:05:30 or seconds).")],
    output_dir: Annotated[Path | None, typer.Option("-o", "--output", help="Output directory.")] = None,
    max_frames: Annotated[int, typer.Option("--max-frames", min=1, max=64, help="Frames to capture in interval.")] = 16,
    grid: Annotated[str, typer.Option("--grid", help="Contact-sheet layout, e.g. 2x2 or 3x3.")] = "2x2",
    tile_width: Annotated[int, typer.Option("--tile-width", min=128, max=1920, help="Tile width in pixels.")] = 768,
    crop: Annotated[str | None, typer.Option("--crop", help="Normalized ROI 'x,y,w,h', e.g. '0.5,0.5,0.5,0.5'.")] = None,
    ocr_enhance: Annotated[bool, typer.Option("--ocr-enhance", help="Apply high-contrast grayscale sharpening.")] = False,
) -> None:
    """Zoom into a short interval and render high-resolution contact sheets."""
    try:
        s_sec = parse_timestamp(start)
        e_sec = parse_timestamp(end)
        crop_box = CropBox.parse(crop) if crop else None
        out_dir = output_dir or (video.parent / f"{video.stem}_zoom_{int(s_sec)}_{int(e_sec)}")
        res = zoom_video_interval(
            video_path=video,
            start_sec=s_sec,
            end_sec=e_sec,
            output_dir=out_dir,
            max_frames=max_frames,
            grid=grid,
            tile_width=tile_width,
            crop=crop_box,
            ocr_enhance=ocr_enhance,
        )
    except Exception as exc:
        console.print(f"[red]Zoom failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    console.print(
        f"[green]Saved {res['grids_count']} zoom grid(s) ({res['frames_count']} frames)[/green] "
        f"for {res['start_hms']} -> {res['end_hms']} in {res['output_dir']}"
    )


@app.command()
def estimate(
    source: Annotated[str, typer.Argument(help="Local video file path or remote URL (e.g. YouTube).")],
    preset: Annotated[PresetName, typer.Option("--preset", help="Preset to estimate with.")] = PresetName.BALANCED,
    max_frames: Annotated[
        int | None, typer.Option("--max-frames", min=2, help="Optional max keyframes budget.")
    ] = None,
    token_budget: Annotated[
        str | None,
        typer.Option("--token-budget", help="Target total token budget, e.g. '150k' or '50000'."),
    ] = None,
    target: Annotated[
        TargetModel,
        typer.Option("--target", help="Target model for --token-budget: gemini, claude, or openai."),
    ] = TargetModel.GEMINI,
    start: Annotated[
        str | None,
        typer.Option("--start", help="Start timestamp (e.g. 01:15:00, 15m, or seconds)."),
    ] = None,
    end: Annotated[
        str | None,
        typer.Option("--end", help="End timestamp (e.g. 02:40:00, 45m, or seconds)."),
    ] = None,
    language: Annotated[
        str | None, typer.Option("--language", help="Language hint (e.g. 'ru' uses 5.5 tok/s speech rate).")
    ] = None,
    proxy: Annotated[
        str | None, typer.Option("--proxy", help="HTTP/SOCKS proxy URL for remote video probing.")
    ] = None,
    no_audio: Annotated[bool, typer.Option("--no-audio", help="Estimate without audio transcription.")] = False,
) -> None:
    """Estimate original vs compressed token usage without processing the video."""
    try:
        parsed_start = parse_timestamp(start) if start is not None else None
        parsed_end = parse_timestamp(end) if end is not None else None
        parsed_budget = parse_token_budget(token_budget) if token_budget is not None else None
        cfg = CompressionConfig.from_preset(
            preset=preset,
            max_frames=max_frames,
            token_budget=parsed_budget,
            target_model=target,
            start_sec=parsed_start,
            end_sec=parsed_end,
            language=language,
            proxy=proxy,
            transcribe=not no_audio,
        )
    except Exception as exc:
        console.print(f"[red]Configuration error:[/red] {exc}")
        raise typer.Exit(code=2) from exc

    try:
        if is_url(source):
            info = probe_remote_video(source, proxy=proxy)
        else:
            local_path = Path(source)
            if not local_path.is_file():
                console.print(f"[red]Error:[/red] Video file not found: {source}")
                raise typer.Exit(code=2)
            info = probe_video(local_path)
    except typer.Exit:
        raise
    except Exception as exc:
        console.print(f"[red]Probe failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    est = estimate_dry_run(info, cfg)
    s = est["token_stats"]
    est_dur = est["duration_sec"]

    table = Table(title=f"Token Estimate ({preset.value}): {info.path.name}", header_style="bold cyan")
    table.add_column("Metric", style="bold")
    table.add_column("Value", justify="right")

    table.add_row("Duration (active slice)", f"{format_timestamp(est_dur)} ({est_dur:.1f}s)")
    table.add_row("Resolution / FPS", f"{info.width}x{info.height} @ {info.fps:.2f} fps")
    if info.chapters:
        table.add_row("Chapters detected", str(len(info.chapters)))
    table.add_row(
        "Estimated Keyframes / Grids",
        f"~{est['estimated_keyframes']} frames -> ~{est['estimated_grids']} grids ({est['grid_dimensions']})",
    )
    table.add_row("Original Gemini (High 1 FPS)", f"{s.original_video_tokens_standard:,} tokens (${s.estimated_cost_original_usd:.4f})")
    table.add_row("Original Gemini (Low/Med)", f"{s.original_video_tokens_low:,} tokens")
    table.add_row("Estimated Compressed (Gemini)", f"{s.compressed_total_gemini:,} tokens (${s.estimated_cost_compressed_usd:.4f})")
    table.add_row("Estimated Compressed (Claude)", f"{s.compressed_total_claude:,} tokens")
    table.add_row("Estimated Compressed (GPT-4o)", f"{s.compressed_total_openai:,} tokens")
    table.add_row("Projected Compression", f"{s.compression_ratio_standard}x ({s.savings_percent_standard}% saved)")

    console.print(table)


@app.command()
def presets() -> None:
    """List all built-in TokenCut compression presets."""
    table = Table(title="TokenCut Built-in Presets", header_style="bold cyan")
    table.add_column("Preset", style="bold green", no_wrap=True, min_width=8)
    table.add_column("FPS", justify="right", no_wrap=True)
    table.add_column("Thresh", justify="right", no_wrap=True)
    table.add_column("Gap", justify="right", no_wrap=True)
    table.add_column("Layout", justify="center", no_wrap=True)
    table.add_column("Best For")

    for name in PresetName:
        p = PRESETS[name]
        table.add_row(
            name.value,
            f"{p['sample_fps']}",
            f"{p['change_threshold']}",
            f"{p['min_interval_sec']:.0f}-{p['max_gap_sec']:.0f}s",
            f"{p['grid']}@{p['tile_width']}",
            PRESET_DESCRIPTIONS[name],
        )

    console.print(table)


@app.command()
def ask(
    source: Annotated[str, typer.Argument(help="Local video file path or remote URL (e.g. YouTube).")],
    question: Annotated[str, typer.Argument(help="Question to ask about the video.")],
    provider: Annotated[
        AskProvider, typer.Option("--provider", help="LLM provider: auto, gemini, claude, or openai.")
    ] = AskProvider.AUTO,
    model: Annotated[str | None, typer.Option("--model", help="Override model name for the provider.")] = None,
    preset: Annotated[PresetName, typer.Option("--preset", help="Compression preset.")] = PresetName.BALANCED,
    token_budget: Annotated[
        str | None, typer.Option("--token-budget", help="Target token budget, e.g. '150k'.")
    ] = None,
    start: Annotated[str | None, typer.Option("--start", help="Start timestamp.")] = None,
    end: Annotated[str | None, typer.Option("--end", help="End timestamp.")] = None,
    workers: Annotated[int, typer.Option("--workers", min=0, max=16, help="Parallel sampling workers.")] = 0,
    subtitles: Annotated[
        Path | None, typer.Option("--subtitles", exists=True, dir_okay=False, help="Existing .srt or .vtt file.")
    ] = None,
    ocr: Annotated[bool, typer.Option("--ocr", help="Extract on-screen text via RapidOCR.")] = False,
    ocr_enhance: Annotated[
        bool | None, typer.Option("--ocr-enhance/--no-ocr-enhance", help="Grayscale contrast sharpening.")
    ] = None,
    no_audio: Annotated[bool, typer.Option("--no-audio", help="Skip audio transcription.")] = False,
    proxy: Annotated[
        str | None, typer.Option("--proxy", help="HTTP/SOCKS proxy URL for remote downloads.")
    ] = None,
    no_cache: Annotated[bool, typer.Option("--no-cache", help="Bypass local compression cache.")] = False,
) -> None:
    """Ask a question about a long video or URL (compresses once, reuses local cache)."""
    remote = is_url(source)
    if not remote and not Path(source).is_file():
        console.print(f"[red]Error:[/red] Video file not found: {source}")
        raise typer.Exit(code=2)

    try:
        parsed_start = parse_timestamp(start) if start is not None else None
        parsed_end = parse_timestamp(end) if end is not None else None
        parsed_budget = parse_token_budget(token_budget) if token_budget is not None else None
        target_map = {
            AskProvider.CLAUDE: TargetModel.CLAUDE,
            AskProvider.OPENAI: TargetModel.OPENAI,
        }
        cfg = CompressionConfig.from_preset(
            preset=preset,
            mode=OutputMode.BUNDLE,
            token_budget=parsed_budget,
            target_model=target_map.get(provider, TargetModel.GEMINI),
            start_sec=parsed_start,
            end_sec=parsed_end,
            workers=workers,
            subtitles_path=subtitles,
            extract_ocr=ocr,
            ocr_enhance=ocr_enhance,
            proxy=proxy,
            transcribe=not no_audio,
        )
    except Exception as exc:
        console.print(f"[red]Configuration error:[/red] {exc}")
        raise typer.Exit(code=2) from exc

    with Progress(
        SpinnerColumn(spinner_name="line"),
        TextColumn("[bold cyan]{task.description}"),
        BarColumn(bar_width=24),
        TextColumn("{task.percentage:>3.0f}%"),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        task_id = progress.add_task("Preparing...", total=100)
        weights = {
            "download": (0, 20),
            "probe": (20, 25),
            "transcribe": (25, 45),
            "sample": (45, 70),
            "ocr": (70, 80),
            "compose": (80, 90),
            "ask": (90, 100),
        }

        def _cb(stage: str, frac: float, msg: str) -> None:
            s0, s1 = weights.get(stage, (0, 100))
            progress.update(task_id, completed=s0 + (s1 - s0) * max(0.0, min(1.0, frac)), description=msg)

        try:
            resp = ask_video(
                source=source if remote else Path(source),
                question=question,
                provider=provider,
                model=model,
                config=cfg,
                use_cache=not no_cache,
                progress_cb=_cb,
            )
        except Exception as exc:
            console.print(f"\n[red]Ask failed:[/red] {exc}")
            raise typer.Exit(code=1) from exc

    cache_label = "HIT" if resp.cache_hit else "MISS"
    tok_info = ""
    if resp.prompt_tokens is not None:
        tok_info = f" | Prompt: {resp.prompt_tokens:,} tok"
        if resp.output_tokens is not None:
            tok_info += f", Output: {resp.output_tokens:,} tok"
    subtitle = f"Cache: {cache_label} | Provider: {resp.provider} ({resp.model}){tok_info}"
    console.print()
    console.print(Panel(resp.answer or "[Empty response]", title="TokenCut Answer", subtitle=subtitle, border_style="green"))


@app.command()
def ui(
    host: Annotated[str, typer.Option("--host", help="Bind host address.")] = "127.0.0.1",
    port: Annotated[int, typer.Option("--port", min=1, max=65535, help="Port to listen on.")] = 8765,
    no_browser: Annotated[bool, typer.Option("--no-browser", help="Do not automatically open browser.")] = False,
) -> None:
    """Launch the local TokenCut Studio Web UI in your browser."""
    from tokencut.web import run_web_ui

    console.print(f"[cyan]Starting TokenCut Studio at[/cyan] http://{host}:{port}")
    run_web_ui(host=host, port=port, open_browser=not no_browser)


@cache_app.command("list")
def cache_list() -> None:
    """List cached compressed video bundles."""
    entries = list_cache_entries()
    if not entries:
        console.print("[yellow]Cache is empty.[/yellow]")
        return

    table = Table(title="TokenCut Local Cache", header_style="bold cyan")
    table.add_column("Key", style="bold green", no_wrap=True)
    table.add_column("Video")
    table.add_column("Duration", justify="right", no_wrap=True)
    table.add_column("Frames/Grids", justify="right", no_wrap=True)
    table.add_column("Size", justify="right", no_wrap=True)

    for e in entries:
        table.add_row(
            e["key"],
            e["video_name"],
            format_timestamp(e["duration_sec"]),
            f"{e['keyframes_count']} / {e['grids_count']}",
            f"{e['size_mb']:.2f} MB",
        )
    console.print(table)


@cache_app.command("clear")
def cache_clear() -> None:
    """Delete all entries from the local TokenCut cache."""
    count = clear_cache()
    console.print(f"[green]Cleared {count} cached bundle(s).[/green]")


@app.command()
def mcp() -> None:
    """Run the TokenCut MCP server over stdio."""
    from tokencut.mcp_server import run_mcp_server

    run_mcp_server()
