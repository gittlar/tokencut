"""Benchmark original vs TokenCut-compressed video accuracy and real tokens via Gemini API."""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.table import Table

from tokencut.config import CompressionConfig, OutputMode, PresetName
from tokencut.pipeline import compress_video

console = Console()


def _load_questions(questions_path: Path) -> list[dict[str, str]]:
    raw = json.loads(questions_path.read_text(encoding="utf-8"))
    if not isinstance(raw, list) or not raw:
        raise ValueError("Questions JSON must be a non-empty list.")
    normalized: list[dict[str, str]] = []
    for item in raw:
        if isinstance(item, str):
            normalized.append({"question": item, "expected": ""})
        elif isinstance(item, dict) and "question" in item:
            normalized.append(
                {
                    "question": str(item["question"]),
                    "expected": str(item.get("expected", "")),
                }
            )
        else:
            raise ValueError(f"Unsupported question entry: {item!r}")
    return normalized


def _build_question_prompt(questions: list[dict[str, str]], extra_context: str = "") -> str:
    numbered = "\n".join(f"{i + 1}. {q['question']}" for i, q in enumerate(questions))
    parts = [
        "Answer each numbered question concisely and accurately based strictly on the provided video content.",
        "Cite approximate timestamps (HH:MM:SS) where relevant.",
    ]
    if extra_context:
        parts.append(extra_context)
    parts.append(f"Questions:\n{numbered}")
    return "\n\n".join(parts)


def _upload_and_wait(client: Any, file_path: Path) -> Any:
    uploaded = client.files.upload(file=str(file_path))
    while getattr(uploaded, "state", None) and str(uploaded.state.name) == "PROCESSING":
        time.sleep(2.0)
        uploaded = client.files.get(name=uploaded.name)
    if getattr(uploaded, "state", None) and str(uploaded.state.name) == "FAILED":
        raise RuntimeError(f"Gemini file processing failed for {file_path.name}")
    return uploaded


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Benchmark original video vs TokenCut-compressed output using the Gemini API."
    )
    parser.add_argument("video", help="Local video path or remote URL.")
    parser.add_argument(
        "--questions",
        required=True,
        type=Path,
        help="Path to JSON file containing a list of questions (strings or {question, expected}).",
    )
    parser.add_argument(
        "--preset",
        default="lecture",
        choices=[p.value for p in PresetName],
        help="TokenCut preset to benchmark (default: lecture).",
    )
    parser.add_argument(
        "--mode",
        default="pdf",
        choices=["pdf", "bundle"],
        help="Compressed format to send to Gemini (default: pdf).",
    )
    parser.add_argument(
        "--model",
        default="gemini-2.5-pro",
        help="Gemini model name (default: gemini-2.5-pro).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("benchmark_report.md"),
        help="Output Markdown report path (default: benchmark_report.md).",
    )
    args = parser.parse_args()

    try:
        from google import genai
    except ImportError:
        console.print(
            "[red]Missing dependency:[/red] `google-genai` is required for Gemini API benchmarks.\n"
            "Install it with: [cyan]pip install google-genai[/cyan]"
        )
        return 2

    if not os.environ.get("GEMINI_API_KEY"):
        console.print("[red]Missing API key:[/red] Set the `GEMINI_API_KEY` environment variable first.")
        return 2

    questions = _load_questions(args.questions)
    client = genai.Client()

    with tempfile.TemporaryDirectory(prefix="tokencut_bench_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        cfg = CompressionConfig.from_preset(
            preset=PresetName(args.preset),
            mode=OutputMode.PDF if args.mode == "pdf" else OutputMode.BUNDLE,
            keep_download=True,
        )
        console.print(f"[cyan]Running TokenCut ({args.preset}, mode={args.mode})...[/cyan]")
        result = compress_video(args.video, output_dir=tmp_path / "compressed", config=cfg)

        # Locate local source video for baseline upload
        source_video = Path(args.video)
        if not source_video.is_file():
            kept = list((tmp_path / "compressed" / "_source").glob("*.mp4"))
            if not kept:
                console.print("[red]Could not locate local source video for original baseline.[/red]")
                return 1
            source_video = kept[0]

        console.print(f"[cyan]Uploading original video ({source_video.name}) to Gemini Files API...[/cyan]")
        t_orig0 = time.perf_counter()
        orig_file = _upload_and_wait(client, source_video)
        orig_resp = client.models.generate_content(
            model=args.model,
            contents=[orig_file, _build_question_prompt(questions)],
        )
        orig_latency = round(time.perf_counter() - t_orig0, 2)
        orig_tokens = int(getattr(orig_resp.usage_metadata, "prompt_token_count", 0) or 0)

        console.print("[cyan]Sending TokenCut-compressed payload to Gemini...[/cyan]")
        t_comp0 = time.perf_counter()
        if args.mode == "pdf" and result.pdf_path:
            comp_file = _upload_and_wait(client, result.pdf_path)
            comp_contents: list[Any] = [comp_file, _build_question_prompt(questions)]
        else:
            prompt_md = result.prompt_path.read_text(encoding="utf-8") if result.prompt_path else ""
            uploaded_grids = [_upload_and_wait(client, gp) for gp in result.grid_paths]
            comp_contents = [*uploaded_grids, _build_question_prompt(questions, extra_context=prompt_md)]

        comp_resp = client.models.generate_content(model=args.model, contents=comp_contents)
        comp_latency = round(time.perf_counter() - t_comp0, 2)
        comp_tokens = int(getattr(comp_resp.usage_metadata, "prompt_token_count", 0) or 0)

    ratio = round(orig_tokens / max(1, comp_tokens), 2)
    saved_pct = round((1.0 - (comp_tokens / max(1, orig_tokens))) * 100.0, 2)

    table = Table(title=f"Gemini Benchmark ({args.model})", header_style="bold cyan")
    table.add_column("Run")
    table.add_column("Prompt Tokens (Actual)", justify="right")
    table.add_column("Latency", justify="right")
    table.add_row("Original Video", f"{orig_tokens:,}", f"{orig_latency}s")
    table.add_row(f"TokenCut ({args.preset}/{args.mode})", f"{comp_tokens:,}", f"{comp_latency}s")
    table.add_row("Reduction", f"{ratio}x ({saved_pct}% saved)", "-")
    console.print(table)

    report = "\n".join(
        [
            f"# TokenCut Benchmark Report ({args.model})",
            "",
            f"- **Source**: `{result.video_name}` ({result.duration_sec:.1f}s)",
            f"- **Preset / Mode**: `{args.preset}` / `{args.mode}`",
            f"- **Original Prompt Tokens (API usage_metadata)**: `{orig_tokens:,}` ({orig_latency}s)",
            f"- **TokenCut Prompt Tokens (API usage_metadata)**: `{comp_tokens:,}` ({comp_latency}s)",
            f"- **Measured Compression**: **{ratio}x** (**{saved_pct}%** saved)",
            "",
            "## Original Video Answers",
            orig_resp.text or "",
            "",
            "## TokenCut Compressed Answers",
            comp_resp.text or "",
            "",
        ]
    )
    args.out.write_text(report, encoding="utf-8")
    console.print(f"[green]Saved benchmark report to[/green] {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
