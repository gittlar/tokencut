# TokenCut

**Compress long videos for multimodal LLMs by 10–30× in token usage without losing comprehension.**

Multimodal models (Gemini 3/4, GPT-4o, Claude) charge video tokens by **duration**—up to ~305 tokens/sec at High resolution (1 FPS image + audio), turning a 3.6-hour lecture into **4M+ tokens** and a 12-hour stream into **~13M tokens** even when the screen barely changes.

**TokenCut** (`tokencut`) turns raw video or YouTube URLs into an AI-optimized payload:
- **Bypass web-chat upload limits (`--mode pdf`)**: combines contact sheets + aligned speech transcripts into **one PDF file**—avoiding Claude.ai's 20-image cap & lack of native video, Gemini app's 5–60 min upload limit, and ChatGPT's 512 MB limit.
- **Human-unfriendly, AI-native compression**: strips redundant static frames, suppresses persistent corner webcam motion, aligns tile sizes to native vision patches (28px Claude / 32px OpenAI), and transcribes speech locally with `faster-whisper` (or reuses YouTube subtitles automatically).
- **Sharp text & local OCR (`--preset ocr` / `--ocr`)**: applies grayscale CLAHE contrast + sharpening (~50% smaller files, crisp code/slides) and optionally extracts on-screen text with local `RapidOCR` (no GPU required).
- **Two-stage AI agent zoom (CLI & MCP)**: start cheap with contact-sheet grids, then call `tokencut frame` / `tokencut zoom` (or MCP `extract_hq_frame` / `zoom_video_interval` with ROI `crop`) whenever tiny text needs full resolution.
- **Built-in 1-FPS AI MP4 (`--mode mp4`)**: packs contact-sheet grids into a 1-FPS `.mp4` so Gemini reads every grid once with zero wasted frames.

![TokenCut Example Contact Sheet](assets/example_grid.jpg)

---

## How It Works

```text
  input.mp4 or https://youtu.be/...
       │
       ├──► [1] Audio / Subtitles ──► yt-dlp subs / faster-whisper / .srt/.vtt ──► transcript.txt
       │                                                                                │
       │                        (visual cues + YouTube/MP4 chapters) ───────────────────┼──┐
       │                                                                                ▼  ▼
       └──► [2] Video Stream ─► Parallel Chunks ─► 4x4 Patch + Webcam EMA + dHash Deduplication
                                 │
                                 ▼
                         Selected Keyframes (#N HH:MM:SS badges, optional --ocr / --ocr-enhance)
                                 │
              ┌──────────────────┼──────────────────┐
              ▼                  ▼                  ▼
      grids/grid_XXXX.jpg  *_tokencut.pdf    *_tokencut.mp4 (1 FPS)
      + prompt.md          (1 grid + aligned (video-native LLMs)
                            transcript/page)
```

---

## Projected Token Savings (2026 Provider Rates)

| Scenario | Original (Gemini High 1 FPS + Audio) | TokenCut Compressed | Compression |
| --- | --- | --- | --- |
| **12h Livestream / Course** (3×3 grids + transcript) | ~13,176,000 tokens | ~140,000–260,000 tokens | **~50–94×** (98% saved) |
| **3.6h Lecture** (`lecture` preset, 4M baseline) | ~4,000,000 tokens | ~110,000–220,000 tokens | **~18–36×** (95% saved) |
| **2h Coding Tutorial** (`coding`/`ocr` preset) | ~2,196,000 tokens | ~75,000–130,000 tokens | **~17–29×** (94% saved) |

*(Rates modeled on Gemini 3/4 `280/70` + `25` audio tok/s, Claude `28x28` patches capped at `1568`, and GPT-4o `512x512` tiles; run `tokencut estimate <video_or_url>` before compressing.)*

---

## Installation

Requires Python 3.10+. `ffmpeg` is bundled automatically via `imageio-ffmpeg` (system `ffmpeg` is used if available on `PATH`).

```bash
# Core CLI (contact-sheet grids, single-file AI PDF, 1-FPS MP4, zoom/crop, subtitle loading)
pip install -e .

# With local Whisper + YouTube URLs + RapidOCR + MCP server
pip install -e ".[all]"

# With dev/test/lint dependencies
pip install -e ".[all,dev]"
```

---

## Quickstart

### 1. Estimate token savings (local file or YouTube URL, zero video download)
```bash
tokencut estimate lecture.mp4 --preset lecture
tokencut estimate "https://youtu.be/dQw4w9WgXcQ" --preset lecture
```

### 2. Export a single-file AI PDF (best for ChatGPT / Claude / Gemini web UI)
```bash
tokencut compress lecture.mp4 --preset lecture --mode pdf
```

### 3. Compress a YouTube lecture directly (auto-fetches YouTube subtitles & chapters)
```bash
tokencut compress "https://youtu.be/VIDEO_ID" --preset lecture --mode pdf
```

### 4. Sharp code/slides mode with local OCR extraction
```bash
tokencut compress screencast.mp4 --preset ocr --ocr --mode all
```

### 5. Enforce a strict token budget & target model (auto-aligns to native patches)
```bash
tokencut compress course_12h.mp4 --token-budget 150k --target claude --mode pdf
tokencut compress course_12h.mp4 --token-budget 80k --target gemini
```

### 6. Slice a specific time range & accelerate with parallel workers
```bash
tokencut compress livestream_12h.mp4 --start 01:15:00 --end 02:40:00 --workers 4
```

### 7. Stage-2 Close-Up: inspect a specific frame or interval with optional ROI crop
```bash
tokencut frame screencast.mp4 00:42:15 --crop 0.5,0.5,0.5,0.5 --ocr-enhance
tokencut zoom screencast.mp4 00:42:10 00:42:30 --max-frames 8 --grid 2x2
```

### 8. Ask questions directly from the terminal (`tokencut ask` + local cache)
Compresses once, caches locally, and answers follow-up questions across Gemini, Claude, or OpenAI:
```bash
export GEMINI_API_KEY="your-key"
tokencut ask "https://youtu.be/VIDEO_ID" "Summarize the main architecture decisions with timestamps"
tokencut cache list
tokencut cache clear
```

### 9. Launch the local Browser Web UI (`tokencut ui`)
```bash
tokencut ui
```
*(Opens **TokenCut Studio** at `http://127.0.0.1:8765` with drag-and-drop upload, YouTube URL estimation, live progress, grid lightbox, and 1-click PDF/MP4/ZIP downloads.)*

### 10. Suppress corner webcam motion, use `.srt`/`.vtt`, or skip audio
```bash
tokencut compress stream.mp4 --ignore-webcam
tokencut compress talk.mp4 --subtitles talk.srt --max-frames 36
tokencut compress demo.mp4 --no-audio --preset dynamic
```

---

## Built-in Presets

View the full table anytime with `tokencut presets`:

| Preset | Sample FPS | Threshold | Min/Max Gap | Grid & Tile | Webcam Filter | Best For |
| --- | --- | --- | --- | --- | --- | --- |
| `balanced` | `1.0` | `0.12` | `2s / 60s` | `3x3 @ 480px` | On | General-purpose videos |
| `lecture` | `0.5` | `0.08` | `3s / 90s` | `2x2 @ 640px` | On | Slides, presentations, whiteboards |
| `coding` | `1.0` | `0.06` | `2s / 60s` | `2x2 @ 768px` | On | Small IDE text & localized terminal edits |
| `podcast` | `0.25` | `0.22` | `10s / 180s` | `3x3 @ 384px` | On | Talking heads & audio-heavy discussions |
| `dynamic` | `2.0` | `0.14` | `1s / 20s` | `3x3 @ 480px` | Off | Fast-paced demos & visual tutorials |
| `ocr` | `0.5` | `0.06` | `2s / 60s` | `2x2 @ 784px` | On | Grayscale high-contrast screen text & code |

---

## Benchmarking Against Gemini API

Compare real API `usage_metadata.prompt_token_count`, latency, and comprehension answers between an original video and its TokenCut-compressed PDF/bundle:

```bash
pip install google-genai
export GEMINI_API_KEY="your-key"
python scripts/benchmark_gemini.py lecture.mp4 --questions questions.json --preset lecture --mode pdf
```

---

## Python API

```python
from pathlib import Path
from tokencut import CompressionConfig, OutputMode, PresetName, compress_video

cfg = CompressionConfig.from_preset(
    PresetName.OCR,
    mode=OutputMode.ALL,
    extract_ocr=True,
    max_frames=72,
)
result = compress_video(Path("tutorial.mp4"), output_dir=Path("out_bundle"), config=cfg)

print(f"Keyframes: {result.keyframes_count} -> {result.grids_count} grids")
print(f"Compression: {result.token_stats.compression_ratio_standard}x")
print(f"PDF file: {result.pdf_path}")
```

---

## MCP Server Setup (Two-Stage Agent Access)

TokenCut ships with an `mcp` stdio server (`tokencut mcp`) exposing five tools:
1. `compress_video_for_llm` (local paths & remote URLs; supports `mode="pdf"` / `"bundle"` / `"all"`, `token_budget`, `extract_ocr`)
2. `estimate_video_tokens`
3. `extract_hq_frame` (full-resolution JPEG at any timestamp with optional ROI `crop` and `ocr_enhance`)
4. `zoom_video_interval` (dense high-res contact sheets over a short `[start, end]` interval with optional `crop`)
5. `list_presets`

Example MCP client configuration:

```json
{
  "mcpServers": {
    "tokencut": {
      "command": "tokencut",
      "args": ["mcp"]
    }
  }
}
```

---

## Architecture

- `src/tokencut/config.py` — Pydantic configuration models, grid parser, native patch alignment, output modes, and 6 built-in presets.
- `src/tokencut/media.py` — Video probing, timestamp parsing, chapter extraction, and sliced audio extraction via OpenCV + `ffmpeg`.
- `src/tokencut/remote.py` — Remote URL metadata probing, chapters, and downloading (`yt-dlp`) with automatic subtitle reuse.
- `src/tokencut/transcriber.py` — `faster-whisper` transcription, `.srt`/`.vtt` parser, time-range slicing, and EN/RU visual cue detector.
- `src/tokencut/ocr.py` — Grayscale CLAHE contrast + unsharp enhancement and local `RapidOCR` text extraction.
- `src/tokencut/zoom.py` — Stage-2 `extract_hq_frame` and `zoom_video_interval` with normalized ROI `CropBox`.
- `src/tokencut/sampler.py` — Parallel chunked streaming sampler with global MAD, 4×4 max-patch change, corner webcam EMA suppression, and 64-bit dHash deduplication.
- `src/tokencut/composer.py` — Timestamped contact-sheet rendering, single-file Unicode AI PDF generation (`fpdf2`), 1-FPS H.264 MP4 muxing, `prompt.md`, and `manifest.json`.
- `src/tokencut/tokens.py` — 2026 token and cost estimators + strict `--token-budget` solver for Gemini, Claude, and OpenAI.
- `src/tokencut/cache.py` — Deterministic SHA-256 local compression cache.
- `src/tokencut/ask.py` — Zero-SDK multimodal Q&A client (`tokencut ask`) for Gemini, Claude, and OpenAI.
- `src/tokencut/web.py` — Local Starlette + Uvicorn browser Web UI (`tokencut ui`).
- `src/tokencut/pipeline.py` — End-to-end orchestration.
- `src/tokencut/cli.py` — Typer + Rich CLI.
- `src/tokencut/mcp_server.py` — Model Context Protocol (MCP) server.
- `scripts/benchmark_gemini.py` — End-to-end Gemini API token & comprehension benchmark runner.

## License

MIT — see [LICENSE](LICENSE).
