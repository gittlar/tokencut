# TokenCut

**Compress long videos for multimodal LLMs by 10–30× in token usage without losing comprehension.**

Multimodal models (Gemini, GPT-4o, Claude) charge video tokens by **duration**—typically ~290 tokens/sec (1 FPS image + audio), turning a 12-hour lecture or livestream into **~12.5 million tokens** even when the screen barely changes.

**TokenCut** (`tokencut`) turns raw video or YouTube URLs into an AI-optimized payload:
- **Human-unfriendly, AI-native compression**: strips redundant static frames, suppresses persistent corner webcam motion, packs unique keyframes into timestamped contact-sheet grids (`2x2`, `3x3`), and transcribes speech locally with `faster-whisper` (or reuses YouTube subtitles automatically).
- **Single-file AI PDF (`--mode pdf`)**: combines contact-sheet grids with their exact time-aligned speech transcript on each page—ready for one-drag upload into ChatGPT, Claude, or Gemini web chats without hitting multi-file upload limits.
- **Works with models that have NO native video input**: unlocks multi-hour video understanding for **Claude** and **GPT-4o** via compact contact sheets + time-anchored transcripts.
- **Built-in 1-FPS AI MP4 (`--mode mp4`)**: packs contact-sheet grids into a 1-FPS `.mp4` so Gemini reads every grid once with zero wasted frames.
- **MCP Server included**: let Claude Code, Cursor, or Antigravity compress local videos and URLs automatically.

![TokenCut Example Contact Sheet](assets/example_grid.jpg)

---

## How It Works

```text
  input.mp4 or https://youtu.be/...
       │
       ├──► [1] Audio / Subtitles ──► yt-dlp subs / faster-whisper / .srt/.vtt ──► transcript.txt
       │                                                                                │
       │                        (detects visual cues: "look at this chart", etc.) ──────┼──┐
       │                                                                                ▼  ▼
       └──► [2] Video Stream ─► Global + 4x4 Patch Change + Corner Webcam EMA + dHash Deduplication
                                 │
                                 ▼
                         Selected Keyframes (with #N HH:MM:SS badges)
                                 │
              ┌──────────────────┼──────────────────┐
              ▼                  ▼                  ▼
      grids/grid_XXXX.jpg  *_tokencut.pdf    *_tokencut.mp4 (1 FPS)
      + prompt.md          (1 grid + aligned (video-native LLMs)
                            transcript/page)
```

---

## Projected Token Savings

| Scenario | Original (Gemini 1 FPS + Audio) | TokenCut Compressed | Compression |
| --- | --- | --- | --- |
| **12h Livestream / Course** (3×3 grids + transcript) | ~12,528,000 tokens | ~130,000–250,000 tokens | **~50–95×** (98% saved) |
| **2h Coding Tutorial** (`coding` preset, 2×2 grids) | ~2,088,000 tokens | ~75,000–120,000 tokens | **~17–28×** (94% saved) |
| **1h Podcast / Talk** (`podcast` preset, 3×3 grids) | ~1,044,000 tokens | ~25,000–40,000 tokens | **~26–40×** (96% saved) |

*(Exact savings depend on scene dynamics and spoken density; run `tokencut estimate <video_or_url>` before compressing.)*

---

## Installation

Requires Python 3.10+. `ffmpeg` is bundled automatically via `imageio-ffmpeg` (system `ffmpeg` is used if available on `PATH`).

```bash
# Core CLI (contact-sheet grids, single-file AI PDF, 1-FPS MP4, subtitle loading)
pip install -e .

# With local Whisper transcription + YouTube URLs + MCP server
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

### 3. Compress a YouTube lecture directly (auto-fetches YouTube subtitles)
```bash
tokencut compress "https://youtu.be/VIDEO_ID" --preset lecture --mode pdf
```

### 4. Output everything: contact-sheet bundle, PDF, and 1-FPS MP4
```bash
tokencut compress screencast.mp4 --preset coding --mode all
```

### 5. Enforce a strict token budget & target model
Let TokenCut calculate the exact frame cap and tile resolution to fit inside your model's context budget:
```bash
tokencut compress course_12h.mp4 --token-budget 150k --target claude --mode pdf
tokencut compress course_12h.mp4 --token-budget 80k --target gemini
```

### 6. Slice a specific time range & accelerate with parallel workers
```bash
tokencut compress livestream_12h.mp4 --start 01:15:00 --end 02:40:00 --workers 4
```
*(YouTube and embedded MP4 chapters are also detected automatically, anchored as keyframes, and included in `prompt.md` and the AI PDF.)*

### 7. Suppress or keep corner webcam motion
Corner webcam motion is suppressed automatically on `balanced`, `lecture`, `coding`, and `podcast` presets. Override anytime:
```bash
tokencut compress stream.mp4 --ignore-webcam
tokencut compress demo.mp4 --no-ignore-webcam
```

### 8. Use existing `.srt` / `.vtt` subtitles or skip audio
```bash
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
    PresetName.CODING,
    mode=OutputMode.ALL,
    max_frames=72,
)
result = compress_video(Path("tutorial.mp4"), output_dir=Path("out_bundle"), config=cfg)

print(f"Keyframes: {result.keyframes_count} -> {result.grids_count} grids")
print(f"Compression: {result.token_stats.compression_ratio_standard}x")
print(f"PDF file: {result.pdf_path}")
```

---

## MCP Server Setup

TokenCut ships with an `mcp` stdio server (`tokencut mcp`) exposing three tools:
- `compress_video_for_llm` (supports local paths and remote URLs, plus `mode="pdf"` / `"bundle"` / `"all"`)
- `estimate_video_tokens`
- `list_presets`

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

- `src/tokencut/config.py` — Pydantic configuration models, grid parser, output modes, and built-in presets.
- `src/tokencut/media.py` — Video probing and audio extraction via OpenCV + `ffmpeg` (`imageio-ffmpeg` fallback).
- `src/tokencut/remote.py` — Remote URL metadata probing and downloading (`yt-dlp`) with automatic subtitle reuse.
- `src/tokencut/transcriber.py` — `faster-whisper` transcription, `.srt`/`.vtt` parser, and EN/RU visual cue detector.
- `src/tokencut/sampler.py` — Constant-RAM streaming sampler with global MAD, 4×4 max-patch change, corner webcam EMA suppression, and 64-bit dHash deduplication.
- `src/tokencut/composer.py` — Timestamped contact-sheet rendering, single-file Unicode AI PDF generation (`fpdf2`), 1-FPS H.264 MP4 muxing, `prompt.md`, and `manifest.json`.
- `src/tokencut/tokens.py` — Token and cost estimators for Gemini, Claude, and GPT-4o.
- `src/tokencut/pipeline.py` — End-to-end orchestration.
- `src/tokencut/cli.py` — Typer + Rich CLI.
- `src/tokencut/mcp_server.py` — Model Context Protocol (MCP) server.
- `scripts/benchmark_gemini.py` — End-to-end Gemini API token & comprehension benchmark runner.

## License

MIT — see [LICENSE](LICENSE).
