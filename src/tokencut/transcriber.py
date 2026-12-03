"""Audio transcription via faster-whisper and SRT/VTT subtitle loading."""

from __future__ import annotations

import ctypes
import os
import re
import site
import sys
import tempfile
import wave
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from tokencut.config import CompressionConfig, JobCancelledError
from tokencut.media import extract_audio_wav, format_timestamp

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

_CUDA_DISABLED_IN_PROCESS: bool = False
_REGISTERED_DLL_DIRS: set[str] = set()
_DLL_DIR_HANDLES: list[object] = []
_WHISPER_CHUNK_SEC = 300.0
_WHISPER_SAMPLE_RATE = 16000

_SRT_VTT_TS_RE = re.compile(
    r"(?:(\d+):)?(\d{1,2}):(\d{2})[.,](\d{3})\s*-->\s*(?:(\d+):)?(\d{1,2}):(\d{2})[.,](\d{3})"
)
_HTML_TAG_RE = re.compile(r"<[^>]+>")

VISUAL_CUE_PATTERNS: tuple[re.Pattern[str], ...] = (
    # English deictic visual phrases
    re.compile(r"\blook at\b", re.IGNORECASE),
    re.compile(r"\bas you can see\b", re.IGNORECASE),
    re.compile(r"\bon (?:the |my )?screen\b", re.IGNORECASE),
    re.compile(r"\bthis (?:slide|chart|graph|diagram|code|table|screen)\b", re.IGNORECASE),
    re.compile(r"\bhere you (?:can )?see\b", re.IGNORECASE),
    re.compile(r"\bnotice (?:that|how|this)\b", re.IGNORECASE),
    # Russian deictic visual phrases
    re.compile(r"\bпосмотрите\b", re.IGNORECASE),
    re.compile(r"\bсмотрите\b", re.IGNORECASE),
    re.compile(r"\bна экране\b", re.IGNORECASE),
    re.compile(r"\bна (?:этом )?(?:слайде|графике|диаграмме|схеме|таблице)\b", re.IGNORECASE),
    re.compile(r"\bвот здесь\b", re.IGNORECASE),
    re.compile(r"\bкак (?:вы )?видите\b", re.IGNORECASE),
    re.compile(r"\bобратите внимание\b", re.IGNORECASE),
)


@dataclass(frozen=True)
class TranscriptSegment:
    """Single timestamped speech segment."""

    start: float
    end: float
    text: str


@dataclass
class Transcript:
    """Complete transcript with helpers for compact LLM formatting and visual cue detection."""

    segments: list[TranscriptSegment]
    language: str | None = None
    source: str = "none"

    def to_compact_text(self, merge_window_sec: float = 15.0) -> str:
        """Merge adjacent utterances into compact `[HH:MM:SS] ...` paragraphs."""
        if not self.segments:
            return ""

        lines: list[str] = []
        block_start = self.segments[0].start
        block_texts: list[str] = []

        for seg in self.segments:
            cleaned = " ".join(seg.text.split())
            if not cleaned:
                continue
            if block_texts and (seg.start - block_start) >= merge_window_sec:
                lines.append(f"[{format_timestamp(block_start)}] {' '.join(block_texts)}")
                block_start = seg.start
                block_texts = [cleaned]
            else:
                if not block_texts:
                    block_start = seg.start
                block_texts.append(cleaned)

        if block_texts:
            lines.append(f"[{format_timestamp(block_start)}] {' '.join(block_texts)}")

        return "\n".join(lines)

    def extract_visual_cue_timestamps(self) -> list[float]:
        """Return timestamps where the speaker refers to visual content on screen."""
        cues: list[float] = []
        for seg in self.segments:
            if any(pat.search(seg.text) for pat in VISUAL_CUE_PATTERNS):
                cues.append(seg.start)
        return cues

    def slice(self, start_sec: float | None, end_sec: float | None) -> Transcript:
        """Return a new Transcript keeping segments overlapping `[start_sec, end_sec]`."""
        if start_sec is None and end_sec is None:
            return self
        filtered = [
            seg
            for seg in self.segments
            if (start_sec is None or seg.end >= start_sec)
            and (end_sec is None or seg.start <= end_sec)
        ]
        return Transcript(segments=filtered, language=self.language, source=self.source)


def _parse_timestamp_parts(hours: str | None, minutes: str, seconds: str, millis: str) -> float:
    h = int(hours) if hours is not None else 0
    m = int(minutes)
    s = int(seconds)
    ms = int(millis)
    return h * 3600.0 + m * 60.0 + s + ms / 1000.0


def load_subtitles(path: Path) -> Transcript:
    """Parse an `.srt` or `.vtt` subtitle file into a Transcript."""
    sub_path = Path(path)
    if not sub_path.is_file():
        raise FileNotFoundError(f"Subtitle file not found: {sub_path}")

    raw = sub_path.read_text(encoding="utf-8-sig", errors="replace")
    # Split on blank lines into cue blocks
    blocks = re.split(r"\r?\n\s*\r?\n", raw.strip())
    segments: list[TranscriptSegment] = []

    for block in blocks:
        lines = [line.strip() for line in block.splitlines() if line.strip()]
        if not lines:
            continue
        if lines[0].upper().startswith(("WEBVTT", "NOTE", "STYLE", "REGION")):
            continue

        ts_idx = -1
        ts_match: re.Match[str] | None = None
        for idx, line in enumerate(lines[:3]):
            m = _SRT_VTT_TS_RE.search(line)
            if m:
                ts_idx = idx
                ts_match = m
                break

        if ts_match is None:
            continue

        start = _parse_timestamp_parts(
            ts_match.group(1), ts_match.group(2), ts_match.group(3), ts_match.group(4)
        )
        end = _parse_timestamp_parts(
            ts_match.group(5), ts_match.group(6), ts_match.group(7), ts_match.group(8)
        )
        text_lines = lines[ts_idx + 1 :]
        text = _HTML_TAG_RE.sub("", " ".join(text_lines))
        text = " ".join(text.split())
        if text:
            segments.append(TranscriptSegment(start=start, end=end, text=text))

    return Transcript(segments=segments, language=None, source="subtitles")


def _pcm16_to_float32(raw: bytes, n_channels: int) -> np.ndarray:
    """Convert raw signed 16-bit PCM bytes into a mono 1D float32 numpy array."""
    pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if n_channels > 1 and pcm.size > 0:
        pcm = pcm.reshape(-1, n_channels).mean(axis=1)
    return pcm


def _load_wav_float32(wav_path: Path) -> np.ndarray:
    """Read a PCM16 WAV file into a normalized 1D float32 numpy array (bypasses PyAV)."""
    with wave.open(str(wav_path), "rb") as wf:
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        n_frames = wf.getnframes()
        if sampwidth != 2:
            raise ValueError(f"Expected 16-bit PCM WAV, got {sampwidth * 8}-bit.")
        raw = wf.readframes(n_frames)
    return _pcm16_to_float32(raw, n_channels)


def _wav_duration_sec(wav_path: Path) -> float:
    """Return WAV duration in seconds from header metadata."""
    with wave.open(str(wav_path), "rb") as wf:
        rate = wf.getframerate()
        n_frames = wf.getnframes()
    return (float(n_frames) / float(rate)) if rate > 0 else 0.0


def _iter_wav_chunks(
    wav_path: Path,
    chunk_sec: float = _WHISPER_CHUNK_SEC,
) -> Iterator[tuple[float, np.ndarray]]:
    """Yield `(chunk_start_sec, mono_float32_array)` chunks from a PCM16 WAV file."""
    with wave.open(str(wav_path), "rb") as wf:
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        sample_rate = wf.getframerate() or _WHISPER_SAMPLE_RATE
        if sampwidth != 2:
            raise ValueError(f"Expected 16-bit PCM WAV, got {sampwidth * 8}-bit.")

        frames_per_chunk = max(1, int(round(chunk_sec * sample_rate)))
        chunk_start = 0.0
        while True:
            raw = wf.readframes(frames_per_chunk)
            if not raw:
                break
            pcm = _pcm16_to_float32(raw, n_channels)
            if pcm.size > 0:
                yield chunk_start, pcm
                chunk_start += float(pcm.size) / float(sample_rate)


def _register_nvidia_dll_dirs() -> None:
    """Add pip-installed `nvidia/*/bin` DLL directories to Windows loader search path."""
    if os.name != "nt" or not hasattr(os, "add_dll_directory"):
        return
    roots: list[Path] = []
    for sp in site.getsitepackages():
        roots.append(Path(sp))
    roots.append(Path(sys.prefix) / "Lib" / "site-packages")
    for root in roots:
        for pkg in ("cublas", "cudnn", "cuda_runtime"):
            bin_dir = root / "nvidia" / pkg / "bin"
            key = str(bin_dir).lower()
            if bin_dir.is_dir() and key not in _REGISTERED_DLL_DIRS:
                _REGISTERED_DLL_DIRS.add(key)
                _DLL_DIR_HANDLES.append(os.add_dll_directory(str(bin_dir)))


def _cuda_runtime_available() -> bool:
    """Preflight check for CUDA runtime libraries before entering CTranslate2 CUDA."""
    if _CUDA_DISABLED_IN_PROCESS:
        return False
    _register_nvidia_dll_dirs()
    if os.name == "nt":
        try:
            ctypes.WinDLL("cublas64_12.dll")
        except OSError:
            return False
    elif sys.platform.startswith("linux"):
        try:
            ctypes.CDLL("libcublas.so.12")
        except OSError:
            return False
    return True


def _candidate_whisper_configs(requested: str) -> list[tuple[str, str]]:
    """Return ordered `(device, compute_type)` fallback candidates."""
    if requested == "cpu" or _CUDA_DISABLED_IN_PROCESS:
        return [("cpu", "int8")]

    try:
        import ctranslate2

        if ctranslate2.get_cuda_device_count() > 0 and _cuda_runtime_available():
            try:
                supported = set(ctranslate2.get_supported_compute_types("cuda"))
            except Exception:
                supported = {"float16", "int8"}
            candidates: list[tuple[str, str]] = []
            if "float16" in supported:
                candidates.append(("cuda", "float16"))
            if "int8" in supported:
                candidates.append(("cuda", "int8"))
            candidates.append(("cpu", "int8"))
            return candidates
    except Exception:
        pass
    return [("cpu", "int8")]


def transcribe_audio(
    video_path: Path,
    config: CompressionConfig,
    has_audio: bool = True,
    progress_cb: Callable[[float, str], None] | None = None,
    cancel_check: Callable[[], bool] | None = None,
) -> Transcript:
    """Transcribe video speech or load external subtitles according to config."""
    global _CUDA_DISABLED_IN_PROCESS

    if config.subtitles_path is not None:
        if progress_cb:
            progress_cb(0.5, f"Loading subtitles from {config.subtitles_path.name}")
        transcript = load_subtitles(config.subtitles_path).slice(config.start_sec, config.end_sec)
        if progress_cb:
            progress_cb(1.0, f"Loaded {len(transcript.segments)} subtitle segments")
        return transcript

    if not config.transcribe or not has_audio:
        return Transcript(segments=[], language=None, source="none")

    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise ImportError(
            "faster-whisper is not installed. Install it with `pip install tokencut[whisper]`, "
            "or pass `--subtitles FILE` / `--no-audio`."
        ) from exc

    if cancel_check and cancel_check():
        raise JobCancelledError("Cancelled by user.")

    with tempfile.TemporaryDirectory(prefix="tokencut_audio_") as tmp_dir:
        wav_path = Path(tmp_dir) / "audio.wav"
        if progress_cb:
            progress_cb(0.05, "Extracting 16kHz audio track")
        extract_audio_wav(video_path, wav_path, start_sec=config.start_sec, end_sec=config.end_sec)
        total_dur = max(_wav_duration_sec(wav_path), 1.0)

        candidates = _candidate_whisper_configs(config.whisper_device)
        offset = float(config.start_sec or 0.0)
        total_label = format_timestamp(offset + total_dur)
        segments: list[TranscriptSegment] = []
        detected_lang = config.language
        last_exc: Exception | None = None

        for device, compute_type in candidates:
            if cancel_check and cancel_check():
                raise JobCancelledError("Cancelled by user.")
            try:
                if progress_cb:
                    progress_cb(0.15, f"Loading Whisper '{config.whisper_model}' ({device}/{compute_type})")
                model = WhisperModel(config.whisper_model, device=device, compute_type=compute_type)
                if progress_cb:
                    progress_cb(
                        0.20,
                        f"Transcribing on {device}/{compute_type} ({format_timestamp(offset)} / {total_label})",
                    )

                segments = []
                run_lang = config.language
                for chunk_start, chunk_audio in _iter_wav_chunks(wav_path, chunk_sec=_WHISPER_CHUNK_SEC):
                    if cancel_check and cancel_check():
                        raise JobCancelledError("Cancelled by user.")
                    segments_iter, info = model.transcribe(
                        chunk_audio,
                        language=run_lang,
                        vad_filter=True,
                        beam_size=1,
                    )
                    if run_lang is None:
                        chunk_lang = getattr(info, "language", None)
                        if chunk_lang:
                            run_lang = chunk_lang
                    for seg in segments_iter:
                        if cancel_check and cancel_check():
                            raise JobCancelledError("Cancelled by user.")
                        seg_start = float(seg.start) + chunk_start + offset
                        seg_end = float(seg.end) + chunk_start + offset
                        text = " ".join(seg.text.split())
                        if text:
                            segments.append(
                                TranscriptSegment(
                                    start=seg_start,
                                    end=seg_end,
                                    text=text,
                                )
                            )
                        if progress_cb:
                            pos = chunk_start + float(seg.end)
                            frac = min(0.99, 0.20 + 0.79 * (pos / total_dur))
                            progress_cb(
                                frac,
                                f"Transcribing on {device}/{compute_type} ({format_timestamp(seg_end)} / {total_label})",
                            )
                    if progress_cb:
                        chunk_pos = min(total_dur, chunk_start + float(chunk_audio.size) / float(_WHISPER_SAMPLE_RATE))
                        frac = min(0.99, 0.20 + 0.79 * (chunk_pos / total_dur))
                        progress_cb(
                            frac,
                            f"Transcribing on {device}/{compute_type} ({format_timestamp(chunk_pos + offset)} / {total_label})",
                        )

                detected_lang = run_lang
                last_exc = None
                break
            except JobCancelledError:
                raise
            except Exception as exc:
                last_exc = exc
                if device == "cuda":
                    _CUDA_DISABLED_IN_PROCESS = True
                    if progress_cb:
                        progress_cb(0.18, f"CUDA failed ({exc}); falling back to CPU...")
                continue

        if last_exc is not None:
            raise last_exc

        if progress_cb:
            progress_cb(1.0, f"Transcribed {len(segments)} segments")

        return Transcript(
            segments=segments,
            language=detected_lang,
            source="whisper",
        )
