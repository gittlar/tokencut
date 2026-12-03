"""Audio transcription via faster-whisper and SRT/VTT subtitle loading."""

from __future__ import annotations

import re
import tempfile
import wave
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from tokencut.config import CompressionConfig
from tokencut.media import extract_audio_wav, format_timestamp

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


def _load_wav_float32(wav_path: Path) -> np.ndarray:
    """Read a PCM16 WAV file into a normalized 1D float32 numpy array (bypasses PyAV)."""
    with wave.open(str(wav_path), "rb") as wf:
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        n_frames = wf.getnframes()
        if sampwidth != 2:
            raise ValueError(f"Expected 16-bit PCM WAV, got {sampwidth * 8}-bit.")
        raw = wf.readframes(n_frames)

    pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if n_channels > 1 and pcm.size > 0:
        pcm = pcm.reshape(-1, n_channels).mean(axis=1)
    return pcm


def _candidate_whisper_configs(requested: str) -> list[tuple[str, str]]:
    """Return ordered `(device, compute_type)` fallback candidates."""
    if requested == "cpu":
        return [("cpu", "int8")]
    if requested == "cuda":
        return [("cuda", "float16"), ("cuda", "int8"), ("cpu", "int8")]

    try:
        import ctranslate2

        if ctranslate2.get_cuda_device_count() > 0:
            return [("cuda", "float16"), ("cuda", "int8"), ("cpu", "int8")]
    except Exception:
        pass
    return [("cpu", "int8")]


def transcribe_audio(
    video_path: Path,
    config: CompressionConfig,
    has_audio: bool = True,
    progress_cb: Callable[[float, str], None] | None = None,
) -> Transcript:
    """Transcribe video speech or load external subtitles according to config."""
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

    with tempfile.TemporaryDirectory(prefix="tokencut_audio_") as tmp_dir:
        wav_path = Path(tmp_dir) / "audio.wav"
        if progress_cb:
            progress_cb(0.1, "Extracting 16kHz audio track")
        extract_audio_wav(video_path, wav_path, start_sec=config.start_sec, end_sec=config.end_sec)
        audio_array = _load_wav_float32(wav_path)

        candidates = _candidate_whisper_configs(config.whisper_device)
        offset = float(config.start_sec or 0.0)
        segments: list[TranscriptSegment] = []
        detected_lang = config.language
        last_exc: Exception | None = None

        for device, compute_type in candidates:
            try:
                if progress_cb:
                    progress_cb(0.25, f"Loading Whisper '{config.whisper_model}' ({device}/{compute_type})")
                model = WhisperModel(config.whisper_model, device=device, compute_type=compute_type)
                segments_iter, info = model.transcribe(
                    audio_array,
                    language=config.language,
                    vad_filter=True,
                )
                segments = []
                total_dur = max(float(getattr(info, "duration", 0.0) or 0.0), 1.0)
                for seg in segments_iter:
                    text = " ".join(seg.text.split())
                    if text:
                        segments.append(
                            TranscriptSegment(
                                start=float(seg.start) + offset,
                                end=float(seg.end) + offset,
                                text=text,
                            )
                        )
                    if progress_cb:
                        frac = min(0.99, 0.25 + 0.75 * (float(seg.end) / total_dur))
                        progress_cb(frac, f"Transcribing ({format_timestamp(float(seg.end) + offset)})")
                detected_lang = getattr(info, "language", config.language)
                last_exc = None
                break
            except Exception as exc:
                last_exc = exc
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
