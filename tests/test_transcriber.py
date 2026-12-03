"""Tests for SRT/VTT subtitle parsing, compact merging, and visual cue detection."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from tokencut import transcriber
from tokencut.config import CompressionConfig, JobCancelledError
from tokencut.transcriber import (
    Transcript,
    TranscriptSegment,
    _candidate_whisper_configs,
    _iter_wav_chunks,
    _load_wav_float32,
    load_subtitles,
    transcribe_audio,
)


def test_load_srt_and_vtt(tmp_path: Path) -> None:
    srt_file = tmp_path / "sample.srt"
    srt_file.write_text(
        "1\n00:00:01,000 --> 00:00:03,500\n<b>Hello</b> world!\n\n"
        "2\n00:00:20,000 --> 00:00:24,000\nLook at this slide right here.\n",
        encoding="utf-8",
    )
    t_srt = load_subtitles(srt_file)
    assert t_srt.source == "subtitles"
    assert len(t_srt.segments) == 2
    assert t_srt.segments[0].text == "Hello world!"
    assert t_srt.extract_visual_cue_timestamps() == [20.0]

    vtt_file = tmp_path / "sample.vtt"
    vtt_file.write_text(
        "WEBVTT\n\n"
        "00:05.000 --> 00:09.000\nПосмотрите на этот график.\n\n"
        "00:10.000 --> 00:12.000\nЗдесь виден рост.\n",
        encoding="utf-8",
    )
    t_vtt = load_subtitles(vtt_file)
    assert len(t_vtt.segments) == 2
    assert t_vtt.segments[0].start == 5.0
    assert t_vtt.extract_visual_cue_timestamps() == [5.0]


def test_compact_transcript_merging() -> None:
    t = Transcript(
        segments=[
            TranscriptSegment(0.0, 4.0, "First sentence."),
            TranscriptSegment(5.0, 9.0, "Second sentence."),
            TranscriptSegment(20.0, 24.0, "New block sentence."),
        ],
        source="whisper",
    )
    compact = t.to_compact_text(merge_window_sec=15.0)
    lines = compact.splitlines()
    assert len(lines) == 2
    assert lines[0] == "[00:00:00] First sentence. Second sentence."
    assert lines[1] == "[00:00:20] New block sentence."


def test_transcribe_passes_numpy_wav_and_cuda_fallback(
    synthetic_lecture_bundle: tuple[Path, Path],
    monkeypatch: Any,
    tmp_path: Path,
) -> None:
    import wave

    import ctranslate2
    import faster_whisper

    video_path, _ = synthetic_lecture_bundle

    # Test _load_wav_float32 and _iter_wav_chunks directly
    wav_path = tmp_path / "test.wav"
    samples = np.concatenate([np.array([0, 16384, -16384], dtype=np.int16), np.zeros(16000, dtype=np.int16)])
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(samples.tobytes())
    arr = _load_wav_float32(wav_path)
    assert arr.dtype == np.float32
    assert arr.ndim == 1
    assert np.allclose(arr[:3], [0.0, 0.5, -0.5], atol=1e-4)

    chunks = list(_iter_wav_chunks(wav_path, chunk_sec=0.5))
    assert len(chunks) >= 2
    assert chunks[0][0] == 0.0
    assert chunks[1][0] == pytest.approx(0.5, abs=1e-4)

    attempts: list[tuple[str, str]] = []
    seen_audio: list[Any] = []
    seen_beam_sizes: list[int] = []

    class FakeSeg:
        def __init__(self, start: float, end: float, text: str) -> None:
            self.start = start
            self.end = end
            self.text = text

    class FakeInfo:
        duration = 10.0
        language = "en"

    class FakeWhisperModel:
        def __init__(self, model_size: str, device: str, compute_type: str) -> None:
            attempts.append((device, compute_type))
            if (device, compute_type) == ("cuda", "int8"):
                raise RuntimeError("cublas64_12.dll missing")

        def transcribe(
            self,
            audio: Any,
            language: str | None = None,
            vad_filter: bool = False,
            beam_size: int = 5,
        ) -> tuple[list[FakeSeg], FakeInfo]:
            seen_audio.append(audio)
            seen_beam_sizes.append(beam_size)
            return [FakeSeg(1.0, 3.0, "Whisper bypassed PyAV cleanly.")], FakeInfo()

    monkeypatch.setattr(transcriber, "_CUDA_DISABLED_IN_PROCESS", False)
    monkeypatch.setattr(transcriber, "_cuda_runtime_available", lambda: True)
    monkeypatch.setattr(ctranslate2, "get_cuda_device_count", lambda: 1)
    monkeypatch.setattr(ctranslate2, "get_supported_compute_types", lambda dev: {"int8", "float32"})
    monkeypatch.setattr(faster_whisper, "WhisperModel", FakeWhisperModel)

    cfg = CompressionConfig(whisper_device="auto", start_sec=10.0, end_sec=20.0)
    transcript = transcribe_audio(video_path, cfg, has_audio=True)

    # Pascal-like supported set excludes float16, fails cuda/int8, falls back to cpu/int8
    assert attempts == [("cuda", "int8"), ("cpu", "int8")]
    assert len(seen_audio) == 1
    assert isinstance(seen_audio[0], np.ndarray)
    assert seen_audio[0].dtype == np.float32
    assert seen_beam_sizes == [1]
    assert transcript.source == "whisper"
    assert len(transcript.segments) == 1
    assert transcript.segments[0].start == 11.0  # 1.0 + 10.0 offset

    # Circuit breaker: second call must NOT touch CUDA again in the same process
    assert transcriber._CUDA_DISABLED_IN_PROCESS is True
    assert _candidate_whisper_configs("auto") == [("cpu", "int8")]
    assert _candidate_whisper_configs("cuda") == [("cpu", "int8")]


def test_candidate_whisper_configs_skips_cuda_when_runtime_missing(monkeypatch: Any) -> None:
    import ctranslate2

    monkeypatch.setattr(transcriber, "_CUDA_DISABLED_IN_PROCESS", False)
    monkeypatch.setattr(ctranslate2, "get_cuda_device_count", lambda: 1)
    monkeypatch.setattr(transcriber, "_cuda_runtime_available", lambda: False)
    assert _candidate_whisper_configs("auto") == [("cpu", "int8")]
    assert _candidate_whisper_configs("cuda") == [("cpu", "int8")]


def test_transcribe_chunk_offsets_and_cancel(
    synthetic_lecture_bundle: tuple[Path, Path],
    monkeypatch: Any,
) -> None:
    import faster_whisper

    video_path, _ = synthetic_lecture_bundle

    class FakeSeg:
        def __init__(self, start: float, end: float, text: str) -> None:
            self.start = start
            self.end = end
            self.text = text

    class FakeInfo:
        language = "ru"

    class FakeWhisperModel:
        def __init__(self, model_size: str, device: str, compute_type: str) -> None:
            pass

        def transcribe(
            self,
            audio: Any,
            language: str | None = None,
            vad_filter: bool = False,
            beam_size: int = 1,
        ) -> tuple[list[FakeSeg], FakeInfo]:
            return [FakeSeg(0.5, 1.5, "Chunk text")], FakeInfo()

    monkeypatch.setattr(faster_whisper, "WhisperModel", FakeWhisperModel)
    monkeypatch.setattr(transcriber, "_WHISPER_CHUNK_SEC", 4.0)

    cfg = CompressionConfig(whisper_device="cpu", start_sec=0.0, end_sec=10.0)
    transcript = transcribe_audio(video_path, cfg, has_audio=True)
    # 10s divided into 4s chunks -> 3 chunks (0s, 4s, 8s)
    assert len(transcript.segments) == 3
    assert transcript.segments[0].start == pytest.approx(0.5, abs=0.05)
    assert transcript.segments[1].start == pytest.approx(4.5, abs=0.05)
    assert transcript.segments[2].start == pytest.approx(8.5, abs=0.05)

    with pytest.raises(JobCancelledError):
        transcribe_audio(video_path, cfg, has_audio=True, cancel_check=lambda: True)

