"""Tests for SRT/VTT subtitle parsing, compact merging, and visual cue detection."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from tokencut.config import CompressionConfig
from tokencut.transcriber import (
    Transcript,
    TranscriptSegment,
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

    import faster_whisper

    video_path, _ = synthetic_lecture_bundle

    # Test _load_wav_float32 directly
    wav_path = tmp_path / "test.wav"
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(np.array([0, 16384, -16384], dtype=np.int16).tobytes())
    arr = _load_wav_float32(wav_path)
    assert arr.dtype == np.float32
    assert arr.ndim == 1
    assert np.allclose(arr, [0.0, 0.5, -0.5], atol=1e-4)

    attempts: list[tuple[str, str]] = []
    seen_audio: list[Any] = []

    class FakeSeg:
        def __init__(self, start: float, end: float, text: str) -> None:
            self.start = start
            self.end = end
            self.text = text

    class FakeInfo:
        duration = 60.0
        language = "en"

    class FakeWhisperModel:
        def __init__(self, model_size: str, device: str, compute_type: str) -> None:
            attempts.append((device, compute_type))
            if (device, compute_type) == ("cuda", "float16"):
                raise RuntimeError("float16 not supported on Pascal")

        def transcribe(self, audio: Any, language: str | None = None, vad_filter: bool = False) -> tuple[list[FakeSeg], FakeInfo]:
            seen_audio.append(audio)
            return [FakeSeg(1.0, 3.0, "Whisper bypassed PyAV cleanly.")], FakeInfo()

    monkeypatch.setattr(faster_whisper, "WhisperModel", FakeWhisperModel)

    cfg = CompressionConfig(whisper_device="cuda", start_sec=10.0, end_sec=20.0)
    transcript = transcribe_audio(video_path, cfg, has_audio=True)

    assert attempts == [("cuda", "float16"), ("cuda", "int8")]
    assert len(seen_audio) == 1
    assert isinstance(seen_audio[0], np.ndarray)
    assert seen_audio[0].dtype == np.float32
    assert transcript.source == "whisper"
    assert len(transcript.segments) == 1
    assert transcript.segments[0].start == 11.0  # 1.0 + 10.0 offset

