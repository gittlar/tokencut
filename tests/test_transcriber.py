"""Tests for SRT/VTT subtitle parsing, compact merging, and visual cue detection."""

from __future__ import annotations

from pathlib import Path

from tokencut.transcriber import Transcript, TranscriptSegment, load_subtitles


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
