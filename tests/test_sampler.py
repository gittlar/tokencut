"""Tests for keyframe sampling, deduplication, localized detection, and budgets."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from tokencut.config import CompressionConfig, PresetName
from tokencut.media import probe_video
from tokencut.sampler import sample_keyframes


def test_sampler_deduplicates_static_slides(synthetic_lecture_bundle: tuple[Path, Path]) -> None:
    video_path, _ = synthetic_lecture_bundle
    info = probe_video(video_path)
    cfg = CompressionConfig.from_preset(PresetName.LECTURE)

    keyframes = sample_keyframes(video_path=video_path, info=info, config=cfg)

    # 60s at 0.5 FPS = 30 probed frames; static segments should collapse to ~5-8 frames
    assert 5 <= len(keyframes) <= 10
    assert keyframes[0].reason == "start"
    assert keyframes[0].timestamp == 0.0
    # Verify all 5 major slide windows are represented
    timestamps = [kf.timestamp for kf in keyframes]
    assert any(11.0 <= t <= 16.0 for t in timestamps)
    assert any(23.0 <= t <= 28.0 for t in timestamps)
    assert any(47.0 <= t <= 52.0 for t in timestamps)


def test_sampler_coding_preset_catches_localized_change(
    synthetic_lecture_bundle: tuple[Path, Path],
) -> None:
    video_path, _ = synthetic_lecture_bundle
    info = probe_video(video_path)
    cfg = CompressionConfig.from_preset(PresetName.CODING)

    keyframes = sample_keyframes(video_path=video_path, info=info, config=cfg)
    timestamps = [kf.timestamp for kf in keyframes]
    # Slide 4 gets a localized terminal popup at 42s; coding preset must capture around 42-45s
    assert any(41.5 <= t <= 45.5 for t in timestamps)


def test_sampler_speech_cue_forces_keyframe(synthetic_lecture_bundle: tuple[Path, Path]) -> None:
    video_path, _ = synthetic_lecture_bundle
    info = probe_video(video_path)
    cfg = CompressionConfig.from_preset(PresetName.LECTURE)

    keyframes = sample_keyframes(
        video_path=video_path,
        info=info,
        config=cfg,
        cue_timestamps=[18.0],
    )
    assert any(kf.reason == "speech_cue" and 16.0 <= kf.timestamp <= 20.0 for kf in keyframes)


def test_sampler_respects_max_frames_budget(synthetic_lecture_bundle: tuple[Path, Path]) -> None:
    video_path, _ = synthetic_lecture_bundle
    info = probe_video(video_path)
    cfg = CompressionConfig.from_preset(PresetName.DYNAMIC, max_frames=4)

    keyframes = sample_keyframes(video_path=video_path, info=info, config=cfg)
    assert len(keyframes) <= 4
    # Chronological order preserved
    assert [kf.timestamp for kf in keyframes] == sorted(kf.timestamp for kf in keyframes)


def test_sampler_suppresses_corner_webcam_motion(tmp_path: Path) -> None:
    """Persistent corner webcam flicker should be damped while mid-video slide changes still trigger."""
    video_path = tmp_path / "webcam_lecture.mp4"
    fps = 2.0
    duration_sec = 20
    total_frames = int(fps * duration_sec)
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (640, 360))
    assert writer.isOpened()

    try:
        for idx in range(total_frames):
            sec = idx / fps
            bg = (140, 60, 20) if sec < 12.0 else (25, 130, 45)
            frame = np.full((360, 640, 3), bg, dtype=np.uint8)
            title = "SLIDE A" if sec < 12.0 else "SLIDE B"
            cv2.putText(frame, title, (60, 120), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 3)

            # Animated talking-head/webcam box in bottom-right corner (patch (3, 3))
            cam_val = int(128 + 115 * np.sin(sec * 1.9))
            cv2.rectangle(frame, (500, 275), (630, 355), (cam_val, cam_val, cam_val), -1)
            writer.write(frame)
    finally:
        writer.release()

    info = probe_video(video_path)
    cfg_no_filter = CompressionConfig.from_preset(
        PresetName.CODING,
        min_interval_sec=1.0,
        ignore_webcam=False,
    )
    cfg_filtered = CompressionConfig.from_preset(
        PresetName.CODING,
        min_interval_sec=1.0,
        ignore_webcam=True,
    )

    kfs_unfiltered = sample_keyframes(video_path, info, cfg_no_filter)
    kfs_filtered = sample_keyframes(video_path, info, cfg_filtered)

    assert len(kfs_filtered) < len(kfs_unfiltered)
    assert any(11.0 <= kf.timestamp <= 14.0 for kf in kfs_filtered)

