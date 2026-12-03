"""Streaming keyframe sampling, change detection, and deduplication."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from tokencut.config import CompressionConfig
from tokencut.media import VideoInfo, format_timestamp

_ANALYSIS_W = 160
_ANALYSIS_H = 90
_PATCH_GRID = 4
_CORNER_CELLS: tuple[tuple[int, int], ...] = ((0, 0), (0, 3), (3, 0), (3, 3))


@dataclass
class Keyframe:
    """Selected keyframe encoded in memory as JPEG bytes."""

    timestamp: float
    score: float
    jpeg_bytes: bytes
    reason: str
    dhash: int


def compute_dhash(gray_img: np.ndarray) -> int:
    """Compute a 64-bit difference hash (dHash) from a grayscale image."""
    resized = cv2.resize(gray_img, (9, 8), interpolation=cv2.INTER_AREA)
    diff = resized[:, 1:] > resized[:, :-1]
    bits = diff.flatten()
    value = 0
    for bit in bits:
        value = (value << 1) | int(bool(bit))
    return value


def hamming_distance_norm(h1: int, h2: int) -> float:
    """Normalized Hamming distance in [0.0, 1.0] between two 64-bit hashes."""
    return (h1 ^ h2).bit_count() / 64.0


def _prepare_small_gray(bgr_frame: np.ndarray) -> tuple[np.ndarray, int]:
    """Convert BGR frame to blurred 160x90 float32 [0,1] gray image and 64-bit dHash."""
    gray = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2GRAY)
    dhash = compute_dhash(gray)
    small = cv2.resize(gray, (_ANALYSIS_W, _ANALYSIS_H), interpolation=cv2.INTER_AREA)
    blurred = cv2.GaussianBlur(small, (3, 3), 0).astype(np.float32) / 255.0
    return blurred, dhash


def _compute_patch_mad(prev_small: np.ndarray, curr_small: np.ndarray) -> np.ndarray:
    """Compute 4x4 grid of mean absolute differences between two 160x90 images."""
    abs_diff = np.abs(curr_small - prev_small)
    patch_h = _ANALYSIS_H // _PATCH_GRID
    patch_w = _ANALYSIS_W // _PATCH_GRID
    cropped = abs_diff[: patch_h * _PATCH_GRID, : patch_w * _PATCH_GRID]
    patches = cropped.reshape(_PATCH_GRID, patch_h, _PATCH_GRID, patch_w)
    return patches.mean(axis=(1, 3))


def compute_visual_change(
    prev_small: np.ndarray,
    curr_small: np.ndarray,
    prev_hash: int,
    curr_hash: int,
    region_weight: float,
    patch_weights: np.ndarray | None = None,
) -> float:
    """Compute combined global + max-4x4-patch visual change score in [0.0, 1.0]."""
    patch_means = _compute_patch_mad(prev_small, curr_small)

    if patch_weights is not None:
        weights = patch_weights
        has_suppression = bool(np.any(weights < 0.99))
    else:
        weights = np.ones((_PATCH_GRID, _PATCH_GRID), dtype=np.float32)
        has_suppression = False

    weighted_patch_means = patch_means * weights
    weighted_global_mad = float(np.sum(weighted_patch_means) / max(float(np.sum(weights)), 1e-6))
    max_patch_mad = float(np.max(weighted_patch_means))

    if has_suppression:
        global_term = weighted_global_mad * 2.5
    else:
        global_mad = float(np.mean(np.abs(curr_small - prev_small)))
        dhash_dist = hamming_distance_norm(prev_hash, curr_hash)
        global_term = max(global_mad * 2.5, dhash_dist)

    local_term = max_patch_mad * 2.5
    score = (1.0 - region_weight) * global_term + region_weight * local_term
    return float(min(1.0, max(0.0, score)))


def _encode_frame_jpeg(bgr_frame: np.ndarray, tile_width: int, jpeg_quality: int) -> bytes:
    """Resize frame preserving aspect ratio and encode to JPEG bytes."""
    h, w = bgr_frame.shape[:2]
    if w != tile_width and w > 0:
        scale = tile_width / float(w)
        target_h = max(2, int(round(h * scale)))
        resized = cv2.resize(bgr_frame, (tile_width, target_h), interpolation=cv2.INTER_AREA)
    else:
        resized = bgr_frame

    ok, buf = cv2.imencode(".jpg", resized, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)])
    if not ok:
        raise RuntimeError("Failed to encode keyframe to JPEG.")
    return buf.tobytes()


def thin_keyframes(keyframes: list[Keyframe], max_frames: int) -> list[Keyframe]:
    """Reduce keyframes to at most `max_frames` while keeping first, last, and top scores."""
    if max_frames < 2:
        raise ValueError("max_frames must be at least 2.")
    if len(keyframes) <= max_frames:
        return list(keyframes)

    must_keep = {0, len(keyframes) - 1}
    middle_indices = list(range(1, len(keyframes) - 1))
    # Prefer speech cues and high visual change scores
    middle_indices.sort(
        key=lambda idx: (
            keyframes[idx].reason == "speech_cue",
            keyframes[idx].score,
        ),
        reverse=True,
    )
    selected = sorted(must_keep | set(middle_indices[: max_frames - 2]))
    return [keyframes[i] for i in selected]


def _read_frame_at_timestamp(
    cap: cv2.VideoCapture,
    target_sec: float,
    use_seek: bool,
    fps: float,
    current_frame_idx: int,
) -> tuple[bool, np.ndarray | None, int, bool]:
    """Read frame near `target_sec`, falling back to sequential grab if seeking stalls."""
    target_idx = max(0, int(round(target_sec * fps)))

    if use_seek and target_idx > current_frame_idx + 2:
        cap.set(cv2.CAP_PROP_POS_MSEC, target_sec * 1000.0)
        ok, frame = cap.read()
        if ok and frame is not None:
            actual_idx = int(cap.get(cv2.CAP_PROP_POS_FRAMES) or (target_idx + 1))
            return True, frame, max(target_idx + 1, actual_idx), True
        # Seek failed -> disable seeking and continue sequentially from current position
        use_seek = False

    # Sequential skip via grab() (fast decode without color conversion)
    while current_frame_idx < target_idx:
        if not cap.grab():
            return False, None, current_frame_idx, use_seek
        current_frame_idx += 1

    ok, frame = cap.read()
    if not ok or frame is None:
        return False, None, current_frame_idx, use_seek
    return True, frame, current_frame_idx + 1, use_seek


def sample_keyframes(
    video_path: Path,
    info: VideoInfo,
    config: CompressionConfig,
    cue_timestamps: list[float] | None = None,
    progress_cb: Callable[[float, str], None] | None = None,
) -> list[Keyframe]:
    """Stream through a video and extract deduplicated keyframes."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video for sampling: {video_path}")

    step = 1.0 / config.sample_fps
    duration = max(info.duration_sec, 0.0)
    fps = info.fps if info.fps > 0 else 25.0
    use_seek = step >= 1.0 and info.frame_count > 300

    cues = sorted(t for t in (cue_timestamps or []) if 0.0 <= t <= duration + step)
    cue_idx = 0

    keyframes: list[Keyframe] = []
    recent_hashes: deque[int] = deque(maxlen=config.dedup_window)
    last_kept_small: np.ndarray | None = None
    last_kept_hash: int = 0
    last_kept_t: float = -1e9
    prev_sampled_small: np.ndarray | None = None
    patch_ema = np.zeros((_PATCH_GRID, _PATCH_GRID), dtype=np.float32)
    sampled_count = 0
    current_frame_idx = 0

    try:
        t = 0.0
        # Ensure we include final frame if duration is positive
        while t <= duration + 1e-6:
            ok, frame, current_frame_idx, use_seek = _read_frame_at_timestamp(
                cap=cap,
                target_sec=t,
                use_seek=use_seek,
                fps=fps,
                current_frame_idx=current_frame_idx,
            )
            if not ok or frame is None:
                break

            curr_small, curr_hash = _prepare_small_gray(frame)
            if prev_sampled_small is not None:
                step_patch_mad = _compute_patch_mad(prev_sampled_small, curr_small)
                patch_ema = 0.25 * step_patch_mad + 0.75 * patch_ema
            prev_sampled_small = curr_small
            sampled_count += 1

            patch_weights = np.ones((_PATCH_GRID, _PATCH_GRID), dtype=np.float32)
            if config.ignore_webcam and sampled_count >= 5:
                median_ema = float(np.median(patch_ema))
                for r, c in _CORNER_CELLS:
                    if patch_ema[r, c] > 0.035 and patch_ema[r, c] > 3.0 * max(median_ema, 0.004):
                        patch_weights[r, c] = 0.10

            # Advance any cues that are already far behind `t`
            while cue_idx < len(cues) and cues[cue_idx] < t - step:
                cue_idx += 1
            hit_cue = cue_idx < len(cues) and abs(cues[cue_idx] - t) <= step

            reason: str | None = None
            score = 0.0

            if last_kept_small is None:
                reason = "start"
                score = 1.0
            else:
                score = compute_visual_change(
                    prev_small=last_kept_small,
                    curr_small=curr_small,
                    prev_hash=last_kept_hash,
                    curr_hash=curr_hash,
                    region_weight=config.region_weight,
                    patch_weights=patch_weights,
                )
                elapsed = t - last_kept_t

                if hit_cue and elapsed >= (config.min_interval_sec / 2.0):
                    reason = "speech_cue"
                    cue_idx += 1
                elif elapsed >= config.min_interval_sec and score >= config.change_threshold:
                    has_suppression = bool(np.any(patch_weights < 0.99))
                    is_recent_dup = (not has_suppression) and any(
                        hamming_distance_norm(curr_hash, old_h) < 0.06
                        and score < (config.change_threshold * 1.5)
                        for old_h in recent_hashes
                    )
                    if not is_recent_dup:
                        reason = "change"
                elif elapsed >= config.max_gap_sec:
                    reason = "heartbeat"

            if reason is not None:
                jpeg_bytes = _encode_frame_jpeg(frame, config.tile_width, config.jpeg_quality)
                keyframes.append(
                    Keyframe(
                        timestamp=min(t, duration) if duration > 0 else t,
                        score=score,
                        jpeg_bytes=jpeg_bytes,
                        reason=reason,
                        dhash=curr_hash,
                    )
                )
                last_kept_small = curr_small
                last_kept_hash = curr_hash
                last_kept_t = t
                recent_hashes.append(curr_hash)

            if progress_cb and duration > 0:
                progress_cb(min(1.0, t / duration), f"Sampling {format_timestamp(t)} ({len(keyframes)} kept)")

            if duration <= 0:
                break
            t += step
    finally:
        cap.release()

    if config.max_frames is not None and len(keyframes) > config.max_frames:
        keyframes = thin_keyframes(keyframes, config.max_frames)

    if progress_cb:
        progress_cb(1.0, f"Selected {len(keyframes)} keyframes")

    return keyframes
