"""Streaming keyframe sampling, change detection, and deduplication."""

from __future__ import annotations

import os
import threading
from collections import deque
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from tokencut.config import CompressionConfig
from tokencut.media import VideoInfo, format_timestamp
from tokencut.ocr import enhance_frame_for_ocr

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


def _encode_frame_jpeg(
    bgr_frame: np.ndarray,
    tile_width: int,
    jpeg_quality: int,
    ocr_enhance: bool = False,
) -> bytes:
    """Optionally apply OCR contrast enhancement (1-ch grayscale), resize, and encode JPEG."""
    source_frame = (
        cv2.cvtColor(enhance_frame_for_ocr(bgr_frame), cv2.COLOR_BGR2GRAY)
        if ocr_enhance
        else bgr_frame
    )
    h, w = source_frame.shape[:2]
    if w != tile_width and w > 0:
        scale = tile_width / float(w)
        target_h = max(2, int(round(h * scale)))
        resized = cv2.resize(source_frame, (tile_width, target_h), interpolation=cv2.INTER_AREA)
    else:
        resized = source_frame

    ok, buf = cv2.imencode(".jpg", resized, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)])
    if not ok:
        raise RuntimeError("Failed to encode keyframe to JPEG.")
    return buf.tobytes()


def thin_keyframes(keyframes: list[Keyframe], max_frames: int) -> list[Keyframe]:
    """Reduce keyframes to at most `max_frames` while keeping first, last, chapters, cues, and top scores."""
    if max_frames < 2:
        raise ValueError("max_frames must be at least 2.")
    if len(keyframes) <= max_frames:
        return list(keyframes)

    must_keep = {0, len(keyframes) - 1}
    middle_indices = list(range(1, len(keyframes) - 1))
    # Prefer chapter boundaries, then speech cues, then high visual change scores
    reason_priority = {"chapter": 2, "speech_cue": 1}
    middle_indices.sort(
        key=lambda idx: (
            reason_priority.get(keyframes[idx].reason, 0),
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
    should_seek = use_seek or (current_frame_idx == 0 and target_idx > 15)

    if should_seek and target_idx > current_frame_idx + 2:
        cap.set(cv2.CAP_PROP_POS_MSEC, target_sec * 1000.0)
        ok, frame = cap.read()
        if ok and frame is not None:
            actual_idx = int(cap.get(cv2.CAP_PROP_POS_FRAMES) or (target_idx + 1))
            return True, frame, max(target_idx + 1, actual_idx), use_seek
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


def _sample_window(
    video_path: Path,
    fps: float,
    frame_count: int,
    window_start: float,
    window_end: float,
    config: CompressionConfig,
    cues: list[float],
    chapters: list[float],
    on_step: Callable[[float, int], None] | None = None,
) -> list[Keyframe]:
    """Sample deduplicated keyframes within `[window_start, window_end]` using its own VideoCapture."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video for sampling: {video_path}")

    step = 1.0 / config.sample_fps
    use_seek = step >= 1.0 and frame_count > 300

    win_cues = [t for t in cues if (window_start - step) <= t <= (window_end + step)]
    win_chapters = [t for t in chapters if (window_start - step) <= t <= (window_end + step)]
    cue_idx = 0
    chap_idx = 0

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
        t = window_start
        while t <= window_end + 1e-6:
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

            while cue_idx < len(win_cues) and win_cues[cue_idx] < t - step:
                cue_idx += 1
            hit_cue = cue_idx < len(win_cues) and abs(win_cues[cue_idx] - t) <= step

            while chap_idx < len(win_chapters) and win_chapters[chap_idx] < t - step:
                chap_idx += 1
            hit_chap = chap_idx < len(win_chapters) and abs(win_chapters[chap_idx] - t) <= step

            reason: str | None = None
            score = 0.0

            if last_kept_small is None:
                reason = "chapter" if hit_chap else "start"
                if hit_chap:
                    chap_idx += 1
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

                if hit_chap and elapsed >= min(1.0, config.min_interval_sec / 2.0):
                    reason = "chapter"
                    chap_idx += 1
                elif hit_cue and elapsed >= (config.min_interval_sec / 2.0):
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
                jpeg_bytes = _encode_frame_jpeg(
                    frame,
                    config.tile_width,
                    config.jpeg_quality,
                    ocr_enhance=config.ocr_enhance,
                )
                keyframes.append(
                    Keyframe(
                        timestamp=min(t, window_end) if window_end > 0 else t,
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

            if on_step is not None:
                on_step(t, len(keyframes))

            if window_end <= window_start:
                break
            t += step
    finally:
        cap.release()

    return keyframes


def _merge_chunk_keyframes(chunks: list[list[Keyframe]], min_interval_sec: float) -> list[Keyframe]:
    """Concatenate ordered chunks and deduplicate seam frames between adjacent chunks."""
    merged: list[Keyframe] = []
    for chunk_idx, chunk in enumerate(chunks):
        if not chunk:
            continue
        if chunk_idx > 0 and merged:
            first_kf = chunk[0]
            prev_kf = merged[-1]
            is_anchored = first_kf.reason in ("chapter", "speech_cue")
            too_close = (first_kf.timestamp - prev_kf.timestamp) < min_interval_sec
            near_dup = hamming_distance_norm(first_kf.dhash, prev_kf.dhash) < 0.06
            if not is_anchored and (too_close or near_dup):
                chunk = chunk[1:]
        merged.extend(chunk)
    return merged


def sample_keyframes(
    video_path: Path,
    info: VideoInfo,
    config: CompressionConfig,
    cue_timestamps: list[float] | None = None,
    chapter_timestamps: list[float] | None = None,
    progress_cb: Callable[[float, str], None] | None = None,
) -> list[Keyframe]:
    """Stream through a video (optionally across parallel chunks) and extract deduplicated keyframes."""
    duration = max(info.duration_sec, 0.0)
    fps = info.fps if info.fps > 0 else 25.0
    step = 1.0 / config.sample_fps

    window_start = max(0.0, config.start_sec or 0.0)
    window_end = min(duration, config.end_sec) if config.end_sec is not None else duration
    window_end = max(window_start, window_end)
    span = max(0.0, window_end - window_start)

    cues = sorted(t for t in (cue_timestamps or []) if (window_start - step) <= t <= (window_end + step))
    chapters = sorted(
        t for t in (chapter_timestamps or []) if (window_start - step) <= t <= (window_end + step)
    )

    if config.workers == 0:
        effective_workers = min(4, os.cpu_count() or 1) if span >= 120.0 else 1
    else:
        effective_workers = config.workers

    if effective_workers > 1 and span >= 8.0:
        chunk_len = span / effective_workers
        ranges: list[tuple[float, float]] = []
        for idx in range(effective_workers):
            c_start = window_start + idx * chunk_len
            c_end = window_end if idx == effective_workers - 1 else (window_start + (idx + 1) * chunk_len - step)
            if c_end >= c_start:
                ranges.append((c_start, c_end))

        lock = threading.Lock()
        total_steps = max(1, int(round(span / step)) + 1)
        steps_done = 0
        kept_counts = [0] * len(ranges)

        def _make_cb(worker_idx: int) -> Callable[[float, int], None] | None:
            if progress_cb is None:
                return None

            def _cb(t_pos: float, kept: int) -> None:
                nonlocal steps_done
                with lock:
                    steps_done += 1
                    kept_counts[worker_idx] = kept
                    frac = min(1.0, steps_done / total_steps)
                    progress_cb(
                        frac,
                        f"Sampling x{len(ranges)} ({format_timestamp(t_pos)}, {sum(kept_counts)} kept)",
                    )

            return _cb

        with ThreadPoolExecutor(max_workers=len(ranges)) as pool:
            futures = [
                pool.submit(
                    _sample_window,
                    video_path,
                    fps,
                    info.frame_count,
                    c_start,
                    c_end,
                    config,
                    cues,
                    chapters,
                    _make_cb(i),
                )
                for i, (c_start, c_end) in enumerate(ranges)
            ]
            chunks = [f.result() for f in futures]

        keyframes = _merge_chunk_keyframes(chunks, config.min_interval_sec)
    else:
        def _single_cb(t_pos: float, kept: int) -> None:
            if progress_cb and span > 0:
                frac = min(1.0, (t_pos - window_start) / span)
                progress_cb(frac, f"Sampling {format_timestamp(t_pos)} ({kept} kept)")

        keyframes = _sample_window(
            video_path=video_path,
            fps=fps,
            frame_count=info.frame_count,
            window_start=window_start,
            window_end=window_end,
            config=config,
            cues=cues,
            chapters=chapters,
            on_step=_single_cb,
        )

    if config.max_frames is not None and len(keyframes) > config.max_frames:
        keyframes = thin_keyframes(keyframes, config.max_frames)

    if progress_cb:
        progress_cb(1.0, f"Selected {len(keyframes)} keyframes")

    return keyframes
