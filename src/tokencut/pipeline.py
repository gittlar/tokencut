"""End-to-end compression pipeline orchestration."""

from __future__ import annotations

import shutil
import tempfile
import time
from collections.abc import Callable
from pathlib import Path

from pydantic import BaseModel

from tokencut.composer import (
    GridArtifact,
    compose_ai_mp4,
    compose_ai_pdf,
    compose_grids,
    write_bundle_docs,
)
from tokencut.config import CompressionConfig, JobCancelledError, OutputMode
from tokencut.media import Chapter, VideoInfo, probe_video
from tokencut.ocr import OcrEntry, extract_keyframes_ocr, format_ocr_entries
from tokencut.remote import download_remote_video, is_url, sanitize_filename
from tokencut.sampler import sample_keyframes
from tokencut.tokens import TokenStats, calculate_token_stats, estimate_text_tokens, solve_frame_budget
from tokencut.transcriber import Transcript, transcribe_audio

ProgressCallback = Callable[[str, float, str], None]


class CompressionResult(BaseModel):
    """Structured result returned by `compress_video`."""

    output_dir: Path
    video_name: str
    duration_sec: float
    has_audio: bool
    keyframes_count: int
    grids_count: int
    grid_paths: list[Path]
    pdf_path: Path | None = None
    mp4_path: Path | None = None
    prompt_path: Path | None = None
    transcript_path: Path | None = None
    manifest_path: Path
    token_stats: TokenStats
    elapsed_sec: float
    chapters_count: int = 0
    ocr_entries_count: int = 0
    effective_max_frames: int | None = None
    start_sec: float | None = None
    end_sec: float | None = None


def _emit(progress_cb: ProgressCallback | None, stage: str, frac: float, message: str) -> None:
    if progress_cb is not None:
        progress_cb(stage, frac, message)


def _check_cancelled(cancel_check: Callable[[], bool] | None) -> None:
    if cancel_check is not None and cancel_check():
        raise JobCancelledError("Compression cancelled by user.")


def compress_video(
    video_path: Path | str,
    output_dir: Path | None = None,
    config: CompressionConfig | None = None,
    progress_cb: ProgressCallback | None = None,
    cancel_check: Callable[[], bool] | None = None,
) -> CompressionResult:
    """Run the full TokenCut compression pipeline on a local video file or remote URL."""
    t0 = time.perf_counter()
    _check_cancelled(cancel_check)
    cfg = config or CompressionConfig()
    effective_cfg = cfg.model_copy(deep=True)

    remote_temp_dir: Path | None = None
    grid_temp_dir: Path | None = None
    remote_chapters: tuple[Chapter, ...] = ()

    try:
        if is_url(video_path):
            url = str(video_path).strip()
            target_dir = Path(output_dir).resolve() if output_dir is not None else None

            if cfg.keep_download and target_dir is not None:
                dl_dir = target_dir / "_source"
            else:
                remote_temp_dir = Path(tempfile.mkdtemp(prefix="tokencut_remote_"))
                dl_dir = remote_temp_dir

            def _download_cb(frac: float, msg: str) -> None:
                _emit(progress_cb, "download", frac, msg)

            dl = download_remote_video(
                url=url,
                dest_dir=dl_dir,
                language=cfg.language,
                fetch_subtitles=(cfg.transcribe and cfg.subtitles_path is None and not cfg.force_whisper),
                proxy=cfg.proxy,
                progress_cb=_download_cb,
            )
            remote_chapters = dl.chapters
            src_path = dl.video_path
            safe_stem = sanitize_filename(dl.title, fallback=dl.video_id)
            display_name = f"{safe_stem}{src_path.suffix}"
            if target_dir is None:
                target_dir = (Path.cwd() / f"{safe_stem}_tokencut").resolve()
                if cfg.keep_download:
                    saved_src_dir = target_dir / "_source"
                    saved_src_dir.mkdir(parents=True, exist_ok=True)
                    moved_video = saved_src_dir / src_path.name
                    shutil.move(str(src_path), str(moved_video))
                    src_path = moved_video
                    if dl.subtitle_path and dl.subtitle_path.is_file():
                        moved_sub = saved_src_dir / dl.subtitle_path.name
                        shutil.move(str(dl.subtitle_path), str(moved_sub))
                        dl_sub: Path | None = moved_sub
                    else:
                        dl_sub = None
                else:
                    dl_sub = dl.subtitle_path
            else:
                dl_sub = dl.subtitle_path

            if effective_cfg.subtitles_path is None and dl_sub is not None and not effective_cfg.force_whisper:
                effective_cfg.subtitles_path = dl_sub
        else:
            src_path = Path(video_path).resolve()
            safe_stem = src_path.stem
            display_name = src_path.name
            target_dir = (
                Path(output_dir).resolve()
                if output_dir is not None
                else src_path.parent / f"{safe_stem}_tokencut"
            )

        target_dir.mkdir(parents=True, exist_ok=True)
        _check_cancelled(cancel_check)

        # 1. Probe source media
        _emit(progress_cb, "probe", 0.0, f"Probing {display_name}")
        info: VideoInfo = probe_video(src_path)
        all_chapters = remote_chapters if remote_chapters else info.chapters

        win_start = max(0.0, effective_cfg.start_sec or 0.0)
        win_end = min(info.duration_sec, effective_cfg.end_sec) if effective_cfg.end_sec is not None else info.duration_sec
        win_end = max(win_start, win_end)
        sliced_duration = max(0.1, win_end - win_start) if info.duration_sec > 0 else 0.0

        active_chapters = tuple(
            ch for ch in all_chapters if ch.end >= win_start and ch.start <= win_end
        )
        effective_info = VideoInfo(
            path=info.path,
            duration_sec=sliced_duration,
            fps=info.fps,
            width=info.width,
            height=info.height,
            frame_count=int(round(sliced_duration * info.fps)),
            has_audio=info.has_audio,
            file_size_bytes=info.file_size_bytes,
            chapters=active_chapters,
        )
        _emit(progress_cb, "probe", 1.0, f"Probed {info.width}x{info.height}, {sliced_duration:.1f}s")
        _check_cancelled(cancel_check)

        # 2. Transcribe audio or load subtitles
        def _transcribe_cb(frac: float, msg: str) -> None:
            _emit(progress_cb, "transcribe", frac, msg)

        transcript: Transcript = transcribe_audio(
            video_path=src_path,
            config=effective_cfg,
            has_audio=info.has_audio,
            progress_cb=_transcribe_cb,
            cancel_check=cancel_check,
        )
        if transcript.source == "none":
            _emit(progress_cb, "transcribe", 1.0, "Skipped audio transcription")
        _check_cancelled(cancel_check)

        compact_text = transcript.to_compact_text()

        # 2.5 Solve strict token budget if requested
        if effective_cfg.token_budget is not None:
            transcript_tokens = estimate_text_tokens(compact_text)
            aspect = (info.height / info.width) if info.width > 0 else (9.0 / 16.0)
            budget_frames, adjusted_tw = solve_frame_budget(
                token_budget=effective_cfg.token_budget,
                target_model=effective_cfg.target_model,
                transcript_tokens=transcript_tokens,
                grid_layout=effective_cfg.grid_layout,
                tile_width=effective_cfg.tile_width,
                aspect_ratio=aspect,
            )
            effective_cfg.tile_width = adjusted_tw
            effective_cfg.max_frames = (
                min(effective_cfg.max_frames, budget_frames)
                if effective_cfg.max_frames is not None
                else budget_frames
            )

        cue_timestamps = transcript.extract_visual_cue_timestamps() if effective_cfg.speech_cues else []
        chapter_timestamps = [
            max(win_start, ch.start) for ch in active_chapters if ch.start <= win_end
        ]

        # 3. Sample deduplicated keyframes
        _check_cancelled(cancel_check)

        def _sample_cb(frac: float, msg: str) -> None:
            _emit(progress_cb, "sample", frac, msg)

        keyframes = sample_keyframes(
            video_path=src_path,
            info=info,
            config=effective_cfg,
            cue_timestamps=cue_timestamps,
            chapter_timestamps=chapter_timestamps,
            progress_cb=_sample_cb,
        )

        # 3.5 Optional local OCR extraction over selected keyframes
        _check_cancelled(cancel_check)
        ocr_entries: list[OcrEntry] = []
        if effective_cfg.extract_ocr:
            def _ocr_cb(frac: float, msg: str) -> None:
                _emit(progress_cb, "ocr", frac, msg)

            ocr_entries = extract_keyframes_ocr(keyframes, progress_cb=_ocr_cb)
        ocr_text = format_ocr_entries(ocr_entries)

        # 4. Compose contact-sheet grids
        _check_cancelled(cancel_check)
        keep_grids = effective_cfg.mode in (OutputMode.BUNDLE, OutputMode.BOTH, OutputMode.ALL)
        if keep_grids:
            grids_parent = target_dir
        else:
            grid_temp_dir = Path(tempfile.mkdtemp(prefix="tokencut_grids_"))
            grids_parent = grid_temp_dir

        _emit(progress_cb, "compose", 0.2, f"Rendering contact-sheet grids ({len(keyframes)} frames)")
        grids: list[GridArtifact] = compose_grids(
            keyframes=keyframes,
            output_dir=grids_parent,
            config=effective_cfg,
        )

        # 5. Optional 1 FPS MP4
        mp4_path: Path | None = None
        if effective_cfg.mode in (OutputMode.MP4, OutputMode.BOTH, OutputMode.ALL):
            _emit(progress_cb, "compose", 0.5, "Encoding 1-FPS AI MP4")
            mp4_out = target_dir / f"{safe_stem}_tokencut.mp4"
            mp4_path = compose_ai_mp4(grids=grids, output_mp4=mp4_out)

        # 6. Token stats
        _emit(progress_cb, "compose", 0.72, "Calculating token savings")
        stats = calculate_token_stats(
            info=effective_info,
            grid_dimensions=[(g.width, g.height) for g in grids],
            transcript_text=compact_text,
            ocr_text=ocr_text,
        )

        # 7. Optional single-file AI PDF
        pdf_path: Path | None = None
        if effective_cfg.mode in (OutputMode.PDF, OutputMode.ALL):
            _emit(progress_cb, "compose", 0.85, "Building single-file AI PDF")
            pdf_out = target_dir / f"{safe_stem}_tokencut.pdf"
            pdf_path = compose_ai_pdf(
                output_pdf=pdf_out,
                info=effective_info,
                keyframes=keyframes,
                grids=grids,
                transcript=transcript,
                stats=stats,
                config=effective_cfg,
                chapters=active_chapters,
                ocr_entries=ocr_entries,
            )

        # 8. Bundle documents & manifest
        _emit(progress_cb, "compose", 0.94, "Writing manifest and documents")
        transcript_path, prompt_path, manifest_path = write_bundle_docs(
            output_dir=target_dir,
            info=effective_info,
            keyframes=keyframes,
            grids=grids,
            transcript=transcript,
            stats=stats,
            config=effective_cfg,
            mp4_path=mp4_path,
            pdf_path=pdf_path,
            grids_kept=keep_grids,
            chapters=active_chapters,
            ocr_entries=ocr_entries,
        )
        _emit(progress_cb, "compose", 1.0, "Done")

        elapsed = round(time.perf_counter() - t0, 2)
        return CompressionResult(
            output_dir=target_dir,
            video_name=display_name,
            duration_sec=effective_info.duration_sec,
            has_audio=info.has_audio,
            keyframes_count=len(keyframes),
            grids_count=len(grids),
            grid_paths=[g.path for g in grids] if keep_grids else [],
            pdf_path=pdf_path,
            mp4_path=mp4_path,
            prompt_path=prompt_path,
            transcript_path=transcript_path,
            manifest_path=manifest_path,
            token_stats=stats,
            elapsed_sec=elapsed,
            chapters_count=len(active_chapters),
            ocr_entries_count=len(ocr_entries),
            effective_max_frames=effective_cfg.max_frames,
            start_sec=effective_cfg.start_sec,
            end_sec=effective_cfg.end_sec,
        )
    finally:
        if remote_temp_dir and remote_temp_dir.exists():
            shutil.rmtree(remote_temp_dir, ignore_errors=True)
        if grid_temp_dir and grid_temp_dir.exists():
            shutil.rmtree(grid_temp_dir, ignore_errors=True)
