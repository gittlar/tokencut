"""Tests for remote URL probing, downloading, and CLI integration (mocked yt-dlp)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

from typer.testing import CliRunner

from tokencut import remote as remote_mod
from tokencut.cli import app
from tokencut.remote import download_remote_video, is_url, probe_remote_video

runner = CliRunner()


def test_is_url() -> None:
    assert is_url("https://www.youtube.com/watch?v=abc123")
    assert is_url("http://youtu.be/abc123")
    assert not is_url("lecture.mp4")
    assert not is_url(Path("C:/videos/demo.mp4"))


def test_probe_remote_video_mocked(monkeypatch: Any) -> None:
    class FakeYDL:
        def __init__(self, opts: dict[str, Any]) -> None:
            self.opts = opts

        def __enter__(self) -> FakeYDL:
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def extract_info(self, url: str, download: bool = False) -> dict[str, Any]:
            assert download is False
            return {
                "id": "demo123",
                "title": "Cool Talk: Part 1 / Intro",
                "duration": 3600,
                "fps": 30,
                "width": 1920,
                "height": 1080,
                "filesize_approx": 150_000_000,
                "chapters": [
                    {"start_time": 0, "end_time": 1800, "title": "Part 1"},
                    {"start_time": 1800, "end_time": 3600, "title": "Part 2"},
                ],
            }

    class FakeModule:
        YoutubeDL = FakeYDL

    monkeypatch.setattr(remote_mod, "_import_yt_dlp", lambda: FakeModule())
    info = probe_remote_video("https://youtu.be/demo123")
    assert info.duration_sec == 3600.0
    assert info.width == 1920
    assert info.path.name.endswith(".mp4")
    assert ":" not in info.path.name
    assert len(info.chapters) == 2
    assert info.chapters[1].title == "Part 2"


def test_download_remote_video_mocked(
    synthetic_lecture_bundle: tuple[Path, Path],
    monkeypatch: Any,
    tmp_path: Path,
) -> None:
    src_video, src_srt = synthetic_lecture_bundle
    captured_opts: dict[str, Any] = {}

    class FakeYDL:
        def __init__(self, opts: dict[str, Any]) -> None:
            captured_opts.update(opts)

        def __enter__(self) -> FakeYDL:
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def extract_info(self, url: str, download: bool = True) -> dict[str, Any]:
            out_dir = Path(captured_opts["outtmpl"]).parent
            shutil.copy2(src_video, out_dir / "demo123.mp4")
            shutil.copy2(src_srt, out_dir / "demo123.en.srt")
            return {"id": "demo123", "title": "Mocked Remote Lecture"}

    class FakeModule:
        YoutubeDL = FakeYDL

    monkeypatch.setattr(remote_mod, "_import_yt_dlp", lambda: FakeModule())
    dl = download_remote_video(
        "https://youtu.be/demo123",
        dest_dir=tmp_path / "dl",
        language="en",
        fetch_subtitles=True,
        proxy="http://127.0.0.1:7890",
    )
    assert dl.video_path.is_file()
    assert dl.subtitle_path is not None and dl.subtitle_path.name == "demo123.en.srt"
    assert Path(captured_opts["ffmpeg_location"]).exists()
    assert captured_opts["nocolor"] is True
    assert captured_opts["proxy"] == "http://127.0.0.1:7890"


def test_cli_remote_estimate_and_compress_pdf(
    synthetic_lecture_bundle: tuple[Path, Path],
    monkeypatch: Any,
    tmp_path: Path,
) -> None:
    src_video, src_srt = synthetic_lecture_bundle

    class FakeYDL:
        def __init__(self, opts: dict[str, Any]) -> None:
            self.opts = opts

        def __enter__(self) -> FakeYDL:
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def extract_info(self, url: str, download: bool = False) -> dict[str, Any]:
            if download:
                out_dir = Path(self.opts["outtmpl"]).parent
                shutil.copy2(src_video, out_dir / "demo123.mp4")
                shutil.copy2(src_srt, out_dir / "demo123.en.srt")
            return {
                "id": "demo123",
                "title": "Remote Lecture",
                "duration": 60,
                "fps": 10,
                "width": 640,
                "height": 360,
                "chapters": [
                    {"start_time": 0, "end_time": 30, "title": "Intro & Setup"},
                    {"start_time": 30, "end_time": 60, "title": "Demo & Summary"},
                ],
            }

    class FakeModule:
        YoutubeDL = FakeYDL

    monkeypatch.setattr(remote_mod, "_import_yt_dlp", lambda: FakeModule())

    est_res = runner.invoke(app, ["estimate", "https://youtu.be/demo123", "--preset", "lecture"])
    assert est_res.exit_code == 0, est_res.stdout
    assert "Remote_Lecture.mp4" in est_res.stdout

    out_dir = tmp_path / "remote_pdf_out"
    comp_res = runner.invoke(
        app,
        [
            "compress",
            "https://youtu.be/demo123",
            "-o",
            str(out_dir),
            "--preset",
            "lecture",
            "--mode",
            "pdf",
        ],
    )
    assert comp_res.exit_code == 0, comp_res.stdout
    assert (out_dir / "Remote_Lecture_tokencut.pdf").is_file()
    assert (out_dir / "manifest.json").is_file()
    assert not (out_dir / "grids").exists()
    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    assert len(manifest["chapters"]) == 2
    assert manifest["chapters"][0]["title"] == "Intro & Setup"
