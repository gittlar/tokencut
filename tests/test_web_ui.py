"""Tests for the local TokenCut Studio Web UI (`src/tokencut/web.py`)."""

from __future__ import annotations

import io
import time
import zipfile
from pathlib import Path

from starlette.testclient import TestClient

from tokencut.web import _strip_ansi, create_web_app


def test_strip_ansi() -> None:
    raw = "\x1b[0;31mERROR:\x1b[0m [youtube] Connection aborted"
    assert _strip_ansi(raw) == "ERROR: [youtube] Connection aborted"


def test_web_ui_end_to_end(
    synthetic_lecture_bundle: tuple[Path, Path],
    tmp_path: Path,
) -> None:
    video_path, _ = synthetic_lecture_bundle
    app = create_web_app(work_dir=tmp_path / "web_jobs")
    client = TestClient(app)

    home = client.get("/")
    assert home.status_code == 200
    assert "TokenCut Studio" in home.text
    assert 'id="whisper_model"' in home.text
    assert 'id="whisper_device"' in home.text
    assert 'id="language"' in home.text
    assert 'id="cancel-btn"' in home.text
    assert "resp.status === 404" in home.text

    # Missing job returns 404 (prevents polling storms cleanly)
    assert client.get("/api/jobs/000000000000").status_code == 404
    assert client.post("/api/jobs/000000000000/cancel").status_code == 404

    presets_resp = client.get("/api/presets")
    assert presets_resp.status_code == 200
    presets_json = presets_resp.json()
    assert "ocr" in presets_json and "lecture" in presets_json

    with video_path.open("rb") as f:
        create_resp = client.post(
            "/api/jobs",
            files={"file": ("lecture_60s.mp4", f, "video/mp4")},
            data={
                "preset": "lecture",
                "mode": "all",
                "target_model": "gemini",
                "whisper_model": "tiny",
                "whisper_device": "cpu",
                "language": "en",
                "ignore_webcam": "true",
                "ocr_enhance": "false",
                "extract_ocr": "false",
                "no_audio": "true",
            },
        )
    assert create_resp.status_code == 202, create_resp.text
    job_id = create_resp.json()["job_id"]

    # Poll until job finishes cleanly before tmp_path teardown
    deadline = time.monotonic() + 30.0
    job_data: dict = {}
    while time.monotonic() < deadline:
        poll = client.get(f"/api/jobs/{job_id}")
        assert poll.status_code == 200
        job_data = poll.json()
        if job_data["status"] in ("done", "error"):
            break
        time.sleep(0.15)

    assert job_data.get("status") == "done", job_data
    assert job_data["result"]["has_pdf"] is True
    assert job_data["result"]["has_mp4"] is True
    assert job_data["grid_urls"]

    grid_resp = client.get(job_data["grid_urls"][0])
    assert grid_resp.status_code == 200
    assert grid_resp.content[:2] == b"\xff\xd8"

    pdf_resp = client.get(f"/api/jobs/{job_id}/download/pdf")
    assert pdf_resp.status_code == 200
    assert pdf_resp.content.startswith(b"%PDF-")

    mp4_resp = client.get(f"/api/jobs/{job_id}/download/mp4")
    assert mp4_resp.status_code == 200
    assert len(mp4_resp.content) > 1000

    zip_resp = client.get(f"/api/jobs/{job_id}/download/zip")
    assert zip_resp.status_code == 200
    with zipfile.ZipFile(io.BytesIO(zip_resp.content)) as zf:
        names = set(zf.namelist())
        assert "manifest.json" in names
        assert "prompt.md" in names

    # Verify path-traversal attempt is rejected
    bad_grid = client.get(f"/api/jobs/{job_id}/grid/..%2Fmanifest.json")
    assert bad_grid.status_code in (400, 404)

    # Cancel on already-finished job returns its terminal status cleanly
    cancel_done = client.post(f"/api/jobs/{job_id}/cancel")
    assert cancel_done.status_code == 200
    assert cancel_done.json()["status"] == "done"
