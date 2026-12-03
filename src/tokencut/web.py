"""Local browser Web UI (`tokencut ui`) built with Starlette + Uvicorn."""

from __future__ import annotations

import re
import shutil
import tempfile
import threading
import uuid
import webbrowser
import zipfile
from pathlib import Path
from typing import Any

from tokencut.config import (
    PRESET_DESCRIPTIONS,
    PRESETS,
    CompressionConfig,
    JobCancelledError,
    OutputMode,
    PresetName,
    TargetModel,
    parse_token_budget,
)
from tokencut.media import format_timestamp, parse_timestamp
from tokencut.pipeline import CompressionResult, compress_video
from tokencut.remote import is_url, probe_remote_video
from tokencut.tokens import estimate_dry_run

_JOB_ID_RE = re.compile(r"^[a-f0-9]{8,32}$")
_ALLOWED_WHISPER_MODELS = {"tiny", "base", "small", "medium", "large-v3"}
_ALLOWED_WHISPER_DEVICES = {"auto", "cpu", "cuda"}

_HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>TokenCut Studio — Video Compression for LLMs</title>
<style>
  :root {
    --bg: #0b0e14;
    --panel: #131823;
    --panel-2: #1a2130;
    --border: #263044;
    --text: #e6edf7;
    --muted: #8b9bb4;
    --accent: #4f8cff;
    --accent-2: #22d3ee;
    --green: #34d399;
    --red: #f87171;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background: radial-gradient(circle at top right, #162036 0%, var(--bg) 55%);
    color: var(--text);
    min-height: 100vh;
  }
  .container { max-width: 1060px; margin: 0 auto; padding: 28px 20px 60px; }
  header { display: flex; justify-content: space-between; align-items: center; margin-bottom: 24px; flex-wrap: wrap; gap: 12px; }
  h1 { margin: 0; font-size: 1.65rem; letter-spacing: -0.02em; }
  .badge {
    font-size: 0.78rem; padding: 4px 10px; border-radius: 999px;
    background: rgba(79, 140, 255, 0.14); color: var(--accent-2); border: 1px solid rgba(34, 211, 238, 0.3);
  }
  .card {
    background: var(--panel); border: 1px solid var(--border);
    border-radius: 14px; padding: 20px; margin-bottom: 20px;
    box-shadow: 0 10px 30px rgba(0, 0, 0, 0.25);
  }
  .tabs { display: flex; gap: 8px; margin-bottom: 16px; }
  .tab {
    padding: 8px 16px; border-radius: 8px; border: 1px solid var(--border);
    background: var(--panel-2); color: var(--muted); cursor: pointer; font-weight: 600;
  }
  .tab.active { background: var(--accent); color: #fff; border-color: var(--accent); }
  .dropzone {
    border: 2px dashed var(--border); border-radius: 12px; padding: 34px 20px;
    text-align: center; cursor: pointer; transition: border-color .15s, background .15s;
    background: rgba(255, 255, 255, 0.015);
  }
  .dropzone.dragover { border-color: var(--accent-2); background: rgba(34, 211, 238, 0.06); }
  .dropzone strong { color: var(--accent-2); }
  input[type="text"], select {
    width: 100%; padding: 10px 12px; border-radius: 8px; border: 1px solid var(--border);
    background: var(--panel-2); color: var(--text); font-size: 0.94rem;
  }
  .grid-form {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(175px, 1fr));
    gap: 14px; margin-top: 16px;
  }
  label.field { display: flex; flex-direction: column; gap: 6px; font-size: 0.84rem; color: var(--muted); }
  .checks { display: flex; flex-wrap: wrap; gap: 16px; margin-top: 16px; font-size: 0.9rem; color: var(--text); }
  .checks label { display: flex; align-items: center; gap: 6px; cursor: pointer; }
  .actions { display: flex; gap: 12px; margin-top: 20px; flex-wrap: wrap; }
  button.primary {
    background: linear-gradient(135deg, var(--accent), #3b82f6); color: #fff;
    border: none; padding: 11px 22px; border-radius: 9px; font-weight: 600; cursor: pointer; font-size: 0.96rem;
  }
  button.secondary {
    background: var(--panel-2); color: var(--text); border: 1px solid var(--border);
    padding: 11px 18px; border-radius: 9px; font-weight: 600; cursor: pointer; font-size: 0.94rem;
  }
  button:disabled { opacity: 0.55; cursor: not-allowed; }
  .progress-wrap { margin-top: 16px; display: none; }
  .bar-bg { width: 100%; height: 10px; background: var(--panel-2); border-radius: 999px; overflow: hidden; }
  .bar-fill { height: 100%; width: 0%; background: linear-gradient(90deg, var(--accent), var(--accent-2)); transition: width .25s; }
  .status-line { margin-top: 8px; font-size: 0.88rem; color: var(--muted); }
  .metrics { display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 12px; margin-bottom: 18px; }
  .metric { background: var(--panel-2); border: 1px solid var(--border); border-radius: 10px; padding: 14px; }
  .metric .k { font-size: 0.78rem; color: var(--muted); text-transform: uppercase; letter-spacing: .04em; }
  .metric .v { font-size: 1.35rem; font-weight: 700; margin-top: 6px; color: var(--green); }
  .metric .sub { font-size: 0.8rem; color: var(--muted); margin-top: 4px; }
  .downloads { display: flex; gap: 10px; flex-wrap: wrap; margin-bottom: 18px; }
  .dl-btn {
    text-decoration: none; padding: 9px 16px; border-radius: 8px; font-weight: 600; font-size: 0.9rem;
    background: rgba(52, 211, 153, 0.14); color: var(--green); border: 1px solid rgba(52, 211, 153, 0.35);
  }
  .gallery { display: grid; grid-template-columns: repeat(auto-fill, minmax(240px, 1fr)); gap: 12px; }
  .gallery img {
    width: 100%; border-radius: 8px; border: 1px solid var(--border); cursor: zoom-in;
    transition: transform .15s;
  }
  .gallery img:hover { transform: scale(1.015); }
  details { margin-top: 14px; background: var(--panel-2); border-radius: 8px; padding: 10px 14px; border: 1px solid var(--border); }
  summary { cursor: pointer; font-weight: 600; }
  pre { white-space: pre-wrap; font-size: 0.84rem; color: #cbd5e1; max-height: 280px; overflow-y: auto; }
  .lightbox {
    position: fixed; inset: 0; background: rgba(0,0,0,0.88); display: none;
    align-items: center; justify-content: center; z-index: 999; padding: 24px; cursor: zoom-out;
  }
  .lightbox img { max-width: 96vw; max-height: 92vh; border-radius: 8px; }
  .hidden { display: none; }
</style>
</head>
<body>
<div class="container">
  <header>
    <div>
      <h1>TokenCut Studio</h1>
      <div style="color:var(--muted);font-size:0.9rem;margin-top:4px;">Compress long videos & YouTube lectures by 10–50× for Gemini, Claude & GPT-4o</div>
    </div>
    <span class="badge">Local Privacy • Zero Cloud Upload</span>
  </header>

  <div class="card">
    <div class="tabs">
      <button class="tab active" id="tab-file" type="button" onclick="switchMode('file')">Local Video File</button>
      <button class="tab" id="tab-url" type="button" onclick="switchMode('url')">YouTube / URL</button>
    </div>

    <div id="pane-file">
      <div class="dropzone" id="dropzone">
        <input type="file" id="file-input" accept="video/*" class="hidden" />
        <div id="file-label">Drop your <strong>.mp4 / .mkv / .webm</strong> video here, or click to browse</div>
      </div>
    </div>

    <div id="pane-url" class="hidden">
      <div class="grid-form" style="margin-top:0;">
        <label class="field" style="grid-column:span 2;">Video URL (YouTube, etc.)
          <input type="text" id="url-input" placeholder="https://youtu.be/..." />
        </label>
        <label class="field">Proxy URL (optional)
          <input type="text" id="proxy-input" placeholder="http://127.0.0.1:7890" />
        </label>
      </div>
    </div>

    <div class="grid-form">
      <label class="field">Preset
        <select id="preset">
          <option value="balanced">balanced (3x3 @ 480px)</option>
          <option value="lecture" selected>lecture (2x2 @ 640px)</option>
          <option value="coding">coding (2x2 @ 768px)</option>
          <option value="podcast">podcast (3x3 @ 384px)</option>
          <option value="dynamic">dynamic (3x3 @ 480px)</option>
          <option value="ocr">ocr (grayscale 2x2 @ 784px)</option>
        </select>
      </label>
      <label class="field">Output Format
        <select id="mode">
          <option value="all" selected>All (PDF + Grids + 1-FPS MP4)</option>
          <option value="pdf">Single-File AI PDF</option>
          <option value="bundle">Contact Grids + prompt.md</option>
          <option value="mp4">1-FPS AI MP4</option>
        </select>
      </label>
      <label class="field">Target Model
        <select id="target">
          <option value="gemini" selected>Gemini 3/4</option>
          <option value="claude">Claude Vision</option>
          <option value="openai">OpenAI GPT-4o</option>
        </select>
      </label>
      <label class="field">Token Budget (optional)
        <input type="text" id="token_budget" placeholder="e.g. 150k" />
      </label>
      <label class="field">Start Time (optional)
        <input type="text" id="start" placeholder="e.g. 00:15:00" />
      </label>
      <label class="field">End Time (optional)
        <input type="text" id="end" placeholder="e.g. 01:30:00" />
      </label>
      <label class="field">Whisper Model
        <select id="whisper_model">
          <option value="tiny">tiny — fastest (~3×)</option>
          <option value="base" selected>base — balanced</option>
          <option value="small">small — accurate</option>
        </select>
      </label>
      <label class="field">Language (optional)
        <input type="text" id="language" placeholder="auto (e.g. ru, en)" />
      </label>
      <label class="field">Whisper Device
        <select id="whisper_device">
          <option value="auto" selected>auto (GPU if ready, else CPU)</option>
          <option value="cpu">cpu (int8)</option>
          <option value="cuda">cuda (NVIDIA GPU)</option>
        </select>
      </label>
    </div>

    <div class="checks">
      <label><input type="checkbox" id="ignore_webcam" checked /> Suppress corner webcam</label>
      <label><input type="checkbox" id="ocr_enhance" /> Grayscale OCR enhance</label>
      <label><input type="checkbox" id="extract_ocr" /> Extract on-screen text (RapidOCR)</label>
      <label><input type="checkbox" id="no_audio" /> Skip audio transcription</label>
    </div>

    <div class="actions">
      <button class="primary" id="run-btn" type="button" onclick="startCompression()">Compress Video</button>
      <button class="secondary hidden" id="cancel-btn" type="button" onclick="cancelCurrentJob()">Cancel</button>
      <button class="secondary hidden" id="est-btn" type="button" onclick="estimateUrl()">Estimate URL Tokens</button>
    </div>

    <div class="progress-wrap" id="progress-wrap">
      <div class="bar-bg"><div class="bar-fill" id="bar-fill"></div></div>
      <div class="status-line" id="status-line">Queued...</div>
    </div>
  </div>

  <div class="card hidden" id="estimate-card"></div>

  <div class="card hidden" id="results-card">
    <div class="metrics" id="metrics"></div>
    <div class="downloads" id="downloads"></div>
    <div class="gallery" id="gallery"></div>
    <details id="transcript-box" class="hidden">
      <summary>Transcript Preview</summary>
      <pre id="transcript-pre"></pre>
    </details>
    <details id="ocr-box" class="hidden">
      <summary>Extracted On-Screen OCR</summary>
      <pre id="ocr-pre"></pre>
    </details>
  </div>
</div>

<div class="lightbox" id="lightbox" onclick="this.style.display='none'">
  <img id="lightbox-img" src="" alt="Preview" />
</div>

<script>
let activeSourceMode = 'file';
let selectedFile = null;
let pollTimer = null;
let activeJobId = null;
let jobStartedAt = 0;

function formatElapsed(ms) {
  const totalSec = Math.max(0, Math.floor(ms / 1000));
  const h = Math.floor(totalSec / 3600);
  const m = Math.floor((totalSec % 3600) / 60);
  const s = totalSec % 60;
  const pad = n => String(n).padStart(2, '0');
  return h > 0 ? `${pad(h)}:${pad(m)}:${pad(s)}` : `${pad(m)}:${pad(s)}`;
}

function stopPolling() {
  if (pollTimer) {
    clearInterval(pollTimer);
    pollTimer = null;
  }
  activeJobId = null;
  document.getElementById('cancel-btn').classList.add('hidden');
  document.getElementById('cancel-btn').disabled = false;
  document.getElementById('run-btn').disabled = false;
}

function switchMode(mode) {
  activeSourceMode = mode;
  document.getElementById('tab-file').classList.toggle('active', mode === 'file');
  document.getElementById('tab-url').classList.toggle('active', mode === 'url');
  document.getElementById('pane-file').classList.toggle('hidden', mode !== 'file');
  document.getElementById('pane-url').classList.toggle('hidden', mode !== 'url');
  document.getElementById('est-btn').classList.toggle('hidden', mode !== 'url');
}

const dropzone = document.getElementById('dropzone');
const fileInput = document.getElementById('file-input');
dropzone.addEventListener('click', () => fileInput.click());
fileInput.addEventListener('change', () => {
  if (fileInput.files.length) {
    selectedFile = fileInput.files[0];
    document.getElementById('file-label').innerHTML = `Selected: <strong>${selectedFile.name}</strong> (${(selectedFile.size/1048576).toFixed(1)} MB)`;
  }
});
dropzone.addEventListener('dragover', e => { e.preventDefault(); dropzone.classList.add('dragover'); });
dropzone.addEventListener('dragleave', () => dropzone.classList.remove('dragover'));
dropzone.addEventListener('drop', e => {
  e.preventDefault();
  dropzone.classList.remove('dragover');
  if (e.dataTransfer.files.length) {
    selectedFile = e.dataTransfer.files[0];
    document.getElementById('file-label').innerHTML = `Selected: <strong>${selectedFile.name}</strong> (${(selectedFile.size/1048576).toFixed(1)} MB)`;
  }
});

async function estimateUrl() {
  const url = document.getElementById('url-input').value.trim();
  if (!url) return alert('Enter a video URL first.');
  const card = document.getElementById('estimate-card');
  card.classList.remove('hidden');
  card.innerHTML = 'Probing remote video metadata...';
  try {
    const resp = await fetch('/api/estimate', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({
        url,
        proxy: document.getElementById('proxy-input').value.trim() || null,
        preset: document.getElementById('preset').value,
        token_budget: document.getElementById('token_budget').value.trim() || null,
        target_model: document.getElementById('target').value,
        start: document.getElementById('start').value.trim() || null,
        end: document.getElementById('end').value.trim() || null,
      })
    });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.error || 'Estimate failed');
    const s = data.token_stats;
    card.innerHTML = `<strong>${data.video_name}</strong> (${data.duration_hms}) — Original Gemini High: <b>${s.original_video_tokens_standard.toLocaleString()}</b> tok → Est. TokenCut: <b style="color:var(--green)">${s.compressed_total_gemini.toLocaleString()}</b> tok (<b>${s.compression_ratio_standard}×</b>, ${s.savings_percent_standard}% saved)`;
  } catch (err) {
    card.innerHTML = `<span style="color:var(--red)">${err.message}</span>`;
  }
}

async function startCompression() {
  const fd = new FormData();
  if (activeSourceMode === 'file') {
    if (!selectedFile) return alert('Please select a video file.');
    fd.append('file', selectedFile);
  } else {
    const url = document.getElementById('url-input').value.trim();
    if (!url) return alert('Please enter a video URL.');
    fd.append('url', url);
    fd.append('proxy', document.getElementById('proxy-input').value.trim());
  }
  fd.append('preset', document.getElementById('preset').value);
  fd.append('mode', document.getElementById('mode').value);
  fd.append('target_model', document.getElementById('target').value);
  fd.append('token_budget', document.getElementById('token_budget').value.trim());
  fd.append('start', document.getElementById('start').value.trim());
  fd.append('end', document.getElementById('end').value.trim());
  fd.append('whisper_model', document.getElementById('whisper_model').value);
  fd.append('language', document.getElementById('language').value.trim());
  fd.append('whisper_device', document.getElementById('whisper_device').value);
  fd.append('ignore_webcam', document.getElementById('ignore_webcam').checked ? 'true' : 'false');
  fd.append('ocr_enhance', document.getElementById('ocr_enhance').checked ? 'true' : 'false');
  fd.append('extract_ocr', document.getElementById('extract_ocr').checked ? 'true' : 'false');
  fd.append('no_audio', document.getElementById('no_audio').checked ? 'true' : 'false');

  stopPolling();
  document.getElementById('run-btn').disabled = true;
  document.getElementById('results-card').classList.add('hidden');
  document.getElementById('progress-wrap').style.display = 'block';
  document.getElementById('bar-fill').style.width = '5%';
  document.getElementById('status-line').textContent = 'Uploading & starting compression...';
  jobStartedAt = Date.now();

  try {
    const resp = await fetch('/api/jobs', { method: 'POST', body: fd });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.error || 'Failed to queue job');
    activeJobId = data.job_id;
    document.getElementById('cancel-btn').classList.remove('hidden');
    pollTimer = setInterval(() => pollJob(data.job_id), 1000);
  } catch (err) {
    document.getElementById('status-line').innerHTML = `<span style="color:var(--red)">${err.message}</span>`;
    stopPolling();
  }
}

async function cancelCurrentJob() {
  if (!activeJobId) return;
  const btn = document.getElementById('cancel-btn');
  btn.disabled = true;
  document.getElementById('status-line').textContent = 'Cancelling job...';
  try {
    await fetch(`/api/jobs/${activeJobId}/cancel`, { method: 'POST' });
  } catch (_) {}
}

async function pollJob(jobId) {
  try {
    const resp = await fetch(`/api/jobs/${jobId}`);
    if (resp.status === 404) {
      stopPolling();
      document.getElementById('status-line').innerHTML = '<span style="color:var(--red)">Session expired (server restarted). Please run again.</span>';
      return;
    }
    const job = await resp.json();
    if (!resp.ok) {
      stopPolling();
      document.getElementById('status-line').innerHTML = `<span style="color:var(--red)">Error: ${job.error || resp.status}</span>`;
      return;
    }

    const elapsed = formatElapsed(Date.now() - jobStartedAt);
    document.getElementById('bar-fill').style.width = `${job.progress || 0}%`;
    document.getElementById('status-line').textContent = `${job.stage || ''}: ${job.message || ''} • ${elapsed} elapsed`;

    if (job.status === 'done') {
      stopPolling();
      renderResults(jobId, job);
    } else if (job.status === 'cancelled') {
      stopPolling();
      document.getElementById('status-line').textContent = `Cancelled (${elapsed} elapsed)`;
    } else if (job.status === 'error') {
      stopPolling();
      document.getElementById('status-line').innerHTML = `<span style="color:var(--red)">Error: ${job.error}</span>`;
    }
  } catch (err) {
    stopPolling();
    document.getElementById('status-line').innerHTML = `<span style="color:var(--red)">Connection lost: ${err.message}</span>`;
  }
}

function renderResults(jobId, job) {
  const r = job.result;
  const s = r.token_stats;
  const savedUsd = Math.max(0, s.estimated_cost_original_usd - s.estimated_cost_compressed_usd).toFixed(4);
  document.getElementById('metrics').innerHTML = `
    <div class="metric"><div class="k">Compression (Gemini High)</div><div class="v">${s.compression_ratio_standard}×</div><div class="sub">${s.savings_percent_standard}% tokens saved</div></div>
    <div class="metric"><div class="k">Gemini Tokens</div><div class="v">${s.compressed_total_gemini.toLocaleString()}</div><div class="sub">was ${s.original_video_tokens_standard.toLocaleString()}</div></div>
    <div class="metric"><div class="k">Claude / GPT-4o</div><div class="v">${s.compressed_total_claude.toLocaleString()}</div><div class="sub">GPT-4o: ${s.compressed_total_openai.toLocaleString()} tok</div></div>
    <div class="metric"><div class="k">Keyframes & Cost</div><div class="v">${r.keyframes_count} → ${r.grids_count} grids</div><div class="sub">Est. saved: $${savedUsd} (${r.elapsed_sec}s)</div></div>
  `;

  const dls = [];
  if (r.has_pdf) dls.push(`<a class="dl-btn" href="/api/jobs/${jobId}/download/pdf">Download AI PDF</a>`);
  if (r.has_mp4) dls.push(`<a class="dl-btn" href="/api/jobs/${jobId}/download/mp4">Download 1-FPS MP4</a>`);
  dls.push(`<a class="dl-btn" href="/api/jobs/${jobId}/download/zip">Download Full ZIP</a>`);
  document.getElementById('downloads').innerHTML = dls.join('');

  document.getElementById('gallery').innerHTML = (job.grid_urls || []).map(
    u => `<img src="${u}" onclick="openLightbox('${u}')" alt="Contact sheet" />`
  ).join('');

  if (job.transcript_preview) {
    document.getElementById('transcript-box').classList.remove('hidden');
    document.getElementById('transcript-pre').textContent = job.transcript_preview;
  } else {
    document.getElementById('transcript-box').classList.add('hidden');
  }
  if (job.ocr_preview) {
    document.getElementById('ocr-box').classList.remove('hidden');
    document.getElementById('ocr-pre').textContent = job.ocr_preview;
  } else {
    document.getElementById('ocr-box').classList.add('hidden');
  }
  document.getElementById('results-card').classList.remove('hidden');
}

function openLightbox(src) {
  document.getElementById('lightbox-img').src = src;
  document.getElementById('lightbox').style.display = 'flex';
}
</script>
</body>
</html>
"""


_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def _strip_ansi(text: str) -> str:
    return _ANSI_RE.sub("", text)


def _parse_bool(val: Any, default: bool = False) -> bool:
    if val is None:
        return default
    return str(val).strip().lower() in ("1", "true", "yes", "on")


def _build_bundle_zip(job_dir: Path, result: CompressionResult) -> Path:
    zip_path = job_dir / "tokencut_bundle.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file_path in sorted(result.output_dir.rglob("*")):
            if file_path.is_file() and file_path != zip_path and not file_path.name.startswith("input_"):
                zf.write(file_path, arcname=file_path.relative_to(result.output_dir))
    return zip_path


def create_web_app(work_dir: Path | None = None) -> Any:
    """Create the Starlette web application for TokenCut Studio."""
    try:
        from starlette.applications import Starlette
        from starlette.requests import Request
        from starlette.responses import FileResponse, HTMLResponse, JSONResponse
        from starlette.routing import Route
    except ImportError as exc:
        raise ImportError(
            "Web UI dependencies are not installed. Install with `pip install tokencut[ui]` "
            "or `pip install tokencut[all]`."
        ) from exc

    root_dir = Path(work_dir).resolve() if work_dir else (Path(tempfile.gettempdir()) / "tokencut_web").resolve()
    root_dir.mkdir(parents=True, exist_ok=True)

    jobs: dict[str, dict[str, Any]] = {}
    lock = threading.Lock()

    def _valid_job_id(job_id: str) -> bool:
        return bool(_JOB_ID_RE.fullmatch(job_id))

    async def index(request: Request) -> HTMLResponse:
        return HTMLResponse(_HTML_PAGE)

    async def api_presets(request: Request) -> JSONResponse:
        payload = {
            name.value: {"description": PRESET_DESCRIPTIONS[name], **PRESETS[name]}
            for name in PresetName
        }
        return JSONResponse(payload)

    async def api_estimate(request: Request) -> JSONResponse:
        try:
            body = await request.json()
            url = str(body.get("url") or "").strip()
            if not is_url(url):
                return JSONResponse({"error": "Provide a valid http(s) URL."}, status_code=400)
            preset = PresetName(str(body.get("preset") or "balanced").lower())
            target = TargetModel(str(body.get("target_model") or "gemini").lower())
            budget_raw = body.get("token_budget")
            start_raw = body.get("start")
            end_raw = body.get("end")
            proxy_raw = str(body.get("proxy") or "").strip() or None
            cfg = CompressionConfig.from_preset(
                preset=preset,
                token_budget=parse_token_budget(budget_raw) if budget_raw else None,
                target_model=target,
                start_sec=parse_timestamp(start_raw) if start_raw else None,
                end_sec=parse_timestamp(end_raw) if end_raw else None,
                language=body.get("language") or None,
                proxy=proxy_raw,
            )
            info = probe_remote_video(url, proxy=proxy_raw)
            est = estimate_dry_run(info, cfg)
            return JSONResponse(
                {
                    "video_name": info.path.name,
                    "duration_hms": format_timestamp(est["duration_sec"]),
                    "estimated_keyframes": est["estimated_keyframes"],
                    "estimated_grids": est["estimated_grids"],
                    "token_stats": est["token_stats"].model_dump(mode="json"),
                }
            )
        except Exception as exc:
            return JSONResponse({"error": _strip_ansi(str(exc))}, status_code=400)

    async def api_create_job(request: Request) -> JSONResponse:
        job_id = uuid.uuid4().hex[:12]
        job_dir = root_dir / job_id
        out_dir = job_dir / "out"
        job_dir.mkdir(parents=True, exist_ok=True)

        try:
            form = await request.form()
            preset = PresetName(str(form.get("preset") or "balanced").lower())
            mode = OutputMode(str(form.get("mode") or "all").lower())
            target = TargetModel(str(form.get("target_model") or "gemini").lower())
            budget_raw = str(form.get("token_budget") or "").strip()
            start_raw = str(form.get("start") or "").strip()
            end_raw = str(form.get("end") or "").strip()

            proxy_raw = str(form.get("proxy") or "").strip() or None
            whisper_model_raw = str(form.get("whisper_model") or "base").strip().lower()
            whisper_model = whisper_model_raw if whisper_model_raw in _ALLOWED_WHISPER_MODELS else "base"
            whisper_device_raw = str(form.get("whisper_device") or "auto").strip().lower()
            whisper_device = whisper_device_raw if whisper_device_raw in _ALLOWED_WHISPER_DEVICES else "auto"
            language_raw = str(form.get("language") or "").strip() or None

            cfg = CompressionConfig.from_preset(
                preset=preset,
                mode=mode,
                target_model=target,
                token_budget=parse_token_budget(budget_raw) if budget_raw else None,
                start_sec=parse_timestamp(start_raw) if start_raw else None,
                end_sec=parse_timestamp(end_raw) if end_raw else None,
                ignore_webcam=_parse_bool(form.get("ignore_webcam"), True),
                ocr_enhance=_parse_bool(form.get("ocr_enhance"), False),
                extract_ocr=_parse_bool(form.get("extract_ocr"), False),
                proxy=proxy_raw,
                whisper_model=whisper_model,
                whisper_device=whisper_device,
                language=language_raw,
                transcribe=not _parse_bool(form.get("no_audio"), False),
            )

            upload = form.get("file")
            url_str = str(form.get("url") or "").strip()

            if upload is not None and hasattr(upload, "file") and getattr(upload, "filename", ""):
                safe_name = Path(str(upload.filename)).name or "video.mp4"
                input_path = job_dir / f"input_{safe_name}"
                with input_path.open("wb") as out_f:
                    shutil.copyfileobj(upload.file, out_f)
                await upload.close()
                source: Path | str = input_path
            elif is_url(url_str):
                source = url_str
            else:
                shutil.rmtree(job_dir, ignore_errors=True)
                return JSONResponse({"error": "Upload a video file or provide a valid URL."}, status_code=400)
        except Exception as exc:
            shutil.rmtree(job_dir, ignore_errors=True)
            return JSONResponse({"error": _strip_ansi(str(exc))}, status_code=400)

        cancel_event = threading.Event()
        with lock:
            jobs[job_id] = {
                "status": "running",
                "stage": "starting",
                "progress": 2,
                "message": "Starting pipeline",
                "job_dir": job_dir,
                "cancel_event": cancel_event,
                "result": None,
                "error": None,
            }

        stage_weights = {
            "download": (0, 22),
            "probe": (22, 27),
            "transcribe": (27, 50),
            "sample": (50, 78),
            "ocr": (78, 88),
            "compose": (88, 100),
        }

        def _worker() -> None:
            def _cb(stage: str, frac: float, msg: str) -> None:
                s0, s1 = stage_weights.get(stage, (0, 100))
                pct = int(round(s0 + (s1 - s0) * max(0.0, min(1.0, frac))))
                with lock:
                    if job_id in jobs:
                        jobs[job_id]["stage"] = stage
                        jobs[job_id]["progress"] = pct
                        jobs[job_id]["message"] = msg

            try:
                res = compress_video(
                    source,
                    output_dir=out_dir,
                    config=cfg,
                    progress_cb=_cb,
                    cancel_check=cancel_event.is_set,
                )
                transcript_preview = (
                    res.transcript_path.read_text(encoding="utf-8")[:4000]
                    if res.transcript_path and res.transcript_path.is_file()
                    else ""
                )
                ocr_preview = ""
                if res.prompt_path and res.prompt_path.is_file():
                    prompt_txt = res.prompt_path.read_text(encoding="utf-8")
                    if "## On-Screen Text (OCR)" in prompt_txt:
                        ocr_preview = prompt_txt.split("## On-Screen Text (OCR)", 1)[1][:4000]
                with lock:
                    jobs[job_id]["status"] = "done"
                    jobs[job_id]["progress"] = 100
                    jobs[job_id]["message"] = "Completed"
                    jobs[job_id]["result"] = res
                    jobs[job_id]["transcript_preview"] = transcript_preview
                    jobs[job_id]["ocr_preview"] = ocr_preview
            except JobCancelledError:
                with lock:
                    jobs[job_id]["status"] = "cancelled"
                    jobs[job_id]["message"] = "Cancelled by user"
            except Exception as exc:
                with lock:
                    jobs[job_id]["status"] = "error"
                    jobs[job_id]["error"] = _strip_ansi(str(exc))

        thread = threading.Thread(target=_worker, daemon=True)
        thread.start()
        return JSONResponse({"job_id": job_id}, status_code=202)

    async def api_cancel_job(request: Request) -> JSONResponse:
        job_id = request.path_params["job_id"]
        if not _valid_job_id(job_id):
            return JSONResponse({"error": "Invalid job id"}, status_code=400)
        with lock:
            job = jobs.get(job_id)
            if job is None:
                return JSONResponse({"error": "Job not found"}, status_code=404)
            if job["status"] == "running":
                job["cancel_event"].set()
                job["message"] = "Cancelling..."
                return JSONResponse({"status": "cancelling"})
            return JSONResponse({"status": job["status"]})

    async def api_get_job(request: Request) -> JSONResponse:
        job_id = request.path_params["job_id"]
        if not _valid_job_id(job_id):
            return JSONResponse({"error": "Invalid job id"}, status_code=400)
        with lock:
            job = jobs.get(job_id)
            if job is None:
                return JSONResponse({"error": "Job not found"}, status_code=404)
            snapshot = dict(job)

        payload: dict[str, Any] = {
            "status": snapshot["status"],
            "stage": snapshot["stage"],
            "progress": snapshot["progress"],
            "message": snapshot["message"],
            "error": snapshot["error"],
        }
        res: CompressionResult | None = snapshot.get("result")
        if res is not None:
            payload["result"] = {
                "video_name": res.video_name,
                "duration_sec": res.duration_sec,
                "keyframes_count": res.keyframes_count,
                "grids_count": res.grids_count,
                "elapsed_sec": res.elapsed_sec,
                "has_pdf": bool(res.pdf_path and res.pdf_path.is_file()),
                "has_mp4": bool(res.mp4_path and res.mp4_path.is_file()),
                "token_stats": res.token_stats.model_dump(mode="json"),
            }
            payload["grid_urls"] = [f"/api/jobs/{job_id}/grid/{p.name}" for p in res.grid_paths]
            payload["transcript_preview"] = snapshot.get("transcript_preview", "")
            payload["ocr_preview"] = snapshot.get("ocr_preview", "")
        return JSONResponse(payload)

    async def api_get_grid(request: Request) -> Any:
        job_id = request.path_params["job_id"]
        filename = request.path_params["filename"]
        if not _valid_job_id(job_id) or Path(filename).name != filename or not filename.lower().endswith(".jpg"):
            return JSONResponse({"error": "Invalid path"}, status_code=400)
        with lock:
            job = jobs.get(job_id)
        if job is None or job.get("result") is None:
            return JSONResponse({"error": "Not found"}, status_code=404)
        res: CompressionResult = job["result"]
        grids_dir = (res.output_dir / "grids").resolve()
        candidate = (grids_dir / filename).resolve()
        if candidate.parent != grids_dir or not candidate.is_file():
            return JSONResponse({"error": "Grid not found"}, status_code=404)
        return FileResponse(candidate, media_type="image/jpeg")

    async def api_download(request: Request) -> Any:
        job_id = request.path_params["job_id"]
        kind = request.path_params["kind"]
        if not _valid_job_id(job_id) or kind not in ("pdf", "mp4", "zip"):
            return JSONResponse({"error": "Invalid request"}, status_code=400)
        with lock:
            job = jobs.get(job_id)
        if job is None or job.get("result") is None:
            return JSONResponse({"error": "Job not ready"}, status_code=404)
        res: CompressionResult = job["result"]
        if kind == "pdf":
            if not res.pdf_path or not res.pdf_path.is_file():
                return JSONResponse({"error": "PDF not generated for this mode"}, status_code=404)
            return FileResponse(res.pdf_path, media_type="application/pdf", filename=res.pdf_path.name)
        if kind == "mp4":
            if not res.mp4_path or not res.mp4_path.is_file():
                return JSONResponse({"error": "MP4 not generated for this mode"}, status_code=404)
            return FileResponse(res.mp4_path, media_type="video/mp4", filename=res.mp4_path.name)
        zip_path = _build_bundle_zip(job["job_dir"], res)
        return FileResponse(zip_path, media_type="application/zip", filename=f"{Path(res.video_name).stem}_tokencut.zip")

    routes = [
        Route("/", index, methods=["GET"]),
        Route("/api/presets", api_presets, methods=["GET"]),
        Route("/api/estimate", api_estimate, methods=["POST"]),
        Route("/api/jobs", api_create_job, methods=["POST"]),
        Route("/api/jobs/{job_id}", api_get_job, methods=["GET"]),
        Route("/api/jobs/{job_id}/cancel", api_cancel_job, methods=["POST"]),
        Route("/api/jobs/{job_id}/grid/{filename}", api_get_grid, methods=["GET"]),
        Route("/api/jobs/{job_id}/download/{kind}", api_download, methods=["GET"]),
    ]
    return Starlette(routes=routes)


def run_web_ui(host: str = "127.0.0.1", port: int = 8765, open_browser: bool = True) -> None:
    """Launch the local TokenCut Studio Web UI with Uvicorn."""
    try:
        import uvicorn
    except ImportError as exc:
        raise ImportError(
            "Web UI dependencies are not installed. Install with `pip install tokencut[ui]` "
            "or `pip install tokencut[all]`."
        ) from exc

    app = create_web_app()
    print(f"TokenCut Studio running at http://{host}:{port} (Ctrl+C to stop)")
    if open_browser:
        threading.Timer(0.8, lambda: webbrowser.open(f"http://{host}:{port}")).start()
    uvicorn.run(app, host=host, port=port, access_log=False)
