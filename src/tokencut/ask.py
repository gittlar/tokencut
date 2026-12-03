"""Zero-SDK multimodal Q&A (`tokencut ask`) for Gemini, Claude, and OpenAI."""

from __future__ import annotations

import base64
import json
import os
import urllib.error
import urllib.request
from enum import Enum
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from tokencut.cache import compress_video_cached
from tokencut.config import CompressionConfig, OutputMode
from tokencut.pipeline import CompressionResult, ProgressCallback


class AskProvider(str, Enum):
    """Supported LLM providers for `tokencut ask`."""

    AUTO = "auto"
    GEMINI = "gemini"
    CLAUDE = "claude"
    OPENAI = "openai"


DEFAULT_MODELS: dict[str, str] = {
    "gemini": "gemini-2.5-flash",
    "claude": "claude-sonnet-4-5",
    "openai": "gpt-4o-mini",
}

_PROVIDER_ENV_VARS: dict[str, str] = {
    "gemini": "GEMINI_API_KEY",
    "claude": "ANTHROPIC_API_KEY",
    "openai": "OPENAI_API_KEY",
}


class AskResponse(BaseModel):
    """Response from `ask_video`."""

    answer: str
    provider: str
    model: str
    prompt_tokens: int | None = None
    output_tokens: int | None = None
    cache_hit: bool = False
    compression_result: CompressionResult


def resolve_provider(provider: AskProvider, model: str | None = None) -> tuple[str, str, str]:
    """Resolve `(provider_name, api_key, model_name)` from requested provider and environment."""
    if provider == AskProvider.AUTO:
        for candidate in ("gemini", "claude", "openai"):
            env_name = _PROVIDER_ENV_VARS[candidate]
            key = os.environ.get(env_name, "").strip()
            if key:
                return candidate, key, model or DEFAULT_MODELS[candidate]
        raise RuntimeError(
            "No API key found in environment. Set one of GEMINI_API_KEY, ANTHROPIC_API_KEY, or OPENAI_API_KEY."
        )

    prov_name = provider.value
    env_name = _PROVIDER_ENV_VARS[prov_name]
    key = os.environ.get(env_name, "").strip()
    if not key:
        raise RuntimeError(f"Missing API key for {prov_name}: set `{env_name}` in your environment.")
    return prov_name, key, model or DEFAULT_MODELS[prov_name]


def _http_post_json(
    url: str,
    payload: dict[str, Any],
    headers: dict[str, str],
    timeout: float = 180.0,
) -> dict[str, Any]:
    """Perform a JSON HTTP POST using stdlib `urllib.request`."""
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json", **headers},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
            return json.loads(raw)
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")[:500]
        raise RuntimeError(f"API request failed ({exc.code}): {body}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Network error calling API: {exc.reason}") from exc


def _encode_grid_b64(path: Path) -> str:
    return base64.b64encode(Path(path).read_bytes()).decode("ascii")


def _call_gemini(
    api_key: str,
    model: str,
    prompt_text: str,
    grid_paths: list[Path],
) -> tuple[str, int | None, int | None]:
    parts: list[dict[str, Any]] = [
        {"inlineData": {"mimeType": "image/jpeg", "data": _encode_grid_b64(gp)}}
        for gp in grid_paths
    ]
    parts.append({"text": prompt_text})

    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
    resp = _http_post_json(url, {"contents": [{"parts": parts}]}, headers={})

    candidates = resp.get("candidates") or []
    if not candidates:
        raise RuntimeError(f"Gemini returned no candidates: {resp}")
    resp_parts = candidates[0].get("content", {}).get("parts", [])
    answer = "\n".join(p.get("text", "") for p in resp_parts if p.get("text")).strip()
    usage = resp.get("usageMetadata") or {}
    return answer, usage.get("promptTokenCount"), usage.get("candidatesTokenCount")


def _call_claude(
    api_key: str,
    model: str,
    prompt_text: str,
    grid_paths: list[Path],
) -> tuple[str, int | None, int | None]:
    content: list[dict[str, Any]] = [
        {
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": "image/jpeg",
                "data": _encode_grid_b64(gp),
            },
        }
        for gp in grid_paths
    ]
    content.append({"type": "text", "text": prompt_text})

    resp = _http_post_json(
        "https://api.anthropic.com/v1/messages",
        {
            "model": model,
            "max_tokens": 4096,
            "messages": [{"role": "user", "content": content}],
        },
        headers={
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
        },
    )
    blocks = resp.get("content") or []
    answer = "\n".join(b.get("text", "") for b in blocks if b.get("type") == "text").strip()
    usage = resp.get("usage") or {}
    return answer, usage.get("input_tokens"), usage.get("output_tokens")


def _call_openai(
    api_key: str,
    model: str,
    prompt_text: str,
    grid_paths: list[Path],
) -> tuple[str, int | None, int | None]:
    content: list[dict[str, Any]] = [
        {
            "type": "image_url",
            "image_url": {"url": f"data:image/jpeg;base64,{_encode_grid_b64(gp)}", "detail": "high"},
        }
        for gp in grid_paths
    ]
    content.append({"type": "text", "text": prompt_text})

    resp = _http_post_json(
        "https://api.openai.com/v1/chat/completions",
        {
            "model": model,
            "messages": [{"role": "user", "content": content}],
        },
        headers={"Authorization": f"Bearer {api_key}"},
    )
    choices = resp.get("choices") or []
    if not choices:
        raise RuntimeError(f"OpenAI returned no choices: {resp}")
    answer = str(choices[0].get("message", {}).get("content", "")).strip()
    usage = resp.get("usage") or {}
    return answer, usage.get("prompt_tokens"), usage.get("completion_tokens")


def ask_video(
    source: str | Path,
    question: str,
    provider: AskProvider = AskProvider.AUTO,
    model: str | None = None,
    config: CompressionConfig | None = None,
    use_cache: bool = True,
    cache_root: Path | None = None,
    progress_cb: ProgressCallback | None = None,
) -> AskResponse:
    """Compress (or load cached) video bundle and ask a multimodal LLM question."""
    prov_name, api_key, model_name = resolve_provider(provider, model=model)

    effective_cfg = (config or CompressionConfig()).model_copy(deep=True)
    effective_cfg.mode = OutputMode.BUNDLE

    result, cache_hit = compress_video_cached(
        video_path=source,
        config=effective_cfg,
        cache_root=cache_root,
        use_cache=use_cache,
        progress_cb=progress_cb,
    )

    bundle_prompt = (
        result.prompt_path.read_text(encoding="utf-8")
        if result.prompt_path and result.prompt_path.is_file()
        else ""
    )
    full_prompt = f"{bundle_prompt}\n## User Question\n{question.strip()}\n"

    if progress_cb is not None:
        progress_cb("ask", 0.5, f"Querying {prov_name} ({model_name})")

    if prov_name == "gemini":
        answer, in_tok, out_tok = _call_gemini(api_key, model_name, full_prompt, result.grid_paths)
    elif prov_name == "claude":
        answer, in_tok, out_tok = _call_claude(api_key, model_name, full_prompt, result.grid_paths)
    else:
        answer, in_tok, out_tok = _call_openai(api_key, model_name, full_prompt, result.grid_paths)

    if progress_cb is not None:
        progress_cb("ask", 1.0, "Answered")

    return AskResponse(
        answer=answer,
        provider=prov_name,
        model=model_name,
        prompt_tokens=in_tok,
        output_tokens=out_tok,
        cache_hit=cache_hit,
        compression_result=result,
    )
