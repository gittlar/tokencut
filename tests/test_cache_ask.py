"""Tests for local compression cache and zero-SDK multimodal `tokencut ask`."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from typer.testing import CliRunner

from tokencut import ask as ask_mod
from tokencut.ask import AskProvider, ask_video
from tokencut.cache import build_cache_key, clear_cache, compress_video_cached, list_cache_entries
from tokencut.cli import app
from tokencut.config import CompressionConfig, PresetName

runner = CliRunner()


def test_cache_key_and_cached_compression(
    synthetic_lecture_bundle: tuple[Path, Path],
    monkeypatch: Any,
    tmp_path: Path,
) -> None:
    video_path, srt_path = synthetic_lecture_bundle
    cache_root = tmp_path / "cache"
    monkeypatch.setenv("TOKENCUT_CACHE_DIR", str(cache_root))

    cfg1 = CompressionConfig.from_preset(PresetName.LECTURE, subtitles_path=srt_path)
    cfg2 = CompressionConfig.from_preset(PresetName.CODING, subtitles_path=srt_path)
    assert build_cache_key(video_path, cfg1) != build_cache_key(video_path, cfg2)

    res1, hit1 = compress_video_cached(video_path, config=cfg1)
    assert hit1 is False
    assert res1.manifest_path.is_file()

    res2, hit2 = compress_video_cached(video_path, config=cfg1)
    assert hit2 is True
    assert res2.output_dir == res1.output_dir

    entries = list_cache_entries()
    assert len(entries) == 1
    assert entries[0]["video_name"] == "lecture_60s.mp4"

    cli_list = runner.invoke(app, ["cache", "list"])
    assert cli_list.exit_code == 0
    assert "lecture_60s.mp4" in cli_list.stdout

    cli_clear = runner.invoke(app, ["cache", "clear"])
    assert cli_clear.exit_code == 0
    assert clear_cache() == 0
    assert list_cache_entries() == []


def test_ask_video_all_providers_mocked(
    synthetic_lecture_bundle: tuple[Path, Path],
    monkeypatch: Any,
    tmp_path: Path,
) -> None:
    video_path, srt_path = synthetic_lecture_bundle
    cache_root = tmp_path / "ask_cache"
    cfg = CompressionConfig.from_preset(PresetName.LECTURE, subtitles_path=srt_path)

    monkeypatch.setenv("GEMINI_API_KEY", "fake-gem")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "fake-ant")
    monkeypatch.setenv("OPENAI_API_KEY", "fake-oai")

    calls: list[tuple[str, dict[str, Any]]] = []

    def _fake_post(url: str, payload: dict[str, Any], headers: dict[str, str], timeout: float = 180.0) -> dict[str, Any]:
        calls.append((url, payload))
        if "generativelanguage.googleapis.com" in url:
            return {
                "candidates": [{"content": {"parts": [{"text": "Gemini says: Slide 2 is Architecture."}]}}],
                "usageMetadata": {"promptTokenCount": 700, "candidatesTokenCount": 12},
            }
        if "api.anthropic.com" in url:
            return {
                "content": [{"type": "text", "text": "Claude says: Slide 2 is Architecture."}],
                "usage": {"input_tokens": 1200, "output_tokens": 11},
            }
        return {
            "choices": [{"message": {"content": "OpenAI says: Slide 2 is Architecture."}}],
            "usage": {"prompt_tokens": 950, "completion_tokens": 10},
        }

    monkeypatch.setattr(ask_mod, "_http_post_json", _fake_post)

    # First ask: cache miss (Gemini)
    resp_gem = ask_video(
        video_path,
        "What is on slide 2?",
        provider=AskProvider.GEMINI,
        config=cfg,
        cache_root=cache_root,
    )
    assert resp_gem.cache_hit is False
    assert resp_gem.provider == "gemini"
    assert resp_gem.prompt_tokens == 700
    assert "Architecture" in resp_gem.answer

    # Second ask on same video/config: cache HIT (Claude)
    resp_ant = ask_video(
        video_path,
        "What is on slide 2?",
        provider=AskProvider.CLAUDE,
        config=cfg,
        cache_root=cache_root,
    )
    assert resp_ant.cache_hit is True
    assert resp_ant.provider == "claude"
    assert resp_ant.prompt_tokens == 1200
    assert "Claude says" in resp_ant.answer

    # Third ask: cache HIT (OpenAI)
    resp_oai = ask_video(
        video_path,
        "What is on slide 2?",
        provider=AskProvider.OPENAI,
        config=cfg,
        cache_root=cache_root,
    )
    assert resp_oai.cache_hit is True
    assert resp_oai.provider == "openai"
    assert resp_oai.prompt_tokens == 950
    assert len(calls) == 3


def test_cli_ask_command(
    synthetic_lecture_bundle: tuple[Path, Path],
    monkeypatch: Any,
    tmp_path: Path,
) -> None:
    video_path, srt_path = synthetic_lecture_bundle
    monkeypatch.setenv("TOKENCUT_CACHE_DIR", str(tmp_path / "cli_ask_cache"))
    monkeypatch.setenv("GEMINI_API_KEY", "fake-gem")
    monkeypatch.setattr(
        ask_mod,
        "_http_post_json",
        lambda url, payload, headers, timeout=180.0: {
            "candidates": [{"content": {"parts": [{"text": "Tests passed at 00:00:42."}]}}],
            "usageMetadata": {"promptTokenCount": 520, "candidatesTokenCount": 9},
        },
    )

    res = runner.invoke(
        app,
        [
            "ask",
            str(video_path),
            "When did tests pass?",
            "--provider",
            "gemini",
            "--preset",
            "lecture",
            "--subtitles",
            str(srt_path),
        ],
    )
    assert res.exit_code == 0, res.stdout
    assert "Tests passed at 00:00:42" in res.stdout
