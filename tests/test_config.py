"""Config precedence: CLI > env > defaults."""

from __future__ import annotations

import pytest

from manuo.config import load_config, parse_script
from manuo.types import ChineseScript, InputKind, Mode


def test_env_values_are_case_insensitive(monkeypatch):
    monkeypatch.setenv("MANUO_MODE", "Streaming")
    monkeypatch.setenv("MANUO_INPUT", "SYSTEM")
    cfg = load_config()
    assert cfg.mode is Mode.STREAMING
    assert cfg.input is InputKind.SYSTEM


def test_cli_overrides_bad_env_without_parsing_it(monkeypatch):
    monkeypatch.setenv("MANUO_MODE", "bogus")
    monkeypatch.setenv("MANUO_INPUT", "bogus")
    cfg = load_config(
        mode="batch",
        input_kind="mic",
    )
    assert cfg.mode is Mode.BATCH
    assert cfg.input is InputKind.MIC


def test_bad_env_value_raises_value_error(monkeypatch):
    monkeypatch.setenv("MANUO_MODE", "bogus")
    with pytest.raises(ValueError):
        load_config()


def test_env_model_id_applies_to_env_model(monkeypatch):
    monkeypatch.setenv("MANUO_MODEL", "qwen")
    monkeypatch.setenv("MANUO_MODEL_ID", "Qwen/Qwen3-ASR-0.6B")
    assert load_config().model_id == "Qwen/Qwen3-ASR-0.6B"
    assert load_config(model="qwen").model_id == (
        "Qwen/Qwen3-ASR-0.6B"
    )


def test_env_model_id_ignored_for_other_cli_model(monkeypatch):
    # Meant for the default model (whisper), not for --model qwen
    monkeypatch.setenv("MANUO_MODEL_ID", "large-v3-turbo")
    cfg = load_config(model="qwen")
    assert cfg.model_id == "Qwen/Qwen3-ASR-1.7B"
    cfg = load_config(model="whisper")
    assert cfg.model_id == "large-v3-turbo"


def test_cli_model_id_wins(monkeypatch):
    monkeypatch.setenv("MANUO_MODEL_ID", "env-id")
    cfg = load_config(
        model="whisper",
        model_id="small",
    )
    assert cfg.model_id == "small"


def test_empty_env_falls_back_to_default(monkeypatch):
    monkeypatch.setenv("MANUO_DEVICE", "")
    monkeypatch.setenv("MANUO_LANGUAGE", "")
    cfg = load_config()
    assert cfg.device == "cuda:0"
    assert cfg.language == "zh"


def test_device_and_language_precedence(monkeypatch):
    monkeypatch.setenv("MANUO_DEVICE", "cpu")
    monkeypatch.setenv("MANUO_LANGUAGE", "en")
    assert load_config().device == "cpu"
    cfg = load_config(
        device="cuda:1",
        language="ja",
    )
    assert cfg.device == "cuda:1"
    assert cfg.language == "ja"


def test_legacy_mouse_button_env(monkeypatch):
    monkeypatch.setenv("MANUO_MOUSE_BUTTON", "button9")
    assert load_config().hotkey.shift is True
    monkeypatch.setenv("MANUO_REQUIRE_SHIFT", "0")
    hotkey = load_config().hotkey
    assert hotkey.button == "button9"
    assert hotkey.shift is False


def test_hotkey_env_beats_legacy_env(monkeypatch):
    monkeypatch.setenv("MANUO_MOUSE_BUTTON", "button9")
    monkeypatch.setenv("MANUO_HOTKEY", "ctrl+button8")
    hotkey = load_config().hotkey
    assert hotkey.button == "button8"
    assert hotkey.ctrl is True
    assert load_config(hotkey="button9").hotkey.ctrl is False


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("off", False), ("YES", True), ("0", False), ("1", True)],
)
def test_suppress_hotkey_env(
    monkeypatch,
    raw,
    expected,
):
    monkeypatch.setenv("MANUO_SUPPRESS_HOTKEY", raw)
    assert load_config().suppress_hotkey is expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Simplified", ChineseScript.SIMPLIFIED),
        (" 简体 ", ChineseScript.SIMPLIFIED),
        ("HANT", ChineseScript.TRADITIONAL),
        ("繁體", ChineseScript.TRADITIONAL),
    ],
)
def test_parse_script_aliases(
    raw,
    expected,
):
    assert parse_script(raw) is expected


def test_parse_script_rejects_unknown():
    with pytest.raises(ValueError, match="Unknown script"):
        parse_script("klingon")


def test_cli_switches_beat_env(monkeypatch):
    from manuo.cli import build_parser

    monkeypatch.setenv("MANUO_BEEP", "1")
    monkeypatch.setenv("MANUO_HISTORY", "1")
    monkeypatch.setenv("MANUO_LLM_URL", "http://x/v1")
    args = build_parser().parse_args(
        [
            "--beep",
            "off",
            "--history",
            "off",
            "--hallucination-filter",
            "off",
            "--llm-url",
            "off",
        ]
    )
    cfg = load_config(
        beep=args.beep,
        history=args.history,
        postcheck=vars(args),
    )
    assert cfg.beep is False
    assert cfg.history is False
    assert cfg.postcheck.hallucination_filter is False
    assert cfg.postcheck.llm_url is None
    with pytest.raises(SystemExit):
        build_parser().parse_args(["--beep", "maybe"])


def test_postcheck_env_values_are_lowercased_and_checked(monkeypatch):
    monkeypatch.setenv("MANUO_CONFIDENCE", "Refuse")
    monkeypatch.setenv("MANUO_TRAILING_PUNCT", "STRIP")
    cfg = load_config().postcheck
    assert cfg.confidence == "refuse"
    assert cfg.trailing_punct == "strip"
    monkeypatch.setenv("MANUO_CONFIDENCE", "maybe")
    with pytest.raises(ValueError, match="maybe"):
        load_config()
