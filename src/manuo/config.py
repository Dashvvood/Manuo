"""Configuration: CLI > env > defaults."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from manuo.hotkey import HotkeySpec, parse_hotkey
from manuo.types import (
    ChineseScript,
    InputKind,
    Mode,
    ModelProvider,
    OutputKind,
)

DEFAULT_SAMPLE_RATE = 16000
DEFAULT_MODEL = "whisper"
DEFAULT_MODEL_ID = "large-v3"
DEFAULT_MODE = Mode.BATCH
DEFAULT_INPUT = InputKind.MIC
DEFAULT_DEVICE = "cuda:0"
DEFAULT_HOTKEY = "shift+button8"
DEFAULT_LANGUAGE = "zh"
DEFAULT_SCRIPT = ChineseScript.SIMPLIFIED
DEFAULT_PROVIDER = ModelProvider.HUGGINGFACE
DEFAULT_OUTPUT = OutputKind.PASTE

# Per-backend defaults when --model-id is omitted
_BACKEND_MODEL_IDS = {
    "whisper": "large-v3",
    "qwen": "Qwen/Qwen3-ASR-1.7B",
}

_SCRIPT_ALIASES = {
    "simplified": ChineseScript.SIMPLIFIED,
    "简体": ChineseScript.SIMPLIFIED,
    "简": ChineseScript.SIMPLIFIED,
    "hans": ChineseScript.SIMPLIFIED,
    "zh-cn": ChineseScript.SIMPLIFIED,
    "traditional": ChineseScript.TRADITIONAL,
    "繁体": ChineseScript.TRADITIONAL,
    "繁體": ChineseScript.TRADITIONAL,
    "繁": ChineseScript.TRADITIONAL,
    "hant": ChineseScript.TRADITIONAL,
    "zh-tw": ChineseScript.TRADITIONAL,
    "zh-hk": ChineseScript.TRADITIONAL,
}


def parse_script(value: str) -> ChineseScript:
    key = value.strip().lower()
    if key in _SCRIPT_ALIASES:
        return _SCRIPT_ALIASES[key]
    # CJK aliases are unchanged by lower()
    stripped = value.strip()
    if stripped in _SCRIPT_ALIASES:
        return _SCRIPT_ALIASES[stripped]
    known = "simplified, traditional (简体/繁体)"
    raise ValueError(
        f"Unknown script {value!r}. Expected: {known}"
    )


@dataclass
class Config:
    model: str = DEFAULT_MODEL
    mode: Mode = DEFAULT_MODE
    input: InputKind = DEFAULT_INPUT
    device: str = DEFAULT_DEVICE
    sample_rate: int = DEFAULT_SAMPLE_RATE
    language: str = DEFAULT_LANGUAGE
    script: ChineseScript = DEFAULT_SCRIPT
    provider: ModelProvider = DEFAULT_PROVIDER
    output: OutputKind = DEFAULT_OUTPUT
    hotkey: HotkeySpec = field(
        default_factory=lambda: parse_hotkey(DEFAULT_HOTKEY)
    )
    suppress_hotkey: bool = True
    model_id: str | None = None
    cache_dir: Path | None = None
    # Streaming mode: "final" pastes once on release, "incremental"
    # types each committed segment while you speak.
    stream_output: str = "final"


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def load_config(
    *,
    model: str | None = None,
    mode: str | None = None,
    input_kind: str | None = None,
    device: str | None = None,
    language: str | None = None,
    script: str | None = None,
    provider: str | None = None,
    output: str | None = None,
    hotkey: str | None = None,
    model_id: str | None = None,
    stream_output: str | None = None,
) -> Config:
    hotkey_raw = (
        hotkey
        or os.getenv("MANUO_HOTKEY")
        or DEFAULT_HOTKEY
    )
    # Legacy env: MANUO_MOUSE_BUTTON + MANUO_REQUIRE_SHIFT
    if hotkey is None and os.getenv("MANUO_HOTKEY") is None:
        btn = os.getenv("MANUO_MOUSE_BUTTON")
        if btn:
            req = _env_bool("MANUO_REQUIRE_SHIFT", True)
            hotkey_raw = (
                f"shift+{btn}" if req else btn
            )

    script_raw = (
        script
        or os.getenv("MANUO_SCRIPT")
        or DEFAULT_SCRIPT.value
    )
    provider_raw = (
        provider
        or os.getenv("MANUO_PROVIDER")
        or DEFAULT_PROVIDER.value
    )
    output_raw = (
        output
        or os.getenv("MANUO_OUTPUT")
        or DEFAULT_OUTPUT.value
    )

    cfg = Config(
        model=os.getenv("MANUO_MODEL", DEFAULT_MODEL),
        mode=Mode(os.getenv("MANUO_MODE", DEFAULT_MODE.value)),
        input=InputKind(
            os.getenv("MANUO_INPUT", DEFAULT_INPUT.value)
        ),
        device=os.getenv("MANUO_DEVICE", DEFAULT_DEVICE),
        language=os.getenv("MANUO_LANGUAGE", DEFAULT_LANGUAGE),
        script=parse_script(script_raw),
        provider=ModelProvider(provider_raw.lower()),
        output=OutputKind(output_raw.lower()),
        hotkey=parse_hotkey(hotkey_raw),
        suppress_hotkey=_env_bool(
            "MANUO_SUPPRESS_HOTKEY",
            True,
        ),
        model_id=os.getenv("MANUO_MODEL_ID") or None,
        cache_dir=_default_cache_dir(),
        stream_output=(
            stream_output
            or os.getenv("MANUO_STREAM_OUTPUT")
            or "final"
        ).lower(),
    )
    if model:
        cfg.model = model
    if mode:
        cfg.mode = Mode(mode)
    if input_kind:
        cfg.input = InputKind(input_kind)
    if device:
        cfg.device = device
    if language:
        cfg.language = language
    if script:
        cfg.script = parse_script(script)
    if provider:
        cfg.provider = ModelProvider(provider.lower())
    if output:
        cfg.output = OutputKind(output.lower())
    if model_id:
        cfg.model_id = model_id
    # Fill backend-specific default model id if unset
    if not cfg.model_id:
        cfg.model_id = _BACKEND_MODEL_IDS.get(cfg.model)
    return cfg


def _default_cache_dir() -> Path:
    root = Path.home() / ".cache" / "manuo"
    root.mkdir(parents=True, exist_ok=True)
    return root
