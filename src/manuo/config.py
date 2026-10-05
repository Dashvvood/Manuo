"""Configuration: CLI > env > defaults."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from manuo.hotkey import HotkeySpec, parse_hotkey
from manuo.postcheck import PostCheckConfig, load_postcheck
from manuo.session.streaming import DEFAULT_VAD_DBFS, STREAM_OUTPUTS
from manuo.types import (
    ChineseScript,
    InputKind,
    Mode,
    ModelProvider,
    OutputKind,
)
from manuo.ux import FeedbackKind, Trigger

DEFAULT_SAMPLE_RATE = 16000
# Measured in docs/benchmark.md: best zh CER, robust language hint.
DEFAULT_MODEL = "qwen"
DEFAULT_MODEL_ID = "Qwen/Qwen3-ASR-1.7B"
DEFAULT_MODE = Mode.BATCH
DEFAULT_INPUT = InputKind.MIC
DEFAULT_DEVICE = "cuda:0"
DEFAULT_HOTKEY = "shift+button8"
DEFAULT_LANGUAGE = "zh"
DEFAULT_SCRIPT = ChineseScript.SIMPLIFIED
DEFAULT_PROVIDER = ModelProvider.HUGGINGFACE
DEFAULT_OUTPUT = OutputKind.PASTE
DEFAULT_TRIGGER = Trigger.HOLD
DEFAULT_MIN_DURATION = 0.3
DEFAULT_FEEDBACK = FeedbackKind.AUTO

# Per-backend defaults when --model-id is omitted
_BACKEND_MODEL_IDS = {
    "whisper": "large-v3",
    "qwen": "Qwen/Qwen3-ASR-1.7B",
    "faster-whisper": "large-v3-turbo",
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
    vad_dbfs: float = DEFAULT_VAD_DBFS
    trigger: Trigger = DEFAULT_TRIGGER
    min_duration: float = DEFAULT_MIN_DURATION
    feedback: FeedbackKind = DEFAULT_FEEDBACK
    beep: bool = False
    history: bool = True
    repeat_hotkey: HotkeySpec | None = None
    postcheck: PostCheckConfig = field(
        default_factory=PostCheckConfig
    )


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
    vad_dbfs: float | None = None,
    trigger: str | None = None,
    min_duration: float | None = None,
    feedback: str | None = None,
    beep: bool | None = None,
    history: bool | None = None,
    repeat_hotkey: str | None = None,
    postcheck: dict | None = None,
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

    # Resolve every field once (CLI > env > default) before parsing,
    # so a bad env value cannot break a run that overrides it.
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
    mode_raw = (
        mode
        or os.getenv("MANUO_MODE")
        or DEFAULT_MODE.value
    )
    input_raw = (
        input_kind
        or os.getenv("MANUO_INPUT")
        or DEFAULT_INPUT.value
    )
    env_model = (os.getenv("MANUO_MODEL") or DEFAULT_MODEL).lower()
    model_raw = (model or env_model).lower()
    # MANUO_MODEL_ID belongs to the env/default model, not to --model
    if not model_id and model_raw == env_model:
        model_id = os.getenv("MANUO_MODEL_ID")

    cfg = Config(
        model=model_raw,
        mode=Mode(mode_raw.lower()),
        input=InputKind(input_raw.lower()),
        device=(
            device
            or os.getenv("MANUO_DEVICE")
            or DEFAULT_DEVICE
        ),
        language=(
            language
            or os.getenv("MANUO_LANGUAGE")
            or DEFAULT_LANGUAGE
        ),
        script=parse_script(script_raw),
        provider=ModelProvider(provider_raw.lower()),
        output=OutputKind(output_raw.lower()),
        hotkey=parse_hotkey(hotkey_raw),
        suppress_hotkey=_env_bool(
            "MANUO_SUPPRESS_HOTKEY",
            True,
        ),
        model_id=model_id or None,
        cache_dir=_default_cache_dir(),
        stream_output=(
            stream_output
            or os.getenv("MANUO_STREAM_OUTPUT")
            or "final"
        ).lower(),
        postcheck=load_postcheck(postcheck),
    )
    if cfg.stream_output not in STREAM_OUTPUTS:
        raise ValueError(
            f"Unknown stream output {cfg.stream_output!r}. "
            f"Expected: {', '.join(STREAM_OUTPUTS)}"
        )
    if vad_dbfs is None:
        raw = os.getenv("MANUO_VAD_DBFS")
        vad_dbfs = float(raw) if raw else None
    if vad_dbfs is not None:
        cfg.vad_dbfs = vad_dbfs
    # Fill backend-specific default model id if unset
    if not cfg.model_id:
        cfg.model_id = _BACKEND_MODEL_IDS.get(cfg.model)
    _apply_ux(
        cfg,
        trigger=trigger,
        min_duration=min_duration,
        feedback=feedback,
        beep=beep,
        history=history,
        repeat_hotkey=repeat_hotkey,
    )
    return cfg


def _apply_ux(
    cfg: Config,
    *,
    trigger: str | None,
    min_duration: float | None,
    feedback: str | None,
    beep: bool | None,
    history: bool | None,
    repeat_hotkey: str | None,
) -> None:
    """Interaction settings: CLI > env > defaults."""
    trigger_raw = trigger or os.getenv("MANUO_TRIGGER")
    if trigger_raw:
        cfg.trigger = Trigger(trigger_raw.lower())
    if min_duration is None:
        raw = os.getenv("MANUO_MIN_DURATION")
        min_duration = float(raw) if raw else None
    if min_duration is not None:
        cfg.min_duration = min_duration
    feedback_raw = feedback or os.getenv("MANUO_FEEDBACK")
    if feedback_raw:
        cfg.feedback = FeedbackKind(feedback_raw.lower())
    cfg.beep = (
        beep
        if beep is not None
        else _env_bool(
            "MANUO_BEEP",
            False,
        )
    )
    cfg.history = (
        history
        if history is not None
        else _env_bool(
            "MANUO_HISTORY",
            True,
        )
    )
    repeat_raw = repeat_hotkey or os.getenv("MANUO_REPEAT_HOTKEY")
    if repeat_raw:
        cfg.repeat_hotkey = parse_hotkey(repeat_raw)


def _default_cache_dir() -> Path:
    root = Path.home() / ".cache" / "manuo"
    root.mkdir(parents=True, exist_ok=True)
    return root
