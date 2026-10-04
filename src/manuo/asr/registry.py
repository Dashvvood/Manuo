"""ASR backend registry and factory."""

from __future__ import annotations

from importlib import import_module

from manuo.types import ModelProvider

BACKENDS: dict[str, tuple[str, str, str]] = {
    # name -> (module, class, optional extra)
    "whisper": (
        "manuo.asr.whisper",
        "WhisperBackend",
        "whisper",
    ),
    "qwen": (
        "manuo.asr.qwen",
        "QwenBackend",
        "qwen-asr",
    ),
    "mimo": (
        "manuo.asr.mimo",
        "MimoBackend",
        "mimo-asr",
    ),
    "sensevoice": (
        "manuo.asr.sensevoice",
        "SenseVoiceBackend",
        "sensevoice",
    ),
    "faster-whisper": (
        "manuo.asr.faster_whisper",
        "FasterWhisperBackend",
        "faster-whisper",
    ),
    "fake": (
        "manuo.asr.fake",
        "FakeBackend",
        "",
    ),
}


def list_models() -> list[str]:
    return sorted(BACKENDS)


def create_backend(
    name: str,
    *,
    device: str = "cuda:0",
    language: str = "zh",
    model_id: str | None = None,
    provider: ModelProvider | str = ModelProvider.HUGGINGFACE,
):
    key = name.lower()
    if key not in BACKENDS:
        known = ", ".join(list_models())
        raise ValueError(
            f"Unknown model {name!r}. Available: {known}"
        )
    module_path, class_name, extra = BACKENDS[key]
    try:
        mod = import_module(module_path)
    except ImportError as exc:
        raise ImportError(
            f"Backend {key!r} requires optional deps. "
            f"Install with: pip install manuo[{extra}]"
        ) from exc
    cls = getattr(mod, class_name)
    kwargs: dict = {
        "device": device,
        "language": language,
    }
    if model_id:
        kwargs["model_id"] = model_id
    # Only backends that accept provider (qwen) use it.
    if key == "qwen":
        kwargs["provider"] = provider
    return cls(**kwargs)
