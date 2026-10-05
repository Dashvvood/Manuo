"""Qwen3-ASR backend via the qwen-asr package."""

from __future__ import annotations

from typing import Iterator

import numpy as np

from manuo.asr import StreamingNotSupported
from manuo.log import log
from manuo.types import AudioChunk, ModelProvider, TranscriptEvent

DEFAULT_MODEL_ID = "Qwen/Qwen3-ASR-1.7B"
DEFAULT_ALIGNER_ID = "Qwen/Qwen3-ForcedAligner-0.6B"

# manuo language codes → qwen-asr language names
_LANG_MAP = {
    "zh": "Chinese",
    "chinese": "Chinese",
    "en": "English",
    "english": "English",
    "yue": "Cantonese",
    "cantonese": "Cantonese",
    "ja": "Japanese",
    "japanese": "Japanese",
    "ko": "Korean",
    "korean": "Korean",
}


class QwenBackend:
    name = "qwen"
    # Streaming needs the vLLM backend; transformers path is batch.
    supports_streaming = False
    # Hotwords passed to Qwen3-ASR as context.
    context = ""

    def __init__(
        self,
        device: str = "cuda:0",
        language: str = "zh",
        model_id: str | None = None,
        provider: ModelProvider | str = ModelProvider.HUGGINGFACE,
        use_aligner: bool = False,
        max_new_tokens: int = 256,
        max_inference_batch_size: int = 32,
    ) -> None:
        self.device = device
        self.language = language
        self.model_id = model_id or DEFAULT_MODEL_ID
        self.provider = ModelProvider(provider)
        self.use_aligner = use_aligner
        self.max_new_tokens = max_new_tokens
        self.max_inference_batch_size = max_inference_batch_size
        self._model = None

    def load(self) -> None:
        try:
            import torch
            from qwen_asr import Qwen3ASRModel
        except ImportError as exc:
            raise ImportError(
                "Install with: pip install manuo[qwen-asr] "
                "or uv sync --extra qwen-asr"
            ) from exc

        model_path = self._resolve_path(self.model_id)
        aligner_path = None
        if self.use_aligner:
            aligner_path = self._resolve_path(DEFAULT_ALIGNER_ID)

        dtype = (
            torch.bfloat16
            if self.device.startswith("cuda")
            else torch.float32
        )
        log(
            f"[ASR] Loading Qwen3-ASR ({self.model_id}) "
            f"via {self.provider.value} on {self.device}..."
        )
        kwargs: dict = {
            "dtype": dtype,
            "device_map": self.device,
            "max_inference_batch_size": (
                self.max_inference_batch_size
            ),
            "max_new_tokens": self.max_new_tokens,
        }
        if aligner_path is not None:
            kwargs["forced_aligner"] = aligner_path
            kwargs["forced_aligner_kwargs"] = {
                "dtype": dtype,
                "device_map": self.device,
            }
        self._model = Qwen3ASRModel.from_pretrained(
            model_path,
            **kwargs,
        )
        log("[ASR] Qwen3-ASR ready.")

    def unload(self) -> None:
        self._model = None

    def transcribe(
        self,
        audio: np.ndarray,
        sample_rate: int,
    ) -> str:
        if self._model is None:
            raise RuntimeError("Backend not loaded")
        if audio.size == 0:
            return ""
        wav = np.squeeze(audio).astype(np.float32)
        lang = _map_language(self.language)
        results = self._model.transcribe(
            audio=(wav, sample_rate),
            context=self.context,
            language=lang,
        )
        if not results:
            return ""
        return str(results[0].text or "").strip()

    def stream(
        self,
        chunks: Iterator[AudioChunk],
    ) -> Iterator[TranscriptEvent]:
        del chunks
        raise StreamingNotSupported(
            "Qwen streaming needs the vLLM backend; "
            "use --mode batch for now"
        )

    def _resolve_path(self, repo_id: str) -> str:
        if self.provider is ModelProvider.HUGGINGFACE:
            return repo_id
        if self.provider is ModelProvider.MODELSCOPE:
            try:
                from modelscope import snapshot_download
            except ImportError as exc:
                raise ImportError(
                    "modelscope is required for "
                    "--provider modelscope. "
                    "Install with: uv sync --extra qwen-asr"
                ) from exc
            log(f"[ASR] ModelScope download: {repo_id}")
            return snapshot_download(repo_id)
        raise ValueError(
            f"Unknown provider: {self.provider!r}"
        )


def _map_language(language: str | None) -> str | None:
    if not language:
        return None
    key = language.strip().lower()
    if key in {"auto", "none"}:
        return None
    return _LANG_MAP.get(key, language)
