"""OpenAI Whisper / faster-whisper backend."""

from __future__ import annotations

from typing import Iterator

import numpy as np

from manuo.asr import StreamingNotSupported
from manuo.log import log
from manuo.types import AudioChunk, TranscriptEvent

DEFAULT_MODEL_ID = "large-v3"


class WhisperBackend:
    name = "whisper"
    supports_streaming = False
    # Hotwords as initial_prompt; scores of the last decode.
    context = ""
    last_scores: dict | None = None

    def __init__(
        self,
        device: str = "cuda:0",
        language: str = "zh",
        model_id: str | None = None,
    ) -> None:
        self.device = device
        self.language = language
        self.model_id = model_id or DEFAULT_MODEL_ID
        self._model = None

    def load(self) -> None:
        try:
            import whisper
        except ImportError as exc:
            raise ImportError(
                "openai-whisper is required. "
                "Install with: uv sync --extra whisper"
            ) from exc
        device = self.device
        if device.startswith("cuda"):
            torch_device = "cuda"
        else:
            torch_device = "cpu"
        log(
            f"[ASR] Loading Whisper "
            f"({self.model_id}) on {torch_device}..."
        )
        self._model = whisper.load_model(
            self.model_id,
            device=torch_device,
        )
        log("[ASR] Whisper ready.")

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
        audio = np.squeeze(audio).astype(np.float32)
        if sample_rate != 16000:
            # whisper expects 16 kHz; simple resample skip
            log(
                f"[ASR] Warning: sample_rate={sample_rate}, "
                "Whisper expects 16000"
            )
        # ``auto`` means detect, like the other backends.
        language = self.language or ""
        if language.lower() in {"", "auto", "none"}:
            language = None
        result = self._model.transcribe(
            audio,
            language=language,
            fp16=self.device.startswith("cuda"),
            initial_prompt=self.context or None,
        )
        self.last_scores = _scores(result.get("segments") or [])
        return str(result.get("text", "")).strip()

    def stream(
        self,
        chunks: Iterator[AudioChunk],
    ) -> Iterator[TranscriptEvent]:
        del chunks
        raise StreamingNotSupported(
            "Whisper is batch-only; use --mode batch"
        )


def _scores(segments: list[dict]) -> dict | None:
    """Token-weighted avg_logprob; worst no_speech/compression."""
    if not segments:
        return None
    logprob = np.average(
        [s.get("avg_logprob", 0.0) for s in segments],
        weights=[max(len(s.get("tokens", ())), 1) for s in segments],
    )
    return {
        "avg_logprob": float(logprob),
        "no_speech_prob": max(
            s.get("no_speech_prob", 0.0) for s in segments
        ),
        "compression_ratio": max(
            s.get("compression_ratio", 0.0) for s in segments
        ),
    }
