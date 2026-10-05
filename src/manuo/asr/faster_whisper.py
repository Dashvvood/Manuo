"""Whisper via faster-whisper (CTranslate2)."""

from __future__ import annotations

from typing import Iterator

import numpy as np

from manuo.asr import StreamingNotSupported
from manuo.log import log
from manuo.types import AudioChunk, TranscriptEvent

DEFAULT_MODEL_ID = "large-v3-turbo"


class FasterWhisperBackend:
    name = "faster-whisper"
    supports_streaming = False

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
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise ImportError(
                "Install with: uv sync --extra faster-whisper"
            ) from exc
        kind, _, index = self.device.partition(":")
        cuda = kind == "cuda"
        log(
            f"[ASR] Loading faster-whisper "
            f"({self.model_id}) on {self.device}..."
        )
        self._model = WhisperModel(
            self.model_id,
            device="cuda" if cuda else "cpu",
            device_index=int(index or 0),
            compute_type="float16" if cuda else "int8",
        )
        log("[ASR] faster-whisper ready.")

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
        if sample_rate != 16000:
            raise ValueError("faster-whisper expects 16 kHz audio")
        language = self.language
        if language in {"", "auto", "none"}:
            language = None
        segments, _ = self._model.transcribe(
            np.squeeze(audio).astype(np.float32),
            language=language,
            beam_size=5,
        )
        return "".join(s.text for s in segments).strip()

    def stream(
        self,
        chunks: Iterator[AudioChunk],
    ) -> Iterator[TranscriptEvent]:
        del chunks
        raise StreamingNotSupported(
            "faster-whisper is batch-only; use --mode batch"
        )
