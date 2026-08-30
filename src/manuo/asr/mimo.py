"""MiMo-ASR backend (optional extra)."""

from __future__ import annotations

from typing import Iterator

import numpy as np

from manuo.asr import StreamingNotSupported
from manuo.log import log
from manuo.types import AudioChunk, TranscriptEvent

DEFAULT_MODEL_ID = "mimo-asr"


class MimoBackend:
    name = "mimo"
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
        log(f"[ASR] MiMo stub ({self.model_id})")
        raise NotImplementedError(
            "MimoBackend needs the concrete mimo-asr "
            f"package API for {self.model_id!r}. "
            "Install extra manuo[mimo-asr] when available."
        )

    def unload(self) -> None:
        self._model = None

    def transcribe(
        self,
        audio: np.ndarray,
        sample_rate: int,
    ) -> str:
        del audio, sample_rate
        raise NotImplementedError("MimoBackend not wired yet")

    def stream(
        self,
        chunks: Iterator[AudioChunk],
    ) -> Iterator[TranscriptEvent]:
        del chunks
        raise StreamingNotSupported(
            "MiMo streaming not wired yet"
        )
        yield  # pragma: no cover
