"""Deterministic fake backend for tests and headless runs."""

from __future__ import annotations

from typing import Iterator

import numpy as np

from manuo.types import AudioChunk, TranscriptEvent

# ``model_id`` is the canned text; ``{seconds}`` echoes the duration.
DEFAULT_MODEL_ID = "fake {seconds:.2f}s"


class FakeBackend:
    name = "fake"
    supports_streaming = True

    def __init__(
        self,
        device: str = "cpu",
        language: str = "zh",
        model_id: str | None = None,
    ) -> None:
        self.device = device
        self.language = language
        self.model_id = model_id or DEFAULT_MODEL_ID
        self.loaded = False

    def load(self) -> None:
        self.loaded = True

    def unload(self) -> None:
        self.loaded = False

    def transcribe(
        self,
        audio: np.ndarray,
        sample_rate: int,
    ) -> str:
        return self._text(len(audio) / sample_rate)

    def stream(
        self,
        chunks: Iterator[AudioChunk],
    ) -> Iterator[TranscriptEvent]:
        seconds = 0.0
        for chunk in chunks:
            seconds += len(chunk.pcm) / chunk.sample_rate
            yield self._event(seconds, is_final=False)
        yield self._event(seconds, is_final=True)

    def _text(self, seconds: float) -> str:
        if not seconds:
            return ""
        return self.model_id.format(seconds=seconds)

    def _event(
        self,
        seconds: float,
        is_final: bool,
    ) -> TranscriptEvent:
        return TranscriptEvent(
            text=self._text(seconds),
            is_final=is_final,
            backend=self.name,
        )
