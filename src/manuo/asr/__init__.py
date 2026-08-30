"""ASR backend protocol."""

from __future__ import annotations

from typing import Iterator, Protocol

import numpy as np

from manuo.types import AudioChunk, TranscriptEvent


class ASRBackend(Protocol):
    name: str
    supports_streaming: bool

    def load(self) -> None: ...
    def unload(self) -> None: ...

    def transcribe(
        self,
        audio: np.ndarray,
        sample_rate: int,
    ) -> str: ...

    def stream(
        self,
        chunks: Iterator[AudioChunk],
    ) -> Iterator[TranscriptEvent]: ...


class StreamingNotSupported(NotImplementedError):
    pass
