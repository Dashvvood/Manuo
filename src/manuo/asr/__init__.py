"""ASR backend protocol."""

from __future__ import annotations

from time import perf_counter
from typing import Iterator, Protocol

import numpy as np

from manuo.log import log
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


def warm_up(
    backend: ASRBackend,
    sample_rate: int,
) -> None:
    """Decode one second of silence so the first real decode is fast.

    CUDA kernels, cuDNN autotuning and the generation loop are set up
    on the first call; measured at 1-7 s on the real backends.
    """
    start = perf_counter()
    try:
        backend.transcribe(
            np.zeros(sample_rate, dtype=np.float32),
            sample_rate,
        )
    except Exception as exc:
        log(f"[ASR] Warm-up failed: {exc}")
        return
    log(f"[ASR] Warm-up took {perf_counter() - start:.1f}s.")
