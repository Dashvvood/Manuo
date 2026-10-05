"""Audio capture protocols and helpers."""

from __future__ import annotations

from typing import Iterator, Protocol

import numpy as np

from manuo.types import AudioChunk


class AudioSource(Protocol):
    name: str

    def start(self) -> None: ...
    def stop(self) -> None: ...
    def read_all(self) -> np.ndarray: ...
    def chunks(self) -> Iterator[AudioChunk]: ...


def float_to_pcm16(audio: np.ndarray) -> bytes:
    pcm = np.clip(np.squeeze(audio), -1.0, 1.0)
    return (pcm * 32767).astype(np.int16).tobytes()
