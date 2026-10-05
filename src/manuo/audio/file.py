"""Audio file input for headless runs and tests."""

from __future__ import annotations

import time
from typing import Iterator

import numpy as np

from manuo.types import AudioChunk


def load_audio(
    path,
    sample_rate: int = 16000,
) -> np.ndarray:
    """Decode an audio file to mono float32 at ``sample_rate``."""
    import soundfile as sf

    data, rate = sf.read(
        path,
        dtype="float32",
        always_2d=True,
    )
    audio = data.mean(axis=1)
    if rate != sample_rate:
        import torch
        from torchaudio.functional import resample

        audio = resample(
            torch.from_numpy(audio),
            rate,
            sample_rate,
        ).numpy()
    return audio


class FileSource:
    """Replay an audio file through the ``AudioSource`` protocol."""

    name = "file"

    def __init__(
        self,
        path,
        sample_rate: int = 16000,
        chunk_ms: int = 100,
        realtime: bool = False,
    ) -> None:
        # ``realtime`` paces chunks like a live mic (simulated capture).
        self.realtime = realtime
        self.sample_rate = sample_rate
        self.chunk_size = sample_rate * chunk_ms // 1000
        self.audio = load_audio(
            path,
            sample_rate,
        )

    def start(self) -> None:
        pass

    def stop(self) -> None:
        pass

    def read_all(self) -> np.ndarray:
        return self.audio

    def chunks(self) -> Iterator[AudioChunk]:
        began = time.monotonic()
        for i in range(0, len(self.audio), self.chunk_size):
            if self.realtime:
                end = (i + self.chunk_size) / self.sample_rate
                time.sleep(max(0.0, began + end - time.monotonic()))
            yield AudioChunk(
                pcm=self.audio[i : i + self.chunk_size],
                sample_rate=self.sample_rate,
                channels=1,
                timestamp_ms=i * 1000 // self.sample_rate,
            )
