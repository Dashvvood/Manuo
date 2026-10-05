"""Microphone input via sounddevice."""

from __future__ import annotations

import threading
import time
from typing import Iterator

import numpy as np
import sounddevice as sd

from manuo.log import log
from manuo.types import AudioChunk


class MicSource:
    name = "mic"

    def __init__(
        self,
        sample_rate: int = 16000,
        channels: int = 1,
        device: int | str | None = None,
    ) -> None:
        self.sample_rate = sample_rate
        self.channels = channels
        self.device = device
        self._frames: list[np.ndarray] = []
        self._stream: sd.InputStream | None = None
        self._lock = threading.Lock()
        self._recording = False
        self._started_at_ms = 0

    def start(self) -> None:
        with self._lock:
            if self._recording:
                return
            self._frames = []
            self._started_at_ms = int(time.time() * 1000)
            stream = sd.InputStream(
                samplerate=self.sample_rate,
                channels=self.channels,
                dtype="float32",
                device=self.device,
                callback=self._callback,
            )
            try:
                stream.start()
            except Exception:
                stream.close()
                raise
            self._stream = stream
            self._recording = True

    def stop(self) -> None:
        with self._lock:
            if not self._recording:
                return
            self._recording = False
            stream, self._stream = self._stream, None
            if stream is not None:
                try:
                    stream.stop()
                finally:
                    stream.close()

    def read_all(self) -> np.ndarray:
        with self._lock:
            frames = list(self._frames)
        if not frames:
            return np.zeros(0, dtype=np.float32)
        return np.concatenate(frames, axis=0).reshape(-1)

    def chunks(self) -> Iterator[AudioChunk]:
        """Yield buffered frames then clear (for streaming)."""
        while True:
            with self._lock:
                # Snapshot the flag with the frames: once stop() has
                # released the lock no callback can add more.
                recording = self._recording
                frames, self._frames = self._frames, []
            for frame in frames:
                yield AudioChunk(
                    pcm=frame.reshape(-1).astype(np.float32),
                    sample_rate=self.sample_rate,
                    channels=self.channels,
                    timestamp_ms=int(time.time() * 1000)
                    - self._started_at_ms,
                )
            if not recording:
                break
            time.sleep(0.05)

    def _callback(
        self,
        indata: np.ndarray,
        frames: int,
        time_info,
        status,
    ) -> None:
        del frames, time_info
        if status:
            log(f"[Audio] {status}")
        if self._recording:
            self._frames.append(indata.copy())
