"""Batch session: record → transcribe → sink."""

from __future__ import annotations

import threading
import time
import traceback

import numpy as np

from manuo.log import log


class BatchSession:
    def __init__(
        self,
        source,
        backend,
        sink,
        sample_rate: int = 16000,
        on_state=None,
    ) -> None:
        self.source = source
        self.backend = backend
        self.sink = sink
        self.sample_rate = sample_rate
        self._lock = threading.Lock()
        self._busy = False
        self._recording = False
        self._started_at = 0.0
        # on_state(state, detail): done/empty/error
        self._on_state = on_state or (lambda state, detail="": None)

    @property
    def busy(self) -> bool:
        return self._busy

    @property
    def recording(self) -> bool:
        return self._recording

    def start(self, reason: str = "") -> None:
        with self._lock:
            if self._recording or self._busy:
                log(
                    "[State] Cannot start: "
                    "already recording or transcribing."
                )
                return
            try:
                self.source.start()
            except Exception as exc:
                log(f"[Error] Failed to start audio: {exc}")
                traceback.print_exc()
                return
            self._started_at = time.time()
            self._recording = True
            suffix = f" ({reason})" if reason else ""
            log(f"[State] recording=ON{suffix}")

    def stop(self, reason: str = "") -> None:
        with self._lock:
            if not self._recording:
                return
            self._recording = False
            suffix = f" ({reason})" if reason else ""
            log(f"[State] recording=OFF{suffix}")
            try:
                self.source.stop()
                audio = self.source.read_all()
            except Exception as exc:
                log(f"[Error] Failed to stop audio: {exc}")
                traceback.print_exc()
                self._on_state("error", str(exc))
                return
            duration = time.time() - self._started_at
            samples = int(audio.shape[0]) if audio.size else 0
            # Mark busy before the worker starts so a quick re-press
            # cannot run two transcriptions on one model.
            self._busy = samples > 0

        log(
            f"[Recording] duration={duration:.2f}s, "
            f"samples={samples}"
        )
        if samples == 0:
            log("[Recording] No audio captured.")
            self._on_state("empty")
            return
        threading.Thread(
            target=self._transcribe,
            args=(audio,),
            daemon=True,
        ).start()

    def cancel(self, reason: str = "") -> None:
        """Stop recording and discard the audio."""
        with self._lock:
            if not self._recording:
                return
            self._recording = False
            try:
                self.source.stop()
            except Exception as exc:
                log(f"[Error] Failed to stop audio: {exc}")
        suffix = f" ({reason})" if reason else ""
        log(f"[State] recording=CANCELLED{suffix}")

    def _transcribe(self, audio: np.ndarray) -> None:
        log("[State] transcribing=ON")
        try:
            text = self.backend.transcribe(
                audio,
                self.sample_rate,
            )
            log(f"[Result text] {text!r}")
            if text:
                self.sink.write(text)
                log(f"[Done] {text}")
                self._on_state("done", text)
            else:
                log("[Transcribing] Empty result.")
                self._on_state("empty")
        except Exception as exc:
            log(f"[Error] Transcription failed: {exc}")
            traceback.print_exc()
            self._on_state("error", str(exc))
        finally:
            with self._lock:
                self._busy = False
            log("[State] transcribing=OFF")
