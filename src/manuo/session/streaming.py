"""Streaming session: live chunks → partial/final text."""

from __future__ import annotations

import threading
import traceback

from manuo.asr import StreamingNotSupported
from manuo.log import log


class StreamingSession:
    def __init__(
        self,
        source,
        backend,
        sink,
        sample_rate: int = 16000,
    ) -> None:
        if not getattr(backend, "supports_streaming", False):
            raise StreamingNotSupported(
                f"{getattr(backend, 'name', 'backend')} "
                "does not support streaming"
            )
        self.source = source
        self.backend = backend
        self.sink = sink
        self.sample_rate = sample_rate
        self._lock = threading.Lock()
        self._busy = False
        self._recording = False
        self._thread: threading.Thread | None = None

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
                    "already recording or streaming."
                )
                return
            try:
                self.source.start()
            except Exception as exc:
                log(f"[Error] Failed to start audio: {exc}")
                traceback.print_exc()
                return
            self._recording = True
            self._busy = True
            suffix = f" ({reason})" if reason else ""
            log(f"[State] streaming=ON{suffix}")
            self._thread = threading.Thread(
                target=self._run_stream,
                daemon=True,
            )
            self._thread.start()

    def stop(self, reason: str = "") -> None:
        with self._lock:
            if not self._recording:
                return
            self._recording = False
            suffix = f" ({reason})" if reason else ""
            log(f"[State] streaming=OFF{suffix}")
            try:
                self.source.stop()
            except Exception as exc:
                log(f"[Error] Failed to stop audio: {exc}")
        if self._thread is not None:
            self._thread.join(timeout=30.0)
            self._thread = None

    def _run_stream(self) -> None:
        try:
            for event in self.backend.stream(
                self.source.chunks()
            ):
                if event.is_final and event.text:
                    self.sink.write(event.text)
                    log(f"[Final] {event.text}")
                elif event.text:
                    log(f"[Partial] {event.text}")
        except StreamingNotSupported as exc:
            log(f"[Error] {exc}")
        except Exception as exc:
            log(f"[Error] Streaming failed: {exc}")
            traceback.print_exc()
        finally:
            with self._lock:
                self._busy = False
            log("[State] stream worker=OFF")
