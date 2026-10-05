"""Streaming session: live chunks → partial/final text.

Backends with native streaming (``supports_streaming``) are used as is.
Batch-only backends are wrapped by :func:`redecode_stream`, which
re-decodes a growing buffer and commits text with LocalAgreement-2.
"""

from __future__ import annotations

import re
import shutil
import sys
import threading
import time
import traceback
import unicodedata
from typing import Callable, Iterable, Iterator

import numpy as np

from manuo.log import log
from manuo.types import AudioChunk, TranscriptEvent

# Output policies: paste the final text once, or type each committed
# segment as soon as it is stable.
FINAL = "final"
INCREMENTAL = "incremental"
STREAM_OUTPUTS = (FINAL, INCREMENTAL)
# Energy VAD threshold for re-decoded (batch-only) backends.
DEFAULT_VAD_DBFS = -45.0

_CJK = "぀-ヿ㐀-鿿豈-﫿"
_TOKEN = re.compile(rf"[{_CJK}]\s*|[^\s{_CJK}]+\s*")


def _tokens(text: str) -> list[str]:
    """Split into words; each CJK character is its own token."""
    return _TOKEN.findall(text)


def join_text(
    head: str,
    tail: str,
) -> str:
    """Concatenate, adding a space between two Latin words."""
    if (
        head
        and tail
        and head[-1].isascii()
        and not head[-1].isspace()
        and tail[0].isascii()
        and tail[0].isalnum()
    ):
        return f"{head} {tail}"
    return head + tail


class EnergyVAD:
    """Speech when a chunk's RMS level exceeds ``threshold_db`` dBFS."""

    def __init__(
        self,
        threshold_db: float = DEFAULT_VAD_DBFS,
    ) -> None:
        self.threshold = 10 ** (threshold_db / 20)

    def is_speech(
        self,
        pcm: np.ndarray,
    ) -> bool:
        if not pcm.size:
            return False
        rms = float(np.sqrt(np.mean(np.square(pcm))))
        return rms > self.threshold


class LocalAgreement:
    """LocalAgreement-2: commit the prefix two hypotheses share."""

    def __init__(self) -> None:
        self.committed: list[str] = []
        self._previous: list[str] = []

    def update(
        self,
        hypothesis: str,
    ) -> tuple[str, str]:
        """Return ``(newly committed, tentative tail)``."""
        tokens = _tokens(hypothesis)
        start = len(self.committed)
        agreed = start
        for old, new in zip(
            self._previous[start:],
            tokens[start:],
        ):
            if old.strip() != new.strip():
                break
            agreed += 1
        new_text = "".join(tokens[start:agreed])
        self.committed += tokens[start:agreed]
        self._previous = tokens
        return new_text, "".join(tokens[agreed:])

    def flush(
        self,
        hypothesis: str,
    ) -> str:
        """Commit everything past the committed prefix."""
        return "".join(_tokens(hypothesis)[len(self.committed) :])


def redecode_stream(
    backend,
    chunks: Iterable[AudioChunk],
    step_ms: int = 500,
    pause_ms: int = 700,
    max_buffer_s: float = 15.0,
    preroll_ms: int = 300,
    vad: EnergyVAD | None = None,
) -> Iterator[TranscriptEvent]:
    """Stream a batch-only backend by re-decoding a bounded buffer.

    Every ``step_ms`` of new audio the buffer is decoded again and
    LocalAgreement-2 commits the stable prefix. A pause of
    ``pause_ms`` (or a buffer of ``max_buffer_s``) closes the segment:
    its text is committed and the buffer restarts empty.
    """
    vad = vad or EnergyVAD()
    name = getattr(backend, "name", "backend")
    agreement = LocalAgreement()
    done = ""
    buffer = np.zeros(0, dtype=np.float32)
    rate = 16000
    pending = 0
    silence = 0
    speech = False
    step_s = step_ms / 1000

    def decode() -> str:
        return backend.transcribe(
            buffer,
            rate,
        ).strip()

    def event(
        text: str,
        is_final: bool,
    ) -> TranscriptEvent:
        return TranscriptEvent(
            text=text,
            is_final=is_final,
            backend=name,
            committed=done,
        )

    for chunk in chunks:
        rate = chunk.sample_rate
        pcm = chunk.pcm.reshape(-1, chunk.channels)
        pcm = pcm.mean(axis=1).astype(np.float32)
        buffer = np.concatenate([buffer, pcm])
        if vad.is_speech(pcm):
            speech = True
            silence = 0
        else:
            silence += len(pcm)
        if not speech:
            keep = rate * preroll_ms // 1000
            buffer = buffer[max(0, len(buffer) - keep) :]
            continue
        pending += len(pcm)
        if (
            silence * 1000 >= pause_ms * rate
            or len(buffer) >= max_buffer_s * rate
        ):
            done = join_text(done, agreement.flush(decode()))
            agreement = LocalAgreement()
            buffer = buffer[:0]
            pending = silence = 0
            speech = False
            yield event(done, False)
        elif pending >= step_s * rate:
            began = time.monotonic()
            new, tail = agreement.update(decode())
            # Never decode faster than the backend can keep up.
            step_s = max(step_ms / 1000, time.monotonic() - began)
            pending = 0
            done = join_text(done, new)
            yield event(join_text(done, tail), False)
    if speech:
        done = join_text(done, agreement.flush(decode()))
    yield event(done, True)


def fit_columns(
    text: str,
    width: int,
) -> str:
    """Keep the tail of ``text`` that fits in ``width`` columns."""
    used = 0
    for i in range(len(text) - 1, -1, -1):
        wide = unicodedata.east_asian_width(text[i]) in "WF"
        used += 2 if wide else 1
        if used > width:
            return text[i + 1 :]
    return text


class StatusLine:
    """Live one-line preview on stderr (only when it is a TTY)."""

    def __init__(
        self,
        stream=None,
    ) -> None:
        self.stream = stream or sys.stderr
        self.enabled = self.stream.isatty()

    def __call__(
        self,
        event: TranscriptEvent,
    ) -> None:
        if not self.enabled:
            return
        if event.is_final:
            self.clear()
            return
        width = shutil.get_terminal_size().columns - 3
        text = fit_columns(
            event.text.replace("\n", " "),
            width,
        )
        self.stream.write(f"\r\x1b[K… {text}")
        self.stream.flush()

    def clear(self) -> None:
        if self.enabled:
            self.stream.write("\r\x1b[K")
            self.stream.flush()


class StreamingSession:
    """Hold to stream: live preview while recording, text on release.

    ``listeners`` receive every :class:`TranscriptEvent` (partial and
    final); a UI overlay can append its own callback.
    """

    def __init__(
        self,
        source,
        backend,
        sink,
        sample_rate: int = 16000,
        output: str = FINAL,
        listeners: list[Callable[[TranscriptEvent], None]]
        | None = None,
        on_state: Callable[..., None] | None = None,
        vad_dbfs: float = DEFAULT_VAD_DBFS,
    ) -> None:
        if output not in STREAM_OUTPUTS:
            raise ValueError(f"Unknown stream output: {output!r}")
        self.source = source
        self.backend = backend
        self.sink = sink
        self.sample_rate = sample_rate
        self.output = output
        self.listeners = (
            [StatusLine()] if listeners is None else listeners
        )
        self.vad_dbfs = vad_dbfs
        self._on_state = on_state or (lambda state, detail="": None)
        self.latency: dict[str, float] = {}
        self._lock = threading.Lock()
        self._busy = False
        self._recording = False
        self._cancelled = False
        self._thread: threading.Thread | None = None
        self._started = 0.0
        self._stopped = 0.0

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
            self._cancelled = False
            self._started = time.monotonic()
            self._stopped = 0.0
            self.latency = {}
            suffix = f" ({reason})" if reason else ""
            log(f"[State] streaming=ON{suffix}")
            self._thread = threading.Thread(
                target=self._run_stream,
                daemon=True,
            )
            self._thread.start()

    def stop(self, reason: str = "") -> None:
        """Stop recording; the worker finishes in the background."""
        self._end("OFF", reason)

    def cancel(self, reason: str = "") -> None:
        """Stop recording and discard the result."""
        self._end("CANCELLED", reason, cancelled=True)

    def wait(self, timeout: float = 30.0) -> None:
        """Block until the worker has written the final text."""
        thread = self._thread
        if thread is not None:
            thread.join(timeout=timeout)

    def _end(
        self,
        state: str,
        reason: str,
        cancelled: bool = False,
    ) -> None:
        with self._lock:
            if not self._recording:
                return
            self._recording = False
            self._cancelled = cancelled
            self._stopped = time.monotonic()
            suffix = f" ({reason})" if reason else ""
            log(f"[State] streaming={state}{suffix}")
            try:
                self.source.stop()
            except Exception as exc:
                log(f"[Error] Failed to stop audio: {exc}")

    def _events(self) -> Iterator[TranscriptEvent]:
        chunks = self.source.chunks()
        if getattr(self.backend, "supports_streaming", False):
            return self.backend.stream(chunks)
        return redecode_stream(
            self.backend,
            chunks,
            vad=EnergyVAD(self.vad_dbfs),
        )

    def _run_stream(self) -> None:
        written = ""
        final = ""
        try:
            for event in self._events():
                now = time.monotonic()
                if event.text and not self.latency:
                    self.latency["first_partial_ms"] = (
                        now - self._started
                    ) * 1000
                for listener in self.listeners:
                    listener(event)
                if event.is_final:
                    self.latency["final_ms"] = (
                        now - (self._stopped or now)
                    ) * 1000
                    text = final = event.text
                elif self.output == INCREMENTAL:
                    text = event.committed
                else:
                    continue
                if self._cancelled:
                    continue
                delta = text[len(written) :]
                if delta and text.startswith(written):
                    self.sink.write(delta)
                    written = text
                if event.is_final and event.text:
                    log(f"[Final] {event.text}")
            if self._cancelled:
                return
            if final:
                self._on_state("done", final)
            else:
                self._on_state("empty")
        except Exception as exc:
            log(f"[Error] Streaming failed: {exc}")
            traceback.print_exc()
            self._on_state("error", str(exc))
        finally:
            with self._lock:
                self._busy = False
            if self.latency:
                log(
                    "[Latency] "
                    + " ".join(
                        f"{k}={v:.0f}"
                        for k, v in self.latency.items()
                    )
                )
            log("[State] stream worker=OFF")
