"""Interaction layer: trigger state machine, feedback, history.

Nothing here imports pynput, sounddevice or tkinter at module level,
so it can be tested headless.
"""

from __future__ import annotations

import json
import os
import queue
import shutil
import subprocess
import threading
import time
from datetime import datetime
from enum import Enum
from pathlib import Path

from manuo.log import log


class State(str, Enum):
    RECORDING = "recording"
    TRANSCRIBING = "transcribing"
    DONE = "done"
    EMPTY = "empty"
    ERROR = "error"
    CANCELLED = "cancelled"


class Trigger(str, Enum):
    HOLD = "hold"  # hold to record, release to transcribe
    TOGGLE = "toggle"  # tap to start, tap again to transcribe


class FeedbackKind(str, Enum):
    AUTO = "auto"  # notify when a display exists, else none
    NOTIFY = "notify"  # desktop notification via notify-send
    NONE = "none"  # log lines only


class Controller:
    """Turn hotkey presses into session calls. Thread-safe."""

    def __init__(
        self,
        session,
        feedback,
        trigger: Trigger = Trigger.HOLD,
        min_duration: float = 0.3,
        clock=time.monotonic,
    ) -> None:
        self.session = session
        self.feedback = feedback
        self.trigger = trigger
        self.min_duration = min_duration
        self._clock = clock
        self._lock = threading.Lock()
        self._started_at: float | None = None

    @property
    def recording(self) -> bool:
        return self._started_at is not None

    def press(self, reason: str = "") -> None:
        with self._lock:
            if self._started_at is None:
                self._start(reason)
            elif self.trigger is Trigger.TOGGLE:
                self._finish(reason)

    def release(self, reason: str = "") -> None:
        with self._lock:
            if self.trigger is Trigger.HOLD:
                self._finish(reason)

    def cancel(self, reason: str = "cancelled") -> None:
        with self._lock:
            if self._started_at is None:
                return
            cancel = getattr(self.session, "cancel", None)
            if cancel is None:
                log("[UX] Cancel is not supported in this mode.")
                return
            self._started_at = None
            cancel(reason)
            self.feedback.show(
                State.CANCELLED,
                reason,
            )

    def _start(self, reason: str) -> None:
        self.session.start(reason)
        if not self.session.recording:
            busy = getattr(self.session, "busy", False)
            self.feedback.show(
                State.ERROR,
                "still transcribing" if busy else "audio failed",
            )
            return
        self._started_at = self._clock()
        self.feedback.show(State.RECORDING)

    def _finish(self, reason: str) -> None:
        if self._started_at is None:
            return
        held = self._clock() - self._started_at
        self._started_at = None
        cancel = getattr(self.session, "cancel", None)
        if held < self.min_duration and cancel is not None:
            detail = f"too short ({held:.2f}s)"
            cancel(detail)
            self.feedback.show(
                State.CANCELLED,
                detail,
            )
            return
        # Before stop(): a fast backend may report done first.
        self.feedback.show(State.TRANSCRIBING)
        self.session.stop(reason)


class Feedback:
    """Fan state changes out to handlers; never raises."""

    def __init__(self, *handlers) -> None:
        self._handlers = handlers

    def show(
        self,
        state: State | str,
        detail: str = "",
    ) -> None:
        state = State(state)
        for handler in self._handlers:
            try:
                handler(
                    state,
                    detail,
                )
            except Exception as exc:
                log(f"[UX] Feedback failed: {exc}")


_TITLES = {
    State.RECORDING: "Manuo: recording",
    State.TRANSCRIBING: "Manuo: transcribing",
    State.DONE: "Manuo: done",
    State.EMPTY: "Manuo: no speech",
    State.ERROR: "Manuo: error",
    State.CANCELLED: "Manuo: cancelled",
}


class NotifySender:
    """Desktop notifications via notify-send, off the caller's thread.

    Each state replaces the previous popup (``-p`` / ``-r``), so a
    dictation shows one bubble that changes, not a stack.
    """

    def __init__(
        self,
        run=subprocess.run,
    ) -> None:
        self._run = run
        self._id = ""
        self._queue: queue.Queue = queue.Queue()
        threading.Thread(
            target=self._worker,
            daemon=True,
        ).start()

    def __call__(
        self,
        state: State,
        detail: str,
    ) -> None:
        self._queue.put((state, detail))

    def _worker(self) -> None:
        while True:
            state, detail = self._queue.get()
            try:
                self._send(
                    state,
                    detail,
                )
            except Exception as exc:
                log(f"[UX] notify-send failed: {exc}")
            finally:
                self._queue.task_done()

    def _send(
        self,
        state: State,
        detail: str,
    ) -> None:
        args = [
            "notify-send",
            "--print-id",
            "--app-name=manuo",
            # Keep popups out of the notification history.
            "--hint=int:transient:1",
            "--expire-time",
            "60000" if state is State.RECORDING else "2000",
        ]
        if self._id:
            args += ["--replace-id", self._id]
        args += [_TITLES[state], detail[:120]]
        done = self._run(
            args,
            capture_output=True,
            text=True,
            timeout=5,
        )
        self._id = (done.stdout or "").strip()


def make_feedback(
    kind: FeedbackKind,
    beep: bool = False,
    environ=os.environ,
    which=shutil.which,
) -> Feedback:
    handlers = []
    has_display = bool(
        environ.get("DISPLAY") or environ.get("WAYLAND_DISPLAY")
    )
    if kind is FeedbackKind.NOTIFY or (
        kind is FeedbackKind.AUTO
        and has_display
        and which("notify-send")
    ):
        handlers.append(NotifySender())
    if beep:
        handlers.append(_play_cue_async)
    return Feedback(*handlers)


def _play_cue_async(
    state: State,
    detail: str,
) -> None:
    # Importing sounddevice and opening a stream can take a while;
    # keep it off the hotkey listener thread.
    threading.Thread(
        target=play_cue,
        args=(state, detail),
        daemon=True,
    ).start()


_CUES = {
    State.RECORDING: (880.0,),
    State.TRANSCRIBING: (660.0,),
    State.CANCELLED: (440.0, 330.0),
    State.ERROR: (220.0,),
}


def cue_tone(
    freqs: tuple[float, ...],
    sample_rate: int = 22050,
    ms: int = 70,
):
    """Short sine beeps with a fade, one per frequency."""
    import numpy as np

    n = int(sample_rate * ms / 1000)
    t = np.arange(n) / sample_rate
    edge = np.minimum(
        t,
        t[::-1],
    )
    fade = np.minimum(
        1.0,
        edge * 200,
    )
    parts = [0.2 * np.sin(2 * np.pi * f * t) * fade for f in freqs]
    return np.concatenate(parts).astype(np.float32)


def play_cue(
    state: State,
    detail: str = "",
) -> None:
    """Play a cue without blocking (sounddevice plays async)."""
    del detail
    freqs = _CUES.get(state)
    if not freqs:
        return
    # Runs on its own thread, outside Feedback's error guard.
    try:
        import sounddevice as sd

        sd.play(
            cue_tone(freqs),
            22050,
        )
    except Exception as exc:
        log(f"[UX] Beep failed: {exc}")


def history_path() -> Path:
    base = os.getenv("XDG_DATA_HOME") or str(
        Path.home() / ".local" / "share"
    )
    return Path(base) / "manuo" / "history.jsonl"


def append_history(
    text: str,
    path: Path | None = None,
) -> None:
    path = path or history_path()
    try:
        path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )
        entry = {
            "ts": datetime.now().isoformat(timespec="seconds"),
            "text": text,
        }
        # Owner-only: transcripts can be private.
        fd = os.open(
            path,
            os.O_WRONLY | os.O_CREAT | os.O_APPEND,
            0o600,
        )
        with os.fdopen(
            fd,
            "a",
            encoding="utf-8",
        ) as fh:
            line = json.dumps(
                entry,
                ensure_ascii=False,
            )
            fh.write(line + "\n")
    except OSError as exc:
        log(f"[History] Could not save: {exc}")


def read_history(
    limit: int = 20,
    path: Path | None = None,
) -> list[dict]:
    path = path or history_path()
    if not path.exists():
        return []
    entries = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            entries.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return entries[-limit:] if limit > 0 else entries


class HistorySink:
    """Forward text, remember the last result and log it to history."""

    def __init__(
        self,
        inner,
        save: bool = True,
        path: Path | None = None,
    ) -> None:
        self._inner = inner
        self._save = save
        self._path = path
        self.last_text = ""

    def write(self, text: str) -> None:
        # Save first: a failed paste is when history matters most.
        self.last_text = text
        if self._save:
            append_history(
                text,
                self._path,
            )
        self._inner.write(text)

    def repeat(self) -> bool:
        """Send the last result again; False if there is none."""
        if not self.last_text:
            return False
        self._inner.write(self.last_text)
        return True


def format_banner(
    config,
    device: str | None = None,
) -> str:
    """Multi-line start-up summary of what Manuo will do."""
    hk = config.hotkey.label()
    if config.trigger is Trigger.TOGGLE:
        how = f"tap {hk} to start, tap again to transcribe"
    else:
        how = f"hold {hk}, release to transcribe"
    rows = [
        ("model", f"{config.model} ({config.model_id or 'default'})"),
        ("device", device or config.device),
        ("mode", config.mode.value),
        ("input", config.input.value),
        ("output", config.output.value),
        ("hotkey", how),
        ("cancel", "Esc while recording"),
    ]
    if config.repeat_hotkey is not None:
        rows.append(("repeat", config.repeat_hotkey.label()))
    rows.append(("feedback", config.feedback.value))
    history = history_path() if config.history else "off"
    rows.append(("history", str(history)))
    lines = ["[Ready] Manuo"]
    lines += [f"  {key:<9}{value}" for key, value in rows]
    lines.append("  Press Ctrl+C to quit.")
    return "\n".join(lines)
