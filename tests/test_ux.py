"""Interaction layer: state machine, feedback, history, banner."""

from __future__ import annotations

import json
import sys
import time

import numpy as np
import pytest

from manuo.config import load_config
from manuo.session import BatchSession
from manuo.ux import (
    Controller,
    Feedback,
    FeedbackKind,
    HistorySink,
    NotifySender,
    State,
    Trigger,
    cue_tone,
    append_history,
    format_banner,
    history_path,
    make_feedback,
    play_cue,
    read_history,
)


@pytest.fixture(autouse=True)
def no_xdg(monkeypatch):
    monkeypatch.delenv(
        "XDG_DATA_HOME",
        raising=False,
    )


class Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


class FakeSession:
    def __init__(self) -> None:
        self.calls: list[str] = []
        self.recording = False
        self.busy = False

    def start(self, reason: str = "") -> None:
        if self.busy:
            return
        self.calls.append("start")
        self.recording = True

    def stop(self, reason: str = "") -> None:
        self.calls.append("stop")
        self.recording = False

    def cancel(self, reason: str = "") -> None:
        self.calls.append("cancel")
        self.recording = False


class Events:
    def __init__(self) -> None:
        self.seen: list[tuple[State, str]] = []

    def show(
        self,
        state,
        detail: str = "",
    ) -> None:
        self.seen.append((State(state), detail))

    @property
    def states(self) -> list[State]:
        return [s for s, _ in self.seen]


class ListSink:
    def __init__(self) -> None:
        self.texts: list[str] = []

    def write(self, text: str) -> None:
        self.texts.append(text)


def make_controller(
    trigger: Trigger = Trigger.HOLD,
    session=None,
):
    clock = Clock()
    events = Events()
    ctl = Controller(
        session or FakeSession(),
        events,
        trigger=trigger,
        min_duration=0.3,
        clock=clock,
    )
    return ctl, clock, events


def test_hold_records_until_release():
    ctl, clock, events = make_controller()
    ctl.press()
    clock.now = 1.0
    ctl.release()
    assert ctl.session.calls == ["start", "stop"]
    assert events.states == [
        State.RECORDING,
        State.TRANSCRIBING,
    ]
    assert not ctl.recording


def test_toggle_ignores_release_and_stops_on_second_tap():
    ctl, clock, events = make_controller(Trigger.TOGGLE)
    ctl.press()
    ctl.release()
    assert ctl.recording
    clock.now = 2.0
    ctl.press()
    ctl.release()
    assert ctl.session.calls == ["start", "stop"]
    assert not ctl.recording


def test_short_tap_is_discarded():
    ctl, clock, events = make_controller()
    ctl.press()
    clock.now = 0.1
    ctl.release()
    assert ctl.session.calls == ["start", "cancel"]
    assert events.states == [
        State.RECORDING,
        State.CANCELLED,
    ]
    assert "too short" in events.seen[-1][1]


def test_cancel_discards_recording():
    ctl, clock, events = make_controller()
    ctl.press()
    ctl.cancel("esc")
    clock.now = 1.0
    ctl.release()
    assert ctl.session.calls == ["start", "cancel"]
    assert events.seen[-1] == (State.CANCELLED, "esc")


def test_cancel_when_idle_does_nothing():
    ctl, _, events = make_controller()
    ctl.cancel()
    assert ctl.session.calls == []
    assert events.seen == []


def test_refused_start_reports_busy():
    session = FakeSession()
    session.busy = True
    ctl, _, events = make_controller(session=session)
    ctl.press()
    assert not ctl.recording
    assert events.seen == [(State.ERROR, "still transcribing")]


def test_session_without_cancel_keeps_recording():
    session = FakeSession()
    session.cancel = None
    ctl, clock, _ = make_controller(session=session)
    ctl.press()
    ctl.cancel()
    assert ctl.recording
    clock.now = 0.1
    ctl.release()
    assert session.calls == ["start", "stop"]


def test_feedback_survives_handler_errors():
    seen = []

    def boom(state, detail):
        raise RuntimeError("no display")

    fb = Feedback(
        boom,
        lambda state, detail: seen.append(state),
    )
    fb.show(
        "done",
        "hi",
    )
    assert seen == [State.DONE]


def test_make_feedback_auto_without_display_is_silent():
    fb = make_feedback(
        FeedbackKind.AUTO,
        environ={},
        which=lambda name: "/usr/bin/" + name,
    )
    assert fb._handlers == ()


def test_notify_sender_replaces_previous_popup():
    calls = []

    class Done:
        stdout = "42\n"

    def run(args, **kwargs):
        calls.append(args)
        return Done()

    send = NotifySender(run=run)
    send(
        State.RECORDING,
        "",
    )
    send(
        State.DONE,
        "你好",
    )
    send._queue.join()
    assert "--replace-id" not in calls[0]
    assert calls[1][-4:] == [
        "--replace-id",
        "42",
        "Manuo: done",
        "你好",
    ]


def test_cue_tone_is_short_float32():
    tone = cue_tone((440.0, 330.0))
    assert tone.dtype == np.float32
    assert len(tone) == 2 * int(22050 * 0.07)
    assert np.abs(tone).max() <= 0.2


def test_history_sink_saves_and_repeats(tmp_path):
    inner = ListSink()
    sink = HistorySink(inner)
    assert not sink.repeat()
    sink.write("第一句")
    sink.write("second")
    assert sink.repeat()
    assert inner.texts == ["第一句", "second", "second"]
    assert history_path() == (
        tmp_path / ".local/share/manuo/history.jsonl"
    )
    texts = [e["text"] for e in read_history()]
    assert texts == ["第一句", "second"]
    assert read_history(limit=1)[0]["text"] == "second"


def test_history_can_be_disabled(monkeypatch):
    monkeypatch.setenv(
        "MANUO_HISTORY",
        "0",
    )
    cfg = load_config()
    sink = HistorySink(
        ListSink(),
        save=cfg.history,
    )
    sink.write("secret")
    assert read_history() == []


def test_history_cli_prints_entries(capsys):
    from manuo.cli import main

    path = history_path()
    path.parent.mkdir(parents=True)
    path.write_text(
        json.dumps({"ts": "2026-10-04T09:00:00", "text": "a"})
        + "\nnot json\n"
        + json.dumps({"ts": "2026-10-04T09:01:00", "text": "b"})
        + "\n",
        encoding="utf-8",
    )
    main(["history", "-n", "1"])
    assert capsys.readouterr().out == "2026-10-04 09:01:00  b\n"


def test_config_ux_defaults_and_overrides(monkeypatch):
    cfg = load_config()
    assert cfg.trigger is Trigger.HOLD
    assert cfg.min_duration == 0.3
    assert cfg.feedback is FeedbackKind.AUTO
    assert not cfg.beep
    assert cfg.history
    assert cfg.repeat_hotkey is None
    monkeypatch.setenv(
        "MANUO_TRIGGER",
        "toggle",
    )
    monkeypatch.setenv(
        "MANUO_MIN_DURATION",
        "0.5",
    )
    monkeypatch.setenv(
        "MANUO_BEEP",
        "1",
    )
    cfg = load_config(
        feedback="none",
        repeat_hotkey="ctrl+button9",
    )
    assert cfg.trigger is Trigger.TOGGLE
    assert cfg.min_duration == 0.5
    assert cfg.beep
    assert cfg.feedback is FeedbackKind.NONE
    assert cfg.repeat_hotkey.ctrl


def test_banner_lists_key_settings():
    cfg = load_config(
        model="fake",
        trigger="toggle",
        repeat_hotkey="button9",
    )
    banner = format_banner(cfg)
    assert "fake" in banner
    assert "tap Shift + mouse button8 to start" in banner
    assert "repeat   mouse button9" in banner
    assert "Esc" in banner


class ArraySource:
    def __init__(self, seconds: float) -> None:
        self.audio = np.zeros(
            int(seconds * 16000),
            dtype=np.float32,
        )

    def start(self) -> None:
        pass

    def stop(self) -> None:
        pass

    def read_all(self):
        return self.audio


class TextBackend:
    name = "text"

    def __init__(self, text: str) -> None:
        self.text = text

    def transcribe(
        self,
        audio,
        sample_rate,
    ) -> str:
        if self.text == "boom":
            raise RuntimeError("boom")
        return self.text


def run_batch(text: str):
    events = Events()
    sink = ListSink()
    session = BatchSession(
        ArraySource(1.0),
        TextBackend(text),
        sink,
        on_state=events.show,
    )
    session.start()
    session.stop()
    for _ in range(200):
        if events.seen and not session.busy:
            break
        time.sleep(0.01)
    return events, sink


def test_batch_session_reports_done():
    events, sink = run_batch("hello")
    assert events.seen == [(State.DONE, "hello")]
    assert sink.texts == ["hello"]


def test_batch_session_reports_empty_and_error():
    events, _ = run_batch("")
    assert events.states == [State.EMPTY]
    events, _ = run_batch("boom")
    assert events.seen[-1] == (State.ERROR, "boom")


def test_batch_session_cancel_skips_transcription():
    events = Events()
    sink = ListSink()
    session = BatchSession(
        ArraySource(1.0),
        TextBackend("hello"),
        sink,
        on_state=events.show,
    )
    session.start()
    session.cancel("esc")
    assert not session.recording
    assert sink.texts == []
    assert events.seen == []


def test_batch_session_reports_audio_read_error():
    class BrokenSource(ArraySource):
        def read_all(self):
            raise OSError("device gone")

    events = Events()
    session = BatchSession(
        BrokenSource(1.0),
        TextBackend("hello"),
        ListSink(),
        on_state=events.show,
    )
    session.start()
    session.stop()
    assert events.seen == [(State.ERROR, "device gone")]


def test_play_cue_swallows_audio_errors(monkeypatch):
    class NoAudio:
        def play(self, *args):
            raise OSError("no output device")

    monkeypatch.setitem(
        sys.modules,
        "sounddevice",
        NoAudio(),
    )
    play_cue(State.RECORDING)


def test_history_file_is_private(tmp_path):
    path = tmp_path / "h.jsonl"
    append_history(
        "secret",
        path,
    )
    assert path.stat().st_mode & 0o777 == 0o600
