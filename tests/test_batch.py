"""BatchSession state with fake source, backend and sink."""

from __future__ import annotations

import numpy as np

from manuo.session import batch
from manuo.session.batch import BatchSession


class FakeSource:
    def __init__(self, samples: int) -> None:
        self.samples = samples
        self.starts = 0

    def start(self) -> None:
        self.starts += 1

    def stop(self) -> None:
        pass

    def read_all(self) -> np.ndarray:
        return np.zeros(
            self.samples,
            dtype=np.float32,
        )


class FakeBackend:
    def transcribe(
        self,
        audio,
        sample_rate,
    ) -> str:
        return f"{len(audio)}"


class ListSink:
    def __init__(self) -> None:
        self.texts: list[str] = []

    def write(self, text: str) -> None:
        self.texts.append(text)


class HeldThread:
    """Thread stand-in that only runs when the test says so."""

    created: list[HeldThread] = []

    def __init__(
        self,
        target,
        args,
        daemon,
    ) -> None:
        self.run = lambda: target(*args)
        HeldThread.created.append(self)

    def start(self) -> None:
        pass


def make_session(
    monkeypatch,
    samples: int,
) -> tuple[BatchSession, FakeSource, ListSink]:
    monkeypatch.setattr(HeldThread, "created", [])
    monkeypatch.setattr(batch.threading, "Thread", HeldThread)
    source = FakeSource(samples)
    sink = ListSink()
    session = BatchSession(
        source,
        FakeBackend(),
        sink,
    )
    return session, source, sink


def test_busy_is_set_before_worker_runs(monkeypatch):
    session, source, sink = make_session(
        monkeypatch,
        1600,
    )
    session.start()
    session.stop()
    # Worker not scheduled yet: a re-press must still be refused
    assert session.busy
    session.start()
    assert source.starts == 1
    HeldThread.created[0].run()
    assert not session.busy
    assert sink.texts == ["1600"]


def test_empty_recording_does_not_mark_busy(monkeypatch):
    session, source, sink = make_session(
        monkeypatch,
        0,
    )
    session.start()
    session.stop()
    assert not session.busy
    assert HeldThread.created == []
