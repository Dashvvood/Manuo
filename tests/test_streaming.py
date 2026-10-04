"""Streaming: LocalAgreement-2, energy VAD and re-decode sessions."""

from __future__ import annotations

import time

import numpy as np
import pytest

from manuo.audio.file import FileSource
from manuo.config import load_config
from manuo.session.streaming import (
    EnergyVAD,
    LocalAgreement,
    StreamingSession,
    fit_columns,
    join_text,
    redecode_stream,
)
from manuo.types import AudioChunk

RATE = 16000
WORDS = "alpha beta gamma delta epsilon zeta eta theta iota".split()
# 2 s speech, 1 s pause, 1 s speech (100 ms chunks).
PATTERN = [True] * 20 + [False] * 10 + [True] * 10
EXPECTED = "alpha beta gamma delta epsilon alpha beta"


class GrowingBackend:
    """Batch-only fake: two words per second of buffered audio."""

    name = "growing"
    supports_streaming = False

    def __init__(self) -> None:
        self.calls = 0

    def transcribe(
        self,
        audio: np.ndarray,
        sample_rate: int,
    ) -> str:
        self.calls += 1
        return " ".join(WORDS[: int(len(audio) / sample_rate * 2)])


def make_chunks(pattern=PATTERN) -> list[AudioChunk]:
    size = RATE // 10
    tone = 0.3 * np.sin(np.arange(size) / 3).astype(np.float32)
    silence = np.zeros(
        size,
        dtype=np.float32,
    )
    return [
        AudioChunk(
            pcm=tone if voiced else silence,
            sample_rate=RATE,
            channels=1,
            timestamp_ms=i * 100,
        )
        for i, voiced in enumerate(pattern)
    ]


class ListSource:
    def __init__(self, chunks) -> None:
        self._chunks = chunks

    def start(self) -> None:
        pass

    def stop(self) -> None:
        pass

    def chunks(self):
        yield from self._chunks


class Recorder:
    def __init__(self) -> None:
        self.writes: list[str] = []

    def write(self, text: str) -> None:
        self.writes.append(text)


def test_local_agreement_commits_shared_prefix():
    agreement = LocalAgreement()
    assert agreement.update("the cat") == ("", "the cat")
    assert agreement.update("the cap sat") == ("the ", "cap sat")
    assert agreement.update("the cap sat on") == (
        "cap sat ",
        "on",
    )
    assert agreement.flush("the cap sat on it") == "on it"


def test_local_agreement_splits_cjk_characters():
    agreement = LocalAgreement()
    agreement.update("你好世")
    assert agreement.update("你好世界") == ("你好世", "界")


def test_join_text_spaces_only_latin_words():
    assert join_text("hello", "world") == "hello world"
    assert join_text("hello ", "world") == "hello world"
    assert join_text("你好", "世界") == "你好世界"
    assert join_text("end", ".") == "end."


def test_energy_vad():
    vad = EnergyVAD()
    chunks = make_chunks([True, False])
    assert vad.is_speech(chunks[0].pcm)
    assert not vad.is_speech(chunks[1].pcm)
    assert not vad.is_speech(np.zeros(0))


def test_redecode_stream_partials_segments_and_final():
    backend = GrowingBackend()
    events = list(
        redecode_stream(
            backend,
            make_chunks(),
        )
    )
    partials = [e for e in events if not e.is_final]
    assert partials[0].text == "alpha"
    assert events[-1].is_final
    assert events[-1].text == EXPECTED
    committed = [e.committed for e in events]
    assert all(
        b.startswith(a) for a, b in zip(committed, committed[1:])
    )
    # The pause closed the first segment before the second began.
    assert "alpha beta gamma delta epsilon" in committed


def test_redecode_stream_skips_silence():
    backend = GrowingBackend()
    events = list(
        redecode_stream(
            backend,
            make_chunks([False] * 30),
        )
    )
    assert backend.calls == 0
    assert [e.text for e in events] == [""]


def test_redecode_stream_bounds_buffer():
    events = list(
        redecode_stream(
            GrowingBackend(),
            make_chunks([True] * 30),
            max_buffer_s=1.0,
        )
    )
    # Each 1 s segment decodes to at most two words.
    assert events[-1].text == "alpha beta alpha beta alpha beta"


def run_session(output: str):
    sink = Recorder()
    events = []
    session = StreamingSession(
        ListSource(make_chunks()),
        GrowingBackend(),
        sink,
        output=output,
        listeners=[events.append],
    )
    session.start()
    session.stop()
    return sink.writes, events, session


def test_session_pastes_final_text_once():
    writes, events, session = run_session("final")
    assert writes == [EXPECTED]
    assert events[-1].is_final
    assert not session.busy
    assert set(session.latency) == {"first_partial_ms", "final_ms"}


def test_session_types_committed_text_incrementally():
    writes, _, _ = run_session("incremental")
    assert len(writes) > 2
    assert "".join(writes) == EXPECTED


def test_file_source_realtime_paces_chunks(wav_path):
    source = FileSource(
        wav_path,
        chunk_ms=500,
        realtime=True,
    )
    began = time.monotonic()
    assert len(list(source.chunks())) == 3
    assert time.monotonic() - began >= 1.4


def test_fit_columns_counts_cjk_as_two():
    assert fit_columns(
        "abc你好",
        5,
    ) == "c你好"
    assert fit_columns(
        "abc",
        5,
    ) == "abc"


@pytest.mark.parametrize(
    ("hotkey", "output", "expected"),
    [
        ("shift+button8", "paste", "final"),
        ("button8", "clipboard", "final"),
        ("button8", "type", "incremental"),
    ],
)
def test_incremental_needs_free_hotkey_and_inserting_sink(
    hotkey,
    output,
    expected,
):
    app_module = pytest.importorskip("manuo.app")
    app = object.__new__(app_module.App)
    app.config = load_config(
        mode="streaming",
        output=output,
        hotkey=hotkey,
        stream_output="incremental",
    )
    app.source = app.backend = app.sink = None
    assert app._make_session().output == expected
