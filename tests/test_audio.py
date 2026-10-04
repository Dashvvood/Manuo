"""Mic stream cleanup and device listing with a fake sounddevice."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from manuo.audio import devices, mic


class FakeStream:
    instances: list[FakeStream] = []
    fail_start = False
    fail_stop = False

    def __init__(self, **kwargs) -> None:
        self.closed = False
        FakeStream.instances.append(self)

    def start(self) -> None:
        if self.fail_start:
            raise RuntimeError("device unplugged")

    def stop(self) -> None:
        if self.fail_stop:
            raise RuntimeError("device unplugged")

    def close(self) -> None:
        self.closed = True


@pytest.fixture
def fake_stream(monkeypatch):
    monkeypatch.setattr(FakeStream, "instances", [])
    monkeypatch.setattr(mic.sd, "InputStream", FakeStream)
    return FakeStream


def test_mic_start_failure_closes_stream(
    monkeypatch,
    fake_stream,
):
    monkeypatch.setattr(fake_stream, "fail_start", True)
    source = mic.MicSource()
    with pytest.raises(RuntimeError):
        source.start()
    assert fake_stream.instances[0].closed
    assert source._stream is None
    assert not source._recording


def test_mic_stop_failure_still_closes_stream(
    monkeypatch,
    fake_stream,
):
    source = mic.MicSource()
    source.start()
    monkeypatch.setattr(fake_stream, "fail_stop", True)
    with pytest.raises(RuntimeError):
        source.stop()
    assert fake_stream.instances[0].closed
    assert source._stream is None
    # The next press opens a fresh stream instead of reusing a dead one
    monkeypatch.setattr(fake_stream, "fail_stop", False)
    source.start()
    source.stop()
    assert len(fake_stream.instances) == 2


class FakeSD:
    def __init__(
        self,
        devs,
        default=(0, 1),
    ) -> None:
        self._devs = devs
        self.default = SimpleNamespace(device=default)

    def query_devices(self, index=None):
        return self._devs if index is None else self._devs[index]

    def query_hostapis(self):
        return [{"name": "ALSA"}]


def dev(
    name: str,
    ins: int,
    outs: int,
) -> dict:
    return {
        "name": name,
        "max_input_channels": ins,
        "max_output_channels": outs,
        "hostapi": 0,
    }


def test_find_loopback_device_picks_input_monitor(monkeypatch):
    fake = FakeSD(
        [
            dev("Built-in Mic", 2, 0),
            dev("Monitor speakers", 0, 2),
            dev("Monitor of Built-in Audio", 2, 0),
        ],
    )
    monkeypatch.setattr(devices, "sd", fake)
    assert devices.find_loopback_device() == 2


def test_find_loopback_device_none(monkeypatch):
    fake = FakeSD([dev("Built-in Mic", 2, 0)])
    monkeypatch.setattr(devices, "sd", fake)
    assert devices.find_loopback_device() is None


def test_list_devices_marks_defaults(
    monkeypatch,
    capsys,
):
    fake = FakeSD(
        [dev("Mic", 1, 0), dev("Speakers", 0, 2)],
    )
    monkeypatch.setattr(devices, "sd", fake)
    devices.list_devices()
    out = capsys.readouterr().out.splitlines()
    assert out == [
        "  [0] Mic (in=1, out=0) [default-in]",
        "  [1] Speakers (in=0, out=2) [default-out]",
    ]


def test_mic_chunks_flush_frames_buffered_before_stop(fake_stream):
    def frame(n: int) -> np.ndarray:
        return np.ones((n, 1), dtype=np.float32)

    source = mic.MicSource()
    source.start()
    source._callback(frame(100), 100, None, None)
    chunks = source.chunks()
    assert len(next(chunks).pcm) == 100
    # Frames that arrive while the consumer is busy, then stop().
    source._callback(frame(50), 50, None, None)
    source.stop()
    assert [len(c.pcm) for c in chunks] == [50]
