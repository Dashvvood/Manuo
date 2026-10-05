"""Shared fixtures: isolated env and synthesized audio."""

from __future__ import annotations

import os
import wave

import numpy as np
import pytest


@pytest.fixture(autouse=True)
def isolated_env(
    monkeypatch,
    tmp_path,
):
    """Drop MANUO_* vars and point HOME at a temp dir."""
    for name in list(os.environ):
        if name.startswith("MANUO_"):
            monkeypatch.delenv(name)
    monkeypatch.setenv("HOME", str(tmp_path))


def write_wav(
    path,
    seconds: float,
    rate: int = 16000,
    channels: int = 1,
):
    """Write a 440 Hz int16 sine wave and return ``path``."""
    t = np.arange(int(seconds * rate)) / rate
    tone = 0.3 * np.sin(2 * np.pi * 440 * t)
    pcm = np.repeat(
        tone[:, None],
        channels,
        axis=1,
    )
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes((pcm * 32767).astype("<i2").tobytes())
    return path


@pytest.fixture
def wav_path(tmp_path):
    """1.5 s, 16 kHz mono sine."""
    return write_wav(
        tmp_path / "tone.wav",
        1.5,
    )


@pytest.fixture
def wav_44k_stereo(tmp_path):
    """1.5 s, 44.1 kHz stereo sine (needs downmix + resample)."""
    return write_wav(
        tmp_path / "tone44k.wav",
        1.5,
        rate=44100,
        channels=2,
    )
