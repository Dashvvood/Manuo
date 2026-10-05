"""Factory for audio sources."""

from __future__ import annotations

from manuo.audio.mic import MicSource
from manuo.audio.system import SystemSource
from manuo.types import InputKind


def create_source(
    kind: InputKind,
    sample_rate: int = 16000,
    device: int | str | None = None,
):
    if kind is InputKind.MIC:
        return MicSource(
            sample_rate=sample_rate,
            device=device,
        )
    if kind is InputKind.SYSTEM:
        return SystemSource(
            sample_rate=sample_rate,
            device=device,
        )
    raise ValueError(f"Unknown input kind: {kind}")
