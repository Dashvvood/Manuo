"""Shared types for audio and transcription."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import numpy as np


class InputKind(str, Enum):
    MIC = "mic"
    SYSTEM = "system"


class Mode(str, Enum):
    BATCH = "batch"
    STREAMING = "streaming"


class ChineseScript(str, Enum):
    """Output script for Chinese transcripts."""

    SIMPLIFIED = "simplified"
    TRADITIONAL = "traditional"


class ModelProvider(str, Enum):
    """Where to download / resolve model weights."""

    HUGGINGFACE = "huggingface"
    MODELSCOPE = "modelscope"


class OutputKind(str, Enum):
    """Where transcribed text goes."""

    PASTE = "paste"  # clipboard + Ctrl+V
    CLIPBOARD = "clipboard"  # clipboard only
    TYPE = "type"  # at cursor; transient clipboard + restore
    STDOUT = "stdout"  # print only


@dataclass(frozen=True)
class AudioChunk:
    pcm: np.ndarray  # float32, shape (n,) or (n, channels)
    sample_rate: int
    channels: int
    timestamp_ms: int = 0


@dataclass(frozen=True)
class TranscriptEvent:
    text: str
    is_final: bool
    backend: str
    committed: str = ""  # stable prefix of ``text`` (never revised)
