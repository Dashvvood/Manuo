"""SenseVoice-Small backend via sherpa-onnx (CPU, int8 ONNX)."""

from __future__ import annotations

import os
from typing import Iterator

import numpy as np

from manuo.asr import StreamingNotSupported
from manuo.log import log
from manuo.types import AudioChunk, TranscriptEvent

DEFAULT_MODEL_ID = (
    "csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17"
)
_LANGUAGES = {"zh", "en", "ja", "ko", "yue"}


class SenseVoiceBackend:
    name = "sensevoice"
    supports_streaming = False

    def __init__(
        self,
        device: str = "cpu",
        language: str = "zh",
        model_id: str | None = None,
    ) -> None:
        # ONNX runs on CPU; ``device`` is accepted for API parity.
        self.device = device
        self.language = language
        self.model_id = model_id or DEFAULT_MODEL_ID
        self._recognizer = None

    def load(self) -> None:
        try:
            import sherpa_onnx
        except ImportError as exc:
            raise ImportError(
                "Install with: uv sync --extra sensevoice"
            ) from exc
        model_dir = _resolve_dir(self.model_id)
        log(f"[ASR] Loading SenseVoice ({self.model_id}) on cpu...")
        self._recognizer = (
            sherpa_onnx.OfflineRecognizer.from_sense_voice(
                model=os.path.join(
                    model_dir,
                    "model.int8.onnx",
                ),
                tokens=os.path.join(
                    model_dir,
                    "tokens.txt",
                ),
                num_threads=min(
                    8,
                    os.cpu_count() or 1,
                ),
                language=_map_language(self.language),
                use_itn=True,
            )
        )
        log("[ASR] SenseVoice ready.")

    def unload(self) -> None:
        self._recognizer = None

    def transcribe(
        self,
        audio: np.ndarray,
        sample_rate: int,
    ) -> str:
        if self._recognizer is None:
            raise RuntimeError("Backend not loaded")
        if audio.size == 0:
            return ""
        stream = self._recognizer.create_stream()
        stream.accept_waveform(
            sample_rate,
            np.squeeze(audio).astype(np.float32),
        )
        self._recognizer.decode_stream(stream)
        return stream.result.text.strip()

    def stream(
        self,
        chunks: Iterator[AudioChunk],
    ) -> Iterator[TranscriptEvent]:
        del chunks
        raise StreamingNotSupported(
            "SenseVoice is batch-only; use --mode batch"
        )


def _resolve_dir(model_id: str) -> str:
    """Return a local dir: ``model_id`` itself or an HF snapshot."""
    if os.path.isdir(model_id):
        return model_id
    from huggingface_hub import snapshot_download

    return snapshot_download(
        model_id,
        allow_patterns=[
            "model.int8.onnx",
            "tokens.txt",
        ],
    )


def _map_language(language: str | None) -> str:
    key = (language or "").strip().lower()
    return key if key in _LANGUAGES else "auto"
