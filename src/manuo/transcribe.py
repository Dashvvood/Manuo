"""Headless transcription of audio files (no hotkey, no mic)."""

from __future__ import annotations

import sys
from contextlib import redirect_stdout

from manuo.asr.registry import create_backend
from manuo.audio.file import load_audio
from manuo.config import Config
from manuo.postcheck import PostCheckBackend
from manuo.text import convert_script


def transcribe_files(
    config: Config,
    paths: list[str],
) -> None:
    """Print one transcript line per file; logs go to stderr."""
    backend = PostCheckBackend(
        create_backend(
            config.model,
            device=config.device,
            language=config.language,
            model_id=config.model_id,
            provider=config.provider,
        ),
        config.postcheck,
        config.script,
    )
    with redirect_stdout(sys.stderr):
        backend.load()
    try:
        for path in paths:
            with redirect_stdout(sys.stderr):
                text = backend.transcribe(
                    load_audio(
                        path,
                        config.sample_rate,
                    ),
                    config.sample_rate,
                )
            print(
                convert_script(
                    text,
                    config.script,
                ),
                flush=True,
            )
    finally:
        backend.unload()
