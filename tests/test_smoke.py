"""Smoke tests: config, registry, file input, fake backend."""

from __future__ import annotations

import numpy as np

from manuo.asr.fake import FakeBackend
from manuo.asr.registry import create_backend, list_models
from manuo.audio.file import FileSource, load_audio
from manuo.cli import main
from manuo.config import load_config
from manuo.session import StreamingSession
from manuo.types import ChineseScript, OutputKind


class ListSink:
    def __init__(self) -> None:
        self.texts: list[str] = []

    def write(self, text: str) -> None:
        self.texts.append(text)


def test_config_defaults():
    cfg = load_config()
    assert cfg.model == "qwen"
    assert cfg.model_id == "Qwen/Qwen3-ASR-1.7B"
    assert cfg.output is OutputKind.PASTE
    assert cfg.script is ChineseScript.SIMPLIFIED


def test_config_env_overrides_default(monkeypatch):
    monkeypatch.setenv("MANUO_MODEL", "qwen")
    monkeypatch.setenv("MANUO_OUTPUT", "clipboard")
    cfg = load_config()
    assert cfg.model == "qwen"
    assert cfg.model_id == "Qwen/Qwen3-ASR-1.7B"
    assert cfg.output is OutputKind.CLIPBOARD


def test_config_cli_overrides_env(monkeypatch):
    monkeypatch.setenv("MANUO_MODEL", "qwen")
    monkeypatch.setenv("MANUO_OUTPUT", "clipboard")
    cfg = load_config(
        model="fake",
        output="stdout",
    )
    assert cfg.model == "fake"
    assert cfg.output is OutputKind.STDOUT


def test_registry_lists_fake():
    assert "fake" in list_models()
    backend = create_backend("fake")
    assert isinstance(backend, FakeBackend)


def test_load_audio_downmixes_and_resamples(wav_44k_stereo):
    audio = load_audio(wav_44k_stereo)
    assert audio.dtype == np.float32
    assert audio.ndim == 1
    assert abs(len(audio) - 24000) <= 1


def test_fake_transcribe_echoes_duration(wav_path):
    backend = FakeBackend()
    audio = load_audio(wav_path)
    assert backend.transcribe(audio, 16000) == "fake 1.50s"
    assert backend.transcribe(audio[:0], 16000) == ""


def test_cli_file_prints_only_text(
    wav_path,
    capsys,
):
    main(["--model", "fake", "--file", str(wav_path)])
    assert capsys.readouterr().out == "fake 1.50s\n"


def test_cli_file_applies_script_conversion(
    wav_path,
    capsys,
):
    main(
        [
            "--model",
            "fake",
            "--model-id",
            "這是測試",
            "--file",
            str(wav_path),
            str(wav_path),
        ]
    )
    assert capsys.readouterr().out == "这是测试\n这是测试\n"


def test_streaming_session_with_fake(wav_path):
    sink = ListSink()
    session = StreamingSession(
        FileSource(wav_path),
        FakeBackend(),
        sink,
    )
    session.start()
    session.stop()
    session.wait()
    assert sink.texts == ["fake 1.50s"]
