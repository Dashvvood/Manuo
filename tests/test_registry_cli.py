"""Backend registry and CLI error handling."""

from __future__ import annotations

import sys
from types import ModuleType

import pytest

from manuo.asr import registry
from manuo.cli import main


class Recorder:
    def __init__(self, **kwargs) -> None:
        self.kwargs = kwargs


@pytest.fixture
def fake_qwen(monkeypatch):
    mod = ModuleType("fake_qwen_backend")
    mod.Recorder = Recorder
    monkeypatch.setitem(sys.modules, "fake_qwen_backend", mod)
    monkeypatch.setitem(
        registry.BACKENDS,
        "qwen",
        ("fake_qwen_backend", "Recorder", "qwen-asr"),
    )


def test_create_backend_passes_provider_only_to_qwen(fake_qwen):
    backend = registry.create_backend(
        "Qwen",
        device="cpu",
        model_id="Qwen/Qwen3-ASR-0.6B",
        provider="modelscope",
    )
    assert backend.kwargs == {
        "device": "cpu",
        "language": "zh",
        "model_id": "Qwen/Qwen3-ASR-0.6B",
        "provider": "modelscope",
    }


def test_create_backend_unknown_model():
    with pytest.raises(ValueError, match="Available"):
        registry.create_backend("nope")


def test_create_backend_missing_extra_names_it(monkeypatch):
    monkeypatch.setitem(
        registry.BACKENDS,
        "ghost",
        ("manuo.asr._missing", "Ghost", "ghost-extra"),
    )
    with pytest.raises(ImportError, match="ghost-extra"):
        registry.create_backend("ghost")


def test_cli_startup_error_exits_with_one_line(wav_path):
    # MimoBackend.load() raises NotImplementedError
    with pytest.raises(SystemExit) as exc:
        main(["--model", "mimo", "--file", str(wav_path)])
    assert str(exc.value.code).startswith(
        "[Error] NotImplementedError:"
    )


def test_cli_bad_env_value_exits_cleanly(
    monkeypatch,
    wav_path,
):
    monkeypatch.setenv("MANUO_OUTPUT", "fax")
    with pytest.raises(SystemExit) as exc:
        main(["--model", "fake", "--file", str(wav_path)])
    assert "fax" in str(exc.value.code)


def test_cli_list_models(capsys):
    main(["--list-models"])
    assert "fake" in capsys.readouterr().out.split()


def test_all_extra_installs_every_backend():
    import tomllib
    from pathlib import Path

    from manuo.config import DEFAULT_MODEL

    pyproject = Path(__file__).parents[1] / "pyproject.toml"
    extras = tomllib.loads(pyproject.read_text())["project"][
        "optional-dependencies"
    ]
    (spec,) = extras["all"]
    bundled = set(spec[len("manuo[") : -1].split(","))
    needed = {extra for _, _, extra in registry.BACKENDS.values()}
    assert needed - {""} <= bundled
    assert registry.BACKENDS[DEFAULT_MODEL][2] in bundled


def test_sensevoice_extra_ships_the_onnx_runtime():
    import tomllib
    from pathlib import Path

    pyproject = Path(__file__).parents[1] / "pyproject.toml"
    extras = tomllib.loads(pyproject.read_text())["project"][
        "optional-dependencies"
    ]
    names = {spec.split(">")[0] for spec in extras["sensevoice"]}
    # The sherpa-onnx wheel loads libonnxruntime.so from this package,
    # but uv does not see the dependency, so it must be listed.
    assert "sherpa-onnx-core" in names
