"""Extra backends and the benchmark, tested without real models."""

from __future__ import annotations

import sys

import numpy as np
import pytest

from conftest import write_wav
from manuo.asr.faster_whisper import FasterWhisperBackend
from manuo.asr.registry import create_backend, list_models
from manuo.asr.sensevoice import SenseVoiceBackend, _map_language
from manuo.bench import edit_distance, load_set, main, run, tokens


def test_registry_lists_new_backends():
    assert {"sensevoice", "faster-whisper"} <= set(list_models())


def test_create_backend_imports_lazily():
    sv = create_backend(
        "sensevoice",
        device="cpu",
    )
    fw = create_backend(
        "faster-whisper",
        device="cpu",
    )
    assert isinstance(sv, SenseVoiceBackend)
    assert isinstance(fw, FasterWhisperBackend)
    assert fw.model_id == "large-v3-turbo"
    assert "sherpa_onnx" not in sys.modules
    assert "faster_whisper" not in sys.modules


@pytest.mark.parametrize(
    ("language", "expected"),
    [
        ("zh", "zh"),
        ("EN", "en"),
        ("", "auto"),
        ("fr", "auto"),
    ],
)
def test_sensevoice_language_map(
    language,
    expected,
):
    assert _map_language(language) == expected


def test_tokens():
    assert tokens("你好，世界！", "zh") == list("你好世界")
    assert tokens("這是", "zh") == list("这是")
    assert tokens("Hello, World's END.", "en") == [
        "hello",
        "world's",
        "end",
    ]


def test_edit_distance():
    assert edit_distance(list("abc"), list("abc")) == 0
    assert edit_distance(list("abc"), list("axcd")) == 2
    assert edit_distance([], list("ab")) == 2
    assert edit_distance(list("ab"), []) == 2


def _bench_set(tmp_path):
    for lang, ref in (("zh", "fake 1.00s"), ("en", "fake one")):
        folder = tmp_path / "bench" / lang
        folder.mkdir(parents=True)
        write_wav(
            folder / "000.wav",
            1.0,
        )
        (folder / "refs.tsv").write_text(
            f"000.wav\t{ref}\n",
            encoding="utf-8",
        )
    return tmp_path / "bench"


def test_run_with_fake_backend(tmp_path):
    data = _bench_set(tmp_path)
    m = run(
        create_backend(
            "fake",
            device="cpu",
        ),
        {
            "zh": load_set(data / "zh"),
            "en": load_set(data / "en"),
        },
    )
    assert m["zh"] == 0.0
    # hyp "fake 1.00s" vs ref "fake one": 2 edits / 2 words
    assert m["en"] == 1.0
    assert m["load_s"] >= 0
    assert m["first_s"] >= 0
    assert m["rtf"] >= 0


def test_bench_main_prints_row(
    tmp_path,
    capsys,
):
    main(
        [
            "--model",
            "fake",
            "--device",
            "cpu",
            "--data",
            str(_bench_set(tmp_path)),
            "--header",
        ]
    )
    out = capsys.readouterr().out.splitlines()
    assert out[0].startswith("| model |")
    assert out[-1].startswith("| fake | fake {seconds:.2f}s | cpu |")
    assert out[-1].endswith("| 0.0% | 100.0% |")


def test_bench_main_without_data(tmp_path):
    with pytest.raises(SystemExit):
        main(
            [
                "--model",
                "fake",
                "--data",
                str(tmp_path / "missing"),
            ]
        )


def test_whisper_scores_tolerate_missing_keys():
    from manuo.asr.whisper import _scores

    assert _scores([]) is None
    scores = _scores([{"text": "hi"}, {"avg_logprob": -2.0}])
    assert scores["avg_logprob"] == -1.0
    assert scores["no_speech_prob"] == 0.0
    assert scores["compression_ratio"] == 0.0


def test_whisper_language_auto_means_detect():
    from manuo.asr.whisper import WhisperBackend

    calls: list[dict] = []

    class Model:
        def transcribe(self, audio, **kwargs):
            calls.append(kwargs)
            return {"text": "hi", "segments": []}

    backend = WhisperBackend(device="cpu", language="auto")
    backend._model = Model()
    audio = np.zeros(16000, dtype=np.float32)
    assert backend.transcribe(audio, 16000) == "hi"
    backend.language = "zh"
    backend.transcribe(audio, 16000)
    assert [c["language"] for c in calls] == [None, "zh"]


def test_warm_up_decodes_one_second_and_survives_errors(capsys):
    from manuo.asr import warm_up

    class Counting:
        calls: list[float] = []

        def transcribe(self, audio, sample_rate):
            self.calls.append(len(audio) / sample_rate)
            return "x"

    class Broken:
        def transcribe(self, audio, sample_rate):
            raise RuntimeError("no GPU")

    warm_up(Counting(), 16000)
    assert Counting.calls == [1.0]
    warm_up(Broken(), 16000)
    assert "Warm-up failed: no GPU" in capsys.readouterr().out
