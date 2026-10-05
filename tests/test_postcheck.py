"""Result back-check pipeline: every step, offline."""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

import numpy as np
import pytest
import soundfile as sf

from manuo.asr.fake import FakeBackend
from manuo.audio.file import FileSource
from manuo.cli import main
from manuo.config import load_config
from manuo.postcheck import (
    OFF,
    PostCheckBackend,
    PostCheckConfig,
    apply_rules,
    collapse_repeats,
    drop_phantoms,
    edit_ratio,
    llm_correct,
    load_hotwords,
    load_postcheck,
    normalize,
    peak_dbfs,
)
from manuo.session import StreamingSession
from manuo.types import AudioChunk, TranscriptEvent

RATE = 16000
SILENCE = np.zeros(RATE, dtype=np.float32)
TONE = (
    0.3 * np.sin(2 * np.pi * 440 * np.arange(RATE) / RATE)
).astype(np.float32)


class ListSink:
    def __init__(self) -> None:
        self.texts: list[str] = []

    def write(self, text: str) -> None:
        self.texts.append(text)


class ScoredBackend(FakeBackend):
    """Fake backend that exposes Whisper-like scores."""

    context = ""

    def __init__(
        self,
        text: str,
        scores: dict | None = None,
    ) -> None:
        super().__init__(model_id=text)
        self.last_scores = scores


def check(
    inner,
    **kwargs,
) -> PostCheckBackend:
    return PostCheckBackend(
        inner,
        PostCheckConfig(**kwargs),
    )


@pytest.fixture
def hotwords_file(tmp_path):
    path = tmp_path / "hotwords.txt"
    path.write_text(
        "# my terms\n"
        "Claude Code\n"
        "cloud code -> Claude Code\n"
        "沙姆 -> ShamAPI  # project\n",
        encoding="utf-8",
    )
    return path


def test_peak_dbfs():
    assert peak_dbfs(SILENCE, RATE) == OFF
    assert peak_dbfs(np.zeros(0), RATE) == OFF
    assert peak_dbfs(TONE, RATE) == pytest.approx(-13.5, abs=0.2)


def test_gate_skips_silence_before_decoding():
    assert check(FakeBackend()).transcribe(SILENCE, RATE) == ""
    assert check(FakeBackend()).transcribe(TONE, RATE) == "fake 1.00s"
    ungated = check(
        FakeBackend(),
        silence_dbfs=OFF,
    )
    assert ungated.transcribe(SILENCE, RATE) == "fake 1.00s"


@pytest.mark.parametrize(
    "text, expected",
    [
        ("谢谢观看", ""),
        ("謝謝觀看。", ""),
        ("今天天气不错。谢谢观看。", "今天天气不错。"),
        ("Thank you for watching.", ""),
        ("字幕由Amara.org社区提供", ""),
        (
            "请不吝点赞 订阅 转发 打赏支持明镜与点点栏目",
            "",
        ),
        ("谢谢你帮我看一下", "谢谢你帮我看一下"),
    ],
)
def test_drop_phantoms(
    text,
    expected,
):
    assert drop_phantoms(text) == expected


def test_collapse_repeats():
    assert collapse_repeats("好的" * 10) == "好的"
    assert collapse_repeats("我说" + "对" * 8 + "。") == "我说对。"
    assert collapse_repeats("哈哈哈") == "哈哈哈"
    assert collapse_repeats("10000000") == "10000000"


def test_hotwords_file(hotwords_file):
    words, rules = load_hotwords(hotwords_file)
    assert words == ["Claude Code", "ShamAPI"]
    assert (
        apply_rules("我在用Cloud code写，沙姆也行", rules)
        == "我在用Claude Code写，ShamAPI也行"
    )
    assert apply_rules("cloud codes", rules) == "cloud codes"


def test_hotwords_reach_backend_context(hotwords_file):
    inner = ScoredBackend("用cloud code")
    backend = check(
        inner,
        hotwords=hotwords_file,
    )
    assert inner.context == "Claude Code, ShamAPI"
    assert backend.transcribe(TONE, RATE) == "用Claude Code"


def test_prompt_echo_is_dropped(hotwords_file):
    backend = check(
        ScoredBackend("Claude Code, ShamAPI"),
        hotwords=hotwords_file,
    )
    assert backend.transcribe(TONE, RATE) == ""


@pytest.mark.parametrize(
    "text, kwargs, expected",
    [
        ("你好,世界.", {}, "你好，世界。"),
        ("你好, 世界", {}, "你好，世界"),
        ("版本2.0很好", {}, "版本2.0很好"),
        ("hello，world。", {}, "hello,world."),
        ("你好,世界.", {"punct_fix": False}, "你好,世界."),
        (
            "用Python写3个",
            {"cjk_spacing": True},
            "用 Python 写 3 个",
        ),
        ("好的。", {"trailing_punct": "strip"}, "好的"),
        ("真的吗？", {"trailing_punct": "strip"}, "真的吗？"),
    ],
)
def test_normalize(
    text,
    kwargs,
    expected,
):
    assert normalize(text, **kwargs) == expected


def test_edit_ratio():
    assert edit_ratio("abc", "abc") == 0
    assert edit_ratio("abcd", "abed") == 0.25
    assert edit_ratio("", "x") == 1


class FakeLLM:
    """Local OpenAI-compatible endpoint with a canned reply."""

    def __init__(
        self,
        reply: str,
        delay: float = 0.0,
    ) -> None:
        self.requests: list[dict] = []
        llm = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                size = int(self.headers["Content-Length"])
                llm.requests.append(json.loads(self.rfile.read(size)))
                time.sleep(delay)
                body = json.dumps(
                    {"choices": [{"message": {"content": reply}}]}
                ).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        self.server = HTTPServer(("127.0.0.1", 0), Handler)
        port = self.server.server_address[1]
        self.url = f"http://127.0.0.1:{port}/v1/chat/completions"
        threading.Thread(
            target=self.server.serve_forever,
            daemon=True,
        ).start()

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def fake_llm():
    servers: list[FakeLLM] = []

    def start(
        reply: str,
        delay: float = 0.0,
    ) -> FakeLLM:
        servers.append(FakeLLM(reply, delay))
        return servers[-1]

    yield start
    for server in servers:
        server.close()


def llm_cfg(
    url: str,
    **kwargs,
) -> PostCheckConfig:
    return PostCheckConfig(
        llm_url=url,
        **kwargs,
    )


def test_llm_fixes_text(fake_llm):
    llm = fake_llm("我在用Claude Code写代码")
    fixed = llm_correct(
        "我在用cloud code写代码",
        llm_cfg(llm.url),
        ["Claude Code"],
    )
    assert fixed == "我在用Claude Code写代码"
    sent = llm.requests[0]
    assert sent["model"] == "qwen3.5"
    assert "Claude Code" in sent["messages"][0]["content"]
    assert sent["messages"][1]["content"] == "我在用cloud code写代码"


def test_llm_strips_think_block(fake_llm):
    llm = fake_llm("<think>hmm</think>\n今天天气很好")
    assert (
        llm_correct("今天天汽很好", llm_cfg(llm.url), [])
        == "今天天气很好"
    )


def test_llm_rejects_large_rewrite(fake_llm):
    llm = fake_llm("这是一段完全不同的回答")
    assert (
        llm_correct("今天天汽很好", llm_cfg(llm.url), [])
        == "今天天汽很好"
    )


def test_llm_falls_back_on_timeout(fake_llm):
    llm = fake_llm(
        "今天天气很好",
        delay=1.0,
    )
    cfg = llm_cfg(
        llm.url,
        llm_timeout=0.2,
    )
    assert llm_correct("今天天汽很好", cfg, []) == "今天天汽很好"


def test_llm_falls_back_when_unreachable():
    cfg = llm_cfg("http://127.0.0.1:9/v1/chat/completions")
    assert llm_correct("今天天汽很好", cfg, []) == "今天天汽很好"


def test_llm_runs_on_final_transcript(fake_llm):
    llm = fake_llm("今天天气很好")
    backend = check(
        ScoredBackend("今天天汽很好"),
        llm_url=llm.url,
    )
    assert backend.transcribe(TONE, RATE) == "今天天气很好"


def test_confidence_warn_and_refuse():
    scores = {
        "avg_logprob": -1.4,
        "no_speech_prob": 0.2,
        "compression_ratio": 1.1,
    }
    warn = check(ScoredBackend("嗯", scores))
    refuse = check(
        ScoredBackend("嗯", scores),
        confidence="refuse",
    )
    assert warn.transcribe(TONE, RATE) == "嗯"
    assert refuse.transcribe(TONE, RATE) == ""
    looping = check(
        ScoredBackend("好", {"compression_ratio": 3.0}),
        confidence="refuse",
    )
    assert looping.transcribe(TONE, RATE) == ""


def test_streaming_final_is_checked(tmp_path):
    silent = tmp_path / "silent.wav"
    sf.write(silent, SILENCE, RATE)
    loud = tmp_path / "loud.wav"
    sf.write(loud, TONE, RATE)
    for path, expected in ((silent, []), (loud, ["fake 1.00s"])):
        sink = ListSink()
        session = StreamingSession(
            FileSource(path),
            check(FakeBackend()),
            sink,
        )
        session.start()
        session.stop()
        session.wait()
        assert sink.texts == expected


def tone_chunks(count: int = 10):
    size = RATE // 10
    for i in range(count):
        yield AudioChunk(
            pcm=TONE[i * size : (i + 1) * size],
            sample_rate=RATE,
            channels=1,
        )


class CommittedBackend:
    """Streaming fake whose partials carry a committed prefix."""

    name = "committed"
    supports_streaming = True

    def stream(self, chunks):
        for chunk in chunks:
            del chunk
        yield TranscriptEvent(
            text="hello world",
            is_final=False,
            backend=self.name,
            committed="hello ",
        )
        yield TranscriptEvent(
            text="hello world.",
            is_final=True,
            backend=self.name,
            committed="hello world.",
        )


class CountingBackend:
    """Batch-only fake: one word per 100 ms of audio."""

    name = "counting"
    supports_streaming = False

    def __init__(self) -> None:
        self.calls = 0

    def transcribe(self, audio, sample_rate):
        self.calls += 1
        return " ".join(["word"] * int(len(audio) / sample_rate * 10))


def test_stream_keeps_committed_text():
    events = list(check(CommittedBackend()).stream(tone_chunks()))
    assert [e.committed for e in events] == ["hello ", "hello world."]
    assert events[0].text == "hello world"
    assert events[-1].text == "hello world."


def test_stream_redecodes_batch_backend_once_per_step(monkeypatch):
    inner = CountingBackend()
    finished = []
    monkeypatch.setattr(
        PostCheckBackend,
        "finish",
        lambda self, text: finished.append(text) or text,
    )
    events = list(check(inner).stream(tone_chunks(20)))
    assert inner.calls > 1
    assert finished == [events[-1].text]
    assert events[-1].is_final
    assert events[-1].text.startswith("word word")


def test_config_precedence(monkeypatch):
    assert load_postcheck().silence_dbfs == -55.0
    monkeypatch.setenv("MANUO_SILENCE_DBFS", "off")
    monkeypatch.setenv("MANUO_HALLUCINATION_FILTER", "0")
    monkeypatch.setenv("MANUO_LLM_URL", "http://x/v1")
    cfg = load_config().postcheck
    assert cfg.silence_dbfs == OFF
    assert cfg.hallucination_filter is False
    assert cfg.llm_url == "http://x/v1"
    cli = load_postcheck({"silence_dbfs": -40.0})
    assert cli.silence_dbfs == -40.0


def test_default_hotwords_path(tmp_path):
    assert load_postcheck().hotwords is None
    path = tmp_path / ".config/manuo/hotwords.txt"
    path.parent.mkdir(parents=True)
    path.write_text("ShamAPI\n", encoding="utf-8")
    assert load_postcheck().hotwords == path


def test_cli_file_output_is_checked(
    wav_path,
    hotwords_file,
    capsys,
):
    main(
        [
            "--model",
            "fake",
            "--model-id",
            "cloud code,好的.",
            "--hotwords",
            str(hotwords_file),
            "--file",
            str(wav_path),
        ]
    )
    assert capsys.readouterr().out == "Claude Code,好的。\n"
