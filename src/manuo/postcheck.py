"""Result back-checking: gate, filter, hotwords, normalize, LLM fix."""

from __future__ import annotations

import difflib
import json
import os
import re
import urllib.request
from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import Iterator

import numpy as np

from manuo.log import log
from manuo.session.streaming import (
    DEFAULT_VAD_DBFS,
    EnergyVAD,
    redecode_stream,
)
from manuo.text import convert_script
from manuo.types import AudioChunk, ChineseScript, TranscriptEvent

OFF = float("-inf")
_TRUE = {"1", "true", "yes", "on"}

# Phantom outputs Whisper emits on silence or noise (simplified).
PHANTOMS = (
    "谢谢观看",
    "谢谢大家观看",
    "谢谢收看",
    "感谢观看",
    "请不吝点赞 订阅 转发 打赏支持明镜与点点栏目",
    "明镜需要您的支持 欢迎订阅明镜",
    "字幕由Amara.org社区提供",
    "优优独播剧场——YoYo Television Series Exclusive",
    "Thank you for watching",
    "Thanks for watching",
)

_CJK = "㐀-鿿豈-﫿"
_HALF = ",.?!:;"
_FULL = "，。？！：；"
_SENTENCE = re.compile(r"(?<=[。！？!?\n])|(?<=\.)(?=\s|$)")
_NOISE = re.compile(r"[\W_]+")
_REPEAT = re.compile(r"(.{1,30}?)\1{5,}", re.S)
_TRAILING = "。.，,、；;"
_THINK = re.compile(r"<think>.*?</think>", re.S)

LLM_PROMPT = (
    "You fix speech recognition errors in a transcript. "
    "Only correct misheard words, names and terms. "
    "Do not rephrase, translate, summarize, answer, "
    "add or remove content. Keep the language and "
    "punctuation style. Reply with the corrected "
    "transcript only."
)


@dataclass
class PostCheckConfig:
    silence_dbfs: float = -55.0
    hallucination_filter: bool = True
    hotwords: Path | None = None
    punct_fix: bool = True
    cjk_spacing: bool = False
    trailing_punct: str = "keep"
    llm_url: str | None = None
    llm_model: str = "qwen3.5"
    llm_api_key: str | None = None
    llm_timeout: float = 5.0
    llm_max_edit: float = 0.3
    confidence: str = "warn"


def _bool(raw: str) -> bool:
    return raw.strip().lower() in _TRUE


def parse_switch(raw: str) -> bool:
    """``on`` / ``off`` (also 1/0, true/false) for CLI switches."""
    value = raw.strip().lower()
    if value in _TRUE or value == "on":
        return True
    if value in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"expected on or off, got {raw!r}")


def _choice(*options: str):
    def parse(raw: str) -> str:
        value = raw.strip().lower()
        if value not in options:
            raise ValueError(
                f"expected one of {', '.join(options)}, got {raw!r}"
            )
        return value

    return parse


def dbfs(raw: str) -> float:
    """Parse a dBFS threshold; ``off`` disables the gate."""
    if raw.strip().lower() in {"off", "none", ""}:
        return OFF
    return float(raw)


_PARSERS = {
    "silence_dbfs": dbfs,
    "hallucination_filter": _bool,
    "hotwords": Path,
    "punct_fix": _bool,
    "cjk_spacing": _bool,
    "trailing_punct": _choice("keep", "strip"),
    "llm_timeout": float,
    "llm_max_edit": float,
    "confidence": _choice("off", "warn", "refuse"),
}


def load_postcheck(cli: dict | None = None) -> PostCheckConfig:
    """CLI > ``MANUO_<FIELD>`` env > defaults."""
    cfg = PostCheckConfig()
    cli = cli or {}
    for f in fields(cfg):
        value = cli.get(f.name)
        if value is None:
            raw = os.getenv(f"MANUO_{f.name.upper()}")
            if raw is None:
                continue
            value = _PARSERS.get(f.name, str)(raw)
        setattr(cfg, f.name, value)
    if cfg.llm_url and cfg.llm_url.lower() in {"off", "none"}:
        cfg.llm_url = None
    if cfg.hotwords is None:
        default = Path.home() / ".config/manuo/hotwords.txt"
        cfg.hotwords = default if default.is_file() else None
    return cfg


def add_arguments(parser) -> None:
    g = parser.add_argument_group("result back-check")
    g.add_argument(
        "--silence-dbfs",
        type=dbfs,
        metavar="DB",
        help=(
            "Skip audio whose loudest 30 ms frame is "
            "below DB dBFS (default: -55; off disables)"
        ),
    )
    g.add_argument(
        "--hallucination-filter",
        type=parse_switch,
        metavar="on|off",
        help="Drop phantom phrases and repetition loops (default: on)",
    )
    g.add_argument(
        "--hotwords",
        type=Path,
        metavar="PATH",
        help=(
            "Hotword file (default: "
            "~/.config/manuo/hotwords.txt)"
        ),
    )
    g.add_argument(
        "--punct-fix",
        type=parse_switch,
        metavar="on|off",
        help="Match punctuation width to the script (default: on)",
    )
    g.add_argument(
        "--cjk-spacing",
        type=parse_switch,
        metavar="on|off",
        help="Space between CJK and Latin/digits (default: off)",
    )
    g.add_argument(
        "--trailing-punct",
        choices=["keep", "strip"],
        help="Trailing 。/. policy (default: keep)",
    )
    g.add_argument(
        "--llm-url",
        metavar="URL",
        help=(
            "OpenAI-compatible chat completions URL "
            "for LLM correction; off disables (default: off)"
        ),
    )
    g.add_argument(
        "--llm-model",
        metavar="NAME",
        help="Model name for --llm-url (default: qwen3.5)",
    )
    g.add_argument(
        "--confidence",
        choices=["off", "warn", "refuse"],
        help=(
            "On low backend confidence: log a warning "
            "(default) or drop the text"
        ),
    )


def peak_dbfs(
    audio: np.ndarray,
    sample_rate: int,
) -> float:
    """Loudest 30 ms frame RMS in dBFS (-inf for silence)."""
    pcm = np.asarray(audio, dtype=np.float32).reshape(-1)
    if pcm.size == 0:
        return OFF
    frame = max(int(sample_rate * 0.03), 1)
    frames = np.pad(pcm, (0, -pcm.size % frame)).reshape(-1, frame)
    rms = float(np.sqrt(np.mean(frames**2, axis=1)).max())
    return 20 * np.log10(rms) if rms > 0 else OFF


def _key(text: str) -> str:
    return _NOISE.sub("", text).lower()


_PHANTOM_KEYS = {_key(p) for p in PHANTOMS}


def drop_phantoms(text: str) -> str:
    """Remove sentences that are known phantom outputs."""
    kept = [
        s
        for s in _SENTENCE.split(text)
        if _key(convert_script(s, ChineseScript.SIMPLIFIED))
        not in _PHANTOM_KEYS
    ]
    return "".join(kept).strip()


def collapse_repeats(text: str) -> str:
    """Collapse a unit repeated 6+ times in a row to one copy."""

    def fix(m: re.Match) -> str:
        unit = m.group(1)
        if unit.strip().isdigit() or not unit.strip():
            return m.group(0)
        return unit

    return _REPEAT.sub(fix, text)


def load_hotwords(
    path: Path | None,
) -> tuple[list[str], list[tuple[re.Pattern, str]]]:
    """Parse ``term`` and ``wrong -> right`` lines."""
    words: list[str] = []
    rules: list[tuple[re.Pattern, str]] = []
    if path is None:
        return words, rules
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        wrong, arrow, right = line.partition("->")
        term = (right if arrow else wrong).strip()
        if term not in words:
            words.append(term)
        if arrow and wrong.strip():
            rules.append(
                (
                    _rule(wrong.strip()),
                    term,
                )
            )
    return words, rules


def _rule(wrong: str) -> re.Pattern:
    # Latin edges must not touch other Latin letters or digits.
    pattern = re.escape(wrong)
    if wrong[0].isascii() and wrong[0].isalnum():
        pattern = r"(?<![A-Za-z0-9])" + pattern
    if wrong[-1].isascii() and wrong[-1].isalnum():
        pattern += r"(?![A-Za-z0-9])"
    return re.compile(pattern, re.I)


def apply_rules(
    text: str,
    rules: list[tuple[re.Pattern, str]],
) -> str:
    for pattern, right in rules:
        text = pattern.sub(lambda _: right, text)
    return text


def normalize(
    text: str,
    punct_fix: bool = True,
    cjk_spacing: bool = False,
    trailing_punct: str = "keep",
) -> str:
    if punct_fix:
        if re.search(f"[{_CJK}]", text):
            text = re.sub(
                f"(?<=[{_CJK}])([{re.escape(_HALF)}]) *",
                lambda m: _FULL[_HALF.index(m.group(1))],
                text,
            )
        else:
            text = text.translate(str.maketrans(_FULL, _HALF))
    if cjk_spacing:
        text = re.sub(f"([{_CJK}])([A-Za-z0-9])", r"\1 \2", text)
        text = re.sub(f"([A-Za-z0-9])([{_CJK}])", r"\1 \2", text)
    if trailing_punct == "strip":
        text = text.rstrip().rstrip(_TRAILING)
    return text


def edit_ratio(
    a: str,
    b: str,
) -> float:
    """Levenshtein distance divided by ``len(a)``."""
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(
                min(
                    prev[j] + 1,
                    cur[j - 1] + 1,
                    prev[j - 1] + (ca != cb),
                )
            )
        prev = cur
    return prev[-1] / max(len(a), 1)


def diff(
    a: str,
    b: str,
) -> str:
    ops = difflib.SequenceMatcher(None, a, b).get_opcodes()
    return ", ".join(
        f"{a[i1:i2]!r}->{b[j1:j2]!r}"
        for tag, i1, i2, j1, j2 in ops
        if tag != "equal"
    )


def llm_correct(
    text: str,
    cfg: PostCheckConfig,
    hotwords: list[str],
) -> str:
    """Ask an LLM to fix ASR errors; any failure keeps ``text``."""
    system = LLM_PROMPT
    if hotwords:
        system += " Preferred terms: " + ", ".join(hotwords)
    body = {
        "model": cfg.llm_model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": text},
        ],
        "temperature": 0,
        "max_tokens": 2 * len(text) + 64,
    }
    headers = {"Content-Type": "application/json"}
    if cfg.llm_api_key:
        headers["Authorization"] = f"Bearer {cfg.llm_api_key}"
    request = urllib.request.Request(
        cfg.llm_url,
        data=json.dumps(body).encode(),
        headers=headers,
    )
    try:
        with urllib.request.urlopen(
            request,
            timeout=cfg.llm_timeout,
        ) as resp:
            reply = json.load(resp)
        fixed = reply["choices"][0]["message"]["content"]
        fixed = _THINK.sub("", fixed).strip()
    except Exception as exc:
        log(f"[LLM] Failed ({exc}); keeping ASR text.")
        return text
    if not fixed or fixed == text:
        return text
    ratio = edit_ratio(text, fixed)
    if ratio > cfg.llm_max_edit:
        log(
            f"[LLM] Rejected: edit ratio {ratio:.2f} > "
            f"{cfg.llm_max_edit} ({fixed!r})"
        )
        return text
    log(f"[LLM] {diff(text, fixed)}")
    return fixed


def suspect_reasons(scores: dict | None) -> list[str]:
    """Whisper-style garbage signals (its default thresholds)."""
    if not scores:
        return []
    reasons = []
    if scores.get("avg_logprob", 0.0) < -1.0:
        reasons.append(f"avg_logprob={scores['avg_logprob']:.2f}")
    if scores.get("compression_ratio", 0.0) > 2.4:
        ratio = scores["compression_ratio"]
        reasons.append(f"compression_ratio={ratio:.2f}")
    return reasons


class PostCheckBackend:
    """Wrap an ASR backend and back-check every final transcript.

    Partials get the offline cleaning only; batch-only backends are
    re-decoded here so each partial costs one raw decode, not the
    whole pipeline.
    """

    supports_streaming = True

    def __init__(
        self,
        inner,
        cfg: PostCheckConfig,
        script: ChineseScript = ChineseScript.SIMPLIFIED,
        vad_dbfs: float = DEFAULT_VAD_DBFS,
    ) -> None:
        self.inner = inner
        self.cfg = cfg
        self.script = script
        self.vad_dbfs = vad_dbfs
        self.hotwords, self.rules = load_hotwords(cfg.hotwords)
        self.context = ", ".join(self.hotwords)
        if self.context and hasattr(inner, "context"):
            inner.context = self.context

    def __getattr__(self, name: str):
        return getattr(self.inner, name)

    def transcribe(
        self,
        audio: np.ndarray,
        sample_rate: int,
    ) -> str:
        if self._silent(peak_dbfs(audio, sample_rate)):
            return ""
        text = self.inner.transcribe(
            audio,
            sample_rate,
        )
        reasons = suspect_reasons(
            getattr(self.inner, "last_scores", None)
        )
        if reasons and self.cfg.confidence != "off":
            refuse = self.cfg.confidence == "refuse"
            action = "dropped" if refuse else "kept"
            log(
                f"[Check] Low confidence ({', '.join(reasons)}); "
                f"{action}: {text!r}"
            )
            if refuse:
                return ""
        return self.finish(text)

    def stream(
        self,
        chunks: Iterator[AudioChunk],
    ) -> Iterator[TranscriptEvent]:
        peak = [OFF]

        def watch() -> Iterator[AudioChunk]:
            for chunk in chunks:
                level = peak_dbfs(chunk.pcm, chunk.sample_rate)
                peak[0] = max(peak[0], level)
                yield chunk

        if getattr(self.inner, "supports_streaming", False):
            events = self.inner.stream(watch())
        else:
            events = redecode_stream(
                self.inner,
                watch(),
                vad=EnergyVAD(self.vad_dbfs),
            )
        for event in events:
            if not event.is_final:
                yield replace(event, text=self.clean(event.text))
            elif self._silent(peak[0]):
                yield replace(event, text="")
            else:
                yield replace(event, text=self.finish(event.text))

    def clean(self, text: str) -> str:
        """Deterministic, offline steps (safe for partials)."""
        cfg = self.cfg
        text = convert_script(text, self.script)
        if cfg.hallucination_filter:
            text = collapse_repeats(drop_phantoms(text))
            # Whisper echoes its initial prompt on silence.
            if self.context and text == self.context:
                text = ""
        text = apply_rules(text, self.rules)
        return normalize(
            text,
            punct_fix=cfg.punct_fix,
            cjk_spacing=cfg.cjk_spacing,
            trailing_punct=cfg.trailing_punct,
        )

    def finish(self, text: str) -> str:
        """All steps for a final transcript."""
        before = text
        text = self.clean(text)
        if text and self.cfg.llm_url:
            text = llm_correct(
                text,
                self.cfg,
                self.hotwords,
            )
        if text != before:
            log(f"[Check] {before!r} -> {text!r}")
        return text

    def _silent(self, level: float) -> bool:
        if level >= self.cfg.silence_dbfs:
            return False
        log(
            f"[Check] Near-silent audio ({level:.1f} dBFS < "
            f"{self.cfg.silence_dbfs}); skipped."
        )
        return True
