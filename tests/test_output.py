"""Script conversion and output sinks with stubbed pynput/clipboard."""

from __future__ import annotations

import importlib
import sys
from contextlib import contextmanager
from types import ModuleType, SimpleNamespace

import pytest

from manuo.text import convert_script
from manuo.types import ChineseScript

_KEYS = (
    "shift",
    "shift_l",
    "shift_r",
    "ctrl",
    "ctrl_l",
    "ctrl_r",
    "alt",
    "alt_l",
    "alt_r",
)


def test_convert_script_changes_characters_only():
    # zh-tw would turn 软件 into 軟體 (a different word)
    assert convert_script(
        "软件内存",
        ChineseScript.TRADITIONAL,
    ) == "軟件內存"
    assert convert_script(
        "軟體記憶體",
        ChineseScript.SIMPLIFIED,
    ) == "软体记忆体"


def test_convert_script_empty():
    assert convert_script(
        "",
        ChineseScript.SIMPLIFIED,
    ) == ""


class FakeKeyboard:
    def __init__(self) -> None:
        self.events: list[tuple[str, str]] = []

    def press(self, key) -> None:
        self.events.append(("press", key))

    def release(self, key) -> None:
        self.events.append(("release", key))

    @contextmanager
    def pressed(self, key):
        self.press(key)
        try:
            yield
        finally:
            self.release(key)


class FakeClipboard:
    def __init__(self, value: str) -> None:
        self.value = value
        self.copies: list[str] = []

    def copy(self, text: str) -> None:
        self.value = text
        self.copies.append(text)

    def paste(self) -> str:
        return self.value


@pytest.fixture
def output(monkeypatch):
    """Import ``manuo.output`` without a display."""
    keyboard = ModuleType("pynput.keyboard")
    keyboard.Key = SimpleNamespace(**{k: k for k in _KEYS})
    keyboard.Controller = FakeKeyboard
    pynput = ModuleType("pynput")
    pynput.keyboard = keyboard
    monkeypatch.setitem(sys.modules, "pynput", pynput)
    monkeypatch.setitem(sys.modules, "pynput.keyboard", keyboard)
    sys.modules.pop("manuo.output", None)
    module = importlib.import_module("manuo.output")
    monkeypatch.setattr(module.TypeSink, "_RESTORE_DELAY_S", 0)
    yield module
    sys.modules.pop("manuo.output", None)


def use_clipboard(
    monkeypatch,
    module,
    value: str,
) -> FakeClipboard:
    clip = FakeClipboard(value)
    monkeypatch.setattr(module, "pyperclip", clip)
    return clip


CTRL_V = [
    ("press", "ctrl"),
    ("press", "v"),
    ("release", "v"),
    ("release", "ctrl"),
]


def test_paste_sink_copies_and_sends_ctrl_v(
    monkeypatch,
    output,
):
    clip = use_clipboard(
        monkeypatch,
        output,
        "old",
    )
    sink = output.PasteSink()
    sink.write("你好")
    assert clip.value == "你好"
    # Held modifiers are released first so Ctrl+V is not Ctrl+Shift+V
    released = [("release", k) for k in _KEYS]
    assert sink._kb.events == released + CTRL_V


def test_paste_sink_skips_empty_text(
    monkeypatch,
    output,
):
    clip = use_clipboard(
        monkeypatch,
        output,
        "old",
    )
    sink = output.PasteSink()
    sink.write("")
    assert clip.copies == []
    assert sink._kb.events == []


def test_clipboard_sink_only_copies(
    monkeypatch,
    output,
):
    clip = use_clipboard(
        monkeypatch,
        output,
        "old",
    )
    output.ClipboardSink().write("hi")
    assert clip.copies == ["hi"]


def test_type_sink_restores_previous_clipboard(
    monkeypatch,
    output,
):
    clip = use_clipboard(
        monkeypatch,
        output,
        "old",
    )
    sink = output.TypeSink()
    sink.write("hi")
    assert clip.copies == ["hi", "old"]
    assert sink._kb.events[-4:] == CTRL_V


def test_type_sink_does_not_leave_text_on_empty_clipboard(
    monkeypatch,
    output,
):
    # copy(text) already replaced any image clipboard, so skipping
    # the restore would only leave the dictated text behind.
    clip = use_clipboard(
        monkeypatch,
        output,
        "",
    )
    output.TypeSink().write("hi")
    assert clip.copies == ["hi", ""]


def test_stdout_sink_prints_text(
    output,
    capsys,
):
    output.StdoutSink().write("hi")
    assert "hi" in capsys.readouterr().out


def test_script_sink_converts_before_forwarding(output):
    texts: list[str] = []
    inner = SimpleNamespace(write=texts.append)
    sink = output.ScriptSink(
        inner,
        ChineseScript.SIMPLIFIED,
    )
    sink.write("這是測試")
    assert texts == ["这是测试"]
