"""Text sinks: clipboard and keyboard paste."""

from __future__ import annotations

import time

import pyperclip
from pynput import keyboard

from manuo.log import log
from manuo.text import convert_script
from manuo.types import ChineseScript

_MODIFIER_KEYS = (
    keyboard.Key.shift,
    keyboard.Key.shift_l,
    keyboard.Key.shift_r,
    keyboard.Key.ctrl,
    keyboard.Key.ctrl_l,
    keyboard.Key.ctrl_r,
    keyboard.Key.alt,
    keyboard.Key.alt_l,
    keyboard.Key.alt_r,
)


def _release_modifiers(kb: keyboard.Controller) -> None:
    for key in _MODIFIER_KEYS:
        try:
            kb.release(key)
        except Exception:
            pass


def _paste_via_ctrl_v(kb: keyboard.Controller) -> None:
    with kb.pressed(keyboard.Key.ctrl):
        kb.press("v")
        kb.release("v")


class ClipboardSink:
    def write(self, text: str) -> None:
        pyperclip.copy(text)
        log("[Paste] Copied to clipboard.")


class PasteSink:
    """Copy to clipboard then send Ctrl+V."""

    def __init__(self) -> None:
        self._kb = keyboard.Controller()

    def write(self, text: str) -> None:
        if not text:
            return
        try:
            _release_modifiers(self._kb)
            pyperclip.copy(text)
            _paste_via_ctrl_v(self._kb)
            log("[Paste] Sent Ctrl+V to focused input.")
        except Exception as exc:
            log(
                f"[Paste] Failed ({exc}). "
                "Text is still on clipboard if copy worked."
            )


class TypeSink:
    """Insert text at the focused cursor without leaving it on the clipboard.

    ``pynput.keyboard.Controller.type()`` remaps X11 keysyms and often
    corrupts CJK / Unicode (wrong or duplicated glyphs). We briefly use
    the clipboard for Ctrl+V, then restore the previous contents.
    """

    _RESTORE_DELAY_S = 0.12

    def __init__(self) -> None:
        self._kb = keyboard.Controller()

    def write(self, text: str) -> None:
        if not text:
            return
        try:
            previous = pyperclip.paste()
        except Exception:
            previous = None
        try:
            _release_modifiers(self._kb)
            pyperclip.copy(text)
            _paste_via_ctrl_v(self._kb)
            log("[Type] Inserted at cursor (clipboard restored).")
        except Exception as exc:
            log(f"[Type] Failed ({exc}).")
            return
        # "" also means an image/file clipboard: restoring it would wipe it.
        if not previous:
            return
        try:
            # Give the focused app time to read the clipboard.
            time.sleep(self._RESTORE_DELAY_S)
            pyperclip.copy(previous)
        except Exception as exc:
            log(f"[Type] Could not restore clipboard ({exc}).")


class StdoutSink:
    def write(self, text: str) -> None:
        log(f"[Text] {text}")


class ScriptSink:
    """Convert Chinese script, then forward to an inner sink."""

    def __init__(
        self,
        inner,
        script: ChineseScript,
    ) -> None:
        self._inner = inner
        self._script = script

    def write(self, text: str) -> None:
        self._inner.write(
            convert_script(text, self._script)
        )
