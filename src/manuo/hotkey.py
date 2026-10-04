"""Hotkey parsing and X11 grab helpers."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import TYPE_CHECKING

from manuo.log import log

if TYPE_CHECKING:
    from pynput import mouse

# pynput on X11 numbers the side buttons; x1/x2 exist only on win32.
MOUSE_BUTTON_ALIASES = {
    "x1": "button8",
    "back": "button8",
    "x2": "button9",
    "forward": "button9",
    "button8": "button8",
    "button9": "button9",
    "middle": "middle",
    "left": "left",
    "right": "right",
}

KNOWN_BUTTONS = frozenset(MOUSE_BUTTON_ALIASES) | frozenset(
    MOUSE_BUTTON_ALIASES.values()
)
# Grabbing these would swallow every ordinary click.
PRIMARY_BUTTONS = frozenset({"left", "right", "middle"})


@dataclass(frozen=True)
class HotkeySpec:
    """Hold-to-record hotkey: optional modifiers + mouse button."""

    button: str
    shift: bool = False
    ctrl: bool = False
    alt: bool = False

    def label(self) -> str:
        parts: list[str] = []
        if self.ctrl:
            parts.append("Ctrl")
        if self.alt:
            parts.append("Alt")
        if self.shift:
            parts.append("Shift")
        parts.append(f"mouse {self.button}")
        return " + ".join(parts)


def parse_hotkey(spec: str) -> HotkeySpec:
    """Parse ``shift+button8``, ``ctrl+alt+button9``, ``button8``."""
    raw = spec.strip().lower().replace(" ", "")
    if not raw:
        raise ValueError("empty hotkey")
    parts = [p for p in raw.split("+") if p]
    if not parts:
        raise ValueError(f"invalid hotkey: {spec!r}")

    shift = ctrl = alt = False
    button: str | None = None
    for part in parts:
        if part in {"shift", "⇧"}:
            shift = True
        elif part in {"ctrl", "control"}:
            ctrl = True
        elif part in {"alt", "option"}:
            alt = True
        elif part in {"cmd", "super", "win", "meta"}:
            raise ValueError(
                f"modifier {part!r} is not supported yet"
            )
        else:
            if button is not None:
                raise ValueError(
                    f"multiple buttons in hotkey: {spec!r}"
                )
            button = part

    if button is None:
        raise ValueError(
            f"hotkey needs a mouse button, got {spec!r}. "
            f"Examples: shift+button8, button8, ctrl+button9"
        )
    resolved = MOUSE_BUTTON_ALIASES.get(button, button)
    if resolved not in KNOWN_BUTTONS and button not in KNOWN_BUTTONS:
        known = ", ".join(sorted(MOUSE_BUTTON_ALIASES))
        raise ValueError(
            f"Unknown mouse button {button!r}. "
            f"Known: {known}"
        )
    return HotkeySpec(
        button=resolved,
        shift=shift,
        ctrl=ctrl,
        alt=alt,
    )


def check_grab(
    spec: HotkeySpec,
    suppress: bool,
) -> None:
    """Refuse to grab a primary button (no click would reach apps)."""
    if suppress and spec.button in PRIMARY_BUTTONS:
        raise ValueError(
            f"Refusing to grab mouse {spec.button}: every click "
            "would be swallowed. Use a side button (button8/"
            "button9) or set MANUO_SUPPRESS_HOTKEY=0."
        )


def is_x11_session() -> bool:
    if os.getenv("XDG_SESSION_TYPE", "").lower() == "wayland":
        return False
    return bool(os.getenv("DISPLAY"))


def resolve_mouse_button(name: str) -> mouse.Button:
    from pynput import mouse

    attr = MOUSE_BUTTON_ALIASES.get(name, name)
    try:
        return getattr(mouse.Button, attr)
    except AttributeError as exc:
        available = [btn.name for btn in mouse.Button]
        raise ValueError(
            f"Unknown mouse button {name!r}. "
            f"Available: {available}"
        ) from exc


class X11HotkeyGrab:
    """Grab a mouse button on X11 so other apps miss it."""

    def __init__(
        self,
        button_code: int,
        *,
        shift: bool = False,
        ctrl: bool = False,
        alt: bool = False,
    ) -> None:
        self.button_code = button_code
        self.shift = shift
        self.ctrl = ctrl
        self.alt = alt
        self.grabbed = False
        self._display = None
        self._root = None
        self._X = None

    def available(self) -> bool:
        if not is_x11_session():
            return False
        try:
            import Xlib.display  # noqa: F401
        except ImportError:
            return False
        return True

    def _ensure_display(self) -> None:
        if self._display is None:
            import Xlib.display
            import Xlib.X

            self._display = Xlib.display.Display()
            self._root = self._display.screen().root
            self._X = Xlib.X

    def _modifier_mask(self) -> int:
        if not (self.shift or self.ctrl or self.alt):
            return self._X.AnyModifier
        mask = 0
        if self.shift:
            mask |= self._X.ShiftMask
        if self.ctrl:
            mask |= self._X.ControlMask
        if self.alt:
            mask |= self._X.Mod1Mask
        return mask

    def _grab_masks(self) -> list[int]:
        """Modifier mask plus CapsLock/NumLock variants.

        X11 grabs match modifiers exactly, so without these the chord
        never fires while NumLock (Mod2) or CapsLock is on.
        """
        mask = self._modifier_mask()
        if mask == self._X.AnyModifier:
            return [mask]
        lock = self._X.LockMask
        num = self._X.Mod2Mask
        return [mask | extra for extra in (0, lock, num, lock | num)]

    def grab(self) -> None:
        if self.grabbed or not self.available():
            return
        try:
            self._ensure_display()
            for modifiers in self._grab_masks():
                self._root.grab_button(
                    self.button_code,
                    modifiers,
                    False,
                    self._X.ButtonPressMask
                    | self._X.ButtonReleaseMask,
                    self._X.GrabModeAsync,
                    self._X.GrabModeAsync,
                    0,
                    0,
                )
            self._display.sync()
            self.grabbed = True
            log(
                f"[Grab] Intercepting mouse button "
                f"{self.button_code} (X11)"
            )
        except Exception as exc:
            log(f"[Grab] Failed to intercept: {exc}")

    def ungrab(self) -> None:
        if not self.grabbed or self._display is None:
            return
        try:
            for modifiers in self._grab_masks():
                self._root.ungrab_button(
                    self.button_code,
                    modifiers,
                )
            self._display.sync()
            log(
                f"[Grab] Released mouse button "
                f"{self.button_code}"
            )
        except Exception as exc:
            log(f"[Grab] Failed to release: {exc}")
        finally:
            self.grabbed = False

    def close(self) -> None:
        self.ungrab()
        if self._display is not None:
            self._display.close()
            self._display = None
