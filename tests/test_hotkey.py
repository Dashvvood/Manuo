"""Hotkey parsing and the X11 grab masks (no display needed)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from manuo.hotkey import (
    HotkeySpec,
    X11HotkeyGrab,
    check_grab,
    parse_hotkey,
)


def test_parse_modifiers_and_button():
    spec = parse_hotkey(" Ctrl + Alt + Button9 ")
    assert spec == HotkeySpec(
        button="button9",
        ctrl=True,
        alt=True,
    )
    assert spec.label() == "Ctrl + Alt + mouse button9"


def test_parse_plain_button():
    assert parse_hotkey("button8") == HotkeySpec(button="button8")


@pytest.mark.parametrize(
    ("alias", "button"),
    [
        ("back", "button8"),
        ("forward", "button9"),
        ("x1", "button8"),
        ("x2", "button9"),
    ],
)
def test_side_button_aliases_map_to_x11_names(
    alias,
    button,
):
    # x1/x2 do not exist in pynput's X11 Button enum
    assert parse_hotkey(f"shift+{alias}").button == button


@pytest.mark.parametrize(
    "spec",
    ["", "shift", "button8+button9", "super+button8", "x3", "foo"],
)
def test_parse_rejects_invalid(spec):
    with pytest.raises(ValueError):
        parse_hotkey(spec)


@pytest.mark.parametrize("button", ["left", "right", "middle"])
def test_check_grab_refuses_primary_buttons(button):
    spec = parse_hotkey(f"shift+{button}")
    with pytest.raises(ValueError, match="swallowed"):
        check_grab(spec, True)
    check_grab(spec, False)
    check_grab(parse_hotkey("shift+button8"), True)


class FakeRoot:
    def __init__(self) -> None:
        self.grabbed: list[int] = []
        self.ungrabbed: list[int] = []

    def grab_button(
        self,
        button,
        modifiers,
        *args,
    ) -> None:
        self.grabbed.append(modifiers)

    def ungrab_button(
        self,
        button,
        modifiers,
    ) -> None:
        self.ungrabbed.append(modifiers)


FAKE_X = SimpleNamespace(
    AnyModifier=1 << 15,
    ShiftMask=1,
    LockMask=2,
    ControlMask=4,
    Mod1Mask=8,
    Mod2Mask=16,
    ButtonPressMask=0,
    ButtonReleaseMask=0,
    GrabModeAsync=1,
)


def make_grab(**mods) -> tuple[X11HotkeyGrab, FakeRoot]:
    grab = X11HotkeyGrab(
        8,
        **mods,
    )
    root = FakeRoot()
    grab._display = SimpleNamespace(sync=lambda: None)
    grab._root = root
    grab._X = FAKE_X
    grab.available = lambda: True
    return grab, root


def test_grab_covers_capslock_and_numlock():
    grab, root = make_grab(shift=True)
    grab.grab()
    assert sorted(root.grabbed) == [1, 3, 17, 19]
    grab.ungrab()
    assert sorted(root.ungrabbed) == [1, 3, 17, 19]


def test_grab_without_modifier_uses_any_modifier():
    grab, root = make_grab()
    grab.grab()
    assert root.grabbed == [FAKE_X.AnyModifier]
