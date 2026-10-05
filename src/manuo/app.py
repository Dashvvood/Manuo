"""Application: wire config → source/backend/session → hotkeys."""

from __future__ import annotations

import threading

from pynput import keyboard, mouse

from manuo.asr import warm_up
from manuo.asr.registry import create_backend
from manuo.audio.base import create_source
from manuo.audio.devices import print_defaults
from manuo.config import Config
from manuo.hotkey import (
    X11HotkeyGrab,
    check_grab,
    is_x11_session,
    resolve_mouse_button,
)
from manuo.log import log
from manuo.output import (
    ClipboardSink,
    PasteSink,
    ScriptSink,
    StdoutSink,
    TypeSink,
)
from manuo.postcheck import PostCheckBackend
from manuo.session import BatchSession
from manuo.session.streaming import StreamingSession
from manuo.types import Mode, OutputKind
from manuo.ux import (
    Controller,
    HistorySink,
    Trigger,
    format_banner,
    make_feedback,
)

_SHIFT = (
    keyboard.Key.shift,
    keyboard.Key.shift_l,
    keyboard.Key.shift_r,
)
_CTRL = (
    keyboard.Key.ctrl,
    keyboard.Key.ctrl_l,
    keyboard.Key.ctrl_r,
)
_ALT = (
    keyboard.Key.alt,
    keyboard.Key.alt_l,
    keyboard.Key.alt_r,
)


class App:
    def __init__(self, config: Config) -> None:
        self.config = config
        hk = config.hotkey
        check_grab(hk, config.suppress_hotkey)
        self.trigger_button = resolve_mouse_button(hk.button)
        self.hotkey_grab = X11HotkeyGrab(
            button_code=self.trigger_button.value,
            shift=hk.shift,
            ctrl=hk.ctrl,
            alt=hk.alt,
        )
        self.shift_pressed = False
        self.ctrl_pressed = False
        self.alt_pressed = False
        # Physical trigger button is down (may be before modifiers).
        self._trigger_held = False
        # Full hotkey chord is active and recording.
        self._chord_active = False

        self._print_hotkey_help()
        print_defaults()

        backend = create_backend(
            config.model,
            device=config.device,
            language=config.language,
            model_id=config.model_id,
            provider=config.provider,
        )
        # Set on the inner backend: the wrapper does not forward writes.
        if config.cache_dir and hasattr(
            backend,
            "cache_dir",
        ):
            backend.cache_dir = config.cache_dir
        self.backend = PostCheckBackend(
            backend,
            config.postcheck,
            config.script,
            vad_dbfs=config.vad_dbfs,
        )
        self.backend.load()
        # The inner backend: the wrapper's silence gate would skip it.
        warm_up(
            backend,
            config.sample_rate,
        )

        self.source = create_source(
            config.input,
            sample_rate=config.sample_rate,
        )
        self.feedback = make_feedback(
            config.feedback,
            beep=config.beep,
        )
        self.history = HistorySink(
            self._make_sink(config.output),
            save=config.history,
        )
        self.sink = ScriptSink(
            self.history,
            config.script,
        )
        self.session = self._make_session()
        self.controller = Controller(
            self.session,
            self.feedback,
            trigger=config.trigger,
            min_duration=config.min_duration,
        )
        rk = config.repeat_hotkey
        self.repeat_button = (
            resolve_mouse_button(rk.button) if rk else None
        )

        if config.suppress_hotkey and not self._needs_modifier():
            self.hotkey_grab.grab()

    def _needs_modifier(self) -> bool:
        hk = self.config.hotkey
        return hk.shift or hk.ctrl or hk.alt

    @staticmethod
    def _make_sink(kind: OutputKind):
        if kind is OutputKind.PASTE:
            return PasteSink()
        if kind is OutputKind.CLIPBOARD:
            return ClipboardSink()
        if kind is OutputKind.TYPE:
            return TypeSink()
        if kind is OutputKind.STDOUT:
            return StdoutSink()
        raise ValueError(f"Unknown output: {kind}")

    def _make_session(self):
        if self.config.mode is Mode.STREAMING:
            output = self.config.stream_output
            # Mid-hold writes release modifiers (stopping a modifier
            # hotkey); a clipboard keeps only the last fragment.
            if output == "incremental" and (
                self._needs_modifier()
                or self.config.output is OutputKind.CLIPBOARD
            ):
                log(
                    "[Warn] incremental output needs a modifier-free "
                    "hotkey and paste/type output; using final."
                )
                output = "final"
            # Batch-only backends stream via re-decoding.
            return StreamingSession(
                self.source,
                self.backend,
                self.sink,
                sample_rate=self.config.sample_rate,
                output=output,
                on_state=self._on_state,
                vad_dbfs=self.config.vad_dbfs,
            )
        return BatchSession(
            self.source,
            self.backend,
            self.sink,
            sample_rate=self.config.sample_rate,
            on_state=self._on_state,
        )

    def _on_state(
        self,
        state: str,
        detail: str = "",
    ) -> None:
        if state == "done":
            # Show the text as pasted (after script conversion).
            detail = self.history.last_text
        self.feedback.show(
            state,
            detail,
        )

    def _print_hotkey_help(self) -> None:
        label = self.config.hotkey.label()
        if self.config.trigger is Trigger.TOGGLE:
            log(f"[Hotkey] Tap {label} to start, tap again to stop.")
        else:
            log(
                f"[Hotkey] Hold {label} "
                "(either order), release either to transcribe."
            )
        if self.config.suppress_hotkey:
            if is_x11_session():
                log(
                    "[Hotkey] X11 grab enabled: "
                    "side button will not reach other apps."
                )
            else:
                log(
                    "[Hotkey] Wayland: cannot block side "
                    "buttons in-app; remap with "
                    "input-remapper/keyd if needed."
                )

    def _hotkey_ready(self) -> bool:
        hk = self.config.hotkey
        if hk.shift and not self.shift_pressed:
            return False
        if hk.ctrl and not self.ctrl_pressed:
            return False
        if hk.alt and not self.alt_pressed:
            return False
        return True

    def _try_start_chord(self, reason: str) -> None:
        if self._chord_active or not self._trigger_held:
            return
        if not self._hotkey_ready():
            return
        self._chord_active = True
        self.controller.press(reason)

    def _stop_chord(self, reason: str) -> None:
        if not self._chord_active:
            return
        self._chord_active = False
        # Toggle mode ignores releases; the next tap stops.
        self.controller.release(reason)

    def _update_hotkey_grab(self) -> None:
        if not self.config.suppress_hotkey:
            return
        if not self.hotkey_grab.available():
            return
        if not self._needs_modifier():
            return
        if self._hotkey_ready():
            self.hotkey_grab.grab()
        else:
            self.hotkey_grab.ungrab()

    def on_key_press(self, key) -> None:
        if key == keyboard.Key.esc:
            self.controller.cancel("Esc")
            return
        changed = False
        if key in _SHIFT:
            self.shift_pressed = True
            changed = True
        elif key in _CTRL:
            self.ctrl_pressed = True
            changed = True
        elif key in _ALT:
            self.alt_pressed = True
            changed = True
        if not changed:
            return
        self._update_hotkey_grab()
        btn = self.config.hotkey.button
        self._try_start_chord(f"modifier + {btn}")

    def on_key_release(self, key) -> None:
        changed = False
        if key in _SHIFT:
            self.shift_pressed = False
            changed = True
        elif key in _CTRL:
            self.ctrl_pressed = False
            changed = True
        elif key in _ALT:
            self.alt_pressed = False
            changed = True
        if not changed:
            return
        self._update_hotkey_grab()
        if self._needs_modifier() and not self._hotkey_ready():
            self._stop_chord("modifier released")

    def on_mouse_click(
        self,
        x: int,
        y: int,
        button: mouse.Button,
        pressed: bool,
    ) -> None:
        del x, y
        if pressed and self._is_repeat(button):
            threading.Thread(
                target=self._repeat_last,
                daemon=True,
            ).start()
            return
        if button != self.trigger_button:
            return
        btn = self.config.hotkey.button
        if pressed:
            self._trigger_held = True
            self._try_start_chord(f"{btn} pressed")
            return
        self._trigger_held = False
        self._stop_chord(f"{btn} released")

    def _is_repeat(self, button: mouse.Button) -> bool:
        rk = self.config.repeat_hotkey
        if rk is None or button != self.repeat_button:
            return False
        return (
            rk.shift == self.shift_pressed
            and rk.ctrl == self.ctrl_pressed
            and rk.alt == self.alt_pressed
        )

    def _repeat_last(self) -> None:
        if self.history.repeat():
            log("[Repeat] Sent the last result again.")
        else:
            log("[Repeat] Nothing to repeat yet.")

    def run(self) -> None:
        device = getattr(self.backend, "device", None)
        log(
            format_banner(
                self.config,
                device=str(device) if device else None,
            )
        )
        kb = keyboard.Listener(
            on_press=self.on_key_press,
            on_release=self.on_key_release,
        )
        ms = mouse.Listener(on_click=self.on_mouse_click)
        kb.start()
        ms.start()
        try:
            kb.join()
        finally:
            self.hotkey_grab.close()
            ms.stop()
            self.backend.unload()


def run(config: Config) -> None:
    App(config).run()
