#!/usr/bin/env python3
"""Hold Shift + mouse side button to record, release to transcribe and paste."""

from __future__ import annotations

import os
import tempfile
import threading
import time
import traceback
import wave
from pathlib import Path

import numpy as np
import pyperclip
import sounddevice as sd
from modelscope.pipelines import pipeline
from modelscope.utils.constant import Tasks
from pynput import keyboard, mouse

try:
    from funasr.utils.postprocess_utils import rich_transcription_postprocess
except ImportError:
    rich_transcription_postprocess = None

SAMPLE_RATE = 16000
MODEL_ID = "iic/SenseVoiceSmall"

# Hotkey: hold Shift + mouse side button
# 先用 mouse_button_probe.py 查看侧键名称，常见: x1/x2 或 button8/button9
MOUSE_BUTTON_NAME = os.getenv("VOICE_INPUT_MOUSE_BUTTON", "button8").lower()
REQUIRE_SHIFT = os.getenv("VOICE_INPUT_REQUIRE_SHIFT", "1") == "1"
# X11 下用 XGrabButton 拦截 Shift+侧键，避免浏览器前进/后退（Wayland 无效）
SUPPRESS_HOTKEY = os.getenv("VOICE_INPUT_SUPPRESS_HOTKEY", "1") == "1"

MOUSE_BUTTON_ALIASES = {
    "x1": "x1",
    "back": "x1",
    "x2": "x2",
    "forward": "x2",
    "button8": "button8",
    "button9": "button9",
    "middle": "middle",
    "left": "left",
    "right": "right",
}


def is_x11_session() -> bool:
    if os.getenv("XDG_SESSION_TYPE", "").lower() == "wayland":
        return False
    return bool(os.getenv("DISPLAY"))


class X11HotkeyGrab:
    """Grab a mouse button on X11 so other apps do not receive it."""

    def __init__(self, button_code: int, require_shift: bool) -> None:
        self.button_code = button_code
        self.require_shift = require_shift
        self.grabbed = False
        self._display = None
        self._root = None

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

    def grab(self) -> None:
        if self.grabbed or not self.available():
            return
        try:
            self._ensure_display()
            modifiers = (
                self._X.ShiftMask
                if self.require_shift
                else self._X.AnyModifier
            )
            # python-xlib: grab_button(button, modifiers, owner_events, event_mask,
            #                         pointer_mode, keyboard_mode, confine_to, cursor)
            self._root.grab_button(
                self.button_code,
                modifiers,
                False,
                self._X.ButtonPressMask | self._X.ButtonReleaseMask,
                self._X.GrabModeAsync,
                self._X.GrabModeAsync,
                0,
                0,
            )
            self._display.sync()
            self.grabbed = True
            log(
                f"[Grab] Intercepting mouse button {self.button_code}"
                f"{' with Shift' if self.require_shift else ''} (X11)"
            )
        except Exception as exc:
            log(f"[Grab] Failed to intercept mouse button: {exc}")

    def ungrab(self) -> None:
        if not self.grabbed or self._display is None:
            return
        try:
            modifiers = (
                self._X.ShiftMask
                if self.require_shift
                else self._X.AnyModifier
            )
            self._root.ungrab_button(self.button_code, modifiers)
            self._display.sync()
            log(f"[Grab] Released mouse button {self.button_code}")
        except Exception as exc:
            log(f"[Grab] Failed to release mouse button: {exc}")
        finally:
            self.grabbed = False

    def close(self) -> None:
        self.ungrab()
        if self._display is not None:
            self._display.close()
            self._display = None


def resolve_mouse_button(name: str) -> mouse.Button:
    attr = MOUSE_BUTTON_ALIASES.get(name, name)
    try:
        return getattr(mouse.Button, attr)
    except AttributeError as exc:
        available = [btn.name for btn in mouse.Button]
        raise ValueError(
            f"Unknown mouse button {name!r}. "
            f"Run mouse_button_probe.py to find your button name. "
            f"Available: {available}"
        ) from exc


def log(message: str) -> None:
    print(message, flush=True)


def setup_cache_dir() -> Path:
    cache_dir = Path(__file__).resolve().parent / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MODELSCOPE_CACHE", str(cache_dir))
    return cache_dir


def save_wav(path: str, audio: np.ndarray, sample_rate: int = SAMPLE_RATE) -> None:
    audio = np.squeeze(audio)
    if audio.size == 0:
        raise ValueError("empty audio")
    pcm = np.clip(audio, -1.0, 1.0)
    pcm = (pcm * 32767).astype(np.int16)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())


def clean_text(raw: object) -> str:
    if isinstance(raw, list) and raw:
        item = raw[0]
        if isinstance(item, dict):
            text = item.get("text") or item.get("sentence") or str(item)
        else:
            text = str(item)
    elif isinstance(raw, dict):
        text = raw.get("text") or raw.get("sentence") or str(raw)
    else:
        text = str(raw)

    if rich_transcription_postprocess is not None:
        return rich_transcription_postprocess(text).strip()
    return text.strip()


class VoiceInputApp:
    def __init__(self, device: str = "cuda:0") -> None:
        setup_cache_dir()

        self.trigger_button = resolve_mouse_button(MOUSE_BUTTON_NAME)
        self.hotkey_grab = X11HotkeyGrab(
            button_code=self.trigger_button.value,
            require_shift=REQUIRE_SHIFT,
        )

        self.shift_pressed = False
        self.side_button_pressed = False
        self.recording = False
        self.frames: list[np.ndarray] = []
        self.stream: sd.InputStream | None = None
        self.lock = threading.Lock()
        self.busy = False
        self.record_started_at = 0.0
        self.keyboard_controller = keyboard.Controller()

        self._print_hotkey_help()
        self._print_audio_devices()
        log("Loading SenseVoice model (first run may download weights)...")
        self.pipeline = pipeline(
            task=Tasks.auto_speech_recognition,
            model=MODEL_ID,
            model_revision="master",
            device=device,
        )
        log("[Ready] Model loaded.")

        if SUPPRESS_HOTKEY and not REQUIRE_SHIFT:
            self.hotkey_grab.grab()

    def _print_hotkey_help(self) -> None:
        shift_part = "Shift + " if REQUIRE_SHIFT else ""
        log(f"[Hotkey] Hold {shift_part}mouse {MOUSE_BUTTON_NAME}, release to transcribe.")
        log("[Hotkey] No characters are typed into the focused input.")
        if SUPPRESS_HOTKEY:
            if is_x11_session():
                log("[Hotkey] X11 grab enabled: Shift+side button will not reach other apps.")
            else:
                log(
                    "[Hotkey] Wayland detected: cannot block side buttons in-app. "
                    "See tips below."
                )
        log(
            "[Tip] To fully avoid browser back/forward, remap side buttons to F13/F14 "
            "with Piper / input-remapper / keyd."
        )
        if SUPPRESS_HOTKEY and is_x11_session():
            log(
                "[Tip] Cursor/Electron often runs on native Wayland and ignores X11 grab. "
                "Browsers may still use XWayland, so only the browser gets blocked. "
                "Fix: launch Cursor with ELECTRON_OZONE_PLATFORM_HINT=x11, "
                "or remap side buttons system-wide (input-remapper/keyd)."
            )

    def _print_audio_devices(self) -> None:
        try:
            default_in, default_out = sd.default.device
            log(f"[Audio] Default input: {sd.query_devices(default_in)['name']}")
            log(f"[Audio] Default output: {sd.query_devices(default_out)['name']}")
        except Exception as exc:
            log(f"[Audio] Failed to query devices: {exc}")

    def _hotkey_ready(self) -> bool:
        return not REQUIRE_SHIFT or self.shift_pressed

    def _set_recording_state(self, recording: bool, reason: str = "") -> None:
        self.recording = recording
        suffix = f" ({reason})" if reason else ""
        log(f"[State] recording={'ON' if recording else 'OFF'}{suffix}")

    def _audio_callback(
        self, indata: np.ndarray, frames: int, time_info, status
    ) -> None:
        del frames, time_info
        if status:
            log(f"[Audio] {status}")
        if self.recording:
            self.frames.append(indata.copy())

    def _start_recording(self, reason: str) -> None:
        with self.lock:
            if self.recording or self.busy:
                log("[State] Cannot start: already recording or transcribing.")
                return
            self.frames = []
            self.record_started_at = time.time()
            try:
                self.stream = sd.InputStream(
                    samplerate=SAMPLE_RATE,
                    channels=1,
                    dtype="float32",
                    callback=self._audio_callback,
                )
                self.stream.start()
            except Exception as exc:
                log(f"[Error] Failed to start microphone: {exc}")
                traceback.print_exc()
                return
            self._set_recording_state(True, reason)

    def _stop_and_transcribe(self, reason: str) -> None:
        with self.lock:
            if not self.recording:
                return
            self._set_recording_state(False, reason)
            if self.stream is not None:
                self.stream.stop()
                self.stream.close()
                self.stream = None
            frames = self.frames
            self.frames = []
            duration = time.time() - self.record_started_at

        samples = sum(frame.shape[0] for frame in frames)
        log(f"[Recording] Stopped. duration={duration:.2f}s, chunks={len(frames)}, samples={samples}")

        if not frames:
            log("[Recording] No audio captured.")
            return

        threading.Thread(
            target=self._transcribe_and_paste,
            args=(frames, duration),
            daemon=True,
        ).start()

    def _transcribe_and_paste(self, frames: list[np.ndarray], duration: float) -> None:
        with self.lock:
            self.busy = True
        log("[State] transcribing=ON")

        wav_path = ""
        try:
            audio = np.concatenate(frames, axis=0)
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                wav_path = tmp.name
            save_wav(wav_path, audio)
            log(f"[Transcribing] wav={wav_path}, duration={duration:.2f}s")

            result = self.pipeline(wav_path)
            log(f"[Result raw] {result!r}")

            text = clean_text(result)
            log(f"[Result text] {text!r}")

            if not text:
                log("[Transcribing] Empty result.")
                return

            try:
                pyperclip.copy(text)
                with self.keyboard_controller.pressed(keyboard.Key.ctrl):
                    self.keyboard_controller.press("v")
                    self.keyboard_controller.release("v")
                log("[Paste] Sent Ctrl+V to focused input.")
            except Exception as exc:
                log(f"[Paste] Failed ({exc}). Text is still printed above.")

            log(f"[Done] {text}")
        except Exception as exc:
            log(f"[Error] Transcription failed: {exc}")
            traceback.print_exc()
        finally:
            if wav_path and os.path.exists(wav_path):
                os.unlink(wav_path)
            with self.lock:
                self.busy = False
            log("[State] transcribing=OFF")

    def _update_hotkey_grab(self) -> None:
        if not SUPPRESS_HOTKEY or not self.hotkey_grab.available():
            return
        if REQUIRE_SHIFT:
            if self.shift_pressed:
                self.hotkey_grab.grab()
            else:
                self.hotkey_grab.ungrab()

    def on_key_press(self, key) -> None:
        if key in (keyboard.Key.shift, keyboard.Key.shift_l, keyboard.Key.shift_r):
            self.shift_pressed = True
            self._update_hotkey_grab()

    def on_key_release(self, key) -> None:
        if key in (keyboard.Key.shift, keyboard.Key.shift_l, keyboard.Key.shift_r):
            self.shift_pressed = False
            self._update_hotkey_grab()
            if self.recording and REQUIRE_SHIFT:
                self.side_button_pressed = False
                self._stop_and_transcribe("Shift released")

    def on_mouse_click(self, x: int, y: int, button: mouse.Button, pressed: bool) -> None:
        del x, y
        if button != self.trigger_button:
            return

        if pressed:
            if not self._hotkey_ready() or self.side_button_pressed:
                return
            self.side_button_pressed = True
            self._start_recording(f"{MOUSE_BUTTON_NAME} pressed")
            return

        if not self.side_button_pressed:
            return
        self.side_button_pressed = False
        self._stop_and_transcribe(f"{MOUSE_BUTTON_NAME} released")

    def run(self) -> None:
        log("Voice input ready. Press Ctrl+C to quit.")
        keyboard_listener = keyboard.Listener(
            on_press=self.on_key_press,
            on_release=self.on_key_release,
        )
        mouse_listener = mouse.Listener(on_click=self.on_mouse_click)
        keyboard_listener.start()
        mouse_listener.start()
        try:
            keyboard_listener.join()
        finally:
            self.hotkey_grab.close()
            mouse_listener.stop()

    def __del__(self) -> None:
        if hasattr(self, "hotkey_grab"):
            self.hotkey_grab.close()


def main() -> None:
    device = os.getenv("SENSEVOICE_DEVICE", "cuda:0")
    app = VoiceInputApp(device=device)
    app.run()


if __name__ == "__main__":
    main()
