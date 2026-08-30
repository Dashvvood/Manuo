"""List and describe sounddevice devices."""

from __future__ import annotations

import sounddevice as sd

from manuo.log import log


def list_devices() -> None:
    devices = sd.query_devices()
    default_in, default_out = sd.default.device
    for i, dev in enumerate(devices):
        marks = []
        if i == default_in:
            marks.append("default-in")
        if i == default_out:
            marks.append("default-out")
        tag = f" [{', '.join(marks)}]" if marks else ""
        log(
            f"  [{i}] {dev['name']}"
            f" (in={dev['max_input_channels']},"
            f" out={dev['max_output_channels']})"
            f"{tag}"
        )


def print_defaults() -> None:
    try:
        default_in, default_out = sd.default.device
        log(
            f"[Audio] Default input: "
            f"{sd.query_devices(default_in)['name']}"
        )
        log(
            f"[Audio] Default output: "
            f"{sd.query_devices(default_out)['name']}"
        )
    except Exception as exc:
        log(f"[Audio] Failed to query devices: {exc}")


def find_loopback_device() -> int | None:
    """Best-effort: Pulse/PipeWire monitor or WASAPI loopback."""
    devices = sd.query_devices()
    hostapis = sd.query_hostapis()
    keywords = (
        "monitor",
        "loopback",
        "stereo mix",
        "what u hear",
    )
    for i, dev in enumerate(devices):
        if int(dev["max_input_channels"]) < 1:
            continue
        name = str(dev["name"]).lower()
        if any(k in name for k in keywords):
            return i
        api = hostapis[int(dev["hostapi"])]["name"].lower()
        if "wasapi" in api and "loopback" in name:
            return i
    return None
