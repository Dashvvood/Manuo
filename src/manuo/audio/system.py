"""System playback capture (loopback / monitor device)."""

from __future__ import annotations

from manuo.audio.devices import find_loopback_device
from manuo.audio.mic import MicSource
from manuo.log import log


class SystemSource(MicSource):
    """Capture OS playback via a loopback/monitor input device.

    Relies on PulseAudio/PipeWire monitor ports or WASAPI
    loopback showing up as an input device in sounddevice.
    """

    name = "system"

    def __init__(
        self,
        sample_rate: int = 16000,
        channels: int = 1,
        device: int | str | None = None,
    ) -> None:
        if device is None:
            device = find_loopback_device()
            if device is None:
                raise RuntimeError(
                    "No loopback/monitor device found. "
                    "On Linux, enable a Pulse/PipeWire "
                    "monitor source; on Windows, enable "
                    "Stereo Mix or WASAPI loopback. "
                    "Run `manuo --list-devices`."
                )
            log(f"[Audio] Using loopback device index {device}")
        super().__init__(
            sample_rate=sample_rate,
            channels=channels,
            device=device,
        )
