"""Measure streaming latency by replaying a file at real-time speed.

    uv run python scripts/stream_bench.py --model whisper speech.wav
"""

from __future__ import annotations

import argparse
import sys
import time

from manuo.asr import warm_up
from manuo.asr.registry import create_backend
from manuo.audio.file import FileSource
from manuo.config import load_config
from manuo.postcheck import PostCheckBackend
from manuo.session.streaming import StreamingSession


class Collect:
    def __init__(self) -> None:
        self.text = ""

    def write(self, text: str) -> None:
        self.text += text


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--model",
        default="fake",
    )
    p.add_argument("--model-id")
    p.add_argument("path")
    args = p.parse_args()
    config = load_config(
        model=args.model,
        model_id=args.model_id,
    )
    backend = PostCheckBackend(
        create_backend(
            config.model,
            device=config.device,
            language=config.language,
            model_id=config.model_id,
            provider=config.provider,
        ),
        config.postcheck,
        config.script,
        vad_dbfs=config.vad_dbfs,
    )
    backend.load()
    warm_up(
        backend.inner,
        config.sample_rate,
    )
    source = FileSource(
        args.path,
        realtime=True,
    )
    seconds = len(source.audio) / source.sample_rate
    stamps: list[tuple[float, bool, str]] = []
    sink = Collect()
    session = StreamingSession(
        source,
        backend,
        sink,
        listeners=[
            lambda e: stamps.append(
                (time.monotonic(), e.is_final, e.text)
            )
        ],
    )
    began = time.monotonic()
    session.start()
    time.sleep(seconds)  # "release" when the audio ends
    session.stop()
    session.wait()
    backend.unload()
    first = next(t for t, _, text in stamps if text) - began
    final = stamps[-1][0] - began - seconds
    print(
        f"audio={seconds:.1f}s partials={len(stamps) - 1} "
        f"first_partial={first * 1000:.0f}ms "
        f"final_after_release={final * 1000:.0f}ms",
        file=sys.stderr,
    )
    print(sink.text)


if __name__ == "__main__":
    main()
