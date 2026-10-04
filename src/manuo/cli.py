"""CLI entry point for `manuo`."""

from __future__ import annotations

import argparse
import sys

from manuo import __version__
from manuo.asr.registry import list_models
from manuo.audio.devices import list_devices
from manuo.config import load_config
from manuo.log import log


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="manuo",
        description=(
            "Local ASR voice-to-text input. "
            "Hold hotkey to record, release to paste."
        ),
    )
    p.add_argument(
        "--version",
        action="version",
        version=f"manuo {__version__}",
    )
    p.add_argument(
        "--model",
        choices=list_models(),
        help="ASR backend (default: whisper)",
    )
    p.add_argument(
        "--mode",
        choices=["batch", "streaming"],
        help="Recognition mode (default: batch)",
    )
    p.add_argument(
        "--input",
        choices=["mic", "system"],
        dest="input_kind",
        help="Audio source (default: mic)",
    )
    p.add_argument(
        "--device",
        help="Inference device, e.g. cuda:0 or cpu",
    )
    p.add_argument(
        "--language",
        help="Language hint for backends that support it",
    )
    p.add_argument(
        "--script",
        metavar="VARIANT",
        help=(
            "Chinese script: simplified (default) "
            "or traditional. Aliases: 简体, 繁体"
        ),
    )
    p.add_argument(
        "--model-id",
        help="Override backend model id / checkpoint",
    )
    p.add_argument(
        "--stream-output",
        choices=["final", "incremental"],
        help=(
            "Streaming mode: paste final text on release "
            "(default) or type committed text while speaking"
        ),
    )
    p.add_argument(
        "--provider",
        choices=["huggingface", "modelscope"],
        help=(
            "Model download provider "
            "(default: huggingface). "
            "Used by qwen-asr."
        ),
    )
    p.add_argument(
        "--output",
        choices=["paste", "clipboard", "type", "stdout"],
        help=(
            "Where text goes after ASR "
            "(default: paste). "
            "paste=clipboard+Ctrl+V; "
            "clipboard=copy only; "
            "type=at cursor, restore clipboard; "
            "stdout=print only"
        ),
    )
    p.add_argument(
        "--hotkey",
        metavar="SPEC",
        help=(
            "Hold-to-record hotkey "
            "(default: shift+button8). "
            "Examples: button8, shift+button9, "
            "ctrl+alt+button8"
        ),
    )
    p.add_argument(
        "--file",
        nargs="+",
        metavar="PATH",
        dest="files",
        help=(
            "Transcribe audio file(s) headlessly "
            "and print text to stdout"
        ),
    )
    p.add_argument(
        "--list-devices",
        action="store_true",
        help="List audio devices and exit",
    )
    p.add_argument(
        "--list-models",
        action="store_true",
        help="List ASR backends and exit",
    )
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)

    if args.list_models:
        for name in list_models():
            log(name)
        return

    if args.list_devices:
        list_devices()
        return

    config = load_config(
        model=args.model,
        mode=args.mode,
        input_kind=args.input_kind,
        device=args.device,
        language=args.language,
        script=args.script,
        provider=args.provider,
        output=args.output,
        hotkey=args.hotkey,
        model_id=args.model_id,
        stream_output=args.stream_output,
    )
    if args.files:
        from manuo.transcribe import transcribe_files

        transcribe_files(
            config,
            args.files,
        )
        return

    from manuo.app import run

    try:
        run(config)
    except KeyboardInterrupt:
        log("\nBye.")
        sys.exit(0)


if __name__ == "__main__":
    main()
