"""CLI entry point for `manuo`."""

from __future__ import annotations

import argparse
import sys

from manuo import __version__
from manuo.asr.registry import list_models
from manuo.audio.devices import list_devices
from manuo.config import load_config
from manuo.log import log
from manuo.postcheck import add_arguments, parse_switch


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="manuo",
        description=(
            "Local ASR voice-to-text input. "
            "Hold hotkey to record, release to paste."
        ),
        epilog=(
            "Subcommands: manuo history [-n N]  "
            "show recent transcripts"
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
        "--vad-dbfs",
        type=float,
        metavar="DB",
        help=(
            "Streaming mode: chunks quieter than DB dBFS count "
            "as silence (default: -45)"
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
        "--trigger",
        choices=["hold", "toggle"],
        help=(
            "hold=hold hotkey to record (default); "
            "toggle=tap to start, tap again to stop"
        ),
    )
    p.add_argument(
        "--min-duration",
        type=float,
        metavar="SEC",
        help="Discard recordings shorter than this (default: 0.3)",
    )
    p.add_argument(
        "--feedback",
        choices=["auto", "notify", "none"],
        help=(
            "State popups: auto=notify-send if a display "
            "exists (default); none=logs only"
        ),
    )
    p.add_argument(
        "--beep",
        type=parse_switch,
        metavar="on|off",
        help="Play short start/stop cues (default: off)",
    )
    p.add_argument(
        "--history",
        type=parse_switch,
        metavar="on|off",
        help=(
            "Save transcripts to ~/.local/share/manuo/history.jsonl "
            "(default: on)"
        ),
    )
    p.add_argument(
        "--repeat-hotkey",
        metavar="SPEC",
        help="Hotkey that re-sends the last result, e.g. button9",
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
    add_arguments(p)
    return p


def history_main(argv: list[str]) -> None:
    """`manuo history [-n N]`: print recent transcripts."""
    from manuo.ux import history_path, read_history

    p = argparse.ArgumentParser(
        prog="manuo history",
        description=f"Show transcripts from {history_path()}",
    )
    p.add_argument(
        "-n",
        "--limit",
        type=int,
        default=20,
        help="How many recent entries (0 = all, default: 20)",
    )
    args = p.parse_args(argv)
    for entry in read_history(args.limit):
        ts = entry.get("ts", "").replace("T", " ")
        print(f"{ts}  {entry.get('text', '')}")


def main(argv: list[str] | None = None) -> None:
    """Run the CLI; any error exits 1 with one line, no traceback."""
    try:
        _main(argv)
    except Exception as exc:
        sys.exit(f"[Error] {type(exc).__name__}: {exc}")


def _main(argv: list[str] | None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["history"]:
        history_main(argv[1:])
        return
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
        vad_dbfs=args.vad_dbfs,
        trigger=args.trigger,
        min_duration=args.min_duration,
        feedback=args.feedback,
        beep=args.beep,
        history=args.history,
        repeat_hotkey=args.repeat_hotkey,
        postcheck=vars(args),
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
