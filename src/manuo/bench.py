"""Benchmark one ASR backend: load time, latency, RTF, CER / WER.

    uv run python scripts/bench_data.py      # fetch clips once
    uv run python -m manuo.bench --model sensevoice

Prints one markdown table row to stdout; logs go to stderr.
"""

from __future__ import annotations

import argparse
import re
import sys
from contextlib import redirect_stdout
from pathlib import Path
from time import perf_counter

from manuo.asr.registry import create_backend, list_models
from manuo.audio.file import load_audio

SAMPLE_RATE = 16000
DEFAULT_DATA = Path.home() / ".cache" / "manuo" / "bench"
HEADER = (
    "| model | model id | device | load s | first s "
    "| RTF | zh CER | en WER |\n"
    "|---|---|---|---|---|---|---|---|"
)


def tokens(
    text: str,
    lang: str,
) -> list[str]:
    """Characters for zh (CER), words for other languages (WER)."""
    from zhconv import convert

    text = convert(
        text.lower(),
        "zh-cn",
    )
    if lang == "zh":
        return [c for c in text if c.isalnum()]
    return re.findall(
        r"[\w']+",
        text,
    )


def edit_distance(
    ref: list[str],
    hyp: list[str],
) -> int:
    row = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        prev, row[0] = row[0], i
        for j, h in enumerate(hyp, 1):
            prev, row[j] = row[j], min(
                row[j] + 1,
                row[j - 1] + 1,
                prev + (r != h),
            )
    return row[-1]


def load_set(folder: Path) -> list[tuple[Path, str]]:
    lines = (folder / "refs.tsv").read_text(encoding="utf-8")
    items = []
    for line in lines.splitlines():
        name, ref = line.split(
            "\t",
            1,
        )
        items.append((folder / name, ref))
    return items


def run(
    backend,
    sets: dict[str, list[tuple[Path, str]]],
) -> dict[str, float]:
    """Load ``backend``, transcribe every clip, return metrics."""
    start = perf_counter()
    backend.load()
    result = {"load_s": perf_counter() - start}
    timings: list[tuple[float, float]] = []
    try:
        for lang, items in sets.items():
            errors = total = 0
            for path, ref in items:
                audio = load_audio(
                    path,
                    SAMPLE_RATE,
                )
                start = perf_counter()
                hyp = backend.transcribe(
                    audio,
                    SAMPLE_RATE,
                )
                timings.append(
                    (
                        perf_counter() - start,
                        len(audio) / SAMPLE_RATE,
                    )
                )
                expected = tokens(ref, lang)
                errors += edit_distance(
                    expected,
                    tokens(hyp, lang),
                )
                total += len(expected)
            result[lang] = errors / max(total, 1)
    finally:
        backend.unload()
    result["first_s"] = timings[0][0]
    # Steady state: skip the warm-up call when there is more than one.
    steady = timings[1:] or timings
    result["rtf"] = sum(t for t, _ in steady) / sum(
        s for _, s in steady
    )
    return result


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--model",
        choices=list_models(),
        required=True,
    )
    p.add_argument("--model-id")
    p.add_argument(
        "--device",
        default="cuda:0",
    )
    p.add_argument(
        "--language",
        default="",
        help="Language hint (default: auto-detect)",
    )
    p.add_argument(
        "--data",
        type=Path,
        default=DEFAULT_DATA,
    )
    p.add_argument(
        "--limit",
        type=int,
        help="Clips per language",
    )
    p.add_argument(
        "--header",
        action="store_true",
        help="Print the table header first",
    )
    args = p.parse_args(argv)
    sets = {
        d.name: load_set(d)[: args.limit]
        for d in sorted(args.data.glob("*"))
        if (d / "refs.tsv").is_file()
    }
    if not any(sets.values()):
        p.error(f"no clips in {args.data}; run scripts/bench_data.py")
    backend = create_backend(
        args.model,
        device=args.device,
        language=args.language,
        model_id=args.model_id,
    )
    with redirect_stdout(sys.stderr):
        m = run(
            backend,
            sets,
        )
    if args.header:
        print(HEADER)
    cells = [
        args.model,
        getattr(backend, "model_id", ""),
        args.device,
        f"{m['load_s']:.1f}",
        f"{m['first_s']:.2f}",
        f"{m['rtf']:.3f}",
        f"{m.get('zh', float('nan')):.1%}",
        f"{m.get('en', float('nan')):.1%}",
    ]
    print("| " + " | ".join(cells) + " |", flush=True)


if __name__ == "__main__":
    main()
