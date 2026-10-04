"""Download a tiny zh + en benchmark set (wav + refs.tsv).

zh: AISHELL-1 test (Apache-2.0), en: LibriSpeech dummy (CC-BY-4.0).
Clips come from the HF datasets-server, so no full archive is fetched.

    uv run python scripts/bench_data.py [--out DIR] [--count N]
"""

from __future__ import annotations

import argparse
import json
import urllib.request
from pathlib import Path

ROWS = "https://datasets-server.huggingface.co/rows"
SETS = {
    # lang -> (dataset, config, split, audio column, text column)
    "zh": (
        "AudioLLMs/aishell_1_zh_test",
        "default",
        "test",
        "context",
        "answer",
    ),
    "en": (
        "hf-internal-testing/librispeech_asr_dummy",
        "clean",
        "validation",
        "audio",
        "text",
    ),
}


def fetch(
    lang: str,
    out: Path,
    count: int,
) -> None:
    dataset, config, split, audio_col, text_col = SETS[lang]
    url = (
        f"{ROWS}?dataset={dataset}&config={config}"
        f"&split={split}&offset=0&length={count}"
    )
    with urllib.request.urlopen(
        url,
        timeout=60,
    ) as resp:
        rows = json.load(resp)["rows"]
    folder = out / lang
    folder.mkdir(parents=True, exist_ok=True)
    lines = []
    for row in rows:
        data = row["row"]
        name = f"{row['row_idx']:03d}.wav"
        urllib.request.urlretrieve(
            data[audio_col][0]["src"],
            folder / name,
        )
        text = " ".join(data[text_col].split())
        lines.append(f"{name}\t{text}\n")
    (folder / "refs.tsv").write_text(
        "".join(lines),
        encoding="utf-8",
    )
    print(f"{lang}: {len(lines)} clips -> {folder}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--out",
        type=Path,
        default=Path.home() / ".cache" / "manuo" / "bench",
    )
    p.add_argument(
        "--count",
        type=int,
        default=20,
    )
    args = p.parse_args()
    for lang in SETS:
        fetch(
            lang,
            args.out,
            args.count,
        )


if __name__ == "__main__":
    main()
