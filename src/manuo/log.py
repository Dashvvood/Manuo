"""Simple stdout logging."""

from __future__ import annotations


def log(message: str) -> None:
    print(message, flush=True)
