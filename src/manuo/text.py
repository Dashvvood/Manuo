"""Text post-processing helpers."""

from __future__ import annotations

from manuo.types import ChineseScript

_ZHCONV_TARGET = {
    ChineseScript.SIMPLIFIED: "zh-cn",
    ChineseScript.TRADITIONAL: "zh-tw",
}


def convert_script(
    text: str,
    script: ChineseScript,
) -> str:
    """Normalize Chinese text to simplified or traditional."""
    if not text:
        return text
    try:
        from zhconv import convert
    except ImportError as exc:
        raise ImportError(
            "zhconv is required for script conversion. "
            "Install with: uv sync"
        ) from exc
    return convert(text, _ZHCONV_TARGET[script])
