"""Text post-processing helpers."""

from __future__ import annotations

from manuo.types import ChineseScript

# Script-only targets: zh-cn/zh-tw also swap regional vocabulary
# (e.g. 软件 -> 軟體), which would change the words that were said.
_ZHCONV_TARGET = {
    ChineseScript.SIMPLIFIED: "zh-hans",
    ChineseScript.TRADITIONAL: "zh-hant",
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
