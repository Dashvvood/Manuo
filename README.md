# Manuo

Local ASR voice-to-text input. Hold a hotkey to record, release to
transcribe and paste into the focused app.

## Install

```bash
uv sync
# or: pip install -e .
```

Optional backends:

```bash
uv sync --extra qwen-asr
uv sync --extra all
```

## Usage

```bash
manuo                          # Whisper large-v3, batch, mic
manuo --model qwen             # Qwen3-ASR-1.7B
manuo --model qwen --provider modelscope
manuo --output paste           # 复制并 Ctrl+V（默认）
manuo --output clipboard       # 只复制到剪贴板
manuo --output type            # 插入到光标；短暂借用剪贴板后恢复（避免中文乱码）
manuo --output stdout          # 只打印，不碰剪贴板
manuo --script simplified      # 简体（默认）
manuo --script traditional     # 繁体
manuo --hotkey button8         # side button only (no Shift)
manuo --mode streaming         # falls back if model is batch-only
manuo --input system           # OS playback / loopback
manuo --list-models
manuo --list-devices
```

Default hotkey: hold **Shift + mouse button8** (either order),
release either to paste.
Default Chinese script: **simplified** (简体).
Default output: **paste**.

Env overrides: `MANUO_HOTKEY`, `MANUO_OUTPUT`, `MANUO_SCRIPT`,
`MANUO_PROVIDER`, `MANUO_MODEL`, `MANUO_MODEL_ID`, `MANUO_MODE`,
`MANUO_INPUT`, `MANUO_DEVICE`.

## Result back-check (结果反检)

Every final transcript (batch, streaming final, `--file`) goes
through one pipeline; each step can be switched off:

| step | default | flag / env |
|------|---------|------------|
| skip near-silent audio before decoding | on, -55 dBFS | `--silence-dbfs DB\|off`, `MANUO_SILENCE_DBFS` |
| drop phantom phrases (谢谢观看, Amara.org…) and repetition loops | on | `--no-hallucination-filter`, `MANUO_HALLUCINATION_FILTER=0` |
| hotwords: model context + replacement rules | if file exists | `--hotwords PATH`, `MANUO_HOTWORDS` |
| half-width punctuation after CJK → full-width | on | `--no-punct-fix`, `MANUO_PUNCT_FIX=0` |
| spaces between CJK and Latin/digits | off | `--cjk-spacing`, `MANUO_CJK_SPACING=1` |
| trailing `。`/`.` | keep | `--trailing-punct strip`, `MANUO_TRAILING_PUNCT` |
| LLM correction | off | `--llm-url URL`, `--llm-model NAME`, `MANUO_LLM_*` |
| low Whisper confidence | warn | `--confidence off\|warn\|refuse`, `MANUO_CONFIDENCE` |

Hotword file (default `~/.config/manuo/hotwords.txt`): one term per
line, or `wrong -> right` to also rewrite. Terms are passed to Whisper
as `initial_prompt` and to Qwen3-ASR as `context`.

```text
# comments are ignored
Claude Code
cloud code -> Claude Code
沙姆 -> ShamAPI
```

LLM correction talks to any OpenAI-compatible endpoint, e.g. ShamAPI:

```bash
manuo --llm-url http://127.0.0.1:8001/v1/chat/completions
```

It only asks for misrecognition fixes, strips `<think>` blocks, and
keeps the ASR text on any error, after `MANUO_LLM_TIMEOUT` (5 s), or
when the edit ratio exceeds `MANUO_LLM_MAX_EDIT` (0.3). Set
`MANUO_LLM_API_KEY` if the endpoint needs a bearer token. Every change
is logged as `[Check]` / `[LLM]` lines.

## Development

```bash
uv sync                        # includes the dev group (pytest)
uv run pytest -q               # no GPU, mic or display needed
```

Headless file input (no hotkey, no mic): decodes wav/flac/ogg,
downmixes to mono, resamples to 16 kHz, runs the backend and the
script conversion, and prints one line per file to stdout (logs go
to stderr):

```bash
uv run manuo --model qwen --file a.wav b.flac
uv run manuo --model fake --file a.wav          # -> "fake 1.50s"
uv run manuo --model fake --model-id "你好" --file a.wav
```

`fake` is a deterministic backend for tests: its `--model-id` is the
canned text, and `{seconds}` echoes the audio duration. It supports
both batch and streaming.

## Layout

```text
src/manuo/
  cli.py / app.py / config.py
  transcribe.py  # headless --file input
  audio/     # mic, system loopback, file
  asr/       # whisper, qwen, mimo, fake; registry.py
  session/   # batch, streaming
  output/    # paste / clipboard / type / stdout
tests/       # pytest, fakes only
```
