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
release either to paste. `back`/`forward` are aliases for
`button8`/`button9`.
Default Chinese script: **simplified** (简体). Conversion changes
characters only (软件 → 軟件), never regional vocabulary.
Default output: **paste**.

Env overrides: `MANUO_HOTKEY`, `MANUO_OUTPUT`, `MANUO_SCRIPT`,
`MANUO_PROVIDER`, `MANUO_MODEL`, `MANUO_MODEL_ID`, `MANUO_MODE`,
`MANUO_INPUT`, `MANUO_DEVICE`. CLI flags win over env, and
`MANUO_MODEL_ID` is ignored when `--model` picks a different backend.

## Development

```bash
uv sync                        # includes the dev group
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
