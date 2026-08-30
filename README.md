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

## Layout

```text
src/manuo/
  cli.py / app.py / config.py
  audio/     # mic, system loopback
  asr/       # whisper, qwen, mimo
  session/   # batch, streaming
  output/    # paste / clipboard / type / stdout
```
