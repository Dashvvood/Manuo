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
uv sync --extra sensevoice      # SenseVoice-Small, CPU (sherpa-onnx)
uv sync --extra faster-whisper  # Whisper large-v3-turbo (CTranslate2)
uv sync --extra all
```

## Usage

```bash
manuo                          # Whisper large-v3, batch, mic
manuo --model qwen             # Qwen3-ASR-1.7B
manuo --model qwen --provider modelscope
manuo --model sensevoice       # SenseVoice-Small int8, CPU only
manuo --model faster-whisper   # large-v3-turbo via CTranslate2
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

Benchmark a backend (load time, latency, RTF, zh CER, en WER); see
[docs/benchmark.md](docs/benchmark.md):

```bash
uv run python scripts/bench_data.py   # 20 zh + 20 en clips, once
uv run python -m manuo.bench --model sensevoice --header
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
  asr/       # whisper, faster-whisper, qwen, sensevoice, mimo,
             # fake; registry.py
  bench.py   # backend benchmark (python -m manuo.bench)
  session/   # batch, streaming
  output/    # paste / clipboard / type / stdout
tests/       # pytest, fakes only
```
