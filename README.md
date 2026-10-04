# Manuo

Local ASR voice-to-text input. Hold a hotkey to record, release to
transcribe and paste into the focused app.

## Install

```bash
uv sync --extra qwen-asr        # default model (Qwen3-ASR)
# or: pip install -e ".[qwen-asr]"
```

Other backends:

```bash
uv sync --extra whisper         # Whisper large-v3 (openai-whisper)
uv sync --extra sensevoice      # SenseVoice-Small, CPU (sherpa-onnx)
uv sync --extra faster-whisper  # Whisper large-v3-turbo (CTranslate2)
uv sync --extra all
```

## Usage

```bash
manuo                          # Qwen3-ASR-1.7B, batch, mic
manuo --model-id Qwen/Qwen3-ASR-0.6B   # 2 GB VRAM instead of 5 GB
manuo --provider modelscope
manuo --model whisper          # Whisper large-v3
manuo --model sensevoice       # SenseVoice-Small int8, CPU only
manuo --model faster-whisper   # large-v3-turbo via CTranslate2
manuo --output paste           # 复制并 Ctrl+V（默认）
manuo --output clipboard       # 只复制到剪贴板
manuo --output type            # 插入到光标；短暂借用剪贴板后恢复（避免中文乱码）
manuo --output stdout          # 只打印，不碰剪贴板
manuo --script simplified      # 简体（默认）
manuo --script traditional     # 繁体
manuo --hotkey button8         # side button only (no Shift)
manuo --mode streaming         # live preview, paste on release
manuo --mode streaming --stream-output incremental  # type as you speak
manuo --mode streaming --vad-dbfs -40  # pause detection threshold (default -45)
manuo --input system           # OS playback / loopback
manuo --list-models
manuo --list-devices
```

Default hotkey: hold **Shift + mouse button8** (either order),
release either to paste. `back`/`x1` and `forward`/`x2` are aliases
for `button8`/`button9`. Left/right/middle cannot be the trigger while
the hotkey is suppressed (every click would be swallowed).
Default Chinese script: **simplified** (简体). Conversion changes
characters only (软件 → 軟件), never regional vocabulary.
Default output: **paste**.

Env overrides: `MANUO_HOTKEY`, `MANUO_OUTPUT`, `MANUO_SCRIPT`,
`MANUO_PROVIDER`, `MANUO_MODEL`, `MANUO_MODEL_ID`, `MANUO_MODE`,
`MANUO_INPUT`, `MANUO_DEVICE`, `MANUO_STREAM_OUTPUT`, `MANUO_VAD_DBFS`.
CLI flags win over env (switches take `on|off`, so `--beep off` beats
`MANUO_BEEP=1`), and `MANUO_MODEL_ID` is ignored when `--model` picks
a different backend.

`qwen` is the default since the benchmark in
[docs/benchmark.md](docs/benchmark.md): lowest zh CER, fastest on the
GPU, and it keeps English speech in English under the default
`--language zh` (Whisper large-v3 translated it). Qwen3-ASR loads
without its forced aligner (timestamps are not needed for dictation,
and it saves VRAM); the earlier default was to load it.

Streaming works with every model (batch-only ones are re-decoded
with LocalAgreement-2); see [docs/streaming.md](docs/streaming.md).

### Interaction

```bash
manuo --trigger toggle         # tap to start, tap again to stop
manuo --min-duration 0.5       # drop taps shorter than 0.5 s (default 0.3)
manuo --feedback none          # no popups (default auto: notify-send)
manuo --beep on                # short start/stop sound cues
manuo --history off            # do not save transcripts
manuo --repeat-hotkey button9  # re-send the last result
manuo history -n 5             # last 5 transcripts
```

- Press **Esc** while recording to cancel (batch and streaming);
  nothing is pasted. In `--stream-output incremental` mode, text
  already typed stays.
- Each state (recording, transcribing, done, error, cancelled) shows
  one desktop notification that updates in place. Without a display
  or `notify-send`, Manuo falls back to log lines.
- Results are saved to `~/.local/share/manuo/history.jsonl`;
  `--history off` or `MANUO_HISTORY=0` turns this off.
- Env: `MANUO_TRIGGER`, `MANUO_MIN_DURATION`, `MANUO_FEEDBACK`,
  `MANUO_BEEP`, `MANUO_REPEAT_HOTKEY`, `MANUO_HISTORY`.
- Design notes: [docs/ux.md](docs/ux.md).

## Result back-check (结果反检)

Every final transcript (batch, streaming final, `--file`) goes
through one pipeline; each step can be switched off. Streaming
partials get only the offline steps (script, filter, hotwords,
punctuation), and the silence gate is applied to the final text after
decoding:

| step | default | flag / env |
|------|---------|------------|
| skip near-silent audio before decoding | on, -55 dBFS | `--silence-dbfs DB\|off`, `MANUO_SILENCE_DBFS` |
| drop phantom phrases (谢谢观看, Amara.org…) and repetition loops | on | `--hallucination-filter on\|off`, `MANUO_HALLUCINATION_FILTER=0` |
| hotwords: model context + replacement rules | if file exists | `--hotwords PATH`, `MANUO_HOTWORDS` |
| half-width punctuation after CJK → full-width | on | `--punct-fix on\|off`, `MANUO_PUNCT_FIX=0` |
| spaces between CJK and Latin/digits | off | `--cjk-spacing on\|off`, `MANUO_CJK_SPACING=1` |
| trailing `。`/`.` | keep | `--trailing-punct strip`, `MANUO_TRAILING_PUNCT` |
| LLM correction | off | `--llm-url URL\|off`, `--llm-model NAME`, `MANUO_LLM_*` |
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
