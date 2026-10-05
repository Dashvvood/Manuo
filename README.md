# Manuo

Local push-to-talk dictation for the Linux desktop. Hold a mouse side
button, speak, release: the transcript is pasted into the focused app.
Chinese and English, GPU or CPU, nothing leaves the machine.

- Backends: Qwen3-ASR (default), Whisper, faster-whisper, SenseVoice.
- Batch mode, or streaming with a live preview and optional
  type-as-you-speak output.
- Result back-check (结果反检): silence gate, hallucination filter,
  hotwords, punctuation normalisation, optional LLM correction.
- Desktop feedback per state, Esc to cancel, toggle mode, history and
  a repeat key.

## Install

Python 3.13 and [uv](https://docs.astral.sh/uv/). A CUDA GPU is
optional (SenseVoice runs on the CPU). `notify-send` gives desktop
popups; without it Manuo logs to the terminal.

```bash
uv sync --extra qwen-asr        # default backend
# or: pip install -e ".[qwen-asr]"
```

`uv sync` without an extra installs no ASR backend (only the `dev`
group with pytest). Pick the extras you need:

| extra | `--model` | installs | runs on |
|---|---|---|---|
| `qwen-asr` | `qwen` (default) | qwen-asr, modelscope | GPU (1.7–4.4 GB VRAM); CPU is slow |
| `whisper` | `whisper` | openai-whisper | GPU (4.6–8.8 GB) or CPU |
| `faster-whisper` | `faster-whisper` | faster-whisper (CTranslate2) | GPU with CUDA 12 libs (~2.3 GB) or CPU int8 |
| `sensevoice` | `sensevoice` | sherpa-onnx, sherpa-onnx-core, huggingface-hub | CPU only |
| `mimo-asr` | `mimo` | nothing yet | stub, see known issues |
| `all` | every backend | all of the above | |

Weights download on first use into `~/.cache/huggingface`
(`~/.cache/whisper` for openai-whisper). `--provider modelscope`
fetches Qwen from ModelScope instead.

## Quick start

```bash
uv run manuo
```

Start-up prints the hotkey help and audio devices, loads the model,
runs one warm-up decode and shows a `[Ready]` banner with the active
settings. Then:

1. Hold **Shift + mouse button 8** (either order) and speak. A
   "Manuo: recording" notification appears.
2. Release either key. The popup turns to "transcribing", then
   "done" with the text, which is pasted with Ctrl+V.
3. Press **Esc** while recording to cancel; nothing is pasted.
   Ctrl+C in the terminal quits.

`scripts/qwen.sh` (1.7B) and `scripts/qwen_small.sh` (0.6B) start the
Qwen backend from ModelScope with `--output type`.

Common variants:

```bash
manuo --model-id Qwen/Qwen3-ASR-0.6B      # 1.7 GB VRAM instead of 4.4
manuo --model sensevoice                  # CPU only, loads in 2 s
manuo --model whisper --model-id large-v3-turbo
manuo --model faster-whisper
manuo --language auto                     # mixed zh/en dictation
manuo --script traditional                # 繁體 output
manuo --hotkey button8                    # side button alone
manuo --trigger toggle                    # tap to start, tap to stop
manuo --mode streaming                    # live preview, paste on release
manuo --mode streaming --stream-output incremental --hotkey button8
manuo --output type                       # insert at cursor, keep clipboard
manuo --input system                      # transcribe what the OS plays
manuo --file talk.wav notes.flac          # headless, one line per file
manuo history -n 5                        # last five results
manuo --list-models; manuo --list-devices; manuo --version
```

## Configuration

Precedence is **CLI flag > `MANUO_*` env > default**. Env values are
case-insensitive. A bad env value is ignored when the flag overrides
the same setting; otherwise Manuo exits with one `[Error]` line.
Switches take `on|off` (also `1|0`, `true|false`), so `--beep off`
beats `MANUO_BEEP=1`. There is no config file yet: keep your flags in
a script (see `scripts/`) or export env in your shell.

### Model and audio

| flag | env | default | values |
|---|---|---|---|
| `--model` | `MANUO_MODEL` | `qwen` | `qwen`, `whisper`, `faster-whisper`, `sensevoice`, `mimo`, `fake` |
| `--model-id` | `MANUO_MODEL_ID` | per backend, see below | repo id, Whisper size or local path |
| `--provider` | `MANUO_PROVIDER` | `huggingface` | `huggingface`, `modelscope` (Qwen only) |
| `--device` | `MANUO_DEVICE` | `cuda:0` | `cuda:N`, `cpu`; SenseVoice always uses the CPU |
| `--language` | `MANUO_LANGUAGE` | `zh` | `zh`, `en`, `auto` (detect), other backend codes |
| `--script` | `MANUO_SCRIPT` | `simplified` | `simplified`/`traditional`; aliases 简体, 繁体, 简, 繁, hans, hant, zh-cn, zh-tw, zh-hk |
| `--input` | `MANUO_INPUT` | `mic` | `mic`, `system` (loopback/monitor device) |
| `--mode` | `MANUO_MODE` | `batch` | `batch`, `streaming` |
| `--stream-output` | `MANUO_STREAM_OUTPUT` | `final` | `final`, `incremental` |
| `--vad-dbfs` | `MANUO_VAD_DBFS` | `-45` | dBFS; streaming pause detection |

`MANUO_MODEL_ID` belongs to the env (or default) model and is ignored
when `--model` picks another backend. Without `--model-id` each
backend uses its own default: `qwen` → `Qwen/Qwen3-ASR-1.7B`,
`whisper` → `large-v3`, `faster-whisper` → `large-v3-turbo`,
`sensevoice` →
`csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17`
(int8).

### Hotkey and interaction

| flag | env | default | values |
|---|---|---|---|
| `--hotkey` | `MANUO_HOTKEY` | `shift+button8` | `[shift+][ctrl+][alt+]BUTTON` |
| – | `MANUO_SUPPRESS_HOTKEY` | `1` | `0` lets the side button reach other apps |
| `--trigger` | `MANUO_TRIGGER` | `hold` | `hold`, `toggle` |
| `--min-duration` | `MANUO_MIN_DURATION` | `0.3` | seconds; shorter taps are discarded |
| `--feedback` | `MANUO_FEEDBACK` | `auto` | `auto`, `notify`, `none` |
| `--beep` | `MANUO_BEEP` | `off` | `on|off` start/stop cues |
| `--history` | `MANUO_HISTORY` | `on` | `on|off` save transcripts |
| `--repeat-hotkey` | `MANUO_REPEAT_HOTKEY` | unset | hotkey spec that re-sends the last result |
| `--output` | `MANUO_OUTPUT` | `paste` | `paste`, `clipboard`, `type`, `stdout` |

`MANUO_MOUSE_BUTTON` plus `MANUO_REQUIRE_SHIFT` are the legacy form of
`MANUO_HOTKEY` and are read only when neither `--hotkey` nor
`MANUO_HOTKEY` is set. History honours `XDG_DATA_HOME`.

### Result back-check

| flag | env | default | values |
|---|---|---|---|
| `--silence-dbfs` | `MANUO_SILENCE_DBFS` | `-55` | dBFS, or `off` |
| `--hallucination-filter` | `MANUO_HALLUCINATION_FILTER` | `on` | `on|off` |
| `--hotwords` | `MANUO_HOTWORDS` | `~/.config/manuo/hotwords.txt` if it exists | path |
| `--punct-fix` | `MANUO_PUNCT_FIX` | `on` | `on|off` |
| `--cjk-spacing` | `MANUO_CJK_SPACING` | `off` | `on|off` |
| `--trailing-punct` | `MANUO_TRAILING_PUNCT` | `keep` | `keep`, `strip` |
| `--llm-url` | `MANUO_LLM_URL` | `off` | chat-completions URL, or `off` |
| `--llm-model` | `MANUO_LLM_MODEL` | `qwen3.5` | model name sent to the endpoint |
| – | `MANUO_LLM_API_KEY` | unset | bearer token |
| – | `MANUO_LLM_TIMEOUT` | `5` | seconds |
| – | `MANUO_LLM_MAX_EDIT` | `0.3` | reject LLM edits above this ratio |
| `--confidence` | `MANUO_CONFIDENCE` | `warn` | `off`, `warn`, `refuse` (Whisper scores) |

Other flags: `--file PATH...` (headless), `--list-models`,
`--list-devices`, `--version`, and the `manuo history [-n N]`
subcommand.

## Hotkeys

A hotkey is optional modifiers plus one mouse button:
`shift+button8` (default), `button8`, `ctrl+alt+button9`. Modifiers
are `shift`, `ctrl`, `alt`; `cmd`/`super` are not supported. Buttons
are `button8` (aliases `back`, `x1`) and `button9` (`forward`, `x2`).
`left`, `right` and `middle` are refused while the hotkey is
suppressed, because every click would be swallowed; they work with
`MANUO_SUPPRESS_HOTKEY=0`.

- **Hold** (default): press to record, release either the button or
  the modifier to transcribe. **Toggle** (`--trigger toggle`): tap to
  start, tap again to stop; releases are ignored.
- **Esc** cancels the current recording in both modes; the audio is
  discarded. Esc still reaches the focused app.
- Taps shorter than `--min-duration` are discarded as accidents.
- While one clip is being transcribed, a new press is refused with a
  "still transcribing" popup.
- **Repeat** (`--repeat-hotkey button9`): sends the last result again
  through the same output, for a paste that missed. Its modifiers
  must match what is held at the time.
- **X11**: the button is grabbed with CapsLock/NumLock variants so
  other apps never see it. A modifier chord is grabbed only while the
  modifier is held, so pressing the button first lets that press
  reach the app (a browser goes Back); recording still starts.
- **Wayland**: the button cannot be blocked in-app; remap it with
  input-remapper or keyd if it triggers something else.

Feedback: `--feedback auto` shows one desktop notification per
dictation that changes in place (recording → transcribing → done /
no speech / cancelled / error) when a display and `notify-send`
exist, and logs otherwise. `--beep on` adds short cues. Every result
is appended to `~/.local/share/manuo/history.jsonl` (owner-only
file); `manuo history -n 20` prints it and `--history off` disables
it. Design notes: [docs/ux.md](docs/ux.md).

## Output modes

| `--output` | what happens | notes |
|---|---|---|
| `paste` (default) | copy to clipboard, send Ctrl+V | text stays on the clipboard |
| `clipboard` | copy only | paste it yourself |
| `type` | copy, Ctrl+V, then restore the previous clipboard | avoids pynput's CJK typing bugs; restores after 0.12 s |
| `stdout` | log the text | for debugging and `--input system` |

Chinese is converted to `--script` before it is written. The
conversion is character-only (软件 → 軟件), never regional vocabulary
(软件 → 軟體). Modifier keys are released before Ctrl+V so a held
Shift does not turn it into Ctrl+Shift+V. Terminals that paste with
Ctrl+Shift+V will not receive `paste` output; use `clipboard` or the
repeat key there.

## Streaming

`--mode streaming` decodes while you hold the hotkey. A live
hypothesis is shown on the terminal status line (stderr, TTY only);
on release the final text is written once. Every backend works:
native streaming backends are used as is, batch-only ones are
re-decoded every 500 ms on a growing buffer and LocalAgreement-2
commits the prefix two consecutive hypotheses agree on. A pause of
700 ms (energy VAD below `--vad-dbfs`) or a 15 s buffer closes a
segment, so cost stays bounded for long speech.

`--stream-output incremental` types each committed segment while you
speak and the rest on release. It needs a modifier-free hotkey (a
mid-hold Ctrl+V would release Shift and end the chord) and `paste`,
`type` or `stdout` output; otherwise Manuo warns and uses `final`.
Esc cancels: text already typed stays, the rest is dropped.

Measured on an RTX 5060 Ti with 19 s of Mandarin at real-time speed
(`scripts/stream_bench.py`, warmed up, back-check on): first partial
after ~1.05–1.2 s for qwen, SenseVoice and faster-whisper, final text
170–250 ms after release. The first partial is bounded by the
pipeline (pre-roll + 500 ms step + VAD onset), not by the model.
Details and the algorithm: [docs/streaming.md](docs/streaming.md).

## Result back-check (结果反检)

Every final transcript (batch, streaming final and `--file`) goes
through one pipeline in `src/manuo/postcheck.py`; each step can be
switched off (table above). Streaming partials get only the offline
steps (script, filter, hotwords, punctuation).

| step | default | what it does |
|---|---|---|
| silence gate | on, -55 dBFS | batch: skip decoding when the loudest 30 ms frame is quieter; streaming: blank the final text if the whole take was |
| hallucination filter | on | drop Whisper phantoms (谢谢观看, Amara.org…), a unit repeated 6+ times, and an echoed hotword prompt |
| hotwords | if the file exists | terms go to Whisper as `initial_prompt` and to Qwen as `context`; `wrong -> right` lines rewrite the text |
| punctuation width | on | half-width `,.?!:;` after CJK become full-width; full-width in Latin-only text become half-width |
| CJK spacing | off | insert a space between CJK and Latin/digits |
| trailing punctuation | keep | `strip` removes a final 。/. |
| LLM correction | off | OpenAI-compatible chat endpoint fixes misheard words only |
| confidence | warn | on Whisper `avg_logprob < -1` or `compression_ratio > 2.4`: log, or `refuse` the text |

Hotword file (`~/.config/manuo/hotwords.txt` or `--hotwords`), one
term per line:

```text
# comments are ignored
Claude Code
cloud code -> Claude Code
沙姆 -> ShamAPI
```

LLM correction talks to any OpenAI-compatible endpoint, e.g. a local
ShamAPI instance:

```bash
manuo --llm-url http://127.0.0.1:8001/v1/chat/completions --llm-model qwen3.5
```

The prompt asks for misrecognition fixes only; `<think>` blocks are
stripped, and the ASR text is kept on any error, after
`MANUO_LLM_TIMEOUT` (5 s) or when the edit ratio exceeds
`MANUO_LLM_MAX_EDIT` (0.3). Changes are logged as `[Check]` and
`[LLM]` lines.

## Backends and benchmark

| `--model` | engine | default model | streaming | notes |
|---|---|---|---|---|
| `qwen` | qwen-asr (transformers) | Qwen3-ASR-1.7B | re-decode | best zh accuracy; hotwords as context; loads without the forced aligner |
| `whisper` | openai-whisper | large-v3 | re-decode | `--model-id large-v3-turbo` is 2.4x faster at the same accuracy; CUDA index ignored |
| `faster-whisper` | CTranslate2 | large-v3-turbo | re-decode | fp16 on GPU, int8 on CPU; the turbo conversion emits no punctuation |
| `sensevoice` | sherpa-onnx int8 | SenseVoice-Small zh/en/ja/ko/yue | re-decode | CPU, RTF 0.02, punctuates and applies ITN |
| `mimo` | – | – | – | stub, raises at load |
| `fake` | – | canned text | native | tests and headless runs |

Measured with `python -m manuo.bench` (20 AISHELL-1 zh clips + 20
LibriSpeech en clips, language auto-detected, RTX 5060 Ti 16 GB):

| model | model id | load s | first s | RTF | zh CER | en WER | peak VRAM |
|---|---|---|---|---|---|---|---|
| qwen | Qwen3-ASR-1.7B | 13.7 | 1.12 | 0.048 | 2.0% | 3.6% | 4.4 GB |
| qwen | Qwen3-ASR-0.6B | 13.4 | 3.60 | 0.043 | 2.4% | 4.0% | 1.7 GB |
| sensevoice | SenseVoice-Small int8 (CPU) | 2.0 | 0.11 | 0.019 | 4.5% | 7.8% | 0 |
| whisper | large-v3-turbo | 6.4 | 0.86 | 0.036 | 5.7% | 4.5% | 4.6 GB |
| faster-whisper | large-v3-turbo fp16 | 2.7 | 7.21 | 0.052 | 5.7% | 4.5% | ~2.3 GB |
| whisper | large-v3 | 11.6 | 1.02 | 0.087 | 6.9% | 4.0% | 8.8 GB |

`qwen` is the default because of this table: lowest zh CER, fastest
GPU backend, and under the default `--language zh` it kept English
speech in English where Whisper large-v3 translated it into Chinese.
Pick `Qwen3-ASR-0.6B` when VRAM is shared, `sensevoice` when the GPU
is busy or absent. Method, caveats and the model survey:
[docs/benchmark.md](docs/benchmark.md).

## Development

```bash
uv sync --extra all            # dev group (pytest) is always included
uv run pytest -q               # fakes only: no GPU, mic or display
```

Headless file input decodes wav/flac/ogg, downmixes, resamples to
16 kHz, runs the back-check and script conversion and prints one line
per file to stdout (logs go to stderr):

```bash
uv run manuo --model qwen --file a.wav b.flac
uv run manuo --model fake --file a.wav                 # -> "fake 1.50s"
uv run manuo --model fake --model-id "你好 {seconds:.1f}s" --file a.wav
```

`fake` is a deterministic backend for tests: `--model-id` is the
canned text and `{seconds}` echoes the duration. It supports batch and
native streaming.

Benchmark and streaming latency (one model at a time on the GPU):

```bash
uv run python scripts/bench_data.py            # 20 zh + 20 en clips, once
uv run python -m manuo.bench --header --model qwen
uv run python -m manuo.bench --model qwen --model-id Qwen/Qwen3-ASR-0.6B
uv run python scripts/stream_bench.py --model sensevoice speech.wav
```

Code style: lines under 80 characters, one parameter per line in
multi-argument definitions and calls, Gitmoji + Conventional Commits
(`.cursor/rules/`).

## Known issues

- One dictation at a time: a press while the previous clip is still
  transcribing is refused, and that speech is lost.
- `--output type` restores the clipboard 0.12 s after Ctrl+V; a slow
  app (Electron, remote desktop) can paste the old content instead.
  Non-text clipboard content (images, files) is not restored.
- With a modifier chord on X11, a button press that precedes the
  modifier reaches the focused app (see Hotkeys). On Wayland the side
  button is never blocked.
- Esc is not swallowed; the focused app receives it too.
- Qwen decodes at most 256 new tokens per dictation (roughly a minute
  of dense Mandarin); longer speech is cut without a warning.
- `whisper` ignores the CUDA index (`--device cuda:1` runs on
  `cuda:0`); `qwen` and `faster-whisper` honour it.
- The default `--language zh` biases Qwen on English speech (a
  sentence-initial `He` came out as `他`) and made Whisper large-v3
  translate English into Chinese. Use `--language auto` or `en` for
  mixed or English dictation.
- Streaming re-decoding can double a character at a segment seam
  (`一二线线城市`, seen with SenseVoice) and ends each pause with `。`.
- `mimo` is listed but not implemented; `--model mimo` fails at load.
- The hallucination filter knows a fixed list of Whisper phantoms;
  others pass through. `--confidence` only has scores from `whisper`.
- `--input system` needs a PulseAudio/PipeWire monitor source that
  sounddevice lists as an input (`manuo --list-devices`).
- No config file; settings live on the command line or in env.

## Layout

```text
src/manuo/
  cli.py / app.py / config.py   # flags, wiring, CLI > env > default
  hotkey.py                     # hotkey parsing, X11 grab
  ux.py                         # controller, feedback, history, banner
  postcheck.py                  # result back-check pipeline
  transcribe.py                 # headless --file input
  bench.py                      # python -m manuo.bench
  text.py / types.py / log.py
  audio/     # mic, system loopback, file, devices
  asr/       # qwen, whisper, faster_whisper, sensevoice, mimo, fake,
             # registry.py, warm_up()
  session/   # batch, streaming (redecode_stream, LocalAgreement)
  output/    # paste / clipboard / type / stdout, script conversion
scripts/     # qwen.sh, qwen_small.sh, bench_data.py, stream_bench.py
docs/        # ux.md, streaming.md, benchmark.md
tests/       # pytest, fakes only
```
