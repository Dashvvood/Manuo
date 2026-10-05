# ASR backend benchmark

How to reproduce:

```bash
uv sync --extra all                          # or the extras you need
uv run python scripts/bench_data.py          # ~/.cache/manuo/bench
uv run python -m manuo.bench --header --model sensevoice
uv run python -m manuo.bench --model qwen --model-id Qwen/Qwen3-ASR-0.6B
```

Data: the first 20 clips of AISHELL-1 test (Mandarin read speech,
Apache-2.0) and 20 clips of LibriSpeech dev-clean (English read
speech, CC-BY-4.0), fetched clip by clip from the HF datasets-server.
Every model runs with its language
**auto-detected** (no hint), which is what a mixed zh/en dictation
user gets.

Metrics:

- **load s**: `backend.load()` wall time with weights already on disk.
- **first s**: first `transcribe()` call (includes CUDA warm-up).
- **RTF**: compute time / audio time over the remaining clips
  (lower is better; 0.05 = 20x faster than real time).
- **zh CER**: character error rate after lower-casing, conversion to
  simplified Chinese and removal of punctuation and spaces.
- **en WER**: word error rate after lower-casing and removal of
  punctuation.

Caveats: 20 clips per language is a smoke test, not a leaderboard;
differences under ~1 point are noise. AISHELL references spell numbers
in Chinese characters, so backends that apply ITN (inverse text
normalisation, e.g. `2024` instead of `二零二四`) lose a little CER.
The machine was shared with other jobs, so timings are pessimistic.

## Results

Measured 2026-10-04 on an RTX 5060 Ti 16 GB (sm_120), Python 3.13,
weights on a local NVMe, one model at a time under a lock shared with
another GPU job. `uv run python -m manuo.bench --model ...`, language
auto-detected:

| model | model id | device | load s | first s | RTF | zh CER | en WER |
|---|---|---|---|---|---|---|---|
| qwen | Qwen/Qwen3-ASR-1.7B | cuda:0 | 13.7 | 1.12 | 0.048 | 2.0% | 3.6% |
| qwen | Qwen/Qwen3-ASR-0.6B | cuda:0 | 13.4 | 3.60 | 0.043 | 2.4% | 4.0% |
| sensevoice | sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17 (int8) | cpu | 2.0 | 0.11 | 0.019 | 4.5% | 7.8% |
| whisper | large-v3-turbo | cuda:0 | 6.4 | 0.86 | 0.036 | 5.7% | 4.5% |
| faster-whisper | large-v3-turbo (float16) | cuda:0 | 2.7 | 7.21 | 0.052 | 5.7% | 4.5% |
| whisper | large-v3 | cuda:0 | 11.6 | 1.02 | 0.087 | 6.9% | 4.0% |

Peak CUDA memory of the process (`torch.cuda.max_memory_allocated`
after load + 3 decodes): Qwen3-ASR-0.6B 1.7 GB, Qwen3-ASR-1.7B
4.4 GB, whisper large-v3-turbo 4.6 GB, whisper large-v3 8.8 GB.
faster-whisper is not torch-tracked; nvidia-smi showed about 2.3 GB.
SenseVoice uses no VRAM.

Notes from the same run:

- **first s** is the CUDA warm-up; the app now pays it once at
  startup (`manuo.asr.warm_up`) instead of on the first hotkey press.
  faster-whisper's 7.2 s is cuDNN/CTranslate2 initialisation and was
  not seen on later decodes (~50 ms per clip).
- `manuo --file` with the default `--language zh` on the English clip:
  qwen and whisper large-v3-turbo transcribe it in English; **whisper
  large-v3 translated it into Chinese** (`Mr.Quilter是中学生的教主...`).
  The bench above does not show this because it runs without a
  language hint.
- Whisper (both engines) emits no punctuation on these zh clips and
  faster-whisper also none on en; qwen and SenseVoice punctuate.
- The AISHELL rows served by the datasets-server are cut short in a
  few cases (clip 003 ends before `市场风险`, which every backend
  "misses"), so the absolute zh CER is a little pessimistic for all.
- faster-whisper's CUDA 12 wheel works next to this project's CUDA 13
  torch on this machine (the ldconfig path has `/usr/local/cuda-12`).

## Recommendation

**Default: `qwen` (Qwen3-ASR-1.7B)**, changed from `whisper`
(large-v3). It has the lowest zh CER (2.0% vs 6.9%), the best en WER,
half the RTF of large-v3, and it tolerates the default `--language zh`
on English speech where large-v3 translated it. Cost: 4.4 GB of VRAM
and a 14 s load (whisper large-v3 peaked at 8.8 GB).

- GPU busy or VRAM tight: `--model-id Qwen/Qwen3-ASR-0.6B` (1.7 GB,
  +0.4 pt zh CER, +0.4 pt en WER; same speed).
- No GPU, or the GPU is fully taken: `--model sensevoice` (CPU, RTF
  0.02, 2 s load; 4.5% / 7.8%, weakest on English).
- Whisper only pays off for English-only dictation and even there
  qwen matches it; prefer `--model whisper --model-id large-v3-turbo`
  (same accuracy as large-v3 here, 2.4x faster) or `faster-whisper`
  if openai-whisper is not installed.

## Candidate survey (late 2026)

Written from prior knowledge; not re-verified with a web search in
this run, so check licences before redistribution.

| model | size | zh / en | streaming | licence | notes |
|---|---|---|---|---|---|
| Qwen3-ASR 1.7B / 0.6B | 1.7B / 0.6B | strong / strong | vLLM only | Apache-2.0 | already supported; best open zh accuracy |
| SenseVoice-Small | 234M | good / fair | no (VAD chunks) | FunASR model licence | non-autoregressive, ~real time on CPU via sherpa-onnx int8 |
| Whisper large-v3-turbo | 809M | fair / strong | no | MIT | faster-whisper = CTranslate2, int8 on CPU |
| Paraformer-zh (+streaming) | 220M | good / weak | yes | FunASR model licence | best true streaming option for Mandarin |
| FireRedASR-AED-L | 1.1B | very strong / fair | no | Apache-2.0 | Mandarin SOTA class; LLM-L (8.3B) too big |
| Fun-ASR-Nano | 0.8B | strong / good | no | check | LLM-based, needs funasr |
| Dolphin base/small | 140M / 372M | good / n.a. | no | Apache-2.0 | Eastern languages and dialects |
| Parakeet / Canary (NVIDIA) | 0.6-1B | none / strong | yes | CC-BY-4.0 | no Mandarin: not suitable |

Runtime notes for this machine (Python 3.13, RTX 5060 Ti, sm_120):

- **sherpa-onnx** ships Python 3.13 wheels and runs SenseVoice,
  Paraformer (incl. streaming), Whisper, FireRedASR and Dolphin on CPU
  with no torch dependency, so it is the cheapest way to add models.
- **CTranslate2** (faster-whisper) GPU wheels link against CUDA 12 and
  cuDNN 9, while this project's torch uses CUDA 13 libraries. This
  machine also has `/usr/local/cuda-12` (`libcublas.so.12`,
  `libcudnn.so.9`) on the ldconfig path, and the faster-whisper row
  above ran on the GPU that way. Without those libraries fall back
  to `--device cpu` (int8).
