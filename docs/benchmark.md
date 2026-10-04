# ASR backend benchmark

How to reproduce:

```bash
uv sync --extra qwen-asr --extra whisper --extra sensevoice \
  --extra faster-whisper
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

Not measured yet. The first real run (Qwen3-ASR-0.6B under the model
lock, weights already on disk) printed nothing in 7 minutes and was
killed by its timeout, probably stuck on heavy imports while ~30 jobs
shared the machine; the same hang was seen for `manuo --file`. Only the
harness itself is verified, by unit tests with the fake backend.

Fill this table by running the commands above, one model per call:

| model | model id | device | load s | first s | RTF | zh CER | en WER |
|---|---|---|---|---|---|---|---|

## Recommendation

No numbers yet, so the default stays `whisper` (large-v3). Expected
outcome, to be confirmed by the table: `qwen` for best zh accuracy on
the GPU, `sensevoice` when the GPU is busy or absent (CPU only, about
230 MB of weights), `faster-whisper` for English-heavy speech.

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
  `libcudnn.so.9`) on the ldconfig path, so the GPU should work;
  untested, fall back to `--device cpu` if it does not.
