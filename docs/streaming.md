# Streaming mode

`manuo --mode streaming` transcribes while the hotkey is held: a live
preview of the current hypothesis is shown on a terminal status line
(stderr, TTY only) and the text is committed on release.

## How it works

- **Native streaming backends** (`supports_streaming = True`, e.g.
  `fake`) are used directly through `backend.stream(chunks)`.
- **Batch-only backends** (whisper, faster-whisper, qwen, sensevoice,
  mimo) are wrapped by `redecode_stream` in `session/streaming.py`.
  In the app every backend sits inside `PostCheckBackend`, whose
  `stream()` runs `redecode_stream` on the inner backend, applies the
  offline cleaning to each partial and the full back-check to the
  final event:
  1. Audio arrives in ~100 ms chunks. An energy VAD (voice activity
     detection; RMS above -45 dBFS) drops leading silence, keeping a
     300 ms pre-roll so soft onsets are not cut.
  2. Every 500 ms of new audio the segment buffer is decoded again.
     The step grows to the last decode time when the backend is
     slower than real time, so decodes do not pile up.
  3. **LocalAgreement-2** (as in whisper_streaming): the longest common
     prefix of the last two hypotheses is committed and never revised;
     the rest is the tentative tail. Tokens are words, and each CJK
     character is its own token.
  4. A 700 ms pause, or a 15 s buffer, closes the segment: its whole
     hypothesis is committed and the buffer restarts empty, so decode
     cost stays bounded however long you speak.
  5. On release the remaining buffer is decoded once more and the final
     event carries the full text.

## Output policy

| `--stream-output` / `MANUO_STREAM_OUTPUT` | behaviour |
|---|---|
| `final` (default) | live preview, final text pasted once on release |
| `incremental` | committed text is typed while you speak; the rest on release |

`incremental` writes to the configured `--output` sink several times
while the hotkey is held. Each write releases Shift/Ctrl/Alt before
Ctrl+V, which would end a modifier chord, and a clipboard would keep
only the last fragment. So it falls back to `final` (with a warning)
unless the hotkey has no modifier (e.g. `--hotkey button8`) and the
output is `paste`, `type` or `stdout`.

## Cancelling

Esc, or a tap shorter than `--min-duration`, calls
`StreamingSession.cancel()`: the microphone stops, the worker finishes
its last decode in the background and the final text is discarded.
`stop()` never blocks the hotkey thread; `wait()` joins the worker
(used by tests and `scripts/stream_bench.py`). In `incremental` mode
the text already typed stays in place.

## Pause detection

Batch-only backends are re-decoded; an energy VAD decides when a
pause closes a segment. Chunks below `--vad-dbfs` / `MANUO_VAD_DBFS`
(default -45 dBFS) count as silence; raise it in a noisy room, lower
it for a quiet microphone.

## UI hook

`StreamingSession.listeners` is a list of callbacks that receive every
`TranscriptEvent` (`text` = committed + tentative, `committed` = stable
prefix, `is_final`). The default list holds the terminal `StatusLine`;
an overlay can append its own callback.

## Latency

Each session logs `[Latency] first_partial_ms=... final_ms=...`
(first non-empty partial after press, final text after release).

To measure with a real backend, replay a file at real-time speed
(a simulated mic) and "release" when the audio ends:

```bash
uv run python scripts/stream_bench.py --model qwen speech.wav
```

Measured 2026-10-04 (RTX 5060 Ti, 19.2 s of Mandarin: four AISHELL
clips with 0.4 s gaps, `--stream-output final`, backend warmed up as
the app does, postcheck on):

| backend | first partial | final after release | partials |
|---|---|---|---|
| qwen Qwen3-ASR-0.6B | 1062 ms | 188 ms | 34 |
| qwen Qwen3-ASR-1.7B | 1086 ms | 200 ms | 34 |
| sensevoice (cpu) | 1050 ms | 173 ms | 34 |
| faster-whisper large-v3-turbo | 1173 ms | 251 ms | 34 |
| whisper large-v3-turbo (not warmed) | 1592 ms | 204 ms | 34 |

The first partial is bounded below by the pipeline, not the model:
~300 ms pre-roll, the 500 ms decode step and the VAD onset come to
about 1 s before the first decode starts; the decode itself adds
100-200 ms. Without the warm-up the first decode of Qwen3-ASR-0.6B
took 1.8 s (`first_partial_ms=1846`). The final latency is one
decode of the remaining buffer plus the postcheck, 180-250 ms.

Observed artefacts: LocalAgreement occasionally doubles a character
at a segment seam (`一二线线城市` with SenseVoice), and with
`--language zh` Qwen started two English segments with `他` instead of
`He`. A 34.7 s English clip with Qwen3-ASR-0.6B: first partial
2053 ms (not warmed), final 579 ms, 64 partials, text otherwise
correct.
