# Streaming mode

`manuo --mode streaming` transcribes while the hotkey is held: a live
preview of the current hypothesis is shown on a terminal status line
(stderr, TTY only) and the text is committed on release.

## How it works

- **Native streaming backends** (`supports_streaming = True`, e.g.
  `fake`) are used directly through `backend.stream(chunks)`.
- **Batch-only backends** (whisper, qwen, mimo) are wrapped by
  `redecode_stream` in `session/streaming.py`:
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
uv run python scripts/stream_bench.py --model whisper speech.wav
```

Not measured with a real backend yet (no whisper/qwen extra in the
build worktree and no time under the shared model lock); run the
command above to fill this in.
