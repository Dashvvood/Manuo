# Manuo interaction design

How a dictation feels from start-up to pasted text, what the user
sees in each state, what can go wrong, and why it works this way.

## Walkthrough (before this change)

1. **Start-up.** Logs the hotkey help, then the audio devices, then
   loads the model (often 10–60 s with no progress shown), then prints
   one dense `[Ready] model=… mode=… hotkey=…` line.
2. **Hold Shift + button8.** `recording=ON` is printed to the
   terminal, which is usually hidden behind the app being dictated
   into. Nothing on screen says the microphone is live.
3. **Release.** Recording stops and transcription starts in a worker
   thread. Again only terminal logs.
4. **Output.** Text is pasted with Ctrl+V. If the paste missed
   (wrong window, terminal needing Ctrl+Shift+V), the result is only
   on the clipboard; after the next dictation it is gone for good.
5. **Errors.** Every failure (mic busy, model crash, empty result,
   pressing while still transcribing) is a log line only.

Main problems: no visible state, no way to abort a bad recording,
accidental taps produce junk transcriptions, long dictations need the
button held the whole time, and lost results cannot be recovered.

## State machine

```text
             press (hold) / tap (toggle)
   IDLE ───────────────────────────────▶ RECORDING
    ▲   start refused (busy, mic error)     │  │  │
    │   → ERROR popup, stay IDLE            │  │  │ Esc
    │                                       │  │  ▼
    │◀──────── CANCELLED ◀──────────────────┘  │ (discard audio)
    │          held < min-duration             │
    │                                          │ release (hold) /
    │                                          │ second tap (toggle)
    │                                          ▼
    │◀── DONE (text) / EMPTY / ERROR ◀── TRANSCRIBING
```

- `Controller` (`src/manuo/ux.py`) owns the press/release/cancel
  logic and is the only thing `App` calls. It is lock-protected
  because the keyboard and mouse listeners run on separate threads.
- The controller shows `transcribing` the moment the hotkey is
  released (before `stop()`, so a fast backend cannot overtake it).
  `BatchSession` then reports `done`, `empty` or `error` through an
  optional `on_state` callback, and gained `cancel()`.
- A refused start (still transcribing, mic failed) is detected by
  checking `session.recording` after `start()`, so the controller
  never believes it is recording when it is not.

## Feedback per state

| state        | popup (`--feedback auto/notify`) | cue (`--beep`) |
|--------------|----------------------------------|----------------|
| recording    | "Manuo: recording" (stays up)    | high beep      |
| transcribing | "Manuo: transcribing"            | mid beep       |
| done         | "Manuo: done" + text preview     | –              |
| empty        | "Manuo: no speech"               | –              |
| cancelled    | "Manuo: cancelled" + reason      | falling pair   |
| error        | "Manuo: error" + message         | low beep       |

All popups of one dictation reuse one notification
(`notify-send --print-id/--replace-id`), so the bubble changes in
place instead of stacking, and they are marked transient so they
do not pile up in the notification history. notify-send runs on a
daemon worker thread and each cue is started on its own daemon
thread, so neither blocks the audio or hotkey threads; any failure
is logged and swallowed.

## Other improvements

- **Toggle mode** (`--trigger toggle`): tap to start, tap again to
  stop. Releases (button or modifier) are ignored, so long
  dictations do not need a held button.
- **Esc cancels** the current recording; the audio is discarded and
  nothing is pasted. Esc still reaches the focused app (pynput
  cannot swallow single keys without grabbing the keyboard).
- **Minimum duration** (`--min-duration`, default 0.3 s): shorter
  recordings are discarded as accidental taps. In toggle mode this
  also absorbs an accidental double tap.
- **History**: every pasted result is appended to
  `~/.local/share/manuo/history.jsonl` (`$XDG_DATA_HOME` honoured)
  as `{"ts": …, "text": …}`. `manuo history [-n N]` prints the last
  N entries. `MANUO_HISTORY=0` turns it off.
- **Repeat last** (`--repeat-hotkey SPEC`, off by default): re-sends
  the last result through the same output, for when a paste missed.
- **Banner**: after the model loads, one aligned block lists model,
  device, mode, input, output, hotkey semantics, cancel key, repeat
  key, feedback and history path.

## Failure modes

| failure                        | behaviour                          |
|--------------------------------|------------------------------------|
| press while transcribing       | start refused, "still transcribing"|
| mic cannot open                | start refused, "audio failed"      |
| tap shorter than min-duration  | discarded, "too short (0.12s)"     |
| model raises                   | "error" popup with the message     |
| model returns nothing          | "no speech" popup                  |
| no display / no notify-send    | `auto` falls back to logs only     |
| notify-send hangs or fails     | 5 s timeout on the worker, logged  |
| history file not writable      | logged, dictation still pasted     |
| streaming mode + Esc           | logged "not supported", keeps going|

## Decisions

- **notify-send instead of a Tk overlay.** The uv Python ships Tk,
  but an always-on-top window that grabs focus would swallow the
  Ctrl+V paste, and focus behaviour differs per window manager and
  cannot be verified headless. Desktop notifications never take
  focus and need no new dependency.
- **Popups on by default, cues off.** A silent visual cue is low
  risk; sounds are opt-in because the start beep can leak into the
  recording and many users dictate in shared rooms.
- **Repeat hotkey off by default.** Mouse buttons are scarce and the
  repeat button is not X11-grabbed, so it would also reach the
  focused app; the user should pick a free one deliberately.
- **Streaming sessions are left untouched** (another branch owns
  them): Esc logs that cancel is unsupported there, and a too-short
  streaming tap still stops normally.

## Follow-ups

- `StreamingSession.stop()` joins its worker for up to 30 s on the
  hotkey listener thread; it should finish asynchronously and emit
  the same `on_state` events as `BatchSession`.
- Give `StreamingSession` a `cancel()` and partial-text feedback.
- Optional Tk overlay that is explicitly non-focusable
  (override-redirect), once it can be tested on a real desktop.
- Grab the repeat button on X11 like the main trigger.
