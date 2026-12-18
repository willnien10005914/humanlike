# Voice realtime optimization

## Cause

Wake-word misses were not a slow Silero call. Each 32 ms frame takes about 0.4 ms, including while Llama 3.2 3B is generating. See `docs/voice_realtime_diagnostic.md`.

The microphone reader was waiting on the same coroutine that cancels an in-flight Llama/TTS reply. During that wait the next frames were stuck in the socket, and a long enough stall tripped the "audio arriving too fast" disconnect. Wake detection then never saw a complete utterance. Wake itself is SenseVoice text plus `addressed_text()`, after VAD, not a separate engine.

## What changed

1. `app.py` reads websocket audio into a bounded deque (500 frames, 16 seconds) and a separate pump runs `frame()` in order. Text controls share that pump, so they never run at the same time as `frame()`, but the socket reader no longer waits for VAD or for Llama. If the deque is full, the oldest frame is dropped and `/api/health` reports `audio.dropped`.
2. Barge-in uses `interrupt(..., wait=False)`. The reply is cancelled and the epoch is bumped so later audio from that reply is discarded, but the microphone pump does not wait for Llama to notice the cancellation. `interrupt()` with the default `wait=True` still waits; the barge-in test uses that default.
3. `begin_utterance()` cancels the previous turn without awaiting it, for the same reason.

The live model, web API, and page were not redesigned. Python remains the server (`HUMANLIKE_RUNTIME=python`).

## Scheduling that was not applied

| Requested knob | Decision |
|---|---|
| `SCHED_FIFO` / `SCHED_RR` | Not applied. Hard `rtprio` is 0, so the call would fail. Normal `SCHED_OTHER` remains the fallback. |
| Pin VAD and wake to their own cores | Not applied. They are not separate threads. VAD runs on the asyncio pump; wake runs after ASR on the existing `asr` pool. Pinning the whole Python process to one core would make ASR and TTS share that core. |
| Move USB / HDA IRQs | Not applied. The browser supplies the microphone. Those IRQs are already on CPU 0. No measurement showed they delay VAD. |
| PREEMPT_RT, governor, bootloader | Not applied. |
| Switch Llama 3.2 3B to Qwen 2.5 1.5B | Not applied. `LLAMA_MODEL` in `.runtime/settings.env` selects Llama 3.2 3B. |

`config/realtime_audio.yaml` records the experimental map with `enabled: false`. `scripts/apply_realtime_settings.sh` can still pin llama-server to CPUs 4-5 and set nice 5. `scripts/restore_default_settings.sh` puts it back on CPUs 0-5 at nice 0. Neither script touches IRQs or the kernel.

## How to run

On the Jetson, from `~/humanlike`:

```bash
systemctl --user start humanlike-search humanlike-llama humanlike-web
bash scripts/diagnose_realtime.sh
bash scripts/benchmark_voice_pipeline.sh
# optional, reversible:
bash scripts/apply_realtime_settings.sh
bash scripts/restore_default_settings.sh
```

The web listener is `http://192.168.55.1:8080` and HTTPS `https://192.168.55.1:8443`. Health is `GET /api/health`. While a call is up, the JSON can include `audio.queued`, `audio.dropped`, `audio.last_ms`, and `audio.slow`.

## Rollback

The behavior change is the two Python files. Restore the previous `app.py` and `conversation.py` from git (`dd0c9cd`) and restart `humanlike-web`. If the llama nice/affinity script was used, run `scripts/restore_default_settings.sh`. No kernel or IRQ rollback is required.
