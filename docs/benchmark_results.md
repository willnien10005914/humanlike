# Benchmark results

Date: 2026-12-18, Jetson Orin Nano, llama-server on `Llama-3.2-3B-Instruct-Q4_K_M.gguf`, six cores, `schedutil`, no RT priority. Numbers below are measured, not targets.

## VAD frame time

512 samples at 16 kHz. Silero already loaded.

| Run | p50 | p95 | max | n |
|---|---:|---:|---:|---:|
| Idle, before the reader change | 0.373 ms | 0.408 ms | 0.429 ms | 400 |
| While Llama generated for 8.57 s (HTTP 200) | 0.370 ms | 0.404 ms | 0.968 ms | 800 |

The engineering goal of "wake p95 under 200 ms after the audio chunk is available" is already met for VAD. The chunk is processed in about 1 ms. The misses came from the socket reader not taking the chunk until Llama cancellation finished, which `web.log` shows can be several seconds (`endpoint→first answer` up to 8561 ms on 2026-12-17).

## What was not claimed

- A 30-minute soak was not run. `scripts/benchmark_voice_pipeline.sh` repeats the short VAD measurement; it is not a half-hour call.
- CPU-affinity and nice were not left enabled. VAD did not slow down under Llama, so pinning cores would not explain the missed wake word. The apply/restore scripts are there to repeat that experiment without rebooting.
- No before/after wake-word accuracy on a live microphone is included. The browser mic cannot be driven from this host. The code change keeps those frames queued, in order, while a reply is cancelled.
- Zero dropped frames is the expected steady state. Drops are counted only after 16 seconds of backlog in `audio.dropped`.

## Repeat

```bash
cd ~/humanlike
bash scripts/benchmark_voice_pipeline.sh
bash scripts/benchmark_voice_pipeline.sh --apply
```

`--apply` pins llama-server to CPUs 4-5 at nice 5 for the run, then restores CPUs 0-5 at nice 0.
