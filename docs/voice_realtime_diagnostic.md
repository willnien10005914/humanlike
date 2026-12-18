# Voice realtime diagnostic

Measured on the Jetson Orin Nano at 2026-12-18 18:45 CST, before any scheduling change. Nothing in this pass modified the kernel, IRQ affinity, CPU governor, or bootloader.

## Host

| Item | Value |
|---|---|
| Kernel | Linux 6.8.12-1021-tegra, `SMP PREEMPT` |
| PREEMPT_RT | Not in the running kernel (`uname` reports `PREEMPT`, not `PREEMPT_RT`) |
| L4T | R39.2.1, GCID 46758480, 2026-08-07 |
| JetPack | nvidia-jetpack 7.2.2-b56 |
| CPU | 6x Cortex-A78AE, online 0-5, max 1728 MHz, min 115 MHz |
| Governor | `schedutil` on every core. Idle frequencies were about 0.7-1.3 GHz |
| Memory | 7.4 GiB, about 5.0 GiB used with llama-server loaded |
| RT permission | `ulimit -Hr` and `-Sr` are 0. `ulimit -e` (nice ceiling) is 0 |
| `sched_rt_runtime_us` | 950000 (default 95% cap) |

`SCHED_FIFO` and `SCHED_RR` cannot be applied by the `jetson` user. A negative nice value cannot be applied either. A positive nice (lower priority) on llama-server can.

## What is actually running

`.runtime/settings.env` sets `LLAMA_MODEL=models/Llama-3.2-3B-Instruct-Q4_K_M.gguf` and `HUMANLIKE_RUNTIME=python`. Qwen 2.5 1.5B is on disk (`qwen2.5-1.5b-instruct-q4_k_m.gguf`, 1.1 GB) but it is not the process llama-server was started with. This pass did not switch models.

Services after restart: `humanlike-llama`, `humanlike-search`, `humanlike-web`. The hourly `humanlike-knowledge.timer` was left stopped so a refresh would not compete with the measurement. Pinggy was not started.

Every llama-server, Python, and waitress thread was `SCHED_OTHER` (`TS`), real-time priority `-`, static priority 19 (nice 0). Threads were free to run on CPUs 0-5.

## Audio path

The microphone is not captured by ALSA on the Jetson. The browser sends 16 kHz PCM16 frames of 512 samples (32 ms, 1024 bytes) over the `/voice` websocket. `app.py` checks that size and used to `await session.frame()` inside the socket reader.

Local ALSA cards are the Jetson HDA HDMI outputs and the APE ADMAIF devices. USB xHCI and `snd_hda_tegra` interrupts are already delivered on CPU 0 only. No ALSA xrun lines were available from `dmesg` without extra privileges, and the voice path does not use those devices. IRQ affinity was not changed.

## VAD and wake word

- VAD is Silero through sherpa-onnx (`engines.new_vad`). Threshold defaults to 0.65 (`VAD_THRESHOLD`). Minimum speech 160 ms, minimum silence 480 ms, window 512 samples.
- There is no separate wake-word model. After VAD closes a segment, SenseVoice ASR runs on one thread, then `addressed_text()` looks for 小廣同學 at the start of the text.
- While a song or news clip holds the floor, `frame()` returns immediately unless the listen-for-stop button is on. The wake word is not scored during that playback.

### Measured VAD cost

Same process, 512-sample frames, while llama-server was loaded:

| Condition | n | p50 | p95 | max |
|---|---:|---:|---:|---:|
| Idle | 400 | 0.373 ms | 0.408 ms | 0.429 ms |
| During a Llama 3.2 3B completion (8.57 s, HTTP 200) | 800 | 0.370 ms | 0.404 ms | 0.968 ms |

VAD itself is not missing the wake word. A frame is ready in well under 1 ms even while the 3B model is generating.

## Where time actually goes

`web.log` on this board has `endpoint→first answer` values from 144 ms to 8561 ms. The long ones are after VAD has already closed the segment: ASR, Llama, and Kokoro share the six cores with the web process.

The socket reader used to wait inside `Conversation.frame()`. Two calls on that path wait for the in-flight reply to finish cancelling:

- barge-in calls `interrupt()`, which awaited the LLM/TTS task
- a new utterance called `begin_utterance()`, which awaited the previous task

While that wait runs, the reader does not take the next microphone frame. The reader also closes the socket if frames arrive faster than about 3 seconds of backlog (`budget < 0`, "Audio arriving too fast"). A multi-second cancel under Llama load can therefore drop the rest of the wake phrase or disconnect the call. That matches "the mic received audio, but the wake word was not handled."

## PREEMPT_RT

The installed NVIDIA kernel is the stock preemptible kernel for this L4T, not PREEMPT_RT. Replacing it would mean an NVIDIA-supported kernel rebuild or flash. That was not done. Userspace measurements do not show kernel scheduling latency inside VAD: the p95 stays under 1 ms. PREEMPT_RT is not the next step.

## Not changed in the diagnostic pass

IRQ affinity, CPU governor, kernel command line, bootloader, and the selected GGUF stayed as they were.
