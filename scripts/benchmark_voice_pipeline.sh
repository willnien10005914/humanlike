#!/usr/bin/env bash
# Time Silero VAD frames while idle and while llama-server is generating.
# Prints measured milliseconds. Does not change scheduling unless --apply is passed.
set -euo pipefail
cd "$(dirname "$0")/.."
apply=0
if [[ "${1:-}" == "--apply" ]]; then
  apply=1
  bash scripts/apply_realtime_settings.sh
fi
.venv/bin/python - << 'PY'
import json, time, urllib.request
import numpy as np
from engines import FRAME, new_vad

def sample(vad, n, frame):
    times = []
    for _ in range(n):
        started = time.perf_counter()
        vad.accept_waveform(frame)
        times.append((time.perf_counter() - started) * 1000)
    times.sort()
    def pct(p):
        return times[min(len(times) - 1, round(p / 100 * (len(times) - 1)))]
    return pct(50), pct(95), times[-1], len(times)

vad = new_vad()
rng = np.random.default_rng(1)
speech = rng.normal(0, 0.05, FRAME).astype(np.float32)
for _ in range(30):
    vad.accept_waveform(speech)
idle = sample(vad, 300, speech)
print(f"idle_vad_ms p50={idle[0]:.3f} p95={idle[1]:.3f} max={idle[2]:.3f} n={idle[3]}")

key = open(".runtime/llama.key").read().strip()
body = json.dumps({
    "messages": [{"role": "user", "content": "Count from 1 to 40."}],
    "max_tokens": 80,
    "temperature": 0,
    "stream": False,
}).encode()
req = urllib.request.Request(
    "http://127.0.0.1:8081/v1/chat/completions",
    data=body,
    headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"},
)
holder = {}
def call():
    started = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            holder["status"] = resp.status
            resp.read(64)
    except Exception as exc:
        holder["error"] = type(exc).__name__
    holder["sec"] = round(time.perf_counter() - started, 3)
import threading
thread = threading.Thread(target=call)
thread.start()
time.sleep(0.3)
load = sample(vad, 400, speech)
thread.join(130)
print(f"load_vad_ms p50={load[0]:.3f} p95={load[1]:.3f} max={load[2]:.3f} n={load[3]}")
print("llama", {k: holder[k] for k in ("status", "error", "sec") if k in holder})
PY
if [[ "$apply" == 1 ]]; then
  bash scripts/restore_default_settings.sh
fi
