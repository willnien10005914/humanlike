#!/usr/bin/env bash
# Optional, reversible CFS tweak for llama-server only.
# Does not set SCHED_FIFO/RR, move IRQs, change the governor, or touch the kernel.
set -euo pipefail
pid=$(pgrep -u "$USER" -f '/llama-server' | head -n 1 || true)
if [[ -z "${pid}" ]]; then
  echo "llama-server is not running" >&2
  exit 1
fi
cpuset=${LLAMA_CPUSET:-4,5}
nice=${LLAMA_NICE:-5}
echo "llama pid ${pid}: CPUAffinity ${cpuset}, nice ${nice}"
taskset -pc "$cpuset" "$pid"
renice -n "$nice" -p "$pid"
echo "Applied. Revert with scripts/restore_default_settings.sh"
ps -o pid,cls,ni,psr,comm -p "$pid"
