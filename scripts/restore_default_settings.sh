#!/usr/bin/env bash
# Undo apply_realtime_settings.sh. Does not reboot or restore a kernel.
set -euo pipefail
pid=$(pgrep -u "$USER" -f '/llama-server' | head -n 1 || true)
if [[ -z "${pid}" ]]; then
  echo "llama-server is not running; nothing to restore" >&2
  exit 0
fi
last=$(($(nproc) - 1))
taskset -pc "0-${last}" "$pid"
renice -n 0 -p "$pid"
echo "llama pid ${pid} restored to CPUs 0-${last}, nice 0"
ps -o pid,cls,ni,psr,comm -p "$pid"
