#!/usr/bin/env bash
# Choose the voice server. Python is the full app. C++ is the realtime voice loop.
#   bash run.sh            # HUMANLIKE_RUNTIME, or python
#   bash run.sh python
#   bash run.sh cpp
#   bash run.sh bench      # time one ASR call and one TTS call in both
set -euo pipefail
cd -- "$(dirname -- "$0")"
mode="${1:-${HUMANLIKE_RUNTIME:-python}}"

if [[ -n "${1:-}" && -z "${INVOCATION_ID:-}" && "$mode" != "bench" ]]; then
  systemctl --user stop humanlike-web >/dev/null 2>&1 || true
fi

case "$mode" in
  python)
    echo "runtime python" >&2
    exec .venv/bin/python app.py
    ;;
  cpp)
    if [[ ! -x .runtime/humanlike-cpp ]]; then
      echo "C++ server is not built. Run: bash cpp/build.sh" >&2
      exit 1
    fi
    echo "runtime cpp" >&2
    export LD_LIBRARY_PATH=".venv/lib/python3.12/site-packages/sherpa_onnx/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    exec .runtime/humanlike-cpp
    ;;
  bench)
    export LD_LIBRARY_PATH=".venv/lib/python3.12/site-packages/sherpa_onnx/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    echo "cpp" 
    .runtime/humanlike-cpp --bench
    echo "python"
    .venv/bin/python cpp/bench.py
    ;;
  *)
    echo "usage: bash run.sh [python|cpp|bench]" >&2
    exit 2
    ;;
esac
