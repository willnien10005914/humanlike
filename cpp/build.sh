#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
root="$(cd .. && pwd)"
sherpa="$root/.venv/lib/python3.12/site-packages/sherpa_onnx"
cmake -S . -B build -DSHERPA_ROOT="$sherpa" -DCMAKE_BUILD_TYPE=Release
cmake --build build -j 3
cp -f build/humanlike-cpp "$root/.runtime/humanlike-cpp"
echo "built $root/.runtime/humanlike-cpp"
