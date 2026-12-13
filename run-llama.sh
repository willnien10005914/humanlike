#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
bin="${LLAMA_BIN:-.runtime/llama-vulkan/llama-b13170/llama-server}"
exec "$bin" --host 127.0.0.1 --port 8081 \
    -m models/qwen2.5-1.5b-instruct-q4_k_m.gguf \
    --api-key-file .runtime/llama.key \
    -ngl "${LLAMA_GPU_LAYERS:-99}" -c 2048 -np 1 -t 3 --no-webui --log-verbosity 2
