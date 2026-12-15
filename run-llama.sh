#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
if [[ -f .runtime/settings.env ]]; then
    set -a
    # shellcheck disable=SC1091
    source .runtime/settings.env
    set +a
fi
bin="${LLAMA_BIN:-.runtime/llama-vulkan/llama-b13170/llama-server}"
model="${LLAMA_MODEL:-models/qwen2.5-1.5b-instruct-q4_k_m.gguf}"
# mmap keeps weights on the NVMe so they can be dropped from RAM. --fit leaves
# room for speech, and a small prompt cache stops llama from reserving 8GB.
exec "$bin" --host 127.0.0.1 --port 8081 \
    -m "$model" \
    --api-key-file .runtime/llama.key \
    --load-mode mmap \
    --fit on --fit-target "${LLAMA_FIT_TARGET:-2200}" \
    --cache-ram "${LLAMA_CACHE_RAM:-256}" \
    -c "${LLAMA_CTX:-2048}" -np 1 \
    -t "${LLAMA_THREADS:-2}" -tb "${LLAMA_THREADS:-2}" \
    -ctk q8_0 -ctv q8_0 \
    --no-webui --log-verbosity 2
