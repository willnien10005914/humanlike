#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
if [[ -f .runtime/settings.env ]]; then
    # shellcheck disable=SC1091
    source .runtime/settings.env
fi
exec ssh -tt -o BatchMode=yes -o StrictHostKeyChecking=accept-new \
    -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 -o ServerAliveCountMax=3 \
    -p 443 -R "0:127.0.0.1:${PORT:-8080}" "${PINGGY_TARGET:-free.pinggy.io}" x:https
