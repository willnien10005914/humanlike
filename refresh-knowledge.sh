#!/usr/bin/env bash
# Refresh the offline knowledge SQLite used when 小安 cannot reach the live web.
set -euo pipefail
cd -- "$(dirname -- "$0")"
mkdir -p .runtime/knowledge
exec .venv/bin/python knowledge_agent.py "$@"
