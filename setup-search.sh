#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
root=$PWD
src="$root/.runtime/searxng"
units="${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user"
mkdir -p .runtime "$units"
if [[ ! -d "$src/.git" ]]; then
    git clone --depth 1 https://github.com/searxng/searxng.git "$src"
fi
python3 -m venv "$src/.venv"
"$src/.venv/bin/python" -m pip install -r "$src/requirements.txt" waitress

if [[ ! -s .runtime/searxng.yml ]]; then
    secret=$(python3 -c 'import secrets; print(secrets.token_hex(32))')
    (umask 077; cat > .runtime/searxng.yml <<EOF
use_default_settings:
  engines:
    keep_only:
      - duckduckgo
      - bing
server:
  secret_key: "$secret"
  limiter: false
  image_proxy: false
search:
  formats: [html, json]
outgoing:
  request_timeout: 3.0
  max_request_timeout: 5.0
valkey:
  url: false
EOF
    )
fi

cat > "$units/humanlike-search.service" <<EOF
[Unit]
Description=Humanlike local search gateway

[Service]
WorkingDirectory=$src
Environment="SEARXNG_SETTINGS_PATH=$root/.runtime/searxng.yml"
ExecStart="$src/.venv/bin/waitress-serve" --listen=127.0.0.1:8888 --threads=2 searx.webapp:app
Restart=on-failure
RestartSec=3

[Install]
WantedBy=default.target
EOF
systemctl --user daemon-reload
systemctl --user enable --now humanlike-search.service
printf 'Set SEARXNG_URL=http://127.0.0.1:8888 in .runtime/settings.env, then restart humanlike-web.service.\n'
