#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
root=$PWD
units="${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user"
mkdir -p "$units" .runtime
if [[ ! -s .runtime/settings.env ]]; then
    (umask 077; .venv/bin/python -c 'import secrets; print(f"HUMANLIKE_CODE={secrets.randbelow(10**16):016d}")' > .runtime/settings.env)
fi
if [[ ! -s .runtime/llama.key ]]; then
    (umask 077; .venv/bin/python -c 'import secrets; print(secrets.token_urlsafe(32))' > .runtime/llama.key)
fi

cat > "$units/humanlike-llama.service" <<EOF
[Unit]
Description=Humanlike local language model

[Service]
WorkingDirectory=$root
EnvironmentFile=$root/.runtime/settings.env
ExecStart=/bin/bash "$root/run-llama.sh"
Restart=on-failure
RestartSec=3
StandardOutput=append:$root/.runtime/llama.log
StandardError=inherit

[Install]
WantedBy=default.target
EOF

cat > "$units/humanlike-web.service" <<EOF
[Unit]
Description=Humanlike voice app
Wants=humanlike-llama.service
After=humanlike-llama.service

[Service]
WorkingDirectory=$root
EnvironmentFile=$root/.runtime/settings.env
ExecStart="$root/.venv/bin/python" "$root/app.py"
Restart=on-failure
RestartSec=3
StandardOutput=append:$root/.runtime/web.log
StandardError=inherit

[Install]
WantedBy=default.target
EOF

cat > "$units/humanlike-knowledge.service" <<EOF
[Unit]
Description=Humanlike offline knowledge refresh

[Service]
Type=oneshot
WorkingDirectory=$root
EnvironmentFile=-$root/.runtime/settings.env
ExecStart="$root/.venv/bin/python" "$root/knowledge_agent.py"
StandardOutput=append:$root/.runtime/knowledge.log
StandardError=inherit
EOF

cat > "$units/humanlike-knowledge.timer" <<EOF
[Unit]
Description=Refresh Humanlike offline knowledge every hour

[Timer]
OnBootSec=3min
OnUnitActiveSec=1h
Persistent=true

[Install]
WantedBy=timers.target
EOF

systemctl --user daemon-reload
systemctl --user enable humanlike-llama.service humanlike-web.service humanlike-knowledge.timer
systemctl --user restart humanlike-llama.service humanlike-web.service
systemctl --user start humanlike-knowledge.timer
# Warm the knowledge store once during deploy so offline answers work immediately.
"$root/.venv/bin/python" "$root/knowledge_agent.py" || true
