#!/usr/bin/env bash
# Install/refresh systemd user units, stop any previous humanlike processes, then start one clean set.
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
bash "$root/ensure-tls.sh"

cat > "$units/humanlike-llama.service" <<EOF
[Unit]
Description=Humanlike local language model

[Service]
Type=simple
WorkingDirectory=$root
EnvironmentFile=$root/.runtime/settings.env
ExecStart=/bin/bash "$root/run-llama.sh"
KillMode=control-group
KillSignal=SIGTERM
TimeoutStopSec=20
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
Type=simple
WorkingDirectory=$root
EnvironmentFile=$root/.runtime/settings.env
ExecStart="$root/.venv/bin/python" "$root/app.py"
KillMode=control-group
KillSignal=SIGTERM
TimeoutStopSec=25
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
KillMode=control-group
KillSignal=SIGTERM
TimeoutStartSec=600
TimeoutStopSec=30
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

# Stop the managed units first so a re-deploy never stacks a second llama/web/agent.
systemctl --user daemon-reload
systemctl --user stop humanlike-web.service humanlike-llama.service humanlike-knowledge.service 2>/dev/null || true
systemctl --user reset-failed humanlike-web.service humanlike-llama.service humanlike-knowledge.service 2>/dev/null || true

# Sweep leftovers that escaped the cgroup (orphaned yt-dlp/ffmpeg/python after a hard kill).
# Never kill this shell, its parent, or any cmdline that is only a pgrep/grep of the pattern.
sweep_leftovers() {
    local pattern="$1"
    local pid cmd survivors=()
    while read -r pid; do
        [[ -z "$pid" || "$pid" == "$$" || "$pid" == "$PPID" ]] && continue
        cmd=$(tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null || true)
        [[ -z "$cmd" ]] && continue
        case "$cmd" in
            *pgrep*|*deploy-services.sh*|*bash*-c*) continue ;;
        esac
        survivors+=("$pid")
    done < <(pgrep -u "$USER" -f "$pattern" || true)
    if ((${#survivors[@]})); then
        printf 'Stopping leftover processes matching %s: %s\n' "$pattern" "${survivors[*]}"
        kill -TERM "${survivors[@]}" 2>/dev/null || true
        sleep 1
        kill -KILL "${survivors[@]}" 2>/dev/null || true
    fi
}
sweep_leftovers "$root/app\\.py"
sweep_leftovers "$root/knowledge_agent\\.py"
sweep_leftovers "$root/.runtime/llama-vulkan/.*/llama-server"
# Match real worker binaries only (avoid false hits on shell lines that mention these names).
sweep_leftovers '/[y]t-dlp( |$)'
sweep_leftovers '/[f]fmpeg( |$).*(humanlike|runtime/music)'
# Free the ports the services bind, in case a zombie still holds them.
if command -v fuser >/dev/null 2>&1; then
    fuser -k 8080/tcp 2>/dev/null || true
    fuser -k 8081/tcp 2>/dev/null || true
    fuser -k 8443/tcp 2>/dev/null || true
fi

systemctl --user enable humanlike-llama.service humanlike-web.service humanlike-knowledge.timer
systemctl --user start humanlike-llama.service
systemctl --user start humanlike-web.service
systemctl --user start humanlike-knowledge.timer

# One clean knowledge refresh after services are up (timer keeps it warm later).
systemctl --user start humanlike-knowledge.service || \
    "$root/.venv/bin/python" "$root/knowledge_agent.py" || true

printf 'Deployed. Active processes:\n'
systemctl --user --no-pager --full status humanlike-llama.service humanlike-web.service humanlike-knowledge.timer | sed -n '1,80p'
pgrep -af "app\\.py|llama-server|knowledge_agent" || true
printf '\nOpen on PC (microphone needs HTTPS):\n  https://192.168.55.1:8443\n  (HTTP http://192.168.55.1:8080 stays for Pinggy; browsers block mic on plain HTTP.)\n'
