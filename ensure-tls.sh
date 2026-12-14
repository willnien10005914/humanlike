#!/usr/bin/env bash
# Create a local self-signed TLS cert covering LAN IP(s) so browsers allow the mic.
set -euo pipefail
cd -- "$(dirname -- "$0")"
dir=.runtime/certs
crt="$dir/cert.pem"
key="$dir/key.pem"
mkdir -p "$dir"
ips=(127.0.0.1 192.168.55.1)
while read -r ip; do
    [[ -n "$ip" ]] && ips+=("$ip")
done < <(hostname -I 2>/dev/null | tr ' ' '\n' | grep -E '^[0-9.]+$' || true)
mapfile -t ips < <(printf '%s\n' "${ips[@]}" | awk '!seen[$0]++')

need=0
if [[ ! -s "$crt" || ! -s "$key" ]]; then
    need=1
else
    for ip in "${ips[@]}"; do
        if ! openssl x509 -in "$crt" -noout -text 2>/dev/null | grep -q "IP Address:${ip}"; then
            need=1
            break
        fi
    done
fi
[[ "$need" -eq 0 ]] && exit 0

conf=$(mktemp)
trap 'rm -f "$conf"' EXIT
{
    cat <<'EOF'
[req]
distinguished_name = dn
x509_extensions = ext
prompt = no
[dn]
CN = humanlike.local
[ext]
keyUsage = digitalSignature, keyEncipherment
extendedKeyUsage = serverAuth
subjectAltName = @alt
[alt]
DNS.1 = localhost
DNS.2 = humanlike.local
EOF
    i=1
    for ip in "${ips[@]}"; do
        printf 'IP.%s = %s\n' "$i" "$ip"
        i=$((i + 1))
    done
} > "$conf"

umask 077
openssl req -x509 -newkey rsa:2048 -nodes -sha256 -days 825 \
    -keyout "$key" -out "$crt" -config "$conf" -extensions ext >/dev/null
printf 'Wrote TLS cert for: %s\n' "${ips[*]}"
