#!/usr/bin/env bash
# Read-only snapshot of the Jetson voice host. Does not change kernel, IRQ, or CPU settings.
set -u
echo "== uname =="
uname -a
echo "== L4T =="
cat /etc/nv_tegra_release 2>/dev/null || true
echo "== jetpack =="
dpkg -l nvidia-jetpack 2>/dev/null | awk 'NR==1 || /nvidia-jetpack/'
echo "== preempt =="
uname -a | tr ' ' '\n' | grep -i preempt || true
echo "== cpu =="
nproc
lscpu | sed -n '1,25p'
echo "== governor =="
for cpu in /sys/devices/system/cpu/cpu[0-9]*; do
  printf '%s governor=%s cur=%s max=%s\n' \
    "$(basename "$cpu")" \
    "$(cat "$cpu/cpufreq/scaling_governor" 2>/dev/null || echo n/a)" \
    "$(cat "$cpu/cpufreq/scaling_cur_freq" 2>/dev/null || echo n/a)" \
    "$(cat "$cpu/cpufreq/scaling_max_freq" 2>/dev/null || echo n/a)"
done
echo "== rt limits =="
echo "rtprio soft=$(ulimit -Sr) hard=$(ulimit -Hr) nice=$(ulimit -e)"
echo "sched_rt_runtime_us=$(cat /proc/sys/kernel/sched_rt_runtime_us 2>/dev/null || echo n/a)"
echo "== threads =="
ps -eLo pid,tid,cls,rtprio,pri,psr,pcpu,comm | awk 'NR==1 || /llama-server|python|waitress/'
echo "== audio cards =="
cat /proc/asound/cards 2>/dev/null || true
echo "== irq audio/usb =="
grep -iE 'xhci|hda|adma|usb' /proc/interrupts || true
echo "== health =="
curl -sf -m 3 http://127.0.0.1:8080/api/health || echo 'web not listening'
echo
