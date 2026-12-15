#!/bin/bash
# Drop the file cache of the previous GGUF. The weights stay on the NVMe.
# Keep swappiness low so speech stays in RAM and only cold pages use swap.
set -euo pipefail
sync
echo 1 > /proc/sys/vm/drop_caches
sysctl -w vm.swappiness=10 >/dev/null
