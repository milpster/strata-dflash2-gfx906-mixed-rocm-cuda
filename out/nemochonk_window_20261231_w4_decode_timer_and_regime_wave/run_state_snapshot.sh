#!/usr/bin/env bash
set -uo pipefail
cd /mnt/srcds/land-nemochonk/merge
EV=${NC_EV:-/mnt/srcds/land-nemochonk/merge/out/nemochonk_window_20261231_w4_decode_timer_and_regime_wave}
TAG=${1:?tag required}
{
  echo "tag=$TAG at=$(date -Iseconds)"
  echo "memavailable_mib=$(awk '/^MemAvailable:/ {print int($2/1024)}' /proc/meminfo)"
  echo "swap_used_mib=$(awk '/^SwapTotal:/ {t=$2} /^SwapFree:/ {f=$2} END {print int((t-f)/1024)}' /proc/meminfo)"
  for c in card2 card3; do
    echo "${c}_used_mib=$(awk '{printf "%d", $1/1048576}' /sys/class/drm/$c/device/mem_info_vram_used)"
    echo "${c}_busy=$(cat /sys/class/drm/$c/device/gpu_busy_percent)"
  done
  echo "card2_kernel_lines=$(journalctl -b 0 --no-pager -q -k 2>/dev/null | grep -c '0000:04:00.0')"
  echo "gpu_reset_begin=$(journalctl -b 0 --no-pager -q -k 2>/dev/null | grep -c 'GPU reset begin')"
  echo "queues_reset=$(journalctl -b 0 --no-pager -q -k 2>/dev/null | grep -c 'Queues reset on process')"
  echo "device_lost=$(journalctl -b 0 --no-pager -q -k 2>/dev/null | grep -c 'device lost from bus')"
  echo "qwen4_health=$(curl -sS --max-time 5 http://127.0.0.1:8009/health 2>/dev/null || echo UNREACHABLE)"
  echo "port8010_listening=$(ss -H -ltn 'sport = :8010' | wc -l)"
} > "$EV/${TAG}.txt" 2>&1
cat "$EV/${TAG}.txt"
