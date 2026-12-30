#!/usr/bin/env bash
set -uo pipefail
cd /mnt/srcds/land-nemochonk/merge
EV=out/nemochonk_window_20261231_w4_decode_timer_and_regime_wave
{
  echo "window_open_at=$(date -Iseconds)"
  echo "memavailable_mib=$(awk '/^MemAvailable:/ {print int($2/1024)}' /proc/meminfo)"
  echo "swap_used_mib=$(awk '/^SwapTotal:/ {t=$2} /^SwapFree:/ {f=$2} END {print int((t-f)/1024)}' /proc/meminfo)"
  for c in card2 card3; do
    echo "${c}_used_mib=$(awk '{print int($1/1048576)}' /sys/class/drm/${c}/device/mem_info_vram_used)"
    echo "${c}_total_mib=$(awk '{print int($1/1048576)}' /sys/class/drm/${c}/device/mem_info_vram_total)"
  done
  echo "card2_kernel_lines=$(journalctl -b 0 --no-pager -q -k 2>/dev/null | grep -c '0000:04:00.0')"
  echo "gpu_reset_begin=$(journalctl -b 0 --no-pager -q -k 2>/dev/null | grep -c 'GPU reset begin')"
  echo "queues_reset=$(journalctl -b 0 --no-pager -q -k 2>/dev/null | grep -c 'Queues reset on process')"
  echo "device_lost=$(journalctl -b 0 --no-pager -q -k 2>/dev/null | grep -c 'device lost from bus')"
  echo "ring_page0_timeout=$(journalctl -b 0 --no-pager -q -k 2>/dev/null | grep -c 'ring page0 timeout')"
  echo "soft_lockup=$(journalctl -b 0 --no-pager -q -k 2>/dev/null | grep -c 'BUG: soft lockup')"
  echo "port_8010_listeners=$(ss -lntp 2>/dev/null | grep -c ':8010 ')"
  echo "port_8101_listeners=$(ss -lntp 2>/dev/null | grep -c ':8101 ')"
  echo "prod_8009_health=$(curl -sS --max-time 5 -o /dev/null -w 'http=%{http_code}' http://127.0.0.1:8009/health 2>/dev/null)"
  echo "steam_active=$(systemctl --user is-active steam 2>/dev/null || echo n/a)"
  echo "game_processes=$(pgrep -c -f steam_app_ 2>/dev/null || echo 0)"
  echo "loadavg=$(cat /proc/loadavg)"
  echo "lock=$(tr '\n' ' ' < /mnt/srcds/Strata/run/gfx906-window-owner.lock)"
} > "$EV/window_open.txt" 2>&1
cat "$EV/window_open.txt"
