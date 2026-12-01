#!/usr/bin/env bash
# G3 memory trail sampler (operator directive 2026-11-12: no quality claim apart from its memory
# cost). One row every 5 s: epoch, MemAvailable kB, SwapTotal/SwapFree kB, used VRAM bytes of
# cards 0/1. Stopped by its parent runner through the pid it recorded; never kills by pattern.
set -u
OUT=$1
echo "ts memavail_kb swaptotal_kb swapfree_kb vram0_used_b vram1_used_b" > "$OUT"
while :; do
  av=$(awk '/^MemAvailable:/{print $2}' /proc/meminfo)
  st=$(awk '/^SwapTotal:/{print $2}' /proc/meminfo)
  sf=$(awk '/^SwapFree:/{print $2}' /proc/meminfo)
  vr=$(rocm-smi --showmeminfo vram --csv 2>/dev/null | awk -F, '/^card0/{a=$3} /^card1/{b=$3} END{print (a==""?"0":a)" "(b==""?"0":b)}')
  echo "$(date +%s) $av $st $sf $vr" >> "$OUT"
  sleep 5
done
