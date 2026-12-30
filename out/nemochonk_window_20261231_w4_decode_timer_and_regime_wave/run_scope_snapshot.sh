#!/usr/bin/env bash
set -uo pipefail
cd /mnt/srcds/land-nemochonk/merge
EV=${NC_EV:-/mnt/srcds/land-nemochonk/merge/out/nemochonk_window_20261231_w4_decode_timer_and_regime_wave}
TAG=${1:?tag}
PIDF=run/nemochonk-probe-8010.pid
OUT="$EV/${TAG}_scope.txt"
PID=""
[ -r "$PIDF" ] && PID=$(tr -dc '0-9' < "$PIDF" 2>/dev/null | head -c 12)
[ -n "$PID" ] || { echo "no engine pid, no scope snapshot" > "$OUT"; exit 1; }
CG=$(awk -F: '$1==0 {print $3}' "/proc/$PID/cgroup" 2>/dev/null | head -1)
[ -n "$CG" ] || { echo "no unified cgroup line for pid $PID" > "$OUT"; exit 1; }
D="/sys/fs/cgroup$CG"
{
  echo "boot=$TAG at=$(date -Iseconds)"
  echo "engine_pid=$PID"
  echo "cgroup=$CG"
  for f in memory.max memory.min memory.swap.max memory.peak memory.swap.current memory.swap.peak; do
    printf '%s=%s\n' "$f" "$(head -1 "$D/$f" 2>/dev/null || echo unreadable)"
  done
  echo "memory.events:"
  cat "$D/memory.events" 2>/dev/null || echo unreadable
  echo "memory.swap.events:"
  cat "$D/memory.swap.events" 2>/dev/null || echo unreadable
  awk '/^(VmHWM|VmRSS|VmSwap):/ {print}' "/proc/$PID/status" 2>/dev/null
} > "$OUT" 2>&1
cat "$OUT"
