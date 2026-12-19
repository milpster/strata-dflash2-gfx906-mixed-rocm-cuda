#!/usr/bin/env bash
# window-state-20261209.sh - read-only progress check of the firing
# speed-compare window: records, :8009 health, per-arm elog judge lines.
cd /mnt/srcds/Strata
BASE=bench/fault-va/out/speed-compare-20261209
echo "===== records ====="
ls -la $BASE/records/ 2>/dev/null
echo "===== :8009 ====="
if ss -ltn 'sport = :8009' | grep -q 8009; then
  curl -s -m 3 http://127.0.0.1:8009/health | head -c 80; echo
else
  echo ":8009 free (between cycles or done)"
fi
for ARM in prev champ; do
  f=$BASE/logs/cmp-$ARM.engine.log
  if [ -f "$f" ]; then
    echo "--- arm $ARM elog judge lines (NUL-stripped):"
    tr -d '\0' < "$f" | grep -a 'prompt .* tokens = ' | tail -4 | cut -c1-150
  fi
  c=$BASE/logs/cmp-$ARM-child.log
  if [ -f "$c" ]; then
    echo "--- arm $ARM child log tail:"
    tail -3 "$c" | cut -c1-150
  fi
done
echo "===== engine processes (by /proc, read-only) ====="
for d in /proc/[0-9]*; do
  [ -r "$d/exe" ] || continue
  exe=$(readlink -f "$d/exe" 2>/dev/null) || continue
  case "$exe" in *candidate-pin-*) echo "engine: $d $exe";; esac
done
echo "state check done at $(date +%H:%M:%S)"
