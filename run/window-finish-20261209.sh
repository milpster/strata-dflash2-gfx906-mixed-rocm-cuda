#!/usr/bin/env bash
# window-finish-20261209.sh - poll the fire script to exit, verify the
# restored prod, print the final compare evidence. Read-only except nothing.
cd /mnt/srcds/Strata
FIREPID="$1"
echo "state at start: $(date +%H:%M:%S) — fire script: $(ps -eo pid | grep -q "^ *$FIREPID$" && echo alive || echo done)"
for i in $(seq 1 30); do
  ps -eo pid | grep -q "^ *$FIREPID$" || break
  sleep 15
done
echo "poll ended at $(date +%H:%M:%S) — fire script: $(ps -eo pid | grep -q "^ *$FIREPID$" && echo STILL ALIVE || echo exited)"
echo
echo '===== prod restored? ====='
SPID=$(ss -ltnp 'sport = :8009' 2>/dev/null | grep -oE 'pid=[0-9]+' | head -1 | cut -d= -f2)
echo "server pid: $SPID"
if [ -n "$SPID" ]; then tr "\0" " " < "/proc/$SPID/cmdline" | cut -c1-200; echo; fi
curl -s -m 5 http://127.0.0.1:8009/health | head -c 90; echo
for d in /proc/[0-9]*; do
  [ -r "$d/exe" ] || continue
  exe=$(readlink -f "$d/exe" 2>/dev/null) || continue
  case "$exe" in *candidate-pin-20261209*|*candidate-pin-20261201*)
    echo "engine: $d $exe"
    sha256sum "$d/exe" 2>/dev/null | cut -c1-24
    tr "\0" " " < "$d/cmdline" | grep -o 'park-gain [0-9]*' || true
  ;; esac
done
echo
echo '===== champ p2 judge line (the last cycle) ====='
tr -d "\0" < bench/fault-va/out/speed-compare-20261209/logs/cmp-champ.engine.log | grep -a '80066 tokens = 0 reused' | tail -1 | cut -c1-135
echo
echo '===== final record set ====='
python3 run/window-records-20261209.py
echo
echo '===== final like-phase table ====='
python3 bench/ab-v0210/rpcprof/records.py bench/fault-va/out/speed-compare-20261209/records 2>&1 | tail -30
