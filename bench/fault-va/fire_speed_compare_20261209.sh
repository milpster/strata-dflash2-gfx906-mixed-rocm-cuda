#!/usr/bin/env bash
# fire_speed_compare_20261209.sh - fires the armed champ-vs-prev speed
# compare: four interleaved COLD cycles (prev, champ, prev, champ), the
# verdict extraction, the records.py like-phase table, and a prod restore
# on ANY exit (trap; bare boot lands on the promoted champion). Requires
# :8009 FREE - the parent stops prod in a separate invocation BEFORE this.
set -uo pipefail
cd /mnt/srcds/Strata
W=./bench/fault-va/speed_compare_20261209.sh
RPC=./bench/ab-v0210/rpcprof
PY=.venv/bin/python
BASE=bench/fault-va/out/speed-compare-20261209

prod_up() {
  for i in $(seq 1 60); do
    curl -fsS -m 3 http://127.0.0.1:8009/health 2>/dev/null | grep -q '"status": *"ok"' && return 0
    sleep 5
  done
  return 1
}

restore_prod() {
  echo "[$(date +%H:%M:%S)] restoring prod (bare boot -> the promoted champion)"
  setsid nohup ./launch-prod-ud-iq3xxs-dflash-w4-q4_0-mixed.sh > logs/prod-post-speedcompare-20261209.log 2>&1 < /dev/null &
  if prod_up; then
    echo "[$(date +%H:%M:%S)] prod healthy on :8009"
  else
    echo "[$(date +%H:%M:%S)] PROD NEVER CAME UP - manual attention required"
  fi
}
trap restore_prod EXIT INT TERM

ss -ltn "sport = :8009" | grep -q 8009 && { echo "[$(date +%H:%M:%S)] port 8009 still occupied - stop prod FIRST (separate invocation)"; exit 2; }

for spec in "prev 1" "champ 1" "prev 2" "champ 2"; do
  set -- $spec
  ARM=$1; PASS=$2
  echo "[$(date +%H:%M:%S)] ===== CYCLE arm $ARM pass $PASS ====="
  if ! bash $W cycle $ARM $PASS; then
    echo "[$(date +%H:%M:%S)] CYCLE $ARM pass $PASS FAILED - stopping the interleave (verdict will note the gap)"
    break
  fi
done

echo "[$(date +%H:%M:%S)] ===== VERDICT EXTRACTION (elog judge lines per arm) ====="
for ARM in prev champ; do
  echo "--- arm $ARM:"
  bash $W verdict $ARM || true
done

echo "[$(date +%H:%M:%S)] ===== LEG RECORD SUMMARY ====="
for f in $BASE/records/*/cmp-*.json $BASE/records/cmp-*.json; do
  [ -f "$f" ] || continue
  [ -e "$f.INVALID" ] && { echo "SKIP INVALID $f"; continue; }
  $PY - "$f" <<'PYEOF'
import json, sys
d = json.load(open(sys.argv[1]))
name = sys.argv[1].split("/")[-1]
print("%-36s wall %8.1f s | sha %s | ctx %s | max_rss %s MiB | max_swap %s MiB" % (
    name, d.get("wall_s", 0), str(d.get("sha256"))[:12], d.get("ctx"),
    d.get("mem", {}).get("max_rss_mib"), d.get("mem", {}).get("max_swap_used_mib")))
PYEOF
done

echo "[$(date +%H:%M:%S)] ===== RECORDS.PY LIKE-PHASE TABLE ====="
$PY $RPC/records.py $BASE/records 2>&1 | tail -50 || true

echo "[$(date +%H:%M:%S)] fire script done - trap restores prod"