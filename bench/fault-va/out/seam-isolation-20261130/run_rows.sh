#!/usr/bin/env bash
# run_rows.sh rowN rowN ... - the isolation leg's cold-row loop.
#
# For each row: one `cold_row.sh stop KEY` invocation, then one `cold_row.sh run KEY` invocation
# (separate processes; the stop text never shares a command line with the launcher). A fault does not
# stop the loop: the rate is the measurement. Live output goes to the caller's log.
set -u
ROOT=/mnt/srcds/Strata
cd "$ROOT" || exit 1
W=/mnt/srcds/Strata/bench/fault-va/out/seam-isolation-20261130
mkdir -p "$W/logs"
for KEY in "$@"; do
  echo "=== $(date -Is) $KEY stop ==="
  bash "$W/cold_row.sh" stop "$KEY" || { echo "$KEY STOP FAILED"; continue; }
  echo "=== $(date -Is) $KEY run ==="
  bash "$W/cold_row.sh" run "$KEY" > "$W/logs/$KEY-run.log" 2>&1
  rc=$?
  tail -4 "$W/logs/$KEY-run.log"
  echo "=== $(date -Is) $KEY finished (exit $rc) ==="
done
echo "=== $(date -Is) summary ==="
for KEY in "$@"; do
  R="$W/records/$KEY/$KEY-dec144k.json"
  if [[ -f $R ]]; then
    python3 - "$KEY" "$R" <<'PY'
import json, sys
k, r = sys.argv[1], sys.argv[2]
c = json.load(open(r))
m = c.get('mem', {})
print(f"{k}: walls={c['walls']} sha={c['sha256'][:12]} rss={m.get('max_rss_mib')} avail={m.get('min_avail_mib')} swap={m.get('max_swap_used_mib')}")
PY
  else
    echo "$KEY: NO RECORD (503/fault or boot failure)"
  fi
  tr -d '\0' < "$W/../../../../logs/engine-seam-only-20261130.log" | grep -a "^strata serve: non-finite" | grep -c . | sed "s/^/  total #879 in elog so far: /"
done
