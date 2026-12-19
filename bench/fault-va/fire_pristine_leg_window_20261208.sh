#!/usr/bin/env bash
# fire_pristine_leg_window_20261208.sh - the "pristine first-request" window:
# the next decisive epoch test after the fill-7500 result (sha 476ff46d, 155/237)
# failed to reproduce the Dec-5 41-class record (sha ad834eb0, 174/212).
#
# LEADING CAUSE UNDER TEST: the Dec-5 80066-token pp80k leg was the FIRST
# request of a fresh boot - wiped conversation cache, freshly mounted drafter.
# Every harness leg since fires a warm gate-2 request first (drafter ring
# restored from the conv cache, lower acceptance, a different decode class).
# So: ONE boot per arm, conv cache wiped, and the pp80k leg is the ONLY request
# of that boot (SC_LEG_MODE=first; fill is prod parity 7500, the default since
# ff2fff1100/d3aa138a).
#
# ORDER OF OPERATIONS (fixed by the parent):
#   0. stop prod (./stop-prod.sh, separate invocation) + port-8009 check
#   1. prep prev, prep champ (sha guards: corpus e0f53e97, helper, engine)
#   2. arm prev : boot -> wipe -> ONE leg pass 1 (boot's FIRST request) -> verdict -> stop
#   3. arm champ: boot -> wipe -> ONE leg pass 1 (boot's FIRST request) -> verdict -> stop
#   4. analyzer over the pristine records (RBASE override) + per-arm judge grep
#   5. EXIT trap restores prod on the bare launcher tuple.
#
# OPERATOR REQUIREMENT - READ BEFORE FIRING: run this with the PARENT SESSION
# SILENT. No parent model calls while the window runs: on 2026-12-08 parent
# traffic landed inside a leg's elog window and poisoned the per-pass read (the
# foreign-pass lesson the analyzer now guards against). Silence is part of the
# measurement, not a courtesy.
#
# FIRE-RUNNER-AGENT SEMANTICS APPLY: the runner agent alone touches prod; no
# other agent boots, stops or probes :8009 during the window. The runner MUST
# verify prod is healthy again before it sends its report (prod comes back
# before the agent returns) - the trap below does the restore, the runner
# confirms it.
#
# NOT RUN BY THE ARMING STEP. This file is committed armed and unfired.
set -uo pipefail
cd /mnt/srcds/Strata
ROOT=/mnt/srcds/Strata
W=$ROOT/bench/fault-va/speed_compare_20261209.sh
RPC=$ROOT/bench/ab-v0210/rpcprof
PY=$ROOT/.venv/bin/python
# resolve leg records across per-run + flat layouts, refusing .INVALID records
. "$ROOT/bench/fault-va/leg_record_resolve.sh"
export SCBASE=$ROOT/bench/fault-va/out/pristine-20261208
export SCCACHE_ROOT=$ROOT/run/pristine-cache-20261208
export SC_LEG_MODE=first
mkdir -p "$SCBASE"
say() { echo "[$(date +%H:%M:%S)] $*"; }

restore_prod() {
  say "restoring prod (bare boot -> the promoted champion)"
  setsid nohup ./launch-prod-ud-iq3xxs-dflash-w4-q4_0-mixed.sh > logs/prod-post-pristine-20261208.log 2>&1 < /dev/null &
  for i in $(seq 1 60); do
    curl -fsS -m 3 http://127.0.0.1:8009/health 2>/dev/null | grep -q '"status": "ok"' && { say "prod healthy on :8009"; return 0; }
    sleep 5
  done
  say "PROD NEVER CAME UP - manual attention required"
}
trap restore_prod EXIT INT TERM

say "stopping prod (on-disk stop-prod.sh; stop and boot are separate paths)"
./stop-prod.sh 2>&1 | tail -3
sleep 5
ss -ltn "sport = :8009" | grep -q 8009 && { say "port 8009 still occupied - ABORT"; exit 2; }

bash $W prep prev || exit 1
bash $W prep champ || exit 1

# Per-arm judge evidence: acceptance fraction, the drafter ring/mount lines that
# tell a restored ring from a fresh one, and the leg sha.
judge_arm() {
  local arm=$1 elog=$SCBASE/logs/cmp-$1.engine.log
  # R2: never fall back to a flat path - the selector already refuses an invalidated
  # record, and a flat fallback would resurrect the very record it refused.
  local want="$SCBASE/records/cmp-$1-p1-pp80k.json" rec
  rec=$(leg_record_resolve "$SCBASE/records" "cmp-$1-p1-pp80k.json") || rec=""
  say "----- arm $arm judge evidence (elog NUL-stripped) -----"
  tr -d '\0' < "$elog" | grep -a 'drafts accepted' | tail -5 | cut -c1-200
  say "----- arm $arm drafter ring / mount lines -----"
  tr -d '\0' < "$elog" | grep -a -E 'draft ring|restored|cold drafter|mounting' | tail -20 | cut -c1-200
  say "----- arm $arm leg record -----"
  if [ -f "$rec" ]; then
    "$PY" -c "
import json
d = json.load(open('$rec'))
print('  wall_s:', d.get('wall_s'), '| sha256:', str(d.get('sha256'))[:16], '| max_swap:', d.get('mem', {}).get('max_swap_used_mib'))
"
  else
    say "  MISSING or INVALID leg record $want"
  fi
}

for arm in prev champ; do
  say "===== arm $arm: ONE boot, wiped conv cache, pp80k as the FIRST request ====="
  bash $W boot $arm || { say "boot $arm FAILED"; continue; }
  bash $W wipe $arm
  say "arm $arm leg p1 (LEG_MODE=$SC_LEG_MODE) - this is now the boot's first request"
  bash $W leg $arm 1 || say "leg $arm p1 FAILED - continuing"
  judge_arm $arm
  bash $W stop $arm
done

say "===== ANALYZER: pristine records (RBASE override, per-pass rule) ====="
RBASE=$SCBASE/records $PY run/repeatability_band_20261208.py 2>&1 | tail -30 || true

say "===== records.py like-phase table (pristine records) ====="
$PY $RPC/records.py "$SCBASE/records" 2>&1 | tail -40 || true

say "fire runner done - trap restores prod NOW"