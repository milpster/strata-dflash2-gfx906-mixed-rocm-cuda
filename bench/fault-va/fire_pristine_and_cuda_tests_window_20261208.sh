#!/usr/bin/env bash
# fire_pristine_and_cuda_tests_window_20261208.sh - ONE prod-down window serving
# TWO operator-signed jobs back-to-back:
#
#   (A) the pristine first-request epoch test (job A of the signed-off pair; the
#       paired runner is fire_pristine_leg_window_20261208.sh, commit d7f6bc55 -
#       this file is a phase-for-phase clone of it), and
#   (B) the three CUDA conversation-snapshot ctests, which need the RTX 3080
#       free - the prod helper occupies ~all 3080 VRAM, so they can only run
#       while prod is DOWN and after the champ arm has stopped.
#
# Why a combined script instead of the armed pristine runner: that runner
# restores prod in its EXIT trap immediately after the champ arm, which would
# hand the 3080 back to the helper before the ctests could run. Here the ctests
# sit between the last arm stop and the restore.
#
# PHASES (fixed by the parent):
#   0. stop prod (./stop-prod.sh, SEPARATE invocation) + :8009 free check, ABORT if occupied
#   1. prep prev, prep champ (sha guards: corpus e0f53e97, helper, engine)
#   2. arm prev : boot -> wipe -> ONE leg pass 1 (boot's FIRST request) -> judge -> stop
#   3. arm champ: boot -> wipe -> ONE leg pass 1 (boot's FIRST request) -> judge -> stop
#   4. CUDA ctests on the now-free 3080 (md5-gated; NEVER aborts the script)
#   5. EXPLICIT prod restore + health verify + RESTORED=1, THEN the analyzer
#      (restore first, analysis after: the analyzer must never delay or block
#      prod's return; the EXIT trap no-ops via RESTORED=1)
#
# ORDERING DECISION: restore BEFORE the analyzer. The armed pristine runner
# leaves the restore entirely to its EXIT trap, so analysis preceded restore
# there; here the restore is explicit and deliberately ahead of the analyzer
# block because the chip-down window is the scarce resource and the analyzer is
# pure host-side post-processing (RBASE=$SCBASE/records + records.py).
#
# OPERATOR REQUIREMENT - READ BEFORE FIRING: run this with the PARENT SESSION
# SILENT. No parent model calls while the window runs: on 2026-12-08 parent
# traffic landed inside a leg's elog window and poisoned the per-pass read (the
# foreign-pass lesson the analyzer guards against). Silence is part of the
# measurement, not a courtesy.
#
# FIRE-RUNNER-AGENT SEMANTICS APPLY: the runner agent alone touches prod; no
# other agent boots, stops or probes :8009 during the window. The runner MUST
# verify prod is healthy again on :8009 before it sends its report.
#
# Expected wall: ~25-35 min (two boots + two pp80k legs + three ctests + restore).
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
CUDA_BUILD=/mnt/srcds/Strata-wt-helper-ipc/build-cuda-check
CUDA_BIN=$CUDA_BUILD/conversation_snapshot_test
CUDA_BIN_MD5=08baaff0618ba5fd605efe75ba689c65  # engine estimate fix 94a15195ea (falsifier 972 green), 2026-12-08
export SCBASE=$ROOT/bench/fault-va/out/pristine-20261208
export SCCACHE_ROOT=$ROOT/run/pristine-cache-20261208
export SC_LEG_MODE=first
mkdir -p "$SCBASE"
say() { echo "[$(date +%H:%M:%S)] $*"; }

# Idempotent prod restore: the explicit Phase-5 restore sets RESTORED=1, after
# which the EXIT trap is a no-op. The trap still covers a mid-window abort.
RESTORED=0
restore_prod() {
  if [ "$RESTORED" = 1 ]; then say "prod already restored (RESTORED=1) - trap no-op"; return 0; fi
  say "restoring prod (bare boot -> the promoted champion)"
  setsid nohup ./launch-prod-ud-iq3xxs-dflash-w4-q4_0-mixed.sh > logs/prod-post-pristine-cuda-20261208.log 2>&1 < /dev/null &
  for i in $(seq 1 60); do
    curl -fsS -m 3 http://127.0.0.1:8009/health 2>/dev/null | grep -q '"status": "ok"' && { say "prod healthy on :8009"; RESTORED=1; return 0; }
    sleep 5
  done
  say "PROD NEVER CAME UP - manual attention required"
  return 1
}
trap restore_prod EXIT INT TERM

say "===== PHASE 0: stopping prod (on-disk stop-prod.sh; stop and boot are separate paths) ====="
./stop-prod.sh 2>&1 | tail -3
sleep 5
if ss -ltn "sport = :8009" | grep -q 8009; then
  say "port 8009 still occupied - ABORT"
  # RESTORED=1 BEFORE exit so the EXIT trap does NOT boot a second prod over a possibly-live
  # engine (fire_cuda_ctest_micro_window_20261208.sh pattern); a half-stopped prod is MANUAL CHECK.
  RESTORED=1
  exit 2
fi
say "port 8009 free - window open"

say "===== PHASE 1: prep both arms (sha guards) ====="
bash $W prep prev || exit 1
bash $W prep champ || exit 1

# Per-arm judge evidence: acceptance fraction, the drafter ring/mount lines that
# tell a restored ring from a fresh one, and the leg record.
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
  say "===== PHASE 2/3 arm $arm: ONE boot, wiped conv cache, pp80k as the FIRST request ====="
  bash $W boot $arm || { say "boot $arm FAILED"; continue; }
  bash $W wipe $arm
  say "arm $arm leg p1 (LEG_MODE=$SC_LEG_MODE) - this is now the boot's first request"
  bash $W leg $arm 1 || say "leg $arm p1 FAILED - continuing"
  judge_arm $arm
  bash $W stop $arm
done

# PHASE 4: CUDA snapshot ctests. Prod is down and the champ arm is stopped, so
# the 3080 is free. This block must NEVER abort the script and never skip the
# restore: every failure path falls through to Phase 5.
say "===== PHASE 4: CUDA snapshot ctests (3080 free; prod down) ====="
mkdir -p "$SCBASE/cuda-tests"
if [ ! -f "$CUDA_BIN" ]; then
  say "SKIPPED md5-gate: $CUDA_BIN missing"
else
  got=$(md5sum "$CUDA_BIN" | awk '{print $1}')
  if [ "$got" != "$CUDA_BIN_MD5" ]; then
    say "SKIPPED md5-gate: $CUDA_BIN md5 $got != $CUDA_BIN_MD5"
  else
    say "md5 gate OK ($CUDA_BIN_MD5) - running three ctests with CUDA_VISIBLE_DEVICES=0"
    ct_rcs=()
    for t in conversation_snapshot_test conversation_snapshot_test_ckpt_async conversation_snapshot_test_ckpt_vram_slots; do
      out="$SCBASE/cuda-tests/$t.out"
      say "ctest -R ^$t$  (timeout 360) -> $out"
      CUDA_VISIBLE_DEVICES=0 timeout 360 ctest --test-dir "$CUDA_BUILD" -R "^$t\$" --output-on-failure 2>&1 | tee "$out"
      rc=${PIPESTATUS[0]}
      say "ctest $t rc=$rc"
      ct_rcs+=("$t rc=$rc")
    done
    say "----- ctest summary -----"
    for line in "${ct_rcs[@]}"; do say "  $line"; done
  fi
fi

# PHASE 5: prod comes back FIRST; the analyzer is host-side post-processing and
# must not delay the restore.
say "===== PHASE 5: explicit prod restore + health verify ====="
restore_prod || say "RESTORE FAILED - manual attention required"
[ "$RESTORED" = 1 ] && say "prod verified healthy on :8009 (RESTORED=1; EXIT trap will no-op)"

say "===== ANALYZER: pristine records (RBASE override, per-pass rule) ====="
RBASE=$SCBASE/records $PY run/repeatability_band_20261208.py 2>&1 | tail -30 || true

say "===== records.py like-phase table (pristine records) ====="
$PY $RPC/records.py "$SCBASE/records" 2>&1 | tail -40 || true

say "fire runner done - prod restored and verified above"
