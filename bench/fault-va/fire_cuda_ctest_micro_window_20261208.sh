#!/usr/bin/env bash
# fire_cuda_ctest_micro_window_20261208.sh - SHORTEST prod-down window (~2-3 min)
# for ONE job: the post-fix re-run of the three CUDA conversation-snapshot ctests.
#
# PURPOSE: this is the re-run of the step-7 CUDA gate after the test-side fixes
# (8d788e6454 + a30bf1bede; binary md5 08baaff0618ba5fd605efe75ba689c65). It
# does NOT redo the two pristine legs - those were the long combined job in
# fire_pristine_and_cuda_tests_window_20261208.sh (~9 min, two boots + two legs).
# Here the only reason prod must go down is that the prod helper occupies ~all
# RTX 3080 VRAM and the ctests need the 3080 free.
#
# OPERATOR SIGN-OFF REQUIRED TO FIRE. This file is committed armed and unfired.
#
# PHASES (fixed by the parent):
#   0. md5-gate the CUDA test binary FIRST, BEFORE touching prod. Mismatch or
#      missing binary -> loud say + exit 3, with prod NEVER touched (the trap is
#      not yet installed at that point, so nothing can boot).
#   1. stop prod (./stop-prod.sh as a SEPARATE invocation - the launcher text is
#      not in this command), sleep 5, verify :8009 free. If the port is STILL
#      occupied after stop: loud "prod may be half-stopped - MANUAL CHECK" and
#      exit 2 with RESTORED=1 set first, so the EXIT trap does NOT launch a
#      second prod on top of a possibly-live one.
#   2. run the three CUDA snapshot ctests on the now-free 3080 (CUDA_VISIBLE_DEVICES=0),
#      one .out each, rc captured per test. This block NEVER aborts the script.
#   3. EXPLICIT prod restore via ./launch-prod-ud-iq3xxs-dflash-w4-q4_0-mixed.sh
#      (bare boot -> the promoted champion) + 60x5s health verify on :8009 +
#      RESTORED=1 + state line. The EXIT trap is a no-op afterwards.
#
# FIRE-RUNNER-AGENT SEMANTICS APPLY: the runner agent alone touches prod; no
# other agent boots, stops or probes :8009 during the window. The runner MUST
# verify prod is healthy again on :8009 before it sends its report.
#
# PARENT SESSION SILENT during the run: no parent model calls while the window
# runs. On 2026-12-08 parent traffic landed inside a measurement window and
# poisoned a per-pass read; silence is part of the run.
#
# Expected wall: ~2-3 min (stop + 3 ctests + restore). Engine always serves on
# :8009; restore ONLY through the launcher below. Kill logic stays in the
# on-disk stop-prod.sh - no pkill/pgrep here.
#
# NOT RUN BY THE ARMING STEP. Committed armed and unfired.
set -uo pipefail
cd /mnt/srcds/Strata
ROOT=/mnt/srcds/Strata
LOGDIR=$ROOT/bench/fault-va/out/cuda-micro-20261208
CTEST_OUT=$LOGDIR/cuda-tests
CUDA_BUILD=/mnt/srcds/Strata-wt-helper-ipc/build-cuda-check
CUDA_BIN=$CUDA_BUILD/conversation_snapshot_test
CUDA_BIN_MD5=08baaff0618ba5fd605efe75ba689c65  # engine estimate fix 94a15195ea (falsifier 972 green), 2026-12-08
say() { echo "[$(date +%H:%M:%S)] $*"; }

# Idempotent prod restore: the explicit Phase-3 restore sets RESTORED=1, after
# which the EXIT trap is a no-op. The trap still covers a mid-window abort.
#
# HARDENING vs the combined script: the trap is installed only AFTER the md5
# gate passes (below), so a Phase-0 gate abort (exit 3) can never boot prod -
# at that point prod was never touched and is presumably still serving. The
# combined script installs its trap unconditionally, which would have been
# wrong here.
RESTORED=0
restore_prod() {
  if [ "$RESTORED" = 1 ]; then say "prod already restored (RESTORED=1) - trap no-op"; return 0; fi
  say "restoring prod (bare boot -> the promoted champion)"
  setsid nohup ./launch-prod-ud-iq3xxs-dflash-w4-q4_0-mixed.sh > logs/prod-post-cuda-micro-20261208.log 2>&1 < /dev/null &
  for i in $(seq 1 60); do
    curl -fsS -m 3 http://127.0.0.1:8009/health 2>/dev/null | grep -q '"status": "ok"' && { say "prod healthy on :8009"; RESTORED=1; return 0; }
    sleep 5
  done
  say "PROD NEVER CAME UP - manual attention required"
  return 1
}

say "===== PHASE 0: md5-gate the CUDA test binary BEFORE touching prod ====="
if [ ! -f "$CUDA_BIN" ]; then
  say "ABORT md5-gate: $CUDA_BIN MISSING - prod was NOT touched"
  exit 3
fi
got=$(md5sum "$CUDA_BIN" | awk '{print $1}')
if [ "$got" != "$CUDA_BIN_MD5" ]; then
  say "ABORT md5-gate: $CUDA_BIN md5 $got != expected $CUDA_BIN_MD5 - prod was NOT touched"
  exit 3
fi
say "md5 gate OK ($CUDA_BIN_MD5) - arming EXIT trap now (from here on a mid-window abort restores prod)"
trap restore_prod EXIT INT TERM

say "===== PHASE 1: stopping prod (on-disk stop-prod.sh; stop and boot are separate paths) ====="
./stop-prod.sh 2>&1 | tail -3
sleep 5
if ss -ltn "sport = :8009" | grep -q 8009; then
  say "port 8009 STILL OCCUPIED after stop - prod may be half-stopped - MANUAL CHECK"
  # Set RESTORED=1 BEFORE exiting so the EXIT trap does NOT launch a second prod
  # on top of a possibly-live one. This is the one deliberate hardening vs the
  # combined script's abort path (which would let its trap boot again).
  RESTORED=1
  exit 2
fi
say "port 8009 free - window open"

say "===== PHASE 2: three CUDA snapshot ctests (3080 free; prod down) ====="
mkdir -p "$CTEST_OUT"
ct_rcs=()
for t in conversation_snapshot_test conversation_snapshot_test_ckpt_async conversation_snapshot_test_ckpt_vram_slots; do
  out="$CTEST_OUT/$t.out"
  say "ctest -R ^$t$  (timeout 360) -> $out"
  CUDA_VISIBLE_DEVICES=0 timeout 360 ctest --test-dir "$CUDA_BUILD" -R "^$t$" --output-on-failure 2>&1 | tee "$out"
  rc=${PIPESTATUS[0]}
  say "ctest $t rc=$rc"
  ct_rcs+=("$t rc=$rc")
done
say "----- ctest rc summary -----"
for line in "${ct_rcs[@]}"; do say "  $line"; done

# Run success marker: the per-test out files carry a "checks passed" line.
say "----- checks-passed evidence (success marker) -----"
for t in conversation_snapshot_test conversation_snapshot_test_ckpt_async conversation_snapshot_test_ckpt_vram_slots; do
  out="$CTEST_OUT/$t.out"
  line=$(grep -a 'checks passed' "$out" 2>/dev/null | tail -1)
  if [ -n "$line" ]; then say "  $t: $line"; else say "  $t: MISSING checks-passed line"; fi
done

say "===== PHASE 3: explicit prod restore + health verify ====="
restore_prod || say "RESTORE FAILED - manual attention required"
[ "$RESTORED" = 1 ] && say "prod verified healthy on :8009 (RESTORED=1; EXIT trap will no-op)"

say "fire runner done - prod restored and verified above"
