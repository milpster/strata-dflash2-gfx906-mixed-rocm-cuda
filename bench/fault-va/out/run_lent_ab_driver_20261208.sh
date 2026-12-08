#!/usr/bin/env bash
# run_lent_ab_driver_20261208.sh
# The single authorized re-fire window of the k1-vs-k2 (2*lent) speed A/B.
# Order: lent2 (k=2 CONTROL) THEN lent1 (k=1 TREATMENT). Runner is reused UNEDITED.
# No extra legs, no extra measurements, no knob changes: fill regime 7000 is this
# runner's own regime (prior plan file: --fill-mib 7000).
set -uo pipefail
cd /mnt/srcds/Strata || exit 1

RUNNER=bench/fault-va/speed_window_20261208.sh
LOG=logs/fire-speed-lent-ab-20261208.out
LAUNCHER=./launch-prod-ud-iq3xxs-dflash-w4-q4_0-mixed.sh
LAUNCHER_MD5=2671f06abe4f7d7dbf997f50055838d9
export STRATA_PROD_HELPER_FILL_MIB=7000

say() { echo "[$(date +%H:%M:%S)] $*"; }

step() {  # step <arm> <prep|boot|leg|stop|verdict> - runner output appended to the window log
  local arm=$1 cmd=$2 rc
  say "--- runner $cmd $arm ---"
  bash "$RUNNER" "$cmd" "$arm" 2>&1 | tee -a "$LOG"
  rc=${PIPESTATUS[0]}
  say "--- runner $cmd $arm rc=$rc ---"
  return $rc
}

restore_prod() {  # step 4 restore path, used only on a double failure
  say "PROD RESTORE PATH (window abort)"
  bash stop-prod.sh
  local m
  m=$(md5sum "$LAUNCHER" | awk '{print $1}')
  if [ "$m" != "$LAUNCHER_MD5" ]; then
    say "ABORT RESTORE: launcher md5 $m != $LAUNCHER_MD5 - PROD LEFT DOWN, manual attention required"
    return 1
  fi
  say "launcher md5 OK - launching prod (separate invocation)"
  setsid nohup $LAUNCHER > logs/fire-speed-lent-ab-restore.log 2>&1 < /dev/null &
  return 0
}

for arm in lent2 lent1; do
  say "===== ARM $arm ====="
  if step "$arm" prep && step "$arm" boot && step "$arm" leg && step "$arm" stop && step "$arm" verdict; then
    say "===== ARM $arm OK ====="
    continue
  fi
  say "===== ARM $arm FAILED - retry once from prep (cold re-fire) ====="
  step "$arm" stop || true
  if step "$arm" prep && step "$arm" boot && step "$arm" leg && step "$arm" stop && step "$arm" verdict; then
    say "===== ARM $arm OK on retry ====="
    continue
  fi
  say "===== ARM $arm FAILED TWICE - aborting window ====="
  step "$arm" stop || true
  restore_prod
  exit 1
done

say "===== WINDOW DONE: both arms completed (prod restore is the fire-runner's step 4) ====="
exit 0
