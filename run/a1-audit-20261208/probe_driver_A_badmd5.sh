#!/usr/bin/env bash
# run_lent_ab_driver_20261208.sh
# The single authorized re-fire window of the k1-vs-k2 (2*lent) speed A/B.
# Order: lent2 (k=2 CONTROL) THEN lent1 (k=1 TREATMENT), each TWICE - k2,k1,k2,k1.
# Two measured legs per arm across restarts. Do not reorder, rename or add arms.
# Runner is reused UNEDITED. fill 7000 is this runner's own regime.
set -uo pipefail
cd /mnt/srcds/Strata || exit 1

RUNNER=/mnt/srcds/Strata/run/a1-audit-20261208/probe_runner_stub.sh
# Pins the round's vehicle: the fail-closed gate + warm-leg fail-hard + RUN_ID guard
# build of speed_window_20261208.sh. Verified below before anything touches prod.
RUNNER_MD5=deadbeefdeadbeefdeadbeefdeadbeef
LOG=/mnt/srcds/Strata/run/a1-audit-20261208/probeA.log
LAUNCHER=./launch-prod-ud-iq3xxs-dflash-w4-q4_0-mixed.sh
LAUNCHER_MD5=2671f06abe4f7d7dbf997f50055838d9
export STRATA_PROD_HELPER_FILL_MIB=7000

# box-state gate thresholds: MemAvailable below 13 GiB, or swap in use > 0, stops the round.
MEMAVAIL_MIN_MIB=13312   # 13 GiB = 13312 MiB (13312 * 1024 KiB)
# The four-leg sequence: k2,k1,k2,k1 - same arms, same order, repeated TWICE.
LEG_LIST="lent2 lent1 lent2 lent1"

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
  setsid nohup "$LAUNCHER" > logs/fire-speed-lent-ab-restore.log 2>&1 < /dev/null &
  return 0
}

# --- B. runner fingerprint (fail closed, BEFORE anything touches prod) ---
runner_md5_check() {
  local got
  got=$(md5sum "$RUNNER" | awk '{print $1}')
  echo "runner md5: $got (want $RUNNER_MD5)"
  if [ "$got" != "$RUNNER_MD5" ]; then
    echo "ABORT: runner md5 mismatch: expected $RUNNER_MD5, actual $got - no prep/boot/leg/stop was run"
    return 2
  fi
  echo "runner md5 OK"
  return 0
}

# --- C. box-state gate (MemAvailable + swap in use), fail closed ---
box_state_gate() {
  local ma_kb sw_total sw_free ma_mib sw_mib short_mib
  read -r ma_kb sw_total sw_free < <(
    awk '/^MemAvailable:/ {ma=$2} /^SwapTotal:/ {st=$2} /^SwapFree:/ {sf=$2} END {print ma, st, sf}' /proc/meminfo
  )
  if [ -z "${ma_kb:-}" ] || [ -z "${sw_total:-}" ] || [ -z "${sw_free:-}" ]; then
    echo "ABORT: cannot read MemAvailable/SwapTotal/SwapFree from /proc/meminfo"
    return 3
  fi
  ma_mib=$(( ma_kb / 1024 ))
  sw_mib=$(( (sw_total - sw_free) / 1024 ))
  echo "box state: MemAvailable ${ma_mib} MiB ($(( ma_mib / 1024 )) GiB) | swap in use ${sw_mib} MiB of $(( sw_total / 1024 )) MiB"
  if [ "$ma_mib" -lt "$MEMAVAIL_MIN_MIB" ]; then
    short_mib=$(( MEMAVAIL_MIN_MIB - ma_mib ))
    echo "ABORT: box-state gate failed: MemAvailable ${ma_mib} MiB < ${MEMAVAIL_MIN_MIB} MiB required (${short_mib} MiB short) - round must not start"
    return 1
  fi
  if [ "$sw_mib" -gt 0 ]; then
    echo "ABORT: box-state gate failed: swap in use ${sw_mib} MiB > 0 MiB allowed - box is loaded, round must not start"
    return 1
  fi
  echo "box-state gate: PASS"
  return 0
}

# --- D. dry run: print checks + sequence, never run prep/boot/leg/stop (needs DRY_RUN=1) ---
if [ "${DRY_RUN:-0}" = "1" ]; then
  say "===== DRY RUN (no prep/boot/leg/stop, no prod command) ====="
  runner_md5_check || exit $?
  local_rc=0
  box_state_gate || local_rc=$?
  echo "--- resolved arm/leg sequence (would-be RUN_ID per leg) ---"
  i=0
  for arm in $LEG_LIST; do
    i=$(( i + 1 ))
    # would-be only: the runner mints its own RUN_ID=$(date +%Y%m%dT%H%M%S)-$$ fresh per leg
    # invocation; the driver never sets RUN_ID, so these four are preview-distinct by design.
    echo "  leg $i: arm $arm -> would-be RUN_ID $(date +%Y%m%dT%H%M%S)-${i} (runner mints date+PID per invocation)"
  done
  echo "--- end of dry run ---"
  exit 0
fi

runner_md5_check || exit $?
box_state_gate || exit $?

LEG=0
for arm in $LEG_LIST; do
  LEG=$(( LEG + 1 ))
  say "===== ARM $arm (leg $LEG) ====="
  if step "$arm" prep && step "$arm" boot && step "$arm" leg && step "$arm" stop && step "$arm" verdict; then
    say "===== ARM $arm OK (leg $LEG) ====="
    continue
  fi
  say "===== ARM $arm FAILED - retry once from prep (cold re-fire, leg $LEG) ====="
  step "$arm" stop || true
  if step "$arm" prep && step "$arm" boot && step "$arm" leg && step "$arm" stop && step "$arm" verdict; then
    say "===== ARM $arm OK on retry (leg $LEG) ====="
    continue
  fi
  say "===== ARM $arm FAILED TWICE - aborting window (leg $LEG) ====="
  step "$arm" stop || true
  restore_prod
  exit 1
done

say "===== WINDOW DONE: all legs completed (k2,k1,k2,k1) ====="
exit 0
