#!/bin/bash
# run_parity_guard_repeat_gfx906.sh - the nondeterminism window: N repeated canonical guard
# runs + the one AMD_LOG_LEVEL=3 proof run (the measured 'Enumerated GPU agents = 2' line
# the oracle review asked for; currently inferred, not measured).
# usage: bash run_parity_guard_repeat_gfx906.sh <build-dir> [N]
# RULES: prod must be DOWN first (the parent stops/restores it as separate invocations;
# this script starts and stops nothing). Visibility per the corrected runner: the engine's
# exact CUDA_VISIBLE_DEVICES=0,1, never unset (the third-agent registration poison).
# VERDICT RULE (oracle): any single FAIL across the N runs = the nondeterminism caught;
# all-N PASS = the synthetic-geometry contract holds in N runs (the arms' token-count
# divergence is still separately open - the evidence-map lane owns that).
set -u
cd /mnt/srcds/Strata
BUILD=${1:?usage: run_parity_guard_repeat_gfx906.sh <build-dir> [N]}
N=${2:-5}
W=bench/fault-va/out/castagna-ab-window-2026-12-03
BIN="$BUILD/native_moe_decode_parity"
[ -x "$BIN" ] || { echo "REFUSING: no executable $BIN"; exit 2; }
echo '=== the quiet check (prod must be down before this runs) ==='
curl -s -m 3 -o /dev/null -w 'health: %{http_code}\n' http://127.0.0.1:8009/health || echo 'health: refused (quiet, good)'
ENVLINE="env -u HIP_VISIBLE_DEVICES -u ROCR_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES=0,1 LD_LIBRARY_PATH=/home/srcds/rocm-gfx906-xnack/lib:/opt/rocm-6.1.0/lib HSA_OVERRIDE_GFX_VERSION=9.0.6"
echo '=== THE AGENTS=2 PROOF (AMD_LOG_LEVEL=3, visibility 0,1, teed) ==='
$ENVLINE AMD_LOG_LEVEL=3 "$BIN" > "$W/parity-guard-agents2-proof.log" 2>&1
echo "proof-run exit: $? (the guard verdict of this run counts as run 0)"
tr -d '\0' < "$W/parity-guard-agents2-proof.log" | grep -a 'Enumerated GPU agents' | head -2
echo '=== THE N REPEATED RUNS ==='
FAILS=0
for i in $(seq 1 "$N"); do
  NAME="parity-guard-repeat-$i"
  $ENVLINE "$BIN" > "$W/$NAME.log" 2>&1
  RC=$?
  PASSLINE=$(tr -d '\0' < "$W/$NAME.log" | grep -ac 'native_moe_decode_parity: PASS' || true)
  ARMLINES=$(tr -d '\0' < "$W/$NAME.log" | grep -ac '^  .*bitwise$' || true)
  echo "run $i: exit=$RC pass_line=$PASSLINE arm_bitwise_lines=$ARMLINES"
  if [ "$RC" -ne 0 ] || [ "$PASSLINE" -lt 1 ] || [ "$ARMLINES" -ne 70 ]; then
    FAILS=$((FAILS+1))
    echo "run $i: *** FAIL (see $W/$NAME.log) ***"
  fi
done
echo "=== THE VERDICT: $FAILS of $N runs failed (plus the proof run above) ==="
[ "$FAILS" -eq 0 ] || exit 1
exit 0
