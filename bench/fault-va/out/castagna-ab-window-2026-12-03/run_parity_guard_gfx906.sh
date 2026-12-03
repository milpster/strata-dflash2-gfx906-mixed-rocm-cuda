#!/bin/bash
# run_parity_guard_gfx906.sh - run the (fixed) native_moe_decode_parity guard on gfx906, teed.
# usage: bash run_parity_guard_gfx906.sh <build-dir-with-the-binary> [log-name]
# the standing env (machine facts): xnack rocblas + rocm-6.1.0 hip stack; HSA override 9.0.6.
# NOTE: the guard wants the GPU - prod must be DOWN first (the parent stops/restores it as
# separate invocations; this script starts and stops nothing).
# VISIBILITY RULE (measured 2026-12-03, oracle-reviewed): CUDA_VISIBLE_DEVICES=0,1 - the
# engine's EXACT serving visibility. NEVER unset it: unset visibility enumerates the iGPU as
# a third GPU agent and poisons fatbin registration ('Cannot find CO'/'hipErrorNoBinaryForGpu'
# -> every launch 'invalid device function'). HIP_VISIBLE_DEVICES/ROCR_VISIBLE_DEVICES stay
# UNSET (mirror the engine; one source of truth).
# MEASURED (2026-12-03 evening, parity-guard-agents2-proof.log): 'Enumerated GPU agents = 2'
# under visibility 0,1. The repeat window (run_parity_guard_repeat_gfx906.sh) ran 5 more
# canonical runs, all PASS 70/70.
set -u
cd /mnt/srcds/Strata
BUILD=${1:?usage: run_parity_guard_gfx906.sh <build-dir> [log-name]}
NAME=${2:-parity-guard-gfx906-fixed}
W=bench/fault-va/out/castagna-ab-window-2026-12-03
BIN="$BUILD/native_moe_decode_parity"
[ -x "$BIN" ] || { echo "REFUSING: no executable $BIN"; exit 2; }
echo '=== the quiet check (prod must be down before this runs) ==='
curl -s -m 3 -o /dev/null -w 'health: %{http_code}\n' http://127.0.0.1:8009/health || echo 'health: refused (quiet, good)'
echo '=== THE GUARD RUN (sha + output teed) ==='
{ echo "guard binary: $BIN"; sha256sum "$BIN" | cut -c1-72; \
  env -u HIP_VISIBLE_DEVICES -u ROCR_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES=0,1 \
    LD_LIBRARY_PATH=/home/srcds/rocm-gfx906-xnack/lib:/opt/rocm-6.1.0/lib HSA_OVERRIDE_GFX_VERSION=9.0.6 \
    "$BIN"; } 2>&1 | tee "$W/$NAME.log"
RC=${PIPESTATUS[0]}
echo "exit=$RC (77 = SKIP, never pass; the PASS gate per the oracle reviews: exit 0 + the binary's own PASS line - NOT a bitwise-line count)"
echo '=== the verdict read (arm-geometry bitwise lines: expect 70) ==='
tr -d '\0' < "$W/$NAME.log" | grep -ac '^  .*bitwise$' || true
tr -d '\0' < "$W/$NAME.log" | grep -a 'PASS\|FAIL\|defect\|invalid device' | head -3
exit "$RC"
