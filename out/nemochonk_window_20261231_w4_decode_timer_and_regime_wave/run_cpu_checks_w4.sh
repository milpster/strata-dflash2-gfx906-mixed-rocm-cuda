#!/usr/bin/env bash
set -uo pipefail
cd /mnt/srcds/land-nemochonk/merge
EV=out/nemochonk_window_20261231_w4_decode_timer_and_regime_wave
RC=0
run() { local name="$1"; shift; local out; out=$("$@" 2>&1); local rc=$?; echo "$name rc=$rc"; if [ $rc -ne 0 ]; then echo "$out" | tail -20; RC=1; fi; }
run copy_fidelity bash "$EV/check_copy_fidelity_w4.sh"
run pregate_selfcheck bash "$EV/selfcheck_w4_gates.sh"
run decode_and_arithmetic_fixtures bash "$EV/dryrun_gates.sh"
run slice_on_w3_logs bash "$EV/dryrun_slice.sh"
run build_legs_table python3 "$EV/build_legs_table_w4.py"
echo "cpu_check_suite_rc=$RC"
exit $RC
