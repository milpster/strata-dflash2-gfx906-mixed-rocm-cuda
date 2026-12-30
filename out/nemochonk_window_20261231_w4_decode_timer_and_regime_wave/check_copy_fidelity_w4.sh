#!/usr/bin/env bash
set -uo pipefail
cd /mnt/srcds/land-nemochonk/merge
W3=out/nemochonk_window_20261230_w3_prefill_measured_wave
W4=out/nemochonk_window_20261231_w4_decode_timer_and_regime_wave
RC=0
echo '--- files plan 6.1 calls reused unchanged: each must differ from W3 in the evidence-path line only'
for f in check_boot.sh run_leg.sh run_leg_arm.sh run_stop.sh run_gate_monitor.sh run_scope_snapshot.sh run_state_snapshot.sh preboot_extra_w3.sh iso_l2_segfault.sh window_state_w3.sh run_engine_free_slot.sh; do
  n=$(diff "$W3/$f" "$W4/$f" | grep -c '^[<>]')
  if [ "$n" = "2" ]; then echo "repoint=OK $f (2 changed lines: the NC_EV default)"; else echo "repoint=CHECK $f ($n changed lines)"; RC=1; fi
done
for f in run_quality_slot.sh; do
  n=$(diff "$W3/$f" "$W4/$f" | grep -c '^[<>]')
  if [ "$n" = "6" ]; then echo "repoint=OK $f (6 changed lines: NC_EV, the build 6 binary and the qgate work dir)"; else echo "repoint=CHECK $f ($n changed lines)"; RC=1; fi
done
echo '--- files plan 6.1 calls reused unchanged: byte-identical expected'
for f in run_boot_checked.sh run_gpu_sampler.py analyze_leg_w3.py analyze_gpu_w3.py preboot_kv_w3.py build_prompt_span.py compare_greedy.py slice_stream_stats.py nc_hhs_shape_pick_w3.py; do
  if cmp -s "$W3/$f" "$W4/$f"; then echo "identical=OK $f"; else echo "identical=FAIL $f"; RC=1; fi
done
echo '--- the W3 regression check must be byte-identical to the W3 original'
if cmp -s "$W3/validate_w3_scripts.sh" "$W4/validate_w3_scripts.sh"; then echo 'identical=OK validate_w3_scripts.sh (W3 regression check)'; else echo 'identical=FAIL validate_w3_scripts.sh'; RC=1; fi
echo "copy_fidelity_rc=$RC"
exit $RC
