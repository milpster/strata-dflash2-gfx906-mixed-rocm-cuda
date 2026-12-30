#!/usr/bin/env bash
set -uo pipefail
cd /mnt/srcds/land-nemochonk/merge
EV=${NC_EV:-/mnt/srcds/land-nemochonk/merge/out/nemochonk_window_20261231_w4_decode_timer_and_regime_wave}
PREFIX=zz_selfcheck_w4
BIN=out/window_binaries_20261231_wave4_build7/standalone_gfx906_build/strata-nemochonk
RC=0
say() { printf '%s\n' "$*"; }

say "--- shell syntax"
for f in check_leg.sh check_boot.sh run_boot.sh run_boot_checked.sh run_leg.sh run_leg_arm.sh run_lock_w4.sh run_gate_monitor.sh run_stop.sh preboot_extra_w3.sh window_state_w3.sh w4_env.sh boot_w4.sh run_boot_legs_w4.sh check_copy_fidelity_w4.sh run_cpu_checks_w4.sh dryrun_gates.sh; do
  bash -n "$EV/$f" && say "bash_n=OK $f" || { say "bash_n=FAIL $f"; RC=1; }
done

say "--- python syntax"
for f in slice_leg_stats_w3.py slice_stream_stats.py build_measured_wave_requests_w4.py build_requests_w4.py build_legs_table_w4.py check_leg_decode_rows_w4.py check_leg_arithmetic_w4.py dryrun_make_fixtures.py dryrun_make_level2_log.py dryrun_make_decode_log.py dryrun_make_coldwait_log.py; do
  python3 -m py_compile "$EV/$f" && say "py_compile=OK $f" || { say "py_compile=FAIL $f"; RC=1; }
done

say "--- request files for the 15 measured and 8 warm-up tags"
N=0
for t in lw4_ref_8k_a lw4_ref_16k_a lw4_ref_8k_b lw4_ref_8k_c \
         lw4_t_8k_L2 lw4_t_16k_L2 lw4_t_8k_L3 \
         lw4_probe_120k \
         lw4_dec_8k_1024 lw4_dec_80k_512 lw4_dec2_8k_1024 lw4_dec4_8k_1024 \
         lw4_wm_ctl_8k lw4_wm_ft_8k lw4_wm_ctl2_8k \
         lw4_t_8k_warm lw4_t_8k_L3_warm lw4_dec_warm lw4_dec2_warm lw4_dec4_warm \
         lw4_wm_ctl_warm lw4_wm_ft_warm lw4_wm_ctl2_warm; do
  N=$((N+1))
  [ -r "$EV/leg_$t.json" ] || { say "request=MISSING leg_$t.json"; RC=1; }
done
say "request_files_checked=$N"

say "--- pre-leg gate against synthesized preboots"
BIN_SHA=$(sha256sum "$BIN" | cut -d' ' -f1)
say "bin_sha256=$BIN_SHA"
[ "$BIN_SHA" = "94a3300e704904f9c5d9b5c3ea18cf7db50ce894cfe8ec12a7e81bc2396ef524" ] || { say "bin_sha256=MISMATCH not build 7"; RC=1; }
PROOF_SHA=$(sha256sum "$EV/sha_proof/strata-nemochonk_build7" 2>/dev/null | cut -d' ' -f1)
[ "$PROOF_SHA" = "$BIN_SHA" ] && say "proof_sha256=OK matches the booted binary" || { say "proof_sha256=MISMATCH proof copy is '$PROOF_SHA'"; RC=1; }
[ "$(sha256sum "$BIN" | cut -d' ' -f1)" = "$(sha256sum "$EV/sha_proof/strata-nemochonk_build6" 2>/dev/null | cut -d' ' -f1)" ] && { say "bin_sha256=FAIL build 7 still hashes like build 6"; RC=1; } || say "distinct_from_build6=OK"
mkpb() {
  local boot="$1" total="$2" ctx="$3" reserve="$4" extra="$5" level="$6" decode="$7" fixed="$8" pipe="$9" dsa="${10}"
  {
    echo "leg=${boot}_synthetic_boot_start=1970-01-01T00:00:00+00:00"
    echo "bin=/mnt/srcds/land-nemochonk/merge/$BIN"
    echo "bin_sha256=$BIN_SHA"
    echo "bin_commit=d56e64fc7f49fd601d0bb673fccddeec42ac8084"
    echo "memavailable_before_mib=30000"
    echo "card2_before_mib=10"
    echo "card3_before_mib=10"
    echo "card2_kernel_lines_before=105"
    echo "gpu_reset_begin_before=0"
    echo "queues_reset_before=0"
    echo "nc_ctx=${ctx} nc_chunk=unset nc_promote=3"
    echo "nc_vram_reserve_gb=${reserve} nc_host_total_gb=${total}"
    echo "nc_extra_args=${extra} nc_memory=22/22/0"
    echo "nc_superchunk=0 nc_probe=0 nc_memavail_min_mib=16384"
    echo "nc_abort_floor_mib=2048 nc_vram_headroom_min_mib=512"
    echo "strata_nc_stream_stats=${level} strata_nc_moe_probe=unset"
    echo "strata_nc_stream_stats_decode=${decode}"
    echo "strata_nc_mxfp4_fixed_trip=${fixed}"
    echo "strata_nc_dsa_probe=${dsa}"
    echo "strata_nc_read_pipeline=${pipe} strata_nc_read_ring=unset"
    echo "strata_nc_read_threads=unset strata_nc_read_direct=unset strata_nc_read_repack=unset"
    echo "strata_nc_f16_prompt_gemm=unset"
    echo "strata_nc_atomics_pin=unset"
    echo "strata_nc_dsa_ordered_topk=unset"
    echo "strata_nc_cpu_static_tiles=unset"
    echo "strata_nc_moe_partials=unset"
    echo "strata_nc_rocblas_tuning=unset strata_nc_rocblas_verbose=unset"
  } > "$EV/${PREFIX}_${boot}_preboot.txt"
}

run_case() {
  local want="$1" boot="$2" tag="$3"
  shift 3
  mkpb "$boot" "$@"
  NC_GATE_PREFIX="${PREFIX}-ged_" NC_PREBOOT_FILE="$EV/${PREFIX}_${boot}_preboot.txt" bash "$EV/check_leg.sh" pre "$tag" "$boot" > /dev/null 2>&1
  local got=$?
  local verdict
  case "$got" in 0) verdict=PASS ;; 1) verdict=FAIL ;; *) verdict="EXIT_$got" ;; esac
  if [ "$verdict" = "$want" ]; then
    say "pre_gate=$verdict as_expected boot=$boot tag=$tag"
  else
    say "pre_gate=$verdict EXPECTED_$want boot=$boot tag=$tag"
    grep '^gate=' "$EV/${PREFIX}-ged_${tag}_leg_gate.txt" 2>/dev/null || true
    RC=1
  fi
}

CL20="--host-experts-gb 22 --chunk 8192"
CL22="--host-experts-gb 22 --chunk 8192 --nc-read-ring 6"
DEC5="--host-experts-gb 22 --chunk 1024 --lookup 3 --lookup-max-t 5"
DEC1="--host-experts-gb 22 --chunk 1024 --lookup 3 --lookup-max-t 1"
DEC3="--host-experts-gb 22 --chunk 1024 --lookup 3 --lookup-max-t 3"

say "positive: one or more legs per boot, all 11 boots"
run_case PASS b0w4_ref lw4_ref_8k_a 20 262144 1.0 "$CL20" 1 unset unset unset unset
run_case PASS b0w4_ref lw4_ref_8k_c 20 262144 1.0 "$CL20" 1 unset unset unset unset
run_case PASS b1_timer_l2 lw4_t_8k_warm 20 262144 1.0 "$CL20" 2 unset unset unset unset
run_case PASS b1_timer_l2 lw4_t_16k_L2 20 262144 1.0 "$CL20" 2 unset unset unset unset
run_case PASS b1b_timer_l3 lw4_t_8k_L3_warm 20 262144 1.0 "$CL20" 3 unset unset unset unset
run_case PASS b1b_timer_l3 lw4_t_8k_L3 20 262144 1.0 "$CL20" 3 unset unset unset unset
run_case PASS p120k_w4 lw4_probe_120k 22 262144 1.0 "$CL22" 1 unset unset 1 unset
run_case PASS dec0_v6 lw4_dec_8k_1024 20 262144 1.0 "$DEC5" 1 1 unset unset unset
run_case PASS dec0_v6 lw4_dec_warm 20 262144 1.0 "$DEC5" 1 1 unset unset unset
run_case PASS dec2_v2 lw4_dec2_8k_1024 20 262144 1.0 "$DEC1" 1 1 unset unset unset
run_case PASS dec4_v4 lw4_dec4_8k_1024 20 262144 1.0 "$DEC3" 1 1 unset unset unset
run_case PASS wm_ctl lw4_wm_ctl_8k 20 262144 1.0 "$CL20" 2 unset unset unset unset
run_case PASS wm_ft lw4_wm_ft_8k 20 262144 1.0 "$CL20" 2 unset 1 unset unset
run_case PASS wm_ctl2 lw4_wm_ctl2_warm 20 262144 1.0 "$CL20" 2 unset unset unset unset
run_case PASS reg_w4 lw4_reg_cycle 20 393216 1.0 "$CL20" 1 unset unset unset unset
run_case PASS b0w4_ref b0w4_ref 20 262144 1.0 "$CL20" 1 unset unset unset unset
run_case PASS wm_ft wm_ft 20 262144 1.0 "$CL20" 2 unset 1 unset unset

say "negative: the defects the re-keying exists to prevent"
run_case FAIL p120k_w4 lw4_probe_120k 20 262144 1.0 "$CL22" 1 unset unset 0 unset
run_case FAIL b0w4_ref lw4_ref_8k_a 20 262144 1.0 "$CL20" 2 unset unset unset unset
run_case FAIL dec0_v6 lw4_dec_8k_1024 20 262144 1.0 "$DEC5" 1 unset unset unset unset
run_case FAIL wm_ft lw4_wm_ft_8k 20 262144 1.0 "$CL20" 2 unset unset unset unset
run_case FAIL wm_ctl lw4_wm_ctl_8k 20 262144 1.0 "$CL20" 2 unset 1 unset unset
run_case FAIL dec2_v2 lw4_dec2_8k_1024 20 262144 1.0 "$DEC5" 1 1 unset unset unset
run_case FAIL dec0_v6 lw4_dec_8k_1024 20 262144 1.0 "$CL20" 1 1 unset unset unset
run_case FAIL b1b_timer_l3 lw4_t_8k_L3 20 262144 1.0 "$CL20" 3 unset unset unset 0
run_case FAIL reg_w4 lw4_reg_cycle 20 262144 1.0 "$CL20" 1 unset unset unset unset
run_case FAIL b0w4_ref lw4_ref_8k_a 20 262144 1.0 "$CL20" unbootable unset unset unset unset
run_case FAIL b1_timer_l2 lw4_t_8k_L3 20 262144 1.0 "$CL20" 2 unset unset unset unset
run_case FAIL b9_not_a_boot lw4_ref_8k_a 20 262144 1.0 "$CL20" 1 unset unset unset unset
run_case FAIL b0w4_ref lw4_ref_8k_a 20 262144 1.0 "--host-experts-gb 22 --chunk 8192 --lookup-max-t 5" 1 unset unset unset unset

for f in "$EV"/${PREFIX}_*_preboot.txt "$EV"/${PREFIX}-ged_*_leg_gate.txt; do [ -e "$f" ] && rm -f "$f"; done
say "selfcheck_result=$([ $RC -eq 0 ] && echo PASS || echo FAIL)"
exit $RC