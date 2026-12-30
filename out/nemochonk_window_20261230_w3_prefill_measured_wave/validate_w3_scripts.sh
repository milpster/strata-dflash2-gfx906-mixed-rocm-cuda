#!/usr/bin/env bash
set -uo pipefail
cd /mnt/srcds/land-nemochonk/merge
EV=${NC_EV:-/mnt/srcds/land-nemochonk/merge/out/nemochonk_window_20261230_w3_prefill_measured_wave}
PREFIX=zz_selfcheck
BIN=out/window_binaries_20261230_wave3/standalone_gfx906_build/strata-nemochonk
RC=0
say() { printf '%s\n' "$*"; }

say "--- shell syntax"
for f in check_leg.sh check_boot.sh run_boot.sh run_boot_checked.sh run_leg_arm.sh run_lock_w3.sh run_engine_free_slot.sh preboot_extra_w3.sh w3_env.sh; do
  bash -n "$EV/$f" && say "bash_n=OK $f" || { say "bash_n=FAIL $f"; RC=1; }
done

say "--- python syntax"
for f in slice_leg_stats_w3.py slice_stream_stats.py nc_hhs_shape_pick_w3.py build_measured_wave_requests_w3.py; do
  python3 -m py_compile "$EV/$f" && say "py_compile=OK $f" || { say "py_compile=FAIL $f"; RC=1; }
done

say "--- request files for every tag the run order names"
N=0
for t in lw3_ref_8k_a lw3_ref_16k_a lw3_ref_8k_b lw3_t_8k_L2 lw3_t_16k_L2 lw3_t_8k_L3 \
         lw3_r_off_8k_warm lw3_r_off_16k_a lw3_r_off_16k_b lw3_r_off_8k \
         lw3_r_on_8k_warm lw3_r_on_16k_a lw3_r_on_16k_b lw3_r_on_8k lw3_r_norepack_16k \
         w3_throw_da w3_throw_db2 lw3_f16_da_16k_1 lw3_f16_da_16k_2 lw3_f16_db2_16k_1 lw3_f16_db2_16k_2 \
         lw3_det_8k_warm lw3_det_16k lw3_det_8k \
         lw3_dec_8k_1024 lw3_dec_80k_512 \
         f3_on_8k_warm f3_on_16k_a f3_on_16k_b f3_res_8k_warm f3_res_16k_a f3_res_16k_b; do
  N=$((N+1))
  [ -r "$EV/leg_$t.json" ] || { say "request=MISSING leg_$t.json"; RC=1; }
done
say "request_files_checked=$N"

say "--- pre-leg gate against synthesized preboots, positive and negative"
BIN_SHA=$(sha256sum "$BIN" | cut -d' ' -f1)
mkpb() {
  local boot="$1" total="$2" ctx="$3" reserve="$4" extra="$5" level="$6" f16="$7" det="$8" partials="$9" pipe="${10}"
  {
    echo "leg=${boot}_synthetic_boot_start=1970-01-01T00:00:00+00:00"
    echo "bin=/mnt/srcds/land-nemochonk/merge/$BIN"
    echo "bin_sha256=$BIN_SHA"
    echo "bin_commit=84d8e9b0f7531bdf529bbf56ff4fd1b922c52be9"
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
    echo "strata_nc_stream_stats_decode=unset"
    echo "strata_nc_read_pipeline=${pipe} strata_nc_read_ring=unset"
    echo "strata_nc_read_threads=unset strata_nc_read_direct=unset strata_nc_read_repack=unset"
    echo "strata_nc_f16_prompt_gemm=${f16}"
    echo "strata_nc_atomics_pin=${det}"
    echo "strata_nc_dsa_ordered_topk=${det}"
    echo "strata_nc_cpu_static_tiles=${det}"
    echo "strata_nc_moe_partials=${partials}"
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
    sed -n '1,30p' "$EV/${PREFIX}-ged_${tag}_leg_gate.txt" 2>/dev/null
    RC=1
  fi
}

run_case PASS b0_ref lw3_ref_8k_a 20 262144 1.0 "--host-experts-gb 22 --chunk 8192" 1 unset unset unset unset
run_case PASS b1_timer lw3_t_8k_L2 20 262144 1.0 "--host-experts-gb 22 --chunk 8192" 2 unset unset unset unset
run_case PASS b1b_timer_l3 lw3_t_8k_L3 20 262144 1.0 "--host-experts-gb 22 --chunk 8192" 3 unset unset unset unset
run_case PASS b2_ring_off lw3_r_off_16k_a 22 262144 1.0 "--host-experts-gb 22 --chunk 8192 --nc-read-ring 6" 1 unset unset unset 0
run_case PASS b2_ring_on lw3_r_on_16k_a 22 262144 1.0 "--host-experts-gb 22 --chunk 8192 --nc-read-ring 6" 1 unset unset unset 1
run_case PASS b6_f16_da lw3_f16_da_16k_1 20 262144 1.0 "--host-experts-gb 22 --chunk 8192" 1 1 unset unset unset
run_case PASS b6_f16_db2 lw3_f16_db2_16k_1 20 262144 1.0 "--host-experts-gb 22 --chunk 8192" 1 2 unset unset unset
run_case PASS f3_partials_on f3_on_16k_a 20 262144 1.0 "--host-experts-gb 22 --chunk 8192" 1 unset unset 1 unset
run_case PASS f3_partials_reserve f3_res_16k_a 20 262144 1.0 "--host-experts-gb 22 --chunk 8192" 1 unset unset reserve unset
run_case PASS det_optout lw3_det_16k 20 262144 1.0 "--host-experts-gb 22 --chunk 8192" 1 unset 0 unset unset
run_case PASS dec_stepA lw3_dec_8k_1024 20 262144 1.0 "--host-experts-gb 22 --chunk 1024 --lookup 3 --lookup-max-t 5" 1 unset unset unset unset
run_case FAIL dec_stepA lw3_dec_8k_1024 20 262144 0.375 "--host-experts-gb 22 --chunk 1024 --lookup 3 --lookup-max-t 5" 1 unset unset unset unset
run_case PASS b2_ring_norepack lw3_r_norepack_16k 22 262144 1.0 "--host-experts-gb 22 --chunk 8192 --nc-read-ring 6" 1 unset unset unset 1

run_case FAIL b2_ring_off lw3_r_on_16k_a 22 262144 1.0 "--host-experts-gb 22 --chunk 8192 --nc-read-ring 6" 1 unset unset unset 0
run_case FAIL b0_ref lw3_ref_8k_a 22 262144 1.0 "--host-experts-gb 22 --chunk 8192" 1 unset unset unset unset
run_case FAIL b0_ref lw3_det_16k 20 262144 1.0 "--host-experts-gb 22 --chunk 8192" 1 unset unset unset unset
run_case FAIL b6_f16_da lw3_f16_db2_16k_1 20 262144 1.0 "--host-experts-gb 22 --chunk 8192" 1 1 unset unset unset
run_case FAIL b0_ref lw3_ref_8k_a 20 262144 0.375 "--host-experts-gb 22 --chunk 8192" 1 unset unset unset unset

for f in "$EV"/${PREFIX}_*_preboot.txt "$EV"/${PREFIX}-ged_*_leg_gate.txt; do [ -e "$f" ] && rm -f "$f"; done
say "selfcheck_result=$([ $RC -eq 0 ] && echo PASS || echo FAIL)"
exit $RC