#!/usr/bin/env bash
set -uo pipefail
cd /mnt/srcds/land-nemochonk/merge
EV=${NC_EV:-/mnt/srcds/land-nemochonk/merge/out/nemochonk_window_20261231_w4_decode_timer_and_regime_wave}
TAG=${1:?tag required}
: "${NC_BIN:?NC_BIN must name the binary for this boot}"
case "$NC_BIN" in /*) BIN="$NC_BIN" ;; *) BIN="/mnt/srcds/land-nemochonk/merge/$NC_BIN" ;; esac
[ -x "$BIN" ] || { echo "NC_BIN is not executable: $BIN" >&2; exit 1; }
{
  echo "leg=${TAG}_boot_start=$(date -Iseconds)"
  echo "bin=$BIN"
  echo "bin_sha256=$(sha256sum "$BIN" | cut -d' ' -f1)"
  echo "bin_commit=${NC_BIN_COMMIT:-unrecorded}"
  echo "memavailable_before_mib=$(awk '/^MemAvailable:/ {print int($2/1024)}' /proc/meminfo)"
  echo "card2_before_mib=$(awk '{printf "%d", $1/1048576}' /sys/class/drm/card2/device/mem_info_vram_used)"
  echo "card3_before_mib=$(awk '{printf "%d", $1/1048576}' /sys/class/drm/card3/device/mem_info_vram_used)"
  echo "card2_kernel_lines_before=$(journalctl -b 0 --no-pager -q -k 2>/dev/null | grep -c '0000:04:00.0')"
  echo "gpu_reset_begin_before=$(journalctl -b 0 --no-pager -q -k 2>/dev/null | grep -c 'GPU reset begin')"
  echo "queues_reset_before=$(journalctl -b 0 --no-pager -q -k 2>/dev/null | grep -c 'Queues reset on process')"
  echo "nc_ctx=${NC_CTX:-unset} nc_chunk=${NC_CHUNK:-unset} nc_promote=${NC_PROMOTE:-unset}"
  echo "nc_vram_reserve_gb=${NC_VRAM_RESERVE_GB:-unset} nc_host_total_gb=${NC_HOST_TOTAL_GB:-unset}"
  echo "nc_extra_args=${NC_EXTRA_ARGS:-unset} nc_memory=${NC_MEMORY_MAX_GB:-12}/${NC_MEMORY_MIN_GB:-12}/${NC_MEMORY_SWAP_MAX_GB:-0}"
  echo "nc_superchunk=${NC_SUPERCHUNK:-unset} nc_probe=${NC_PROBE:-unset} nc_memavail_min_mib=${NC_MEMAVAIL_MIN_MIB:-unset}"
  echo "nc_abort_floor_mib=${NC_ABORT_FLOOR_MIB:-unset} nc_vram_headroom_min_mib=${NC_VRAM_HEADROOM_MIN_MIB:-512}"
  echo "strata_nc_stream_stats=${STRATA_NC_STREAM_STATS:-unset} strata_nc_moe_probe=${STRATA_NC_MOE_PROBE:-unset}"
  echo "strata_nc_stream_stats_decode=${STRATA_NC_STREAM_STATS_DECODE:-unset}"
  echo "strata_nc_mxfp4_fixed_trip=${STRATA_NC_MXFP4_FIXED_TRIP:-unset}"
  echo "strata_nc_dsa_probe=${STRATA_NC_DSA_PROBE:-unset}"
  echo "strata_nc_read_pipeline=${STRATA_NC_READ_PIPELINE:-unset} strata_nc_read_ring=${STRATA_NC_READ_RING:-unset}"
  echo "strata_nc_read_threads=${STRATA_NC_READ_THREADS:-unset} strata_nc_read_direct=${STRATA_NC_READ_DIRECT:-unset}"
  echo "strata_nc_read_repack=${STRATA_NC_READ_REPACK:-unset}"
  echo "strata_nc_f16_prompt_gemm=${STRATA_NC_F16_PROMPT_GEMM:-unset}"
  echo "strata_nc_atomics_pin=${STRATA_NC_ATOMICS_PIN:-unset}"
  echo "strata_nc_dsa_ordered_topk=${STRATA_NC_DSA_ORDERED_TOPK:-unset}"
  echo "strata_nc_cpu_static_tiles=${STRATA_NC_CPU_STATIC_TILES:-unset}"
  echo "strata_nc_moe_partials=${STRATA_NC_MOE_PARTIALS:-unset}"
  echo "strata_nc_rocblas_tuning=${STRATA_NC_ROCBLAS_TUNING:-unset} strata_nc_rocblas_verbose=${STRATA_NC_ROCBLAS_VERBOSE:-unset}"
} > "$EV/${TAG}_preboot.txt" 2>&1
T0=$(date +%s)
NC_BIN="$BIN" journal/start_dflash2_probe_window_20261227.sh > "$EV/${TAG}_boot.log" 2>&1
RC=$?
T1=$(date +%s)
{
  echo "boot_exit=$RC"
  echo "boot_wall_s=$((T1-T0))"
  echo "boot_end=$(date -Iseconds)"
} >> "$EV/${TAG}_boot.log"
echo "boot_exit=$RC boot_wall_s=$((T1-T0)) end=$(date -Iseconds)" > "$EV/${TAG}_boot.status"
cat "$EV/${TAG}_boot.log"
exit $RC