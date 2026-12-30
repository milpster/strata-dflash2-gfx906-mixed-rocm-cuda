#!/usr/bin/env bash
set -uo pipefail
cd /mnt/srcds/land-nemochonk/merge
EV=${NC_EV:-/mnt/srcds/land-nemochonk/merge/out/nemochonk_window_20261231_w4_decode_timer_and_regime_wave}
TAG=${1:?boot tag}
PRE=run/nemochonk-probe-8010.preflight.txt
cp "$PRE" "$EV/${TAG}_launcher_preflight.txt" 2>/dev/null || echo "launcher preflight missing: $PRE" > "$EV/${TAG}_launcher_preflight.txt"
PID=""
[ -r run/nemochonk-probe-8010.pid ] && PID=$(tr -dc '0-9' < run/nemochonk-probe-8010.pid | head -c 12)
{
  echo "boot=$TAG state_at=$(date -Iseconds)"
  echo "ld_library_path=${LD_LIBRARY_PATH:-unset}"
  echo "hsa_override_gfx_version=${HSA_OVERRIDE_GFX_VERSION:-unset}"
  echo "hip_visible_devices=${HIP_VISIBLE_DEVICES:-unset}"
  echo "cuda_visible_devices=${CUDA_VISIBLE_DEVICES-unset}"
  echo "strata_pcie_cold_prefill=${STRATA_PCIE_COLD_PREFILL:-unset}"
  echo "nc_cpuset=${NC_CPUSET:-unset}"
  echo "nc_gpu_ids=${NC_GPU_IDS:-unset}"
  echo "nc_cpu_threads=${NC_CPU_THREADS:-unset}"
  echo "engine_pid=${PID:-none}"
  echo "kfd_holders=$(ls -l /dev/kfd >/dev/null 2>&1 && fuser -v /dev/kfd 2>&1 | wc -l || echo unknown)"
  echo "port_8010_listeners=$(ss -lntp 2>/dev/null | grep -c ':8010 ')"
  echo "qwen4_8009_health_header=$(curl -sS --max-time 3 -o /dev/null -w 'http=%{http_code}' http://127.0.0.1:8009/health 2>/dev/null || echo unreachable)"
  echo "qwen4_8009_health_body=$(curl -sS --max-time 3 http://127.0.0.1:8009/health 2>/dev/null | head -c 400)"
  echo "borg_unit=$(systemctl --user is-active borg 2>/dev/null || echo n/a)"
  echo "game_unit=$(systemctl --user is-active steam 2>/dev/null || echo n/a)"
  echo "memavailable_mib=$(awk '/^MemAvailable:/ {print int($2/1024)}' /proc/meminfo)"
  echo "swap_used_mib=$(awk '/^SwapTotal:/ {t=$2} /^SwapFree:/ {f=$2} END {printf "%d", (t-f)/1024}' /proc/meminfo)"
} > "$EV/${TAG}_boot_state.txt" 2>&1
cat "$EV/${TAG}_boot_state.txt"