#!/usr/bin/env bash
set -uo pipefail
cd /mnt/srcds/land-nemochonk/merge
EV=/mnt/srcds/land-nemochonk/merge/out/nemochonk_window_20261231_w4_decode_timer_and_regime_wave
source "$EV/w4_env.sh"
BOOT=${1:?boot tag}
RING=${2:-0}
BUDGET=${3:-20.00}
shift 3
while [ $# -gt 0 ]; do
  case "$1" in
    --extra-args=*) NC_EXTRA_ARGS="${1#--extra-args=}" ;;
    --host-total=*) NC_HOST_TOTAL_GB="${1#--host-total=}" ;;
    --ctx=*)        NC_CTX="${1#--ctx=}" ;;
    --reserve=*)    NC_VRAM_RESERVE_GB="${1#--reserve=}" ;;
    --memmax=*)     NC_MEMORY_MAX_GB="${1#--memmax=}" ;;
    *=*)            export "$1" ;;
    *)              echo "unrecognised override: $1" >&2; exit 2 ;;
  esac
  shift
done
export NC_EXTRA_ARGS NC_HOST_TOTAL_GB NC_CTX NC_VRAM_RESERVE_GB NC_MEMORY_MAX_GB
if [ -r run/nemochonk-probe-8010.pid ]; then
  EP=$(tr -dc '0-9' < run/nemochonk-probe-8010.pid | head -c 12)
  if [ -n "$EP" ] && [ -d "/proc/$EP" ]; then
    echo "refusing: engine still running as pid $EP" >&2
    exit 1
  fi
fi
echo "boot_env_check: stream_stats=${STRATA_NC_STREAM_STATS:-unset} decode=${STRATA_NC_STREAM_STATS_DECODE:-unset} fixed_trip=${STRATA_NC_MXFP4_FIXED_TRIP:-unset} dsa_probe=${STRATA_NC_DSA_PROBE:-unset} extra_args=$NC_EXTRA_ARGS host_total=$NC_HOST_TOTAL_GB ctx=$NC_CTX reserve=$NC_VRAM_RESERVE_GB memmax=$NC_MEMORY_MAX_GB bin_commit=$W4_COMMIT"
ACTUAL_SHA=$(sha256sum "$W4" | cut -d' ' -f1)
if [ "$ACTUAL_SHA" != "$W4_SHA" ]; then
  echo "refusing: $W4 hashes $ACTUAL_SHA, the pinned build 6 is $W4_SHA" >&2
  exit 1
fi
bash "$EV/run_boot_checked.sh" "$BOOT" "$W4" "$W4_COMMIT" 0 "$BUDGET" "$RING"
BRC=$?
echo "boot_gate_exit=$BRC"
exit $BRC
