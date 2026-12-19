#!/usr/bin/env bash
set -euo pipefail
ARM=/mnt/srcds/Strata/run/pp-opt-warm-temp0-20261214/window3/control_arm_three_warm_legs_fresh_boot_20261216
export STRATA_PROD_BIN=/mnt/srcds/Strata/run/pp-opt-warm-temp0-20261214/window3/candidate-pin-warm-repeat-0e8782e2
export STRATA_PROD_CONFIG="$ARM/window-config.json"
export STRATA_PROD_WORK="$ARM"
export STRATA_LOG_TOKENS="$ARM/tokens.txt"
export STRATA_DISK_BEST_TRACE=1
exec /mnt/srcds/Strata/launch-prod-ud-iq3xxs-dflash-w4-q4_0-mixed.sh "$@"
