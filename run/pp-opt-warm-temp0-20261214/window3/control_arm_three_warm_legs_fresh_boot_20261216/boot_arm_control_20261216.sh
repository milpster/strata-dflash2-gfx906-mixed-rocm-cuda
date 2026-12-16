#!/usr/bin/env bash
set -euo pipefail
ARM=/mnt/srcds/Strata/run/pp-opt-warm-temp0-20261214/window3/control_arm_three_warm_legs_fresh_boot_20261216
mkdir -p "$ARM/logs"
setsid nohup "$ARM/launch_arm_control_20261216.sh" > "$ARM/logs/boot-window.log" 2>&1 < /dev/null &
echo "boot-launcher-pid $!"
