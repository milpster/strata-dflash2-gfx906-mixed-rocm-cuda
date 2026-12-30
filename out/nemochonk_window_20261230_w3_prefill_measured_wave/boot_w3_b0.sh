#!/usr/bin/env bash
set -uo pipefail
cd /mnt/srcds/land-nemochonk/merge
EV=/mnt/srcds/land-nemochonk/merge/out/nemochonk_window_20261230_w3_prefill_measured_wave
source "$EV/w3_env.sh"
BOOT=${1:?boot tag}
shift
if [ -r run/nemochonk-probe-8010.pid ]; then
  EP=$(tr -dc '0-9' < run/nemochonk-probe-8010.pid | head -c 12)
  if [ -n "$EP" ] && [ -d "/proc/$EP" ]; then
    echo "refusing: engine still running as pid $EP" >&2
    exit 1
  fi
fi
bash "$EV/run_boot_checked.sh" "$BOOT" "$W3" "$W3_COMMIT" 0 20.00 0
BRC=$?
echo "boot_gate_exit=$BRC"
exit $BRC
