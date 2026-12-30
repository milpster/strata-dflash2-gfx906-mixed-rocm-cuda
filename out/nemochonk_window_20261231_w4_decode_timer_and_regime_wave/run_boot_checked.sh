#!/usr/bin/env bash
set -uo pipefail
cd /mnt/srcds/land-nemochonk/merge
EV=$NC_EV
TAG=${1:?tag}
BIN=${2:?binary}
COMMIT=${3:?commit}
EXPS=${4:?expected super-chunk state, 0 for absent}
EXPBUDGET=${5:?expected host budget total in GiB, e.g. 20.00}
EXPRING=${6:-0}
NC_BIN="$BIN" NC_BIN_COMMIT="$COMMIT" NC_SUPERCHUNK="$EXPS" \
  bash "$EV/run_boot.sh" "$TAG" > "$EV/${TAG}_boot_console.txt" 2>&1
BRC=$?
cat "$EV/${TAG}_boot.status" 2>/dev/null
if [ "$BRC" -ne 0 ]; then
  echo "boot_failed=$BRC"
  tail -20 "$EV/${TAG}_boot.log"
  exit "$BRC"
fi
NC_EXPECT_S="$EXPS" NC_EXPECT_BUDGET_GIB="$EXPBUDGET" NC_EXPECT_RING="$EXPRING" \
  bash "$EV/check_boot.sh" "$TAG" > "$EV/${TAG}_check_boot.txt" 2>&1
CRC=$?
cat "$EV/${TAG}_check_boot.txt"
setsid nohup bash "$EV/run_gate_monitor.sh" "$TAG" > "$EV/${TAG}_monitor_console.txt" 2>&1 &
echo "monitor_started=$!"
echo "check_boot_result=$([ $CRC -eq 0 ] && echo PASS || echo FAIL)"
exit $CRC