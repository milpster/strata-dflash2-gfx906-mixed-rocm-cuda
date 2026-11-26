#!/usr/bin/env bash
# prime_repeat.sh - run prime_test.sh N times, one boot each, so a hypothesis gets a sample.
#
# Two defects in the first version, both fixed here:
#   * `... | sed 's/^/  /'` then `echo exit=$?` reports SED's status, not the test's, so every
#     repeat logged "exit=0" whether it passed or not. The test's output now goes to a per-repeat
#     log and its own exit status is captured directly.
#   * piping through sed buffered everything, so the run looked idle for ten minutes. Each repeat
#     writes its own log, which can be tailed live.
set -uo pipefail
cd /mnt/srcds/Strata || exit 1
N=${1:-3}
LOGD=bench/fault-va/out/logs
mkdir -p "$LOGD"
Worst=0
for i in $(seq 1 "$N"); do
  log="$LOGD/prime-repeat-$i.log"
  echo "[$(date +%H:%M:%S)] === repeat $i of $N (log: $log) ==="
  ./bench/fault-va/prime_test.sh > "$log" 2>&1
  rc=$?
  sed 's/^/  /' "$log"
  echo "[$(date +%H:%M:%S)] repeat $i exit=$rc"
  [ "$rc" -ne 0 ] && Worst=$rc
  sleep 5
done
echo "[$(date +%H:%M:%S)] all repeats done (worst exit $Worst)"
exit "$Worst"
