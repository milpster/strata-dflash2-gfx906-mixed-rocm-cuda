#!/usr/bin/env bash
set -uo pipefail
ARM=$1
cd /mnt/srcds/Strata
STRATA_PROD_BIN=/mnt/srcds/Strata/run/candidate-pin-pp-elide \
STRATA_PROD_CONFIG=/mnt/srcds/Strata/run/pp-tg/config-${ARM}.json \
setsid nohup ./launch-prod-ud-iq3xxs-dflash-w4-q4_0-mixed.sh > logs/pp-tg-${ARM}.log 2>&1 < /dev/null &
echo "launcher bg pid $!"
sleep 3
tail -n 5 logs/pp-tg-${ARM}.log || true
for i in $(seq 1 100); do
  H=$(curl -s --max-time 3 http://127.0.0.1:8009/health || true)
  if [ -n "$H" ]; then echo "t=${i}x3s $H"; fi
  if echo "$H" | grep -q '"loaded": *true'; then echo READY_LOADED after ${i}x3s; cat /proc/loadavg | tee run/pp-tg/loadavg-pre-request-${ARM}.txt; exit 0; fi
  sleep 3
done
echo TIMEOUT_HEALTH; exit 1
