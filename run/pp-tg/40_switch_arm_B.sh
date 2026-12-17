#!/usr/bin/env bash
set -uo pipefail
cd /mnt/srcds/Strata
PID=$(python3 -c "import json;print(json.load(open('run/prod-swift15-f16kv-mixed-supervisor.json'))['supervisor_pid'])")
echo "stopping supervisor $PID"
kill -TERM "$PID"
for i in $(seq 1 60); do
  if ! ss -H -ltn 'sport = :8009' | grep -q . && ! pgrep -f 'rpcw-hip/strata' >/dev/null; then echo "clear after ${i}s"; break; fi
  sleep 1
done
ss -H -ltn 'sport = :8009' || echo port8009_free
pgrep -af 'rpcw-hip/strata' || echo no_engine_process
rm -f run/prod-iq3xxs-ud-mixed.sock run/prod-iq3xxs-ud-mixed2.sock
cat /proc/loadavg | tee run/pp-tg/loadavg-before-B.txt
STRATA_PROD_BIN=/mnt/srcds/Strata/run/candidate-pin-pp-elide \
STRATA_PROD_CONFIG=/mnt/srcds/Strata/run/pp-tg/config-B.json \
setsid nohup ./launch-prod-ud-iq3xxs-dflash-w4-q4_0-mixed.sh > logs/pp-tg-B.log 2>&1 < /dev/null &
echo "launcher bg pid $!"
sleep 3
tail -n 3 logs/pp-tg-B.log || true
for i in $(seq 1 100); do
  H=$(curl -s --max-time 3 http://127.0.0.1:8009/health || true)
  if echo "$H" | grep -q '"loaded": *true'; then echo "READY_LOADED after ${i}x3s"; cat /proc/loadavg | tee run/pp-tg/loadavg-pre-request-B.txt; exit 0; fi
  sleep 3
done
echo TIMEOUT_HEALTH; exit 1
