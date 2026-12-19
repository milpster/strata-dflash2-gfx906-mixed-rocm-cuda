#!/usr/bin/env bash
set -uo pipefail
cd /mnt/srcds/Strata
PID=$(python3 -c "import json;print(json.load(open('run/prod-swift15-f16kv-mixed-supervisor.json'))['supervisor_pid'])")
echo "stopping candidate supervisor $PID"
kill -TERM "$PID"
for i in $(seq 1 60); do
  if ! ss -H -ltn 'sport = :8009' | grep -q . && ! pgrep -f 'rpcw-hip/strata' >/dev/null; then echo "clear after ${i}s"; break; fi
  sleep 1
done
pgrep -af 'rpcw-hip/strata' || echo no_engine_process
rm -f run/prod-iq3xxs-ud-mixed.sock run/prod-iq3xxs-ud-mixed2.sock
env -u STRATA_PROD_BIN -u STRATA_PROD_CONFIG setsid nohup ./launch-prod-ud-iq3xxs-dflash-w4-q4_0-mixed.sh > logs/pp-tg-restore-prod.log 2>&1 < /dev/null &
echo "restore launcher pid $!"
sleep 3
tail -n 3 logs/pp-tg-restore-prod.log || true
for i in $(seq 1 120); do
  H=$(curl -s --max-time 3 http://127.0.0.1:8009/health || true)
  if echo "$H" | grep -q '"loaded": *true'; then echo "PROD_READY after ${i}x3s"; date +%s > run/pp-tg/outage-end.txt; exit 0; fi
  sleep 3
done
echo TIMEOUT_HEALTH; exit 1
