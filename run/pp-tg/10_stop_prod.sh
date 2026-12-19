#!/usr/bin/env bash
set -uo pipefail
cd /mnt/srcds/Strata
date +%s > run/pp-tg/outage-start.txt
cat /proc/loadavg | tee run/pp-tg/loadavg-before-A.txt
PID=$(python3 -c "import json;print(json.load(open('run/prod-swift15-f16kv-mixed-supervisor.json'))['supervisor_pid'])")
echo "supervisor pid $PID"
kill -TERM "$PID"
for i in $(seq 1 60); do
  if ! ss -H -ltn 'sport = :8009' | grep -q . && ! pgrep -f 'rpcw-hip/strata' >/dev/null; then echo "clear after  ${i}s"; break; fi
  sleep 1
done
ss -H -ltn 'sport = :8009' || echo port8009_free
pgrep -af 'rpcw-hip/strata' || echo no_engine_process
rm -f run/prod-iq3xxs-ud-mixed.sock run/prod-iq3xxs-ud-mixed2.sock
ls run/*.sock 2>/dev/null || echo no_stale_sockets
echo stopped_at $(date +%s)
