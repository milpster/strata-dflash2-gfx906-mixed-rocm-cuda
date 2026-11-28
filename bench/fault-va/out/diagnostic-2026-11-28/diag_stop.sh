#!/usr/bin/env bash
# diag_stop.sh KEY - sampler stop file, then stop-all.sh (the only kill logic), then check-quiet.sh.
set -u
ROOT=/mnt/srcds/Strata
cd "$ROOT" || exit 1
W=bench/fault-va/out/diagnostic-2026-11-28
KEY="${1:?KEY}"
touch "run/diag-sampler-$KEY.stop"
sleep 2
bash stop-all.sh 2>&1 | tee "$W/logs/stop-$KEY.log" | tail -4
echo "[$(date -Is)] quiet check:"
bash bench/ab-v0210/rpcprof/check-quiet.sh 2>&1 | tee -a "$W/logs/stop-$KEY.log"
