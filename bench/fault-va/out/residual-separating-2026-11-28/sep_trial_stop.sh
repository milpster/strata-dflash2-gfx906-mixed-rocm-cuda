#!/usr/bin/env bash
# sep_trial_stop.sh KEY
# Stop ONE arm: the sampler's stop file, then stop-all.sh (the only kill logic; it TERMs every
# run/*-supervisor.json - which includes the trial lane - sweeps launchers/engines/helpers and
# verifies 20 s of quiet), then check-quiet.sh as a read-only second opinion.
#   usage: bash sep_trial_stop.sh <KEY>
set -u
ROOT=/mnt/srcds/Strata
cd "$ROOT" || exit 1
W=bench/fault-va/out/residual-separating-2026-11-28
KEY="${1:?KEY}"
touch "run/sep-sampler-$KEY.stop"
sleep 2
bash stop-all.sh 2>&1 | tee "$W/logs/stop-$KEY.log" | tail -6
echo "[$(date -Is)] quiet check:"
bash bench/ab-v0210/rpcprof/check-quiet.sh 2>&1 | tee -a "$W/logs/stop-$KEY.log"
