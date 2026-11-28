#!/usr/bin/env bash
# b5_leg.sh KEY [tg|prefill] [MAXTOK] - one dec144k leg at :8019 for the batch-5 arm.
#   tg 1024     : the standing regime shape (cold read + ~512 decode), which is what the
#                 decode-wall decomposition needs: a real decode phase.
set -u
ROOT=/mnt/srcds/Strata
cd "$ROOT" || exit 1
W=bench/fault-va/out/residual-separating-2026-11-28
KEY="${1:?KEY}"; KIND="${2:-tg}"; MAXT="${3:-1024}"
S=run/trial-spill40-supervisor.json
CONFIG="${SEP_CONFIG:-$ROOT/$W/configs/b5-r1.json}"
ELOG=$(jq -r .log "$CONFIG")
EPID=$(jq -r .engine_pid "$S"); HLOG=$(jq -r .helper_log "$S")
mkdir -p "$W/records/$KEY" "$W/logs"
echo "[$(date -Is)] leg KEY=$KEY kind=$KIND cap=$MAXT epid=$EPID elog=$ELOG"
.venv/bin/python bench/ab-v0210/rpcprof/ab9_driver.py \
  --arm "$KEY" --leg dec144k --kind "$KIND" --ctx 796618 --max-tokens "$MAXT" \
  --prompt-file bench/ab-v0210/rpcprof/out/port-ab-20261123/corpus/dec144k.ctx796618.bin \
  --prompt-sha256 65594503429e1cc5af490ee0622a205442b7a91f5bbed6823911893124d33bb0 \
  --url http://127.0.0.1:8019/v1/chat/completions --timeout 3600 --engine-pid "$EPID" \
  --out "$W/records/$KEY" --elog "$ELOG" --hlog "$HLOG" \
  2>&1 | tee "$W/logs/$KEY-dec144k.json"
echo "[$(date -Is)] driver exit ${PIPESTATUS[0]}"
