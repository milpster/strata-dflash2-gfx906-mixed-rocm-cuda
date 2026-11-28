#!/usr/bin/env bash
# Fire one separator-window leg into the boot's own records dir (runbook sec 4).
#   usage: bash bench/fault-va/sep_leg.sh <KEY> <arm> <dec144k|pp58k-tg> [--no-continuation]
set -u
KEY="${1:?KEY}"; ARM="${2:?arm}"; LEG="${3:?leg}"
cd /mnt/srcds/Strata || exit 1
W=bench/fault-va/out/separator
S=run/prod-swift15-f16kv-mixed-supervisor.json
EPID=$(jq -r .engine_pid "$S")
HLOG=$(jq -r .helper_log "$S")
ELOG=logs/engine-prod-staged-fix.log

case "$LEG" in
  dec144k)
    CTX=796618; MAXT=1024
    PROMPT=bench/ab-v0210/rpcprof/out/port-ab-20261123/corpus/dec144k.ctx796618.bin
    PSHA=65594503429e1cc5af490ee0622a205442b7a91f5bbed6823911893124d33bb0 ;;
  pp58k-tg)
    CTX=323200; MAXT=1024
    PROMPT=bench/ab-v0210/rpcprof/out/port-ab-20261123/corpus/pp239k.ctx323200.bin
    PSHA=210b16b32b8658e68b863442d3c2d9ebde7eb3c9d50b0cea8c28e7d045c0ea68 ;;
  *) echo "bad leg $LEG" >&2; exit 2 ;;
esac

echo "[$(date -Is)] leg KEY=$KEY arm=$ARM leg=$LEG ctx=$CTX max_tokens=$MAXT epid=$EPID hlog=$HLOG"
.venv/bin/python bench/ab-v0210/rpcprof/ab9_driver.py \
  --arm "$ARM" --leg "$LEG" --kind tg --ctx "$CTX" --max-tokens "$MAXT" \
  --prompt-file "$PROMPT" \
  --prompt-sha256 "$PSHA" \
  --timeout 1800 --engine-pid "$EPID" \
  --out "$W/records/$KEY" \
  --elog "$ELOG" --hlog "$HLOG" \
  2>&1 | tee "$W/logs/$KEY-$LEG.json"
