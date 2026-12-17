#!/usr/bin/env bash
# fv_leg.sh - fire one FAULT-VALIDATION leg into the boot's own records dir (runbook sec 4).
#   usage: bash bench/fault-va/fv_leg.sh <KEY> <arm ON|OFF|PIN> <seedA|seedB|seedC|dec144k>
set -u
KEY="${1:?KEY}"; ARM="${2:?arm}"; LEG="${3:?leg}"
cd /mnt/srcds/Strata || exit 1
W=bench/fault-va/out/fault-val
S=run/prod-swift15-f16kv-mixed-supervisor.json
EPID=$(jq -r .engine_pid "$S")
HLOG=$(jq -r .helper_log "$S")
case "$ARM" in PIN) ELOG=logs/engine-prod-faultval-pin.log ;;
            *)    ELOG=logs/engine-prod-faultval-work.log ;; esac

case "$LEG" in
  seedA|seedB|seedC)
    X="${LEG#seed}"; CTX=265540; MAXT=1536; KIND=prefill
    PROMPT=bench/fault-va/out/fault-val/corpus/fv-seed-$X.ctx265540.bin
    case "$X" in A) PSHA=af023549987442de3826af065457583c1925e566615040b49c813bd4fb6604d6;; B) PSHA=0c555a8919812f4ba918947a9114f15872f245f3b3cb6f314ba9585b0ebb2c2e;; C) PSHA=3e633012b6feecacb4b4d0cfa9c333f5a4c170884decad0cc51c11ab36235212;; esac ;;
  dec144k)
    CTX=796618; MAXT=1024; KIND=tg
    PROMPT=bench/ab-v0210/rpcprof/out/port-ab-20261123/corpus/dec144k.ctx796618.bin
    PSHA=65594503429e1cc5af490ee0622a205442b7a91f5bbed6823911893124d33bb0 ;;
  *) echo "bad leg $LEG" >&2; exit 2 ;;
esac

echo "[$(date -Is)] leg KEY=$KEY arm=$ARM leg=$LEG ctx=$CTX max_tokens=$MAXT kind=$KIND epid=$EPID"
.venv/bin/python bench/ab-v0210/rpcprof/ab9_driver.py \
  --arm "$ARM" --leg "$LEG" --kind "$KIND" --ctx "$CTX" --max-tokens "$MAXT" \
  --prompt-file "$PROMPT" --prompt-sha256 "$PSHA" \
  --timeout 1800 --engine-pid "$EPID" \
  --out "$W/records/$KEY" --elog "$ELOG" --hlog "$HLOG" \
  2>&1 | tee "$W/logs/$KEY-$LEG.json"
