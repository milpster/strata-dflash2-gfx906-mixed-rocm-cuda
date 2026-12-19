#!/usr/bin/env bash
set -uo pipefail
cd /mnt/srcds/Strata
ELOG=$(python3 -c "import json;print(json.load(open('run/prod-swift15-f16kv-mixed-supervisor.json'))['engine_log'])")
HLOG=$(python3 -c "import json;print(json.load(open('run/prod-swift15-f16kv-mixed-supervisor.json'))['helper_log'])")
echo "ELOG=$ELOG"
echo "HLOG=$HLOG"
.venv/bin/python bench/ab-v0210/rpcprof/ab9_driver.py \
 --arm B --leg dec144k --kind tg --ctx 796618 --max-tokens 1024 \
 --prompt-file /mnt/srcds/Strata/bench/ab-v0210/rpcprof/out/port-ab-20261123/corpus/dec144k.ctx796618.bin \
 --prompt-sha256 65594503429e1cc5af490ee0622a205442b7a91f5bbed6823911893124d33bb0 \
 --timeout 3600 \
 --out bench/fault-va/out/pp-tg/records/B \
 --elog "$ELOG" --hlog "$HLOG"
rc=$?
echo "driver_rc=$rc"
cat /proc/loadavg | tee run/pp-tg/loadavg-after-B.txt
exit $rc