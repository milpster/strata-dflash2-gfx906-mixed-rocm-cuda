#!/usr/bin/env bash
# One-arm temp-0 sha boot. Same steps as sha_legs.sh, parameterised.
set -u
ROOT=/mnt/srcds/Strata
OUT=$ROOT/bench/fault-va/out/quality-gates-20261129
PY=$ROOT/.venv/bin/python
arm=$1; bindir=$2; cfg=$3
log(){ echo; echo "=== $*  $(date +%T) ==="; }
wait_up(){ for i in $(seq 1 120); do curl -sf --max-time 3 http://127.0.0.1:8009/health >/dev/null 2>&1 && return 0; sleep 4; done; return 1; }
wait_down(){ for i in $(seq 1 60); do curl -sf --max-time 2 http://127.0.0.1:8009/health >/dev/null 2>&1 || return 0; sleep 3; done; return 1; }
log "$arm boot bin=$bindir cfg=$cfg"
( cd $ROOT && STRATA_PROD_BIN=$bindir STRATA_PROD_CONFIG=$cfg STRATA_PROD_HELPER_FILL_MIB=7500 \
    setsid bash launch-prod-ud-iq3xxs-dflash-w4-q4_0-mixed.sh > $OUT/boot-$arm.log 2>&1 & )
if ! wait_up; then log "$arm DID NOT COME UP"; tail -25 $OUT/boot-$arm.log; exit 1; fi
EP=$(ps -eo pid,args | awk -v d="$bindir/rpcw-hip/strata" '$2==d{print $1; exit}')
hlog=$(grep -oE '/mnt/srcds/Strata/logs/[^ ]*-helper\.log' $OUT/boot-$arm.log | head -1)
{ echo "$arm engine pid=$EP exe_sha=$(sha256sum /proc/$EP/exe | cut -c1-16)"
  tr '\0' '\n' < /proc/$EP/environ | grep -E 'STRATA_COLD_FILL=|STRATA_POOL_READ_WINDOW=|STRATA_RAM_BUDGET_MIB=' | sort
  echo "knobs_present=$(tr '\0' '\n' < /proc/$EP/environ | grep -cE 'STRATA_COLD_FILL=|STRATA_POOL_READ_WINDOW=')"
  echo "helper_log=$hlog"; [ -n "$hlog" ] && grep -m1 'fill preflight' "$hlog"
} | tee $OUT/identity-$arm.txt
log "$arm sha probe"
$PY $OUT/sha_leg.py --arm $arm --out $OUT | tee $OUT/sha-$arm.txt
log "$arm stop"
bash $ROOT/stop-prod.sh
wait_down || log 'port still answering'
for i in $(seq 1 60); do v=$(rocm-smi --showmeminfo vram --csv 2>/dev/null | awk -F, '/^card[01]/{u+=$3} END{print u+0}'); [ "$v" -lt 2000000000 ] && { echo "drained: $v B"; break; }; sleep 5; done
log "$arm done"