#!/usr/bin/env bash
# temp-0 SHA leg (corrected): boot each arm through the prod launcher BACKGROUNDED, verify its
# identity from the live process (exe sha + knob env + the fill preflight line of THAT boot),
# probe the fixed greedy prompt set, stop, drain. Three arms, one at a time, :8009 only.
set -u
ROOT=/mnt/srcds/Strata
OUT=$ROOT/bench/fault-va/out/quality-gates-20261129
PY=$ROOT/.venv/bin/python
log(){ echo; echo "=== $*  $(date +%T) ==="; }
procs(){ ps -eo pid,args | awk '$2 ~ /champion-pin-2026/ || $0 ~ /strata --serve/ {print $1, $2}' | head -6; }
vram_b(){ rocm-smi --showmeminfo vram --csv 2>/dev/null | awk -F, '/^card[01]/{u+=$3} END{print u+0}'; }
wait_up(){ for i in $(seq 1 120); do curl -sf --max-time 3 http://127.0.0.1:8009/health >/dev/null 2>&1 && return 0; sleep 4; done; return 1; }
wait_down(){ for i in $(seq 1 60); do curl -sf --max-time 2 http://127.0.0.1:8009/health >/dev/null 2>&1 || return 0; sleep 3; done; return 1; }
drain(){ for i in $(seq 1 60); do v=$(vram_b); [ "$v" -lt 2000000000 ] && { echo "drained: ${v} B VRAM used"; return 0; }; echo "  $(date +%T) VRAM still $v B"; sleep 5; done; echo 'DRAIN TIMEOUT'; return 1; }

probe_arm(){
  arm=$1; bindir=$2; cfg=$3
  log "$arm boot  bin=$bindir  cfg=$(basename "$cfg")"
  ( cd $ROOT && STRATA_PROD_BIN=$bindir STRATA_PROD_CONFIG=$cfg STRATA_PROD_HELPER_FILL_MIB=7500 \
      setsid bash launch-prod-ud-iq3xxs-dflash-w4-q4_0-mixed.sh > $OUT/boot-$arm.log 2>&1 & )
  if ! wait_up; then log "$arm DID NOT COME UP"; tail -25 $OUT/boot-$arm.log; bash $ROOT/stop-prod.sh; return 1; fi
  log "$arm healthy; identity"
  EP=$(ps -eo pid,args | awk -v d="$bindir/rpcw-hip/strata" '$2==d{print $1; exit}')
  { echo "$arm engine pid=$EP exe_sha=$(sha256sum /proc/$EP/exe | cut -c1-16)"
    tr '\0' '\n' < /proc/$EP/environ | grep -E 'STRATA_COLD_FILL=|STRATA_POOL_READ_WINDOW=|STRATA_RAM_BUDGET_MIB=' | sort
    hlog=$(grep -oE '/mnt/srcds/Strata/logs/[^ ]*-helper\.log' $OUT/boot-$arm.log | head -1)
    echo "helper_log=$hlog"
    [ -n "$hlog" ] && grep -m1 'fill preflight' "$hlog"
  } | tee $OUT/identity-$arm.txt
  log "$arm sha probe"
  $PY $OUT/sha_leg.py --arm $arm --out $OUT | tee $OUT/sha-$arm.txt
  log "$arm stop"
  bash $ROOT/stop-prod.sh
  wait_down || log "$arm port still answering after stop"
  drain
}

log 'pre-flight: nothing should be running'
procs; echo "VRAM: $(vram_b) B"
bash $ROOT/stop-prod.sh >/dev/null 2>&1 || true
drain || exit 1

probe_arm P0 $ROOT/run/champion-pin-20261128 $ROOT/prod-config-champion-20261128.json
probe_arm P1 $ROOT/run/champion-pin-20261129 $ROOT/prod-config-champion-20261129.json
probe_arm P2 $ROOT/run/champion-pin-20261129 $ROOT/prod-config-champion-20261129.json

log 'sha leg complete; prod stays down until the restore step'
procs