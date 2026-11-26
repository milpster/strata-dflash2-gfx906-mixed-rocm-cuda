#!/usr/bin/env bash
# fault_catch.sh N [MAX_TOKENS] - fire N cold 58k reads in ONE boot to catch the XDMA fault.
#
# Why: the fault is a per-READ event (3 in 16 cold 58k reads measured 2026-11-26), so one boot per
# attempt wastes the boot. Firing N genuinely different 58k prompts in a single boot gives N
# independent chances for the price of one boot. Repeating ONE prompt would not work: a repeat is
# served warm (reused = promptN-5) and warm reads have never faulted.
#
# The corpora are seed-varied through champions_prepare.build_paired_prompt(seed=...), which is what
# makes a same-size prompt genuinely cold. Every corpus built here is a NEW input: it is never
# compared with, pooled into, or pinned alongside the frozen five.
#
# This is a DIAGNOSTIC, not a window: it boots under its own key (W8-A-fcat-r0) so no window's
# records, evidence or cache are touched, and nothing here may be pooled with a measurement.
#
# Exit: 0 = N reads done with no fault, 3 = FAULT caught, 1 = boot/health/engine failure, 2 = usage.
set -uo pipefail
cd /mnt/srcds/Strata || exit 1
PY=python3
BOOT=bench/ab-v0210/rpcprof/port_ab_boot.sh
STOP=bench/ab-v0210/rpcprof/port_ab_stop.sh
DRIVER=bench/ab-v0210/rpcprof/ab9_driver.py
OUT=bench/ab-v0210/rpcprof/out/port-ab-20261123
LOGD=bench/fault-va/out/logs
SCRATCH=bench/fault-va/out/fault-catch
CORPUS=bench/fault-va/out/corpus
WINDOW=W8; ARM=A; GROUP=fcat; REP=0
KEY=$WINDOW-$ARM-$GROUP-r$REP
N=${1:-6}
MAXTOK=${2:-16}
FIRST_SEED=${3:-1730}

say() { echo "[$(date +%H:%M:%S)] $*"; }
mkdir -p "$LOGD" "$SCRATCH" "$CORPUS"
ELOG=$OUT/logs/$KEY.engine.log
HLOG=$OUT/logs/$KEY-helper.log

# A fresh key must start from a fresh log, or "faults in the file" would inherit an older boot's.
if [ -e "$ELOG" ]; then
  say "moving the key's previous log aside so this run's faults are its own"
  mv "$ELOG" "$LOGD/$KEY.previous-$(date +%H%M%S).engine.log"
fi

say "boot $KEY (own key; W8's production memory path)"
setsid nohup bash "$BOOT" "$WINDOW" "$ARM" "$GROUP" "$REP" --server-arm "$ARM" --waive-nonengine \
  > "$LOGD/$KEY-boot.log" 2>&1 < /dev/null &
health=''
for i in $(seq 1 72); do
  health=$(curl -fsS -m 2 http://127.0.0.1:8009/health 2>/dev/null | head -c 8 || true)
  [ -n "$health" ] && { say "  healthy after ~$((i*5))s"; break; }
  sleep 5
done
[ -n "$health" ] || { say '  NOT HEALTHY'; tail -3 "$LOGD/$KEY-boot.log"; exit 1; }

ep=$(ps -eo pid=,args= | awk '$2 ~ /rpcw-hip\/strata$/ && $3=="--serve" {print $1}' | head -1)
say "  engine pid ${ep:-none}"
if tr '\000' '\n' < "/proc/$ep/environ" 2>/dev/null | grep -q '^HSA_USERPTR_FOR_PAGED_MEM=0'; then
  say '  HSA_USERPTR_FOR_PAGED_MEM=0 present: yes'
else
  say '  HSA_USERPTR_FOR_PAGED_MEM=0 present: NO (not the production path)'
fi

faults_in_boot() { grep -ac 'Memory access fault' "$ELOG" 2>/dev/null || echo 0; }

rc=0
for i in $(seq 1 "$N"); do
  seed=$((FIRST_SEED + i - 1))
  corp=$CORPUS/alt58k-seed$seed.ctx323200.bin
  if [ ! -f "$corp" ]; then
    $PY - "$corp" "$seed" <<'PY' || { say '  corpus build failed'; rc=1; break; }
import pathlib, sys, hashlib
sys.path.insert(0, "bench/ab-v0210/rpcprof")
import champions_prepare as cp
seed = int(sys.argv[2])
blob = cp.build_paired_prompt("alt58k", 0, 323200, seed=seed)
assert len(blob) == 323200, len(blob)
pathlib.Path(sys.argv[1]).write_bytes(blob)
print("  corpus seed %d sha %s" % (seed, hashlib.sha256(blob).hexdigest()[:16]))
PY
  fi
  sha=$(sha256sum "$corp" | cut -d' ' -f1)
  say "  read $i of $N: seed $seed"
  $PY "$DRIVER" --arm "$ARM" --leg "cold$i" --kind prefill --ctx 323200 \
    --prompt-file "$corp" --prompt-sha256 "$sha" --max-tokens "$MAXTOK" \
    --out "$SCRATCH" --elog "$ELOG" --hlog "$HLOG" \
    --url http://127.0.0.1:8009/v1/chat/completions --engine-pid "$ep" 2>&1 | tail -1
  n=$(faults_in_boot)
  if [ "${n:-0}" -gt 0 ]; then
    say "  FAULT after read $i ($n fault line(s) in this boot's own log)"
    rc=3
    break
  fi
  kill -0 "$ep" 2>/dev/null || { say '  ENGINE GONE after read '"$i"; rc=1; break; }
done

say "stopping $KEY"
bash "$STOP" "$WINDOW" "$ARM" "$GROUP" "$REP" >/dev/null 2>&1 || true
total=$(faults_in_boot)
say "done: $total fault line(s) in this boot; exit $rc"
exit "$rc"
