#!/usr/bin/env bash
# G3 prompt-path arm: the batched prompt path's full-vocabulary first logits (quant_quality.py
# prompt) of one pinned engine - the pcompare half of the G3 gate (the plan's run-mode TSV is
# g3_run_arm.sh; this adds the full-vocab KL the caller asked for). Sequential only.
#   g3_prompt_arm.sh CHAMPION|CANDIDATE
set -uo pipefail
TAG=$1
ROOT=/mnt/srcds/Strata
G3=$ROOT/bench/fault-va/out/upstream-ports-g3-20261201
PY=$ROOT/.venv/bin/python
if [ "$TAG" != CHAMPION ] && [ "$TAG" != CANDIDATE ]; then echo "usage: $0 CHAMPION|CANDIDATE"; exit 2; fi
if [ -n "$LD_LIBRARY_PATH" ]; then
  export LD_LIBRARY_PATH=/home/srcds/rocm-gfx906-xnack/lib:/opt/rocm-6.1.0/lib:$LD_LIBRARY_PATH
else
  export LD_LIBRARY_PATH=/home/srcds/rocm-gfx906-xnack/lib:/opt/rocm-6.1.0/lib
fi
export HSA_OVERRIDE_GFX_VERSION=9.0.6
case "$TAG" in
  CHAMPION)  EXE=$ROOT/run/champion-pin-20261130-poolfix/rpcw-hip/strata
             SHA=b118f63c450853f29ab4ec32b2011bfecafab573285e498c36ef3e9b1a0d988e ;;
  CANDIDATE) EXE=$ROOT/run/candidate-pin-20261201-upstream-ports/rpcw-hip/strata
             SHA=6e2b48f45d26fa2095c61909dd7d6f574d058fe7cab9b3a9a7a5f951a9bca70c ;;
esac
mkdir -p "$G3/out"
LOG=$G3/out/prompt-$TAG.log
echo "=== G3 prompt arm $TAG start $(date -Is) ===" | tee "$LOG"
got=$(sha256sum "$EXE" | awk '{print $1}')
if [ "$got" != "$SHA" ]; then echo "SHA FAIL $TAG: $got != $SHA" | tee -a "$LOG"; exit 3; fi
echo "sha256 $TAG OK $got" | tee -a "$LOG"
alive=$(ps -eo pid,args | awk '$2 ~ /rpcw-hip\/strata$/ {print $1}' | tr '\n' ' ' | tr -d ' ')
if [ -n "$alive" ]; then echo "ENGINE ALIVE ($alive) - refusing to start a second one" | tee -a "$LOG"; exit 4; fi
mem=$G3/out/prompt-$TAG.mem.log
setsid bash "$G3/mem_sampler.sh" "$mem" >/dev/null 2>&1 &
samp=$!
echo "mem sampler pid $samp -> $mem" | tee -a "$LOG"
cd "$ROOT"
t0=$(date +%s)
"$PY" tools/quant_quality.py prompt --config "$G3/qqG3-$TAG.json" --out "$G3/out/prompt-$TAG" \
  --ids data/quant_quality/v1/set.ids.json \
  --wrap "/usr/bin/time -v -o $G3/out/prompt-$TAG.time.txt" >>"$LOG" 2>&1
rc=$?
t1=$(date +%s)
kill "$samp" 2>/dev/null
wait "$samp" 2>/dev/null
echo "=== G3 prompt arm $TAG end $(date -Is) rc=$rc wall=$((t1-t0))s ===" | tee -a "$LOG"
tail -n 8 "$LOG"
exit "$rc"
