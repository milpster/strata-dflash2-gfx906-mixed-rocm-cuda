#!/usr/bin/env bash
# run-valgrind-boot-20261206.sh - the parent's instrumented boot for the startup double-free
# (fixer escalation 2026-12-06, accepted). ONE boot under valgrind on the round-3 pin e4c71500,
# helper up first as its own invocation, memcheck harvested, helper down. Prod is NOT restored
# by this script: the caller restores it via the window driver's restore-prod phase.
# Preconditions (enforced by refusal): the box is quiet, --token twice.
set -uo pipefail
ROOT=/mnt/srcds/Strata
WT=/mnt/srcds/Strata-wt-helper-ipc
BOOTCFG=$ROOT/bench/ab-v0210/rpcprof/out/s1s3-ab-20261205/bootcfg/pp8k-A-boot.json
ELOG=$ROOT/bench/ab-v0210/rpcprof/out/s1s3-ab-20261205/logs/pp8k-A-engine.log
HELPER=$ROOT/run/round3-pin-20261205/rpcw-cuda/strata-expert-helper
OUT=$ROOT/bench/ab-v0210/rpcprof/out/s1s3-ab-20261205/vg-boot
SOCKET=$ROOT/run/trial-spill40.sock
SOCKET2=$ROOT/run/trial-spill40-2.sock
VG_WAIT=${VG_WAIT:-900}
TRACE_MODE=${TRACE_MODE:-valgrind}

confirm=0
for a in "$@"; do [[ $a == --token ]] && confirm=$((confirm+1)); done
if [ $confirm -lt 2 ]; then
  echo "REFUSED: pass --token twice; only the parent may run this, only at a boot window it owns." >&2
  exit 2
fi

# 1. the box must be quiet first (the caller stops prod via the window driver's stop-prod phase).
bash $ROOT/bench/ab-v0210/rpcprof/check-quiet.sh || { echo "REFUSED: not quiet - stop prod first via stop-prod." >&2; exit 2; }

mkdir -p "$OUT"
HLOG=$OUT/helper.log
echo "[$(date -Is)] helper up first (own invocation; trial sockets)"
env -i STRATA_HELPER_REPLY_TIMEOUT_MS=600000 PATH="$PATH" HOME="$HOME" TERM=dumb \
  "$HELPER" --pack /mnt/srcds/ai/iq3xxs-ud \
  --experts ../Qwen3.8-Flash-Next-UD-IQ3_XXS-00002-of-00004.gguf \
  --device 0 --slots 4600 --reserve-mib 0 --timeout 63115200000 \
  --begin-timeout 63115200000 \
  --socket "$SOCKET" --fill-mib 7500 --socket2 "$SOCKET2" \
  >>"$HLOG" 2>&1 < /dev/null &
HPID=$!
for i in $(seq 1 300); do
  kill -0 "$HPID" 2>/dev/null || { echo "helper died early; see $HLOG" >&2; exit 1; }
  grep -q 'expert-helper: listening on' "$HLOG" && break
  sleep 1
done
grep -q 'expert-helper: listening on' "$HLOG" || { echo "helper readiness timed out" >&2; kill -TERM "$HPID" 2>/dev/null; exit 1; }
echo "[$(date -Is)] helper ready (pid $HPID)"

# 2. the engine argv, VERBATIM from the failed boot's own elog line (it carries --serve and the
#    --expert-helper-* flags server.py composes, which the bootcfg .args alone lacks).
CMDLINE=$(tr -d '\0' < "$ELOG" | grep -m1 'engine started:' | sed 's/^.*engine started: //')
[[ -n $CMDLINE ]] || { echo "could not recover the engine command line from $ELOG" >&2; kill -TERM "$HPID" 2>/dev/null; exit 1; }
read -r -a ARGS <<< "$CMDLINE"
ENGINE=${ARGS[0]}
echo "[$(date -Is)] engine under valgrind: $ENGINE + ${#ARGS[@]} args (verbatim elog argv)"

# 3. engine under valgrind via the fixer's harness: bootcfg .env + the launcher's env -u pairs
#    + machine-facts LD_LIBRARY_PATH, cwd = the launcher's WORK (v0215).
ENVDATA=$OUT/boot-env.txt
jq -r '.env | to_entries | map(.key + "=" + (.value|tostring)) | .[]' "$BOOTCFG" > "$ENVDATA"
(
  cd $ROOT/v0215
  while IFS= read -r kv; do export "$kv"; done < "$ENVDATA"
  unset CUDA_VISIBLE_DEVICES STRATA_ARENA_MMAP GPU_PINNED_MIN_XFER_SIZE HSA_USERPTR_FOR_PAGED_MEM LD_PRELOAD
  export HSA_OVERRIDE_GFX_VERSION=9.0.6 GPU_MAX_ALLOC_PERCENT=100 STRATA_ENGINE_READY_S=2400
  export LD_LIBRARY_PATH=/home/srcds/rocm-gfx906-xnack/lib:/opt/rocm-6.1.0/lib
  MODE="$TRACE_MODE" WAIT_SECONDS="$VG_WAIT" OUT="$OUT" bash "$WT/tools/trace_double_free.sh" --token --token \
    "${ARGS[@]}"
) 2>&1 | tee "$OUT/valgrind-run.log"

# 4. helper down (by pid; never a pattern)
kill -TERM "$HPID" 2>/dev/null || true
wait "$HPID" 2>/dev/null || true
echo "[$(date -Is)] helper stopped"

# 5. verdict: both frees + the allocation
echo "--- memcheck verdict lines ---"
grep -nE 'double free|invalid free|previously freed|was allocated' "$OUT"/dblfree-*.memcheck 2>/dev/null | head -40 || echo "NO MEMCHECK LINES - inspect $OUT"
exit 0
