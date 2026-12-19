#!/usr/bin/env bash
# Trial lane for the combined window. Provenance and retained line ranges: README.md.
set -euo pipefail
ROOT=${STRATA_PROD_TREE:-/mnt/srcds/Strata}
WORK=${STRATA_PROD_WORK:-"$ROOT/run/port0218-server"}
BIN=${STRATA_PROD_BIN:-"$ROOT/run/candidate-pin-20261210-elide-devbuf"}
export STRATA_RAM_BUDGET_MIB=${STRATA_RAM_BUDGET_MIB:-43008}
PY="$ROOT/.venv/bin/python"
CONFIG=${STRATA_PROD_CONFIG:?a pinned trial config is required}
PORT=${STRATA_PORT:-8009}   # long-standing operator rule: the engine serves on 8009, benchmarks included
# CANONICAL PORT GUARD - before every side effect in this file: the KSM re-exec, the
# supervisor exec, any mkdir, the cache clear, the helper spawn.
[[ $PORT == 8009 ]] || { echo "REFUSING: the engine serves on port 8009 only (long-standing operator rule, benchmarks included); got STRATA_PORT=$PORT" >&2; exit 1; }
SOCKET="$ROOT/run/trial-spill40.sock"
SOCKET2="$ROOT/run/trial-spill40-2.sock"
HELPER="$BIN/rpcw-cuda/strata-expert-helper"   # 2026-11-23: the port helper build (58c3ae02)
[[ ${STRATA_START_RETRIES:-} == 0 ]] || { echo 'REFUSE_TRIAL_START_RETRIES' >&2; exit 2; }
case "${1:-}" in
  --pair-child)
    [[ -n ${STRATA_PAIR_RECORD:-} ]] || { echo 'REFUSING unowned pair child.' >&2; exit 2; } ;;
  ''|--recover)
    exec "$PY" "$ROOT/tools/mixed_gpu/pair_supervisor.py" run --launcher "$0" --config "$CONFIG" \
      --state "$ROOT/run/trial-spill40-supervisor.json" --lock "$ROOT/run/trial-spill40.lock" \
      --socket "$SOCKET" --socket "$SOCKET2" --nice 1 \
      --stage-cpus 3,5,7,9,11,13,15 \
      --stall-timeout 600 \
      --startup-timeout 900 ;;  # 2026-11-23: operator-set 15-minute startup watchdog; full-residency init previously took ~6-8 min
  *) echo 'Usage: trial-launcher [--recover]' >&2; exit 2 ;;
esac
command -v ss >/dev/null
[[ -z $(ss -H -ltn 'sport = :8009') ]] || { echo 'REFUSING: port 8009 occupied (prod live; an engine test never runs with prod).' >&2; exit 1; }
[[ ! -e "$SOCKET" && ! -L "$SOCKET" ]] || { echo "REFUSING: existing socket $SOCKET" >&2; exit 1; }
[[ ! -e "$SOCKET2" && ! -L "$SOCKET2" ]] || { echo "REFUSING: existing socket $SOCKET2" >&2; exit 1; }
for file in "$PY" "$HELPER" "$BIN/rpcw-hip/strata"; do
  [[ -x "$file" ]] || { echo "Missing executable: $file" >&2; exit 2; }
done
[[ -f "$WORK/serve/server.py" && -f ${STRATA_DFLASH2_DIR:-/mnt/srcds/dflash2}/artifacts/inco-dflash2-q4_0.gguf ]]
"$PY" -m json.tool "$CONFIG" >/dev/null
while IFS= read -r name; do
  case "$name" in STRATA_DF_*|STRATA_DFLASH_*|STRATA_DUMP_*|STRATA_WINDOW_*|STRATA_PREFILL_HELPER) unset "$name" ;; esac
done < <(compgen -e)
mkdir -p "$ROOT/run" "$ROOT/logs"
LOG="$ROOT/logs/trial-spill40-combined-$(date +%Y%m%d-%H%M%S)-$$.log"
HLOG="${LOG%.log}-helper.log"
helper_pid= server_pid=
cleanup() {
  trap - EXIT INT TERM
  for pid in "$server_pid" "$helper_pid"; do
    if [[ -n "$pid" ]]; then kill -TERM "$pid" 2>/dev/null || true; fi
  done
  wait 2>/dev/null || true
}
trap cleanup EXIT
trap 'exit 143' TERM
trap 'exit 130' INT
# Clean helper env; helper-side profile knobs opt in from the parent (env -i is last-wins,
# so a parent STRATA_HELPER_REPLY_TIMEOUT_MS overrides the 600000 default).
helper_env=(STRATA_HELPER_REPLY_TIMEOUT_MS=600000 PATH="$PATH" HOME="$HOME" TERM="${TERM:-dumb}")
for v in STRATA_RPC_PROFILE STRATA_VERIFY_PROFILE STRATA_HELPER_REPLY_TIMEOUT_MS; do
  [[ -n ${!v:-} ]] && helper_env+=("$v=${!v}")
done
# 2026-11-21: fill-mib 0 = no cap, the helper's own budget governs (free − reserve − 16 MiB
# context headroom), and reserve-mib 0 is now honoured literally (the helper's 64 MiB floor was
# removed): the 3080 is dedicated to the helper, so the fill is expected to end with ~16 MiB free.
# Measured before this change: budget 7436.4 MiB, fill stopped on the 7400 cap at 3861 slots.
# 2026-12-03: helper fill default 7500 - the Dec-1 champion boot tuple (was 0; the helper's own budget governed before).
env -i "${helper_env[@]}" "$HELPER" \
  --pack ${STRATA_AI_DIR:-/mnt/srcds/ai}/iq3xxs-ud \
  --experts ../Qwen3.8-Flash-Next-UD-IQ3_XXS-00002-of-00004.gguf \
  --device 0 --slots ${STRATA_PROD_HELPER_SLOTS:-4600} --reserve-mib ${STRATA_PROD_HELPER_RESERVE_MIB:-0} --timeout 63115200000 \
  --begin-timeout 63115200000 \
  --socket "$SOCKET" --fill-mib ${STRATA_PROD_HELPER_FILL_MIB:-7500} --socket2 "$SOCKET2" \
  >>"$HLOG" 2>&1 < /dev/null &
helper_pid=$!
if [[ -n ${STRATA_PAIR_RECORD:-} ]]; then
  "$PY" "$ROOT/tools/mixed_gpu/pair_supervisor.py" record "$helper_pid" 0 "$LOG" "$HLOG"
fi
for ((i=0; i<300; i++)); do
  kill -0 "$helper_pid" 2>/dev/null || { echo "Helper exited; see $HLOG" >&2; exit 1; }
  if grep -q 'expert-helper: listening on' "$HLOG"; then break; fi
  sleep 1
done
grep -q 'expert-helper: listening on' "$HLOG" || { echo 'Helper readiness timed out.' >&2; exit 1; }
for ((i=0; i<60; i++)); do
  kill -0 "$helper_pid" 2>/dev/null || { echo "Helper exited; see $HLOG" >&2; exit 1; }
  if [[ -S "$SOCKET" && -S "$SOCKET2" ]]; then break; fi
  sleep 1
done
[[ -S "$SOCKET" && -S "$SOCKET2" ]] || { echo "Second channel socket missing: $SOCKET2" >&2; exit 1; }
echo "Starting mixed backend on 127.0.0.1:$PORT (trial lane); log: $LOG; helper: $HLOG"
cd "$WORK"
env -u CUDA_VISIBLE_DEVICES -u STRATA_ARENA_MMAP -u GPU_PINNED_MIN_XFER_SIZE \
  -u HSA_USERPTR_FOR_PAGED_MEM -u LD_PRELOAD \
  HSA_OVERRIDE_GFX_VERSION=9.0.6 GPU_MAX_ALLOC_PERCENT=100 \
  STRATA_ENGINE_READY_S=2400 \
  LD_LIBRARY_PATH=${STRATA_ROCM_ROOT:-/home/srcds/rocm-gfx906-xnack}/lib:/opt/rocm-6.1.0/lib \
  "$PY" "$WORK/serve/server.py" --engine strata --config "$CONFIG" --port "$PORT" \
  >>"$LOG" 2>&1 < /dev/null &
server_pid=$!
if [[ -n ${STRATA_PAIR_RECORD:-} ]]; then
  "$PY" "$ROOT/tools/mixed_gpu/pair_supervisor.py" record "$helper_pid" "$server_pid" "$LOG" "$HLOG"
fi
wait "$server_pid"
