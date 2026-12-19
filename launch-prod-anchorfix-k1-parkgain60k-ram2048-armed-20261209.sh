#!/usr/bin/env bash
# ARMED 2026-12-09 -- NOT LIVE. THE CASTAGNA APPLY-WINDOW LAUNCHER (plan:
# bench/fault-va/out/apply-window-plan-20261208.md). Boots ONLY at the window, after
# ALL gates: the fixer's parent-verified combined sha (fills EXPECTED_ENGINE_SHA256
# below), the fix's oracle APPROVED, no subagent riding prod, the operator's go.
# Clone of launch-prod-ud-iq3xxs-dflash-w4-q4_0-mixed-anchor-armed.sh, changed ONLY:
#   1. this header,
#   2. BIN -> run/candidate-pin-20261209-anchorfix-k1 (the window-time pin copy: engine
#      = the fixer's build-906/strata, ONE binary carrying the anchor-mount fix + the
#      operator-called STRATA_COLD_FILL_LEND_K=1; helper = a byte-identical copy of the
#      current champion helper; BUILD.json beside the engine),
#   3. CONFIG -> prod-config-20261208-park-gain-60000-ram-2048-armed.json (the two
#      operator-decided changes: park-gain 60000, ram-mib 2048; its "exe" points at
#      the pin engine - the booted engine travels in the config's exe, not BIN),
#   4. the ENGINE SHA GUARD below: REFUSES to boot until the parent fills
#      EXPECTED_ENGINE_SHA256 at verification AND the pinned engine matches it.
# Rollback at any point: stop-prod.sh + launch-prod-ud-iq3xxs-dflash-w4-q4_0-mixed-anchor-armed.sh.
# ARMED 2026-12-07 -- NOT LIVE. The prod prompt-re-read fix (STRATA_GEN_ANCHOR=1),
# operator-authorized 2026-12-07 ("once verified, dispatch fixer to immediately get prod fixed").
# Byte-identical to launch-prod-ud-iq3xxs-dflash-w4-q4_0-mixed.sh except:
#   1. this header,
#   2. STRATA_GEN_ANCHOR=1 + STRATA_GEN_ANCHOR_MIN_TOKENS=16384 exported below,
#   3. CONFIG default -> the -anchor-armed config (which carries the same two settings in its
#      "env" block; that block is what actually reaches the engine, see the apply file).
# Apply and rollback: bench/fault-va/out/prod-anchor-apply-20261207.md.
# Applying = boot through THIS file at a prod-down window. Rollback = boot through the live file.
# Nothing in the live launcher or the live config is modified by this file.
# Foreground mixed HIP/CUDA supervisor. Detach with setsid nohup when needed.
# 2026-11-22: always-on Foresight swap (operator order, quality first): clamped engine
# 4b8251e9 in run/fsclamp-bin, reserves 344/344 (operator order 2026-11-22: -256 MiB; the clamp then grants card0:0, card1:2)
# CUDA1 512 MiB free, swap mostly off; 240k + 1k decode + park/restore all clean, 0 non-finite (fson-rsv344-240k)
# fson-rsv600 window, 0 non-finite). Default BIN and CONFIG moved to the -fson tuple.
# TUNED config (ab2-r1 PASS verdict 2026-10-31: long decode +7.7%, xl +6.5%, prompt tier live):
# rpcw candidate engine+helper, helper second channel (--socket2), prompt tier on
# (STRATA_PREFILL_HELPER=1 via the config env), occupancy pinned (slots4c sweep
# 2026-11-04: V7-squeezed promoted (08f5e690): fill-mib 6700 binds first at 4318 slots (bench r1+r2 + prod boot)
# 6.25 GiB; +13.6% decode median vs the old 4000-slot cap, read rate unchanged).
# 2026-11-05 pair fix: --begin-timeout 1800000 -> 63115200000 (the 30-min idle wait killed the
# helper after every idle half-hour; engine death still exits at once on socket close), and prod
# boots THROUGH the supervisor by default (--recover remains an alias),
# any peer death restarts BOTH (either both run or both reset).
# Champion (2026-11-21): this is the base every new window, trial or fix derives from.
# See CHAMPION.md / CHAMPION.json. Pool 38 GiB, CUDA0 margin 320 (one +64 step past the
# 256 that was measured), helper reserve 0 / fill 7400 / shard 00002 of the UD pack.
set -euo pipefail
ROOT=${STRATA_PROD_TREE:-/mnt/srcds/Strata}
WORK=${STRATA_PROD_WORK:-"$ROOT/run/port0218-server"}   # 2026-11-23: the ported 0.2.18 server (pinned copy)
# Keep the serving wrapper stable; pin the latest built engine/helper separately.
# 2026-11-13: v0233 promoted (ARM1_SHADOW champion, journal 18i): v0233-candidate engine+helper
# (all 8 lanes landed, default-off) + foresight shadow stack in the config env
# (STRATA_FS_SLOTS=3,2 STRATA_FS_HELPER_SHADOW=1 STRATA_FS_ADMIT=2 STRATA_GRAPH_FAMILY_TRIM=8
# STRATA_SWAPIN_DEPTH=64) + helper reserve 512->320 (R3A: fill binds at 6796 either way).
# Measured vs v0227 split pin (R3A lean panel): 180k warm TG 18.8-23.8 -> 29.0-31.5;
# PP 64k 359.9 -> 521.5; PP 180k 529.5 -> 578.7.
# 2026-11-21: pinned to the managed-host-pool build that set the UD-only series and the
# 230k-token window; 2026-12-09 CORRECTION: this launcher boots run/candidate-pin-20261209-anchorfix-k1,
# engine rpcw-hip/strata sha256 76fdc2f4f5bac498f70569183e27189fc788033dc8fa0d07e4fdd3d67f8346ba, helper rpcw-cuda/strata-expert-helper sha256
# 9d16742d5f30e9c199989f27643ee434e7aec66407f02e5cec36355109ba57b2 (the 2026-11-21 pin was d534e72a7369... / 553f3bf48219...). Pool config: STRATA_RAM_BUDGET_MIB 43008
# -> 38 GiB pool + 4 GiB outside area, CUDA0 VRAM margin 256 (one +64 step after the
# 40 GiB run exhausted the card at 7 MiB free), CUDA1 192, helper reserve 0 (the component
# clamps it to 64), fill 7400 MiB, relief hot 2048 / arena cap 4096.
BIN=${STRATA_PROD_BIN:-"$ROOT/run/candidate-pin-20261209-anchorfix-k1"}   # 2026-12-03 (operator order): the fault fix is now the DEFAULT. The Dec-1 upstream-ports champion engine 6e2b48f4 (source: poolfix champion 7f68dd9db7 - the staged-ring seam fixes + the two fault-fix gates) + helper 9d16742d; 0 XDMA faults over Dec 1-2 (~13.1 h + 69 min sustained, CHAMPION.md). Every promotion since Nov 24 lived only in STRATA_PROD_BIN env overrides, so the bare invocation on 2026-12-03 06:23 silently reverted prod to the Nov-24 pre-fix pin (port0218-nohuge, 15d330ea) and the fault storm returned (32 faults that day). Previous default: 2026-11-24 port0218-nohuge.
export STRATA_RAM_BUDGET_MIB=${STRATA_RAM_BUDGET_MIB:-43008}

# ARMED 2026-12-07: the prompt-re-read fix. The engine's own config "env" block is applied
# AFTER the inherited environment (serve/server.py child_env: cfg["env"] wins), so the live
# config's STRATA_GEN_ANCHOR=0 would override an export here -- the armed CONFIG below is the
# authoritative carrier. These exports are kept so the pair's environment agrees with it.
export STRATA_GEN_ANCHOR=1
export STRATA_GEN_ANCHOR_MIN_TOKENS=16384
PY="$ROOT/.venv/bin/python"
CONFIG=${STRATA_PROD_CONFIG:-"$ROOT/prod-config-20261208-park-gain-60000-ram-2048-armed.json"}   # 2026-12-03 (operator order): the Dec-1 champion config (e984da2a - the poolfix prod config with exe, trial_note and the reasoning settings changed; carries STRATA_POOL_NOHUGEPAGE=1 + HSA_USERPTR_FOR_PAGED_MEM=0 from the 2026-11-25 tuple). Previous default: prod-config-port0218-userptr0.json.
SOCKET="$ROOT/run/prod-iq3xxs-ud-mixed.sock"
SOCKET2="$ROOT/run/prod-iq3xxs-ud-mixed2.sock"
HELPER="$BIN/rpcw-cuda/strata-expert-helper"   # 2026-11-23: the port helper build (58c3ae02)
# KSM is OPT-IN here (SPEC-stage2 lever 4): measured general_profit -109.9 MB on this pair
# (2026-11-08 17:22 baseline; -636 MB by 2026-11-09 11:01, pages_sharing 141 -> 0, ksmd ~0.1-0.2 %
# CPU) - the merge costs more than it saves, so the default is OFF and STRATA_KSM=1 opts in
# explicitly at the next natural pair start. The other five launchers keep the old default.
if [[ ${STRATA_KSM:-0} == 1 && ${STRATA_KSM_BOOTSTRAPPED:-0} != 1 ]]; then
  export STRATA_KSM_BOOTSTRAPPED=1
  exec "$PY" -c '
import ctypes
import os
import sys
libc = ctypes.CDLL(None, use_errno=True)
libc.prctl.argtypes = [ctypes.c_int] + [ctypes.c_ulong] * 4
if libc.prctl(67, 1, 0, 0, 0) != 0:  # PR_SET_MEMORY_MERGE
    error = ctypes.get_errno()
    raise OSError(error, os.strerror(error))
print("KSM enabled for model launcher and children", flush=True)
os.execv(sys.argv[1], sys.argv[1:])
' "$BASH" "$0" "$@"
fi
case "${1:-}" in
  --pair-child)
    [[ -n ${STRATA_PAIR_RECORD:-} ]] || { echo 'REFUSING unowned pair child.' >&2; exit 2; } ;;
  --single-run) unset STRATA_PAIR_RECORD ;;
  ''|--recover)
    exec "$PY" "$ROOT/tools/mixed_gpu/pair_supervisor.py" run --launcher "$0" --config "$CONFIG" \
      --state "$ROOT/run/prod-swift15-f16kv-mixed-supervisor.json" --lock "$ROOT/run/mixed-supervisor.lock" \
      --socket "$SOCKET" --socket "$SOCKET2" --nice 1 \
      --stage-cpus 3,5,7,9,11,13,15 \
      --stall-timeout 600 \
      --startup-timeout 900 ;;  # 2026-11-23: operator-set 15-minute startup watchdog; full-residency init previously took ~6-8 min
  *) echo 'Usage: launcher [--recover|--single-run]' >&2; exit 2 ;;
esac
command -v ss >/dev/null
[[ -z $(ss -H -ltn 'sport = :8009') ]] || { echo 'REFUSING: port 8009 occupied.' >&2; exit 1; }
[[ ! -e "$SOCKET" && ! -L "$SOCKET" ]] || { echo "REFUSING: existing socket $SOCKET" >&2; exit 1; }
[[ ! -e "$SOCKET2" && ! -L "$SOCKET2" ]] || { echo "REFUSING: existing socket $SOCKET2" >&2; exit 1; }
for file in "$PY" "$HELPER" "$BIN/rpcw-hip/strata"; do
  [[ -x "$file" ]] || { echo "Missing executable: $file" >&2; exit 2; }
done
# ARMED 2026-12-09: THE ENGINE SHA GUARD - this launcher REFUSES to boot until parent
# verification fills EXPECTED_ENGINE_SHA256 with the fixer's combined binary sha and
# the pinned engine matches it byte for byte.
EXPECTED_ENGINE_SHA256="76fdc2f4f5bac498f70569183e27189fc788033dc8fa0d07e4fdd3d67f8346ba"
if [[ "$EXPECTED_ENGINE_SHA256" == "FILL_AT_PARENT_VERIFICATION" ]]; then
  echo 'REFUSING: EXPECTED_ENGINE_SHA256 not filled - parent verification pending.' >&2
  exit 2
fi
actual_engine_sha=$(sha256sum "$BIN/rpcw-hip/strata" | cut -d' ' -f1)
[[ "$actual_engine_sha" == "$EXPECTED_ENGINE_SHA256" ]] || { echo "REFUSING: engine sha mismatch: $actual_engine_sha != $EXPECTED_ENGINE_SHA256" >&2; exit 2; }
[[ -f "$WORK/serve/server.py" && -f ${STRATA_DFLASH2_DIR:-/mnt/srcds/dflash2}/artifacts/inco-dflash2-q4_0.gguf ]]
"$PY" -m json.tool "$CONFIG" >/dev/null
while IFS= read -r name; do
  case "$name" in STRATA_DF_*|STRATA_DFLASH_*|STRATA_DUMP_*|STRATA_WINDOW_*|STRATA_PREFILL_HELPER) unset "$name" ;; esac
done < <(compgen -e)
mkdir -p "$ROOT/run" "$ROOT/logs"
LOG="$ROOT/logs/prod-swift15-f16kv-dflash-w4-q4_0-mixed-$(date +%Y%m%d-%H%M%S)-$$.log"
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
echo "Starting mixed backend on 127.0.0.1:8009; log: $LOG; helper: $HLOG"
cd "$WORK"
env -u CUDA_VISIBLE_DEVICES -u STRATA_ARENA_MMAP -u GPU_PINNED_MIN_XFER_SIZE \
  -u HSA_USERPTR_FOR_PAGED_MEM -u LD_PRELOAD \
  HSA_OVERRIDE_GFX_VERSION=9.0.6 GPU_MAX_ALLOC_PERCENT=100 \
  STRATA_ENGINE_READY_S=2400 \
  LD_LIBRARY_PATH=${STRATA_ROCM_ROOT:-/home/srcds/rocm-gfx906-xnack}/lib:/opt/rocm-6.1.0/lib \
  "$PY" "$WORK/serve/server.py" --engine strata --config "$CONFIG" --port 8009 \
  >>"$LOG" 2>&1 < /dev/null &
server_pid=$!
if [[ -n ${STRATA_PAIR_RECORD:-} ]]; then
  "$PY" "$ROOT/tools/mixed_gpu/pair_supervisor.py" record "$helper_pid" "$server_pid" "$LOG" "$HLOG"
fi
wait "$server_pid"
