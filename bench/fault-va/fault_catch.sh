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
N=${1:-6}
MAXTOK=${2:-16}
FIRST_SEED=${3:-1730}
# The key must be one the frozen manifest pins, and it must not carry claim data. W8-A-pp-r0 is the
# window's WARMUP boot (role warmup in the schedule), so reusing it costs no measurement - but its
# records, evidence and log are the window's, so they are stashed before and restored after.
WINDOW=${4:-W8}; ARM=${5:-A}; GROUP=${6:-pp}; REP=${7:-0}
KEY=$WINDOW-$ARM-$GROUP-r$REP

say() { echo "[$(date +%H:%M:%S)] $*"; }
mkdir -p "$LOGD" "$SCRATCH" "$CORPUS"
ELOG=$OUT/logs/$KEY.engine.log
HLOG=$OUT/logs/$KEY-helper.log
HELPER_LOG_ARG=$HLOG

# A diagnostic must not consume a window's artefacts. This key is the window's WARMUP boot, so it
# carries no claim value - but its records/evidence/log are the window's, so they are stashed now and
# restored on exit, and this run keeps its own log.
STAMP=$(date +%Y%m%d-%H%M%S)
STASH=bench/fault-va/out/stash/$KEY-$STAMP
DIAGLOG=bench/fault-va/out/fault-catch/$KEY-$STAMP.engine.log
DIAGHLOG=bench/fault-va/out/fault-catch/$KEY-$STAMP-helper.log
mkdir -p "$STASH" "$(dirname "$DIAGLOG")"
# shellcheck disable=SC2329  # invoked by the EXIT trap below, which shellcheck does not follow
restore() {
  [ -d "$STASH/records" ] && mkdir -p "$OUT/records/$KEY" && cp -a "$STASH/records/." "$OUT/records/$KEY/" 2>/dev/null
  [ -f "$STASH/evidence.json" ] && mv -f "$STASH/evidence.json" "$OUT/boots/$KEY.evidence.json"
  [ -f "$STASH/boot.json" ] && mv -f "$STASH/boot.json" "$OUT/boots/$KEY.json"
  # KEEP this run's log before deleting the key's file. The first version deleted it here, and that is
  # how the 2026-11-26 catch run lost the engine log of the boot that FAULTED - the one artefact the
  # diagnostic exists to produce. The log is copied unconditionally, on every exit path.
  [ -s "$ELOG" ] && cp -a "$ELOG" "$DIAGLOG" 2>/dev/null
  [ -s "$HLOG" ] && cp -a "$HLOG" "$DIAGHLOG" 2>/dev/null
  rm -f "$ELOG" "$HLOG"
  say "restored $KEY's window artefacts from $STASH (this run's log: $DIAGLOG)"
}
trap restore EXIT
[ -d "$OUT/records/$KEY" ] && cp -a "$OUT/records/$KEY" "$STASH/records"
[ -f "$OUT/boots/$KEY.evidence.json" ] && cp -a "$OUT/boots/$KEY.evidence.json" "$STASH/evidence.json"
[ -f "$OUT/boots/$KEY.json" ] && cp -a "$OUT/boots/$KEY.json" "$STASH/boot.json"
[ -e "$ELOG" ] && mv "$ELOG" "$STASH/previous.engine.log"
[ -e "$HLOG" ] && mv "$HLOG" "$STASH/previous-helper.log"
say "stashed $KEY's artefacts in $STASH (this run's log will be $DIAGLOG)"

say "boot $KEY (production memory path; diagnostic, not a window)"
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
# The engine inherits the caller's environment (the boot unsets only a named few) and check_tuple
# compares ARGV flags, not env - so a diagnostic switch exported here reaches the engine. Prove it
# from the engine's own environ rather than assuming: a guard run whose guard never arrived would
# look exactly like a guard run that found nothing.
guard=$(tr '\000' '\n' < "/proc/$ep/environ" 2>/dev/null | sed -n 's/^STRATA_PTR_GUARD=//p' | head -1)
if [ -n "${guard:-}" ]; then
  say "  STRATA_PTR_GUARD present: $guard"
else
  say '  STRATA_PTR_GUARD absent (an unguarded control run)'
fi

# grep -c prints the count and exits 1 when the count is 0, so "grep -c ... || echo 0" emits "0\n0"
# and the integer test below then dies with "integer expected" - which is exactly how this script
# MISSED the fault it was built to catch on 2026-11-26 (the probe caught it instead). Capture the
# output only; never append a fallback number.
faults_in_boot() {
  local n
  n=$(grep -ac 'Memory access fault' "$ELOG" 2>/dev/null)
  echo "${n:-0}"
}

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
[ -e "$ELOG" ] && cp -a "$ELOG" "$DIAGLOG"
[ -e "$HELPER_LOG_ARG" ] && cp -a "$HELPER_LOG_ARG" "$DIAGHLOG"
say "done: $total fault line(s) in this boot; diagnostic log kept at $DIAGLOG; exit $rc"
exit "$rc"
