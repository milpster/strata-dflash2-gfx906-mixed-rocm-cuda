#!/usr/bin/env bash
# fault_catch.sh N [MAX_TOKENS] [FIRST_SEED] [WINDOW] [ARM] [GROUP] [REP] [--allow-window-key]
#   Fire N cold 58k reads in ONE boot to catch the XDMA fault.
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
# This is a DIAGNOSTIC, not a window: it boots under its own manifest key so no window's records,
# evidence or cache are touched, and nothing here may be pooled with a measurement.
#
# Artefact safety. The first version stashed a window key's artefacts with `[ -f X ] && cp ...`,
# which skips silently when the slot is absent and still reports "restored". On 2026-11-26 15:19
# neither stash got a boot.json/evidence.json, the diagnostic then wrote its own, and the window's
# warmup boot.json was lost while the run looked clean. Now, before booting, every slot the key
# owns is RECORDED (present or absent, with a sha256 of its contents); a failed copy aborts before
# the boot; and on exit the restore is VERIFIED against that record, one line per artefact, with a
# non-zero exit if anything differs or if a slot that was absent before is present after.
#
# Key identity. Refusing only on an existing boots/<key>.json was not enough: on 2026-11-26 16:11
# the quarantine lane had already moved W8-A-pp-r0's boots files, so that check passed and the
# diagnostic booted a window key anyway. The guard now refuses any key that is a scheduled boot of
# a DECLARED window, read from the contract and the window's own schedule
# (port_ab_contract.WINDOWS + port_ab_legs.schedule), so a newly declared window is protected
# without editing this script. An existing boots file is still refused independently.
#
# Exit: 0 = N reads done with no fault, 3 = FAULT caught, 1 = boot/health/engine failure,
#       2 = usage (including the window-key guard), 4 = restore verification failed.
set -uo pipefail
cd /mnt/srcds/Strata || exit 1
PY=python3
BOOT=bench/ab-v0210/rpcprof/port_ab_boot.sh
STOP=bench/ab-v0210/rpcprof/port_ab_stop.sh
DRIVER=bench/ab-v0210/rpcprof/ab9_driver.py
# FAULT_VA_OUT points the static fixture check (bench/fault-va/out/fixture-faultcatch) at a
# throwaway tree; unset, this is the live tree exactly as before.
OUT=${FAULT_VA_OUT:-bench/ab-v0210/rpcprof/out/port-ab-20261123}
LOGD=bench/fault-va/out/logs
SCRATCH=bench/fault-va/out/fault-catch
CORPUS=bench/fault-va/out/corpus
# Defaults; main() re-derives them from the positionals. A harness that SOURCES this file sets the
# same names itself - sourcing defines the functions and runs nothing.
N=${N:-6}
MAXTOK=${MAXTOK:-16}
FIRST_SEED=${FIRST_SEED:-1730}
WINDOW=${WINDOW:-W8}
ARM=${ARM:-A}
GROUP=${GROUP:-pp}
REP=${REP:-0}
# The key must be one the frozen manifest pins, and it must not carry claim data. W8-A-pp-r0 is the
# window's WARMUP boot (role warmup in the schedule), so reusing it costs no measurement - but its
# records, evidence and log are the window's, so they are stashed before and restored after.
KEY=$WINDOW-$ARM-$GROUP-r$REP
ELOG=$OUT/logs/$KEY.engine.log
HLOG=$OUT/logs/$KEY-helper.log
HELPER_LOG_ARG=$HLOG
ALLOW_WINDOW_KEY=0
STAMP=''
STASH=''
MANIFEST=''
DIAGLOG=''
DIAGHLOG=''

say() { echo "[$(date +%H:%M:%S)] $*"; }

usage() {
  cat <<'EOF'
usage: fault_catch.sh N [MAX_TOKENS] [FIRST_SEED] [WINDOW] [ARM] [GROUP] [REP] [--allow-window-key]
       N         cold 58k reads to fire in one boot (default 6)
       --allow-window-key
                 permit a key that is a scheduled boot of a declared measurement window, or whose
                 boots/<key>.json or boots/<key>.evidence.json already exists (the artefacts are
                 stashed, restored, then verified). Refused by default, whatever is on disk: a
                 diagnostic needs its own manifest key.
EOF
}

# --------------------------------------------------------------------------------------------
# Artefact slots. Every file the key owns is named here exactly once; the manifest is the truth.
# --------------------------------------------------------------------------------------------
ART_SLOTS=(records boots.json boots.evidence.json logs.engine.log logs.helper.log)

out_path() {
  case $1 in
    records)             printf '%s\n' "$OUT/records/$KEY" ;;
    boots.json)          printf '%s\n' "$OUT/boots/$KEY.json" ;;
    boots.evidence.json) printf '%s\n' "$OUT/boots/$KEY.evidence.json" ;;
    logs.engine.log)     printf '%s\n' "$ELOG" ;;
    logs.helper.log)     printf '%s\n' "$HLOG" ;;
    *) return 1 ;;
  esac
}

stash_path() {
  case $1 in
    records)             printf '%s\n' "$STASH/records" ;;
    boots.json)          printf '%s\n' "$STASH/boot.json" ;;
    boots.evidence.json) printf '%s\n' "$STASH/evidence.json" ;;
    logs.engine.log)     printf '%s\n' "$STASH/previous.engine.log" ;;
    logs.helper.log)     printf '%s\n' "$STASH/previous-helper.log" ;;
    *) return 1 ;;
  esac
}

# Content digest of a file, or of a directory tree (names + contents). Empty output and rc 1 when
# the path is absent, so a missing slot can never be mistaken for a real one.
sha_of() {
  local p=$1
  if [ -d "$p" ]; then
    ( cd "$p" && find . -type f -print0 2>/dev/null | LC_ALL=C sort -z | xargs -0 -r sha256sum 2>/dev/null ) \
      | sha256sum | cut -d' ' -f1
  elif [ -f "$p" ]; then
    sha256sum "$p" | cut -d' ' -f1
  else
    return 1
  fi
}

# Record, for every slot, whether it exists and the sha256 of its contents. Absent slots are
# recorded as absent (present=0) - never merely skipped.
record_artefacts() {
  local s p kind present sha
  : > "$MANIFEST" || return 1
  for s in "${ART_SLOTS[@]}"; do
    p=$(out_path "$s") || return 1
    if [ -d "$p" ]; then kind='dir'; present=1
    elif [ -f "$p" ]; then kind='file'; present=1
    else kind=none; present=0; fi
    if [ "$present" = 1 ]; then
      sha=$(sha_of "$p") || { say "  ABORT: cannot hash $p"; return 1; }
      say "  before: $s present ($kind) sha ${sha:0:12}"
    else
      sha=-
      say "  before: $s absent"
    fi
    printf '%s\t%s\t%s\t%s\n' "$s" "$kind" "$present" "$sha" >> "$MANIFEST" || return 1
  done
}

# Record first, then copy. Any failed copy, or a copy that does not hash to the pre-boot value,
# aborts the run before it can boot. Logs are moved (not copied) so the diagnostic's fault grep
# never sees the window's earlier lines.
stash_artefacts() {
  local s kind present sha src dst
  mkdir -p "$STASH" || return 1
  record_artefacts || return 1
  while IFS=$'\t' read -r s kind present sha; do
    [ -n "${s:-}" ] || continue
    [ "$present" = 1 ] || continue
    src=$(out_path "$s") || return 1
    dst=$(stash_path "$s") || return 1
    mkdir -p "$(dirname "$dst")" || { say "  ABORT: cannot create $(dirname "$dst")"; return 1; }
    case $s in
      logs.*) mv "$src" "$dst" || { say "  ABORT: move failed: $src"; return 1; } ;;
      *)      cp -a "$src" "$dst" || { say "  ABORT: copy failed: $src"; return 1; } ;;
    esac
    if [ "$(sha_of "$dst")" != "$sha" ]; then
      say "  ABORT: stashed $s does not match its pre-boot sha"
      return 1
    fi
  done < "$MANIFEST"
  return 0
}

# Copy each present slot back. Stays quiet about success; names every failure and returns 1.
restore_artefacts() {
  local s kind present sha src dst fails=0
  [ -f "$MANIFEST" ] || { say "  RESTORE FAILED: no manifest at $MANIFEST"; return 1; }
  while IFS=$'\t' read -r s kind present sha; do
    [ -n "${s:-}" ] || continue
    [ "$present" = 1 ] || continue
    src=$(stash_path "$s") || { say "  RESTORE FAILED: unknown slot $s"; fails=$((fails + 1)); continue; }
    dst=$(out_path "$s") || { say "  RESTORE FAILED: unknown slot $s"; fails=$((fails + 1)); continue; }
    mkdir -p "$(dirname "$dst")" || { say "  RESTORE FAILED: cannot create $(dirname "$dst")"; fails=$((fails + 1)); continue; }
    if [ "$kind" = dir ]; then
      mkdir -p "$dst"
      cp -a "$src/." "$dst/" || { say "  RESTORE FAILED: $src -> $dst"; fails=$((fails + 1)); }
    else
      cp -a "$src" "$dst" || { say "  RESTORE FAILED: $src -> $dst"; fails=$((fails + 1)); }
    fi
  done < "$MANIFEST"
  [ "$fails" = 0 ] && return 0 || return 1
}

# One line per artefact, and a non-zero return if the tree is not exactly as it was before the boot.
verify_artefacts() {
  local s kind present sha now p status bad=0
  say "verify restore of $KEY against $MANIFEST"
  while IFS=$'\t' read -r s kind present sha; do
    [ -n "${s:-}" ] || continue
    p=$(out_path "$s")
    now=''
    if [ -d "$p" ] || [ -f "$p" ]; then now=$(sha_of "$p"); fi
    if [ "$present" = 0 ]; then
      if [ -z "$now" ]; then
        status='absent-before-absent-after'
      else
        status='absent-before-PRESENT-after'
        say "  !! CONTAMINATION: $s did not exist before the boot and exists now"
        bad=1
      fi
    elif [ -z "$now" ]; then
      status='DIFFERS (absent after restore)'
      bad=1
    elif [ "$now" = "$sha" ]; then
      status='SAME'
    else
      status='DIFFERS'
      bad=1
    fi
    printf '  %-22s %s\n' "$s" "$status"
  done < "$MANIFEST"
  if [ "$bad" = 0 ]; then
    say '  restore verified: every artefact matches its pre-boot state'
  else
    say '  RESTORE VERIFICATION FAILED: this run is NOT clean'
  fi
  return "$bad"
}

# Is <KEY> a scheduled boot of a DECLARED measurement window? Derived from the contract and the
# window's own schedule, never a hardcoded key list, so a new window is protected the moment it is
# declared. Prints "<role> <window> <key>" (role: pilot/warmup/claim) or "none - <key>".
window_key_role() {
  "$PY" - "$KEY" <<'PY' 2>/dev/null
import sys
sys.path.insert(0, "bench/ab-v0210/rpcprof")
import port_ab_contract as C
import port_ab_legs as L
key = sys.argv[1]
parsed = L.parse_boot_key(key)
if not parsed or parsed[0] not in C.WINDOWS:
    print("none", "-", key)
    raise SystemExit(0)
role = L.scheduled_role(parsed[0], key)
print("none" if role == "unscheduled" else role, parsed[0], key)
PY
}

# Refuse by KEY IDENTITY first, then by artefact collision (defence in depth). A key that belongs
# to a measurement window is refused even when every artefact is currently absent: absence is not a
# licence to boot. On 2026-11-26 16:11 the quarantine lane had already moved W8-A-pp-r0's boots
# files, the artefact check passed, and the diagnostic created its own boots/W8-A-pp-r0.json.
# Returns 1 on refusal; main maps that to exit 2 before any stash, trap or boot.
window_key_guard() {
  local f role declared scheduled
  [ "${ALLOW_WINDOW_KEY:-0}" = 1 ] && return 0

  role=''
  declared=''
  scheduled=''
  read -r role declared scheduled <<<"$(window_key_role)"
  case ${role:-''} in
    pilot|warmup|claim)
      say "REFUSED: $KEY is measurement window $declared's $role boot ($scheduled)."
      say "  A diagnostic must not write over a measurement window's records, evidence or boot"
      say "  record, and an absent boot record is not permission to create one."
      say "  A diagnostic needs its own manifest key (one is being scoped). Pass --allow-window-key"
      say "  to stash, restore and verify this key deliberately."
      return 1
      ;;
    none) : ;;
    *)
      say "REFUSED: cannot read the window contract/schedule, so cannot prove $KEY is not a"
      say "  measurement window key. Pass --allow-window-key to boot it anyway."
      return 1
      ;;
  esac

  # Defence in depth: whatever the key looks like, never write over an existing boot record.
  for f in "$OUT/boots/$KEY.json" "$OUT/boots/$KEY.evidence.json"; do
    if [ -e "$f" ]; then
      say "REFUSED: $f already exists"
      say "  A diagnostic must not overwrite another boot's artefacts; it needs its own manifest key."
      say "  Pass --allow-window-key to stash, restore and verify them deliberately."
      return 1
    fi
  done
  return 0
}

# Keep this run's log, put the window's artefacts back, then prove it. Any failure exits 4 so a
# contaminated or unverified run can never look clean. The script's own rc is preserved otherwise.
on_exit() {
  local rc=$?
  trap - EXIT
  if [ ! -f "$MANIFEST" ]; then
    say "nothing was stashed; $KEY is as it was"
    exit "$rc"
  fi
  # KEEP this run's log before removing the key's file. The first version deleted it here, and that
  # is how the 2026-11-26 catch run lost the engine log of the boot that FAULTED - the one artefact
  # the diagnostic exists to produce. Copied unconditionally, on every exit path.
  if [ -s "$ELOG" ]; then cp -a "$ELOG" "$DIAGLOG" || say "  WARN: could not keep $DIAGLOG"; fi
  if [ -s "$HLOG" ]; then cp -a "$HLOG" "$DIAGHLOG" || say "  WARN: could not keep $DIAGHLOG"; fi
  rm -f "$ELOG" "$HLOG"
  if ! restore_artefacts; then
    say "RESTORE FAILED for $KEY - see above"
    exit 4
  fi
  if ! verify_artefacts; then
    say "RESTORE VERIFICATION FAILED for $KEY - do not treat this run as clean"
    exit 4
  fi
  say "restored $KEY's window artefacts from $STASH (this run's log: $DIAGLOG)"
  exit "$rc"
}

main() {
  local a rc=0 ep health guard total n i seed corp sha
  local args=()
  ALLOW_WINDOW_KEY=0

  for a in "$@"; do
    case $a in
      --allow-window-key) ALLOW_WINDOW_KEY=1 ;;
      -h|--help) usage; return 0 ;;
      -*) printf 'fault_catch: unknown option %s\n' "$a" >&2; usage >&2; return 2 ;;
      *) args+=("$a") ;;
    esac
  done
  set -- ${args[@]+"${args[@]}"}
  N=${1:-$N}
  MAXTOK=${2:-$MAXTOK}
  FIRST_SEED=${3:-$FIRST_SEED}
  WINDOW=${4:-$WINDOW}
  ARM=${5:-$ARM}
  GROUP=${6:-$GROUP}
  REP=${7:-$REP}
  case $N in ''|*[!0-9]*) printf 'fault_catch: N must be a positive integer, got %s\n' "$N" >&2; return 2 ;; esac
  [ "$N" -ge 1 ] || { printf 'fault_catch: N must be a positive integer\n' >&2; return 2; }
  case $MAXTOK in ''|*[!0-9]*) printf 'fault_catch: MAX_TOKENS must be an integer, got %s\n' "$MAXTOK" >&2; return 2 ;; esac
  case $FIRST_SEED in ''|*[!0-9]*) printf 'fault_catch: FIRST_SEED must be an integer, got %s\n' "$FIRST_SEED" >&2; return 2 ;; esac

  KEY=$WINDOW-$ARM-$GROUP-r$REP
  ELOG=$OUT/logs/$KEY.engine.log
  HLOG=$OUT/logs/$KEY-helper.log
  HELPER_LOG_ARG=$HLOG
  STAMP=$(date +%Y%m%d-%H%M%S)
  STASH=bench/fault-va/out/stash/$KEY-$STAMP
  MANIFEST=$STASH/manifest.tsv
  DIAGLOG=bench/fault-va/out/fault-catch/$KEY-$STAMP.engine.log
  DIAGHLOG=bench/fault-va/out/fault-catch/$KEY-$STAMP-helper.log
  mkdir -p "$LOGD" "$SCRATCH" "$CORPUS" "$(dirname "$DIAGLOG")" || return 1

  # Refuse before any stash, trap or boot. Exit 2 = usage.
  if ! window_key_guard; then
    return 2
  fi

  trap on_exit EXIT
  say "stash $KEY's artefacts in $STASH (this run's log will be $DIAGLOG)"
  if ! stash_artefacts; then
    say 'ABORT: stash failed - nothing was booted'
    return 1
  fi
  say "stashed $KEY's artefacts in $STASH"

  say "boot $KEY (production memory path; diagnostic, not a window)"
  setsid nohup bash "$BOOT" "$WINDOW" "$ARM" "$GROUP" "$REP" --server-arm "$ARM" --waive-nonengine \
    > "$LOGD/$KEY-boot.log" 2>&1 < /dev/null &
  health=''
  for i in $(seq 1 72); do
    health=$(curl -fsS -m 2 http://127.0.0.1:8009/health 2>/dev/null | head -c 8 || true)
    [ -n "$health" ] && { say "  healthy after ~$((i*5))s"; break; }
    sleep 5
  done
  [ -n "$health" ] || { say '  NOT HEALTHY'; tail -3 "$LOGD/$KEY-boot.log"; rc=1; return "$rc"; }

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
  return "$rc"
}

# Sourced (fixture check under bench/fault-va/out): define the functions, run nothing.
if [ "${BASH_SOURCE[0]}" = "$0" ]; then
  main "$@"
  exit $?
fi
