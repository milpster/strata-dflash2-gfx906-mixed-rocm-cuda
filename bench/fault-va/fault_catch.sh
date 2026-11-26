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
# This is a DIAGNOSTIC, not a window: it must run under a key of its own, and nothing here may be
# pooled with a measurement.
#
# Fail-closed rules (each one exists because an earlier version broke it):
#  * Every artefact the key owns - records/, boots/, logs/, run/ and cache/ - is RECORDED before the
#    boot: present or absent, with a digest. run/ is included because a boot replaces the
#    supervisor state; cache/ is recorded and reported but never stashed (the stop script prunes it).
#  * The stash is verified by re-reading it: a failed copy aborts BEFORE the boot, and no restore is
#    attempted from an incomplete stash (STASH_OK gates the exit handler).
#  * A slot that was ABSENT before and exists after was created by this run: it is quarantined under
#    $STASH/created-by-run/ and reported, never left behind in the live tree.
#  * A restore REPLACES a directory (copy to a temp, verify the copy, then rm -rf and rename); it
#    never merges. The digest covers entry names, entry type, mode bits, symlink targets and the
#    contents of regular files. It does NOT cover ownership, timestamps, ACLs/xattrs or hard links.
#  * TERM/INT/HUP exit 143/130 and still restore; the restore cannot be interrupted by a second
#    signal.
#  * Refusal is by KEY IDENTITY, read from the contract (port_ab_contract.WINDOWS +
#    port_ab_legs.schedule), plus a shape rule for window-shaped names the contract does not declare
#    yet, so a diagnostic cannot boot a window key just because its artefacts were moved away.
#
# Exit: 0 = N reads done with no fault, 3 = FAULT caught, 1 = boot/health/engine/stash failure,
#       2 = usage (including the window-key guard), 4 = restore or verification failure.
set -uo pipefail
cd /mnt/srcds/Strata || exit 1
PY=python3

# Fixture hooks. Every one defaults to the live tree; a fixture sets them and stubs the commands.
#   FAULT_VA_ROOT       ONE root for every directory this script writes: logs/, fault-catch/,
#                       corpus/, stash/ (default bench/fault-va/out)
#   FAULT_VA_OUT        the ab out tree: records/, boots/, run/, cache/, logs/
#   FAULT_VA_STASH_DIR  pin one stash directory (a fixture needs a predictable path)
#   FAULT_VA_STOP       port_ab_stop.sh
#   FAULT_VA_DRIVER     ab9_driver.py
ROOT=${FAULT_VA_ROOT:-bench/fault-va/out}
OUT=${FAULT_VA_OUT:-bench/ab-v0210/rpcprof/out/port-ab-20261123}
BOOT=${FAULT_VA_BOOT:-bench/ab-v0210/rpcprof/port_ab_boot.sh}
STOP=${FAULT_VA_STOP:-bench/ab-v0210/rpcprof/port_ab_stop.sh}
DRIVER=${FAULT_VA_DRIVER:-bench/ab-v0210/rpcprof/ab9_driver.py}
LOGD=$ROOT/logs
SCRATCH=$ROOT/fault-catch
CORPUS=$ROOT/corpus

# Defaults; main() re-derives them from the positionals. A harness that SOURCES this file sets the
# same names itself - sourcing defines the functions and runs nothing.
N=${N:-6}
MAXTOK=${MAXTOK:-16}
FIRST_SEED=${FIRST_SEED:-1730}
WINDOW=${WINDOW:-W8}
ARM=${ARM:-A}
GROUP=${GROUP:-pp}
REP=${REP:-0}
KEY=$WINDOW-$ARM-$GROUP-r$REP
ELOG=$OUT/logs/$KEY.engine.log
HLOG=$OUT/logs/$KEY-helper.log
ALLOW_WINDOW_KEY=0
STAMP=''
STASH=''
MANIFEST=''
QDIR=''
QINDEX=''
DIAGLOG=''
DIAGHLOG=''
STASH_OK=0
BOOT_STARTED=0
BOOT_STOPPED=0
ELOG_PRESIZE=0
ELOG_PRESHA=''

say() { echo "[$(date +%H:%M:%S)] $*"; }

usage() {
  cat <<'EOF'
usage: fault_catch.sh N [MAX_TOKENS] [FIRST_SEED] [WINDOW] [ARM] [GROUP] [REP] [--allow-window-key]
       N         cold 58k reads to fire in one boot (default 6)
       --allow-window-key
                 permit a key that is a scheduled boot of a declared measurement window, or that
                 looks like a window key, or whose artefacts already exist. The artefacts are
                 stashed, restored, then verified. Refused by default, whatever is on disk: a
                 diagnostic needs its own manifest key.
EOF
}

# --------------------------------------------------------------------------------------------
# Artefact slots. Every path the key owns is named exactly once; the manifest is the truth.
# cache/$KEY is recorded but never stashed: port_ab_boot.sh insists on an empty cache dir, so it
# cannot hold a window artefact, and the stop script removes it.
# --------------------------------------------------------------------------------------------
ART_SLOTS=(records boots.json boots.evidence.json logs.engine.log logs.helper.log
           run.env run.lock run.supervisor.json run.supervisor-events.log cache)
CACHE_SLOT=cache
# The two logs are the RUN'S OWN OUTPUT, not window artefacts: a diagnostic always writes them. If
# one was absent before, it is moved out of the live tree after the run (its copy is the diagnostic
# log) and reported without failing the run. Everything else is an artefact: absent before but
# present after means this run created it, which is contamination and fails the run.
slot_is_output() {
  case $1 in logs.engine.log|logs.helper.log) return 0 ;; *) return 1 ;; esac
}

out_path() {
  case $1 in
    records)                  printf '%s\n' "$OUT/records/$KEY" ;;
    boots.json)               printf '%s\n' "$OUT/boots/$KEY.json" ;;
    boots.evidence.json)      printf '%s\n' "$OUT/boots/$KEY.evidence.json" ;;
    logs.engine.log)          printf '%s\n' "$ELOG" ;;
    logs.helper.log)          printf '%s\n' "$HLOG" ;;
    run.env)                  printf '%s\n' "$OUT/run/$KEY.env" ;;
    run.lock)                 printf '%s\n' "$OUT/run/$KEY.lock" ;;
    run.supervisor.json)      printf '%s\n' "$OUT/run/$KEY.supervisor.json" ;;
    run.supervisor-events.log) printf '%s\n' "$OUT/run/$KEY.supervisor-events.log" ;;
    cache)                    printf '%s\n' "$OUT/cache/$KEY" ;;
    *) return 1 ;;
  esac
}

stash_path() {
  case $1 in
    records)                  printf '%s\n' "$STASH/records" ;;
    boots.json)               printf '%s\n' "$STASH/boot.json" ;;
    boots.evidence.json)      printf '%s\n' "$STASH/evidence.json" ;;
    logs.engine.log)          printf '%s\n' "$STASH/engine.log" ;;
    logs.helper.log)          printf '%s\n' "$STASH/helper.log" ;;
    run.env)                  printf '%s\n' "$STASH/run-env" ;;
    run.lock)                 printf '%s\n' "$STASH/run-lock" ;;
    run.supervisor.json)      printf '%s\n' "$STASH/run-supervisor.json" ;;
    run.supervisor-events.log) printf '%s\n' "$STASH/run-supervisor-events.log" ;;
    *) return 1 ;;
  esac
}

# Digest of a path. Directory: the sorted listing of every entry (relative name, type, mode,
# symlink target) followed by the sha256 of every regular file's contents. File/symlink: type, mode
# and contents (or target). Empty output, rc 1, when the path is absent. Covers names, type, mode,
# symlink targets and regular-file contents; NOT ownership, timestamps, ACLs/xattrs, hard links.
sha_of() {
  local p=$1
  { [ -e "$p" ] || [ -L "$p" ]; } || return 1
  if [ -d "$p" ]; then
    {
      ( cd "$p" && find . -mindepth 1 -printf '%P\t%y\t%m\t%l\n' 2>/dev/null | LC_ALL=C sort )
      ( cd "$p" && find . -mindepth 1 -type f -printf '%P\0' 2>/dev/null | LC_ALL=C sort -z \
          | xargs -0 -r sha256sum 2>/dev/null )
    } | sha256sum | cut -d' ' -f1
  elif [ -f "$p" ]; then
    { find "$p" -printf '%y\t%m\n'; sha256sum "$p" | cut -d' ' -f1; } | sha256sum | cut -d' ' -f1
  elif [ -L "$p" ]; then
    { find "$p" -printf '%y\t%m\t%l\n'; } | sha256sum | cut -d' ' -f1
  else
    return 1
  fi
}

# Record, for every slot, whether it exists and its digest. Absent slots are recorded as absent
# (present=0) - never merely skipped. The cache slot is recorded but not hashed (see ART_SLOTS).
record_artefacts() {
  local s p kind present sha
  : > "$MANIFEST" || return 1
  for s in "${ART_SLOTS[@]}"; do
    p=$(out_path "$s") || return 1
    if [ "$s" = "$CACHE_SLOT" ]; then
      if [ -e "$p" ]; then kind='cache'; present=1; else kind='cache'; present=0; fi
      sha=-
      say "  before: $s present=$present (not stashed; the stop script prunes it)"
    else
      if [ -d "$p" ]; then kind='dir'; present=1
      elif [ -e "$p" ] || [ -L "$p" ]; then kind='file'; present=1
      else kind='none'; present=0; fi
      if [ "$present" = 1 ]; then
        sha=$(sha_of "$p") || { say "  ABORT: cannot hash $p"; return 1; }
        say "  before: $s present ($kind) sha ${sha:0:12}"
      else
        sha=-
        say "  before: $s absent"
      fi
    fi
    printf '%s\t%s\t%s\t%s\n' "$s" "$kind" "$present" "$sha" >> "$MANIFEST" || return 1
  done
  # Baseline for the fault count: the log is copied, not moved, so the boot's lines are appended to
  # (or replace) the window's. The first ELOG_PRESIZE bytes identify an append.
  if [ -f "$ELOG" ]; then
    ELOG_PRESIZE=$(stat -c %s "$ELOG" 2>/dev/null || echo 0)
    ELOG_PRESHA=$(head -c "$ELOG_PRESIZE" "$ELOG" | sha256sum | cut -d' ' -f1)
  else
    ELOG_PRESIZE=0
    ELOG_PRESHA=''
  fi
}

# Record first, then copy every present artefact and prove the copy by digest. Sets STASH_OK=1 only
# after the last slot has copied AND digested, so the exit handler never restores from a partial
# stash. Logs are copied, not moved: a kill between stash and restore leaves the live tree intact.
stash_artefacts() {
  local s kind present sha src dst
  STASH_OK=0
  mkdir -p "$STASH" || return 1
  record_artefacts || return 1
  while IFS=$'\t' read -r s kind present sha; do
    [ -n "${s:-}" ] || continue
    [ "$kind" = "$CACHE_SLOT" ] && continue
    [ "$present" = 1 ] || continue
    src=$(out_path "$s") || return 1
    dst=$(stash_path "$s") || return 1
    mkdir -p "$(dirname "$dst")" || { say "  ABORT: cannot create $(dirname "$dst")"; return 1; }
    if [ "$kind" = dir ]; then
      rm -rf "$dst"
      cp -a "$src" "$dst" || { say "  ABORT: copy failed: $src"; return 1; }
    else
      cp -a "$src" "$dst" || { say "  ABORT: copy failed: $src"; return 1; }
    fi
    if [ "$(sha_of "$dst")" != "$sha" ]; then
      say "  ABORT: stashed $s does not match its pre-boot digest"
      return 1
    fi
  done < "$MANIFEST"
  STASH_OK=1
  # A marker so a run killed between stash and restore leaves evidence of it: the next run warns.
  printf 'PENDING %s\n' "$KEY" > "$STASH/state" 2>/dev/null || true
  return 0
}

# Restore one present slot. A directory is REPLACED, never merged: copy to a temp name, verify the
# copy against the pre-boot digest, then rm -rf the live path and rename. A bad copy therefore never
# destroys the live tree. Returns 1 on any failure.
restore_artefacts() {
  local s kind present sha src dst tmp fails=0
  [ -f "$MANIFEST" ] || { say "  RESTORE FAILED: no manifest at $MANIFEST"; return 1; }
  while IFS=$'\t' read -r s kind present sha; do
    [ -n "${s:-}" ] || continue
    [ "$kind" = "$CACHE_SLOT" ] && continue
    [ "$present" = 1 ] || continue
    src=$(stash_path "$s") || { say "  RESTORE FAILED: unknown slot $s"; fails=$((fails + 1)); continue; }
    dst=$(out_path "$s") || { say "  RESTORE FAILED: unknown slot $s"; fails=$((fails + 1)); continue; }
    case $dst in
      "$OUT"/*) ;;
      *) say "  RESTORE FAILED: refusing a target outside $OUT: $dst"; fails=$((fails + 1)); continue ;;
    esac
    mkdir -p "$(dirname "$dst")" || { say "  RESTORE FAILED: cannot create $(dirname "$dst")"; fails=$((fails + 1)); continue; }
    if [ "$kind" = dir ]; then
      tmp="$dst.restore.$$"
      rm -rf "$tmp"
      if ! cp -a "$src" "$tmp"; then
        say "  RESTORE FAILED: copy $src -> $tmp"; fails=$((fails + 1)); rm -rf "$tmp"; continue
      fi
      if [ "$(sha_of "$tmp")" != "$sha" ]; then
        say "  RESTORE FAILED: restored copy of $s does not match its pre-boot digest"; fails=$((fails + 1)); rm -rf "$tmp"; continue
      fi
      rm -rf "$dst"
      mv "$tmp" "$dst" || { say "  RESTORE FAILED: rename $tmp -> $dst"; fails=$((fails + 1)); }
    else
      cp -a "$src" "$dst" || { say "  RESTORE FAILED: $src -> $dst"; fails=$((fails + 1)); }
    fi
  done < "$MANIFEST"
  [ "$fails" = 0 ] && return 0 || return 1
}

# Anything that was absent before the boot and exists now was created by this run. Move it out of
# the live tree (into $STASH/created-by-run) and index it, so verify can name it and fail the run.
quarantine_created() {
  local s kind present sha p dest
  [ -f "$MANIFEST" ] || return 0
  while IFS=$'\t' read -r s kind present sha; do
    [ -n "${s:-}" ] || continue
    [ "$kind" = "$CACHE_SLOT" ] && continue
    [ "$present" = 0 ] || continue
    p=$(out_path "$s") || continue
    { [ -e "$p" ] || [ -L "$p" ]; } || continue
    mkdir -p "$QDIR/$(dirname "$s")"
    dest="$QDIR/$s"
    rm -rf "$dest"
    if mv "$p" "$dest" 2>/dev/null; then
      if slot_is_output "$s"; then
        printf '%s\toutput\t%s\n' "$s" "$dest" >> "$QINDEX"
        say "  moved this run's log $s out of the live tree -> $dest (kept as the diagnostic log)"
      else
        printf '%s\tcreated\t%s\n' "$s" "$dest" >> "$QINDEX"
        say "  quarantined $s (created by this run) -> $dest"
      fi
    else
      say "  QUARANTINE FAILED for $s ($p) - still in the live tree"
    fi
  done < "$MANIFEST"
}

# One line per artefact, and a non-zero return if the tree is not exactly as it was before the boot.
verify_artefacts() {
  local s kind present sha now p status bad=0 after qclass
  say "verify restore of $KEY against $MANIFEST"
  while IFS=$'\t' read -r s kind present sha; do
    [ -n "${s:-}" ] || continue
    p=$(out_path "$s")
    if [ "$kind" = "$CACHE_SLOT" ]; then
      if [ -e "$p" ]; then after=1; else after=0; fi
      printf '  %-26s not-an-artefact (present before=%s after=%s; the stop script prunes it)\n' \
        "$s" "$present" "$after"
      continue
    fi
    now=''
    if [ -e "$p" ] || [ -L "$p" ]; then now=$(sha_of "$p"); fi
    if [ "$present" = 0 ]; then
      qclass=''
      if [ -f "$QINDEX" ]; then
        qclass=$(awk -F'\t' -v s="$s" '$1==s {print $2; exit}' "$QINDEX")
      fi
      if [ "$qclass" = output ]; then
        status='absent-before-absent-after (run log kept in the stash)'
      elif [ -n "$qclass" ]; then
        status='absent-before-PRESENT-after (quarantined)'
        bad=1
      elif [ -z "$now" ]; then
        status='absent-before-absent-after'
      else
        status='absent-before-PRESENT-after'
        say "  !! CONTAMINATION: $s did not exist before the boot and is still in the live tree"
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
    printf '  %-26s %s\n' "$s" "$status"
  done < "$MANIFEST"
  if [ "$bad" = 0 ]; then
    say '  restore verified: every artefact matches its pre-boot state'
  else
    say '  RESTORE VERIFICATION FAILED: this run is NOT clean'
  fi
  return "$bad"
}

# Is <KEY> a scheduled boot of a DECLARED measurement window, or a window-shaped name the contract
# has not declared yet? Built from the contract and every window's own schedule (pc.boot_key over
# legs.schedule), never by parsing the key, so a window called W10 or a group with a digit in it is
# covered. Prints "<role> <window> <key>" with role pilot/warmup/claim, "shape" for a window-shaped
# name outside the contract, "none" for anything else, "error" when the contract cannot be read.
window_key_role() {
  "$PY" - "$KEY" <<'PY' 2>/dev/null
import re
import sys
sys.path.insert(0, "bench/ab-v0210/rpcprof")
key = sys.argv[1]
try:
    import port_ab_contract as C
    import port_ab_legs as L
    import port_ab_configs as pc
    for window in C.WINDOWS:
        for row in L.schedule(window):
            if pc.boot_key(window, row["arm"], row["rep"], row["boot"]) == key:
                role = "pilot" if row.get("pilot") else "warmup" if row.get("warmup") else "claim"
                print(role, window, key)
                raise SystemExit(0)
except SystemExit:
    raise
except Exception:
    print("error", "-", key)
    raise SystemExit(0)
if re.match(r"^W\d+[a-z]?-[AB]-[A-Za-z0-9]+-r\d+$", key):
    print("shape", "-", key)
else:
    print("none", "-", key)
PY
}

# Refuse by KEY IDENTITY first, then by artefact collision (defence in depth). A key that belongs
# to a measurement window is refused even when every artefact happens to be absent: absence is not a
# licence to boot. Returns 1 on refusal; main maps that to exit 2 before any stash, trap or boot.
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
      say "  A diagnostic must not write over a measurement window's records, evidence, boot record"
      say "  or run state, and an absent artefact is not permission to create one."
      say "  A diagnostic needs its own manifest key (one is being scoped). Pass --allow-window-key"
      say "  to stash, restore and verify this key deliberately."
      return 1
      ;;
    shape)
      say "REFUSED: $KEY is shaped like a window boot key but is not in any declared window's"
      say "  schedule. A diagnostic needs its own manifest key; if this is a new window, declare it"
      say "  in port_ab_contract.WINDOWS first, or pass --allow-window-key deliberately."
      return 1
      ;;
    none) : ;;
    *)
      say "REFUSED: cannot read the window contract/schedule, so cannot prove $KEY is not a"
      say "  measurement window key. Pass --allow-window-key to boot it anyway."
      return 1
      ;;
  esac

  # Defence in depth: whatever the key looks like, never write over an existing artefact.
  for f in "$OUT/boots/$KEY.json" "$OUT/boots/$KEY.evidence.json" "$OUT/run/$KEY.supervisor.json"; do
    if [ -e "$f" ]; then
      say "REFUSED: $f already exists"
      say "  A diagnostic must not overwrite another boot's artefacts; it needs its own manifest key."
      say "  Pass --allow-window-key to stash, restore and verify them deliberately."
      return 1
    fi
  done
  return 0
}

# Fault lines this boot wrote. The log is copied, not moved, so the window's earlier lines are still
# in it: count only what follows the pre-boot bytes, and only when those bytes are unchanged (a
# truncating boot is counted whole).
faults_in_boot() {
  local n sz
  [ -f "$ELOG" ] || { echo 0; return 0; }
  sz=$(stat -c %s "$ELOG" 2>/dev/null || echo 0)
  if [ "${ELOG_PRESIZE:-0}" -gt 0 ] && [ "$sz" -ge "${ELOG_PRESIZE:-0}" ] \
     && [ "$(head -c "$ELOG_PRESIZE" "$ELOG" | sha256sum | cut -d' ' -f1)" = "${ELOG_PRESHA:-x}" ]; then
    n=$(tail -c +"$((ELOG_PRESIZE + 1))" "$ELOG" | grep -ac 'Memory access fault')
  else
    n=$(grep -ac 'Memory access fault' "$ELOG" 2>/dev/null)
  fi
  echo "${n:-0}"
}

# Keep this run's log, restore, quarantine what this run created, then prove it. Nothing is
# restored unless the stash completed. A second TERM/INT/HUP cannot interrupt the restore.
on_exit() {
  local rc=$?
  trap '' TERM INT HUP
  trap - EXIT
  if [ "${STASH_OK:-0}" != 1 ]; then
    [ -f "$MANIFEST" ] && say "no restore: the stash did not complete (the live tree was not touched)"
    exit "$rc"
  fi
  if [ "${BOOT_STARTED:-0}" = 1 ] && [ "${BOOT_STOPPED:-0}" != 1 ]; then
    say "stopping $KEY (exit path)"
    bash "$STOP" "$WINDOW" "$ARM" "$GROUP" "$REP" >/dev/null 2>&1 || true
    BOOT_STOPPED=1
  fi
  # KEEP this run's log before the window's copy goes back. The first version deleted it here, and
  # that is how the 2026-11-26 catch run lost the engine log of the boot that FAULTED.
  if [ -s "$ELOG" ]; then cp -a "$ELOG" "$DIAGLOG" || say "  WARN: could not keep $DIAGLOG"; fi
  if [ -s "$HLOG" ]; then cp -a "$HLOG" "$DIAGHLOG" || say "  WARN: could not keep $DIAGHLOG"; fi
  if ! restore_artefacts; then
    printf 'FAILED %s rc=%s\n' "$KEY" "$rc" > "$STASH/state" 2>/dev/null || true
    say "RESTORE FAILED for $KEY - see above"
    exit 4
  fi
  quarantine_created
  if ! verify_artefacts; then
    printf 'FAILED %s rc=%s\n' "$KEY" "$rc" > "$STASH/state" 2>/dev/null || true
    say "RESTORE VERIFICATION FAILED for $KEY - do not treat this run as clean"
    exit 4
  fi
  printf 'RESTORED %s rc=%s\n' "$KEY" "$rc" > "$STASH/state" 2>/dev/null || true
  say "restored $KEY's artefacts from $STASH (this run's log: $DIAGLOG)"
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
  STAMP=$(date +%Y%m%d-%H%M%S)
  STASH=${FAULT_VA_STASH_DIR:-$ROOT/stash/$KEY-$STAMP}
  MANIFEST=$STASH/manifest.tsv
  QDIR=$STASH/created-by-run
  QINDEX=$QDIR/INDEX.tsv
  DIAGLOG=$ROOT/fault-catch/$KEY-$STAMP.engine.log
  DIAGHLOG=$ROOT/fault-catch/$KEY-$STAMP-helper.log
  mkdir -p "$LOGD" "$SCRATCH" "$CORPUS" "$(dirname "$DIAGLOG")" || return 1

  # Refuse before any stash, trap or boot. Exit 2 = usage.
  if ! window_key_guard; then
    return 2
  fi

  trap on_exit EXIT
  trap 'exit 143' TERM
  trap 'exit 130' INT
  trap 'exit 129' HUP

  say "stash $KEY's artefacts in $STASH (this run's log will be $DIAGLOG)"
  if ! stash_artefacts; then
    say 'ABORT: stash failed - nothing was booted and the live tree was not touched'
    return 1
  fi
  say "stashed $KEY's artefacts in $STASH"

  say "boot $KEY (production memory path; diagnostic, not a window)"
  setsid nohup bash "$BOOT" "$WINDOW" "$ARM" "$GROUP" "$REP" --server-arm "$ARM" --waive-nonengine \
    > "$LOGD/$KEY-boot.log" 2>&1 < /dev/null &
  BOOT_STARTED=1
  health=''
  for i in $(seq 1 72); do
    health=$(curl -fsS -m 2 http://127.0.0.1:8009/health 2>/dev/null | head -c 8 || true)
    [ -n "$health" ] && { say "  healthy after ~$((i*5))s"; break; }
    sleep 5
  done
  [ -n "$health" ] || { say '  NOT HEALTHY'; tail -3 "$LOGD/$KEY-boot.log" 2>/dev/null; rc=1; return "$rc"; }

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
  BOOT_STOPPED=1
  total=$(faults_in_boot)
  [ -e "$ELOG" ] && cp -a "$ELOG" "$DIAGLOG"
  [ -e "$HLOG" ] && cp -a "$HLOG" "$DIAGHLOG"
  say "done: $total fault line(s) in this boot; diagnostic log kept at $DIAGLOG; exit $rc"
  return "$rc"
}

# Sourced (fixture check): define the functions, run nothing.
if [ "${BASH_SOURCE[0]}" = "$0" ]; then
  main "$@"
  exit $?
fi
