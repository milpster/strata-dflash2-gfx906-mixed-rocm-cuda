#!/usr/bin/env bash
# diag_validate.sh - run K fresh diagnostic boots and pool their cold-read fault counts.
#
# Why: a GPU fault hits cold 58k reads about 18 % of the time (10 in 55 over all boots).
# One clean 4-read boot proves nothing (four clean reads happen by chance ~45 % of the time);
# the target is ~30 cold reads over ~10 boots, which is a 0.24 % chance of a clean run if the
# fault is still there at 0.18. This runner does that by hand-free, boot after boot:
#
#   for boot 1..K
#     timeout --boot-timeout bash bench/fault-va/diag_boot.sh --run --fresh --guard off
#         --reads N [--set-env K=V ...]
#       output -> out/diag/logs/validate-<run-stamp>-boot<k>-<stamp>.log
#     take the result from THAT boot's files only:
#       the run log's "after read i" and "reads fired" lines,
#       the preserved engine log named by its "engine log kept at" line,
#       the driver records under out/diag/records/ (matched by cold<i>-<stamp> and file mtime,
#       because the record carries no boot key).
#       No closing summary (a lost tail) -> the per-key engine log, and the boot says so.
#     record reads fired, faulted reads, kernel fault lines, the faulted read and its address,
#     each read's wall time and driver rc, read tps from the record's judge line, and the
#     memory fields (max_rss_mib, min_avail_mib, max_swap_used_mib, per-card max_vram_mib)
#     when present.
#
# The runner NEVER signals anything.  If the box is not quiet before or after a boot it stops
# launching, writes the summary first, prints the pids the boot's own log recorded, and asks
# the operator to stop the pair through the diagnostic harness's own stop mode.  It does not
# call another lane's stop script: bench/ab-v0210/rpcprof/port_ab_stop.sh reads the MEASUREMENT
# window's state file, cannot see a child-mode diagnostic pair, and TERMs recorded pids whose
# command line merely contains the repo path (unsafe after pid recycling).  pkill -f and
# pgrep -f are never used either: the pattern matches this command line.
#
# The caller's environment is passed through unchanged (PREREQ0_WAIVE_NONENGINE included).
#
# Summary: out/diag/validation/<run-stamp>.md and .json - per-boot table, pooled faults/reads
# with a Wilson 95 % interval, P(0 faults | p=0.18) and P(0 faults | p=0.10) with the
# independence caveat, the --set-env overrides, the engine sha256 from the records and the
# guard state.  An EXIT trap writes an INCOMPLETE summary on every exit path (interrupt,
# timeout, late failure); a boot with lost evidence is recorded UNKNOWN and counted as failed.
#
# Modes: --dry-run prints the exact command per boot and writes only the summary skeleton.
#        --run performs the boots.
# Exit: 0 complete run, 1 incomplete/failed boot or a busy box, 2 usage or the harness rejected
#       a flag, 3 --stop-on-fault ended the run at a fault (still a result).
set -uo pipefail

ROOT=/mnt/srcds/Strata
HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
LIVE_DIAG=$HERE/out/diag
DIAG=${FAULT_VA_DIAG_ROOT:-$LIVE_DIAG}
LOGS=$DIAG/logs
RECORDS=$DIAG/records
VALID=$DIAG/validation
DIAG_BOOT=${FAULT_VA_DIAG_BOOT:-$HERE/diag_boot.sh}
CORPUS=$HERE/out/corpus
PY=$ROOT/.venv/bin/python
HELPER=$VALID/diag_validate_report.py
PORT=8009
BUSY_MARKER=${FAULT_VA_BUSY_MARKER:-}

BOOTS=10
READS=4
MODE=run
STOP_ON_FAULT=0
SKIP_QUIET=0
GUARD=off
RUN_STAMP=$(date +%Y%m%d-%H%M%S)
SETENV=()
BOOT_TIMEOUT=${FAULT_VA_BOOT_TIMEOUT:-7200}
RUN_TIMEOUT=${FAULT_VA_RUN_TIMEOUT:-43200}

say() { printf '[%s] %s\n' "$(date +%H:%M:%S)" "$*"; }
die() { local rc=$1; shift; printf 'REFUSING: %s\n' "$*" >&2; exit "$rc"; }

usage() {
  cat <<'USAGE'
usage: diag_validate.sh [--dry-run|--run] [--boots K] [--reads N] [--stop-on-fault]
                        [--guard on|off] [--set-env KEY=VALUE]... [--run-stamp STAMP]
                        [--boot-timeout S] [--run-timeout S]

  --dry-run            print the exact diag_boot command per boot and write only the summary
                       skeleton (<run-stamp>.md/.json). Boots nothing.
  --run                (default) run the K boots and write the summary.
  --boots K            fresh engine boots (default 10, 1..100).
  --reads N            cold 323,200-byte reads per boot (default 4, 1..8). The harness must
                       accept the flag and map every read to a distinct cold corpus; a
                       rejected flag stops the run, it is never dropped.
  --stop-on-fault      end the run at the first faulting boot (default: keep going).
  --guard on|off       the harness's pointer-guard state (default off). Both the printed and the
                       executed command carry --guard <value>; the summary records it.
  --set-env KEY=VALUE  passed through to diag_boot.sh, repeatable; recorded in the summary.
  --run-stamp STAMP    summary/log stamp (default: now, YYYYmmdd-HHMMSS).
  --boot-timeout S     seconds for one boot (default 7200); on expiry no further boot starts.
                       The timeout TERMs the harness and, 120 s later, KILLs it (--kill-after).
  --run-timeout S      seconds for the whole run (default 43200); same rule. The last boot's
                       timeout is capped to the time remaining, so a run can overrun the
                       deadline by at most --kill-after (120 s) plus the harness's stop time.

Env: FAULT_VA_DIAG_ROOT (default bench/fault-va/out/diag), FAULT_VA_DIAG_BOOT (harness path),
FAULT_VA_BUSY_MARKER (fixture only: a file that forces "not quiet"), FAULT_VA_BOOT_TIMEOUT,
FAULT_VA_RUN_TIMEOUT.  --skip-quiet and FAULT_VA_BUSY_MARKER are refused on the live tree.
The runner never signals a process and never runs another lane's stop script.
USAGE
}

while (($#)); do
  case $1 in
    --dry-run) MODE=dry; shift ;;
    --run) MODE=run; shift ;;
    --boots)
      (($# >= 2)) || die 2 '--boots needs a count'
      BOOTS=$2; shift 2 ;;
    --reads)
      (($# >= 2)) || die 2 '--reads needs a count'
      READS=$2; shift 2 ;;
    --guard)
      (($# >= 2)) || die 2 '--guard needs on|off'
      GUARD=$2; shift 2 ;;
    --stop-on-fault) STOP_ON_FAULT=1; shift ;;
    --set-env)
      (($# >= 2)) || die 2 '--set-env needs KEY=VALUE'
      SETENV+=("$2"); shift 2 ;;
    --run-stamp)
      (($# >= 2)) || die 2 '--run-stamp needs a value'
      RUN_STAMP=$2; shift 2 ;;
    --boot-timeout)
      (($# >= 2)) || die 2 '--boot-timeout needs seconds'
      BOOT_TIMEOUT=$2; shift 2 ;;
    --run-timeout)
      (($# >= 2)) || die 2 '--run-timeout needs seconds'
      RUN_TIMEOUT=$2; shift 2 ;;
    --skip-quiet) SKIP_QUIET=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) printf 'unknown argument: %s\n' "$1" >&2; usage >&2; exit 2 ;;
  esac
done

if [[ ! $BOOTS =~ ^[1-9][0-9]*$ ]] || ((BOOTS > 100)); then
  die 2 "bad --boots $BOOTS (1..100)"
fi
[[ $READS =~ ^[1-8]$ ]] || die 2 "bad --reads $READS (1..8)"
[[ $RUN_STAMP =~ ^[A-Za-z0-9._-]+$ ]] || die 2 "bad --run-stamp $RUN_STAMP"
[[ $BOOT_TIMEOUT =~ ^[1-9][0-9]*$ ]] || die 2 "bad --boot-timeout $BOOT_TIMEOUT"
[[ $RUN_TIMEOUT =~ ^[1-9][0-9]*$ ]] || die 2 "bad --run-timeout $RUN_TIMEOUT"
[[ $GUARD == on || $GUARD == off ]] || die 2 "bad --guard $GUARD (on|off)"
[[ -f $DIAG_BOOT ]] || die 2 "diag harness not found: $DIAG_BOOT"
if ((SKIP_QUIET == 1)); then
  [[ $DIAG == "$LIVE_DIAG" ]] && die 2 "--skip-quiet is a fixture-only flag; the live tree must prove the box is quiet"
fi
if [[ -n $BUSY_MARKER ]]; then
  [[ $DIAG == "$LIVE_DIAG" ]] && die 2 "FAULT_VA_BUSY_MARKER is a fixture-only switch; it is refused on the live tree"
fi
for kv in "${SETENV[@]}"; do
  [[ $kv == *=* ]] || die 2 "--set-env $kv is not KEY=VALUE"
done
if ((${#SETENV[@]})); then
  say "env overrides (--set-env): ${SETENV[*]}"
fi

# ---------------------------------------------------------------- the seed table, before writes
# diag_boot.sh picks the corpus for read i from its seed_for() case.  Read that table (never
# run it) so a missing or duplicate seed is refused before the first boot: a MISSING corpus
# must never surface as a boot that died after a ten-minute model load.
seed_table() {
  sed -n '/^seed_for() {/,/^}/p' "$DIAG_BOOT" 2>/dev/null \
    | sed -n "s/^[[:space:]]*\([0-9][0-9]*\)) printf '\([0-9][0-9]*\)'.*/\1 \2/p"
}
declare -A SEED_OF=()
while read -r idx seed; do
  [[ -n $idx && -n $seed ]] && SEED_OF[$idx]=$seed
done < <(seed_table)
if ((${#SEED_OF[@]})); then
  for ((i = 1; i <= READS; i++)); do
    seed=${SEED_OF[$i]:-}
    [[ -n $seed ]] || die 2 "$DIAG_BOOT has no seed for read $i (--reads $READS); every read needs its own cold corpus, so the harness's seed_for() table must cover 1..$READS"
    for ((j = 1; j < i; j++)); do
      [[ ${SEED_OF[$j]:-} == "$seed" ]] \
        && die 2 "$DIAG_BOOT maps reads $j and $i to seed $seed; each read needs a distinct cold corpus"
    done
    [[ -f $CORPUS/alt58k-seed$seed.ctx323200.bin ]] \
      || die 2 "corpus missing: $CORPUS/alt58k-seed$seed.ctx323200.bin (build it with bench/fault-va/build_alt58k_corpus.py build --seeds $seed)"
  done
  say "corpora: reads 1..$READS -> seeds $(for ((i = 1; i <= READS; i++)); do printf '%s ' "${SEED_OF[$i]}"; done)"
else
  say "seed preflight: no seed_for() table in $DIAG_BOOT; each boot log is checked for distinct seeds"
fi

# ------------------------------------------------------------- box-quiet checks (read only)
# A strata-host --serve is found by EXACT argv identity in /proc, never by pgrep -f: the pattern
# would sit in this command line too (four incidents on this box).  The runner never signals.
host_serve_pids() {
  local d p a first base hit
  for d in /proc/[0-9]*; do
    [[ -d $d ]] || continue
    p=${d#/proc/}
    [[ $p == "$$" || $p == "$PPID" ]] && continue
    [[ -r $d/cmdline ]] || continue
    first=''
    hit=0
    while IFS= read -r -d '' a; do
      [[ -z $first ]] && first=$a
      [[ $a == '--serve' ]] && hit=1
    done < "$d/cmdline" 2>/dev/null
    [[ -n $first ]] || continue
    base=$(basename -- "$first")
    if [[ $base == strata-host && $hit == 1 ]]; then
      printf '%s %s\n' "$p" "$first"
    fi
  done
  return 0
}

port_listeners() {
  ss -H -ltn "sport = :$PORT" 2>/dev/null
}

QUIET_WHY=''
box_quiet() {
  local hosts socks
  QUIET_WHY=''
  if [[ -n $BUSY_MARKER && -e $BUSY_MARKER ]]; then
    QUIET_WHY="fixture busy marker $(cat "$BUSY_MARKER" 2>/dev/null)"
    return 1
  fi
  # --skip-quiet is the fixture-only switch (refused on the live tree): a stub never boots, so
  # the live box's port/process state is not this run's business.
  if ((SKIP_QUIET == 1)); then
    return 0
  fi
  hosts=$(host_serve_pids)
  socks=$(port_listeners)
  if [[ -n $hosts ]]; then
    QUIET_WHY="strata-host --serve is running: $(printf '%s' "$hosts" | tr '\n' ' ')"
    return 1
  fi
  if [[ -n $socks ]]; then
    QUIET_WHY="port $PORT is listening: $(printf '%s' "$socks" | tr '\n' ' ')"
    return 1
  fi
  return 0
}

print_busy_pids() {  # $1 the boot's run log (may be empty)
  local log=$1
  say "STOP: the box is not quiet: $QUIET_WHY"
  if [[ -n $log && -f $log ]]; then
    say "  pids recorded in that boot's run log ($log):"
    grep -a -E 'boot child pid [0-9]+|engine pid [0-9]+|(TERM|KILL) (server|engine|helper) [0-9]+' "$log" \
      2>/dev/null | tail -6 | sed 's/^/    /' || true
  fi
  say "  this runner signalled nothing. Stop the diagnostic pair through the harness's own"
  say "  stop mode when it has one; never pkill -f / pgrep -f (the pattern matches the caller)."
}

# ------------------------------------------------------------------------------------ dry run
print_boot_cmd() {  # $1 log path
  local log=$1
  local -a cmd=(timeout --kill-after=120 "$BOOT_TIMEOUT" bash "$DIAG_BOOT" --run --fresh --guard "$GUARD" --reads "$READS")
  local kv
  for kv in "${SETENV[@]}"; do cmd+=(--set-env "$kv"); done
  printf '+'; printf ' %q' "${cmd[@]}"
  printf ' > %q 2>&1\n' "$log"
}

dry_skeleton_md() {
  local md=$1 k stop
  if ((STOP_ON_FAULT)); then stop=on; else stop=off; fi
  {
    printf '# Diagnostic validation %s (DRY RUN)\n\n' "$RUN_STAMP"
    printf 'Nothing was booted. This is the summary skeleton for %d boot(s) x %d read(s).\n\n' "$BOOTS" "$READS"
    printf 'Stop-on-fault: %s. Guard: %s. Harness: %s\n\n' "$stop" "$GUARD" "$DIAG_BOOT"
    printf 'Engine overrides (--set-env): %s\n\n' "${SETENV[*]:-none}"
    printf '| boot | reads fired | faults | faulted read | address | read tps | max RSS MiB | min avail MiB | max swap MiB | max VRAM MiB |\n'
    printf '| ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | --- |\n'
    for ((k = 1; k <= BOOTS; k++)); do
      printf '| %d | - | - | - | - | - | - | - | - | - |\n' "$k"
    done
    printf '\nPooled: no reads were fired (dry run).\n'
  } > "$md"
}

dry_skeleton_json() {
  local json=$1 stop
  if ((STOP_ON_FAULT)); then stop=true; else stop=false; fi
  printf '{\n  "dry_run": true,\n  "run_stamp": "%s",\n  "harness": "%s",\n  "guard": "%s",\n  "env_overrides": "%s",\n  "boots_requested": %d,\n  "reads_requested": %d,\n  "stop_on_fault": %s,\n  "boots": [],\n  "pooled": null\n}\n' \
    "$RUN_STAMP" "$DIAG_BOOT" "$GUARD" "${SETENV[*]:-}" "$BOOTS" "$READS" "$stop" > "$json"
}

if [[ $MODE == dry ]]; then
  mkdir -p "$VALID"
  say "dry run: $BOOTS boot(s) x $READS read(s); commands only, no boot"
  if box_quiet; then
    say "  box quiet now (no strata-host --serve, port $PORT free)"
  else
    say "  box NOT quiet now: $QUIET_WHY"
    say "  a run would stop launching before boot 1, write the summary and print the pids"
  fi
  for ((k = 1; k <= BOOTS; k++)); do
    print_boot_cmd "$LOGS/validate-$RUN_STAMP-boot$k-$(date +%Y%m%d-%H%M%S).log"
  done
  dry_skeleton_md "$VALID/$RUN_STAMP.md"
  dry_skeleton_json "$VALID/$RUN_STAMP.json"
  say "wrote the summary skeleton: $VALID/$RUN_STAMP.md, $VALID/$RUN_STAMP.json"
  say "dry run: nothing was booted, no log or record was written"
  exit 0
fi

# ------------------------------------------------------------------- reporting helper, on disk
write_report_helper() {
  cat > "$HELPER" <<'PYHELPER'
#!/usr/bin/env python3
"""diag_validate_report.py - parse one boot's own files and write the validation summary.

Generated by bench/fault-va/diag_validate.sh and kept on disk so the live run and the fixture
parse and report through exactly the same code.

  parse   one boot: run log + preserved engine log + that boot's driver records -> event JSON
  report  every event -> <run-stamp>.md and .json (per-boot table, pooled rate with Wilson
          95 % interval, P(0 faults | 0.18) and P(0 faults | 0.10), read tps, memory,
          --set-env overrides, engine sha256 and guard state; a boot with lost evidence is
          UNKNOWN and counted as failed)
"""
import argparse
import glob
import json
import math
import os
import re

TS = re.compile(r"^\[[0-9]{2}:[0-9]{2}:[0-9]{2}\]\s?")
AFTER = re.compile(r"after read (\d+): guard lines (\d+), kernel fault lines (\d+) \(driver rc (-?\d+)\)")
READLINE = re.compile(r"read (\d+)/(\d+): seed (\d+)")
SUMMARY = re.compile(r"reads fired: (\d+); guard lines: (\d+); kernel fault lines: (\d+)")
KEPT = re.compile(r"engine log kept at (\S+)")
STAMP_IN_NAME = re.compile(r"(\d{8}-\d{6})\.engine\.log$")
FAULT = re.compile(r"Memory access fault|Page not present or supervisor privilege|GPU reset")
ADDR = re.compile(r"on address (0x[0-9a-fA-F]+)")
JUDGE = re.compile(
    r"prompt (\d+) tokens = (\d+) reused \+ (\d+)(?: of (\d+))? read in "
    r"(\d+) ms \(([\d.]+) tok/s\), (\d+) generated in (\d+) ms \(([\d.]+) tok/s\)")


def read_text(path):
    try:
        with open(path, "rb") as fh:
            return fh.read().replace(b"\0", b"").decode("utf-8", "replace")
    except OSError:
        return ""


def judge_in_window(rec):
    """(read_tps, prompt_tok, reused, why) from the record's own engine-log window."""
    try:
        start = rec["requests"][0]["elog_start"]
        end = rec["requests"][0]["elog_end"]
        if not (isinstance(start, int) and isinstance(end, int) and end > start):
            return None, None, None, "the record has no engine-log window"
        with open(rec["elog"], "rb") as fh:
            fh.seek(start)
            blob = fh.read(end - start)
    except (OSError, KeyError, IndexError, TypeError) as error:
        return None, None, None, "cannot read the record's engine-log window: %s" % error
    text = blob.replace(b"\0", b"").decode("utf-8", "replace")
    hits = JUDGE.findall(text)
    if not hits:
        return None, None, None, "no judge line in the record's engine-log window"
    return float(hits[0][5]), int(hits[0][0]), int(hits[0][1]), ""


def record_for(records_dir, index, stamp, since):
    """The newest cold<i> record for this boot.

    Selection is by NAME (cold<i>-<stamp>) first, then by FILE MTIME >= boot start - not by
    the record's own "ts" field, which the driver writes but no selector here uses.  A copied
    or touched record therefore cannot be attributed to a later boot.
    """
    patterns = []
    if stamp:
        patterns.append(os.path.join(records_dir, "*-cold%d-%s.json" % (index, stamp)))
    patterns.append(os.path.join(records_dir, "*-cold%d-*.json" % index))
    for pattern in patterns:
        best = None
        for path in glob.glob(pattern):
            try:
                mtime = os.path.getmtime(path)
            except OSError:
                continue
            if since and mtime < since - 2:
                continue
            if best is None or mtime > best[0]:
                best = (mtime, path)
        if best is not None:
            try:
                return json.load(open(best[1]))
            except (OSError, ValueError):
                return None
    return None


def cmd_parse(args):
    text = read_text(args.log)
    lines = [TS.sub("", line) for line in text.splitlines()]

    afters = {}
    readlines = {}
    summary = None
    kept = None
    for line in lines:
        m = AFTER.search(line)
        if m:
            afters[int(m.group(1))] = {
                "guard_lines": int(m.group(2)),
                "kernel_fault_lines": int(m.group(3)),
                "driver_rc": int(m.group(4)),
            }
            continue
        m = READLINE.search(line)
        if m:
            readlines[int(m.group(1))] = int(m.group(3))
            continue
        m = SUMMARY.search(line)
        if m:
            summary = {"reads_fired": int(m.group(1)), "guard_lines": int(m.group(2)),
                       "kernel_fault_lines": int(m.group(3))}
            continue
        m = KEPT.search(line)
        if m:
            kept = m.group(1)

    engine_log = kept or args.engine_log_fallback or ""
    engine_text = read_text(engine_log) if engine_log else ""
    engine_fault_lines = len(FAULT.findall(engine_text))

    lost_tail = summary is None
    if summary is not None:
        reads_fired = summary["reads_fired"]
    else:
        reads_fired = max(afters) if afters else len(readlines)

    # Count FAULTED READS, never fault lines: a GPU reset next to an access fault is two lines
    # for one read, and a line count would push the rate above 1 and feed a negative variance
    # into the Wilson square root.  The per-read deltas are exact.  Without them the engine-log
    # line count is clamped to the reads that fired.
    faulted_reads = []
    previous = 0
    for index in sorted(afters):
        current = afters[index]["kernel_fault_lines"]
        if current > previous:
            faulted_reads.append(index)
        previous = current
    if not afters:
        faulted_reads = list(range(1, min(engine_fault_lines, reads_fired) + 1))
    # A fault flushed by the harness's TERM lands after the last "after read i" line, so the
    # deltas never grow.  The engine log or the harness's own closing count still shows the
    # fault: attribute it to the read that was in flight and keep the boot FAULTED, not UNKNOWN.
    line_evidence = (summary["kernel_fault_lines"] if summary is not None else engine_fault_lines)
    if not faulted_reads and line_evidence > 0 and reads_fired > 0:
        candidate = max(afters) if afters else reads_fired
        faulted_reads = [candidate]
    faults = min(len(faulted_reads), reads_fired)
    faulted_read = faulted_reads[0] if faulted_reads else None

    fault_address = None
    for line in engine_text.splitlines():
        if FAULT.search(line):
            m = ADDR.search(line)
            if m:
                fault_address = m.group(1)
                break

    stamp = None
    if engine_log:
        m = STAMP_IN_NAME.search(engine_log)
        if m:
            stamp = m.group(1)

    reads = []
    mem_rows = []
    engine_shas = set()
    engine_exes = set()
    for index in range(1, reads_fired + 1):
        rec = record_for(args.records_dir, index, stamp, args.since_epoch)
        wall_s = None
        mem = {}
        read_tps = prompt_tok = reused = None
        tps_why = "no driver record for this read"
        if rec is not None:
            if rec.get("engine_sha256"):
                engine_shas.add(rec["engine_sha256"])
            if rec.get("engine_exe"):
                engine_exes.add(rec["engine_exe"])
            wall_s = rec.get("wall_s")
            if wall_s is None and rec.get("walls"):
                wall_s = sum(rec["walls"])
            mem = rec.get("mem") or {}
            read_tps, prompt_tok, reused, tps_why = judge_in_window(rec)
            if mem:
                mem_rows.append(mem)
        after = afters.get(index, {})
        reads.append({
            "index": index,
            "seed": readlines.get(index),
            "wall_s": wall_s,
            "driver_rc": after.get("driver_rc"),
            "read_tps": read_tps,
            "prompt_tok": prompt_tok,
            "reused": reused,
            "tps_note": tps_why,
            "faulted": index in faulted_reads,
        })

    # Lost evidence is never "clean".  A lost tail with no fallback log, or a harness exit 3
    # with no fault parsed, is UNKNOWN and counts as a failed boot.
    unknown_why = ""
    if lost_tail and not engine_log:
        unknown_why = "lost tail with no fallback engine log"
    elif lost_tail and not engine_text:
        unknown_why = "lost tail and the fallback engine log is empty or unreadable"
    elif args.rc == 3 and faults == 0:
        unknown_why = "harness exit 3 (fault) but no faulted read could be parsed"
    if unknown_why:
        status = "unknown"
    elif args.rc not in (0, 3):
        status = "harness_error"
    elif faults > 0:
        status = "faulted"
    else:
        status = "clean"

    mem_summary = {}
    rss = [m["max_rss_mib"] for m in mem_rows if isinstance(m.get("max_rss_mib"), (int, float))]
    avail = [m["min_avail_mib"] for m in mem_rows if isinstance(m.get("min_avail_mib"), (int, float))]
    swap = [m["max_swap_used_mib"] for m in mem_rows
            if isinstance(m.get("max_swap_used_mib"), (int, float))]
    if rss:
        mem_summary["max_rss_mib"] = max(rss)
    if avail:
        mem_summary["min_avail_mib"] = min(avail)
    if swap:
        mem_summary["max_swap_used_mib"] = max(swap)
    vram = {}
    for m in mem_rows:
        cards = m.get("max_vram_mib") or {}
        if isinstance(cards, dict):
            for card, value in cards.items():
                if isinstance(value, (int, float)):
                    vram[card] = max(vram.get(card, 0), value)
    if vram:
        mem_summary["max_vram_mib"] = vram

    boot_tps = [r["read_tps"] for r in reads if isinstance(r["read_tps"], (int, float))]

    event = {
        "boot": args.boot,
        "log": args.log,
        "harness_rc": args.rc,
        "status": status,
        "unknown_why": unknown_why,
        "engine_log": engine_log,
        "lost_tail": lost_tail,
        "reads_fired": reads_fired,
        "faults": faults,
        "faulted_reads": faulted_reads,
        "fault_lines": summary["kernel_fault_lines"] if summary else engine_fault_lines,
        "guard_lines": summary["guard_lines"] if summary else None,
        "faulted_read": faulted_read,
        "fault_address": fault_address,
        "seeds": [readlines.get(i) for i in range(1, reads_fired + 1)],
        "reads": reads,
        "read_tps_mean": (sum(boot_tps) / len(boot_tps)) if boot_tps else None,
        "mem": mem_summary,
        "engine_sha256": sorted(engine_shas),
        "engine_exe": sorted(engine_exes),
        "env_overrides": list(args.set_env or []),
        "guard": args.guard,
        "notes": [] if not lost_tail else [
            "no closing summary in the run log (a lost tail); reads and faults taken from the "
            "per-boot engine log %s" % (engine_log or "<none>")],
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(event, fh, indent=1, sort_keys=True)
        fh.write("\n")
    print("parsed boot %d: reads %d, faults %d, status %s, lost tail %s"
          % (args.boot, reads_fired, faults, status, lost_tail))
    return 0


def wilson(faults, reads, z=1.959963984540054):
    if reads == 0:
        return None, None, None
    p = min(max(faults / reads, 0.0), 1.0)
    denom = 1 + z * z / reads
    centre = (p + z * z / (2 * reads)) / denom
    half = z * math.sqrt(max(p * (1 - p) / reads + z * z / (4 * reads * reads), 0.0)) / denom
    return p, max(0.0, centre - half), min(1.0, centre + half)


def mean(values):
    values = [v for v in values if isinstance(v, (int, float))]
    return sum(values) / len(values) if values else None


def cmd_report(args):
    events = []
    missing = []
    for path in args.events:
        try:
            with open(path) as fh:
                events.append(json.load(fh))
        except (OSError, ValueError):
            missing.append(path)

    total_reads = sum(e["reads_fired"] for e in events)
    total_faults = sum(e["faults"] for e in events)
    rate, low, high = wilson(total_faults, total_reads)
    p018 = (1 - 0.18) ** total_reads
    p010 = (1 - 0.10) ** total_reads

    failed = [e for e in events if e["status"] in ("unknown", "harness_error")]
    tps = mean([e["read_tps_mean"] for e in events])
    rss = [e["mem"]["max_rss_mib"] for e in events if "max_rss_mib" in e["mem"]]
    avail = [e["mem"]["min_avail_mib"] for e in events if "min_avail_mib" in e["mem"]]
    swap = [e["mem"]["max_swap_used_mib"] for e in events if "max_swap_used_mib" in e["mem"]]
    vram = {}
    for e in events:
        for card, value in (e["mem"].get("max_vram_mib") or {}).items():
            vram[card] = max(vram.get(card, 0), value)
    engine_shas = sorted({s for e in events for s in e.get("engine_sha256") or []})
    engine_exes = sorted({s for e in events for s in e.get("engine_exe") or []})

    incomplete = (bool(args.incomplete) or bool(args.reason) or total_reads == 0
                  or bool(failed) or bool(missing))
    summary = {
        "dry_run": False,
        "complete": not incomplete,
        "incomplete_reasons": list(args.reason or []),
        "run_stamp": args.run_stamp,
        "harness": args.harness,
        "guard": args.guard,
        "env_overrides": list(args.set_env or []),
        "engine_sha256": engine_shas,
        "engine_exe": engine_exes,
        "boots_requested": args.boots,
        "reads_requested": args.reads,
        "stop_on_fault": bool(args.stop_on_fault),
        "boot_timeout_s": args.boot_timeout,
        "run_timeout_s": args.run_timeout,
        "kill_after_s": 120,
        "boots": events,
        "missing_event_files": missing,
        "failed_boots": [
            {"boot": e["boot"], "status": e["status"],
             "why": e["unknown_why"] or "harness exit %d" % e["harness_rc"]}
            for e in failed],
        "pooled": {
            "boots_run": len(events),
            "failed_boots": len(failed),
            "reads": total_reads,
            "faults": total_faults,
            "rate": rate,
            "wilson95": [low, high],
            "p_zero_at_rate_0.18": p018,
            "p_zero_at_rate_0.10": p010,
            "read_tps_mean": tps,
            "max_rss_mib": max(rss) if rss else None,
            "min_avail_mib": min(avail) if avail else None,
            "max_swap_used_mib": max(swap) if swap else None,
            "max_vram_mib": vram or None,
        },
        "assumptions": [
            "Reads are treated as independent draws at one per-read rate. The measured rate "
            "rises with a read's position in its boot, so the pooled interval and the two "
            "probabilities below are approximations, not a per-position model.",
            "Faults are FAULTED READS, never fault lines: the per-read 'after read i' deltas "
            "are used, and a kernel reset line next to an access fault cannot push the rate "
            "above 1.",
            "Driver records are selected by the cold<i>-<stamp> name and FILE MTIME >= the "
            "boot's start, not by the record's own ts field, so a copied or touched record "
            "cannot be attributed to a later boot.",
            "A boot with lost evidence (a lost tail and no fallback engine log, or harness "
            "exit 3 with no fault parsed) is UNKNOWN, counted as a failed boot, never clean.",
            "Distinct seeds make different corpora, but the generator's body is drawn from "
            "random.Random(seed) with one draw order: same-ctx corpora share most body bytes "
            "and differ in the head tag and the tail, so 'distinct seed' is not 'entirely "
            "different content'.",
        ],
    }

    md = []
    md.append("# Diagnostic validation %s" % args.run_stamp)
    md.append("")
    md.append("**%s.** %d boot(s) requested x %d read(s); %d boot(s) ran, %d read(s) fired, "
              "%d failed/unknown boot(s)."
              % ("INCOMPLETE" if incomplete else "COMPLETE", args.boots, args.reads,
                 len(events), total_reads, len(failed)))
    md.append("")
    md.append("- Guard: %s (%s)" % (
        args.guard, "STRATA_PTR_GUARD is not set" if args.guard == "off"
        else "STRATA_PTR_GUARD=1 in the engine environment"))
    md.append("- --set-env overrides: %s" % (", ".join(args.set_env) if args.set_env else "none"))
    md.append("- Engine sha256 (from the records): %s"
              % (", ".join(engine_shas) if engine_shas else "- (no record carried engine_sha256)"))
    md.append("- Engine exe (from the records): %s" % (", ".join(engine_exes) if engine_exes else "-"))
    md.append("- Harness: %s" % args.harness)
    md.append("- Bounds: --boot-timeout %ds (TERM, then KILL after 120 s); --run-timeout %ds. "
              "The last boot's timeout is capped to the time remaining, so an overrun is at "
              "most the 120 s kill-after plus the harness's own stop time."
              % (args.boot_timeout, args.run_timeout))
    if args.reason:
        md.append("- Incomplete because: %s" % "; ".join(args.reason))
    if missing:
        md.append("- Event files missing or unreadable (recorded as NOTHING, never clean): %s"
                  % ", ".join(missing))
    md.append("")
    if failed:
        md.append("## Failed boots (never clean)")
        md.append("")
        for e in failed:
            md.append("- boot %d: %s - %s" % (e["boot"], e["status"],
                                              e["unknown_why"] or "harness exit %d" % e["harness_rc"]))
        md.append("")
    md.append("## Verdict")
    md.append("")
    if incomplete:
        md.append("- **INCOMPLETE** - see the reasons above; the pooled figures cover only the "
                  "evidence that survived.")
    elif failed:
        md.append("- **FAILED** - %d boot(s) had lost evidence or a harness error." % len(failed))
    elif total_faults == 0:
        guard_text = ("guard on, STRATA_PTR_GUARD=1" if args.guard == "on"
                      else "guard off")
        md.append("- **No fault observed** in %d cold read(s) (%s)."
                  % (total_reads, guard_text))
    else:
        md.append("- **%d fault(s)** in %d cold read(s)." % (total_faults, total_reads))
    md.append("")
    md.append("| boot | reads fired | faults | faulted read | address | status | read tps | "
              "max RSS MiB | min avail MiB | max swap MiB | max VRAM MiB |")
    md.append("| ---: | ---: | ---: | ---: | --- | --- | ---: | ---: | ---: | ---: | --- |")
    for e in events:
        mem = e["mem"]
        cards = mem.get("max_vram_mib") or {}
        card_text = ", ".join("%s %d" % (k, v) for k, v in sorted(cards.items())) or "-"
        md.append("| %d | %d | %d | %s | %s | %s | %s | %s | %s | %s | %s |" % (
            e["boot"], e["reads_fired"], e["faults"],
            "-" if e["faulted_read"] is None else e["faulted_read"],
            e["fault_address"] or "-", e["status"],
            "-" if e["read_tps_mean"] is None else "%.1f" % e["read_tps_mean"],
            mem.get("max_rss_mib", "-"), mem.get("min_avail_mib", "-"),
            mem.get("max_swap_used_mib", "-"), card_text))
    md.append("")
    md.append("## Pooled")
    md.append("")
    if total_reads:
        md.append("- Faults / reads: **%d / %d** (%.2f %%)" % (total_faults, total_reads, 100 * rate))
        md.append("- Wilson 95 %% interval: **%.2f %% .. %.2f %%**" % (100 * low, 100 * high))
        md.append("- P(zero faults in %d reads | per-read rate 0.18) = 0.82^%d = **%.4f (%.2f %%)**"
                  % (total_reads, total_reads, p018, 100 * p018))
        md.append("- P(zero faults in %d reads | per-read rate 0.10) = 0.90^%d = **%.4f (%.2f %%)**"
                  % (total_reads, total_reads, p010, 100 * p010))
    else:
        md.append("- No reads were fired: no rate, no interval, no probability.")
    md.append("- Assumption: reads are independent at one per-read rate, although the measured "
              "rate rises with a read's position in its boot; the interval and both "
              "probabilities are approximations.")
    md.append("")
    md.append("## Speed and memory, beside the fault counts")
    md.append("")
    md.append("- Read tps (pooled mean of the per-boot means): %s"
              % ("- (no judge line)" if tps is None else "%.1f tok/s" % tps))
    md.append("- max_rss_mib: %s; min_avail_mib: %s; max_swap_used_mib: %s"
              % (max(rss) if rss else "-", min(avail) if avail else "-", max(swap) if swap else "-"))
    if vram:
        md.append("- max VRAM per card: %s"
                  % ", ".join("%s %d MiB" % (k, v) for k, v in sorted(vram.items())))
    else:
        md.append("- max VRAM per card: - (no record carried max_vram_mib)")
    md.append("")
    lost = [e["boot"] for e in events if e["lost_tail"]]
    if lost:
        md.append("Lost tails (no closing summary; result from the per-boot engine log): %s"
                  % ", ".join("boot %d" % b for b in lost))
        md.append("")
    per_read = []
    for e in events:
        for r in e["reads"]:
            per_read.append("| %d | %d | %s | %s | %s | %s | %s |" % (
                e["boot"], r["index"], r["seed"] if r["seed"] is not None else "-",
                "-" if r["wall_s"] is None else "%.1f" % r["wall_s"],
                r["driver_rc"] if r["driver_rc"] is not None else "-",
                "-" if r["read_tps"] is None else "%.1f" % r["read_tps"],
                "yes" if r.get("faulted") else "no"))
    if per_read:
        md.append("## Per read")
        md.append("")
        md.append("| boot | read | seed | wall s | driver rc | read tps | faulted |")
        md.append("| ---: | ---: | ---: | ---: | ---: | ---: | --- |")
        md.extend(per_read)
        md.append("")

    with open(args.md, "w") as fh:
        fh.write("\n".join(md).rstrip("\n") + "\n")
    with open(args.json, "w") as fh:
        json.dump(summary, fh, indent=1, sort_keys=True)
        fh.write("\n")
    print("pooled: %d faults / %d reads (%.4f), Wilson 95%% [%.4f, %.4f], "
          "P0@0.18=%.6f, P0@0.10=%.6f, failed boots %d, complete %s"
          % (total_faults, total_reads, rate if rate is not None else 0.0,
             low if low is not None else 0.0, high if high is not None else 0.0, p018, p010,
             len(failed), not incomplete))
    print("wrote %s and %s" % (args.md, args.json))
    return 0 if (not incomplete and not failed) else 1


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("parse")
    p.add_argument("--log", required=True)
    p.add_argument("--records-dir", required=True)
    p.add_argument("--boot", type=int, required=True)
    p.add_argument("--reads", type=int, required=True)
    p.add_argument("--rc", type=int, required=True)
    p.add_argument("--since-epoch", type=float, default=0.0)
    p.add_argument("--engine-log-fallback", default="")
    p.add_argument("--set-env", action="append", default=[])
    p.add_argument("--guard", default="off")
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_parse)
    q = sub.add_parser("report")
    q.add_argument("--run-stamp", required=True)
    q.add_argument("--boots", type=int, required=True)
    q.add_argument("--reads", type=int, required=True)
    q.add_argument("--stop-on-fault", type=int, default=0)
    q.add_argument("--harness", default="")
    q.add_argument("--guard", default="off")
    q.add_argument("--set-env", action="append", default=[])
    q.add_argument("--boot-timeout", type=int, default=0)
    q.add_argument("--run-timeout", type=int, default=0)
    q.add_argument("--incomplete", type=int, default=0)
    q.add_argument("--reason", action="append", default=[])
    q.add_argument("--events", nargs="*", default=[])
    q.add_argument("--md", required=True)
    q.add_argument("--json", required=True)
    q.set_defaults(func=cmd_report)
    args = ap.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
PYHELPER
  chmod +x "$HELPER"
}

# --------------------------------------------------------------------------------- the run
mkdir -p "$LOGS" "$RECORDS" "$VALID" "$VALID/events"
write_report_helper || die 1 "could not write $HELPER"

newest_engine_log_since() {  # $1 marker file touched before the boot; prints one path or nothing
  find "$LOGS" -maxdepth 1 -name 'ptrguard-*.engine.log' -newer "$1" -printf '%T@ %p\n' 2>/dev/null \
    | sort -n | tail -1 | sed 's/^[^ ]* //'
}

EVENTS=()
REASONS=()
FINALIZED=0
HARNESS_ERROR=0
FAULTED=0
BOOTED=0
STOPPED_ON_FAULT=0
LAST_LOG=''
RUN_DEADLINE=$(( $(date +%s) + RUN_TIMEOUT ))

REPORT_VERDICT_RC=0
write_report() {  # $1 = incomplete flag (0/1); returns 0 only when the summary files exist
  local incomplete=$1 kv reason
  local -a args=(report --run-stamp "$RUN_STAMP" --boots "$BOOTS" --reads "$READS"
    --stop-on-fault "$STOP_ON_FAULT" --harness "$DIAG_BOOT" --guard "$GUARD"
    --boot-timeout "$BOOT_TIMEOUT" --run-timeout "$RUN_TIMEOUT" --incomplete "$incomplete")
  for kv in "${SETENV[@]}"; do args+=(--set-env "$kv"); done
  for reason in "${REASONS[@]}"; do args+=(--reason "$reason"); done
  args+=(--events "${EVENTS[@]}" --md "$VALID/$RUN_STAMP.md" --json "$VALID/$RUN_STAMP.json")
  "$PY" "$HELPER" "${args[@]}"
  REPORT_VERDICT_RC=$?
  [[ -s $VALID/$RUN_STAMP.md && -s $VALID/$RUN_STAMP.json ]]
}

# shellcheck disable=SC2329  # invoked by the EXIT/INT/TERM traps below
finalize() {
  local rc=$?
  trap - EXIT INT TERM
  if ((FINALIZED == 0)); then
    FINALIZED=1
    REASONS+=("the run exited early (status $rc) before its summary was written")
    write_report 1 >/dev/null 2>&1 || true
    printf '[%s] INCOMPLETE summary written on exit: %s\n' "$(date +%H:%M:%S)" \
      "$VALID/$RUN_STAMP.md" >&2
  fi
  exit "$rc"
}
trap finalize EXIT
trap 'REASONS+=("interrupted by SIGINT"); exit 130' INT
trap 'REASONS+=("interrupted by SIGTERM"); exit 143' TERM

for ((k = 1; k <= BOOTS; k++)); do
  if ! box_quiet; then
    REASONS+=("before boot $k the box was not quiet: $QUIET_WHY")
    break
  fi
  if (( $(date +%s) >= RUN_DEADLINE )); then
    REASONS+=("whole-run timeout: --run-timeout ${RUN_TIMEOUT}s expired before boot $k")
    break
  fi
  bstamp=$(date +%Y%m%d-%H%M%S)
  log=$LOGS/validate-$RUN_STAMP-boot$k-$bstamp.log
  marker=$VALID/events/boot$k.start
  : > "$marker"
  boot_start=$(date +%s)

  # The run deadline bounds the last launch too: a boot never gets more time than is left,
  # so the run can overrun --run-timeout only by --kill-after plus the harness's stop time.
  boot_eff=$BOOT_TIMEOUT
  remaining=$((RUN_DEADLINE - $(date +%s)))
  ((remaining < boot_eff)) && boot_eff=$remaining
  ((boot_eff < 1)) && boot_eff=1
  local_cmd=(timeout --kill-after=120 "$boot_eff" bash "$DIAG_BOOT" --run --fresh --guard "$GUARD" --reads "$READS")
  kv=''
  for kv in "${SETENV[@]}"; do local_cmd+=(--set-env "$kv"); done
  say "boot $k/$BOOTS: $(printf '%q ' "${local_cmd[@]}")"
  printf 'log: %s\n' "$log"
  "${local_cmd[@]}" > "$log" 2>&1
  rc=$?
  BOOTED=$((BOOTED + 1))
  LAST_LOG=$log
  say "  harness exit $rc (log $log)"

  timed_out=0
  if ((rc == 124 || rc == 137)); then
    timed_out=1
    HARNESS_ERROR=1
  fi
  if ((rc == 2)); then
    grep -a -E 'unknown argument|bad --|needs |REFUSING' "$log" | tail -3 | sed 's/^/  /' || true
    REASONS+=("diag_boot.sh rejected the run flags (exit 2); see $log")
    die 2 "diag_boot.sh rejected the run flags (exit 2). The run is stopped: a flag is never dropped. See $log"
  fi
  if ((rc == 4)); then
    say "  the harness reports an arming failure (exit 4) although --guard $GUARD was requested; see $log"
  fi
  if ((rc != 0 && rc != 3)); then
    HARNESS_ERROR=1
  fi

  fallback=$(newest_engine_log_since "$marker")
  event=$VALID/events/boot$k.json
  parse_args=(parse --log "$log" --records-dir "$RECORDS" --boot "$k"
    --reads "$READS" --rc "$rc" --since-epoch "$boot_start"
    --engine-log-fallback "$fallback" --guard "$GUARD" --out "$event")
  for kv in "${SETENV[@]}"; do parse_args+=(--set-env "$kv"); done
  if ! "$PY" "$HELPER" "${parse_args[@]}"; then
    HARNESS_ERROR=1
    say "  WARNING: could not parse boot $k's files; the summary records what it can"
  fi
  EVENTS+=("$event")

  # Per-boot distinctness of the corpora actually used (diag_boot names the seed per read).
  seeds=$(sed -n 's/.*read [0-9]*\/[0-9]*: seed \([0-9][0-9]*\).*/\1/p' "$log" | sort -u | wc -l)
  reads_seen=$(sed -n 's/.*read \([0-9]*\)\/[0-9]*: seed .*/\1/p' "$log" | sort -un | wc -l)
  if ((reads_seen > 0 && seeds != reads_seen)); then
    say "  WARNING: boot $k fired $reads_seen read(s) on only $seeds distinct seed(s); positions 1..$reads_seen must each be cold"
  fi

  faults=$(sed -n 's/.*kernel fault lines: \([0-9][0-9]*\).*/\1/p' "$log" | tail -1)
  if [[ -z ${faults:-} && -n $fallback ]]; then
    faults=$(tr -d '\000' < "$fallback" 2>/dev/null | grep -a -c -E 'Memory access fault|Page not present or supervisor privilege|GPU reset')
    faults=${faults:-0}
  fi
  reads_done=$(sed -n 's/.*reads fired: \([0-9][0-9]*\).*/\1/p' "$log" | tail -1)
  if [[ -z $reads_done ]]; then reads_done='?'; fi
  say "  boot $k result: reads $reads_done, kernel fault lines ${faults:-?}"
  if [[ ${faults:-0} =~ ^[0-9]+$ ]] && ((faults > 0)); then
    FAULTED=$((FAULTED + 1))
  fi

  if ((timed_out == 1)); then
    REASONS+=("boot $k exceeded --boot-timeout ${BOOT_TIMEOUT}s; no further boot was launched")
    say "boot $k timed out; no further boot will be launched"
    break
  fi
  if ((HARNESS_ERROR == 1)); then
    REASONS+=("boot $k did not complete cleanly (harness exit $rc); no further boot was launched")
    say "boot $k did not complete cleanly; writing the partial summary and stopping"
    break
  fi
  if ! box_quiet; then
    REASONS+=("after boot $k the box was not quiet: $QUIET_WHY")
    say "boot $k left the box busy; no further boot will be launched"
    break
  fi
  if [[ ${faults:-0} =~ ^[0-9]+$ ]] && ((faults > 0 && STOP_ON_FAULT == 1)); then
    STOPPED_ON_FAULT=1
    say "--stop-on-fault: boot $k faulted; ending the run (this is the intended, complete ending)"
    break
  fi
done

# The summary goes to disk BEFORE the final quiet check can abort anything: a busy port at the
# end must never cost a multi-hour run its figures.  The EXIT trap covers every other exit path.
INCOMPLETE=0
if ((${#REASONS[@]} > 0)); then
  INCOMPLETE=1
elif ((BOOTED < BOOTS && !(STOP_ON_FAULT == 1 && STOPPED_ON_FAULT == 1))); then
  INCOMPLETE=1
fi
report_rc=0
say "writing the summary"
if write_report "$INCOMPLETE"; then
  FINALIZED=1
else
  say "  WARNING: the report helper did not write the summary; the EXIT trap will retry once"
fi
report_rc=$REPORT_VERDICT_RC
say "booted $BOOTED boot(s), $FAULTED faulted, summary: $VALID/$RUN_STAMP.md"
if [[ -s $VALID/$RUN_STAMP.json ]]; then
  complete=$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["complete"])' "$VALID/$RUN_STAMP.json" 2>/dev/null || echo unknown)
  say "  complete: $complete"
fi

if ! box_quiet; then
  print_busy_pids "$LAST_LOG"
  die 1 "the box is not quiet after the run: $QUIET_WHY. The summary is already written; stop the pair yourself (this runner signals nothing)"
fi

if ((report_rc != 0)); then
  die 1 "the summary is written but the run is incomplete or a boot failed; see $VALID/$RUN_STAMP.md"
fi
if ((FAULTED > 0 && STOP_ON_FAULT == 1)); then
  exit 3
fi
exit 0
