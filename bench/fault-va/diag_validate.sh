#!/usr/bin/env bash
# diag_validate.sh - run K fresh diagnostic boots and pool their cold-read fault counts.
#
# Why: a GPU fault hits cold 58k reads about 18 % of the time (10 in 55 over all boots).
# One clean 4-read boot proves nothing (four clean reads happen by chance ~45 % of the time);
# the target is ~30 cold reads over ~10 boots, which is a 0.24 % chance of a clean run if the
# fault is still there at 0.18. This runner does that by hand-free, boot after boot:
#
#   for boot 1..K
#     bash bench/fault-va/diag_boot.sh --run --fresh --guard off --reads N [--set-env K=V ...]
#       output -> out/diag/logs/validate-<run-stamp>-boot<k>-<stamp>.log
#     take the result from THAT boot's files only:
#       the run log's "after read i" and "reads fired" lines,
#       the preserved engine log named by its "engine log kept at" line,
#       the driver records under out/diag/records/ whose ts falls inside the boot.
#       No closing summary (a lost tail) -> fall back to the per-key engine log and say so.
#     record reads fired, kernel fault lines, the faulted read and its address, each read's
#     wall time and driver rc, read tps from the record's judge line, and the memory fields
#     (max_rss_mib, min_avail_mib, max_swap_used_mib, per-card max_vram_mib) when present.
#     before the next boot: no strata-host --serve and port 8009 not listening; if not quiet,
#       run bench/ab-v0210/rpcprof/port_ab_stop.sh once, wait, and abort if still not quiet.
#
# The caller's environment is passed through unchanged (PREREQ0_WAIVE_NONENGINE included).
# Never a kill by pattern: pkill -f / pgrep -f match this command line on this box.
#
# Summary: out/diag/validation/<run-stamp>.md and .json - per-boot table, pooled faults/reads
# with a Wilson 95 % interval, P(0 faults | p=0.18) and P(0 faults | p=0.10) with the
# independence caveat, and read tps / memory beside the fault counts.
#
# Modes: --dry-run prints the exact command per boot and writes only the summary skeleton.
#        --run performs the boots.
# Exit: 0 cleaned run, 1 the box stayed busy or a boot failed, 2 usage or the harness rejected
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
STOP_SH=${FAULT_VA_STOP_SH:-$ROOT/bench/ab-v0210/rpcprof/port_ab_stop.sh}
CORPUS=$HERE/out/corpus
PY=$ROOT/.venv/bin/python
HELPER=$VALID/diag_validate_report.py
PORT=8009
STOP_KEY=${FAULT_VA_STOP_KEY:-W8-A-pp-r0}
QUIET_WAIT=${FAULT_VA_QUIET_WAIT:-40}

BOOTS=10
READS=4
MODE=run
STOP_ON_FAULT=0
SKIP_QUIET=0
RUN_STAMP=$(date +%Y%m%d-%H%M%S)
SETENV=()

say() { printf '[%s] %s\n' "$(date +%H:%M:%S)" "$*"; }
die() { local rc=$1; shift; printf 'REFUSING: %s\n' "$*" >&2; exit "$rc"; }
show_cmd() { printf '+'; printf ' %q' "$@"; printf '\n'; }

usage() {
  cat <<'USAGE'
usage: diag_validate.sh [--dry-run|--run] [--boots K] [--reads N] [--stop-on-fault]
                        [--set-env KEY=VALUE]... [--run-stamp STAMP]

  --dry-run            print the exact diag_boot command per boot and write only the summary
                       skeleton (<run-stamp>.md/.json). Boots nothing.
  --run                (default) run the K boots and write the full summary.
  --boots K            fresh engine boots (default 10, 1..100).
  --reads N            cold 323,200-byte reads per boot (default 4, 1..8). The harness must
                       accept the flag and map every read to a distinct cold corpus; a
                       rejected flag stops the run, it is never dropped.
  --stop-on-fault      end the run at the first faulting boot (default: keep going).
  --set-env KEY=VALUE  passed through to diag_boot.sh, repeatable.
  --run-stamp STAMP    summary/log stamp (default: now, YYYYmmdd-HHMMSS).

Env: FAULT_VA_DIAG_ROOT (default bench/fault-va/out/diag), FAULT_VA_DIAG_BOOT (harness path,
default bench/fault-va/diag_boot.sh), FAULT_VA_STOP_KEY (default W8-A-pp-r0),
FAULT_VA_STOP_SH (stop-script path), FAULT_VA_QUIET_WAIT (seconds to wait for quiet, 40).
--skip-quiet exists only for a fixture root (FAULT_VA_DIAG_ROOT set to a non-live tree) and
refuses on the live tree.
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
    --stop-on-fault) STOP_ON_FAULT=1; shift ;;
    --set-env)
      (($# >= 2)) || die 2 '--set-env needs KEY=VALUE'
      SETENV+=("$2"); shift 2 ;;
    --run-stamp)
      (($# >= 2)) || die 2 '--run-stamp needs a value'
      RUN_STAMP=$2; shift 2 ;;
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
[[ -f $DIAG_BOOT ]] || die 2 "diag harness not found: $DIAG_BOOT"
if ((SKIP_QUIET == 1)); then
  [[ $DIAG == "$LIVE_DIAG" ]] && die 2 "--skip-quiet is a fixture-only flag; the live tree must prove the box is quiet"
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

# ------------------------------------------------------------- box-quiet checks (never a sweep)
# A strata-host --serve is found by EXACT argv identity in /proc, never by pgrep -f: the pattern
# would sit in this command line too (four incidents on this box).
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
  hosts=$(host_serve_pids)
  socks=$(port_listeners)
  QUIET_WHY=''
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

stop_cmd_args() {
  # W8-A-pp-r0 -> WINDOW ARM BOOT REP (port_ab_stop.sh's four positional arguments)
  local key=$1 win arm boot rep
  IFS=- read -r win arm boot rep <<< "$key"
  [[ -n ${win:-} && -n ${arm:-} && -n ${boot:-} && -n ${rep:-} ]] \
    || die 2 "FAULT_VA_STOP_KEY '$key' is not WINDOW-ARM-BOOT-rREP (port_ab_stop.sh's arguments)"
  printf '%s\n%s\n%s\n%s\n' "$win" "$arm" "$boot" "${rep#r}"
}

ensure_quiet() {
  local why=$1 i a
  box_quiet && return 0
  if ((SKIP_QUIET == 1)); then
    say "quiet check skipped (fixture root) although: $QUIET_WHY"
    return 0
  fi
  say "$why: box is NOT quiet - $QUIET_WHY"
  local -a sargs=()
  while IFS= read -r a; do sargs+=("$a"); done < <(stop_cmd_args "$STOP_KEY")
  say "running the on-disk stop script once: $STOP_SH ${sargs[*]}"
  show_cmd bash "$STOP_SH" "${sargs[@]}"
  bash "$STOP_SH" "${sargs[@]}" 2>&1 | sed 's/^/  /' || true
  for ((i = 0; i < QUIET_WAIT; i++)); do
    box_quiet && { say "quiet after $((i + 1))s"; return 0; }
    sleep 1
  done
  die 1 "the box is still not quiet after ${QUIET_WAIT}s: $QUIET_WHY. Stop the pair by hand (never pkill -f) before a validation run"
}

# ------------------------------------------------------------------------------------ dry run
print_boot_cmd() {  # $1 boot index, $2 log path
  local log=$2
  local -a cmd=(bash "$DIAG_BOOT" --run --fresh --guard off --reads "$READS")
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
    printf 'Stop-on-fault: %s. Harness: %s\n\n' "$stop" "$DIAG_BOOT"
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
  printf '{\n  "dry_run": true,\n  "run_stamp": "%s",\n  "harness": "%s",\n  "boots_requested": %d,\n  "reads_requested": %d,\n  "stop_on_fault": %s,\n  "boots": [],\n  "pooled": null\n}\n' \
    "$RUN_STAMP" "$DIAG_BOOT" "$BOOTS" "$READS" "$stop" > "$json"
}

if [[ $MODE == dry ]]; then
  mkdir -p "$VALID"
  say "dry run: $BOOTS boot(s) x $READS read(s); commands only, no boot"
  if box_quiet; then
    say "  box quiet now (no strata-host --serve, port $PORT free)"
  else
    say "  box NOT quiet now: $QUIET_WHY"
    if ((SKIP_QUIET == 0)); then
      sargs=()
      while IFS= read -r a; do sargs+=("$a"); done < <(stop_cmd_args "$STOP_KEY")
      show_cmd bash "$STOP_SH" "${sargs[@]}"
      printf '  (run once before boot 1 when the box is not quiet, then wait up to %ss)\n' "$QUIET_WAIT"
    fi
  fi
  for ((k = 1; k <= BOOTS; k++)); do
    print_boot_cmd "$k" "$LOGS/validate-$RUN_STAMP-boot$k-$(date +%Y%m%d-%H%M%S).log"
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
          95 % interval, P(0 faults | 0.18) and P(0 faults | 0.10), read tps and memory)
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
    engine_faults = len(FAULT.findall(engine_text))

    lost_tail = summary is None
    if summary is not None:
        reads_fired = summary["reads_fired"]
        fault_lines = summary["kernel_fault_lines"]
    else:
        reads_fired = max(afters) if afters else len(readlines)
        fault_lines = engine_faults

    # Which read faulted: the first "after read i" whose cumulative fault count grew.
    faulted_read = None
    previous = 0
    for index in sorted(afters):
        current = afters[index]["kernel_fault_lines"]
        if current > previous and current > 0:
            faulted_read = index
            break
        previous = current
    if faulted_read is None and fault_lines > 0 and afters:
        last = max(afters)
        if afters[last]["kernel_fault_lines"] > 0:
            faulted_read = last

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
    for index in range(1, reads_fired + 1):
        rec = record_for(args.records_dir, index, stamp, args.since_epoch)
        wall_s = None
        mem = {}
        read_tps = prompt_tok = reused = None
        tps_why = "no driver record for this read"
        if rec is not None:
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
        })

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

    event = {
        "boot": args.boot,
        "log": args.log,
        "harness_rc": args.rc,
        "engine_log": engine_log,
        "lost_tail": lost_tail,
        "reads_fired": reads_fired,
        "fault_lines": fault_lines,
        "guard_lines": summary["guard_lines"] if summary else None,
        "faulted_read": faulted_read,
        "fault_address": fault_address,
        "seeds": [readlines.get(i) for i in range(1, reads_fired + 1)],
        "reads": reads,
        "mem": mem_summary,
        "notes": [] if not lost_tail else [
            "no closing summary in the run log (a lost tail); reads and faults taken from the "
            "per-boot engine log %s" % (engine_log or "<none>")],
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(event, fh, indent=1, sort_keys=True)
        fh.write("\n")
    print("parsed boot %d: reads %d, faults %d, lost tail %s"
          % (args.boot, reads_fired, fault_lines, lost_tail))
    return 0


def wilson(faults, reads, z=1.959963984540054):
    if reads == 0:
        return None, None, None
    p = faults / reads
    denom = 1 + z * z / reads
    centre = (p + z * z / (2 * reads)) / denom
    half = z * math.sqrt(p * (1 - p) / reads + z * z / (4 * reads * reads)) / denom
    return p, max(0.0, centre - half), min(1.0, centre + half)


def mean(values):
    values = [v for v in values if isinstance(v, (int, float))]
    return sum(values) / len(values) if values else None


def cmd_report(args):
    events = []
    for path in args.events:
        with open(path) as fh:
            events.append(json.load(fh))

    total_reads = sum(e["reads_fired"] for e in events)
    total_faults = sum(e["fault_lines"] for e in events)
    rate, low, high = wilson(total_faults, total_reads)
    p018 = (1 - 0.18) ** total_reads
    p010 = (1 - 0.10) ** total_reads

    tps = mean([r["read_tps"] for e in events for r in e["reads"]])
    rss = [e["mem"]["max_rss_mib"] for e in events if "max_rss_mib" in e["mem"]]
    avail = [e["mem"]["min_avail_mib"] for e in events if "min_avail_mib" in e["mem"]]
    swap = [e["mem"]["max_swap_used_mib"] for e in events if "max_swap_used_mib" in e["mem"]]
    vram = {}
    for e in events:
        for card, value in (e["mem"].get("max_vram_mib") or {}).items():
            vram[card] = max(vram.get(card, 0), value)

    harness_errors = [e["boot"] for e in events if e["harness_rc"] not in (0, 3)]

    summary = {
        "dry_run": False,
        "run_stamp": args.run_stamp,
        "boots_requested": args.boots,
        "reads_requested": args.reads,
        "stop_on_fault": bool(args.stop_on_fault),
        "boots": events,
        "pooled": {
            "boots_run": len(events),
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
            "harness_error_boots": harness_errors,
        },
        "assumptions": [
            "Reads are treated as independent draws at one per-read rate. The measured rate "
            "rises with a read's position in its boot, so the pooled interval and the two "
            "probabilities below are approximations, not a per-position model.",
            "A fault's read is the first 'after read i' line whose cumulative kernel fault "
            "count grew; a lost-tail boot takes its counts from its per-key engine log.",
        ],
    }

    md = []
    md.append("# Diagnostic validation %s" % args.run_stamp)
    md.append("")
    md.append("%d boot(s) requested x %d read(s); %d boot(s) ran, %d read(s) fired. "
              "Stop-on-fault: %s." % (args.boots, args.reads, len(events), total_reads,
                                      "on" if args.stop_on_fault else "off"))
    md.append("")
    md.append("| boot | reads fired | faults | faulted read | address | harness rc | lost tail | "
              "read tps | max RSS MiB | min avail MiB | max swap MiB | max VRAM MiB |")
    md.append("| ---: | ---: | ---: | ---: | --- | ---: | --- | ---: | ---: | ---: | ---: | --- |")
    for e in events:
        mem = e["mem"]
        cards = mem.get("max_vram_mib") or {}
        card_text = ", ".join("%s %d" % (k, v) for k, v in sorted(cards.items())) or "-"
        md.append("| %d | %d | %d | %s | %s | %d | %s | %s | %s | %s | %s | %s |" % (
            e["boot"], e["reads_fired"], e["fault_lines"],
            "-" if e["faulted_read"] is None else e["faulted_read"],
            e["fault_address"] or "-", e["harness_rc"],
            "yes" if e["lost_tail"] else "no",
            "-" if tps is None else "%.1f" % tps,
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
    md.append("- Read tps (mean of the reads that carry a judge line): %s"
              % ("- (no judge line)" if tps is None else "%.1f tok/s" % tps))
    md.append("- max_rss_mib: %s; min_avail_mib: %s; max_swap_used_mib: %s"
              % (max(rss) if rss else "-", min(avail) if avail else "-", max(swap) if swap else "-"))
    if vram:
        md.append("- max VRAM per card: %s"
                  % ", ".join("%s %d MiB" % (k, v) for k, v in sorted(vram.items())))
    else:
        md.append("- max VRAM per card: - (no record carried max_vram_mib)")
    md.append("")
    if harness_errors:
        md.append("## Harness errors")
        md.append("")
        md.append("Boot(s) %s exited 1/2/4 (a boot or flag failure, not a fault): %s"
                  % (", ".join(str(b) for b in harness_errors),
                     "; ".join(e["log"] for e in events if e["boot"] in harness_errors)))
        md.append("")
    lost = [e["boot"] for e in events if e["lost_tail"]]
    if lost:
        md.append("Lost tails (no closing summary; result from the per-boot engine log): %s"
                  % ", ".join("boot %d" % b for b in lost))
        md.append("")
    per_read = []
    for e in events:
        for r in e["reads"]:
            per_read.append("| %d | %d | %s | %s | %s | %s |" % (
                e["boot"], r["index"], r["seed"] if r["seed"] is not None else "-",
                "-" if r["wall_s"] is None else "%.1f" % r["wall_s"],
                r["driver_rc"] if r["driver_rc"] is not None else "-",
                "-" if r["read_tps"] is None else "%.1f" % r["read_tps"]))
    if per_read:
        md.append("## Per read")
        md.append("")
        md.append("| boot | read | seed | wall s | driver rc | read tps |")
        md.append("| ---: | ---: | ---: | ---: | ---: | ---: |")
        md.extend(per_read)
        md.append("")

    with open(args.md, "w") as fh:
        fh.write("\n".join(md).rstrip("\n") + "\n")
    with open(args.json, "w") as fh:
        json.dump(summary, fh, indent=1, sort_keys=True)
        fh.write("\n")
    print("pooled: %d faults / %d reads (%.4f), Wilson 95%% [%.4f, %.4f], "
          "P0@0.18=%.6f, P0@0.10=%.6f"
          % (total_faults, total_reads, rate if rate is not None else 0.0,
             low if low is not None else 0.0, high if high is not None else 0.0, p018, p010))
    print("wrote %s and %s" % (args.md, args.json))
    return 0 if not harness_errors else 1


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
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_parse)
    q = sub.add_parser("report")
    q.add_argument("--run-stamp", required=True)
    q.add_argument("--boots", type=int, required=True)
    q.add_argument("--reads", type=int, required=True)
    q.add_argument("--stop-on-fault", type=int, default=0)
    q.add_argument("--events", nargs="+", required=True)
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
HARNESS_ERROR=0
FAULTED=0
BOOTED=0

for ((k = 1; k <= BOOTS; k++)); do
  ensure_quiet "before boot $k"
  bstamp=$(date +%Y%m%d-%H%M%S)
  log=$LOGS/validate-$RUN_STAMP-boot$k-$bstamp.log
  marker=$VALID/events/boot$k.start
  : > "$marker"
  boot_start=$(date +%s)

  local_cmd=(bash "$DIAG_BOOT" --run --fresh --guard off --reads "$READS")
  for kv in "${SETENV[@]}"; do local_cmd+=(--set-env "$kv"); done
  say "boot $k/$BOOTS: $(printf '%q ' "${local_cmd[@]}")"
  printf 'log: %s\n' "$log"
  "${local_cmd[@]}" > "$log" 2>&1
  rc=$?
  BOOTED=$((BOOTED + 1))
  say "  harness exit $rc (log $log)"

  if ((rc == 2)); then
    grep -a -E 'unknown argument|bad --|needs |REFUSING' "$log" | tail -3 | sed 's/^/  /' || true
    die 2 "diag_boot.sh rejected the run flags (exit 2). The run is stopped: a flag is never dropped. See $log"
  fi
  if ((rc == 4)); then
    say "  the harness reports an arming failure (exit 4) although --guard off was requested; see $log"
  fi
  if ((rc != 0 && rc != 3)); then
    HARNESS_ERROR=1
  fi

  fallback=$(newest_engine_log_since "$marker")
  event=$VALID/events/boot$k.json
  if ! "$PY" "$HELPER" parse --log "$log" --records-dir "$RECORDS" --boot "$k" \
      --reads "$READS" --rc "$rc" --since-epoch "$boot_start" \
      --engine-log-fallback "$fallback" --out "$event"; then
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
  [[ -n $reads_done ]] || reads_done='?'
  say "  boot $k result: reads $reads_done, faults ${faults:-?}$([[ -z $fallback ]] && echo ' (no preserved engine log; see the log)')"
  if [[ ${faults:-0} =~ ^[0-9]+$ ]] && ((faults > 0)); then
    FAULTED=$((FAULTED + 1))
  fi

  if ((HARNESS_ERROR == 1)); then
    say "boot $k did not complete cleanly; writing the partial summary and stopping"
    break
  fi
  if [[ ${faults:-0} =~ ^[0-9]+$ ]] && ((faults > 0 && STOP_ON_FAULT == 1)); then
    say "--stop-on-fault: boot $k faulted; ending the run"
    break
  fi
done

say "quiet check after the last boot"
ensure_quiet "after the last boot" || HARNESS_ERROR=1

"$PY" "$HELPER" report --run-stamp "$RUN_STAMP" --boots "$BOOTS" --reads "$READS" \
  --stop-on-fault "$STOP_ON_FAULT" --events "${EVENTS[@]}" \
  --md "$VALID/$RUN_STAMP.md" --json "$VALID/$RUN_STAMP.json" \
  || HARNESS_ERROR=1

say "booted $BOOTED boot(s), $FAULTED faulted"
say "summary: $VALID/$RUN_STAMP.md and $VALID/$RUN_STAMP.json"
if ((HARNESS_ERROR == 1)); then
  die 1 "a boot or the box check failed; the summary above records what was measured"
fi
if ((FAULTED > 0 && STOP_ON_FAULT == 1)); then
  exit 3
fi
exit 0
