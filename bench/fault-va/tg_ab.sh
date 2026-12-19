#!/usr/bin/env bash
# tg_ab.sh - interleaved A/B of DECODE (TG): staged refill through pinned memory vs the pre-fix
# binary that copied straight from the pool.
#
# ONE TUPLE, TWO EXECUTABLES. Oracle blocker: mapping staged->arm A and direct->arm B changed the
# server cwd, the helper binary and its sha, the env (arm B adds STRATA_POOL_NOHUGEPAGE), the args
# (arm B adds --conversation-spill-mib, which the direct binary does not parse) and would not boot
# (bench/fault-va/out/review-tg-ab/derive-diff.log, flag-check.log). Both variants now derive the
# SAME arm A tuple and differ only in the engine executable and the trial_note marker diag_boot.sh
# adds. A CPU preflight proves it before anything boots: it derives and patches both effective
# configs through diag_boot.sh's own dry-run, then fails closed unless only the approved fields
# moved. The only exclusions, named in the log and the report JSON, are the per-boot artifact/cache
# paths (that boot's own log, sockets and cache dir) plus exe/trial_note. Nothing else is
# normalised; an unrequested env difference is a refusal.
#
# LONG DECODE. The frozen alt58k corpus answers in 8-12 tokens, so a bigger cap alone cannot prove
# long TG. --longtg (default) selects an opt-in long-response corpus built by
# build_alt58k_corpus.py longgen: the same 323,200-byte shape, an instruction head that asks for a
# long enumeration, deterministic filler, and a DIFFERENT seed per read position. Read i uses seed
# 1730+i-1, so --reads 2 never sends one identical prompt twice, while both variants read
# byte-identical input for a given position. There is no single-file corpus mode: one file for all
# reads would make reads 2..N warm. Every accepted read must report 0 reused (judge line);
# a warm read is rejected, never averaged. Actual prompt/generated counts come from the engine's
# own judge line, not from the byte size. --no-longtg restores the frozen corpus, unchanged.
#
# GUARDED ONE-LEG CHECK. --guard-leg boots ONE staged read with STRATA_PTR_GUARD=1 and requires the
# preserved log to carry where=expert_source:hit_fill.blob with in_pool=1. The diagnostic/A-B
# config carries --expert-cache auto and STRATA_RAM_BUDGET_MIB, so the hit-admit fill is a
# PoolLease in both arms: the route is byte-identical (static note, generate.cpp:10463-10464), but
# that is static, not a clearance. This mode is the runtime observation; absence exits 5.
#
# INCOMPLETE IS NOT SUCCESS. Exit 0 only when every requested read was accepted and every pair was
# formed. Any rejection, unformed pair or non-zero boot makes the report say INCOMPLETE at the top
# and the process exit 3. Rejected raw rows keep reason, wall and memory fields.
#
# INTERRUPTION. TERM/INT go to the one exact diag_boot.sh child this script started (a pid, never a
# pattern) and diag_boot.sh's own EXIT trap stops the pair. This script waits for that child,
# verifies quiet, and only then returns or starts another boot. No pkill/pgrep, no teardown copy.
#
# The clocks are the operator's; this script never reads or changes them and asserts nothing about
# their state.
#
# Pins (a mismatch refuses before any boot):
#   staged  /mnt/srcds/Strata-wt-helper-ipc/build-906/strata      20b86c87...
#   direct  /mnt/srcds/Strata-wt-prefix/build-906-prefix/strata   c21bba2c...
#
# Modes: --dry-run (default) prints every command, runs the CPU parity gate, writes the skeleton.
#        --run performs it. --rehearse is ONE boot / ONE read and requires --rehearse-min actual
#        generated tokens; --guard-leg is ONE guarded staged read and checks the fill seam.
#
# Outputs, all under bench/fault-va/out/tg-ab (gitignored): <stamp>.md/.json, logs/, boots/, data/,
# parity/ (every mode), workload/ (corpus sha256 list and copies).
#
# Exit: 0 complete, 2 usage, 1 preflight/boot failure, 3 INCOMPLETE, 4 rehearsal below the floor,
#       5 guard-leg seam absent.
set -uo pipefail

HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)

ROOT=/mnt/srcds/Strata
STAGED_ENGINE=/mnt/srcds/Strata-wt-helper-ipc/build-906/strata
STAGED_SHA=20b86c871d07aa7abdc3d68c0cccd8abfcba9b94e56d527fd77abb43dcb182db
DIRECT_ENGINE=/mnt/srcds/Strata-wt-prefix/build-906-prefix/strata
DIRECT_SHA=c21bba2c205dacae9c0e6c27ab527b38d634322e0e28b9359818ec11815d7a3b

PORT=8009
MODE=dry
BOOTS=2
READS=2
MAXTOK=256
MIN_GEN=128
REHEARSE_ENGINE=staged
REHEARSE_MIN=128
LONGTG=1
CORPUS_DIR=$HERE/out/corpus
CORPUS_NAME=alt58k-longgen
CORPUS_CTX=323200
PRACTICAL=0
EXPLICIT_READS=0
EXPLICIT_MAXTOK=0
EXPLICIT_LONGTG=0

DIAG_BOOT=$HERE/diag_boot.sh
# The parity gate always uses the REAL diag_boot.sh dry-run: it only derives and patches configs
# (CPU, no boot, no socket), and a fixture stub could not answer for the real tuple.
PARITY_BOOT=$DIAG_BOOT
FIXTURE=0
if [[ -n "${TG_AB_DIAG_BOOT:-}" ]]; then
  if [[ "${TG_AB_FIXTURE:-0}" != 1 ]]; then
    printf 'REFUSING: TG_AB_DIAG_BOOT is a fixture hook; set TG_AB_FIXTURE=1 only for a test.\n' >&2
    exit 2
  fi
  DIAG_BOOT=$TG_AB_DIAG_BOOT
  FIXTURE=1
fi

OUT=${TG_AB_OUT:-$HERE/out/tg-ab}

say() { printf '[%s] %s\n' "$(date +%H:%M:%S)" "$*"; }
die() { local rc=$1; shift; printf 'REFUSING: %s\n' "$*" >&2; exit "$rc"; }

usage() {
  cat <<'USAGE'
usage: tg_ab.sh [--dry-run|--run|--rehearse|--guard-leg] [--boots-per-arm N] [--reads N]
                [--max-tokens N] [--min-generated N] [--no-longtg] [--corpus-dir DIR]
                [--rehearse-engine staged|direct] [--rehearse-min N] [--help]

  --dry-run            (default) print every command, run the CPU config-parity gate, write the
                       skeleton. Boots nothing.
  --run                boot, measure, parse, report; exit 0 only if COMPLETE.
  --rehearse           ONE boot / ONE read; requires --rehearse-min actual generated tokens.
  --guard-leg          ONE staged read with STRATA_PTR_GUARD=1; requires the preserved log to
                       carry where=expert_source:hit_fill.blob in_pool=1.
  --boots-per-arm N    interleaved boots per arm, 1..12 (default 2).
  --reads N            cold reads per boot, 1..7 (default 2). Read i uses corpus seed 1730+i-1.
  --max-tokens N       generation cap per read, 1..2048 (default 256).
  --min-generated N    a read below this, or one with reused > 0, is rejected (default 128).
  --no-longtg          use the frozen alt58k corpus and the ordinary diagnostic body.
  --corpus-dir DIR     long-response corpus root (default bench/fault-va/out/corpus).
  --rehearse-engine    which arm the rehearsal boots (default staged).
  --rehearse-min N     rehearsal floor in actual generated tokens (default 128).
USAGE
}

while (($#)); do
  case $1 in
    --dry-run) MODE=dry; shift ;;
    --run) MODE=run; shift ;;
    --rehearse) MODE=rehearse; shift ;;
    --guard-leg) MODE=guardleg; shift ;;
    --boots-per-arm) (($# >= 2)) || die 2 '--boots-per-arm needs a count'; BOOTS=$2; shift 2 ;;
    --reads) (($# >= 2)) || die 2 '--reads needs a count'; READS=$2; EXPLICIT_READS=1; shift 2 ;;
    --max-tokens) (($# >= 2)) || die 2 '--max-tokens needs a count'; MAXTOK=$2; EXPLICIT_MAXTOK=1; shift 2 ;;
    --min-generated) (($# >= 2)) || die 2 '--min-generated needs a count'; MIN_GEN=$2; shift 2 ;;
    --no-longtg) LONGTG=0; EXPLICIT_LONGTG=1; shift ;;
    # Practical 240k+1024 mode: one read per boot, the 240k corpus, a 1024-token cap. Explicit
    # flags still win over these defaults.
    --practical) PRACTICAL=1; shift ;;
    --corpus-dir) (($# >= 2)) || die 2 '--corpus-dir needs a path'; CORPUS_DIR=$2; shift 2 ;;
    --rehearse-engine) (($# >= 2)) || die 2 '--rehearse-engine needs staged|direct'; REHEARSE_ENGINE=$2; shift 2 ;;
    --rehearse-min) (($# >= 2)) || die 2 '--rehearse-min needs a count'; REHEARSE_MIN=$2; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) printf 'unknown argument: %s\n' "$1" >&2; usage >&2; exit 2 ;;
  esac
done

[[ $BOOTS =~ ^[1-9][0-9]*$ ]] || die 2 "--boots-per-arm $BOOTS is not a count"
((BOOTS <= 12)) || die 2 "--boots-per-arm $BOOTS is outside 1..12"
[[ $READS =~ ^[1-7]$ ]] || die 2 "--reads $READS is outside 1..7 (diag_boot.sh's own limit)"
[[ $MAXTOK =~ ^[1-9][0-9]*$ ]] || die 2 "--max-tokens $MAXTOK is not a count"
((MAXTOK >= 1 && MAXTOK <= 2048)) || die 2 "--max-tokens $MAXTOK is outside 1..2048"
[[ $MIN_GEN =~ ^[1-9][0-9]*$ ]] || die 2 "--min-generated $MIN_GEN is not a count"
[[ $REHEARSE_MIN =~ ^[1-9][0-9]*$ ]] || die 2 "--rehearse-min $REHEARSE_MIN is not a count"
[[ $REHEARSE_ENGINE == staged || $REHEARSE_ENGINE == direct ]] \
  || die 2 "--rehearse-engine $REHEARSE_ENGINE is not staged|direct"
if ((PRACTICAL)); then
  # --practical sets the 240k/1024 defaults; an explicit --reads/--max-tokens/--no-longtg still
  # wins, as the usage text says. The parent command (no explicit flags) gets 1 read at 1024.
  CORPUS_NAME=alt58k-240k
  CORPUS_CTX=1325120
  ((EXPLICIT_READS)) || READS=1
  ((EXPLICIT_MAXTOK)) || MAXTOK=1024
  ((EXPLICIT_LONGTG)) || LONGTG=1
fi
case $CORPUS_NAME in *[!A-Za-z0-9_-]*) die 2 "bad corpus name: $CORPUS_NAME" ;; esac
[[ $CORPUS_CTX =~ ^[1-9][0-9]*$ ]] || die 2 "--corpus-ctx $CORPUS_CTX is not a byte count"
((MIN_GEN <= MAXTOK)) || die 2 "--min-generated $MIN_GEN exceeds --max-tokens $MAXTOK"
((REHEARSE_MIN <= MAXTOK)) || die 2 "--rehearse-min $REHEARSE_MIN exceeds --max-tokens $MAXTOK"
((MIN_GEN <= 2048)) || die 2 "--min-generated $MIN_GEN is outside 1..2048"

case $OUT in
  *port-ab-20261123*) die 2 "refusing to write into the frozen window tree: $OUT" ;;
esac

STAMP=$(date +%Y%m%d-%H%M%S)
[[ $MODE == dry ]] && STAMP=$STAMP-dryrun
[[ $MODE == rehearse ]] && STAMP=$STAMP-rehearse
[[ $MODE == guardleg ]] && STAMP=$STAMP-guardleg
[[ $LONGTG == 0 ]] && CORPUS_NAME=alt58k

MD=$OUT/$STAMP.md
JSON=$OUT/$STAMP.json
READS_JSONL=$OUT/data/$STAMP.reads.jsonl
BOOTS_TSV=$OUT/data/$STAMP.boots.tsv
PARITY=$OUT/parity/$STAMP
WORK=$OUT/workload
TOTAL_BOOTS=$((BOOTS * 2))

# ------------------------------------------------------------------- /proc identity, never a sweep
serving_pids() {
  local d p exe base
  for d in /proc/[0-9]*; do
    [[ -d $d ]] || continue
    p=${d##*/}
    [[ $p == "$$" || $p == "$PPID" ]] && continue
    exe=$(readlink -f -- "$d/exe" 2>/dev/null) || continue
    base=${exe##*/}
    case $base in
      strata|strata-*) printf '%s %s\n' "$p" "$exe" ;;
    esac
  done
  return 0
}

port_listening() { [[ -n $(ss -H -ltn "sport = :$PORT" 2>/dev/null) ]]; }

# #879 can also land in the server's stdout, which port_ab_boot writes to <bootdir>/logs/*-boot.log.
# The judge line is computed from guarded finite arithmetic, so a poisoned read can look healthy
# there; this is the second place the marker has to be read.
boot_poison() {  # $1 boot dir; prints a reason when the boot log carries a #879/retry line
  local f line
  shopt -s nullglob
  for f in "$1"/logs/*-boot.log; do
    line=$(grep -a -m1 -E 'non-finite|nonfinite|EngineNonFinite|sending the request again once' "$f" || true)
    if [[ -n $line ]]; then
      printf 'the boot log reports a non-finite/retry line (#879): %s' "$line"
      shopt -u nullglob
      return 0
    fi
  done
  shopt -u nullglob
  return 1
}

# Each boot leaves a regenerable cache/ under its own diag tree (~1.4 GiB). Ten boots were enough to
# push prereq0's free-space gate under 40 GiB and refuse boot 4 of the practical run. The gate is not
# changed and no evidence is touched: only that boot's cache/ is removed, after the boot has stopped;
# logs/, records/ and run/ stay.
reclaim_cache() {  # $1 boot dir
  local c="$1/cache" real root_real grand
  [[ -d $c ]] || return 0
  real=$(readlink -f -- "$c") || return 0
  root_real=$(readlink -f -- "$OUT/boots") || return 0
  grand=$(dirname -- "$(dirname -- "$real")")
  # Containment on resolved paths, exactly one component under $OUT/boots: never /, never ..,
  # never a symlink that escapes. rm -rf runs on the resolved path only.
  if [[ $grand != "$root_real" || $(basename -- "$real") != cache ]]; then
    printf 'REFUSING: refusing to remove a cache dir outside %s/boots/<boot>/cache: %s -> %s\n'       "$OUT" "$c" "$real" >&2
    return 0
  fi
  rm -rf -- "$real" && say "  reclaimed regenerable cache: $real"
}

quiet_or_die() {  # $1 what just finished; refuse to continue on a busy box
  local pids
  if [[ $FIXTURE == 1 ]]; then return 0; fi
  if port_listening; then
    die 1 "port $PORT is still bound after $1: refusing to continue"
  fi
  pids=$(serving_pids)
  if [[ -n $pids ]]; then
    printf '%s\n' "$pids" >&2
    die 1 "a stratum engine is still running after $1: refusing to continue"
  fi
}

# ----------------------------------------------------------------------- config-parity helper
# Written to disk (never an inline program) and run in dry-run and run alike. It compares the two
# EFFECTIVE configs diag_boot.sh derives+patches, so no second patch implementation can drift.
write_parity_helper() {
  mkdir -p -- "$OUT/run" || die 1 "cannot create $OUT/run"
  cat > "$OUT/run/tg_ab_parity.py" <<'PYHELPER'
#!/usr/bin/env python3
"""tg_ab_parity.py - fail-closed identity check on the two effective boot configs.

Both variants are arm A. diag_boot.sh --dry-run derives+patches each config with its own code, so
this compares the real units a boot would read. Allowed to differ, and only these: exe, trial_note,
and the per-boot artifact/cache paths (that boot's own log, helper sockets, cache dir). Everything
else must be equal: cwd, helper path and sha, helper argv, env, args, port, settings. An
unrequested env difference is a refusal. Also refuses any --flag the target binary does not
contain, which is the --conversation-spill-mib failure that blocked the first design.
"""
import hashlib
import json
import pathlib
import sys

ROOT = pathlib.Path("/mnt/srcds/Strata")
sys.path.insert(0, str(ROOT / "bench/ab-v0210/rpcprof"))
import port_ab_configs as pc  # noqa: E402

EXCLUDED = ("exe", "trial_note", "log", "expert_helper_socket", "expert_helper_socket2")
CACHE_FLAG = "--conversation-cache-dir"


def normalise(cfg):
    out = {k: v for k, v in cfg.items() if k not in EXCLUDED}
    args = list(out.get("args") or [])
    for i, token in enumerate(args):
        if token == CACHE_FLAG and i + 1 < len(args):
            args[i + 1] = "<per-boot cache dir>"
    out["args"] = args
    return out


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def main():
    cfgs = {name: json.loads(pathlib.Path(path).read_text())
            for name, path in (("staged", sys.argv[1]), ("direct", sys.argv[2]))}
    engines = {"staged": sys.argv[3], "direct": sys.argv[4]}
    problems = []
    norm = {name: normalise(cfg) for name, cfg in cfgs.items()}
    for key in sorted(set(norm["staged"]) | set(norm["direct"])):
        if norm["staged"].get(key) != norm["direct"].get(key):
            problems.append("field %r differs" % key)
    sha = {name: digest(cfg) for name, cfg in norm.items()}
    if sha["staged"] != sha["direct"]:
        problems.append("normalised settings sha differs")
    arm = pc.ARMS["A"]
    # Both variants must carry exactly the engine they were asked to run; the exe is the one field
    # this A/B is allowed to move.
    for name in ("staged", "direct"):
        if str(cfgs[name].get("exe")) != str(engines[name]):
            problems.append("%s config exe is %r, not %r"
                            % (name, cfgs[name].get("exe"), engines[name]))
    for name, engine in engines.items():
        blob = pathlib.Path(engine).read_bytes()
        missing = [f for f in (cfgs[name].get("args") or [])
                   if f.startswith("--") and f.encode() not in blob]
        if missing:
            problems.append("%s engine lacks flags %s" % (name, " ".join(missing)))
    print(json.dumps({
        "excluded": list(EXCLUDED) + [CACHE_FLAG],
        "cwd": cfgs["staged"].get("cwd"),
        "helper": str(arm.get("helper")),
        "helper_sha256": arm.get("helper_sha256"),
        "port": cfgs["staged"].get("port"),
        "args": cfgs["staged"].get("args"),
        "env": cfgs["staged"].get("env"),
        "settings_sha256": sha["staged"],
        "diffs": problems,
        "ok": not problems,
    }, indent=1, sort_keys=True))
    if problems:
        for problem in problems:
            print("REFUSING: config parity: " + problem, file=sys.stderr)
        return 1
    print("config parity: OK (only exe/trial_note and per-boot artifact/cache paths differ)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
PYHELPER
  chmod +x "$OUT/run/tg_ab_parity.py"
}

run_parity() {
  local name engine dir rc
  mkdir -p -- "$PARITY" || die 1 "cannot create $PARITY"
  for name in staged direct; do
    if [[ $name == staged ]]; then engine=$STAGED_ENGINE; else engine=$DIRECT_ENGINE; fi
    dir=$PARITY/$name
    mkdir -p -- "$dir"
    rc=0
    env -u STRATA_PTR_GUARD_ABORT FAULT_VA_DIAG_ROOT="$dir" FAULT_VA_SKIP_PREREQ0=1 \
      bash "$PARITY_BOOT" --dry-run --fresh --guard off --arm A --reads 1 \
      --max-tokens "$MAXTOK" --engine "$engine" >"$dir/derive.log" 2>&1 || rc=$?
    if ((rc != 0)); then
      say "  config parity: diag_boot --dry-run failed for $name (exit $rc): $dir/derive.log"
      return 1
    fi
  done
  "$ROOT/.venv/bin/python" "$OUT/run/tg_ab_parity.py" \
    "$PARITY/staged/configs/W8-A-pp-r0.json" "$PARITY/direct/configs/W8-A-pp-r0.json" \
    "$STAGED_ENGINE" "$DIRECT_ENGINE" >"$PARITY/parity.json" 2>"$PARITY/parity.err"
  rc=$?
  jq -r '"  excluded: " + (.excluded | join(", ")),
    "  cwd: " + .cwd,
    "  helper: " + .helper + " (sha256 " + (.helper_sha256[0:8]) + "...)",
    "  args: " + (.args | length | tostring) + " entries; env: " + (.env | length | tostring) + " entries",
    "  settings sha256: " + (.settings_sha256[0:16]) + "...",
    "  ok: " + (.ok | tostring)' "$PARITY/parity.json" 2>/dev/null
  [[ -s $PARITY/parity.err ]] && sed 's/^/  /' "$PARITY/parity.err"
  return "$rc"
}

# -------------------------------------------------------------------------------------- preflight
mkdir -p -- "$OUT" || die 1 "cannot create $OUT"

say "tg_ab: mode $MODE; both variants use the SAME arm A tuple (only the engine executable differs)"
say "out root: $OUT"
[[ $FIXTURE == 1 ]] && say "FIXTURE: diag_boot is the stub $DIAG_BOOT; no boot, no GPU query"

command -v jq >/dev/null 2>&1 || die 1 'jq is required'
command -v sha256sum >/dev/null 2>&1 || die 1 'sha256sum is required'
[[ -f $DIAG_BOOT && -x $DIAG_BOOT ]] || die 1 "diag_boot.sh is missing or not executable: $DIAG_BOOT"

check_engine() {
  local label=$1 path=$2 want=$3 got
  [[ -f $path ]] || die 1 "$label engine does not exist: $path"
  [[ -x $path ]] || die 1 "$label engine is not executable: $path"
  got=$(sha256sum -- "$path" | cut -d' ' -f1)
  if [[ $got != "$want" ]]; then
    printf 'REFUSING: %s engine sha256 does not match the pinned build\n  path %s\n  got  %s\n  want %s\n' \
      "$label" "$path" "$got" "$want" >&2
    exit 1
  fi
  say "  $label engine pinned: $path (sha256 ${got:0:8}...)"
}

check_engine staged "$STAGED_ENGINE" "$STAGED_SHA"
check_engine direct "$DIRECT_ENGINE" "$DIRECT_SHA"

if ((LONGTG)); then
  say "  long-response corpus: $CORPUS_DIR/$CORPUS_NAME-seed<1730+i>.ctx$CORPUS_CTX.bin (read i, both arms)"
else
  say '  long-response corpus: OFF (--no-longtg): frozen alt58k and the ordinary diagnostic body'
fi

if [[ $FIXTURE == 1 ]]; then
  say '  box-state gates (port, serving engine) skipped: fixture mode'
elif [[ $MODE == run || $MODE == rehearse || $MODE == guardleg ]]; then
  command -v ss >/dev/null 2>&1 || die 1 "ss is required to prove port $PORT is free"
  if port_listening; then die 1 "port $PORT is already bound: stop the serving pair first"; fi
  pids=$(serving_pids)
  if [[ -n $pids ]]; then printf '%s\n' "$pids" >&2; die 1 'a stratum engine is already running'; fi
  say "  port $PORT free; no stratum engine serving"
else
  if command -v ss >/dev/null 2>&1 && port_listening; then
    say "  port $PORT is LISTENING (a --run would refuse until the pair is stopped)"
  else
    say "  port $PORT looks free"
  fi
  pids=$(serving_pids)
  [[ -n $pids ]] && say "  a stratum engine is running (a --run would refuse)"
fi

write_parity_helper
say "config parity preflight ($PARITY):"
if ! run_parity; then
  die 1 "effective configs are not the same tuple; refusing to start (see $PARITY)"
fi
say "  cwd/helper/helper-sha/env/args/settings identical; only exe, trial_note and each boot's own"
say "  log/sockets/cache path may differ (recorded under excluded in $PARITY/parity.json)"

# --------------------------------------------------------------------------------- boot command
boot_command() {  # $1 boot dir, $2 engine, $3 guard on|off
  local -a extra=() guard=()
  if ((LONGTG)); then
    extra=(--corpus-dir "$CORPUS_DIR" --corpus-name "$CORPUS_NAME" --corpus-ctx "$CORPUS_CTX")
  fi
  guard=(--guard "off")
  [[ "${3:-off}" == on ]] && guard=(--guard on)
  CMD=(env "FAULT_VA_DIAG_ROOT=$1" "$DIAG_BOOT" --run --fresh "${guard[@]}" \
    --arm A --reads "$READS" --max-tokens "$MAXTOK" "${extra[@]}" --engine "$2")
}

arm_engine() { if [[ $1 == staged ]]; then printf '%s' "$STAGED_ENGINE"; else printf '%s' "$DIRECT_ENGINE"; fi; }

# -------------------------------------------------------------------------------------- dry run
write_dry_md() {
  local b arm engine bootdir console r k=0
  {
    printf '# TG A/B - staged refill vs direct pool copy - **dry run** (%s)\n\n' "$STAMP"
    printf 'No boot, no GPU query, no VRAM read. The CPU config-parity gate ran; nothing was measured.\n\n'
    printf '## Configuration\n\n| item | value |\n|---|---|\n'
    printf '| mode | dry run |\n| boots per arm | %s |\n| reads per boot | %s |\n| max tokens | %s |\n' "$BOOTS" "$READS" "$MAXTOK"
    printf '| minimum generated | %s |\n| tuple | arm A for BOTH variants; only the engine exe differs |\n' "$MIN_GEN"
    if ((LONGTG)); then
      printf '| long-response corpus | %s/%s-seed<1730+i>.ctx%s.bin (read i; distinct per position) |\n' "$CORPUS_DIR" "$CORPUS_NAME" "$CORPUS_CTX"
    else
      printf '| long-response corpus | off (frozen alt58k) |\n'
    fi
    printf '| staged engine | %s (sha256 %s...) |\n' "$STAGED_ENGINE" "${STAGED_SHA:0:8}"
    printf '| direct engine | %s (sha256 %s...) |\n' "$DIRECT_ENGINE" "${DIRECT_SHA:0:8}"
    printf '| port | %s |\n| out root | %s |\n\n' "$PORT" "$OUT"
    printf '## Commands (one diag_boot.sh at a time, arms interleaved)\n\n'
    printf '```\n'
    for ((b = 1; b <= BOOTS; b++)); do
      for arm in staged direct; do
        engine=$(arm_engine "$arm")
        k=$((k + 1))
        bootdir=$OUT/boots/$STAMP-$arm-b$b
        console=$OUT/logs/$STAMP-$arm-b$b.log
        boot_command "$bootdir" "$engine" off
        printf '+'; printf ' %q' "${CMD[@]}"; printf '\n'
        printf '    # boot %s/%s -> %s\n' "$k" "$TOTAL_BOOTS" "$console"
        for ((r = 1; r <= READS; r++)); do
          printf '    # read %s corpus -> %s/%s-seed%d.ctx%s.bin\n' \
            "$r" "$CORPUS_DIR" "$CORPUS_NAME" "$((1730 + r - 1))" "$CORPUS_CTX"
        done
      done
    done
    printf '```\n\n## Output paths (all under %s)\n\n' "$OUT"
    printf -- '- %s\n- %s\n- %s\n- %s\n' "$MD" "$JSON" "$READS_JSONL" "$BOOTS_TSV"
    printf -- '- %s/ (per-boot diag trees)\n- %s/ (parity evidence)\n\n' "$OUT/boots" "$OUT/parity"
    printf '## Results\n\n_(dry run: nothing measured)_\n'
  } >"$MD"
  jq -n --arg stamp "$STAMP" --argjson boots "$BOOTS" --argjson reads "$READS" \
    --argjson max_tokens "$MAXTOK" --argjson min_generated "$MIN_GEN" \
    --arg staged "$STAGED_ENGINE" --arg staged_sha "$STAGED_SHA" \
    --arg direct "$DIRECT_ENGINE" --arg direct_sha "$DIRECT_SHA" \
    --arg corpus_dir "$CORPUS_DIR" --arg corpus_name "$CORPUS_NAME" --argjson corpus_ctx "$CORPUS_CTX" \
    --argjson longtg "$LONGTG" \
    --argjson port "$PORT" --arg out "$OUT" --arg parity "$PARITY/parity.json" \
    '{stamp:$stamp, mode:"dry-run", status:"no measurements",
      config:{tuple:"arm A for both variants", port:$port, boots_per_arm:$boots,
              reads_per_boot:$reads, max_tokens:$max_tokens, min_generated:$min_generated,
              long_response:{enabled:($longtg==1), corpus_dir:$corpus_dir,
                             corpus_name:$corpus_name, corpus_ctx:$corpus_ctx, seed_base:1730},
              arms:{staged:{engine:$staged, sha256:$staged_sha},
                    direct:{engine:$direct, sha256:$direct_sha}}},
      parity:$parity, boots:[], reads:[], arms:{staged:null, direct:null},
      pairs:{requested:($boots*$reads), formed:0}}' >"$JSON"
}

if [[ $MODE == dry ]]; then
  write_dry_md
  say "summary skeleton: $MD"
  say "summary skeleton: $JSON"
  say 'dry run: nothing booted, nothing measured'
  exit 0
fi

mkdir -p -- "$OUT/logs" "$OUT/boots" "$OUT/data" "$WORK" || die 1 "cannot create $OUT"
: >"$READS_JSONL"
: >"$BOOTS_TSV"
if ((LONGTG)); then
  for ((r = 1; r <= READS; r++)); do
    c=$CORPUS_DIR/$CORPUS_NAME-seed$((1730 + r - 1)).ctx$CORPUS_CTX.bin
    [[ -f $c ]] || die 1 "long-response corpus missing: $c (run build_alt58k_corpus.py longgen)"
    printf '%s  %s\n' "$(sha256sum -- "$c" | cut -d' ' -f1)" "$(basename -- "$c")"
  done >"$WORK/$STAMP-corpora.sha256"
fi

# ---------------------------------------------------------------------------------- read parsing
JUDGE_RE='strata serve: prompt ([0-9]+) tokens = ([0-9]+) reused \+ ([0-9]+)( of ([0-9]+))? read in ([0-9]+) ms \(([0-9.]+) tok/s\), ([0-9]+) generated in ([0-9]+) ms \(([0-9.]+) tok/s\)'

record_one() {  # $1 arm, $2 engine, $3 boot, $4 read, $5 reason, $6 role, then jq args
  local arm=$1 engine=$2 boot=$3 idx=$4 reason=$5 role=$6
  shift 6
  local accepted=false
  [[ -z $reason ]] && accepted=true
  jq -nc --arg arm "$arm" --arg engine "$engine" --argjson boot "$boot" --argjson read "$idx" \
    --arg role "$role" --argjson accepted "$accepted" --arg reason "$reason" "$@" \
    '{arm:$arm, engine:$engine, boot:$boot, read:$read, role:$role,
      accepted:$accepted, reason:$reason,
      record:$record, elog:$elog, generated:$generated, tok_s:$tok_s, pp_tok_s:$pp_tok_s,
      prompt_tokens:$prompt_tokens, reused:$reused, prompt_sha256:$prompt_sha256,
      wall_s:$wall_s, max_rss_mib:$max_rss_mib, min_avail_mib:$min_avail_mib,
      max_swap_used_mib:$max_swap_used_mib, vram:$vram}' >>"$READS_JSONL"
}

parse_boot() {  # $1 arm, $2 engine, $3 boot, $4 boot dir, $5 floor, $6 forced reason (opt)
  local arm=$1 engine=$2 boot=$3 bootdir=$4 floor=$5 forced="${6:-}"
  local idx rec start end elog want_exe got_exe got_sha window count line reason
  local nf maxlines li bad c2_prompt='' c2_reused='' c2_pp='' c2_gen='' c2_tps=''
  local -a lines=()
  local gen='' tps='' pp='' prompt='' reused='' psha='' wall='' rss='' avail='' swap='' vram='{}'

  want_exe=$(readlink -f -- "$engine" 2>/dev/null) || want_exe=$engine

  for ((idx = 1; idx <= READS; idx++)); do
    reason=''
    gen='' tps='' pp='' prompt='' reused='' psha='' wall='' rss='' avail='' swap='' vram='{}'
    c2_prompt='' c2_reused='' c2_pp='' c2_gen='' c2_tps=''
    rec='' elog=''

    shopt -s nullglob
    set -- "$bootdir"/records/*-cold"$idx"-*.json
    shopt -u nullglob
    # a record the leg gate invalidated (sibling .INVALID) must not be consumed
    _valid=(); for _f in "$@"; do [ -e "$_f.INVALID" ] || _valid+=("$_f"); done
    set -- "${_valid[@]}"
    if (($# != 1)); then
      reason="expected one ab9_driver record *-cold$idx-*.json in $bootdir/records, found $#"
    else
      rec=$1
    fi

    if [[ -z $reason ]]; then
      start=$(jq -r '.requests[-1].elog_start // empty' "$rec" 2>/dev/null) || start=''
      end=$(jq -r '.requests[-1].elog_end // empty' "$rec" 2>/dev/null) || end=''
      elog=$(jq -r '.elog // empty' "$rec" 2>/dev/null) || elog=''
      wall=$(jq -r '.wall_s // empty' "$rec" 2>/dev/null) || wall=''
      rss=$(jq -r '.mem.max_rss_mib // empty' "$rec" 2>/dev/null) || rss=''
      avail=$(jq -r '.mem.min_avail_mib // empty' "$rec" 2>/dev/null) || avail=''
      swap=$(jq -r '.mem.max_swap_used_mib // empty' "$rec" 2>/dev/null) || swap=''
      vram=$(jq -c '.mem.max_vram_mib // {}' "$rec" 2>/dev/null) || vram='{}'
      got_sha=$(jq -r '.engine_sha256 // empty' "$rec" 2>/dev/null) || got_sha=''
      got_exe=$(jq -r '.engine_exe // empty' "$rec" 2>/dev/null) || got_exe=''
      psha=$(jq -r '.prompt_sha256 // empty' "$rec" 2>/dev/null) || psha=''
      if [[ ! $start =~ ^[0-9]+$ || ! $end =~ ^[0-9]+$ ]] || ((end <= start)); then
        reason="the record has no usable engine-log window (elog_start=$start elog_end=$end)"
      elif [[ -z $got_sha ]]; then
        reason='the record carries no engine sha256'
      elif [[ $got_sha != "$(if [[ $arm == staged ]]; then printf '%s' "$STAGED_SHA"; else printf '%s' "$DIRECT_SHA"; fi)" ]]; then
        reason="the record's engine sha256 ${got_sha:0:8}... is not the pinned $arm build"
      elif [[ -z $got_exe ]]; then
        reason='the record carries no engine_exe'
      elif [[ $(readlink -f -- "$got_exe" 2>/dev/null || printf '%s' "$got_exe") != "$want_exe" ]]; then
        reason="the record's engine_exe '$got_exe' is not this arm's binary $engine"
      fi
    fi

    if [[ -z $reason ]]; then
      window=$(tail -c +"$((start + 1))" -- "$elog" 2>/dev/null | head -c "$((end - start))" \
        | tr -d '\000' || true)
      count=$(printf '%s\n' "$window" | grep -a -c 'strata serve: prompt' || true)
      count=${count:-0}
      nf=$(printf '%s\n' "$window" | grep -a -cE 'non-finite logits|nonfinite' || true)
      nf=${nf:-0}
      # Practical mode sends TWO requests per read: the cold 240k read, then a KV-reusing
      # continuation that finishes the 1024-token decode. One judge line is the normal shape; two is
      # the practical pair (first cold, second reused > 0). More than two, or a second line with
      # reused == 0 (two cold reads), is the ambiguity that must stay a rejection.
      maxlines=1
      ((PRACTICAL)) && maxlines=2
      if ((count < 1 || count > maxlines)); then
        reason="$count judge lines in this read's engine-log window (want 1..$maxlines)"
      else
        mapfile -t lines < <(printf '%s\n' "$window" | grep -a 'strata serve: prompt')
        bad=''
        for ((li = 0; li < count; li++)); do
          line=${lines[$li]}
          if [[ $line == *nan* || $line == *inf* || $line == *NaN* || $line == *Inf* ]]; then
            bad="non-finite judge line (nan/inf): $line"; break
          elif [[ $line =~ $JUDGE_RE ]]; then
            if ((li == 0)); then
              prompt=${BASH_REMATCH[1]}; reused=${BASH_REMATCH[2]}
              pp=${BASH_REMATCH[7]}; gen=${BASH_REMATCH[8]}; tps=${BASH_REMATCH[10]}
            else
              c2_prompt=${BASH_REMATCH[1]}; c2_reused=${BASH_REMATCH[2]}
              c2_pp=${BASH_REMATCH[7]}; c2_gen=${BASH_REMATCH[8]}; c2_tps=${BASH_REMATCH[10]}
            fi
          else
            bad='a judge line in this read window does not parse'; break
          fi
        done
        if [[ -n $bad ]]; then
          reason=$bad
        elif ((count == 2 && c2_reused == 0)); then
          reason="2 judge lines and the second reused 0 tokens: two cold reads in one window"
        fi
      fi
      # #879 can poison a read that still produced >=128 tokens; the judge line is printed from
      # guarded finite arithmetic, so the marker must be found in the window, not in the rate.
      if [[ -z $reason ]] && ((nf > 0)); then
        reason="$nf non-finite marker line(s) (#879) in this read's engine-log window"
      fi
    fi
    if [[ -z $reason && -n $forced ]]; then
      reason=$forced
    fi

    if [[ -z $reason ]] && ((reused > 0)); then
      reason="$reused prompt tokens reused; a warm read cannot prove cold prefill"
    fi
    if [[ -z $reason ]] && ((gen < floor)); then
      reason="$gen generated < $floor; a short decode cannot price TG"
    fi

    record_one "$arm" "$engine" "$boot" "$idx" "$reason" cold \
      --argjson generated "${gen:-null}" --argjson tok_s "${tps:-null}" \
      --argjson pp_tok_s "${pp:-null}" --argjson prompt_tokens "${prompt:-null}" \
      --argjson reused "${reused:-null}" --arg prompt_sha256 "$psha" \
      --argjson wall_s "${wall:-null}" --argjson max_rss_mib "${rss:-null}" \
      --argjson min_avail_mib "${avail:-null}" --argjson max_swap_used_mib "${swap:-null}" \
      --argjson vram "$vram" --arg record "$rec" --arg elog "$elog"

    # The continuation is a secondary observation: same read, KV-reusing request that finishes the
    # decode. It never sets the read's acceptance and its prefill is never averaged with the cold one.
    if [[ -n $c2_gen ]]; then
      record_one "$arm" "$engine" "$boot" "$idx" "$reason" continuation \
        --argjson generated "$c2_gen" --argjson tok_s "$c2_tps" \
        --argjson pp_tok_s "$c2_pp" --argjson prompt_tokens "$c2_prompt" \
        --argjson reused "$c2_reused" --arg prompt_sha256 "$psha" \
        --argjson wall_s "${wall:-null}" --argjson max_rss_mib "${rss:-null}" \
        --argjson min_avail_mib "${avail:-null}" --argjson max_swap_used_mib "${swap:-null}" \
        --argjson vram "$vram" --arg record "$rec" --arg elog "$elog"
    fi

    if [[ -z $reason ]]; then
      say "  read $idx/$READS: $gen generated at $tps tok/s, reused $reused, prompt $prompt tok - accepted"
    else
      say "  read $idx/$READS: REJECTED - $reason"
    fi
  done
}

# ------------------------------------------------------------------------------ boot, interruptibly
CHILD=''
TEED=''
FIFO=''
INTERRUPTED=0

# shellcheck disable=SC2329  # invoked by the TERM/INT trap below
forward() {  # exact child only; diag_boot.sh's own EXIT trap stops the pair
  INTERRUPTED=1
  if [[ -n $CHILD ]] && kill -0 "$CHILD" 2>/dev/null; then
    printf '[%s] signal: forwarding TERM to diag_boot pid %s; its own trap stops the pair\n' \
      "$(date +%H:%M:%S)" "$CHILD" >&2
    kill -TERM "$CHILD" 2>/dev/null || true
  fi
}
trap forward TERM INT

run_boot() {  # $1 label, $2 console, rest = command. tee keeps the console live; rc is the child's.
  local tag=$1 console=$2 rc=0
  shift 2
  {
    printf '# %s\n' "$tag"
    printf '+'; printf ' %q' "$@"; printf '\n'
  } >>"$console"
  FIFO=$console.fifo
  rm -f -- "$FIFO"
  mkfifo -m 600 -- "$FIFO" || return 1
  tee -a -- "$console" <"$FIFO" &
  TEED=$!
  "$@" >"$FIFO" 2>&1 &
  CHILD=$!
  wait "$CHILD"; rc=$?
  CHILD=''
  wait "$TEED" 2>/dev/null || true
  TEED=''
  rm -f -- "$FIFO"
  FIFO=''
  if ((INTERRUPTED)); then
    say "interrupted: diag_boot exited $rc after the forwarded TERM; no further boot will start"
  fi
  return "$rc"
}

# ------------------------------------------------------------------------------------ rehearsal
if [[ $MODE == rehearse ]]; then
  engine=$(arm_engine "$REHEARSE_ENGINE")
  bootdir=$OUT/boots/$STAMP-rehearse
  console=$OUT/logs/$STAMP-rehearse.log
  mkdir -p -- "$bootdir" || die 1 "cannot create $bootdir"
  quiet_or_die 'the previous boot'
  READS=1
  TOTAL_BOOTS=1
  boot_command "$bootdir" "$engine" off
  say "rehearsal: ONE boot, ONE read, --max-tokens $MAXTOK, floor $REHEARSE_MIN actual generated"
  run_boot "rehearsal $STAMP arm=$REHEARSE_ENGINE" "$console" "${CMD[@]}"
  rc=$?
  printf '%s\t%s\t%s\t%s\t%s\t%s\n' 1 "rehearse-$REHEARSE_ENGINE" "$engine" "$bootdir" "$console" "$rc" >>"$BOOTS_TSV"
  if ((rc == 0)); then
    poison=$(boot_poison "$bootdir") || poison=''
    reclaim_cache "$bootdir"
    parse_boot "$REHEARSE_ENGINE" "$engine" 1 "$bootdir" "$REHEARSE_MIN" "$poison"
  else
    say "rehearsal boot failed (exit $rc); see $console"
    # Same rule as the A/B loop: a failed boot may have left the pair alive, so verify quiet and
    # leave that boot's cache alone.
    quiet_or_die 'the failed rehearsal'
  fi
  gen=$(jq -s -r 'map(select(.accepted)) | .[0].generated // 0' "$READS_JSONL")
  reused=$(jq -s -r 'map(select(.accepted)) | .[0].reused // "?"' "$READS_JSONL")
  prompt=$(jq -s -r 'map(select(.accepted)) | .[0].prompt_tokens // "?"' "$READS_JSONL")
  say "rehearsal: generated $gen tokens, prompt $prompt tokens, reused $reused"
  jq -s --arg stamp "$STAMP" --argjson gen "${gen:-0}" --argjson floor "$REHEARSE_MIN" \
    --argjson max_tokens "$MAXTOK" --arg corpus_dir "$CORPUS_DIR" --arg corpus_name "$CORPUS_NAME" \
    --argjson corpus_ctx "$CORPUS_CTX" --argjson longtg "$LONGTG" --arg engine "$engine" \
    --arg parity "$PARITY/parity.json" \
    '{stamp:$stamp, mode:"rehearse", engine:$engine,
      config:{max_tokens:$max_tokens, min_generated:$floor,
              long_response:{enabled:($longtg==1), corpus_dir:$corpus_dir, corpus_name:$corpus_name,
                             corpus_ctx:$corpus_ctx}},
      parity:$parity, reads:., generated:$gen, floor:$floor,
      status:(if $gen >= $floor then "PASS" else "BELOW FLOOR" end)}' "$READS_JSONL" >"$JSON"
  {
    printf '# TG rehearsal - ONE boot, ONE read (%s)\n\n' "$STAMP"
    printf 'Engine: %s\n\nCap: %s. Floor: %s actual generated tokens.\n\n' "$engine" "$MAXTOK" "$REHEARSE_MIN"
    printf -- '- generated: %s\n- prompt tokens: %s\n- reused prompt tokens: %s\n\n' "$gen" "$prompt" "$reused"
    if ((gen >= REHEARSE_MIN)); then
      printf 'RESULT: PASS - the workload reaches the floor; a full A/B may be launched.\n'
    else
      printf 'RESULT: BELOW FLOOR - %s < %s. Do not launch the A/B; the workload does not prove long TG.\n' "$gen" "$REHEARSE_MIN"
    fi
  } >"$MD"
  quiet_or_die 'the rehearsal'
  say "rehearsal report: $MD"
  say "rehearsal report: $JSON"
  ((rc == 0)) || exit 1
  ((gen >= REHEARSE_MIN)) || exit 4
  exit 0
fi

# ------------------------------------------------------------------------------------ guard leg
# One staged read with the guard armed. The fill seam is the only runtime observation: the guard
# prints where=expert_source:hit_fill.blob with in_pool=1 for the exact source pointer of that copy.
# The note's DONE-line grep is deliberately NOT used: no preserved log carries a DONE line (the
# server consumes it), and the judge line's generated/reused counts are the decode evidence.
if [[ $MODE == guardleg ]]; then
  engine=$STAGED_ENGINE
  bootdir=$OUT/boots/$STAMP-guardleg
  console=$OUT/logs/$STAMP-guardleg.log
  mkdir -p -- "$bootdir" || die 1 "cannot create $bootdir"
  quiet_or_die 'the previous boot'
  READS=1
  TOTAL_BOOTS=1
  boot_command "$bootdir" "$engine" on
  say "guard leg: ONE staged read, STRATA_PTR_GUARD=1, seam expert_source:hit_fill.blob"
  run_boot "guard leg $STAMP" "$console" "${CMD[@]}"
  rc=$?
  printf '%s\t%s\t%s\t%s\t%s\t%s\n' 1 guardleg "$engine" "$bootdir" "$console" "$rc" >>"$BOOTS_TSV"
  if ((rc == 0)); then
    reclaim_cache "$bootdir"
    parse_boot staged "$engine" 1 "$bootdir" "$REHEARSE_MIN"
  else
    say "guard leg boot failed (exit $rc); see $console"
    quiet_or_die 'the failed guard leg'
  fi
  seam_log=$(find "$bootdir/logs" -name 'ptrguard-*.engine.log' -type f -print -quit 2>/dev/null)
  seam_hits=0
  seam_pool=0
  if [[ -n $seam_log ]]; then
    seam_hits=$(grep -a -c 'where=expert_source:hit_fill.blob' "$seam_log" 2>/dev/null || true)
    seam_pool=$(grep -a -c 'where=expert_source:hit_fill.blob.*in_pool=1' "$seam_log" 2>/dev/null || true)
  fi
  seam_hits=${seam_hits:-0}
  seam_pool=${seam_pool:-0}
  admitted=$(grep -a -c 'expert-cache hits' "$seam_log" 2>/dev/null || true)
  admitted=${admitted:-0}
  gen=$(jq -s -r 'map(select(.accepted)) | .[0].generated // 0' "$READS_JSONL")
  jq -s --arg stamp "$STAMP" --arg engine "$engine" --arg seam_log "$seam_log" \
    --argjson seam_hits "$seam_hits" --argjson seam_pool "$seam_pool" \
    --argjson cache_lines "$admitted" --argjson gen "${gen:-0}" \
    --arg parity "$PARITY/parity.json" \
    '{stamp:$stamp, mode:"guard-leg", engine:$engine, seam:"expert_source:hit_fill.blob",
      seam_log:$seam_log, hit_fill_lines:$seam_hits, hit_fill_in_pool:$seam_pool,
      expert_cache_lines:$cache_lines, generated:$gen, parity:$parity,
      status:(if ($seam_hits > 0 and $seam_pool > 0) then "SEAM OBSERVED" else "SEAM ABSENT" end),
      reads:.}' "$READS_JSONL" >"$JSON"
  {
    printf '# Guarded one-leg check (%s)\n\n' "$STAMP"
    printf 'Engine: %s, one read, STRATA_PTR_GUARD=1.\n\n' "$engine"
    printf -- '- generated: %s\n- hit_fill.blob lines: %s\n- those with in_pool=1: %s\n' "$gen" "$seam_hits" "$seam_pool"
    printf -- '- preserved log: %s\n\n' "${seam_log:-none}"
    if ((seam_hits > 0 && seam_pool > 0)); then
      printf 'RESULT: SEAM OBSERVED - the hit-admit fill took a pool lease in this leg.\n'
    else
      printf 'RESULT: SEAM ABSENT - the guard did not see expert_source:hit_fill.blob in_pool=1.\n'
    fi
  } >"$MD"
  quiet_or_die 'the guard leg'
  say "guard-leg report: $MD"
  say "guard-leg report: $JSON"
  ((rc == 0)) || exit 1
  ((seam_hits > 0 && seam_pool > 0)) || exit 5
  exit 0
fi

# ------------------------------------------------------------------------------------------ run
FAILED=0
k=0
for ((b = 1; b <= BOOTS; b++)); do
  for arm in staged direct; do
    k=$((k + 1))
    engine=$(arm_engine "$arm")
    bootdir=$OUT/boots/$STAMP-$arm-b$b
    console=$OUT/logs/$STAMP-$arm-b$b.log
    mkdir -p -- "$bootdir" || die 1 "cannot create $bootdir"
    quiet_or_die 'the previous boot'
    boot_command "$bootdir" "$engine" off
    say "boot $k/$TOTAL_BOOTS: $arm engine=$engine"
    run_boot "boot $k/$TOTAL_BOOTS arm=$arm engine=$engine" "$console" "${CMD[@]}"
    rc=$?
    printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$k" "$arm" "$engine" "$bootdir" "$console" "$rc" >>"$BOOTS_TSV"
    if ((rc != 0)); then
      say "boot $k/$TOTAL_BOOTS ($arm) failed with exit $rc"
      # A hard-killed diag_boot can leave the pair running; quiet_or_die refuses and never
      # reclaims unless the box is idle. A failed boot's cache is left alone.
      quiet_or_die 'the failed boot'
      FAILED=1
      break 2
    fi
    reclaim_cache "$bootdir"
    if ((INTERRUPTED)); then FAILED=1; break 2; fi
    poison=$(boot_poison "$bootdir") || poison=''
    parse_boot "$arm" "$engine" "$b" "$bootdir" "$MIN_GEN" "$poison"
  done
done

((INTERRUPTED)) && quiet_or_die 'the interrupted boot'

# --------------------------------------------------------------------------------------- report
build_boots_json() {
  jq -R -s 'split("\n") | map(select(length > 0) | split("\t")
    | {n:(.[0]|tonumber), arm:.[1], engine:.[2], dir:.[3], console:.[4], rc:(.[5]|tonumber)})' \
    "$BOOTS_TSV"
}

write_run_json() {
  local boots
  boots=$(build_boots_json)
  jq -s --arg stamp "$STAMP" --argjson boots "$boots" \
    --arg staged_engine "$STAGED_ENGINE" --arg staged_sha "$STAGED_SHA" \
    --arg direct_engine "$DIRECT_ENGINE" --arg direct_sha "$DIRECT_SHA" \
    --argjson per_arm "$BOOTS" --argjson reads "$READS" --argjson max_tokens "$MAXTOK" \
    --argjson min_generated "$MIN_GEN" --argjson port "$PORT" --arg out "$OUT" \
    --arg corpus_dir "$CORPUS_DIR" --arg corpus_name "$CORPUS_NAME" \
    --argjson corpus_ctx "$CORPUS_CTX" --argjson longtg "$LONGTG" \
    --arg parity "$PARITY/parity.json" '
    def stats($arm):
      [ .[] | select(.arm == $arm and .role == "cold") ] as $all
      | [ $all[] | select(.accepted) ] as $ok
      | {reads: ($all | length), accepted: ($ok | length),
         rejected: [ $all[] | select(.accepted | not) | {boot, read, generated, tok_s, reason} ],
         tg_per_read: [ $ok[] | {boot, read, generated, tok_s} ],
         tg_mean: (if ($ok|length) > 0 then ([$ok[].tok_s] | add / ($ok|length)) else null end),
         tg_min: (if ($ok|length) > 0 then ([$ok[].tok_s] | min) else null end),
         tg_max: (if ($ok|length) > 0 then ([$ok[].tok_s] | max) else null end),
         pp_mean: (if ($ok|length) > 0 then ([$ok[].pp_tok_s] | add / ($ok|length)) else null end),
         mem: {max_rss_mib: ([$ok[].max_rss_mib] | map(select(. != null)) | if length > 0 then max else null end),
               min_avail_mib: ([$ok[].min_avail_mib] | map(select(. != null)) | if length > 0 then min else null end),
               max_swap_used_mib: ([$ok[].max_swap_used_mib] | map(select(. != null)) | if length > 0 then max else null end),
               max_vram_mib: ([ $ok[].vram | to_entries[] ] | group_by(.key)
                              | map({key: .[0].key, value: (map(.value) | max)}) | from_entries)}};
    def paired:
      . as $rows
      | ([ $rows[] | {boot, read} ] | unique_by([.boot, .read])) as $keys
      | [ $keys[] as $k
          | ([ $rows[] | select(.arm == "staged" and .role == "cold" and .boot == $k.boot and .read == $k.read) ] | .[0]) as $s
          | ([ $rows[] | select(.arm == "direct" and .role == "cold" and .boot == $k.boot and .read == $k.read) ] | .[0]) as $d
          | if $s == null or $d == null then {boot:$k.boot, read:$k.read, formed:false, why:"a record is missing"}
            elif ($s.accepted|not) then {boot:$k.boot, read:$k.read, formed:false, why:("staged rejected: " + $s.reason)}
            elif ($d.accepted|not) then {boot:$k.boot, read:$k.read, formed:false, why:("direct rejected: " + $d.reason)}
            else {boot:$k.boot, read:$k.read, formed:true, staged:$s.tok_s, direct:$d.tok_s,
                  delta:($s.tok_s - $d.tok_s)} end
        ] as $all
      | [ $all[] | select(.formed) ] as $p
      | [ $p[].delta ] as $ds
      | (if ($ds|length) > 0 then ([$ds[]] | add / ($ds|length)) else null end) as $mean
      | {requested:($per_arm * $reads), formed:($p|length), pairs:$p,
         mean:$mean,
         min:(if ($ds|length) > 0 then ($ds|min) else null end),
         max:(if ($ds|length) > 0 then ($ds|max) else null end),
         spread:(if ($ds|length) > 0 then (($ds|max) - ($ds|min)) else null end),
         stdev:(if ($ds|length) > 1 then ((([ $ds[] | (. - $mean) * (. - $mean) ] | add) / (($ds|length) - 1)) | sqrt) else null end),
         not_formed:[ $all[] | select(.formed|not) ]};
    . as $rows
    | (stats("staged")) as $s | (stats("direct")) as $d | ($rows | paired) as $p
    | {stamp:$stamp, mode:"run",
       status:(if ($p.formed == $p.requested and $s.accepted == $s.reads and $d.accepted == $d.reads
                  and ([ $boots[] | select(.rc != 0) ] | length) == 0)
               then "COMPLETE" else "INCOMPLETE" end),
       config:{tuple:"arm A for both variants", port:$port, boots_per_arm:$per_arm,
               reads_per_boot:$reads, max_tokens:$max_tokens, min_generated:$min_generated,
               long_response:{enabled:($longtg==1), corpus_dir:$corpus_dir, corpus_name:$corpus_name,
                              corpus_ctx:$corpus_ctx},
               arms:{staged:{engine:$staged_engine, sha256:$staged_sha},
                     direct:{engine:$direct_engine, sha256:$direct_sha}}},
       parity:$parity, boots:$boots,
       arms:{staged:$s, direct:$d}, reads:$rows, pairs:$p}' "$READS_JSONL" >"$JSON"
}

write_run_md() {
  local arm status
  status=$(jq -r '.status' "$JSON")
  {
    printf '# TG A/B - staged refill vs direct pool copy (%s)\n\n' "$STAMP"
    printf '**STATUS: %s**\n\n' "$status"
    if [[ $status == INCOMPLETE ]]; then
      printf '> The requested sample set was not fully measured. The per-arm means below are shown'
      printf ' for completeness only: no comparative conclusion may be drawn from them.\n\n'
    fi
    printf 'Both variants boot the SAME arm A tuple; only the engine executable differs (CPU parity'
    printf ' gate passed, see %s).\n\n' "$PARITY/parity.json"
    printf '## Configuration\n\n| item | value |\n|---|---|\n'
    printf '| boots per arm | %s |\n| reads per boot | %s |\n| max tokens | %s |\n' "$BOOTS" "$READS" "$MAXTOK"
    printf '| minimum generated | %s |\n' "$MIN_GEN"
    printf '| long-response corpus | %s |\n' "$(jq -r '.config.long_response | if .enabled then "\(.corpus_dir)/\(.corpus_name)-seed<1730+i>.ctx\(.corpus_ctx).bin" else "off (frozen alt58k)" end' "$JSON")"
    printf '| staged engine | %s (sha256 %s...) |\n' "$STAGED_ENGINE" "${STAGED_SHA:0:8}"
    printf '| direct engine | %s (sha256 %s...) |\n' "$DIRECT_ENGINE" "${DIRECT_SHA:0:8}"
    printf '| port | %s |\n\n' "$PORT"
    printf '## Boots (interleaved)\n\n| # | arm | engine | rc | console |\n|---|---|---|---|---|\n'
    jq -r '.boots[] | "| \(.n) | \(.arm) | \(.engine) | \(.rc) | \(.console) |"' "$JSON"
    printf '\n## Per read\n\n| arm | boot | read | role | prompt tok | reused | generated | TG tok/s | PP tok/s | wall s | max RSS | min avail | max swap | VRAM | accepted |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|\n'
    jq -r '.reads[] | "| \(.arm) | \(.boot) | \(.read) | \(.role) | \(.prompt_tokens // "-") | \(.reused // "-") | \(.generated // "-") | \(.tok_s // "-") | \(.pp_tok_s // "-") | \(.wall_s // "-") | \(.max_rss_mib // "-") | \(.min_avail_mib // "-") | \(.max_swap_used_mib // "-") | \(.vram // {} | to_entries | sort_by(.key) | map("\(.key)=\(.value)") | join(" ")) | \(if .accepted then "yes" else "no: " + .reason end) |"' "$JSON"
    printf '\n## Per arm\n\n'
    for arm in staged direct; do
      printf '### %s\n\n' "$arm"
      jq -r --arg arm "$arm" '
        def r2: ((. * 100) | round) / 100;
        .arms[$arm] as $a
        | "\($arm): \($a.accepted) of \($a.reads) accepted; " +
          (if $a.accepted == 0 then "TG not priced"
           else "TG mean \($a.tg_mean|r2) tok/s (per read " +
                ([ $a.tg_per_read[] | "b\(.boot)r\(.read) \(.tok_s)" ] | join(", ")) +
                "); PP mean \($a.pp_mean|r2) tok/s; max RSS \($a.mem.max_rss_mib) MiB; " +
                "min avail \($a.mem.min_avail_mib) MiB; max swap \($a.mem.max_swap_used_mib) MiB" end)' "$JSON"
      printf '\n'
      jq -r --arg arm "$arm" '.arms[$arm].rejected[] | "  - boot \(.boot) read \(.read): \(.reason) (generated \(.generated // "n/a"), \(.tok_s // "n/a") tok/s; kept, excluded)"' "$JSON"
      printf '\n'
    done
    printf '## Paired difference (staged minus direct)\n\n'
    jq -r '.pairs as $p | "pairs formed \($p.formed) of \($p.requested)"' "$JSON"
    printf '\n'
    if [[ $(jq -r '.pairs.formed' "$JSON") != 0 ]]; then
      printf '| pair | staged | direct | delta |\n|---|---|---|---|\n'
      jq -r 'def r2: ((. * 100) | round) / 100; .pairs.pairs[] | "| \(.boot)/\(.read) | \(.staged|r2) | \(.direct|r2) | \(.delta|r2) |"' "$JSON"
      printf '\n'
      jq -r 'def r2: ((. * 100) | round) / 100; .pairs.pairs | [ .[].delta ] as $d
        | (if ($d|length) > 0 then ([$d[]] | add / ($d|length)) else null end) as $m
        | "mean \($m|r2) tok/s over \($d|length) pair(s); min \($d|min|r2), max \($d|max|r2), spread \(($d|max)-($d|min)|r2), stdev \(if ($d|length) > 1 then ((([ $d[] | (. - $m) * (. - $m) ] | add) / (($d|length) - 1)) | sqrt | r2) else "n/a" end)"' "$JSON"
      printf '\n'
    fi
    jq -r '.pairs.not_formed[] | "- pair \(.boot)/\(.read) not formed: \(.why)"' "$JSON"
    printf '\n## Continuation requests (practical 1024tg, secondary observation only)\n\n'
    if [[ $(jq -r '[.reads[] | select(.role == "continuation")] | length' "$JSON") == 0 ]]; then
      printf 'None recorded: every read ended inside the cold request (one judge line).\n\n'
    else
      printf '| arm | boot | read | prompt tok | reused | generated | TG tok/s | PP tok/s |\n|---|---|---|---|---|---|---|---|\n'
      jq -r '.reads[] | select(.role == "continuation") | "| \(.arm) | \(.boot) | \(.read) | \(.prompt_tokens) | \(.reused) | \(.generated) | \(.tok_s) | \(.pp_tok_s) |"' "$JSON"
      printf '\nThese are the KV-reusing second requests that finish the decode: never averaged with the cold read, and their absence never fails a read.\n\n'
    fi
    printf '\n## Limits\n\n'
    printf -- '- A decode rate is only comparable with its memory cost; both are in the per-read table.\n'
    printf -- '- Every boot is a cold prefill; each read position has its own corpus seed, so no two reads share bytes.\n'
    printf -- '- Boot state is not corrected for; interleaving spreads it over both arms.\n'
    printf -- '- Each record sha256/exe is checked against the pinned arm before its rate is used.\n'
    printf -- "- Disk: prereq0 needs >= 40 GiB free before each boot; this harness deletes that boot's regenerable cache/ after it stops (logs/records/run kept). The gate is unchanged.\n"
    printf -- '- Residual risk: long-context (239k+) is untested territory on this build. A non-finite result, if one appears, is a NEW defect that stops the sequence for investigation (parent decision), not a known class. A non-finite leg is reported and excluded; the harness does not retry, the server itself may retry once at n==0 (#879), and no budget is switched.\n'
    printf -- '- Decode floor, not answer length: the cold line generates the thinking segment first (the real boot capped thinking at 512 of max_tokens 1024, so line 1 was 514 tokens). The cold TG figure is thinking-segment speed; the answer is the continuation row (494 at ~25.1 tok/s). Never read the cold TG as answer-generation speed.\n'
    printf -- '- A window with 3+ judge lines is rejected loudly (INCOMPLETE, exit 3): if a second legitimate continuation appears (another budget cap), the window fails honestly instead of silently pricing it.\n'
    printf -- '- Limit: the driver HTTP timeout is 1800 s at 80k+ context. A very slow boot can hit it and fail the boot (exit 1) rather than produce a wrong rate.\n'
  } >"$MD"
}

write_run_json
write_run_md
STATUS=$(jq -r '.status' "$JSON")
FORMED=$(jq -r '.pairs.formed' "$JSON")
REQUESTED=$(jq -r '.pairs.requested' "$JSON")
say "report: $MD"
say "report: $JSON"
say "boots run: $(wc -l <"$BOOTS_TSV")/$TOTAL_BOOTS; pairs formed $FORMED/$REQUESTED; STATUS $STATUS"

if ((FAILED == 1)); then
  say 'FAILED: a boot did not complete cleanly; the report covers only what ran.'
  exit 1
fi
if [[ $STATUS != COMPLETE ]]; then
  say 'INCOMPLETE: the requested sample set was not fully measured; no comparative conclusion is claimed.'
  exit 3
fi
say 'COMPLETE: every read accepted and every pair formed'
exit 0
