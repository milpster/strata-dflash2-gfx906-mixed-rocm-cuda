#!/usr/bin/env bash
# tg_ab.sh - interleaved A/B of DECODE (TG) throughput: staging an expert refill through pinned
# memory versus the pre-fix binary that copied straight from the pool.
#
# Question: what does the pinned staging buffer cost per generated token?
#
# Arms, pinned by sha256 (a mismatch refuses the run before any boot):
#   staged  /mnt/srcds/Strata-wt-helper-ipc/build-906/strata       20b86c87...
#   direct  /mnt/srcds/Strata-wt-prefix/build-906-prefix/strata    c21bba2c...  (pre-fix: its
#           staging guards are STRATA_USE_HIP-only and it has no ring strings)
#
# Every boot is one diag_boot.sh invocation:
#   diag_boot.sh --run --fresh --guard off --arm <A|B> --reads N --max-tokens 256 --engine <binary>
# so each read is one cold ~58k prefill followed by a 256-token decode, and the engine's judge line
# carries that read's decode rate: "N generated in T ms (G tok/s)".
#
# The arms are INTERLEAVED, one boot at a time: staged, direct, staged, direct ... Drift in the box
# (page cache, swap, clocks, the game) then lands on both arms instead of on one of them. All of one
# arm is never run before the other.
#
# Only each boot's OWN artefacts are parsed: the ab9_driver record for that read (wall, max_rss_mib,
# min_avail_mib, max_swap_used_mib, per-card max_vram_mib, engine identity) and the judge line inside
# that record's own engine-log byte window. There is no whole-directory grep and no window key.
#
# Memory is always reported next to the rate (operator rule): a TG claim never travels alone.
#
# What it writes (all under bench/fault-va/out/tg-ab, which is gitignored):
#   <stamp>.md, <stamp>.json                 the report
#   logs/<stamp>-<arm>-b<N>.log              that boot's console
#   boots/<stamp>-<arm>-b<N>/                that boot's FAULT_VA_DIAG_ROOT: diag_boot's config,
#                                            plan, sockets, cache, records and logs live there
#   data/<stamp>.reads.jsonl, .boots.tsv     the parsed rows
#
# Modes: --dry-run (default) prints every command and writes only the summary skeleton, as
# <stamp>-dryrun.md/.json. --run performs it.
#
# It never boots or kills on its own: diag_boot.sh boots, pins stage threads, fires the reads and
# stops the pair by exact pid. This script has NO kill path of its own.
#
# Exit: 0 ok (a report with at least one pair), 2 usage, 1 a preflight refusal (sha, port, engine),
#       a boot failure or an unclean boot, or no pair could be formed.
set -uo pipefail

HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)

STAGED_ENGINE=/mnt/srcds/Strata-wt-helper-ipc/build-906/strata
STAGED_SHA=20b86c871d07aa7abdc3d68c0cccd8abfcba9b94e56d527fd77abb43dcb182db
DIRECT_ENGINE=/mnt/srcds/Strata-wt-prefix/build-906-prefix/strata
DIRECT_SHA=c21bba2c205dacae9c0e6c27ab527b38d634322e0e28b9359818ec11815d7a3b

PORT=8009
MODE=dry
BOOTS=2
READS=2
MAXTOK=256
MIN_GEN=64

DIAG_BOOT=$HERE/diag_boot.sh
FIXTURE=0
# A test-only hook. Without TG_AB_FIXTURE=1 a substituted diag_boot is refused, so a stray
# environment variable can never turn a real timing window into a synthetic one.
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
usage: tg_ab.sh [--dry-run|--run] [--boots-per-arm N] [--reads N] [--max-tokens N]
                [--min-generated N] [--help]

  --dry-run            (default) print every command it would run; write only the summary skeleton.
  --run                boot, measure, parse, report.
  --boots-per-arm N    interleaved boots per arm, 1..12 (default 2). The arms alternate.
  --reads N            cold reads per boot, 1..7 (default 2); diag_boot's own limit.
  --max-tokens N       generated tokens per read, 1..2048 (default 256).
  --min-generated N    a read below this many generated tokens is reported and kept out of the
                       means (default 64): an EOS-short decode cannot price TG.

  Fixture only: TG_AB_DIAG_BOOT=<stub diag_boot.sh> with TG_AB_FIXTURE=1, and TG_AB_OUT=<dir>.
USAGE
}

while (($#)); do
  case $1 in
    --dry-run) MODE=dry; shift ;;
    --run) MODE=run; shift ;;
    --boots-per-arm)
      (($# >= 2)) || die 2 '--boots-per-arm needs a count'
      BOOTS=$2; shift 2 ;;
    --reads)
      (($# >= 2)) || die 2 '--reads needs a count'
      READS=$2; shift 2 ;;
    --max-tokens)
      (($# >= 2)) || die 2 '--max-tokens needs a count'
      MAXTOK=$2; shift 2 ;;
    --min-generated)
      (($# >= 2)) || die 2 '--min-generated needs a count'
      MIN_GEN=$2; shift 2 ;;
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
((MIN_GEN <= 2048)) || die 2 "--min-generated $MIN_GEN is outside 1..2048"

# A report must never land in the frozen measurement window, whatever a caller passes.
case $OUT in
  *port-ab-20261123*) die 2 "refusing to write into the frozen window tree: $OUT" ;;
esac

STAMP=$(date +%Y%m%d-%H%M%S)
[[ $MODE == dry ]] && STAMP=$STAMP-dryrun

MD=$OUT/$STAMP.md
JSON=$OUT/$STAMP.json
READS_JSONL=$OUT/data/$STAMP.reads.jsonl
BOOTS_TSV=$OUT/data/$STAMP.boots.tsv

TOTAL_BOOTS=$((BOOTS * 2))

# ------------------------------------------------------------------ /proc identity, never a sweep
# The same rule diag_boot.sh's serving_pids uses: an executable named strata or strata-* is a
# serving engine (or the launcher that becomes one).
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

# ------------------------------------------------------------------------------------ preflight
mkdir -p -- "$OUT" || die 1 "cannot create $OUT"

say "tg_ab: mode $MODE, $TOTAL_BOOTS interleaved boots ($BOOTS per arm), $READS read(s) of $MAXTOK generated tokens per boot"
say "out root: $OUT"
[[ $FIXTURE == 1 ]] && say "FIXTURE: diag_boot is the stub $DIAG_BOOT; no boot, no GPU query"

command -v jq >/dev/null 2>&1 || die 1 'jq is required to read the driver records'
command -v sha256sum >/dev/null 2>&1 || die 1 'sha256sum is required to pin the two engines'
[[ -f $DIAG_BOOT && -x $DIAG_BOOT ]] || die 1 "diag_boot.sh is missing or not executable: $DIAG_BOOT"

check_engine() {  # $1 label, $2 path, $3 pinned sha256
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

if [[ $FIXTURE == 1 ]]; then
  say '  box-state gates (port, serving engine) skipped: fixture mode'
elif [[ $MODE == run ]]; then
  command -v ss >/dev/null 2>&1 || die 1 "ss is required to prove port $PORT is free"
  if port_listening; then
    die 1 "port $PORT is already bound: stop the serving pair before a TG A/B"
  fi
  pids=$(serving_pids)
  if [[ -n $pids ]]; then
    printf '%s\n' "$pids" >&2
    die 1 'a stratum engine is already running: the pre-boot state is not clean'
  fi
  say "  port $PORT free; no stratum engine serving"
else
  # Informative only: a dry run must be usable while prod is up, so it reports, not refuses.
  if command -v ss >/dev/null 2>&1 && port_listening; then
    say "  port $PORT is LISTENING (a --run would refuse until the pair is stopped)"
  else
    say "  port $PORT looks free"
  fi
  pids=$(serving_pids)
  if [[ -n $pids ]]; then
    say "  a stratum engine is running (a --run would refuse): $(printf '%s' "$pids" | tr '\n' ' ')"
  else
    say '  no stratum engine running'
  fi
fi

# ------------------------------------------------------------------------------------- boot plan
# Built once and used by both modes, so the printed commands cannot drift from the executed ones.
boot_command() {  # $1 boot dir, $2 arm letter, $3 engine
  CMD=(env "FAULT_VA_DIAG_ROOT=$1" "$DIAG_BOOT" --run --fresh --guard off \
    --arm "$2" --reads "$READS" --max-tokens "$MAXTOK" --engine "$3")
}

arm_letter() { if [[ $1 == staged ]]; then printf 'A'; else printf 'B'; fi; }
arm_engine() { if [[ $1 == staged ]]; then printf '%s' "$STAGED_ENGINE"; else printf '%s' "$DIRECT_ENGINE"; fi; }
arm_sha() { if [[ $1 == staged ]]; then printf '%s' "$STAGED_SHA"; else printf '%s' "$DIRECT_SHA"; fi; }

# -------------------------------------------------------------------------------------- dry run
write_dry_md() {
  local b arm engine bootdir console r k=0
  {
    printf '# TG A/B - staged refill vs direct pool copy - **dry run** (%s)\n\n' "$STAMP"
    printf 'No boot, no GPU query, no VRAM read, no clock change. Nothing was measured; this is the summary skeleton.\n\n'
    printf '## Configuration\n\n| item | value |\n|---|---|\n'
    printf '| stamp | %s |\n' "$STAMP"
    printf '| mode | dry run |\n'
    printf '| boots per arm | %s (interleaved staged/direct) |\n' "$BOOTS"
    printf '| reads per boot | %s, each a cold ~58k prefill + %s generated tokens |\n' "$READS" "$MAXTOK"
    printf '| minimum generated for a priceable read | %s |\n' "$MIN_GEN"
    printf '| port | %s |\n' "$PORT"
    printf '| staged engine | %s (sha256 %s...) |\n' "$STAGED_ENGINE" "${STAGED_SHA:0:8}"
    printf '| direct engine | %s (sha256 %s...) |\n' "$DIRECT_ENGINE" "${DIRECT_SHA:0:8}"
    printf '| out root | %s |\n\n' "$OUT"
    printf 'Clocks are fixed by the operator; this script never changes them.\n\n'
    printf '## Commands (one diag_boot.sh at a time, arms interleaved)\n\n'
    printf '```\n'
    for ((b = 1; b <= BOOTS; b++)); do
      for arm in staged direct; do
        engine=$(arm_engine "$arm")
        k=$((k + 1))
        bootdir=$OUT/boots/$STAMP-$arm-b$b
        console=$OUT/logs/$STAMP-$arm-b$b.log
        boot_command "$bootdir" "$(arm_letter "$arm")" "$engine"
        printf '+'; printf ' %q' "${CMD[@]}"; printf '\n'
        printf '    # boot %s/%s, console -> %s\n' "$k" "$TOTAL_BOOTS" "$console"
        printf '    # diag tree -> %s/  (configs, plan, cache, sockets, records, logs)\n' "$bootdir"
        for ((r = 1; r <= READS; r++)); do
          printf '    # read %s record -> %s/records/%s-cold%s-<stamp>.json\n' \
            "$r" "$bootdir" "$(arm_letter "$arm")" "$r"
        done
      done
    done
    printf '```\n\n## Output paths (all under %s)\n\n' "$OUT"
    printf -- '- %s\n- %s\n- %s\n- %s\n' "$MD" "$JSON" "$READS_JSONL" "$BOOTS_TSV"
    printf -- '- %s/logs/<stamp>-<arm>-b<N>.log (one per boot)\n' "$OUT"
    printf -- '- %s/boots/<stamp>-<arm>-b<N>/ (one diag tree per boot)\n' "$OUT"
    printf '\n## Results\n\n_(dry run: nothing measured)_\n'
  } >"$MD"
}

write_dry_json() {
  local b arm engine bootdir console boots='[]' k=0
  for ((b = 1; b <= BOOTS; b++)); do
    for arm in staged direct; do
      engine=$(arm_engine "$arm")
      k=$((k + 1))
      bootdir=$OUT/boots/$STAMP-$arm-b$b
      console=$OUT/logs/$STAMP-$arm-b$b.log
      boots=$(jq -c --argjson n "$k" --arg arm "$arm" --arg engine "$engine" \
        --arg dir "$bootdir" --arg console "$console" \
        '. + [{n:$n, arm:$arm, engine:$engine, dir:$dir, console:$console}]' <<<"$boots")
    done
  done
  jq -n --arg stamp "$STAMP" --argjson boots "$boots" \
    --arg staged_engine "$STAGED_ENGINE" --arg staged_sha "$STAGED_SHA" \
    --arg direct_engine "$DIRECT_ENGINE" --arg direct_sha "$DIRECT_SHA" \
    --argjson per_arm "$BOOTS" --argjson reads "$READS" --argjson max_tokens "$MAXTOK" \
    --argjson min_generated "$MIN_GEN" --argjson port "$PORT" --arg out "$OUT" \
    '{stamp:$stamp, mode:"dry-run",
      config:{port:$port, boots_per_arm:$per_arm, reads_per_boot:$reads,
              max_tokens:$max_tokens, min_generated:$min_generated, out:$out,
              clocks:"operator-fixed; this script never changes them",
              arms:{staged:{engine:$staged_engine, sha256:$staged_sha},
                    direct:{engine:$direct_engine, sha256:$direct_sha}}},
      boots:$boots, reads:[], arms:{staged:null, direct:null},
      pairs:{n:0, pairs:[], not_formed:[]}}' >"$JSON"
}

if [[ $MODE == dry ]]; then
  write_dry_md
  write_dry_json
  say "summary skeleton: $MD"
  say "summary skeleton: $JSON"
  say 'dry run: nothing booted, nothing measured'
  exit 0
fi

mkdir -p -- "$OUT/logs" "$OUT/boots" "$OUT/data" || die 1 "cannot create the log tree under $OUT"
: >"$READS_JSONL"
: >"$BOOTS_TSV"

# ---------------------------------------------------------------------------------- read parsing
JUDGE_RE='strata serve: prompt ([0-9]+) tokens = ([0-9]+) reused \+ ([0-9]+)( of ([0-9]+))? read in ([0-9]+) ms \(([0-9.]+) tok/s\), ([0-9]+) generated in ([0-9]+) ms \(([0-9.]+) tok/s\)'

record_one() {  # $1 arm, $2 engine, $3 boot, $4 read, $5 reason-or-empty, then jq value args
  local arm=$1 engine=$2 boot=$3 idx=$4 reason=$5
  shift 5
  local accepted=false
  [[ -z $reason ]] && accepted=true
  jq -nc --arg arm "$arm" --arg engine "$engine" --argjson boot "$boot" --argjson read "$idx" \
    --argjson accepted "$accepted" --arg reason "$reason" "$@" \
    '{arm:$arm, engine:$engine, boot:$boot, read:$read, accepted:$accepted, reason:$reason,
      record:$record, elog:$elog, generated:$generated, tok_s:$tok_s, pp_tok_s:$pp_tok_s,
      prompt_tokens:$prompt_tokens, wall_s:$wall_s, max_rss_mib:$max_rss_mib,
      min_avail_mib:$min_avail_mib, max_swap_used_mib:$max_swap_used_mib, vram:$vram}' \
    >>"$READS_JSONL"
}

parse_boot() {  # $1 arm, $2 engine, $3 boot number, $4 boot dir
  local arm=$1 engine=$2 boot=$3 bootdir=$4
  local idx rec start end elog want_exe got_exe got_sha window count line reason
  local gen='' tps='' pp='' prompt='' wall='' rss='' avail='' swap='' vram='{}'

  want_exe=$(readlink -f -- "$engine" 2>/dev/null) || want_exe=$engine

  for ((idx = 1; idx <= READS; idx++)); do
    reason=''
    gen='' tps='' pp='' prompt='' wall='' rss='' avail='' swap='' vram='{}'
    rec='' elog=''

    # One read's records live in this boot's own tree. set -- avoids an array-length expansion.
    shopt -s nullglob
    set -- "$bootdir"/records/*-cold"$idx"-*.json
    shopt -u nullglob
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
      if [[ ! $start =~ ^[0-9]+$ || ! $end =~ ^[0-9]+$ ]] || ((end <= start)); then
        reason="the record has no usable engine-log window (elog_start=$start elog_end=$end)"
      elif [[ -z $got_sha ]]; then
        reason='the record carries no engine sha256, so the binary behind the rate is unknown'
      elif [[ $got_sha != "$(arm_sha "$arm")" ]]; then
        reason="the record's engine sha256 ${got_sha:0:8}... is not the pinned $arm build"
      elif [[ -z $got_exe ]]; then
        reason='the record carries no engine_exe'
      elif [[ $(readlink -f -- "$got_exe" 2>/dev/null || printf '%s' "$got_exe") != "$want_exe" ]]; then
        reason="the record's engine_exe '$got_exe' is not this arm's binary $engine"
      fi
    fi

    if [[ -z $reason ]]; then
      # This read's own byte window, taken from the record. No whole-directory grep.
      window=$(tail -c +"$((start + 1))" -- "$elog" 2>/dev/null | head -c "$((end - start))" \
        | tr -d '\000' || true)
      count=$(printf '%s\n' "$window" | grep -a -c 'strata serve: prompt' || true)
      count=${count:-0}
      if ((count != 1)); then
        reason="$count judge lines in this read's engine-log window (want exactly 1): $elog bytes $start..$end"
      else
        line=$(printf '%s\n' "$window" | grep -a -m1 'strata serve: prompt')
        if [[ $line =~ $JUDGE_RE ]]; then
          prompt=${BASH_REMATCH[1]}
          pp=${BASH_REMATCH[7]}
          gen=${BASH_REMATCH[8]}
          tps=${BASH_REMATCH[10]}
        else
          reason='the judge line in this read window does not parse'
        fi
      fi
    fi

    if [[ -z $reason ]] && ((gen < MIN_GEN)); then
      reason="$gen generated < $MIN_GEN; an EOS-short decode cannot price TG"
    fi

    record_one "$arm" "$engine" "$boot" "$idx" "$reason" \
      --argjson generated "${gen:-null}" --argjson tok_s "${tps:-null}" \
      --argjson pp_tok_s "${pp:-null}" --argjson prompt_tokens "${prompt:-null}" \
      --argjson wall_s "${wall:-null}" --argjson max_rss_mib "${rss:-null}" \
      --argjson min_avail_mib "${avail:-null}" --argjson max_swap_used_mib "${swap:-null}" \
      --argjson vram "$vram" --arg record "$rec" --arg elog "$elog"

    if [[ -z $reason ]]; then
      say "  read $idx/$READS: $gen generated at $tps tok/s, prefill $pp tok/s - accepted"
    else
      say "  read $idx/$READS: REJECTED - $reason"
    fi
  done
}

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
    boot_command "$bootdir" "$(arm_letter "$arm")" "$engine"
    say "boot $k/$TOTAL_BOOTS: $arm (arm $(arm_letter "$arm")) engine=$engine"
    {
      printf '# %s boot %s/%s arm=%s arm_letter=%s engine=%s\n' \
        "$STAMP" "$k" "$TOTAL_BOOTS" "$arm" "$(arm_letter "$arm")" "$engine"
      printf '+'; printf ' %q' "${CMD[@]}"; printf '\n'
      "${CMD[@]}" 2>&1
    } | tee -a -- "$console"
    rc=${PIPESTATUS[0]}
    printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$k" "$arm" "$engine" "$bootdir" "$console" "$rc" >>"$BOOTS_TSV"
    if ((rc != 0)); then
      say "boot $k/$TOTAL_BOOTS ($arm) failed with exit $rc; diag_boot's own stop ran."
      say 'the A/B stops here: a faulted or unclean boot cannot price TG.'
      FAILED=1
      break 2
    fi
    parse_boot "$arm" "$engine" "$b" "$bootdir"
  done
done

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
    --argjson min_generated "$MIN_GEN" --argjson port "$PORT" --arg out "$OUT" '
    def stats($arm):
      [ .[] | select(.arm == $arm) ] as $all
      | [ $all[] | select(.accepted) ] as $ok
      | {reads: ($all | length),
         accepted: ($ok | length),
         rejected: [ $all[] | select(.accepted | not) | {boot, read, generated, tok_s, reason} ],
         tg_per_read: [ $ok[] | {boot, read, generated, tok_s} ],
         tg_mean: (if ($ok|length) > 0 then ([$ok[].tok_s] | add / ($ok|length)) else null end),
         tg_min: (if ($ok|length) > 0 then ([$ok[].tok_s] | min) else null end),
         tg_max: (if ($ok|length) > 0 then ([$ok[].tok_s] | max) else null end),
         pp_per_read: [ $ok[] | {boot, read, pp_tok_s} ],
         pp_mean: (if ($ok|length) > 0 then ([$ok[].pp_tok_s] | add / ($ok|length)) else null end),
         wall_mean: (if ($ok|length) > 0 then ([$ok[].wall_s] | add / ($ok|length)) else null end),
         mem: {max_rss_mib: ([$ok[].max_rss_mib] | map(select(. != null)) | if length > 0 then max else null end),
               min_avail_mib: ([$ok[].min_avail_mib] | map(select(. != null)) | if length > 0 then min else null end),
               max_swap_used_mib: ([$ok[].max_swap_used_mib] | map(select(. != null)) | if length > 0 then max else null end),
               max_vram_mib: ([ $ok[].vram | to_entries[] ] | group_by(.key)
                              | map({key: .[0].key, value: (map(.value) | max)}) | from_entries)}};
    def paired:
      . as $reads
      | ([ $reads[] | {boot, read} ] | unique_by([.boot, .read])) as $keys
      | [ $keys[] as $k
          | ([ $reads[] | select(.arm == "staged" and .boot == $k.boot and .read == $k.read) ] | .[0]) as $s
          | ([ $reads[] | select(.arm == "direct" and .boot == $k.boot and .read == $k.read) ] | .[0]) as $d
          | if $s == null then {boot:$k.boot, read:$k.read, formed:false,
                                why:"no staged record for this boot/read"}
            elif $d == null then {boot:$k.boot, read:$k.read, formed:false,
                                  why:"no direct record for this boot/read"}
            elif ($s.accepted | not) then {boot:$k.boot, read:$k.read, formed:false,
                                           why:("staged rejected: " + $s.reason)}
            elif ($d.accepted | not) then {boot:$k.boot, read:$k.read, formed:false,
                                           why:("direct rejected: " + $d.reason)}
            else {boot:$k.boot, read:$k.read, formed:true,
                  staged:$s.tok_s, direct:$d.tok_s, delta:($s.tok_s - $d.tok_s)}
            end
        ] as $all
      | [ $all[] | select(.formed) ] as $p
      | [ $p[].delta ] as $ds
      | (if ($ds|length) > 0 then ([$ds[]] | add / ($ds|length)) else null end) as $m
      | {n: ($p | length), pairs: $p, not_formed: [ $all[] | select(.formed | not) ],
         mean: $m,
         min: (if ($ds|length) > 0 then ($ds | min) else null end),
         max: (if ($ds|length) > 0 then ($ds | max) else null end),
         spread: (if ($ds|length) > 0 then (($ds | max) - ($ds | min)) else null end),
         stdev: (if ($ds|length) > 1 then ((([ $ds[] | (. - $m) * (. - $m) ] | add) / (($ds|length) - 1)) | sqrt) else null end)};
    . as $reads
    | {stamp:$stamp, mode:"run",
       config:{port:$port, boots_per_arm:$per_arm, reads_per_boot:$reads,
               max_tokens:$max_tokens, min_generated:$min_generated, out:$out,
               clocks:"operator-fixed; this script never changes them",
               arms:{staged:{engine:$staged_engine, sha256:$staged_sha},
                     direct:{engine:$direct_engine, sha256:$direct_sha}}},
       boots:$boots,
       arms:{staged:stats("staged"), direct:stats("direct")},
       reads:$reads,
       pairs:($reads | paired)}' "$READS_JSONL" >"$JSON"
}

arm_line() {  # $1 arm
  jq -r --arg arm "$1" '
    def r2: ((. * 100) | round) / 100;
    .arms[$arm] as $a
    | ($a.mem.max_vram_mib | to_entries | sort_by(.key)
       | map("\(.key)=\(.value) MiB") | join(", ")) as $vram
    | if $a.accepted == 0 then
        "\($arm): no accepted read of \($a.reads); TG not priced (see the rejected reads below)"
      else
        "\($arm): \($a.accepted) of \($a.reads) reads accepted; TG mean \($a.tg_mean | r2) tok/s (per read: " +
        ([ $a.tg_per_read[] | "b\(.boot)r\(.read) \(.tok_s)" ] | join(", ")) +
        "); PP mean \($a.pp_mean | r2) tok/s; max RSS \($a.mem.max_rss_mib) MiB; min available " +
        "\($a.mem.min_avail_mib) MiB; max swap \($a.mem.max_swap_used_mib) MiB; per-card max VRAM " +
        (if $vram == "" then "none reported" else $vram end)
      end' "$JSON"
}

rejected_lines() {  # $1 arm
  jq -r --arg arm "$1" '
    .arms[$arm].rejected[]
    | "  - boot \(.boot) read \(.read): \(.reason) (generated \(.generated // "n/a"), reported \(.tok_s // "n/a") tok/s; excluded from the mean)"' \
    "$JSON"
}

write_run_md() {
  local arm
  {
    printf '# TG A/B - staged refill vs direct pool copy (%s)\n\n' "$STAMP"
    printf 'Interleaved single-boot A/B: each boot is one diag_boot.sh --run --fresh --guard off --reads %s --max-tokens %s, so each read is a cold ~58k prefill and a %s-token decode.\n\n' \
      "$READS" "$MAXTOK" "$MAXTOK"
    printf '## Configuration\n\n| item | value |\n|---|---|\n'
    printf '| boots per arm | %s (staged, direct, staged, direct ...) |\n' "$BOOTS"
    printf '| reads per boot | %s |\n' "$READS"
    printf '| max tokens per read | %s |\n' "$MAXTOK"
    printf '| minimum generated for a priceable read | %s |\n' "$MIN_GEN"
    printf '| staged engine | %s (sha256 %s...) |\n' "$STAGED_ENGINE" "${STAGED_SHA:0:8}"
    printf '| direct engine | %s (sha256 %s...) |\n' "$DIRECT_ENGINE" "${DIRECT_SHA:0:8}"
    printf '| port | %s |\n' "$PORT"
    printf '| clocks | operator-fixed; this script never changes them |\n\n'
    printf '## Boots (interleaved order)\n\n| # | arm | engine | diag_boot rc | console |\n|---|---|---|---|---|\n'
    jq -r '.boots[] | "| \(.n) | \(.arm) | \(.engine) | \(.rc) | \(.console) |"' "$JSON"
    printf '\n'
    if ((FAILED == 1)); then
      printf '> **A boot failed.** The A/B stopped there; later boots did not run. See the console above.\n\n'
    fi
    printf '## Per read\n\n| arm | boot | read | generated | TG tok/s | PP tok/s | wall s | max RSS MiB | min avail MiB | max swap MiB | per-card max VRAM MiB | accepted |\n|---|---|---|---|---|---|---|---|---|---|---|---|\n'
    jq -r '.reads[] |
      "| \(.arm) | \(.boot) | \(.read) | \(.generated // "-") | \(.tok_s // "-") | \(.pp_tok_s // "-") | \(.wall_s // "-") | \(.max_rss_mib // "-") | \(.min_avail_mib // "-") | \(.max_swap_used_mib // "-") | \(.vram // {} | to_entries | sort_by(.key) | map("\(.key)=\(.value)") | join(" ")) | \(if .accepted then "yes" else "no: " + .reason end) |"' \
      "$JSON"
    printf '\n## Per arm\n\n'
    for arm in staged direct; do
      printf '### %s\n\n' "$arm"
      arm_line "$arm"
      printf '\n'
      if [[ $(jq -r --arg arm "$arm" '.arms[$arm].rejected | length' "$JSON") != 0 ]]; then
        printf 'Rejected reads (reported, never averaged in):\n\n'
        rejected_lines "$arm"
        printf '\n'
      fi
    done
    printf '## Paired difference (staged minus direct)\n\n'
    if [[ $(jq -r '.pairs.n' "$JSON") == 0 ]]; then
      printf 'No pair formed, so TG was not priced by this A/B.\n\n'
    else
      printf '| pair (boot/read) | staged tok/s | direct tok/s | delta tok/s |\n|---|---|---|---|\n'
      jq -r 'def r2: ((. * 100) | round) / 100;
        .pairs.pairs[] | "| \(.boot)/\(.read) | \(.staged | r2) | \(.direct | r2) | \(.delta | r2) |"' "$JSON"
      printf '\n'
      jq -r '
        def r2: ((. * 100) | round) / 100;
        .pairs
        | "mean \(.mean | r2) tok/s over \(.n) pair(s); min \(.min | r2), max \(.max | r2), spread \(.spread | r2), sample stdev \(if .stdev == null then "n/a (one pair)" else (.stdev | r2) end). Positive = staged faster.\n"' \
        "$JSON"
    fi
    if [[ $(jq -r '.pairs.not_formed | length' "$JSON") != 0 ]]; then
      printf '\nPairs not formed:\n\n'
      jq -r '.pairs.not_formed[] | "- pair \(.boot)/\(.read): \(.why)"' "$JSON"
      printf '\n'
    fi
    printf '## Limits\n\n'
    printf -- '- A decode rate is only comparable with its memory cost; both are in the per-read table.\n'
    printf -- '- Every boot is a cold prefill on a freed cache, so the TG figure is not a warm-cache number.\n'
    printf -- '- Boot state (swap residue, page cache, other load) is not corrected for; the interleaving spreads it over both arms.\n'
    printf -- '- Each record engine sha256 and exe are checked against the pinned arm before its rate is used.\n'
  } >"$MD"
}

write_run_json
write_run_md

PAIRS=$(jq -r '.pairs.n' "$JSON")
say "report: $MD"
say "report: $JSON"
say "boots: $TOTAL_BOOTS planned, $(wc -l <"$BOOTS_TSV") run; pairs formed: $PAIRS"

if ((FAILED == 1)); then
  say 'FAILED: a boot did not complete cleanly; the report covers only what ran.'
  exit 1
fi
if [[ $PAIRS == 0 ]]; then
  say 'FAILED: no pair could be formed, so TG was not priced. The rejected reads name the reason.'
  exit 1
fi
say 'ok: TG priced as staged minus direct, with memory alongside'
exit 0
