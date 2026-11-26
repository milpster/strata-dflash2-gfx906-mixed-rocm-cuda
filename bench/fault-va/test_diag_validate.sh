#!/usr/bin/env bash
# test_diag_validate.sh - fixture only: drive diag_validate.sh's whole boot loop against a stub
# diag_boot.sh. No boot, no GPU, no port 8009, no real harness.
#
# The stub (FAULT_VA_DIAG_BOOT) writes, for each call, a fake run log on stdout, a preserved
# engine log under the fixture root's logs/, and one driver record per read under records/,
# with a judge line inside each record's engine-log window. Three scenarios:
#   boot 1  clean      4 reads, no fault, closing summary
#   boot 2  fault2     2 reads, kernel fault on read 2, closing summary
#   boot 3  losttail   4 reads, no closing summary and no "engine log kept at" line, so the
#                      runner must fall back to the newest per-boot engine log and say so
#
# Asserts: the per-boot rows (reads, faults, faulted read, lost tail), the pooled figures and
# both probabilities against a Python recomputation, the stub was called exactly K times, and
# nothing booted (no harness log, no port, no engine process, no record from a real run).
#
# Usage: test_diag_validate.sh [--dir DIR]
# Exit: 0 all cases pass, 1 a case failed.
set -uo pipefail

HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
SUT=$HERE/diag_validate.sh
PY=/mnt/srcds/Strata/.venv/bin/python
ROOT=$HERE/out/diag-fixtures/validate
[[ ${1:-} == --dir ]] && ROOT=${2:?--dir needs a path}
rm -rf -- "$ROOT"
mkdir -p "$ROOT"

say() { printf '%s\n' "$*"; }
pass=0
fail=0
check() {  # $1 name, $2 expected, $3 actual
  if [[ $3 == "$2" ]]; then
    say "PASS  $1 ($3)"
    pass=$((pass + 1))
  else
    say "FAIL  $1 (got '$3', wanted '$2')"
    fail=$((fail + 1))
  fi
}
check_contains() {  # $1 name, $2 needle, $3 haystack
  if [[ $3 == *"$2"* ]]; then
    say "PASS  $1"
    pass=$((pass + 1))
  else
    say "FAIL  $1 (missing: $2)"
    fail=$((fail + 1))
  fi
}

# --------------------------------------------------------------- the stub harness
STUB=$ROOT/stub_diag_boot.sh
: > "$ROOT/calls"
cat > "$STUB" <<'STUB'
#!/usr/bin/env bash
# Stub diag_boot.sh: writes a fake boot's files. Scenario comes from the call number.
set -uo pipefail
DIAG=${FAULT_VA_DIAG_ROOT:?stub needs FAULT_VA_DIAG_ROOT}
LOGS=$DIAG/logs
RECORDS=$DIAG/records
CALLS=${STUB_CALLS:?stub needs STUB_CALLS}
PY=/mnt/srcds/Strata/.venv/bin/python
mkdir -p "$LOGS" "$RECORDS"
n=$(( $(cat "$CALLS" 2>/dev/null || echo 0) + 1 ))
printf '%s\n' "$n" > "$CALLS"

READS=4
prev=''
for a in "$@"; do
  [[ $prev == --reads ]] && READS=$a
  prev=$a
done
STAMP=20260101-0000$(printf '%02d' "$n")

case $n in
  1) reads=4; fault_on=0; summary=1; kept=1 ;;
  2) reads=2; fault_on=2; summary=1; kept=1 ;;
  3) reads=4; fault_on=0; summary=0; kept=0 ;;
  *) reads="$READS"; fault_on=0; summary=1; kept=1 ;;
esac

seed_for() {
  case $1 in
    1) printf '1730' ;;
    2) printf '1731' ;;
    3) printf '1732' ;;
    4) printf '1733' ;;
    *) printf '1730' ;;
  esac
}

elog=$LOGS/ptrguard-W8-A-pp-r0-$STAMP.engine.log
: > "$elog"
for ((i = 1; i <= reads; i++)); do
  seed=$(seed_for "$i")
  start=$(stat -c %s "$elog")
  printf 'prompt 58951 tokens = 0 reused + 58951 read in 1000 ms (58951.0 tok/s), 16 generated in 100 ms (160.0 tok/s)\n' >> "$elog"
  if ((fault_on == i)); then
    printf 'Memory access fault by GPU node-2 (Agent handle: 0x1) on address 0x7f4ca2dc0000. Reason: Page not present or supervisor privilege.\n' >> "$elog"
  fi
  end=$(stat -c %s "$elog")
  "$PY" - "$RECORDS/A-cold$i-$STAMP.json" "$elog" "$start" "$end" "$i" "$STAMP" <<'PY'
import json, sys
out, elog, start, end, idx, stamp = sys.argv[1:7]
rec = {
  "arm": "A", "leg": "cold%s-%s" % (idx, stamp), "kind": "prefill", "ctx": 323200,
  "max_tokens": 16, "ts": 1, "walls": [300.0 + int(idx)], "wall_s": 300.0 + int(idx),
  "prompt_bytes": 323200,
  "requests": [{"index": 0, "wall_s": 300.0 + int(idx),
                "elog_start": int(start), "elog_end": int(end)}],
  "elog": elog,
  "mem": {"max_rss_mib": 36000 + int(idx), "min_avail_mib": 9000 - int(idx),
          "max_swap_used_mib": 1800,
          "max_vram_mib": {"card2": 16000, "card3": 16000, "card4": 460, "nvidia0": 7200}},
}
json.dump(rec, open(out, "w"), indent=1)
PY
  printf '[00:00:%02d]   read %d/%d: seed %s\n' "$i" "$i" "$reads" "$seed"
  fault=0
  ((fault_on > 0 && fault_on <= i)) && fault=1
  printf '[00:00:%02d]   after read %d: guard lines 0, kernel fault lines %d (driver rc %d)\n' \
    "$i" "$i" "$fault" "$fault"
  ((fault == 1)) && break
done
if ((fault_on > 0)); then fired=$fault_on; else fired=$reads; fi
if ((summary == 1)); then
  ((kept == 1)) && printf '[00:01:00] engine log kept at %s\n' "$elog"
  printf '[00:01:00] reads fired: %d; guard lines: 0; kernel fault lines: %d\n' "$fired" \
    "$( ((fault_on > 0)) && echo 1 || echo 0 )"
fi
if ((fault_on > 0)); then
  exit 3
fi
exit 0
STUB
chmod +x "$STUB"

# --------------------------------------------------------------- the run, K = 3
out=$(env -i PATH=/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin HOME="$HOME" \
  FAULT_VA_DIAG_ROOT="$ROOT"/diag FAULT_VA_DIAG_BOOT="$STUB" \
  STUB_CALLS="$ROOT"/calls PREREQ0_WAIVE_NONENGINE=1 \
  bash "$SUT" --run --boots 3 --reads 4 --run-stamp fixture --skip-quiet 2>&1)
rc=$?
printf '%s\n' "$out" > "$ROOT/run.log"
check "the run exits 0 with a faulted boot but no harness error" 0 "$rc"
check "the stub diag_boot.sh was called K=3 times" 3 "$(cat "$ROOT/calls")"
check_contains "the harness command carries --guard off" "--guard off" "$out"
check_contains "the harness command carries --reads 4" "--reads 4" "$out"
check_contains "boot 2's fault is reported" "boot 2 result: reads 2, faults 1" "$out"

MD=$ROOT/diag/validation/fixture.md
JSON=$ROOT/diag/validation/fixture.json
if [[ -s $MD && -s $JSON ]]; then
  say "PASS  the summary md and json exist"
  pass=$((pass + 1))
else
  say "FAIL  the summary md/json are missing"
  fail=$((fail + 1))
fi

# --------------------------------------------------------------- per-boot rows
row() {  # $1 boot; prints reads|faults|faulted read|lost tail
  "$PY" - "$JSON" "$1" <<'PY'
import json, sys
ev = json.load(open(sys.argv[1]))
boot = int(sys.argv[2])
rows = [e for e in ev["boots"] if e["boot"] == boot]
if len(rows) != 1:
    print("MISSING")
    raise SystemExit(0)
e = rows[0]
got = (e["reads_fired"], e["fault_lines"],
       "-" if e["faulted_read"] is None else str(e["faulted_read"]),
       "yes" if e["lost_tail"] else "no")
print("|".join(str(g) for g in got))
PY
}
check "boot 1 row: 4 reads, 0 faults, no faulted read, no lost tail" "4|0|-|no" "$(row 1)"
check "boot 2 row: 2 reads, 1 fault on read 2, no lost tail" "2|1|2|no" "$(row 2)"
check "boot 3 row: 4 reads, 0 faults, lost tail" "4|0|-|yes" "$(row 3)"

addr=$("$PY" -c 'import json,sys; e=[x for x in json.load(open(sys.argv[1]))["boots"] if x["boot"]==2][0]; print(e["fault_address"])' "$JSON")
check "boot 2 fault address is the engine log's address" "0x7f4ca2dc0000" "$addr"

seeds=$("$PY" -c 'import json,sys; e=[x for x in json.load(open(sys.argv[1]))["boots"] if x["boot"]==3][0]; print(",".join(str(s) for s in e["seeds"]))' "$JSON")
check "boot 3 seeds come from its own log (4 distinct)" "1730,1731,1732,1733" "$seeds"

tps=$("$PY" -c 'import json,sys; e=[x for x in json.load(open(sys.argv[1]))["boots"] if x["boot"]==1][0]; print("%.1f" % e["reads"][0]["read_tps"])' "$JSON")
check "boot 1 read 1 tps from the record's judge line" "58951.0" "$tps"
mem=$("$PY" -c 'import json,sys; e=[x for x in json.load(open(sys.argv[1]))["boots"] if x["boot"]==1][0]; print(e["mem"]["max_rss_mib"], e["mem"]["min_avail_mib"], e["mem"]["max_swap_used_mib"])' "$JSON")
check "boot 1 memory fields come from its records" "36004 8996 1800" "$mem"

# --------------------------------------------------------------- pooled figures
pooled=$("$PY" - "$JSON" <<'PY'
import json, sys
p = json.load(open(sys.argv[1]))["pooled"]
print("%d|%d|%.4f|%.6f|%.6f" % (p["faults"], p["reads"], p["rate"],
                                 p["p_zero_at_rate_0.18"], p["p_zero_at_rate_0.10"]))
PY
)
check "pooled: 1 fault in 10 reads with both probabilities" "1|10|0.1000|0.137448|0.348678" "$pooled"

want=$("$PY" - <<'PY'
import math
n, f = 10, 1
z = 1.959963984540054
p = f / n
d = 1 + z * z / n
c = (p + z * z / (2 * n)) / d
h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
print("%.4f %.4f" % (max(0.0, c - h), min(1.0, c + h)))
PY
)
got=$("$PY" -c 'import json,sys; lo,hi=json.load(open(sys.argv[1]))["pooled"]["wilson95"]; print("%.4f %.4f" % (lo,hi))' "$JSON")
check "Wilson 95 % interval matches an independent recomputation" "$want" "$got"

MD_TEXT=$(cat "$MD")
check_contains "the md states the independence assumption" "independent" "$MD_TEXT"
check_contains "the md names the lost tail and its fallback" "per-boot engine log" "$MD_TEXT"
check_contains "the md keeps tps beside the fault counts" "Read tps" "$MD_TEXT"

# --------------------------------------------------------------- nothing booted
count_prefix() {  # $1 dir, $2 prefix
  local dir=$1 prefix=$2 n=0 f
  local -a files=("$dir/$prefix"*)
  for f in "${files[@]}"; do
    [[ -e $f ]] && n=$((n + 1))
  done
  printf '%s' "$n"
}
check "the runner wrote one log per boot (all stub output)" 3 \
  "$(count_prefix "$ROOT/diag/logs" validate-fixture-boot)"
check "no engine/helper log from a real boot exists (only the stub's ptrguard files)" 3 \
  "$(count_prefix "$ROOT/diag/logs" ptrguard-)"
check "port 8009 is not listening" "" "$(ss -H -ltn 'sport = :8009' 2>/dev/null)"
check "no process runs the diagnostic engine binary" "" "$("$PY" - <<'PY'
import os
hits = []
for d in os.listdir("/proc"):
    if not d.isdigit():
        continue
    try:
        with open("/proc/%s/cmdline" % d, "rb") as fh:
            argv = fh.read().split(b"\0")
    except OSError:
        continue
    if argv and argv[0].endswith(b"/build-906/strata"):
        hits.append(d)
print(" ".join(hits))
PY
)"

# --------------------------------------------------------------- --dry-run
: > "$ROOT/dry_calls"
dry_out=$(env -i PATH=/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin HOME="$HOME" \
  FAULT_VA_DIAG_ROOT="$ROOT"/dry FAULT_VA_DIAG_BOOT="$STUB" \
  STUB_CALLS="$ROOT"/dry_calls bash "$SUT" --dry-run --boots 2 --reads 4 \
  --run-stamp drycase 2>&1)
dry_rc=$?
check "a dry run exits 0" 0 "$dry_rc"
check "a dry run calls the harness zero times" "" "$(cat "$ROOT/dry_calls" 2>/dev/null)"
check "a dry run prints one exact command per boot" 2 \
  "$(printf '%s\n' "$dry_out" | grep -c -- "^+ bash $STUB --run --fresh --guard off --reads 4")"
check "a dry run writes the summary skeleton" "true" \
  "$("$PY" -c 'import json,sys; print(str(json.load(open(sys.argv[1]))["dry_run"]).lower())' "$ROOT/dry/validation/drycase.json" 2>/dev/null)"
check "a dry run writes no logs" "" "$(find "$ROOT/dry" -type d -name logs 2>/dev/null)"
check "a dry run writes no records" "" "$(find "$ROOT/dry" -type d -name records 2>/dev/null)"

# --------------------------------------------------------------- a rejected flag stops loudly
REJECT=$ROOT/reject_diag_boot.sh
cat > "$REJECT" <<'REJECT_STUB'
#!/usr/bin/env bash
printf 'unknown argument: --guard\n' >&2
exit 2
REJECT_STUB
chmod +x "$REJECT"
rej_out=$(env -i PATH=/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin HOME="$HOME" \
  FAULT_VA_DIAG_ROOT="$ROOT"/reject FAULT_VA_DIAG_BOOT="$REJECT" \
  bash "$SUT" --run --boots 1 --reads 4 --run-stamp rejectcase --skip-quiet 2>&1)
rej_rc=$?
check "a harness that rejects a flag stops the run with exit 2" 2 "$rej_rc"
check_contains "the rejection names the flag and the log" "unknown argument: --guard" "$rej_out"
check_contains "the rejection says the flag is never dropped" "never dropped" "$rej_out"

say ""
say "test_diag_validate: $pass pass, $fail fail (fixture root $ROOT)"
((fail == 0)) && exit 0
exit 1
