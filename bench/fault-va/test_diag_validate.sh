#!/usr/bin/env bash
# test_diag_validate.sh - fixture only: drive diag_validate.sh's whole boot loop against a stub
# diag_boot.sh. No boot, no GPU, no port 8009, no real harness, no signal to any real process.
#
# The stub (FAULT_VA_DIAG_BOOT) reads a per-call plan line and writes that boot's fake run log
# on stdout, its preserved engine log under the fixture root's logs/, and one driver record per
# read under records/, with a judge line inside each record's engine-log window.
#   reads fault_on fault_lines summary kept exit tps engine_sha sleep write_log busy_after
#
# Cases: a 3-boot run (clean, read-2 fault, lost tail with a fallback log), a box that turns
# busy after boot 1, a lost tail with harness exit 3 and no engine log (UNKNOWN, failed), two
# fault lines on one read, an interrupt, a per-boot timeout, a dry run, a flag rejection and the
# --dir guard.
#
# Asserts: per-boot rows and statuses, pooled figures and both probabilities against a Python
# recomputation, per-boot read tps (not the pooled mean), env overrides / engine sha256 / guard
# state in the summary, the stub was called the expected number of times, nothing booted, no
# stop script was called, and no signal was sent.
#
# Usage: test_diag_validate.sh [--dir DIR]
#   DIR must be under bench/fault-va/out/diag-fixtures or bench/fault-va/out/diag.
# Exit: 0 all cases pass, 1 a case failed, 2 usage.
set -uo pipefail

HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
SUT=$HERE/diag_validate.sh
PY=/mnt/srcds/Strata/.venv/bin/python
ROOT=$HERE/out/diag-fixtures/validate
BASE_FIX=$(realpath -m -- "$HERE/out/diag-fixtures")

# The --dir guard, in one place so --check-dir can be asserted without removing anything: the
# target must sit beneath the FIXTURE root.  The live diag tree is deliberately not allowed:
# --dir out/diag/logs would delete a running window's evidence on a one-word typo.
check_dir() {  # $1 path; prints the resolved path, or exits 2 with a message
  local resolved
  resolved=$(realpath -m -- "$1")
  case $resolved in
    "$BASE_FIX"/*) printf '%s' "$resolved" ;;
    *) printf 'refusing to remove %s: --dir must be under %s (the live out/diag tree is never allowed)\n' \
         "$resolved" "$BASE_FIX" >&2
       return 2 ;;
  esac
}

[[ ${1:-} == --check-dir ]] && { check_dir "${2:?--check-dir needs a path}"; exit $?; }
[[ ${1:-} == --dir ]] && ROOT=${2:?--dir needs a path}
ROOT=$(check_dir "$ROOT") || exit 2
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
cat > "$STUB" <<'STUB'
#!/usr/bin/env bash
# Stub diag_boot.sh: writes a fake boot's files from one plan line. Signals are recorded.
set -uo pipefail
DIAG=${FAULT_VA_DIAG_ROOT:?stub needs FAULT_VA_DIAG_ROOT}
LOGS=$DIAG/logs
RECORDS=$DIAG/records
CALLS=${STUB_CALLS:?stub needs STUB_CALLS}
PY=/mnt/srcds/Strata/.venv/bin/python
mkdir -p "$LOGS" "$RECORDS"
if [[ -n ${STUB_SIGNALS:-} ]]; then
  trap 'printf "signal\n" >> "$STUB_SIGNALS"; exit 143' INT TERM
fi
n=$(( $(cat "$CALLS" 2>/dev/null || echo 0) + 1 ))
printf '%s\n' "$n" > "$CALLS"

READS=${STUB_DEFAULT_READS:-4}
prev=''
for a in "$@"; do
  [[ $prev == --reads ]] && READS=$a
  prev=$a
done
line=$(sed -n "${n}p" "$STUB_PLAN")
[[ -n $line ]] || line="$READS 0 0 1 1 0 40000 sha0 0 1 0"
read -r reads fault_on fault_lines summary kept rc tps sha sleep write_log busy_after line_faults <<< "$line"
line_faults=${line_faults:-0}
STAMP=20260101-0000$(printf '%02d' "$n")
elog=$LOGS/ptrguard-W8-A-pp-r0-$STAMP.engine.log

printf '[00:00:00]   boot child pid 4243\n'
printf '[00:00:01]   engine pid 4242\n'
[[ $write_log == 1 ]] && : > "$elog"

fired=0
for ((i = 1; i <= reads; i++)); do
  start=$(stat -c %s "$elog" 2>/dev/null || echo 0)
  if [[ $write_log == 1 ]]; then
    printf 'prompt 58951 tokens = 0 reused + 58951 read in 1000 ms (%s.0 tok/s), 16 generated in 100 ms (160.0 tok/s)\n' "$tps" >> "$elog"
    if ((fault_on == i)); then
      for ((f = 0; f < fault_lines; f++)); do
        printf 'Memory access fault by GPU node-2 (Agent handle: 0x1) on address 0x7f4ca2dc0000. Reason: Page not present or supervisor privilege.\n' >> "$elog"
      done
    fi
  fi
  end=$(stat -c %s "$elog" 2>/dev/null || echo 0)
  "$PY" - "$RECORDS/A-cold$i-$STAMP.json" "$elog" "$start" "$end" "$i" "$STAMP" "$sha" <<'PYEOF'
import json, sys
out, elog, start, end, idx, stamp, sha = sys.argv[1:8]
rec = {
  "arm": "A", "leg": "cold%s-%s" % (idx, stamp), "kind": "prefill", "ctx": 323200,
  "max_tokens": 16, "ts": 1, "walls": [300.0 + int(idx)], "wall_s": 300.0 + int(idx),
  "prompt_bytes": 323200,
  "requests": [{"index": 0, "wall_s": 300.0 + int(idx),
                "elog_start": int(start), "elog_end": int(end)}],
  "elog": elog,
  "engine_exe": "/stub/build-906/strata", "engine_sha256": sha,
  "mem": {"max_rss_mib": 36000 + int(idx), "min_avail_mib": 9000 - int(idx),
          "max_swap_used_mib": 1800,
          "max_vram_mib": {"card2": 16000, "card3": 16000, "card4": 460, "nvidia0": 7200}},
}
json.dump(rec, open(out, "w"), indent=1)
PYEOF
  cumulative=0
  ((fault_on > 0 && i >= fault_on)) && cumulative=$fault_lines
  printf '[00:00:%02d]   read %d/%d: seed %d\n' "$i" "$i" "$reads" $((1729 + i))
  printf '[00:00:%02d]   after read %d: guard lines 0, kernel fault lines %d (driver rc %d)\n' \
    "$i" "$i" "$cumulative" "$( ((fault_on == i)) && echo 1 || echo 0 )"
  fired=$i
  ((fault_on == i)) && break
done
if ((fault_on > 0)); then fired=$fault_on; fi
# A fault line that the harness's TERM flushed AFTER the last "after read i": the engine log and
# the closing count show it, the per-read deltas do not.
if ((fault_on == 0 && line_faults > 0 && write_log == 1)); then
  for ((f = 0; f < line_faults; f++)); do
    printf 'Memory access fault by GPU node-2 (Agent handle: 0x1) on address 0x7f4ca2dc0000. Reason: Page not present or supervisor privilege.\n' >> "$elog"
  done
fi
if ((summary == 1)); then
  ((kept == 1)) && printf '[00:01:00] engine log kept at %s\n' "$elog"
  kf=0
  ((fault_on > 0)) && kf=$fault_lines
  ((fault_on == 0 && line_faults > 0)) && kf=$line_faults
  printf '[00:01:00] reads fired: %d; guard lines: 0; kernel fault lines: %d\n' "$fired" "$kf"
fi
if [[ $busy_after == 1 && -n ${STUB_BUSY_MARKER:-} ]]; then
  printf 'stub busy after boot %s\n' "$n" > "$STUB_BUSY_MARKER"
fi
((sleep > 0)) && sleep "$sleep"
if ((rc != 0)); then exit "$rc"; fi
((fault_on > 0)) && exit 3
exit 0
STUB
chmod +x "$STUB"

run_case() {  # $1 case dir, $2 plan text, remaining args for the SUT
  local dir=$1 plan=$2
  shift 2
  mkdir -p "$dir"
  printf '%s\n' "$plan" > "$dir/plan"
  : > "$dir/calls"
  env -i PATH=/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin HOME="$HOME" \
    FAULT_VA_DIAG_ROOT="$dir/diag" FAULT_VA_DIAG_BOOT="$STUB" \
    STUB_CALLS="$dir/calls" STUB_PLAN="$dir/plan" STUB_SIGNALS="$dir/signals" \
    STUB_BUSY_MARKER="$dir/busy" FAULT_VA_BUSY_MARKER="$dir/busy" PREREQ0_WAIVE_NONENGINE=1 \
    bash "$SUT" "$@"
}

# --------------------------------------------------------------- 1. the 3-boot run
PLAN_MAIN='4 0 0 1 1 0 40000 sha1 0 1 0
2 2 1 1 1 0 50000 sha2 0 1 0
4 0 0 0 0 0 60000 sha3 0 1 0'
MAIN=$ROOT/main
out=$(run_case "$MAIN" "$PLAN_MAIN" --run --boots 3 --reads 4 --run-stamp fixture \
      --skip-quiet --set-env STRATA_REFILL_BLOCKING=1 2>&1)
rc=$?
printf '%s\n' "$out" > "$MAIN/run.log"
check "the 3-boot run exits 0 (a faulted boot is a result)" 0 "$rc"
check "the stub diag_boot.sh was called K=3 times" 3 "$(cat "$MAIN/calls")"
check_contains "the harness command carries --guard off" "--guard off" "$out"
check_contains "the harness command carries --reads 4" "--reads 4" "$out"
check_contains "the harness command carries the env override" "STRATA_REFILL_BLOCKING=1" "$out"
check_contains "the boot command carries --kill-after=120" "timeout --kill-after=120 7200 bash" "$out"
check_contains "boot 2's fault is reported" "boot 2 result: reads 2, kernel fault lines 1" "$out"
check "no signal reached the stub" "" "$(cat "$MAIN/signals" 2>/dev/null)"

MD=$MAIN/diag/validation/fixture.md
JSON=$MAIN/diag/validation/fixture.json
if [[ -s $MD && -s $JSON ]]; then
  say "PASS  the summary md and json exist"
  pass=$((pass + 1))
else
  say "FAIL  the summary md/json are missing"
  fail=$((fail + 1))
fi

row() {  # $1 boot; prints reads|faults|faulted read|status|lost tail
  "$PY" - "$JSON" "$1" <<'PY'
import json, sys
ev = json.load(open(sys.argv[1]))
rows = [e for e in ev["boots"] if e["boot"] == int(sys.argv[2])]
if len(rows) != 1:
    print("MISSING")
    raise SystemExit(0)
e = rows[0]
print("|".join(str(g) for g in (
    e["reads_fired"], e["faults"],
    "-" if e["faulted_read"] is None else e["faulted_read"],
    e["status"], "yes" if e["lost_tail"] else "no")))
PY
}
check "boot 1 row: 4 reads, 0 faults, clean" "4|0|-|clean|no" "$(row 1)"
check "boot 2 row: 2 reads, 1 fault on read 2" "2|1|2|faulted|no" "$(row 2)"
check "boot 3 row: 4 reads, 0 faults, lost tail but a fallback log" "4|0|-|clean|yes" "$(row 3)"

addr=$("$PY" -c 'import json,sys; e=[x for x in json.load(open(sys.argv[1]))["boots"] if x["boot"]==2][0]; print(e["fault_address"])' "$JSON")
check "boot 2 fault address is the engine log's address" "0x7f4ca2dc0000" "$addr"

tps1=$("$PY" -c 'import json,sys; e=[x for x in json.load(open(sys.argv[1]))["boots"] if x["boot"]==1][0]; print("%.1f" % e["read_tps_mean"])' "$JSON")
tps3=$("$PY" -c 'import json,sys; e=[x for x in json.load(open(sys.argv[1]))["boots"] if x["boot"]==3][0]; print("%.1f" % e["read_tps_mean"])' "$JSON")
check "boot 1's own read tps (not the pooled mean)" "40000.0" "$tps1"
check "boot 3's own read tps (not the pooled mean)" "60000.0" "$tps3"
pooled_tps=$("$PY" -c 'import json,sys; print("%.1f" % json.load(open(sys.argv[1]))["pooled"]["read_tps_mean"])' "$JSON")
check "pooled read tps is the mean of the per-boot means" "50000.0" "$pooled_tps"

# --------------------------------------------------------------- 2. pooled figures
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

# --------------------------------------------------------------- 3. what was tested
envs=$("$PY" -c 'import json,sys; print(",".join(json.load(open(sys.argv[1]))["env_overrides"]))' "$JSON")
check "the summary records the --set-env overrides" "STRATA_REFILL_BLOCKING=1" "$envs"
guard=$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["guard"])' "$JSON")
check "the summary records the guard state" "off" "$guard"
shas=$("$PY" -c 'import json,sys; print(",".join(json.load(open(sys.argv[1]))["engine_sha256"]))' "$JSON")
check "the summary records the per-boot engine sha256 from the records" "sha1,sha2,sha3" "$shas"
check_contains "the md shows the engine sha256" "sha2" "$MD_TEXT"
check_contains "the md shows the env override" "STRATA_REFILL_BLOCKING=1" "$MD_TEXT"

# --------------------------------------------------------------- 4. box not quiet after a boot
PLAN_BUSY='4 0 0 1 1 0 40000 sha1 0 1 1
4 0 0 1 1 0 40000 sha1 0 1 0'
BUSY=$ROOT/busy
busy_out=$(run_case "$BUSY" "$PLAN_BUSY" --run --boots 2 --reads 4 --run-stamp busycase \
           --skip-quiet 2>&1)
busy_rc=$?
printf '%s\n' "$busy_out" > "$BUSY/run.log"
check "a busy box aborts the run with exit 1" 1 "$busy_rc"
check "no further boot was launched after the busy check" 1 "$(cat "$BUSY/calls")"
check "the busy run wrote an INCOMPLETE summary before aborting" "true" \
  "$("$PY" -c 'import json,sys; print(str(not json.load(open(sys.argv[1]))["complete"]).lower())' "$BUSY/diag/validation/busycase.json" 2>/dev/null)"
check_contains "the busy abort is loud" "not quiet" "$busy_out"
check_contains "the busy abort prints the boot's engine pid" "4242" "$busy_out"
# An INVOCATION is a line the runner would run ("+ ..."); the advisory text names
# pkill/pgrep only to forbid them, so only command lines are checked here.
busy_cmds=$(printf '%s\n' "$busy_out" | grep -E '^\+ ' || true)
if [[ $busy_cmds == *port_ab_stop* || $busy_cmds == *kill* || $busy_cmds == *port_ab_legs* ]]; then
  say "FAIL  the busy path would run a stop script or a kill: $busy_cmds"
  fail=$((fail + 1))
else
  say "PASS  the busy path runs no stop script and signals nothing"
  pass=$((pass + 1))
fi
check "no signal reached the busy stub" "" "$(cat "$BUSY/signals" 2>/dev/null)"

# --------------------------------------------------------------- 5. lost tail + exit 3 = UNKNOWN
PLAN_UNK='2 0 1 0 0 3 40000 shaX 0 0 0'
UNK=$ROOT/unknown
mkdir -p "$UNK"
run_case "$UNK" "$PLAN_UNK" --run --boots 1 --reads 4 --run-stamp unkcase --skip-quiet \
  > "$UNK/run.log" 2>&1
unk_rc=$?
check "a boot with no evidence behind exit 3 fails the run" 1 "$unk_rc"
check "the UNKNOWN boot is counted as failed" "1" \
  "$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["pooled"]["failed_boots"])' "$UNK/diag/validation/unkcase.json")"
check "the UNKNOWN boot is never labelled clean" "unknown" \
  "$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["boots"][0]["status"])' "$UNK/diag/validation/unkcase.json")"
check_contains "the md lists the UNKNOWN boot as failed" "unknown" "$(cat "$UNK/diag/validation/unkcase.md")"

# --------------------------------------------------------------- 6. two fault lines on one read
PLAN_TWO='2 1 2 1 1 0 40000 sha2 0 1 0'
TWO=$ROOT/twolines
mkdir -p "$TWO"
run_case "$TWO" "$PLAN_TWO" --run --boots 1 --reads 4 --run-stamp twocase --skip-quiet \
  > "$TWO/run.log" 2>&1
two_rc=$?
check "two fault lines on one read do not crash the report" 0 "$two_rc"
check "two fault lines are one faulted read" "1|1|1.0000" \
  "$("$PY" -c 'import json,sys; p=json.load(open(sys.argv[1]))["pooled"]; print("%d|%d|%.4f" % (p["faults"], p["reads"], p["rate"]))' "$TWO/diag/validation/twocase.json")"
check "the rate never exceeds 1" "true" \
  "$("$PY" -c 'import json,sys; print(str(json.load(open(sys.argv[1]))["pooled"]["rate"] <= 1).lower())' "$TWO/diag/validation/twocase.json")"

# --------------------------------------------------------------- 7. interrupt writes a summary
STUB_SLEEP=$ROOT/int_stub.sh
: > "$ROOT/int_calls"
cat > "$STUB_SLEEP" <<'INT_STUB'
#!/usr/bin/env bash
set -uo pipefail
DIAG=${FAULT_VA_DIAG_ROOT:?needs root}
mkdir -p "$DIAG/logs" "$DIAG/records"
n=$(( $(cat "${STUB_CALLS}" 2>/dev/null || echo 0) + 1 ))
printf '%s\n' "$n" > "${STUB_CALLS}"
touch "${STUB_MARK}"
sleep 2
exit 0
INT_STUB
chmod +x "$STUB_SLEEP"
INT=$ROOT/interrupt
mkdir -p "$INT"
env -i PATH=/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin HOME="$HOME" \
  FAULT_VA_DIAG_ROOT="$INT/diag" FAULT_VA_DIAG_BOOT="$STUB_SLEEP" \
  STUB_CALLS="$ROOT/int_calls" STUB_MARK="$INT/started" \
  bash "$SUT" --run --boots 3 --reads 4 --run-stamp intcase --skip-quiet >"$INT/run.log" 2>&1 &
int_pid=$!
for ((i = 0; i < 100; i++)); do
  [[ -e $INT/started ]] && break
  sleep 0.1
done
kill -TERM "$int_pid" 2>/dev/null || true
wait "$int_pid"
int_rc=$?
check "an interrupt stops the run with exit 143" 143 "$int_rc"
check "the interrupt still writes an INCOMPLETE summary" "true" \
  "$("$PY" -c 'import json,sys; print(str(not json.load(open(sys.argv[1]))["complete"]).lower())' "$INT/diag/validation/intcase.json" 2>/dev/null)"
check_contains "the summary names the interrupt" "SIGTERM" "$(cat "$INT/diag/validation/intcase.md" 2>/dev/null)"

# --------------------------------------------------------------- 8. per-boot timeout
STUB_SLOW=$ROOT/slow_stub.sh
: > "$ROOT/slow_calls"
cat > "$STUB_SLOW" <<'SLOW_STUB'
#!/usr/bin/env bash
set -uo pipefail
n=$(( $(cat "${STUB_CALLS}" 2>/dev/null || echo 0) + 1 ))
printf '%s\n' "$n" > "${STUB_CALLS}"
trap 'exit 143' TERM
sleep 30
exit 0
SLOW_STUB
chmod +x "$STUB_SLOW"
SLOW=$ROOT/timeoutcase
mkdir -p "$SLOW"
env -i PATH=/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin HOME="$HOME" \
  FAULT_VA_DIAG_ROOT="$SLOW/diag" FAULT_VA_DIAG_BOOT="$STUB_SLOW" \
  STUB_CALLS="$ROOT/slow_calls" \
  bash "$SUT" --run --boots 5 --reads 4 --run-stamp slowcase --skip-quiet \
  --boot-timeout 1 >"$SLOW/run.log" 2>&1
slow_rc=$?
check "a per-boot timeout stops the run with exit 1" 1 "$slow_rc"
check "no boot was launched after the timed-out one" 1 "$(cat "$ROOT/slow_calls")"
check "the timeout is recorded in the summary" "1" \
  "$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["pooled"]["boots_run"])' "$SLOW/diag/validation/slowcase.json" 2>/dev/null)"
check_contains "the summary names the timeout" "boot-timeout" "$(cat "$SLOW/diag/validation/slowcase.md" 2>/dev/null)"

# --------------------------------------------------------------- 8b. whole-run timeout
RT=$ROOT/runtimeout
mkdir -p "$RT"
: > "$ROOT/rt_calls"
env -i PATH=/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin HOME="$HOME" \
  FAULT_VA_DIAG_ROOT="$RT/diag" FAULT_VA_DIAG_BOOT="$STUB_SLOW" \
  STUB_CALLS="$ROOT/rt_calls" \
  bash "$SUT" --run --boots 5 --reads 4 --run-stamp rtcase --skip-quiet \
  --boot-timeout 60 --run-timeout 1 >"$RT/run.log" 2>&1
rt_rc=$?
check "a whole-run timeout stops the run with exit 1" 1 "$rt_rc"
check "no boot was launched after the whole-run deadline" 1 "$(cat "$ROOT/rt_calls")"
check_contains "the summary names the whole-run timeout" "run-timeout" "$(cat "$RT/diag/validation/rtcase.md" 2>/dev/null)"

# --------------------------------------------------------------- 8c. --guard on|off
GON=$ROOT/guardon
mkdir -p "$GON"
: > "$GON.calls"
gon_out=$(env -i PATH=/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin HOME="$HOME" \
  FAULT_VA_DIAG_ROOT="$GON" FAULT_VA_DIAG_BOOT="$STUB" STUB_CALLS="$GON.calls" \
  STUB_PLAN="$ROOT/gon.plan" bash "$SUT" --dry-run --boots 1 --reads 4 --guard on \
  --run-stamp goncase 2>&1)
gon_rc=$?
check "--guard on is accepted" 0 "$gon_rc"
check_contains "the printed boot command carries --guard on" "--guard on" "$gon_out"
check "the dry-run skeleton records guard on" "on" \
  "$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["guard"])' "$GON/validation/goncase.json" 2>/dev/null)"
check_contains "the dry-run md records guard on" "Guard: on" "$(cat "$GON/validation/goncase.md" 2>/dev/null)"

GBAD=$ROOT/guardbad
mkdir -p "$GBAD"
gbad_out=$(env -i PATH=/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin HOME="$HOME" \
  FAULT_VA_DIAG_ROOT="$GBAD" FAULT_VA_DIAG_BOOT="$STUB" bash "$SUT" --run --boots 1 \
  --reads 4 --guard bogus --run-stamp gbadcase 2>&1)
gbad_rc=$?
check "--guard bogus is refused with exit 2" 2 "$gbad_rc"
check_contains "the refusal names the bad guard value" "--guard bogus" "$gbad_out"

GDEF=$ROOT/guarddefault
mkdir -p "$GDEF"
: > "$GDEF.calls"
gdef_out=$(env -i PATH=/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin HOME="$HOME" \
  FAULT_VA_DIAG_ROOT="$GDEF/diag" FAULT_VA_DIAG_BOOT="$STUB" STUB_CALLS="$GDEF.calls" \
  STUB_PLAN="$ROOT/gdef.plan" bash "$SUT" --run --boots 1 --reads 4 --run-stamp gdefcase \
  --skip-quiet 2>&1)
gdef_rc=$?
check "the default guard run exits 0" 0 "$gdef_rc"
check_contains "the default still passes --guard off" "--guard off" "$gdef_out"
check "the default summary records guard off" "off" \
  "$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["guard"])' "$GDEF/diag/validation/gdefcase.json" 2>/dev/null)"
check_contains "a --guard off run's no-fault verdict says guard off" \
  "cold read(s) (guard off)" "$(cat "$GDEF/diag/validation/gdefcase.md" 2>/dev/null)"

GONRUN=$ROOT/guardonrun
mkdir -p "$GONRUN"
: > "$GONRUN.calls"
gonrun_out=$(env -i PATH=/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin HOME="$HOME" \
  FAULT_VA_DIAG_ROOT="$GONRUN/diag" FAULT_VA_DIAG_BOOT="$STUB" STUB_CALLS="$GONRUN.calls" \
  STUB_PLAN="$ROOT/gonrun.plan" bash "$SUT" --run --boots 1 --reads 4 --guard on \
  --run-stamp gonrun --skip-quiet 2>&1)
check_contains "the executed command carries --guard on" "--guard on" "$gonrun_out"
check "the on run summary records guard on" "on" \
  "$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["guard"])' "$GONRUN/diag/validation/gonrun.json" 2>/dev/null)"
check_contains "a --guard on run's no-fault verdict says guard on" \
  "No fault observed" "$(cat "$GONRUN/diag/validation/gonrun.md" 2>/dev/null)"
check_contains "a --guard on run's verdict names STRATA_PTR_GUARD=1" \
  "(guard on, STRATA_PTR_GUARD=1)" "$(cat "$GONRUN/diag/validation/gonrun.md" 2>/dev/null)"
if grep -q "guard off" "$GONRUN/diag/validation/gonrun.md" 2>/dev/null; then
  say "FAIL  a --guard on summary still says guard off"
  fail=$((fail + 1))
else
  say "PASS  a --guard on summary never says guard off"
  pass=$((pass + 1))
fi

# --------------------------------------------------------------- 8d. exit 4 names the guard that was asked for
G4=$ROOT/guard4_stub.sh
cat > "$G4" <<'G4_STUB'
#!/usr/bin/env bash
mkdir -p "#{FAULT_VA_DIAG_ROOT}/logs"
printf '[00:00:00] guard absent\n'
exit 4
G4_STUB
chmod +x "$G4"
G4R=$ROOT/guard4
mkdir -p "$G4R"
g4_out=$(env -i PATH=/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin HOME="$HOME" \
  FAULT_VA_DIAG_ROOT="$G4R/diag" FAULT_VA_DIAG_BOOT="$G4" \
  bash "$SUT" --run --boots 1 --reads 4 --guard on --run-stamp g4case --skip-quiet 2>&1)
g4_rc=$?
check "an exit-4 harness stops the run with exit 1" 1 "$g4_rc"
check_contains "the exit-4 message names --guard on" "although --guard on was requested" "$g4_out"

# --------------------------------------------------------------- 9. dry run
DRY=$ROOT/dry
: > "$DRY.calls"
dry_out=$(env -i PATH=/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin HOME="$HOME" \
  FAULT_VA_DIAG_ROOT="$DRY" FAULT_VA_DIAG_BOOT="$STUB" STUB_CALLS="$DRY.calls" \
  STUB_PLAN="$ROOT/dry.plan" bash "$SUT" --dry-run --boots 2 --reads 4 --run-stamp drycase 2>&1)
dry_rc=$?
check "a dry run exits 0" 0 "$dry_rc"
check "a dry run calls the harness zero times" "" "$(cat "$DRY.calls" 2>/dev/null)"
check "a dry run prints one exact command per boot" 2 \
  "$(printf '%s\n' "$dry_out" | grep -c -- "^+ timeout --kill-after=120 7200 bash $STUB --run --fresh --guard off --reads 4")"
check "a dry run writes the summary skeleton" "true" \
  "$("$PY" -c 'import json,sys; print(str(json.load(open(sys.argv[1]))["dry_run"]).lower())' "$DRY/validation/drycase.json" 2>/dev/null)"
check "a dry run writes no logs" "" "$(find "$DRY" -type d -name logs 2>/dev/null)"
check "a dry run writes no records" "" "$(find "$DRY" -type d -name records 2>/dev/null)"

# --------------------------------------------------------------- 10. flag rejection
REJECT=$ROOT/reject_diag_boot.sh
cat > "$REJECT" <<'REJECT_STUB'
#!/usr/bin/env bash
printf 'unknown argument: --guard\n' >&2
exit 2
REJECT_STUB
chmod +x "$REJECT"
rej_root=$ROOT/reject
rej_out=$(env -i PATH=/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin HOME="$HOME" \
  FAULT_VA_DIAG_ROOT="$rej_root/diag" FAULT_VA_DIAG_BOOT="$REJECT" \
  bash "$SUT" --run --boots 1 --reads 4 --run-stamp rejectcase --skip-quiet 2>&1)
rej_rc=$?
check "a harness that rejects a flag stops the run with exit 2" 2 "$rej_rc"
check_contains "the rejection names the flag" "unknown argument: --guard" "$rej_out"
check_contains "the rejection says the flag is never dropped" "never dropped" "$rej_out"

# --------------------------------------------------------------- 10b. --stop-on-fault exits 3
PLAN_SOF='2 2 1 1 1 0 40000 shaS 0 1 0
4 0 0 1 1 0 40000 shaS 0 1 0'
SOF=$ROOT/stoponfault
mkdir -p "$SOF"
run_case "$SOF" "$PLAN_SOF" --run --boots 3 --reads 4 --run-stamp soficase --skip-quiet \
  --stop-on-fault > "$SOF/run.log" 2>&1
sof_rc=$?
check "--stop-on-fault ends an intended run with exit 3" 3 "$sof_rc"
check "--stop-on-fault launches no boot after the fault" 1 "$(cat "$SOF/calls")"
check "an early --stop-on-fault run is COMPLETE, not incomplete" "true" \
  "$("$PY" -c 'import json,sys; print(str(json.load(open(sys.argv[1]))["complete"]).lower())' "$SOF/diag/validation/soficase.json" 2>/dev/null)"

# --------------------------------------------------------------- 10c. a fault flushed after the last read
PLAN_FLUSH='2 0 0 1 1 3 40000 shaF 0 1 0 1'
FLUSH=$ROOT/flushed
mkdir -p "$FLUSH"
run_case "$FLUSH" "$PLAN_FLUSH" --run --boots 1 --reads 4 --run-stamp flushcase --skip-quiet \
  > "$FLUSH/run.log" 2>&1
flush_rc=$?
check "a fault flushed after the last read is not UNKNOWN" "faulted" \
  "$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["boots"][0]["status"])' "$FLUSH/diag/validation/flushcase.json" 2>/dev/null)"
check "the flushed fault counts in the pool" "1" \
  "$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["pooled"]["faults"])' "$FLUSH/diag/validation/flushcase.json" 2>/dev/null)"
check "the flushed fault does not fail the run as unknown" 0 "$flush_rc"

# --------------------------------------------------------------- 10d. a missing event file still reports
MISS=$ROOT/missing
mkdir -p "$MISS"
: > "$MISS/good.json"
"$PY" - "$MISS/good.json" <<'PY'
import json, sys
json.dump({"boot": 1, "log": "/x", "harness_rc": 0, "status": "clean", "unknown_why": "",
           "engine_log": "/x", "lost_tail": False, "reads_fired": 4, "faults": 0,
           "faulted_reads": [], "fault_lines": 0, "guard_lines": 0, "faulted_read": None,
           "fault_address": None, "seeds": [], "reads": [], "read_tps_mean": 40000.0,
           "mem": {}, "engine_sha256": ["shaM"], "engine_exe": ["/x"],
           "env_overrides": [], "guard": "off", "notes": []}, open(sys.argv[1], "w"))
PY
"$PY" "$MISS/../main/diag/validation/diag_validate_report.py" report --run-stamp misscase \
  --boots 2 --reads 4 --harness stub --guard off --events "$MISS/good.json" "$MISS/gone.json" \
  --md "$MISS/misscase.md" --json "$MISS/misscase.json" > "$MISS/report.out" 2>&1
miss_rc=$?
check "a missing event file still writes a summary" "true" \
  "$( [[ -s $MISS/misscase.md && -s $MISS/misscase.json ]] && echo true || echo false )"
check "the summary flags the missing event file" "1" \
  "$("$PY" -c 'import json,sys; print(len(json.load(open(sys.argv[1]))["missing_event_files"]))' "$MISS/misscase.json" 2>/dev/null)"
check "the missing-event report exits 1 (incomplete)" 1 "$miss_rc"
check_contains "the md names the missing event file" "gone.json" "$(cat "$MISS/misscase.md" 2>/dev/null)"

# --------------------------------------------------------------- 11. --dir guard
bad_out=$(bash "${BASH_SOURCE[0]}" --check-dir /tmp/opencode/validate-should-refuse 2>&1)
bad_rc=$?
check "--dir outside the fixture roots is refused" 2 "$bad_rc"
check_contains "the --dir refusal says where it may go" "must be under" "$bad_out"
if [[ -e /tmp/opencode/validate-should-refuse ]]; then
  say "FAIL  --dir refusal still created the path"
  fail=$((fail + 1))
else
  say "PASS  --dir refusal removed nothing"
  pass=$((pass + 1))
fi
# The live diag tree is evidence, not a fixture path: --dir out/diag/logs must be refused and
# the directory must still be there afterwards.
live_dir=$HERE/out/diag/logs
live_before=$( [[ -d $live_dir ]] && echo present || echo absent )
live_out=$(bash "${BASH_SOURCE[0]}" --check-dir "$live_dir" 2>&1)
live_rc=$?
live_after=$( [[ -d $live_dir ]] && echo present || echo absent )
check "--dir into the live out/diag tree is refused" 2 "$live_rc"
check "--dir refusal leaves the live tree in place" "$live_before" "$live_after"
check_contains "the live-tree refusal names out/diag" "live out/diag tree is never allowed" "$live_out"
inside=$("$PY" -c 'import os,sys; print(os.path.realpath(sys.argv[1]))' "$ROOT/inside-case")
good_rc=0
bash "${BASH_SOURCE[0]}" --check-dir "$inside" >/dev/null 2>&1 || good_rc=$?
check "a --dir inside the fixture root is accepted" 0 "$good_rc"

# --------------------------------------------------------------- nothing booted
count_prefix() {  # $1 dir, $2 prefix
  local dir=$1 prefix=$2 n=0 f
  local -a files=("$dir/$prefix"*)
  for f in "${files[@]}"; do
    [[ -e $f ]] && n=$((n + 1))
  done
  printf '%s' "$n"
}
check "the runner wrote one log per boot in the main case" 3 \
  "$(count_prefix "$MAIN/diag/logs" validate-fixture-boot)"
check "only the stub's preserved engine logs exist (no real harness log)" 3 \
  "$(count_prefix "$MAIN/diag/logs" ptrguard-)"
check "no real harness side logs exist" 0 \
  "$(count_prefix "$MAIN/diag/logs" diag-W8)"

say ""
say "test_diag_validate: $pass pass, $fail fail (fixture root $ROOT)"
((fail == 0)) && exit 0
exit 1
