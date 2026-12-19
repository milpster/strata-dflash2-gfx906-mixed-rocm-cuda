#!/usr/bin/env bash
# test_diag_boot.sh - fixture only: the diag harness must never write into the LIVE diag tree.
#
# Why this exists (2026-11-26): a fixture that tested the append-only engine-log gate wrote a
# synthetic "Memory access fault" stub into bench/fault-va/out/diag/logs/W8-A-pp-r0.engine.log -
# the exact path the real boot opens with "a".  A later run would have found a fault line it did not
# produce.  Every case here runs diag_boot.sh with FAULT_VA_DIAG_ROOT set to a throwaway tree, and
# the suite FAILS if any *.engine.log appears under the live logs afterwards.
#
# No boot, no GPU, no :8009 touch: every case is --dry-run or --selftest.
#
# Usage: test_diag_boot.sh [--dir DIR]
# Exit: 0 all cases pass, 1 a case failed.
set -uo pipefail

HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
SUT=$HERE/diag_boot.sh
LIVE=$HERE/out/diag
ROOT=${1:-$HERE/out/diag-fixtures}
[[ ${1:-} == --dir ]] && ROOT=${2:?--dir needs a path}
rm -rf -- "$ROOT"
mkdir -p "$ROOT"

say() { printf '%s
' "$*"; }
fail=0
pass=0
check() {  # $1 name, $2 expected exit, $3 actual exit, $4 haystack, $5 needle
  local name=$1 want=$2 got=$3 hay=$4 needle=$5
  if [[ $got == "$want" ]] && [[ $hay == *"$needle"* ]]; then
    say "PASS  $name (exit $got)"
    pass=$((pass + 1))
  else
    say "FAIL  $name (exit $got, wanted $want; missing: $needle)"
    fail=$((fail + 1))
  fi
}

# The live tree invariant is checked with the harness's own rule (--check-logs), not by counting
# *.engine.log: a real run keeps preserved ptrguard-*.engine.log files on purpose.
live_before=$(FAULT_VA_LIVE_DIAG=$LIVE bash "$SUT" --check-logs 2>&1)
live_before_rc=$?

# ---- 1. a stale non-empty P_ELOG under the fixture root is refused
mkdir -p "$ROOT/stale/logs"
printf 'attempt one\nMemory access fault by GPU node-2 (Agent handle: 0x1) on address 0x7f4ca2dc0000.\n' \
  > "$ROOT/stale/logs/W8-A-pp-r0.engine.log"
out=$(env -i PATH=/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin HOME="$HOME" \
  FAULT_VA_DIAG_ROOT="$ROOT"/stale FAULT_VA_SKIP_PREREQ0=1 bash "$SUT" --dry-run 2>&1)
rc=$?
check "stale P_ELOG refused" 1 "$rc" "$out" "engine log is not empty"
if [[ $out == *"append-only"* || $out == *"append"* ]]; then
  say "PASS  refusal names the append-only hazard"
  pass=$((pass + 1))
else
  say "FAIL  refusal does not name the append-only hazard"
  fail=$((fail + 1))
fi

# ---- 2. --fresh removes it and proceeds
out=$(env -i PATH=/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin HOME="$HOME" \
  FAULT_VA_DIAG_ROOT="$ROOT"/stale FAULT_VA_SKIP_PREREQ0=1 bash "$SUT" --dry-run --fresh 2>&1)
rc=$?
check "--fresh clears the engine log and proceeds" 0 "$rc" "$out" "dry run: every preflight gate passed"
# a dry run does not delete; it must say what a real run would delete, and the gate must pass.
if [[ $out == *"would remove"* && $out == *"engine log"* ]]; then
  say "PASS  --fresh (dry run) says it would remove the append-only engine log"
  pass=$((pass + 1))
else
  say "FAIL  --fresh (dry run) did not say it would remove the engine log"
  fail=$((fail + 1))
fi

# ---- 3. an exported STRATA_PTR_GUARD_ABORT=1 is refused before any boot
out=$(FAULT_VA_DIAG_ROOT="$ROOT"/live FAULT_VA_SKIP_PREREQ0=1 STRATA_PTR_GUARD_ABORT=1 bash "$SUT" --dry-run 2>&1)
rc=$?
check "exported ABORT refused" 1 "$rc" "$out" "STRATA_PTR_GUARD_ABORT is set"

# ---- 4. the health-wait selftest ends a REFUSING child at once and writes its runner log
out=$(FAULT_VA_DIAG_ROOT=$ROOT/selftest bash "$SUT" --selftest 2>&1)
rc=$?
check "selftest (early failure, fresh clear, outside-tree refusal, KILL, runner log)" 0 "$rc" "$out" "14 pass, 0 fail"
if [[ -s $ROOT/selftest/logs/W8-A-pp-r0-runner-dryrun.log || -s $ROOT/selftest/logs/W8-A-pp-r0-runner.log ]]; then
  say "PASS  runner log written under the fixture root"
  pass=$((pass + 1))
else
  say "FAIL  runner log missing under the fixture root"
  fail=$((fail + 1))
fi

# ---- 5. the live-log rule, both directions, on constructed trees
mkdir -p "$ROOT/live-ok/logs" "$ROOT/live-stale/logs" "$ROOT/live-junk/logs"
: > "$ROOT/live-ok/logs/ptrguard-W8-A-pp-r0-20260101-000000.engine.log"
: > "$ROOT/live-ok/logs/W8-A-pp-r0-runner.log"
: > "$ROOT/live-ok/logs/diag-W8-A-pp-r0-child.log"
: > "$ROOT/live-stale/logs/W8-A-pp-r0.engine.log"
: > "$ROOT/live-junk/logs/something-else.engine.log"
out=$(FAULT_VA_LIVE_DIAG=$ROOT/live-ok bash "$SUT" --check-logs 2>&1)
rc=$?
check "preserved ptrguard-*.engine.log accepted" 0 "$rc" "$out" "logs OK"
out=$(FAULT_VA_LIVE_DIAG=$ROOT/live-stale bash "$SUT" --check-logs 2>&1)
rc=$?
check "stale <key>.engine.log rejected" 1 "$rc" "$out" "STALE APPEND TARGET"
if [[ $out == *"--fresh removes it"* ]]; then
  say "PASS  stale-append message says how to fix it"
  pass=$((pass + 1))
else
  say "FAIL  stale-append message is not actionable"
  fail=$((fail + 1))
fi
out=$(FAULT_VA_LIVE_DIAG=$ROOT/live-junk bash "$SUT" --check-logs 2>&1)
rc=$?
check "an unrelated *.engine.log is rejected" 1 "$rc" "$out" "UNEXPECTED ENGINE LOG"

# ---- 5a. ambient environment: an exported knob not requested with --set-env is refused
ENVV="PATH=/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin"
out=$(env -i $ENVV HOME="$HOME" FAULT_VA_DIAG_ROOT="$ROOT"/amb FAULT_VA_SKIP_PREREQ0=1 \
  STRATA_REFILL_BLOCKING=0 bash "$SUT" --dry-run 2>&1)
rc=$?
check "exported unrequested knob refused" 1 "$rc" "$out" "STRATA_REFILL_BLOCKING is exported"
out=$(env -i $ENVV HOME="$HOME" FAULT_VA_DIAG_ROOT="$ROOT"/amb FAULT_VA_SKIP_PREREQ0=1 \
  STRATA_REFILL_BLOCKING=0 bash "$SUT" --dry-run --fresh --set-env STRATA_REFILL_BLOCKING=1 2>&1)
rc=$?
check "exported knob with --set-env proceeds" 0 "$rc" "$out" "dry run: every preflight gate passed"
if [[ $out == *"-u STRATA_REFILL_BLOCKING"* && $out == *'"STRATA_REFILL_BLOCKING": "1"'* ]]; then
  say "PASS  the launch strips the exported knob and the config supplies 1"
  pass=$((pass + 1))
else
  say "FAIL  the exported knob is not stripped or the config does not supply 1"
  fail=$((fail + 1))
fi

# ---- 5b. --guard off and the STRATA_REFILL_BLOCKING allowlist entry
out=$(env -i PATH=/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin HOME="$HOME" \
  FAULT_VA_DIAG_ROOT="$ROOT"/env FAULT_VA_SKIP_PREREQ0=1 \
  bash "$SUT" --dry-run --fresh --set-env STRATA_REFILL_BLOCKING=0 2>&1)
rc=$?
check "STRATA_REFILL_BLOCKING=0 refused (presence-only)" 2 "$rc" "$out" "BY PRESENCE"
out=$(env -i PATH=/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin HOME="$HOME" \
  FAULT_VA_DIAG_ROOT="$ROOT"/env FAULT_VA_SKIP_PREREQ0=1 \
  bash "$SUT" --dry-run --fresh --set-env STRATA_REFILL_BLOCKING=1 2>&1)
rc=$?
check "STRATA_REFILL_BLOCKING=1 accepted and recorded" 0 "$rc" "$out" '"STRATA_REFILL_BLOCKING": "1"'
out=$(env -i PATH=/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin HOME="$HOME" \
  FAULT_VA_DIAG_ROOT="$ROOT"/env FAULT_VA_SKIP_PREREQ0=1 \
  bash "$SUT" --dry-run --fresh --guard off 2>&1)
rc=$?
check "--guard off accepted" 0 "$rc" "$out" "GUARD OFF (diagnostic)"
if [[ $out == *'"STRATA_PTR_GUARD": "1"'* ]]; then
  say "FAIL  --guard off still put STRATA_PTR_GUARD in the config"
  fail=$((fail + 1))
else
  say "PASS  --guard off leaves no STRATA_PTR_GUARD in the config"
  pass=$((pass + 1))
fi
out=$(env -i PATH=/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin HOME="$HOME" \
  FAULT_VA_DIAG_ROOT="$ROOT"/env FAULT_VA_SKIP_PREREQ0=1 \
  bash "$SUT" --dry-run --fresh --guard off --set-env STRATA_REFILL_BLOCKING=1 2>&1)
rc=$?
check "--guard off with the refill switch" 0 "$rc" "$out" "GUARD OFF (diagnostic)"

# ---- 5b2. the attribution knobs: presence-only, recorded, and nothing else admitted
for knob in STRATA_PREFILL_TIMING STRATA_ENGINE_SPANS; do
  out=$(env -i PATH=/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin HOME="$HOME"     FAULT_VA_DIAG_ROOT="$ROOT"/attr FAULT_VA_SKIP_PREREQ0=1     bash "$SUT" --dry-run --fresh --guard off --set-env "$knob"=1 2>&1)
  rc=$?
  needle=$(printf '"%s": "1"' "$knob")
  check "$knob=1 accepted and recorded in the config" 0 "$rc" "$out" "$needle"
  out=$(env -i PATH=/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin HOME="$HOME"     FAULT_VA_DIAG_ROOT="$ROOT"/attr FAULT_VA_SKIP_PREREQ0=1     bash "$SUT" --dry-run --fresh --guard off --set-env "$knob"=0 2>&1)
  rc=$?
  check "$knob=0 refused (presence-only)" 2 "$rc" "$out" "BY PRESENCE"
done
out=$(env -i PATH=/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin HOME="$HOME"   FAULT_VA_DIAG_ROOT="$ROOT"/attr FAULT_VA_SKIP_PREREQ0=1   bash "$SUT" --dry-run --fresh --set-env STRATA_TRACE=1 2>&1)
rc=$?
check "an unlisted knob still refuses" 2 "$rc" "$out" "is not allowlisted"
out=$(env -i PATH=/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin HOME="$HOME"   FAULT_VA_DIAG_ROOT="$ROOT"/attr FAULT_VA_SKIP_PREREQ0=1   bash "$SUT" --dry-run --fresh --guard off   --set-env STRATA_PREFILL_TIMING=1 --set-env STRATA_ENGINE_SPANS=1 2>&1)
rc=$?
check "both attribution knobs together" 0 "$rc" "$out" '"STRATA_ENGINE_SPANS": "1"' 

# ---- 5c. trial_note names the guard state in both modes
out=$(env -i PATH=/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin HOME="$HOME" \
  FAULT_VA_DIAG_ROOT="$ROOT"/note FAULT_VA_SKIP_PREREQ0=1 bash "$SUT" --dry-run --fresh 2>&1)
rc=$?
check "trial_note names the guard when on" 0 "$rc" "$out" "STRATA_PTR_GUARD=1 (guard armed)"
out=$(env -i PATH=/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin HOME="$HOME" \
  FAULT_VA_DIAG_ROOT="$ROOT"/note FAULT_VA_SKIP_PREREQ0=1 bash "$SUT" --dry-run --fresh --guard off 2>&1)
rc=$?
check "trial_note names GUARD OFF" 0 "$rc" "$out" "GUARD OFF (diagnostic)"

# ---- 5e. --max-tokens: the long-decode knob
mt() { env -i PATH=/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin HOME="$HOME" \
  FAULT_VA_DIAG_ROOT="$ROOT"/mt FAULT_VA_SKIP_PREREQ0=1 bash "$SUT" "$@" 2>&1; }
out=$(mt --dry-run --max-tokens 256); rc=$?
check "max-tokens 256 reaches the driver and trial_note" 0 "$rc" "$out" "--max-tokens 256"
if [[ $out == *"DECODE (--max-tokens 256)"* ]]; then
  say "PASS  max-tokens 256 recorded in trial_note"
  pass=$((pass + 1))
else
  say "FAIL  max-tokens 256 not recorded in trial_note"
  fail=$((fail + 1))
fi
out=$(mt --fixture-reads ok --max-tokens 256); rc=$?
check "read-loop line names the decode length" 0 "$rc" "$out" "(max_tokens 256)"
for bad in 0 4096 abc; do
  out=$(mt --dry-run --max-tokens "$bad"); rc=$?
  check "max-tokens $bad refused" 2 "$rc" "$out" "outside the accepted range 1..2048"
done
out=$(mt --dry-run); rc=$?
check "default decode is still 16" 0 "$rc" "$out" "--max-tokens 16"

# ---- 5f. --set-arg: the allowlisted engine-argv override (dry-run only, boots nothing)
sa() { env -i PATH=/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin HOME="$HOME" \
  FAULT_VA_DIAG_ROOT="$ROOT"/setarg FAULT_VA_SKIP_PREREQ0=1 bash "$SUT" "$@" 2>&1; }

# (a) accepted, and the pair really is appended exactly once at the args tail
out=$(sa --dry-run --fresh --set-arg=--adapt-swaps=0); rc=$?
check "--set-arg=--adapt-swaps=0 accepted" 0 "$rc" "$out" "dry run: every preflight gate passed"
if [[ $out == *"appended --adapt-swaps 0"* && $out == *"/proc/<engine>/cmdline"* ]]; then
  say "PASS  the patch reports the append and the dry run announces the argv proof"
  pass=$((pass + 1))
else
  say "FAIL  the append or the argv proof is not announced"
  fail=$((fail + 1))
fi
setarg_cfg=$ROOT/setarg/configs/W8-A-pp-r0.json
pair=$(jq -r '.args[-2:] | join(" ")' "$setarg_cfg" 2>/dev/null)
count=$(jq -r '.args as $a | [range(0; ($a|length) - 1) | select($a[.] == "--adapt-swaps" and $a[. + 1] == "0")] | length' "$setarg_cfg" 2>/dev/null)
if [[ $pair == "--adapt-swaps 0" && $count == 1 ]]; then
  say "PASS  the pair is the args tail and appears exactly once"
  pass=$((pass + 1))
else
  say "FAIL  args tail is '$pair' with '$count' pair(s) (wanted '--adapt-swaps 0', exactly once)"
  fail=$((fail + 1))
fi
for okv in 96 1024; do
  out=$(sa --dry-run --fresh --set-arg "--adapt-swaps=$okv"); rc=$?
  check "--adapt-swaps=$okv accepted" 0 "$rc" "$out" "dry run: every preflight gate passed"
done

# (b) a duplicate is refused: append-only means once
out=$(sa --dry-run --fresh --set-arg --adapt-swaps=0 --set-arg --adapt-swaps=0); rc=$?
check "duplicate --adapt-swaps refused" 2 "$rc" "$out" "is given twice"

# (c) a key outside the allowlist is refused
out=$(sa --dry-run --fresh --set-arg --foo=1); rc=$?
check "non-allowlisted --set-arg key refused" 2 "$rc" "$out" "is not allowlisted"

# (d) out-of-range and malformed values are refused (the 08 and 2^64+1 holes closed)
for badv in 1025 08 18446744073709551617; do
  out=$(sa --dry-run --fresh --set-arg "--adapt-swaps=$badv"); rc=$?
  check "--adapt-swaps=$badv refused" 2 "$rc" "$out" "needs an integer 0..1024"
done
if [[ $out == *"value too great for base"* ]]; then
  say "FAIL  bash arithmetic still reads the value as octal"
  fail=$((fail + 1))
else
  say "PASS  no octal-parse noise from the value check"
  pass=$((pass + 1))
fi

# ---- 5d. exit decision: guard lines are evidence, never a trigger
run_exit() { env -i PATH=/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin HOME="$HOME" \
  FAULT_VA_DIAG_ROOT="$ROOT"/exit bash "$SUT" --fixture-exit "$1" 2>&1; }
out=$(run_exit ok-guarded); rc=$?
check "clean guarded boot exits 0 and still prints guard lines" 0 "$rc" "$out" "strata ptr-guard:"
out=$(run_exit fault-guarded); rc=$?
check "guarded boot with a fault exits 3" 3 "$rc" "$out" "kernel fault lines: 1"
out=$(run_exit clean-guardoff); rc=$?
check "clean guard-off boot exits 0" 0 "$rc" "$out" "no fault observed"
out=$(run_exit fault-guardoff); rc=$?
check "guard-off boot with a fault exits 3" 3 "$rc" "$out" "NO guard line"
out=$(run_exit fault-noguard); rc=$?
check "a fault with no guard line keeps its diagnostic and exits 3" 3 "$rc" "$out" "NO guard line"

# ---- 6. read-loop cadence: guard lines are not a stop condition; a kernel fault is
for pair in ok:3 fault2:2 oldfault:3; do
  fcase=${pair%%:*}
  fwant=${pair##*:}
  out=$(FAULT_VA_DIAG_ROOT=$ROOT/reads/$fcase bash "$SUT" --fixture-reads "$fcase" 2>&1)
  rc=$?
  check "fixture-reads $fcase fires $fwant read(s)" 0 "$rc" "$out" "reads fired $fwant"
done

# ---- 7. the REAL live tree must satisfy the same rule (preserved logs allowed, no stale target)
live_after=$(FAULT_VA_LIVE_DIAG=$LIVE bash "$SUT" --check-logs 2>&1)
live_after_rc=$?
if [[ $live_before_rc -eq 0 && $live_after_rc -eq 0 ]]; then
  say "PASS  live diag logs satisfy the rule before and after (preserved logs allowed; no stale append target)"
  pass=$((pass + 1))
else
  say "FAIL  live diag logs violate the rule (before=$live_before_rc after=$live_after_rc):"
  printf '%s\n%s\n' "$live_before" "$live_after" | sed 's/^/      /'
  fail=$((fail + 1))
fi

say ""
say "test_diag_boot: $pass pass, $fail fail (fixture root $ROOT, live $LIVE)"
((fail == 0)) && exit 0
exit 1
