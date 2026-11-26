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

# live tree must be clean BEFORE the suite; otherwise the guard below proves nothing
live_before=$(find "$LIVE/logs" -name '*.engine.log' 2>/dev/null | wc -l)

# ---- 1. a stale non-empty P_ELOG under the fixture root is refused
mkdir -p "$ROOT/stale/logs"
printf 'attempt one\nMemory access fault by GPU node-2 (Agent handle: 0x1) on address 0x7f4ca2dc0000.\n' \
  > "$ROOT/stale/logs/W8-A-pp-r0.engine.log"
out=$(FAULT_VA_DIAG_ROOT=$ROOT/stale bash "$SUT" --dry-run 2>&1)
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
out=$(FAULT_VA_DIAG_ROOT=$ROOT/stale bash "$SUT" --dry-run --fresh 2>&1)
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
out=$(FAULT_VA_DIAG_ROOT=$ROOT/live STRATA_PTR_GUARD_ABORT=1 bash "$SUT" --dry-run 2>&1)
rc=$?
check "exported ABORT refused" 1 "$rc" "$out" "STRATA_PTR_GUARD_ABORT is set"

# ---- 4. the health-wait selftest ends a REFUSING child at once and writes its runner log
out=$(FAULT_VA_DIAG_ROOT=$ROOT/selftest bash "$SUT" --selftest 2>&1)
rc=$?
check "selftest (early failure, fresh clear, KILL escalation, runner log)" 0 "$rc" "$out" "6 pass, 0 fail"
if [[ -s $ROOT/selftest/logs/W8-A-pp-r0-runner.log ]]; then
  say "PASS  runner log written under the fixture root"
  pass=$((pass + 1))
else
  say "FAIL  runner log missing under the fixture root"
  fail=$((fail + 1))
fi

# ---- 5. the LIVE tree must still hold no engine log (the regression this suite exists for)
live_after=$(find "$LIVE/logs" -name '*.engine.log' 2>/dev/null | wc -l)
if [[ $live_before -eq 0 && $live_after -eq 0 ]]; then
  say "PASS  live diag logs hold no *.engine.log (before=$live_before after=$live_after)"
  pass=$((pass + 1))
else
  say "FAIL  live diag logs hold a *.engine.log (before=$live_before after=$live_after):"
  find "$LIVE/logs" -name '*.engine.log' | sed 's/^/      /'
  fail=$((fail + 1))
fi

say ""
say "test_diag_boot: $pass pass, $fail fail (fixture root $ROOT, live $LIVE)"
((fail == 0)) && exit 0
exit 1
