#!/usr/bin/env bash
# logiccheck_argv_proof.sh - validates the SHIPPED prove_engine_argv() logic against REAL data.
# Boots nothing, touches no GPU, touches nothing on :8009. It only reads preserved artifacts:
#   - the argv a real boot actually started, from that boot's own preserved log
#     ("[strata] <time> engine started: <exe> --serve <args>", written by serve/server.py:1285)
#   - the real patched config the boot starts from
# The function text is EXTRACTED from the committed diag_boot.sh by sed, and only its two inputs
# are rewritten, so the logic under test is the shipped logic and tracks the committed code.
#
# Why the config block tail and not the literal argv tail: serve/server.py:1302 spawns
# [exe, --serve, *cfg_args, *server_appends], so --layer-split and --expert-helper-socket* follow
# the appended pair. The fixture ASSERTS that placement against the log before trusting itself.
#
# Usage: logiccheck_argv_proof.sh [WORKDIR]
# Exit: 0 all four checks pass, 1 any fails.
set -uo pipefail

REPO=/mnt/srcds/Strata
SUT=$REPO/bench/fault-va/diag_boot.sh
LOG=$REPO/bench/fault-va/out/diag/logs/ptrguard-W8-A-pp-r0-20261127-215118.engine.log
CFG=$REPO/bench/fault-va/out/diag/configs/W8-A-pp-r0.json
WORK=${1:-$REPO/bench/fault-va/out/diag-fixtures/logiccheck}
mkdir -p "$WORK" || exit 1

fail=0
say() { printf '%s\n' "$*"; }
ok()  { say "ok    $*"; }
bad() { say "FAIL  $*"; fail=$((fail + 1)); }

say "logiccheck: shipped prove_engine_argv() against real preserved artifacts (no boot)"
say "  sut  $SUT"
say "  log  $LOG"
say "  cfg  $CFG"
say ""

# ---- precondition 0: the working-tree script equals HEAD, so the extract tracks committed code
if [[ -n $(git -C "$REPO" status --porcelain=v1 -- bench/fault-va/diag_boot.sh) ]]; then
  bad "diag_boot.sh has uncommitted changes; the extract would not track the committed code"
else
  say "      diag_boot.sh clean against HEAD (extract tracks the committed file)"
fi

# ---- precondition 1: the real artifacts exist and the log holds an engine-started argv
[[ -r $SUT ]] || { say "FAIL: missing $SUT"; exit 1; }
[[ -r $LOG ]] || { say "FAIL: missing preserved boot log $LOG"; exit 1; }
[[ -r $CFG ]] || { say "FAIL: missing patched config $CFG"; exit 1; }
line=$(grep -ah 'engine started: ' "$LOG" | tail -1)
[[ -n $line ]] || { say "FAIL: no 'engine started:' line in $LOG"; exit 1; }

mapfile -t log_argv < <(printf '%s\n' "${line#*engine started: }" | tr ' ' '\n')
mapfile -t cfg_args < <(jq -r '.args[]' "$CFG")
(( ${#cfg_args[@]} > 2 )) || { say "FAIL: config args unreadable in $CFG"; exit 1; }
cut=$(( ${#cfg_args[@]} - 2 ))          # the config block without the appended pair
say "      log argv has ${#log_argv[@]} tokens; config has ${#cfg_args[@]} args (block $cut + pair 2)"

# ---- precondition 2: the log's config block equals the config's args minus the pair
mismatch=0
for ((i = 0; i < cut; i++)); do
  if [[ ${log_argv[i + 2]} != "${cfg_args[i]}" ]]; then
    mismatch=$((mismatch + 1))
    say "      first mismatch at $i: log '${log_argv[i + 2]}' vs cfg '${cfg_args[i]}'"
    break
  fi
done
if ((mismatch == 0)); then
  ok "the log's config block equals the patched config's args minus the pair"
else
  bad "the log's argv and the patched config disagree; the fixture is not trustworthy"
fi
say "      first server-appended token after the config block: ${log_argv[cut + 2]}"

# ---- extract the shipped function; rewrite only its two inputs
awk '/^prove_engine_argv\(\) \{/,/^\}$/' "$SUT" \
  | sed -e "s#/proc/\$EP/cmdline#$WORK/argv.txt#" \
        -e "s#jq -r '.args\[\]' \"\$CFG\"#jq -r '.args[]' \"$CFG\"#" > "$WORK/fn.sh"
if ! grep -q '^prove_engine_argv() {' "$WORK/fn.sh" || ! grep -q 'SETARG' "$WORK/fn.sh"; then
  say "FAIL: could not extract prove_engine_argv() from $SUT"; exit 1
fi
if grep -q '/proc/\$EP/cmdline' "$WORK/fn.sh"; then
  say "FAIL: the /proc input was not rewritten; the fixture would read the live system"; exit 1
fi
say "      extracted $(wc -l < "$WORK/fn.sh") lines of shipped logic into $WORK/fn.sh"
# shellcheck disable=SC1090
source "$WORK/fn.sh"
EP=fake

# write NUL-separated argv, exactly as /proc/<pid>/cmdline is: [exe --serve] block [pair] server
write_argv() {  # $1 out, rest = the pair tokens to insert (none = no pair)
  local out=$1; shift
  { printf '%s\0' "${log_argv[@]:0:cut+2}"
    (($#)) && printf '%s\0' "$@"
    printf '%s\0' "${log_argv[@]:cut+2}"; } > "$out"
}

say ""
say "--- 1. the pair at the config block tail, exactly once: must PASS"
write_argv "$WORK/argv.txt" --adapt-swaps 0
SETARG=(--adapt-swaps=0); prove_engine_argv; rc=$?
[[ $rc == 0 ]] && ok "rc 0" || bad "rc $rc, wanted 0"

say "--- 2. the flag present with a different value: must REFUSE"
write_argv "$WORK/argv.txt" --adapt-swaps 96
SETARG=(--adapt-swaps=0); prove_engine_argv >/dev/null; rc=$?
[[ $rc == 1 ]] && ok "rc 1 (refused)" || bad "rc $rc, wanted 1"

say "--- 3. no --set-arg: must SKIP with rc 0 (no behavior change for existing boots)"
write_argv "$WORK/argv.txt"
SETARG=(); prove_engine_argv >/dev/null; rc=$?
[[ $rc == 0 ]] && ok "rc 0 (skipped)" || bad "rc $rc, wanted 0"

say "--- 4. the pair duplicated in argv: must REFUSE (append-only means once)"
write_argv "$WORK/argv.txt" --adapt-swaps 0 --adapt-swaps 0
SETARG=(--adapt-swaps=0); prove_engine_argv >/dev/null; rc=$?
[[ $rc == 1 ]] && ok "rc 1 (refused a duplicate)" || bad "rc $rc, wanted 1"

say ""
say "logiccheck: $((4 - fail)) pass, $fail fail"
((fail == 0)) && exit 0
exit 1