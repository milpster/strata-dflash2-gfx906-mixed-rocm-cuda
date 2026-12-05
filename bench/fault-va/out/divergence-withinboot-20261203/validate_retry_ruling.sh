#!/usr/bin/env bash
# validate_retry_ruling.sh - read-only validation of the oracle ruling f7bd18d66f implementation.
# No boots, no GPU, nothing touching :8009. Prints one line per check: PASS/FAIL + verbatim rc.
set -u
REPO=/mnt/srcds/Strata
W=$REPO/bench/fault-va/out/divergence-withinboot-20261203
FX=$REPO/bench/fault-va/out/live-racedraw-20261204/synthetic-ids-tests
PARSER=$W/parse_and_compare_ids.py
fails=0

# ---- D3: THE VALIDATION DUMP PASS CHECK (oracle follow-up, 2026-12-05) -----------------------
# The oracle's point: rc alone proves nothing, because the analyzer's main() ends with return 0
# whatever it finds - the VERDICT lives only in its printed lines. So the pass check for a coming
# window asserts on TEXT: the parser must print rc 0 and ZERO "retry pass (recognized)" lines, and
# the analyzer must print "PASS SIGNAL: no retry".
#
# THIS IS NOT THE RACEIDS1W EVIDENCE DUMP. That window HAS exactly one recognized retry (the
# section below asserts it), so a "zero retries" assertion cannot apply to it - it is the RACEIDS2
# VALIDATION window's check. The RACEIDS1W section is unchanged and still asserts its one retry.
#
# Defaults point at the RACEIDS2 artifacts; --validation-* overrides them. While the window has
# not booted the section SKIPs (never fails), so this gate stays green before the boot.
ONLY_VALIDATION=0
VD_DUMP=/home/srcds/strata-window-dumps/RACEIDS2-feat.bin
VD_ELOG=$W/logs/RACEIDS2-engine.log
VD_RECORDS=$W/records/RACEIDS2
VD_SENDS=8
VD_TOPK=10
while (( $# )); do
  case $1 in
    --only-validation)   ONLY_VALIDATION=1; shift ;;
    --validation-dump)   VD_DUMP=$2; shift 2 ;;
    --validation-elog)   VD_ELOG=$2; shift 2 ;;
    --validation-records) VD_RECORDS=$2; shift 2 ;;
    --validation-sends)  VD_SENDS=$2; shift 2 ;;
    --validation-topk)   VD_TOPK=$2; shift 2 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done

check_rc() {  # name expected actual
  if [[ $2 == "$3" ]]; then printf 'PASS  %-34s rc=%s (expected %s)\n' "$1" "$3" "$2"
  else printf 'FAIL  %-34s rc=%s (expected %s)\n' "$1" "$3" "$2"; fails=$((fails+1)); fi
}

check_eq() {  # name expected actual
  if [[ $2 == "$3" ]]; then printf 'PASS  %-34s %s (expected %s)\n' "$1" "$3" "$2"
  else printf 'FAIL  %-34s %s (expected %s)\n' "$1" "$3" "$2"; fails=$((fails+1)); fi
}

# The dump may be a single file OR the stage siblings "<dump>.0", "<dump>.30" (the engine writes
# one file per layer-split stage and the parser discovers them by glob, so the bare path is often
# absent on disk). Check both, or the gate would SKIP a dump that is really there.
dump_present() {  # base-path
  [[ -f $1 ]] && return 0
  local s
  for s in "$1".*; do [[ -f $s ]] && return 0; done
  return 1
}

run_validation_gate() {
  echo
  echo '== VALIDATION dump: the pass check (rc alone proves nothing - the analyzer exits 0 always) =='
  if ! dump_present "$VD_DUMP"; then
    printf 'SKIP  %-34s no dump at %s (nor %s.*; the window has not booted yet)\n' 'validation dump' "$VD_DUMP" "$VD_DUMP"
    return 0
  fi
  local parse_args=(--sends "$VD_SENDS" --topk "$VD_TOPK")
  [[ -d $VD_RECORDS ]] && parse_args+=(--records "$VD_RECORDS")
  python3 "$PARSER" "$VD_DUMP" "${parse_args[@]}" >/tmp/opencode/v_validation_parse.txt 2>&1
  check_rc 'validation dump parse' 0 $?
  local n_retry
  n_retry=$(grep -c 'retry pass (recognized)' /tmp/opencode/v_validation_parse.txt || true)
  check_eq 'validation retry passes' 0 "$n_retry"

  # A MISSING RECORDS DIR OR ELOG IS NOW A FAILURE, NOT A SKIP (oracle follow-up D3 residual).
  # dump_present already proved the window BOOTED, so the artifacts it should have written are
  # absent for a bad reason, not because there was no window. It matters structurally: the parser
  # never reads the elog, so it is BLIND to a decode non-finite; the analyzer is the ONLY detector.
  # A window with a decode non-finite, NO re-prefill (serve gave up, n > 0) and missing records
  # would otherwise give 8 groups -> parser PASS, analyzer SKIP -> TOTAL FAILURES 0: a false pass.
  local run_args=() d
  for d in "$VD_RECORDS"/run*; do [[ -d $d ]] && run_args+=(--run "$d"); done
  if (( ${#run_args[@]} == 0 )); then
    printf 'FAIL  %-34s no %s/run* dirs (the dump exists, so the window booted)\n' 'validation records' "$VD_RECORDS"
    fails=$((fails+1))
    return 0
  fi
  if [[ ! -f $VD_ELOG ]]; then
    printf 'FAIL  %-34s no elog at %s (the dump exists, so the window booted)\n' 'validation elog' "$VD_ELOG"
    fails=$((fails+1))
    return 0
  fi

  # ---- BOOT GATE: the armed / FAILED / OFF / started triple (oracle durability note) ----------
  # This triple used to exist only as prose in the journal. It is COMPUTED here from the elog this
  # section already validates and printed as ONE machine line, so a later reader greps the record
  # instead of trusting a note.
  #
  # THE LINE SHAPES ARE THE BINARY'S, NOT INVENTED. The pinned engine carries exactly TWO
  # STRATA_PREFILL_ATOMICS messages (string table of
  # run/castagna-ab-pin-20261204-atomics1/rpcw-hip/strata):
  #   ARMED: "strata prefill gemm: STRATA_PREFILL_ATOMICS=not_allowed: ... atomics disallowed (the pin took)"
  #   OFF:   "strata prefill gemm: STRATA_PREFILL_ATOMICS='<v>' is not 'not_allowed': the pin is OFF"
  # THERE ARE TWO MESSAGE FORMATS, and the ARMED one is a TWO-BRANCH %s: it prints
  # "...atomics disallowed (the pin took)" on success or "...atomics disallowed (the pin FAILED, the
  # library default stands)" when the library call fails - the latter string IS in the pinned binary.
  # SOURCE ANCHOR: helper-ipc-diet at c1b754e9c2 (the atomics1 pin's source, per its README),
  # src/prefill/gemm.cu - :695 the getenv/strcmp gate, :698-700 the two-branch %s, :703 "UNSET stays
  # silent". A bare path resolves in NEITHER other tree: the main checkout has no
  # STRATA_PREFILL_ATOMICS in src/prefill/gemm.cu (its :699 is Gemm::rebind), and the pin's PRIOR
  # commit 2bc3112b16 predates the atomics patch (bac4098227 + 04d99625a1 + c1b754e9c2). Qualify the
  # commit, not the strings index (a 1-based `strings` line number moves with every rebuild).
  # FAILED is the RESIDUAL (pin lines that are neither ARMED nor OFF) so BOTH the real FAILED branch
  # and any unenumerated outcome land there and fail the gate; verified by injecting that exact line.
  #
  # A NAIVE `grep not_allowed` WOULD BE WRONG: the ARMED line CONTAINS the word not_allowed, so it
  # counts armed lines (2 in RACEIDS2), never refusals. Engine elogs also carry NULL BYTES, so the
  # elog is stripped to a scratch copy before counting - never grepped raw, and the real elog is
  # only ever READ.
  local elog_plain=/tmp/opencode/v_validation_elog.txt
  tr -d '\0' < "$VD_ELOG" > "$elog_plain"
  local n_pin n_armed n_off n_failed n_started
  # anchored to the message prefix, not the bare variable name: a future echo of the variable
  # elsewhere in the elog would otherwise inflate n_pin and turn the residual into a false FAIL.
  # BOTH formats begin with this prefix, so armed and OFF are still both counted.
  n_pin=$(grep -cF 'strata prefill gemm: STRATA_PREFILL_ATOMICS' "$elog_plain" || true)
  n_armed=$(grep -cF 'atomics disallowed (the pin took)' "$elog_plain" || true)
  n_off=$(grep -cF 'the pin is OFF' "$elog_plain" || true)
  n_failed=$(( n_pin - n_armed - n_off ))
  n_started=$(grep -c 'engine started' "$elog_plain" || true)
  printf 'BOOT GATE: armed %d / FAILED %d / OFF %d / started %d\n' \
    "$n_armed" "$n_failed" "$n_off" "$n_started"
  # armed is NOT record-only any more: UNSET is SILENT in the pin code ("the default path writes
  # nothing"), so a window that never set STRATA_PREFILL_ATOMICS emits NO pin line and would pass
  # a record-only armed as "armed 0". Zero pin lines is the invisible-disarm case and must FAIL.
  if (( n_pin == 0 )); then
    printf 'FAIL  %-34s %s\n' 'boot gate armed' "0 pin lines: STRATA_PREFILL_ATOMICS never reached the engine (disarmed; UNSET is silent)"
    fails=$((fails+1))
  else
    printf 'INFO  %-34s %s\n' 'boot gate armed' "armed $n_armed of $n_pin pin line(s) (record: the device count varies by arm)"
  fi
  if (( n_failed > 0 )); then
    printf 'FAIL  %-34s %s\n' 'boot gate FAILED' "FAILED $n_failed pin line(s) that neither took nor reported OFF"
    fails=$((fails+1))
  else
    printf 'PASS  %-34s %s\n' 'boot gate FAILED' "FAILED 0"
  fi
  if (( n_off > 0 )); then
    printf 'FAIL  %-34s %s\n' 'boot gate OFF' "OFF $n_off (the pin did not take)"
    fails=$((fails+1))
  else
    printf 'PASS  %-34s %s\n' 'boot gate OFF' "OFF 0"
  fi
  if (( n_started != 1 )); then
    printf 'FAIL  %-34s %s\n' 'boot gate started' "started $n_started (expected exactly 1)"
    fails=$((fails+1))
  else
    printf 'PASS  %-34s %s\n' 'boot gate started' "started 1"
  fi

  python3 "$W/analyze_withinboot.py" --elog "$VD_ELOG" "${run_args[@]}" --aux-off \
    >/tmp/opencode/v_validation_analysis.txt 2>&1
  check_rc 'validation analyzer' 0 $?
  if grep -q 'PASS SIGNAL: no retry' /tmp/opencode/v_validation_analysis.txt; then
    printf 'PASS  %-34s %s\n' 'validation pass signal' "PASS SIGNAL: no retry present"
  else
    printf 'FAIL  %-34s %s\n' 'validation pass signal' "PASS SIGNAL: no retry ABSENT"
    fails=$((fails+1))
  fi
}

if (( ONLY_VALIDATION )); then
  run_validation_gate
  echo
  echo "TOTAL FAILURES: $fails"
  exit $(( fails > 0 ))
fi

echo '== syntax'
python3 -m py_compile "$PARSER"; check_rc 'py_compile parser' 0 $?
python3 -m py_compile "$W/analyze_withinboot.py"; check_rc 'py_compile analyzer' 0 $?
python3 -m py_compile "$FX/make_synthetic_fixtures.py"; check_rc 'py_compile fixtures' 0 $?
bash -n "$W/run_withinboot_repeat.sh"; check_rc 'bash -n runner' 0 $?

echo
echo '== the 9 pre-existing fixtures (regression)'
run_case() {  # dir expected extra-args...
  local d=$1 want=$2; shift 2
  ( cd "$FX/$d" && python3 "$PARSER" feat.bin "$@" --topk 16 >/tmp/opencode/v_$d.txt 2>&1 )
  check_rc "$d $*" "$want" $?
}
run_case case_match      0 --sends 2 --chunks 2
run_case case_diverge    0 --sends 4 --chunks 2 --records records/
run_case case_torn       2 --sends 2 --chunks 2
run_case case_trunc_tail 0 --sends 2 --chunks 2
run_case case_monotonic  0 --sends 2 --chunks 4
run_case case_router     0 --sends 2 --chunks 2 --router-input-elems 8
run_case case_router     4 --sends 2 --chunks 2
run_case case_hole       3 --sends 2 --chunks 2
run_case case_kmismatch  2 --sends 2 --chunks 2

echo
echo '== the 5 retry fixtures (new)'
run_case case_retry           0 --sends 2 --chunks 2
run_case case_retry_twice     3 --sends 2 --chunks 2
run_case case_retry_partial   3 --sends 2 --chunks 2
run_case case_retry_mixed     3 --sends 2 --chunks 2
run_case case_retry_one_stage 3 --sends 2 --chunks 2

echo
echo '== the real 8-send window dump'
python3 "$PARSER" /home/srcds/strata-window-dumps/RACEIDS1-feat.bin \
  --records "$W/records/RACEIDS1W" --sends 8 --topk 10 >/tmp/opencode/v_real.txt 2>&1
check_rc 'real dump' 0 $?

echo
echo '== the two R1 escapes'
mkdir -p /tmp/opencode/v_recdir && chmod 000 /tmp/opencode/v_recdir
python3 "$PARSER" /home/srcds/strata-window-dumps/RACEIDS1-feat.bin --records /tmp/opencode/v_recdir \
  --sends 8 --topk 10 >/tmp/opencode/v_r1a.txt 2>&1
check_rc 'R1a unreadable --records' 4 $?
chmod 755 /tmp/opencode/v_recdir && rm -rf /tmp/opencode/v_recdir
python3 "$PARSER" /home/srcds/strata-window-dumps/RACEIDS1-feat.bin --sends 8 --topk 10 \
  --digest-out /nonexistent/dir/manifest.tsv >/tmp/opencode/v_r1b.txt 2>&1
check_rc 'R1b unwritable --digest-out' 4 $?
tb=$(( $(grep -c Traceback /tmp/opencode/v_r1a.txt) + $(grep -c Traceback /tmp/opencode/v_r1b.txt) ))
check_rc 'R1 tracebacks' 0 "$tb"

echo
echo '== the analyzer on the real two-boot window'
python3 "$W/analyze_withinboot.py" --elog "$W/logs/RACEIDS1W-engine.log" \
  --run "$W/records/RACEIDS1W/run1" --run "$W/records/RACEIDS1W/run2" \
  --run "$W/records/RACEIDS1W/run3" --run "$W/records/RACEIDS1W/run4" \
  --aux-off >/tmp/opencode/v_analysis.txt 2>&1
check_rc 'analyzer real window' 0 $?
# D2 requires both cause lines to be printed ALWAYS: the retry count and the decode count are
# different questions and the window must never show one without the other. Asserted on TEXT,
# because the analyzer exits 0 whatever it finds (D3's own point).
grep -q '^RETRY COUNT ' /tmp/opencode/v_analysis.txt && rc=0 || rc=1
check_rc 'analyzer prints RETRY COUNT' 0 $rc
grep -q '^DECODE NON-FINITE ' /tmp/opencode/v_analysis.txt && rc=0 || rc=1
check_rc 'analyzer prints DECODE NON-FINITE' 0 $rc

echo
echo '== the analyzer unit tests'
python3 "$W/test_analyze_withinboot.py" >/tmp/opencode/v_tests.txt 2>&1
check_rc 'analyzer test suite' 0 $?

echo
echo '== the arm config digest (must be be77f265...)'
cfg=$(sha256sum "$W/configs/RACEIDS1.json" | cut -d' ' -f1)
if [[ $cfg == be77f2657a50669d8ea23ca4e9db6366872eb91ca22463510e0408936c86ae6a ]]; then
  printf 'PASS  %-34s %s\n' 'arm config sha256' "$cfg"
else printf 'FAIL  %-34s %s\n' 'arm config sha256' "$cfg"; fails=$((fails+1)); fi

# D3: the VALIDATION dump pass check. SKIPs while the window has not booted; the RACEIDS1W
# sections above are unchanged and still assert their one recognized retry.
run_validation_gate

echo
echo "TOTAL FAILURES: $fails"
exit $(( fails > 0 ))