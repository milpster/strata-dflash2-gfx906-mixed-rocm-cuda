#!/usr/bin/env bash
# validate_retry_ruling.sh - read-only validation of the oracle ruling f7bd18d66f implementation.
# No boots, no GPU, nothing touching :8009. Prints one line per check: PASS/FAIL + verbatim rc.
set -u
REPO=/mnt/srcds/Strata
W=$REPO/bench/fault-va/out/divergence-withinboot-20261203
FX=$REPO/bench/fault-va/out/live-racedraw-20261204/synthetic-ids-tests
PARSER=$W/parse_and_compare_ids.py
fails=0

check_rc() {  # name expected actual
  if [[ $2 == "$3" ]]; then printf 'PASS  %-34s rc=%s (expected %s)\n' "$1" "$3" "$2"
  else printf 'FAIL  %-34s rc=%s (expected %s)\n' "$1" "$3" "$2"; fails=$((fails+1)); fi
}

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

echo
echo "TOTAL FAILURES: $fails"
exit $(( fails > 0 ))