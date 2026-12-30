#!/usr/bin/env bash
set -uo pipefail
cd /mnt/srcds/land-nemochonk/merge
W4=out/nemochonk_window_20261231_w4_decode_timer_and_regime_wave
D=$W4/_cpu_dryrun
mkdir -p "$D"
cp "$W4/check_leg_decode_rows_w4.py" "$W4/check_leg_arithmetic_w4.py" "$D/"
python3 "$W4/dryrun_make_fixtures.py" "$(pwd)/$D" > /dev/null
cp "$W4/slice_leg_stats_w3.py" "$D/"
python3 "$W4/dryrun_make_level2_log.py" "$(pwd)/$D" > /dev/null
for t in lw4_arith_l2_8k lw4_arith_l2_16k lw4_arith_l2_over lw4_arith_l2_trunk_missing_ms lw4_arith_l2_drainfail; do
  ( cd "$D" && NC_LOGL="$(pwd)/${t}_engine_source.log" python3 slice_leg_stats_w3.py "$t" > /dev/null )
done
RC=0
chk() {
  local want="$1" name="$2" sum="$3" lt="$4"
  shift 4
  out=$(python3 "$D/check_leg_decode_rows_w4.py" "$D/$name" "$D/$sum" "$lt" 2>&1)
  rc=$?
  verdict=FAIL; [ $rc -eq 0 ] && verdict=PASS
  if [ "$verdict" = "$want" ]; then echo "decode_gate=$verdict as_expected $name"; else echo "decode_gate=$verdict EXPECTED_$want $name"; echo "$out" | grep '^gate=' ; RC=1; fi
}
chk PASS dec2_v2_stream_stats.txt dec2_v2_summary.json 1
chk FAIL dec2_short_stream_stats.txt dec2_short_summary.json 1
chk FAIL dec2_unpaired_stream_stats.txt dec2_unpaired_summary.json 1
chk FAIL dec2_widecall_stream_stats.txt dec2_widecall_summary.json 1
chk PASS dec2_coldwait_stream_stats.txt dec2_coldwait_summary.json 1
chk FAIL dec2_nocompl_stream_stats.txt dec2_nocompl_summary.json 1
echo
achk() {
  local want="$1" name="$2" level="$3"
  out=$(python3 "$D/check_leg_arithmetic_w4.py" "$D/$name" "$level" 2>&1)
  rc=$?
  verdict=FAIL; [ $rc -eq 0 ] && verdict=PASS
  if [ "$verdict" = "$want" ]; then echo "arithmetic_gate=$verdict as_expected $name"; else echo "arithmetic_gate=$verdict EXPECTED_$want $name"; echo "$out" | grep '^gate=' ; RC=1; fi
}
achk PASS arith_ok_stream_stats.txt 2
achk FAIL arith_over_stream_stats.txt 2
achk FAIL arith_negative_stream_stats.txt 2
achk FAIL arith_drainfail_stream_stats.txt 2
achk FAIL arith_missing_card_stream_stats.txt 2
achk PASS arith_both_cards_sum_stream_stats.txt 2
achk PASS arith_two_chunks_ok_stream_stats.txt 2
achk FAIL arith_two_chunks_over_stream_stats.txt 2
achk FAIL arith_trunk_missing_ms_stream_stats.txt 2
achk FAIL arith_moe_missing_ms_stream_stats.txt 2
echo
sachk() {
  local want="$1" name="$2" level="$3"
  out=$(python3 "$D/check_leg_arithmetic_w4.py" "$D/$name" "$level" 2>&1)
  rc=$?
  verdict=FAIL; [ $rc -eq 0 ] && verdict=PASS
  if [ "$verdict" = "$want" ]; then echo "slice_arithmetic=$verdict as_expected $name"; else echo "slice_arithmetic=$verdict EXPECTED_$want $name"; echo "$out" | grep '^gate=' ; RC=1; fi
}
sachk PASS lw4_arith_l2_8k_engine_slice.log 2
sachk PASS lw4_arith_l2_16k_engine_slice.log 2
sachk FAIL lw4_arith_l2_over_engine_slice.log 2
sachk FAIL lw4_arith_l2_trunk_missing_ms_engine_slice.log 2
sachk FAIL lw4_arith_l2_drainfail_engine_slice.log 2

sstats() {
  local name="$2"
  out=$(python3 "$D/check_leg_arithmetic_w4.py" "$D/$name" 2 2>&1)
  if printf '%s' "$out" | grep -q '^gate=REJECT'; then echo "slice_layout_guard=OK $name rejects the _stream_stats layout as it should"; else echo "slice_layout_guard=FAIL $name accepted a stage-rows-at-the-end file"; RC=1; fi
}
sstats x lw4_arith_l2_8k_stream_stats.txt

CW=$D/coldwait
rm -rf "$CW"; mkdir -p "$CW"
python3 "$W4/dryrun_make_coldwait_log.py" "$(pwd)/$CW" > /dev/null
cp "$W4/slice_leg_stats_w3.py" "$W4/build_legs_table_w4.py" "$CW/"
( cd "$CW" && NC_LOGL="$(pwd)/synthetic_cold.log" python3 slice_leg_stats_w3.py lw4_dec2_8k_1024 > /dev/null \
  && NC_LEGS_TABLE_OUT="$(pwd)/t.csv" python3 build_legs_table_w4.py > /dev/null 2>&1 )
cw=$(python3 -c "
import csv, sys
try:
    rows = list(csv.DictReader(open(sys.argv[1])))
except Exception:
    print('missing'); raise SystemExit
for r in rows:
    if r['leg'] == 'lw4_dec2_8k_1024':
        print(r['cold_wait_ms'] or 'blank')
        raise SystemExit
print('missing')
" "$CW/t.csv")
echo "cold_wait_field=$cw"
printf '%s' "$cw" | grep -q 'first=9.000 mean=0.531 max=9.000' && echo "cold_wait_aggregate=PASS first, mean and max over every DECODE pass" || { echo "cold_wait_aggregate=FAIL expected first=9.000 mean=0.531 max=9.000"; RC=1; }
echo "fixture_gate_rc=$RC"
exit $RC
