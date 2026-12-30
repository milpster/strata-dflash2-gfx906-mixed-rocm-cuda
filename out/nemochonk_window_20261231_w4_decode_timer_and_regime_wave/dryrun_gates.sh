#!/usr/bin/env bash
set -uo pipefail
cd /mnt/srcds/land-nemochonk/merge
W4=out/nemochonk_window_20261231_w4_decode_timer_and_regime_wave
D=$W4/_cpu_dryrun
mkdir -p "$D"
cp "$W4/check_leg_decode_rows_w4.py" "$W4/check_leg_arithmetic_w4.py" "$D/"
python3 "$W4/dryrun_make_fixtures.py" "$(pwd)/$D" > /dev/null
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
echo "fixture_gate_rc=$RC"
exit $RC
