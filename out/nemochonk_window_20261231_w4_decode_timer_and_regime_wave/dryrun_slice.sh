#!/usr/bin/env bash
set -uo pipefail
cd /mnt/srcds/land-nemochonk/merge
W4=out/nemochonk_window_20261231_w4_decode_timer_and_regime_wave
W3=out/nemochonk_window_20261230_w3_prefill_measured_wave
D=$W4/_cpu_dryrun
rm -rf "$D"
mkdir -p "$D"
cp "$W4/slice_leg_stats_w3.py" "$W4/check_leg_decode_rows_w4.py" "$W4/check_leg_arithmetic_w4.py" "$D/"
RC=0
for leg in lw3_dec_8k_1024 lw3_dec_80k_512 lw3_ref_8k_a lw3_probe_120k; do
  cp "$W3/${leg}_summary.json" "$D/${leg}_summary.json"
  cp "$W3/${leg}_engine_slice.log" "$D/${leg}_slice_source.log"
  N=$(stat -c %s "$D/${leg}_slice_source.log")
  printf 'log_off0=0\nlog_off1=%s\n' "$N" > "$D/${leg}_result.txt"
  echo "=== slice $leg"
  NC_LOGL="$(pwd)/$D/${leg}_slice_source.log" python3 "$D/slice_leg_stats_w3.py" "$leg" || RC=1
done
echo
echo '=== decode row gate on the W3 8k decode leg (no decode lines in build 4, so a REJECT is the expected verdict)'
python3 "$D/check_leg_decode_rows_w4.py" "$D/lw3_dec_8k_1024_stream_stats.txt" "$D/lw3_dec_8k_1024_summary.json" 5; echo "exit=$?"
echo
echo '=== decode row gate on the W3 80k decode leg'
python3 "$D/check_leg_decode_rows_w4.py" "$D/lw3_dec_80k_512_stream_stats.txt" "$D/lw3_dec_80k_512_summary.json" 5; echo "exit=$?"
echo
echo '=== decode row gate on the W3 reference leg (a non-decode shape, must REJECT on the TAIL rule)'
python3 "$D/check_leg_decode_rows_w4.py" "$D/lw3_ref_8k_a_stream_stats.txt" "$D/lw3_ref_8k_a_summary.json" 5; echo "exit=$?"
echo "dryrun_rc=$RC"
exit $RC
