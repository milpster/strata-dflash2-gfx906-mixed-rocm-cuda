#!/usr/bin/env bash
set -uo pipefail
cd /mnt/srcds/land-nemochonk/merge
W3=$PWD/out/nemochonk_window_20261230_w3_prefill_measured_wave
W4=$PWD/out/nemochonk_window_20261231_w4_decode_timer_and_regime_wave
D=$W4/_cpu_dryrun_slice
rm -rf "$D"; mkdir -p "$D"
cp "$W4/slice_leg_stats_w3.py" "$D/"
RC=0
declare -A WANT=([lw3_dec_8k_1024]='204' [lw3_dec_80k_512]='72' [lw3_ref_8k_a]='0' [lw3_probe_120k]='0')
for t in lw3_dec_8k_1024 lw3_dec_80k_512 lw3_ref_8k_a lw3_probe_120k; do
  tr -d '\0' < "$W3/${t}_engine_slice.log" > "$D/${t}_source.log"
  cp "$W3/${t}_summary.json" "$D/"
  printf 'log_off0=0\nlog_off1=%s\n' "$(stat -c %s "$D/${t}_source.log")" > "$D/${t}_result.txt"
  out=$(cd "$D" && NC_LOGL="$D/${t}_source.log" python3 slice_leg_stats_w3.py "$t" 2>&1)
  line=$(echo "$out" | grep '^position_rule')
  got=$(echo "$line" | sed -n 's/.*decode_rows=\([0-9]*\).*/\1/p')
  [ "$got" = "${WANT[$t]}" ] && v=PASS || v=FAIL
  echo "slice_${v} $t expected_decode_rows=${WANT[$t]} $line"
  [ "$v" = PASS ] || RC=1
done
echo "slice_dryrun_rc=$RC"
exit $RC
