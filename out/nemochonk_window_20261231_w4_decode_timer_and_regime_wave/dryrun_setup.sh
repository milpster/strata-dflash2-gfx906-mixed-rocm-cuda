#!/usr/bin/env bash
set -uo pipefail
cd /mnt/srcds/land-nemochonk/merge
W4=out/nemochonk_window_20261231_w4_decode_timer_and_regime_wave
W3=out/nemochonk_window_20261230_w3_prefill_measured_wave
D=$W4/_cpu_dryrun
rm -rf "$D"
mkdir -p "$D"
for leg in lw3_dec_8k_1024 lw3_dec_80k_512 lw3_ref_8k_a lw3_probe_120k; do
  cp "$W3/${leg}_result.txt" "$D/${leg}_result.txt"
  cp "$W3/${leg}_summary.json" "$D/${leg}_summary.json"
  cp "$W3/${leg}_engine_slice.log" "$D/${leg}_engine_slice.log"
done
ls "$D"
