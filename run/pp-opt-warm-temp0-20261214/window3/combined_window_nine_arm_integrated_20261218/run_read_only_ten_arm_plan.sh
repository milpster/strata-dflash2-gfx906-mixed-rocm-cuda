#!/usr/bin/env bash
# Read-only ten-arm PLAN. Never passes --execute.
set -euo pipefail
cd /mnt/srcds/Strata
W=run/pp-opt-warm-temp0-20261214/window3
A="$W/arm_boot_configs_20261217"
B="$W/combined_window_seven_arm_bindings_20261217"
E="$W/combined_window_nine_arm_integrated_20261218/query_swizzle_extension_bindings_20261218"
S=d995df88459db53fa8995f81200dcdd23c797b5eec0913882d22f96bea9aa8c2
S3=ac44ee86435001f72658d5876a2aabde11112737b62bfe9fec2154baa1308891
S7=a0fe216e61caf4acab90310a88267c16f662ffd8711dda132f238eaee8c15e35
python3 -B "$W/combined_window_nine_arm_integrated_20261218/window_runner.py" \
  --host approved-prod-host \
  --expected-live-config prod-config-fastest-on-record-6e2b48f4-9d16742d.json \
  --out run/combined-window-ten-arm-20261218-execution \
  --arm "$A/01_attention_all_off_control.config.json" "$S" \
  --arm "$A/02_selector_mode_zero_control.config.json" "$S" \
  --arm "$B/03_down_projection_default_control.graded.config.json" "$S3" \
  --arm "$A/04_simt_mode_1.config.json" "$S" \
  --arm "$A/05_simt_mode_2.config.json" "$S" \
  --arm "$B/06_down_projection_table_on.graded.config.json" "$S3" \
  --arm "$B/07_wave64.graded.config.json" "$S7" \
  --arm "$E/08_query_swizzle.graded.config.json" "$S" \
  --arm "$E/09_query_swizzle_reduce12.graded.config.json" "$S" \
  --arm "$E/10_lane_cell_on.graded.config.json" "$S"
