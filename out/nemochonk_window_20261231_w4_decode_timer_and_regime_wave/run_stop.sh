#!/usr/bin/env bash
set -uo pipefail
cd /mnt/srcds/land-nemochonk/merge
EV=${NC_EV:-/mnt/srcds/land-nemochonk/merge/out/nemochonk_window_20261231_w4_decode_timer_and_regime_wave}
TAG=${1:?tag}
cp /mnt/srcds/land-nemochonk/merge/run/nemochonk-probe-8010.log "$EV/${TAG}_engine.log" 2>/dev/null || true
NC_BIN="${NC_BIN:-out/window_binaries_20261230_wave3/standalone_gfx906_build/strata-nemochonk}" \
  NC_PORT=8010 journal/stop_dflash2_probe_window_20261227.sh > "$EV/${TAG}_stop_output.txt" 2>&1
RC=$?
echo "stop_exit=$RC at $(date -Iseconds)" >> "$EV/${TAG}_stop_output.txt"
cat "$EV/${TAG}_stop_output.txt"
exit $RC
