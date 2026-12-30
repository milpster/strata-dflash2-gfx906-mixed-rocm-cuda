#!/usr/bin/env bash
set -uo pipefail
cd /mnt/srcds/land-nemochonk/merge
EV=${NC_EV:-/mnt/srcds/land-nemochonk/merge/out/nemochonk_window_20261231_w4_decode_timer_and_regime_wave}
TAG=${1:?leg tag}
REQ=${2:?request json}
MAXTIME=${3:-3600}
BOOT=${4:?boot tag}
bash "$EV/check_leg.sh" pre "$TAG" "$BOOT" || { echo "refused: pre-leg gate failed for $TAG on $BOOT" >&2; exit 1; }
bash "$EV/run_leg.sh" "$TAG" "$REQ" "$MAXTIME" "$BOOT"
RC=$?
python3 "$EV/slice_leg_stats_w3.py" "$TAG" >> "$EV/${TAG}_summary.txt" 2>&1
python3 "$EV/analyze_leg_w3.py" "$TAG" "$EV" "$EV/${TAG}_engine_slice.log" > "$EV/${TAG}_summary_stdout.txt" 2>&1
bash "$EV/check_leg.sh" post "$TAG" "$BOOT"
PRC=$?
echo "leg=$TAG curl_exit=$RC leg_gate_exit=$PRC"
[ "$RC" -eq 0 ] && [ "$PRC" -eq 0 ]