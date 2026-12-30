#!/usr/bin/env bash
set -uo pipefail
cd /mnt/srcds/land-nemochonk/merge
EV=/mnt/srcds/land-nemochonk/merge/out/nemochonk_window_20261231_w4_decode_timer_and_regime_wave
source "$EV/w4_env.sh"
BOOT=${1:?boot tag}
shift
if [ $# -lt 2 ]; then echo "usage: $0 <boot> <leg> <maxtime> [<leg> <maxtime> ...]" >&2; exit 2; fi
TOTAL=0
FAILED=0
while [ $# -ge 2 ]; do
  LEG=$1
  MT=$2
  shift 2
  REQ="$EV/leg_${LEG}.json"
  [ -r "$REQ" ] || { echo "missing request $REQ" >&2; exit 2; }
  echo "=== leg=$LEG boot=$BOOT maxtime=$MT start=$(date -Iseconds)"
  bash "$EV/run_leg_arm.sh" "$LEG" "$REQ" "$MT" "$BOOT"
  LRC=$?
  echo "=== leg=$LEG exit=$LRC end=$(date -Iseconds)"
  [ "$LRC" -eq 0 ] || FAILED=1
done
echo "legs_run_result=$([ $FAILED -eq 0 ] && echo PASS || echo FAIL) boot=$BOOT at=$(date -Iseconds)"
exit $FAILED
