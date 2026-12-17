#!/usr/bin/env bash
# fv_legs_all.sh - fire a boot's legs in runbook order (3 seeds then dec144k), sequentially.
#   usage: bash bench/fault-va/fv_legs_all.sh <KEY> <ON|OFF|PIN>
# No stop, no boot: those stay separate invocations.
set -u
KEY="${1:?KEY}"; ARM="${2:?arm}"
cd /mnt/srcds/Strata || exit 1
for leg in seedA seedB seedC dec144k; do
  echo "########## $KEY $leg $(date -Is)"
  bash bench/fault-va/fv_leg.sh "$KEY" "$ARM" "$leg" 2>&1 | tail -2
done
echo "########## $KEY all legs done $(date -Is)"
.venv/bin/python bench/fault-va/fv_ack.py "$KEY" --json
