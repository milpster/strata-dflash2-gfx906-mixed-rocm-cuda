#!/usr/bin/env bash
# leg_gate_outcome.sh - the single leg-outcome rule shared by the speed-window, speed-compare
# and fillcheck runners. Source it, then call:
#   leg_require_ok <label> <driver_rc> <gate_rc>
# It returns 0 only when BOTH the driver and the gate succeeded. A failed warm leg must fail
# the arm exactly like a failed measured leg; a nonzero gate rc (2 foreign, 3 missing, 4 no
# record, 5 unreadable blog, 6 empty/truncated slice or a malformed record - not a JSON
# object, or JSON that cannot be parsed) always fails the arm. The gate rc wins over
# the driver rc when both are nonzero, so the reason the evidence is unusable is preserved.
leg_require_ok() {
  local label=$1 drc=$2 grc=$3
  if [ "$drc" -ne 0 ] || [ "$grc" -ne 0 ]; then
    echo "LEG $label FAILED (driver rc $drc, gate rc $grc) - not banked"
    [ "$grc" -ne 0 ] && return "$grc"
    return "$drc"
  fi
  return 0
}
