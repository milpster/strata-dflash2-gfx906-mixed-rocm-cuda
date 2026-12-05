#!/usr/bin/env bash
# pin_guard.sh ELABEL ELABEL_PATH EPID - the STRATA_PREFILL_ATOMICS boot gate for the re-measure.
#
# WHY THIS EXISTS: ab_window_runner.sh's step-6 env proof reads /proc/$EPID/environ for the ARM keys
# (^STRATA_NATIVE_MOE_|^STRATA_HIP_SWIGLU_FUSED$) only. The atomics pin is NOT an arm key - it is the
# validity condition every arm carries - so nothing in the runner asserts it per boot. This script is
# that assertion. It is the atomics1 pin README's boot gate, mechanized.
#
# usage: bash pin_guard.sh LABEL /abs/path/engine.log PID
#   LABEL  the boot label (A0-r1 ...), for the verdict line
#   ELOG   the engine log of THIS boot (appended per leg; the caller must pass a fresh/leg file)
#   PID    the engine pid (from run/trial-spill40-supervisor.json .engine_pid)
#
# exit 0 = PASS, 1 = FAIL (the boot must be discarded and the leg must not be read).
# The verdict is printed; the caller tees it beside the leg record.
set -uo pipefail

LABEL=${1:?usage: pin_guard.sh LABEL ELOG PID}
ELOG=${2:?usage: pin_guard.sh LABEL ELOG PID}
PID=${3:?usage: pin_guard.sh LABEL ELOG PID}

fail=0
say(){ printf '%s\n' "$*"; }
bad(){ printf 'FAIL %s: %s\n' "$LABEL" "$*"; fail=1; }

[[ -f $ELOG ]] || { echo "FAIL $LABEL: no engine log at $ELOG" >&2; exit 1; }
[[ $PID =~ ^[0-9]+$ ]] || { echo "FAIL $LABEL: engine pid '$PID' is not numeric" >&2; exit 1; }

# The elog is append-mode across boots: read ONLY the bytes this boot wrote. The caller passes the
# per-leg log; the supervisor truncates/rotates per boot, so the whole file is this boot's. To be
# safe against an appended file, take everything after the LAST 'engine started' line when present.
# No temp files: one tr pass into a process substitution, sliced by awk.
slice(){ tr -d '\0' < "$ELOG" | awk '/engine started/{buf=""} {buf=buf $0 "\n"} END{printf "%s", buf}'; }

# 1. the pin TOOK, exactly twice (one per init_prompt_paths call on the 2-GPU split).
took=$(slice | grep -ac 'STRATA_PREFILL_ATOMICS=not_allowed:')
# 2. the pin FAILED: any hit voids the boot.
failed=$(slice | grep -ac 'the pin FAILED')
# 3. the pin was set to the wrong value: the config did not land.
off=$(slice | grep -ac 'the pin is OFF')

say "=== pin guard $LABEL ($(date -Is)) elog=$ELOG pid=$PID"
say "STRATA_PREFILL_ATOMICS=not_allowed: $took   (want 2)"
say "the pin FAILED:                      $failed (want 0)"
say "the pin is OFF:                      $off    (want 0)"

((took == 2)) || bad "pin line count $took != 2 (a non-2-GPU split, or init re-entered)"
((failed == 0)) || bad "'the pin FAILED' seen $failed time(s) - the library default stands"
((off == 0)) || bad "'the pin is OFF' seen $off time(s) - the arm config value did not land"

# 4. the armed-at-4-or-6 void rule: a chunk step-down re-entered init after the pin line.
armed=$took
if ((armed > 2)); then
  bad "the pin line appeared $armed times (>2): init re-entered (chunk step-down / head-alias rebuild) - VOID"
fi

# 5. the /proc env proof for the pin itself (the runner covers the arm keys, not this).
if [[ -r /proc/$PID/environ ]]; then
  if tr '\0' '\n' < "/proc/$PID/environ" | grep -qxF 'STRATA_PREFILL_ATOMICS=not_allowed'; then
    say "/proc/$PID/environ: STRATA_PREFILL_ATOMICS=not_allowed PRESENT"
  else
    bad "/proc/$PID/environ does not carry STRATA_PREFILL_ATOMICS=not_allowed"
  fi
else
  say "/proc/$PID/environ unreadable (pid gone?) - env check SKIPPED, the elog counts decide"
fi

if ((fail == 0)); then
  say "PASS $LABEL: the atomics pin is armed on this boot"
  exit 0
fi
say "VOID $LABEL: do not read this boot's leg"
exit 1