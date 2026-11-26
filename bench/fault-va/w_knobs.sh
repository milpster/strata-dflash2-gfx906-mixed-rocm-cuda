#!/usr/bin/env bash
# w_knobs.sh WINDOW - run a knob window's boots (W6 kernel axis, W7 residency axis).
#
# Why this exists: W6 and W7 are declared in the contract with a log_gate each, but no runner.
# Their pass criteria are enforced by --check (boot_checks reads each boot's own engine log), so
# this runner's job is only to walk the window's schedule safely - gate once, one run at a time,
# prove each boot's tuple before firing, run each leg in the foreground - and then let --check
# say whether the knob bound.
#
# Usage: w_knobs.sh W6|W7|W8 [--dry-run] [--waive-nonengine] [--only KEY]
#   --only KEY fires just that boot (KEY is WINDOW-ARM-BOOT-rREP, e.g. W8-A-pp-r2), so a single
#   missing claim rep can be filled without re-walking boots that already have a record.
#   exit 0 = every boot fired and --check passed
#   exit 2 = usage / lock held / not a knob window
#   exit 3 = prerequisite gate refused
#   exit 4 = a boot or leg failed
set -uo pipefail
cd /mnt/srcds/Strata || exit 1
ROOT=/mnt/srcds/Strata
PY=python3
LEGS=bench/ab-v0210/rpcprof/port_ab_legs.py
BOOT=bench/ab-v0210/rpcprof/port_ab_boot.sh
STOP=bench/ab-v0210/rpcprof/port_ab_stop.sh
PREREQ0=bench/ab-v0210/rpcprof/port_ab_prereq0.py
OUT=bench/ab-v0210/rpcprof/out/port-ab-20261123
LOGD=bench/fault-va/out/logs
LOCK=bench/fault-va/out/port-ab-runner.lock

WINDOW=${1:?usage: w_knobs.sh W6|W7|W8 [--dry-run] [--waive-nonengine] [--only KEY]}
shift
DRY=0; WAIVE=(); ONLY=""
while [ "$#" -gt 0 ]; do
  case "$1" in
    --dry-run) DRY=1 ;;
    --waive-nonengine) WAIVE=(--waive-nonengine) ;;
    --only) ONLY=${2:?--only needs a key like W8-A-pp-r2}; shift ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
  shift
done
# W6/W7 are the knob windows (each with a log_gate); W8 is the 58k window that carries a
# production env rather than a speed knob. All three are arm-scheduled windows this runner can
# walk, and --check decides each one's own criterion.
case "$WINDOW" in W6|W7|W8) ;; *) echo "$WINDOW is not a window this runner drives (W6, W7, W8)" >&2; exit 2 ;; esac

say() { echo "[$(date +%H:%M:%S)] $*"; }
mkdir -p "$LOGD"

# The window's boots in contract order, with each row's role and server arm.
ROWS=$($PY - "$ROOT" "$WINDOW" <<'PY'
import sys
sys.path.insert(0, sys.argv[1] + "/bench/ab-v0210/rpcprof")
import port_ab_legs as L, port_ab_contract as C
win = sys.argv[2]
for row in L.schedule(win):
    role = "warmup" if row.get("warmup") or int(row["rep"]) == 0 else "claim"
    shapes = ",".join(row["shapes"])
    print("%s %s %s %s %s %s" % (role, row["arm"], row["boot"], row["rep"],
                                  row.get("server_arm") or row["arm"], shapes))
PY
) || { echo "could not read the schedule for $WINDOW" >&2; exit 2; }

# --only filters the schedule to one boot. The schedule's columns are (role arm boot rep server
# shapes); the key form is WINDOW-ARM-BOOT-rREP, so the comparison rebuilds it from the columns
# rather than trusting the caller to have typed it in the right shape.
if [ -n "$ONLY" ]; then
  FILTERED=$(awk -v k="$ONLY" -v w="$WINDOW" 'w "-" $2 "-" $3 "-r" $4 == k' <<< "$ROWS")
  [ -n "$FILTERED" ] || { echo "no schedule row matches $ONLY in $WINDOW" >&2; exit 2; }
  ROWS=$FILTERED
fi

say "$WINDOW: $(echo "$ROWS" | wc -l) boot(s); the knob's pass criterion is enforced by --check"

if [ "$DRY" -eq 1 ]; then
  echo "$ROWS" | while read -r role arm boot rep srv shapes; do
    say "  DRY $WINDOW-$arm-$boot-r$rep ($role, engine $arm, server $srv): $shapes"
  done
  say "DRY RUN: nothing booted, nothing fired."
  exit 0
fi

exec 9>>"$LOCK" || { say "cannot open lock $LOCK"; exit 2; }
if ! flock -n 9; then say "LOCK HELD: $LOCK - another window runner is live"; exit 2; fi
printf 'pid %s start %s script %s\n' "$$" "$(date -Is)" "$0" > "$LOCK"
trap 'exec 9>&-' EXIT

say "prerequisite 0 (once)"
$PY "$PREREQ0" --out bench/fault-va/out/prereq-knobs --cache-dir "$OUT" "${WAIVE[@]}" > "$LOGD/knobs-prereq.log" 2>&1
gate=$?
verdict=$(grep -aE '^[[:space:]]*VERDICT:' "$LOGD/knobs-prereq.log" | tail -1 | sed 's/^[[:space:]]*//')
say "  gate: ${verdict:-no verdict} (exit $gate)"
[ "$gate" -eq 0 ] || { grep -aE 'FAIL:' "$LOGD/knobs-prereq.log" | sed 's/^ */    /' | cut -c1-130; exit 3; }

FAILED=0
while read -r role arm boot rep srv shapes; do
  key="$WINDOW-$arm-$boot-r$rep"
  say "boot $key ($role, engine $arm, server $srv)"
  setsid nohup "$BOOT" "$WINDOW" "$arm" "$boot" "$rep" --server-arm "$srv" "${WAIVE[@]}" \
    > "$LOGD/$key-boot.log" 2>&1 < /dev/null &
  h=""
  for i in $(seq 1 60); do
    h=$(curl -fsS -m 2 http://127.0.0.1:8009/health 2>/dev/null | head -c 8 || true)
    [ -n "$h" ] && { say "  healthy after ~$((i*5))s"; break; }
    sleep 5
  done
  if [ -z "${h:-}" ]; then
    say "  NOT HEALTHY - see $LOGD/$key-boot.log"; tail -3 "$LOGD/$key-boot.log" | sed 's/^/    /'
    FAILED=$((FAILED+1)); continue
  fi
  # prove the tuple before firing: the boot log's own identity line names engine and helper shas
  want=$($PY - "$ROOT" "$arm" <<'PY'
import sys
sys.path.insert(0, sys.argv[1] + "/bench/ab-v0210/rpcprof")
import port_ab_configs as pc
spec = pc.ARMS[sys.argv[2]]
print(spec["engine_sha256"][:12], spec["helper_sha256"][:8], spec["engine"])
PY
)
  # The boot log carries the FULL sha256; "want" holds 12- and 8-character prefixes. Compare
  # prefixes with prefixes: the first version compared a 12-char prefix against the full digest
  # and reported a mismatch on every boot, which cost this window three good boots.
  got=$(grep -a -m1 "^port_ab_boot: $key engine " "$LOGD/$key-boot.log" | awk '{print $4, $6}')
  # shellcheck disable=SC2086  # deliberate word splitting into three fields
  set -- $want          # engine_sha12 helper8 engine-path
  want_sha12=$1; want_helper8=$2
  got_sha=${got%% *}; got_helper=${got#* }; got_helper=${got_helper%% *}
  if [ "${got_sha:0:12}" != "$want_sha12" ] || [ "${got_helper:0:8}" != "$want_helper8" ]; then
    say "  BOOT-IDENTITY-MISMATCH $key expected engine ${want_sha12}... helper ${want_helper8}... found engine ${got_sha:0:12}... helper ${got_helper:0:8}..."
    bash "$STOP" "$WINDOW" "$arm" "$boot" "$rep" 2>&1 | tail -1 | sed 's/^/    /'
    FAILED=$((FAILED+1)); continue
  fi
  say "  identity ok: engine+helper '${got}'"
  ANNOUNCE=(); IFS=, read -r -a SH <<< "$shapes"; for s in "${SH[@]}"; do ANNOUNCE+=(--shape "$s"); done
  say "  firing ${shapes}"
  timeout 3600 "$PY" "$LEGS" --window "$WINDOW" --arm "$arm" --boot "$boot" --rep "$rep" "${ANNOUNCE[@]}" --run \
    > "$LOGD/$key-leg.log" 2>&1
  rc=$?
  tail -2 "$LOGD/$key-leg.log" | sed 's/^/    /'
  [ "$rc" -eq 0 ] || { say "  leg exited $rc"; FAILED=$((FAILED+1)); }
  bash "$STOP" "$WINDOW" "$arm" "$boot" "$rep" 2>&1 | tail -1 | sed 's/^/    /'
done <<< "$ROWS"

echo
say "--check $WINDOW (this is where the knob's pass criterion is decided):"
$PY "$LEGS" --check "$WINDOW" 2>&1 | grep -aE 'LOG GATE|VERDICT|FAIL|knob|read_tps|native projection|prompt kernels' | tail -12 | cut -c1-150
check=$?
[ "$FAILED" -eq 0 ] && [ "$check" -eq 0 ] && exit 0
say "exiting non-zero: $FAILED boot/leg failure(s), check exit $check"
exit 4