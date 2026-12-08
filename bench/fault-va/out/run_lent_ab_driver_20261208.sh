#!/usr/bin/env bash
# run_lent_ab_driver_20261208.sh
# The single authorized re-fire window of the k1-vs-k2 (2*lent) speed A/B.
# Order: lent2 (k=2 CONTROL) THEN lent1 (k=1 TREATMENT), each TWICE - k2,k1,k2,k1.
# Two measured legs per arm across restarts. Do not reorder, rename or add arms.
# Runner is reused UNEDITED. fill 7000 is this runner's own regime.
#
# PROOF-ONLY SEAM: LENT_AB_MEMINFO overrides the meminfo source path used by the box
# gate (default /proc/meminfo). It exists ONLY so the readiness proof can point the gate
# at a fixture; unset in every real run, so the default behaviour is byte-identical.
#
# R1: the START gate (MemAvailable >= 13,312 MiB) re-runs at the ENGINE-DOWN moment
#     before each arm (after the previous stop), not once before the first leg.
# Leg memory is RECORDED, never judged: after each leg the record's own min_avail and
# max_swap_used_mib are printed, and the swap occupancy at start/end plus the per-leg
# swap and pswpin/pswpout deltas are stored in the record. No threshold, no comparison,
# no verdict, and NO path from any memory number to the invalid marker. (Ruling 2026-12-08 dropped
# the 11,264 flag floor: fast legs 9,575-14,518 and slow legs 10,587-13,276 overlap by
# 2.7 GiB, so in the pp80k class min_avail does not discriminate rate.)
# The verdict prints each leg's wall time, both pair deltas (leg1-vs-leg2, leg3-vs-leg4)
# and the agreement line.
# R3: DRY_RUN=1 exits non-zero when the box gate would refuse the round, so a scripted
#     ready-check cannot read "printed the sequence" as "ready". It still touches nothing.
set -uo pipefail
# Working tree: the production path unless LENT_AB_ROOT is set. A proof run in a
# throwaway worktree sets it; the default path is unchanged and the runner still fires
# with the same arguments.
cd "${LENT_AB_ROOT:-/mnt/srcds/Strata}" || exit 1

RUNNER=bench/fault-va/speed_window_20261208.sh
# Pins the round's vehicle: the fail-closed gate + warm-leg fail-hard + RUN_ID guard +
# speedvariants manifest check build of speed_window_20261208.sh.
# Verified below before anything touches prod.
RUNNER_MD5=6dfccdf4a80e0d758016609f8e99004c
LOG=logs/fire-speed-lent-ab-20261208.out
LAUNCHER=./launch-prod-ud-iq3xxs-dflash-w4-q4_0-mixed.sh
LAUNCHER_MD5=2671f06abe4f7d7dbf997f50055838d9
export STRATA_PROD_HELPER_FILL_MIB=7000

# START gate (hard), evaluated ENGINE-DOWN (once per round, and again before each arm
# after the previous stop): a tripwire on the start reading, set above the one bad
# captured start. logs/fire-speed-lent-ab-20261208.out holds both recorded boot-state
# captures (no gate print): 19:03:19 "available 11Gi" (~11,264 MiB), before a window
# ~2.5x slower than the day's fastest prefill (legs 417.823 / 424.994 s against a best
# of 161.899 s, pristine-20261208/records/cmp-prev-p1-pp80k.json) - which is why the
# gate sits above that reading and not above a fast one - and 23:45:06 "available 17Gi"
# (swap 2.5Gi, 0 steam, load 2.36). Nothing is derived from either capture; "11,000 MiB"
# was a rounding of the same 11Gi capture; 8,200 / 17,057 / 20,291 MiB are NOT
# ESTABLISHED and unused. This gate runs only engine-down, never on a leg's own memory.
MEMAVAIL_START_MIN_MIB=13312   # 13 GiB = 13312 MiB
# Leg memory has NO threshold and NO verdict. min_avail and swap are printed and stored
# as measured numbers only; nothing compares them and nothing can invalidate a leg.
# Swap is RECORDED, never gated: occupancy at leg start/end + the per-leg delta (plus
# pswpin/pswpout delta). Occupancy max cannot separate 2460 -> 2460 from a +2 GiB climb,
# so the deltas are what get stored.
# The four-leg sequence: k2,k1,k2,k1 - same arms, same order, repeated TWICE.
LEG_LIST="lent2 lent1 lent2 lent1"
ROOT=/mnt/srcds/Strata
PY="$ROOT/.venv/bin/python"
# Record names: ab9_driver.py writes <out>/f"{arm}-{leg}.json" (ab9_driver.py:449), and
# the runner passes --arm "speed-<arm>" with --leg "speed-<arm>-pp80k", so the real file
# carries the arm TWICE: records/<RUN_ID>/speed-<arm>-speed-<arm>-pp80k.json. Do not
# "simplify" the double arm; the single-arm name never exists.
RECROOT=bench/fault-va/out/speed-window-20261208/records

say() { echo "[$(date +%H:%M:%S)] $*"; }

step() {  # step <arm> <prep|boot|leg|stop|verdict> [run_id] - runner output appended to the window log
  local arm=$1 cmd=$2 rid=${3:-} rc
  say "--- runner $cmd $arm ---"
  if [ -n "$rid" ]; then
    # the driver pins the leg's RUN_ID so the record path is known exactly afterwards
    RUN_ID="$rid" bash "$RUNNER" "$cmd" "$arm" 2>&1 | tee -a "$LOG"
  else
    bash "$RUNNER" "$cmd" "$arm" 2>&1 | tee -a "$LOG"
  fi
  rc=${PIPESTATUS[0]}
  say "--- runner $cmd $arm rc=$rc ---"
  return $rc
}

restore_prod() {  # step 4 restore path, used only on a double failure
  say "PROD RESTORE PATH (window abort)"
  bash stop-prod.sh
  local m
  m=$(md5sum "$LAUNCHER" | awk '{print $1}')
  if [ "$m" != "$LAUNCHER_MD5" ]; then
    say "ABORT RESTORE: launcher md5 $m != $LAUNCHER_MD5 - PROD LEFT DOWN, manual attention required"
    return 1
  fi
  say "launcher md5 OK - launching prod (separate invocation)"
  setsid nohup "$LAUNCHER" > logs/fire-speed-lent-ab-restore.log 2>&1 < /dev/null &
  return 0
}

# --- B. runner fingerprint (fail closed, BEFORE anything touches prod) ---
runner_md5_check() {
  local got
  got=$(md5sum "$RUNNER" | awk '{print $1}')
  echo "runner md5: $got (want $RUNNER_MD5)"
  if [ "$got" != "$RUNNER_MD5" ]; then
    echo "ABORT: runner md5 mismatch: expected $RUNNER_MD5, actual $got - no prep/boot/leg/stop was run"
    return 2
  fi
  echo "runner md5 OK"
  return 0
}

# --- B2. launcher fingerprint (fail closed, BEFORE any prod-touching step) ---
# restore_prod re-checks the launcher at the moment it would relaunch prod; this check
# refuses the round up front, so a double failure can never leave prod unrestorable.
launcher_md5_check() {
  local got
  got=$(md5sum "$LAUNCHER" | awk '{print $1}')
  echo "launcher md5: $got (want $LAUNCHER_MD5)"
  if [ "$got" != "$LAUNCHER_MD5" ]; then
    echo "ABORT: launcher md5 mismatch: expected $LAUNCHER_MD5, actual $got - round must not start (no boot/stop was run)"
    return 2
  fi
  echo "launcher md5 OK"
  return 0
}

# --- C. box-state gate (MemAvailable + swap in use), fail closed ---
box_state_gate() {
  local ma_kb sw_total sw_free ma_mib sw_mib short_mib
  local mi="${LENT_AB_MEMINFO:-/proc/meminfo}"   # proof-only seam; unset => /proc/meminfo
  read -r ma_kb sw_total sw_free < <(
    awk '/^MemAvailable:/ {ma=$2} /^SwapTotal:/ {st=$2} /^SwapFree:/ {sf=$2} END {print ma, st, sf}' "$mi"
  )
  if [ -z "${ma_kb:-}" ] || [ -z "${sw_total:-}" ] || [ -z "${sw_free:-}" ]; then
    echo "ABORT: cannot read MemAvailable/SwapTotal/SwapFree from $mi"
    return 3
  fi
  ma_mib=$(( ma_kb / 1024 ))
  sw_mib=$(( (sw_total - sw_free) / 1024 ))
  echo "box state [source ${mi}]: MemAvailable ${ma_mib} MiB ($(( ma_mib / 1024 )) GiB) | swap in use ${sw_mib} MiB of $(( sw_total / 1024 )) MiB"
  if [ "$ma_mib" -lt "$MEMAVAIL_START_MIN_MIB" ]; then
    short_mib=$(( MEMAVAIL_START_MIN_MIB - ma_mib ))
    echo "ABORT: box-state gate: MemAvailable ${ma_mib} MiB < ${MEMAVAIL_START_MIN_MIB} MiB required - round must not start (no leg was run)"
    return 1
  fi
  # Swap is printed (recorded) but NOT gated: occupancy is history, and ~1.45 GiB of
  # desktop swap is the normal state (ruling 2026-12-08). Only MemAvailable gates.
  echo "box-state gate: PASS"
  return 0
}

# --- C2. post-leg memory record (numbers only, no verdict) ----------------------
# leg_record: this leg attempt's own record. The driver pins the runner's RUN_ID per
# attempt, so the path is exact and an older run's record can never be picked up
# (audit 2026-12-08: a cross-run glob silently credited leg 1's record to leg 3).
# The name is speed-<arm>-speed-<arm>-pp80k.json: <arm>-<leg>.json with --arm "speed-<arm>"
# and --leg "speed-<arm>-pp80k" (ab9_driver.py:449). The arm appears twice by construction.
leg_record() {  # leg_record <arm> <run_id> -> that attempt's speed-<arm>-speed-<arm>-pp80k.json, or empty
  local arm=$1 rid=$2
  [ -n "$rid" ] || return 0
  [ -f "$RECROOT/$rid/speed-$arm-speed-$arm-pp80k.json" ] \
    && echo "$RECROOT/$rid/speed-$arm-speed-$arm-pp80k.json"
}

# mem_snapshot: "<swap_mib> <pswpin> <pswpout>". Swap occupancy from the (seamable)
# meminfo; pswpin/pswpout from /proc/vmstat (cheap, no threshold, record only).
mem_snapshot() {
  local mi="${LENT_AB_MEMINFO:-/proc/meminfo}" st sf psin psout
  read -r st sf < <(awk '/^SwapTotal:/{st=$2}/^SwapFree:/{sf=$2}END{print st+0, sf+0}' "$mi")
  read -r psin psout < <(awk '/^pswpin /{a=$2}/^pswpout /{b=$2}END{print a+0, b+0}' /proc/vmstat 2>/dev/null)
  echo "$(( (${st:-0} - ${sf:-0}) / 1024 )) ${psin:-0} ${psout:-0}"
}

# leg_mem_record: RECORD ONLY. Print the leg record's own min_avail and max_swap with
# "(recorded, no verdict)", and store the swap occupancy at leg start/end plus the per-leg
# swap and pswpin/pswpout deltas under `leg_swap`. No threshold, no comparison, no
# adjective, and no path from any memory number to the invalid marker (ruling 2026-12-08 dropped
# the memory flag floor: min_avail does not discriminate rate in the pp80k class).
# Only this leg's own record gains the `leg_swap` annotation; its measured numbers are
# never deleted or rewritten.
leg_mem_record() {  # leg_mem_record <arm> <record> <swap_start> <psin_start> <psout_start> [note_log]
  local arm=$1 rec=$2 sw_start=${3:-0} psin_start=${4:-0} psout_start=${5:-0} note_log=${6:-$LOG}
  local avail maxswap sw_end psin_end psout_end swap_delta psin_delta psout_delta
  if [ -z "$rec" ] || [ ! -f "$rec" ]; then
    say "leg $arm: no record to annotate (MISSING) - nothing recorded"
    return 0
  fi
  read -r avail maxswap < <("$PY" -c "
import json, sys
d = json.load(open(sys.argv[1])); m = d.get('mem') or {}
print(m.get('min_avail_mib', 'NA'), m.get('max_swap_used_mib', 'NA'))
" "$rec" 2>/dev/null) || true
  if [ -z "${avail:-}" ] || [ "$avail" = "NA" ] || [ "${maxswap:-}" = "NA" ]; then
    say "leg $arm: record has no measured mem (min_avail/max_swap) - nothing recorded"
    return 0
  fi
  read -r sw_end psin_end psout_end < <(mem_snapshot)
  swap_delta=$(( sw_end - sw_start ))
  psin_delta=$(( psin_end - psin_start ))
  psout_delta=$(( psout_end - psout_start ))
  local memline="mem: min_avail ${avail} MiB | max_swap ${maxswap} MiB (recorded, no verdict) | record ${rec}"
  local swapline="swap: start ${sw_start} end ${sw_end} delta ${swap_delta} MiB | pswpin d${psin_delta} pswpout d${psout_delta} (recorded, no threshold)"
  say "$memline"
  say "$swapline"
  printf '%s\n%s\n' "[$(date +%H:%M:%S)] $memline" "[$(date +%H:%M:%S)] $swapline" >> "$note_log" 2>/dev/null || true
  "$PY" - "$rec" "$sw_start" "$sw_end" "$swap_delta" "$psin_delta" "$psout_delta" <<'PY'
import json, sys
p = sys.argv[1]
sws, swe, swd, psin, psout = sys.argv[2:7]
def mi(v):
    try: return int(v)
    except Exception: return None
try:
    d = json.load(open(p))
except Exception:
    d = {}
d["leg_swap"] = {
    "at_start_mib": mi(sws),
    "at_end_mib": mi(swe),
    "delta_mib": mi(swd),
    "pswpin_delta": mi(psin),
    "pswpout_delta": mi(psout),
}
json.dump(d, open(p, "w"), indent=1)
PY
  return 0
}

# round_verdict: print each leg's wall time and its recorded memory numbers (no verdict),
# then the TWO leg-pair deltas (leg1-vs-leg2 and leg3-vs-leg4), so drift confounded with
# the k2,k1,k2,k1 order shows as the two deltas disagreeing. Metric is the measured wall_s
# (lower = faster); delta = k1(b) - k2(a).
round_verdict() {  # round_verdict <rec1> <rec2> <rec3> <rec4> [log]
  local r1=$1 r2=$2 r3=$3 r4=$4
  say "===== ROUND VERDICT (k2,k1,k2,k1; pairs split) ====="
  "$PY" - "$r1" "$r2" "$r3" "$r4" <<'PY'
import json, sys
def load(p):
    try: return json.load(open(p))
    except Exception: return {}
rows = []
for i, p in enumerate(sys.argv[1:5], 1):
    d = load(p); m = d.get("mem") or {}; sw = d.get("leg_swap") or {}
    rows.append((i, d.get("arm", "?"), d.get("wall_s"),
                 m.get("min_avail_mib"), m.get("max_swap_used_mib"), sw.get("delta_mib"), p))
for i, arm, w, av, mx, sd, p in rows:
    print("  leg%d %-6s wall_s=%s  mem: min_avail %s MiB | max_swap %s MiB | swap_delta %s MiB (recorded, no verdict) | record %s"
          % (i, arm, w, av, mx, sd, p))
def pair(name, a, b):
    if a[2] is None or b[2] is None:
        print("  %s: insufficient data" % name); return None
    d = b[2] - a[2]
    print("  %s: k1-leg(b) - k2-leg(a) = %+.3f s" % (name, d)); return d
da = pair("pair A (leg1 k2 vs leg2 k1)", rows[0], rows[1])
db = pair("pair B (leg3 k2 vs leg4 k1)", rows[2], rows[3])
if da is not None and db is not None:
    agree = (da >= 0) == (db >= 0)
    print("  pair agreement: %s (sign A=%s B=%s)" % (
        "AGREE" if agree else "DISAGREE - drift confounded with order",
        "+" if da >= 0 else "-", "+" if db >= 0 else "-"))
PY
}

# --- proof seam: when SOURCED (the readiness proof harness), stop after the function
# definitions so the harness can drive them without running the window. Executed
# normally (BASH_SOURCE[0] == $0) this is a no-op and the window runs below. ----------
if [ "${BASH_SOURCE[0]}" != "${0}" ]; then
  return 0
fi

# --- D. dry run: print checks + sequence, never run prep/boot/leg/stop (needs DRY_RUN=1) ---
if [ "${DRY_RUN:-0}" = "1" ]; then
  say "===== DRY RUN (no prep/boot/leg/stop, no prod command) ====="
  runner_md5_check || exit $?
  launcher_md5_check || exit $?
  gate_rc=0
  box_state_gate || gate_rc=$?
  echo "--- resolved arm/leg sequence (would-be RUN_ID per leg) ---"
  i=0
  for arm in $LEG_LIST; do
    i=$(( i + 1 ))
    # would-be preview only: the driver mints and pins RUN_ID=<date>-<pid>-leg<N>-a<M>
    # per attempt and passes it to the runner's leg step; the dry run never invokes the runner.
    echo "  leg $i: arm $arm -> would-be RUN_ID $(date +%Y%m%dT%H%M%S)-$$-leg${i}-a1 (driver pins it; runner honours RUN_ID)"
  done
  echo "--- end of dry run ---"
  # R3: a dry run must not report success when the gate would refuse the round.
  if [ "$gate_rc" -ne 0 ]; then
    say "DRY RUN: box gate would REFUSE the round (rc $gate_rc) - NOT READY"
  else
    say "DRY RUN: box gate would admit the round - READY"
  fi
  exit "$gate_rc"
fi

runner_md5_check || exit $?
# launcher pin BEFORE any prod-touching step (restore_prod re-checks it at relaunch)
launcher_md5_check || exit $?
# START gate once per round (engine-down start).
box_state_gate || exit $?

declare -a LEG_REC
LEG=0
for arm in $LEG_LIST; do
  LEG=$(( LEG + 1 ))
  say "===== ARM $arm (leg $LEG) ====="
  # R1: START gate (MemAvailable >= 13,312) at the ENGINE-DOWN moment before each arm
  # (the previous arm's engine is already stopped). This gate never sees a leg's memory.
  box_state_gate; brc=$?
  if [ "$brc" -ne 0 ]; then
    say "ABORT: box degraded before leg $LEG ($arm) - round stopped, no leg banked"
    exit "$brc"
  fi
  # swap snapshot at leg start (engine down) for the per-leg delta
  read -r sw_start psin_start psout_start < <(mem_snapshot)
  LEG_RID="$(date +%Y%m%dT%H%M%S)-$$-leg${LEG}-a1"
  if step "$arm" prep && step "$arm" boot && step "$arm" leg "$LEG_RID" && step "$arm" stop && step "$arm" verdict; then
    say "===== ARM $arm OK (leg $LEG) ====="
    LEG_REC[$LEG]=$(leg_record "$arm" "$LEG_RID")
    # Record the leg's measured memory + swap deltas. No verdict, no pass/fail here.
    leg_mem_record "$arm" "${LEG_REC[$LEG]}" "$sw_start" "$psin_start" "$psout_start" "$LOG"
    continue
  fi
  say "===== ARM $arm FAILED - retry once from prep (cold re-fire, leg $LEG) ====="
  step "$arm" stop || true
  # R1 at the retry re-boot: a failed arm is exactly when the box may have degraded.
  # Same gate, same wording, same exit code as the round-start and per-arm sites.
  box_state_gate || exit $?
  read -r sw_start psin_start psout_start < <(mem_snapshot)
  LEG_RID="$(date +%Y%m%dT%H%M%S)-$$-leg${LEG}-a2"
  if step "$arm" prep && step "$arm" boot && step "$arm" leg "$LEG_RID" && step "$arm" stop && step "$arm" verdict; then
    say "===== ARM $arm OK on retry (leg $LEG) ====="
    LEG_REC[$LEG]=$(leg_record "$arm" "$LEG_RID")
    leg_mem_record "$arm" "${LEG_REC[$LEG]}" "$sw_start" "$psin_start" "$psout_start" "$LOG"
    continue
  fi
  say "===== ARM $arm FAILED TWICE - aborting window (leg $LEG) ====="
  step "$arm" stop || true
  restore_prod
  exit 1
done

round_verdict "${LEG_REC[1]:-}" "${LEG_REC[2]:-}" "${LEG_REC[3]:-}" "${LEG_REC[4]:-}" "$LOG"
say "===== WINDOW DONE: all legs completed (k2,k1,k2,k1) ====="
exit 0
