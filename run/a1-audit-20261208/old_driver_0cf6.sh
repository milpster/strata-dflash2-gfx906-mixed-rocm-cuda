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
# R2: after each leg its RECORD min_avail is compared to the LEG floor 11,264 MiB.
#     Default: RECORD AND FLAG - write a `contamination` field (min_avail, swap
#     occupancy at start/end, the swap delta, pswpin/pswpout delta) and print it; do
#     NOT abort and do NOT write .INVALID. One switch, LENT_AB_ENFORCE_LEG_INVALID
#     (default 0), hard-invalidates a min_avail < 11,264 leg (.INVALID + fail); SWAP
#     has NO hard path ever. 11,264..13,312 is the normal clean band: admitted, unflagged.
#     The verdict prints each leg's flag and the two pair deltas (leg1-vs-leg2, leg3-vs-leg4).
# R3: DRY_RUN=1 exits non-zero when the box gate would refuse the round, so a scripted
#     ready-check cannot read "printed the sequence" as "ready". It still touches nothing.
set -uo pipefail
cd /mnt/srcds/Strata || exit 1

RUNNER=bench/fault-va/speed_window_20261208.sh
# Pins the round's vehicle: the fail-closed gate + warm-leg fail-hard + RUN_ID guard
# build of speed_window_20261208.sh. Verified below before anything touches prod.
RUNNER_MD5=5842b68d8d2ba922735f138f4af766b4
LOG=logs/fire-speed-lent-ab-20261208.out
LAUNCHER=./launch-prod-ud-iq3xxs-dflash-w4-q4_0-mixed.sh
LAUNCHER_MD5=2671f06abe4f7d7dbf997f50055838d9
export STRATA_PROD_HELPER_FILL_MIB=7000

# START gate (hard), evaluated ENGINE-DOWN (once per round, and again before each arm
# after the previous stop). Derivation (banked): bad round starts read 11,000 MiB
# (19:03 preflight) and 8,200 MiB (17:3x open); measured pass readings 17,057 and
# 20,291 MiB. 13,312 excludes both bad starts by >=2.3 GiB and sits 3.7 GiB under the
# lowest pass. NEVER apply this at leg time: it would refuse 5 of 6 clean arms
# (spec4 12,829, spec8 13,137, tile32 12,764, tile64 12,818, lent2 12,767).
MEMAVAIL_MIN_MIB=13312   # 13 GiB = 13312 MiB
#
# LEG floor (flag), evaluated from the leg RECORD (engine resident). Derivation (banked):
# worst clean leg min_avail 12,764 (leaves 1,500 MiB margin); best degraded banked leg
# 10,799 (margin 465); hunt legs 10,100/10,228. Every banked leg is on the correct side.
# A leg in 11,264..13,312 is the NORMAL clean band: admitted, unflagged, banked.
MEMAVAIL_FLAG_MIB=11264  # 11 GiB = 11264 MiB
#
# ONE switch, AVAILABLE-MEMORY FLOOR ONLY: 0 = record-and-flag (default, no abort, no
# marker); 1 = a leg whose record min_avail < MEMAVAIL_FLAG_MIB is hard-invalidated
# (.INVALID) and the round fails. SWAP has NO hard-invalidation path, ever: no banked
# pair shows swap occupancy affects rate, and ~1.45 GiB of desktop residue is normal.
LEG_ENFORCE_INVALID=${LENT_AB_ENFORCE_LEG_INVALID:-0}
# Swap is RECORDED, never gated: occupancy at leg start/end + the per-leg delta (plus
# pswpin/pswpout delta). Occupancy is history; only the delta answers "was this leg swapping".
# The four-leg sequence: k2,k1,k2,k1 - same arms, same order, repeated TWICE.
LEG_LIST="lent2 lent1 lent2 lent1"
ROOT=/mnt/srcds/Strata
PY="$ROOT/.venv/bin/python"
# the runner writes records/<RUN_ID>/speed-<arm>-pp80k.json under this base
RECROOT=bench/fault-va/out/speed-window-20261208/records

say() { echo "[$(date +%H:%M:%S)] $*"; }

step() {  # step <arm> <prep|boot|leg|stop|verdict> - runner output appended to the window log
  local arm=$1 cmd=$2 rc
  say "--- runner $cmd $arm ---"
  bash "$RUNNER" "$cmd" "$arm" 2>&1 | tee -a "$LOG"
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
  echo "box state: MemAvailable ${ma_mib} MiB ($(( ma_mib / 1024 )) GiB) | swap in use ${sw_mib} MiB of $(( sw_total / 1024 )) MiB"
  if [ "$ma_mib" -lt "$MEMAVAIL_MIN_MIB" ]; then
    short_mib=$(( MEMAVAIL_MIN_MIB - ma_mib ))
    echo "ABORT: box-state gate failed: MemAvailable ${ma_mib} MiB < ${MEMAVAIL_MIN_MIB} MiB required (${short_mib} MiB short) - round must not start"
    return 1
  fi
  # Swap is printed (recorded) but NOT gated: occupancy is history, and ~1.45 GiB of
  # desktop swap is the normal state (ruling 2026-12-08). Only MemAvailable gates.
  echo "box-state gate: PASS"
  return 0
}

# --- C2. R2 post-leg memory note + the one switch --------------------------------
# newest_rec: the measured record the just-finished leg wrote, under records/<RUN_ID>/.
newest_rec() {  # newest_rec <arm> -> path of the newest speed-<arm>-pp80k.json, or empty
  ls -t "$RECROOT"/*/"speed-$1-pp80k.json" 2>/dev/null | head -1
}

# mem_snapshot: "<swap_mib> <pswpin> <pswpout>". Swap occupancy from the (seamable)
# meminfo; pswpin/pswpout from /proc/vmstat (cheap, no threshold, record only).
mem_snapshot() {
  local mi="${LENT_AB_MEMINFO:-/proc/meminfo}" st sf psin psout
  read -r st sf < <(awk '/^SwapTotal:/{st=$2}/^SwapFree:/{sf=$2}END{print st+0, sf+0}' "$mi")
  read -r psin psout < <(awk '/^pswpin /{a=$2}/^pswpout /{b=$2}END{print a+0, b+0}' /proc/vmstat 2>/dev/null)
  echo "$(( (${st:-0} - ${sf:-0}) / 1024 )) ${psin:-0} ${psout:-0}"
}

# contamination_note: R2. Read the leg record's measured min_avail, compare it to the
# LEG floor (MEMAVAIL_FLAG_MIB). ALWAYS record the swap occupancy at leg start/end + the
# delta and pswpin/pswpout delta into the record's own `contamination` field (never a
# second marker format, never .INVALID by default). With LEG_ENFORCE_INVALID=1 a leg
# whose min_avail < MEMAVAIL_FLAG_MIB is hard-invalidated (.INVALID) and the round fails;
# SWAP has no hard path. The record's measured numbers are never deleted or rewritten.
contamination_note() {  # contamination_note <arm> <record> <swap_start> <psin_start> <psout_start> [note_log]
  local arm=$1 rec=$2 sw_start=${3:-0} psin_start=${4:-0} psout_start=${5:-0} note_log=${6:-$LOG}
  local avail sw_end psin_end psout_end swap_delta psin_delta psout_delta flagged=0 verdict
  if [ -z "$rec" ] || [ ! -f "$rec" ]; then
    say "R2 leg $arm: no record to assess (MISSING) - nothing to record"
    return 0
  fi
  read -r avail < <("$PY" -c "import json,sys;d=json.load(open(sys.argv[1]));m=d.get('mem') or {};print(m.get('min_avail_mib','NA'))" "$rec" 2>/dev/null) || true
  if [ -z "${avail:-}" ] || [ "$avail" = "NA" ]; then
    say "R2 leg $arm: record has no min_avail_mib - not assessable"
    return 0
  fi
  read -r sw_end psin_end psout_end < <(mem_snapshot)
  swap_delta=$(( sw_end - sw_start ))
  psin_delta=$(( psin_end - psin_start ))
  psout_delta=$(( psout_end - psout_start ))
  if [ "$avail" -lt "$MEMAVAIL_FLAG_MIB" ]; then
    flagged=1; verdict="FLAGGED (min_avail < ${MEMAVAIL_FLAG_MIB})"
  else
    verdict="clean (min_avail >= ${MEMAVAIL_FLAG_MIB})"
  fi
  local note="R2 leg $arm: min_avail ${avail} MiB | swap start ${sw_start} end ${sw_end} delta ${swap_delta} MiB | pswpin d${psin_delta} pswpout d${psout_delta} -> ${verdict}"
  say "$note"
  printf '%s\n' "[$(date +%H:%M:%S)] CONTAMINATION NOTE: $note" >> "$note_log" 2>/dev/null || true
  "$PY" - "$rec" "$avail" "$MEMAVAIL_FLAG_MIB" "$flagged" "$sw_start" "$sw_end" "$swap_delta" "$psin_delta" "$psout_delta" <<'PY'
import json, sys
p = sys.argv[1]
avail, floorv, flagged, sws, swe, swd, psin, psout = sys.argv[2:10]
def mi(v):
    try: return int(v)
    except Exception: return None
try:
    d = json.load(open(p))
except Exception:
    d = {}
d["contamination"] = {
    "min_avail_mib": mi(avail),
    "memavail_flag_mib": mi(floorv),
    "flagged": flagged == "1",
    "swap_at_start_mib": mi(sws),
    "swap_at_end_mib": mi(swe),
    "swap_delta_mib": mi(swd),
    "pswpin_delta": mi(psin),
    "pswpout_delta": mi(psout),
}
json.dump(d, open(p, "w"), indent=1)
PY
  if [ "$flagged" = "1" ] && [ "$LEG_ENFORCE_INVALID" = "1" ]; then
    "$PY" - "$rec" <<'PYEOF'
import json, sys
sys.path.insert(0, '/mnt/srcds/Strata/bench/fault-va')
from speed_window_leg_gate import write_invalid
p = sys.argv[1]
try:
    d = json.load(open(p))
except Exception:
    d = {}
n = len(d.get('requests')) if isinstance(d.get('requests'), list) else 0
write_invalid(p, d, 'leg-min-avail-floor', 'INVALID', n, 0, '<leg-record mem>', 0, 0)
print('marked INVALID:', p + '.INVALID')
PYEOF
    say "R2 leg $arm: ENFORCE ON (avail floor) - marked INVALID, round fails"
    return 1
  fi
  return 0
}

# round_verdict: print each leg's flag and the TWO leg-pair deltas (leg1-vs-leg2 and
# leg3-vs-leg4), so drift confounded with the k2,k1,k2,k1 order shows as the two deltas
# disagreeing. Metric is the measured wall_s (lower = faster); delta = k1(b) - k2(a).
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
    d = load(p); c = d.get("contamination") or {}
    rows.append((i, d.get("arm", "?"), d.get("wall_s"),
                 c.get("min_avail_mib"), c.get("swap_delta_mib"), bool(c.get("flagged"))))
for i, arm, w, av, sd, flag in rows:
    print("  leg%d %-6s wall_s=%s min_avail=%s swap_delta=%s flagged=%s" % (i, arm, w, av, sd, flag))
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
  gate_rc=0
  box_state_gate || gate_rc=$?
  echo "--- resolved arm/leg sequence (would-be RUN_ID per leg) ---"
  i=0
  for arm in $LEG_LIST; do
    i=$(( i + 1 ))
    # would-be only: the runner mints its own RUN_ID=$(date +%Y%m%dT%H%M%S)-$$ fresh per leg
    # invocation; the driver never sets RUN_ID, so these four are preview-distinct by design.
    echo "  leg $i: arm $arm -> would-be RUN_ID $(date +%Y%m%dT%H%M%S)-${i} (runner mints date+PID per invocation)"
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
# START gate once per round (engine-down start).
box_state_gate || exit $?

declare -a LEG_REC
LEG=0
for arm in $LEG_LIST; do
  LEG=$(( LEG + 1 ))
  say "===== ARM $arm (leg $LEG) ====="
  # R1: START gate (MemAvailable >= 13,312) at the ENGINE-DOWN moment before each arm
  # (the previous arm's engine is already stopped). Never the leg-time floor here.
  if ! box_state_gate; then
    say "ABORT: box degraded before leg $LEG ($arm) - round stopped, no leg banked"
    exit 1
  fi
  # swap snapshot at leg start (engine down) for the per-leg delta
  read -r sw_start psin_start psout_start < <(mem_snapshot)
  if step "$arm" prep && step "$arm" boot && step "$arm" leg && step "$arm" stop && step "$arm" verdict; then
    say "===== ARM $arm OK (leg $LEG) ====="
    LEG_REC[$LEG]=$(newest_rec "$arm")
    # R2: record the leg's measured memory + swap delta; flag min_avail < 11,264.
    if ! contamination_note "$arm" "${LEG_REC[$LEG]}" "$sw_start" "$psin_start" "$psout_start" "$LOG"; then
      say "===== ARM $arm FLAGGED + ENFORCE ON (leg $LEG) - round failed ====="
      restore_prod
      exit 1
    fi
    continue
  fi
  say "===== ARM $arm FAILED - retry once from prep (cold re-fire, leg $LEG) ====="
  step "$arm" stop || true
  read -r sw_start psin_start psout_start < <(mem_snapshot)
  if step "$arm" prep && step "$arm" boot && step "$arm" leg && step "$arm" stop && step "$arm" verdict; then
    say "===== ARM $arm OK on retry (leg $LEG) ====="
    LEG_REC[$LEG]=$(newest_rec "$arm")
    if ! contamination_note "$arm" "${LEG_REC[$LEG]}" "$sw_start" "$psin_start" "$psout_start" "$LOG"; then
      say "===== ARM $arm FLAGGED + ENFORCE ON on retry (leg $LEG) - round failed ====="
      restore_prod
      exit 1
    fi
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
