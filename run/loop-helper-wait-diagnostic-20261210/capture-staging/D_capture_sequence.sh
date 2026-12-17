#!/bin/bash
# D. capture controller: waits for the decode markers in the engine log, then starts/stops
# the helper's nsys session and exports SQLite. Staging only; run it on the live host around
# a run_arm window boot (see G). Nothing here touches the engine or helper directly.
#
# Clock pair: at the decode-start marker it writes <out>/clock-pair.txt with one stamp
# immediately before nsys start and one immediately after it returns, plus start_rc,
# /proc/stat btime and, when --engine-pid is given, the engine's start time.  Each stamp
# is ONE python3 -S call that reads CLOCK_MONOTONIC, CLOCK_MONOTONIC_RAW, then the wall
# clock (time.time, CLOCK_REALTIME), then RAW and MONOTONIC again, so the wall reading is
# bracketed by the two monotonic readings; the residual is mono_before_end - mono_before
# (typically well under 1 ms) and is recorded per stamp.  Measured overhead: ~10 ms per
# stamp, ~20 ms per pair.  The wait_marker poll (0.2 s) means the stamp trails the marker
# line by up to 0.2 s.  The file is never removed.
#
# Artifact rule: this script never writes or truncates the engine log, never removes a
# capture.log, nsys-rep or partial sqlite, and on every failure path leaves all of them in
# place for E (engine-log records are the primary data; the NVIDIA capture is secondary).
# At the end of a successful capture it ends the session with --kill=sigterm so the launched
# helper process group is terminated too (nsys shutdown help: none|sigkill|sigterm|number).
#
# usage: D_capture_sequence.sh --engine-log LOG [--engine-offset N] --out DIR \
#          [--session strata-helper-hw] [--engine-pid PID] \
#          [--boot-timeout 1800] [--decode-timeout 900]
# exit: 0 capture completed and exported
#       2 usage/preflight failure
#       3 no nsys session found (the shim did not start the helper)
#       4 no decode-start marker (boot timeout)
#       5 nsys start failed
#       6 no decode-end marker (truncated capture; rep kept, no sqlite written)
#       7 nsys stop failed
#       8 no helper-hw.nsys-rep written
#       9 nsys export failed (partial sqlite kept)
# The controller exit is governed by the capture result.  The shutdown exit status is
# recorded in capture.log and as a later shutdown_rc=<n> line in clock-pair.txt; a failed
# shutdown after a completed capture does not fail the capture.  The adapter sweeps any
# leftover session after every capture.
set -euo pipefail

NSYS=/usr/local/cuda/bin/nsys
LOG=; OFFSET=; OUT=; SESSION=strata-helper-hw; ENGINE_PID=; BOOT_TIMEOUT=1800; DECODE_TIMEOUT=900
while [ $# -gt 0 ]; do
  case "$1" in
    --engine-log) LOG=$2; shift 2;;
    --engine-offset) OFFSET=$2; shift 2;;
    --out) OUT=$2; shift 2;;
    --session) SESSION=$2; shift 2;;
    --engine-pid) ENGINE_PID=$2; shift 2;;
    --boot-timeout) BOOT_TIMEOUT=$2; shift 2;;
    --decode-timeout) DECODE_TIMEOUT=$2; shift 2;;
    *) echo "usage: $0 --engine-log LOG --out DIR [--engine-offset N]" >&2; exit 2;;
  esac
done
[ -n "$LOG" ] && [ -n "$OUT" ] || { echo "missing --engine-log/--out" >&2; exit 2; }
[ -x "$NSYS" ] || { echo "nsys not executable at $NSYS" >&2; exit 2; }
mkdir -p "$OUT" || { echo "cannot create $OUT" >&2; exit 2; }
[ -z "$OFFSET" ] && OFFSET=$(stat -c %s "$LOG" 2>/dev/null || echo 0)
say() { printf '%s %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$*" | tee -a "$OUT/capture.log" >&2; }

SESSION_SEEN=0
shutdown_sigterm() {
  # Ends the session and signals the launched helper's process group (documented values:
  # none, sigkill, sigterm, or a signal number; default sigterm).
  "$NSYS" shutdown --session="$SESSION" --kill=sigterm >>"$OUT/capture.log" 2>&1
}
record_shutdown() {  # rc context
  local rc=$1 context=$2
  say "shutdown exit status $rc ($context); the adapter sweeps any leftover session"
  if [ -f "$OUT/clock-pair.txt" ]; then
    echo "shutdown_rc=$rc" >> "$OUT/clock-pair.txt"
  fi
  return 0
}
fail() {  # code message
  local code=$1; shift
  say "FAIL exit $code: $*"
  if [ "$SESSION_SEEN" = 1 ]; then
    set +e
    shutdown_sigterm
    local shut_rc=$?
    set -e
    record_shutdown "$shut_rc" "failure path exit $code"
  fi
  exit "$code"
}

wait_marker() {  # regex timeout -> 0 found, 1 timeout
  local re=$1 timeout=$2 start=$SECONDS
  while [ $((SECONDS - start)) -lt "$timeout" ]; do
    if tail -c +"$((OFFSET + 1))" "$LOG" 2>/dev/null | grep -qE "$re"; then
      OFFSET=$(( $(stat -c %s "$LOG") ))
      return 0
    fi
    sleep 0.2
  done
  return 1
}

stamp() {  # one call: mono0 raw0 wall mono1 raw1 (wall read between the monotonic pair)
  python3 -S -c 'import time
m0 = time.clock_gettime(time.CLOCK_MONOTONIC)
r0 = time.clock_gettime(time.CLOCK_MONOTONIC_RAW)
w = time.time()
r1 = time.clock_gettime(time.CLOCK_MONOTONIC_RAW)
m1 = time.clock_gettime(time.CLOCK_MONOTONIC)
print("%.9f %.9f %.9f %.9f %.9f" % (m0, r0, w, m1, r1))'
}

say "controller start; engine log $LOG offset $OFFSET; out $OUT; session $SESSION"
# Wait until the helper session exists (the shim creates it at helper start).
for _ in $(seq 1 300); do
  "$NSYS" sessions list -f plain 2>/dev/null | grep -qF "$SESSION" && break
  sleep 1
done
"$NSYS" sessions list -f plain 2>/dev/null | grep -qF "$SESSION" \
  || fail 3 "no nsys session $SESSION (the shim did not start the helper)"
SESSION_SEEN=1

say "waiting for decode-start marker 'strata verify: capturing the' (boot timeout ${BOOT_TIMEOUT}s)"
wait_marker 'strata verify: capturing the' "$BOOT_TIMEOUT" \
  || fail 4 "decode-start marker not seen (engine log kept)"

# Pair the decode-start marker with the nsys time base; the pair file is written on every path.
BTIME=$(awk '/^btime /{print $2}' /proc/stat 2>/dev/null || echo 0)
ENGINE_PID_FIELD=unknown; ENGINE_START_TICKS=; ENGINE_START_WALL=
if [ -n "$ENGINE_PID" ] && [ -r "/proc/$ENGINE_PID/stat" ]; then
  read -r ENGINE_START_TICKS ENGINE_START_WALL < <(python3 -S -c '
import os, sys
pid = sys.argv[1]
btime = int(next(l.split()[1] for l in open("/proc/stat") if l.startswith("btime ")))
fields = open("/proc/%s/stat" % pid).read().rsplit(")", 1)[1].split()
ticks = int(fields[19])          # field 22 (starttime), 0-based after comm
print(ticks, btime + ticks / os.sysconf("SC_CLK_TCK"))
' "$ENGINE_PID") && ENGINE_PID_FIELD=$ENGINE_PID
fi

say "nsys start (one-call clock stamps: measured ~10 ms each, ~20 ms per pair)"
BEFORE=$(stamp)
set +e
"$NSYS" start --session="$SESSION" -o "$OUT/helper-hw" --sample=none --cpuctxsw=none \
  --force-overwrite=true >>"$OUT/capture.log" 2>&1
START_RC=$?
set -e
AFTER=$(stamp)
read -r MONO_BEFORE RAW_BEFORE WALL_BEFORE MONO_BEFORE_END RAW_BEFORE_END <<<"$BEFORE"
read -r MONO_AFTER RAW_AFTER WALL_AFTER MONO_AFTER_END RAW_AFTER_END <<<"$AFTER"
RESID_BEFORE_MS=$(awk -v a="$MONO_BEFORE" -v b="$MONO_BEFORE_END" 'BEGIN{printf "%.3f",(b-a)*1000}')
RESID_AFTER_MS=$(awk -v a="$MONO_AFTER" -v b="$MONO_AFTER_END" 'BEGIN{printf "%.3f",(b-a)*1000}')
{
  echo "# clock-pair.txt: decode-start marker -> nsys start pairing (helper-wait diagnostic)"
  echo "# one python3 -S call per stamp: MONOTONIC, MONOTONIC_RAW, wall(time.time), RAW, MONOTONIC"
  echo "# residual = mono_*_end - mono_* (the wall read sits inside that bracket); recorded per stamp"
  echo "# measured stamping overhead: ~10 ms per stamp, ~20 ms per pair"
  echo "# a later shutdown_rc=<n> line is appended when the session is ended; it does not change the capture result"
  echo "# wait_marker polls every 0.2 s, so wall_before trails the marker line by up to 0.2 s"
  echo "# wall values are epoch seconds; mono/raw are seconds since boot; btime is /proc/stat btime"
  echo "marker=decode-start"
  echo "wall_before_s=$WALL_BEFORE"
  echo "wall_after_s=$WALL_AFTER"
  echo "mono_before_s=$MONO_BEFORE"
  echo "mono_before_end_s=$MONO_BEFORE_END"
  echo "raw_before_s=$RAW_BEFORE"
  echo "raw_before_end_s=$RAW_BEFORE_END"
  echo "mono_after_s=$MONO_AFTER"
  echo "mono_after_end_s=$MONO_AFTER_END"
  echo "raw_after_s=$RAW_AFTER"
  echo "raw_after_end_s=$RAW_AFTER_END"
  echo "mono_residual_before_ms=$RESID_BEFORE_MS"
  echo "mono_residual_after_ms=$RESID_AFTER_MS"
  echo "btime_s=$BTIME"
  echo "start_rc=$START_RC"
  echo "engine_pid=$ENGINE_PID_FIELD"
  if [ -n "$ENGINE_START_TICKS" ]; then
    echo "engine_start_ticks=$ENGINE_START_TICKS"
    echo "engine_start_wall_s=$ENGINE_START_WALL"
  fi
} > "$OUT/clock-pair.txt"
[ "$START_RC" -eq 0 ] || fail 5 "nsys start failed (rc=$START_RC; clock-pair.txt kept)"

say "waiting for decode-end marker 'strata decode timing' (timeout ${DECODE_TIMEOUT}s)"
if ! wait_marker 'strata decode timing' "$DECODE_TIMEOUT"; then
  say "decode-end marker not seen; stopping truncated capture; engine log, records and capture.log kept"
  "$NSYS" stop --session="$SESSION" >>"$OUT/capture.log" 2>&1 \
    || say "nsys stop after timeout returned non-zero"
  [ -s "$OUT/helper-hw.nsys-rep" ] && say "partial nsys-rep kept: $OUT/helper-hw.nsys-rep"
  fail 6 "decode-end marker not seen (truncated capture; no sqlite written)"
fi

say "nsys stop"
"$NSYS" stop --session="$SESSION" >>"$OUT/capture.log" 2>&1 || fail 7 "nsys stop failed"
[ -s "$OUT/helper-hw.nsys-rep" ] || fail 8 "no helper-hw.nsys-rep written"

say "export sqlite (existing files are never removed; a failed export keeps the partial file)"
"$NSYS" export -t sqlite -f true -o "$OUT/helper-hw.sqlite" "$OUT/helper-hw.nsys-rep" \
  >>"$OUT/capture.log" 2>&1 || fail 9 "nsys export failed (partial sqlite kept)"
ls -l "$OUT/helper-hw.nsys-rep" "$OUT/helper-hw.sqlite" >>"$OUT/capture.log" 2>&1

# End the session with SIGTERM so the launched helper child dies too; the adapter still
# sweeps and asserts the real helper child before the restore (G, teardown).
say "nsys shutdown --session=$SESSION --kill=sigterm"
set +e
shutdown_sigterm
SHUTDOWN_RC=$?
set -e
record_shutdown "$SHUTDOWN_RC" "completed capture"
say "capture complete"