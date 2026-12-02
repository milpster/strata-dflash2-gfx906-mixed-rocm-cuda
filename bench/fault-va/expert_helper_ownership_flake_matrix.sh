#!/bin/bash
# expert_helper_ownership_flake_matrix.sh - the matched-conditions A/B matrix for the
# expert_helper_ownership_test intermittent failure (2026-12-02 investigation).
#
# WHY: the suite fails intermittently under load, always on the two-channel prompt sections.
# The cause is undetermined between a PRE-EXISTING load-induced host-harness race and one the
# stage-4 lane introduced (expert_helper_socket.cpp / remote_experts.cpp, which the suite links
# through strata_engine).  This script runs ONE binary under ONE controlled load and records
# everything needed to compare two binaries fairly: per-run exit code, wall time, the full
# stdout/stderr, and the loadavg sampled during the run.
#
# The load is generated, not ambient: stress-ng CPU workers, the same count for both binaries,
# started once per BATCH so every run in a batch sees the same pressure.  Ambient load
# (strata-host, the operator's GPU work) is NOT removed - it is recorded, because the failure
# was observed under it.
#
# Usage:
#   expert_helper_ownership_flake_matrix.sh --binary PATH --tag NAME --runs N [--load-cpus N]
#                                          [--outdir DIR] [--settle SECONDS]
# Output: OUTDIR/TAG/run-NNN.{out,err,loadavg} plus OUTDIR/TAG/summary.tsv
# Exit: 0 always (the matrix result is data, not a pass/fail); the summary carries it.
set -u

BINARY=""; TAG=""; RUNS=10; LOAD_CPUS=0; OUTDIR=""; SETTLE=8
while [ $# -gt 0 ]; do
  case "$1" in
    --binary)    BINARY="$2"; shift 2 ;;
    --tag)       TAG="$2"; shift 2 ;;
    --runs)      RUNS="$2"; shift 2 ;;
    --load-cpus) LOAD_CPUS="$2"; shift 2 ;;
    --outdir)    OUTDIR="$2"; shift 2 ;;
    --settle)    SETTLE="$2"; shift 2 ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done
[ -n "$BINARY" ] && [ -n "$TAG" ] && [ -n "$OUTDIR" ] || { echo "need --binary --tag --outdir" >&2; exit 2; }
[ -x "$BINARY" ] || { echo "not executable: $BINARY" >&2; exit 2; }

DEST="$OUTDIR/$TAG"
mkdir -p "$DEST"
SUMMARY="$DEST/summary.tsv"
printf 'run\texit\twall_s\tload_avg_mean\tload_avg_max\tfailures\tfailed_checks\n' > "$SUMMARY"

LOAD_PID=""
cleanup() {
  if [ -n "$LOAD_PID" ] && kill -0 "$LOAD_PID" 2>/dev/null; then
    kill -TERM "$LOAD_PID" 2>/dev/null
    wait "$LOAD_PID" 2>/dev/null
  fi
}
trap cleanup EXIT INT TERM

if [ "$LOAD_CPUS" -gt 0 ]; then
  echo "[matrix] starting load: stress-ng --cpu $LOAD_CPUS (batch-wide)"
  stress-ng --cpu "$LOAD_CPUS" --cpu-method matrixprod --timeout 0 --quiet &
  LOAD_PID=$!
  sleep "$SETTLE"
else
  echo "[matrix] no generator: ambient load only"
fi

echo "[matrix] tag=$TAG runs=$RUNS binary=$BINARY"
echo "[matrix] loadavg at batch start: $(cat /proc/loadavg)"

for i in $(seq 1 "$RUNS"); do
  n=$(printf '%03d' "$i")
  out="$DEST/run-$n.out"; err="$DEST/run-$n.err"
  ( while :; do cat /proc/loadavg >> "$DEST/run-$n.loadavg"; sleep 1; done ) &
  SAMPLER=$!
  start=$(date +%s.%N)
  "$BINARY" > "$out" 2> "$err"
  rc=$?
  end=$(date +%s.%N)
  kill -TERM "$SAMPLER" 2>/dev/null; wait "$SAMPLER" 2>/dev/null

  wall=$(awk -v a="$start" -v b="$end" 'BEGIN{printf "%.2f", b-a}')
  la_mean=$(awk '{s+=$1; n++} END{printf "%.2f", (n? s/n: 0)}' "$DEST/run-$n.loadavg" 2>/dev/null)
  la_max=$(awk '{if($1>m) m=$1} END{printf "%.2f", m+0}' "$DEST/run-$n.loadavg" 2>/dev/null)
  fails=$(grep -c 'FAIL' "$out" 2>/dev/null || true)
  failed=$(grep 'FAIL$' "$out" 2>/dev/null | sed 's/^ *//; s/ *FAIL$//' | tr '\n' '|' | cut -c1-400)

  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$n" "$rc" "$wall" "$la_mean" "$la_max" "$fails" "$failed" >> "$SUMMARY"
  echo "[matrix] $TAG run $n: exit=$rc wall=$wall""s load(mean/max)=$la_mean/$la_max fails=$fails"
  if [ "$fails" -gt 0 ]; then grep 'FAIL$' "$out" | sed 's/^/[matrix]   /'; fi
done

cleanup
LOAD_PID=""
echo "[matrix] tag=$TAG done. loadavg at batch end: $(cat /proc/loadavg)"
echo "[matrix] summary: $SUMMARY"
