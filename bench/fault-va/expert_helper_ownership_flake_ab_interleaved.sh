#!/bin/bash
# expert_helper_ownership_flake_ab_interleaved.sh - the MATCHED-CONDITIONS A/B driver.
#
# WHY THIS EXISTS: running the pre-lane and post-lane binaries in two sequential batches is
# confounded - the ambient load (strata-host, the operator's GPU work) drifts between batches,
# and the first matrix showed the pre-lane batch climbing 41 -> 58 while the post-lane batch
# sat 29 -> 51.  Any rate difference would then be attributable to WHEN a batch ran, not to
# which binary it ran.  This driver removes that: ONE load generator, and the two binaries
# alternate run for run (A B A B ...), so each pair sees the same pressure within ~11 s.
#
# Usage:
#   expert_helper_ownership_flake_ab_interleaved.sh --binary-a PATH --binary-b PATH \
#        --rounds N --load-cpus N --outdir DIR [--settle S]
# Output: OUTDIR/interleaved/{run-NNN-{a,b}.{out,err,loadavg}, summary.tsv, pairs.tsv}
# Exit: 0 always; the summary carries the result.
set -u

BIN_A=""; BIN_B=""; ROUNDS=10; LOAD_CPUS=0; OUTDIR=""; SETTLE=10
while [ $# -gt 0 ]; do
  case "$1" in
    --binary-a)  BIN_A="$2"; shift 2 ;;
    --binary-b)  BIN_B="$2"; shift 2 ;;
    --rounds)    ROUNDS="$2"; shift 2 ;;
    --load-cpus) LOAD_CPUS="$2"; shift 2 ;;
    --outdir)    OUTDIR="$2"; shift 2 ;;
    --settle)    SETTLE="$2"; shift 2 ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done
[ -n "$BIN_A" ] && [ -n "$BIN_B" ] && [ -n "$OUTDIR" ] || { echo "need --binary-a --binary-b --outdir" >&2; exit 2; }
[ -x "$BIN_A" ] && [ -x "$BIN_B" ] || { echo "binary not executable" >&2; exit 2; }

DEST="$OUTDIR/interleaved"
mkdir -p "$DEST"
SUMMARY="$DEST/summary.tsv"
printf 'round\tslot\texit\twall_s\tload_avg_mean\tload_avg_max\tfailures\tfailed_checks\n' > "$SUMMARY"

LOAD_PID=""
cleanup() {
  if [ -n "$LOAD_PID" ] && kill -0 "$LOAD_PID" 2>/dev/null; then
    kill -TERM "$LOAD_PID" 2>/dev/null; wait "$LOAD_PID" 2>/dev/null
  fi
}
trap cleanup EXIT INT TERM

if [ "$LOAD_CPUS" -gt 0 ]; then
  echo "[ab] starting load: stress-ng --cpu $LOAD_CPUS (held for the WHOLE interleaved matrix)"
  stress-ng --cpu "$LOAD_CPUS" --cpu-method matrixprod --timeout 0 --quiet &
  LOAD_PID=$!
  sleep "$SETTLE"
fi

echo "[ab] A=$BIN_A"
echo "[ab] B=$BIN_B"
echo "[ab] rounds=$ROUNDS loadavg at start: $(cat /proc/loadavg)"

one_run() {
  local slot="$1" bin="$2" n="$3"
  local out="$DEST/run-$n-$slot.out" err="$DEST/run-$n-$slot.err"
  ( while :; do cat /proc/loadavg >> "$DEST/run-$n-$slot.loadavg"; sleep 1; done ) &
  local sampler=$!
  local start=$(date +%s.%N)
  "$bin" > "$out" 2> "$err"
  local rc=$?
  local end=$(date +%s.%N)
  kill -TERM "$sampler" 2>/dev/null; wait "$sampler" 2>/dev/null
  local wall=$(awk -v a="$start" -v b="$end" 'BEGIN{printf "%.2f", b-a}')
  local la_mean=$(awk '{s+=$1; n++} END{printf "%.2f", (n? s/n: 0)}' "$DEST/run-$n-$slot.loadavg" 2>/dev/null)
  local la_max=$(awk '{if($1>m) m=$1} END{printf "%.2f", m+0}' "$DEST/run-$n-$slot.loadavg" 2>/dev/null)
  local fails=$(grep -c 'FAIL' "$out" 2>/dev/null || true)
  local failed=$(grep 'FAIL$' "$out" 2>/dev/null | sed 's/^ *//; s/ *FAIL$//' | tr '\n' '|' | cut -c1-300)
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$n" "$slot" "$rc" "$wall" "$la_mean" "$la_max" "$fails" "$failed" >> "$SUMMARY"
  echo "[ab] round $n slot $slot: exit=$rc wall=$wall""s load(mean/max)=$la_mean/$la_max fails=$fails"
  if [ "$fails" -gt 0 ]; then grep 'FAIL$' "$out" | sed 's/^/[ab]     /'; fi
}

for r in $(seq 1 "$ROUNDS"); do
  n=$(printf '%03d' "$r")
  # Alternate the ORDER each round, so neither binary is always the one that runs right after
  # the previous run's teardown.
  if [ $((r % 2)) -eq 1 ]; then
    one_run a "$BIN_A" "$n"
    one_run b "$BIN_B" "$n"
  else
    one_run b "$BIN_B" "$n"
    one_run a "$BIN_A" "$n"
  fi
done

cleanup
LOAD_PID=""
echo "[ab] done. loadavg at end: $(cat /proc/loadavg)"
echo "[ab] summary: $SUMMARY"
