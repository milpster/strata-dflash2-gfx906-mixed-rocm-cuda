#!/usr/bin/env bash
# run_measurement_queue.sh - run the GPU-needing windows in order, prod DOWN, one command.
#
# Why this exists: every window in the queue needs the cards and the RAM to itself, prod must be
# down for all of them, and prod may only go down between subagent turns. Doing that by hand at
# 2am is how a runner gets launched onto a refused box. This runs the queue, stops at the first
# window that cannot open, and leaves the reason in the log.
#
# It refuses to start if prod is serving: taking prod down is the operator's call, not this
# script's.
#
# Usage: run_measurement_queue.sh [--dry-run] [--waive-nonengine]
#   exit 0 = every window in the queue ran
#   exit 2 = refused to start (prod up, or a window runner is missing)
#   exit 3 = prerequisite gate refused
set -uo pipefail
cd /mnt/srcds/Strata || exit 1
LOGD=bench/fault-va/out/logs
DRY=0
WAIVE=()
mkdir -p "$LOGD"
say() { echo "[$(date +%H:%M:%S)] $*"; }

for arg in "$@"; do
  case "$arg" in
    --dry-run) DRY=1 ;;
    --waive-nonengine) WAIVE=(--waive-nonengine) ;;
    *) echo "unknown argument: $arg" >&2; exit 2 ;;
  esac
done

# The queue, in dependency order. Each entry: label|runner|why it is here.
QUEUE=(
  "ttft3-trace|bench/fault-va/w_ttft_trace.sh|which term the 6.9s vs 3.6s inter-turn gap sits in"
  "tg-2048|bench/fault-va/w_tg2048.sh|the first legitimate TG rate (needs >=1000 generated tokens)"
  "noise-144k|bench/fault-va/w_noise144k.sh|whether any engine delta exists at 144k, swap held constant"
  "short-b|bench/fault-va/w_short_b.sh|whether the +13.6..15.7% short-shape lead survives n=3"
)

# 1. prod must be down. Only the parent takes prod down, and only between subagent turns, so this
#    script never does it - it refuses instead.
serving=$(ps -eo args= | awk '$1 ~ /rpcw-hip\/strata$/ && $2 == "--serve"' | wc -l)
if [ "$serving" -ne 0 ]; then
  say "REFUSING: $serving serving engine process(es) alive. Prod must be down for every window in"
  say "  this queue, and taking it down is the operator's decision between subagent turns."
  exit 2
fi

# 2. every runner must exist: a queue that silently skips a window is worse than no queue.
missing=0
for entry in "${QUEUE[@]}"; do
  IFS='|' read -r label runner why <<< "$entry"
  [ -f "$runner" ] || { say "MISSING runner for '$label': $runner"; missing=1; }
done
if [ "$missing" -ne 0 ]; then say "REFUSING: the queue is incomplete"; exit 2; fi

# 3. one gate for the whole queue, so a refusal costs one check and not one boot per window.
if [ "$DRY" -eq 1 ]; then
  say "DRY RUN: $(( ${#QUEUE[@]} )) windows planned, prod down, runners present:"
  for entry in "${QUEUE[@]}"; do IFS='|' read -r label runner why <<< "$entry"; say "  $label -> $runner  ($why)"; done
  say "a real run would also take the prerequisite gate once before the first window"
  exit 0
fi

python3 bench/ab-v0210/rpcprof/port_ab_prereq0.py --out bench/fault-va/out/prereq-queue \
  --cache-dir bench/ab-v0210/rpcprof/out/port-ab-20261123 "${WAIVE[@]}" > "$LOGD/prereq-queue.log" 2>&1
gate=$?
verdict=$(grep -aE '^[[:space:]]*VERDICT:' "$LOGD/prereq-queue.log" | tail -1 | sed 's/^[[:space:]]*//')
say "prerequisite 0: ${verdict:-no verdict} (exit $gate)"
[ "$gate" -eq 0 ] || { grep -aE 'FAIL:' "$LOGD/prereq-queue.log" | sed 's/^ */  /' | cut -c1-130; exit 3; }

rc=0
for entry in "${QUEUE[@]}"; do
  IFS='|' read -r label runner why <<< "$entry"
  log="$LOGD/queue-$label.log"
  say "=== $label: $why"
  "$runner" "${WAIVE[@]}" > "$log" 2>&1
  wrc=$?
  say "=== $label finished, exit $wrc (log $log)"
  tail -4 "$log" | sed 's/^/    /' | cut -c1-150
  [ "$wrc" -ne 0 ] && { say "STOPPING the queue: $label did not complete cleanly"; rc=$wrc; break; }
done
say "queue done (exit $rc)"
exit "$rc"