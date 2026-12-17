#!/bin/bash
# archive-old-caches.sh - free /mnt space for the fault-validation window by MOVING superseded
# .sess page caches to a second filesystem. Nothing is deleted; every path is recorded so the move
# can be reversed with --restore. Run: bash bench/fault-va/archive-old-caches.sh [--restore]
# Runbook: bench/fault-va/out/fault-validation-runbook-2026-11-28.md Phase 0 step 9 (>=80 GiB free).
set -u
A=/var/tmp/faultval-archive-2026-11-28
MAN="$A/MOVED.txt"
REL=(
  bench/fault-va/out/lineage-ab/cache-backup
  bench/fault-va/out/separator/cache-backup
  run/r7-conv-cache
  run/prod-port0218-cache
  run/separator-cache
  bench/ab-v0210/rpcprof/out/reserve-compare-20261119-134637/cache
  bench/ab-v0210/rpcprof/out/faultdiff-r1/cache
  bench/fault-va/out/diag/cache
  bench/fault-va/out/diag/logs
)
cd /mnt/srcds/Strata || exit 1
if [ "${1:-}" = "--restore" ]; then
  while read -r rel dest; do
    [ -e "$dest" ] && mkdir -p "$(dirname "$rel")" && mv "$dest" "$rel" && echo "restored $rel"
  done < "$MAN"
  exit 0
fi
mkdir -p "$A" || exit 1
for rel in "${REL[@]}"; do
  [ -d "$rel" ] || { echo "skip (absent) $rel"; continue; }
  dest="$A/$rel"
  mkdir -p "$(dirname "$dest")" || exit 1
  if mv "$rel" "$dest"; then
    echo "$rel $dest" >> "$MAN"
    echo "moved $rel -> $dest"
  else
    echo "FAILED $rel" >&2
  fi
done
df -h /mnt | tail -1
