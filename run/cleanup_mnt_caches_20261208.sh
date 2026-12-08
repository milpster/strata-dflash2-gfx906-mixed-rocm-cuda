#!/bin/bash
# Deletes ONLY the cache dirs classified DELETE in run/mnt_cache_cleanup_report_20261208.txt.
# Rule: exact paths, no globs, no process touched.
set -u
cd /mnt/srcds/Strata || exit 1

PATHS=(
  "bench/ab-v0210/rpcprof/out/port-ab-20261123/cache"
  "bench/ab-v0210/rpcprof/out/managed-ram-pool-20261120/trial-window-pool30/run1-cache-dir"
  "bench/fault-va/out/readknob-2026-11-29/cache"
  "bench/fault-va/out/coldfill-2026-11-29/cache"
  "bench/fault-va/out/coldfill-round2-2026-11-29/cache"
  "bench/fault-va/out/divergence-withinboot-20261203/cache"
)

before_kb=$(df -k --output=used /mnt | tail -1 | tr -d ' ')
total_kb=0
for p in "${PATHS[@]}"; do
  if [ ! -d "$p" ]; then echo "MISSING (skipped): $p"; continue; fi
  kb=$(du -sk "$p" | cut -f1)
  total_kb=$((total_kb + kb))
  printf 'DELETE %10s MiB  %s\n' "$((kb/1024))" "$p"
  rm -rf -- "$p"
  [ -e "$p" ] && echo "  FAILED to remove: $p" || echo "  removed"
done
after_kb=$(df -k --output=used /mnt | tail -1 | tr -d ' ')
printf '\nsum of deleted (du): %s MiB\n' "$((total_kb/1024))"
printf 'df used /mnt before: %s MiB  after: %s MiB  delta: %s MiB\n' \
  "$((before_kb/1024))" "$((after_kb/1024))" "$(((before_kb-after_kb)/1024))"
