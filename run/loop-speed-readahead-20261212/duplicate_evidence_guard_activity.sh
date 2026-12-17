#!/bin/bash
TARGET=/mnt/srcds/Strata/run/loop-speed-readahead-20261212/evidence
SURV=/mnt/srcds/Strata/run/loop-split-ab-20261210/evidence
BASE=/mnt/srcds/Strata/run/loop-speed-readahead-20261212
NOW=$(date +%s)
NEWEST=$(find "$TARGET" -mindepth 1 -printf '%T@ %p\n' | sort -nr | head -3)
echo "newest_mtimes:"; echo "$NEWEST"
NEWEST_TS=$(printf '%s\n' "$NEWEST" | head -1 | cut -d. -f1)
echo "age_of_newest_seconds=$((NOW-NEWEST_TS))"
echo "modified_last_30min:"
find "$TARGET" -mindepth 1 -mmin -30 -printf '%TY-%Tm-%Td %TH:%TM %p\n'
echo "procs_with_cwd_or_openfd_under_run_loop_speed:"
ps -eo pid,etimes,cmd --no-headers | awk '{p=$1; if (p ~ /^[0-9]+$/ && has_process(p)) } function has_process(x){return 0}' 2>/dev/null
for p in $(ls /proc | grep -E '^[0-9]+$'); do
  for l in cwd exe root; do
    tgt=$(readlink /proc/$p/$l 2>/dev/null) || continue
    case "$tgt" in /mnt/srcds/Strata/run/loop-speed-readahead-20261212*) echo "PROC $p $l -> $tgt";; esac
  done
  for fd in /proc/$p/fd/*; do
    tgt=$(readlink "$fd" 2>/dev/null) || continue
    case "$tgt" in /mnt/srcds/Strata/run/loop-speed-readahead-20261212*) echo "PROC $p $fd -> $tgt";; esac
  done
done
echo "RUNNER_CHECK_DONE"
sup=$(ls -1 /mnt/srcds/Strata/run/*.json 2>/dev/null | grep -iE 'readahead|supervisor' )
echo "state_files: $sup"
exit 0
