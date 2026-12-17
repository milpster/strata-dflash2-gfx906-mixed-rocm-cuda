#!/bin/bash
TARGET=/mnt/srcds/Strata/run/loop-speed-readahead-20261212/evidence
SURV=/mnt/srcds/Strata/run/loop-split-ab-20261210/evidence
BASE=/mnt/srcds/Strata/run/loop-speed-readahead-20261212
LOG=$BASE/duplicate_evidence_cmp_content.log
: > "$LOG"
N=0
BAD=0
while IFS='|' read -r rel size; do
  [ -f "$TARGET/$rel" ] || { echo "MISSING_T $rel" >> "$LOG"; BAD=$((BAD+1)); continue; }
  [ -f "$SURV/$rel" ] || { echo "MISSING_S $rel" >> "$LOG"; BAD=$((BAD+1)); continue; }
  [ -L "$TARGET/$rel" ] && { echo "SYMLINK $rel" >> "$LOG"; BAD=$((BAD+1)); continue; }
  [ "$(stat -c %h "$TARGET/$rel")" = "1" ] || { echo "MULTILINK $rel" >> "$LOG"; BAD=$((BAD+1)); continue; }
  N=$((N+1))
  if nice -n 19 ionice -c 3 cmp -s "$TARGET/$rel" "$SURV/$rel"; then
    echo "CMP_OK $N $size $rel" >> "$LOG"
  else
    echo "CMP_DIFF $N $size $rel" >> "$LOG"
    BAD=$((BAD+1))
  fi
done < "$BASE/target_files.lst"
echo "CMP_SUMMARY pairs=$N mismatch=$BAD" >> "$LOG"
[ "$BAD" -eq 0 ] && echo "CMP_ALL_EQUAL" >> "$LOG" || echo "CMP_FAILED" >> "$LOG"
