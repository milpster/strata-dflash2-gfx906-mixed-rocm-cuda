#!/bin/bash
set -u
TARGET=/mnt/srcds/Strata/run/loop-speed-readahead-20261212/evidence
SURV=/mnt/srcds/Strata/run/loop-split-ab-20261210/evidence
BASE=/mnt/srcds/Strata/run/loop-speed-readahead-20261212
FAIL=0
fail() { echo "FAIL: $*"; FAIL=1; }
TD=$(stat -c '%d' "$TARGET"); TI=$(stat -c '%i' "$TARGET")
SD=$(stat -c '%d' "$SURV"); SI=$(stat -c '%i' "$SURV")
[ "$TD" = "66305" ] && [ "$TI" = "30801949" ] || fail "target identity $TD:$TI"
[ "$SD" = "66305" ] && [ "$SI" = "21259234" ] || fail "survivor identity $SD:$SI"
( cd "$TARGET" && find . -mindepth 1 -type f -printf '%P|%s\n' | sort > "$BASE/target_files_pre_del.lst" )
( cd "$SURV" && find . -mindepth 1 -type f -printf '%P|%s\n' | sort > "$BASE/survivor_files_pre_del.lst" )
NT=$(wc -l < "$BASE/target_files_pre_del.lst"); NS=$(wc -l < "$BASE/survivor_files_pre_del.lst")
echo "pre_delete target_files=$NT survivor_files=$NS"
[ "$NT" -eq 41 ] || fail "target file count $NT"
[ "$NS" -eq 41 ] || fail "survivor file count $NS"
diff -q "$BASE/target_files_pre_del.lst" "$BASE/target_files.lst" >/dev/null || fail "target list changed since verification"
diff -q "$BASE/target_files_pre_del.lst" "$BASE/survivor_files_pre_del.lst" >/dev/null || fail "target and survivor lists differ"
if find "$TARGET" -mindepth 1 ! -type f ! -type d -print -quit | grep -q .; then fail "non-regular non-dir entry present"; fi
if find "$TARGET" -mindepth 1 -type f -links +1 -print -quit | grep -q .; then fail "multi-link file present"; fi
if find "$TARGET" -mindepth 1 -type f ! -size "$(head -1 "$BASE/target_files_pre_del.lst" | cut -d'|' -f2 2>/dev/null || echo X)" -newermt '-10 minutes' -print -quit | grep -q .; then echo "WARN recent mtime"; fi
if findmnt -R -o TARGET,FSTYPE "$TARGET" | sed 1d | grep -q .; then fail "nested mount appeared"; fi
AVAIL_BEFORE=$(df -B1 --output=avail "$TARGET" | tail -1 | tr -d ' ')
echo "avail_before_bytes=$AVAIL_BEFORE"
GATE=$((20*1024*1024*1024))
[ "$AVAIL_BEFORE" -ge "$GATE" ] || fail "avail before below 20 GiB"
[ "$FAIL" -eq 0 ] || { echo "DELETE_ABORTED"; exit 1; }
REMOVED=0
while IFS='|' read -r rel size; do
  P="$TARGET/$rel"
  [ -f "$P" ] || { echo "FAIL missing $rel"; exit 1; }
  [ -L "$P" ] && { echo "FAIL symlink $rel"; exit 1; }
  [ "$(stat -c '%h' "$P")" = "1" ] || { echo "FAIL nlink $rel"; exit 1; }
  rm -f -- "$P" || { echo "FAIL unlink $rel"; exit 1; }
  [ ! -e "$P" ] || { echo "FAIL still present $rel"; exit 1; }
  REMOVED=$((REMOVED+1))
done < "$BASE/target_files.lst"
echo "removed_count=$REMOVED"
NT_AFTER=$(find "$TARGET" -mindepth 1 -type f | wc -l)
ND_AFTER=$(find "$TARGET" -mindepth 1 -type d | wc -l)
NS_AFTER=$(find "$SURV" -mindepth 1 -type f | wc -l)
ND_SV=$(find "$SURV" -mindepth 1 -type d | wc -l)
echo "post target_files=$NT_AFTER target_dirs=$ND_AFTER survivor_files=$NS_AFTER survivor_dirs=$ND_SV"
TD2=$(stat -c '%d' "$TARGET"); TI2=$(stat -c '%i' "$TARGET"); SD2=$(stat -c '%d' "$SURV"); SI2=$(stat -c '%i' "$SURV")
echo "post_identity target=$TD2:$TI2 survivor=$SD2:$SI2"
AVAIL_AFTER=$(df -B1 --output=avail "$TARGET" | tail -1 | tr -d ' ')
echo "avail_after_bytes=$AVAIL_AFTER"
echo "avail_delta_bytes=$((AVAIL_AFTER-AVAIL_BEFORE))"
df -h --output=source,avail,used,pcent,target /mnt
if [ "$REMOVED" -eq 41 ] && [ "$NT_AFTER" -eq 0 ] && [ "$ND_AFTER" -eq 13 ] && [ "$NS_AFTER" -eq 41 ] && [ "$ND_SV" -eq 13 ] && [ "$TD2:$TI2" = "66305:30801949" ] && [ "$SD2:$SI2" = "66305:21259234" ] && [ "$AVAIL_AFTER" -ge "$GATE" ]; then
  echo "DELETE_OK"
else
  echo "DELETE_POSTCHECK_FAILED"
  exit 1
fi
