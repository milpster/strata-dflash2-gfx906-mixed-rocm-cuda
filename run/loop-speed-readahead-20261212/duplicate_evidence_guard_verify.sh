#!/bin/bash
TARGET=/mnt/srcds/Strata/run/loop-speed-readahead-20261212/evidence
SURV=/mnt/srcds/Strata/run/loop-split-ab-20261210/evidence
BASE=/mnt/srcds/Strata/run/loop-speed-readahead-20261212
EXPECT_TD=66305
EXPECT_TI=30801949
EXPECT_SD=66305
EXPECT_SI=21259234
FAIL=0
fail() { echo "FAIL: $*"; FAIL=1; }
TD=$(stat -c '%d' "$TARGET"); TI=$(stat -c '%i' "$TARGET")
SD=$(stat -c '%d' "$SURV"); SI=$(stat -c '%i' "$SURV")
echo "target dev=$TD ino=$TI survivor dev=$SD ino=$SI"
[ "$TD" = "$EXPECT_TD" ] || fail "target dev $TD"
[ "$TI" = "$EXPECT_TI" ] || fail "target ino $TI"
[ "$SD" = "$EXPECT_SD" ] || fail "survivor dev $SD"
[ "$SI" = "$EXPECT_SI" ] || fail "survivor ino $SI"
[ "$(realpath "$TARGET")" = "$TARGET" ] || fail "target not canonical"
[ "$(realpath "$SURV")" = "$SURV" ] || fail "survivor not canonical"
echo "dir_links target=$(stat -c '%h' "$TARGET") survivor=$(stat -c '%h' "$SURV")"
find "$TARGET" -mindepth 1 ! -type f ! -type d -printf 'BADKIND %y %p\n'
NLINK=$(find "$TARGET" -mindepth 1 -type f -links +1 -printf 'MULTILINK %p %h\n' | wc -l)
[ "$NLINK" -eq 0 ] || fail "$NLINK multi-link files in target"
SLINK=$(find "$SURV" -mindepth 1 -type f -links +1 -printf 'MULTILINK %p %h\n' | wc -l)
[ "$SLINK" -eq 0 ] || fail "$SLINK multi-link files in survivor"
( cd "$TARGET" && find . -mindepth 1 -type f -printf '%P|%s\n' | sort > "$BASE/target_files.lst" )
( cd "$SURV" && find . -mindepth 1 -type f -printf '%P|%s\n' | sort > "$BASE/survivor_files.lst" )
NT=$(wc -l < "$BASE/target_files.lst"); NS=$(wc -l < "$BASE/survivor_files.lst")
echo "file_count target=$NT survivor=$NS"
[ "$NT" -eq 41 ] || fail "target file count $NT != 41"
[ "$NS" -eq 41 ] || fail "survivor file count $NS != 41"
if ! diff -q "$BASE/target_files.lst" "$BASE/survivor_files.lst" >/dev/null; then
  diff "$BASE/target_files.lst" "$BASE/survivor_files.lst"
  fail "relative path/size lists differ"
fi
( cd "$TARGET" && find . -mindepth 1 -type d -printf '%P\n' | sort > "$BASE/target_dirs.lst" )
( cd "$SURV" && find . -mindepth 1 -type d -printf '%P\n' | sort > "$BASE/survivor_dirs.lst" )
if ! diff -q "$BASE/target_dirs.lst" "$BASE/survivor_dirs.lst" >/dev/null; then
  diff "$BASE/target_dirs.lst" "$BASE/survivor_dirs.lst"
  fail "dir sets differ"
fi
echo "dir_count target=$(wc -l < "$BASE/target_dirs.lst") survivor=$(wc -l < "$BASE/survivor_dirs.lst")"
if findmnt -R -o TARGET,FSTYPE "$TARGET" | sed 1d | grep -q .; then
  echo "nested_mounts:"; findmnt -R -o TARGET,FSTYPE "$TARGET" | sed 1d
  fail "nested mount under target"
fi
TINODES=$(find "$TARGET" -mindepth 1 -printf '%i\n' | sort)
SINODES=$(find "$SURV" -mindepth 1 -printf '%i\n' | sort)
DUP=$(comm -12 <(printf '%s\n' "$TINODES") <(printf '%s\n' "$SINODES") | wc -l)
echo "shared_inodes=$DUP"
[ "$DUP" -eq 0 ] || fail "shared inodes between trees"
if [ "$FAIL" -eq 0 ]; then echo "VERIFY_OK"; else echo "VERIFY_FAILED"; fi
exit $FAIL
