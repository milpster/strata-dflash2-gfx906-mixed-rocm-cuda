#!/usr/bin/env bash
set -u
root="/mnt/srcds/Strata/run/pp-opt-warm-temp0-20261214/window3"
out="$root/arm_log_directory_census.txt"
body="$root/arm_log_directory_census.tmp"
meta="$root/arm_log_directory_census.tmp.meta"
if [ -e "$out" ]; then
  echo "REFUSE_EXISTS $out"
  exit 1
fi
: > "$body"
: > "$meta"
universe=0
reported=0
no_logs=0
with_logs=0
nonempty=0
empty_logs=0
neither=0
log_missing=0
log_zero=0
nondir_mismatch=0
records_total_files=0
while IFS= read -r d; do
  rel="${d#"$root"/}"
  if [ "$rel" = "." ]; then
    continue
  fi
  case "$rel" in
    a1_issuer_inline_01|a1_issuer_inline_01/*) continue ;;
  esac
  universe=$((universe+1))
  ldir=no
  logs_entries=0
  elog=MISSING
  erelog=MISSING
  rec=MISSING
  rec_files=0
  if [ -d "$d/logs" ]; then
    ldir=yes
    logs_entries=$(find "$d/logs" -maxdepth 1 -mindepth 1 | wc -l)
    if [ -f "$d/logs/engine.log" ]; then
      elog=$(stat -c %s "$d/logs/engine.log")
    fi
  fi
  if [ -d "$d/records" ]; then
    rec_files=$(find "$d/records" -maxdepth 1 -mindepth 1 -type f | wc -l)
    rec_nondir=$(find "$d/records" -maxdepth 1 -mindepth 1 ! -type d | wc -l)
    if [ "$rec_files" != "$rec_nondir" ]; then
      nondir_mismatch=$((nondir_mismatch+1))
      printf '%s typef=%s nondir=%s\n' "$rel" "$rec_files" "$rec_nondir" >> "$meta"
    fi
    rec="$rec_files files"
    if [ -f "$d/records/engine.log" ]; then
      erelog=$(stat -c %s "$d/records/engine.log")
    fi
  fi
  if [ "$ldir" = no ] && [ "$rec" = MISSING ]; then
    neither=$((neither+1))
    continue
  fi
  reported=$((reported+1))
  records_total_files=$((records_total_files+rec_files))
  if [ "$ldir" = yes ]; then
    with_logs=$((with_logs+1))
    if [ "$logs_entries" -eq 0 ]; then
      empty_logs=$((empty_logs+1))
    fi
    if [ "$elog" = MISSING ]; then
      log_missing=$((log_missing+1))
    elif [ "$elog" -eq 0 ]; then
      log_zero=$((log_zero+1))
    else
      nonempty=$((nonempty+1))
    fi
  else
    no_logs=$((no_logs+1))
  fi
  printf '%s\n' "$rel | logs_dir: $ldir | engine_log: $elog | engine_log_under_records: $erelog | records: $rec" >> "$body"
  printf '%s logs_entries=%s\n' "$rel" "$logs_entries" >> "$meta"
done < <(find "$root" -name a1_issuer_inline_01 -prune -o -maxdepth 2 -type d -print | LC_ALL=C sort)
if grep -q '^a1_issuer_inline_01' "$body"; then
  echo GUARD_HIT
  exit 1
fi
{
  echo "File-and-size census only. No engine.log contents were read. No cause is stated or implied. Sizes are bytes read from the file system."
  echo "Scope: directories at depth 1 and depth 2 under window3. Excluded: a1_issuer_inline_01 and everything under it."
  echo ""
  echo "Fields"
  echo "logs_dir: yes means this directory contains a subdirectory named logs."
  echo "engine_log: size in bytes of logs/engine.log, or MISSING when that file is absent."
  echo "engine_log_under_records: size in bytes of records/engine.log, or MISSING when that file is absent."
  echo "records: number of files directly inside records, not recursive, subdirectories not counted, or MISSING when records is absent."
  echo ""
  cat "$body"
  echo ""
  echo "Totals"
  echo "directories examined at depth 1 and depth 2, excluded path removed: $universe"
  echo "directories reported below because they have logs or records: $reported"
  echo "1. directories that had a logs directory at all: $with_logs"
  echo "2. of those, directories with a non-empty engine.log: $nonempty"
  echo "3. directories with an empty logs directory, meaning zero entries inside logs: $empty_logs"
  echo "4. directories with no logs directory: $no_logs"
  echo "directories with neither logs nor records: $neither"
  echo ""
  echo "Clarifying counts"
  echo "logs directories with no engine.log file at all: $log_missing"
  echo "logs directories with a zero byte engine.log: $log_zero"
  echo "directories with no logs directory among all examined directories: $((no_logs+neither))"
  echo "sum of files counted across all reported records directories: $records_total_files"
  echo "records directories whose non-directory entry count differed from their regular file count: $nondir_mismatch"
  echo ""
  echo "a1_issuer_inline_01 handling: that path and its contents are excluded and are counted nowhere above. One earlier bounded find printed 26 lines naming directories under it, because GNU find applied mindepth before prune. Those 26 lines were dropped. Nothing under that path was listed, read or stat'ed by the script that produced this file."
} > "$out"
rm -f "$body" "$meta"
cat "$out"
