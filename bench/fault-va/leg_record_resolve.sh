#!/usr/bin/env bash
# leg_record_resolve.sh - resolve the newest VALID leg record for NAME under a records dir.
# Source it and call: leg_record_resolve <records-dir> <name>
# Prefers records/<RUN_ID>/<name> (newest run id wins; run ids are timestamp-prefixed), then
# the legacy flat records/<name>. A record whose <record>.INVALID sibling exists (written by
# speed_window_leg_gate.py) is skipped. Prints the path and returns 0, or returns 1.
leg_record_resolve() {
  local recdir=$1 name=$2 f best=""
  for f in "$recdir"/*/"$name"; do
    [ -f "$f" ] || continue
    [ -e "$f.INVALID" ] && continue
    best=$f
  done
  if [ -n "$best" ]; then printf '%s' "$best"; return 0; fi
  f="$recdir/$name"
  if [ -f "$f" ] && [ ! -e "$f.INVALID" ]; then printf '%s' "$f"; return 0; fi
  return 1
}
