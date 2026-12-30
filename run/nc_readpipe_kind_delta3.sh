#!/bin/sh
set -e
ROOT=/mnt/srcds/land-nemochonk/merge
cd "$ROOT"
extract() {
  awk '
  /warning:/ { msg = $0; sub(/^.*warning: /, "", msg); want = 1; next }
  want && /^[ \t]*[0-9]+ \|/ { src = $0; sub(/^[ \t]*[0-9]+ \| */, "", src); print src " :: " msg; want = 0; next }
  { want = 0 }
  ' "$1" | sort | uniq -c | sort -rn
}
extract run/nc_readpipe_head/head.txt > run/nc_readpipe_verify/k_head_c.txt
extract run/nc_readpipe_verify/final.txt > run/nc_readpipe_verify/k_final_c.txt
diff run/nc_readpipe_verify/k_head_c.txt run/nc_readpipe_verify/k_final_c.txt || true
