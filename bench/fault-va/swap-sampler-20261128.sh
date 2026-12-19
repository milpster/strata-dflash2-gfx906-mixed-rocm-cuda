#!/bin/bash
# swap-sampler-20261128.sh - read-only host-swap attribution sampler.
#
# Why: the 2026-11-28 01:09:58 fault happened with 31.6 GiB of swap in use (see
# bench/fault-va/out/host-swap-hunt-2026-11-28.md) and no per-process VmSwap sample exists for that
# moment, so the owner is unattributed. This sampler records, every 60 s, who actually holds the swap.
#
# Every record is one appended line:
#   <iso-time> ts=<epoch> SwapTotal_kB=.. SwapFree_kB=.. SwapUsed_kB=.. MemAvailable_kB=.. #     top5=<pid:comm:VmSwapKiB:VmRSSKiB|...>
# governed by the stop file /mnt/srcds/Strata/run/swap-sampler.stop (create it to stop; it is NOT
# removed by this script). Read-only: it reads /proc and appends to its own log, nothing else.
#
# Launch:  nohup /mnt/srcds/Strata/bench/fault-va/swap-sampler-20261128.sh >/dev/null 2>&1 &
# Stop:    touch /mnt/srcds/Strata/run/swap-sampler.stop

set -u

OUT="${SWAP_SAMPLER_OUT:-/mnt/srcds/Strata/bench/fault-va/out/swap-sampler-20261128.log}"
STOP="${SWAP_SAMPLER_STOP:-/mnt/srcds/Strata/run/swap-sampler.stop}"
INTERVAL="${SWAP_SAMPLER_INTERVAL:-60}"
ONCE="${SWAP_SAMPLER_ONCE:-0}"
TOPN=5

mkdir -p "$(dirname "$OUT")" 2>/dev/null

one_sample() {
  local iso ts st sf av used top
  iso=$(date -Is)
  ts=$(date +%s)
  # SwapTotal/SwapFree/MemAvailable by key, so a reordered /proc/meminfo cannot invert them.
  read -r st sf av < <(awk '
      /^SwapTotal:/    { st = $2 }
      /^SwapFree:/     { sf = $2 }
      /^MemAvailable:/ { av = $2 }
      END { printf "%d %d %d\n", st + 0, sf + 0, av + 0 }
    ' /proc/meminfo 2>/dev/null)

  if [ "$st" -gt 0 ]; then used=$((st - sf)); else used=0; fi

  # One awk pass over every /proc/<pid>/status we may read. A process is emitted when its file ends;
  # only processes with VmSwap > 0 are kept, then sorted by VmSwap descending and cut to TOPN.
  top=$(awk '
      FNR == 1 {
        if (have && sw > 0) printf "%s %s %d %d\n", pid, name, sw, rs
        have = 1; name = "?"; sw = 0; rs = 0
        n = split(FILENAME, a, "/"); pid = a[3]
      }
      /^Name:/   { name = $2 }
      /^VmSwap:/ { sw = $2 + 0 }
      /^VmRSS:/  { rs = $2 + 0 }
      END { if (have && sw > 0) printf "%s %s %d %d\n", pid, name, sw, rs }
    ' /proc/[0-9]*/status 2>/dev/null | sort -k3,3nr | head -n "$TOPN" | awk '
      { gsub(/[[:space:]]+/, "_", $2); printf "%s%s:%s:%s:%s", (NR > 1 ? "|" : ""), $1, $2, $3, $4 }
    ')

  [ -n "$top" ] || top="none"

  printf '%s ts=%s SwapTotal_kB=%s SwapFree_kB=%s SwapUsed_kB=%s MemAvailable_kB=%s top5=%s\n' \
    "$iso" "$ts" "$st" "$sf" "$used" "$av" "$top" >>"$OUT"
}

if [ "$ONCE" = "1" ]; then
  one_sample
  exit 0
fi

if [ -e "$STOP" ]; then
  printf '%s sampler: refusing to start, stop file exists: %s\n' "$(date -Is)" "$STOP" >>"$OUT"
  exit 0
fi

printf '%s sampler: start pid=%s interval=%ss log=%s stop=%s\n' \
  "$(date -Is)" "$$" "$INTERVAL" "$OUT" "$STOP" >>"$OUT"

while :; do
  [ -e "$STOP" ] && break
  one_sample
  # Count down one second at a time so the stop file is honoured promptly, not up to a minute late.
  i=0
  while [ "$i" -lt "$INTERVAL" ]; do
    [ -e "$STOP" ] && break 2
    sleep 1
    i=$((i + 1))
  done
done

printf '%s sampler: stop file seen, exiting pid=%s\n' "$(date -Is)" "$$" >>"$OUT"
exit 0
