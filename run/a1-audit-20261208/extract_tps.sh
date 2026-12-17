#!/usr/bin/env bash
# Extract per-leg throughput from each record's own engine-log slice.
set -uo pipefail
cd /mnt/srcds/Strata || exit 1
B=bench/fault-va/out/speed-window-20261208
printf "%-6s %-8s %10s %10s %10s %10s %10s\n" leg arm prefill_tps think_tps think_tok ans_tps ans_tok
for d in "$B"/records/20261209T01*-leg*-a1; do
  f=$(ls "$d"/speed-*pp80k.json 2>/dev/null | grep -v warm | head -1)
  [ -n "$f" ] || continue
  arm=$(jq -r .arm "$f"); s=$(jq -r .elog_start "$f"); e=$(jq -r .elog_end "$f")
  leg=$(basename "$d" | sed -E 's/.*-(leg[0-9])-a1/\1/')
  short=$(printf '%s' "$arm" | sed 's/^speed-//')
  eng="$B/logs/speed-$short.engine.log"
  sl=$(dd if="$eng" bs=1 skip="$s" count=$((e-s)) 2>/dev/null | tr -d '\0')
  pre=$(printf '%s\n' "$sl" | grep 'prompt 80066 tokens' | tail -1 | sed -E 's/.*read in [0-9]+ ms \(([0-9.]+) tok\/s\).*/\1/')
  think=$(printf '%s\n' "$sl" | grep 'prompt 80066 tokens' | tail -1 | sed -E 's/.*([0-9]+) generated in [0-9]+ ms \(([0-9.]+) tok\/s\).*/\2/')
  thinktok=$(printf '%s\n' "$sl" | grep 'prompt 80066 tokens' | tail -1 | sed -E 's/.*([0-9]+) generated in [0-9]+ ms.*/\1/')
  ans=$(printf '%s\n' "$sl" | grep 'prompt 80340 tokens' | tail -1 | sed -E 's/.*([0-9]+) generated in [0-9]+ ms \(([0-9.]+) tok\/s\).*/\2/')
  anstok=$(printf '%s\n' "$sl" | grep 'prompt 80340 tokens' | tail -1 | sed -E 's/.*([0-9]+) generated in [0-9]+ ms.*/\1/')
  printf "%-6s %-8s %10s %10s %10s %10s %10s\n" "$leg" "$short" "$pre" "$think" "$thinktok" "$ans" "$anstok"
done
