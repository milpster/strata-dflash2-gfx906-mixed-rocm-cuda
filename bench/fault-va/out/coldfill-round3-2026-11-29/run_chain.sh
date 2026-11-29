#!/usr/bin/env bash
# run_chain.sh KEY [KEY...] - run legs one after another through run_leg3.sh, with the round-3 rule-4
# guard between legs: a fault, a refusal, a boot-cache breach or a failed text probe STOPS the chain and
# leaves the boxes as they are. Each leg is still its own boot invocation and its own stop invocation
# (the operator rule: stop and boot are separate invocations); this file only sequences them.
set -u
ROOT=/mnt/srcds/Strata
cd "$ROOT" || exit 1
W=bench/fault-va/out/coldfill-round3-2026-11-29
RC_ALL=0
for KEY in "$@"; do
  echo "=== chain: $KEY $(date -Is)"
  bash "$W/run_leg3.sh" "$KEY" || RC_ALL=1
  E="$W/logs/$KEY.engine.log"
  bad=0
  for pat in 'Memory access fault' 'no room to copy expert' 'pool at the refusal'; do
    n=$(tr -d '\0' < "$E" 2>/dev/null | grep -ac "$pat" || true)
    [ "${n:-0}" -gt 0 ] && { echo "=== chain: STOP after $KEY: $n x '$pat'"; bad=1; }
  done
  P="$W/logs/$KEY-probe.json"
  if [ -f "$P" ]; then
    same=$(jq -r '.identical // .same // "?"' "$P" 2>/dev/null)
    echo "=== chain: $KEY probe identical=$same"
    [ "$same" = "false" ] && { echo "=== chain: STOP after $KEY: text probe diverged"; bad=1; }
  else
    echo "=== chain: $KEY probe file MISSING"
    bad=1
  fi
  [ "$bad" -ne 0 ] && { echo "=== chain: halted for rule 4 at $KEY"; exit 1; }
  echo "=== chain: $KEY clean $(date -Is)"
done
echo "=== chain: all requested legs done $(date -Is) rc=$RC_ALL"
exit $RC_ALL
