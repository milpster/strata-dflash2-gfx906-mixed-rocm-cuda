#!/usr/bin/env bash
# probe stub: records the (cmd, arm) call; never touches prod. Failure injection via env.
cmd=${1:?}; arm=${2:?}
echo "$cmd $arm" >> "${STUB_LOG:?}"
key="${cmd}_${arm}"
cnt=${STUB_CNT:?}/$key
n=0; [ -f "$cnt" ] && n=$(cat "$cnt")
n=$((n+1)); echo "$n" > "$cnt"
if [ "$key" = "${STUB_FAIL:-}" ] && [ "$n" -le "${STUB_FAIL_CALLS:-0}" ]; then
  echo "stub: injected failure #$n for $cmd $arm"; exit 1
fi
exit 0
