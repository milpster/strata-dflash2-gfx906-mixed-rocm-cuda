#!/bin/bash
# prod monitor 2026-11-28 v2 (operator-ordered): keep :8009 busy, record TG tok/s + stability.
# v2 fix: parse usage with python3 json (the endpoint pretty-prints with spaces; grep failed in v1).
# One ~256-token generation per round, 45 s apart. Per round: ts, ok/fail, wall ms, tokens, tps.
# Every 5th round: health + free RAM + swap + amdgpu fault count since start. PROD-DOWN markers
# if :8009 vanishes. Stop: touch /mnt/srcds/Strata/run/prod-monitor.stop
OUT=/mnt/srcds/Strata/bench/fault-va/out/prod-monitor-20261128.log
URL=http://127.0.0.1:8009/v1/chat/completions
STOP=/mnt/srcds/Strata/run/prod-monitor.stop
BASE_TS=$(date +%s)
echo "$(date -Is) monitor v2 start (pid $$)" >> $OUT
round=0
while true; do
  [ -f $STOP ] && { echo "$(date -Is) stop file seen, exiting" >> $OUT; exit 0; }
  round=$((round+1))
  T0=$(date +%s%3N)
  R=$(curl -s -m 300 $URL -H 'Content-Type: application/json' -d '{"model":"swift-1.5-ud-iq3xxs-managed","max_tokens":256,"messages":[{"role":"user","content":"Monitor ping round '"$round"'. Write one short technical paragraph about the AMD Radeon VII gfx906 GPU and then stop."}]}')
  T1=$(date +%s%3N)
  WALL=$((T1-T0))
  PT=$(echo "$R" | python3 -c 'import sys,json
try:
 d=json.load(sys.stdin); u=d.get("usage") or {}
 c=(d.get("choices") or [{}])[0]
 print(u.get("prompt_tokens",""), u.get("completion_tokens",""), c.get("finish_reason",""))
except Exception:
 print("","","err")')
  PTOK=$(echo "$PT" | awk '{print $1}')
  CTOK=$(echo "$PT" | awk '{print $2}')
  FIN=$(echo "$PT" | awk '{print $3}')
  if [ -z "$CTOK" ] || [ "$CTOK" = "err" ] || [ "$FIN" = "err" ]; then
    LISTEN=$(ss -ltn | grep -c ':8009')
    SNIP=$(echo "$R" | head -c 100)
    echo "$(date -Is) round=$round REQUEST-FAILED wall=$WALL ms listeners=$LISTEN finish=$FIN resp=$SNIP" >> $OUT
    if [ "$LISTEN" = "0" ]; then echo "$(date -Is) round=$round PROD-DOWN listeners=0" >> $OUT; fi
  else
    TPS=$(python3 -c "print(round($CTOK*1000.0/max($WALL,1),1))")
    echo "$(date -Is) round=$round ok wall=$WALL ms prompt=$PTOK completion=$CTOK finish=$FIN tps=$TPS" >> $OUT
  fi
  if [ $((round % 5)) = 1 ]; then
    H=$(curl -s -m 5 http://127.0.0.1:8009/health | head -c 40)
    MEM=$(free -m | grep '^Mem:')
    SW=$(free -m | grep '^Swap:')
    FAULTS=$(journalctl -k --since "@$BASE_TS" --no-pager 2>/dev/null | grep -c 'amdgpu.*fault')
    echo "$(date -Is) round=$round health=$H $MEM $SW amdgpu_faults_since_start=$FAULTS" >> $OUT
  fi
  sleep 45
done
