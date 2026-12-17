#!/usr/bin/env bash
# port-pair-240k.sh - the 0.2.18 port pair's long-context leg: 240k fill + 1024 TG.
# Boots the port pair (engine 936efcc7 via the ported server + port helper 58c3ae02,
# its RUNTIME DEBUT) on :8019, runs the longctx driver, then tears the pair down.
# Usage: port-pair-240k.sh [MAX_TOKENS]   (default 1024)
set -u
ROOT=/mnt/srcds/Strata
PT=/mnt/srcds/Strata-wt-0218
MAXTOK=${1:-1024}
SOCK=$PT/run/trial-spill40.sock
SOCK2=$PT/run/trial-spill40-2.sock
log(){ echo "=== $* $(date +%T) ==="; }
cd "$ROOT"
timeout 60 bash stop-all.sh >/dev/null 2>&1
rm -f "$SOCK" "$SOCK2"; mkdir -p "$PT/run"

log "config: the port pair (helper INTACT this time - the serving shape)"
python3 - <<PY
import json
c = json.load(open('$PT/configs-port/trial-8019-spill-off.json'))
c['exe'] = '$PT/build-lane/strata'
c['log'] = '$ROOT/logs/port-pair-240k-engine.log'
c['port'] = 8019
# the serving shape: the helper block the knob-leg generator adds at boot time
helper = ['--layer-split', '30',
          '--expert-helper-socket', '$SOCK',
          '--expert-helper-socket2', '$SOCK2',
          '--expert-helper-timeout-ms', '10000',
          '--expert-helper-slots', '4600',
          '--expert-helper-ram-relief',
          '--expert-helper-ram-relief-packs',
          '--expert-helper-relief-hot-mib', '2048',
          '--expert-helper-relief-arena-cap-mib', '4096']
c['args'] += helper
json.dump(c, open('/tmp/opencode/port-pair-240k.json', 'w'), indent=2)
print('engine config written; sockets:', c['args'][c['args'].index('--expert-helper-socket')+1])
PY

log "helper: the port helper's first-ever run (58c3ae02, sm_86)"
CUDA_VISIBLE_DEVICES=0 HIP_VISIBLE_DEVICES=-1 setsid nohup "$PT/build-cuda-helper/strata-expert-helper" \
  --pack /mnt/srcds/ai/iq3xxs-ud \
  --experts /mnt/srcds/ai/Qwen3.8-Flash-Next-UD-IQ3_XXS-00002-of-00004.gguf \
  --device 0 --slots 4600 --reserve-mib 64 \
  --timeout 63115200000 --begin-timeout 63115200000 \
  --socket "$SOCK" --fill-mib 0 --socket2 "$SOCK2" \
  > "$ROOT/logs/port-pair-240k-helper.log" 2>&1 < /dev/null &
echo "helper pid $!"

log "server: the ported server fronts the engine on :8019"
cd "$PT/terminal/serve"
setsid nohup /mnt/srcds/Strata/.venv/bin/python server.py --engine strata --config /tmp/opencode/port-pair-240k.json --port 8019 \
  > "$ROOT/logs/port-pair-240k-server.log" 2>&1 < /dev/null &
echo "server pid $!"

for i in $(seq 1 60); do
  H=$(curl -s -m 3 http://127.0.0.1:8019/health | head -c 40)
  [ -n "$H" ] && { log "health ok after ~${i}0s: $H"; break; }
  sleep 10
done
[ -z "$H" ] && { log "NO HEALTH - aborting"; exit 3; }

log "the leg: 240k fill + $MAXTOK TG (driver: ctx-threshold, the historical 240k protocol)"
cd "$ROOT"
STRATA_ELOG="$ROOT/logs/port-pair-240k-engine.log" bash bench/ab-v0210/rpcprof/ctx-threshold.sh 323200 $MAXTOK
LEGRC=$?
log "leg exit: $LEGRC (0 finite, 2 non-finite, 3 no output)"
log "engine verdict lines"
tr -d '\0' < "$ROOT/logs/port-pair-240k-engine.log" | grep -aE "non-finite|prompt .*tokens|done:|drafts accepted|timed out" | tail -5 | cut -c1-140
log "helper verdict lines"
tail -c 800 "$ROOT/logs/port-pair-240k-helper.log" 2>/dev/null | tr -d '\0' | grep -aE "listen|fill|slots|error|ERROR" | tail -5 | cut -c1-140
log "teardown"
timeout 60 bash stop-all.sh >/dev/null 2>&1
pkill -f "build-cuda-helper/strata-expert-helper" 2>/dev/null
log "PORT-PAIR-240K END"
