#!/usr/bin/env bash
# port-bisect.sh - serve the port engine with --dflash stripped (spec kept: native pack needs T>=2).
# Question: does the first decode window complete without the drafter?
set -u
ROOT=/mnt/srcds/Strata
log(){ echo "=== $* $(date +%T) ==="; }
cd "$ROOT"
pgrep -f 'server.py --engine' | xargs -r kill 2>/dev/null; sleep 1
timeout 60 bash stop-all.sh >/dev/null 2>&1
python3 - "$ROOT" <<'PY'
import json, sys
root = sys.argv[1]
c = json.load(open('/tmp/opencode/port-serve-first.json'))
a = c['args']; out = []; i = 0
while i < len(a):
    if a[i] in ('--dflash', '--dflash-block'):
        i += 2
    else:
        out.append(a[i]); i += 1
c['args'] = out
c['log'] = root + '/logs/port-serve-nodflash3.log'
json.dump(c, open('/tmp/opencode/port-serve-nodflash3.json', 'w'), indent=2)
print('config v3: dflash stripped, spec kept; removed', len(a) - len(out), 'args')
PY
cd /mnt/srcds/Strata-wt-0218/terminal/serve
setsid nohup /mnt/srcds/Strata/.venv/bin/python server.py --engine strata --config /tmp/opencode/port-serve-nodflash3.json --port 8019 > "$ROOT/logs/port-server-nodflash3.log" 2>&1 < /dev/null &
log "boot detached; waiting for health"
for i in $(seq 1 45); do
  H=$(curl -s -m 3 http://127.0.0.1:8019/health | head -c 40)
  [ -n "$H" ] && { log "health ok ~$((i*10))s"; break; }
  sleep 10
done
[ -z "${H:-}" ] && { log NO_HEALTH; exit 3; }
log "probe: the first real decode window, no drafter"
START=$(date +%s)
curl -s -m 240 http://127.0.0.1:8019/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"model":"llamacpp/qwen3.8-27B","messages":[{"role":"user","content":"Reply with exactly: probe-ok"}],"max_tokens":300}' > /tmp/opencode/nodflash3-probe.json
RC=$?
END=$(date +%s)
log "probe rc=$RC took $((END-START))s"
python3 -c "import json; d=json.load(open('/tmp/opencode/nodflash3-probe.json')); c=d['choices'][0]; print('VERDICT: SERVES - finish:', c['finish_reason'], 'text:', repr((c['message'].get('content') or '')[:40]))" 2>/dev/null || echo "VERDICT: HANG/EMPTY - the base loop is the defect"
tail -c 500 "$ROOT/logs/port-server-nodflash3.log" | tr -d '\0' | grep -aE 'reading|done|timed' | tail -3 | cut -c1-120
