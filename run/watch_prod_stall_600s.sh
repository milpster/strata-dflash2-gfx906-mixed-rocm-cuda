#!/usr/bin/env bash
# Watch prod attachment past the 600 s stall deadline.
set -u
cd /mnt/srcds/Strata
STATE=run/prod-swift15-f16kv-mixed-supervisor.json
EVENTS=run/prod-swift15-f16kv-mixed-supervisor-events.log
ITERS=${1:-12}
for i in $(seq 1 "$ITERS"); do
  python3 - "$STATE" "$EVENTS" "$i" <<'PY'
import json,sys,time
state_path, events_path, i = sys.argv[1], sys.argv[2], sys.argv[3]
s=json.load(open(state_path))
port='LISTEN' if __import__('subprocess').run(['ss','-ltn'],capture_output=True,text=True).stdout.count(':8009') else 'free'
ev=open(events_path,errors='replace').read().splitlines()
bad=[l for l in ev if 'stalled' in l or 'recovering' in l]
eng=open(s['engine_log'],'rb').read().decode('utf-8','replace').replace('\x00','')
ticks=eng.count('[strata] reading the prompt:')
dones=eng.count('[strata] done:')
print(f"[{time.strftime('%H:%M:%S')}] i={i} state={s['state']} gen={s['generation']} sup={s['supervisor_pid']} eng={s['engine_pid']} srv={s['server_pid']} hlp={s['helper_pid']} port={port} ticks={ticks} done={dones} bad_events={len(bad)}")
if bad:
    print('  BAD:', *bad[-3:], sep='\n   ')
PY
  sleep 60
done
