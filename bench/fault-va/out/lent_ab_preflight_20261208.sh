#!/usr/bin/env bash
# run-time preflight for the single authorized lent A/B window (2026-12-08 re-fire)
# md5 gate on the runner, ONE real completion POST, boot-state capture into the window log.
set -uo pipefail
cd /mnt/srcds/Strata || exit 1
LOG=logs/fire-speed-lent-ab-20261208.out
POST_BODY=logs/fire-speed-lent-ab-preflight-post.json
RUNNER=bench/fault-va/speed_window_20261208.sh
WANT=2570d9331ab44a48ce704a65abbcb20e   # re-pinned 2026-12-08: + speedvariants manifest check in prep (p8ab message named)
mkdir -p logs
exec >>"$LOG" 2>&1
echo "===== PREFLIGHT $(date -Is) ====="

got=$(md5sum "$RUNNER" | awk '{print $1}')
echo "runner md5: $got (want $WANT)"
[ "$got" = "$WANT" ] || { echo "ABORT: runner md5 mismatch"; exit 2; }

model=$(curl -fsS -m 10 http://127.0.0.1:8009/v1/models | python3 -c 'import json,sys; d=json.load(sys.stdin); print(d["data"][0]["id"])' 2>/dev/null)
[ -n "${model:-}" ] || { echo "ABORT: cannot read /v1/models"; exit 3; }
echo "completion probe model: $model"
code=$(curl -sS -m 180 -o "$POST_BODY" -w '%{http_code}' -X POST http://127.0.0.1:8009/v1/chat/completions   -H 'Content-Type: application/json'   -d "{\"model\":\"$model\",\"messages\":[{\"role\":\"user\",\"content\":\"reply with the single word ok\"}],\"max_tokens\":8}")
echo "completion POST http_code: $code"
[ "$code" = "200" ] || { echo "ABORT: completion POST not 200"; exit 4; }
python3 -c "import json;d=json.load(open('$POST_BODY'));print('probe reply:',repr(d['choices'][0]['message'].get('content'))[:80])" || true

echo "--- boot-state capture (before any stop) ---"
echo "[free -h]"; free -h
echo "[swapon --show]"; swapon --show
echo "[uptime]"; uptime
echo "[steam instances] ps -C steam --no-headers | wc -l"; ps -C steam --no-headers | wc -l
echo "--- boot-state capture end ---"
echo "PREFLIGHT OK $(date -Is)"
