#!/usr/bin/env bash
# diag_leg.sh KEY <pp58k|dec144k> [KIND] [MAXTOK] - one leg against the serving engine, then stop
# the sampler and write records/<KEY>/leg-window.json so diag_verdict.py can slice the series.
# PORT RULE (long-standing operator rule; benchmarks and tests included): the engine serves on
# :8009. ${STRATA_PORT} defaults to 8009; any other value is refused before the leg fires.
set -u
ROOT=/mnt/srcds/Strata
cd "$ROOT" || exit 1
W=bench/fault-va/out/diagnostic-2026-11-28
KEY="${1:?KEY}"; NAME="${2:?leg}"; KIND="${3:-tg}"; MAXT="${4:-1024}"
S=run/trial-spill40-supervisor.json
CONFIG="${DIAG_CONFIG:?set DIAG_CONFIG to the boot config}"
# CANONICAL PORT GUARD - before mkdir, the driver and the sampler stop file.
PORT=${STRATA_PORT:-8009}
[[ $PORT == 8009 ]] || { echo "REFUSING: the engine serves on port 8009 only (long-standing operator rule, benchmarks included); got STRATA_PORT=$PORT" >&2; exit 2; }
# Gate on the pair being up before reading its pid. Mid-respawn the state file has
# state="starting" and NO engine_pid key, so jq prints "null" and the driver's argparse
# rejects it (--engine-pid: invalid int value: 'null'); a live /proc pid can also precede
# HTTP readiness (Connection refused). Wait for health first (the diag_boot.sh pattern).
ok=0
for i in $(seq 1 ${DIAG_HEALTH_WAIT:-90}); do
  curl -fsS -m 3 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && { ok=1; break; }
  sleep 10
done
[[ $ok -eq 1 ]] || { echo ":$PORT not healthy after $((i*10))s; pair still down (state=$(jq -r .state "$S"))" >&2; exit 3; }
ELOG=$(jq -r .log "$CONFIG")
EPID=$(jq -r .engine_pid "$S"); HLOG=$(jq -r .helper_log "$S")
mkdir -p "$W/records/$KEY" "$W/logs"
case "$NAME" in
  pp58k)   PROMPT=bench/ab-v0210/rpcprof/out/port-ab-20261123/corpus/pp239k.ctx323200.bin
           PSHA=210b16b32b8658e68b863442d3c2d9ebde7eb3c9d50b0cea8c28e7d045c0ea68; CTX=323200 ;;
  dec144k) PROMPT=bench/ab-v0210/rpcprof/out/port-ab-20261123/corpus/dec144k.ctx796618.bin
           PSHA=65594503429e1cc5af490ee0622a205442b7a91f5bbed6823911893124d33bb0; CTX=796618 ;;
  tg120k)  PROMPT=bench/ab-v0210/rpcprof/out/port-ab-20261123/corpus/tg120k.ctx663838.bin
           PSHA=c773f0e412ebdc8b3815b59cf9a4f8601c6c2c6757d717d2c1f2c1a101919b36; CTX=663838 ;;
  tg200k)  PROMPT=bench/ab-v0210/rpcprof/out/port-ab-20261123/corpus/tg200k.ctx1119819.bin
           PSHA=5d0f4edd1ac27e469d5ca87a4f666c0cd3df3e2b8e280524f3bbe361f8b5682f; CTX=1119819 ;;
  *) echo "bad leg $NAME" >&2; exit 2 ;;
esac
START=$(date +%s)
echo "[$(date -Is)] leg KEY=$KEY leg=$NAME kind=$KIND cap=$MAXT ctx=$CTX epid=$EPID elog=$ELOG"
.venv/bin/python bench/ab-v0210/rpcprof/ab9_driver.py \
  --arm "$KEY" --leg "$NAME" --kind "$KIND" --ctx "$CTX" --max-tokens "$MAXT" \
  --prompt-file "$PROMPT" --prompt-sha256 "$PSHA" \
  --url "http://127.0.0.1:$PORT/v1/chat/completions" --timeout 3600 --engine-pid "$EPID" \
  --out "$W/records/$KEY" --elog "$ELOG" --hlog "$HLOG" \
  2>&1 | tee "$W/logs/$KEY-$NAME.json"
RC=${PIPESTATUS[0]}
END=$(date +%s)
touch "run/diag-sampler-$KEY.stop"
sleep 3
SAMPLES=$(wc -l < "$W/samples/$KEY.jsonl" 2>/dev/null || echo 0)
jq -n --arg key "$KEY" --arg leg "$NAME" --arg record "$W/records/$KEY/$KEY-$NAME.json" \
  --argjson start "$START" --argjson end "$END" --argjson rc "$RC" --argjson samples "$SAMPLES" \
  '{key:$key, leg:$leg, start_unix:$start, end_unix:$end, exit_code:$rc,
    sampler_lines:$samples, record:$record}' > "$W/records/$KEY/leg-window.json"
echo "[$(date -Is)] driver exit $RC; window $START..$END; sampler stopped ($SAMPLES lines)"
