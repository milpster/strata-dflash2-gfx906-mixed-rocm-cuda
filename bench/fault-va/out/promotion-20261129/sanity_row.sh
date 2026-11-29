#!/usr/bin/env bash
# sanity_row.sh - the same-day dec144k sanity row on the PROMOTED prod engine, in place.
#
# One cold request then the same prompt warm, tg cap 1024, the standing corpus and prompt sha, the
# round-3 request template (thinking OFF, sha-pinned), the 1 Hz sampler beside the row and memory in the
# record. This does NOT boot anything: it measures the engine already serving :8009 (the operator's
# promotion is the authorization for the prod-down window; the boot is a separate invocation).
#
# Judged band (round 3): read ~537-586 tok/s, event-free wall ~266-306 s. Any divergence: the verdict
# script says so and this row is reported as out-of-band, prod left as-is and flagged.
set -u
ROOT=/mnt/srcds/Strata
cd "$ROOT" || exit 1
W=bench/fault-va/out/promotion-20261129
KEY=sanity1
PORT=8009
[[ $PORT == 8009 ]] || { echo "REFUSING: :8009 only" >&2; exit 2; }
PROMPT=bench/ab-v0210/rpcprof/out/port-ab-20261123/corpus/dec144k.ctx796618.bin
PSHA=65594503429e1cc5af490ee0622a205442b7a91f5bbed6823911893124d33bb0
CTX=796618
TEMPLATE=bench/fault-va/out/coldfill-round3-2026-11-29/configs/request-template.json
TSHA=3a30fb4675c571be5feb5d75bef49e9fc6611b0e1bc49e746ff0efb2f8147803
ELOG=logs/engine-prod-champion-20261129.log
HLOG=$(jq -r '.helper_log // empty' "$W"/../../../../prod-config-champion-20261129.json 2>/dev/null)
[[ -f $PROMPT ]] || { echo "REFUSING: missing corpus $PROMPT" >&2; exit 2; }
[[ -f $TEMPLATE ]] || { echo "REFUSING: missing template $TEMPLATE" >&2; exit 2; }
EPID=$(pgrep -f 'champion-pin-20261129/rpcw-hip/strata --serve' | head -1)
[[ -n "${EPID:-}" ]] || { echo "REFUSING: the promoted engine is not running" >&2; exit 2; }
[[ "$(sha256sum /proc/$EPID/exe | cut -d' ' -f1)" == 6bb8a5067b8d2ae5e5086ee6a33e44c82c7fb45b68bacd4d25a8beb3a6bf5fbf ]] \
  || { echo "REFUSING: engine sha is not the pinned 6bb8a506" >&2; exit 2; }

mkdir -p "$W/records/$KEY" "$W/samples" "$W/logs"
HLOG=$(ls -t logs/*-helper.log | head -1)
rm -f "run/promo-sampler.stop"
setsid nohup "$ROOT/.venv/bin/python" "bench/fault-va/out/residual-separating-2026-11-28/sep_clk_sampler.py" \
  --interval 1 --out "$W/samples/$KEY.jsonl" --stop-file "run/promo-sampler.stop" \
  >> "$W/logs/sampler-$KEY.console" 2>&1 < /dev/null &
echo "[$(date -Is)] sampler pid $! -> $W/samples/$KEY.jsonl"
sleep 2

START=$(date +%s)
echo "[$(date -Is)] SANITY ROW dec144k on the promoted engine (epid=$EPID, template=$TSHA)"
.venv/bin/python bench/ab-v0210/rpcprof/ab9_driver.py \
  --arm "$KEY" --leg dec144k --kind tg --ctx "$CTX" --max-tokens 1024 \
  --prompt-file "$PROMPT" --prompt-sha256 "$PSHA" \
  --request-template "$TEMPLATE" --request-template-sha256 "$TSHA" \
  --url "http://127.0.0.1:$PORT/v1/chat/completions" --timeout 3600 --engine-pid "$EPID" \
  --out "$W/records/$KEY" --elog "$ELOG" --hlog "$HLOG" \
  --text-out "$W/logs/$KEY-dec144k-text.json" \
  2>&1 | tee "$W/logs/$KEY-dec144k.json"
RC=${PIPESTATUS[0]}
END=$(date +%s)
echo "[$(date -Is)] PROBE (identical greedy text twice)"
.venv/bin/python bench/fault-va/out/coldfill-2026-11-29/probe_text.py \
  --url "http://127.0.0.1:$PORT/v1/chat/completions" --out "$W/logs/$KEY-probe.json" \
  || echo "PROBE FAILED (reported, not fatal)"
touch "run/promo-sampler.stop"
jq -n --arg key "$KEY" --arg record "$W/records/$KEY/$KEY-dec144k.json" \
  --argjson start "$START" --argjson end "$END" --argjson rc "$RC" \
  '{key:$key, leg:"dec144k", start_unix:$start, end_unix:$end, exit_code:$rc, record:$record}' \
  > "$W/records/$KEY/leg-window.json"
echo "[$(date -Is)] SANITY DONE (driver exit $RC)"
