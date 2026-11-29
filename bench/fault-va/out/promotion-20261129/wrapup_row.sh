#!/usr/bin/env bash
# wrapup_row.sh - one cold + one warm on the promoted engine with the DEFAULT prod body (no request
# template), to answer the operator's question: does the thinking wrap-up fire on the promoted tuple, and
# what does it cost? The sanity row used the round-3 pinned template (thinking off), so it could not fire
# there by construction; this row is the production-shape one.
#
# No probe here (the probe is the sanity row's); no boot, no stop - it measures the engine already serving.
set -u
ROOT=/mnt/srcds/Strata
cd "$ROOT" || exit 1
W=bench/fault-va/out/promotion-20261129
KEY=wrapup1
PROMPT=bench/ab-v0210/rpcprof/out/port-ab-20261123/corpus/dec144k.ctx796618.bin
PSHA=65594503429e1cc5af490ee0622a205442b7a91f5bbed6823911893124d33bb0
CTX=796618
ELOG=logs/engine-prod-champion-20261129.log
EPID=$(pgrep -f 'champion-pin-20261129/rpcw-hip/strata --serve' | head -1)
[[ -n "${EPID:-}" ]] || { echo "REFUSING: promoted engine not running" >&2; exit 2; }
[[ "$(sha256sum /proc/$EPID/exe | cut -d' ' -f1)" == 6bb8a5067b8d2ae5e5086ee6a33e44c82c7fb45b68bacd4d25a8beb3a6bf5fbf ]] \
  || { echo "REFUSING: engine sha is not 6bb8a506" >&2; exit 2; }
mkdir -p "$W/records/$KEY" "$W/samples" "$W/logs"
HLOG=$(ls -t logs/*-helper.log | head -1)
rm -f "run/promo-sampler2.stop"
setsid nohup "$ROOT/.venv/bin/python" "bench/fault-va/out/residual-separating-2026-11-28/sep_clk_sampler.py" \
  --interval 1 --out "$W/samples/$KEY.jsonl" --stop-file "run/promo-sampler2.stop" \
  >> "$W/logs/sampler-$KEY.console" 2>&1 < /dev/null &
echo "[$(date -Is)] sampler pid $! -> $W/samples/$KEY.jsonl"
sleep 2
START=$(date +%s)
echo "[$(date -Is)] WRAPUP ROW dec144k, default prod body (no template), epid=$EPID"
.venv/bin/python bench/ab-v0210/rpcprof/ab9_driver.py \
  --arm "$KEY" --leg dec144k --kind tg --ctx "$CTX" --max-tokens 1024 \
  --prompt-file "$PROMPT" --prompt-sha256 "$PSHA" \
  --url "http://127.0.0.1:8009/v1/chat/completions" --timeout 3600 --engine-pid "$EPID" \
  --out "$W/records/$KEY" --elog "$ELOG" --hlog "$HLOG" \
  --text-out "$W/logs/$KEY-dec144k-text.json" \
  2>&1 | tee "$W/logs/$KEY-dec144k.json"
RC=${PIPESTATUS[0]}
END=$(date +%s)
touch "run/promo-sampler2.stop"
jq -n --arg key "$KEY" --argjson start "$START" --argjson end "$END" --argjson rc "$RC" \
  '{key:$key, start_unix:$start, end_unix:$end, exit_code:$rc}' > "$W/records/$KEY/leg-window.json"
echo "[$(date -Is)] WRAPUP ROW DONE (driver exit $RC)"
