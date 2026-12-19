#!/usr/bin/env bash
# sanity_row_promotion.sh [KEY] - the promotion sanity row for the 2026-11-30 champion+seam pin,
# run in place against the engine serving :8009. Same row as the 2026-11-29 promotion and the
# isolation leg: dec144k cold then warm, tg cap 1024, sha-pinned corpus and template (thinking OFF).
# Does NOT boot or stop. PORT RULE: :8009 only. REFUSES unless the serving engine is the new pin.
set -u
ROOT=/mnt/srcds/Strata
cd "$ROOT" || exit 1
W=bench/fault-va/out/seam-promotion-2026-11-30
KEY="${1:-promo1}"
PORT="${STRATA_PORT:-8009}"
[[ $PORT == 8009 ]] || { echo "REFUSING: the engine serves on 8009 only" >&2; exit 2; }

PIN=run/champion-pin-20261130-seam
CONFIG=prod-config-champion-20261130-seam.json
WANT=36c450bc24facdb09c814513ee27607f5c9e5060142b77f72129fd2737e1d22b
PROMPT=bench/ab-v0210/rpcprof/out/port-ab-20261123/corpus/dec144k.ctx796618.bin
PSHA=65594503429e1cc5af490ee0622a205442b7a91f5bbed6823911893124d33bb0
CTX=796618
TEMPLATE=bench/fault-va/out/coldfill-round3-2026-11-29/configs/request-template.json
TSHA=3a30fb4675c571be5feb5d75bef49e9fc6611b0e1bc49e746ff0efb2f8147803
ELOG=$(jq -r .log "$CONFIG" 2>/dev/null)
S=run/prod-swift15-f16kv-mixed-supervisor.json

[[ -f $PROMPT && -f $TEMPLATE && -f $CONFIG ]] || { echo "REFUSING: missing corpus/template/config" >&2; exit 2; }
[[ -n "${ELOG:-}" && -f $ELOG ]] || { echo "REFUSING: missing engine log ${ELOG:-<none>}" >&2; exit 2; }
EPID=$(jq -r '.engine_pid // empty' "$S" 2>/dev/null)
[[ -n "${EPID:-}" && -r "/proc/$EPID/exe" ]] || { echo "REFUSING: no engine_pid in $S" >&2; exit 2; }
GOT=$(sha256sum "/proc/$EPID/exe" | cut -d' ' -f1)
[[ $GOT == "$WANT" ]] || { echo "REFUSING: serving engine sha $GOT is not the pinned $WANT" >&2; exit 2; }
[[ "$(jq -r .exe "$CONFIG")" == "$ROOT/$PIN/rpcw-hip/strata" ]] || { echo "REFUSING: $CONFIG does not point at $PIN" >&2; exit 2; }
HLOG=$(ls -t logs/*-helper.log | head -1)

mkdir -p "$W/records/$KEY" "$W/samples" "$W/logs"
echo "=== $KEY identity $(date -Is) ==="
echo "  engine pid $EPID sha256 $GOT (want $WANT)"
echo "  config $CONFIG exe $(jq -r .exe "$CONFIG")"
for k in STRATA_COLD_FILL STRATA_POOL_READ_WINDOW STRATA_RAM_BUDGET_MIB STRATA_SWAPIN_DEPTH; do
  printf '  %s: %s\n' "$k" "$(tr '\0' '\n' < "/proc/$EPID/environ" | grep -a -m1 "^$k=" || echo '<unset>')"
done
grep -a 'fill-mib cap\|filled .* slots' "$HLOG" 2>/dev/null | tail -2

rm -f "run/seam-promo-sampler.stop"
setsid nohup "$ROOT/.venv/bin/python" "bench/fault-va/out/residual-separating-2026-11-28/sep_clk_sampler.py" \
  --interval 1 --out "$W/samples/$KEY.jsonl" --stop-file "run/seam-promo-sampler.stop" \
  >> "$W/logs/sampler-$KEY.console" 2>&1 < /dev/null &
echo "[$(date -Is)] sampler pid $! -> $W/samples/$KEY.jsonl"

START=$(date +%s)
echo "[$(date -Is)] SANITY ROW dec144k on the promoted engine (epid=$EPID)"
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
jq -n --arg key "$KEY" --arg record "$W/records/$KEY/$KEY-dec144k.json" --arg sha "$GOT" \
  --argjson start "$START" --argjson end "$END" --argjson rc "$RC" \
  '{key:$key, leg:"dec144k", start_unix:$start, end_unix:$end, exit_code:$rc, record:$record, engine_sha256:$sha}' \
  > "$W/records/$KEY/leg-window.json"
touch "run/seam-promo-sampler.stop"
echo "[$(date -Is)] SANITY DONE (driver exit $RC, window $START..$END)"
