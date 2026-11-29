#!/usr/bin/env bash
# run_leg.sh KEY - one cold-fill window leg: boot the PINNED binary through the guarded harness,
# verify the boot identity from the boot lines, fire the standing dec144k leg (cold + warm, tg 1024),
# take the deterministic text probes, then stop. Boot and stop are separate invocations of the
# on-disk stop path; nothing here kills by pattern.
#
# PORT RULE (long-standing operator rule, benchmarks included): :8009 only.
# Usage: bash bench/fault-va/out/coldfill-2026-11-29/run_leg.sh C0
set -u
ROOT=/mnt/srcds/Strata
cd "$ROOT" || exit 1
KEY="${1:?KEY}"
W=bench/fault-va/out/coldfill-2026-11-29
PORT=${STRATA_PORT:-8009}
[[ $PORT == 8009 ]] || { echo "REFUSING: the engine serves on 8009 only; got STRATA_PORT=$PORT" >&2; exit 2; }
S=run/trial-spill40-supervisor.json
WANT=$(awk '/^sha256 /{print $2; exit}' "$W/logs/pin.txt")
[[ $WANT =~ ^[0-9a-f]{64}$ ]] || { echo "REFUSING: no pinned sha in $W/logs/pin.txt" >&2; exit 2; }
CONFIG="$W/configs/$KEY.json"
[[ -f $CONFIG ]] || { echo "REFUSING: missing config $CONFIG" >&2; exit 2; }
PROMPT=bench/ab-v0210/rpcprof/out/port-ab-20261123/corpus/dec144k.ctx796618.bin
PSHA=65594503429e1cc5af490ee0622a205442b7a91f5bbed6823911893124d33bb0
CTX=796618

echo "[$(date -Is)] BOOT $KEY (want sha $WANT)"
DIAG_W=$W bash bench/fault-va/out/diagnostic-2026-11-28/diag_boot.sh "$KEY" "$CONFIG" run/coldfill-20261129 "$WANT" \
  || { echo "[$(date -Is)] BOOT FAILED $KEY"; exit 1; }

EPID=$(jq -r .engine_pid "$S")
ELOG=$(jq -r .log "$CONFIG")
HLOG=$(jq -r .helper_log "$S")
[[ -r "/proc/$EPID/environ" ]] || { echo "REFUSING: engine pid $EPID is gone"; exit 1; }

# ---- boot identity that the leg depends on, read from the engine's OWN environment and log.
echo "--- $KEY identity checks $(date -Is) ---"
for k in STRATA_COLD_FILL STRATA_POOL_READ_WINDOW STRATA_RAM_BUDGET_MIB STRATA_SWAPIN_DEPTH; do
  printf '  %s: %s\n' "$k" "$(tr '\0' '\n' < "/proc/$EPID/environ" | grep -a -m1 "^$k=" || echo '<unset>')"
done
tr -d '\0' < "$ELOG" | grep -a 'STRATA_COLD_FILL=' | tail -1
tr -d '\0' < "$ELOG" | grep -a 'RAM pool store: pool_bytes' | tail -1
tr -d '\0' < "$ELOG" | grep -aE 'runs read up to|ring [0-9]+' | tail -2
tr -d '\0' < "$ELOG" | grep -aE 'room for experts' | tail -2

START=$(date +%s)
echo "[$(date -Is)] LEG $KEY dec144k kind=tg max_tokens=1024 ctx=$CTX epid=$EPID"
.venv/bin/python bench/ab-v0210/rpcprof/ab9_driver.py \
  --arm "$KEY" --leg dec144k --kind tg --ctx "$CTX" --max-tokens 1024 \
  --prompt-file "$PROMPT" --prompt-sha256 "$PSHA" \
  --url "http://127.0.0.1:$PORT/v1/chat/completions" --timeout 3600 --engine-pid "$EPID" \
  --out "$W/records/$KEY" --elog "$ELOG" --hlog "$HLOG" \
  --text-out "$W/logs/$KEY-dec144k-text.json" \
  2>&1 | tee "$W/logs/$KEY-dec144k.json"
RC=${PIPESTATUS[0]}
END=$(date +%s)

# ---- the correctness probe runs AFTER the measured leg, so it cannot perturb it:
# two identical greedy requests; if they already differ inside one boot, a cross-leg text diff
# cannot be a correctness test and the report must say so with this evidence.
echo "[$(date -Is)] PROBE $KEY (identical greedy text twice)"
.venv/bin/python "$W/probe_text.py" --url "http://127.0.0.1:$PORT/v1/chat/completions" \
  --out "$W/logs/$KEY-probe.json" || echo "PROBE FAILED $KEY (reported, not fatal)"

jq -n --arg key "$KEY" --arg record "$W/records/$KEY/$KEY-dec144k.json" \
  --argjson start "$START" --argjson end "$END" --argjson rc "$RC" \
  '{key:$key, leg:"dec144k", start_unix:$start, end_unix:$end, exit_code:$rc, record:$record}' \
  > "$W/records/$KEY/leg-window.json"

echo "[$(date -Is)] STOP $KEY (driver exit $RC, window $START..$END)"
bash bench/fault-va/out/diagnostic-2026-11-28/diag_stop.sh "$KEY"
