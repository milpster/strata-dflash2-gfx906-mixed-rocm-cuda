#!/usr/bin/env bash
# run_leg3.sh KEY - one round-3 cold-fill leg. Boot the PINNED binary (6bb8a506) through the guarded
# harness, verify the boot identity from the boot lines, fire the standing dec144k leg (cold + warm,
# tg 1024) with the PINNED request template (thinking OFF: the round-2 144,423-token event is the
# host's reasoning-budget wrap-up continuation, turned off here from the driver side), take the
# deterministic text probes, then stop. Boot and stop are separate invocations of the on-disk stop
# path; nothing here kills by pattern.
#
# PORT RULE (long-standing operator rule, benchmarks included): :8009 only.
# Usage: bash bench/fault-va/out/coldfill-round3-2026-11-29/run_leg3.sh D
set -u
ROOT=/mnt/srcds/Strata
cd "$ROOT" || exit 1
KEY="${1:?KEY}"
W=bench/fault-va/out/coldfill-round3-2026-11-29
PORT=${STRATA_PORT:-8009}
[[ $PORT == 8009 ]] || { echo "REFUSING: the engine serves on 8009 only; got STRATA_PORT=$PORT" >&2; exit 2; }
S=run/trial-spill40-supervisor.json
PIN="$W/logs/pin.txt"
WANT=$(awk '/^sha256 /{print $2; exit}' "$PIN")
BINDIR=$(awk '/^bin /{print $2; exit}' "$PIN"); BINDIR=${BINDIR:-run/round2-20261129}
[[ $WANT =~ ^[0-9a-f]{64}$ ]] || { echo "REFUSING: no pinned sha in $PIN (the parent pins the binary)" >&2; exit 2; }
CONFIG="$W/configs/$KEY.json"
[[ -f $CONFIG ]] || { echo "REFUSING: missing config $CONFIG" >&2; exit 2; }
TEMPLATE="$W/configs/request-template.json"
TSHA=$(jq -r .request_template.sha256 "$W/configs/manifest.json")
[[ -f $TEMPLATE ]] || { echo "REFUSING: missing request template $TEMPLATE" >&2; exit 2; }
PROMPT=bench/ab-v0210/rpcprof/out/port-ab-20261123/corpus/dec144k.ctx796618.bin
PSHA=65594503429e1cc5af490ee0622a205442b7a91f5bbed6823911893124d33bb0
CTX=796618

mkdir -p "$W/logs" "$W/records/$KEY"
# The admissibility precondition (review 2026-11-29 section 5.1): boot-start page cache recorded here
# BEFORE the boot touches it; the judged instrument is the driver's own first sample (the readknob rule).
grep -E '^(Cached|MemAvailable):' /proc/meminfo | tr '\n' ' ' > "$W/logs/$KEY-boot-cache.txt" || true
echo "[$(date -Is)] boot cache: $(cat "$W/logs/$KEY-boot-cache.txt")"

echo "[$(date -Is)] BOOT $KEY (bin $BINDIR, want sha $WANT, template $TSHA)"
DIAG_W=$W bash bench/fault-va/out/diagnostic-2026-11-28/diag_boot.sh "$KEY" "$CONFIG" "$BINDIR" "$WANT" \
  || { echo "[$(date -Is)] BOOT FAILED $KEY"; exit 1; }

EPID=$(jq -r .engine_pid "$S")
ELOG=$(jq -r .log "$CONFIG")
HLOG=$(jq -r .helper_log "$S")
[[ -r "/proc/$EPID/environ" ]] || { echo "REFUSING: engine pid $EPID is gone"; exit 1; }

echo "--- $KEY identity checks $(date -Is) ---"
for k in STRATA_COLD_FILL STRATA_COLD_FILL_MAX_MIB STRATA_POOL_READ_WINDOW STRATA_RAM_BUDGET_MIB STRATA_SWAPIN_DEPTH; do
  printf '  %s: %s\n' "$k" "$(tr '\0' '\n' < "/proc/$EPID/environ" | grep -a -m1 "^$k=" || echo '<unset>')"
done
tr -d '\0' < "$ELOG" | grep -a 'STRATA_COLD_FILL=' | tail -1
tr -d '\0' < "$ELOG" | grep -a 'the prompt path borrows' | head -3
tr -d '\0' < "$ELOG" | grep -a 'RAM pool store: pool_bytes' | tail -1
tr -d '\0' < "$ELOG" | grep -aE 'runs read up to|ring [0-9]+' | tail -2

START=$(date +%s)
echo "[$(date -Is)] LEG $KEY dec144k kind=tg max_tokens=1024 ctx=$CTX epid=$EPID template=$TSHA"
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

echo "[$(date -Is)] PROBE $KEY (identical greedy text twice)"
.venv/bin/python bench/fault-va/out/coldfill-2026-11-29/probe_text.py \
  --url "http://127.0.0.1:$PORT/v1/chat/completions" \
  --out "$W/logs/$KEY-probe.json" || echo "PROBE FAILED $KEY (reported, not fatal)"

jq -n --arg key "$KEY" --arg record "$W/records/$KEY/$KEY-dec144k.json" \
  --argjson start "$START" --argjson end "$END" --argjson rc "$RC" \
  '{key:$key, leg:"dec144k", start_unix:$start, end_unix:$end, exit_code:$rc, record:$record}' \
  > "$W/records/$KEY/leg-window.json"

# The pool dump, if the leg refused anything, goes beside the record so no death is left as text only.
tr -d '\0' < "$ELOG" | grep -a 'pool at the refusal' > "$W/logs/$KEY-pool-dump.txt" || true

echo "[$(date -Is)] STOP $KEY (driver exit $RC, window $START..$END)"
bash bench/fault-va/out/diagnostic-2026-11-28/diag_stop.sh "$KEY"
