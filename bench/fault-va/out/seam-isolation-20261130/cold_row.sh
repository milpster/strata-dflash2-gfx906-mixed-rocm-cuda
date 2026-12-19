#!/usr/bin/env bash
# cold_row.sh {stop|run} KEY - one COLD sanity row on the seam-only engine.
#
# Two stages, deliberately separate invocations (the box rule): `stop` never appears in the same
# invocation as `run`, whose text carries the launcher path.
#   stop  stop-all.sh (kill logic on disk) + stop-prod.sh, then wait for VRAM to drain.
#   run   diag_boot.sh (cache clear, 1 Hz sampler, launcher, health, sha assert) then the row.
# Cold by construction: every row is its own boot, so the 143,865-token prompt is always read in full.
# PORT RULE: :8009 only.
set -u
ROOT=/mnt/srcds/Strata
cd "$ROOT" || exit 1
STAGE="${1:?stage stop|run}"
KEY="${2:?KEY}"
W=/mnt/srcds/Strata/bench/fault-va/out/seam-isolation-20261130
CONFIG="$W/configs/seam-only.json"
BINDIR=run/seam-only-20261130
WANT=$(awk '/^sha256 /{print $2; exit}' "$W/logs/pin.txt")
[[ $WANT =~ ^[0-9a-f]{64}$ ]] || { echo "REFUSING: no pinned sha in $W/logs/pin.txt" >&2; exit 2; }
PORT=${STRATA_PORT:-8009}
[[ $PORT == 8009 ]] || { echo "REFUSING: the engine serves on 8009 only" >&2; exit 2; }
PROMPT=bench/ab-v0210/rpcprof/out/port-ab-20261123/corpus/dec144k.ctx796618.bin
PSHA=65594503429e1cc5af490ee0622a205442b7a91f5bbed6823911893124d33bb0
CTX=796618
TEMPLATE=bench/fault-va/out/coldfill-round3-2026-11-29/configs/request-template.json
TSHA=3a30fb4675c571be5feb5d75bef49e9fc6611b0e1bc49e746ff0efb2f8147803
ELOG=$(jq -r .log "$CONFIG")
S=run/trial-spill40-supervisor.json
mkdir -p "$W/records/$KEY" "$W/logs" "$W/samples"

if [[ $STAGE == stop ]]; then
  bash stop-all.sh 2>&1 | tail -6
  bash stop-prod.sh 2>&1 | tail -3
  for i in $(seq 1 40); do
    v=$(rocm-smi --showmeminfo vram --csv 2>/dev/null | awk -F, '/^card[01]/{u+=$3} END{print u+0}')
    (( v < 2000000000 )) && { echo "[$(date -Is)] $KEY stop: vram drained ($v)"; break; }
    sleep 5
  done
  [[ -z $(ss -H -ltn 'sport = :8009') ]] && echo "$KEY stop: :8009 free"
  for s in run/trial-spill40.sock run/trial-spill40-2.sock; do
    [[ -e $s || -L $s ]] && rm -f "$s" && echo "$KEY stop: removed stale $s"
  done
  exit 0
fi
[[ $STAGE == run ]] || { echo "REFUSING: stage must be stop or run" >&2; exit 2; }

# boot (the harness clears the cache dir and asserts the sha itself)
DIAG_W=$W bash bench/fault-va/out/diagnostic-2026-11-28/diag_boot.sh "$KEY" "$CONFIG" "$BINDIR" "$WANT" \
  || { echo "[$(date -Is)] BOOT FAILED $KEY"; exit 1; }
EPID=$(jq -r .engine_pid "$S")
HLOG=$(jq -r .helper_log "$S")
[[ -r "/proc/$EPID/exe" ]] || { echo "REFUSING: engine pid $EPID is gone" >&2; exit 1; }
GOT=$(sha256sum "/proc/$EPID/exe" | cut -d' ' -f1)
[[ $GOT == "$WANT" ]] || { echo "REFUSING: engine sha $GOT != $WANT" >&2; exit 1; }
echo "[$(date -Is)] $KEY booted engine $EPID sha $GOT helper log $HLOG"
for k in STRATA_COLD_FILL STRATA_POOL_READ_WINDOW STRATA_RAM_BUDGET_MIB; do
  printf '  %s: %s\n' "$k" "$(tr '\0' '\n' < "/proc/$EPID/environ" | grep -a -m1 "^$k=" || echo '<unset>')"
done

START=$(date +%s)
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
tr -d '\0' < "$ELOG" | tail -300 > "$W/logs/$KEY-elog-tail.txt"
echo "[$(date -Is)] $KEY row done (exit $RC, window $START..$END)"
tr -d '\0' < "$ELOG" | grep -a 'serve: prompt' | tail -1
tr -d '\0' < "$ELOG" | grep -a '#879' | tail -2
