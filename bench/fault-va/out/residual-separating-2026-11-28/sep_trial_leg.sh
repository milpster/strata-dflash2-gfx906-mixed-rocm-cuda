#!/usr/bin/env bash
# sep_trial_leg.sh KEY [dec144k|pp58k-tg]
# Fire ONE leg at the trial lane on :8019 with ab9_driver.py (the ledger's own driver), then
# stop the clock sampler and write records/<KEY>/leg-window.json so sep_verdict.py can read
# exactly the samples taken while the leg ran.
#
# The 58k leg is the oracle's shape: pp239k corpus, 58,423 tokens measured, --kind tg so
# request 1 is the cold read and request 2 the immediate continuation. A 1024 cap leaves 512
# for the reply under the server's answer-room rule (lineage runbook sec 3), which is the
# "512 gen" the note asks for - measured 515 gen on the separator anchor.
# One leg per boot: the second call in a boot would read a warm conversation and void.
#   usage: bash sep_trial_leg.sh <KEY> [pp58k-tg]
set -u
ROOT=/mnt/srcds/Strata
cd "$ROOT" || exit 1
W=bench/fault-va/out/residual-separating-2026-11-28
KEY="${1:?KEY}"; LEG="${2:-pp58k-tg}"
S=run/trial-spill40-supervisor.json
CONFIG="${SEP_CONFIG:-$ROOT/$W/configs/pin-r1.json}"
ELOG=$(jq -r .log "$CONFIG")
EPID=$(jq -r .engine_pid "$S" 2>/dev/null)
HLOG=$(jq -r .helper_log "$S" 2>/dev/null)
URL=http://127.0.0.1:8019/v1/chat/completions
mkdir -p "$W/records/$KEY" "$W/logs"
[ -n "${EPID:-}" ] || { echo "no engine_pid in $S: is the trial pair up?" >&2; exit 2; }

case "$LEG" in
  pp58k-tg)
    CTX=323200; MAXT=1024
    PROMPT=bench/ab-v0210/rpcprof/out/port-ab-20261123/corpus/pp239k.ctx323200.bin
    PSHA=210b16b32b8658e68b863442d3c2d9ebde7eb3c9d50b0cea8c28e7d045c0ea68 ;;
  dec144k)
    CTX=796618; MAXT=1024
    PROMPT=bench/ab-v0210/rpcprof/out/port-ab-20261123/corpus/dec144k.ctx796618.bin
    PSHA=65594503429e1cc5af490ee0622a205442b7a91f5bbed6823911893124d33bb0 ;;
  *) echo "bad leg $LEG" >&2; exit 2 ;;
esac

START=$(date +%s)
echo "[$(date -Is)] leg KEY=$KEY leg=$LEG ctx=$CTX max_tokens=$MAXT epid=$EPID hlog=$HLOG url=$URL"
.venv/bin/python bench/ab-v0210/rpcprof/ab9_driver.py \
  --arm "$KEY" --leg "$LEG" --kind tg --ctx "$CTX" --max-tokens "$MAXT" \
  --prompt-file "$PROMPT" --prompt-sha256 "$PSHA" \
  --url "$URL" --timeout 1800 --engine-pid "$EPID" \
  --out "$W/records/$KEY" \
  --elog "$ELOG" --hlog "$HLOG" \
  2>&1 | tee "$W/logs/$KEY-$LEG.json"
RC=${PIPESTATUS[0]}
END=$(date +%s)
say_end() { echo "[$(date -Is)] leg exit $RC; window $START..$END"; }
say_end | tee -a "$W/logs/$KEY-$LEG.json"

touch "run/sep-sampler-$KEY.stop"
sleep 3
SAMPLES=$(wc -l < "$W/samples/$KEY.jsonl" 2>/dev/null || echo 0)
jq -n --arg key "$KEY" --arg leg "$LEG" --arg record "$W/records/$KEY/$KEY-$LEG.json" \
  --argjson start "$START" --argjson end "$END" --argjson rc "$RC" --argjson samples "$SAMPLES" \
  '{key:$key, leg:$leg, start_unix:$start, end_unix:$end, exit_code:$rc,
    sampler_lines:$samples, record:$record}' > "$W/records/$KEY/leg-window.json"
echo "[$(date -Is)] sampler stopped ($SAMPLES lines); window -> $W/records/$KEY/leg-window.json"
