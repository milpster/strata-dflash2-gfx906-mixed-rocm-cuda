#!/usr/bin/env bash
# sep-starve-leg.sh - CANDIDATE 2: host feed/handoff starvation, no reboot.
#
# One unchanged-pin leg per boot (58k cold read + ~512 gen) with the 1 Hz clock/power/link
# sampler running on card2+card3, repeated --pairs times. Interpretation keys are in
# runbook-2026-11-28.md sec 5; sep_verdict.py prints them: TG 21-26 with a card spending
# >=20 % of the leg window at sclk level 0-1, or >=6 level changes/min -> STARVED (candidate 2
# supported); TG 21-26 with >=60 % at the top level and <=5 % at 0-1 -> FED (candidate 2
# excluded, candidate 3 is the head).
#
# Each boot is boot -> leg -> stop (separate on-disk invocations; kill logic is only ever
# stop-all.sh). Nothing here touches :8009 or reboots anything.
#   usage: bash sep-starve-leg.sh [--pairs N] [--leg pp58k-tg|dec144k]
set -uo pipefail
ROOT=/mnt/srcds/Strata
cd "$ROOT" || exit 1
W=bench/fault-va/out/residual-separating-2026-11-28
PAIRS=1
LEG=pp58k-tg
while [ $# -gt 0 ]; do
  case "$1" in
    --pairs) PAIRS="${2:?}"; shift 2 ;;
    --leg) LEG="${2:?}"; shift 2 ;;
    *) echo "unknown argument $1" >&2; exit 2 ;;
  esac
done
say() { echo "[$(date +%H:%M:%S)] $*"; }

say "preflight (read-only gate) -> $W/logs/preflight-starve.log"
bash bench/fault-va/w4_preflight.sh > "$W/logs/preflight-starve.log" 2>&1
if [ $? -ne 0 ]; then
  say "NOT READY: w4_preflight refused. Its blockers:"
  grep -aE 'BLOCKED|FAIL:|NOT READY' "$W/logs/preflight-starve.log" | head -8
  say "nothing was booted"
  exit 1
fi
say "preflight READY (see $W/logs/preflight-starve.log)"

for p in $(seq 1 "$PAIRS"); do
  KEY="starve-r$p"
  say "=== $KEY: boot unchanged pin (configs/pin-r1.json) on trial :8019 ==="
  bash "$W/sep_trial_boot.sh" "$KEY" "$W/configs/pin-r1.json" || { say "$KEY boot failed; stopping the loop"; break; }
  say "=== $KEY: leg $LEG ==="
  bash "$W/sep_trial_leg.sh" "$KEY" "$LEG"
  say "=== $KEY: stop ==="
  bash "$W/sep_trial_stop.sh" "$KEY"
  say "=== $KEY: verdict ==="
  .venv/bin/python "$W/sep_verdict.py" --label "$KEY" \
    --samples "$W/samples/$KEY.jsonl" \
    --window "$W/records/$KEY/leg-window.json" \
    --record "$W/records/$KEY/$KEY-$LEG.json" \
    --json-out "$W/records/$KEY/verdict.json" 2>&1 | tee "$W/logs/$KEY-verdict.txt"
done

say "=== candidate-2 summary ==="
for v in "$W"/records/starve-r*/verdict.json; do
  [ -f "$v" ] || continue
  jq -r '"\(.label)\t\(.verdict)\tTG=\(.tg_gen_tps)\tlow_card2=\(.cards_in_window.card2.sclk_low_share)\tlow_card3=\(.cards_in_window.card3.sclk_low_share)\tchanges/min=\(.cards_in_window.card2.sclk_changes_per_min)/\(.cards_in_window.card3.sclk_changes_per_min)"' "$v"
done | tee "$W/logs/starve-summary.tsv"
say "ledger update (sha-guarded; the record classes never cross-match a different prompt sha):"
.venv/bin/python bench/ab-v0210/rpcprof/records.py --update "$W/records" 2>&1 | tail -12
say "done; per-leg verdicts in $W/logs/*-verdict.txt"
