#!/usr/bin/env bash
# Quality gates 2026-11-29: P0 (old champion) vs P1 (promoted tuple) vs P2 (new binary, knobs off)
# plus a temp-0 SHA leg per arm. Stops prod, runs the arms, restores prod.
#   Gate A  P0 vs P1 ~ 0 (promotion changed no quality)
#   Gate B  P1 vs P2 ~ 0 (the cold-fill/read-window knobs changed no quality)
#   Band    P1 inside the qqNIGHT-v0234..v0238 era band (BISECT-v0236 anchor)
# NEVER run while a subagent is mid-turn. Stop and boot are separate steps.
set -u
ROOT=/mnt/srcds/Strata
Q=$ROOT/bench/ab-v0210/quality
OUT=$ROOT/bench/fault-va/out/quality-gates-20261129
PY=$ROOT/.venv/bin/python
REF=$Q/out/BISECT-v0236.tsv
if [ -n "$REF_OVERRIDE" ]; then REF=$REF_OVERRIDE; fi
log(){ echo "=== $* $(date +%T) ==="; }
sha16(){ sha256sum "$1" | awk '{print substr($1,1,16)}'; }

log provenance
P0=$ROOT/run/champion-pin-20261128/rpcw-hip/strata
P1=$ROOT/run/champion-pin-20261129/rpcw-hip/strata
if [ "$(sha16 "$P0")" != 87d267784ae66fb4 ]; then echo "SHA FAIL P0 $(sha16 "$P0")"; exit 1; fi
if [ "$(sha16 "$P1")" != 6bb8a5067b8d2ae5 ]; then echo "SHA FAIL P1 $(sha16 "$P1")"; exit 1; fi
echo "P0 $(sha16 "$P0")  P1/P2 $(sha16 "$P1")  ref $REF"

log "stop prod (GPU window)"
bash "$ROOT/stop-prod.sh"
for i in $(seq 1 60); do
  vram_b=$(rocm-smi --showmeminfo vram --csv 2>/dev/null | awk -F, '/^card[01]/{u+=$3} END{print u+0}')
  if [ "$vram_b" -lt 2000000000 ]; then break; fi
  echo "$(date +%T) waiting VRAM drain: $vram_b bytes"; sleep 5
done

log "arms (quant_quality run: scored logits over the fixed set)"
for arm in P0 P1 P2; do
  $PY $ROOT/tools/quant_quality.py run --config "$Q/qqGATE-$arm.json" --out "$OUT/$arm.tsv" \
      || { echo "ARM $arm FAILED"; break; }
done

log "compare (ref + pairwise)"
$PY $ROOT/tools/quant_quality.py compare "$REF" "$OUT/P0.tsv" "$OUT/P1.tsv" "$OUT/P2.tsv" \
    --segments --json "$OUT/compare.json" | tee "$OUT/compare.txt"

log "temp-0 SHA leg (each arm's engine on :8009, fixed prompts)"
probe_arm(){
  local arm=$1 bin=$2 cfg=$3
  log "boot $arm for SHA leg (bin $bin cfg $cfg)"
  ( STRATA_PROD_BIN="$bin" STRATA_PROD_CONFIG="$cfg" STRATA_PROD_HELPER_FILL_MIB=7500 \
    bash "$ROOT/launch-prod-ud-iq3xxs-dflash-w4-q4_0-mixed.sh" >"$OUT/boot-$arm.log" 2>&1 ) &
  for i in $(seq 1 90); do
    if curl -sf --max-time 3 http://127.0.0.1:8009/health >/dev/null 2>&1; then break; fi
    sleep 4
  done
  $PY "$OUT/sha_leg.py" --arm "$arm" --out "$OUT" | tee "$OUT/sha-$arm.txt"
  bash "$ROOT/stop-prod.sh"
  for i in $(seq 1 30); do
    if ! curl -sf --max-time 2 http://127.0.0.1:8009/health >/dev/null 2>&1; then break; fi
    sleep 3
  done
}
probe_arm P0 "$P0" "$ROOT/prod-config-champion-20261128.json"
probe_arm P1 "$P1" "$ROOT/prod-config-champion-20261129.json"
probe_arm P2 "$P1" "$ROOT/prod-config-champion-20261129.json"

log "restore prod (promoted tuple) and verify"
STRATA_PROD_BIN="$ROOT/run/champion-pin-20261129/rpcw-hip/strata" \
STRATA_PROD_CONFIG="$ROOT/prod-config-champion-20261129.json" \
STRATA_PROD_HELPER_FILL_MIB=7500 \
  bash "$ROOT/launch-prod-ud-iq3xxs-dflash-w4-q4_0-mixed.sh"
for i in $(seq 1 90); do
  if curl -sf --max-time 3 http://127.0.0.1:8009/health >/dev/null 2>&1; then break; fi
  sleep 4
done
curl -s http://127.0.0.1:8009/health | tee "$OUT/restore-health.json"; echo
EP=$(ps -eo pid,args | awk '$2=="/mnt/srcds/Strata/run/champion-pin-20261129/rpcw-hip/strata"{print $1; exit}')
echo "restored engine pid=$EP sha=$(sha256sum /proc/$EP/exe | cut -c1-16)"
curl -s http://127.0.0.1:8009/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"2+2="}],"max_tokens":16,"temperature":0}' \
  | tee "$OUT/restore-completion.json"; echo
log done