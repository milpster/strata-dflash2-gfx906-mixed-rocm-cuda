#!/usr/bin/env bash
# Identity checks for one separator boot, from the boot's own lines (runbook sec 5c).
#   usage: bash bench/fault-va/sep_identity.sh <KEY>
# Prints the requested lines; writes them to out/separator/logs/<KEY>-identity.txt
set -u
KEY="${1:?KEY}"
cd /mnt/srcds/Strata || exit 1
W=bench/fault-va/out/separator
OUT="$W/logs/$KEY-identity.txt"
ELOG=logs/engine-prod-staged-fix.log
S=run/prod-swift15-f16kv-mixed-supervisor.json

EPID=$(jq -r .engine_pid "$S" 2>/dev/null)
HPID=$(jq -r .helper_pid "$S" 2>/dev/null)
HLOG=$(jq -r .helper_log "$S" 2>/dev/null)

{
echo "=== $KEY identity $(date -Is) ==="
echo "gen: $(jq -r .generation "$S") state: $(jq -r .state "$S") engine_pid: $EPID helper_pid: $HPID"
echo "engine exe: $(readlink -f /proc/$EPID/exe 2>/dev/null)"
echo "engine sha256: $(sha256sum /proc/$EPID/exe 2>/dev/null | cut -d' ' -f1)"
echo "helper exe: $(readlink -f /proc/$HPID/exe 2>/dev/null)"
echo "helper sha256: $(sha256sum /proc/$HPID/exe 2>/dev/null | cut -d' ' -f1)"
echo "--- boot slice of $ELOG (from last 'engine started:') ---"
START=$(grep -an 'engine started:' "$ELOG" | tail -1 | cut -d: -f1)
echo "slice_start_line=$START"
sed -n "${START},\$p" "$ELOG" | tr -d '\0' | grep -aE \
  'engine started:|native projection matrices|layer split|RAM pool|expert cache auto|pre-filled|eligible|resident experts|foresight swap|CUDA0 loads the dense|matrix line|pool_bytes' \
  | head -40
echo "--- helper log identity ---"
grep -aE 'reserve-mib|clamped|filled [0-9]+ slots|fill stopped|device free' "$HLOG" 2>/dev/null | tail -12
} 2>&1 | tee "$OUT"
