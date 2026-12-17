#!/usr/bin/env bash
# fv_identity.sh - identity + arming proof for one FAULT-VALIDATION boot (runbook Phase 2c).
#   usage: bash bench/fault-va/fv_identity.sh <KEY> <ON|OFF|PIN>
set -u
KEY="${1:?KEY}"; ARM="${2:?arm}"
cd /mnt/srcds/Strata || exit 1
W=bench/fault-va/out/fault-val
OUT="$W/logs/$KEY-identity.txt"
S=run/prod-swift15-f16kv-mixed-supervisor.json
EPID=$(jq -r .engine_pid "$S" 2>/dev/null)
HPID=$(jq -r .helper_pid "$S" 2>/dev/null)
HLOG=$(jq -r .helper_log "$S" 2>/dev/null)
case "$ARM" in PIN) ELOG=logs/engine-prod-faultval-pin.log ;;
            *)    ELOG=logs/engine-prod-faultval-work.log ;; esac
WANT_SHA=$([ "$ARM" = PIN ] && echo 20b86c871d07aa7abdc3d68c0cccd8abfcba9b94e56d527fd77abb43dcb182db \
                            || echo f7cd2f81b2721a2d8dc0905fe31041cafe8d2d9b94e8f544bbb1382cd666d36e)

{
echo "=== $KEY identity $(date -Is) ==="
echo "gen: $(jq -r .generation "$S") state: $(jq -r .state "$S") engine_pid: $EPID helper_pid: $HPID"
echo "engine exe: $(readlink -f /proc/$EPID/exe 2>/dev/null)"
echo "engine sha256: $(sha256sum /proc/$EPID/exe 2>/dev/null | cut -d' ' -f1) (want $WANT_SHA)"
echo "helper exe: $(readlink -f /proc/$HPID/exe 2>/dev/null)"
echo "helper sha256: $(sha256sum /proc/$HPID/exe 2>/dev/null | cut -d' ' -f1) (want 9d16742d5f30e9c199989f27643ee434e7aec66407f02e5cec36355109ba57b2)"
echo "--- arming proof: /proc/$EPID/environ ---"
tr '\0' '\n' < /proc/$EPID/environ | grep -E '^STRATA_(PTR_GUARD|REFILL_STAGE_ALL|SESSION_RESTORE_PINNED)=' || echo "NONE OF THE THREE GATES IN ENGINE ENVIRON"
echo "--- cwd: $(readlink -f /proc/$EPID/cwd 2>/dev/null)"
echo "--- boot slice of $ELOG (from last 'engine started:') ---"
START=$(grep -an 'engine started:' "$ELOG" | tail -1 | cut -d: -f1)
echo "slice_start_line=$START"
sed -n "${START},\$p" "$ELOG" | tr -d '\0' | grep -aE \
  'engine started:|native projection matrices|layer split|RAM pool|expert cache auto|pre-filled|eligible|resident experts|foresight swap|CUDA0 loads the dense|pool_bytes|conversation cache: disk tier|K/V grown' \
  | head -40
echo "--- helper log identity ---"
grep -aE 'filled [0-9]+ slots|fill stopped|device free now' "$HLOG" 2>/dev/null | tail -8
} 2>&1 | tee "$OUT"
