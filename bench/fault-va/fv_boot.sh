#!/usr/bin/env bash
# fv_boot.sh - boot one FAULT-VALIDATION arm. Boot only; stopping is a separate invocation.
#   usage: bash bench/fault-va/fv_boot.sh <KEY> <ON|OFF|ON-G1|ON-G2|PIN> [--clear-cache]
# Runbook: bench/fault-va/out/fault-validation-runbook-2026-11-28.md Phase 2a/2b.
set -u
KEY="${1:?KEY}"; ARM="${2:?arm ON|OFF|PIN}"
cd /mnt/srcds/Strata || exit 1
W=bench/fault-va/out/fault-val
mkdir -p "$W/logs" "$W/records/$KEY"

case "$ARM" in
  ON)  CFG=prod-config-staged-fix-faultval-work.json
       ARM_ENV=(STRATA_REFILL_STAGE_ALL=1 STRATA_SESSION_RESTORE_PINNED=1 STRATA_PTR_GUARD=1)
       ELOG=logs/engine-prod-faultval-work.log ;;
  OFF) CFG=prod-config-staged-fix-faultval-work.json
       ARM_ENV=(STRATA_PTR_GUARD=1)
       ELOG=logs/engine-prod-faultval-work.log ;;
  ON-G2) CFG=prod-config-staged-fix-faultval-work.json
       ARM_ENV=(STRATA_SESSION_RESTORE_PINNED=1 STRATA_PTR_GUARD=1)
       ELOG=logs/engine-prod-faultval-work.log ;;
  ON-G1) CFG=prod-config-staged-fix-faultval-work.json
       ARM_ENV=(STRATA_REFILL_STAGE_ALL=1 STRATA_PTR_GUARD=1)
       ELOG=logs/engine-prod-faultval-work.log ;;
  PIN) CFG=prod-config-staged-fix-faultval-pin.json
       ARM_ENV=(STRATA_PTR_GUARD=1)
       ELOG=logs/engine-prod-faultval-pin.log ;;
  *) echo "bad arm $ARM" >&2; exit 2 ;;
esac

CACHE=$(jq -r '.args as $a | ($a|index("--conversation-cache-dir")) as $i | if $i then $a[$i+1] else "" end' "$CFG")
if [ "${3:-}" = "--clear-cache" ] && [ -z "$CACHE" ]; then
  echo "[$(date -Is)] ERROR: no --conversation-cache-dir in $CFG; refusing --clear-cache" >&2
  exit 2
fi
if [ "${3:-}" = "--clear-cache" ]; then
  rm -rf "$CACHE" && mkdir -p "$CACHE"
  echo "[$(date -Is)] cache cleared+recreated empty: $CACHE"
fi
echo "[$(date -Is)] cache state: $(ls -1 "$CACHE" 2>/dev/null | wc -l) files, $(du -sh "$CACHE" 2>/dev/null | cut -f1)"

S=run/prod-swift15-f16kv-mixed-supervisor.json
GEN_BEFORE=$(jq -r .generation "$S" 2>/dev/null || echo none)
echo "[$(date -Is)] boot KEY=$KEY arm=$ARM cfg=$CFG gen_before=$GEN_BEFORE arm_env=${ARM_ENV[*]}"
echo "[$(date -Is)] loadavg=$(cat /proc/loadavg)"

setsid nohup env \
  STRATA_PROD_BIN=/mnt/srcds/Strata/run/staged-fix-pin \
  STRATA_PROD_CONFIG=/mnt/srcds/Strata/"$CFG" \
  STRATA_PROD_WORK=/mnt/srcds/Strata/v0215 \
  STRATA_RAM_BUDGET_MIB=36864 \
  STRATA_PROD_HELPER_SLOTS=4600 STRATA_PROD_HELPER_RESERVE_MIB=0 STRATA_PROD_HELPER_FILL_MIB=${STRATA_PROD_HELPER_FILL_MIB:-7500} \
  "${ARM_ENV[@]}" \
  ./launch-prod-ud-iq3xxs-dflash-w4-q4_0-mixed.sh \
  >> "$W/logs/boot-$KEY.console" 2>&1 < /dev/null &
echo "[$(date -Is)] launcher started pid $! (console: $W/logs/boot-$KEY.console)"

# health: check curl's EXIT CODE, not only the body (hard lesson 2026-11-28)
for i in $(seq 1 90); do
  if h=$(curl -fsS -m 3 http://127.0.0.1:8009/health 2>/dev/null); then
    echo "[$(date -Is)] healthy after ~$((i*10))s (curl exit 0): $(printf '%s' "$h" | head -c 120)"; exit 0
  fi
  sleep 10
done
echo "[$(date -Is)] NOT HEALTHY after 900s; console tail:" >&2
tail -25 "$W/logs/boot-$KEY.console" >&2
exit 1
