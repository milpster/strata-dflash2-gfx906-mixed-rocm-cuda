#!/usr/bin/env bash
# Boot one separator-window arm.  Runbook: bench/fault-va/out/separator-runbook-2026-11-28.md sec 5a.
#   usage: bash bench/fault-va/sep_boot.sh <KEY> <C|T|N>
# One invocation only; stopping is a separate invocation (stop-all.sh).
set -u
KEY="${1:?KEY}"; ARM="${2:?arm C|T|N}"
cd /mnt/srcds/Strata || exit 1
W=bench/fault-va/out/separator
mkdir -p "$W/logs" "$W/records/$KEY"

case "$ARM" in
  C) ARM_ENV=() ;;
  T) ARM_ENV=(STRATA_STAGE_TRIM=1) ;;
  N) ARM_ENV=(STRATA_POOL_NOHUGEPAGE=1) ;;
  *) echo "bad arm $ARM" >&2; exit 2 ;;
esac

# window-owned cache must be empty before every boot (sec 2c)
rm -f run/separator-cache/*.sess
echo "[$(date -Is)] cache cleared: $(ls -1 run/separator-cache 2>/dev/null | wc -l) files remain"

GEN_BEFORE=$(jq -r .generation run/prod-swift15-f16kv-mixed-supervisor.json 2>/dev/null || echo none)
echo "[$(date -Is)] boot KEY=$KEY arm=$ARM gen_before=$GEN_BEFORE arm_env=${ARM_ENV[*]:-none}"

setsid nohup env \
  STRATA_PROD_BIN=/mnt/srcds/Strata/run/staged-fix-pin \
  STRATA_PROD_CONFIG=/mnt/srcds/Strata/prod-config-staged-fix-separator.json \
  STRATA_PROD_WORK=/mnt/srcds/Strata/v0215 \
  STRATA_RAM_BUDGET_MIB=36864 \
  STRATA_PROD_HELPER_SLOTS=4600 STRATA_PROD_HELPER_RESERVE_MIB=0 STRATA_PROD_HELPER_FILL_MIB=${STRATA_PROD_HELPER_FILL_MIB:-7500} \
  "${ARM_ENV[@]}" \
  ./launch-prod-ud-iq3xxs-dflash-w4-q4_0-mixed.sh \
  >> "$W/logs/boot-$KEY.console" 2>&1 < /dev/null &
echo "[$(date -Is)] launcher started pid $!"
