#!/usr/bin/env bash
# The RACEIDS2 validation-window launch (the atomics1 pin, the CORRECTED invocation, written
# 2026-12-05 after the 00:35 refusal). Two rules baked in:
#  - the arm config's basename MUST differ from the key (the 3a collision rule): RACEIDS2A.json, key RACEIDS2
#    (the runner writes its boot config to configs/RACEIDS2.json - a same-named arm config self-truncates);
#  - env -u the SEVEN leak vars: the four standing + STRATA_HELPER_WT + STRATA_PROD_TREE + STRATA_ROCM_ROOT
#    (named by the runner's own leak check at 00:35:16).
# The window log is a NEW file (-r2); the 00:35 refusal's log stays untouched as the collision evidence.
set -euo pipefail
cd /mnt/srcds/Strata
LOG=bench/fault-va/out/live-racedraw-20261204/window-raceids2-atomics1-20261205-r2.log
exec env -u STRATA_AI_DIR -u STRATA_DATA_DIR -u STRATA_DEV_TREE -u STRATA_DFLASH2_DIR \
  -u STRATA_HELPER_WT -u STRATA_PROD_TREE -u STRATA_ROCM_ROOT \
  bash bench/fault-va/out/divergence-withinboot-20261203/run_withinboot_repeat.sh \
  --arm-config bench/fault-va/out/divergence-withinboot-20261203/configs/RACEIDS2A.json \
  --key RACEIDS2 --sends 4 --aux-dumps off \
  --pin /mnt/srcds/Strata/run/castagna-ab-pin-20261204-atomics1 \
  --want-sha 7908b99240bb14118c189354008afd84e5ed357a287bc01771663e5f28fb072c \
  --want-helper-sha 2204741d231232d64752998894d6f33d998032195501212dbc608e20dd3168d1 \
  > "$LOG" 2>&1
