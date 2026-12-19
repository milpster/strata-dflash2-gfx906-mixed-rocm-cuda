#!/bin/bash
# prefault_repro_loop.sh - bounded-N cold boots of the prefault tuple (engine 4b8251e9 + helper 2204741d)
# until the GPU fault fires under the passive maps probe, or N boots run clean.
# usage: bash prefault_repro_loop.sh MAX_BOOTS
set -u
cd /mnt/srcds/Strata
W=bench/fault-va/out/castagna-ab-window-2026-12-03
O=bench/fault-va/out/fault-maps-passive-20261203
MAX=${1:-5}
for B in $(seq 1 "$MAX"); do
  echo "=== BOOT $B of $MAX: stop -> cold boot -> leg ==="
  bash bench/fault-va/out/diagnostic-2026-11-28/diag_stop.sh TEST-PREFAULT >> "$O/repro-loop.log" 2>&1
  DIAG_W=$W bash bench/fault-va/out/diagnostic-2026-11-28/diag_boot.sh TEST-PREFAULT "$W/configs/TEST-PREFAULT.json" /mnt/srcds/Strata/run/fsclamp-prefault-pin-20261203 4b8251e9e06334a8e2dc8ab78453449a4820dccd1a4d13efe4faf19100233d41 >> "$O/repro-loop.log" 2>&1 || { echo "boot $B FAILED to boot"; break; }
  EPID=$(jq -r '.engine_pid // empty' run/trial-spill40-supervisor.json)
  HLOG=$(jq -r '.helper_log // empty' run/trial-spill40-supervisor.json)
  echo "boot $B: engine pid $EPID, health wait..."
  for i in $(seq 1 90); do curl -fsS -m 3 http://127.0.0.1:8009/health >/dev/null 2>&1 && break; sleep 10; done
  /mnt/srcds/Strata/.venv/bin/python bench/ab-v0210/rpcprof/ab9_driver.py --arm TESTPREFAULT --leg "tg120k-b$B" --kind tg --ctx 663838 --max-tokens 1024 --prompt-file bench/ab-v0210/rpcprof/out/port-ab-20261123/corpus/tg120k.ctx663838.bin --prompt-sha256 c773f0e412ebdc8b3815b59cf9a4f8601c6c2c6757d717d2c1f2c1a101919b36 --out "$W/records/TESTPREFAULT" --elog "$W/logs/TEST-PREFAULT-engine.log" --hlog "$HLOG" --engine-pid "$EPID" --request-template bench/ab-v0210/rpcprof/out/port-ab-20261123/request-template.json >> "$O/repro-loop.log" 2>&1
  RC=$?
  if ! kill -0 "$EPID" 2>/dev/null; then
    echo "BOOT $B: ENGINE DIED (rc=$RC) - THE FAULT REPRODUCED"
    echo "$B" > "$O/repro-loop.faulted"
    break
  fi
  echo "boot $B: clean (rc=$RC), engine alive"
done
echo "=== LOOP DONE ==="
