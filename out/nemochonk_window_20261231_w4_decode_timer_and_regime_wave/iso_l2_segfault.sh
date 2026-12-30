#!/usr/bin/env bash
set -uo pipefail
cd /mnt/srcds/land-nemochonk/merge
EV=/mnt/srcds/land-nemochonk/merge/out/nemochonk_window_20261231_w4_decode_timer_and_regime_wave
source "$EV/w3_env.sh"
BIN=$W3
OUT=$EV/isolation_l2_segfault.txt
: > "$OUT"
run_once() {
  local name=$1
  shift
  if [ -r run/nemochonk-probe-8010.pid ]; then
    P=$(tr -dc 0-9 < run/nemochonk-probe-8010.pid | head -c 12)
    [ -n "$P" ] && kill -0 "$P" 2>/dev/null && { echo "$name SKIP engine_running" >> "$OUT"; return; }
  fi
  local log=$EV/iso_$name.log
  env "$@" setsid nohup bash -c 'printf %s "$$" > run/nemochonk-probe-8010.pid; exec "$@"' _ \
    systemd-run --user --scope -p MemoryMax=22G -p MemoryMin=22G -p MemorySwapMax=0G \
      taskset -c 0-2,4-7 "$BIN" --model /mnt/srcds/ai/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL \
      --gpus 2 --gpu-ids 0,1 --port 8010 --host 127.0.0.1 --ctx "${ISO_CTX:-262144}" --cpu-threads 7 --promote 3 \
      --vram-reserve-gb 1.0 --host-total-gb "${ISO_HOSTTOTAL:-20}" --host-experts-gb 22 --chunk 8192 > "$log" 2>&1 &
  local t0=$SECONDS ready=0
  while [ $((SECONDS-t0)) -lt 120 ]; do
    if grep -q 'server listening on\|^READY ' "$log" 2>/dev/null; then ready=1; break; fi
    if grep -q 'Host expert budget' "$log" 2>/dev/null; then ready=1; break; fi
    [ -r run/nemochonk-probe-8010.pid ] || sleep 1
    sleep 2
  done
  sleep 3
  local budget=$(grep -c 'Host expert budget' "$log" 2>/dev/null || echo 0)
  echo "$name ready=$ready budget_lines=$budget" >> "$OUT"
  if [ "$ready" = 1 ] && [ "$budget" -ge 1 ]; then
    P=$(tr -dc 0-9 < run/nemochonk-probe-8010.pid | head -c 12)
    echo "$name holding_pid=$P" >> "$OUT"
    return 0
  fi
  tail -3 "$log" | tr -d '\0' | sed "s/^/$name LOG: /" >> "$OUT"
  return 1
}
stop_iso() {
  P=$(tr -dc 0-9 < run/nemochonk-probe-8010.pid 2>/dev/null | head -c 12)
  if [ -n "$P" ] && kill -0 "$P" 2>/dev/null; then kill -TERM "$P"; sleep 6; fi
  if [ -n "$P" ] && kill -0 "$P" 2>/dev/null; then kill -KILL "$P"; sleep 2; fi
  rm -f run/nemochonk-probe-8010.pid
  sleep 4
}
run_once l2_plus_chunk STRATA_NC_STREAM_STATS=2
stop_iso
run_once l2_plus_chunk_512 STRATA_NC_STREAM_STATS=2
stop_iso
run_once l2_no_extra STRATA_NC_STREAM_STATS=2
stop_iso
cat "$OUT"
