#!/usr/bin/env bash
set -uo pipefail
cd /mnt/srcds/land-nemochonk/merge
EV=${NC_EV:-/mnt/srcds/land-nemochonk/merge/out/nemochonk_window_20261231_w4_decode_timer_and_regime_wave}
LIBP=/home/srcds/rocm-gfx906-xnack/lib:/opt/rocm-6.1.0/lib
DENSE=tools/hip/build-nc-dense-gfx906/nc_dense_gfx906
DRIVE=out/nemochonk_io_investigation_20261229/idle_disk_read_scaling.py
REPACK=out/nemochonk_io_investigation_20261229/mxfp4_repack_bench
RC=0
say() { printf '%s\n' "$*"; }

AV=$(awk '/^MemAvailable:/ {print int($2/1024)}' /proc/meminfo)
C2=$(awk '{printf "%d", $1/1048576}' /sys/class/drm/card2/device/mem_info_vram_used)
C3=$(awk '{printf "%d", $1/1048576}' /sys/class/drm/card3/device/mem_info_vram_used)
{
  echo "engine_free_slot_start=$(date -Iseconds)"
  echo "memavailable_mib=$AV expect_ge_8192"
  echo "card2_used_mib=$C2 expect_lt_1024"
  echo "card3_used_mib=$C3 expect_lt_1024"
  echo "engine_pid_file=$(cat run/nemochonk-probe-8010.pid 2>/dev/null || echo none)"
} > "$EV/engine_free_slot_preflight.txt"
cat "$EV/engine_free_slot_preflight.txt"
[ "$AV" -ge 8192 ] || { say "refusing: MemAvailable $AV MiB < 8192"; exit 1; }
[ "$C2" -lt 1024 ] || { say "refusing: card2 holds $C2 MiB"; exit 1; }
[ "$C3" -lt 1024 ] || { say "refusing: card3 holds $C3 MiB"; exit 1; }
if [ -r run/nemochonk-probe-8010.pid ]; then
  EP=$(tr -dc '0-9' < run/nemochonk-probe-8010.pid | head -c 12)
  if [ -n "$EP" ] && [ -d "/proc/$EP" ]; then
    say "refusing: an engine is still running as pid $EP; stop it with run_stop.sh first"
    exit 1
  fi
fi

say "--- step a: idle disk read scaling (1,2,4,8 threads, DONTNEED between legs)"
python3 "$DRIVE" > "$EV/engine_free_disk_scaling_stdout.txt" 2>&1
DRC=$?
say "drive_exit=$DRC"
tail -6 "$EV/engine_free_disk_scaling_stdout.txt"
[ "$DRC" -eq 0 ] || RC=1

say "--- step b: mxfp4 repack bench (prebuilt, no rebuild)"
"$REPACK" > "$EV/engine_free_repack_stdout.txt" 2>&1
RRC=$?
say "repack_exit=$RRC"
cat "$EV/engine_free_repack_stdout.txt"
[ "$RRC" -eq 0 ] || RC=1

export LD_LIBRARY_PATH="$LIBP"
export HSA_OVERRIDE_GFX_VERSION=9.0.6
unset CUDA_VISIBLE_DEVICES

CHECK0=1
CHECK1=1
say "--- step c: dense kernel --check, device 0"
HIP_VISIBLE_DEVICES=0 "$DENSE" --check --json "$EV/engine_free_dense_check_dev0.json" \
  > "$EV/engine_free_dense_check_dev0_stdout.txt" 2>&1
C0=$?
say "dense_check_dev0_exit=$C0"
tail -12 "$EV/engine_free_dense_check_dev0_stdout.txt"
[ "$C0" -eq 0 ] || { CHECK0=0; RC=1; }

say "--- step c: dense kernel --check, device 1"
HIP_VISIBLE_DEVICES=1 "$DENSE" --check --json "$EV/engine_free_dense_check_dev1.json" \
  > "$EV/engine_free_dense_check_dev1_stdout.txt" 2>&1
C1=$?
say "dense_check_dev1_exit=$C1"
tail -12 "$EV/engine_free_dense_check_dev1_stdout.txt"
[ "$C1" -eq 0 ] || { CHECK1=0; RC=1; }

if [ "$CHECK0" -eq 1 ]; then
  say "--- step c: dense kernel --compare, device 0 (only after its own --check PASS)"
  HIP_VISIBLE_DEVICES=0 "$DENSE" --compare --json "$EV/engine_free_dense_compare_dev0.json" \
    > "$EV/engine_free_dense_compare_dev0_stdout.txt" 2>&1
  say "dense_compare_dev0_exit=$?"
  tail -8 "$EV/engine_free_dense_compare_dev0_stdout.txt"
else
  say "dense_compare_dev0=SKIPPED its --check did not pass"
fi

if [ "$CHECK1" -eq 1 ]; then
  say "--- step c: dense kernel --compare, device 1"
  HIP_VISIBLE_DEVICES=1 "$DENSE" --compare --json "$EV/engine_free_dense_compare_dev1.json" \
    > "$EV/engine_free_dense_compare_dev1_stdout.txt" 2>&1
  say "dense_compare_dev1_exit=$?"
  tail -8 "$EV/engine_free_dense_compare_dev1_stdout.txt"
else
  say "dense_compare_dev1=SKIPPED its --check did not pass"
fi

if [ "$CHECK0" -eq 1 ]; then
  say "--- step d: dense kernel --guard, device 0"
  HIP_VISIBLE_DEVICES=0 "$DENSE" --guard --json "$EV/engine_free_dense_guard_dev0.json" \
    > "$EV/engine_free_dense_guard_dev0_stdout.txt" 2>&1
  say "dense_guard_dev0_exit=$?"
  tail -8 "$EV/engine_free_dense_guard_dev0_stdout.txt"
  say "--- step d: dense kernel --chain, device 0"
  HIP_VISIBLE_DEVICES=0 "$DENSE" --chain --json "$EV/engine_free_dense_chain_dev0.json" \
    > "$EV/engine_free_dense_chain_dev0_stdout.txt" 2>&1
  say "dense_chain_dev0_exit=$?"
  tail -8 "$EV/engine_free_dense_chain_dev0_stdout.txt"
else
  say "dense_guard_chain=SKIPPED device 0 did not pass --check"
fi

say "--- step e: rocBLAS f16 HHS shape pick, offline (no GPU, no engine)"
python3 "$EV/nc_hhs_shape_pick_w3.py" > "$EV/engine_free_hhs_pick_stdout.txt" 2>&1
HRC=$?
say "hhs_pick_exit=$HRC"
cat "$EV/engine_free_hhs_pick_stdout.txt"
[ "$HRC" -eq 0 ] || RC=1

say "engine_free_slot_result=$([ $RC -eq 0 ] && echo PASS || echo FAIL)"
echo "engine_free_slot_result=$([ $RC -eq 0 ] && echo PASS || echo FAIL) at=$(date -Iseconds)" >> "$EV/engine_free_slot_preflight.txt"
exit $RC