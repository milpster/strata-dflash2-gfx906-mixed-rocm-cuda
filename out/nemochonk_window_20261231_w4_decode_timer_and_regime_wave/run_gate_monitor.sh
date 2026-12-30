#!/usr/bin/env bash
set -uo pipefail
cd /mnt/srcds/land-nemochonk/merge
EV=${NC_EV:-/mnt/srcds/land-nemochonk/merge/out/nemochonk_window_20261231_w4_decode_timer_and_regime_wave}
TAG=${1:?tag}
OUT="$EV/${TAG}_monitor.txt"
PIDF=run/nemochonk-probe-8010.pid
FLOOR=${NC_ABORT_FLOOR_MIB:-2048}
PB="$EV/${TAG}_preboot.txt"
pb_val() {
  local k="$1" v=""
  [ -r "$PB" ] && v=$(awk -v k="$k" '$0 ~ "^" k "=" {sub("^" k "=", ""); print; exit}' "$PB" 2>/dev/null)
  printf '%s' "${v:-}"
}
BASE_CARD2=${NC_BASE_CARD2:-$(pb_val card2_kernel_lines_before)}
BASE_CARD2=${BASE_CARD2:-105}
BASE_RESET=${NC_BASE_RESET:-$(pb_val gpu_reset_begin_before)}
BASE_RESET=${BASE_RESET:-0}
echo "baseline_source=preboot card2_lines=$BASE_CARD2 resets=$BASE_RESET" >&2
: > "$OUT"
engine_pid() { [ -r "$PIDF" ] && tr -dc '0-9' < "$PIDF" 2>/dev/null | head -c 12; }
engine_vmswap_kb() {
  local p="$1"
  [ -r "/proc/$p/status" ] || { printf '%s' "-1"; return; }
  awk '/^VmSwap:/ {print $2}' "/proc/$p/status" 2>/dev/null || printf '%s' "-1"
}
scope_dir() {
  local p="$1" cg
  [ -r "/proc/$p/cgroup" ] || { printf '%s' ""; return; }
  cg=$(awk -F: '$1==0 {print $3}' "/proc/$p/cgroup" 2>/dev/null | head -1)
  [ -n "$cg" ] || { printf '%s' ""; return; }
  printf '%s' "/sys/fs/cgroup$cg"
}
cgroup_val() {
  local d="$1" n="$2"
  [ -n "$d" ] && [ -r "$d/$n" ] || { printf '%s' "-1"; return; }
  head -1 "$d/$n" 2>/dev/null || printf '%s' "-1"
}
while true; do
  ts=$(date -Iseconds)
  A=$(awk '/^MemAvailable:/ {print int($2/1024)}' /proc/meminfo)
  SW=$(awk '/^SwapTotal:/ {t=$2} /^SwapFree:/ {f=$2} END {print int((t-f)/1024)}' /proc/meminfo)
  L=$(journalctl -b 0 --no-pager -q -k 2>/dev/null | grep -c '0000:04:00.0')
  R=$(journalctl -b 0 --no-pager -q -k 2>/dev/null | grep -Ec 'gpu reset|ring page0 timeout|Queues reset|device lost from bus')
  H=$(journalctl -b 0 --no-pager -q -k 2>/dev/null | grep -c 'BUG: soft lockup')
  ALIVE=no
  P=$(engine_pid)
  [ -n "$P" ] && kill -0 "$P" 2>/dev/null && ALIVE=yes
  if [ "$ALIVE" = yes ]; then
    VS=$(engine_vmswap_kb "$P")
    SG=$(scope_dir "$P")
    CS=$(cgroup_val "$SG" memory.swap.current)
    CP=$(cgroup_val "$SG" memory.peak)
  else
    VS=-1; SG=""; CS=-1; CP=-1
  fi
  HR=""
  HRLOW=""
  for c in card2 card3; do
    t=$(awk '{printf "%d", $1/1048576}' /sys/class/drm/$c/device/mem_info_vram_total 2>/dev/null || echo -1)
    u=$(awk '{printf "%d", $1/1048576}' /sys/class/drm/$c/device/mem_info_vram_used 2>/dev/null || echo -1)
    HR="$HR $c=$((t-u))"
    [ "$((t-u))" -lt 512 ] && HRLOW="$HRLOW $c"
  done
  printf '%s avail_mib=%s swap_mib=%s swap_box_note=informational card2_lines=%s resets=%s lockups=%s engine=%s headroom:%s eng_vmswap_kb=%s scope_swap_bytes=%s scope_peak_bytes=%s scope=%s\n' \
    "$ts" "$A" "$SW" "$L" "$R" "$H" "$ALIVE" "$HR" "$VS" "$CS" "$CP" "${SG:--}" >> "$OUT"
  case "$VS" in ''|*[!0-9]*) VS_READ=-1 ;; *) VS_READ="$VS" ;; esac
  if [ "$ALIVE" = yes ] && [ "$VS_READ" -gt 0 ]; then echo "ABORT ENGINE_SWAP vmswap_kb=$VS_READ at $ts" >> "$OUT"; break; fi
  case "$CS" in ''|*[!0-9]*) CS_READ=-1 ;; *) CS_READ="$CS" ;; esac
  if [ "$ALIVE" = yes ] && [ "$CS_READ" -gt 0 ]; then echo "ABORT SCOPE_SWAP swap_bytes=$CS_READ at $ts" >> "$OUT"; break; fi
  if [ "$A" -lt "$FLOOR" ]; then echo "ABORT W4_FLOOR avail=$A at $ts" >> "$OUT"; break; fi
  if [ "$L" -ne "$BASE_CARD2" ]; then echo "ABORT NEW_CARD2_LINES lines=$L base=$BASE_CARD2 at $ts" >> "$OUT"; break; fi
  if [ "$R" -ne "$BASE_RESET" ]; then echo "ABORT NEW_RESET resets=$R base=$BASE_RESET at $ts" >> "$OUT"; break; fi
  if [ "$H" -ne 0 ]; then echo "ABORT SOFT_LOCKUP at $ts" >> "$OUT"; break; fi
  if [ -n "$HRLOW" ]; then echo "ABORT HEADROOM_LOW$HRLOW at $ts" >> "$OUT"; break; fi
  if [ "$ALIVE" = no ]; then echo "ENGINE_NOT_RUNNING at $ts" >> "$OUT"; break; fi
  sleep 10
done
