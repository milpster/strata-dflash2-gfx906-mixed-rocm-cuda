#!/usr/bin/env bash
set -uo pipefail
cd /mnt/srcds/land-nemochonk/merge
EV=${NC_EV:-/mnt/srcds/land-nemochonk/merge/out/nemochonk_window_20261231_w4_decode_timer_and_regime_wave}
TAG=${1:?tag required}
REQ=${2:?request json required}
MAXTIME=${3:-3600}
BOOT=${4:-}
RES="$EV/${TAG}_result.txt"
PIDF=run/nemochonk-probe-8010.pid
LOGL=run/nemochonk-probe-8010.log
PID=""
[ -r "$PIDF" ] && PID=$(tr -dc '0-9' < "$PIDF" | head -c 12)
[ -n "$PID" ] || { echo "no engine pid file at $PIDF" >&2; exit 1; }
: > "$RES"
cp "$REQ" "$EV/${TAG}_request.json"
if [ -n "$BOOT" ]; then
  grep -q "^${TAG} " "$EV/legs_boot.txt" 2>/dev/null || echo "$TAG $BOOT" >> "$EV/legs_boot.txt"
fi
SPID=""
python3 "$EV/run_gpu_sampler.py" "$EV/${TAG}_gpu.csv" "$MAXTIME" 0.5 > "$EV/${TAG}_sampler_stdout.txt" 2>&1 &
SPID=$!
sleep 1
R0=$(awk '/^rchar:/ {print $2}' /proc/$PID/io)
B0=$(awk '/^read_bytes:/ {print $2}' /proc/$PID/io)
W0=$(awk '/^wchar:/ {print $2}' /proc/$PID/io)
M0=$(awk '/^MemAvailable:/ {print int($2/1024)}' /proc/meminfo)
L0=$(stat -c %s "$LOGL" 2>/dev/null || echo 0)
T0=$(date +%s%3N)
echo "leg=$TAG req=$REQ engine_pid=$PID boot=$BOOT" >> "$RES"
echo "client_start=$(date -Iseconds) rchar0=$R0 read_bytes0=$B0 log_off0=$L0" >> "$RES"
curl -sS --max-time "$MAXTIME" -N -H 'Content-Type: application/json' -d @"$REQ" \
  -o "$EV/${TAG}_stream.txt" -w 'http=%{http_code} ttfb_s=%{time_starttransfer} wall_s=%{time_total}\n' \
  http://127.0.0.1:8010/v1/chat/completions >> "$RES" 2> "$EV/${TAG}_curl_err.txt"
RC=$?
T1=$(date +%s%3N)
R1=$(awk '/^rchar:/ {print $2}' /proc/$PID/io)
B1=$(awk '/^read_bytes:/ {print $2}' /proc/$PID/io)
W1=$(awk '/^wchar:/ {print $2}' /proc/$PID/io)
M1=$(awk '/^MemAvailable:/ {print int($2/1024)}' /proc/meminfo)
L1=$(stat -c %s "$LOGL" 2>/dev/null || echo 0)
[ -n "$SPID" ] && kill "$SPID" 2>/dev/null
{
  echo "curl_exit=$RC"
  echo "wall_precise_s=$(awk -v a="$T0" -v b="$T1" 'BEGIN{printf "%.3f", (b-a)/1000.0}')"
  echo "rchar1=$R1 read_bytes1=$B1"
  echo "rchar_delta_b=$((R1-R0)) read_bytes_delta_b=$((B1-B0)) wchar_delta_b=$((W1-W0))"
  echo "memavail_before_mib=$M0 memavail_after_mib=$M1"
  echo "log_off1=$L1"
  echo "client_done=$(date -Iseconds)"
} >> "$RES"
python3 "$EV/slice_stream_stats.py" "$TAG" >> "$EV/${TAG}_summary.txt" 2>&1 || true
python3 "$EV/analyze_leg_w3.py" "$TAG" "$EV" "$EV/${TAG}_engine_slice.log" > "$EV/${TAG}_summary_stdout.txt" 2>&1 || true
cat "$RES"
