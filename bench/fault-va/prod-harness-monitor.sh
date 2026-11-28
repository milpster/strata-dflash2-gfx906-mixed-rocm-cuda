#!/usr/bin/env bash
# prod-harness-monitor.sh - prod-attached stability/perf monitor assembled from the box's
# EXISTING harness pieces. Read-only on prod: it tails prod's engine stderr log, reads /proc
# and amdgpu sysfs, counts kernel faults, and sends the same light request stream the interim
# monitor sent (operator ordered prod kept busy). No boots, no signals to the engine, the
# supervisor or the helper; no writes outside its own out/ paths.
#
# Reused, not reinvented (paths are the harness's own):
#   bench/fault-va/engine_pid.sh                      engine pid by argv, never pgrep -f
#   bench/ab-v0210/rpcprof/trial-managed-sampler.sh   /proc/meminfo + /proc/<pid>/status + smaps_rollup,
#                                                     5 s cadence (that sampler's own default)
#   bench/ab-v0210/rpcprof/ab9_driver.py MemSampler   per-card VRAM via /sys/class/drm/card*/device/
#                                                     mem_info_vram_used + nvidia-smi (card2/card3 are the
#                                                     Radeon VIIs, card4 the iGPU, nvidia0 the 3080)
#   bench/fault-va/tg_ab.sh:531 JUDGE_RE              the "strata serve: prompt ..." judge line
#   bench/fault-va/prod_soak.sh:499                   amdgpu fault/reset counter via journalctl -k
#   bench/fault-va/maps_sampler.sh                    fault-VA resolution snapshots (maps/rollup/huge)
#   bench/fault-va/monitor-prod-20261128.sh           request shape (256 max_tokens, unique round tag,
#                                                     python3 usage parse) - the interim monitor
#
# Lanes, all appending to the one log, tagged:
#   [req]     one light generation per round (default 45 s)
#   [judge]   every engine judge line as served: prompt/reused, read ms + pp tok/s, generated,
#             gen ms + tg tok/s, then the helper/checkpoint counters that follow it
#   [eng]     slow read context, "below 512 MiB" VRAM advisories, conversation-cache park lines
#   [sampler] every 5 s: MemAvailable, MemFree, swap used, engine pid/rss/vmlck, per-card VRAM
#   [fault]   amdgpu "no-retry page fault"/"GPU reset begin" count deltas -> PROD-FAULT marker
#   [alert]   PROD-DOWN when :8009 stops listening or the engine pid disappears
#   [hb]      heartbeat per round: health, avail, swap, VRAM, engine pid, fault count
# Side files: ...-samples.csv (machine-readable sampler), ...-maps/ (fault-VA resolution).
#
# Stop:     touch /mnt/srcds/Strata/run/prod-harness-monitor.stop
# Selftest: SELFTEST=1 bench/fault-va/prod-harness-monitor.sh
set -u

ROOT=/mnt/srcds/Strata
cd "$ROOT" || exit 1
OUTBASE=${PHM_OUTBASE:-$ROOT/bench/fault-va/out/prod-harness-monitor-20261128}
OUT=$OUTBASE.log
SAMPLES=$OUTBASE-samples.csv
MAPSDIR=$OUTBASE-maps
STOP=$ROOT/run/prod-harness-monitor.stop
ENGINE_LOG=$ROOT/logs/engine-prod-staged-fix.log
PIDHELPER=$ROOT/bench/fault-va/engine_pid.sh
MAPSAMPLER=$ROOT/bench/fault-va/maps_sampler.sh
STDERRPATH=$ROOT/bench/fault-va/engine_stderr_path.sh
AWKFILE=$ROOT/bench/fault-va/prod-harness-judge.awk
URL=http://127.0.0.1:8009/v1/chat/completions
HEALTH=http://127.0.0.1:8009/health
MODEL=swift-1.5-ud-iq3xxs-managed
REQ_INTERVAL=45
SAMPLE_INTERVAL=5
MAPS_INTERVAL=60
MAPS_KEEP=120
MAXTOK=256
SLOW_REQ_MS=240000
SELFTEST=${SELFTEST:-0}

mkdir -p "$(dirname "$OUT")" "$MAPSDIR" 2>/dev/null
# Every line carries the same timestamp shape as the gawk stream lane (+0100, not +01:00),
# so one grep over the log sees a single time column.
TSFMT=+%Y-%m-%dT%H:%M:%S%z
say() { printf '%s %s\n' "$(date $TSFMT)" "$*" >>"$OUT"; }
sayx() { printf '%s %s\n' "$(date $TSFMT)" "$*"; }
engine_pid() { bash "$PIDHELPER" 2>/dev/null || true; }

LAST_PID=none; LAST_RSS=0; LAST_LOCK=0; LAST_ANON=0; LAST_VRAM=""; NV=""; TICK=0; FAULTS=0; BASE_TS=0

# ---------------------------------------------------------------- per-card VRAM (ab9 MemSampler)
vram_csv() {
  local c p v out="" sep=""
  for c in 2 3 4; do
    p=/sys/class/drm/card$c/device/mem_info_vram_used
    v="?"
    if [ -r "$p" ]; then v=$(( $(cat "$p" 2>/dev/null || echo 0) / 1048576 )); fi
    out=$out$sep$v; sep=","
  done
  if [ $(( TICK % 6 )) -eq 0 ]; then
    NV=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' ')
  fi
  printf '%s,%s' "$out" "$NV"
}

meminfo3() {
  awk '/^MemAvailable:/{a=int($2/1024)} /^MemFree:/{f=int($2/1024)} /^SwapTotal:/{st=int($2/1024)} /^SwapFree:/{sf=int($2/1024)} END{print a, f, st-sf}' /proc/meminfo
}

# ------------------------------------------- [sampler] lane (5 s): host + engine + VRAM
# ONE lane, not two: a background lane runs in its own subshell, so variables set in a second
# lane are invisible to the first (that bit the first draft: [sampler] lines read engine=none
# while the engine was up). Everything this lane needs is therefore read inside it.
lane_sample() {
  echo 'ts,mem_avail_mib,mem_free_mib,swap_used_mib,engine_pid,rss_mib,vmlck_mib,anon_mib,card2_mib,card3_mib,card4_mib,nvidia0_mib' >"$SAMPLES"
  local seen=none tick=0
  while :; do
    local pid rss=0 lock=0 anon=0 avail free swapused vram
    pid=$(engine_pid)
    if [ -n "$pid" ] && [ -r "/proc/$pid/status" ]; then
      read -r lock rss < <(awk '/^VmLck:/{l=int($2/1024)} /^VmRSS:/{r=int($2/1024)} END{print l, r}' "/proc/$pid/status")
      anon=$(awk '/^Anonymous:/{print int($2/1024)}' "/proc/$pid/smaps_rollup" 2>/dev/null || echo 0)
      if [ "$seen" != "$pid" ]; then
        [ "$seen" != none ] && say "[alert] ENGINE-PID-CHANGE old=$seen new=$pid (respawn or boot)"
        say "[engine] attached pid=$pid exe=$(readlink /proc/$pid/exe 2>/dev/null) rss=$rss MiB vmlck=$lock MiB"
      fi
      # VmHWM is NOT reset (ab9 resets it per leg); prod's counter is left alone.
      seen=$pid
    else
      if [ "$seen" != none ]; then
        say "[alert] ENGINE-PID-GONE was=$seen (no --serve --gpu engine in ps)"
        [ "$(ss -ltn 2>/dev/null | grep -c ':8009')" = 0 ] && say "[alert] PROD-DOWN :8009 has no listener at the same tick"
      fi
      pid=none; seen=none; rss=0; lock=0; anon=0
    fi
    tick=$(( tick + 1 ))
    TICK=$tick
    vram=$(vram_csv)
    read -r avail free swapused < <(meminfo3)
    echo "$(date +%s),$avail,$free,$swapused,$pid,$rss,$lock,$anon,$vram" >>"$SAMPLES"
    say "[sampler] avail=$avail MiB free=$free MiB swap_used=$swapused MiB engine=$pid rss=$rss MiB vmlck=$lock MiB anon=$anon MiB vram=$vram"
    sleep "$SAMPLE_INTERVAL"
  done
}

# ---------------------------------------------------------------- [judge]/[eng] stream lane
# The file that carries the serve lines changes with the launcher (staged-fix launcher:
# logs/engine-prod-staged-fix.log; launch-prod-ud-iq3xxs-dflash-w4-q4_0-mixed.sh:
# logs/engine-prod-port0218.log), so the path is resolved from the supervisor state by
# bench/fault-va/engine_stderr_path.sh and re-checked every 10 s. On a change the whole follower
# (tail, tr, gawk) is replaced as one process group, so no second follower is left behind.
# The gawk program is bench/fault-va/prod-harness-judge.awk; its field order is tg_ab.sh:531's
# JUDGE_RE, with [char] classes where the engine's text has literal parens and plus.
lane_engine_log() {
  local cur="" tpid=""
  while :; do
    local want
    want=$(bash "$STDERRPATH")
    if [ -n "$want" ] && [ "$want" != "$cur" ]; then
      if [ -n "$tpid" ]; then kill -TERM -"$tpid" 2>/dev/null; fi
      cur=$want
      say "[eng] following $cur"
      setsid bash -c 'tail -F -n 0 "$1" 2>/dev/null | tr -d "\000" | gawk -f "$2" >>"$3"' _ "$cur" "$AWKFILE" "$OUT" &
      tpid=$!
    elif [ -n "$tpid" ] && ! kill -0 "$tpid" 2>/dev/null; then
      cur=""
    fi
    sleep 10
  done
}

# ---------------------------------------------------------------- [maps] lane (fault-VA resolution)
lane_maps() {
  while :; do
    local pid
    pid=$(engine_pid)
    if [ -n "$pid" ]; then
      bash "$MAPSAMPLER" "$pid" "$MAPSDIR" "$MAPS_INTERVAL" "$MAPS_KEEP" >/dev/null 2>&1
      say "[maps] sampler for pid $pid exited (pid gone); re-attaching to the next engine"
    else
      sleep "$MAPS_INTERVAL"
    fi
  done
}

# ------------------------------------------------------------------ is prod the one serving?
# A window lane boots its own engine on :8009 and stops the prod supervisor while it measures.
# The supervisor state file says which: state=attached with a live engine and the server pid on
# :8009 is prod; anything else means another lane owns the port, and this monitor must not add a
# request to its legs. Read-only: python reads the json, kill -0 the pids, ss for the listener.
prod_attached() {
  python3 - <<'PY' 2>/dev/null
import json, os, subprocess, sys
try:
    d = json.load(open("run/prod-swift15-f16kv-mixed-supervisor.json"))
except Exception:
    sys.exit(1)
if d.get("state") != "attached":
    sys.exit(1)
for k in ("engine_pid", "server_pid"):
    pid = d.get(k)
    if not isinstance(pid, int) or not os.path.exists("/proc/%d" % pid):
        sys.exit(1)
out = subprocess.run(["ss", "-ltnp"], capture_output=True, text=True).stdout
if "pid=%d" % d["server_pid"] not in out:
    sys.exit(1)
print("attached")
PY
}

# ---------------------------------------------------------------- [req] lane (keeps prod busy)
round=0
OWNER=none
one_request() {
  local t0 t1 wall r pt ptok ctok fin
  round=$((round+1))
  if [ -z "$(prod_attached)" ]; then
    if [ "$OWNER" != none ]; then say "[req] round=$round skipped: prod supervisor is not attached - another lane owns :8009 (window); no request sent"; OWNER=none; fi
    return 0
  fi
  if [ "$OWNER" != prod ]; then say "[req] round=$round prod is attached again: request stream resumes"; OWNER=prod; fi
  t0=$(date +%s%3N)
  r=$(curl -s -m 300 "$URL" -H 'Content-Type: application/json' -d '{"model":"'$MODEL'","max_tokens":'$MAXTOK',"messages":[{"role":"user","content":"Monitor ping round '$round'. Write one short technical paragraph about the AMD Radeon VII gfx906 GPU and then stop."}]}')
  t1=$(date +%s%3N)
  wall=$((t1-t0))
  pt=$(printf '%s' "$r" | python3 -c 'import sys,json
try:
 d=json.load(sys.stdin); u=d.get("usage") or {}
 c=(d.get("choices") or [{}])[0]
 print(u.get("prompt_tokens",""), u.get("completion_tokens",""), c.get("finish_reason",""))
except Exception:
 print("","","err")' 2>/dev/null)
  ptok=$(echo "$pt" | awk '{print $1}'); ctok=$(echo "$pt" | awk '{print $2}'); fin=$(echo "$pt" | awk '{print $3}')
  if [ -z "$ctok" ] || [ "$ctok" = "err" ] || [ "$fin" = "err" ]; then
    say "[req] round=$round REQUEST-FAILED wall=$wall ms listeners=$(ss -ltn 2>/dev/null | grep -c ':8009') resp=$(printf '%s' "$r" | head -c 100 | tr '\n' ' ')"
    if [ "$(ss -ltn 2>/dev/null | grep -c ':8009')" = 0 ]; then say "[alert] PROD-DOWN round=$round :8009 has no listener"; fi
  else
    say "[req] round=$round ok wall=$wall ms prompt=$ptok completion=$ctok finish=$fin wall_tps=$(python3 -c "print(round($ctok*1000.0/max($wall,1),1))") (wall-inclusive; the engine's own rate is in [judge])"
    if [ "$wall" -gt "$SLOW_REQ_MS" ]; then say "[alert] SLOW-REQ round=$round wall=$wall ms over $SLOW_REQ_MS ms"; fi
  fi
}

fault_check() {
  local now
  now=$(journalctl -k --since "@$BASE_TS" --no-pager 2>/dev/null | grep -cE 'no-retry page fault|GPU reset begin' || true)
  now=${now:-0}
  if [ "$now" -gt "$FAULTS" ]; then
    say "[fault] PROD-FAULT count=$now (was $FAULTS since monitor start); dmesg tail:"
    journalctl -k --since "@$BASE_TS" --no-pager 2>/dev/null | grep -E 'amdgpu|GPU reset|no-retry' | tail -6 | sed 's/^/    /' >>"$OUT"
  fi
  FAULTS=$now
}

heartbeat() {
  local h avail free swapused vram
  h=$(curl -s -m 5 "$HEALTH" 2>/dev/null | head -c 60)
  read -r avail free swapused < <(meminfo3)
  vram=$(vram_csv)
  TICK=$(( TICK + 1 ))
  say "[hb] round=$round health=$h engine=$(engine_pid || echo none) avail=$avail MiB swap_used=$swapused MiB vram(card2,card3,card4,nvidia0)=$vram amdgpu_faults_since_start=$FAULTS"
}

cleanup() {
  say "[monitor] stop requested: stopping lanes"
  kill $(jobs -p) 2>/dev/null
  wait 2>/dev/null
  say "[monitor] monitor stopped (pid $$)"
  exit 0
}

BASE_TS=$(date +%s)
say "[monitor] prod-harness-monitor start pid=$$ req_interval=$REQ_INTERVAL s sample_interval=$SAMPLE_INTERVAL s maps_interval=$MAPS_INTERVAL s max_tokens=$MAXTOK serve_log=$(bash "$STDERRPATH" || echo none) samples=$SAMPLES maps=$MAPSDIR"

if [ "$SELFTEST" = 1 ]; then
  LAST_PID=$(engine_pid); sayx "selftest: engine pid=$LAST_PID"
  echo 'ts,mem_avail_mib,mem_free_mib,swap_used_mib,engine_pid,rss_mib,vmlck_mib,anon_mib,card2_mib,card3_mib,card4_mib,nvidia0_mib' >"$SAMPLES"
  LAST_VRAM=$(vram_csv)
  avail=0; free=0; swapused=0
  read -r avail free swapused < <(meminfo3)
  echo "$(date +%s),$avail,$free,$swapused,$LAST_PID,0,0,0,$LAST_VRAM" >>"$SAMPLES"
  sayx "selftest: sample ok avail=$avail MiB swap_used=$swapused MiB vram=$LAST_VRAM"
  sayx "selftest: request ->"
  one_request; tail -2 "$OUT"
  sayx "selftest done"
  exit 0
fi

trap cleanup TERM INT
lane_sample & lane_engine_log & lane_maps &
sleep 2

while :; do
  if [ -f "$STOP" ]; then say "[monitor] stop file seen ($STOP)"; cleanup; fi
  one_request
  fault_check
  heartbeat
  if [ -f "$STOP" ]; then say "[monitor] stop file seen ($STOP)"; cleanup; fi
  sleep "$REQ_INTERVAL"
done
