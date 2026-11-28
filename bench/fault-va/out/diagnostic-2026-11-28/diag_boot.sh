#!/usr/bin/env bash
# diag_boot.sh KEY CONFIG BIN_DIR WANT_SHA [K=V ...] - boot one diagnostic arm through the
# champion launcher's twin (trial sockets run/trial-spill40.sock/-2), start the 1 Hz clock
# sampler, wait for health, and assert the engine sha.
# PORT RULE (long-standing operator rule; benchmarks and tests included): the engine serves on
# :8009. ${STRATA_PORT} defaults to 8009; any other value is refused before the cache is
# cleared or anything is spawned. Boot only; stop is diag_stop.sh.
set -u
ROOT=/mnt/srcds/Strata
cd "$ROOT" || exit 1
W=bench/fault-va/out/diagnostic-2026-11-28
SEP=bench/fault-va/out/residual-separating-2026-11-28
KEY="${1:?KEY}"; CONFIG="${2:?CONFIG}"; BIN="${3:?BIN_DIR}"; WANT="${4:?WANT_SHA}"; shift 4
case "$CONFIG" in /*) ;; *) CONFIG="$ROOT/$CONFIG" ;; esac
# CANONICAL PORT GUARD - before mkdir, the cache clear, the sampler and the launcher.
PORT=${STRATA_PORT:-8009}
[[ $PORT == 8009 ]] || { echo "REFUSING: the engine serves on port 8009 only (long-standing operator rule, benchmarks included); got STRATA_PORT=$PORT" >&2; exit 2; }
export STRATA_PORT="$PORT"
mkdir -p "$W/logs" "$W/samples" "$W/records/$KEY"
S=run/trial-spill40-supervisor.json
say(){ echo "[$(date -Is)] $*"; }
[[ -f $CONFIG ]] || { echo "missing config $CONFIG" >&2; exit 2; }
CACHE=$(jq -r '.args as $a | $a[($a|index("--conversation-cache-dir"))+1]' "$CONFIG")
rm -f "$CACHE"/*.sess
say "cache cleared: $CACHE"
{ echo "boot_key=$KEY"; echo "config=$CONFIG"; echo "config_sha256=$(sha256sum "$CONFIG" | cut -d' ' -f1)";
  echo "bin=$BIN want_sha=$WANT"; echo "requested_env=$*"; echo "uptime_since=$(uptime -s)"; echo "kernel=$(uname -r)";
  for c in card2 card3; do echo "${c}_dpm=$(cat /sys/class/drm/$c/device/power_dpm_force_performance_level) sclk_active=$(grep -m1 '[*]' /sys/class/drm/$c/device/pp_dpm_sclk)"; done
  echo "loadavg=$(cat /proc/loadavg)"; echo "mem_available_mib=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)";
  echo "gen_before=$(jq -r .generation $S 2>/dev/null || echo none)"; } | tee "$W/logs/boot-$KEY.env"
rm -f "run/diag-sampler-$KEY.stop"
setsid nohup "$ROOT/.venv/bin/python" "$ROOT/$SEP/sep_clk_sampler.py" --interval 1 \
  --out "$W/samples/$KEY.jsonl" --stop-file "run/diag-sampler-$KEY.stop" \
  >> "$W/logs/sampler-$KEY.console" 2>&1 < /dev/null &
say "sampler pid $! -> $W/samples/$KEY.jsonl"
setsid nohup env \
  STRATA_PROD_BIN="$BIN" \
  STRATA_PROD_CONFIG="$CONFIG" \
  STRATA_PROD_WORK=/mnt/srcds/Strata/v0215 \
  STRATA_RAM_BUDGET_MIB=36864 \
  STRATA_PROD_HELPER_SLOTS=4600 STRATA_PROD_HELPER_RESERVE_MIB=0 STRATA_PROD_HELPER_FILL_MIB="${DIAG_FILL_MIB:-7500}" \
  "$@" \
  bash "$ROOT/$SEP/sep-trial-launcher.sh" \
  >> "$W/logs/boot-$KEY.console" 2>&1 < /dev/null &
say "launcher pid $!"
ok=0
for i in $(seq 1 90); do
  if h=$(curl -fsS -m 3 "http://127.0.0.1:$PORT/health" 2>/dev/null); then
    say "healthy after ~$((i*10))s on :$PORT: $(printf '%s' "$h" | head -c 140)"; ok=1; break
  fi
  sleep 10
done
[ "$ok" -eq 1 ] || { say "NOT HEALTHY after 900s; tail:"; tail -30 "$W/logs/boot-$KEY.console"; exit 1; }
EPID=$(jq -r .engine_pid "$S"); HPID=$(jq -r .helper_pid "$S"); HLOG=$(jq -r .helper_log "$S")
GOT=$(sha256sum "/proc/$EPID/exe" | cut -d' ' -f1)
say "engine_pid=$EPID helper_pid=$HPID engine sha256=$GOT"
[ "$GOT" = "$WANT" ] || { say "REFUSING: engine sha $GOT != $WANT"; exit 1; }
{ echo "=== $KEY identity $(date -Is) ==="
  echo "gen: $(jq -r .generation $S) state: $(jq -r .state $S)"
  echo "engine exe: $(readlink -f /proc/$EPID/exe) sha256: $GOT (want $WANT)"
  echo "helper sha256: $(sha256sum /proc/$HPID/exe | cut -d' ' -f1)"
  echo "helper log: $HLOG"
  echo "--- knob proof from /proc/$EPID/environ ---"
  for kv in "$@"; do k="${kv%%=*}"; echo "  $k: $(tr '\0' '\n' < /proc/$EPID/environ | grep -a -m1 "^$k=" || echo ABSENT)"; done
  echo "--- helper fill lines ---"
  tr -d '\0' < "$HLOG" | grep -aE 'fill preflight|filled [0-9]+ slots|fill stopped' | tail -3
} | tee "$W/logs/$KEY-identity.txt"
