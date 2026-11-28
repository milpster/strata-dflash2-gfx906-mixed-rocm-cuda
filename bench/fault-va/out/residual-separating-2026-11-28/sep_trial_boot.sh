#!/usr/bin/env bash
# sep_trial_boot.sh KEY CONFIG [K=V ...]
# Boot ONE arm of the residual-separating window on the TRIAL lane (sockets
# run/trial-spill40.sock and -2, port 8019) through the champion launcher's twin, start the
# 1 Hz clock/power/link sampler on card2+card3, and wait for health. Boot only: the leg is
# sep_trial_leg.sh, the stop is sep_trial_stop.sh (which runs stop-all.sh, the only kill
# logic). Refuses to run beside prod: the launcher itself refuses a listening :8009.
#
# Runbook: bench/fault-va/out/residual-separating-2026-11-28/runbook-2026-11-28.md sec 4.
#   usage: bash sep_trial_boot.sh <KEY> <CONFIG> [STRATA_KEY=VALUE ...]
# The extra KEY=VALUEs are the arm's own env additions (e.g. STRATA_STAGE_TRIM=1); every
# other setting is the champion launcher's, unchanged.
# RETIRED 2026-11-28: this entrypoint booted the engine on :8019, which violates the long-standing
# port rule (the engine serves on :8009 - benchmarks and tests included). The body below is kept
# verbatim as the record of how the residual-separating window was run; it is NOT re-runnable.
# Approved future boots go through the guarded
# bench/fault-va/out/diagnostic-2026-11-28/diag_boot.sh (port 8009, any other port refused).
echo 'RETIRED: this arm booted on :8019 (port-rule violation, 2026-11-28); kept as history. Boot via bench/fault-va/out/diagnostic-2026-11-28/diag_boot.sh on port 8009.' >&2
exit 2
set -u
ROOT=/mnt/srcds/Strata
cd "$ROOT" || exit 1
W=bench/fault-va/out/residual-separating-2026-11-28
KEY="${1:?KEY}"; CONFIG="${2:?CONFIG}"; shift 2
case "$CONFIG" in /*) ;; *) CONFIG="$ROOT/$CONFIG" ;; esac
mkdir -p "$W/logs" "$W/samples" "$W/records/$KEY"
S=run/trial-spill40-supervisor.json
say() { echo "[$(date -Is)] $*"; }

[[ -f $CONFIG ]] || { echo "missing config $CONFIG" >&2; exit 2; }
CACHE=$(jq -r '.args as $a | $a[($a|index("--conversation-cache-dir"))+1]' "$CONFIG")
case "$CACHE" in
  /*) ;;
  *) echo "REFUSING: config has no absolute --conversation-cache-dir (got '$CACHE'); not touching the filesystem" >&2; exit 2 ;;
esac
rm -f "$CACHE"/*.sess
say "cache cleared: $CACHE now $(ls -1 "$CACHE" 2>/dev/null | wc -l) files"

{
  echo "boot_key=$KEY"
  echo "config=$CONFIG"
  echo "config_sha256=$(sha256sum "$CONFIG" | cut -d' ' -f1)"
  echo "requested_env=$*"
  echo "uptime_since=$(uptime -s)"
  echo "kernel=$(uname -r)"
  echo "gpu_resets_this_boot=$(journalctl -k -b 0 --no-pager 2>/dev/null | grep -c 'GPU reset begin')"
  for c in card2 card3; do
    f=/sys/class/drm/$c/device/power_dpm_force_performance_level
    echo "${c}_dpm=$(cat "$f" 2>/dev/null) mtime=$(stat -c %y "$f" 2>/dev/null)"
  done
  echo "loadavg=$(cat /proc/loadavg)"
  echo "mem_available_mib=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)"
  echo "swap_used_mib=$(awk '/SwapTotal/{t=$2}/SwapFree/{f=$2}END{print int((t-f)/1024)}' /proc/meminfo)"
  echo "gen_before=$(jq -r .generation $S 2>/dev/null || echo none)"
} | tee "$W/logs/boot-$KEY.env"

rm -f "run/sep-sampler-$KEY.stop"
setsid nohup "$ROOT/.venv/bin/python" "$W/sep_clk_sampler.py" --interval 1 \
  --out "$W/samples/$KEY.jsonl" --stop-file "run/sep-sampler-$KEY.stop" \
  >> "$W/logs/sampler-$KEY.console" 2>&1 < /dev/null &
SAMPLER_PID=$!
say "clock sampler pid $SAMPLER_PID -> $W/samples/$KEY.jsonl (stop file run/sep-sampler-$KEY.stop)"

setsid nohup env \
  STRATA_PROD_BIN=/mnt/srcds/Strata/run/staged-fix-pin \
  STRATA_PROD_CONFIG="$CONFIG" \
  STRATA_PROD_WORK=/mnt/srcds/Strata/v0215 \
  STRATA_RAM_BUDGET_MIB=36864 \
  STRATA_PROD_HELPER_SLOTS=4600 STRATA_PROD_HELPER_RESERVE_MIB=0 STRATA_PROD_HELPER_FILL_MIB=7000 \
  "$@" \
  bash "$ROOT/$W/sep-trial-launcher.sh" \
  >> "$W/logs/boot-$KEY.console" 2>&1 < /dev/null &
LAUNCHER_PID=$!
say "launcher pid $LAUNCHER_PID (console $W/logs/boot-$KEY.console)"

ok=0
for i in $(seq 1 90); do
  if h=$(curl -fsS -m 3 http://127.0.0.1:8019/health 2>/dev/null); then
    say "healthy after ~$((i*10))s on :8019 (curl exit 0): $(printf '%s' "$h" | head -c 140)"
    ok=1
    break
  fi
  sleep 10
done
if [ "$ok" -ne 1 ]; then
  say "NOT HEALTHY after 900s; console tail:"
  tail -30 "$W/logs/boot-$KEY.console"
  exit 1
fi

EPID=$(jq -r .engine_pid "$S" 2>/dev/null)
HLOG=$(jq -r .helper_log "$S" 2>/dev/null)
say "engine_pid=$EPID helper_log=$HLOG"
echo "sampler_pid=$SAMPLER_PID" >> "$W/logs/boot-$KEY.env"
GOT_SHA=$(sha256sum "/proc/$EPID/exe" 2>/dev/null | cut -d' ' -f1)
WANT_SHA=20b86c871d07aa7abdc3d68c0cccd8abfcba9b94e56d527fd77abb43dcb182db
if [ "$GOT_SHA" != "$WANT_SHA" ]; then
  say "REFUSING: engine sha256 $GOT_SHA != the staged-fix pin $WANT_SHA - this is not the pin"
  say "stop it with: bash $W/sep_trial_stop.sh $KEY"
  exit 1
fi
say "engine sha256 $GOT_SHA = the staged-fix pin"
bash "$ROOT/$W/sep_trial_identity.sh" "$KEY" "$CONFIG"
