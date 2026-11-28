#!/usr/bin/env bash
# b5_boot.sh - boot the W-b5 arm on the TRIAL lane (:8019, trial sockets) with the batch-5 build.
# sep_trial_boot.sh refuses any engine sha but the staged-fix pin, by design; this arm is a
# different binary on purpose, so it has its own boot that asserts the BATCH-5 sha instead.
#   usage: b5_boot.sh KEY CONFIG [K=V ...]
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
mkdir -p "$W/logs" "$W/records/$KEY"
S=run/trial-spill40-supervisor.json
WANT_SHA=1e1a459915e4618a8a28710ed2051f7627d7c20288c7917cf5d65f122c5f692a
say() { echo "[$(date -Is)] $*"; }
[[ -f $CONFIG ]] || { echo "missing config $CONFIG" >&2; exit 2; }
CACHE=$(jq -r '.args as $a | $a[($a|index("--conversation-cache-dir"))+1]' "$CONFIG")
rm -f "$CACHE"/*.sess
say "cache cleared: $CACHE"
{ echo "boot_key=$KEY"; echo "config=$CONFIG"; echo "config_sha256=$(sha256sum "$CONFIG" | cut -d' ' -f1)";
  echo "requested_env=$*"; echo "uptime_since=$(uptime -s)"; echo "kernel=$(uname -r)";
  echo "loadavg=$(cat /proc/loadavg)";
  echo "mem_available_mib=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)";
  echo "gen_before=$(jq -r .generation $S 2>/dev/null || echo none)"; } | tee "$W/logs/boot-$KEY.env"
setsid nohup env \
  STRATA_PROD_BIN=/mnt/srcds/Strata/run/b5-pin-20261128 \
  STRATA_PROD_CONFIG="$CONFIG" \
  STRATA_PROD_WORK=/mnt/srcds/Strata/v0215 \
  STRATA_RAM_BUDGET_MIB=36864 \
  STRATA_PROD_HELPER_SLOTS=4600 STRATA_PROD_HELPER_RESERVE_MIB=0 STRATA_PROD_HELPER_FILL_MIB=7000 \
  "$@" \
  bash "$ROOT/$W/sep-trial-launcher.sh" \
  >> "$W/logs/boot-$KEY.console" 2>&1 < /dev/null &
say "launcher pid $!"
ok=0
for i in $(seq 1 90); do
  if h=$(curl -fsS -m 3 http://127.0.0.1:8019/health 2>/dev/null); then
    say "healthy after ~$((i*10))s on :8019: $(printf '%s' "$h" | head -c 140)"; ok=1; break
  fi
  sleep 10
done
[ "$ok" -eq 1 ] || { say "NOT HEALTHY after 900s; tail:"; tail -30 "$W/logs/boot-$KEY.console"; exit 1; }
EPID=$(jq -r .engine_pid "$S"); HPID=$(jq -r .helper_pid "$S"); HLOG=$(jq -r .helper_log "$S")
GOT=$(sha256sum "/proc/$EPID/exe" | cut -d' ' -f1)
say "engine_pid=$EPID helper_pid=$HPID engine sha256=$GOT"
[ "$GOT" = "$WANT_SHA" ] || { say "REFUSING: engine sha $GOT != the fold build $WANT_SHA"; exit 1; }
{
  echo "=== $KEY identity $(date -Is) ==="
  echo "gen: $(jq -r .generation $S) state: $(jq -r .state $S)"
  echo "engine exe: $(readlink -f /proc/$EPID/exe) sha256: $GOT (want $WANT_SHA)"
  echo "helper sha256: $(sha256sum /proc/$HPID/exe | cut -d' ' -f1)"
  echo "helper log: $HLOG"
  echo "--- knob proof from /proc/$EPID/environ ---"
  for k in STRATA_DECODE_WALL STRATA_STAGE_TRIM STRATA_REFILL_STAGE_ALL STRATA_SESSION_RESTORE_PINNED STRATA_GEN_ANCHOR STRATA_PREFILL_MMQ STRATA_RAM_BUDGET_MIB; do
    echo "  $k: $(tr '\0' '\n' < /proc/$EPID/environ | grep -a -m1 "^$k=" || echo ABSENT)"
  done
} | tee "$W/logs/$KEY-identity.txt"
