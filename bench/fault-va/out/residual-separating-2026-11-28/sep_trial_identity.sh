#!/usr/bin/env bash
# sep_trial_identity.sh KEY CONFIG
# Prove WHAT is serving and WHICH memory path it runs, from the boot's own lines and from
# /proc/<engine>/environ. Writes logs/<KEY>-identity.txt. Refuses nothing; it reports.
#   usage: bash sep_trial_identity.sh <KEY> <CONFIG>
set -u
ROOT=/mnt/srcds/Strata
cd "$ROOT" || exit 1
W=bench/fault-va/out/residual-separating-2026-11-28
KEY="${1:?KEY}"; CONFIG="${2:?CONFIG}"
case "$CONFIG" in /*) ;; *) CONFIG="$ROOT/$CONFIG" ;; esac
S=run/trial-spill40-supervisor.json
EPID=$(jq -r .engine_pid "$S" 2>/dev/null)
HPID=$(jq -r .helper_pid "$S" 2>/dev/null)
HLOG=$(jq -r .helper_log "$S" 2>/dev/null)
ELOG=$(jq -r .log "$CONFIG")
OUT="$W/logs/$KEY-identity.txt"
WANT_ENGINE=20b86c871d07aa7abdc3d68c0cccd8abfcba9b94e56d527fd77abb43dcb182db
WANT_HELPER=9d16742d5f30e9c199989f27643ee434e7aec66407f02e5cec36355109ba57b2
{
  echo "=== $KEY identity $(date -Is) ==="
  echo "gen: $(jq -r .generation "$S") state: $(jq -r .state "$S") engine_pid: $EPID helper_pid: $HPID"
  echo "config: $CONFIG sha256 $(sha256sum "$CONFIG" | cut -d' ' -f1)"
  echo "engine exe: $(readlink -f "/proc/$EPID/exe" 2>/dev/null)"
  echo "engine sha256: $(sha256sum "/proc/$EPID/exe" 2>/dev/null | cut -d' ' -f1) (want $WANT_ENGINE)"
  echo "helper exe: $(readlink -f "/proc/$HPID/exe" 2>/dev/null)"
  echo "helper sha256: $(sha256sum "/proc/$HPID/exe" 2>/dev/null | cut -d' ' -f1) (want $WANT_HELPER)"
  echo "--- memory-path evidence (candidate 3): /proc/$EPID/environ ---"
  U=$(tr '\0' '\n' < "/proc/$EPID/environ" 2>/dev/null | grep -m1 '^HSA_USERPTR_FOR_PAGED_MEM=' || true)
  echo "HSA_USERPTR_FOR_PAGED_MEM: ${U:-ABSENT (the W-window engine env)}"
  echo "HSA_OVERRIDE_GFX_VERSION: $(tr '\0' '\n' < "/proc/$EPID/environ" 2>/dev/null | grep -m1 '^HSA_OVERRIDE_GFX_VERSION=' || echo ABSENT)"
  echo "--- boot slice of $ELOG (from last 'engine started:') ---"
  START=$(grep -an 'engine started:' "$ELOG" 2>/dev/null | tail -1 | cut -d: -f1)
  echo "slice_start_line=${START:-none}"
  [ -n "${START:-}" ] && sed -n "${START},\$p" "$ELOG" | tr -d '\0' | grep -aE \
    'engine started:|native projection matrices|layer split|RAM pool|expert cache auto|pre-filled|eligible|resident experts|pool_bytes|prompt kernels' \
    | head -30
  echo "--- helper identity (reserve / fill) ---"
  grep -aE 'reserve-mib|clamped|filled [0-9]+ slots|fill stopped|device free|second-channel' "$HLOG" 2>/dev/null | tail -10
  echo "--- box context (NOT a gate; operator ruling 2026-11-28: the 11-26 reset is ignored) ---"
  echo "uptime_since=$(uptime -s) gpu_resets_this_boot=$(journalctl -k -b 0 --no-pager 2>/dev/null | grep -c 'GPU reset begin')"
  for c in card2 card3; do
    f=/sys/class/drm/$c/device/power_dpm_force_performance_level
    echo "${c}_dpm=$(cat "$f" 2>/dev/null) mtime=$(stat -c %y "$f" 2>/dev/null) sclk_active=$(grep -m1 '\*' "/sys/class/drm/$c/device/pp_dpm_sclk" 2>/dev/null)"
  done
} 2>&1 | tee "$OUT"
