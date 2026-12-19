#!/usr/bin/env bash
# diag_boot.sh [--dry-run] KEY CONFIG BIN_DIR WANT_SHA [K=V ...] - boot one diagnostic arm through
# the champion launcher's twin (trial sockets run/trial-spill40.sock/-2), start the 1 Hz clock
# sampler, wait for health, and assert the engine sha.
#
# ARGV RULE (learned the hard way, 2026-11-29 01:55): every token is classified BEFORE any side
# effect, and an unrecognised one is refused. A flag is only a flag if this file names it; a
# positional is only a positional in its own slot; after the fourth positional every token MUST be
# KEY=VALUE. On 2026-11-29 a --dry-run token this file did not understand fell through to the
# launcher's env list and a real boot started during a GPU hold: a token the harness does not know
# is a mistake by the caller, never an env assignment. --dry-run now exists and does what that
# caller wanted: it prints the resolved tuple and exits before mkdir, the cache clear, the sampler
# and the launcher.
#
# PORT RULE (long-standing operator rule; benchmarks and tests included): the engine serves on
# :8009. ${STRATA_PORT} defaults to 8009; any other value is refused before the cache is
# cleared or anything is spawned. Boot only; stop is diag_stop.sh.
#
# PAIR RULE (measured 2026-12-03 03:13-03:44, xmda-fault-recurrence-2026-12-03.md 3.3): a diag
# boot is a PAIR - engine from <bin>/rpcw-hip/strata and expert helper from
# <bin>/rpcw-cuda/strata-expert-helper. The launcher resolves the helper from the same dir and,
# when it is absent, quietly runs the LIVE PROD helper instead; the boot then measures a pair
# nobody pinned under the pinned pair's label. A boot is refused before it starts unless the pin
# ships the helper, and the booted helper's sha is asserted against the pin afterwards.
set -u
ROOT=/mnt/srcds/Strata
cd "$ROOT" || exit 1
# DIAG_W lets a later window keep its boot logs, samples and boot-env record in ITS OWN directory.
# Default is this harness's directory, so every existing caller is unchanged.
W=${DIAG_W:-bench/fault-va/out/diagnostic-2026-11-28}
SEP=bench/fault-va/out/residual-separating-2026-11-28

usage(){
  printf 'usage: %s [--dry-run] KEY CONFIG BIN_DIR WANT_SHA [K=V ...]\n' "${0##*/}"
  printf '  --dry-run   print the resolved boot tuple and exit 0; nothing is created or started\n'
  printf '  KEY         boot key ([A-Za-z0-9._-]+): names the logs, samples and records\n'
  printf '  CONFIG      the boot config (a path, or a path relative to %s)\n' "$ROOT"
  printf '  BIN_DIR     the launcher binary dir; a real boot asserts <dir>/rpcw-hip/strata against WANT_SHA\n'
  printf '              and refuses unless <dir>/rpcw-cuda/strata-expert-helper is present\n'
  printf '  WANT_SHA    the expected engine sha256 (64 hex)\n'
  printf '  K=V         extra env for the launcher only (e.g. STRATA_PROD_WORK=/path)\n'
  printf '  DIAG_FILL_MIB is read from THIS shell\047s environment, not from K=V (the launcher never sees it)\n'
}

# ---- argv: classify first, act never. No mkdir, no jq, no rm above this line.
DRY=0
declare -a POS=() BOOTENV=()
for tok in "$@"; do
  if [[ $tok == --dry-run ]]; then DRY=1; continue; fi
  if [[ $tok == -* ]]; then
    printf 'REFUSING: unknown flag %s. This harness knows --dry-run only; anything else is refused rather than passed on. Nothing was created or started.\n' "$tok" >&2
    usage >&2; exit 2
  fi
  if ((${#POS[@]} < 4)); then POS+=("$tok"); continue; fi
  if [[ ! $tok =~ ^[A-Za-z_][A-Za-z0-9_]*= ]]; then
    printf 'REFUSING: token %s is past the fourth positional and is not KEY=VALUE. An env token names its key. Nothing was created or started.\n' "$tok" >&2
    usage >&2; exit 2
  fi
  BOOTENV+=("$tok")
done
if ((${#POS[@]} != 4)); then
  printf 'REFUSING: expected 4 positionals (KEY CONFIG BIN_DIR WANT_SHA), got %d.\n' "${#POS[@]}" >&2
  usage >&2; exit 2
fi
KEY="${POS[0]}"; CONFIG="${POS[1]}"; BIN="${POS[2]}"; WANT="${POS[3]}"
[[ $KEY =~ ^[A-Za-z0-9._-]+$ ]] || { printf 'REFUSING: KEY %s is not [A-Za-z0-9._-]+: it names the log, sample and record paths.\n' "$KEY" >&2; exit 2; }
[[ $WANT =~ ^[0-9a-f]{64}$ ]] || { printf 'REFUSING: WANT_SHA %s is not a 64-character lowercase sha256.\n' "$WANT" >&2; exit 2; }
case "$CONFIG" in /*) ;; *) CONFIG="$ROOT/$CONFIG" ;; esac

# CANONICAL PORT GUARD - before mkdir, the cache clear, the sampler and the launcher (and before
# the dry-run's own report, so a retargeted boot is refused even when nothing would have started).
PORT=${STRATA_PORT:-8009}
[[ $PORT == 8009 ]] || { echo "REFUSING: the engine serves on port 8009 only (long-standing operator rule, benchmarks included); got STRATA_PORT=$PORT" >&2; exit 2; }
export STRATA_PORT="$PORT"

[[ -f $CONFIG ]] || { echo "missing config $CONFIG" >&2; exit 2; }
ENGINE_BIN="$BIN/rpcw-hip/strata"
case "$ENGINE_BIN" in /*) ;; *) ENGINE_BIN="$ROOT/$ENGINE_BIN" ;; esac
HELPER_BIN="$BIN/rpcw-cuda/strata-expert-helper"
case "$HELPER_BIN" in /*) ;; *) HELPER_BIN="$ROOT/$HELPER_BIN" ;; esac
CACHE=$(jq -r '.args as $a | $a[($a|index("--conversation-cache-dir"))+1] // empty' "$CONFIG" 2>/dev/null)
S=run/trial-spill40-supervisor.json
say(){ echo "[$(date -Is)] $*"; }

# ---- dry run: print what a real boot would use, then exit before the first side effect.
if [[ $DRY == 1 ]]; then
  printf '=== DRY RUN %s (nothing is created, cleared, sampled or started)\n' "$KEY"
  printf 'key            %s\n' "$KEY"
  printf 'config         %s\n' "$CONFIG"
  printf 'config_sha256  %s\n' "$(sha256sum "$CONFIG" | cut -d' ' -f1)"
  if [[ -f $ENGINE_BIN ]]; then
    got=$(sha256sum "$ENGINE_BIN" | cut -d' ' -f1)
    printf 'engine_binary  %s\n' "$ENGINE_BIN"
    printf 'engine_sha256  %s (%s want %s)\n' "$got" "$([[ $got == "$WANT" ]] && echo 'MATCHES' || echo 'DIFFERS FROM')" "$WANT"
  else
    printf 'engine_binary  %s (ABSENT: a real boot would refuse at the launcher file check)\n' "$ENGINE_BIN"
  fi
  if [[ -x $HELPER_BIN ]]; then
    printf 'helper_binary  %s\n' "$HELPER_BIN"
    printf 'helper_sha256  %s\n' "$(sha256sum "$HELPER_BIN" | cut -d' ' -f1)"
  else
    printf 'helper_binary  %s (ABSENT or not executable: a real boot REFUSES here; the launcher would run the LIVE PROD helper instead)\n' "$HELPER_BIN"
  fi
  printf 'bin_dir        %s\n' "$BIN"
  printf 'helper         slots %s reserve %s MiB fill %s MiB (fill from DIAG_FILL_MIB=%s in this shell)\n' \
    "${STRATA_PROD_HELPER_SLOTS:-4600}" "${STRATA_PROD_HELPER_RESERVE_MIB:-0}" "${DIAG_FILL_MIB:-7500}" "${DIAG_FILL_MIB:-<unset, default 7500>}"
  printf 'target         :%s (port guard: 8009 only), sockets run/trial-spill40.sock run/trial-spill40-2.sock\n' "$PORT"
  work_override="${STRATA_PROD_WORK:-}"
  for kv in "${BOOTENV[@]-}"; do [[ $kv == STRATA_PROD_WORK=* ]] && work_override="${kv#STRATA_PROD_WORK=} (from the K=V token)"; done
  printf 'work_dir       %s (STRATA_PROD_WORK override: %s)\n' "$ROOT/v0215" "${work_override:-<unset>}"
  printf 'cache_dir      %s\n' "${CACHE:-<none: the config has no --conversation-cache-dir>}"
  printf 'boot_env       %s\n' "${BOOTENV[*]:-<none>}"
  printf 'logs           %s/logs/boot-%s.env, %s/logs/boot-%s.console\n' "$W" "$KEY" "$W" "$KEY"
  printf 'samples        %s/samples/%s.jsonl\n' "$W" "$KEY"
  printf 'records        %s/records/%s\n' "$W" "$KEY"
  exit 0
fi

# ---- pin helper guard (see PAIR RULE above): a pin that shipped its helper under another name
# (fsclamp-bin shipped strata-expert-helper-patient) let the launcher run the LIVE PROD helper,
# so the boot was labelled as the pinned pair but ran a different one. Refuse before mkdir, the
# cache clear, the sampler and the launcher. A pin is made whole by putting the intended helper
# at rpcw-cuda/strata-expert-helper in it, not by loosening this guard.
if [[ ! -e $HELPER_BIN ]]; then
  printf 'REFUSING: pin %s has no rpcw-cuda/strata-expert-helper (files present: %s); the launcher would silently fall back to the LIVE PROD helper and the boot would not be the pair you pinned. Nothing was created or started.\n' \
    "$BIN" "$(find "$BIN/rpcw-cuda" -mindepth 1 -maxdepth 1 -printf '%f ' 2>/dev/null)" >&2
  exit 2
fi
[[ -x $HELPER_BIN ]] || { printf 'REFUSING: %s exists but is not executable, so the launcher\047s file check would fail. Nothing was created or started.\n' "$HELPER_BIN" >&2; exit 2; }

mkdir -p "$W/logs" "$W/samples" "$W/records/$KEY"
[[ -n $CACHE ]] || { echo "REFUSING: $CONFIG has no --conversation-cache-dir; the cache clear would have nothing to clear" >&2; exit 2; }
rm -f "$CACHE"/*.sess
say "cache cleared: $CACHE"
{ echo "boot_key=$KEY"; echo "config=$CONFIG"; echo "config_sha256=$(sha256sum "$CONFIG" | cut -d' ' -f1)";
  echo "bin=$BIN want_sha=$WANT"; echo "requested_env=${BOOTENV[*]:-}"; echo "uptime_since=$(uptime -s)"; echo "kernel=$(uname -r)";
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
  "${BOOTENV[@]}" \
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
PIN_HELPER_SHA=$(sha256sum "$HELPER_BIN" | cut -d' ' -f1)
LIVE_HELPER_SHA=$(sha256sum "/proc/$HPID/exe" 2>/dev/null | cut -d' ' -f1)
say "helper identity check: pin sha $PIN_HELPER_SHA vs live sha ${LIVE_HELPER_SHA:-<unreadable>}"
# KNOB PROOF (defect fix 2026-12-05 - this is the THIRD occurrence of the same bug; the 12-02
# addendum recorded the first). Two ways the old loop lied:
#   * BOOTENV empty -> "for kv in "${BOOTENV[@]:-}"" ran ONCE with an empty token, so it grepped
#     '^=' and printed "  : ABSENT". A vacuous ABSENT reads as a FAILED proof when in truth NO
#     knob was requested. An empty list must say so in words.
#   * a knob that WAS requested but is missing from /proc/<pid>/environ printed a bare "ABSENT"
#     buried in a log file, and the boot carried on as if the arm's env had been proven. A
#     requested knob is a claim the boot makes; when the engine does not hold it the claim is
#     false, so the boot must fail loudly instead of leaving a quiet note.
# The proof is a function of (the requested list, an environ file) so it can be exercised on a
# fixture without a GPU: tests/test_diag_boot_knob_proof_cpu.py extracts this very function out
# of this file and runs it. Return 0 = every requested knob proven or none requested; 1 = a
# requested knob is absent.
knob_proof() {  # knob_proof ENVIRON_PATH [K=V ...] -> prints proof lines, returns 1 on a miss
  local envpath=$1; shift
  local kv k line rc=0
  if (( $# == 0 )); then
    echo "  (no knobs requested: the boot argv carried no K=V tokens, so there is nothing to prove here - this is NOT a failed proof)"
    return 0
  fi
  for kv in "$@"; do
    k="${kv%%=*}"
    if line=$(tr '\0' '\n' < "$envpath" 2>/dev/null | grep -a -m1 "^$k="); then
      echo "  $k: $line"
    else
      echo "  $k: ABSENT - REQUESTED KNOB IS MISSING FROM THE ENGINE ENVIRONMENT (FAIL, not a proof)"
      echo "  $k: was requested as '$kv' on this boot's argv; the engine is running without it"
      rc=1
    fi
  done
  return "$rc"
}
knob_fail=0
{
  echo "=== $KEY identity $(date -Is) ==="
  echo "gen: $(jq -r .generation $S) state: $(jq -r .state $S)"
  echo "engine exe: $(readlink -f "/proc/$EPID/exe") sha256: $GOT (want $WANT)"
  echo "helper exe: $(readlink -f "/proc/$HPID/exe" 2>/dev/null) sha256: ${LIVE_HELPER_SHA:-<unreadable>}"
  echo "helper identity check: pin sha $PIN_HELPER_SHA vs live sha ${LIVE_HELPER_SHA:-<unreadable>}"
  echo "helper log: $HLOG"
  echo "--- knob proof from /proc/$EPID/environ ---"
  knob_proof "/proc/$EPID/environ" "${BOOTENV[@]}" || knob_fail=1
  echo "--- helper fill lines ---"
  tr -d '\0' < "$HLOG" | grep -aE 'fill preflight|filled [0-9]+ slots|fill stopped' | tail -3
} > "$W/logs/$KEY-identity.txt" 2>&1
cat "$W/logs/$KEY-identity.txt"
if (( knob_fail != 0 )); then
  say "REFUSING: a knob requested on this boot's argv is absent from /proc/$EPID/environ; the identity proof FAILED (see $W/logs/$KEY-identity.txt). The engine is left running for the caller; exit 1 so the arm cannot be scored as if its env had been proven."
  exit 1
fi
# The pair was asserted against the pin after the boot too (see PAIR RULE above): an unreadable
# or different helper sha means the engine ran a helper $BIN did not ship - the LIVE PROD one -
# and this arm's records describe a pair nobody pinned. The engine is left running for the
# caller; the exit code is 1 so the arm cannot be scored as if it were the pinned pair.
[[ -n $LIVE_HELPER_SHA ]] || { say "REFUSING: /proc/$HPID/exe unreadable: cannot confirm the booted helper is the pinned one ($PIN_HELPER_SHA)"; exit 1; }
[[ $LIVE_HELPER_SHA == "$PIN_HELPER_SHA" ]] || { say "REFUSING: booted helper sha $LIVE_HELPER_SHA != pin sha $PIN_HELPER_SHA: the engine ran a helper $BIN did not ship"; exit 1; }
