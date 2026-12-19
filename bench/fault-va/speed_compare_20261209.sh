#!/usr/bin/env bash
# speed_compare_20261209.sh - the operator-directed speed compare: the
# 2026-12-09 promoted champion (engine 76fdc2f4: the anchor-mount fix +
# STRATA_COLD_FILL_LEND_K=1) vs previous prod (engine 6e2b48f4: the
# 2026-12-01 upstream-ports champion). Protocol cloned from
# speed_window_20261208.sh: the tps-leg shape - ab9_driver warm + prefill on
# the pp80k corpus (sha e0f53e97), max_tokens 512, pair-child boot with the
# identity checks, server-first stop, everything on :8009. Arms differ ONLY
# by the engine binary (the identical-parameters rule). Interleave
# discipline: fire cycles as prev,champ,prev,champ; every cycle wipes the
# arm's conversation cache first (a re-fire must be COLD).
#
# usage: speed_compare_20261209.sh prep|wipe|boot|leg|cycle|stop|verdict <arm: prev champ> [pass]
set -uo pipefail
cd /mnt/srcds/Strata || exit 1
ROOT=/mnt/srcds/Strata
PY="$ROOT/.venv/bin/python"
# one leg-outcome rule shared with speed_window/fillcheck: a failed warm leg fails the arm
. "$ROOT/bench/fault-va/leg_gate_outcome.sh"
RPC="$ROOT/bench/ab-v0210/rpcprof"
BASE="${SCBASE:-$ROOT/bench/fault-va/out/speed-compare-20261209}"
# LEG_MODE selects the shape of the leg subcommand. Unset/full is the
# established regime and MUST stay byte-for-byte in behaviour: warm gate-2
# warmup, then the cold 80066-token pp80k pass. first fires the pp80k pass
# ALONE, so it is the boot's first request (the 2026-12-08 pristine-first-request
# test: the Dec-5 41-class 174/212 record was such a first request, every leg
# since has been a warm follow-up).
LEG_MODE="${SC_LEG_MODE:-full}"
HELPER="$ROOT/run/fsclamp-bin/rpcw-cuda/strata-expert-helper-patient"
WORK="$BASE/work"
CORPUS="$RPC/out/port-ab-20261123/corpus/pp80k.ctx442851.bin"
WARM="$RPC/out/port-ab-20261123/corpus/pp2k.ctx11064.bin"
HELPER_SHA=9d16742d5f30e9c199989f27643ee434e7aec66407f02e5cec36355109ba57b2
CORPUS_SHA=e0f53e971c3d10e2c9d0935736ad8157cf0cc10e759f03ff5b87062a9afdddbb
SRC_CFG="$ROOT/bench/fault-va/out/gpu-window-20261207/bootcfg/tps2lent-pp80k-boot.json"

say() { echo "[$(date +%H:%M:%S)] $*"; }

enginepid() {
  for d in /proc/[0-9]*; do
    [ -r "$d/exe" ] || continue
    exe=$(readlink -f "$d/exe" 2>/dev/null) || continue
    [ "$exe" = "$(readlink -f "$1")" ] && { basename "$d"; return 0; }
  done
  return 1
}

cmd=${1:?usage: prep|wipe|boot|leg|cycle|stop|verdict <arm: prev champ> [pass]}
ARM=${2:?arm required: prev champ}
PASS=${3:-1}
case "$ARM" in
  prev)  ENG="$ROOT/run/candidate-pin-20261201-upstream-ports/rpcw-hip/strata"
         ESHA=6e2b48f45d26fa2095c61909dd7d6f574d058fe7cab9b3a9a7a5f951a9bca70c ;;
  champ) ENG="$ROOT/run/candidate-pin-20261209-anchorfix-k1/rpcw-hip/strata"
         ESHA=76fdc2f4f5bac498f70569183e27189fc788033dc8fa0d07e4fdd3d67f8346ba ;;
  *) echo "bad arm $ARM" >&2; exit 2 ;;
esac
CFG="$BASE/bootcfg/cmp-$ARM.json"
PLAN="$BASE/run/cmp-$ARM.env"
SOCK="$BASE/run/sa-cmp-$ARM.sock"
SOCK2="$BASE/run/sa-cmp-$ARM-2.sock"
ELOG="$BASE/logs/cmp-$ARM.engine.log"
HLOG="$BASE/logs/cmp-$ARM-helper.log"
BLOG="$BASE/logs/cmp-$ARM-boot.log"
CHILDLOG="$BASE/logs/cmp-$ARM-child.log"
CACHE="$BASE/cache/cmp-$ARM"
RECORDS="$BASE/records"
CONVCACHE="${SCCACHE_ROOT:-$ROOT/run/speed-compare-cache-20261209}/$ARM"
TRACEFILE="$WORK/spectrace-$ARM.txt"

case "$cmd" in
  wipe)
    rm -rf "$CONVCACHE"; say "conv cache wiped: $CONVCACHE"
    ;;
  prep)
    mkdir -p "$BASE/bootcfg" "$BASE/run" "$BASE/logs" "$BASE/cache" "$RECORDS" "$WORK" "$(dirname "$CONVCACHE")"
    rm -rf "$CONVCACHE"   # a re-fire must be COLD
    ln -sfn /mnt/srcds/Strata/v0215/serve "$WORK/serve"
    [ -f "$SRC_CFG" ] || { say "SRC_CFG missing: $SRC_CFG"; exit 2; }
    actual=$(sha256sum "$CORPUS" | awk '{print $1}')
    [ "$actual" = "$CORPUS_SHA" ] || { say "CORPUS SHA MISMATCH ($actual)"; exit 2; }
    [ -x "$ENG" ] || { say "engine missing: $ENG"; exit 2; }
    a=$(sha256sum "$ENG" | awk '{print $1}')
    [ "$a" = "$ESHA" ] || { say "ENGINE SHA MISMATCH ($a vs $ESHA)"; exit 2; }
    a=$(sha256sum "$HELPER" | awk '{print $1}')
    [ "$a" = "$HELPER_SHA" ] || { say "HELPER SHA MISMATCH ($a)"; exit 2; }
    "$PY" - "$SRC_CFG" "$CFG" "$ARM" "$ELOG" "$SOCK" "$SOCK2" "$CONVCACHE" "" "$TRACEFILE" "$ENG" <<'PYEOF'
import json, sys
src, dst, arm, elog, sock, sock2, convcache, spec, tracefile, engine = sys.argv[1:11]
c = json.load(open(src))
c["log"] = elog
c["exe"] = engine
c["expert_helper_socket"] = sock
c["expert_helper_socket2"] = sock2
a = c["args"]
if "--expert-helper-socket" in a:
    a[a.index("--expert-helper-socket") + 1] = sock
if "--expert-helper-socket2" in a:
    a[a.index("--expert-helper-socket2") + 1] = sock2
e = c.setdefault("env", {})
e.pop("STRATA_SPEC_COST", None); e.pop("STRATA_VERIFY_PROFILE", None)
e["STRATA_SPEC_TRACE"] = tracefile if spec else ""
if spec:
    a[a.index("--spec") + 1] = spec
    a[a.index("--spec-min-p") + 1] = "0"
if "--conversation-cache-dir" in a:
    a[a.index("--conversation-cache-dir") + 1] = convcache
c["trial_note"] = (c.get("trial_note", "") + " | SPEED COMPARE 2026-12-09 arm " + arm +
    ": the operator-directed new-champion-vs-previous-prod tps legs; pp80k corpus sha e0f53e97; " +
    "ab9_driver warm+prefill max_tokens 512; interleaved COLD passes (cycle wipes the conv cache).")
json.dump(c, open(dst, "w"), indent=1)
print("wrote", dst, "| exe:", engine)
PYEOF
    CFG_SHA=$(sha256sum "$CFG" | awk '{print $1}')
    # NOTE: the fill line below lands in P_HELPER_ARGV inside this unquoted heredoc; expansion is write-time, so the value is frozen at prep; re-run prep after changing STRATA_PROD_HELPER_FILL_MIB.
    cat > "$PLAN" <<PLANEOF
P_BOOT_ID=cmp-$ARM
P_CONFIG=$CFG
P_SOCK=$SOCK
P_SOCK2=$SOCK2
P_ELOG=$ELOG
P_HLOG=$HLOG
P_BLOG=$BLOG
P_CACHE=$CACHE
P_ENGINE=$ENG
P_HELPER=$HELPER
P_WORK=$WORK
P_PORT=8009
P_CONFIG_SHA=$CFG_SHA
P_ENGINE_SHA=$ESHA
P_HELPER_SHA=$HELPER_SHA
P_HELPER_ARGV=($HELPER --pack /mnt/srcds/ai/iq3xxs-ud --experts ../Qwen3.8-Flash-Next-UD-IQ3_XXS-00002-of-00004.gguf --device 0 --slots 4600 --reserve-mib 0 --timeout 63115200000 --begin-timeout 63115200000 --socket $SOCK --fill-mib "${STRATA_PROD_HELPER_FILL_MIB:-7500}" --socket2 $SOCK2)
P_HELPER_ENV=(STRATA_HELPER_REPLY_TIMEOUT_MS=600000 PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/sbin:/usr/bin:/bin HOME=/home/srcds TERM=dumb)
PLANEOF
    say "plan written: $PLAN (config sha $CFG_SHA; engine $ESHA)"
    ;;

  boot)
    [ -f "$PLAN" ] || { say "no plan - run prep first"; exit 2; }
    { [ -e "$SOCK" ] || [ -e "$SOCK2" ]; } && { say "socket exists - run stop first"; exit 2; }
    ss -ltn "sport = :8009" | grep -q 8009 && { say "port 8009 occupied"; exit 2; }
    rm -rf "$CACHE"; mkdir -p "$CACHE" "$(dirname "$HLOG")"
    say "booting compare arm $ARM (pair-child, plan $PLAN)"
    env -u STRATA_PTR_GUARD -u STRATA_PTR_GUARD_ABORT -u STRATA_REFILL_BLOCKING \
        -u AMD_SERIALIZE_KERNEL -u AMD_SERIALIZE_COPY -u STRATA_RAM_BUDGET_MIB \
        -u STRATA_POOL_NOHUGEPAGE \
        LD_LIBRARY_PATH=/home/srcds/rocm-gfx906-xnack/lib:/opt/rocm-6.1.0/lib \
        HSA_OVERRIDE_GFX_VERSION=9.0.6 HSA_USERPTR_FOR_PAGED_MEM=0 \
        PORT_AB_PLAN="$PLAN" setsid nohup bash "$RPC/port_ab_boot.sh" --pair-child \
        > "$CHILDLOG" 2>&1 < /dev/null &
    h=""
    for i in $(seq 1 90); do
      h=$(curl -fsS -m 3 http://127.0.0.1:8009/health 2>/dev/null | head -c 12 || true)
      [ -n "$h" ] && { say "healthy after ~$((i*5))s"; break; }
      sleep 5
    done
    [ -n "$h" ] || { say "NOT HEALTHY - child log tail:"; tail -5 "$CHILDLOG"; exit 1; }
    EPID=$(enginepid "$ENG") || { say "engine pid not found"; exit 1; }
    say "engine pid $EPID"
    "$PY" "$ROOT/tools/mixed_gpu/staging_affinity.py" apply --pid "$EPID" \
        --cpus 3,5,7,9,11,13,15 --snapshot "$BASE/run/affinity-$ARM-$(date +%H%M%S).json" \
        >/dev/null 2>&1 || say "AFFINITY APPLY FAILED (continuing)"
    say "identity proof:"
    echo "  /proc/$EPID/exe -> $(readlink -f /proc/$EPID/exe)"
    ES=$(sha256sum "$(readlink -f /proc/$EPID/exe)" | awk '{print $1}')
    [ "$ES" = "$ESHA" ] && echo "  engine sha OK ($ESHA...)" || { echo "  ENGINE SHA MISMATCH: $ES"; exit 1; }
    CFG_SHA=$(grep '^P_CONFIG_SHA=' "$PLAN" | cut -d= -f2)
    AS=$(sha256sum "$CFG" | awk '{print $1}')
    [ "$AS" = "$CFG_SHA" ] && echo "  P_CONFIG sha verified against the plan" || { say "  CONFIG SHA DRIFT - ABORT"; exit 1; }
    say "arm $ARM boot verified (identity + config sha); live on :8009"
    ;;

  leg)
    # RUN_ID validated BEFORE the engine probe (bad id fails fast, no engine needed to test).
    RUN_ID=${RUN_ID-$(date +%Y%m%dT%H%M%S)-$$}
    case "$RUN_ID" in
      ""|"."|"..") say "invalid RUN_ID '$RUN_ID' (must be one path component; not empty, not . or ..)"; exit 2 ;;
      */*|*\\*|*[[:space:]]*) say "invalid RUN_ID '$RUN_ID' (no path separators or whitespace)"; exit 2 ;;
    esac
    KEY="cmp-$ARM-p$PASS-pp80k"
    # PER-RUN ISOLATION + refuse-to-overwrite + FOREIGN-TRAFFIC gate: the same treatment as
    # speed_window_20261208.sh, so a re-fire can never overwrite a banked record and a
    # contaminated leg is marked INVALID instead of being banked. The refuse pre-check runs
    # BEFORE the engine probe, so an existing target always fails closed.
    RUNDIR="$RECORDS/$RUN_ID"
    mkdir -p "$RUNDIR"
    GATE="$ROOT/bench/fault-va/speed_window_leg_gate.py"
    [ -f "$BLOG" ] || { say "missing boot log $BLOG - boot the arm first"; exit 1; }
    for t in "$RUNDIR/$KEY-warm.json" "$RUNDIR/$KEY.json"; do
      [ -e "$t" ] && { say "REFUSING: record already exists: $t (a re-fire must use a new RUN_ID)"; exit 2; }
    done
    EPID=$(enginepid "$ENG") || { say "engine not running"; exit 1; }
    say "firing compare arm $ARM pass $PASS into run $RUN_ID (warm + pp80k prefill, max_tokens 512)"
    BS=$(stat -c %s "$BLOG")
    if [ "$LEG_MODE" = full ]; then
      # Default regime: the warm gate-2 request(s) ahead of the cold pp80k pass.
      wrc=0
      timeout 600 "$PY" "$RPC/ab9_driver.py" --arm "cmp-$ARM" --leg "p$PASS-pp80k-warm" --kind warm \
          --ctx 11064 --prompt-file "$WARM" --max-tokens 16 \
          --out "$RUNDIR" --elog "$ELOG" --hlog "$HLOG" --refuse-existing \
          --url http://127.0.0.1:8009/v1/chat/completions --engine-pid "$EPID" || wrc=$?
      # deterministic flush: poll the boot log for the warm completions (bounded); a wrong
      # --blog or an empty/short slice is INVALID, never a silent pass.
      wgate_rc=0
      "$PY" "$GATE" --record "$RUNDIR/$KEY-warm.json" --blog "$BLOG" --bs "$BS" --wait-seconds 60 \
          || wgate_rc=$?
      leg_require_ok "warm $ARM pass $PASS" "$wrc" "$wgate_rc" || exit $?
      BS=$(stat -c %s "$BLOG")
    else
      say "LEG_MODE=$LEG_MODE: warm gate-2 skipped - the pp80k pass is this boot's FIRST request"
    fi
    timeout 3600 "$PY" "$RPC/ab9_driver.py" --arm "cmp-$ARM" --leg "p$PASS-pp80k" --kind prefill \
        --ctx 442851 --prompt-file "$CORPUS" --max-tokens 512 \
        --out "$RUNDIR" --elog "$ELOG" --hlog "$HLOG" --refuse-existing \
        --url http://127.0.0.1:8009/v1/chat/completions --engine-pid "$EPID"
    rc=$?
    # deterministic flush (no fixed sleep): poll for the measured leg's completions, bounded.
    gate_rc=0
    "$PY" "$GATE" --record "$RUNDIR/$KEY.json" --blog "$BLOG" --bs "$BS" --wait-seconds 120 \
        || gate_rc=$?
    say "leg rc $rc | foreign-traffic gate rc $gate_rc"
    [ -f "$RUNDIR/$KEY.json" ] && "$PY" -c "
import json
d = json.load(open('$RUNDIR/$KEY.json'))
print('  wall_s:', d.get('wall_s'), '| sha256:', str(d.get('sha256'))[:16], '| max_swap:', d.get('mem', {}).get('max_swap_used_mib'))
" || true
    leg_require_ok "leg $ARM pass $PASS" "$rc" "$gate_rc" || exit $?
    exit 0
    ;;

  cycle)
    say "cycle arm $ARM pass $PASS: stop -> wipe conv cache (COLD) -> boot -> leg -> stop"
    "$0" stop "$ARM" || true
    rm -rf "$CONVCACHE"
    "$0" boot "$ARM" || exit 1
    "$0" leg "$ARM" "$PASS" || { "$0" stop "$ARM"; exit 1; }
    "$0" stop "$ARM"
    ;;

  stop)
    say "stopping compare arm $ARM: TERM by /proc identity (the server FIRST)"
    for d in /proc/[0-9]*; do
      [ -r "$d/cmdline" ] || continue
      cl=$(tr '\0' ' ' < "$d/cmdline" 2>/dev/null)
      case "$cl" in
        *server.py*--config*"$CFG"*) kill -TERM "${d#/proc/}" 2>/dev/null && say "  TERM server ${d#/proc/}" ;;
      esac
    done
    EPID=$(enginepid "$ENG") || { say "engine not running (already down)"; sleep 3; rm -f "$SOCK" "$SOCK2"; exit 0; }
    kill -TERM "$EPID" 2>/dev/null && say "  TERM engine $EPID"
    for d in /proc/[0-9]*; do
      [ -r "$d/exe" ] || continue
      exe=$(readlink -f "$d/exe" 2>/dev/null) || continue
      [ "$exe" = "$(readlink -f "$HELPER")" ] && kill -TERM "${d#/proc/}" 2>/dev/null && say "  TERM helper ${d#/proc/}"
    done
    for i in $(seq 1 12); do
      enginepid "$ENG" >/dev/null 2>&1 || { say "quiet after ~$((i*5))s"; rm -f "$SOCK" "$SOCK2"; exit 0; }
      sleep 5
    done
    EPID=$(enginepid "$ENG") || { say "quiet"; rm -f "$SOCK" "$SOCK2"; exit 0; }
    say "NOT QUIET - KILL engine $EPID"
    kill -KILL "$EPID" 2>/dev/null || true
    sleep 3
    enginepid "$ENG" >/dev/null 2>&1 && { say "STILL NOT QUIET"; exit 1; }
    rm -f "$SOCK" "$SOCK2"
    say "quiet after KILL"
    ;;

  verdict)
    say "compare arm $ARM verdict evidence (elog judge lines, NUL-stripped):"
    tr -d '\0' < "$ELOG" | grep -a 'prompt .* tokens = ' | cut -c1-200
    ;;
esac