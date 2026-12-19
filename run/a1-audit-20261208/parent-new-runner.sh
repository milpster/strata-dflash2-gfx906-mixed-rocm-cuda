#!/usr/bin/env bash
# speed_window_20261208.sh - the operator-directed speed legs: P2b/F5 spec windows,
# the 2*lent reserve A/B, the P4 MMQ tile A/B. AUTHORED ONLY - the legs are PAUSED
# until the operator's explicit go (the operator is using the computer).
#
# Protocol (all arms): the tps-leg shape - ab9_driver warm + prefill on the pp80k
# corpus (sha e0f53e97), max_tokens 512 (real multi-token generation so the spec
# windows fire at width), pair-child boot route with the H1 identity checks,
# server-first stop. Arms:
#   spec4 spec8  - the P2b/F5 legs: engine p8ab 37963ec2, --spec N, STRATA_SPEC_TRACE
#                  = the per-arm trace FILE path (the engine fopen()s it).
#   lent2 lent1  - the 2*lent A/B: k=2 default (p8ab engine) vs the k=1 variant binary.
#   tile64 tile32- the P4 A/B: J=64 default (p8ab engine) vs the J=32 variant binary.
#   lent1/tile32 engines + shas ride BASE/variants.json (authored after the fixer
#   build lane returns; prep fails loudly if the entry is missing).
#
# usage: speed_window_20261208.sh prep|boot|leg|stop|verdict <arm>
set -uo pipefail
cd /mnt/srcds/Strata || exit 1
ROOT=/mnt/srcds/Strata
PY="$ROOT/.venv/bin/python"
# one leg-outcome rule shared with speed_compare/fillcheck: a failed warm leg fails the arm
. "$ROOT/bench/fault-va/leg_gate_outcome.sh"
RPC="$ROOT/bench/ab-v0210/rpcprof"
BASE="$ROOT/bench/fault-va/out/speed-window-20261208"
PIN="$ROOT/run/candidate-pin-20261207-p8ab"
DEFPIN="$ROOT/run/candidate-pin-20261208-speedvariants"
DEF_SHA=643e8ef16f6769390d003e762d12fd2ea034422141a714091711f4d03729b36c
ENGINE="$PIN/rpcw-hip/strata"
HELPER="$ROOT/run/fsclamp-bin/rpcw-cuda/strata-expert-helper-patient"
WORK="$BASE/work"
CORPUS="$RPC/out/port-ab-20261123/corpus/pp80k.ctx442851.bin"
WARM="$RPC/out/port-ab-20261123/corpus/pp2k.ctx11064.bin"
ENGINE_SHA=37963ec2d85845600d77d81aad207d489d95ad0d61d449fd19057fb8a09ba968
HELPER_SHA=9d16742d5f30e9c199989f27643ee434e7aec66407f02e5cec36355109ba57b2
CORPUS_SHA=e0f53e971c3d10e2c9d0935736ad8157cf0cc10e759f03ff5b87062a9afdddbb
F5CFG="$ROOT/bench/fault-va/out/f5-s0spine-configs"
TPSCFG="$ROOT/bench/fault-va/out/gpu-window-20261207/bootcfg/tps2lent-pp80k-boot.json"

say() { echo "[$(date +%H:%M:%S)] $*"; }

enginepid() {  # $1 = the engine binary this arm booted
  for d in /proc/[0-9]*; do
    [ -r "$d/exe" ] || continue
    exe=$(readlink -f "$d/exe" 2>/dev/null) || continue
    [ "$exe" = "$(readlink -f "$1")" ] && { basename "$d"; return 0; }
  done
  return 1
}

variant_manifest_check() {  # <defpin_dir> <binary> - the arm's binary must match the pin manifest
  local defpin=$1 bin=$2 droot real rel want got
  droot=$(readlink -f "$defpin" 2>/dev/null) || droot=""
  real=$(readlink -f "$bin" 2>/dev/null) || real=""
  [ -n "$droot" ] && [ -n "$real" ] && [ -f "$real" ] || { say "ARM BINARY MISSING: $bin"; return 2; }
  case "$real" in
    "$droot"/*) rel=${real#"$droot"/} ;;
    *) say "ARM BINARY NOT COVERED BY $defpin/SHA256SUMS: $real"; return 2 ;;
  esac
  want=$(awk -v r="$rel" '$2 == r {print $1; exit}' "$defpin/SHA256SUMS" 2>/dev/null)
  [ -n "$want" ] || { say "ARM BINARY NOT IN $defpin/SHA256SUMS: $rel"; return 2; }
  got=$(sha256sum "$real" | awk '{print $1}')
  [ "$got" = "$want" ] || { say "VARIANT MANIFEST MISMATCH: $rel $got != $want"; return 2; }
  say "variant manifest OK: $rel $got"
  return 0
}

# proof seam: when SOURCED (the runner-group proof), stop after the function definitions
# so the harness can drive variant_manifest_check without running prep/boot/leg.
if [ "${BASH_SOURCE[0]}" != "${0}" ]; then
  return 0
fi

cmd=${1:?usage: prep|boot|leg|stop|verdict <arm: spec4 spec8 lent2 lent1 tile64 tile32>}
shift || true
ARM=${1:?arm required}
case "$ARM" in
  spec4|spec8|lent2|lent1|tile64|tile32) ;;
  *) echo "bad arm $ARM" >&2; exit 2 ;;
esac
CFG="$BASE/bootcfg/speed-$ARM.json"
PLAN="$BASE/run/speed-$ARM.env"
SOCK="$BASE/run/sa-speed-$ARM.sock"
SOCK2="$BASE/run/sa-speed-$ARM-2.sock"
ELOG="$BASE/logs/speed-$ARM.engine.log"
HLOG="$BASE/logs/speed-$ARM-helper.log"
BLOG="$BASE/logs/speed-$ARM-boot.log"
CHILDLOG="$BASE/logs/speed-$ARM-child.log"
CACHE="$BASE/cache/speed-$ARM"
RECORDS="$BASE/records"
CONVCACHE="$ROOT/run/speed-window-cache-20261208/$ARM"
TRACEFILE="$WORK/spectrace-$ARM.txt"

# the arm table
case "$ARM" in
  spec4) SRC_CFG="$F5CFG/f5-arm-spec4.json"; SPEC=4;  TRACE=1; ENG="$ENGINE"; ESHA="$ENGINE_SHA" ;;
  spec8) SRC_CFG="$F5CFG/f5-arm-spec8.json"; SPEC=8;  TRACE=1; ENG="$ENGINE"; ESHA="$ENGINE_SHA" ;;
  # oracle round-1 ruling: the A/B control arms ride the SAME-SOURCE default (the
  # worktree build frozen in the speedvariants pin), NOT the p8ab pin (pre-commit
  # source - a confound). spec4/spec8 stay on the p8ab pin (not variant pairs).
  lent2) SRC_CFG="$TPSCFG"; SPEC=""; TRACE=0; ENG="$DEFPIN/rpcw-hip/strata"; ESHA="$DEF_SHA" ;;
  tile64) SRC_CFG="$TPSCFG"; SPEC=""; TRACE=0; ENG="$DEFPIN/rpcw-hip/strata"; ESHA="$DEF_SHA" ;;
  lent1|tile32)
    SRC_CFG="$TPSCFG"; SPEC=""; TRACE=0
    ENG=$("$PY" -c "import json;print(json.load(open('$BASE/variants.json'))['$ARM']['path'])" 2>/dev/null) || true
    ESHA=$("$PY" -c "import json;print(json.load(open('$BASE/variants.json'))['$ARM']['sha256'])" 2>/dev/null) || true
    [ -n "$ENG" ] && [ -n "$ESHA" ] || { say "variant for $ARM missing from $BASE/variants.json - author it after the fixer build lane returns"; exit 2; }
    ;;
esac

case "$cmd" in
  prep)
    mkdir -p "$BASE/bootcfg" "$BASE/run" "$BASE/logs" "$BASE/cache" "$RECORDS" "$WORK" "$(dirname "$CONVCACHE")"
    rm -rf "$CONVCACHE"   # oracle note: a re-fire must be COLD - the arm's conversation cache never survives a re-prep
    # the pair-child boot requires $P_WORK/serve/server.py; bind the v0215 release
    # serve tree exactly like the proven p8ab/w2 windows did (NOT the repo serve/ -
    # its server.py sha differs from what the proven legs ran)
    ln -sfn /mnt/srcds/Strata/v0215/serve "$WORK/serve"
    sha256sum -c "$PIN/SHA256SUMS" >/dev/null || { say "P8AB PIN DIGEST MISMATCH: $PIN/SHA256SUMS (p8ab engine/helper, the spec4/spec8 baseline) - no boot"; exit 2; }
    # (e) the arm's own binary must match the speedvariants manifest. The p8ab check above
    # covers the spec4/spec8 baseline; the arms that boot a speedvariants binary (lent2,
    # lent1, tile64, tile32) are anchored by DEFPIN/SHA256SUMS, not by the editable
    # variants.json. Fail closed before anything boots.
    if [ "$ENG" != "$ENGINE" ]; then
      variant_manifest_check "$DEFPIN" "$ENG" || exit 2
    fi
    actual=$(sha256sum "$CORPUS" | awk '{print $1}')
    [ "$actual" = "$CORPUS_SHA" ] || { say "CORPUS SHA MISMATCH ($actual)"; exit 2; }
    if [ "$ENG" != "$ENGINE" ]; then
      [ -x "$ENG" ] || { say "variant binary missing: $ENG"; exit 2; }
      a=$(sha256sum "$ENG" | awk '{print $1}')
      [ "$a" = "$ESHA" ] || { say "VARIANT SHA MISMATCH ($a vs $ESHA)"; exit 2; }
    fi
    "$PY" - "$SRC_CFG" "$CFG" "$ARM" "$ELOG" "$SOCK" "$SOCK2" "$CONVCACHE" "$SPEC" "$TRACEFILE" "$ENG" <<'PYEOF'
import json, sys
src, dst, arm, elog, sock, sock2, convcache, spec, tracefile, engine = sys.argv[1:11]
c = json.load(open(src))
c["log"] = elog
c["exe"] = engine   # the pair-child route boots P_ENGINE, but the config must not carry a stale cloned engine
c["expert_helper_socket"] = sock
c["expert_helper_socket2"] = sock2
a = c["args"]
# the engine reads the args entries - rewrite them too (a stale prod socket
# in args is what killed the first spec4 boot)
if "--expert-helper-socket" in a:
    a[a.index("--expert-helper-socket") + 1] = sock
if "--expert-helper-socket2" in a:
    a[a.index("--expert-helper-socket2") + 1] = sock2
e = c.setdefault("env", {})
# the refuted quant_quality instruments do not ride the tps legs
e.pop("STRATA_SPEC_COST", None); e.pop("STRATA_VERIFY_PROFILE", None)
e["STRATA_SPEC_TRACE"] = tracefile if spec else ""   # the engine fopen()s it; the leg rotates it per request
if spec:
    a[a.index("--spec") + 1] = spec
    a[a.index("--spec-min-p") + 1] = "0"
if "--conversation-cache-dir" in a:
    a[a.index("--conversation-cache-dir") + 1] = convcache
c["trial_note"] = (c.get("trial_note", "") + " | SPEED WINDOW 2026-12-08 arm " + arm +
    ": the operator-directed tps legs (2*lent / P2b-F5 spec windows / P4 tiles); pp80k corpus sha e0f53e97; " +
    "ab9_driver warm+prefill max_tokens 512" + ("; STRATA_SPEC_TRACE=" + tracefile if spec else "; no spec trace") +
    "; PAUSED until the operator's go.")
json.dump(c, open(dst, "w"), indent=1)
print("wrote", dst, "| spec:", spec or "-", "| trace:", tracefile if spec else "-")
PYEOF
    CFG_SHA=$(sha256sum "$CFG" | awk '{print $1}')
    cat > "$PLAN" <<PLANEOF
P_BOOT_ID=speed-$ARM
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
    say "booting speed arm $ARM (pair-child, plan $PLAN)"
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
    say "identity proof (the H1 manual checks, every boot):"
    echo "  /proc/$EPID/exe -> $(readlink -f /proc/$EPID/exe)"
    ES=$(sha256sum "$(readlink -f /proc/$EPID/exe)" | awk '{print $1}')
    [ "$ES" = "$ESHA" ] && echo "  engine sha OK ($ESHA...)" || { echo "  ENGINE SHA MISMATCH: $ES"; exit 1; }
    CFG_SHA=$(grep '^P_CONFIG_SHA=' "$PLAN" | cut -d= -f2)
    AS=$(sha256sum "$CFG" | awk '{print $1}')
    [ "$AS" = "$CFG_SHA" ] && echo "  P_CONFIG sha verified against the plan" || { say "  CONFIG SHA DRIFT - ABORT"; exit 1; }
    say "arm $ARM boot verified (identity + config sha); live on :8009"
    ;;

  leg)
    # RUN_ID must be a single path component under records/: ".", "..", empty, slashes or
    # whitespace would target the legacy flat names (or escape records/) and reintroduce the
    # destroy-evidence bug inside this runner. Validate BEFORE anything (incl. the engine
    # probe) so a bad id fails fast and is unit-testable with no engine.
    RUN_ID=${RUN_ID-$(date +%Y%m%dT%H%M%S)-$$}
    case "$RUN_ID" in
      ""|"."|"..") say "invalid RUN_ID '$RUN_ID' (must be one path component; not empty, not . or ..)"; exit 2 ;;
      */*|*\\*|*[[:space:]]*) say "invalid RUN_ID '$RUN_ID' (no path separators or whitespace)"; exit 2 ;;
    esac
    EPID=$(enginepid "$ENG") || { say "engine not running"; exit 1; }
    KEY="speed-$ARM-pp80k"
    # PER-RUN ISOLATION (evidence must survive a re-fire): one timestamp+pid run id per
    # firing, so every record lands in records/<RUN_ID>/ and an older run's record is never
    # the write target. RUN_ID may be pinned (RUN_ID=<id>) to reproduce a target collision.
    RUNDIR="$RECORDS/$RUN_ID"
    mkdir -p "$RUNDIR"
    GATE="$ROOT/bench/fault-va/speed_window_leg_gate.py"
    # RECORD NAMES: ab9_driver.py writes <out>/f"{arm}-{leg}.json" (ab9_driver.py:449), and this
    # runner passes --arm "speed-$ARM" with --leg "$KEY" / "$KEY-warm" where KEY already carries
    # the arm, so the real name carries the arm TWICE:
    #   speed-<ARM>-speed-<ARM>-pp80k.json  /  speed-<ARM>-speed-<ARM>-pp80k-warm.json
    # Derive that path once here and hand the SAME value to the refusal loop, both gate
    # --record arguments and the post-leg read. A hand-built "$RUNDIR/$KEY-warm.json" can
    # never exist (the round aborted on exactly that on 2026-12-08).
    REC="$RUNDIR/speed-$ARM-$KEY"
    RECM="$REC.json"
    RECW="$REC-warm.json"
    [ -n "$RECM" ] && [ -n "$RECW" ] && [ "$RECM" != "$RECW" ] \
      || { say "bad record paths: '$RECM' vs '$RECW' (must be non-empty and distinct)"; exit 2; }
    [ -f "$BLOG" ] || { say "missing boot log $BLOG - boot the arm first"; exit 1; }
    # never overwrite a banked record: both targets must be absent BEFORE either fires
    for t in "$RECW" "$RECM"; do
      [ -e "$t" ] && { say "REFUSING: record already exists: $t (a re-fire must use a new RUN_ID)"; exit 2; }
    done
    say "firing speed arm $ARM LEG into run $RUN_ID (warm + pp80k prefill, max_tokens 512)"
    # the FOREIGN-TRAFFIC gate slices the BOOT log: [strata] done: is the SERVER's line and
    # goes to P_BLOG (port_ab_boot.sh:74-75), not the engine log (the supervisor reads the
    # same marker from the boot log: pair_supervisor.py:45). The slice is captured here.
    BS=$(stat -c %s "$BLOG")
    wrc=0
    timeout 600 "$PY" "$RPC/ab9_driver.py" --arm "speed-$ARM" --leg "$KEY-warm" --kind warm \
        --ctx 11064 --prompt-file "$WARM" --max-tokens 16 \
        --out "$RUNDIR" --elog "$ELOG" --hlog "$HLOG" --refuse-existing \
        --url http://127.0.0.1:8009/v1/chat/completions --engine-pid "$EPID" || wrc=$?
    # deterministic flush (no fixed sleep): the gate polls the boot log for the warm
    # completions, bounded; a wrong --blog or an empty slice is INVALID, not a pass.
    wgate_rc=0
    "$PY" "$GATE" --record "$RECW" --blog "$BLOG" --bs "$BS" --wait-seconds 60 \
        || wgate_rc=$?
    # BITE 4: a failed warm leg fails the arm like a failed measured leg. A foreign client
    # present during the warm leg is likely still there during the measured one.
    leg_require_ok "warm $ARM" "$wrc" "$wgate_rc" || exit $?
    # NOTE (oracle round-1): no mv-rotation - the serve-side trace handle is process-static
    # append (generate.cpp ~:21500) and keeps writing to the renamed inode; the single file
    # is the WHOLE BOOT's trace (the warm leg's 16 tokens contribute ~no rows)
    BS=$(stat -c %s "$BLOG")
    timeout 3600 "$PY" "$RPC/ab9_driver.py" --arm "speed-$ARM" --leg "$KEY" --kind prefill \
        --ctx 442851 --prompt-file "$CORPUS" --max-tokens 512 \
        --out "$RUNDIR" --elog "$ELOG" --hlog "$HLOG" --refuse-existing \
        --url http://127.0.0.1:8009/v1/chat/completions --engine-pid "$EPID"
    rc=$?
    # deterministic flush (no fixed sleep): the gate polls the boot log until the measured
    # leg's completions have landed, bounded; a timeout / short / empty / truncated slice is
    # INVALID, never a silent pass.
    gate_rc=0
    "$PY" "$GATE" --record "$RECM" --blog "$BLOG" --bs "$BS" --wait-seconds 120 \
        || gate_rc=$?
    say "leg rc $rc | foreign-traffic gate rc $gate_rc"
    [ -f "$RECM" ] && "$PY" -c "
import json
d = json.load(open('$RECM'))
print('  wall_s:', d.get('wall_s'), '| sha256:', str(d.get('sha256'))[:16], '| max_swap:', d.get('mem', {}).get('max_swap_used_mib'))
" || true
    leg_require_ok "leg $ARM" "$rc" "$gate_rc" || exit $?
    exit 0
    ;;

  stop)
    say "stopping speed arm $ARM: TERM by /proc identity (the server FIRST)"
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
    say "speed arm $ARM verdict evidence:"
    tr -d '\0' < "$ELOG" | grep -a 'prompt .* tokens = ' | cut -c1-200
    if [ -n "$SPEC" ]; then
      echo "  --- the spec trace (per-round rows: $TRACEFILE) ---"
      [ -f "$TRACEFILE" ] && { head -5 "$TRACEFILE"; echo "  ... $(wc -l < "$TRACEFILE") round rows total"; } || echo "  (no trace file)"
    fi
    ;;
esac