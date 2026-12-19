#!/usr/bin/env bash
# w2_window_20261208.sh - the W2 anchor-parity window (route C).
#
# Contract (w2-parity-window-runbook-20261207.md): the MOUNT-BOUNDARY HASH at the
# SAME L compared across arms that differ ONLY by STRATA_GEN_ANCHOR (1 vs 0), both on
# build 37963ec2, both with the instruments STRATA_STATE_HASH=1 + STRATA_CKPT_REREAD=1 +
# STRATA_DISK_BEST_TRACE=1 and --adapt-swaps 0, both fed the pp239k corpus (sha 210b16b3).
# Boot route: port_ab_boot.sh --pair-child (the P8-4-proven own boot; never the prod
# launcher). Each arm: boot1 -> leg1 (ab9_driver pp239k, --text-out the reply) -> stop ->
# boot2 (the conversation cache dir PRESERVED so the disk restore fires) -> leg2 (the
# faithful [user, assistant, user] body via w2_leg2_body_20261207.py | curl) -> the verdict
# greps the DISK_RESTORE line + the state-hash prints from the leg-2 window.
#
# usage: w2_window_20261208.sh prep|boot|leg1|stop|leg2|verdict|enginepid A|B
#   A = anchor ON (GEN_ANCHOR=1), B = control (GEN_ANCHOR=0). Stop and boot are separate
#   invocations. The engine always serves on :8009.
set -uo pipefail
cd /mnt/srcds/Strata || exit 1
ROOT=/mnt/srcds/Strata
PY="$ROOT/.venv/bin/python"
RPC="$ROOT/bench/ab-v0210/rpcprof"
BASE="$ROOT/bench/fault-va/out/gpu-window-20261207/w2"
PIN="$ROOT/run/candidate-pin-20261207-p8ab"
ENGINE="$PIN/rpcw-hip/strata"
HELPER="$ROOT/run/fsclamp-bin/rpcw-cuda/strata-expert-helper-patient"
WORK="$BASE/work"
CORPUS="$RPC/out/port-ab-20261123/corpus/pp239k.ctx323200.bin"
SRC_CFG="$ROOT/bench/fault-va/out/gpu-window-20261207/bootcfg/p8ab-hc-persist-off-boot.json"
ENGINE_SHA=37963ec2d85845600d77d81aad207d489d95ad0d61d449fd19057fb8a09ba968
HELPER_SHA=9d16742d5f30e9c199989f27643ee434e7aec66407f02e5cec36355109ba57b2
CORPUS_SHA=210b16b3

say() { echo "[$(date +%H:%M:%S)] $*"; }

enginepid() {
  for d in /proc/[0-9]*; do
    [ -r "$d/exe" ] || continue
    exe=$(readlink -f "$d/exe" 2>/dev/null) || continue
    [ "$exe" = "$(readlink -f "$ENGINE")" ] && { basename "$d"; return 0; }
  done
  return 1
}

cmd=${1:?usage: prep|boot|leg1|stop|leg2|verdict|enginepid A|B}
shift || true
case "$cmd" in enginepid) enginepid || true; exit 0 ;; esac
ARM=${1:?arm A or B}
case "$ARM" in
  A) GA=1 ;;
  B) GA=0 ;;
  *) echo "arm must be A or B" >&2; exit 2 ;;
esac
CFG="$BASE/bootcfg/w2-$ARM.json"
PLAN="$BASE/run/w2-$ARM.env"
SOCK="$BASE/run/pa-w2-$ARM.sock"
SOCK2="$BASE/run/pa-w2-$ARM-2.sock"
ELOG="$BASE/logs/w2-$ARM.engine.log"
HLOG="$BASE/logs/w2-$ARM-helper.log"
BLOG="$BASE/logs/w2-$ARM-boot.log"
CHILDLOG="$BASE/logs/w2-$ARM-child.log"
CACHE="$BASE/cache/w2-$ARM-bootN"
RECORDS="$BASE/records"
CONVCACHE="$ROOT/run/w2-parity-cache-20261208/arm$ARM"   # the engine's --conversation-cache-dir: PRESERVED across boots (the disk restore requires it)
ELOGN=1   # incremented per boot by the boot case when it rotates an existing log

case "$cmd" in
  prep)
    mkdir -p "$BASE/bootcfg" "$BASE/run" "$BASE/logs" "$BASE/cache" "$RECORDS" "$WORK" "$CONVCACHE"
    ln -sfn "$ROOT/v0215/serve" "$WORK/serve"
    [ -e "$WORK/serve/server.py" ] || { echo "missing serve/server.py"; exit 1; }
    sha256sum -c "$PIN/SHA256SUMS" >/dev/null || { say "PIN DIGEST MISMATCH"; exit 2; }
    actual=$(sha256sum "$CORPUS" | cut -c1-8)
    [ "$actual" = "$CORPUS_SHA" ] || { say "CORPUS SHA MISMATCH ($actual)"; exit 2; }
    "$PY" - "$SRC_CFG" "$CFG" "$GA" "$ELOG" "$SOCK" "$SOCK2" "$CONVCACHE" <<'PYEOF'
import json, sys
src, dst, ga, elog, sock, sock2, convcache = sys.argv[1:8]
c = json.load(open(src))
c["log"] = elog
c["expert_helper_socket"] = sock
c["expert_helper_socket2"] = sock2
e = c.setdefault("env", {})
e["STRATA_GEN_ANCHOR"] = ga          # the treatment variable (arm A: 1, arm B: 0)
e["STRATA_STATE_HASH"] = "1"         # the instruments: identical in both arms
e["STRATA_CKPT_REREAD"] = "1"
e["STRATA_DISK_BEST_TRACE"] = "1"
a = c["args"]
assert "--adapt-swaps" not in a
a += ["--adapt-swaps", "0"]
i = a.index("--conversation-cache-dir")
a[i + 1] = convcache
c["trial_note"] = (c.get("trial_note", "") +
    " | W2 ROUTE-C PARITY BOOT 2026-12-08: the parity tuple (GEN_ANCHOR=" + ga +
    " the treatment; STATE_HASH/CKPT_REREAD/DISK_BEST_TRACE=1 the instruments) + --adapt-swaps 0; "
    "log/sockets/conversation-cache repointed per arm (boot wiring - the only deviations from the "
    "authored bootcfg); build 37963ec2; the pp239k corpus leg rides ab9_driver then the faithful "
    "multi-turn body (w2_leg2_body) - the verdict is the mount-boundary hash at the same L.")
json.dump(c, open(dst, "w"), indent=1)
print("wrote", dst)
print("env: GEN_ANCHOR=%s STATE_HASH=%s CKPT_REREAD=%s DISK_BEST_TRACE=%s | env keys %d" %
      (e["STRATA_GEN_ANCHOR"], e["STRATA_STATE_HASH"], e["STRATA_CKPT_REREAD"], e["STRATA_DISK_BEST_TRACE"], len(e)))
print("args tail:", a[-4:], "| conversation-cache-dir:", a[i + 1])
PYEOF
    CFG_SHA=$(sha256sum "$CFG" | awk '{print $1}')
    cat > "$PLAN" <<PLANEOF
P_BOOT_ID=w2-$ARM
P_CONFIG=$CFG
P_SOCK=$SOCK
P_SOCK2=$SOCK2
P_ELOG=$ELOG
P_HLOG=$HLOG
P_BLOG=$BLOG
P_CACHE=$CACHE
P_ENGINE=$ENGINE
P_HELPER=$HELPER
P_WORK=$WORK
P_PORT=8009
P_CONFIG_SHA=$CFG_SHA
P_ENGINE_SHA=$ENGINE_SHA
P_HELPER_SHA=$HELPER_SHA
P_HELPER_ARGV=($HELPER --pack /mnt/srcds/ai/iq3xxs-ud --experts ../Qwen3.8-Flash-Next-UD-IQ3_XXS-00002-of-00004.gguf --device 0 --slots 4600 --reserve-mib 0 --timeout 63115200000 --begin-timeout 63115200000 --socket $SOCK --fill-mib "${STRATA_PROD_HELPER_FILL_MIB:-7500}" --socket2 $SOCK2)
P_HELPER_ENV=(STRATA_HELPER_REPLY_TIMEOUT_MS=600000 PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/sbin:/usr/bin:/bin HOME=/home/srcds TERM=dumb)
PLANEOF
    say "plan written: $PLAN (config sha $CFG_SHA)"
    ;;

  boot)
    [ -f "$PLAN" ] || { say "no plan - run prep first"; exit 2; }
    { [ -e "$SOCK" ] || [ -e "$SOCK2" ]; } && { say "socket exists - run stop first"; exit 2; }
    ss -ltn "sport = :8009" | grep -q 8009 && { say "port 8009 occupied"; exit 2; }
    ELOGN=1
    while [ -f "$ELOG.boot$ELOGN" ] || { [ -f "$ELOG" ] && [ "$ELOGN" = 1 ] && false; }; do ELOGN=$((ELOGN+1)); done
    rm -rf "$CACHE"; mkdir -p "$CACHE" "$(dirname "$HLOG")"
    if [ -f "$ELOG" ]; then
      mv -- "$ELOG" "$ELOG.boot$ELOGN"   # rotate, never erase: boot 1's leg-1 evidence (the park/anchor lines) survives for the verdict
      say "rotated the engine log to $ELOG.boot$ELOGN"
    fi
    say "booting W2 arm $ARM (pair-child, plan $PLAN; conversation cache $CONVCACHE PRESERVED)"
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
    EPID=$(enginepid) || { say "engine pid not found"; exit 1; }
    say "engine pid $EPID"
    "$PY" "$ROOT/tools/mixed_gpu/staging_affinity.py" apply --pid "$EPID" \
        --cpus 3,5,7,9,11,13,15 --snapshot "$BASE/run/affinity-w2-$ARM-$(date +%H%M%S).json" \
        >/dev/null 2>&1 || say "AFFINITY APPLY FAILED (continuing)"
    say "identity proof (the H1 manual checks, every boot):"
    echo "  /proc/$EPID/exe -> $(readlink -f /proc/$EPID/exe)"
    ES=$(sha256sum "$(readlink -f /proc/$EPID/exe)" | awk '{print $1}')
    [ "$ES" = "$ENGINE_SHA" ] && echo "  engine sha OK (37963ec2...)" || { echo "  ENGINE SHA MISMATCH: $ES"; exit 1; }
    envshow=$(tr '\0' '\n' < "/proc/$EPID/environ")
    for k in STRATA_GEN_ANCHOR STRATA_STATE_HASH STRATA_CKPT_REREAD STRATA_DISK_BEST_TRACE; do
      v=$(printf '%s\n' "$envshow" | grep "^$k=" || true)
      [ -n "$v" ] && echo "  env $v" || { say "  env $k MISSING - ABORT"; exit 1; }
    done
    GA=$(printf '%s\n' "$envshow" | grep '^STRATA_GEN_ANCHOR=' | cut -d= -f2)
    [ "$GA" = "$([ "$ARM" = A ] && echo 1 || echo 0)" ] || { say "  WRONG GEN_ANCHOR VALUE ($GA) FOR ARM $ARM - ABORT"; exit 1; }
    argv=$(tr '\0' '\n' < "/proc/$EPID/cmdline")
    n=$(printf '%s\n' "$argv" | grep -xc -- '--adapt-swaps' || true)
    [ "$n" = 1 ] && echo "  argv: --adapt-swaps present exactly once" || { say "  argv --adapt-swaps count = $n (want 1) - ABORT"; exit 1; }
    v=$(printf '%s\n' "$argv" | grep -A1 -- '^--adapt-swaps$' | tail -1)
    [ "$v" = 0 ] || { say "  argv --adapt-swaps value = $v (want 0) - ABORT"; exit 1; }
    CFG_SHA=$(grep '^P_CONFIG_SHA=' "$PLAN" | cut -d= -f2)
    AS=$(sha256sum "$CFG" | awk '{print $1}')
    [ "$AS" = "$CFG_SHA" ] && echo "  P_CONFIG sha verified against the plan" || { say "  CONFIG SHA DRIFT ($AS vs $CFG_SHA) - ABORT"; exit 1; }
    say "arm $ARM boot verified (identity + the four route-C keys + the argv proof + the config sha); live on :8009"
    ;;

  leg1)
    EPID=$(enginepid) || { say "engine not running"; exit 1; }
    KEY="w2$ARM-pp239k-leg1"
    say "firing W2 arm $ARM LEG 1 (pp239k prefill + 512 tokens, --text-out the reply)"
    timeout 3600 "$PY" "$RPC/ab9_driver.py" --arm "w2$ARM" --leg "$KEY" --kind prefill \
        --ctx 323200 --prompt-file "$CORPUS" --max-tokens 512 --text-out "$RECORDS/$KEY-text.json" \
        --out "$RECORDS" --elog "$ELOG" --hlog "$HLOG" \
        --url http://127.0.0.1:8009/v1/chat/completions --engine-pid "$EPID"
    rc=$?
    say "leg1 rc $rc"
    [ -f "$RECORDS/$KEY.json" ] && "$PY" -c "
import json
d = json.load(open('$RECORDS/$KEY.json'))
print('  wall_s:', d.get('wall_s'), '| sha256:', str(d.get('sha256'))[:16], '| max_swap:', d.get('mem', {}).get('max_swap_used_mib'))
" || true
    exit $rc
    ;;

  stop)
    say "stopping W2 arm $ARM: TERM by /proc identity (the server FIRST)"
    for d in /proc/[0-9]*; do
      [ -r "$d/cmdline" ] || continue
      cl=$(tr '\0' ' ' < "$d/cmdline" 2>/dev/null)
      case "$cl" in
        *server.py*--config*"$CFG"*) kill -TERM "${d#/proc/}" 2>/dev/null && say "  TERM server ${d#/proc/}" ;;
      esac
    done
    EPID=$(enginepid) || { say "engine not running (already down); server TERM'd above"; sleep 3; rm -f "$SOCK" "$SOCK2"; exit 0; }
    kill -TERM "$EPID" 2>/dev/null && say "  TERM engine $EPID"
    for d in /proc/[0-9]*; do
      [ -r "$d/exe" ] || continue
      exe=$(readlink -f "$d/exe" 2>/dev/null) || continue
      [ "$exe" = "$(readlink -f "$HELPER")" ] && kill -TERM "${d#/proc/}" 2>/dev/null && say "  TERM helper ${d#/proc/}"
    done
    for i in $(seq 1 12); do
      enginepid >/dev/null 2>&1 || { say "quiet after ~$((i*5))s"; rm -f "$SOCK" "$SOCK2"; exit 0; }
      sleep 5
    done
    EPID=$(enginepid) || { say "quiet"; rm -f "$SOCK" "$SOCK2"; exit 0; }
    say "NOT QUIET - KILL engine $EPID"
    kill -KILL "$EPID" 2>/dev/null || true
    sleep 3
    enginepid >/dev/null 2>&1 && { say "STILL NOT QUIET"; exit 1; }
    rm -f "$SOCK" "$SOCK2"
    say "quiet after KILL (conversation cache $CONVCACHE preserved for boot 2)"
    ;;

  leg2)
    EPID=$(enginepid) || { say "engine not running - boot 2 first"; exit 1; }
    KEY="w2$ARM-pp239k-leg1"
    REPLY="$RECORDS/$KEY-text.json"
    [ -f "$REPLY" ] || { say "missing leg-1 reply $REPLY"; exit 2; }
    say "firing W2 arm $ARM LEG 2 (the faithful [user, assistant, user] body - the disk restore must fire)"
    E0=$(grep -ac 'engine started:' "$ELOG" 2>/dev/null || echo 0)
    E0=$(( ${E0:-0} + 1 ))
    timeout 3600 bash -c "'$PY' '$ROOT/bench/fault-va/w2_leg2_body_20261207.py' '$CORPUS' '$REPLY' | curl -sS -m 3500 -X POST http://127.0.0.1:8009/v1/chat/completions -H 'Content-Type: application/json' -d @- -o '$RECORDS/w2$ARM-leg2-reply.json' -w 'http=%{http_code} wall=%{time_total}s\n'"
    rc=$?
    say "leg2 rc $rc; HTTP line above; reply saved to $RECORDS/w2$ARM-leg2-reply.json"
    sleep 2
    say "the leg-2 window evidence (from engine-started #$E0):"
    tail -n +1 "$ELOG" | tr -d '\0' | awk -v RS='engine started:' 'NR >= '$E0'' | grep -a 'restored\|state hash\|mount\|conversation cache' | head -12
    exit $rc
    ;;

  verdict)
    say "W2 arm $ARM verdict evidence (the full leg-2 window + the hash lines):"
    tail -n +1 "$ELOG" | tr -d '\0' | awk -v RS='engine started:' 'NR >= 2' | grep -a 'restored\|state hash\|mount' | head -16
    echo
    say "arm $ARM leg-1 record:"
    [ -f "$RECORDS/w2$ARM-pp239k-leg1.json" ] && "$PY" -c "
import json
d = json.load(open('$RECORDS/w2$ARM-pp239k-leg1.json'))
print('  wall_s:', d.get('wall_s'), '| reply sha:', str(d.get('sha256'))[:16])
" || echo "  (no leg-1 record)"
    ;;
esac