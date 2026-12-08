#!/usr/bin/env bash
# p8ab4_window_20261208.sh - the P8-4 A/B window (STRATA_HC_PERSIST on vs off).
#
# Route: port_ab_boot.sh --pair-child with hand-written plans (the diag_boot route,
# source-verified this session). The two ARMs differ by EXACTLY ONE env key
# (STRATA_HC_PERSIST) in otherwise byte-identical configs derived from the
# pre-authored p8ab bootcfgs; the path fields (log/sockets) are repointed per arm
# (boot wiring, named in the journal as the only deviation from the authored files).
#
# Both arms: engine = the p8ab pin (37963ec2d8584560...), helper = the champion
# (9d16742d..., the patient build, digest-verified), port 8009, the pp80k corpus
# (442851 B, sha e0f53e97...), ab9_driver --kind prefill --max-tokens 512 (the
# 2*lent tps-leg protocol: read + generation tps from the same leg).
#
# usage: p8ab4_window_20261208.sh prep A|B     write the arm config + plan
#        p8ab4_window_20261208.sh boot A|B     fire the pair-child boot, wait health,
#                                               pin affinity, prove identity (/proc)
#        p8ab4_window_20261208.sh leg A|B      fire the pp80k tps leg
#        p8ab4_window_20261208.sh stop A|B     TERM the pair by /proc identity, verify quiet
#        p8ab4_window_20261208.sh enginepid    print the engine pid (or empty)
# Stop and boot are SEPARATE invocations (the standing rule).
set -uo pipefail
cd /mnt/srcds/Strata || exit 1
ROOT=/mnt/srcds/Strata
PY="$ROOT/.venv/bin/python"
RPC="$ROOT/bench/ab-v0210/rpcprof"
BASE="$ROOT/bench/fault-va/out/gpu-window-20261207/p8ab"
PIN="$ROOT/run/candidate-pin-20261207-p8ab"
ENGINE="$PIN/rpcw-hip/strata"
HELPER="$ROOT/run/fsclamp-bin/rpcw-cuda/strata-expert-helper-patient"
WORK="$BASE/work"
CORPUS="$RPC/out/port-ab-20261123/corpus/pp80k.ctx442851.bin"
AUTHORED_ON="$ROOT/bench/fault-va/out/gpu-window-20261207/bootcfg/p8ab-hc-persist-on-boot.json"
AUTHORED_OFF="$ROOT/bench/fault-va/out/gpu-window-20261207/bootcfg/p8ab-hc-persist-off-boot.json"
ENGINE_SHA=37963ec2d85845600d77d81aad207d489d95ad0d61d449fd19057fb8a09ba968
HELPER_SHA=9d16742d5f30e9c199989f27643ee434e7aec66407f02e5cec36355109ba57b2

say() { echo "[$(date +%H:%M:%S)] $*"; }

armcase() {
  case "$1" in
    A) ARM=A; KNOB=1 ;;
    B) ARM=B; KNOB=0 ;;
    *) echo "arm must be A or B" >&2; exit 2 ;;
  esac
}

enginepid() {
  for d in /proc/[0-9]*; do
    [ -r "$d/exe" ] || continue
    exe=$(readlink -f "$d/exe" 2>/dev/null) || continue
    [ "$exe" = "$(readlink -f "$ENGINE")" ] && { basename "$d"; return 0; }
  done
  return 1
}

cmd=${1:?usage: prep|boot|leg|stop|enginepid A|B}
shift || true
case "$cmd" in
  enginepid) enginepid || true; exit 0 ;;
esac
armcase "${1:?arm A or B}"
CFG="$BASE/bootcfg/p8ab-$ARM-hc-persist-run.json"
PLAN="$BASE/run/p8ab-$ARM.env"
SOCK="$BASE/run/pa-p8ab-$ARM.sock"
SOCK2="$BASE/run/pa-p8ab-$ARM-2.sock"
ELOG="$BASE/logs/p8ab-$ARM.engine.log"
HLOG="$BASE/logs/p8ab-$ARM-helper.log"
BLOG="$BASE/logs/p8ab-$ARM-boot.log"
CHILDLOG="$BASE/logs/p8ab-$ARM-child.log"
CACHE="$BASE/cache/p8ab-$ARM"
RECORDS="$BASE/records"

case "$cmd" in
  prep)
    mkdir -p "$BASE/bootcfg" "$BASE/run" "$BASE/logs" "$BASE/cache" "$RECORDS" "$WORK"
    ln -sfn "$ROOT/v0215/serve" "$WORK/serve"
    [ -e "$WORK/serve/server.py" ] || { echo "missing $WORK/serve/server.py"; exit 1; }
    SRC=$([ "$KNOB" = 1 ] && echo "$AUTHORED_ON" || echo "$AUTHORED_OFF")
    "$PY" - "$SRC" "$CFG" "$ELOG" "$SOCK" "$SOCK2" "$KNOB" <<'PYEOF'
import json, sys
src, dst, elog, sock, sock2, knob = sys.argv[1:7]
c = json.load(open(src))
c["log"] = elog
c["expert_helper_socket"] = sock
c["expert_helper_socket2"] = sock2
note = c.get("trial_note", "")
c["trial_note"] = note + " | P8-4 WINDOW BOOT 2026-12-08: log/sockets repointed per arm (boot wiring - the ONLY deviation from the authored bootcfg; env + args byte-carried)"
json.dump(c, open(dst, "w"), indent=1)
print("wrote", dst)
kn = c.get("env", {}).get("STRATA_HC_PERSIST")
print("env STRATA_HC_PERSIST:", "ABSENT" if kn is None else kn, "| env keys:", len(c.get("env", {})))
PYEOF
    CFG_SHA=$(sha256sum "$CFG" | awk '{print $1}')
    cat > "$PLAN" <<PLANEOF
P_BOOT_ID=p8ab-$ARM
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
P_HELPER_ENV=(STRATA_HELPER_REPLY_TIMEOUT_MS=600000 PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin HOME=/home/srcds TERM=dumb)
PLANEOF
    say "plan written: $PLAN"
    ;;

  boot)
    [ -f "$PLAN" ] || { say "no plan - run prep first"; exit 2; }
    { [ -e "$SOCK" ] || [ -e "$SOCK2" ]; } && { say "socket exists - run stop/clean first"; exit 2; }
    ss -ltn "sport = :8009" | grep -q 8009 && { say "port 8009 occupied"; exit 2; }
    rm -rf "$CACHE"; mkdir -p "$CACHE" "$(dirname "$HLOG")"
    rm -f -- "$ELOG"
    sha256sum -c "$PIN/SHA256SUMS" >/dev/null || { say "PIN DIGEST MISMATCH"; exit 2; }
    say "booting arm $ARM (pair-child, plan $PLAN)"
    env -u STRATA_PTR_GUARD_ABORT -u STRATA_PTR_GUARD -u STRATA_REFILL_BLOCKING \
        -u AMD_SERIALIZE_KERNEL -u AMD_SERIALIZE_COPY -u STRATA_RAM_BUDGET_MIB \
        -u STRATA_POOL_NOHUGEPAGE \
        LD_LIBRARY_PATH=/home/srcds/rocm-gfx906-xnack/lib:/opt/rocm-6.1.0/lib \
        HSA_OVERRIDE_GFX_VERSION=9.0.6 HSA_USERPTR_FOR_PAGED_MEM=0 \
        PORT_AB_PLAN="$PLAN" setsid nohup bash "$RPC/port_ab_boot.sh" --pair-child \
        > "$CHILDLOG" 2>&1 < /dev/null &
    h=""
    for i in $(seq 1 60); do
      h=$(curl -fsS -m 3 http://127.0.0.1:8009/health 2>/dev/null | head -c 12 || true)
      [ -n "$h" ] && { say "healthy after ~$((i*5))s"; break; }
      sleep 5
    done
    [ -n "$h" ] || { say "NOT HEALTHY - child log tail:"; tail -5 "$CHILDLOG"; exit 1; }
    EPID=$(enginepid) || { say "engine pid not found"; exit 1; }
    say "engine pid $EPID"
    "$PY" "$ROOT/tools/mixed_gpu/staging_affinity.py" apply --pid "$EPID" \
        --cpus 3,5,7,9,11,13,15 --snapshot "$BASE/run/affinity-p8ab-$ARM.json" || say "AFFINITY APPLY FAILED (continuing)"
    say "identity proof:"
    echo "  /proc/$EPID/exe -> $(readlink -f /proc/$EPID/exe)"
    ES=$(sha256sum "$(readlink -f /proc/$EPID/exe)" | awk '{print $1}')
    echo "  engine sha: $ES"
    [ "$ES" = "$ENGINE_SHA" ] && echo "  ENGINE SHA OK (37963ec2...)" || { echo "  ENGINE SHA MISMATCH"; exit 1; }
    if tr '\0' '\n' < "/proc/$EPID/environ" | grep -E '^STRATA_HC_PERSIST='; then
      echo "  knob PRESENT in the engine environ"
    else
      echo "  knob ABSENT from the engine environ"
    fi
    tr '\0' '\n' < "/proc/$EPID/environ" | grep -E '^STRATA_GEN_ANCHOR=|^STRATA_RAM_BUDGET_MIB=|^HSA_USERPTR_FOR_PAGED_MEM=' | sed 's/^/  /'
    if [ "$ARM" = A ]; then
      tr '\0' '\n' < "/proc/$EPID/environ" | grep -q '^STRATA_HC_PERSIST=1$' || { say "ARM A WITHOUT THE KNOB - ABORT"; exit 1; }
    fi
    if [ "$ARM" = B ]; then
      tr '\0' '\n' < "/proc/$EPID/environ" | grep -q '^STRATA_HC_PERSIST=' && { say "ARM B WITH THE KNOB - ABORT"; exit 1; }
    fi
    say "arm $ARM boot verified; the pair is live on :8009"
    ;;

  leg)
    EPID=$(enginepid) || { say "engine not running"; exit 1; }
    KEY="p8ab$ARM-pp80k-37963ec2"
    say "firing the tps leg $KEY (pp80k, max-tokens 512)"
    timeout 3600 "$PY" "$RPC/ab9_driver.py" --arm "p8ab$ARM" --leg "$KEY" --kind prefill \
        --ctx 442851 --prompt-file "$CORPUS" --max-tokens 512 --text-out "$RECORDS/$KEY-text.json" \
        --out "$RECORDS" --elog "$ELOG" --hlog "$HLOG" \
        --url http://127.0.0.1:8009/v1/chat/completions --engine-pid "$EPID"
    rc=$?
    say "leg rc $rc; record:"
    [ -f "$RECORDS/$KEY.json" ] && "$PY" - "$RECORDS/$KEY.json" <<'PYEOF' || true
import json, sys
d = json.load(open(sys.argv[1]))
print('  wall_s:', d.get('wall_s'))
print('  sha256:', d.get('sha256'))
r = (d.get('requests') or [{}])[0]
for k in sorted(r):
    v = r[k]
    if isinstance(v, (int, float, str)) and ('tps' in k or 'tok' in k or k in ('wall_s','ms','seconds')):
        print(f'  {k}:', v)
print('  request keys:', sorted(r)[:20])
PYEOF
    exit $rc
    ;;

  stop)
    say "stopping arm $ARM: TERM by /proc identity (the server FIRST - it owns :8009 and outlives the engine)"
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
    say "quiet after KILL"
    ;;
esac