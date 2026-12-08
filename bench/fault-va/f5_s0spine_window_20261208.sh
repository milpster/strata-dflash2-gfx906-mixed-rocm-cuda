#!/usr/bin/env bash
# f5_s0spine_window_20261208.sh - the F5/S0-spine leg runner (the P2b go/no-go input).
#
# The 9 boots: spec{1,4,8} x boot{1,2,3}, each a --serve STDIN-RESIDENT engine session
# (quant_quality.py prompt mode; the patched driver drains the post-QUIT end-of-run
# summary into <out>/summary.txt - THE readout). The F5 arm configs carry the champion
# tuple byte-carried with one flag pair each (--spec N --spec-min-p 0 --draft-conf 0)
# and the champion helper sockets, so the champion-pin helper (9d16742d) must listen
# there first. NO port binds (the 8009 rule governs ports only). Same helper, same
# argv, same sockets across all 9 boots - the arms differ ONLY by the config.
#
# usage: f5_s0spine_window_20261208.sh helper-start
#        f5_s0spine_window_20261208.sh leg N B     (N in 1 4 8; B in 1 2 3)
#        f5_s0spine_window_20261208.sh helper-stop
set -uo pipefail
cd /mnt/srcds/Strata || exit 1
ROOT=/mnt/srcds/Strata
BASE="$ROOT/bench/fault-va/out/f5-s0spine-arms"
HELPER="$ROOT/run/candidate-pin-20261207-p8ab/rpcw-cuda/strata-expert-helper"
SOCK="$ROOT/run/prod-iq3xxs-ud-mixed.sock"
SOCK2="$ROOT/run/prod-iq3xxs-ud-mixed2.sock"
HLOG="$BASE/helper.log"

say() { echo "[$(date +%H:%M:%S)] $*"; }

helperpid() {
  for d in /proc/[0-9]*; do
    [ -r "$d/exe" ] || continue
    exe=$(readlink -f "$d/exe" 2>/dev/null) || continue
    [ "$exe" = "$(readlink -f "$HELPER")" ] && { basename "$d"; return 0; }
  done
  return 1
}

cmd=${1:?usage: helper-start|leg N B|helper-stop}

case "$cmd" in
  helper-start)
    mkdir -p "$BASE"
    rm -f "$SOCK" "$SOCK2"
    say "starting the champion-pin helper on the champion sockets"
    env -i STRATA_HELPER_REPLY_TIMEOUT_MS=600000 \
        PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
        HOME=/home/srcds TERM=dumb \
        setsid nohup "$HELPER" \
        --pack /mnt/srcds/ai/iq3xxs-ud \
        --experts ../Qwen3.8-Flash-Next-UD-IQ3_XXS-00002-of-00004.gguf \
        --device 0 --slots 4600 --reserve-mib 0 \
        --timeout 63115200000 --begin-timeout 63115200000 \
        --socket "$SOCK" --fill-mib "${STRATA_PROD_HELPER_FILL_MIB:-7500}" --socket2 "$SOCK2" \
        >> "$HLOG" 2>&1 < /dev/null &
    for i in $(seq 1 120); do
      grep -q 'expert-helper: listening on' "$HLOG" 2>/dev/null && { say "helper listening (~$((i))s)"; break; }
      sleep 1
    done
    grep -q 'expert-helper: listening on' "$HLOG" 2>/dev/null || { say "HELPER NOT LISTENING"; tail -5 "$HLOG"; exit 1; }
    helperpid && say "helper pid $(helperpid)"
    ;;
  helper-stop)
    HPID=$(helperpid) || { say "helper not running"; rm -f "$SOCK" "$SOCK2"; exit 0; }
    say "TERM helper $HPID"
    kill -TERM "$HPID" 2>/dev/null || true
    for i in $(seq 1 12); do
      helperpid >/dev/null 2>&1 || { say "helper quiet after ~$((i*5))s"; rm -f "$SOCK" "$SOCK2"; exit 0; }
      sleep 5
    done
    kill -KILL "$(helperpid)" 2>/dev/null || true
    sleep 2
    rm -f "$SOCK" "$SOCK2"
    say "helper stopped"
    ;;
  leg)
    N=${2:?spec width 1|4|8}
    B=${3:?boot number 1|2|3}
    CFG="$ROOT/bench/fault-va/out/f5-s0spine-configs/f5-arm-spec$N.json"
    OUT="$BASE/spec$N/boot$B"
    [ -f "$CFG" ] || { say "missing config $CFG"; exit 2; }
    helperpid >/dev/null 2>&1 || { say "the helper is not running - helper-start first"; exit 2; }
    say "F5 leg spec$N boot$B (out $OUT)"
    timeout 3000 "$ROOT/.venv/bin/python" "$ROOT/tools/quant_quality.py" prompt \
        --config "$CFG" --out "$OUT" --ids "$ROOT/data/quant_quality/v1/set.ids.json"
    rc=$?
    say "leg spec$N boot$B rc $rc"
    if [ -f "$OUT/summary.txt" ]; then
      echo "--- summary.txt:"
      cat "$OUT/summary.txt"
    else
      say "NO summary.txt (capture failed?)"
    fi
    exit $rc
    ;;
esac