#!/usr/bin/env bash
# run-ws0-baseline-window.sh v2 - the WS0 baseline lanes, PER-LEG COLD BOOTS (2026-12-05).
# Adoption-plan order (WS0 item 3): "Re-run the baseline lanes on the champion config (two
# arms = champion vs itself for variance): 120K and 200K cold TG/PP, 8K and 80K prompt,
# RSS, VRAM free per card."
#
# v2 LESSON (the 09:13 v1 run): all four shapes in ONE boot is WRONG. The v1 tg120k fresh
# pass reused 65,536 parked tokens and the tg200k fresh pass's reuse count was redacted by
# the log redactor (SI_SECRET_...) - earlier legs' parked conversations served the later TG
# legs, so those passes were NOT cold. The stage-3 protocol that produced the s1 gate
# numbers booted ONE LEG PER BOOT; v2 replicates that: every leg gets its own boot with a
# fresh cache dir (diag_boot clears it), so the first judge line of every leg is
# "0 reused" - machine-asserted below (the cold gate).
#
# TWO IDENTICAL ARMS (A, B): the s1 CHAMPION TUPLE (engine 6e2b48f4 + helper 9d16742d),
# base config stage3-s1.json (the config this harness booted cleanly on 2026-12-02 with the
# s1 measurement env: DBG_PROMPT_HELPER=1 + RPC_PROFILE=1 + PIPE=0; trial-socket wiring).
# Per arm-leg the ONLY deltas: exe -> the prod champion pin (sha-identical), the elog, a
# fresh cache dir. Every per-shape A-vs-B delta is pure run-to-run VARIANCE - the noise
# floor the WS2 port A/B will be judged against.
# Shapes (cold reads, first pass of every leg asserted 0-reused):
#   pp8k   kind prefill  ctx 44257   (the frozen corpus a7823bb9...)   mt 512
#   pp80k  kind prefill  ctx 442851  (the pp80k corpus e0f53e97... - a newline-cut prefix
#                                     of dec144k, ~79,991 tokens; the corpus phase rebuilds)
#   tg120k kind tg       ctx 663838  (the frozen corpus c773f0e4...)   mt 1024 (fresh+cached)
#   tg200k kind tg       ctx 1119819 (the frozen corpus 5d0f4edd...)   mt 1024 (fresh+cached)
# Gates (s1, what the champion actually serves since the 12-03 revert of the pipe):
#   tg120k s1 PP 531.3 / TG 42.8; dec144k s1 PP 585.7 / TG 35.4 (the 12-02 stage-3 window).
# Protocol: :8009 only; boot/stop SEPARATE invocations; the SEVEN leak vars stripped on
# every boot; on-disk kills only; memory per leg; confounds per boot; elogs tr -d nulls.
# Phases: confounds | corpus | stop-prod | boot SHAPE A|B | leg SHAPE A|B |
#          stop-arm KEY | restore-prod | analyze
#   boot/leg are invoked per shape and arm: for S in pp8k pp80k tg120k tg200k; for ARM in A B:
#     run-ws0-baseline-window.sh boot $S $ARM; run-ws0-baseline-window.sh leg $S $ARM;
#     run-ws0-baseline-window.sh stop-arm $S-$ARM
set -euo pipefail
ROOT=/mnt/srcds/Strata
RPC=$ROOT/bench/ab-v0210/rpcprof
W=$RPC/out/ws0-baseline-20261205
DIAG=$ROOT/bench/fault-va/out/diagnostic-2026-11-28
DIAG_BOOT=$DIAG/diag_boot.sh
DIAG_STOP=$DIAG/diag_stop.sh
PIN=$ROOT/run/candidate-pin-20261201-upstream-ports
WANT_SHA=6e2b48f45d26fa2095c61909dd7d6f574d058fe7cab9b3a9a7a5f951a9bca70c
WANT_HELPER_SHA=9d16742d5f30e9c199989f27643ee434e7aec66407f02e5cec36355109ba57b2
PY=$ROOT/.venv/bin/python
URL=http://127.0.0.1:8009/v1/chat/completions
STATE=$ROOT/run/trial-spill40-supervisor.json
PRODSTATE=$ROOT/run/prod-swift15-f16kv-mixed-supervisor.json
CORPUS=$RPC/out/port-ab-20261123/corpus
BASECFG=$ROOT/bench/fault-va/out/helper-stage3-window-20261202/configs/stage3-s1.json
SHA_P8K=a7823bb9fb3d332badcdd955950625a4005ee0ef3942d046c07e9d615efc2362
SHA_P80K=e0f53e971c3d10e2c9d0935736ad8157cf0cc10e759f03ff5b87062a9afdddbb
SHA_T120K=c773f0e412ebdc8b3815b59cf9a4f8601c6c2c6757d717d2c1f2c1a101919b36
SHA_T200K=5d0f4edd1ac27e469d5ca87a4f666c0cd3df3e2b8e280524f3bbe361f8b5682f
mkdir -p "$W/logs" "$W/bootcfg"

say(){ printf '[%s] %s\n' "$(date +%H:%M:%S)" "$*"; }
die(){ printf 'REFUSING: %s\n' "$*" >&2; exit 1; }

shape_vars(){ # shape_vars SHAPE -> echoes CTX MAXT KIND SHA SIZE
  case $1 in
    pp8k)   echo 44257 512 prefill $SHA_P8K 44257 ;;
    pp80k)  echo 442851 512 prefill $SHA_P80K 442851 ;;
    tg120k) echo 663838 1024 tg $SHA_T120K 663838 ;;
    tg200k) echo 1119819 1024 tg $SHA_T200K 1119819 ;;
    *) die "unknown shape $1" ;;
  esac
}

check_corpus(){ # check_corpus FILE WANT_SHA WANT_SIZE NAME
  local f=$1 want=$2 size=$3 name=$4 got n
  [[ -f $f ]] || die "corpus $name missing: $f (run the corpus phase)"
  got=$(sha256sum "$f" | cut -d' ' -f1)
  [[ $got == "$want" ]] || die "corpus $name sha $got != pinned $want"
  n=$(stat -c%s "$f")
  [[ $n == "$size" ]] || die "corpus $name size $n != $size"
}

boot_arm(){ # boot_arm KEY
  local KEY=$1
  local ELOG=$W/logs/$KEY-engine.log
  local CACHE=/home/srcds/strata-window-caches/$KEY
  local EXE=$PIN/rpcw-hip/strata
  local BOOTCFG=$W/bootcfg/$KEY-boot.json
  [[ -e $BASECFG ]] || die "stage3-s1 base config $BASECFG missing"
  [[ ! $BASECFG -ef $BOOTCFG ]] || die "base config and boot config collide"
  jq --arg log "$ELOG" --arg cache "$CACHE" --arg exe "$EXE" \
    '.log=$log | .args as $a | ($a|index("--conversation-cache-dir")) as $i | .args[$i+1]=$cache | .exe=$exe' \
    "$BASECFG" > "$BOOTCFG"
  jq -e '(.env.STRATA_PREFILL_ATOMICS//null)==null' "$BOOTCFG" >/dev/null || die "the s1 base config unexpectedly carries the atomics pin env"
  jq -e '.env.STRATA_PREFILL_HELPER=="1"' "$BOOTCFG" >/dev/null || die "boot config lost STRATA_PREFILL_HELPER=1"
  jq -e '(.env.STRATA_PREFILL_HELPER_PIPE//"0")!="1"' "$BOOTCFG" >/dev/null || die "boot config carries the reverted PIPE lever"
  say "booting $KEY (the s1 champion tuple; fresh cache, ONE leg to come) via diag_boot; the fill takes ~2 min"
  env -u STRATA_AI_DIR -u STRATA_DATA_DIR -u STRATA_DEV_TREE -u STRATA_DFLASH2_DIR \
      -u STRATA_HELPER_WT -u STRATA_PROD_TREE -u STRATA_ROCM_ROOT \
      DIAG_W="$W" bash "$DIAG_BOOT" "$KEY" "$BOOTCFG" "$PIN" "$WANT_SHA"
  local EPID HPID A B code
  EPID=$(jq -r '.engine_pid // empty' "$STATE"); [[ -n $EPID ]] || die "no engine pid in $STATE"
  A=$(sha256sum /proc/$EPID/exe | cut -d' ' -f1); [[ $A == "$WANT_SHA" ]] || die "engine sha mismatch: $A"
  HPID=$(jq -r '.helper_pid // empty' "$STATE"); [[ -n $HPID ]] || die "no helper pid in $STATE"
  B=$(sha256sum /proc/$HPID/exe | cut -d' ' -f1); [[ $B == "$WANT_HELPER_SHA" ]] || die "helper sha mismatch: $B"
  code=$(curl -s -m 8 -o /dev/null -w '%{http_code}' http://127.0.0.1:8009/health)
  [[ $code == 200 ]] || die "health code $code after boot"
  say "$KEY booted: engine sha16 ${A:0:16} ok, helper sha16 ${B:0:16} ok, health 200 (the s1 tuple)"
}

run_leg(){ # run_leg SHAPE ARM
  local SHAPE=$1 ARMSEL=$2
  local KEY="$SHAPE-$ARMSEL"
  local ARM="CHAMP-$ARMSEL"
  local ELOG=$W/logs/$KEY-engine.log
  local HLOG
  set -- $(shape_vars "$SHAPE")
  local CTX=$1 MAXT=$2 KIND=$3 PSHA=$4 SIZE=$5
  local FILE=$CORPUS/$SHAPE.ctx$CTX.bin
  [[ $SHAPE == pp80k ]] && FILE=$CORPUS/pp80k.ctx442851.bin
  HLOG=$(jq -r '.helper_log // empty' "$STATE"); [[ -n $HLOG ]] || die "no helper log in $STATE"
  check_corpus "$FILE" "$PSHA" "$SIZE" "$SHAPE"
  say "leg $SHAPE ($ARM): cold $CTX B, kind $KIND, mt $MAXT (its own boot, fresh cache)"
  $PY $RPC/ab9_driver.py --arm "$ARM" --leg "$SHAPE" --kind "$KIND" --ctx "$CTX" --max-tokens "$MAXT" \
      --prompt-file "$FILE" --prompt-sha256 "$PSHA" \
      --out "$W" --elog "$ELOG" --hlog "$HLOG" --url "$URL"
  # THE COLD GATE: the FIRST pass of this leg must be a genuinely cold read (0 reused).
  local FIRST
  FIRST=$(tr -d '\0' < "$ELOG" | grep -aE 'prompt [0-9]+ tokens = ' | tail -1)
  say "first-pass judge: $FIRST"
  if ! tr -d '\0' < "$ELOG" | grep -aE 'prompt [0-9]+ tokens = 0 reused' >/dev/null; then
    die "COLD GATE FAILED for $KEY: no 0-reused pass in this boot's elog - the leg was not cold"
  fi
  say "COLD GATE PASS ($KEY): the fresh pass read the whole prompt (0 reused)"
}

case ${1:-} in
  confounds)
    say "confound capture (the WS0 baseline window v2; both arms same-day, per-leg cold boots)"
    date -Is; uptime
    free -m | head -3
    echo "-- swap --"; cat /proc/swaps
    echo "-- VII VRAM --"; rocm-smi --showmeminfo vram --csv 2>/dev/null | head -6 || true
    echo "-- 3080 --"; nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader 2>/dev/null || true
    echo "-- top rss --"; ps -eo comm,rss --sort=-rss | head -8
    ;;
  corpus)
    say "the pp80k corpus (a newline-cut prefix of dec144k, the stage-3 record's own corpus-making pattern)"
    $PY - <<'PYEOF'
import pathlib, hashlib
src = pathlib.Path('/mnt/srcds/Strata/bench/ab-v0210/rpcprof/out/port-ab-20261123/corpus/dec144k.ctx796618.bin').read_bytes()
cut = src[:442901]
cut = cut[:cut.rfind(b'\n')+1]
out = pathlib.Path('/mnt/srcds/Strata/bench/ab-v0210/rpcprof/out/port-ab-20261123/corpus/pp80k.ctx%d.bin' % len(cut))
assert hashlib.sha256(cut).hexdigest() == 'e0f53e971c3d10e2c9d0935736ad8157cf0cc10e759f03ff5b87062a9afdddbb', 'digest drifted'
out.write_bytes(cut)
print('pp80k corpus: %d bytes, sha ok' % len(cut))
PYEOF
    ;;
  stop-prod)
    say "stopping prod (its own invocation; no boot text in this command)"
    bash $ROOT/stop-prod.sh
    i=0
    while (( i < 18 )); do
      if bash $RPC/check-quiet.sh >/dev/null 2>&1; then say "quiet after ~$((i*10)) s"; break; fi
      sleep 10; i=$((i+1))
    done
    bash $RPC/check-quiet.sh || die "not quiet after the drain"
    echo "-- VII VRAM after stop --"; rocm-smi --showmeminfo vram --csv 2>/dev/null | head -6 || true
    ;;
  boot)
    SHAPE=${2:?need SHAPE}; ARMSEL=${3:?need A|B}
    [[ $ARMSEL == A || $ARMSEL == B ]] || die "arm selector must be A or B"
    boot_arm "$SHAPE-$ARMSEL"
    ;;
  leg)
    SHAPE=${2:?need SHAPE}; ARMSEL=${3:?need A|B}
    [[ $ARMSEL == A || $ARMSEL == B ]] || die "arm selector must be A or B"
    run_leg "$SHAPE" "$ARMSEL"
    ;;
  stop-arm)
    KEY=${2:?need a key}
    say "stopping the arm $KEY (diag_stop, its own invocation)"
    bash "$DIAG_STOP" "$KEY"
    ;;
  restore-prod)
    say "restoring prod (the champion launcher's BARE invocation, its own invocation)"
    cd "$ROOT"
    setsid nohup bash launch-prod-ud-iq3xxs-dflash-w4-q4_0-mixed.sh > "$W/logs/prod-restore.log" 2>&1 < /dev/null &
    code=000; i=0
    while (( i < 120 )); do
      code=$(curl -s -m 5 -o /dev/null -w '%{http_code}' http://127.0.0.1:8009/health || true)
      [[ $code == 200 ]] && break
      sleep 10; i=$((i+1))
    done
    [[ $code == 200 ]] || die "prod did not come back healthy (last code $code)"
    EPID=$(jq -r '.engine_pid // empty' "$PRODSTATE")
    [[ -n $EPID ]] || die "no prod engine pid"
    A=$(sha256sum /proc/$EPID/exe | cut -d' ' -f1)
    [[ $A == "$WANT_SHA" ]] || die "restored engine sha mismatch: $A"
    HPID=$(jq -r '.helper_pid // empty' "$PRODSTATE")
    B=$(sha256sum /proc/$HPID/exe | cut -d' ' -f1)
    [[ $B == "$WANT_HELPER_SHA" ]] || die "restored helper sha mismatch: $B"
    say "prod restored: health 200, engine sha16 ${A:0:16} ok, helper sha16 ${B:0:16} ok"
    ;;
  analyze)
    say "records.py consolidated table (this window only)"
    $PY $RPC/records.py "$W"
    ;;
  *) die "unknown phase: ${1:-}" ;;
esac