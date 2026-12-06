#!/usr/bin/env bash
# run-s1s3-ab-window.sh - the FRESH s1-vs-s3 A/B (2026-12-05, the castagna continuation).
# Purpose: re-measure the ONE recorded adoptable speedup (the s3 PIPE: 12-02, 200K cold TG
# +8.2%, 120K PP +4.7%, never worse; operator-reverted 12-03) same-day on the current state,
# feeding the operator's s3-vs-s1 re-target decision. The promotion stays the operator's word.
#
# Derived from run-ws0-baseline-window.sh v2 (the proven PER-LEG COLD BOOT protocol; the WS0
# floor was measured with it this morning). TWO ARMS, ONE BINARY, ONE ENV FIELD:
#   arm A = S1: stage3-s1.json verbatim (STRATA_PREFILL_HELPER_PIPE=0) - the champion tuple.
#   arm B = S3: the same config with .env.STRATA_PREFILL_HELPER_PIPE="1" (the ONLY delta;
#     the field-level config diff prod-config-champion-20261201-ports vs -20261202-pipe
#     verified 15:11: exactly that env line + metadata).
# Engine + helper: the champion pin (identical for both arms; the A/B is env-only).
# Shapes (the WS0 corpus, frozen shas, machine-asserted cold gate):
#   pp8k prefill 44257 / pp80k prefill 442851 / tg120k tg 663838 mt1024 / tg200k tg 1119819.
# BOOT ORDER (the oracle's WS0 ruling R1/R2, adopted): ALTERNATING - pp8k A,B; pp80k A,B;
#   tg120k B,A; tg200k B,A (the WS0 window confounded arm with time-of-day; do not repeat).
# Gates: the WS0 variance floor (per-shape observed max n=1: pp8k 1.10 / pp80k 0.22 /
#   tg120k 0.22 / tg200k 0.08 PP; dTG <= 0.6); the re-run rule: any cell inside 1.5x its own
#   floor is NOT a verdict - re-run it. The 12-02 s3 expectations: tg200k TG +8.2%,
#   tg120k TG ~+1%, PP small +, never worse.
# Protocol: :8009 only; boot/stop SEPARATE invocations; the SEVEN leak vars stripped; on-disk
#   kills only; memory per leg (ab9_driver's mem block); confounds per boot; elogs tr -d nulls;
#   restore-prod after (the standing occupation rule).
# Phases: confounds | corpus | stop-prod | boot SHAPE A|B | leg SHAPE A|B | stop-arm KEY |
#          restore-prod | analyze
set -euo pipefail
ROOT=/mnt/srcds/Strata
RPC=$ROOT/bench/ab-v0210/rpcprof
W=$RPC/out/s1s3-ab-20261205
DIAG=$ROOT/bench/fault-va/out/diagnostic-2026-11-28
DIAG_BOOT=$DIAG/diag_boot.sh
DIAG_STOP=$DIAG/diag_stop.sh
# PIN IDENTITY IS PARAMETERIZABLE (driver-gap fix 2026-12-05) so a later window can retarget the
# binary without editing this file. UNSET = today's champion pin, byte-identical behaviour.
#   WINDOW_PIN         the launcher's BIN DIR. The launcher and diag_boot.sh append
#                      rpcw-hip/strata and rpcw-cuda/strata-expert-helper to it, so it is a
#                      directory, not the engine binary. A value that names the engine binary
#                      itself is accepted and normalised to its bin dir, because that is how a
#                      pin gets pasted; the resolved dir is printed at boot so the operator
#                      cannot be left guessing which tree was used.
#   WINDOW_ENGINE_SHA  the engine sha256 that pin's rpcw-hip/strata must digest to.
#   WINDOW_HELPER_SHA  the sha256 that pin's rpcw-cuda/strata-expert-helper must digest to.
#                      A retargeted pin ships its OWN helper, so this has to travel with it:
#                      left hardcoded, the boot dies at the helper sha assert, not at boot.
PIN=${WINDOW_PIN:-$ROOT/run/candidate-pin-20261201-upstream-ports}
case $PIN in */rpcw-hip/strata) PIN=${PIN%/rpcw-hip/strata};; esac
WANT_SHA=${WINDOW_ENGINE_SHA:-6e2b48f45d26fa2095c61909dd7d6f574d058fe7cab9b3a9a7a5f951a9bca70c}
WANT_HELPER_SHA=${WINDOW_HELPER_SHA:-9d16742d5f30e9c199989f27643ee434e7aec66407f02e5cec36355109ba57b2}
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
# CACHE DISK FLOOR (defect fix 2026-12-05). The contaminated tg200k-B boot ran the engine's
# idle-save into a full cache filesystem: "idle save skipped (disk cache: free-space refusal
# (6781 MiB plus a floor of 4096 MiB needed, 8100 MiB free))". The leg then served a foreign
# request while the cache could not park. The re-run must refuse to boot into that state
# instead of discovering it in the log afterwards. FLOOR is the engine's own 4096 MiB floor
# plus the leg's park need; override with WINDOW_DISK_FLOOR_MIB when a leg needs more.
WINDOW_DISK_FLOOR_MIB=${WINDOW_DISK_FLOOR_MIB:-16384}
mkdir -p "$W/logs" "$W/bootcfg"

say(){ printf '[%s] %s\n' "$(date +%H:%M:%S)" "$*"; }
die(){ printf 'REFUSING: %s\n' "$*" >&2; exit 1; }

cache_disk_floor(){ # cache_disk_floor CACHE_DIR -> refuse to boot when the cache FS is too full
  local dir=$1 avail
  [[ -n $dir ]] || die "cache disk floor: no cache dir resolved; cannot check free space"
  mkdir -p "$dir"
  # df -Pm: POSIX output, MiB, one line per filesystem. Available is field 4.
  avail=$(df -Pm "$dir" | awk 'NR==2 {print $4}')
  [[ $avail =~ ^[0-9]+$ ]] || die "cache disk floor: could not read free MiB for $dir (df gave '$avail')"
  say "cache disk: $avail MiB free on the filesystem holding $dir (floor $WINDOW_DISK_FLOOR_MIB MiB)"
  if (( avail < WINDOW_DISK_FLOOR_MIB )); then
    die "CACHE DISK FLOOR FAILED for $dir: $avail MiB free < $WINDOW_DISK_FLOOR_MIB MiB floor. The 2026-12-05 tg200k-B leg hit 'idle save skipped (disk cache: free-space refusal (6781 MiB plus a floor of 4096 MiB needed, 8100 MiB free))' and then served a foreign request; this boot is refused rather than measured into that state. Free space under /home/srcds/strata-window-caches or lower WINDOW_DISK_FLOOR_MIB."
  fi
}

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
  [[ $n == "$size" ]] || die "corpus $name size $n != size $size"
}

boot_arm(){ # boot_arm SHAPE ARMSEL  (ARMSEL A -> S1 PIPE=0; B -> S3 PIPE=1)
  local SHAPE=$1 ARMSEL=$2
  # CONTROL_KEY_SUFFIX (G3 phase-1 A/A control 2026-12-06): appended to the key so repeated
  # legs of one shape/arm never overwrite each other - the record, elog, bootcfg, window
  # cache, texts dir and the STRATA_DUMP_FIRST_LOGITS base all derive from this KEY (the
  # engine's dump counter fl_n restarts at 0 every boot, so the dump base MUST be per-boot
  # = per-key). Unset = byte-identical behaviour (the one-leg-per-shape protocol).
  local KEY="$SHAPE-$ARMSEL${CONTROL_KEY_SUFFIX:-}"
  local ELOG=$W/logs/$KEY-engine.log
  local CACHE=/home/srcds/strata-window-caches/$KEY
  local EXE=$PIN/rpcw-hip/strata
  local BOOTCFG=$W/bootcfg/$KEY-boot.json
  [[ -e $BASECFG ]] || die "stage3-s1 base config $BASECFG missing"
  [[ ! $BASECFG -ef $BOOTCFG ]] || die "base config and boot config collide"
  jq --arg log "$ELOG" --arg cache "$CACHE" --arg exe "$EXE" \
    '.log=$log | .args as $a | ($a|index("--conversation-cache-dir")) as $i | .args[$i+1]=$cache | .exe=$exe' \
    "$BASECFG" > "$BOOTCFG"
  jq -e '(.env.STRATA_PREFILL_ATOMICS//null)==null' "$BOOTCFG" >/dev/null || die "the base config unexpectedly carries the atomics pin env"
  jq -e '.env.STRATA_PREFILL_HELPER=="1"' "$BOOTCFG" >/dev/null || die "boot config lost STRATA_PREFILL_HELPER=1"
  local WANTPIPE
  if [[ $ARMSEL == B ]]; then
    # THE S3 ARM: the one env field that defines it.
    jq '.env.STRATA_PREFILL_HELPER_PIPE="1"' "$BOOTCFG" > "$BOOTCFG.s3" && mv "$BOOTCFG.s3" "$BOOTCFG"
    jq -e '.env.STRATA_PREFILL_HELPER_PIPE=="1"' "$BOOTCFG" >/dev/null || die "S3 boot config lost the PIPE lever"
    WANTPIPE=1
  else
    jq -e '(.env.STRATA_PREFILL_HELPER_PIPE//"0")!="1"' "$BOOTCFG" >/dev/null || die "S1 boot config carries the PIPE lever"
    WANTPIPE=0
  fi
  # Pre-boot cache disk check (defect fix 2026-12-05): refuse BEFORE the boot, not after the log.
  cache_disk_floor "$CACHE"
  # THE TRACE LEVER (round-3 follow-up 2026-12-05). A trace arm exports STRATA_PREFILL_CLAIM_TRACE
  # before invoking this script; the driver writes it into the boot config's .env - the SAME
  # mechanism that carries the PIPE lever, which the ENV ARM GATE below proves reaches the live
  # engine environ. UNSET means the field is NEVER WRITTEN: an unset run produces a boot config
  # byte-identical to today's and the engine never sees the variable at all.
  if [[ -n ${STRATA_PREFILL_CLAIM_TRACE:-} ]]; then
    jq --arg v "$STRATA_PREFILL_CLAIM_TRACE" '.env.STRATA_PREFILL_CLAIM_TRACE=$v' "$BOOTCFG" > "$BOOTCFG.trace" \
      && mv "$BOOTCFG.trace" "$BOOTCFG"
    jq -e --arg v "$STRATA_PREFILL_CLAIM_TRACE" '.env.STRATA_PREFILL_CLAIM_TRACE==$v' "$BOOTCFG" >/dev/null \
      || die "boot config lost STRATA_PREFILL_CLAIM_TRACE=$STRATA_PREFILL_CLAIM_TRACE"
    say "$KEY trace lever: STRATA_PREFILL_CLAIM_TRACE=$STRATA_PREFILL_CLAIM_TRACE written into the boot config .env"
  fi
  # THE LOGITS-DUMP LEVER (G3 phase-1 A/A control 2026-12-06; pattern: the nohelper control's
  # CONTROL_LOGITS_DUMP block). Writes .env.STRATA_DUMP_FIRST_LOGITS=<base> - the engine's
  # serve-path lever writes each request's first-window logits to <base>.<n>, n counting up
  # per request. The base MUST be ABSOLUTE and PER-KEY: fl_n restarts at 0 every boot, so a
  # base shared across legs silently overwrites the previous leg's dumps, and a base built
  # from a script-internal variable (the driver's $W) expands in the parent shell to a bare
  # path the == /* guard passes but the engine silently fails to write. UNSET = NEVER WRITTEN.
  if [[ -n ${CONTROL_LOGITS_DUMP:-} ]]; then
    [[ $CONTROL_LOGITS_DUMP == /* ]] || die "CONTROL_LOGITS_DUMP must be an absolute path (got '$CONTROL_LOGITS_DUMP')"
    jq --arg v "$CONTROL_LOGITS_DUMP" '.env.STRATA_DUMP_FIRST_LOGITS=$v' "$BOOTCFG" > "$BOOTCFG.ld" \
      && mv "$BOOTCFG.ld" "$BOOTCFG"
    jq -e --arg v "$CONTROL_LOGITS_DUMP" '.env.STRATA_DUMP_FIRST_LOGITS==$v' "$BOOTCFG" >/dev/null \
      || die "boot config lost STRATA_DUMP_FIRST_LOGITS=$CONTROL_LOGITS_DUMP"
    say "$KEY logits-dump lever: STRATA_DUMP_FIRST_LOGITS=$CONTROL_LOGITS_DUMP written into the boot config .env (G3 A/A control)"
  fi
  say "$KEY pin: $PIN (engine ${WANT_SHA:0:16}, helper ${WANT_HELPER_SHA:0:16})$([[ -n ${WINDOW_PIN:-} ]] && echo ' <- WINDOW_PIN override; helper must ship inside the pin or diag_boot refuses')"
  say "booting $KEY ($([[ $ARMSEL == B ]] && echo 'arm B: the S3 PIPE tuple' || echo 'arm A: the S1 champion tuple'); fresh cache, ONE leg to come) via diag_boot; the fill takes ~2 min"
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
  # THE ENV ARM GATE: the live engine environ must carry the arm's PIPE value (not just the json).
  tr '\0' '\n' < "/proc/$EPID/environ" | grep -a -q "^STRATA_PREFILL_HELPER_PIPE=$WANTPIPE$" \
    || die "ENV ARM GATE FAILED for $KEY: /proc environ lacks STRATA_PREFILL_HELPER_PIPE=$WANTPIPE"
  # THE LIVE HELPER GATE (G3 phase-1 A/A control 2026-12-06): the bootcfg HELPER assert above
  # checks the JSON and the health check above only proves a server is listening - neither
  # proves STRATA_PREFILL_HELPER=1 reached the live engine process. The PIPE gate above is the
  # pattern; the exact-key match (^...=1$) keeps STRATA_PREFILL_HELPER_TIMEOUT_MS from passing
  # it (the control script's 2026-12-06 environ lesson).
  tr '\0' '\n' < "/proc/$EPID/environ" | grep -a -q '^STRATA_PREFILL_HELPER=1$' \
    || die "LIVE HELPER GATE FAILED for $KEY: /proc/$EPID/environ lacks STRATA_PREFILL_HELPER=1 - the live engine is not helper-ON"
  say "$KEY booted: engine sha16 ${A:0:16} ok, helper sha16 ${B:0:16} ok, health 200, /proc PIPE=$WANTPIPE HELPER=1 (the arm's tuple, live in the process)"
}

run_leg(){ # run_leg SHAPE ARMSEL
  local SHAPE=$1 ARMSEL=$2
  # The SAME CONTROL_KEY_SUFFIX rule as boot_arm (G3 phase-1 2026-12-06): the leg must key
  # onto its own boot's files - the elog, the record below and the texts dir derive from KEY.
  local KEY="$SHAPE-$ARMSEL${CONTROL_KEY_SUFFIX:-}"
  local ARM="S$( [[ $ARMSEL == B ]] && echo 3 || echo 1 )-$ARMSEL"
  local ELOG=$W/logs/$KEY-engine.log
  local HLOG
  set -- $(shape_vars "$SHAPE")
  local CTX=$1 MAXT=$2 KIND=$3 PSHA=$4 SIZE=$5
  local FILE=$CORPUS/$SHAPE.ctx$CTX.bin
  [[ $SHAPE == pp80k ]] && FILE=$CORPUS/pp80k.ctx442851.bin
  HLOG=$(jq -r '.helper_log // empty' "$STATE"); [[ -n $HLOG ]] || die "no helper log in $STATE"
  check_corpus "$FILE" "$PSHA" "$SIZE" "$SHAPE"
  say "leg $SHAPE ($ARM): cold $CTX B, kind $KIND, mt $MAXT (its own boot, fresh cache)"
  # --texts-dir keeps every reply on disk (defect fix 2026-12-05b): the leg record keeps only
  # the digest, and a digest cannot name the first token two arms disagree on. Written per
  # request under $W/texts/<KEY>/ so a divergence can be diffed instead of guessed at.
  # --leg carries $KEY (with CONTROL_KEY_SUFFIX) so each repeated leg's record is its own
  # file; the bare-shape form overwrote the previous leg's record (the D1/D4 overwrite class).
  $PY $RPC/ab9_driver.py --arm "$ARM" --leg "$KEY" --kind "$KIND" --ctx "$CTX" --max-tokens "$MAXT" \
      --prompt-file "$FILE" --prompt-sha256 "$PSHA" \
      --out "$W" --elog "$ELOG" --hlog "$HLOG" --url "$URL" \
      --texts-dir "$W/texts/$KEY"
  # FOREIGN-TRAFFIC GATE (defect fix 2026-12-05a). The driver's own request loop accounts for
  # exactly N serve passes in this leg's elog byte window (one per request, plus the engine's
  # in-request replay on a prefill leg). A pass beyond that is a request this harness did NOT
  # send that landed on :8009 inside the window - the 2026-12-05 tg200k-B third pass (prompt
  # 202807 = 202272 reused + 535 read, 180 generated, origin unknown). Such a leg is VOID:
  # name it, keep the evidence, and stop the window. Never score it, never continue silently.
  local REC=$W/$ARM-$KEY.json
  [[ -f $REC ]] || die "FOREIGN-TRAFFIC GATE: no leg record at $REC (the driver did not write one)"
  if ! $PY $RPC/records.py --assert-passes "$REC"; then
    die "FOREIGN-TRAFFIC GATE FAILED - LEG $KEY IS VOID: the elog window holds more serve passes than the driver's request loop accounts for, so a foreign request was served inside this leg. Evidence kept: $REC and $ELOG. The window stops here; this leg is not scored."
  fi
  say "FOREIGN-TRAFFIC GATE PASS ($KEY): the elog window holds exactly the passes this leg's request loop accounts for"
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
    say "confound capture (the fresh s1-vs-s3 A/B; both arms same-day, per-leg cold boots, ONE env field apart)"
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
    boot_arm "$SHAPE" "$ARMSEL"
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
    say "prod restored: health 200, engine sha16 ${A:0:16} ok, helper sha16 ${B:0:16} ok (the standing occupation rule)"
    ;;
  analyze)
    say "records.py consolidated table (this window only)"
    $PY $RPC/records.py "$W"
    ;;
  *) die "unknown phase: ${1:-}" ;;
esac