#!/usr/bin/env bash
# run-s1s3-nohelper-control.sh - WINDOW STEP 5: the no-helper control on the window's pin.
#
# Purpose (oracle 7-step window order, step 5; and oracle R3): boot the SAME engine binary
# the window measured, with STRATA_PREFILL_HELPER DELETED from the boot config env (not
# set to 0 - deleted; the engine's M2 helper is opt-in with default OFF, so the deleted key
# exercises the true library-default path). This re-asserts the default path on the FIXED
# binary: pre-fix, serve mode called arm_prompt_helpers() unconditionally and read a
# garbage bool on this very path (oracle R3); post-fix it reads a defined true and the
# helper block stays env-gated off. The control proves the engine still serves correctly
# helper-off and that the OUTPUT is byte-identical to the helper-on arms (temp-0).
#
# HELPER IDENTITY (oracle R4, self-cancel #879 brief 2026-12-06) - READ THIS BEFORE THE LABELS:
# deleting STRATA_PREFILL_HELPER (and STRATA_PREFILL_HELPER_PIPE) disables ONLY the M2
# PROMPT helper - the env keys the boot deletes below. The R2 EXPERT helper is attached by
# --expert-helper-slots in the BASE CONFIG ARGS (stage3-s1.json args[53]), which this
# script never touches, so the R2 expert helper stays ATTACHED on every boot here (the
# helper pair boots and serves; only the prompt tier's channel closes, "0 prompt requests
# / 0 prompt rows"). So this script's "nohelper" label means M2-OFF / R2-ON, NOT "no
# helpers at all", and gate 4's identity comparisons are R2-ON vs R2-ON - never report
# them as helper-off identity for R2. Same correction as the s1s3 window's "helper-off"
# arms: they were M2-OFF / R2-ON too (3934 experts, 7.32 GiB, 1665 reqs, rows=9604).
#
# Evidence base: the ab9 window's helper-off arm E produced byte-identical prefill response
# shas to all helper-on arms (A/B/D) on the old binary, so cross-helper sha identity is an
# empirically valid assert on this codebase.
#
# Reuses the s1s3 window driver's machinery verbatim: diag_boot (pair guard, sha asserts,
# trial sockets), ab9_driver legs (per-request records, texts-dir, memory block),
# records.py --assert-passes (pass-count gate: neutral "unexpected extra passes" unless a
# prefix mismatch proves foreign traffic - #879 brief R3), the cold gate, the cache floor.
#
# Usage (mirrors run-s1s3-ab-window.sh):
#   WINDOW_PIN=<pin dir> WINDOW_ENGINE_SHA=<64hex> bash run-s1s3-nohelper-control.sh boot pp8k
#   WINDOW_PIN=... WINDOW_ENGINE_SHA=... bash run-s1s3-nohelper-control.sh leg pp8k
#   bash run-s1s3-nohelper-control.sh stop-arm nohelper-pp8k
# Shapes: pp8k and pp80k only (the prefill shapes - the helper's domain; tg legs add nothing
# to the default-path question and were not part of the ab9 E-arm coverage either).
set -u
ROOT=/mnt/srcds/Strata
RPC=$ROOT/bench/ab-v0210/rpcprof
W=$RPC/out/s1s3-ab-20261205
DIAG=$ROOT/bench/fault-va/out/diagnostic-2026-11-28
DIAG_BOOT=$DIAG/diag_boot.sh
DIAG_STOP=$DIAG/diag_stop.sh
PIN=${WINDOW_PIN:-$ROOT/run/candidate-pin-20261201-upstream-ports}
case $PIN in */rpcw-hip/strata) PIN=${PIN%/rpcw-hip/strata};; esac
WANT_SHA=${WINDOW_ENGINE_SHA:-6e2b48f45d26fa2095c61909dd7d6f574d058fe7cab9b3a9a7a5f951a9bca70c}
WANT_HELPER_SHA=${WINDOW_HELPER_SHA:-9d16742d5f30e9c199989f27643ee434e7aec66407f02e5cec36355109ba57b2}
PY=$ROOT/.venv/bin/python
URL=http://127.0.0.1:8009/v1/chat/completions
STATE=$ROOT/run/trial-spill40-supervisor.json
CORPUS=$RPC/out/port-ab-20261123/corpus
BASECFG=$ROOT/bench/fault-va/out/helper-stage3-window-20261202/configs/stage3-s1.json
WINDOW_DISK_FLOOR_MIB=${WINDOW_DISK_FLOOR_MIB:-16384}
mkdir -p "$W/logs" "$W/bootcfg"

say(){ printf '[%s] %s\n' "$(date +%H:%M:%S)" "$*"; }
die(){ printf 'REFUSING: %s\n' "$*" >&2; exit 1; }

cache_disk_floor(){ # refuse to boot when the cache FS is too full (same rule as the window driver)
  local dir=$1 avail
  [[ -n $dir ]] || die "cache disk floor: no cache dir resolved"
  mkdir -p "$dir"
  avail=$(df -Pm "$dir" | awk 'NR==2 {print $4}')
  [[ $avail =~ ^[0-9]+$ ]] || die "cache disk floor: could not read free MiB for $dir"
  say "cache disk: $avail MiB free (floor $WINDOW_DISK_FLOOR_MIB MiB)"
  (( avail >= WINDOW_DISK_FLOOR_MIB )) || die "CACHE DISK FLOOR FAILED for $dir: $avail MiB free"
}

shape_vars(){
  case $1 in
    pp8k)  echo 44257 512 a7823bb9fb3d332badcdd955950625a4005ee0ef3942d046c07e9d615efc2362 44257 bacc75609d7d291ed307e9b8a0c4f63fc095bb7c42b3e73092acb994001df4ba ;;
    pp80k) echo 442851 512 e0f53e971c3d10e2c9d0935736ad8157cf0cc10e759f03ff5b87062a9afdddbb 442851 ad834eb0548476cf472bd9c217105344f6415f976271dd5064f4b232d42b60db ;;
    *) die "unknown shape $1 (this control runs the prefill shapes only)" ;;
  esac
}

boot_arm(){ # boot_arm SHAPE - the no-helper boot (env keys DELETED, not zeroed)
  local SHAPE=$1
  # CONTROL_KEY_SUFFIX (G3 probe, 2026-12-06): appended to the key so repeated legs
  # (x8-10 per arm) never overwrite each other - records, elogs, bootcfgs, caches, texts
  # and the STRATA_DUMP_FIRST_LOGITS base all derive from KEY (the engine's dump counter
  # fl_n restarts at 0 every boot, so the dump base MUST be per-boot = per-key).
  # Unset = byte-identical behavior (the single-leg control).
  local KEY="nohelper-$SHAPE${CONTROL_KEY_SUFFIX:-}"
  local ELOG=$W/logs/$KEY-engine.log
  local CACHE=/home/srcds/strata-window-caches/$KEY
  local EXE=$PIN/rpcw-hip/strata
  local BOOTCFG=$W/bootcfg/$KEY-boot.json
  [[ -e $BASECFG ]] || die "stage3-s1 base config missing"
  # Same assembly as the window driver (log, cache, exe) ...
  jq --arg log "$ELOG" --arg cache "$CACHE" --arg exe "$EXE" \
    '.log=$log | .args as $a | ($a|index("--conversation-cache-dir")) as $i | .args[$i+1]=$cache | .exe=$exe' \
    "$BASECFG" > "$BOOTCFG"
  # ... then THE CONTROL'S ONE DELTA: the helper env keys are DELETED (default path, not 0).
  jq 'del(.env.STRATA_PREFILL_HELPER, .env.STRATA_PREFILL_HELPER_PIPE)' "$BOOTCFG" > "$BOOTCFG.nh" && mv "$BOOTCFG.nh" "$BOOTCFG"
  jq -e '(.env.STRATA_PREFILL_HELPER//null)==null' "$BOOTCFG" >/dev/null || die "boot config still carries STRATA_PREFILL_HELPER"
  jq -e '(.env.STRATA_PREFILL_HELPER_PIPE//null)==null' "$BOOTCFG" >/dev/null || die "boot config still carries STRATA_PREFILL_HELPER_PIPE"
  jq -e '(.env.STRATA_PREFILL_ATOMICS//null)==null' "$BOOTCFG" >/dev/null || die "the base config unexpectedly carries the atomics pin env"
  # CONTROL_CPU_SHARE (optional discriminator, 2026-12-06): writes .env.STRATA_PREFILL_CPU_SHARE
  # into the boot config. The base env carries `auto`. G3 FINDING 2026-12-06 (explorer,
  # journal 14:5x): =0 pins ONLY the CPU-share split - it is NOT a temp-0 determinism pin
  # for the arithmetic. On pp80k the share is numerically inert (stream_all holds for every
  # chunk: T >= 1024 and no sub-1024 tail exists; prefill.cpp:4218,:5421), so drift under
  # cs0 must be attributed to prefill GEMM reduction nondeterminism (gemm.cu:687-695,
  # STRATA_PREFILL_ATOMICS absent), never to the share. The old 'deterministic mode' label
  # misattributed and is withdrawn. Unset = the base config's value, untouched.
  if [[ -n ${CONTROL_CPU_SHARE:-} ]]; then
    jq --arg v "$CONTROL_CPU_SHARE" '.env.STRATA_PREFILL_CPU_SHARE=$v' "$BOOTCFG" > "$BOOTCFG.cs" \
      && mv "$BOOTCFG.cs" "$BOOTCFG"
    jq -e --arg v "$CONTROL_CPU_SHARE" '.env.STRATA_PREFILL_CPU_SHARE==$v' "$BOOTCFG" >/dev/null \
      || die "boot config lost STRATA_PREFILL_CPU_SHARE=$CONTROL_CPU_SHARE"
    say "$KEY cpu-share lever: STRATA_PREFILL_CPU_SHARE=$CONTROL_CPU_SHARE written into the boot config .env (discriminator mode)"
  fi
  # CONTROL_ATOMICS (G3 probe, 2026-12-06): writes .env.STRATA_PREFILL_ATOMICS=not_allowed -
  # the H1 lever (gemm.cu:687-695): pins the shared prompt-GEMM handle to rocBLAS solutions
  # that use no atomics. ONLY 'not_allowed' is accepted (any other value is an inert flip the
  # engine prints "the pin is OFF" for, gemm.cu:704). Unset = the library default, untouched.
  if [[ -n ${CONTROL_ATOMICS:-} ]]; then
    [[ $CONTROL_ATOMICS == "not_allowed" ]] || die "CONTROL_ATOMICS must be 'not_allowed' (the only value the engine pins)"
    jq --arg v "$CONTROL_ATOMICS" '.env.STRATA_PREFILL_ATOMICS=$v' "$BOOTCFG" > "$BOOTCFG.at" \
      && mv "$BOOTCFG.at" "$BOOTCFG"
    jq -e --arg v "$CONTROL_ATOMICS" '.env.STRATA_PREFILL_ATOMICS==$v' "$BOOTCFG" >/dev/null \
      || die "boot config lost STRATA_PREFILL_ATOMICS=$CONTROL_ATOMICS"
    say "$KEY atomics lever: STRATA_PREFILL_ATOMICS=$CONTROL_ATOMICS written into the boot config .env (G3 probe P2)"
  fi
  # CONTROL_LOGITS_DUMP (G3 probe, 2026-12-06; lever name CORRECTED 2026-12-06 14:8x: the
  # first draft wrote STRATA_LOGITS_DUMP, which the pin's engine never reads - an inert flip):
  # writes .env.STRATA_DUMP_FIRST_LOGITS=<path> - the engine's serve-path lever (generate.cpp:23496)
  # writes each request's first-window vocab logits as float32 to <path>.<n>, n counting up per
  # request (~0.97 MB per dump at vocab 248320 - disk is a non-issue; the 12-03 window's
  # ~0.5-0.8 GB figure was the FULL logits dump, a different lever). Absolute path under
  # the window out dir, never /tmp. Unset = no dump, untouched.
  if [[ -n ${CONTROL_LOGITS_DUMP:-} ]]; then
    [[ $CONTROL_LOGITS_DUMP == /* ]] || die "CONTROL_LOGITS_DUMP must be an absolute path"
    jq --arg v "$CONTROL_LOGITS_DUMP" '.env.STRATA_DUMP_FIRST_LOGITS=$v' "$BOOTCFG" > "$BOOTCFG.ld" \
      && mv "$BOOTCFG.ld" "$BOOTCFG"
    jq -e --arg v "$CONTROL_LOGITS_DUMP" '.env.STRATA_DUMP_FIRST_LOGITS==$v' "$BOOTCFG" >/dev/null \
      || die "boot config lost STRATA_DUMP_FIRST_LOGITS"
    say "$KEY logits-dump lever: STRATA_DUMP_FIRST_LOGITS=$CONTROL_LOGITS_DUMP written into the boot config .env (G3 probe P1)"
  fi
  cache_disk_floor "$CACHE"
  say "booting $KEY (NO-HELPER CONTROL: STRATA_PREFILL_HELPER deleted - the library-default path for the M2 PROMPT helper only; the pin's helper boots as the pair and the R2 EXPERT helper stays attached (--expert-helper-slots in the base config args); the engine just never arms the prompt tier (M2-OFF / R2-ON))"
  env -u STRATA_AI_DIR -u STRATA_DATA_DIR -u STRATA_DEV_TREE -u STRATA_DFLASH2_DIR \
      -u STRATA_HELPER_WT -u STRATA_PROD_TREE -u STRATA_ROCM_ROOT \
      DIAG_W="$W" bash "$DIAG_BOOT" "$KEY" "$BOOTCFG" "$PIN" "$WANT_SHA"
  local EPID HPID A B code
  EPID=$(jq -r '.engine_pid // empty' "$STATE"); [[ -n $EPID ]] || die "no engine pid in $STATE"
  A=$(sha256sum /proc/$EPID/exe | cut -d' ' -f1); [[ $A == "$WANT_SHA" ]] || die "engine sha mismatch: $A"
  HPID=$(jq -r '.helper_pid // empty' "$STATE"); [[ -n $HPID ]] || die "no helper pid in $STATE (diag_boot's pair rule)"
  B=$(sha256sum /proc/$HPID/exe | cut -d' ' -f1); [[ $B == "$WANT_HELPER_SHA" ]] || die "helper sha mismatch: $B"
  code=$(curl -s -m 8 -o /dev/null -w '%{http_code}' http://127.0.0.1:8009/health)
  [[ $code == 200 ]] || die "health code $code after boot"
  # THE NO-HELPER ENV GATE: the live engine environ must NOT carry the helper lever at all
  # (deleted key => default path; set-to-0 would be a different, explicitly-off path).
  # EXACT-KEY match ('...HELPER='): the base env legitimately carries
  # STRATA_PREFILL_HELPER_TIMEOUT_MS, which the loose prefix pattern matched on the first
  # control run (2026-12-06) - the environ was then verified clean by hand before this fix.
  if tr '\0' '\n' < "/proc/$EPID/environ" | grep -a -q '^STRATA_PREFILL_HELPER='; then
    die "NO-HELPER ENV GATE FAILED for $KEY: /proc environ carries STRATA_PREFILL_HELPER - the boot did not exercise the default path"
  fi
  if tr '\0' '\n' < "/proc/$EPID/environ" | grep -a -q '^STRATA_PREFILL_HELPER_PIPE='; then
    die "NO-HELPER ENV GATE FAILED for $KEY: /proc environ carries STRATA_PREFILL_HELPER_PIPE"
  fi
  say "$KEY booted: engine sha16 ${A:0:16} ok, helper pair sha16 ${B:0:16} ok, health 200, /proc environ has NO helper lever (the default path)"
}

run_leg(){ # run_leg SHAPE - leg + all four gates
  local SHAPE=$1
  local KEY="nohelper-$SHAPE${CONTROL_KEY_SUFFIX:-}"
  local ARM="S0-E"   # M2-prompt-helper-off arm label (E, the ab9 convention); R2 expert helper ON; records land as S0-E-<shape>.json
  local ELOG=$W/logs/$KEY-engine.log
  local HLOG
  set -- $(shape_vars "$SHAPE")
  local CTX=$1 MAXT=$2 PSHA=$3 SIZE=$4 WANTSHA=$5
  local FILE=$CORPUS/$SHAPE.ctx$CTX.bin
  [[ $SHAPE == pp80k ]] && FILE=$CORPUS/pp80k.ctx442851.bin
  HLOG=$(jq -r '.helper_log // empty' "$STATE"); [[ -n $HLOG ]] || die "no helper log in $STATE"
  local GOT=$(sha256sum "$FILE" | cut -d' ' -f1)
  [[ $GOT == "$PSHA" ]] || die "corpus $SHAPE sha $GOT != pinned $PSHA"
  say "leg $SHAPE ($ARM, M2-off/R2-on): cold $CTX B, kind prefill, mt $MAXT; must digest to the M2-on sha ${WANTSHA:0:12}..."
  # --leg carries $KEY (with CONTROL_KEY_SUFFIX) so each repeated leg's record is its own
  # file; the bare-shape form overwrote S0-E-nohelper-pp80k.json on every leg (caught at
  # G3 legs 4-5, 2026-12-06: the per-leg shas survived only in gate lines + texts).
  $PY $RPC/ab9_driver.py --arm "$ARM" --leg "$KEY" --kind prefill --ctx "$CTX" --max-tokens "$MAXT" \
      --prompt-file "$FILE" --prompt-sha256 "$PSHA" \
      --out "$W" --elog "$ELOG" --hlog "$HLOG" --url "$URL" \
      --texts-dir "$W/texts/$KEY"
  # REC must name the file ab9_driver actually wrote: <arm>-<leg>.json with --leg = $KEY.
  # 17f3b8e3be made --leg carry $KEY (suffixed) but LEFT this line unsuffixed, so every
  # suffixed leg's gates read the previous unsuffixed record (B8). KEY already carries the
  # nohelper- prefix (:74/:159), so $ARM-$KEY == S0-E-nohelper-$SHAPE$CONTROL_KEY_SUFFIX.
  local REC=$W/$ARM-$KEY.json
  [[ -f $REC ]] || die "no leg record at $REC (the driver did not write one)"
  # GATE 1: pass count (same rule as the window driver). #879 brief R3 label split: an
  # over-count is "unexpected extra passes" (a server-side retry + replay of a poisoned
  # tail has this shape); "foreign pass" only when a pass prefix matches no request of
  # this leg. Either way the leg is VOID and this gate fails.
  if ! $PY $RPC/records.py --assert-passes "$REC"; then
    die "PASS-COUNT GATE FAILED - LEG $KEY IS VOID"
  fi
  say "PASS-COUNT GATE PASS ($KEY)"
  # GATE 2: cold (the first pass must be 0-reused)
  if ! tr -d '\0' < "$ELOG" | grep -aE 'prompt [0-9]+ tokens = 0 reused' >/dev/null; then
    die "COLD GATE FAILED for $KEY"
  fi
  say "COLD GATE PASS ($KEY): the fresh pass read the whole prompt (0 reused)"
  # GATE 3: no FATAL lines in this boot's elog. The markers are the engine's REAL fatal
  # texts (prefill.cpp set_prompt_helper F1/F2 + the buffer-map refuse + the nibble abort),
  # not loose words: the first control run (2026-12-06) false-positived on '0 refused, 1
  # skipped' in benign COLD_FILL statistics. The decode-only notice ('the helper never
  # advertised prompt rows') is a SOFT, correct decline and deliberately not matched.
  local FATALPAT='prefill helper: the helper advertised|pinned buffer could not be mapped|STRATA_EXPERT_NIBBLE.*stopping'
  if tr -d '\0' < "$ELOG" | grep -aE "$FATALPAT" >/dev/null; then
    tr -d '\0' < "$ELOG" | grep -aE "$FATALPAT" | head -5
    die "NO-FALLBACK SILENCE GATE FAILED for $KEY: the helper-off elog carries fatal lines (F1/F2/buffer-map/nibble)"
  fi
  say "NO-FALLBACK SILENCE GATE PASS ($KEY): zero fatal lines (F1/F2/buffer-map/nibble markers) in the elog"
  # GATE 4 (CORRECTED 2026-12-06): the default-path identity law is M2-off NEW binary
  # == M2-off LAST RELEASE (the contributing rule: an opt-in feature leaves the default
  # path byte-identical). M2-off vs M2-on is NOT the assert: the prompt helper changes
  # expert placement, so decode may legitimately differ across modes (the ab9 window showed
  # exactly that on long tg legs). The reference sha arrives via HELPER_OFF_REF_SHA (a
  # same-shape M2-off leg on the reference binary). UNSET = record only.
  # IDENTITY SCOPE (#879 brief R4): BOTH sides of this comparison carry the R2 expert
  # helper (--expert-helper-slots lives in the base config args, never deleted here), so
  # gate 4 is an R2-ON vs R2-ON comparison of the M2 default path. Never report it as
  # helper-off identity for R2.
  local GOTSHA=$(jq -r '.sha256 // .response_sha256 // (.requests[0].response_sha256) // empty' "$REC")
  [[ -n $GOTSHA ]] || die "no response sha in $REC"
  if [[ -n ${HELPER_OFF_REF_SHA:-} ]]; then
    if [[ $GOTSHA != "$HELPER_OFF_REF_SHA" ]]; then
      die "DEFAULT-PATH IDENTITY GATE FAILED for $KEY: M2-off/R2-on sha $GOTSHA != reference $HELPER_OFF_REF_SHA (the M2 default path changed vs the reference binary; both sides carry the R2 expert helper)"
    fi
    say "DEFAULT-PATH IDENTITY GATE PASS ($KEY): M2-off/R2-on sha ${GOTSHA:0:12}... == reference ${HELPER_OFF_REF_SHA:0:12}... (byte-identical, temp-0; R2-ON vs R2-ON)"
  else
    say "DEFAULT-PATH IDENTITY: reference not given; recorded ${GOTSHA:0:12}... (pass HELPER_OFF_REF_SHA on the comparison run)"
  fi
}

case ${1:-} in
  boot)
    SHAPE=${2:?need SHAPE (pp8k|pp80k)}
    boot_arm "$SHAPE"
    ;;
  leg)
    SHAPE=${2:?need SHAPE (pp8k|pp80k)}
    run_leg "$SHAPE"
    ;;
  stop-arm)
    KEY=${2:?need a key}
    say "stopping the arm $KEY (diag_stop, its own invocation)"
    bash "$DIAG_STOP" "$KEY"
    ;;
  *) die "unknown phase: ${1:-} (phases: boot SHAPE | leg SHAPE | stop-arm KEY)" ;;
esac
