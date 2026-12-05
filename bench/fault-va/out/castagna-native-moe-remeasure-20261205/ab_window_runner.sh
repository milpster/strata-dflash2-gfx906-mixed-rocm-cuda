#!/usr/bin/env bash
# ab_window_runner.sh SHA [--dry-run]
#
# THE CASTAGNA A/B WINDOW - seven env arms on one pinned engine, n=2 rounds, greedy, shape tg120k.
# One boot per arm per round. Boot, knob proof, leg and stop are SEPARATE invocations (the rules).
#
# Basis: bench/fault-va/out/castagna-ab-preflight-checklist-2026-12-03.md BLOCK 5 (the verified
# command basis), with the operator's locked regime: temperature 0 through the frozen port-ab
# request template, and n=2 legs per arm (not n>=3).
#
# usage: bash ab_window_runner.sh SHA [--dry-run]
#   SHA        the pinned engine sha256 from BLOCK 3; every boot asserts it and the leg re-checks it
#   --dry-run  print the full command sequence (config rewrite, boot, knob greps, leg, stop, row)
#              and exit; nothing is created, cleared, started or stopped
#
# Completion TEXTS: every request's text is persisted beside its leg record
# (records/<key>/<arm>-<shape>-req<i>.content.txt, with a .meta.json holding finish_reason and
# raw usage) via the driver's --texts-dir, so a sha256 divergence can be located at its first
# differing token. The leg record's fields and digests are unchanged.
#
# env overrides:
#   ARMS    default 'A1 A2 A3 A4 A5 A6'   (A0 is always booted first in every round; listing it
#                                          in ARMS is harmless, it is not duplicated)
#   N       default 2                     rounds; every arm gets N legs
#   SHAPE   default 'tg120k'              a known shape name, or set PROMPT_FILE+CTX+PROMPT_SHA256
#   MAXTOK  default 1024                  --max-tokens for every leg
#   TIMEOUT optional                      --timeout for ab9_driver (default: the driver's own,
#                                         1800 s at ctx >= 80000; diag_leg.sh used 3600)
#
# set -uo pipefail and NOT -e: a failed boot or leg is RECORDED in window-progress.tsv and the
# window moves on. Killing the window on the first failure would waste the boots that follow.
set -uo pipefail

ROOT=/mnt/srcds/Strata
cd "$ROOT" || exit 1

W=bench/fault-va/out/castagna-native-moe-remeasure-20261205
ABS_W=/mnt/srcds/Strata/$W
PIN=${PIN:-/mnt/srcds/Strata/run/castagna-ab-pin-20261205-nativemoe1}
DIAG=bench/fault-va/out/diagnostic-2026-11-28
DIAG_BOOT=$DIAG/diag_boot.sh
DIAG_STOP=$DIAG/diag_stop.sh
PIN_GUARD=$ABS_W/pin_guard.sh
S=run/trial-spill40-supervisor.json
PORT=8009
PY=$ROOT/.venv/bin/python
DRIVER=bench/ab-v0210/rpcprof/ab9_driver.py
TEMPLATE=bench/ab-v0210/rpcprof/out/port-ab-20261123/request-template.json
PROGRESS=$W/window-progress.tsv

ARMS=${ARMS:-"A1 A2 A3 A4 A5 A6"}
N=${N:-2}
SHAPE=${SHAPE:-tg120k}
MAXTOK=${MAXTOK:-1024}
TIMEOUT=${TIMEOUT:-}

usage(){
  sed -n '2,30p' "$0" | sed 's/^# \{0,1\}//'
}

say(){ echo "[$(date -Is)] $*"; }
die(){ echo "REFUSING: $*" >&2; exit 2; }

DRY=0
SHA=""
for arg in "$@"; do
  case "$arg" in
    --dry-run) DRY=1 ;;
    -h|--help) usage; exit 0 ;;
    -*) die "unknown flag $arg (this runner knows --dry-run only)" ;;
    *) [[ -z $SHA ]] || die "one SHA only, got a second positional '$arg'"; SHA=$arg ;;
  esac
done
[[ $SHA =~ ^[0-9a-f]{64}$ ]] || die "SHA must be the 64-character lowercase pin sha256; got '${SHA:-<none>}'"

# ---- the shape table (the leg's prompt, its exact byte length and its digest).
case "$SHAPE" in
  tg120k) PROMPT=${PROMPT_FILE:-bench/ab-v0210/rpcprof/out/port-ab-20261123/corpus/tg120k.ctx663838.bin}
          CTX=${CTX:-663838}
          PROMPT_SHA256=${PROMPT_SHA256:-c773f0e412ebdc8b3815b59cf9a4f8601c6c2c6757d717d2c1f2c1a101919b36} ;;
  *)      [[ -n ${PROMPT_FILE:-} && -n ${CTX:-} && -n ${PROMPT_SHA256:-} ]] \
            || die "unknown SHAPE '$SHAPE': pass PROMPT_FILE, CTX and PROMPT_SHA256 explicitly (no guessing a corpus)"
          PROMPT=$PROMPT_FILE ;;
esac

# ---- the arm order: A0 first in every round, then ARMS without a second A0.
ORDER="A0"
for a in $ARMS; do
  [[ $a == A0 ]] && continue
  ORDER="$ORDER $a"
done

# ---- static pre-flight. Nothing is created, cleared or started by this section.
for a in $ORDER; do
  [[ -f $W/configs/$a.json ]] || die "missing arm config $W/configs/$a.json (run make_arm_configs.sh first)"
done
[[ -f $DIAG_BOOT ]] || die "missing $DIAG_BOOT"
[[ -f $DIAG_STOP ]] || die "missing $DIAG_STOP"
[[ -f $PIN_GUARD ]] || die "missing $PIN_GUARD (the atomics-pin boot gate)"
[[ -f $DRIVER ]] || die "missing $DRIVER"
[[ -x $PY ]] || die "missing python $PY"
[[ -f $TEMPLATE ]] || die "missing request template $TEMPLATE"
[[ -f $PROMPT ]] || die "missing prompt $PROMPT"
[[ $N =~ ^[1-9][0-9]*$ ]] || die "N must be a positive integer, got '$N'"
[[ $MAXTOK =~ ^[1-9][0-9]*$ ]] || die "MAXTOK must be a positive integer, got '$MAXTOK'"
[[ $PORT == 8009 ]] || die "the engine serves on :8009 only; got PORT=$PORT"

want_template_sha=$(sha256sum "$TEMPLATE" | cut -d' ' -f1)
want_prompt_sha=$(sha256sum "$PROMPT" | cut -d' ' -f1)
[[ $want_prompt_sha == "$PROMPT_SHA256" ]] || die "prompt file digest $want_prompt_sha != $PROMPT_SHA256 ($PROMPT)"
say "template sha256 $want_template_sha (temperature $(jq -r '.temperature' "$TEMPLATE"))"
say "prompt   $PROMPT ctx=$CTX sha256=$want_prompt_sha"

if ((DRY)); then
  say "DRY RUN: rounds=$N arms='$ORDER' shape=$SHAPE max_tokens=$MAXTOK pin=$PIN"
  say "DRY RUN: would require pin engine $PIN/rpcw-hip/strata to digest to $SHA"
  say "DRY RUN: would require :$PORT free (ss -H -ltn 'sport = :8009' empty)"
else
  [[ -f $PIN/rpcw-hip/strata ]] || die "missing pinned engine $PIN/rpcw-hip/strata (BLOCK 3 not done?)"
  got_pin=$(sha256sum "$PIN/rpcw-hip/strata" | cut -d' ' -f1)
  [[ $got_pin == "$SHA" ]] || die "pin engine sha256 $got_pin != SHA $SHA"
  if [[ -n $(ss -H -ltn 'sport = :8009' 2>/dev/null) ]]; then
    die "port 8009 is occupied (prod or a leftover pair is live); stop it before the window"
  fi
  mkdir -p "$W/configs" "$W/logs" "$W/records" "$W/cache" "$W/samples"
  if [[ ! -f $PROGRESS ]]; then
    printf 'ts\tround\tarm\tboot_ok\tknob_line\tleg_rc\twall_s\tnotes\n' > "$PROGRESS"
  fi
  say "window start: rounds=$N arms='$ORDER' shape=$SHAPE max_tokens=$MAXTOK pin=$PIN sha=$SHA"
fi

# ---- helpers ------------------------------------------------------------------------------

# the arm's declared gates, straight from its config (never from the caller's shell)
arm_env_pairs(){
  jq -r '.env | to_entries[]
         | select(.key|test("^STRATA_NATIVE_MOE_|^STRATA_HIP_SWIGLU_FUSED$"))
         | "\(.key)=\(.value)"' "$1"
}

# /health wait: diag_boot.sh:127-133 pattern, 90 x 10 s, return 3 on failure.
wait_health(){
  local i
  for i in $(seq 1 90); do
    if curl -fsS -m 3 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then
      say "healthy after ~$((i*10))s on :$PORT"
      return 0
    fi
    sleep 10
  done
  say "NOT HEALTHY after 900s on :$PORT"
  return 3
}

# the knob proof from the engine log (the arm's own gate line; A0/A6 print none by construction)
knob_grep(){
  [[ -f $1 ]] || { echo "(no engine log at $1)" >&2; return 0; }
  tr -d '\0' < "$1" | grep -a 'STRATA_NATIVE_MOE_\|SWIGLU'
}

run_arm_round(){  # run_arm_round ROUND ARM
  local r=$1 arm=$2
  local key="$arm-r$r"
  local armcfg="$W/configs/$arm.json"
  local bootcfg="$W/configs/boot-$key.json"
  local elog="$ABS_W/logs/$key-engine.log"
  local knobf="$W/logs/$key-knob.txt"
  local envf="$W/logs/$key-knob-environ.txt"
  local legf="$W/logs/$key-leg.json"
  local boot_ok=0 leg_rc=NA wall_s=NA knob_line="-" notes=""
  local rc EPID HLOG GOT out=""
  local -a expected=()

  echo
  say "=== round $r arm $arm (log $elog)"

  # --- 1. the per-boot config: .log, the cache dir and the pinned .exe, nothing else changes.
  if ((DRY)); then
    printf 'DRY jq --arg log %q --arg cache %q --arg exe %q %q %q > %q\n' \
      "$elog" "$ABS_W/cache/$arm" "$PIN/rpcw-hip/strata" \
      '.log=$log | .args as $a | ($a|index("--conversation-cache-dir")) as $i | .args[$i+1]=$cache | .exe=$exe' \
      "$armcfg" "$bootcfg"
  else
    if jq --arg log "$elog" --arg cache "$ABS_W/cache/$arm" --arg exe "$PIN/rpcw-hip/strata" \
         '.log=$log | .args as $a | ($a|index("--conversation-cache-dir")) as $i | .args[$i+1]=$cache | .exe=$exe' \
         "$armcfg" > "$bootcfg"; then
      :
    else
      notes="config-fail"
      say "per-boot config failed; skipping $key"
      printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$(date -Is)" "$r" "$arm" 0 "$knob_line" "$leg_rc" "$wall_s" "$notes" >> "$PROGRESS"
      return 1
    fi
  fi

  # --- 2. the boot (its own invocation), dry-run first: diag_boot --dry-run has no side effect.
  if ((DRY)); then
    printf 'DRY DIAG_W=%s bash %s --dry-run %q %q %q %q\n' "$W" "$DIAG_BOOT" "$key" "$bootcfg" "$PIN" "$SHA"
    printf 'DRY DIAG_W=%s bash %s %q %q %q %q\n' "$W" "$DIAG_BOOT" "$key" "$bootcfg" "$PIN" "$SHA"
  else
    if DIAG_W=$W bash "$DIAG_BOOT" --dry-run "$key" "$bootcfg" "$PIN" "$SHA" > "$W/logs/$key-boot-dryrun.txt" 2>&1; then
      :
    else
      notes="${notes:+$notes,}boot-dryrun-fail"
      say "diag_boot --dry-run failed; see $W/logs/$key-boot-dryrun.txt"
    fi
    say "boot $key"
    DIAG_W=$W bash "$DIAG_BOOT" "$key" "$bootcfg" "$PIN" "$SHA"
    rc=$?
    if ((rc == 0)); then
      boot_ok=1
    else
      notes="${notes:+$notes,}boot-rc=$rc"
      say "boot $key returned $rc"
    fi
  fi

  # --- 3. the /health gate BEFORE the supervisor pid is read (mid-respawn the pid is null).
  if ((DRY)); then
    printf 'DRY wait_health  # curl -fsS -m 3 http://127.0.0.1:%s/health, 90 x 10 s, exit 3\n' "$PORT"
  elif ((boot_ok == 1)); then
    # diag_boot.sh has already waited 900 s and refuses a boot it could not reach, so a failed
    # boot is not waited on twice.
    wait_health
    rc=$?
    if ((rc != 0)); then
      boot_ok=0
      notes="${notes:+$notes,}health-rc=$rc"
    fi
  fi

  # --- 4. identity: pid and helper log from the supervisor state file, engine sha from /proc.
  if ((DRY)); then
    printf 'DRY EPID=$(jq -r .engine_pid %s); HLOG=$(jq -r .helper_log %s)\n' "$S" "$S"
    printf 'DRY test "$(sha256sum /proc/$EPID/exe | cut -d" " -f1)" = %q\n' "$SHA"
  else
    EPID=$(jq -r '.engine_pid // empty' "$S" 2>/dev/null)
    HLOG=$(jq -r '.helper_log // empty' "$S" 2>/dev/null)
    if [[ ! $EPID =~ ^[0-9]+$ ]]; then
      boot_ok=0
      notes="${notes:+$notes,}no-engine-pid"
      say "no engine pid in $S (state=$(jq -r '.state // "?"' "$S" 2>/dev/null)); skipping the leg"
    elif [[ ! -e /proc/$EPID/exe ]]; then
      boot_ok=0
      notes="${notes:+$notes,}pid-dead"
      say "engine pid $EPID is gone; skipping the leg"
    else
      GOT=$(sha256sum "/proc/$EPID/exe" | cut -d' ' -f1)
      if [[ $GOT != "$SHA" ]]; then
        boot_ok=0
        notes="${notes:+$notes,}sha-mismatch"
        say "engine sha256 $GOT != $SHA; skipping the leg"
      fi
      say "engine_pid=$EPID sha256=$GOT helper_log=$HLOG"
    fi
  fi

  # --- 5. the knob proof: the engine log's own gate line (pre-leg; A1..A5 print it at first use,
  #        so the decisive read is repeated after the leg in step 8).
  if ((DRY)); then
    printf 'DRY tr -d "\\0" < %q | grep -a "STRATA_NATIVE_MOE_\\|SWIGLU" | tee %q\n' "$elog" "$knobf"
  else
    { knob_grep "$elog" || true; } | tee "$knobf"
  fi

  # --- 6. the env proof, which is available before the leg: the engine's own /proc environ.
  #        (A0 prints no gate line at all and A6's fused switch prints none either: for those two
  #        this file is the only knob evidence, and diag_boot's identity file only echoes K=V
  #        tokens, of which this window passes none.)
  if ((DRY)); then
    printf 'DRY for kv in <arm keys of %s>; do grep -a "^$kv$" /proc/$EPID/environ; done > %q\n' "$armcfg" "$envf"
  else
    # NOT a { ... } | tee subshell: a note added inside a pipeline would be lost (SC2030).
    mapfile -t expected < <(arm_env_pairs "$armcfg")
    out="=== /proc/$EPID/environ arm keys, from $armcfg ($(date -Is))"$'\n'
    if ((${#expected[@]} == 0)); then
      out+="<none: this arm adds no env key (the release geometry is the baseline)>"$'\n'
    else
      for kv in "${expected[@]}"; do
        if tr '\0' '\n' < "/proc/$EPID/environ" 2>/dev/null | grep -qxF "$kv"; then
          out+="$kv PRESENT"$'\n'
        else
          out+="$kv MISSING"$'\n'
          notes="${notes:+$notes,}env-missing:${kv%%=*}"
        fi
      done
    fi
    printf '%s' "$out" | tee "$envf"
  fi

  # --- 6b. THE ATOMICS PIN GATE (the validity condition of this re-measure). The step-6 env proof
  #        covers the ARM keys only; the pin is not an arm key, so nothing else asserts it. A boot
  #        whose pin did not take is not measurable: its leg is discarded, not read.
  if ((DRY)); then
    printf 'DRY bash %q %q %q "$EPID" | tee %q
' "$PIN_GUARD" "$key" "$elog" "$W/logs/$key-pin-guard.txt"
  elif ((boot_ok == 1)); then
    bash "$PIN_GUARD" "$key" "$elog" "$EPID" 2>&1 | tee "$W/logs/$key-pin-guard.txt"
    rc=${PIPESTATUS[0]}
    if ((rc != 0)); then
      boot_ok=0
      notes="${notes:+$notes,}pin-guard-fail"
      say "pin guard VOID for $key; the leg will be skipped"
    fi
  fi

  # --- 7. the leg, only on a boot that passed health and the sha check.
  if ((DRY)); then
    printf 'DRY %q %q --arm %q --leg %q --kind tg --ctx %q --max-tokens %q --prompt-file %q --prompt-sha256 %q --out %q --texts-dir %q --elog %q --hlog "$HLOG" --engine-pid "$EPID" --request-template %q%s | tee %q\n' \
      "$PY" "$DRIVER" "$arm" "$SHAPE" "$CTX" "$MAXTOK" "$PROMPT" "$PROMPT_SHA256" \
      "$W/records/$key" "$W/records/$key" "$elog" "$TEMPLATE" "${TIMEOUT:+ --timeout $TIMEOUT}" "$legf"
  elif ((boot_ok == 1)); then
    local -a extra=()
    [[ -n $TIMEOUT ]] && extra=(--timeout "$TIMEOUT")
    "$PY" "$DRIVER" \
      --arm "$arm" --leg "$SHAPE" --kind tg --ctx "$CTX" --max-tokens "$MAXTOK" \
      --prompt-file "$PROMPT" --prompt-sha256 "$PROMPT_SHA256" \
      --out "$W/records/$key" --texts-dir "$W/records/$key" --elog "$elog" --hlog "$HLOG" \
      --engine-pid "$EPID" \
      --request-template "$TEMPLATE" \
      "${extra[@]}" 2>&1 | tee "$legf"
    leg_rc=${PIPESTATUS[0]}
    if [[ -f $W/records/$key/$arm-$SHAPE.json ]]; then
      wall_s=$(jq -r '.wall_s // "NA"' "$W/records/$key/$arm-$SHAPE.json" 2>/dev/null)
      notes="${notes:+$notes,}wall=record"
    else
      notes="${notes:+$notes,}norec"
    fi
    say "leg $key exit $leg_rc wall_s=$wall_s"
  else
    leg_rc=SKIP
    say "leg $key skipped: the boot did not pass"
  fi

  # --- 8. the knob proof again, after the leg: the gate line is printed at FIRST USE, which is
  #        inside the leg, not at boot.
  if ((DRY)); then
    printf 'DRY { echo "--- after leg"; tr -d "\\0" < %q | grep -a "STRATA_NATIVE_MOE_\\|SWIGLU" | tail -5; } >> %q\n' "$elog" "$knobf"
  else
    { echo "--- after leg $(date -Is)"
      knob_grep "$elog" | tail -5 || true
    } >> "$knobf"
    knob_line=$(grep -am1 'native_expert_grouped\|SWIGLU' "$knobf" | tr '\t' ' ' | cut -c1-120)
    [[ -n $knob_line ]] || knob_line="-"
  fi

  # --- 9. the stop (its own invocation): sampler stop file -> stop-all.sh -> check-quiet.sh.
  if ((DRY)); then
    printf 'DRY bash %s %q\n' "$DIAG_STOP" "$key"
  else
    bash "$DIAG_STOP" "$key"
    rc=$?
    ((rc == 0)) || notes="${notes:+$notes,}stop-rc=$rc"
  fi

  # --- 10. the row. Every leg, failed or not, is in the record.
  if ((DRY)); then
    printf 'DRY printf ... >> %q   # %s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
      "$PROGRESS" "<ts>" "$r" "$arm" "<boot_ok>" "<knob_line>" "<leg_rc>" "<wall_s>" "<notes>"
  else
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
      "$(date -Is)" "$r" "$arm" "$boot_ok" "$knob_line" "$leg_rc" "$wall_s" "$notes" >> "$PROGRESS"
  fi

  # the round's own verdict for the window exit status: a clean boot and a clean leg.
  ((DRY)) && return 0
  [[ $boot_ok == 1 && $leg_rc == 0 ]]
}

# ---- the window: for each round, A0 then every arm. ---------------------------------------
rc_all=0
for r in $(seq 1 "$N"); do
  for arm in $ORDER; do
    run_arm_round "$r" "$arm" || rc_all=1
  done
done

if ((DRY)); then
  say "DRY RUN complete: nothing was created, cleared, started or stopped"
else
  say "window complete; rows in $PROGRESS"
  column -t -s $'\t' "$PROGRESS" 2>/dev/null || cat "$PROGRESS"
fi
exit "$rc_all"
