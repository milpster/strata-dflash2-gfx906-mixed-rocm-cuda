#!/usr/bin/env bash
# gate_legs.sh [--dry-run] - the oracle's gate-leg window: B0/F1/F2 x 4 legs, TWELVE boots
# (n=4 since 2026-12-04, the operator's gate redesign; commit 9cb2239dba).
#
# Authority: bench/fault-va/out/divergence-withinboot-20261203/oracle-review-window-result-2026-12-03.md
# section 5 (the arm table, the per-leg fields, the reading rule) and section 8 (the <=10 line
# leg list). Quoted, so this script cannot drift from the reviewed design:
#   B0 = A1.json (tier on, default)      reference for tps and sha
#   F1 = A1 + --adapt-every 100000       tier on, no swap round fires; the promotion candidate
#   F2 = A1 + --adapt-every 0            the measured arm; prices the full tier-off
#   "F1 passes the gate only if gen_tps >= B0 + 2.0% and sha == B0's; F2 cannot pass it and is
#    the cost bound."
#   "Per leg: gen_tps, ttft, completion sha, and the memory fields the operator requires
#    (max_rss_mib, min_avail_mib, max_swap_used_mib, per-card max_vram_mib) beside every rate;
#    repeat legs per arm so the within-arm repeat sha is itself a measurement (two at the
#    original n=2, four since the operator's 2026-12-04 redesign). No logits dump in this leg.
#    Capture engine stdout."
#
# ONE BOOT PER LEG, NOT ONE BOOT PER WINDOW: the regime the castagna window set (window-record-2026-12-03.md section 1,
# ab_window_runner.sh run_arm_round) is one boot per leg, its own key, its own conversation-cache
# dir (diag_boot clears that dir's .sess files before the boot), so every leg's request 0 is a
# true cold prefill and no leg resumes another leg's parked cache. This script follows that
# regime exactly: a leg is <ARM>-L<k>, k in 1..4 (six boots at n=2, twelve since 9cb2239dba).
#
# WHAT IS DELIBERATELY ABSENT (section 8 items 9 and 10, and the G5 finding):
#   no STRATA_LOGITS_DUMP, no STRATA_SPEC_TRACE, no STRATA_DUMP_FIRST_LOGITS (the dump costs the
#   per-window sync and ~8 GB, and sha plus repeat equality are the metrics);
#   no STRATA_ROUTE_STATS either. It was the reason the oracle asked for stdout capture, but the
#   summary it feeds is printed at generate.cpp:26053-26089, which is OUTSIDE the serve block
#   (generate.cpp:12037-24544, which ends in "return 0"). It is one-shot-path output and does not
#   exist on --serve at any redirect, so setting it here would be an inert knob (the FIT17 lesson).
#   No FIT17 build; nothing on :8009 outside this window.
#
# ENGINE STDOUT: see patch_trial_engine_stdout.py. The engine's stdout is a PIPE owned by
# serve/server.py (Popen(stdout=PIPE, stderr=log) at v0215/serve/server.py:1302-1304), so no
# shell redirect in the launcher can reach it. This script builds a TRIAL copy of the pinned serve
# tree whose two stdout readers tee every line into the boot config's .log, and boots through that
# copy (STRATA_PROD_WORK). The pinned prod tree is read only and its sha is re-asserted.
#
# usage: bash gate_legs.sh [--dry-run]
#   --dry-run  print, for each of the twelve legs, the exact boot command and every step, then exit.
#              The read-only preflight still runs (pin sha, prompt and template digests, the
#              :8009 quiet check, the strings and args proofs) - a dry run that could not pass
#              them is not a rehearsal. Nothing is created, cleared, started or stopped.
set -uo pipefail

ROOT=/mnt/srcds/Strata
cd "$ROOT" || exit 1

W=bench/fault-va/out/divergence-withinboot-20261203
ABS_W=/mnt/srcds/Strata/$W
PIN=/mnt/srcds/Strata/run/castagna-ab-pin-20261203-fix1
EXE=$PIN/rpcw-hip/strata
WANT_SHA=28c318602f3461a583a5aeaa1acbd01aa78d230742720743ff0dc842ef079db4
HELPER_WANT=2204741d231232d64752998894d6f33d998032195501212dbc608e20dd3168d1

DIAG=bench/fault-va/out/diagnostic-2026-11-28
DIAG_BOOT=$DIAG/diag_boot.sh
DIAG_STOP=$DIAG/diag_stop.sh
S=run/trial-spill40-supervisor.json
PORT=8009
PY=$ROOT/.venv/bin/python
DRIVER=bench/ab-v0210/rpcprof/ab9_driver.py
TEMPLATE=bench/ab-v0210/rpcprof/out/port-ab-20261123/request-template.json
TEMPLATE_SHA=1367e0c041b3e7e6abceef27587f9ffbb8ff1d8b2ea4cc7d0141d9e945a18abd
PROMPT=bench/ab-v0210/rpcprof/out/port-ab-20261123/corpus/tg120k.ctx663838.bin
PROMPT_SHA256=c773f0e412ebdc8b3815b59cf9a4f8601c6c2c6757d717d2c1f2c1a101919b36
CTX=663838
MAXTOK=1024
LEG=tg120k

# the three arms. B0 is the castagna window's own A1.json, unchanged: it is the reference the
# other two are one argument away from.
BASIS=bench/fault-va/out/castagna-ab-window-2026-12-03/configs/A1.json
ARM_B0=$BASIS
ARM_F1=$W/configs/F1-adapt100000.json
ARM_F2=$W/configs/A1-adapt0.json
# each arm's declared delta from the basis: the ONLY argument pair it may add, and its value.
declare -A ARM_EXTRA_FLAG=( [B0]="" [F1]="--adapt-every" [F2]="--adapt-every" )
declare -A ARM_EXTRA_VALUE=( [B0]="" [F1]="100000" [F2]="0" )
ARMS=(B0 F1 F2)
# 2026-12-04: the operator chose n=4 legs/arm (the gate redesign; the +2.0% bar is below
# the 6.8-13.7% noise floor at n=2). 12 boots total. The within-arm repeat shas double as the
# per-prefill race-frequency measurement (double-cold verdict, journal c25337bbb9).
LEGS=(L1 L2 L3 L4)

PATCH=$W/patch_trial_engine_stdout.py
TRIAL_SERVE=$ABS_W/trial-serve
PROD_SERVE_SHA=b6463e7b99a0d74cb5bee783e41e401bb5728abccf8870fea13f5c44951c1182

RECORDS=$W/records/gate
PROGRESS=$W/gate-progress.tsv
METRICS=$W/gate_leg_metrics.py
SUMMARIZE=$W/gate_summarize.py

usage(){ sed -n '2,46p' "$0" | sed 's/^# \{0,1\}//'; }
say(){ echo "[$(date -Is)] $*"; }
die(){ echo "REFUSING: $*" >&2; exit 2; }

DRY=0
while (($#)); do
  case "$1" in
    --dry-run) DRY=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) die "unknown argument '$1' (this script knows --dry-run)" ;;
  esac
done

# ---- static pre-flight: nothing created, cleared or started ------------------------------
for f in "$ARM_B0" "$ARM_F1" "$ARM_F2" "$DIAG_BOOT" "$DIAG_STOP" "$DRIVER" "$TEMPLATE" \
         "$PROMPT" "$PATCH" "$METRICS" "$SUMMARIZE"; do
  [[ -f $f ]] || die "missing $f"
done
[[ -x $PY ]] || die "missing python $PY"
[[ $PORT == 8009 ]] || die "the engine serves on :8009 only; got PORT=$PORT"

# ---- the pin: engine sha, helper present (diag_boot's pair rule) and its sha --------------
[[ -f $EXE ]] || die "missing pinned engine $EXE"
got_pin=$(sha256sum "$EXE" | cut -d' ' -f1)
[[ $got_pin == "$WANT_SHA" ]] || die "pin engine sha256 $got_pin != $WANT_SHA"
[[ -x $PIN/rpcw-cuda/strata-expert-helper ]] \
  || die "pin ships no executable rpcw-cuda/strata-expert-helper (diag_boot's pair rule)"
helper_sha=$(sha256sum "$PIN/rpcw-cuda/strata-expert-helper" | cut -d' ' -f1)
say "pin engine sha256=$got_pin MATCHES; helper sha256=$helper_sha"
if [[ $helper_sha != "$HELPER_WANT" ]]; then
  say "WARNING: helper sha256 $helper_sha != the recorded $HELPER_WANT (the pin is shared; the engine sha is the gate)"
fi

# ---- the request: frozen template and prompt, digests asserted ---------------------------
want_template_sha=$(sha256sum "$TEMPLATE" | cut -d' ' -f1)
[[ $want_template_sha == "$TEMPLATE_SHA" ]] || die "template digest $want_template_sha != $TEMPLATE_SHA"
want_prompt_sha=$(sha256sum "$PROMPT" | cut -d' ' -f1)
[[ $want_prompt_sha == "$PROMPT_SHA256" ]] || die "prompt digest $want_prompt_sha != $PROMPT_SHA256"
say "template sha256 $want_template_sha (temperature $(jq -r '.temperature' "$TEMPLATE"), greedy)"
say "prompt   $PROMPT ctx=$CTX sha256=$want_prompt_sha"

# ---- the arm configs: env dead-key guard AND the args guard -------------------------------
# The env guard is the FIT17 lesson: a config key the pinned engine never reads is an inert flip
# and a wasted boot. The args guard is the same rule for .args, and it is what makes F1/F2
# provably "A1 plus one pair" rather than "some other tuple".
strings_out=$(strings "$EXE" || true)
for arm in "${ARMS[@]}"; do
  case "$arm" in
    B0) cfg=$ARM_B0 ;;
    F1) cfg=$ARM_F1 ;;
    F2) cfg=$ARM_F2 ;;
  esac
  [[ -f $cfg ]] || die "missing arm config for $arm: $cfg"
  cfg_sha=$(sha256sum "$cfg" | cut -d' ' -f1)

  # 1. the args guard: exactly the basis args, plus this arm's declared pair (or nothing for B0).
  flag=${ARM_EXTRA_FLAG[$arm]}
  value=${ARM_EXTRA_VALUE[$arm]}
  if [[ -n $flag ]]; then
    want_args=$(jq -c --arg f "$flag" --arg v "$value" '.args + [$f, $v]' "$BASIS")
  else
    want_args=$(jq -c '.args' "$BASIS")
  fi
  got_args=$(jq -c '.args' "$cfg")
  if [[ $got_args != "$want_args" ]]; then
    die "$arm config $cfg .args is not the basis args plus exactly [$flag $value] (diff the two with jq)"
  fi
  if [[ -n $flag ]]; then
    grep -qxF -- "$flag" <<<"$strings_out" \
      || die "$arm config names argument $flag, absent from the pinned engine's strings: the flip would be inert"
    # the value is a plain integer the engine parses; only the flag spelling is string-provable.
    # The args guard above already proved .args is the basis plus exactly [$flag, $value], so the
    # value under test is the last element - no jq lastindex (absent from this jq build).
    [[ $(jq -r '.args[-1]' "$cfg") == "$value" ]] \
      || die "$arm config $flag value is $(jq -r '.args[-1]' "$cfg"), not $value"
    say "arm $arm args: basis A1.json + [$flag $value]; '$flag' PRESENT in the pinned engine (exact string)"
  else
    say "arm $arm args: identical to the basis A1.json (no argument added)"
  fi

  # 2. the env dead-key guard: every env key that differs from the basis must be a real name.
  dead=()
  while IFS= read -r k; do
    [[ -n $k ]] || continue
    dv=$(jq -r --arg k "$k" '.env[$k] // empty' "$BASIS")
    cv=$(jq -r --arg k "$k" '.env[$k] // empty' "$cfg")
    [[ $cv == "$dv" ]] && continue
    grep -qxF "$k" <<<"$strings_out" || dead+=("$k")
  done < <(jq -r '.env // {} | keys[]' "$cfg")
  if ((${#dead[@]})); then
    say "ABORT: arm $arm names env key(s) the pinned engine does not read: ${dead[*]}"
    die "arm $arm has dead env key(s): ${dead[*]} (absent from the pinned binary; a config-only key changes nothing)"
  fi
  say "arm $arm config $cfg sha256=$cfg_sha (env keys all read by the engine)"
done

# ---- the trial serve tree: the engine-stdout tee ----------------------------------------
# Built from the pinned tree, never into it. prod's server.py sha is asserted before AND after,
# so a mistake here cannot silently change the lane the operator serves on.
[[ -f /mnt/srcds/Strata/v0215/serve/server.py ]] || die "missing pinned serve tree /mnt/srcds/Strata/v0215/serve/server.py"
prod_before=$(sha256sum /mnt/srcds/Strata/v0215/serve/server.py | cut -d' ' -f1)
[[ $prod_before == "$PROD_SERVE_SHA" ]] \
  || say "WARNING: pinned v0215/serve/server.py sha256 $prod_before != the recorded $PROD_SERVE_SHA (it changed since this script was written; the patch re-checks its anchors and refuses if they moved)"

if ((DRY)); then
  say "DRY: the trial serve tree would be built by: $PY $PATCH --work /mnt/srcds/Strata/v0215 --dest $TRIAL_SERVE"
else
  "$PY" "$PATCH" --work /mnt/srcds/Strata/v0215 --dest "$TRIAL_SERVE" || die "the trial serve tree could not be built"
  prod_after=$(sha256sum /mnt/srcds/Strata/v0215/serve/server.py | cut -d' ' -f1)
  [[ $prod_after == "$prod_before" ]] || die "prod serve/server.py changed ($prod_before -> $prod_after); refusing to boot"
  say "prod v0215/serve/server.py sha256=$prod_after UNCHANGED (the tee lives only in the trial copy)"
fi

# the static proof of the stdout fix: the tee call sits in BOTH readers of the engine's stdout.
tee_file=$TRIAL_SERVE/serve/server.py
if ((DRY)); then tee_file=/dev/null; fi
tee_proof(){  # tee_proof FILE
  local f=$1
  if [[ ! -f $f ]]; then
    echo "  (the trial tree is not built yet; a real run builds it and asserts this)"
    return 0
  fi
  echo "  $f"
  echo "    'def engine_stdout_tee('     x$(grep -c 'def engine_stdout_tee(' "$f" || true)   (one helper, module level)"
  echo "    'for line in proc.stdout:'   x$(grep -c 'for line in proc.stdout:' "$f" || true)   (the two stdout readers: _ready_pump, _pump)"
  echo "    'engine_stdout_tee(line)'    x$(grep -c 'engine_stdout_tee(line)' "$f" || true)   (must equal the reader count)"
  echo "    STRATA_ENGINE_STDOUT_LOG     x$(grep -c 'STRATA_ENGINE_STDOUT_LOG' "$f" || true)"
}
say "stdout fix (the equivalent of '>> \$ELOG 2>&1' on the engine start, which a shell redirect cannot do: that fd is a pipe):"
tee_proof "$tee_file"

# ---- the quiet check: nothing may answer on :8009 ---------------------------------------
qcode=$(curl -s -o /dev/null -m 3 -w '%{http_code}' "http://127.0.0.1:$PORT/health" 2>/dev/null || true)
[[ $qcode == 000 ]] || die ":$PORT answers health code $qcode, not 000: a server is live. The parent stops prod BEFORE invoking this; this script boots and stops nothing outside diag_boot/diag_stop."
say "quiet check: :$PORT health code 000 (nothing listening)"

say "free space: /home $(df -h --output=avail /home 2>/dev/null | tail -1 | tr -d ' ') available; /mnt $(df -h --output=avail /mnt 2>/dev/null | tail -1 | tr -d ' ') available (no dump this leg: the cache park per leg is on /home)"

# ---- per-leg paths ----------------------------------------------------------------------
# every artifact of a leg is named by its key, so no leg can read or overwrite another's:
# its own boot config, elog (stderr AND, via the tee, stdout), conversation-cache dir (cleared
# by diag_boot, so its request 0 is a cold prefill) and records dir.
leg_elog(){  echo "$ABS_W/logs/$1-engine.log"; }
leg_cfg(){   echo "$W/configs/boot-$1.json"; }
leg_cache(){ echo "/home/srcds/strata-window-caches/gate-$1"; }
leg_rec(){   echo "$W/records/gate/$1"; }
leg_drvlog(){ echo "$ABS_W/logs/$1-driver.log"; }

# ---- the dry run: the twelve legs, exactly as they would run -----------------------------
if ((DRY)); then
  say "DRY RUN: TWELVE separate boots (B0/F1/F2 x L1-L4), pin=$PIN sha=$WANT_SHA"
  say "DRY RUN: one boot per leg, its own key, its own cold cache - the castagna window's regime"
  for arm in "${ARMS[@]}"; do
    case "$arm" in B0) cfg=$ARM_B0 ;; F1) cfg=$ARM_F1 ;; F2) cfg=$ARM_F2 ;; esac
    for l in "${LEGS[@]}"; do
      key="$arm-$l"
      elog=$(leg_elog "$key"); bcfg=$(leg_cfg "$key"); cache=$(leg_cache "$key")
      rec=$(leg_rec "$key"); drvlog=$(leg_drvlog "$key")
      printf '\n=== DRY leg %s  (arm %s, arm config %s)\n' "$key" "$arm" "$cfg"
      # the jq program is printed in single quotes (readable, copy-pasteable) rather than %q-escaped
      printf "DRY jq --arg log %q --arg cache %q --arg exe %q '%s' %q > %q\n" \
        "$elog" "$cache" "$EXE" \
        '.log=$log | .args as $a | ($a|index("--conversation-cache-dir")) as $i | .args[$i+1]=$cache | .exe=$exe' \
        "$cfg" "$bcfg"
      printf 'DRY   # no env key is added: no LOGITS_DUMP, no SPEC_TRACE, no FIRST_LOGITS, no ROUTE_STATS\n'
      printf 'DRY mkdir -p %q %q %q\n' "$(dirname "$bcfg")" "$(dirname "$elog")" "$(dirname "$cache")"
      printf 'DRY DIAG_W=%s bash %s --dry-run %q %q %q %q STRATA_PROD_WORK=%s STRATA_ENGINE_STDOUT_LOG=%q\n' \
        "$W" "$DIAG_BOOT" "$key" "$bcfg" "$PIN" "$WANT_SHA" "$TRIAL_SERVE" "$elog"
      printf 'DRY DIAG_W=%s bash %s %q %q %q %q STRATA_PROD_WORK=%s STRATA_ENGINE_STDOUT_LOG=%q\n' \
        "$W" "$DIAG_BOOT" "$key" "$bcfg" "$PIN" "$WANT_SHA" "$TRIAL_SERVE" "$elog"
      printf 'DRY   # ^ the boot: STRATA_PROD_WORK boots the TRIAL serve tree, whose reader tees the engine\n'
      printf 'DRY   #   stdout into %s - the engine stderr already goes there (Popen(stderr=log)), so both\n' "$elog"
      printf 'DRY   #   streams land in that one file. prod v0215 is read only.\n'
      printf 'DRY EPID=$(jq -r ".engine_pid // empty" %s); HLOG=$(jq -r ".helper_log // empty" %s)\n' "$S" "$S"
      printf 'DRY test "$(sha256sum /proc/$EPID/exe | cut -d" " -f1)" = %q\n' "$WANT_SHA"
      printf 'DRY grep -acE "^(READY|INFO )" %q   # the stdout proof: stderr alone never carries these\n' "$elog"
      printf 'DRY %q %q --arm %q --leg %q --kind tg --ctx %q --max-tokens %q --prompt-file %q --prompt-sha256 %q --out %q --texts-dir %q --elog %q --hlog "$HLOG" --engine-pid "$EPID" --request-template %q --request-template-sha256 %q | tee %q\n' \
        "$PY" "$DRIVER" "$key" "$LEG" "$CTX" "$MAXTOK" "$PROMPT" "$PROMPT_SHA256" \
        "$rec" "$rec" "$elog" "$TEMPLATE" "$want_template_sha" "$drvlog"
      printf 'DRY %q %q --record %q/%s-%s.json\n' "$PY" "$METRICS" "$rec" "$key" "$LEG"
      printf 'DRY bash %s %q\n' "$DIAG_STOP" "$key"
    done
  done
  printf '\n=== DRY summary (after the twelve legs)\n'
  for arm in "${ARMS[@]}"; do for l in "${LEGS[@]}"; do
    key="$arm-$l"; printf 'DRY %q %q --record %q/%s-%s.json\n' "$PY" "$SUMMARIZE" "$(leg_rec "$key")" "$key" "$LEG"
  done; done
  printf 'DRY %q %q --record ... x6 --baseline-arm B0 --candidate-arm F1 --bound-arm F2 --gate-pct 2.0 | tee %q\n' \
    "$PY" "$SUMMARIZE" "$ABS_W/logs/gate-summary.txt"
  say "DRY RUN complete: nothing was created, cleared, started or stopped"
  exit 0
fi

# ---- real run ---------------------------------------------------------------------------
mkdir -p "$ABS_W/configs" "$ABS_W/logs" "$RECORDS"
[[ -f $PROGRESS ]] || printf 'ts\tleg\tarm\trc\tgen_tps\tttft_s\tsha256\trss_MiB\tavail_MiB\tswap_MiB\tnotes\n' > "$PROGRESS"
step(){ printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
  "$(date -Is)" "$1" "$2" "$3" "$4" "$5" "$6" "$7" "$8" "$9" "${10}" >> "$PROGRESS"; }

rc_all=0
say "gate window start: twelve boots B0/F1/F2 x L1-L4, pin=$PIN sha=$WANT_SHA shape=$LEG ctx=$CTX max_tokens=$MAXTOK"

for arm in "${ARMS[@]}"; do
  case "$arm" in B0) cfg=$ARM_B0 ;; F1) cfg=$ARM_F1 ;; F2) cfg=$ARM_F2 ;; esac
  for l in "${LEGS[@]}"; do
    key="$arm-$l"
    elog=$(leg_elog "$key"); bcfg=$(leg_cfg "$key"); cache=$(leg_cache "$key")
    rec=$(leg_rec "$key"); drvlog=$(leg_drvlog "$key")
    say "=== leg $key (arm $arm, config $cfg)"

    # 1. the boot config: .log, the cache dir, the pinned .exe. NOTHING else - no env key is
    #    added, so no dump and no trace, per the oracle's "no logits dump in this leg".
    if ! jq --arg log "$elog" --arg cache "$cache" --arg exe "$EXE" \
         '.log=$log | .args as $a | ($a|index("--conversation-cache-dir")) as $i | .args[$i+1]=$cache | .exe=$exe' \
         "$cfg" > "$bcfg"; then
      step "$key" "$arm" 1 "" "" "" "" "" "" "config-fail"; rc_all=1; continue
    fi
    # the proof: the rewrite moved only what it said, and added no env key at all.
    if ! jq -e --arg cache "$cache" --arg exe "$EXE" --arg log "$elog" '
          (.exe == $exe) and (.log == $log)
          and (.args[(.args|index("--conversation-cache-dir"))+1] == $cache)
          and ((.env | has("STRATA_LOGITS_DUMP")) | not)
          and ((.env | has("STRATA_SPEC_TRACE")) | not)
          and ((.env | has("STRATA_DUMP_FIRST_LOGITS")) | not)
          and ((.env | has("STRATA_ROUTE_STATS")) | not)' "$bcfg" >/dev/null; then
      step "$key" "$arm" 1 "" "" "" "" "" "" "config-proof-failed"; rc_all=1; continue
    fi
    say "boot config $bcfg: log=$elog cache=$cache exe=$EXE (no dump/trace/route-stats key)"

    # 2. the boot (its own invocation). diag_boot clears the cache dir's .sess files, starts the
    #    sampler, waits for health and asserts the engine sha. STRATA_PROD_WORK boots the trial
    #    serve tree; STRATA_ENGINE_STDOUT_LOG is the file its reader tees the engine's stdout to.
    DIAG_W=$W bash "$DIAG_BOOT" "$key" "$bcfg" "$PIN" "$WANT_SHA" \
      "STRATA_PROD_WORK=$TRIAL_SERVE" "STRATA_ENGINE_STDOUT_LOG=$elog"
    boot_rc=$?
    if ((boot_rc != 0)); then
      say "boot $key returned $boot_rc; stopping and moving on"
      bash "$DIAG_STOP" "$key"
      step "$key" "$arm" "$boot_rc" "" "" "" "" "" "" "boot-fail"; rc_all=1; continue
    fi

    # 3. identity after the boot: pid and helper log from the supervisor state, engine sha from
    #    /proc. A mismatch is not measured data.
    EPID=$(jq -r '.engine_pid // empty' "$S" 2>/dev/null)
    HLOG=$(jq -r '.helper_log // empty' "$S" 2>/dev/null)
    if [[ ! $EPID =~ ^[0-9]+$ ]] || [[ ! -e /proc/$EPID/exe ]]; then
      say "no live engine pid in $S; stopping"; bash "$DIAG_STOP" "$key"
      step "$key" "$arm" 1 "" "" "" "" "" "" "no-engine-pid"; rc_all=1; continue
    fi
    GOT=$(sha256sum "/proc/$EPID/exe" | cut -d' ' -f1)
    if [[ $GOT != "$WANT_SHA" ]]; then
      say "engine sha256 $GOT != $WANT_SHA; stopping"; bash "$DIAG_STOP" "$key"
      step "$key" "$arm" 1 "" "" "" "" "" "" "sha-mismatch"; rc_all=1; continue
    fi
    if [[ -z $HLOG ]] || [[ ! -f $HLOG ]]; then
      say "helper log '$HLOG' is not a file; stopping"; bash "$DIAG_STOP" "$key"
      step "$key" "$arm" 1 "" "" "" "" "" "" "no-helper-log"; rc_all=1; continue
    fi
    say "identity: engine_pid=$EPID sha256=$GOT helper_log=$HLOG"

    # 3b. the stdout proof on the real artifact: READY/INFO are stdout-only protocol lines, so
    #     their presence in the elog is the tee working end to end (not just in the source).
    n_stdout=$(tr -d '\0' < "$elog" 2>/dev/null | grep -acE '^(READY|INFO )' || true)
    say "stdout proof: $n_stdout line(s) starting READY/INFO in $elog (stderr alone never carries them)"

    # 4. the leg: ONE driver call, which sends two identical bodies (kind tg -> runs=2,
    #    ab9_driver.py:352-364). Request 0 is the cold prefill, request 1 the warm send.
    say "leg $key: one driver call, two identical bodies, kind=tg"
    "$PY" "$DRIVER" \
      --arm "$key" --leg "$LEG" --kind tg --ctx "$CTX" --max-tokens "$MAXTOK" \
      --prompt-file "$PROMPT" --prompt-sha256 "$PROMPT_SHA256" \
      --out "$rec" --texts-dir "$rec" \
      --elog "$elog" --hlog "$HLOG" --engine-pid "$EPID" \
      --request-template "$TEMPLATE" --request-template-sha256 "$want_template_sha" 2>&1 | tee "$drvlog"
    drc=${PIPESTATUS[0]}

    # 5. the leg's numbers, from the record and its own log slice (no re-measurement).
    recfile=$rec/$key-$LEG.json
    if [[ -f $recfile ]]; then
      "$PY" "$METRICS" --record "$recfile"
      mrc=$?
      m=$("$PY" "$METRICS" --record "$recfile" --json 2>/dev/null || echo '{}')
      step "$key" "$arm" "$drc" \
        "$(jq -r '.gen_tps // ""' <<<"$m")" "$(jq -r '.ttft_s // ""' <<<"$m")" \
        "$(jq -r '.sha256 // ""' <<<"$m")" "$(jq -r '.mem.max_rss_mib // ""' <<<"$m")" \
        "$(jq -r '.mem.min_avail_mib // ""' <<<"$m")" "$(jq -r '.mem.max_swap_used_mib // ""' <<<"$m")" \
        "metrics-rc=$mrc"
      ((mrc == 0)) || rc_all=1
    else
      say "no record at $recfile"; step "$key" "$arm" "$drc" "" "" "" "" "" "" "no-record"; rc_all=1
    fi
    ((drc == 0)) || rc_all=1

    # 6. the stop (its own invocation), before the next leg boots.
    bash "$DIAG_STOP" "$key"
    s_rc=$?
    ((s_rc == 0)) || { rc_all=1; step "$key" "$arm" "$s_rc" "" "" "" "" "" "" "stop-fail"; }
  done
done

# ---- the gate table ---------------------------------------------------------------------
say "=== gate summary (the twelve legs)"
records=()
for arm in "${ARMS[@]}"; do for l in "${LEGS[@]}"; do
  key="$arm-$l"; f=$(leg_rec "$key")/$key-$LEG.json
  [[ -f $f ]] && records+=(--record "$f")
done; done
if ((${#records[@]} < 2)); then
  say "fewer than two leg records exist; no table"; exit 1
fi
"$PY" "$SUMMARIZE" "${records[@]}" --baseline-arm B0 --candidate-arm F1 --bound-arm F2 --gate-pct 2.0 \
  2>&1 | tee "$ABS_W/logs/gate-summary.txt"
sum_rc=${PIPESTATUS[0]}
((sum_rc == 0)) || rc_all=1

if ((rc_all == 0)); then
  say "gate window complete: twelve boots, twelve legs, summary in $ABS_W/logs/gate-summary.txt"
else
  say "gate window finished with failures; rows in $PROGRESS"
fi
column -t -s $'\t' "$PROGRESS" 2>/dev/null || cat "$PROGRESS"
exit "$rc_all"
