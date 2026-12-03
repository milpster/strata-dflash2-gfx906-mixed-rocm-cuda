#!/usr/bin/env bash
# run_withinboot_repeat.sh [--dry-run]
#
# THE DIVERGENCE LANE'S WITHIN-BOOT REPEAT - ONE pinned boot, FOUR identical sends, greedy temp 0.
# The unit of the open defect is the REQUEST, not the boot: records/TESTPREFAULT holds one boot,
# four identical sends and three different warm replies (oracle review sections 3, 8, 9). This
# window repeats exactly that on the pinned binary all 14 castagna legs measured, and prints the
# per-chunk prefill counters that localise the first flip.
#
# Basis: bench/fault-va/out/castagna-ab-window-2026-12-03/oracle-review-arms-divergence-map-2026-12-03.md
# sections 4 (the divergence is measured in prefill), 8 (candidate order) and 9 (the experiment).
# The arm config is that window's A1.json, which already carries STRATA_PREFILL_TIMING=1 (the
# primary detector) and STRATA_DECODE_TIMING=1. This runner changes ONLY .log, the
# --conversation-cache-dir arg, .exe, and adds two env keys:
#   STRATA_SPEC_TRACE         per-round committed token ids
#   STRATA_DUMP_FIRST_LOGITS  the first window's logits
# so "does the first decode step already differ" is answered without a text diff.
#
# usage: bash run_withinboot_repeat.sh [--dry-run]
#   --dry-run  print the full command sequence (config rewrite, boot, identity reads, both driver
#              calls, the analysis, the stop) and exit; nothing is created, cleared, started or
#              stopped. The read-only probes DO run: the :8009 quiet check, the pin sha256, the
#              strings check and the config/prompt digests - a dry run that could not pass them is
#              not a rehearsal.
#
# THE QUIET CHECK: this script refuses unless :8009 answers health code 000 (nothing listening).
# The PARENT stops prod before invoking it; this script never stops or starts anything except
# through diag_boot.sh and diag_stop.sh, each in its own invocation (the serving-lane rules).
#
# THE FOUR SENDS: ab9_driver.py:352 sets runs = 2 for kind=tg and :364 loops post() over them, so
# one driver call sends exactly two identical bodies. Two calls therefore send four:
#   run1 = send 1 (cold, full prefill) + send 2 (warm, cache restore)
#   run2 = send 3 + send 4 (both warm against the same conversation cache)
# The arms are DIV1/DIV2 only so the persisted texts name cleanly; the request body is identical.
#
# set -uo pipefail and NOT -e: a failed driver call skips the remaining sends but the analysis
# still runs on whatever records exist, and the stop always runs.
set -uo pipefail

ROOT=/mnt/srcds/Strata
cd "$ROOT" || exit 1

W=bench/fault-va/out/divergence-withinboot-20261203
ABS_W=/mnt/srcds/Strata/$W
PIN=/mnt/srcds/Strata/run/castagna-ab-pin-20261203-fix1
WANT_SHA=28c318602f3461a583a5aeaa1acbd01aa78d230742720743ff0dc842ef079db4
ARM_CONFIG=bench/fault-va/out/castagna-ab-window-2026-12-03/configs/A1.json
DIAG=bench/fault-va/out/diagnostic-2026-11-28
DIAG_BOOT=$DIAG/diag_boot.sh
DIAG_STOP=$DIAG/diag_stop.sh
S=run/trial-spill40-supervisor.json
PORT=8009
PY=$ROOT/.venv/bin/python
DRIVER=bench/ab-v0210/rpcprof/ab9_driver.py
TEMPLATE=bench/ab-v0210/rpcprof/out/port-ab-20261123/request-template.json
PROMPT=bench/ab-v0210/rpcprof/out/port-ab-20261123/corpus/tg120k.ctx663838.bin
PROMPT_SHA256=c773f0e412ebdc8b3815b59cf9a4f8601c6c2c6757d717d2c1f2c1a101919b36
CTX=663838
MAXTOK=1024
SHAPE=tg120k
KEY=DIV-A1
BOOTCFG=$W/configs/$KEY.json
ELOG=$ABS_W/logs/$KEY-engine.log
CACHE=$ABS_W/cache/$KEY
SPEC_TRACE=$ABS_W/logs/$KEY-spectrace.txt
FIRST_LOGITS=$ABS_W/logs/$KEY-firstlogits.txt
ANALYZER=$W/analyze_withinboot.py
PROGRESS=$W/window-progress.tsv

usage(){
  sed -n '2,38p' "$0" | sed 's/^# \{0,1\}//'
}

say(){ echo "[$(date -Is)] $*"; }
die(){ echo "REFUSING: $*" >&2; exit 2; }

DRY=0
for arg in "$@"; do
  case "$arg" in
    --dry-run) DRY=1 ;;
    -h|--help) usage; exit 0 ;;
    *) die "unknown argument '$arg' (this runner knows --dry-run only)" ;;
  esac
done

# ---- static pre-flight. Nothing is created, cleared or started by this section.
for f in "$ARM_CONFIG" "$DIAG_BOOT" "$DIAG_STOP" "$DRIVER" "$TEMPLATE" "$PROMPT" "$ANALYZER"; do
  [[ -f $f ]] || die "missing $f"
done
[[ -x $PY ]] || die "missing python $PY"
[[ $PORT == 8009 ]] || die "the engine serves on :8009 only; got PORT=$PORT"

want_template_sha=$(sha256sum "$TEMPLATE" | cut -d' ' -f1)
want_prompt_sha=$(sha256sum "$PROMPT" | cut -d' ' -f1)
[[ $want_prompt_sha == "$PROMPT_SHA256" ]] || die "prompt file digest $want_prompt_sha != $PROMPT_SHA256 ($PROMPT)"
say "template sha256 $want_template_sha (temperature $(jq -r '.temperature' "$TEMPLATE"))"
say "prompt   $PROMPT ctx=$CTX sha256=$want_prompt_sha"

# ---- 1. the quiet check: the parent has stopped prod, so nothing may answer on :8009.
# curl prints 000 (and exits non-zero) when the connection is refused; any other code means a
# server is live and the boot would collide with it.
qcode=$(curl -s -o /dev/null -m 3 -w '%{http_code}' "http://127.0.0.1:$PORT/health" 2>/dev/null || true)
[[ $qcode == 000 ]] || die ":$PORT answers health code $qcode, not 000: a server is live. The parent stops prod BEFORE invoking this script; this runner boots and stops nothing outside diag_boot/diag_stop."
say "quiet check: :$PORT health code 000 (nothing listening)"

# ---- 2. pin identity: the engine sha all 14 castagna legs measured, and the pin's helper.
# diag_boot's PAIR RULE refuses a pin without rpcw-cuda/strata-expert-helper (the launcher would
# silently run the LIVE PROD helper); this check names the same condition before any side effect.
[[ -f $PIN/rpcw-hip/strata ]] || die "missing pinned engine $PIN/rpcw-hip/strata"
got_pin=$(sha256sum "$PIN/rpcw-hip/strata" | cut -d' ' -f1)
[[ $got_pin == "$WANT_SHA" ]] || die "pin engine sha256 $got_pin != $WANT_SHA"
[[ -x $PIN/rpcw-cuda/strata-expert-helper ]] \
  || die "pin $PIN ships no executable rpcw-cuda/strata-expert-helper (diag_boot's pair rule; the launcher would run the LIVE PROD helper)"
helper_sha=$(sha256sum "$PIN/rpcw-cuda/strata-expert-helper" | cut -d' ' -f1)
say "pin engine $PIN/rpcw-hip/strata sha256=$got_pin MATCHES"
say "pin helper sha256=$helper_sha"

# ---- 3. the two env names must exist in the binary; the oracle read them from strings.
# Absent = WARN, not refuse: the counter detector (PREFILL_TIMING) does not depend on them.
present=$(strings "$PIN/rpcw-hip/strata" | grep -xF -e STRATA_SPEC_TRACE -e STRATA_DUMP_FIRST_LOGITS || true)
for sym in STRATA_SPEC_TRACE STRATA_DUMP_FIRST_LOGITS; do
  if grep -qxF "$sym" <<<"$present"; then
    say "strings: $sym PRESENT in the pinned engine"
  else
    say "WARNING: strings: $sym ABSENT from the pinned engine (its file will be empty/absent; the counter detector is unaffected)"
  fi
done

# ---- the dry run: print the whole sequence, then exit before the first side effect.
if ((DRY)); then
  say "DRY RUN: one boot $KEY, four identical sends, pin=$PIN sha=$WANT_SHA"
  printf "DRY jq --arg log %q --arg cache %q --arg exe %q --arg spectrace %q --arg firstlogits %q '%s' %q > %q\n" \
    "$ELOG" "$CACHE" "$PIN/rpcw-hip/strata" "$SPEC_TRACE" "$FIRST_LOGITS" \
    '.log=$log | .args as $a | ($a|index("--conversation-cache-dir")) as $i | .args[$i+1]=$cache | .exe=$exe | .env.STRATA_SPEC_TRACE=$spectrace | .env.STRATA_DUMP_FIRST_LOGITS=$firstlogits' \
    "$ARM_CONFIG" "$BOOTCFG"
  printf 'DRY mkdir -p %q %q %q %q\n' "$ABS_W/configs" "$ABS_W/logs" "$ABS_W/records" "$ABS_W/cache"
  printf 'DRY DIAG_W=%s bash %s --dry-run %q %q %q %q\n' "$W" "$DIAG_BOOT" "$KEY" "$BOOTCFG" "$PIN" "$WANT_SHA"
  printf 'DRY DIAG_W=%s bash %s %q %q %q %q\n' "$W" "$DIAG_BOOT" "$KEY" "$BOOTCFG" "$PIN" "$WANT_SHA"
  printf 'DRY EPID=$(jq -r ".engine_pid // empty" %s); HLOG=$(jq -r ".helper_log // empty" %s)\n' "$S" "$S"
  printf 'DRY test "$(sha256sum /proc/$EPID/exe | cut -d" " -f1)" = %q   # abort via diag_stop on mismatch\n' "$WANT_SHA"
  for pair in "DIV1 run1" "DIV2 run2"; do
    set -- $pair
    printf 'DRY %q %q --arm %q --leg %q --kind tg --ctx %q --max-tokens %q --prompt-file %q --prompt-sha256 %q --out %q --texts-dir %q --elog %q --hlog "$HLOG" --engine-pid "$EPID" --request-template %q | tee %q\n' \
      "$PY" "$DRIVER" "$1" "$SHAPE" "$CTX" "$MAXTOK" "$PROMPT" "$PROMPT_SHA256" \
      "$W/records/$2" "$W/records/$2" "$ELOG" "$TEMPLATE" "$ABS_W/logs/$KEY-$2-driver.log"
  done
  printf 'DRY %q %q --elog %q --run %q --run %q --spec-trace %q --first-logits %q | tee %q\n' \
    "$PY" "$ANALYZER" "$ELOG" "$W/records/run1" "$W/records/run2" "$SPEC_TRACE" "$FIRST_LOGITS" \
    "$ABS_W/logs/$KEY-analysis.txt"
  printf 'DRY bash %s %q\n' "$DIAG_STOP" "$KEY"
  say "DRY RUN complete: nothing was created, cleared, started or stopped"
  exit 0
fi

# ---- real run ------------------------------------------------------------------------------
mkdir -p "$ABS_W/configs" "$ABS_W/logs" "$ABS_W/records" "$ABS_W/cache"
[[ -f $PROGRESS ]] || printf 'ts\tstep\trc\tnotes\n' > "$PROGRESS"
step(){ printf '%s\t%s\t%s\t%s\n' "$(date -Is)" "$1" "$2" "$3" >> "$PROGRESS"; }

rc_all=0
say "window start: key=$KEY pin=$PIN sha=$WANT_SHA shape=$SHAPE max_tokens=$MAXTOK"

# --- 4. the boot config: A1.json with .log, the cache dir, .exe and the two env keys changed.
if jq --arg log "$ELOG" --arg cache "$CACHE" --arg exe "$PIN/rpcw-hip/strata" \
      --arg spectrace "$SPEC_TRACE" --arg firstlogits "$FIRST_LOGITS" \
      '.log=$log
       | .args as $a | ($a|index("--conversation-cache-dir")) as $i | .args[$i+1]=$cache
       | .exe=$exe
       | .env.STRATA_SPEC_TRACE=$spectrace
       | .env.STRATA_DUMP_FIRST_LOGITS=$firstlogits' \
      "$ARM_CONFIG" > "$BOOTCFG"; then
  :
else
  step config 1 "jq failed"
  die "could not write $BOOTCFG from $ARM_CONFIG"
fi
# the boot config proof: nothing else moved (PREFILL_TIMING is the primary detector and stays 1)
if jq -e --arg cache "$CACHE" --arg exe "$PIN/rpcw-hip/strata" --arg log "$ELOG" '
      (.env.STRATA_PREFILL_TIMING == "1")
      and (.env.STRATA_SPEC_TRACE != null) and (.env.STRATA_DUMP_FIRST_LOGITS != null)
      and (.exe == $exe) and (.log == $log)
      and (.args[(.args|index("--conversation-cache-dir"))+1] == $cache)' "$BOOTCFG" >/dev/null; then
  say "boot config $BOOTCFG: log=$ELOG cache=$CACHE exe=$exe"
  say "boot config env: PREFILL_TIMING=$(jq -r '.env.STRATA_PREFILL_TIMING' "$BOOTCFG") SPEC_TRACE=$(jq -r '.env.STRATA_SPEC_TRACE' "$BOOTCFG") FIRST_LOGITS=$(jq -r '.env.STRATA_DUMP_FIRST_LOGITS' "$BOOTCFG")"
  step config 0 "ok"
else
  step config 1 "proof failed"
  die "$BOOTCFG does not carry the required rewrite"
fi

# --- 5. the boot (its own invocation). diag_boot refuses a pin without the helper, clears the
#        cache dir's .sess files, starts the sampler, waits for health and asserts the engine sha.
DIAG_W=$W bash "$DIAG_BOOT" "$KEY" "$BOOTCFG" "$PIN" "$WANT_SHA"
boot_rc=$?
step boot "$boot_rc" "diag_boot"
if ((boot_rc != 0)); then
  say "boot $KEY returned $boot_rc; no sends. Stopping what the boot started."
  bash "$DIAG_STOP" "$KEY"
  step stop "$?" "after failed boot"
  exit 1
fi

# --- 6. identity after the boot: pid and helper log from the supervisor state file, engine sha
#        from /proc/<pid>/exe. A mismatch is not measured data; stop and leave.
EPID=$(jq -r '.engine_pid // empty' "$S" 2>/dev/null)
HLOG=$(jq -r '.helper_log // empty' "$S" 2>/dev/null)
if [[ ! $EPID =~ ^[0-9]+$ ]] || [[ ! -e /proc/$EPID/exe ]]; then
  say "no live engine pid in $S (state=$(jq -r '.state // "?"' "$S" 2>/dev/null)); stopping."
  bash "$DIAG_STOP" "$KEY"
  step identity 1 "no-engine-pid"
  exit 1
fi
GOT=$(sha256sum "/proc/$EPID/exe" | cut -d' ' -f1)
if [[ $GOT != "$WANT_SHA" ]]; then
  say "engine sha256 $GOT != $WANT_SHA; stopping."
  bash "$DIAG_STOP" "$KEY"
  step identity 1 "sha-mismatch"
  exit 1
fi
if [[ -z $HLOG ]] || [[ ! -f $HLOG ]]; then
  say "helper log '$HLOG' from $S is not a file; the driver cannot size it. Stopping."
  bash "$DIAG_STOP" "$KEY"
  step identity 1 "no-helper-log"
  exit 1
fi
say "identity: engine_pid=$EPID sha256=$GOT helper_log=$HLOG"
step identity 0 "engine_pid=$EPID"

# --- 7. the four sends: two driver calls, two identical bodies each (ab9_driver.py:352,364).
run_driver(){  # run_driver ARM RUNNAME
  local arm=$1 run=$2 out="$W/records/$2" log="$ABS_W/logs/$KEY-$2-driver.log" rc
  say "sends for $run (arm $arm): two identical bodies, kind=tg"
  "$PY" "$DRIVER" \
    --arm "$arm" --leg "$SHAPE" --kind tg --ctx "$CTX" --max-tokens "$MAXTOK" \
    --prompt-file "$PROMPT" --prompt-sha256 "$PROMPT_SHA256" \
    --out "$out" --texts-dir "$out" \
    --elog "$ELOG" --hlog "$HLOG" --engine-pid "$EPID" \
    --request-template "$TEMPLATE" 2>&1 | tee "$log"
  rc=${PIPESTATUS[0]}
  return "$rc"
}

sends_ok=0
run_driver DIV1 run1
r1=$?
step run1 "$r1" "DIV1"
if ((r1 == 0)); then
  run_driver DIV2 run2
  r2=$?
  step run2 "$r2" "DIV2"
  ((r2 == 0)) && sends_ok=1
  ((r2 == 0)) || say "driver run2 returned $r2; the analysis still runs on what exists"
else
  say "driver run1 returned $r1; run2 skipped, the analysis still runs on what exists"
  step run2 SKIP "run1 failed"
fi

# --- 8. the analysis: the primary detector (per-chunk prefill counters) and the sha grouping.
#        Always runs, even after a failed send, so a partial window still yields its evidence.
"$PY" "$ANALYZER" \
  --elog "$ELOG" --run "$W/records/run1" --run "$W/records/run2" \
  --spec-trace "$SPEC_TRACE" --first-logits "$FIRST_LOGITS" 2>&1 | tee "$ABS_W/logs/$KEY-analysis.txt"
arc=${PIPESTATUS[0]}
step analysis "$arc" "see $ABS_W/logs/$KEY-analysis.txt"
((arc == 0)) || rc_all=1

# --- 9. the stop (its own invocation): sampler stop file -> stop-all.sh -> check-quiet.sh.
bash "$DIAG_STOP" "$KEY"
s_rc=$?
step stop "$s_rc" "diag_stop"
((s_rc == 0)) || rc_all=1

((sends_ok == 1)) || rc_all=1
if ((rc_all == 0)); then
  say "window complete: boot + four sends + analysis + stop, all clean"
else
  say "window finished with failures; rows in $PROGRESS"
fi
column -t -s $'\t' "$PROGRESS" 2>/dev/null || cat "$PROGRESS"
exit "$rc_all"
