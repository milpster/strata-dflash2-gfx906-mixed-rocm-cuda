#!/usr/bin/env bash
# run-s1s3-failinject.sh - WINDOW STEP 6: failure injection on the pinned engine (:8009).
#
# The oracle's step 6, two arms:
#   ARM 1 (standard tuple): kill the helper MID-REQUEST -> that request must fail BY NAME
#        (the walk gate: "prefill: the expert helper advertised prompt rows but stopped
#        answering (layer N); the helper is integral, so the walk cannot fall back to the
#        CPU"), and the NEXT request must ALSO fail (the latch: healthy_ stays false, a
#        disabled tier never silently re-serves on the CPU).
#   ARM 2 (--prefill-head-alias): a pre-request-2 helper kill - the per-request re-arm
#        (the prompt room is laid out again when the native output head is lent) re-enters
#        set_prompt_helper, the ONLY route where F1's fatal lines execute: "prefill helper:
#        the helper advertised prompt rows but its channel is not usable; the helper is
#        integral, so this run cannot continue".
#
# ATTEMPT-1 LESSON (2026-12-06 11:54, journaled): TERMying the supervisor FIRST is a
# GRACEFUL PAIR SHUTDOWN - the engine prints "[strata] stopping", the in-flight request
# returns 200-empty shutdown residue, and the walk gate never runs. The supervisor is the
# DESIGNED recovery (pair_supervisor.py: HELPER_FAILURES keys on the engine's own fatal
# texts, then respawns the pair). So the valid injection FREEZES the supervisor (SIGSTOP:
# no respawn, no teardown) and kills ONLY the helper BY PID. The engine must observe the
# loss itself. Unfreeze (SIGCONT) before any stop path - a STOPPED process cannot act on
# TERM inside its 60 s deadline.
#
# KILL DISCIPLINE (operator rule): every kill in this file is a direct PID kill read
# from run/trial-spill40-supervisor.json; no pkill -f / pgrep -f anywhere. SIGSTOP is
# used to freeze, never to kill.
#
# Phases (each an atomic invocation):
#   freeze-supervisor     SIGSTOP the pair supervisor (verified /proc cmdline first).
#   unfreeze-supervisor   SIGCONT it (required before diag_stop).
#   kill-helper           TERM the helper BY PID ONLY (supervisor untouched).
#   probe LABEL [PROMPT]  one chat completion (parity body: temp 0, thinking off, low
#                         reasoning; mt 512) against :8009; records wall, http code, body
#                         head, and the elog slice's fatal lines to
#                         out/s1s3-ab-20261205/failinject/<label>.json. PROMPT overrides
#                         the corpus file (fresh-prompt probes need a unique HEAD tag or
#                         the conversation cache serves them without a fresh prefill).
#   boot-headalias        assemble the single-GPU --prefill-head-alias bootcfg from
#                         stage3-s1 (gpu 0; +--short-read 0 +--prefill-head-alias) and
#                         boot via diag_boot; refuses unless the elog shows the
#                         head-alias bound line.
#   stop-arm KEY          diag_stop, its own invocation (same as every lane).
set -u
ROOT=/mnt/srcds/Strata
RPC=$ROOT/bench/ab-v0210/rpcprof
W=$RPC/out/s1s3-ab-20261205
OUT=$W/failinject
DIAG=$ROOT/bench/fault-va/out/diagnostic-2026-11-28
DIAG_BOOT=$DIAG/diag_boot.sh
DIAG_STOP=$DIAG/diag_stop.sh
PIN=${WINDOW_PIN:-$ROOT/run/round4-pin-20261206}
case $PIN in */rpcw-hip/strata) PIN=${PIN%/rpcw-hip/strata};; esac
WANT_SHA=${WINDOW_ENGINE_SHA:-0bdfbdf1bfdf832e740fff87cadd47bb3e3d2c9747048052f504c857e81abc9c}
WANT_HELPER_SHA=${WINDOW_HELPER_SHA:-9d16742d5f30e9c199989f27643ee434e7aec66407f02e5cec36355109ba57b2}
STATE=$ROOT/run/trial-spill40-supervisor.json
CORPUS=$RPC/out/port-ab-20261123/corpus
PROMPT=$CORPUS/pp8k.ctx44257.bin
URL=http://127.0.0.1:8009/v1/chat/completions
BASECFG=$ROOT/bench/fault-va/out/helper-stage3-window-20261202/configs/stage3-s1.json
HA_KEY=headalias-fi
mkdir -p "$OUT" "$W/logs" "$W/bootcfg"

say(){ printf '[%s] %s\n' "$(date +%H:%M:%S)" "$*"; }
die(){ printf 'REFUSING: %s\n' "$*" >&2; exit 1; }

# The engine's fatal texts this window asserts on (grep anchors, kept exact):
#   F1    set_prompt_helper   "the helper advertised prompt rows but its channel is not usable"
#   WALK  the per-layer gate   "stopped answering (layer" + "the walk cannot fall back to the CPU"
FATALPAT='the helper advertised prompt rows but its channel is not usable|stopped answering \(layer|the walk cannot fall back to the CPU|did not return a claimed layer.s rows whole|helper channel closed'

freeze_supervisor(){
  local sup
  [[ -f $STATE ]] || die "no trial state file $STATE (boot first)"
  sup=$(jq -r '.supervisor_pid // empty' "$STATE")
  [[ -n $sup ]] || die "no supervisor pid in $STATE"
  kill -0 "$sup" 2>/dev/null || die "supervisor $sup not alive"
  grep -qa 'pair_supervisor[.]py' "/proc/$sup/cmdline" 2>/dev/null || die "pid $sup is not the pair supervisor"
  kill -STOP "$sup" 2>/dev/null || die "SIGSTOP failed on $sup"
  sleep 1
  kill -0 "$sup" 2>/dev/null || die "supervisor $sup died on SIGSTOP"
  say "supervisor $sup FROZEN (SIGSTOP): no respawn, no teardown - engine+helper left exactly as they are"
}

unfreeze_supervisor(){
  local sup
  [[ -f $STATE ]] || die "no trial state file $STATE"
  sup=$(jq -r '.supervisor_pid // empty' "$STATE")
  [[ -n $sup ]] || die "no supervisor pid in $STATE"
  if kill -0 "$sup" 2>/dev/null; then
    kill -CONT "$sup" 2>/dev/null || die "SIGCONT failed on $sup"
    say "supervisor $sup UNFROZEN (SIGCONT) - the normal stop/teardown path works again"
  else
    say "NOTE: supervisor $sup already gone (nothing to unfreeze)"
  fi
}

kill_helper(){ # TERM the helper BY PID ONLY (the supervisor stays frozen). The engine
  # must observe the loss itself and fail the walk BY NAME - the whole point of step 6.
  local hpid epid
  [[ -f $STATE ]] || die "no trial state file $STATE (boot first)"
  hpid=$(jq -r '.helper_pid // empty' "$STATE")
  [[ -n $hpid ]] || die "no helper pid in $STATE"
  if ! kill -0 "$hpid" 2>/dev/null; then
    say "NOTE: helper $hpid already dead"
  else
    kill -TERM "$hpid" 2>/dev/null || true
    timeout 60 tail --pid="$hpid" -f /dev/null 2>/dev/null || true
    kill -0 "$hpid" 2>/dev/null && die "helper $hpid survived TERM"
    say "helper $hpid killed (TERM, supervisor frozen - no rescue, no teardown)"
  fi
  epid=$(jq -r '.engine_pid // empty' "$STATE")
  if [[ -n $epid ]] && kill -0 "$epid" 2>/dev/null; then
    say "engine $epid ALIVE with a dead helper - the failure state is observable"
  else
    say "NOTE: engine $epid is gone (the run failed hard - check the elog for the by-name fatal)"
  fi
}

probe(){
  local label=$1 pfile=${2:-$PROMPT}
  [[ -f $pfile ]] || die "prompt file missing: $pfile"
  local ELOG=$(jq -r '.engine_log // empty' "$STATE")
  [[ -n $ELOG ]] || die "no engine_log in $STATE"
  local req=$OUT/$label-request.json body=$OUT/$label-body.json res=$OUT/$label.json
  jq -Rs '{messages: [{role: "user", content: .}], max_tokens: 512, temperature: 0, enable_thinking: false, reasoning_effort: "low", stream: false}' "$pfile" > "$req"
  local e0=$(stat -c %s "$ELOG" 2>/dev/null || echo 0)
  local t0=$(date +%s.%N) code
  code=$(curl -s -m 300 -o "$body" -w '%{http_code}' -H 'Content-Type: application/json' \
         --data-binary @"$req" "$URL" 2>/dev/null) || code=000
  local t1=$(date +%s.%N)
  local e1=$(stat -c %s "$ELOG" 2>/dev/null || echo 0)
  local bhead
  bhead=$(head -c 400 "$body" 2>/dev/null | tr '\n' ' ' | tr -d '\0')
  local fatals=""
  if (( e1 > e0 )); then
    fatals=$(dd if="$ELOG" bs=1 skip="$e0" count=$((e1 - e0)) 2>/dev/null | tr -d '\0' \
             | grep -aE "$FATALPAT" | head -5)
  fi
  local wall=$(awk -v a="$t0" -v b="$t1" 'BEGIN{printf "%.3f", b-a}')
  jq -n --arg label "$label" --argjson code "$code" --arg wall "$wall" \
        --arg body "$bhead" --arg fatals "$fatals" \
        --argjson elog_start "$e0" --argjson elog_end "$e1" \
        '{label:$label, http_code:$code, wall_s:($wall|tonumber), body_head:$body,
          fatal_lines:$fatals, elog_start:$elog_start, elog_end:$elog_end,
          ts: (now|floor)}' > "$res"
  say "probe $label: http $code, wall ${wall}s, fatals: ${fatals:-<none>}"
}

boot_headalias(){ # single-GPU + --short-read 0 + --prefill-head-alias, from stage3-s1
  local KEY=$HA_KEY
  local ELOG=$W/logs/$KEY-engine.log
  local CACHE=/home/srcds/strata-window-caches/$KEY
  local EXE=$PIN/rpcw-hip/strata
  local BOOTCFG=$W/bootcfg/$KEY-boot.json
  [[ -e $BASECFG ]] || die "stage3-s1 base config missing"
  # Same assembly as the window driver (log/cache/exe), then the head-alias deltas:
  #   --gpu 0,1 -> 0 (one GPU: head-alias refuses multi-GPU layer splits)
  #   + --short-read 0 (the default 64 makes head-alias refuse)
  #   + --prefill-head-alias
  jq --arg log "$ELOG" --arg cache "$CACHE" --arg exe "$EXE" \
    '.log=$log | .args as $a | ($a|index("--conversation-cache-dir")) as $i | .args[$i+1]=$cache | .exe=$exe' \
    "$BASECFG" > "$BOOTCFG"
  # Single GPU BOTH ways: the .args pair (--gpu 0) AND the cfg-level .gpu=[0] with
  # layer_split deleted - server.py's layer_split_of() keys on len(gpu_list(cfg))>1, so
  # an args-only edit leaves --layer-split appended and conversation parking then
  # refuses a layer split on one GPU (the 12:21 flap, 6 dead generations).
  jq '(.args | index("0,1")) as $i | .args[$i] = "0" | .gpu = [0] | del(.layer_split)' \
    "$BOOTCFG" > "$BOOTCFG.ha" && mv "$BOOTCFG.ha" "$BOOTCFG"
  # Drafter swap (the 12:40 refusal: "--prefill-head-alias is unavailable: it needs
  # --mtp"; --mtp and --dflash are EXCLUSIVE - generate.cpp:987 - and stage3 drafts
  # DFlash). Transplant stage4-a1's proven MTP pair: --mtp /mnt/srcds/ai/mtp/rt
  # --mtp-draft-vocab .../draft_vocab.bin, and delete --dflash/--dflash-block.
  jq '(.args | index("--dflash")) as $i | .args |= del(.[$i, $i+1]) | (.args | index("--dflash-block")) as $j | .args |= del(.[$j, $j+1]) | .args += ["--mtp", "/mnt/srcds/ai/mtp/rt", "--mtp-draft-vocab", "/mnt/srcds/Strata-wt-helper-ipc/data/draft_vocab.bin", "--short-read", "0", "--prefill-head-alias"]' \
    "$BOOTCFG" > "$BOOTCFG.ha" && mv "$BOOTCFG.ha" "$BOOTCFG"
  jq -e '(.args | index("--dflash")) == null' "$BOOTCFG" >/dev/null || die "dflash survived (mtp is exclusive with it)"
  jq -e '(.args | index("--dflash-block")) == null' "$BOOTCFG" >/dev/null || die "dflash-block survived"
  jq -e '.args | index("--mtp") != null' "$BOOTCFG" >/dev/null || die "mtp pair lost"
  # ARM-2 memory-profile delta (12:44 + 12:47 evidence, both 400 ENOBUFS, deterministic):
  # pool at the refusal (final refill): usable 32746 pinned 25595 lent 6657 ring 21,
  # free 484 / largest_free 3 MiB - the champion cold fill + the single-card prompt
  # loans leave no contiguous hole for the final lent-slot refill. Raise the reserve
  # (the engine's own printed lever for tight cards) so the cold fill caps ~1.8 GiB
  # lower and the pool tail stays one big hole. Correctness arm, not a speed arm.
  jq '(.args | index("--vram-reserve-mib")) as $i | .args[$i+1] = "2048"' \
    "$BOOTCFG" > "$BOOTCFG.ha" && mv "$BOOTCFG.ha" "$BOOTCFG"
  jq -e '(.args | index("--vram-reserve-mib")) as $i | .args[$i+1] == "2048"' "$BOOTCFG" >/dev/null || die "reserve bump lost"
  # ARM-2 pool-cap lever (12:50/12:51 evidence: COLD_FILL=3's HARD pins fill the
  # single-GPU pool to 25.6-27.4 GiB + 6.6 GiB loans of 32 GiB usable; the final
  # lent-slot refill finds largest_free=3 MiB and dies ENOBUFS - prompt-size
  # independent). STRATA_COLD_FILL_MAX_MIB is the purpose-built cap (generate.cpp
  # ~:17248): a 22 GiB cap leaves a ~3 GiB contiguous tail. Correctness arm, not speed.
  jq '.env.STRATA_COLD_FILL_MAX_MIB = "22000"' \
    "$BOOTCFG" > "$BOOTCFG.ha" && mv "$BOOTCFG.ha" "$BOOTCFG"
  jq -e '.env.STRATA_COLD_FILL_MAX_MIB == "22000"' "$BOOTCFG" >/dev/null || die "cold-fill cap lost"
  # ARM-2 final discriminator (12:54 evidence: with the cap landed the ENOBUFS is gone
  # but the head reload lands at a different address than the boot-time capture -
  # "the output head was reloaded at another address, so the captured verify graphs
  # would read freed memory", generate.cpp:19780-19784). COLD_FILL=3's HARD pins are
  # the remaining perturbation of the address space between the lend and the reload;
  # drop the whole cold-fill env for this arm (lazy pool; correctness arm, not speed).
  jq 'del(.env.STRATA_COLD_FILL, .env.STRATA_COLD_FILL_MAX_MIB)' \
    "$BOOTCFG" > "$BOOTCFG.ha" && mv "$BOOTCFG.ha" "$BOOTCFG"
  jq -e '(.env.STRATA_COLD_FILL // null) == null' "$BOOTCFG" >/dev/null || die "COLD_FILL survived"
  jq -e '.args | index("--prefill-head-alias") != null' "$BOOTCFG" >/dev/null || die "head-alias flag lost"
  jq -e '(.args | index("0,1")) == null' "$BOOTCFG" >/dev/null || die "still two GPUs"
  jq -e '(.gpu | length) == 1' "$BOOTCFG" >/dev/null || die "cfg-level gpu is not a single card"
  jq -e '(.layer_split == null)' "$BOOTCFG" >/dev/null || die "layer_split survived (server.py would append --layer-split)"
  jq -e '.env.STRATA_PREFILL_HELPER == "1"' "$BOOTCFG" >/dev/null || die "helper lever lost"
  jq -e '(.env.STRATA_PREFILL_HELPER_PIPE // "0") != "1"' "$BOOTCFG" >/dev/null || die "PIPE lever present"
  say "booting $KEY (single GPU + --short-read 0 + --prefill-head-alias; the fill takes ~2 min)"
  env -u STRATA_AI_DIR -u STRATA_DATA_DIR -u STRATA_DEV_TREE -u STRATA_DFLASH2_DIR \
      -u STRATA_HELPER_WT -u STRATA_PROD_TREE -u STRATA_ROCM_ROOT \
      DIAG_W="$W" bash "$DIAG_BOOT" "$KEY" "$BOOTCFG" "$PIN" "$WANT_SHA"
  local EPID HPID A B code
  EPID=$(jq -r '.engine_pid // empty' "$STATE"); [[ -n $EPID ]] || die "no engine pid"
  A=$(sha256sum /proc/$EPID/exe | cut -d' ' -f1); [[ $A == "$WANT_SHA" ]] || die "engine sha mismatch: $A"
  HPID=$(jq -r '.helper_pid // empty' "$STATE"); [[ -n $HPID ]] || die "no helper pid"
  B=$(sha256sum /proc/$HPID/exe | cut -d' ' -f1); [[ $B == "$WANT_HELPER_SHA" ]] || die "helper sha mismatch: $B"
  code=$(curl -s -m 8 -o /dev/null -w '%{http_code}' http://127.0.0.1:8009/health)
  [[ $code == 200 ]] || die "health code $code"
  # THE HEAD-ALIAS PROOF: the engine must have bound it (the by-name line in the elog)
  tr -d '\0' < "$ELOG" | grep -a 'output head is prompt workspace' >/dev/null \
    || die "head-alias did not bind: no 'output head is prompt workspace' line in $ELOG"
  tr -d '\0' < "$ELOG" | grep -a 'prompt workspace' | head -2
  say "$KEY booted: engine sha16 ${A:0:16} ok, helper sha16 ${B:0:16} ok, health 200, head-alias BOUND"
}

case ${1:-} in
  freeze-supervisor) freeze_supervisor ;;
  unfreeze-supervisor) unfreeze_supervisor ;;
  kill-helper) kill_helper ;;
  probe) LABEL=${2:?need LABEL}; probe "$LABEL" "${3:-}" ;;
  boot-headalias) boot_headalias ;;
  stop-arm) KEY=${2:?need KEY}; say "stopping $KEY (diag_stop, its own invocation)"; bash "$DIAG_STOP" "$KEY" ;;
  *) die "unknown phase ${1:-} (phases: freeze-supervisor | unfreeze-supervisor | kill-helper | probe LABEL [PROMPT] | boot-headalias | stop-arm KEY)" ;;
esac