#!/usr/bin/env bash
# run-atomics-pin-tg-window.sh - the atomics pin ON-vs-OFF CLEAN TG window (2026-12-05).
# Operator-ordered ("get me a clean tg number"), autonomy granted for the whole window.
# ONE variable: STRATA_PREFILL_ATOMICS (not_allowed vs UNSET) on the SAME pinned pair (engine
# 7908b992 + helper 2204741d, run/castagna-ab-pin-20261204-atomics1) - the clean decode number.
# The clean TG protocol: SHARED PROMPT FILES both arms (--prompt-file + --prompt-sha256;
# identical bytes -> identical tokens -> identical KV; temp 0 -> identical replies, so generation
# length and draft acceptance are PAIRED BY CONSTRUCTION), the driver's --kind tg (each leg =
# fresh prefill + cached rerun, the pair is the unit), the operator's panel-tg shapes (warm
# 512 B/mt 64, tg16k 88400 B, tg64k 354000 B, tg180k 995000 B, all mt 512), :8009 only,
# boot/stop SEPARATE invocations, the SEVEN leak vars stripped on every boot, on-disk kills only,
# memory per leg (the driver's own block). Expected bonus: reply shas MATCH across arms per
# shape (temp 0, same prompt bytes) - a cross-arm determinism spot check; a mismatch on the
# OFF arm would itself be a finding.
# Phases: confounds | stop-prod | boot-on | boot-off | tg-legs-on | tg-legs-off | stop-arm KEY | restore-prod | analyze
set -euo pipefail
ROOT=/mnt/srcds/Strata
RPC=$ROOT/bench/ab-v0210/rpcprof
W=$RPC/out/ab9-atomics-pin-tg-20261205
DIAG=$ROOT/bench/fault-va/out/diagnostic-2026-11-28
DIAG_BOOT=$DIAG/diag_boot.sh
DIAG_STOP=$DIAG/diag_stop.sh
PIN=$ROOT/run/castagna-ab-pin-20261204-atomics1
WANT_SHA=7908b99240bb14118c189354008afd84e5ed357a287bc01771663e5f28fb072c
WANT_HELPER_SHA=2204741d231232d64752998894d6f33d998032195501212dbc608e20dd3168d1
CHAMP_ENGINE=6e2b48f45d26fa2095c61909dd7d6f574d058fe7cab9b3a9a7a5f951a9bca70c
CHAMP_HELPER=9d16742d5f30e9c199989f27643ee434e7aec66407f02e5cec36355109ba57b2
PY=$ROOT/.venv/bin/python
URL=http://127.0.0.1:8009/v1/chat/completions
STATE=$ROOT/run/trial-spill40-supervisor.json
PRODSTATE=$ROOT/run/prod-swift15-f16kv-mixed-supervisor.json
PROMPTS=$W/prompts
# the shared prompt digests (deterministic: the driver's own build_prompt, rng 1729, fixed tag
# arm=ATOMICS-TG-SHARED; regenerate with make-tg-shared-prompts.py)
SHA_WARM=3d488716efb356fc8d2f52724cf33701df91a8c6198e19772e1b202188dc08a2
SHA_16K=755da8e44bf3565b6ac2e49fc44a70ed49c148129b1a40e36f202d456bcf40ed
SHA_64K=705c8e4a25bc4023516d300480bd6fb94a950ffcb57558e1d2aa464b2409d8d3
SHA_180K=941980f15166676addc01e90a00730037b30f2f9034eb4b2e6c953b70ed393f6
mkdir -p "$W/logs" "$W/bootcfg"

say(){ printf '[%s] %s\n' "$(date +%H:%M:%S)" "$*"; }
die(){ printf 'REFUSING: %s\n' "$*" >&2; exit 1; }
judge_line(){ tr -d '\0' < "$1" | grep -aE 'prompt [0-9]+ tokens = .* tok/s' | tail -1 || true; }
judge_pair(){ tr -d '\0' < "$1" | grep -aE 'prompt [0-9]+ tokens = .* tok/s' | tail -2 || true; }

check_prompt(){ # check_prompt FILE WANT_SHA WANT_SIZE
  local f=$1 want=$2 size=$3 got n
  [[ -f $f ]] || die "prompt file $f missing"
  got=$(sha256sum "$f" | cut -d' ' -f1)
  [[ $got == "$want" ]] || die "prompt $f sha $got != pinned $want"
  n=$(stat -c%s "$f")
  [[ $n == "$size" ]] || die "prompt $f size $n != $size"
}

boot_arm(){ # boot_arm KEY ARMCFG EXPECT(on|off)
  local KEY=$1 ARMCFG=$2 EXPECT=$3
  local ELOG=$W/logs/$KEY-engine.log
  local CACHE=/home/srcds/strata-window-caches/$KEY
  local EXE=$PIN/rpcw-hip/strata
  local BOOTCFG=$W/bootcfg/$KEY-boot.json
  [[ -e $ARMCFG ]] || die "arm config $ARMCFG missing"
  [[ ! $ARMCFG -ef $BOOTCFG ]] || die "arm config and boot config collide (the E4 class)"
  jq --arg log "$ELOG" --arg cache "$CACHE" --arg exe "$EXE" \
    '.log=$log | .args as $a | ($a|index("--conversation-cache-dir")) as $i | .args[$i+1]=$cache | .exe=$exe' \
    "$ARMCFG" > "$BOOTCFG"
  if [[ $EXPECT == on ]]; then
    jq -e '.env.STRATA_PREFILL_ATOMICS=="not_allowed"' "$BOOTCFG" >/dev/null || die "ON boot config lost the pin env"
  else
    jq -e '(.env.STRATA_PREFILL_ATOMICS//null)==null' "$BOOTCFG" >/dev/null || die "OFF boot config carries the pin env"
  fi
  say "booting $KEY (pin $EXPECT) via diag_boot; the fill takes ~2 min"
  env -u STRATA_AI_DIR -u STRATA_DATA_DIR -u STRATA_DEV_TREE -u STRATA_DFLASH2_DIR \
      -u STRATA_HELPER_WT -u STRATA_PROD_TREE -u STRATA_ROCM_ROOT \
      DIAG_W="$W" bash "$DIAG_BOOT" "$KEY" "$BOOTCFG" "$PIN" "$WANT_SHA"
  local EPID HPID A B NTOOK NFAIL NOFF code
  EPID=$(jq -r '.engine_pid // empty' "$STATE"); [[ -n $EPID ]] || die "no engine pid in $STATE"
  A=$(sha256sum /proc/$EPID/exe | cut -d' ' -f1); [[ $A == "$WANT_SHA" ]] || die "engine sha mismatch: $A"
  HPID=$(jq -r '.helper_pid // empty' "$STATE"); [[ -n $HPID ]] || die "no helper pid in $STATE"
  B=$(sha256sum /proc/$HPID/exe | cut -d' ' -f1); [[ $B == "$WANT_HELPER_SHA" ]] || die "helper sha mismatch: $B"
  code=$(curl -s -m 8 -o /dev/null -w '%{http_code}' http://127.0.0.1:8009/health)
  [[ $code == 200 ]] || die "health code $code after boot"
  NTOOK=$(tr -d '\0' < "$ELOG" | grep -c 'atomics disallowed (the pin took)' || true)
  NFAIL=$(tr -d '\0' < "$ELOG" | grep -c 'the pin FAILED' || true)
  NOFF=$(tr -d '\0' < "$ELOG" | grep -c 'the pin is OFF' || true)
  if [[ $EXPECT == on ]]; then
    [[ $NTOOK -eq 2 ]] || die "ON arm: expected exactly 2 'the pin took' lines, got $NTOOK"
  else
    [[ $NTOOK -eq 0 && $NOFF -eq 0 ]] || die "OFF arm: expected 0 pin lines, got took=$NTOOK off=$NOFF"
  fi
  [[ $NFAIL -eq 0 ]] || die "pin FAILED lines present: $NFAIL"
  say "$KEY booted: engine sha16 ${A:0:16} ok, helper sha16 ${B:0:16} ok, health 200, pin lines took=$NTOOK failed=$NFAIL off=$NOFF"
}

tg_legs(){ # tg_legs KEY ARM
  local KEY=$1 ARM=$2
  local ELOG=$W/logs/$KEY-engine.log
  local HLOG
  HLOG=$(jq -r '.helper_log // empty' "$STATE"); [[ -n $HLOG ]] || die "no helper log in $STATE"
  check_prompt $PROMPTS/warm.txt   $SHA_WARM     512
  check_prompt $PROMPTS/tg16k.txt $SHA_16K   88400
  check_prompt $PROMPTS/tg64k.txt $SHA_64K  354000
  check_prompt $PROMPTS/tg180k.txt $SHA_180K 995000
  say "shared prompt files verified (4/4 digests + sizes)"
  say "warm leg ($ARM): shared 512 B, mt 64"
  $PY $RPC/ab9_driver.py --arm "$ARM" --leg warm --kind warm --ctx 512 --max-tokens 64 \
      --prompt-file $PROMPTS/warm.txt --prompt-sha256 $SHA_WARM \
      --out "$W" --elog "$ELOG" --hlog "$HLOG" --url "$URL"
  say "judge: $(judge_line "$ELOG")"
  local s name size sha
  for s in tg16k:88400:16k tg64k:354000:64k tg180k:995000:180k; do
    name=${s%%:*}
    size=${s#*:}; size=${size%%:*}
    case $name in tg16k) sha=$SHA_16K;; tg64k) sha=$SHA_64K;; tg180k) sha=$SHA_180K;; esac
    say "tg leg $name ($ARM): shared $size B (~${s##*:} tokens), mt 512, fresh + cached pair"
    $PY $RPC/ab9_driver.py --arm "$ARM" --leg "$name" --kind tg --ctx "$size" --max-tokens 512 \
        --prompt-file $PROMPTS/$name.txt --prompt-sha256 "$sha" \
        --out "$W" --elog "$ELOG" --hlog "$HLOG" --url "$URL"
    say "judge pair (fresh, then cached):"
    judge_pair "$ELOG" | sed 's/^/  /'
  done
  say "tg legs done for $ARM"
}

case ${1:-} in
  confounds)
    say "confound capture (clean TG window; both arms same-day, ON boot first, shared prompt bytes)"
    date -Is; uptime
    free -m | head -3
    echo "-- swap --"; cat /proc/swaps
    echo "-- VII VRAM --"; rocm-smi --showmeminfo vram --csv 2>/dev/null | head -6 || true
    echo "-- 3080 --"; nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader 2>/dev/null || true
    echo "-- top rss --"; ps -eo comm,rss --sort=-rss | head -8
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
  boot-on)   boot_arm ATOMICS-PIN-ON-TG  $RPC/arm-atomics-pin-on.json  on  ;;
  boot-off)  boot_arm ATOMICS-PIN-OFF-TG $RPC/arm-atomics-pin-off.json off ;;
  tg-legs-on)  tg_legs ATOMICS-PIN-ON-TG  ATOMICS-PIN-ON-TG  ;;
  tg-legs-off) tg_legs ATOMICS-PIN-OFF-TG ATOMICS-PIN-OFF-TG ;;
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
    [[ $A == "$CHAMP_ENGINE" ]] || die "restored engine sha mismatch: $A"
    HPID=$(jq -r '.helper_pid // empty' "$PRODSTATE")
    B=$(sha256sum /proc/$HPID/exe | cut -d' ' -f1)
    [[ $B == "$CHAMP_HELPER" ]] || die "restored helper sha mismatch: $B"
    say "prod restored: health 200, engine sha16 ${A:0:16} ok, helper sha16 ${B:0:16} ok"
    ;;
  analyze)
    say "records.py consolidated table (this window only)"
    $PY $RPC/records.py "$W"
    ;;
  *) die "unknown phase: ${1:-}" ;;
esac