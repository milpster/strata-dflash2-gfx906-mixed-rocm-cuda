#!/usr/bin/env bash
# tg_ab_stub_boot.sh - CPU-only stand-in for diag_boot.sh, used only by test_tg_ab.sh.
#
# Accepts the argv tg_ab.sh sends and writes into $FAULT_VA_DIAG_ROOT:
#   logs/W8-<arm>-pp-r0.engine.log      one synthetic judge line per read
#   records/<arm>-cold<i>-<stamp>.json  one ab9_driver-shaped record per read
#   logs/ptrguard-*.engine.log           only in the guard scenarios
# It never boots, opens a socket, queries a GPU or signals a process. tg_ab.sh only uses it with
# TG_AB_FIXTURE=1; without that it refuses the hook.
#
# TG_AB_STUB_SCENARIO: clean (default), partial, short, badsha, missing, reuse, hang,
#                      guardseam, guardabsent.
set -uo pipefail
ROOT=${FAULT_VA_DIAG_ROOT:?FAULT_VA_DIAG_ROOT is required}
SCEN=${TG_AB_STUB_SCENARIO:-clean}
ARM=A
ENGINE=
READS=2
MAXTOK=256
GUARD=on
CORPUS_DIR=''
CORPUS_NAME=''
CORPUS_CTX=323200

while (($#)); do
  case $1 in
    --run) shift ;;
    --dry-run) printf 'stub: dry run\n'; exit 0 ;;
    --arm) ARM=$2; shift 2 ;;
    --engine) ENGINE=$2; shift 2 ;;
    --reads) READS=$2; shift 2 ;;
    --max-tokens) MAXTOK=$2; shift 2 ;;
    --guard) GUARD=$2; shift 2 ;;
    --corpus-dir) CORPUS_DIR=$2; shift 2 ;;
    --corpus-name) CORPUS_NAME=$2; shift 2 ;;
    --corpus-ctx) CORPUS_CTX=$2; shift 2 ;;
    --fresh) shift ;;
    *) printf 'stub: unknown argument %s\n' "$1" >&2; exit 2 ;;
  esac
done

# The arm letter is A for both variants; the tuple name comes from the ENGINE path.
case $ENGINE in
  *helper-ipc*) name=staged ;;
  *prefix*) name=direct ;;
  *) printf 'stub: cannot tell the tuple from engine %s
' "$ENGINE" >&2; exit 2 ;;
esac
case $SCEN in clean|partial|short|badsha|missing|reuse|hang|guardseam|guardabsent|nonfinite|nonfinite_engine|practical_pair|practical_cold_only|practical_two_cold|fail) ;;
  *) printf 'stub: unknown scenario %s\n' "$SCEN" >&2; exit 2 ;; esac

STATE=${TG_AB_FIXTURE_STATE:?TG_AB_FIXTURE_STATE is required}
mkdir -p "$STATE"
n=0
[[ -f $STATE/$name.count ]] && n=$(cat "$STATE/$name.count")
n=$((n + 1))
printf '%s\n' "$n" > "$STATE/$name.count"

mkdir -p "$ROOT/cache"
: > "$ROOT/cache/regenerable.bin"
if [[ $SCEN == fail ]]; then
  printf 'stub: failing deliberately (exit 1) with a cache dir left behind\n'
  exit 1
fi
if [[ $SCEN == hang ]]; then
  printf 'stub: hang entered arm=%s\n' "$name" >> "$STATE/hang.marker"
  trap 'printf "stub: TERM received\n" >> "$STATE/hang.term"; exit 143' TERM INT
  for _ in $(seq 1 600); do sleep 1; done
  exit 0
fi

if [[ $SCEN == short ]]; then
  RATES=(50 50); PPS=(45 45); GENS=(16 16)
elif [[ $SCEN == partial && $name == direct && $n -ge 2 ]]; then
  RATES=(12.15 40.0); PPS=(45.2 44.6); GENS=(256 37)
elif [[ $name == staged ]]; then
  RATES=(11.5 11.5); PPS=(45 45); GENS=(256 256)
else
  RATES=(10.5 10.5); PPS=(45 45); GENS=(256 256)
fi
REUSED=(0 0)
[[ $SCEN == reuse ]] && REUSED=(58435 0)

sha=$(sha256sum -- "$ENGINE" | cut -d' ' -f1)
[[ $SCEN == badsha ]] && sha=0000000000000000000000000000000000000000000000000000000000000000
elog=$ROOT/logs/W8-$ARM-pp-r0.engine.log
mkdir -p "$ROOT/logs" "$ROOT/records"
: > "$elog"
stamp=$(date +%Y%m%d-%H%M%S)
for ((i = 1; i <= READS; i++)); do
  gen=${GENS[$((i - 1))]}
  tps=${RATES[$((i - 1))]}
  pp=${PPS[$((i - 1))]}
  reused=${REUSED[$((i - 1))]}
  ms=$(awk -v g="$gen" -v t="$tps" 'BEGIN { printf "%.0f", g * 1000 / t }')
  corpus=$CORPUS_DIR/$CORPUS_NAME-seed$((1730 + i - 1)).ctx$CORPUS_CTX.bin
  psha=$(sha256sum -- "$corpus" 2>/dev/null | cut -d' ' -f1)
  start=$(wc -c < "$elog" | tr -d ' ')
  printf 'strata serve: prompt 58435 tokens = %s reused + %s read in 1290334 ms (%s tok/s), %s generated in %s ms (%s tok/s)\n' \
    "$reused" "$((58435 - reused))" "$pp" "$gen" "$ms" "$tps" >> "$elog"
  # The engine-side #879 marker, inside this read's own byte window.
  [[ $SCEN == nonfinite_engine ]] && printf 'strata serve: non-finite logits (#879) at token 131\n' >> "$elog"
  # Practical 1024tg: the cold request, then a KV-reusing continuation in the SAME window.
  if [[ $SCEN == practical_pair && $i == 1 ]]; then
    printf 'strata serve: prompt 239923 tokens = 239388 reused + 535 read in 11700 ms (45.7 tok/s), 494 generated in 19073 ms (25.9 tok/s)\n' >> "$elog"
  fi
  if [[ $SCEN == practical_two_cold && $i == 1 ]]; then
    printf 'strata serve: prompt 239923 tokens = 0 reused + 239923 read in 740000 ms (324.2 tok/s), 100 generated in 3900 ms (25.6 tok/s)\n' >> "$elog"
  fi
  end=$(wc -c < "$elog" | tr -d ' ')
  [[ $SCEN == missing ]] && continue
  jq -n --arg arm "$ARM" --argjson i "$i" --argjson start "$start" --argjson end "$end" \
    --arg elog "$elog" --arg engine "$ENGINE" --arg sha "$sha" --arg psha "$psha" \
    --argjson gen "$gen" --argjson tps "$tps" --argjson maxtok "$MAXTOK" '
    {arm:$arm, leg:"cold\($i)-stub", kind:"prefill", ctx:323200, max_tokens:$maxtok,
     wall_s:20.0, elog:$elog, prompt_sha256:$psha,
     requests:[{index:0, wall_s:20.0, elog_start:$start, elog_end:$end}],
     mem:{max_rss_mib:41200, min_avail_mib:14200, max_swap_used_mib:2200,
          max_vram_mib:{card0:16200, card1:16180}},
     engine_exe:$engine, engine_sha256:$sha}' > "$ROOT/records/$ARM-cold$i-$stamp.json"
  printf 'stub: read %s/%s %s generated at %s tok/s, reused %s\n' "$i" "$READS" "$gen" "$tps" "$reused"
done

# The server-side #879 marker goes to the boot log (port_ab_boot writes server stdout there).
if [[ $SCEN == nonfinite ]]; then
  printf '[strata] non-finite after 130 tokens (#879); ending the reply as length\n' \
    > "$ROOT/logs/W8-$ARM-pp-r0-boot.log"
  printf '[strata] sending the request again once\n' >> "$ROOT/logs/W8-$ARM-pp-r0-boot.log"
fi

if [[ $SCEN == guardseam && $GUARD == on ]]; then
  g=$ROOT/logs/ptrguard-W8-$ARM-pp-r0-$stamp.engine.log
  printf 'strata ptr-guard: HOST POINTER IN DEVICE PATH: where=expert_source:hit_fill.blob ptr=0x1 offset=0 pool_base=0x0 pool_bytes=1 in_pool=1 detail=-\n' > "$g"
  printf 'strata generate: R4 expert-cache hits 3 (1 admitted, 0 refused, cache 97%% full)\n' >> "$g"
fi
if [[ $SCEN == guardabsent && $GUARD == on ]]; then
  : > "$ROOT/logs/ptrguard-W8-$ARM-pp-r0-$stamp.engine.log"
fi
printf 'stub: boot %s arm=%s (%s) scenario=%s\n' "$n" "$ARM" "$name" "$SCEN"
exit 0
