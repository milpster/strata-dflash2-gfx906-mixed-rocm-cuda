#!/usr/bin/env bash
# tg_ab_stub_boot.sh - CPU-only stand-in for diag_boot.sh, used only by test_tg_ab.sh.
#
# It accepts the argv tg_ab.sh sends (--run --fresh --guard off --arm <A|B> --reads N
# --max-tokens N --engine <path>) and writes into $FAULT_VA_DIAG_ROOT:
#   logs/W8-<arm>-pp-r0.engine.log      one synthetic judge line per read
#   records/<arm>-cold<i>-<stamp>.json  one ab9_driver-shaped record per read
#
# It never boots, opens a socket, queries a GPU or signals a process. tg_ab.sh only uses it when
# started with TG_AB_FIXTURE=1; without that it refuses the hook outright.
#
# Rates by (arm, boot number), the boot number counted per arm in $TG_AB_FIXTURE_STATE:
#   staged 1: 12.5, 11.1     staged 2: 12.7, 11.3
#   direct 1: 11.9, 10.5     direct 2: 12.15, then 37 generated at 40.0 (EOS-short, below 64)
#
# TG_AB_STUB_SCENARIO (env):
#   happy    the rates above (default)
#   short    every read 16 generated at 50 tok/s (all rejected, no pair)
#   badsha   happy rates, but every record says sha256 000...0 (provenance rejected)
#   missing  judge lines written, no records at all (artefact missing)
set -uo pipefail

MODE=dry
ARM=A
ENGINE=
READS=2
MAXTOK=256
ROOT=${FAULT_VA_DIAG_ROOT:?FAULT_VA_DIAG_ROOT is required}
SCEN=${TG_AB_STUB_SCENARIO:-happy}

while (($#)); do
  case $1 in
    --run) MODE=run; shift ;;
    --dry-run) MODE=dry; shift ;;
    --arm) ARM=$2; shift 2 ;;
    --engine) ENGINE=$2; shift 2 ;;
    --reads) READS=$2; shift 2 ;;
    --max-tokens) MAXTOK=$2; shift 2 ;;
    --guard) shift 2 ;;
    --fresh) shift ;;
    *) printf 'stub: unknown argument %s\n' "$1" >&2; exit 2 ;;
  esac
done

[[ $MODE == run ]] || { printf 'stub: dry run, nothing written\n'; exit 0; }
case $ARM in
  A) name=staged ;;
  B) name=direct ;;
  *) printf 'stub: bad --arm %s\n' "$ARM" >&2; exit 2 ;;
esac
case $SCEN in
  happy|short|badsha|missing) ;;
  *) printf 'stub: unknown TG_AB_STUB_SCENARIO %s\n' "$SCEN" >&2; exit 2 ;;
esac

STATE=${TG_AB_FIXTURE_STATE:?TG_AB_FIXTURE_STATE is required}
mkdir -p "$STATE"
n=0
[[ -f $STATE/$name.count ]] && n=$(cat "$STATE/$name.count")
n=$((n + 1))
printf '%s\n' "$n" > "$STATE/$name.count"

if [[ $SCEN == short ]]; then
  RATES=(50 50); PPS=(45.0 45.0); GENS=(16 16)
elif [[ $name == staged ]]; then
  case $n in
    1) RATES=(12.5 11.1); PPS=(45.3 44.9) ;;
    *) RATES=(12.7 11.3); PPS=(45.1 44.8) ;;
  esac
  GENS=(256 256)
else
  case $n in
    1) RATES=(11.9 10.5); PPS=(45.0 44.7) ;;
    *) RATES=(12.15 40.0); PPS=(45.2 44.6) ;;
  esac
  GENS=(256 256)
  if ((n >= 2)); then GENS=(256 37); fi
fi

if [[ $SCEN == badsha ]]; then
  sha=0000000000000000000000000000000000000000000000000000000000000000
else
  sha=$(sha256sum -- "$ENGINE" | cut -d' ' -f1)
fi
RSS=41200; AVAIL=14200; SWAP=2200; C0=16200; C1=16180
if [[ $name == direct ]]; then
  RSS=41050; AVAIL=14240; SWAP=2180; C0=16190; C1=16170
fi

elog=$ROOT/logs/W8-$ARM-pp-r0.engine.log
mkdir -p "$ROOT/logs" "$ROOT/records"
: > "$elog"
stamp=$(date +%Y%m%d-%H%M%S)
for ((i = 1; i <= READS; i++)); do
  gen=${GENS[$((i - 1))]}
  tps=${RATES[$((i - 1))]}
  pp=${PPS[$((i - 1))]}
  ms=$(awk -v g="$gen" -v t="$tps" 'BEGIN { printf "%.0f", g * 1000 / t }')
  start=$(wc -c < "$elog" | tr -d ' ')
  printf 'strata serve: prompt 58435 tokens = 0 reused + 58435 read in 1290334 ms (%s tok/s), %s generated in %s ms (%s tok/s)\n' \
    "$pp" "$gen" "$ms" "$tps" >> "$elog"
  end=$(wc -c < "$elog" | tr -d ' ')
  [[ $SCEN == missing ]] && continue
  jq -n --arg arm "$ARM" --argjson i "$i" --argjson start "$start" --argjson end "$end" \
    --arg elog "$elog" --arg engine "$ENGINE" --arg sha "$sha" \
    --argjson gen "$gen" --argjson tps "$tps" --argjson maxtok "$MAXTOK" \
    --argjson rss "$RSS" --argjson avail "$AVAIL" --argjson swap "$SWAP" \
    --argjson c0 "$C0" --argjson c1 "$C1" '
    {arm:$arm, leg:"cold\($i)-stub", kind:"prefill", ctx:323200, max_tokens:$maxtok,
     wall_s:20.0, elog:$elog,
     requests:[{index:0, wall_s:20.0, elog_start:$start, elog_end:$end}],
     mem:{max_rss_mib:$rss, min_avail_mib:$avail, max_swap_used_mib:$swap,
          max_vram_mib:{card0:$c0, card1:$c1}},
     engine_exe:$engine, engine_sha256:$sha}' > "$ROOT/records/$ARM-cold$i-$stamp.json"
  printf 'stub: read %s/%s %s generated at %s tok/s\n' "$i" "$READS" "$gen" "$tps"
done
printf 'stub: boot %s arm=%s (%s) scenario=%s engine=%s\n' "$n" "$ARM" "$name" "$SCEN" "$ENGINE"
exit 0
