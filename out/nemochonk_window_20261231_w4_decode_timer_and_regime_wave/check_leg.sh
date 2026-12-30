#!/usr/bin/env bash
set -uo pipefail
cd /mnt/srcds/land-nemochonk/merge
EV=${NC_EV:-/mnt/srcds/land-nemochonk/merge/out/nemochonk_window_20261231_w4_decode_timer_and_regime_wave}
MODE=${1:?mode: pre | post}
TAG=${2:?leg tag}
BOOT=${3:?boot tag}
LOGL=${NC_LOGL:-run/nemochonk-probe-8010.log}
PB="${NC_PREBOOT_FILE:-$EV/${BOOT}_preboot.txt}"
OUT="$EV/${NC_GATE_PREFIX:-}${TAG}_leg_gate.txt"
RC=0
say() { printf '%s\n' "$*"; }
[ "$MODE" = "pre" ] && : > "$OUT"
say "leg=$TAG boot=$BOOT mode=$MODE at=$(date -Iseconds)" >> "$OUT"

pb() {
  local k="$1" v=""
  [ -r "$PB" ] && v=$(python3 "$EV/preboot_kv_w3.py" "$PB" "$k" 2>/dev/null)
  printf '%s' "${v:-}"
}
BOOT_KNOWN() {
  case "$1" in
    b0w4_ref|b1_timer_l2|b1b_timer_l3|p120k_w4|dec0_v6|dec2_v2|dec4_v4|wm_ctl|wm_ft|wm_ctl2|reg_w4) return 0 ;;
    *) return 1 ;;
  esac
}
want() {
  local v=""
  case "$1" in
    level)      case "$BOOT" in
                  b1_timer_l2|wm_ctl|wm_ft|wm_ctl2) v=2 ;;
                  b1b_timer_l3) v=3 ;;
                  b0w4_ref|p120k_w4|dec0_v6|dec2_v2|dec4_v4|reg_w4) v=1 ;;
                  *) v="" ;;
                esac ;;
    hosttotal)  case "$BOOT" in p120k_w4) v=22 ;; *) v=20 ;; esac ;;
    ring)       case "$BOOT" in p120k_w4) v=6 ;; *) v=0 ;; esac ;;
    pipe)       case "$BOOT" in p120k_w4) v=1 ;; *) v=unset ;; esac ;;
    f16)        v=unset ;;
    partials)   v=unset ;;
    det)        v=unset ;;
    ctx)        case "$BOOT" in reg_w4) v=393216 ;; *) v=262144 ;; esac ;;
    chunk)      case "$BOOT" in dec0_*|dec2_*|dec4_*) v=1024 ;; *) v=8192 ;; esac ;;
    reserve)    v=1.0 ;;
    decode)     case "$BOOT" in dec0_*|dec2_*|dec4_*) v=1 ;; *) v=unset ;; esac ;;
    fixedtrip)  case "$BOOT" in wm_ft) v=1 ;; wm_ctl|wm_ctl2) v=unset ;; *) v=unset ;; esac ;;
    lookupt)    case "$BOOT" in dec0_*) v=5 ;; dec2_*) v=1 ;; dec4_*) v=3 ;; *) v=unset ;; esac ;;
  esac
  printf '%s' "$v"
}
IS_DEC_BOOT() { case "$BOOT" in dec0_*|dec2_*|dec4_*) return 0 ;; *) return 1 ;; esac; }
TAG_BOOTS() {
  case "$1" in
    lw4_ref_*)              echo "b0w4_ref" ;;
    lw4_t_8k_L3|lw4_t_8k_L3_warm) echo "b1b_timer_l3" ;;
    lw4_t_*)                echo "b1_timer_l2" ;;
    lw4_probe_120k)         echo "p120k_w4" ;;
    lw4_dec_*)              echo "dec0_v6" ;;
    lw4_dec2_*)             echo "dec2_v2" ;;
    lw4_dec4_*)             echo "dec4_v4" ;;
    lw4_wm_ft_*)            echo "wm_ft" ;;
    lw4_wm_ctl2_*)          echo "wm_ctl2" ;;
    lw4_wm_ctl_*)           echo "wm_ctl" ;;
    lw4_reg_*)              echo "reg_w4" ;;
  esac
}

if [ ! -r "$PB" ]; then
  say "gate=REJECT no preboot file $PB" >> "$OUT"
  echo "leg_gate_result=FAIL" >> "$OUT"
  cat "$OUT"
  exit 1
fi

if ! BOOT_KNOWN "$BOOT"; then
  say "gate=REJECT boot tag '$BOOT' is not one of the 11 W4 boots; nothing is expected for it" >> "$OUT"
  say "leg_gate_result=FAIL" >> "$OUT"
  cat "$OUT"
  exit 1
fi
EXPECT_TAG_BOOT=$(TAG_BOOTS "$TAG")
if [ -z "$EXPECT_TAG_BOOT" ]; then
  if [ "$TAG" = "$BOOT" ] && [ "$MODE" = "pre" ]; then
    say "tag_mode=boot_level_pre_check no leg tag, the pre gate runs on boot $BOOT alone" >> "$OUT"
  else
    say "gate=REJECT leg tag '$TAG' is not one of the W4 leg tags" >> "$OUT"
    say "leg_gate_result=FAIL" >> "$OUT"
    cat "$OUT"
    exit 1
  fi
elif [ "$EXPECT_TAG_BOOT" != "$BOOT" ]; then
  say "gate=REJECT tag $TAG belongs to boot $EXPECT_TAG_BOOT, not $BOOT" >> "$OUT"
  RC=1
fi

PSHA=$(pb bin_sha256)
if [ -n "${NC_BIN:-}" ]; then
  BSHA=$(sha256sum "$NC_BIN" 2>/dev/null | cut -d' ' -f1)
  if [ -n "$BSHA" ] && [ "$PSHA" != "$BSHA" ]; then
    say "gate=REJECT boot $BOOT loaded $PSHA, NC_BIN now hashes $BSHA" >> "$OUT"
    RC=1
  fi
fi
if [ -r "$EV/${BOOT}_boot.status" ]; then
  say "boot_status=$(tr '\n' ' ' < "$EV/${BOOT}_boot.status")" >> "$OUT"
fi
say "preboot_bin_sha=$PSHA preboot_host_total=$(pb nc_host_total_gb) preboot_ctx=$(pb nc_ctx)" >> "$OUT"
say "preboot_extra_args=$(pb nc_extra_args)" >> "$OUT"
say "expect_host_total=$(want hosttotal) expect_ctx=$(want ctx) expect_reserve=$(want reserve)" >> "$OUT"

[ "$(pb nc_host_total_gb)" = "$(want hosttotal)" ] || { say "gate=REJECT host_total $(pb nc_host_total_gb) != $(want hosttotal) for boot $BOOT" >> "$OUT"; RC=1; }
[ "$(pb nc_ctx)" = "$(want ctx)" ] || { say "gate=REJECT ctx $(pb nc_ctx) != $(want ctx) for boot $BOOT" >> "$OUT"; RC=1; }
[ "$(pb nc_vram_reserve_gb)" = "$(want reserve)" ] || { say "gate=REJECT vram_reserve $(pb nc_vram_reserve_gb) != $(want reserve) for boot $BOOT" >> "$OUT"; RC=1; }

if pb nc_extra_args | grep -q -- "--chunk $(want chunk)"; then
  say "gate=chunk_present expect=$(want chunk)" >> "$OUT"
else
  say "gate=REJECT --chunk $(want chunk) is not in nc_extra_args" >> "$OUT"
  RC=1
fi

PB_LEVEL=$(pb strata_nc_stream_stats)
WANT_LEVEL=$(want level)
if [ -z "$WANT_LEVEL" ]; then
  say "gate=REJECT no level expected for boot $BOOT: the level table lists 11 boots and this is not one of them" >> "$OUT"
  RC=1
else
  [ "${PB_LEVEL:-unset}" = "$WANT_LEVEL" ] || { say "gate=REJECT strata_nc_stream_stats '${PB_LEVEL:-unset}' != $WANT_LEVEL for boot $BOOT (level is a property of the boot, not of the leg)" >> "$OUT"; RC=1; }
fi

PB_DECODE=$(pb strata_nc_stream_stats_decode)
WANT_DECODE=$(want decode)
[ "${PB_DECODE:-unset}" = "$WANT_DECODE" ] || { say "gate=REJECT strata_nc_stream_stats_decode '${PB_DECODE:-unset}' != $WANT_DECODE for boot $BOOT" >> "$OUT"; RC=1; }
say "preboot_stream_stats_decode=${PB_DECODE:-unset} expect=$WANT_DECODE" >> "$OUT"

PB_FIXED=$(pb strata_nc_mxfp4_fixed_trip)
WANT_FIXED=$(want fixedtrip)
[ "${PB_FIXED:-unset}" = "$WANT_FIXED" ] || { say "gate=REJECT strata_nc_mxfp4_fixed_trip '${PB_FIXED:-unset}' != $WANT_FIXED for boot $BOOT" >> "$OUT"; RC=1; }
say "preboot_mxfp4_fixed_trip=${PB_FIXED:-unset} expect=$WANT_FIXED (the exporting boot is the treatment)" >> "$OUT"

PB_DSA=$(pb strata_nc_dsa_probe)
[ "${PB_DSA:-unset}" = "unset" ] || { say "gate=REJECT strata_nc_dsa_probe '${PB_DSA:-unset}' must be unset: it is a block index, not a switch" >> "$OUT"; RC=1; }
say "preboot_dsa_probe=${PB_DSA:-unset}" >> "$OUT"

PB_F16=$(pb strata_nc_f16_prompt_gemm)
[ "${PB_F16:-unset}" = "$(want f16)" ] || { say "gate=REJECT strata_nc_f16_prompt_gemm '${PB_F16:-unset}' != $(want f16) for boot $BOOT" >> "$OUT"; RC=1; }

PB_PART=$(pb strata_nc_moe_partials)
[ "${PB_PART:-unset}" = "$(want partials)" ] || { say "gate=REJECT strata_nc_moe_partials '${PB_PART:-unset}' != $(want partials) for boot $BOOT" >> "$OUT"; RC=1; }

for v in strata_nc_dsa_ordered_topk strata_nc_atomics_pin strata_nc_cpu_static_tiles; do
  GOT=$(pb "$v")
  if [ "$(want det)" = "0" ]; then
    [ "${GOT:-unset}" = "0" ] || { say "gate=REJECT $v '${GOT:-unset}' must be 0 on the DET boot" >> "$OUT"; RC=1; }
  else
    [ "${GOT:-unset}" = "unset" ] || { say "gate=REJECT $v '${GOT:-unset}' must be unset on boot $BOOT" >> "$OUT"; RC=1; }
  fi
done

PB_PIPE=$(pb strata_nc_read_pipeline)
WANT_PIPE=$(want pipe)
RING_ARGS=0
pb nc_extra_args | grep -q -- '--nc-read-ring' && RING_ARGS=1
PB_RING_ARG=$(pb nc_extra_args | grep -o -- '--nc-read-ring [0-9]*' | awk '{print $2}')
if [ "$(want ring)" = "6" ]; then
  if [ "$RING_ARGS" = "1" ]; then
    [ "${PB_RING_ARG:-}" = "6" ] || { say "gate=REJECT --nc-read-ring ${PB_RING_ARG:-none} != 6" >> "$OUT"; RC=1; }
  elif [ "$(pb strata_nc_read_ring)" = "6" ]; then
    say "gate=ring_via_env=6" >> "$OUT"
  else
    say "gate=REJECT class-22 boot has neither --nc-read-ring 6 nor STRATA_NC_READ_RING=6" >> "$OUT"
    RC=1
  fi
  [ "${PB_PIPE:-1}" = "$WANT_PIPE" ] || { say "gate=REJECT strata_nc_read_pipeline '${PB_PIPE:-unset}' != $WANT_PIPE for boot $BOOT" >> "$OUT"; RC=1; }
else
  [ "$RING_ARGS" = "0" ] || { say "gate=REJECT a ring is armed on a non-ring boot" >> "$OUT"; RC=1; }
fi

WANT_LOOKUPT=$(want lookupt)
if [ "$WANT_LOOKUPT" = "unset" ]; then
  if pb nc_extra_args | grep -q -- '--lookup-max-t'; then
    say "gate=REJECT --lookup-max-t is armed on boot $BOOT, which is not a decode boot" >> "$OUT"
    RC=1
  fi
else
  PB_LOOKUPT=$(pb nc_extra_args | grep -o -- '--lookup-max-t [0-9]*' | awk '{print $2}')
  [ "${PB_LOOKUPT:-}" = "$WANT_LOOKUPT" ] || { say "gate=REJECT --lookup-max-t ${PB_LOOKUPT:-none} != $WANT_LOOKUPT for boot $BOOT" >> "$OUT"; RC=1; }
  pb nc_extra_args | grep -q -- '--lookup 3' || { say "gate=REJECT --lookup 3 is missing on decode boot $BOOT" >> "$OUT"; RC=1; }
  say "preboot_lookup_max_t=${PB_LOOKUPT:-none} expect=$WANT_LOOKUPT (V = --lookup-max-t + 1)" >> "$OUT"
fi

if [ "$MODE" = "pre" ]; then
  say "leg_gate_result=$([ $RC -eq 0 ] && echo PASS || echo FAIL)" >> "$OUT"
  cat "$OUT"
  exit $RC
fi

SLICE="$EV/${TAG}_engine_slice.log"
SUM="$EV/${TAG}_summary.json"
STATS="$EV/${TAG}_stream_stats.txt"

if [ -r "$SLICE" ] && grep -q 'scratch undersized' "$SLICE"; then
  say "gate=REJECT 'scratch undersized' in the leg slice: C was left stale, the leg is void" >> "$OUT"
  RC=1
fi
if [ -r "$EV/${BOOT}_engine.log" ] && [ ! -s "$SLICE" ]; then
  say "gate=REJECT slice is empty: log_off0 no longer lines up with the engine log" >> "$OUT"
  RC=1
fi

CACHED=$(python3 -c 'import json,sys
try:
    print(json.load(open(sys.argv[1])).get("cached_tokens"))
except Exception:
    print("")' "$SUM" 2>/dev/null)
PT0K=$(python3 -c 'import json,sys
try:
    d=json.load(open(sys.argv[1]))
    print(d.get("prompt_tokens",""), d.get("prompt_per_second",""), d.get("predicted_per_second",""))
except Exception:
    print("")' "$SUM" 2>/dev/null)
say "summary_ptok_pp_tg=$PT0K" >> "$OUT"
if [ "${CACHED:-x}" = "0" ]; then
  say "cached_tokens=0 PASS" >> "$OUT"
else
  say "gate=REJECT cached_tokens='${CACHED:-missing}' on $TAG: the prompt was not fully prefilled or the usage block is missing" >> "$OUT"
  RC=1
fi

if [ -r "$STATS" ]; then
  if IS_DEC_BOOT; then
    DEC_GATE=$(python3 "$EV/check_leg_decode_rows_w4.py" "$STATS" "$SUM" "$(want lookupt)")
    printf '%s\n' "$DEC_GATE" >> "$OUT"
    printf '%s\n' "$DEC_GATE" | grep -q '^gate=REJECT' && RC=1
  else
    PRE_N=$(grep -c '^kind=PREFILL' "$STATS")
    TAIL_N=$(grep -c '^kind=TAIL' "$STATS")
    say "stream_prefill_rows=$PRE_N stream_tail_rows=$TAIL_N" >> "$OUT"
    if [ "$PRE_N" = "1" ] && [ "$TAIL_N" = "1" ]; then
      say "stream_rows=PASS (one PREFILL, one 2-token TAIL)" >> "$OUT"
    else
      say "gate=REJECT expected exactly one PREFILL and one TAIL [nc-stream] row" >> "$OUT"
      RC=1
    fi
  fi
  if [ "$WANT_LEVEL" = "2" ] || [ "$WANT_LEVEL" = "3" ]; then
    if [ -r "$SLICE" ]; then
      ARITH=$(python3 "$EV/check_leg_arithmetic_w4.py" "$SLICE" "$WANT_LEVEL")
    else
      ARITH="gate=REJECT no $SLICE for $TAG: the arithmetic gate needs the order-preserving engine slice, and _stream_stats.txt writes its stage rows after every [nc-stream] row"
    fi
    printf '%s\n' "$ARITH" >> "$OUT"
    printf '%s\n' "$ARITH" | grep -q '^gate=REJECT' && RC=1
    say "arithmetic_input=$SLICE (engine order: [nc-trunk] and [nc-moe] rows precede their own [nc-stream] row)" >> "$OUT"
    say "no [nc-cpu] and no [nc-layer] rows expected in this build; their absence is not a failure" >> "$OUT"
  fi
else
  say "gate=REJECT no $STATS for $TAG" >> "$OUT"
  RC=1
fi

PIDF=run/nemochonk-probe-8010.pid
PID=""
[ -r "$PIDF" ] && PID=$(tr -dc '0-9' < "$PIDF" | head -c 12)
if [ -n "$PID" ] && [ -r "/proc/$PID/status" ]; then
  VMS=$(awk '/^VmSwap:/ {print $2}' "/proc/$PID/status")
  HWM=$(awk '/^VmHWM:/ {print $2}' "/proc/$PID/status")
  say "engine_vmswap_kb=${VMS:-unknown} engine_vmhwm_kb=${HWM:-unknown}" >> "$OUT"
  [ "${VMS:-0}" -gt 0 ] && { say "gate=REJECT engine is swapping" >> "$OUT"; RC=1; }
else
  say "gate=REJECT no live engine pid; the leg ran against nothing this script can see" >> "$OUT"
  RC=1
fi

say "leg_gate_result=$([ $RC -eq 0 ] && echo PASS || echo FAIL)" >> "$OUT"
cat "$OUT"
exit $RC