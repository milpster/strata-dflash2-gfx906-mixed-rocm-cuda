#!/usr/bin/env bash
set -uo pipefail
cd /mnt/srcds/land-nemochonk/merge
EV=${NC_EV:-/mnt/srcds/land-nemochonk/merge/out/nemochonk_window_20261230_w3_prefill_measured_wave}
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
want() {
  local v=""
  case "$1" in
    level)      case "$TAG" in lw3_t_8k_L2|lw3_t_16k_L2) v=2 ;; lw3_t_8k_L3) v=3 ;; *) v=1 ;; esac ;;
    f16)        case "$BOOT" in b6_f16_da*) v=1 ;; b6_f16_db2*) v=2 ;; *) v=unset ;; esac ;;
    partials)   case "$BOOT" in f3_partials_on*) v=1 ;; f3_partials_reserve*) v=reserve ;; *) v=unset ;; esac ;;
    det)        case "$BOOT" in det_optout*) v=0 ;; *) v=unset ;; esac ;;
    pipe)       case "$BOOT" in b2_ring_off*) v=0 ;; b2_ring_on*|b2_ring_norepack*|b2_probe_120k*) v=1 ;; *) v=unset ;; esac ;;
    ring)       case "$BOOT" in b2_ring*|b2_probe_120k*) v=6 ;; *) v=0 ;; esac ;;
    hosttotal)  case "$BOOT" in b2_ring*|b2_probe_120k*) v=22 ;; *) v=20 ;; esac ;;
    ctx)        case "$BOOT" in reg*) v=393216 ;; *) v=262144 ;; esac ;;
    chunk)      case "$BOOT" in dec_*) v=1024 ;; *) v=8192 ;; esac ;;
    reserve)    v=1.0 ;;
  esac
  printf '%s' "$v"
}

if [ ! -r "$PB" ]; then
  say "gate=REJECT no preboot file $PB" >> "$OUT"
  echo "leg_gate_result=FAIL" >> "$OUT"
  cat "$OUT"
  exit 1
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
[ "${PB_LEVEL:-1}" = "$WANT_LEVEL" ] || { say "gate=REJECT strata_nc_stream_stats '${PB_LEVEL:-unset}' != $WANT_LEVEL for tag $TAG" >> "$OUT"; RC=1; }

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

case "$TAG" in
  lw3_r_off_*)
    case "$BOOT" in b2_ring_off*) ;; *) say "gate=REJECT tag $TAG belongs to the ring OFF boot, not $BOOT" >> "$OUT"; RC=1 ;; esac ;;
  lw3_r_on_*)
    case "$BOOT" in b2_ring_on*) ;; *) say "gate=REJECT tag $TAG belongs to the ring ON boot, not $BOOT" >> "$OUT"; RC=1 ;; esac ;;
  lw3_probe_120k)
    case "$BOOT" in b2_probe_120k*) ;; *) say "gate=REJECT tag $TAG belongs to the 120k probe boot, not $BOOT" >> "$OUT"; RC=1 ;; esac ;;
  lw3_r_norepack_16k)
    case "$BOOT" in b2_ring_norepack*) ;; *) say "gate=REJECT tag $TAG belongs to the norepack boot, not $BOOT" >> "$OUT"; RC=1 ;; esac ;;
  lw3_f16_da_*|w3_throw_da)
    case "$BOOT" in b6_f16_da*) ;; *) say "gate=REJECT tag $TAG belongs to the D-a boot, not $BOOT" >> "$OUT"; RC=1 ;; esac ;;
  lw3_f16_db2_*|w3_throw_db2)
    case "$BOOT" in b6_f16_db2*) ;; *) say "gate=REJECT tag $TAG belongs to the D-b2 boot, not $BOOT" >> "$OUT"; RC=1 ;; esac ;;
  lw3_det_*)
    case "$BOOT" in det_optout*) ;; *) say "gate=REJECT tag $TAG belongs to the DET boot, not $BOOT" >> "$OUT"; RC=1 ;; esac ;;
  lw3_dec_*)
    case "$BOOT" in dec_*) ;; *) say "gate=REJECT tag $TAG belongs to the DEC boot, not $BOOT" >> "$OUT"; RC=1 ;; esac ;;
  lw3_t_*)
    case "$BOOT" in b1_timer*|b1b_timer_l3*) ;; *) say "gate=REJECT tag $TAG belongs to a timer boot, not $BOOT" >> "$OUT"; RC=1 ;; esac ;;
  lw3_ref_*)
    case "$BOOT" in b0_ref*) ;; *) say "gate=REJECT tag $TAG belongs to B0, not $BOOT" >> "$OUT"; RC=1 ;; esac ;;
  f3_on_*)
    case "$BOOT" in f3_partials_on*) ;; *) say "gate=REJECT tag $TAG belongs to the F3 on boot, not $BOOT" >> "$OUT"; RC=1 ;; esac ;;
  f3_res_*)
    case "$BOOT" in f3_partials_reserve*) ;; *) say "gate=REJECT tag $TAG belongs to the F3 reserve boot, not $BOOT" >> "$OUT"; RC=1 ;; esac ;;
esac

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
  PRE_N=$(grep -c '^kind=PREFILL' "$STATS")
  TAIL_N=$(grep -c '^kind=TAIL' "$STATS")
  say "stream_prefill_rows=$PRE_N stream_tail_rows=$TAIL_N" >> "$OUT"
  if [ "$PRE_N" = "1" ] && [ "$TAIL_N" = "1" ]; then
    say "stream_rows=PASS (one PREFILL, one 2-token TAIL)" >> "$OUT"
  else
    say "gate=REJECT expected exactly one PREFILL and one TAIL [nc-stream] row" >> "$OUT"
    RC=1
  fi
  if [ "$WANT_LEVEL" = "2" ] || [ "$WANT_LEVEL" = "3" ]; then
    awk -F'[= ]' '
      /^kind=PREFILL/ {
        for (i = 1; i <= NF; i++) {
          if ($i == "chunk_wall_ms") wall = $(i+1)
          if ($i == "active_read_ms") act = $(i+1)
        }
      }
      /^trunk=/ { n++; split($0, a, "trunk_ms="); split(a[2], b, " "); tr += b[1] }
      /^moe=/   { m++; split($0, a, "stage_ms="); split(a[2], b, " "); mo += b[1] }
      END {
        printf "timer_rows trunk_rows=%d moe_rows=%d sum_trunk_ms=%.3f sum_stage_ms=%.3f chunk_wall_ms=%.3f\n", n, m, tr, mo, wall
        if (wall > 0 && (tr + mo) > wall) printf "gate=REJECT timer rows exceed the chunk wall: the instrumentation is wrong\n"
        else printf "arithmetic_gate=PASS\n"
      }' "$STATS" >> "$OUT"
    grep -E 'gate=REJECT timer' "$OUT" >/dev/null && RC=1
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