#!/usr/bin/env bash
set -uo pipefail
cd /mnt/srcds/land-nemochonk/merge
EV=${NC_EV:-/mnt/srcds/land-nemochonk/merge/out/nemochonk_window_20261231_w4_decode_timer_and_regime_wave}
TAG=${1:?tag}
EXPECT_S=${NC_EXPECT_S:-0}
EXPECT_BUDGET=${NC_EXPECT_BUDGET_GIB:-20.00}
EXPECT_RING=${NC_EXPECT_RING:-0}
LOGL=${NC_LOGL:-run/nemochonk-probe-8010.log}
HEALTH_URL=${NC_HEALTH_URL:-http://127.0.0.1:8010/health}
LINES="$EV/${TAG}_load_lines.txt"
VRAM="$EV/${TAG}_vram_experts.txt"
RC=0
: > "$LINES"
: > "$VRAM"
{
  echo "boot=$TAG at=$(date -Iseconds) expect_s=$EXPECT_S expect_budget=$EXPECT_BUDGET expect_ring=$EXPECT_RING"
  grep -F '[nc-http] model=' "$LOGL" 2>/dev/null | head -1
} >> "$VRAM"
H=$(curl -sS --max-time 5 "$HEALTH_URL" 2>/dev/null || true)
if [ -n "$H" ]; then
  V=$(printf '%s' "$H" | tr ',' '\n' | grep -o '"vram_experts":[0-9]*' | head -1 | cut -d: -f2)
  T=$(printf '%s' "$H" | tr ',' '\n' | grep -o '"total_experts":[0-9]*' | head -1 | cut -d: -f2)
  C=$(printf '%s' "$H" | tr ',' '\n' | grep -o '"max_ctx":[0-9]*' | head -1 | cut -d: -f2)
  M=$(printf '%s' "$H" | tr ',' '\n' | grep -o '"mtp":[a-z]*' | head -1 | cut -d: -f2)
  echo "vram_experts=${V:-MISSING}" >> "$VRAM"
  echo "total_experts=${T:-MISSING}" >> "$VRAM"
  echo "max_ctx=${C:-MISSING}" >> "$VRAM"
  echo "mtp=${M:-MISSING}" >> "$VRAM"
  echo "health_body=$H" >> "$VRAM"
else
  echo "vram_experts=MISSING total_experts=MISSING health=UNREACHABLE" >> "$VRAM"
  RC=1
fi
grep -v 'MISSING' "$VRAM" | grep -q '^vram_experts=' || RC=1
grep -F '[nc] Host expert budget:' "$LOGL" 2>/dev/null | head -3 >> "$LINES" || true
BUDGET_LINE=$(grep -F '[nc] Host expert budget:' "$LINES" | head -1)
if [ -n "$BUDGET_LINE" ]; then
  printf '%s\n' "$BUDGET_LINE" | grep -qF "total ${EXPECT_BUDGET} / ${EXPECT_BUDGET} GiB" && echo "budget_line=present total=$EXPECT_BUDGET" >> "$LINES" || { echo "budget_line=TOTAL_MISMATCH expected $EXPECT_BUDGET REJECT" >> "$LINES"; RC=1; }
else
  echo "budget_line=MISSING REJECT: no host budget line" >> "$LINES"
  RC=1
fi
if [ "$EXPECT_S" = "0" ]; then
  if grep -qF '[nc] super-chunk:' "$LOGL" 2>/dev/null; then
    echo "superchunk_gate=REJECT a super-chunk line appeared while NC_SUPERCHUNK=0" >> "$LINES"
    grep -F '[nc] super-chunk:' "$LOGL" | head -3 >> "$LINES" || true
    RC=1
  else
    echo "superchunk_gate=ok no [nc] super-chunk: line" >> "$LINES"
  fi
else
  grep -F '[nc] super-chunk: S=' "$LOGL" 2>/dev/null >> "$LINES" || true
  if grep -qF '[nc] super-chunk: S=' "$LINES"; then
    echo "superchunk_gate=load_line_present expect_s=$EXPECT_S" >> "$LINES"
  else
    echo "superchunk_gate=REJECT no super-chunk load line" >> "$LINES"
    RC=1
  fi
fi
if [ "$EXPECT_RING" = "0" ]; then
  echo "ring_gate=expect_off" >> "$LINES"
else
  RING_LINE=$(grep -F '[nc] read pipeline: ring R=' "$LOGL" 2>/dev/null | head -1)
  if [ -n "$RING_LINE" ]; then
    printf '%s\n' "$RING_LINE" >> "$LINES"
    printf '%s' "$RING_LINE" | grep -qF "ring R=$EXPECT_RING " && echo "ring_gate=present R=$EXPECT_RING" >> "$LINES" || { echo "ring_gate=DEPTH_MISMATCH expected $EXPECT_RING REJECT" >> "$LINES"; RC=1; }
    grep -F '[nc] read pipeline: not armed' "$LOGL" 2>/dev/null | head -3 >> "$LINES" || true
    if grep -qF '[nc] read pipeline: not armed' "$LINES"; then
      echo "ring_gate=REJECT the ring reported itself not armed" >> "$LINES"
      RC=1
    fi
  else
    echo "ring_gate=MISSING REJECT: no read pipeline ring line" >> "$LINES"
    RC=1
  fi
fi
grep -F '[nc] STRATA_NC_MOE_PROBE=' "$LOGL" 2>/dev/null | head -2 >> "$LINES" || true
grep -F '[nc] STRATA_NC_STREAM_STATS=' "$LOGL" 2>/dev/null | head -2 >> "$LINES" || true
PARTIALS=$(grep -F 'expert slots per MoE layer' "$LOGL" 2>/dev/null | head -4)
if [ -n "$PARTIALS" ]; then printf '%s\n' "$PARTIALS" >> "$LINES"; echo "partials_residency=present" >> "$LINES"
else echo "partials_residency=absent informational, only an F3 boot prints the per-card report" >> "$LINES"; fi
cat "$LINES" "$VRAM"
echo "check_boot_result=$([ $RC -eq 0 ] && echo PASS || echo FAIL)"
exit $RC