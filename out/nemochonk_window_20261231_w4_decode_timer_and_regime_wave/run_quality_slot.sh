#!/usr/bin/env bash
set -uo pipefail
cd /mnt/srcds/land-nemochonk/merge
EV=${NC_EV:-/mnt/srcds/land-nemochonk/merge/out/nemochonk_window_20261231_w4_decode_timer_and_regime_wave}
BIN=${NC_BIN:-out/window_binaries_20261231_wave4_build7/standalone_gfx906_build/strata-nemochonk}
WORK=${NC_QGATE_WORK:-out/qgate_w4}
TOOL=tools/nemochonk_rounding_quality_gate.py
MODE=${1:?mode: selftest | qs1 | qs2}
ARMS=${2:-}
LOG="$EV/quality/${MODE}_$(date +%H%M%S).log"
mkdir -p "$EV/quality"
say() { printf '%s\n' "$*"; }

run_selftest() {
  python3 "$TOOL" --selftest --work "$WORK" 2>&1 | tee "$LOG"
  return "${PIPESTATUS[0]}"
}

run_qs1() {
  python3 "$TOOL" --selftest --work "$WORK" > "$EV/quality/selftest.log" 2>&1
  local st=$?
  say "selftest_exit=$st (0 = identical arms gave dPPL 0, KL 0, top-1 100 percent)"
  [ "$st" -eq 0 ] || { say "QS1=NOT MEASURED the tool failed its own identity"; return 1; }
  for arm in base base_b; do
    for w in 0 1 2 3 4 5; do
      say "dump arm=$arm window=$w bin=$BIN"
      python3 "$TOOL" --dump --work "$WORK" --arm "$arm" --window "$w" --bin "$BIN" \
        --host-total-gb 20 --chunk 8192 2>&1 | tee -a "$LOG"
    done
  done
  for w in 0 1 2 3 4 5; do
    python3 "$TOOL" --kld --work "$WORK" --arm-a base --arm-b base_b --window "$w" 2>&1 | tee -a "$LOG"
  done
  python3 "$TOOL" --compare --work "$WORK" --arms base_b --base-arm base \
    --floor-a base --floor-b base_b --out "$EV/quality/qs1_compare.json" 2>&1 | tee -a "$LOG"
  say "QS1 floor written to $EV/quality/qs1_compare.json; record the bar substitution rule max(bar, 3 N0) with it"
}

run_qs2() {
  [ -n "$ARMS" ] || { say "QS2 needs the arm list, e.g. 'a1_rate' or 'a1 a1_rate'"; return 2; }
  read -r -a A <<< "$ARMS"
  for arm in "${A[@]}"; do
    for w in 0 1 2 3 4 5; do
      say "dump arm=$arm window=$w bin=$BIN"
      python3 "$TOOL" --dump --work "$WORK" --arm "$arm" --window "$w" --bin "$BIN" \
        --host-total-gb 20 --chunk 8192 2>&1 | tee -a "$LOG"
    done
    for w in 0 1 2 3 4 5; do
      python3 "$TOOL" --kld --work "$WORK" --arm-a base --arm-b "$arm" --window "$w" 2>&1 | tee -a "$LOG"
    done
  done
  python3 "$TOOL" --compare --work "$WORK" --arms "${A[@]}" --base-arm base \
    --floor-a base --floor-b base_b --out "$EV/quality/qs2_compare.json" 2>&1 | tee -a "$LOG"
  say "QS2 verdicts in $EV/quality/qs2_compare.json; each verdict must name the bar it used (provisional or C0 substitution)"
  say "P3 (--functional) runs separately against a live 8010 and is NOT part of this wrapper"
}

case "$MODE" in
  selftest) run_selftest ;;
  qs1) run_qs1 ;;
  qs2) run_qs2 ;;
  *) say "unknown mode $MODE"; exit 2 ;;
esac