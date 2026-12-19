#!/usr/bin/env bash
# RUN_ID validation + refuse-existing + warm fail-hard probe @ c65eda9bbe/3fcd3481c5.
# CPU only. Accept tests use arms whose engine binary has NO running process, so the
# runner stops at "engine not running" before any :8009 call.
set -uo pipefail
ROOT=/mnt/srcds/Strata
W=$ROOT/run/a1-audit-20261208/runid_cases
rm -rf "$W"; mkdir -p "$W"
SW=$ROOT/bench/fault-va/speed_window_20261208.sh
SC=$ROOT/bench/fault-va/speed_compare_20261209.sh
FC=$ROOT/run/fillcheck_variant_20261208.sh
fails=0

echo "== rejects =="
for spec in "speed_window|$SW|leg|lent2|" "speed_compare|$SC|leg|prev|1" "fillcheck|$FC|leg|prev|1"; do
  IFS='|' read -r label script c1 a1 a2 <<<"$spec"
  for bad in "" "." ".." "a/b" "a b"; do
    if [ -n "$a2" ]; then out=$(RUN_ID="$bad" bash "$script" "$c1" "$a1" "$a2" 2>&1); rc=$?
    else out=$(RUN_ID="$bad" bash "$script" "$c1" "$a1" 2>&1); rc=$?; fi
    if [ "$rc" = 2 ] && grep -q "invalid RUN_ID" <<<"$out"; then echo "PASS $label rejects RUN_ID=[$bad] rc=2"; else echo "FAIL $label RUN_ID=[$bad] rc=$rc | $(tail -1 <<<"$out")"; fails=$((fails+1)); fi
  done
  out=$(RUN_ID=$'a\tb' bash "$script" "$c1" "$a1" 2>&1); rc=$?
  if [ "$rc" = 2 ] && grep -q "invalid RUN_ID" <<<"$out"; then echo "PASS $label rejects tab RUN_ID rc=2"; else echo "FAIL $label tab RUN_ID rc=$rc"; fails=$((fails+1)); fi
done

echo "== accept path (stops at engine probe; no :8009) =="
for spec in "speed_compare|$SC|prev" "fillcheck|$FC|prev"; do
  IFS='|' read -r label script arm <<<"$spec"
  d=$W/accept_$label; mkdir -p "$d/logs"; : > "$d/logs/cmp-$arm-boot.log"
  out=$(SCBASE="$d" RUN_ID=auditaccept bash "$script" leg "$arm" 1 2>&1); rc=$?
  if [ "$rc" = 1 ] && grep -q "engine not running" <<<"$out" && [ -d "$d/records/auditaccept" ]; then echo "PASS $label accepts legit RUN_ID (reached engine probe) rc=1"; else echo "FAIL $label accept rc=$rc | $(tail -2 <<<"$out")"; fails=$((fails+1)); fi
done

# speed_window: enginepid runs BEFORE mkdir/refuse/driver, so with lent2 (no running
# process) the real script writes nothing and never reaches :8009.
out=$(RUN_ID=auditaccept bash "$SW" leg lent2 2>&1); rc=$?
if [ "$rc" = 1 ] && grep -q "engine not running" <<<"$out"; then echo "PASS speed_window accepts legit RUN_ID (reached engine probe) rc=1"; else echo "FAIL speed_window accept rc=$rc | $(tail -2 <<<"$out")"; fails=$((fails+1)); fi
[ -d "$ROOT/bench/fault-va/out/speed-window-20261208/records/auditaccept" ] && { echo "FAIL accept created evidence dir"; fails=$((fails+1)); } || echo "PASS accept wrote nothing into the evidence tree"

echo "== refuse-existing (both other scripts) =="
for spec in "speed_compare|$SC|prev" "fillcheck|$FC|prev"; do
  IFS='|' read -r label script arm <<<"$spec"
  d=$W/refuse_$label; mkdir -p "$d/logs" "$d/records/probe"; : > "$d/logs/cmp-$arm-boot.log"
  echo '{}' > "$d/records/probe/cmp-$arm-p1-pp80k.json"
  out=$(SCBASE="$d" RUN_ID=probe bash "$script" leg "$arm" 1 2>&1); rc=$?
  if [ "$rc" = 2 ] && grep -q "REFUSING" <<<"$out"; then echo "PASS $label refuses existing record rc=2"; else echo "FAIL $label refuse rc=$rc | $(tail -1 <<<"$out")"; fails=$((fails+1)); fi
done

echo "== warm-leg fail-hard rule + wiring =="
out=$(bash -c '. "$1/bench/fault-va/leg_gate_outcome.sh"; leg_require_ok w 0 2; echo g=$?; leg_require_ok w 1 0; echo d=$?; leg_require_ok w 0 0; echo ok=$?' _ "$ROOT")
grep -q "g=2" <<<"$out" && grep -q "d=1" <<<"$out" && grep -q "ok=0" <<<"$out" && echo "PASS leg_require_ok gate/driver/success" || { echo "FAIL leg_require_ok | $out"; fails=$((fails+1)); }
for s in "$SW" "$SC" "$FC"; do
  if grep -q 'leg_require_ok "warm' "$s" && grep -q 'leg_require_ok "leg' "$s"; then echo "PASS wiring $(basename "$s") warm+measured"; else echo "FAIL wiring $(basename "$s")"; fails=$((fails+1)); fi
done

echo "RUNID_FAILS=$fails"
exit $((fails>0))
