#!/usr/bin/env bash
# fire_repeatability_window_20261208.sh - operator-signed 2026-12-08 ("yes
# fire it"). Protocol = the established tps-leg regime (speed_compare_20261209.sh
# primitives, tps2lent config, pp80k corpus e0f53e97, :8009, sha guards).
# PHASE 1: ONE boot of the champion (76fdc2f4), SIX identical COLD pp80k
#   legs (conv cache wiped before each leg) -> the regime's own ms/window +
#   tok/s DRIFT BAND in a single boot (the confound that sank the 35.2-vs-32
#   story).
# PHASE 2: THREE interleaved prev,champ COLD cycles (p7..p9) -> like-for-like
#   binary comparison (6e2b48f4 vs 76fdc2f4) scored against that band.
# PROD RESTORE ON ANY EXIT (trap): the bare boot lands on the promoted tuple.
# The runner agent MUST verify prod healthy before sending its report
# (new-regime rule: prod comes back before the agent returns).
set -uo pipefail
cd /mnt/srcds/Strata
ROOT=/mnt/srcds/Strata
W=$ROOT/bench/fault-va/speed_compare_20261209.sh
RPC=$ROOT/bench/ab-v0210/rpcprof
PY=$ROOT/.venv/bin/python
export SCBASE=$ROOT/bench/fault-va/out/repeatability-20261208
export SCCACHE_ROOT=$ROOT/run/repeatability-cache-20261208
mkdir -p "$SCBASE"
say() { echo "[$(date +%H:%M:%S)] $*"; }

restore_prod() {
  say "restoring prod (bare boot -> the promoted champion)"
  setsid nohup ./launch-prod-ud-iq3xxs-dflash-w4-q4_0-mixed.sh > logs/prod-post-repeatability-20261208.log 2>&1 < /dev/null &
  for i in $(seq 1 60); do
    curl -fsS -m 3 http://127.0.0.1:8009/health 2>/dev/null | grep -q '"status": "ok"' && { say "prod healthy on :8009"; return 0; }
    sleep 5
  done
  say "PROD NEVER CAME UP - manual attention required"
}
trap restore_prod EXIT INT TERM

say "stopping prod (on-disk stop-prod.sh; stop and boot are separate paths)"
./stop-prod.sh 2>&1 | tail -3
sleep 5
ss -ltn "sport = :8009" | grep -q 8009 && { say "port 8009 still occupied - ABORT"; exit 2; }

bash $W prep prev || exit 1
bash $W prep champ || exit 1

say "===== PHASE 1: single-boot drift band (champ, 6 COLD legs, ONE boot) ====="
bash $W boot champ || exit 1
for p in 1 2 3 4 5 6; do
  bash $W wipe champ
  say "-- phase1 leg p$p"
  bash $W leg champ $p || say "phase1 leg p$p FAILED - continuing (the band wants every leg it can get)"
done
bash $W stop champ

say "===== PHASE 2: binary interleave prev,champ x3 (cold cycles p7..p9) ====="
for r in 1 2 3; do
  for arm in prev champ; do
    p=$((6 + r))
    say "-- phase2 cycle $arm p$p"
    bash $W cycle $arm $p || say "cycle $arm p$p FAILED"
  done
done

say "===== VERDICT: drift band + binary interleave ====="
$PY run/repeatability_band_20261208.py
echo
say "===== judge lines per arm (elog, NUL-stripped) ====="
for arm in prev champ; do bash $W verdict $arm || true; done
echo
say "===== records.py like-phase table ====="
$PY $RPC/records.py $SCBASE/records 2>&1 | tail -40 || true
say "fire runner done - trap restores prod NOW"