#!/usr/bin/env bash
# Audit probe: is newest_rec() able to return an EARLIER leg's record?
# Fixtures only, under run/a1-audit-20261208. No prod, no GPU, no boot.
set -uo pipefail
cd /mnt/srcds/Strata || exit 1
FIX=run/a1-audit-20261208/fixtures
. bench/fault-va/out/run_lent_ab_driver_20261208.sh   # sourced: defines functions, returns
RECROOT=$FIX/records
echo "== case A: leg3 wrote NO record (arm succeeded per driver chain) =="
got=$(newest_rec lent2); echo "newest_rec lent2 -> $got"
echo "== case B: leg3 wrote its record normally =="
printf '%s\n' '{"arm":"speed-lent2","wall_s":172.0,"mem":{"min_avail_mib":12100,"max_swap_used_mib":2000}}' > "$FIX/records/RUNID_LEG3/speed-lent2-pp80k.json"
got=$(newest_rec lent2); echo "newest_rec lent2 -> $got"
echo "== case C: leg3 record written with an mtime older than leg1 (clock step back) =="
mkdir -p "$FIX/records/RUNID_LEG3B"
printf '%s\n' '{"arm":"speed-lent2","wall_s":173.0,"mem":{"min_avail_mib":12150,"max_swap_used_mib":2000}}' > "$FIX/records/RUNID_LEG3B/speed-lent2-pp80k.json"
touch -d '2026-12-08 19:00:00' "$FIX/records/RUNID_LEG3B/speed-lent2-pp80k.json"
got=$(newest_rec lent2); echo "newest_rec lent2 -> $got"
echo "== case D: verdict fed the stale path for leg3 (what the driver would print) =="
STALE=$FIX/records/RUNID_LEG1/speed-lent2-pp80k.json
round_verdict "$STALE" "$FIX/rec_lent1_a.json" "$STALE" "$FIX/rec_lent1_b.json" "$FIX/note_probe.log"
echo "== case E: same verdict with a MISSING leg3 path (honest alternative) =="
round_verdict "$FIX/records/RUNID_LEG1/speed-lent2-pp80k.json" "$FIX/rec_lent1_a.json" "" "$FIX/rec_lent1_b.json" "$FIX/note_probe.log"
