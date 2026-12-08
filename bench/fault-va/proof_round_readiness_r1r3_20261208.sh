#!/usr/bin/env bash
# proof_round_readiness_r1r3_20261208.sh
# CPU-only proof for the 2026-12-08 contamination ruling applied to
# bench/fault-va/out/run_lent_ab_driver_20261208.sh. Never runs the driver window.
set -uo pipefail
ROOT=/mnt/srcds/Strata
cd "$ROOT" || exit 1
DRIVER=bench/fault-va/out/run_lent_ab_driver_20261208.sh
FIX="$ROOT/bench/fault-va/out/round-readiness-proof-20261208"
PY="$ROOT/.venv/bin/python"
mkdir -p "$FIX"
FAILED=()
pass(){ echo "PASS $*"; }
failp(){ echo "FAIL $*"; FAILED+=("$*"); }
ck(){ local n=$1 c=$2 d=${3:-}; if [ "$c" = 1 ]; then pass "$n${d:+ :: $d}"; else failp "$n${d:+ :: $d}"; fi; }

cat > "$FIX/meminfo_clean" <<EOF
MemTotal:       65800000 kB
MemAvailable:   20000000 kB
SwapTotal:             0 kB
SwapFree:              0 kB
EOF
cat > "$FIX/meminfo_low" <<EOF
MemTotal:       65800000 kB
MemAvailable:   11264000 kB
SwapTotal:             0 kB
SwapFree:              0 kB
EOF
cat > "$FIX/meminfo_swapon" <<EOF
MemTotal:       65800000 kB
MemAvailable:   20000000 kB
SwapTotal:       1048576 kB
SwapFree:         524288 kB
EOF
"$PY" - "$FIX" <<'PY'
import json, os, sys
fix = sys.argv[1]
def w(name, min_avail, max_swap=0, wall=170.0, arm="speed-lent2"):
    json.dump({"arm": arm, "leg": arm + "-pp80k", "kind": "prefill",
               "requests": [{"index": 0}], "wall_s": wall,
               "mem": {"min_avail_mib": min_avail, "max_swap_used_mib": max_swap}},
              open(os.path.join(fix, name), "w"), indent=1)
w("rec_12900.json", 12900)
w("rec_11000.json", 11000)
w("rec_swapdelta.json", 14000, max_swap=2460)
w("rec_valid.json", 14000)
w("rec_v1.json", 14000, wall=170.0, arm="speed-lent2")
w("rec_v2.json", 14000, wall=165.0, arm="speed-lent1")
w("rec_v3.json", 14000, wall=172.0, arm="speed-lent2")
w("rec_v4.json", 14000, wall=168.0, arm="speed-lent1")
PY
rm -f "$FIX"/*.json.INVALID

if bash -n "$DRIVER" && bash -n "$0"; then pass "bash -n driver + harness"; else failp "bash -n"; fi

out=$(DRY_RUN=1 bash "$DRIVER" 2>&1); rc=$?
nr=0; echo "$out" | grep -q "NOT READY" && nr=1
if [ "$nr" = 1 ]; then
  ck "real DRY_RUN refuses start gate -> non-zero (rc=$rc)" "$([ "$rc" -ne 0 ] && echo 1 || echo 0)" "$(echo "$out"|grep -E 'box state:|NOT READY'|tr '\n' ' ')"
else
  ck "real DRY_RUN passes today's start gate -> zero (rc=$rc)" "$([ "$rc" -eq 0 ] && echo "$out"|grep -q 'would admit the round - READY' && echo 1 || echo 0)" "$(echo "$out"|grep -E 'box state:|READY'|tr '\n' ' ')"
fi

out=$(LENT_AB_MEMINFO="$FIX/meminfo_low" DRY_RUN=1 bash "$DRIVER" 2>&1); rc=$?
ck "DRY_RUN fixture under 13,312 -> non-zero + NOT READY" "$([ "$rc" -ne 0 ] && echo "$out"|grep -q 'NOT READY' && echo 1 || echo 0)" "rc=$rc :: $(echo "$out"|grep -E 'box state:|NOT READY'|tr '\n' ' ')"

out=$(LENT_AB_MEMINFO="$FIX/meminfo_clean" DRY_RUN=1 bash "$DRIVER" 2>&1); rc=$?
legs=$(echo "$out" | grep -c '  leg [0-9]: arm')
ck "DRY_RUN clean fixture -> zero + READY + 4 legs" "$([ "$rc" -eq 0 ] && echo "$out"|grep -q 'would admit the round - READY' && [ "$legs" -eq 4 ] && echo 1 || echo 0)" "rc=$rc legs=$legs"

out=$( ( export LENT_AB_MEMINFO="$FIX/meminfo_clean"; . "$DRIVER"; contamination_note speed-lent2 "$FIX/rec_12900.json" 0 0 0 "$FIX/note_12900.log" ) 2>&1 ); rc=$?
fl=$("$PY" -c "import json;print(json.load(open('$FIX/rec_12900.json')).get('contamination',{}).get('flagged'))" 2>/dev/null)
ck "12,900 leg: admitted, NOT flagged, no marker, rc0" "$([ "$rc" -eq 0 ] && [ "$fl" = "False" ] && [ ! -e "$FIX/rec_12900.json.INVALID" ] && echo 1 || echo 0)" "flagged=$fl :: $(echo "$out"|tail -1)"

out=$( ( export LENT_AB_MEMINFO="$FIX/meminfo_clean"; . "$DRIVER"; contamination_note speed-lent2 "$FIX/rec_11000.json" 0 0 0 "$FIX/note_11000.log" ) 2>&1 ); rc=$?
fl=$("$PY" -c "import json;print(json.load(open('$FIX/rec_11000.json')).get('contamination',{}).get('flagged'))" 2>/dev/null)
ck "11,000 leg: banked WITH contamination flag, NO .INVALID, rc0" "$([ "$rc" -eq 0 ] && [ "$fl" = "True" ] && [ ! -e "$FIX/rec_11000.json.INVALID" ] && echo 1 || echo 0)" "flagged=$fl :: $(echo "$out"|tail -1)"

out=$( ( export LENT_AB_MEMINFO="$FIX/meminfo_swapon"; . "$DRIVER"; contamination_note speed-lent2 "$FIX/rec_swapdelta.json" 0 0 0 "$FIX/note_swap.log" ) 2>&1 ); rc=$?
read -r sd mx fl < <("$PY" -c "import json;d=json.load(open('$FIX/rec_swapdelta.json'));c=d.get('contamination',{});print(c.get('swap_delta_mib'), d.get('mem',{}).get('max_swap_used_mib'), c.get('flagged'))" 2>/dev/null)
ck "positive swap delta recorded (delta=$sd, occupancy max=$mx untouched), no marker, rc0" "$([ "$rc" -eq 0 ] && [ "$sd" = 512 ] && [ "$mx" = 2460 ] && [ "$fl" = "False" ] && [ ! -e "$FIX/rec_swapdelta.json.INVALID" ] && echo 1 || echo 0)" "delta=$sd max=$mx flagged=$fl"

out=$( ( export LENT_AB_MEMINFO="$FIX/meminfo_clean"; . "$DRIVER"; contamination_note speed-lent2 "$FIX/rec_valid.json" 0 0 0 "$FIX/note_valid.log" ) 2>&1 ); rc=$?
keep=$("$PY" -c "import json;d=json.load(open('$FIX/rec_valid.json'));print(d.get('mem',{}).get('min_avail_mib'), d.get('contamination',{}).get('flagged'))" 2>/dev/null)
ck "untouched fixture valid: numbers preserved (min_avail 14000), no marker, rc0" "$([ "$rc" -eq 0 ] && [ "$keep" = "14000 False" ] && [ ! -e "$FIX/rec_valid.json.INVALID" ] && echo 1 || echo 0)" "keep=$keep"

rm -f "$FIX/rec_11000.json.INVALID"
out=$( ( export LENT_AB_ENFORCE_LEG_INVALID=1 LENT_AB_MEMINFO="$FIX/meminfo_clean"; . "$DRIVER"; contamination_note speed-lent2 "$FIX/rec_11000.json" 0 0 0 "$FIX/note_on.log" ) 2>&1 ); rc=$?
ck "switch ON: 11,000 leg -> .INVALID + rc1" "$([ "$rc" -eq 1 ] && [ -e "$FIX/rec_11000.json.INVALID" ] && echo 1 || echo 0)" "$(echo "$out"|tail -1)"

rm -f "$FIX/rec_swapdelta.json.INVALID"
out=$( ( export LENT_AB_ENFORCE_LEG_INVALID=1 LENT_AB_MEMINFO="$FIX/meminfo_swapon"; . "$DRIVER"; contamination_note speed-lent2 "$FIX/rec_swapdelta.json" 0 0 0 "$FIX/note_swap_on.log" ) 2>&1 ); rc=$?
ck "switch ON + swap delta only: NO .INVALID, rc0 (swap has NO hard path)" "$([ "$rc" -eq 0 ] && [ ! -e "$FIX/rec_swapdelta.json.INVALID" ] && echo 1 || echo 0)" "$(echo "$out"|tail -1)"

"$PY" - "$FIX" <<'PY'
import json, os, sys
fix=sys.argv[1]
for n,flag,sd in (("rec_v1.json",False,0),("rec_v2.json",True,512),("rec_v3.json",False,0),("rec_v4.json",False,0)):
    p=os.path.join(fix,n); d=json.load(open(p))
    d["contamination"]={"min_avail_mib":d["mem"]["min_avail_mib"],"flagged":flag,"swap_delta_mib":sd}
    json.dump(d,open(p,"w"),indent=1)
PY
out=$( ( . "$DRIVER"; round_verdict "$FIX/rec_v1.json" "$FIX/rec_v2.json" "$FIX/rec_v3.json" "$FIX/rec_v4.json" "$FIX/note_verdict.log" ) 2>&1 ); rc=$?
ck "verdict prints leg flags, both pair deltas, and a positive swap delta" "$( echo "$out"|grep -q 'pair A (leg1 k2 vs leg2 k1)' && echo "$out"|grep -q 'pair B (leg3 k2 vs leg4 k1)' && echo "$out"|grep -q 'flagged=True' && echo "$out"|grep -q 'swap_delta=512' && echo 1 || echo 0)" "$(echo "$out"|tr '\n' '|')"

echo
if [ "${#FAILED[@]}" -ne 0 ]; then echo "PROOF FAILED:"; printf '  - %s\n' "${FAILED[@]}"; echo "PROOF_RC=1"; exit 1; fi
echo "PROOF OK: every round-readiness case holds"; echo "PROOF_RC=0"; exit 0