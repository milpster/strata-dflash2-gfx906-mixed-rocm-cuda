#!/usr/bin/env bash
# proof_round_readiness_r1r3_20261208.sh
# CPU-only proof for the 2026-12-08 corrected ruling on
# bench/fault-va/out/run_lent_ab_driver_20261208.sh.
# Never runs the driver window: DRY_RUN plus the sourced functions only.
# No GPU, no boot, no :8009, no signal. Fixtures live under out/ (gitignored).
set -uo pipefail
ROOT=${STRATA_PROOF_ROOT:-/mnt/srcds/Strata}
cd "$ROOT" || exit 1
export LENT_AB_ROOT="$ROOT"
DRIVER=${STRATA_PROOF_DRIVER:-bench/fault-va/out/run_lent_ab_driver_20261208.sh}
RUNNER=bench/fault-va/speed_window_20261208.sh
PREFLIGHT=bench/fault-va/out/lent_ab_preflight_20261208.sh
FIX="$ROOT/bench/fault-va/out/round-readiness-proof-20261208"
MK="$ROOT/bench/fault-va/out/speed-window-20261208/.gate-proof/runner-group-proof-20261208"
RC_CHECK=bench/fault-va/record_name_contract_check_20261208.py
PY=${STRATA_PROOF_PY:-$ROOT/.venv/bin/python}
mkdir -p "$FIX"
FAILED=()
pass(){ echo "PASS $*"; }
failp(){ echo "FAIL $*"; FAILED+=("$*"); }
ck(){ local n=$1 c=$2 d=${3:-}; if [ "$c" = 1 ]; then pass "$n${d:+ :: $d}"; else failp "$n${d:+ :: $d}"; fi; }

# real_state_verdict <rc> <output>: the verdict for one DRY_RUN reading.
# Prints "PASS ..." / "FAIL ..." and returns 0/1. The memory line MUST parse to a
# number, or this is a loud FAIL - never a silent 0 that any failure could satisfy.
real_state_verdict() {
  local rc=$1 out=$2 avail
  avail=$(printf '%s\n' "$out" | sed -n 's/^box state \[source \/proc\/meminfo\]: MemAvailable \([0-9]*\) MiB.*/\1/p' | head -1)
  if [ -z "$avail" ] || ! printf '%s' "$avail" | grep -Eq '^[0-9]+$'; then
    echo "FAIL memory line did not parse (no numeric MemAvailable) - refusing to derive a verdict"
    return 1
  fi
  if [ "$avail" -ge 13312 ]; then
    if [ "$rc" -eq 0 ] && printf '%s\n' "$out" | grep -q 'DRY RUN: box gate would admit the round - READY'; then
      echo "PASS above floor avail=${avail} MiB: rc 0 + READY admission"
      return 0
    fi
    echo "FAIL above floor avail=${avail} MiB: expected rc 0 + READY admission, got rc=${rc}"
    return 1
  fi
  if [ "$rc" -eq 1 ] \
     && printf '%s\n' "$out" | grep -q 'ABORT: box-state gate: MemAvailable' \
     && printf '%s\n' "$out" | grep -q '< 13312 MiB required - round must not start' \
     && printf '%s\n' "$out" | grep -q 'NOT READY'; then
    echo "PASS below floor avail=${avail} MiB: rc 1 + refusal wording + NOT READY"
    return 0
  fi
  echo "FAIL below floor avail=${avail} MiB: expected rc 1 + refusal wording + NOT READY, got rc=${rc}"
  return 1
}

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
def w(name, min_avail, max_swap=0, wall=170.0, arm="speed-lent2", sw_delta=None):
    d = {"arm": arm, "leg": arm + "-pp80k", "kind": "prefill",
         "requests": [{"index": 0}], "wall_s": wall,
         "mem": {"min_avail_mib": min_avail, "max_swap_used_mib": max_swap}}
    if sw_delta is not None:
        d["leg_swap"] = {"at_start_mib": 0, "at_end_mib": sw_delta,
                         "delta_mib": sw_delta, "pswpin_delta": 0, "pswpout_delta": 0}
    json.dump(d, open(os.path.join(fix, name), "w"), indent=1)
w("rec_11000.json", 11000, max_swap=2012)
w("rec_12900.json", 12900)
w("rec_swap.json", 14000, max_swap=2460)
w("rec_valid.json", 14000)
w("rec_v1.json", 14000, wall=170.0, arm="speed-lent2", sw_delta=0)
w("rec_v2.json", 14000, wall=165.0, arm="speed-lent1", sw_delta=512)
w("rec_v3.json", 14000, wall=172.0, arm="speed-lent2", sw_delta=0)
w("rec_v4.json", 14000, wall=168.0, arm="speed-lent1", sw_delta=0)
PY
# remove any marker a previous run could have left
find "$FIX" -maxdepth 1 -name '*.INVALID' -delete 2>/dev/null || true

if bash -n "$DRIVER" && bash -n "$0"; then pass "bash -n driver + harness"; else failp "bash -n"; fi

# 1. a leg at 11,000 banks with no marker, no flag, rc 0, and a neutral print
out=$( ( export LENT_AB_MEMINFO="$FIX/meminfo_clean"; . "$DRIVER"; leg_mem_record speed-lent2 "$FIX/rec_11000.json" 0 0 0 "$FIX/note_11000.log" ) 2>&1 ); rc=$?
bad=$(echo "$out" | grep -Ec 'SUSPECT|DEGRADED|CONTAMINATED|FLAG|BAD' || true)
haskey=$("$PY" -c "import json;d=json.load(open('$FIX/rec_11000.json'));print('flagged' in (d.get('contamination') or {}) or 'flagged' in d)" 2>/dev/null)
ck "11,000 leg: no marker, no flag, rc0, neutral print" "$([ "$rc" -eq 0 ] && [ ! -e "$FIX/rec_11000.json.INVALID" ] && [ "$bad" = 0 ] && [ "$haskey" = "False" ] && echo "$out" | grep -q "mem: min_avail 11000 MiB | max_swap 2012 MiB (recorded, no verdict) | record $FIX/rec_11000.json" && echo 1 || echo 0)" "rc=$rc badwords=$bad flaggedkey=$haskey :: $(echo "$out" | head -1)"

# 2. a leg at 12,900 still banks clean, rc 0
out=$( ( export LENT_AB_MEMINFO="$FIX/meminfo_clean"; . "$DRIVER"; leg_mem_record speed-lent2 "$FIX/rec_12900.json" 0 0 0 "$FIX/note_12900.log" ) 2>&1 ); rc=$?
ck "12,900 leg: banks clean, no marker, rc0" "$([ "$rc" -eq 0 ] && [ ! -e "$FIX/rec_12900.json.INVALID" ] && echo "$out" | grep -q '(recorded, no verdict)' && echo 1 || echo 0)" "rc=$rc"

# 3. a positive swap delta is recorded and printed, nothing fires
out=$( ( export LENT_AB_MEMINFO="$FIX/meminfo_swapon"; . "$DRIVER"; leg_mem_record speed-lent2 "$FIX/rec_swap.json" 0 0 0 "$FIX/note_swap.log" ) 2>&1 ); rc=$?
read -r sd mx < <("$PY" -c "import json;d=json.load(open('$FIX/rec_swap.json'));print(d.get('leg_swap',{}).get('delta_mib'), d.get('mem',{}).get('max_swap_used_mib'))" 2>/dev/null)
ck "swap delta 512 recorded + printed, occupancy max untouched, no marker, rc0" "$([ "$rc" -eq 0 ] && [ "$sd" = 512 ] && [ "$mx" = 2460 ] && [ ! -e "$FIX/rec_swap.json.INVALID" ] && echo "$out" | grep -q 'swap: start 0 end 512 delta 512 MiB' && echo 1 || echo 0)" "delta=$sd max=$mx"

# 4. DRY_RUN under 13,312 exits non-zero with NOT READY
out=$(LENT_AB_MEMINFO="$FIX/meminfo_low" DRY_RUN=1 bash "$DRIVER" 2>&1); rc=$?
ck "DRY_RUN fixture under 13,312 -> non-zero + NOT READY" "$([ "$rc" -ne 0 ] && echo "$out" | grep -q 'NOT READY' && echo 1 || echo 0)" "rc=$rc :: $(echo "$out" | grep -E 'ABORT|NOT READY' | tr '\n' ' ')"

# 5. real DRY_RUN reads /proc/meminfo (stale export cleared) and takes whichever branch the
# measured state requires: below the floor it must refuse (rc 1 + the gate's refusal wording
# + NOT READY), at or above the floor it must admit (rc 0 + READY). An unparsed memory line
# is a loud FAIL, never a derived verdict.
out=$(env -u LENT_AB_MEMINFO DRY_RUN=1 bash "$DRIVER" 2>&1); rc=$?
res=$(real_state_verdict "$rc" "$out"); vrc=$?
ck "real DRY_RUN: /proc/meminfo reading takes its consistent branch" "$([ "$vrc" -eq 0 ] && echo 1 || echo 0)" "$res :: $(echo "$out" | grep -E 'box state|READY' | tr '\n' ' ')"

# 5a. FIX 1 negative: a line the sed cannot parse is a loud FAIL, not a silent pass
res=$(real_state_verdict 1 $'box state reworded - MemAvailable 20000 MiB (19 GiB) | swap 0 MiB'); vrc=$?
ck "unparsed memory line is a loud FAIL" "$([ "$vrc" -ne 0 ] && echo 1 || echo 0)" "$res"

# 5b. FIX 2 positive: the exact below-floor refusal shape passes
below=$'box state [source /proc/meminfo]: MemAvailable 11000 MiB (10 GiB) | swap in use 0 MiB of 0 MiB\nABORT: box-state gate: MemAvailable 11000 MiB < 13312 MiB required - round must not start (no leg was run)\nDRY RUN: box gate would REFUSE the round (rc 1) - NOT READY'
res=$(real_state_verdict 1 "$below"); vrc=$?
ck "below-floor fixture: rc 1 + refusal wording + NOT READY" "$([ "$vrc" -eq 0 ] && echo 1 || echo 0)" "$res"

# 5c. FIX 2 negative: the same shape with the wrong required value FAILS
wrong=${below/'< 13312 MiB required'/'< 13000 MiB required'}
res=$(real_state_verdict 1 "$wrong"); vrc=$?
ck "below-floor with wrong required value FAILS" "$([ "$vrc" -ne 0 ] && echo 1 || echo 0)" "$res"

# 5d. FIX 2 positive: the above-floor admission shape passes
above=$'box state [source /proc/meminfo]: MemAvailable 20000 MiB (19 GiB) | swap in use 0 MiB of 0 MiB\nDRY RUN: box gate would admit the round - READY'
res=$(real_state_verdict 0 "$above"); vrc=$?
ck "above-floor fixture: rc 0 + READY admission" "$([ "$vrc" -eq 0 ] && echo 1 || echo 0)" "$res"

# 5e. FIX 2 negative: the above-floor shape with rc 1 FAILS
res=$(real_state_verdict 1 "$above"); vrc=$?
ck "above-floor with rc 1 FAILS" "$([ "$vrc" -ne 0 ] && echo 1 || echo 0)" "$res"

# 6. verdict prints both pair deltas, the agreement line, and neutral memory numbers
out=$( ( . "$DRIVER"; round_verdict "$FIX/rec_v1.json" "$FIX/rec_v2.json" "$FIX/rec_v3.json" "$FIX/rec_v4.json" "$FIX/note_verdict.log" ) 2>&1 ); rc=$?
ck "verdict: pair A, pair B, agreement, neutral mem line" "$( echo "$out" | grep -q 'pair A (leg1 k2 vs leg2 k1)' && echo "$out" | grep -q 'pair B (leg3 k2 vs leg4 k1)' && echo "$out" | grep -q 'pair agreement: AGREE' && echo "$out" | grep -q '(recorded, no verdict)' && echo "$out" | grep -q 'swap_delta 512 MiB' && echo "$out" | grep -q '| record ' && echo 1 || echo 0)" "$(echo "$out" | tr '\n' '|')"

# 7. grep proof: the deleted names are gone and no memory value can write a marker
t_flag="MEMAVAIL_""FLAG_MIB"
t_sw="LEG_ENFORCE_""INVALID"
hits=$(grep -n "$t_flag\|$t_sw" "$DRIVER" "$0" 2>/dev/null | wc -l)
winv=$(grep -nE '\.INVALID|write_invalid' "$DRIVER" 2>/dev/null | wc -l)
ck "grep: deleted names absent from driver+harness; no .INVALID write path" "$([ "$hits" -eq 0 ] && [ "$winv" -eq 0 ] && echo 1 || echo 0)" "name_hits=$hits invalid_write_hits=$winv"

# 8. the leg record is the REAL doubled name, pinned to the driver-chosen RUN_ID
mkdir -p "$FIX/records/20260101T000000-1-leg9-a1" "$FIX/records/older-run"
cp "$FIX/rec_12900.json" "$FIX/records/20260101T000000-1-leg9-a1/speed-lent2-speed-lent2-pp80k.json"
cp "$FIX/rec_11000.json" "$FIX/records/older-run/speed-lent2-speed-lent2-pp80k.json"
pinned=$( ( . "$DRIVER"; RECROOT="$FIX/records"; leg_record lent2 20260101T000000-1-leg9-a1 ) 2>/dev/null )
none=$( ( . "$DRIVER"; RECROOT="$FIX/records"; leg_record lent2 20260101T000000-1-leg9-a9 ) 2>/dev/null )
ck "leg record pinned to RUN_ID; older run never substituted" "$([ "$pinned" = "$FIX/records/20260101T000000-1-leg9-a1/speed-lent2-speed-lent2-pp80k.json" ] && [ -z "$none" ] && echo 1 || echo 0)" "pinned=$pinned none='$none'"

# 8b. negative: a record with only the pre-fix single-arm name must NOT be returned
mkdir -p "$FIX/records/20260101T000000-1-leg9-decoy"
cp "$FIX/rec_11000.json" "$FIX/records/20260101T000000-1-leg9-decoy/speed-lent2-pp80k.json"
stale=$( ( . "$DRIVER"; RECROOT="$FIX/records"; leg_record lent2 20260101T000000-1-leg9-decoy ) 2>/dev/null )
ck "pre-fix single-arm name is not returned by leg_record" "$([ -z "$stale" ] && echo 1 || echo 0)" "got='$stale'"

# 9. the retry re-boot is gated: same gate call, after the failed stop, before prep
adj=$("$PY" - "$DRIVER" <<'PY'
import sys
lines = open(sys.argv[1]).read().splitlines()
i = next(i for i, l in enumerate(lines) if 'retry once from prep' in l)
j = next(j for j in range(i, len(lines)) if 'step "$arm" prep' in lines[j])
seg = lines[i:j]
gate = [k for k, l in enumerate(seg) if l.strip() == 'box_state_gate || exit $?']
stop = [k for k, l in enumerate(seg) if 'step "$arm" stop || true' in l]
print("ok=%s stop_at=%s gate_at=%s lines=%s" % (bool(gate and stop and stop[0] < gate[0]), stop, gate, j - i))
PY
)
ck "retry re-boot is gated with the same call, after stop, before prep" "$(echo "$adj" | grep -q '^ok=True' && echo 1 || echo 0)" "$adj"

# 10. a launcher md5 mismatch refuses the round (same file, same constant, before any stop)
printf '#!/bin/sh\nexit 0\n' > "$FIX/fake-launcher.sh"
out=$( ( . "$DRIVER"; LAUNCHER="$FIX/fake-launcher.sh"; launcher_md5_check ) 2>&1 ); rc=$?
ck "launcher mismatch refuses (rc2) before any prod step" "$([ "$rc" -eq 2 ] && echo "$out" | grep -q 'launcher md5 mismatch' && echo 1 || echo 0)" "$(echo "$out" | tail -1)"

# 11. the real launcher matches the pin
out=$( ( . "$DRIVER"; launcher_md5_check ) 2>&1 ); rc=$?
ck "real launcher md5 matches the pin (rc0)" "$([ "$rc" -eq 0 ] && echo "$out" | grep -q 'launcher md5 OK' && echo 1 || echo 0)"

# 12. the launcher check is wired before the box gate and before the first stop
ord=$("$PY" - "$DRIVER" <<'PY'
import sys
L = open(sys.argv[1]).read().splitlines()
checks = [i for i, l in enumerate(L) if l.strip() == 'launcher_md5_check || exit $?']
stop = [i for i, l in enumerate(L) if 'step "$arm" stop' in l]
gate = [i for i, l in enumerate(L) if l.strip() == 'box_state_gate || exit $?']
print("n=%s before_stop=%s beside_gate=%s" % (len(checks) == 2, bool(checks and stop and checks[-1] < stop[0]), bool(checks and gate and checks[-1] < gate[-1])))
PY
)
ck "launcher check runs before the first stop (both call sites)" "$(echo "$ord" | grep -q 'n=True before_stop=True beside_gate=True' && echo 1 || echo 0)" "$ord"

# 13-16. the arm binary is anchored to DEFPIN/SHA256SUMS (the function prep calls)
mkdir -p "$MK/pin/sub"
printf 'payload-a' > "$MK/pin/sub/bin-a"
sha=$(sha256sum "$MK/pin/sub/bin-a" | awk '{print $1}')
printf '%s  sub/bin-a\n' "$sha" > "$MK/pin/SHA256SUMS"
out=$( ( . "$RUNNER"; variant_manifest_check "$MK/pin" "$MK/pin/sub/bin-a" ) 2>&1 ); rc=$?
ck "manifest: matching binary passes (rc0)" "$([ "$rc" -eq 0 ] && echo "$out" | grep -q 'variant manifest OK' && echo 1 || echo 0)" "$(echo "$out" | tail -1)"
printf 'payload-b' > "$MK/pin/sub/bin-a"
out=$( ( . "$RUNNER"; variant_manifest_check "$MK/pin" "$MK/pin/sub/bin-a" ) 2>&1 ); rc=$?
ck "manifest: tampered binary refused (rc2)" "$([ "$rc" -eq 2 ] && echo "$out" | grep -q 'VARIANT MANIFEST MISMATCH' && echo 1 || echo 0)" "$(echo "$out" | tail -1)"
printf 'payload-c' > "$MK/pin/sub/bin-c"
out=$( ( . "$RUNNER"; variant_manifest_check "$MK/pin" "$MK/pin/sub/bin-c" ) 2>&1 ); rc=$?
ck "manifest: binary absent from the manifest refused (rc2)" "$([ "$rc" -eq 2 ] && echo "$out" | grep -q 'NOT IN' && echo 1 || echo 0)" "$(echo "$out" | tail -1)"
printf 'payload-d' > "$MK/outside-bin"
out=$( ( . "$RUNNER"; variant_manifest_check "$MK/pin" "$MK/outside-bin" ) 2>&1 ); rc=$?
ck "manifest: binary outside the pin refused (rc2)" "$([ "$rc" -eq 2 ] && echo "$out" | grep -q 'NOT COVERED' && echo 1 || echo 0)" "$(echo "$out" | tail -1)"

# 17. prep order: p8ab check -> manifest check -> boot
ord=$("$PY" - "$RUNNER" <<'PY'
import sys
L = open(sys.argv[1]).read().splitlines()
prep = next(i for i, l in enumerate(L) if l.strip() == 'prep)')
boot = next(i for i, l in enumerate(L) if l.strip() == 'boot)')
p8 = next(i for i, l in enumerate(L) if 'sha256sum -c "$PIN/SHA256SUMS"' in l)
man = next(i for i, l in enumerate(L) if 'variant_manifest_check "$DEFPIN" "$ENG"' in l)
print("prep_lt_p8=%s p8_lt_man=%s man_lt_boot=%s" % (prep < p8, p8 < man, man < boot))
PY
)
ck "prep runs the p8ab check, then the manifest check, then boot" "$(echo "$ord" | grep -q 'prep_lt_p8=True p8_lt_man=True man_lt_boot=True' && echo 1 || echo 0)" "$ord"

# 18. record-name contract: the path the gate is handed is the file ab9_driver.py writes
out=$("$PY" "$RC_CHECK" "$RUNNER" --driver "$DRIVER" 2>&1); rc=$?
ck "record-name contract: runner gate path and driver reader agree (warm + measured)" \
   "$([ "$rc" -eq 0 ] && echo "$out" | grep -q '^CONTRACT OK' && echo 1 || echo 0)" \
   "$(echo "$out" | grep -E 'MISMATCH|VIOLATION|CONTRACT' | head -3 | tr '\n' ' ')"

# 18b. negative: the pre-fix hand-built "$RUNDIR/$KEY-warm.json" form MUST be caught
cat > "$MK/old-form-runner.sh" <<'EOF'
KEY="speed-$ARM-pp80k"
"$PY" "$RPC/ab9_driver.py" --arm "speed-$ARM" --leg "$KEY-warm" --kind warm \
    --out "$RUNDIR"
"$PY" "$GATE" --record "$RUNDIR/$KEY-warm.json" --blog "$BLOG" --bs "$BS" --wait-seconds 60
"$PY" "$RPC/ab9_driver.py" --arm "speed-$ARM" --leg "$KEY" --kind prefill \
    --out "$RUNDIR"
"$PY" "$GATE" --record "$RUNDIR/$KEY.json" --blog "$BLOG" --bs "$BS" --wait-seconds 120
[ -f "$RUNDIR/$KEY.json" ]
EOF
out=$("$PY" "$RC_CHECK" "$MK/old-form-runner.sh" 2>&1); rc=$?
ck "record-name contract FAILS on the pre-fix hand-built path" \
   "$([ "$rc" -eq 1 ] && echo "$out" | grep -q 'CONTRACT VIOLATION' && echo 1 || echo 0)" \
   "$(echo "$out" | grep 'CONTRACT VIOLATION' | head -1)"

# 19-20. the live pins name the runner file
want=$(sed -n 's/^RUNNER_MD5=//p' "$DRIVER" | head -1)
got=$(md5sum "$RUNNER" | awk '{print $1}')
ck "driver RUNNER_MD5 equals the runner file" "$([ -n "$want" ] && [ "$want" = "$got" ] && echo 1 || echo 0)" "want=$want got=$got"
pw=$(sed -n 's/^WANT=\([a-f0-9]*\).*/\1/p' "$PREFLIGHT" | head -1)
ck "preflight WANT equals the runner file" "$([ -n "$pw" ] && [ "$pw" = "$got" ] && echo 1 || echo 0)" "want=$pw got=$got"

echo
if [ "${#FAILED[@]}" -ne 0 ]; then echo "PROOF FAILED:"; printf '  - %s\n' "${FAILED[@]}"; echo "PROOF_RC=1"; exit 1; fi
echo "PROOF OK: every round-readiness case holds"; echo "PROOF_RC=0"; exit 0