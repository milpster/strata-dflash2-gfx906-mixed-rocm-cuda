#!/usr/bin/env bash
# test_fault_catch.sh - static fixture check for bench/fault-va/fault_catch.sh. FIXTURES ONLY.
#
# No command main can reach is real: setsid, curl, sleep, ps, port_ab_boot.sh, port_ab_stop.sh and
# ab9_driver.py are stubs on PATH / FAULT_VA_* overrides pointed inside this fixture, and the last
# block proves it (boot counter, stop counter, boot-script executions, process scan, and "no live
# file newer than the start marker").
#
# Review items: A,C -> 6 (identity); B -> 1,2 (run/ slots, quarantine); D -> 8; E -> 2 (artefact);
# F -> 3 (stash failure); G -> 4 (TERM); H -> 5 (digest, replace-not-merge).
set -uo pipefail
cd /mnt/srcds/Strata || exit 1
SCRIPT=bench/fault-va/fault_catch.sh
FIX=bench/fault-va/out/fixture-faultcatch
AB=$FIX/ab
export FIX
LIVE=(
  bench/ab-v0210/rpcprof/out/port-ab-20261123
  bench/fault-va/out/stash
  bench/fault-va/out/logs
  bench/fault-va/out/corpus
  bench/fault-va/out/fault-catch
)
rm -rf "$FIX"
mkdir -p "$FIX/bin" "$FIX/counter" "$AB/boots" "$AB/records" "$AB/logs" "$AB/run" "$AB/cache" "$FIX/va"
: > "$FIX/marker"

FAILS=0
ck() { local d=$1; shift; if "$@" >/dev/null 2>&1; then echo "  PASS $d"; else echo "  FAIL $d"; FAILS=$((FAILS + 1)); fi; }
ckrc() { local d=$1 want=$2 got=$3; if [ "$got" -eq "$want" ]; then echo "  PASS $d (exit $got)"; else echo "  FAIL $d (exit $got, wanted $want)"; FAILS=$((FAILS + 1)); fi; }

# ---- stubs ------------------------------------------------------------------------------------
cat > "$FIX/bin/setsid" <<'EOS'
#!/bin/sh
echo "setsid $*" >> "$FIX/counter/boots"
out="$FAULT_VA_OUT"
key="$4-$5-$6-r$7"
if [ -f "$FIX/create" ] && [ -n "$out" ]; then
  mkdir -p "$out/run" "$out/boots" "$out/cache/$key"
  printf 'env
' > "$out/run/$key.env"
  : > "$out/run/$key.lock"
  printf '{"supervisor":1}
' > "$out/run/$key.supervisor.json"
  printf 'gen 1
' > "$out/run/$key.supervisor-events.log"
  printf '{"key":"%s"}
' "$key" > "$out/boots/$key.json"
  printf '{"evidence":1}
' > "$out/boots/$key.evidence.json"
fi
exit 0
EOS
cat > "$FIX/bin/port_ab_boot.sh" <<'EOS'
#!/bin/sh
echo "boot $*" >> "$FIX/counter/boot-scripts"
exit 0
EOS
cat > "$FIX/bin/port_ab_stop.sh" <<'EOS'
#!/bin/sh
echo "stop $*" >> "$FIX/counter/stops"
exit 0
EOS
cat > "$FIX/bin/curl" <<'EOS'
#!/bin/sh
echo OK
EOS
cat > "$FIX/bin/sleep" <<'EOS'
#!/bin/sh
exit 0
EOS
printf '#!/bin/sh
echo "  %s /fake/rpcw-hip/strata --serve"
' "$$" > "$FIX/bin/ps"
cat > "$FIX/bin/ab9_driver.py" <<'EOS'
import os, sys, time
root = os.environ["FIX"]
with open(os.path.join(root, "counter", "reads"), "a") as fh:
    print("read", file=fh)
if os.path.exists(os.path.join(root, "slow")):
    time.sleep(1)
args = sys.argv[1:]
if "--elog" in args:
    with open(args[args.index("--elog") + 1], "a") as fh:
        print("stub leg ok", file=fh)
print("stub leg " + (args[args.index("--leg") + 1] if "--leg" in args else "?"))
EOS
chmod +x "$FIX/bin/"*

va_env() {
  export PATH="$FIX/bin:$PATH"
  export FAULT_VA_ROOT="$FIX/va" FAULT_VA_OUT="$AB"
  export FAULT_VA_BOOT="$FIX/bin/port_ab_boot.sh"
  export FAULT_VA_STOP="$FIX/bin/port_ab_stop.sh"
  export FAULT_VA_DRIVER="$FIX/bin/ab9_driver.py"
}
run_va() { ( va_env; exec bash "$SCRIPT" "$@" ); }
ncount() { local f=$FIX/counter/$1; if [ -f "$f" ]; then wc -l < "$f" | tr -d ' '; else echo 0; fi; }
TREE() { find "$1" -mindepth 1 -printf '%P %y %m
' 2>/dev/null | LC_ALL=C sort; find "$1" -type f -exec sha256sum {} + 2>/dev/null | LC_ALL=C sort; }

# shellcheck source=/dev/null
source "$SCRIPT"
# shellcheck disable=SC2034  # globals the sourced functions read
OUT=$AB

echo "=== A. W8-A-pp-r0 with NO artefacts: refused by identity, no stash, no boot ==="
echo "fixture boots/=[$(ls "$AB/boots")] records/=[$(ls "$AB/records")] run/=[$(ls "$AB/run")]"
B0=$(ncount boots)
run_va 6 16 1730 W8 A pp 0 > "$FIX/log-A.txt" 2>&1
RC=$?
sed 's/^/  /' "$FIX/log-A.txt"
ckrc "refused" 2 "$RC"
ck "no boot" test "$(ncount boots)" -eq "$B0"
ck "no stash dir" test ! -d "$FIX/va/stash"
ck "message names the window" grep -q "measurement window W8's warmup boot" "$FIX/log-A.txt"
ck "message names the own-key requirement" grep -q 'needs its own manifest key' "$FIX/log-A.txt"
echo

echo "=== B. same key --allow-window-key; boot CREATES run/ and boots/ -> quarantined, exit 4 ==="
touch "$FIX/create"
run_va 6 16 1730 W8 A pp 0 --allow-window-key > "$FIX/log-B.txt" 2>&1
RC=$?
echo "exit=$RC"
grep -E 'quarantined|not-an-artefact|SAME|DIFFERS|verification' "$FIX/log-B.txt" | sed 's/^/  /'
echo "  live boots/=[$(ls "$AB/boots")] run/=[$(ls "$AB/run")]"
ckrc "contamination reported" 4 "$RC"
ck "boots/ file quarantined away" test ! -e "$AB/boots/W8-A-pp-r0.json"
ck "run.supervisor.json quarantined away" test ! -e "$AB/run/W8-A-pp-r0.supervisor.json"
ck "run.env quarantined away" test ! -e "$AB/run/W8-A-pp-r0.env"
ck "quarantined copy kept (boots.json)" bash -c "find '$FIX/va/stash' -path '*created-by-run/boots.json' | grep -q ."
ck "quarantined copy kept (supervisor)" bash -c "find '$FIX/va/stash' -path '*created-by-run/run.supervisor.json' | grep -q ."
ck "verify named it" grep -q 'absent-before-PRESENT-after (quarantined)' "$FIX/log-B.txt"
ck "cache recorded, not stashed" bash -c "grep -q 'not-an-artefact' '$FIX/log-B.txt'"
rm -f "$FIX/create"
echo

echo "=== C. W10-A-pp-r0 (window-shaped, not declared) -> refused by identity ==="
B0=$(ncount boots)
run_va 6 16 1730 W10 A pp 0 > "$FIX/log-C.txt" 2>&1
RC=$?
sed 's/^/  /' "$FIX/log-C.txt"
ckrc "refused" 2 "$RC"
ck "no boot" test "$(ncount boots)" -eq "$B0"
ck "message names the shape rule" grep -q 'shaped like a window boot key' "$FIX/log-C.txt"
echo

echo "=== D. DIAG-A-pp-r0 clean boot -> allowed, exit 0, reads=N ==="
R0=$(ncount reads); B0=$(ncount boots); S0=$(ncount stops)
run_va 3 16 1730 DIAG A pp 0 > "$FIX/log-D.txt" 2>&1
RC=$?
echo "exit=$RC reads+=$(( $(ncount reads) - R0 )) boots+=$(( $(ncount boots) - B0 )) stops+=$(( $(ncount stops) - S0 ))"
tail -3 "$FIX/log-D.txt" | sed 's/^/  /'
ckrc "clean run" 0 "$RC"
ck "3 reads" test "$(( $(ncount reads) - R0 ))" -eq 3
ck "1 boot" test "$(( $(ncount boots) - B0 ))" -eq 1
ck "1 stop" test "$(( $(ncount stops) - S0 ))" -eq 1
echo

echo "=== E. DIAG-A-pp-r0 with a colliding boots file -> refused by the artefact check ==="
printf '{}
' > "$AB/boots/DIAG-A-pp-r0.json"
B0=$(ncount boots)
run_va 3 16 1730 DIAG A pp 0 > "$FIX/log-E.txt" 2>&1
RC=$?
sed 's/^/  /' "$FIX/log-E.txt"
ckrc "refused" 2 "$RC"
ck "no boot" test "$(ncount boots)" -eq "$B0"
rm -f "$AB/boots/DIAG-A-pp-r0.json"
echo

echo "=== F. stash fails after two slots copied -> exit 1, live tree untouched ==="
mkdir -p "$AB/records/DIAG-B-pp-r0"
echo rec > "$AB/records/DIAG-B-pp-r0/leg.json"
echo engine > "$AB/logs/DIAG-B-pp-r0.engine.log"
BEFORE_F=$(TREE "$AB")
# Obstruction at the THIRD stashed slot (records copies first): a dangling symlink where the stash
# wants engine.log, which cp -a refuses with "not writing through dangling symlink".
S_F=$FIX/va/stash-pinned-f
rm -rf "$S_F"; mkdir -p "$S_F"
ln -s /nonexistent/obstruction "$S_F/engine.log"
( va_env; export FAULT_VA_STASH_DIR="$S_F"; exec bash "$SCRIPT" 2 16 1730 DIAG B pp 0 ) > "$FIX/log-F.txt" 2>&1
RC=$?
echo "exit=$RC"; grep -E 'before:|ABORT|no restore|RESTORE' "$FIX/log-F.txt" | sed 's/^/  /'
AFTER_F=$(TREE "$AB")
ckrc "stash failure" 1 "$RC"
ck "no restore attempted" bash -c "! grep -q 'RESTORE' '$FIX/log-F.txt'"
ck "live tree byte-identical" test "$BEFORE_F" = "$AFTER_F"
ck "stash was partial, as expected" test -f "$S_F/records/leg.json"
ck "records file still the pre-boot bytes" test "$(cat "$AB/records/DIAG-B-pp-r0/leg.json")" = rec
ck "log still the pre-boot bytes" test "$(cat "$AB/logs/DIAG-B-pp-r0.engine.log")" = engine
echo

echo "=== G. TERM mid-read -> exit 143, restore completes, stop on the exit path ==="
touch "$FIX/slow"
B0=$(ncount boots); S0=$(ncount stops)
BEFORE_G=$(TREE "$AB")
( va_env; exec bash "$SCRIPT" 8 16 1730 DIAG C pp 0 ) > "$FIX/log-G.txt" 2>&1 &
PID=$!
/bin/sleep 3
kill -TERM "$PID"
wait "$PID"; RC=$?
echo "exit=$RC boots+=$(( $(ncount boots) - B0 )) stops+=$(( $(ncount stops) - S0 ))"
grep -E 'stopping .*exit path|restore verified|RESTORE|no restore' "$FIX/log-G.txt" | sed 's/^/  /'
AFTER_G=$(TREE "$AB")
ckrc "TERM exit" 143 "$RC"
ck "stop ran on the exit path" test "$(( $(ncount stops) - S0 ))" -eq 1
ck "restore verified clean" grep -q 'restore verified' "$FIX/log-G.txt"
ck "live tree byte-identical" test "$BEFORE_G" = "$AFTER_G"
rm -f "$FIX/slow"
echo

echo "=== H. directory gains an empty dir + a symlink (+ an extra file) -> DIFFERS, restore replaces ==="
mkdir -p "$AB/records/DIAG-D-pp-r0"
printf 'one
' > "$AB/records/DIAG-D-pp-r0/leg.json"
# shellcheck disable=SC2034  # globals the sourced functions read
{ KEY=DIAG-D-pp-r0; ELOG=$AB/logs/$KEY.engine.log; HLOG=$AB/logs/$KEY-helper.log
  STASH=$FIX/va/stash-pinned-h; MANIFEST=$STASH/manifest.tsv
  QDIR=$STASH/created-by-run; QINDEX=$QDIR/INDEX.tsv; }
rm -rf "$STASH"
stash_artefacts >/dev/null; RC_S=$?
mkdir "$AB/records/$KEY/newempty"
ln -s nowhere "$AB/records/$KEY/newlink"
printf 'extra
' > "$AB/records/$KEY/extra.json"
verify_artefacts > "$FIX/log-H1.txt" 2>&1; V1=$?
restore_artefacts > "$FIX/log-H2.txt" 2>&1; R1=$?
verify_artefacts > "$FIX/log-H3.txt" 2>&1; V2=$?
grep -E 'records ' "$FIX/log-H1.txt" | sed 's/^/  before restore: /'
echo "stash=$RC_S verify(before)=$V1 restore=$R1 verify(after)=$V2"
echo "records now: [$(find "$AB/records/$KEY" -mindepth 1 -printf '%P ')]"
ckrc "digest sees the new dir/symlink/file" 1 "$V1"
ck "restore succeeded" test "$R1" -eq 0
ck "clean after restore" test "$V2" -eq 0
ck "extra file removed" test ! -e "$AB/records/$KEY/extra.json"
ck "new empty dir removed" test ! -d "$AB/records/$KEY/newempty"
ck "symlink removed" test ! -L "$AB/records/$KEY/newlink"
echo

echo "=== I. fault count is per-boot: an old fault line in a copied log is not counted ==="
# shellcheck disable=SC2034  # globals the sourced functions read
{ KEY=DIAG-E-pp-r0; ELOG=$FIX/va/logdelta.log; HLOG=$FIX/va/logdelta-helper.log
  STASH=$FIX/va/stash-pinned-i; MANIFEST=$STASH/manifest.tsv; }
rm -rf "$STASH"; mkdir -p "$STASH"
printf 'Memory access fault (an EARLIER boot in the same file)\n' > "$ELOG"
record_artefacts >/dev/null
C0=$(faults_in_boot)
printf 'this boot: no fault\n' >> "$ELOG"
C1=$(faults_in_boot)
printf 'Memory access fault (THIS boot)\n' >> "$ELOG"
C2=$(faults_in_boot)
echo "  old line only=$C0  clean append=$C1  new fault=$C2"
ck "old fault line not counted" test "$C0" -eq 0
ck "clean append not counted" test "$C1" -eq 0
ck "this boot fault counted" test "$C2" -eq 1
rm -f "$ELOG" "$HLOG"
echo
echo "=== no real process, no live write ==="
REAL=$(pgrep -fc 'rpcw-hip/strata|pair_supervisor|port_ab_boot\.sh' || true)
NEW=$(find "${LIVE[@]}" -newer "$FIX/marker" 2>/dev/null | wc -l | tr -d ' ')
BOOTEXEC=$(ncount boot-scripts)
echo "real engine/supervisor/boot processes: $REAL"
echo "live files newer than the start marker: $NEW"
echo "setsid stub calls: $(ncount boots)   real boot-script executions: $BOOTEXEC"
ck "0 real processes" test "$REAL" -eq 0
ck "0 live writes" test "$NEW" -eq 0
ck "0 real boot-script executions" test "$BOOTEXEC" -eq 0
echo
if [ "$FAILS" -eq 0 ]; then echo "ALL FIXTURE CASES PASS"; else echo "FAILURES: $FAILS"; fi
exit "$FAILS"
