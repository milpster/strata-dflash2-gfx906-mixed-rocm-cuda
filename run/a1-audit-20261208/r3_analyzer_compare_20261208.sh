#!/usr/bin/env bash
# R3 probe: run the edited legacy analyzers and the pre-commit blobs on REAL banked
# records, diff the output, then show that an added .INVALID sibling is skipped by
# the new code and still consumed by the old one. CPU only; reads banked logs via
# their absolute paths; writes only under run/a1-audit-20261208/.
set -uo pipefail
ROOT=/mnt/srcds/Strata
PY=python3
FIX=$ROOT/run/a1-audit-20261208/analyzer-fixtures-20261208
OLD=$ROOT/run/a1-audit-20261208/old-analyzers-20261208
RPC=bench/ab-v0210/rpcprof
cd "$ROOT" || exit 1

rm -rf "$FIX" "$OLD"
mkdir -p "$FIX/extract-new" "$FIX/extract-old" "$FIX/ws2" "$FIX/ws2-inv" "$OLD"

echo "== old blobs from f0a3de293d^ (pre-R3) =="
for f in ab9_collect.py compare-ws2-port-ab.py extract_judge.py regress-table.py tg-window-quality-check.py; do
  git show "f0a3de293d^:$RPC/$f" > "$OLD/$f" || exit 1
  printf '%-28s %s\n' "$f" "$(md5sum "$OLD/$f" | cut -d' ' -f1)"
done

echo "== fixture records (copies of real banked records) =="
cp bench/ab-v0210/rpcprof/out/ab9/*-warm.json "$FIX/extract-new/"
cp "$FIX/extract-new/"*.json "$FIX/extract-old/"
cp bench/ab-v0210/rpcprof/out/ws2-port-ab/PORT-B-pp8k.json "$FIX/ws2/"
cp bench/ab-v0210/rpcprof/out/ws2-port-ab/PORT-B-pp8k.json "$FIX/ws2-inv/"
: > "$FIX/ws2-inv/PORT-B-pp8k.json.INVALID"
ls "$FIX/extract-new" "$FIX/ws2"

run() { # out_file script args...
  local out=$1 script=$2; shift 2
  "$PY" "$script" "$@" > "$out" 2>&1
  echo "rc=$? -> $out"
}

echo; echo "== extract_judge: real ab9 warm records, old vs new =="
run "$FIX/ej-old.out" "$OLD/extract_judge.py" "$FIX/extract-old"
run "$FIX/ej-new.out" "$RPC/extract_judge.py" "$FIX/extract-new"
diff -u "$FIX/ej-old.out" "$FIX/ej-new.out" && echo "DIFF: identical"

echo; echo "== extract_judge: one leg marked .INVALID (new must drop it) =="
cp "$FIX/extract-new/"*.json "$FIX/extract-inv/" 2>/dev/null || { mkdir -p "$FIX/extract-inv"; cp "$FIX/extract-new/"*.json "$FIX/extract-inv/"; }
: > "$FIX/extract-inv/B-warm.json.INVALID"
run "$FIX/ej-inv-old.out" "$OLD/extract_judge.py" "$FIX/extract-inv"
run "$FIX/ej-inv-new.out" "$RPC/extract_judge.py" "$FIX/extract-inv"
echo "-- old lines mentioning B:"; grep -c '^B' "$FIX/ej-inv-old.out"
echo "-- new lines mentioning B:"; grep -c '^B' "$FIX/ej-inv-new.out" || true

echo; echo "== compare-ws2-port-ab: real ws2 record, old vs new =="
run "$FIX/cmp-old.out" "$OLD/compare-ws2-port-ab.py" "$FIX/ws2"
run "$FIX/cmp-new.out" "$RPC/compare-ws2-port-ab.py" "$FIX/ws2"
diff -u "$FIX/cmp-old.out" "$FIX/cmp-new.out" && echo "DIFF: identical"

echo; echo "== compare-ws2-port-ab: same record + .INVALID (new must skip) =="
run "$FIX/cmp-inv-old.out" "$OLD/compare-ws2-port-ab.py" "$FIX/ws2-inv"
run "$FIX/cmp-inv-new.out" "$RPC/compare-ws2-port-ab.py" "$FIX/ws2-inv"
echo "-- old:"; cat "$FIX/cmp-inv-old.out"
echo "-- new:"; cat "$FIX/cmp-inv-new.out"

echo; echo "== tg-window-quality-check: real ws2 record, old vs new =="
run "$FIX/tg-old.out" "$OLD/tg-window-quality-check.py" "$FIX/ws2"
run "$FIX/tg-new.out" "$RPC/tg-window-quality-check.py" "$FIX/ws2"
diff -u "$FIX/tg-old.out" "$FIX/tg-new.out" && echo "DIFF: identical"
echo "-- tg with .INVALID (new):"
run "$FIX/tg-inv-new.out" "$RPC/tg-window-quality-check.py" "$FIX/ws2-inv"
head -8 "$FIX/tg-inv-new.out"

echo; echo "== ab9_collect: real ab9 warm records (writes into the fixture copies) =="
(cd "$FIX/extract-old" && "$PY" "$OLD/ab9_collect.py" . > "$FIX/ab9-old.out" 2>&1; echo "old rc=$?")
(cd "$FIX/extract-new" && "$PY" "$ROOT/$RPC/ab9_collect.py" . > "$FIX/ab9-new.out" 2>&1; echo "new rc=$?")
diff -u "$FIX/ab9-old.out" "$FIX/ab9-new.out" && echo "DIFF(stdout): identical"

echo; echo "== regress-table: global read-only scan, old vs new =="
run "$FIX/rt-old.out" "$OLD/regress-table.py"
run "$FIX/rt-new.out" "$RPC/regress-table.py"
diff -u "$FIX/rt-old.out" "$FIX/rt-new.out" && echo "DIFF: identical"
wc -l "$FIX/rt-new.out"

echo; echo "== R2 resolver evidence on fixture layouts =="
R2F=$FIX/resolver; rm -rf "$R2F"; mkdir -p "$R2F/records/20261208-120000" "$R2F/records"
cp "$FIX/extract-new/A-warm.json" "$R2F/records/20261208-120000/cmp-A-p1-pp80k.json"
cp "$FIX/extract-new/A-warm.json" "$R2F/records/cmp-A-p1-pp80k.json"
bash -c '. "$1/bench/fault-va/leg_record_resolve.sh";
  if p=$(leg_record_resolve "$2/records" cmp-A-p1-pp80k.json); then echo "VALID -> $p"; else echo "VALID -> REFUSED"; fi
  : > "$2/records/20261208-120000/cmp-A-p1-pp80k.json.INVALID"
  if p=$(leg_record_resolve "$2/records" cmp-A-p1-pp80k.json); then echo "RUN-INVALID -> $p"; else echo "RUN-INVALID -> REFUSED"; fi
  : > "$2/records/cmp-A-p1-pp80k.json.INVALID"
  if p=$(leg_record_resolve "$2/records" cmp-A-p1-pp80k.json); then echo "ALL-INVALID -> $p"; else echo "ALL-INVALID -> REFUSED"; fi' _ "$ROOT" "$R2F"
