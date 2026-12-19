#!/usr/bin/env bash
# ab9_collect follow-up: it needs --dir. Run old vs new on copies of real ab9 records,
# diff stdout and the written tsv/md, then mark one leg .INVALID and show the skip.
set -uo pipefail
ROOT=/mnt/srcds/Strata
PY=python3
FIX=$ROOT/run/a1-audit-20261208/analyzer-fixtures-20261208
OLD=$ROOT/run/a1-audit-20261208/old-analyzers-20261208
RPC=bench/ab-v0210/rpcprof
cd "$ROOT" || exit 1

cp bench/ab-v0210/rpcprof/out/ab9/*-warm.json "$FIX/extract-old/"
cp bench/ab-v0210/rpcprof/out/ab9/*-warm.json "$FIX/extract-new/"
mkdir -p "$FIX/extract-inv"; cp "$FIX/extract-new/"*-warm.json "$FIX/extract-inv/"
: > "$FIX/extract-inv/B-warm.json.INVALID"

echo "== ab9_collect old vs new, real ab9 warm records =="
"$PY" "$OLD/ab9_collect.py" --dir "$FIX/extract-old" --tsv "$FIX/ab9-old.tsv" --md "$FIX/ab9-old.md" > "$FIX/ab9-old2.out" 2>&1
echo "old rc=$?"
"$PY" "$RPC/ab9_collect.py" --dir "$FIX/extract-new" --tsv "$FIX/ab9-new.tsv" --md "$FIX/ab9-new.md" > "$FIX/ab9-new2.out" 2>&1
echo "new rc=$?"
diff -u "$FIX/ab9-old2.out" "$FIX/ab9-new2.out" && echo "stdout: identical"
diff -u "$FIX/ab9-old.tsv" "$FIX/ab9-new.tsv" && echo "tsv: identical"
diff -u "$FIX/ab9-old.md" "$FIX/ab9-new.md" && echo "md: identical"
head -3 "$FIX/ab9-new2.out"; echo ...; tail -2 "$FIX/ab9-new2.out"

echo; echo "== ab9_collect with B-warm.json.INVALID =="
"$PY" "$OLD/ab9_collect.py" --dir "$FIX/extract-inv" --tsv "$FIX/ab9-inv-old.tsv" --md "$FIX/ab9-inv-old.md" > "$FIX/ab9-inv-old.out" 2>&1
"$PY" "$RPC/ab9_collect.py" --dir "$FIX/extract-inv" --tsv "$FIX/ab9-inv-new.tsv" --md "$FIX/ab9-inv-new.md" > "$FIX/ab9-inv-new.out" 2>&1
echo "old says:"; grep -E 'rows=|legs=' "$FIX/ab9-inv-old.out" | tail -2
echo "new says:"; grep -E 'rows=|legs=' "$FIX/ab9-inv-new.out" | tail -2
echo "old md mentions B:"; grep -c '\bB\b' "$FIX/ab9-inv-old.md" || true
echo "new md mentions B:"; grep -c '\bB\b' "$FIX/ab9-inv-new.md" || true
