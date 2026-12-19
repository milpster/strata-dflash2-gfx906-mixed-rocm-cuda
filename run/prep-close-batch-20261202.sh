#!/usr/bin/env bash
# The 2026-12-02 prep-close batch: commits the close files, pushes both branches to fork, verifies.
# The PARENT runs this, only after oracle round 17b returns APPROVED.
# Usage: bash run/prep-close-batch-20261202.sh yes
set -euo pipefail

if [ "${1:-}" != "yes" ]; then
  echo "REFUSED: invoke with 'yes' after oracle round 17b APPROVED (the journal is write-once)."
  exit 1
fi

MAIN=/mnt/srcds/Strata
WT=/mnt/srcds/Strata-wt-helper-ipc
RECORD=3942c5812955fe204fab5c355ce58ce565fc07c4

cd "$MAIN"

# Preflight: the record commit is in history, the branch is right, and the finalized journal draft exists.
git merge-base --is-ancestor "$RECORD" HEAD || { echo "REFUSED: the record commit $RECORD is not in history"; exit 1; }
[ "$(git branch --show-current)" = "fixer/castagna-p1-p5-20261202" ] || { echo "REFUSED: wrong branch $(git branch --show-current)"; exit 1; }
[ -f run/journal-draft-20261202.md ] || { echo "REFUSED: the finalized journal draft is missing (fill the placeholders first)"; exit 1; }
grep -q '\[VERDICT\]\|\[PUSH_STATE\]\|\[REPAIR2_SHA\]' run/journal-draft-20261202.md \
  && { echo "REFUSED: the journal draft still has unfilled placeholders"; exit 1; } || true

echo "=== 1. commit the close files (pathspec-limited; bench/fault-va/out is gitignored -> add -f) ==="
for f in \
  bench/fault-va/out/windows2-stall-defect-investigation-2026-12-02.md \
  bench/fault-va/out/p5-ttft-gap-localization-2026-12-02.md \
  bench/fault-va/out/harness-nullpid-leggap-2026-12-02.md \
  bench/fault-va/out/cuda-guard-sm86-build-2026-12-02.md \
  bench/fault-va/out/castagna-ab-window-plan-2026-12-02.md \
  bench/fault-va/out/e0-e2-command-blocks-2026-12-03.md; do
  if [ -f "$f" ]; then git add -f "$f"; else echo "MISSING (check before pushing): $f"; fi
done
cp run/journal-draft-20261202.md journal/stage4-window-and-castagna-close-2026-12-02.md
git add journal/stage4-window-and-castagna-close-2026-12-02.md
if git diff --cached --quiet; then
  echo "nothing staged to commit — was this run before?"
else
  git commit -m "[Docs] stage-4 window close: the day's journal + the investigation reports (windows-2 stall, P5 TTFT gap, harness null-pid) + the castagna A/B window plan"
fi

echo "=== 2. push both branches to fork (the parent only) ==="
git push fork fixer/castagna-p1-p5-20261202
git -C "$WT" push fork helper-ipc-diet

echo "=== 3. verify the fork state ==="
echo "castagna: $(git ls-remote fork refs/heads/fixer/castagna-p1-p5-20261202 | cut -c1-12)"
echo "helper-ipc-diet: $(git -C "$WT" ls-remote fork refs/heads/helper-ipc-diet | cut -c1-12)"
echo "=== the batch is closed ==="
