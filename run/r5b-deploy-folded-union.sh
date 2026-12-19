#!/usr/bin/env bash
# r5b-deploy-folded-union.sh — R5b steps 5-6: deploy the folded UNION server into the live serve dir.
# The restart (stop-prod.sh, then the launcher) is run by the parent as SEPARATE invocations, never from here.
# Usage: bash run/r5b-deploy-folded-union.sh [--dry-run]
set -euo pipefail

REPO=/mnt/srcds/Strata
SRC_DIR="$REPO/bench/fault-va/out/upstream-ports-window-20261201"
SRC_SERVER="$SRC_DIR/union-server.py"
SRC_EXPERT="$SRC_DIR/expert_heat.py"
LIVE_DIR="$REPO/run/port0218-server/serve"
LIVE_SERVER="$LIVE_DIR/server.py"
LIVE_EXPERT="$LIVE_DIR/expert_heat.py"
STAMP=$(date -u +%Y%m%d-%H%M%S)
BACKUP_DIR="$LIVE_DIR/backup-$STAMP"

DRY=0
[ "${1:-}" = "--dry-run" ] && DRY=1

echo "== R5b deploy: the folded UNION server + the expert-heat companion =="
echo "   stamp: $STAMP  dry-run: $DRY"

fail() { echo "FAIL: $*" >&2; exit 1; }

# 0. preflight: the deliverables exist and compile
[ -f "$SRC_SERVER" ] || fail "the folded union-server.py is missing at $SRC_SERVER"
[ -f "$SRC_EXPERT" ] || fail "the companion expert_heat.py is missing at $SRC_EXPERT"
python3 -m py_compile "$SRC_SERVER" "$SRC_EXPERT" || fail "py_compile failed on a deliverable"

# 1. the sha256 record of both sides
echo "== sha256 =="
sha256sum "$SRC_SERVER" "$SRC_EXPERT" "$LIVE_SERVER" "$LIVE_EXPERT" | sed 's/^/   /'

# 2. the timestamped backup of the live pair (mkdir + cp -a so the deploy is one reversible step)
if [ "$DRY" = 1 ]; then
  echo "DRY-RUN: would mkdir $BACKUP_DIR and cp -a the live server.py + expert_heat.py into it"
else
  mkdir -p "$BACKUP_DIR"
  cp -a "$LIVE_SERVER" "$BACKUP_DIR/server.py"
  cp -a "$LIVE_EXPERT" "$BACKUP_DIR/expert_heat.py"
  echo "== backup written: $BACKUP_DIR =="
  ls -la "$BACKUP_DIR" | sed 's/^/   /'
fi

# 3. the deploy: the two-file copy
if [ "$DRY" = 1 ]; then
  echo "DRY-RUN: would cp the folded pair into $LIVE_DIR"
else
  cp "$SRC_SERVER" "$LIVE_SERVER"
  cp "$SRC_EXPERT" "$LIVE_EXPERT"
  echo "== deployed =="
fi

# 4. post-verify: the live files now hash EXACTLY the deliverables (only when the copy ran)
if [ "$DRY" = 1 ]; then
  echo "DRY-RUN: post-verify skipped (no copy ran)"
  echo "== ROLLBACK: n/a (nothing changed) =="
  echo "== NEXT (parent, separate invocations): bash stop-prod.sh  then  bash launch-prod-ud-iq3xxs-dflash-w4-q4_0-mixed.sh =="
  exit 0
fi
S1=$(sha256sum "$SRC_SERVER" | cut -d" " -f1)
S2=$(sha256sum "$SRC_EXPERT" | cut -d" " -f1)
L1=$(sha256sum "$LIVE_SERVER" | cut -d" " -f1)
L2=$(sha256sum "$LIVE_EXPERT" | cut -d" " -f1)
[ "$S1" = "$L1" ] || fail "server.py mismatch after copy ($L1 != $S1)"
[ "$S2" = "$L2" ] || fail "expert_heat.py mismatch after copy ($L2 != $S2)"
echo "== post-verify: both live files hash EXACTLY the deliverables =="
echo "   server.py      $L1"
echo "   expert_heat.py $L2"
echo "== ROLLBACK (if ever needed): cp $BACKUP_DIR/{server.py,expert_heat.py} $LIVE_DIR/ + the restart pair =="
echo "== NEXT (parent, separate invocations): bash stop-prod.sh  then  bash launch-prod-ud-iq3xxs-dflash-w4-q4_0-mixed.sh =="
