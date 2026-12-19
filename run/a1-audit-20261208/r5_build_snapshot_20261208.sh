#!/usr/bin/env bash
# r5_build_snapshot_20261208.sh - materialize commit 63d6d6db6c's two audited files plus a
# minimal symlink tree so speed_window_gate_proof_20261208.py can be re-run against the
# COMMIT (not the working copies, which another lane is editing).
set -euo pipefail
REPO=/mnt/srcds/Strata
COMMIT=63d6d6db6c
SNAP="$REPO/run/a1-audit-20261208/r5-snapshot"
rm -rf "$SNAP"
mkdir -p "$SNAP/bench/fault-va/out/speed-window-20261208/logs" "$SNAP/bench/ab-v0210/rpcprof" "$SNAP/run"
# every bench/fault-va entry is a symlink to the real file, except the two audited files
for e in "$REPO"/bench/fault-va/*; do
  b=$(basename "$e")
  case "$b" in
    speed_window_leg_gate.py|speed_window_gate_proof_20261208.py|out) continue;;
  esac
  ln -s "$e" "$SNAP/bench/fault-va/$b"
done
# the audited files come from the commit blob
git -C "$REPO" show "$COMMIT:bench/fault-va/speed_window_leg_gate.py" > "$SNAP/bench/fault-va/speed_window_leg_gate.py"
git -C "$REPO" show "$COMMIT:bench/fault-va/speed_window_gate_proof_20261208.py" > "$SNAP/bench/fault-va/speed_window_gate_proof_20261208.py"
# driver + analyzer directory
for e in "$REPO"/bench/ab-v0210/rpcprof/*; do b=$(basename "$e"); ln -s "$e" "$SNAP/bench/ab-v0210/rpcprof/$b"; done
ln -s "$REPO/run/fillcheck_variant_20261208.sh" "$SNAP/run/fillcheck_variant_20261208.sh"
# the one boot log the proof needs
ln -s "$REPO/bench/fault-va/out/speed-window-20261208/logs/speed-lent2-boot.log" \
      "$SNAP/bench/fault-va/out/speed-window-20261208/logs/speed-lent2-boot.log"
# pre-populate the recovered record so recover() does not need git -C ROOT
mkdir -p "$SNAP/bench/fault-va/out/speed-window-20261208/.gate-proof"
git -C "$REPO" show 80dda60925:bench/fault-va/out/speed-window-20261208/records/speed-lent2-speed-lent2-pp80k.json \
  > "$SNAP/bench/fault-va/out/speed-window-20261208/.gate-proof/dec08-lent2-prefill.json"
md5sum "$SNAP/bench/fault-va/speed_window_leg_gate.py" "$SNAP/bench/fault-va/speed_window_gate_proof_20261208.py"
echo SNAPSHOT_OK
