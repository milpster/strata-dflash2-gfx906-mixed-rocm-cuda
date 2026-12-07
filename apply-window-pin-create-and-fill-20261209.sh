#!/usr/bin/env bash
# ARMED 2026-12-09 -- NOT RUN YET. The apply-window pin creation + guard fill,
# plan step 2 (bench/fault-va/out/apply-window-plan-20261208.md). Run ONLY at
# the window, by the parent, AFTER the fixer's parent verification, with the
# verified engine sha as the only argument. This script never starts or stops
# anything: the boot itself is the launcher clone; prod state is untouched.
# Usage: apply-window-pin-create-and-fill-20261209.sh <ENGINE_SHA256>
set -euo pipefail
ROOT=/mnt/srcds/Strata
WT=/mnt/srcds/Strata-wt-helper-ipc
PIN="$ROOT/run/candidate-pin-20261209-anchorfix-k1"
LAUNCHER="$ROOT/launch-prod-anchorfix-k1-parkgain60k-ram2048-armed-20261209.sh"
EXPECTED="${1:-}"
[[ -n "$EXPECTED" ]] || { echo "Usage: $0 <ENGINE_SHA256>" >&2; exit 2; }
[[ "$EXPECTED" =~ ^[0-9a-f]{64}$ ]] || { echo "REFUSING: not a sha256 hex string." >&2; exit 2; }
[[ -x "$WT/build-906/strata" ]] || { echo "REFUSING: $WT/build-906/strata missing." >&2; exit 2; }
actual=$(sha256sum "$WT/build-906/strata" | cut -d' ' -f1)
[[ "$actual" == "$EXPECTED" ]] || { echo "REFUSING: engine sha mismatch: $actual != $EXPECTED" >&2; exit 2; }
HELPER_SRC="$ROOT/run/candidate-pin-20261201-upstream-ports/rpcw-cuda/strata-expert-helper"
[[ -x "$HELPER_SRC" ]] || { echo "REFUSING: current helper $HELPER_SRC missing." >&2; exit 2; }
mkdir -p "$PIN/rpcw-hip" "$PIN/rpcw-cuda"
cp "$WT/build-906/strata" "$PIN/rpcw-hip/strata"
cp -L "$HELPER_SRC" "$PIN/rpcw-cuda/strata-expert-helper"
if [[ -f "$WT/build-906/BUILD.json" ]]; then cp "$WT/build-906/BUILD.json" "$PIN/rpcw-hip/BUILD.json"; fi
copied=$(sha256sum "$PIN/rpcw-hip/strata" | cut -d' ' -f1)
[[ "$copied" == "$EXPECTED" ]] || { echo "REFUSING: copied engine sha mismatch: $copied" >&2; exit 2; }
helper_sha=$(sha256sum "$PIN/rpcw-cuda/strata-expert-helper" | cut -d' ' -f1)
helper_src_sha=$(sha256sum "$HELPER_SRC" | cut -d' ' -f1)
[[ "$helper_sha" == "$helper_src_sha" ]] || { echo "REFUSING: helper not byte-identical to the current pin's." >&2; exit 2; }
{
  echo "engine  $copied  (build-906/strata: the anchor-mount fix + STRATA_COLD_FILL_LEND_K=1)"
  echo "helper  $helper_sha  (byte-identical copy of $HELPER_SRC)"
  date -u +"filled %Y-%m-%d %H:%M:%SZ"
} > "$PIN/PIN-SHAS.txt"
grep -q 'EXPECTED_ENGINE_SHA256="FILL_AT_PARENT_VERIFICATION"' "$LAUNCHER" || { echo "REFUSING: launcher guard placeholder not found (already filled?)." >&2; exit 2; }
sed -i "s/EXPECTED_ENGINE_SHA256=\"FILL_AT_PARENT_VERIFICATION\"/EXPECTED_ENGINE_SHA256=\"$EXPECTED\"/" "$LAUNCHER"
grep -q "EXPECTED_ENGINE_SHA256=\"$EXPECTED\"" "$LAUNCHER" || { echo "REFUSING: guard fill failed." >&2; exit 2; }
bash -n "$LAUNCHER" || { echo "REFUSING: launcher syntax broken after fill." >&2; exit 2; }
echo "Pin ready: $PIN"
echo "Guard filled in: $LAUNCHER"
cat "$PIN/PIN-SHAS.txt"