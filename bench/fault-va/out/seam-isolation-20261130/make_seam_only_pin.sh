#!/usr/bin/env bash
# make_seam_only_pin.sh - stage the seam-only isolation binary as a pin, mirroring the champion pin.
set -eu
ROOT=/mnt/srcds/Strata
WT=/mnt/srcds/Strata-wt-helper-ipc
PIN=$ROOT/run/seam-only-20261130
W=$ROOT/bench/fault-va/out/seam-isolation-20261130
mkdir -p "$PIN/rpcw-hip" "$PIN/rpcw-cuda" "$W/logs"
install -m 775 "$WT/build-seam-only/strata" "$PIN/rpcw-hip/strata"
install -m 775 "$ROOT/run/champion-pin-20261129/rpcw-cuda/strata-expert-helper" "$PIN/rpcw-cuda/strata-expert-helper"
cd "$PIN"
sha256sum rpcw-hip/strata rpcw-cuda/strata-expert-helper > SHA256SUMS
cat SHA256SUMS
ENG=$(awk '/rpcw-hip\/strata$/{print $1}' SHA256SUMS)
HEL=$(awk '/strata-expert-helper$/{print $1}' SHA256SUMS)
printf 'sha256 %s\nhelper_sha256 %s\nsource %s\nbranch fixer/seam-only-20261130\nbase 0c6b2dde976d69175cdb5c1a986e9d833aa605c4\nseam_commit %s\nbuilt %s\n' \
  "$ENG" "$HEL" "$WT/build-seam-only/strata" "$(git -C "$WT" rev-parse HEAD)" "$(date -Is)" > "$W/logs/pin.txt"
cat "$W/logs/pin.txt"
ldd "$PIN/rpcw-hip/strata" | grep -E 'hipblas|amdhip64|rocblas'
