#!/usr/bin/env bash
# make_champion_pin_20261130_seam.sh - freeze the isolation leg's binary as the promotion pin.
# Mirrors run/champion-pin-20261129-seam (real copy of the engine, symlinked helper, SHA256 files).
set -eu
ROOT=/mnt/srcds/Strata
SRC=$ROOT/run/seam-only-20261130/rpcw-hip/strata
PIN=$ROOT/run/champion-pin-20261130-seam
WANT=36c450bc24facdb09c814513ee27607f5c9e5060142b77f72129fd2737e1d22b
[[ -x $SRC ]] || { echo "missing $SRC" >&2; exit 2; }
[[ $(sha256sum "$SRC" | cut -d' ' -f1) == "$WANT" ]] || { echo "source sha mismatch" >&2; exit 2; }
mkdir -p "$PIN/rpcw-hip" "$PIN/rpcw-cuda"
install -m 775 "$SRC" "$PIN/rpcw-hip/strata"
ln -sfn /mnt/srcds/Strata/run/champion-pin-20261128/strata-expert-helper-patient "$PIN/rpcw-cuda/strata-expert-helper"
cd "$PIN"
sha256sum rpcw-hip/strata rpcw-cuda/strata-expert-helper > SHA256SUMS
awk '/rpcw-hip\/strata$/{print $1"  rpcw-hip/strata"}' SHA256SUMS > SHA256
sha256sum -c SHA256SUMS
echo '--- files ---'
ls -la rpcw-hip rpcw-cuda
LD_LIBRARY_PATH=/home/srcds/rocm-gfx906-xnack/lib:/opt/rocm-6.1.0/lib ldd "$PIN/rpcw-hip/strata" | grep -E 'hipblas|amdhip64|rocblas|not found'
