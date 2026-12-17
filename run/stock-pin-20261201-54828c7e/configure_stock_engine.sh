#!/usr/bin/env bash
# STOCK reference build (upstream base 54828c7efb). Configure only.
# Arg 1 = build dir name. Uses the proven golden cache (tools/mixed_gpu/golden/rpcw-hip.cmake from the
# live tree, frozen from the champion tree) + the AGENTS.md machine-facts line for this box.
set -euo pipefail
HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd "$HERE"
BUILD=${1:?build dir name}
GOLDEN=/mnt/srcds/Strata/tools/mixed_gpu/golden/rpcw-hip.cmake
test -f "$GOLDEN"
echo "=== $(date -Is) configure $BUILD from stock source $(git rev-parse HEAD) ==="
export PATH=/opt/rocm-6.1.0/bin:$PATH
cmake -S . -B "$BUILD" -G Ninja \
  -C "$GOLDEN" \
  -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_HIP_GFX906=ON \
  -DCMAKE_HIP_ARCHITECTURES=gfx906 \
  -DCMAKE_HIP_COMPILER=/opt/rocm-6.1.0/llvm/bin/clang++ \
  -DCMAKE_PREFIX_PATH=/opt/rocm-6.1.0 \
  -DCMAKE_HIP_FLAGS="--gcc-install-dir=/usr/lib/gcc/x86_64-linux-gnu/15 -isystem /opt/rocm-6.1.0/include" \
  -DSTRATA_ENABLE_DFLASH2=ON \
  -DSTRATA_HAVE_DFLASH2=OFF \
  2>&1 | tee "$BUILD-configure.log"
echo "=== configure exit ${PIPESTATUS[0]} ($(date -Is)) ==="
