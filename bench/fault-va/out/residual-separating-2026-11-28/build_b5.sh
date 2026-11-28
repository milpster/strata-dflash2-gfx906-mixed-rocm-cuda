#!/usr/bin/env bash
# build_b5.sh - clean isolated build of the batch-5 tip (7a80632512, STRATA_DECODE_WALL) for W-b5.
# Machine facts (AGENTS.md): gfx906 links against the ROCm 6.1.0 userspace, never /opt/rocm.
# The HIP flag --gcc-install-dir=.../15 is the working build's own line (the box's default GCC 16
# headers break clang 17's libstdc++ parsing); mirrored from Strata-wt-helper-ipc/build-906.
set -euo pipefail
WT=/mnt/srcds/Strata-wt-b5-20261128
cd "$WT"
PATH=/opt/rocm-6.1.0/bin:$PATH cmake -S . -B build-906 -G Ninja \
  -DSTRATA_HIP_GFX906=ON -DCMAKE_HIP_ARCHITECTURES=gfx906 \
  -DCMAKE_HIP_COMPILER=/opt/rocm-6.1.0/llvm/bin/clang++ \
  -DCMAKE_PREFIX_PATH=/opt/rocm-6.1.0 \
  -DSTRATA_ENABLE_DFLASH2=ON -DSTRATA_HAVE_DFLASH2=OFF \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_HIP_FLAGS="--gcc-install-dir=/usr/lib/gcc/x86_64-linux-gnu/15 -isystem /opt/rocm-6.1.0/include"
PATH=/opt/rocm-6.1.0/bin:$PATH ninja -C build-906 strata
sha256sum build-906/strata
ldd build-906/strata | grep -E 'hipblas|amdhip64|rocblas'
