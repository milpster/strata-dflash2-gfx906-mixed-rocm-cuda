#!/usr/bin/env bash
# build-batch4-approved.sh — build the APPROVED batch-4 commit (ef5c885e) into the isolated
# worktree build dir, with the machine-facts configure (SKILL.md §2).
# Why: the dispatched artifact sha (2cede6a2...) does not exist on disk; the only artifact in
# Strata-wt-helper-ipc/build-906 was rebuilt at 16:22 from ef5c885e + then-uncommitted batch-5
# decode-timing code, and that lane's HEAD moved to 4336e9bd. This build's provenance is exactly
# the commit the batch-4 approval names.
# The sibling script (bench/fault-va/out/combined-2026-11-28/build-batch4.sh) failed at configure
# because it omitted CMAKE_HIP_FLAGS (clang then picked gcc-16 libstdc++ and died on
# __normal_iterator). This script carries the flag the working build-906 cache uses.
set -uo pipefail
SRC=/mnt/srcds/Strata-wt-batch4
B=$SRC/build-906
LOG=/mnt/srcds/Strata/bench/fault-va/out/logs/champion-build-batch4.log
mkdir -p "$(dirname "$LOG")"
{
  echo "=== build-batch4-approved $(date -Is) HEAD=$(git -C $SRC log -1 --format=%H) ==="
  git -C "$SRC" status --short src/ include/ serve/ || true
  # the failed configure dir (CMakeCache.txt + CMakeFiles only) is removed; verified 332K empty
  rm -rf "$B"
  echo "--- configure ---"
  PATH=/opt/rocm-6.1.0/bin:$PATH cmake -S "$SRC" -B "$B" -G Ninja \
    -DSTRATA_HIP_GFX906=ON -DCMAKE_HIP_ARCHITECTURES=gfx906 \
    -DCMAKE_HIP_COMPILER=/opt/rocm-6.1.0/llvm/bin/clang++ \
    -DCMAKE_PREFIX_PATH=/opt/rocm-6.1.0 \
    -DSTRATA_ENABLE_DFLASH2=ON -DSTRATA_HAVE_DFLASH2=OFF \
    -DSTRATA_BUILD_TESTS=ON \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_HIP_FLAGS="--gcc-install-dir=/usr/lib/gcc/x86_64-linux-gnu/15 -isystem /opt/rocm-6.1.0/include" \
    -DFETCHCONTENT_SOURCE_DIR_STRATA_LLAMACPP=/mnt/srcds/Strata-wt-helper-ipc/build-906/_deps/strata_llamacpp-src \
    2>&1 | tail -15 || exit 1
  echo "--- ninja (j10) strata ---"
  PATH=/opt/rocm-6.1.0/bin:$PATH ninja -C "$B" -j10 strata 2>&1 | tail -30
  rc=${PIPESTATUS[0]}
  echo "--- done rc=$rc ---"
  ls -la "$B/strata" 2>/dev/null && sha256sum "$B/strata"
} 2>&1 | tee -a "$LOG"
