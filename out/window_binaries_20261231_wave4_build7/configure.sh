#!/bin/sh
set -u
R=/mnt/srcds/land-nemochonk/merge
L=$R/out/window_binaries_20261231_wave4_build7
B=$L/standalone_gfx906_build
mkdir -p "$L"
export PATH=/opt/rocm-6.1.0/bin:$PATH
t0=$(date +%s)
taskset -c 0-7 nice -n 10 cmake -S "$R/engine/src/nemochonk" -B "$B" -G Ninja \
  -DNEMOCHONK_HIP=ON \
  -DSTRATA_HIP_GFX906=ON \
  -DCMAKE_HIP_ARCHITECTURES=gfx906 \
  -DCMAKE_HIP_COMPILER=/opt/rocm-6.1.0/llvm/bin/clang++ \
  -DCMAKE_PREFIX_PATH=/opt/rocm-6.1.0 \
  -DCMAKE_HIP_FLAGS="--gcc-install-dir=/usr/lib/gcc/x86_64-linux-gnu/15 -isystem /opt/rocm-6.1.0/include" \
  -DSTRATA_ENABLE_DFLASH2=ON -DSTRATA_HAVE_DFLASH2=OFF > "$L/configure.log" 2>&1
e=$?
t1=$(date +%s)
{
  echo "PASS_START=$(date -u +%Y%m%dT%H%M%SZ)"
  echo "HEAD=$(git -C "$R" rev-parse HEAD)"
  echo "CFG_EXIT=$e"
  echo "CFG_WALL_S=$((t1-t0))"
  echo "CONF_INVOCATION: cmake -S engine/src/nemochonk -B out/window_binaries_20261231_wave4_build7/standalone_gfx906_build -G Ninja -DNEMOCHONK_HIP=ON -DSTRATA_HIP_GFX906=ON -DCMAKE_HIP_ARCHITECTURES=gfx906 -DCMAKE_HIP_COMPILER=/opt/rocm-6.1.0/llvm/bin/clang++ -DCMAKE_PREFIX_PATH=/opt/rocm-6.1.0 -DCMAKE_HIP_FLAGS=--gcc-install-dir=/usr/lib/gcc/x86_64-linux-gnu/15 -isystem /opt/rocm-6.1.0/include -DSTRATA_ENABLE_DFLASH2=ON -DSTRATA_HAVE_DFLASH2=OFF (PATH=/opt/rocm-6.1.0/bin:$PATH, taskset -c 0-7 nice -n 10)"
  echo "TARGET_LINE=$(grep -h 'targets = gfx906' "$L/configure.log" | head -1)"
  echo "PASS_END=$(date -u +%Y%m%dT%H%M%SZ)"
} > "$L/configure.status"
exit $e
