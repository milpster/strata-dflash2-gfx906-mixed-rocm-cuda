#!/bin/sh
# Standalone gfx906 HIP syntax/object check for the NemoChonk engine sources, ROCm 6.1.0 userspace with the
# mandatory gcc-15 pin. Same flags the nemochonk_core HIP target uses. Never links and never runs.
set -e
ROOT=/mnt/srcds/land-nemochonk/merge
ENG=$ROOT/engine
OUT=${OUT:-$ROOT/run/obj-superchunk}
mkdir -p "$OUT"
CXX=/opt/rocm-6.1.0/llvm/bin/clang++
INC="-I$ENG/src/nemochonk -I$ENG/include -I$ENG -I$ENG/src/quant"
HIPINC="-isystem /opt/rocm-6.1.0/include --gcc-install-dir=/usr/lib/gcc/x86_64-linux-gnu/15"
DEFS="-DSTRATA_USE_HIP=1 -D__HIP_PLATFORM_AMD__=1 -DSTRATA_VERSION=\"0.1.57\""
FLAGS="-O1 -std=c++20 --offload-arch=gfx906 -Wall -Wextra -Werror=return-type"
FORCE="-include $ENG/include/strata/hip_compat/cuda_runtime.h"
for f in "$@"; do
  base=$(basename "$f")
  echo "== $base"
  $CXX $DEFS $INC -isystem "$ENG/include/strata/hip_compat" -isystem /opt/rocm-6.1.0/include \
    --gcc-install-dir=/usr/lib/gcc/x86_64-linux-gnu/15 \
    $FLAGS $FORCE -x hip -c "$f" -o "$OUT/$base.o"
done
echo "== done"
