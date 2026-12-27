#!/bin/sh
set -u
cd /mnt/srcds/land-nemochonk/merge
D=out/final_offline_verify_20261224/mapped_alias_build
mkdir -p "$D"
HIPCOMPAT=engine/include/strata/hip_compat
INC="-I engine/include -I engine/src -I engine -I . -I $HIPCOMPAT -isystem /opt/rocm-6.1.0/include"
/opt/rocm-6.1.0/llvm/bin/clang++ -x hip --offload-arch=gfx906 -std=c++17 -O2 -DSTRATA_USE_HIP=1 $INC --gcc-install-dir=/usr/lib/gcc/x86_64-linux-gnu/15 -include "$HIPCOMPAT/cuda_runtime.h" engine/tests/hip/mapped_alias.cpp engine/src/kernels/cuda/elementwise.cu -L/opt/rocm-6.1.0/lib -lamdhip64 -lpthread -ldl -o "$D/hip_mapped_alias" > "$D/build.log" 2>&1
echo "build exit=$? errors=$(grep -c 'error:' "$D/build.log") warnings=$(grep -c 'warning:' "$D/build.log")"
