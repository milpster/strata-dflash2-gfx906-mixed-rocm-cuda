#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
source=../../../../tools/hip/tune_rocblas.cpp
check() { printf '%s  %s\n' "$1" "$2" | sha256sum -c >&2; }
check 0c363fdc1c72ce274e6925c592e39e5bb0c68af5e06d045f7e39d764bff102e7 "$source"
check 2689620a99fa1ceafe7e5acbeb9e628ba6e366f64b71210a45e56143b84c9aab /home/srcds/rocm-gfx906-xnack/lib/librocblas.so.4.1
check b1b098b501c38760b9b10255ab70ee1c86464e04a2efd85742996f1f649bfcd1 /opt/rocm-6.1.0/lib/libamdhip64.so.6
[[ ! -e selected_case_rocblas && ! -L selected_case_rocblas ]]
patch --silent --output=- "$source" selected_case_rocblas.patch |
  /opt/rocm-6.1.0/llvm/bin/clang++ --gcc-install-dir=/usr/lib/gcc/x86_64-linux-gnu/15 \
  -isystem /opt/rocm-6.1.0/include -D__HIP_PLATFORM_AMD__ -std=c++17 -O2 -x c++ - \
  -x none /home/srcds/rocm-gfx906-xnack/lib/librocblas.so.4.1 /opt/rocm-6.1.0/lib/libamdhip64.so.6 \
  -o selected_case_rocblas
readelf -d -- selected_case_rocblas
