#!/usr/bin/env bash
# tune_down.sh - the rocBLAS lever probe (P2b/c A1): enumerate tuned solutions for the SERVED
# FP16 down shape (N=2560, K=640, ldy=2560) across the per-expert T buckets, on the free card.
# Deliverable only: the tuning table is recorded, NOT wired into prod (STRATA_ROCBLAS_TUNING is
# not set anywhere by this window).
set -euo pipefail
ROOT=/mnt/srcds/Strata
W=$ROOT/bench/fault-va/out/residual-separating-2026-11-28
BUILD=/mnt/srcds/Strata-wt-b5-20261128/build-906
export PATH=/opt/rocm-6.1.0/bin:$PATH
export LD_LIBRARY_PATH=/home/srcds/rocm-gfx906-xnack/lib:/opt/rocm-6.1.0/lib
export HSA_OVERRIDE_GFX_VERSION=9.0.6
export HIP_VISIBLE_DEVICES=0
OUT=$W/logs/tune-down-rocblas-20261128.txt
# the CMake target is not configured on this box (STRATA_ROCBLAS_AVAILABLE is off in this
# build tree), so the tool is compiled directly against the ROCm 6.1.0 headers + the xnack
# rocBLAS that the engine actually loads (2026-11-28):
#   /opt/rocm-6.1.0/bin/hipcc -std=c++17 --offload-arch=gfx906 -O2 \
#     --gcc-install-dir=/usr/lib/gcc/x86_64-linux-gnu/15 tools/hip/tune_rocblas.cpp \
#     -L/home/srcds/rocm-gfx906-xnack/lib -lrocblas -o "$BUILD/tune_rocblas"
[ -x "$BUILD/tune_rocblas" ] || { echo "missing $BUILD/tune_rocblas" >&2; exit 2; }
{
  echo "== tune_rocblas (served FP16 down shape) $(date -Is)"
  echo "== card: HIP_VISIBLE_DEVICES=0 (GPU[0], idle); LD_LIBRARY_PATH=$LD_LIBRARY_PATH"
  "$BUILD/tune_rocblas" \
    --case 128,2560,640,2560 \
    --case 256,2560,640,2560 \
    --case 512,2560,640,2560 \
    --case 1024,2560,640,2560 \
    --case 2048,2560,640,2560 \
    --case 4096,2560,640,2560 \
    --case 8192,2560,640,2560 \
    --case 16384,2560,640,2560 \
    --tuning-out "$W/logs/gfx906-rocblas-down-candidate.txt"
} 2>&1 | tee "$OUT"
