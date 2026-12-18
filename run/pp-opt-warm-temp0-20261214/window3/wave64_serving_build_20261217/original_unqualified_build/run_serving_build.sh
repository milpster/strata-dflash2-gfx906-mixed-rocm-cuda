set -euo pipefail
S=/mnt/srcds/Strata/build-3f-wave64-serving
SRC=$S/source
BLD=$S/build
LLAMA=/mnt/srcds/Strata/third_party/llama.cpp
CMAKE=/home/srcds/.pyenv/versions/3.11.9/lib/python3.11/site-packages/cmake/data/bin/cmake
NINJA=/home/srcds/.pyenv/versions/3.11.9/bin/ninja
test ! -e "$BLD"
test ! -e /dev/kfd
test ! -e /dev/dri
test ! -e /dev/nvidia0
printf "Sandbox: private network namespace; GPU device nodes absent.\n"
set +e
"$CMAKE" -S "$SRC" -B "$BLD" -G Ninja \
  -DCMAKE_MAKE_PROGRAM="$NINJA" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER=/usr/bin/cc \
  -DCMAKE_CXX_COMPILER=/usr/bin/c++ \
  -DCMAKE_EXPORT_COMPILE_COMMANDS=ON \
  -DCMAKE_PREFIX_PATH=/opt/rocm-6.1.0 \
  -DSTRATA_ENABLE_CUDA=ON \
  -DSTRATA_HIP_GFX906=ON \
  -DSTRATA_ENABLE_HIP=OFF \
  -DSTRATA_ENABLE_SYCL=OFF \
  -DCMAKE_HIP_ARCHITECTURES=gfx906 \
  -DCMAKE_HIP_COMPILER=/opt/rocm-6.1.0/llvm/bin/clang++ \
  -DCMAKE_HIP_FLAGS="--gcc-install-dir=/usr/lib/gcc/x86_64-linux-gnu/15 -isystem /opt/rocm-6.1.0/include" \
  -Dhip_DIR=/opt/rocm-6.1.0/lib/cmake/hip \
  -Dhipblas_DIR=/opt/rocm-6.1.0/lib/cmake/hipblas \
  -Drocblas_DIR=/opt/rocm-6.1.0/lib/cmake/rocblas \
  -DSTRATA_ENABLE_DFLASH2=ON \
  -DSTRATA_HAVE_DFLASH2=OFF \
  -DSTRATA_BUILD_TESTS=OFF \
  -DSTRATA_IQ_DEQUANT_GFX906_PAIRS=ON \
  -DSTRATA_BUILD_EXPERT_HELPER=OFF \
  -DSTRATA_BUILD_SPLIT=OFF \
  -DSTRATA_AMD_COMMUNITY_TUNING=ON \
  -DSTRATA_COLD_FILL_LEND_K=2 \
  -DSTRATA_NATIVE_EXPERTS=ON \
  -DSTRATA_NATIVE_MOE_EXP=OFF \
  -DSTRATA_MMQ_KQUANTS=ON \
  -DSTRATA_MMQ_TQ_OVERLAY=ON \
  -DSTRATA_MMQ_IQ3XXS_TILE_J=0 \
  -DSTRATA_MMQ_TAB=OFF \
  -DSTRATA_PREFILL_MMQ=OFF \
  -DSTRATA_Q6K_EXPERTS=ON \
  -DSTRATA_P2_DIAGNOSTICS=OFF \
  -DSTRATA_ORCA_Q4KS_MMQ=OFF \
  -DSTRATA_BUILD_DSV41=OFF \
  -DSTRATA_BUILD_CONVERSATION_TESTS=OFF \
  -DSTRATA_BUILD_RAM_POOL_TEST=OFF \
  -DSTRATA_PORTABLE=OFF \
  -DSTRATA_WERROR=OFF \
  -DSTRATA_WINDOW_MAX_T=auto \
  -DFETCHCONTENT_SOURCE_DIR_STRATA_LLAMACPP="$LLAMA" 2>&1 | tee "$S/configure.log"
pipeline=("${PIPESTATUS[@]}")
printf '%s\n' "${pipeline[0]}" > "$S/configure.exit"
printf 'configure exit: %s (tee exit: %s)\n' "${pipeline[@]}"
if (( pipeline[0] != 0 )); then exit "${pipeline[0]}"; fi
if (( pipeline[1] != 0 )); then exit "${pipeline[1]}"; fi
"$NINJA" -C "$BLD" -j2 strata 2>&1 | tee "$S/build.log"
pipeline=("${PIPESTATUS[@]}")
printf '%s\n' "${pipeline[0]}" > "$S/build.exit"
printf 'build exit: %s (tee exit: %s)\n' "${pipeline[@]}"
if (( pipeline[0] != 0 )); then exit "${pipeline[0]}"; fi
if (( pipeline[1] != 0 )); then exit "${pipeline[1]}"; fi
set -e
test -x "$BLD/strata"
test ! -e "$BLD/iq_parity"
test ! -e "$BLD/hip_q2_zero"
test ! -e "$BLD/strata-expert-helper"
sha256sum "$BLD/strata" > "$S/strata.sha256.txt"
stat -c '%s bytes %n' "$BLD/strata" > "$S/strata.size.txt"
