#!/bin/bash
set -euo pipefail
D=/mnt/srcds/Strata/run/pp-opt-warm-temp0-20261214/window3/arm07_checked_diagnostic_probe_20261220
case "$1" in
  control) MODE=OFF ;;
  candidate) MODE=ON ;;
  *) exit 2 ;;
esac
ARM=$1
SRC=$D/work/src-diagnostic
BLD=$D/work/build-$ARM
CMAKE=/home/srcds/.pyenv/versions/3.11.9/lib/python3.11/site-packages/cmake/data/bin/cmake
NINJA=/home/srcds/.pyenv/versions/3.11.9/bin/ninja
LLAMA=/mnt/srcds/Strata/third_party/llama.cpp
PYTHON=/mnt/srcds/Strata/.venv/bin/python
if [[ "${2:-}" != isolated ]]; then
  test ! -e "$BLD"
  exec /usr/bin/bwrap --unshare-net --ro-bind / / --dev /dev --tmpfs /run --bind "$D" "$D" --chdir "$D" --setenv TMPDIR "$D/work/tmp" --setenv PYTHONDONTWRITEBYTECODE 1 --setenv PATH /opt/rocm-6.1.0/bin:/usr/bin:/bin -- /bin/bash "$D/build_diagnostics.sh" "$ARM" isolated
fi
set +e
"$CMAKE" -S "$SRC" -B "$BLD" -G Ninja \
  -DCMAKE_MAKE_PROGRAM="$NINJA" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_COMPILER=/usr/bin/c++ \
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
  -DSTRATA_BUILD_TESTS=ON \
  -DSTRATA_IQ_DEQUANT_GFX906_PAIRS="$MODE" \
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
  -DIQ_FIXTURE_PYTHON="$PYTHON" \
  -DFETCHCONTENT_SOURCE_DIR_STRATA_LLAMACPP="$LLAMA" \
  2>&1 | tee "$D/logs/configure-$ARM.log"
status=("${PIPESTATUS[@]}")
printf '%s
' "${status[0]}" > "$D/logs/configure-$ARM.exit"
(( status[0] == 0 )) || exit "${status[0]}"
(( status[1] == 0 )) || exit "${status[1]}"
"$NINJA" -C "$BLD" -j2 iq_parity hip_q2_zero 2>&1 | tee "$D/logs/build-$ARM.log"
status=("${PIPESTATUS[@]}")
printf '%s
' "${status[0]}" > "$D/logs/build-$ARM.exit"
(( status[0] == 0 )) || exit "${status[0]}"
(( status[1] == 0 )) || exit "${status[1]}"
set -e
test -x "$BLD/iq_parity"
test -x "$BLD/hip_q2_zero"
install -m 0755 "$BLD/iq_parity" "$BLD/hip_q2_zero" "$D/$ARM/"
sha256sum "$D/$ARM/iq_parity" "$D/$ARM/hip_q2_zero" | tee "$D/$ARM/SHA256SUMS"
stat -c '%s bytes %n' "$D/$ARM/iq_parity" "$D/$ARM/hip_q2_zero" | tee "$D/$ARM/SIZES.txt"
