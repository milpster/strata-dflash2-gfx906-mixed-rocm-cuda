cuda-guard-sm86-build-2026-12-02
Guard binary native_moe_decode_parity rebuilt with CUDA arch sm_86 (3080 LAPTOP). New dir, existing sm_89 build untouched.

OUTCOME
build exit: 0 (warnings only, no errors)
sm_86 present: YES (cuobjdump shows exactly one embedded cubin: sm_86; no sm_89, no PTX)
source edit needed: NO (arch is overridable; -DCMAKE_CUDA_ARCHITECTURES=86 wins; no CMakeLists change)
binary path: /mnt/srcds/Strata/build-cast-native-cuda-86/native_moe_decode_parity (7.9M)
guard binary NOT executed (only cuobjdump inspected)

STEP 1 — existing-build arch handling
existing cache: /mnt/srcds/Strata/build-cast-native-cuda/CMakeCache.txt
  grep CUDA_ARCH -> CMAKE_CUDA_ARCHITECTURES:UNINITIALIZED=89   (sm_89 only -> why it cannot run on sm_86)
repo arch block: CMakeLists.txt lines 334-398
  line 335: if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES AND NOT DEFINED ENV{CUDAARCHS})
    -> default applied ONLY when arch not passed (else-branch defaults: DSV41 "86-real;89-real;120", otherwise 120)
    -> a passed -DCMAKE_CUDA_ARCHITECTURES bypasses the default; the comment states "-DCMAKE_CUDA_ARCHITECTURES and the CUDAARCHS environment variable win"
  arch is NOT hard-coded -> overridable -> no edit required.
guard target: CMakeLists.txt:1892 add_executable(native_moe_decode_parity src/kernels/native_moe_decode_parity.cpp)
  links strata_kernels + CUDA::cudart. The .cpp itself has no device code; the sm_86 ELF comes from the
  global arch applied to strata_kernels (.cu). Target sets no per-target CUDA_ARCHITECTURES override.

TOOLCHAIN
nvcc --version -> Cuda compilation tools, release 13.1, V13.1.115 (cuda_13.1.r13.1/compiler.37061995_0), built Dec 16 2025
cmake --version -> 4.2.1 ; ninja -> 1.11.1

STEP 2 — configure (exit 0, ~53s, fresh dir)
command:
  cmake -S . -B build-cast-native-cuda-86 -G Ninja -DSTRATA_ENABLE_CUDA=ON -DSTRATA_NATIVE_MOE_EXP=ON -DCMAKE_CUDA_ARCHITECTURES=86
confirm line: -- Strata: CUDA enabled, arch 86

STEP 3 — build (exit 0)
command: ninja -C build-cast-native-cuda-86 native_moe_decode_parity
log: /mnt/srcds/Strata/build-cast-native-cuda-86/guard-build.log
last lines:
  [61/62] Linking CXX static library libstrata_kernels.a
  [62/62] Linking CXX executable native_moe_decode_parity
warnings only (native_mmvq.cu #128-D unreachable-loop #pragma diagnostics). No errors.

STEP 4 — verify (cuobjdump --list-elf, no execution)
cuobjdump --list-elf build-cast-native-cuda-86/native_moe_decode_parity
  ELF file    1: native_moe_decode_parity.1.sm_86.cubin
unique arch tokens: sm_86
sm_86 verified present; guard cannot be executed here per constraints (no GPU run).

CONSTRAINTS HONORED
no GPU execution; cuobjdump only; :8009 untouched; existing build-cast-native-cuda untouched; new build dir;
no source-tree commit (no CMake edit required); nothing pushed.
