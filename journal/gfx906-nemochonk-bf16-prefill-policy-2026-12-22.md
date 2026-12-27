gfx906 NemoChonk BF16/prefill fix + ROCm 6.1 hipblasGemmEx shim fix (2026-12-22)

A. gfx906 NemoChonk BF16/prefill policy (engine/src/nemochonk)
Confirmed static (no GPU run):
- nc_kernels.cu old nc_device_has_bf16_tc = sm>=80, nc_use_fp32_prefill = sm<70.
  HIP reports gfx906 as capability 9.0, mis-read as Ampere/Hopper class.
  4 raw branch sites (nc_bf16_linear, nc_bf16_linear_f32, nc_linear_fp8, nc_linear_f32_fp8)
  also compared current_device_sm() with 80/70.
- Prior art for gcnArchName classification: ncx/ncx_arch.hpp:133, pack/nemochonk_hw_policy.cpp:500.
- CORRECTION to explorer B1 "runtime abort": rocBLAS 6.1 /opt/rocm-6.1.0/lib/rocblas/library gfx906/BB+BS
  only has TensileLibrary_Type_BB/BS_*_fallback_gfx906-xnack-.hsaco (no tuned .co/.dat) -> likely slow
  software fallback, not proven abort (no GPU).
  rocBLAS 6.1 listing observed: gfx900/gfx906 tuned .co/.dat for HH and SS only (no tuned BB/BS);
  gfx902/gfx904 no separate library entries observed; gfx908/gfx90a/gfx942 have tuned BB/BS .co/.dat.

Changes (uncommitted shared tree /mnt/srcds/land-nemochonk/merge, branch nemochonk-merge):
- new engine/src/nemochonk/nc_arch_policy.cuh: pure host NcDeviceCaps + nc_classify_device(hip,major,minor,gcnArchName).
  CUDA path unchanged. HIP reclassifies gfx900/902/904/906 to bf16_tc=false, fp32_prefill=true; all other
  HIP archs keep historical sm rule; sm value unchanged.
- engine/src/nemochonk/nc_kernels.cu: per-device caps cache; predicates + 4 branch sites use caps.
  Probe failure caching fix: failed probe is NOT cached (returns fallback {} sm=80/bf16=true/fp32=false and
  retries next call), matching previous uncached-failure behavior; only successful probe caches.
  HIP cudaGetDeviceProperties failure also returns false (fallback {}, retry, not cached as sm fallback).
- engine/src/nemochonk/nc_mmproj.hpp: raw cc_major>=8 BF16-TC check replaced by nc_device_has_bf16_tc(cuda_dev_)
  (includes nc_kernels.cuh); gfx906/Vega20 now takes existing FP32 cublasGemmEx route, CUDA/other HIP unchanged.
- engine/src/nemochonk/nc_kernels.cuh: capability comment updated for HIP policy override.
- new engine/src/nemochonk/nc_arch_policy_test.cpp (24 checks).
- engine/src/nemochonk/CMakeLists.txt: adds nc_arch_policy_test executable + add_test.
- engine/src/nemochonk/hip/CMakeLists.txt: adds executable only; no enable_testing/add_test.
  CTest clarification: standalone hip CMake project is NOT CTest registered (ctest -N: Total Tests: 0 in
  both verify_gfx906/build_hip and build_hip_rocm61); engine/src/nemochonk/CMakeLists.txt is the registered path.
- untouched: pack/CMakeLists.txt, nc_engine.cu/hpp, nc_kquant_kernels.cu.

B. ROCm 6.1 hipblasGemmEx datatype mismatch (engine/include/strata/hip_compat/cublas_v2.h)
Cause: ROCm 6.1 hipBLAS 2.1 declares hipblasGemmEx with hipblasDatatype_t unless HIPBLAS_V2 is defined;
shim maps CUBLAS types to hipDataType/hipblasComputeType_t v2 API. ROCm 7.15 hipBLAS 3.6 has unconditional
v2 signatures and defines HIPBLAS_V2 itself at hipblas.h:26087-26088 (no conditionals on it).
Change: engine/include/strata/hip_compat/cublas_v2.h +4 lines before hipblas.h:
  #ifndef HIPBLAS_V2 / #define HIPBLAS_V2 / #endif  (+1 comment line).
Other shim copies:
- engine/include/strata/platform/hip_compat/cublas_v2.h and include/strata/platform/hip_compat/cublas_v2.h
  already define HIPBLAS_V2 (used by main STRATA_HIP_GFX906 build; no change).
- root include/strata/hip_compat/cublas_v2.h (wave32 cmake/hip_backend.cmake:94) lacks HIPBLAS_V2 and maps
  cublasSetWorkspace->hipblasSetWorkspace (absent in hipBLAS 2.1); left unchanged (outside named file).
  Observed root src/prefill/gemm.cu: ROCm 6.1 6 errors (3 hipblasGemmEx + 3 hipblasSetWorkspace), 7.15 0.

Consumers (syntax-only -x hip -fsyntax-only --offload-arch=gfx1100, engine HIP wave32 includes):
6.1 baseline -> 6.1 changed:
- nemochonk nc_kernels.cu 10->0, nc_kquant_kernels.cu 12->0, nc_engine.cu 4->0, nc_unit_test.cpp 4->0, nc_main.cpp 0->0
- ncx_vision.cu 6->0 (2 GemmEx + 4 GemmStridedBatchedEx), ncx_kernels.cu 0->0, ncx_main.cu 1->1 (hipblasSetWorkspace only)
- dit_gemm.cu 1->0, qwen3vl_te.cu 3->0, wan_vae.cu 1->0, gemm_bf16_parity.cu 1->0, pgemm_test.cu 0->0
- split/selftest.cu 2->1 (hipblasGemmEx fixed; __half_as_ushort pre-existing)
- q36_engine.cu 6->4 (2 GemmStridedBatchedEx fixed; 4 __ldg pre-existing)
- dense_gemm.cu 2->1 (GemmEx fixed; hipblasSetWorkspace pre-existing)
- prefill/gemm.cu 8->3 (5 GemmEx fixed; 3 hipblasSetWorkspace pre-existing)
- unchanged pre-existing non-hipblas failures: mat.cu 4->4 (CUBLAS_PEDANTIC_MATH/TF32_TENSOR_OP_MATH not
  mapped in shim, same on 7.15), vision_gguf.cu 1->1 (cub header missing), ep_dual_gpu.cu 3->3 (unrelated),
  split/prefill.cu 5->5 (4 __ldcv + missing cublasLt.h).
7.15 changed: all previously-clean files 0 errors (dense_gemm, gemm, ncx_main, ncx_vision, ncx_kernels,
  q36_engine, selftest, etc.); same pre-existing errors as above (mat.cu 4, vision_gguf 1, ep_dual_gpu 3,
  split/prefill 5). No new 7.15 errors.
Remaining ROCm 6.1 pre-existing gaps in same shim (not fixed, out of named scope):
- cublasSetWorkspace->hipblasSetWorkspace undefined in hipBLAS 2.1 (dense_gemm, prefill/gemm, ncx_main).
- CUBLAS_PEDANTIC_MATH / CUBLAS_TF32_TENSOR_OP_MATH unmapped (hy4flash_gguf/mat.cu).
- host CXX nc_unit_test.cpp compile with g++ 15.2 against 6.1 headers: duplicate 'inline' in
  amd_hip_bf16.h:136 (also present on baseline; nc_unit_test built with clang -x hip has 0 errors).

Verification commands/results (fresh):
- g++ (Ubuntu 15.2.0-16ubuntu1) 15.2.0 -std=c++17 -Wall -Wextra nc_arch_policy_test.cpp: 24 PASS, 0 failure.
- AMD clang 17.0.0 (roc-6.1.0) -std=c++20: 24 PASS, 0 failure.
- 5 nemochonk TU syntax-only, 6.1 + 7.15: all exit 0, 0 errors.
- gfx906 CMake build verify_gfx906/build_hip (ROCm 7.15, clang 23.0.0git): nemochonk_core + nc_unit_test +
  nc_arch_policy_test build exit 0 (incl. nc_mmproj.hpp consumers nc_engine.cu/nc_unit_test.cpp); test OK 0 failure.
- nc_mmproj.hpp change: 5 nemochonk TU syntax checks 6.1 + 7.15 all exit 0; no GPU runtime test possible.
- gfx906 CMake build verify_gfx906/build_hip_rocm61 (ROCm 6.1.0-82, hipBLAS 2.1.0, clang 17.0.0):
  configure flags CMAKE_HIP_COMPILER=/opt/rocm-6.1.0/llvm/bin/clang++,
  CMAKE_HIP_FLAGS='--gcc-install-dir=/usr/lib/gcc/x86_64-linux-gnu/13 --rocm-path=/opt/rocm-6.1.0 -isystem /opt/rocm-6.1.0/include';
  nemochonk_core + nc_arch_policy_test build exit 0 (previously 10 hipblasGemmEx errors; now fixed);
  nc_arch_policy_test runs OK 0 failure.
- Not verified: GPU runtime behavior, CUDA compile (hip_compat header not on CUDA include path; nvcc present
  but no CUDA build was run).
No staging/commit performed.
