NemoChonk prompt GEMM rocBLAS tuning table (opt-in) - implementation record 2026-12-29

SCOPE
  engine/src/nemochonk/nc_kernels.cu          (+1 include, 6 guarded call sites)
  engine/src/nemochonk/nc_rocblas_tuning.hpp  (new, header-only, no CMake change)
  engine/src/nemochonk/nc_engine.cu untouched.

API FACT (source-checked, drives the design)
  Main engine: src/prefill/gemm.cu:536-565 try_rocblas_f16o -> rocblas_gemm_ex(... rocblas_gemm_algo_solution_index, sol, 0).
  NemoChonk:   plain cublasGemmEx, algo CUBLAS_GEMM_DEFAULT / _DEFAULT_TENSOR_OP.
  On AMD the shim maps cublasGemmEx -> hipblasGemmEx (engine/include/strata/hip_compat/cublas_v2.h:26,72).
  hipblasGemmAlgo_t holds one value, HIPBLAS_GEMM_DEFAULT = 160, doc "enumerator rocblas_gemm_algo_standard"
  (/opt/rocm-6.1.0/include/hipblas/hipblas.h:578-581) => cublasGemmEx cannot name a solution index on AMD.
  The index needs rocblas_gemm_ex with rocblas_gemm_algo_solution_index
  (/opt/rocm-6.1.0/include/rocblas/internal/rocblas-functions.h:16857-16859; enum rocblas-types.h:273-277).
  Therefore: a second rocBLAS call in front of the existing cublasGemmEx, which stays for every untuned shape.

ORACLE DEFECTS: ALL SEVEN FIXED
  B1 warm-up buffer: 4*64*64*2 bytes (three operands plus the 64x128 C region at ldc 128 = 4*64*64 halves),
     as src/prefill/gemm.cu:513. The old 3*64*64*2 under-allocated C by 8192 halves.
  B2 capture check is now the first statement in launch(): before getenv, before state(), before any handle,
     table load, hipMalloc or sync. A capture therefore keeps exactly the node it has today.
  B3 header carries the rocBLAS library: "STRATA_NC_ROCBLAS_TUNING_V1 <arch> <version> <library path>".
     The loader reads this process's own librocblas.so from /proc/self/maps (no dlfcn, no new link dep),
     weakly_canonical both sides, and refuses the whole file on mismatch or when the library cannot be named.
     /opt/rocm-6.1.0/lib and /home/srcds/rocm-gfx906-xnack/lib are therefore two different tables even at
     the same version string.
  B4 one std::mutex per device guards the table, the refusal cache and the handle's use; every tuned launch
     holds it. Header comment states the consequence: tuned launches on one device are serialised, which a
     shared rocBLAS handle requires.
  B5 the public declaration is inline, matching the definition.
  B6 handle and state live in a heap array created once and deliberately never freed, so no destructor runs
     after HIP teardown; documented in the header. Warm-up runs on the caller's stream via
     rocblas_set_stream and synchronises that stream (hipDeviceSynchronize only when the stream is null),
     not hipStreamSynchronize(nullptr).
  B7 all six call sites use braces; the orientation comment now states the product plainly (column-major call,
     transA transpose: C^T[N,M] = W[N,K] * A[K,M]; M, N are C's rows and columns, K the reduction length;
     rocBLAS receives m=N, n=M, k=K; row-major operands give lda = ldb = k, ldc = n).

DESIGN (unchanged by the fixes)
  Switch:  STRATA_NC_ROCBLAS_TUNING = file, or a directory holding <arch>-rocblas-<version>-nemochonk-v1.txt.
           Unset = off (default). Verbose: STRATA_NC_ROCBLAS_VERBOSE.
  Row:     <dtype> <m> <n> <k> <lda> <ldb> <ldc> <solution|default>
  dtype:   f32, bf16, bf16_f32, f16, f16_f32 (compute FP32 in all).
  Match:   EXACT key on all seven fields. No bucket, no nearest shape.
  default: record only, never launches.
  Refusal: writes nothing, the caller's cublasGemmEx runs in the same call; three refusals drop the key for
           the run (src/prefill/gemm.cu:568-580 rule).
  Device:  one table, handle, cache and mutex per device (kMaxDevices 32).

VALIDATION
  HIP gfx906 TU compile, documented flag set (gcc-15 pin, -isystem /opt/rocm-6.1.0/include, --offload-arch=gfx906):
    clang++ ... -Wall -Wextra -x hip -c engine/src/nemochonk/nc_kernels.cu -> exit 0, 694 KB object.
    No diagnostic from the new header; the warnings printed are pre-existing in nc_kernels.cu
    (unused nodiscard results, two sign-compare, one unused static function).
  CUDA: nvcc -arch=sm_80 -c nc_kernels.cu -> exit 0, 1.5 MB object. Non-HIP builds compile launch() to false.
  Symbols (llvm-nm -u of the object): rocblas_create_handle, rocblas_destroy_handle, rocblas_gemm_ex,
    rocblas_get_version_string, rocblas_set_stream. All exported (nm -D, T) by both
    /opt/rocm-6.1.0/lib/librocblas.so.4 and /home/srcds/rocm-gfx906-xnack/lib/librocblas.so.4 -> no new library.
  NOT RUN: no engine boot, no GPU execution, no measurement. Output parity of a tuned launch against the
    default pick is unmeasured; a solution with a different split-K order may differ in the last bits.
  NOT RUN: /mnt/srcds/land-nemochonk/build-nemochonk-standalone-hip-wiring-rocm61 still fails pre-existing on
    nc_dflash2_checkpoint.cu picking /usr/include/hip (ROCm 7.1) - a build-dir config gap, not this change.

ORACLE GATES BEFORE ANY SPEED CLAIM (accepted, none of them met yet)
  1. table generated on this box, gfx906 + ROCm 6.1.0 + the xnack rocblas; no table shipped in the repo
  2. parser / refusal / match unit test
  3. output parity per tuned key against the default pick
  4. rule 55 same-config sha reproducibility on warm runs
  5. operator sign-off before it could ever become the default
  Also mandatory before the first table or measurement: extend tools/hip/tune_rocblas.cpp, which today emits
  f16o rows only, with a dtype/stride option for this format. Landing the inert default-off header does not
  need it.

STATUS
  Default off, no table in the repo, nothing staged or committed; held for Oracle re-review.
