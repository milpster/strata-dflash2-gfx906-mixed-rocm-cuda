# NemoChonk Q8_0 dense linear rocBLAS tuning hook - 2026-12-29

Scope: engine/src/nemochonk/nc_kquant_kernels.cu only, branch nemochonk-merge, base HEAD 978ef768ae.
No boot, no prod 8009 contact, no parity measurement, nothing staged or committed (awaits Oracle).

## Problem

The committed opt-in header engine/src/nemochonk/nc_rocblas_tuning.hpp (default off, env
STRATA_NC_ROCBLAS_TUNING unset) was called only from nc_bf16_linear / nc_bf16_linear_f32 in
nc_kernels.cu. On gfx906 the dense Q8_0 linears (KQ_lin=393) do not reach those: they take
nc_kquant_linear / nc_kquant_linear_f32 in nc_kquant_kernels.cu, which called cublasGemmEx directly.
Every one of those GEMMs therefore ran the untuned path on gfx906.

## What was added

Include of the header, and the committed pattern wrapped around every cublasGemmEx in the file:

  if (!nc_tuning::launch(nc_tuning::DType::<dtype>, <W>, <A>, <C>, M, N, K, K, K, N, stream)) {
      cublasGemmEx(...unchanged...);
  }

M, N, K are the call site's own M (rows of C), N (columns of C) and K (reduction), exactly the names
nc_kernels.cu passes, with lda=ldb=K and ldc=N. The header then swaps to rocBLAS (m=N, n=M, k=K) on
the 16-byte aligned column-major transposed product W^T A -> C^T, FP32 compute, beta 0. This is the
same product each cublasGemmEx computes (all sites are CUBLAS_OP_T/CUBLAS_OP_N, row-major W[N,K],
A[M,K], C[M,N], alpha 1, beta 0), so no site needed a translation of its operand roles.

## Sites hooked (file:line at base 978ef768ae)

Line numbers are the base-file lines; after the edit each cublasGemmEx moved down 2 to 8 lines.

  base   function                 branch                       dtype row    operands (W, A, C)
  1473   nc_kquant_linear         F16 weights, fp32 prefill    f32          w_f32, a_f32, c_f32
  1482   nc_kquant_linear         F16 weights, f16 path        f16          W.raw, a_f16, c_f16
  1503   nc_kquant_linear         F32 weights                  f32          W.raw, a_f32, c_f32
  1549   nc_kquant_linear         qtype dequant, bf16 tc       bf16         deq_scratch, A, C
  1558   nc_kquant_linear         qtype dequant, fp32 prefill  f32          w_f32, a_f32, c_f32
  1568   nc_kquant_linear         qtype dequant, f16 path      f16          w_f16, a_f16, c_f16
  1603   nc_kquant_linear_f32     F16 weights, fp32 prefill    f32          w_f32, a_f32, C
  1610   nc_kquant_linear_f32     F16 weights, f16 path        f16_f32      W.raw, a_f16, C
  1629   nc_kquant_linear_f32     F32 weights                  f32          W.raw, a_f32, C
  1674   nc_kquant_linear_f32     qtype dequant, bf16 tc       bf16_f32     deq_scratch, A, C
  1682   nc_kquant_linear_f32     qtype dequant, fp32 prefill  f32          w_f32, a_f32, C
  1690   nc_kquant_linear_f32     qtype dequant, f16 path      f16_f32      w_f16, a_f16, C

12 cublasGemmEx calls in the file, 12 guarded. No unguarded call remains.

## Dtype mapping rule used

DType was read off the storage types the cublasGemmEx is given, not off the function name:
CUDA_R_16BF operands + CUDA_R_16BF out -> bf16; CUDA_R_16BF operands + CUDA_R_32F out -> bf16_f32;
CUDA_R_16F operands + CUDA_R_16F out -> f16; CUDA_R_16F operands + CUDA_R_32F out -> f16_f32;
CUDA_R_32F operands + CUDA_R_32F out -> f32. All 12 sites compute in CUBLAS_COMPUTE_32F, which is the
only compute type the table expresses (FP32 in every row).

On gfx906 (no bf16 tensor cores) the live paths are the f32 and f16 rows; the bf16 rows are the same
product on other hardware and were hooked for consistency, they cost nothing when unused.

## Sites not hooked, and why

None were skipped for being unmappable. The file holds no batched, strided-batched, cublasSgemm or
non-transposed GEMM call: grep for cublasSgemm, cublasGemmStridedBatched, cublasGemmBatched and
cublasGemm returns nothing. The MoE entry points nc_kquant_experts_gpu_batched and
nc_kquant_experts_gpu_grouped use the DP4A/MMQ kernels, not cublasGemmEx, so they are outside this
table by construction. The small-M paths (M <= 6 dense GEMV, M <= 8 nc_bf16_linear GEMV) never reach
a GEMM and stay untouched.

## Default-off behaviour

Unchanged. With STRATA_NC_ROCBLAS_TUNING unset, nc_tuning::launch returns false on its first check
(std::getenv == nullptr) before any handle, table or device query is touched, so every call is the
same cublasGemmEx with the same operands, arguments and stream, still inside braces at the same
sequence point. No new allocation, no new synchronisation, no new stream capture interaction.

## Compile results

Standalone gfx906 HIP, the pattern used by earlier lanes:

  /opt/rocm-6.1.0/llvm/bin/clang++ -x hip --offload-arch=gfx906 -std=c++20 -O1 -w \
    -DSTRATA_USE_HIP=1 -DSTRATA_WMMA_GFX11=1 -I engine/include/strata/hip_compat \
    -I engine/src/nemochonk -I engine/include -I engine -I . -I engine/src/quant \
    -isystem /opt/rocm-6.1.0/include --gcc-install-dir=/usr/lib/gcc/x86_64-linux-gnu/15 \
    -include engine/include/strata/hip_compat/cuda_runtime.h \
    -c engine/src/nemochonk/nc_kquant_kernels.cu -o run/nc_kquant_hooked.o

  exit 0, no output. 1073328 bytes (baseline before the edit: 1014328 bytes, exit 0).

CUDA standalone with the project's own flags (engine/../out/nc_hip_fix_20261224/build_cuda_config/build.ninja,
compute_90 only to keep it short): exit 0, no output, 2.7M object, 0 undefined rocblas symbols.

Warnings, -w dropped, relative to the unmodified HEAD file compiled the same way:

  warnings after the edit: 8
  warnings at HEAD:        8
  same text both:          ignoring return value of function declared with 'nodiscard' attribute [-Wunused-result]

So the edit adds no warning. The 8 are pre-existing and belong to the plain cublasGemmEx sites that
never checked a return value; the guarded form keeps those calls, and their existing nc_check_cublas
where present, exactly as they were. Turning those into checked calls is a behaviour change and was
not made here.

Symbol check on the HIP object: nc_tuning defined locally (15 symbols, inlined per TU), undefined
rocblas_create_handle, rocblas_gemm_ex, rocblas_get_version_string, rocblas_set_stream and
hipStreamIsCapturing. That means any HIP target that archives this file must link rocBLAS. main
engine already does, because nc_kernels.cu's launcher carries the same imports and the main engine
links rocBLAS at src/prefill/gemm.cu. One NemoChonk test target, nc_unit_test, currently links only
cudart/cublas/cublasLt/culibos; whether a HIP build of that test target now needs -lrocblas is a build
system question outside this file's write scope and is flagged for Oracle.

## Not run

No boot, no engine start, no request served, no prod 8009 contact, no rocBLAS tuning table produced
or consumed, no tuned-vs-default parity or timing measurement, no full project build or link. Only the
two standalone compiles above. Nothing staged, nothing committed.
