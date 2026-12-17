#pragma once
#include <hipblas/hipblas.h>
#include <hipblas/hipblas-version.h>

#if hipblasVersionMajor == 0
// Ubuntu's hipBLAS 0.54 has no workspace API or compute-type enum. Use its
// underlying rocBLAS API directly, including ownership of the real handle,
// so the engine's explicit workspace contract is preserved.
#include <rocblas/rocblas.h>
#define CUBLAS_COMPUTE_32F rocblas_datatype_f32_r
#define CUBLAS_DEFAULT_MATH 0
#define CUBLAS_GEMM_DEFAULT rocblas_gemm_algo_standard
#define CUBLAS_OP_N rocblas_operation_none
#define CUBLAS_OP_T rocblas_operation_transpose
#define CUBLAS_STATUS_SUCCESS rocblas_status_success
#define CUDA_R_16BF rocblas_datatype_bf16_r
#define CUDA_R_16F rocblas_datatype_f16_r
#define CUDA_R_32F rocblas_datatype_f32_r
#define cublasCreate rocblas_create_handle
#define cublasDestroy rocblas_destroy_handle
#define cublasHandle_t rocblas_handle
#define cublasSetStream rocblas_set_stream
#define cublasSetWorkspace rocblas_set_workspace
#define cublasStatus_t rocblas_status

inline rocblas_status cublasSetMathMode(rocblas_handle h, int mode) {
    // This API has only its default arithmetic; GEMM below explicitly selects
    // FP32 accumulation. Reject any request for a different math mode.
    if (!h) return rocblas_status_invalid_handle;
    return mode == CUBLAS_DEFAULT_MATH ? rocblas_status_success : rocblas_status_invalid_value;
}
// STRATA_PREFILL_ATOMICS: hipBLAS 0.54 has no usable atomics API here - rocblas_set_atomics_mode is deprecated
// (ROCBLAS_DEPRECATED_MSG, rocblas-auxiliary.h:85-88), so a STRATA_WERROR build would reject it.  It reports
// NOT_IMPLEMENTED, never success: a silent success would make the engine log print "the pin took" when nothing
// was pinned (oracle F2).  note() then reports it honestly and the library default (atomics allowed) stands.
#define CUBLAS_ATOMICS_NOT_ALLOWED 0
#define cublasSetAtomicsMode(handle, mode) rocblas_status_not_implemented
inline rocblas_status cublasGemmEx(rocblas_handle h, rocblas_operation trans_a,
    rocblas_operation trans_b, int m, int n, int k, const void* alpha,
    const void* a, rocblas_datatype a_type, int lda,
    const void* b, rocblas_datatype b_type, int ldb, const void* beta,
    void* c, rocblas_datatype c_type, int ldc,
    rocblas_datatype compute_type, rocblas_gemm_algo algo) {
    return rocblas_gemm_ex(h, trans_a, trans_b, m, n, k, alpha,
        a, a_type, lda, b, b_type, ldb, beta, c, c_type, ldc,
        c, c_type, ldc, compute_type, algo, 0, 0);
}
#else
#define CUBLAS_COMPUTE_32F HIPBLAS_COMPUTE_32F
#define CUBLAS_DEFAULT_MATH HIPBLAS_DEFAULT_MATH
#define CUBLAS_GEMM_DEFAULT HIPBLAS_GEMM_DEFAULT
#define CUBLAS_OP_N HIPBLAS_OP_N
#define CUBLAS_OP_T HIPBLAS_OP_T
#define CUBLAS_STATUS_SUCCESS HIPBLAS_STATUS_SUCCESS
#define CUDA_R_16BF HIP_R_16BF
#define CUDA_R_16F HIP_R_16F
#define CUDA_R_32F HIP_R_32F
#define cublasCreate hipblasCreate
#define cublasDestroy hipblasDestroy
#define cublasGemmEx hipblasGemmEx
#define cublasSgemm hipblasSgemm                              // the Qwen3.6 engine's FP32 prompt products
#define cublasSgemmStridedBatched hipblasSgemmStridedBatched
#define cublasGemmStridedBatchedEx hipblasGemmStridedBatchedEx    // (the Qwen3.6 prompt attention, FP16)
#define cublasHandle_t hipblasHandle_t
#define cublasSetMathMode hipblasSetMathMode
#define cublasSetStream hipblasSetStream
#define cublasSetWorkspace hipblasSetWorkspace
#define cublasStatus_t hipblasStatus_t
// STRATA_PREFILL_ATOMICS: hipBLAS >= 1 (2.1 on the ROCm 6.1.0 box) has the atomics API; forward it.  The mode
// reaches the rocBLAS handle hipBLAS holds (libhipblas.so's hipblasSetAtomicsMode calls rocblas_set_atomics_mode
// directly), so the pin applies to the GEMMs actually run.
#define CUBLAS_ATOMICS_NOT_ALLOWED HIPBLAS_ATOMICS_NOT_ALLOWED
#define cublasSetAtomicsMode hipblasSetAtomicsMode
#endif
