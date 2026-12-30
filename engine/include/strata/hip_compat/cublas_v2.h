#pragma once
// mappings below use the HIPBLAS_V2 (hipDataType / hipblasComputeType_t) GEMM-Ex API
#ifndef HIPBLAS_V2
#define HIPBLAS_V2
#endif
#include <hipblas/hipblas.h>
#include <hipblas/hipblas-version.h>

#include <cstdlib>

// STRATA_NC_ATOMICS_PIN (default ON, operator decision 22.11): turns the rocBLAS atomic-operations mode off on every
// handle this tree creates, because rocBLAS does not guarantee identical results between runs while atomics are
// allowed. Unset, empty or any value other than a literal 0 leaves it on; only an explicit STRATA_NC_ATOMICS_PIN=0
// restores the backend's own default. Reachable from both the engine and the solution table, which is why it lives
// beside the shim both include rather than in either caller.
inline bool nc_atomics_pin_enabled() {
    static const bool on = []() {
        const char* e = std::getenv("STRATA_NC_ATOMICS_PIN");
        return !(e != nullptr && e[0] == '0' && e[1] == '\0');
    }();
    return on;
}

#if hipblasVersionMajor == 0
// Ubuntu's hipBLAS 0.54 has no workspace API or compute-type enum. Use its
// underlying rocBLAS API directly, including ownership of the real handle,
// so the engine's explicit workspace contract is preserved.
#include <rocblas/rocblas.h>
#define CUBLAS_COMPUTE_32F rocblas_datatype_f32_r
#define CUBLAS_DEFAULT_MATH 0
#define CUBLAS_GEMM_DEFAULT rocblas_gemm_algo_standard
#define CUBLAS_GEMM_DEFAULT_TENSOR_OP rocblas_gemm_algo_standard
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
// STRATA_NC_ATOMICS_PIN: the backend default is rocblas_atomics_allowed, and rocBLAS states that atomics make
// results differ between runs. Only the NOT_ALLOWED request is honoured; anything else keeps the default.
#define CUBLAS_ATOMICS_NOT_ALLOWED 0
inline rocblas_status cublasSetAtomicsMode(rocblas_handle h, int mode) {
    if (!h) return rocblas_status_invalid_handle;
    return mode == CUBLAS_ATOMICS_NOT_ALLOWED
        ? rocblas_set_atomics_mode(h, rocblas_atomics_not_allowed)
        : rocblas_status_invalid_value;
}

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
#define CUBLAS_COMPUTE_32F_FAST_TF32 HIPBLAS_COMPUTE_32F_FAST_TF32
#define cublasComputeType_t hipblasComputeType_t
#define cudaDataType_t hipDataType
#define CUBLAS_DEFAULT_MATH HIPBLAS_DEFAULT_MATH
#define CUBLAS_GEMM_DEFAULT HIPBLAS_GEMM_DEFAULT
#define CUBLAS_GEMM_DEFAULT_TENSOR_OP HIPBLAS_GEMM_DEFAULT  // no separate tensor-op algo on AMD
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
#define cublasSetAtomicsMode hipblasSetAtomicsMode
#define CUBLAS_ATOMICS_NOT_ALLOWED HIPBLAS_ATOMICS_NOT_ALLOWED
#define cublasSetStream hipblasSetStream
#define cublasStatus_t hipblasStatus_t
#if hipblasVersionMajor >= 3
#define cublasSetWorkspace hipblasSetWorkspace
#else
// hipBLAS 2.x has no workspace call of its own. hipblasCreate hands out the rocBLAS handle
// (it calls rocblas_create_handle), so forward the engine's explicit workspace there instead
// of dropping it.
#include <rocblas/rocblas.h>
inline hipblasStatus_t cublasSetWorkspace(hipblasHandle_t handle, void* addr, size_t bytes) {
    // The status translation reproduces hipBLAS 3.6's own: libhipblas.so.3.6's hipblasSetWorkspace
    // forwards to rocblas_set_workspace and looks the code up in a rocblas_status -> hipblasStatus_t
    // table (its .rodata at 0x335fc). So invalid_handle is NOT_INITIALIZED, as hipblasSetStream's own
    // null-handle test also returns, and every unmapped code is UNKNOWN.
    switch (rocblas_set_workspace(static_cast<rocblas_handle>(handle), addr, bytes)) {
    case rocblas_status_success: return HIPBLAS_STATUS_SUCCESS;
    case rocblas_status_invalid_handle: return HIPBLAS_STATUS_NOT_INITIALIZED;
    case rocblas_status_not_implemented: return HIPBLAS_STATUS_NOT_SUPPORTED;
    case rocblas_status_invalid_pointer:
    case rocblas_status_invalid_size:
    case rocblas_status_invalid_value: return HIPBLAS_STATUS_INVALID_VALUE;
    case rocblas_status_memory_error: return HIPBLAS_STATUS_ALLOC_FAILED;
    case rocblas_status_internal_error: return HIPBLAS_STATUS_INTERNAL_ERROR;
    case rocblas_status_size_increased:
    case rocblas_status_size_unchanged: return HIPBLAS_STATUS_SUCCESS;
    default: return HIPBLAS_STATUS_UNKNOWN;
    }
}
#endif
#endif
