// tests/core/cuda_runtime.h - minimal CUDA runtime declarations for CPU-only tests.
//
// pin_budget.hpp includes <cuda_runtime.h> unconditionally.  This shim provides
// just enough of the CUDA API surface that the header parses under a plain host
// compiler with no GPU SDK/runtime present.  It is used by the native_mlock_test
// and native_mlock_nonlinux_probe targets, and by the five CPU conversation test
// targets (conversation_file_test, conversation_file_v2_test,
// conversation_stream_state_test, session_save_reclaim_test,
// conversation_disk_cache_test): src/core/conversation_copy.hpp includes
// <cuda_runtime.h> unconditionally too (7799b8cd39, 2026-10-09), and
// src/core/conversation_file.cpp calls the runtime directly at ~25 sites
// (2998f9be26, 2026-11-28, the CPU-path onset).  Production builds use the real
// ROCm/CUDA headers via include/strata/platform/hip_compat.
//
// SHADOWING GUARD (2026-12-06, build-906): several test targets (dflash_head_bf16_test,
// dflash_tap_collect_test, dflash_load_test) keep tests/core on their -I path for
// gguf_fixture.hpp while also using the GPU runtime, whose hip_compat shim dir rides the
// -isystem path (CMakeLists.txt:311-313, CUDA::cudart INTERFACE).  A quoted or angle
// #include <cuda_runtime.h> searches -I dirs BEFORE -isystem dirs, so the CPU stub below
// shadowed the hip_compat shim: cudaStream_t/cudaEvent_t/cudaGetDeviceCount/cudaMalloc were
// undeclared while cudaSuccess/cudaFreeHost resolved - 24 hard errors on every dflash test
// leg that compiled src/core/dflash.cpp (evidence: build-906/ninja-r4c-full-keepgoing.log).
// Under a HIP build (__HIP_PLATFORM_AMD__ is defined by CUDA::cudart, so only GPU-runtime
// TUs take this branch) forward to the full shim instead of stubbing.  native_mlock_test
// and the nonlinux probes do not link the runtime, never see the macro, and keep the stub.
// The five CPU conversation targets are host-only and never define it either.
#pragma once

#if defined(__HIP_PLATFORM_AMD__)
#include "strata/platform/hip_compat/strata_hip.h"
#else

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

typedef int cudaError_t;
typedef int cudaMemcpyKind;

#define cudaSuccess 0
#define cudaErrorMemoryAllocation 2
#define cudaHostAllocPortable 1
#define cudaHostRegisterPortable 1
#define cudaStreamNonBlocking 1
#define cudaEventDisableTiming 2
#define cudaMemcpyDefault 4

// The stream and event handles are distinct opaque pointers so a stream cannot be
// handed to an event parameter (the real runtime keeps them apart too).
struct strata_cuda_stream_stub { int unused; };
struct strata_cuda_event_stub { int unused; };
typedef struct strata_cuda_stream_stub* cudaStream_t;
typedef struct strata_cuda_event_stub* cudaEvent_t;

static inline cudaError_t cudaHostAlloc(void** ptr, size_t size, unsigned int flags) {
    (void)ptr; (void)size; (void)flags;
    return cudaSuccess;
}
static inline cudaError_t cudaFreeHost(void* ptr) {
    (void)ptr;
    return cudaSuccess;
}
static inline cudaError_t cudaHostRegister(void* ptr, size_t size, unsigned int flags) {
    (void)ptr; (void)size; (void)flags;
    return cudaSuccess;
}
static inline cudaError_t cudaHostUnregister(void* ptr) {
    (void)ptr;
    return cudaSuccess;
}
static inline cudaError_t cudaGetLastError() {
    return cudaSuccess;
}

// There is no device in a CPU test: one device (0), and a copy is a host memcpy.
// The handles are allocated so a created handle is never null (the caller treats
// null as "not created yet").
static inline cudaError_t cudaGetDevice(int* device) {
    if (device != nullptr) *device = 0;
    return cudaSuccess;
}
static inline cudaError_t cudaSetDevice(int device) {
    (void)device;
    return cudaSuccess;
}
static inline cudaError_t cudaMemGetInfo(size_t* free_bytes, size_t* total_bytes) {
    // No device memory on a CPU-only build; unreferenced by the current TUs but
    // kept for the ruling's symbol list.
    if (free_bytes != nullptr) *free_bytes = 0;
    if (total_bytes != nullptr) *total_bytes = 0;
    return cudaSuccess;
}
static inline cudaError_t cudaStreamCreateWithFlags(cudaStream_t* stream, unsigned int flags) {
    (void)flags;
    if (stream == nullptr) return cudaErrorMemoryAllocation;
    *stream = (cudaStream_t) std::malloc(sizeof(struct strata_cuda_stream_stub));
    return *stream != nullptr ? cudaSuccess : cudaErrorMemoryAllocation;
}
static inline cudaError_t cudaStreamSynchronize(cudaStream_t stream) {
    (void)stream;
    return cudaSuccess;
}
static inline cudaError_t cudaMemcpyAsync(void* dst, const void* src, size_t count,
                                          cudaMemcpyKind kind, cudaStream_t stream) {
    (void)kind; (void)stream;
    if (count != 0) std::memcpy(dst, src, count);
    return cudaSuccess;
}
static inline cudaError_t cudaEventCreateWithFlags(cudaEvent_t* event, unsigned int flags) {
    (void)flags;
    if (event == nullptr) return cudaErrorMemoryAllocation;
    *event = (cudaEvent_t) std::malloc(sizeof(struct strata_cuda_event_stub));
    return *event != nullptr ? cudaSuccess : cudaErrorMemoryAllocation;
}
static inline cudaError_t cudaEventRecord(cudaEvent_t event, cudaStream_t stream) {
    (void)event; (void)stream;
    return cudaSuccess;
}
static inline cudaError_t cudaEventSynchronize(cudaEvent_t event) {
    (void)event;
    return cudaSuccess;
}
static inline cudaError_t cudaEventDestroy(cudaEvent_t event) {
    std::free(event);
    return cudaSuccess;
}
static inline cudaError_t cudaStreamWaitEvent(cudaStream_t stream, cudaEvent_t event,
                                              unsigned int flags) {
    (void)stream; (void)event; (void)flags;
    return cudaSuccess;
}

#endif
