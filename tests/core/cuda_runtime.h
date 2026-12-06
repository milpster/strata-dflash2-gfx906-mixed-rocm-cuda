// tests/core/cuda_runtime_shim.h - minimal CUDA runtime declarations for CPU-only tests.
//
// pin_budget.hpp includes <cuda_runtime.h> unconditionally.  This shim provides
// just enough of the CUDA API surface that the header parses under a plain host
// compiler with no GPU SDK/runtime present.  It is used ONLY by the
// native_mlock_test and native_mlock_nonlinux_probe targets; production builds
// use the real ROCm/CUDA headers via include/strata/platform/hip_compat.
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
#pragma once

#if defined(__HIP_PLATFORM_AMD__)
#include "strata/platform/hip_compat/strata_hip.h"
#else

#include <cstddef>
#include <cstdint>

typedef int cudaError_t;

#define cudaSuccess 0
#define cudaErrorMemoryAllocation 2
#define cudaHostAllocPortable 1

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

#endif
