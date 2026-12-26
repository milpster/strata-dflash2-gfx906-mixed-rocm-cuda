// engine/src/nemochonk/nc_dflash2_head_device.cuh
//
// Bounded CUDA/HIP DFlash2 full-head projection wrapper compiled into
// nemochonk_core. Projects 15 draft rows from activation row 1 to logits
// row 0 in contiguous 6+6+3 chunks using the approved
// nc_dflash2_head_plan.hpp and nc_linear M<=6 paths.
//
// Validation is shared with the CUDA-free wrapper header and runs before any
// launch: plan/head contract, actual head storage/scales/geometry, actual
// activation/logits bases, declared byte capacities, effective chunk and
// per-row 16-byte alignment, K-quant activation scratch, and pairwise
// disjointness of the accessed activation, logits, scratch, head storage and
// FP8 scale ranges. Only those accessed ranges are checked; allocator slack,
// unused capacity and any other aliasing outside them remain caller
// preconditions. No engine runtime calls or allocations; no
// hproj/shortlist/tree handling. The caller owns stream, buffers, scratch and
// head storage; all buffers must remain valid for the stream until completion.
// Input activation rows are contiguous row-major [row, K] and logits rows are
// contiguous row-major [row, N], with strides K and N.
//
// nc_linear returns void and the validated M<=6 paths launch asynchronous GEMV
// kernels (K-quant also launches activation quantization into activation_scratch).
// A true return means validation passed and every chunk call to nc_linear was
// invoked; it does not prove any launch was accepted, ran, or succeeded, and
// this wrapper does not synchronize or call cudaGetLastError/hipGetLastError.
// nc_linear has no error return, so asynchronous launch/execution failures are
// not detectable here and must be checked by the caller at the stream boundary.
// Invalid arguments return false before any launch (and before any output is
// written by this wrapper).
#pragma once

#include "strata/nemochonk/nc_dflash2_head_wrapper.hpp"
#include "nc_kernels.cuh"

#include <cuda_runtime.h>

#include <cstdint>
#include <string>

namespace strata::nemochonk {

bool nc_dflash2_head_project_bf16(
    cublasHandle_t handle,
    const Dflash2Config& cfg,
    const Dflash2TargetBindFacts& facts,
    const Dflash2HeadPlanOptions& opts,
    const __nv_bfloat16* activation,
    uint64_t activation_bytes,
    __nv_bfloat16* logits,
    uint64_t logits_bytes,
    const NcLinearWeight& head,
    uint8_t* activation_scratch,
    uint64_t activation_scratch_bytes,
    cudaStream_t stream,
    std::string* err = nullptr);

} // namespace strata::nemochonk
