// engine/src/nemochonk/nc_dflash2_head_device.cu
// CUDA/HIP full-head projection wrapper compiled into nemochonk_core. Not
// called by engine runtime yet; validates actual buffers and launches nc_linear
// per planned chunk.
#include "nc_dflash2_head_device.cuh"

#include <cstddef>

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
    std::string* err) {
    if (handle == nullptr) {
        if (err) *err = "head wrapper: cublas handle is null";
        return false;
    }
    Dflash2HeadWeightActuals weight;
    weight.bf16 = head.bf16;
    weight.raw = head.raw;
    weight.e8m0 = head.e8m0;
    weight.rows = head.N;
    weight.cols = head.K;
    weight.qtype = head.qtype;
    weight.is_fp8 = head.is_fp8;
    Dflash2HeadBufferActuals buffers;
    buffers.activation = activation;
    buffers.activation_bytes = activation_bytes;
    buffers.logits = logits;
    buffers.logits_bytes = logits_bytes;
    buffers.activation_scratch = activation_scratch;
    buffers.activation_scratch_bytes = activation_scratch_bytes;
    Dflash2HeadProjectionPlan plan;
    std::string validation_err;
    if (!dflash2_head_projection_validate(cfg, facts, opts, weight, buffers,
                                          plan, validation_err)) {
        if (err) *err = validation_err;
        return false;
    }
    for (int i = 0; i < plan.chunks; ++i) {
        const Dflash2HeadProjectionChunk& c = plan.chunk[i];
        const __nv_bfloat16* a_chunk = reinterpret_cast<const __nv_bfloat16*>(
            reinterpret_cast<const uint8_t*>(activation) +
            static_cast<std::size_t>(c.input_byte_offset));
        __nv_bfloat16* y_chunk = reinterpret_cast<__nv_bfloat16*>(
            reinterpret_cast<uint8_t*>(logits) +
            static_cast<std::size_t>(c.output_byte_offset));
        nc_linear(handle, a_chunk, head, y_chunk, c.rows, nullptr, stream,
                  nullptr, activation_scratch, 0);
    }
    return true;
}

} // namespace strata::nemochonk
