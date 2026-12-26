// engine/src/nemochonk/nc_dflash2_hproj_device.cu
// CUDA/HIP selector hidden-projection launcher compiled into nemochonk_core. Not
// called by the engine runtime and owning no allocation: validates with the
// approved host plan, then issues one M=15 BF16 nc_linear call with null scratch.
#include "nc_dflash2_hproj_device.cuh"

#include <cstddef>

namespace strata::nemochonk {

bool nc_dflash2_hproj_project_bf16(
    cublasHandle_t handle,
    const Dflash2Config& cfg,
    const __nv_bfloat16* input,
    uint64_t input_bytes,
    __nv_bfloat16* output,
    uint64_t output_bytes,
    const NcLinearWeight& weight,
    const void* weight_slab,
    uint64_t weight_slab_bytes,
    cudaStream_t stream,
    std::string* err) {
    if (handle == nullptr) {
        if (err) *err = "hproj launch: cublas handle is null";
        return false;
    }
    Dflash2HprojWeightActuals weight_actuals;
    weight_actuals.slab = weight_slab;
    weight_actuals.slab_bytes = weight_slab_bytes;
    weight_actuals.bf16 = weight.bf16;
    weight_actuals.rows = weight.N;
    weight_actuals.cols = weight.K;
    weight_actuals.qtype = weight.qtype;
    weight_actuals.is_fp8 = weight.is_fp8;
    Dflash2HprojBufferActuals buffers;
    buffers.input = input;
    buffers.input_bytes = input_bytes;
    buffers.output = output;
    buffers.output_bytes = output_bytes;
    buffers.scratch = nullptr;
    buffers.scratch_elems = 0;
    Dflash2HprojLaunchArgs args;
    std::string validation_err;
    if (!dflash2_hproj_launch_args(cfg, weight_actuals, buffers, args, validation_err)) {
        if (err) *err = validation_err;
        return false;
    }
    const __nv_bfloat16* a = reinterpret_cast<const __nv_bfloat16*>(args.a);
    __nv_bfloat16* c = reinterpret_cast<__nv_bfloat16*>(args.c);
    nc_linear(handle, a, weight, c, args.m, nullptr, stream, nullptr, nullptr, 0);
    return true;
}

} // namespace strata::nemochonk
