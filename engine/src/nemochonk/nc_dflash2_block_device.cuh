// engine/src/nemochonk/nc_dflash2_block_device.cuh
//
// Standalone CUDA/HIP one-layer DFlash2 draft block wrapper compiled into
// nemochonk_core. Not called by engine runtime. Runs the pinned encodeBlock
// layer sequence for opts.layer (0..4), rows=16, anchor and from:
//   attn_conv projection linear -> conv(side=0) -> qkv_fused linear -> prep ->
//   attend (writes attn directly when blocks==1) -> attend_merge when blocks>1
//   -> o_proj linear -> conv_add_norm(post_attention_layernorm) -> mlp_conv
//   projection linear -> conv(side=0) -> gate_up_fused linear -> swiglu ->
//   down_proj linear -> conv_add_norm(next_norm).
// next_norm is deterministic: layers[layer+1].input_layernorm when
// layer+1<5, else the global norm. Six dense BF16 nc_linear calls pass
// scratch=nullptr, A_act_img=nullptr, act_scratch=nullptr and scratch_elems=0.
// No bit-exact parity with pinned WMMA128 is claimed: CUDA sm_80+ uses BF16
// tensor cores, sm_70+ can use WMMA where its K/alignment conditions hold, and
// otherwise (including gfx906 HIP) each linear falls back to four 4-row GEMV
// launches (24 per layer). A null stream is accepted as the default stream and
// passed through unchanged; only a null cuBLAS handle is rejected here.
//
// Validation is shared with nc_dflash2_block_wrapper.hpp and runs once before
// the first launch. It validates only the selected layer's used weights plus
// the deterministic next_norm, not other layers, unused kv_fused, target views,
// head, embedding, taps or engine runtime state. On validation failure the
// output plan is untouched and zero kernels are launched. Once validation
// passes, every nc_linear and primitive launcher is requested asynchronously
// on ctx.stream; true means only that validation passed and the launches were
// requested, never that they ran or succeeded. There is no synchronization,
// error query, allocation, rollback or from/end mutation. Any post-validation
// failure can poison resid, x, xc, dyn, qkv, q, attn, pm/pl/po, y, gu, act and
// the selected ring slots; the caller owns stream-boundary error checks and
// must reset/rebuild rings and scratch before reuse. nc_check_cublas can abort
// on FP32-path cuBLAS errors; BF16 cuBLAS statuses are ignored and GEMV
// launches are unchecked. A launcher returning false after an earlier launch
// is an internal post-validation failure that also leaves partial state.
#pragma once

#include "strata/nemochonk/nc_dflash2_block_wrapper.hpp"
#include "nc_dflash2_checkpoint.hpp"
#include "nc_dflash2_draft_device.cuh"
#include "nc_kernels.cuh"

#include <cuda_runtime.h>

#include <cstdint>
#include <string>

namespace strata::nemochonk {

struct Dflash2BlockContext {
    const Dflash2Config* cfg = nullptr;
    const Dflash2DraftWeights* weights = nullptr;

    float* resid = nullptr;
    uint64_t resid_bytes = 0;
    __nv_bfloat16* x = nullptr;
    uint64_t x_bytes = 0;
    __nv_bfloat16* xc = nullptr;
    uint64_t xc_bytes = 0;
    __nv_bfloat16* dyn = nullptr;
    uint64_t dyn_bytes = 0;
    __nv_bfloat16* qkv = nullptr;
    uint64_t qkv_bytes = 0;
    __nv_bfloat16* q = nullptr;
    uint64_t q_bytes = 0;
    float* pm = nullptr;
    uint64_t pm_bytes = 0;
    float* pl = nullptr;
    uint64_t pl_bytes = 0;
    float* po = nullptr;
    uint64_t po_bytes = 0;
    __nv_bfloat16* attn = nullptr;
    uint64_t attn_bytes = 0;
    __nv_bfloat16* y = nullptr;
    uint64_t y_bytes = 0;
    __nv_bfloat16* gu = nullptr;
    uint64_t gu_bytes = 0;
    __nv_bfloat16* act = nullptr;
    uint64_t act_bytes = 0;
    __nv_bfloat16* k_ring = nullptr;
    uint64_t k_ring_bytes = 0;
    __nv_bfloat16* v_ring = nullptr;
    uint64_t v_ring_bytes = 0;

    cublasHandle_t cublas = nullptr;
    cudaStream_t stream = nullptr;
};

bool dflash2_block_forward(const Dflash2BlockContext& ctx,
                           const Dflash2BlockOptions& opts,
                           Dflash2BlockPlan* out_plan = nullptr,
                           std::string* err = nullptr);

} // namespace strata::nemochonk
