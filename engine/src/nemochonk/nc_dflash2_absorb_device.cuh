// engine/src/nemochonk/nc_dflash2_absorb_device.cuh
//
// Bounded CUDA/HIP DFlash2 tap-absorption wrapper compiled into
// nemochonk_core. Standalone and not called by engine runtime: it launches the
// pinned absorption order on the caller's stream using a validated
// Dflash2DraftWeights, absorb workspaces and KV rings:
//   for each <=256-row batch:
//     fc:      nc_linear(taps_batch, fc_weight, fcx, r, scratch=nullptr)
//     norm16:  fcx -> hctx (hidden_norm, eps)
//     kv_fused for layers 0..4: nc_linear(hctx, kv_fused, kv_abs_slice, r,
//              scratch=nullptr)
//     prep for layers 0..4: kv_abs_slice -> k/v rings (heads=0, qw/q_out=null,
//              k_off=0, v_off=kv_width, stride=2*kv_width, pos0=start+done,
//              ring and RoPE schedule from config)
// Batch tap views start at (tap_offset_rows + done) * tap_row_bytes in the
// borrowed target tap ring; kv_abs keeps the fixed 256-row layer stride.
//
// Scratch policy: every nc_linear call passes scratch=nullptr explicitly and
// no scratch argument is accepted. BF16 nc_linear ignores scratch_elems, so
// undersized caller scratch can never be supplied; on gfx906 M=256 uses 64
// four-row BF16 GEMV launches per linear call (64*6 = 384 per full batch).
// CUDA sm_80+ uses BF16 tensor cores; CUDA sm_70+ can use WMMA when its
// K/alignment conditions hold. No bit-exact parity with pinned WMMA128 is
// claimed.
//
// Validation is shared with nc_dflash2_absorb_wrapper.hpp and runs before any
// launch. A false return on host validation means zero launches and no wrapper
// state change. On true, all launches were requested asynchronously; true does
// not mean they ran or succeeded. There is no synchronization, error query,
// allocation or state publication here. Async failure can leave partially
// written/poisoned rings with no rollback; the wrapper never updates from/end
// (absorb never updates from; the prompt caller owns the floor rule and must
// synchronize/check errors before publishing end). Taps remain caller-owned
// and are valid only for the immediately consumed direct forward. nc_check_cublas
// can abort on FP32-path cuBLAS errors; BF16 cuBLAS statuses are ignored and
// GEMV launches are unchecked. A launcher returning false after an earlier
// launch would be an internal post-validation failure and also leaves partial
// ring state; the caller must treat any failure as poisoning the rings/taps.
#pragma once

#include "strata/nemochonk/nc_dflash2_absorb_wrapper.hpp"
#include "nc_dflash2_checkpoint.hpp"
#include "nc_dflash2_draft_device.cuh"
#include "nc_kernels.cuh"

#include <cuda_runtime.h>

#include <cstdint>
#include <string>

namespace strata::nemochonk {

struct Dflash2AbsorbContext {
    const Dflash2Config* cfg = nullptr;
    const Dflash2BufferPlan* plan = nullptr;
    const Dflash2DraftWeights* weights = nullptr;

    const __nv_bfloat16* taps = nullptr;
    uint64_t taps_bytes = 0;
    __nv_bfloat16* fcx = nullptr;
    uint64_t fcx_bytes = 0;
    __nv_bfloat16* hctx = nullptr;
    uint64_t hctx_bytes = 0;
    __nv_bfloat16* kv_abs = nullptr;
    uint64_t kv_abs_bytes = 0;

    __nv_bfloat16* k_ring[nc_dflash2_layers] = {};
    uint64_t k_ring_bytes[nc_dflash2_layers] = {};
    __nv_bfloat16* v_ring[nc_dflash2_layers] = {};
    uint64_t v_ring_bytes[nc_dflash2_layers] = {};

    cublasHandle_t cublas = nullptr;
    cudaStream_t stream = nullptr;
};

bool dflash2_absorb_chunk(const Dflash2AbsorbContext& ctx,
                          const Dflash2AbsorbOptions& opts,
                          std::string* err = nullptr);

} // namespace strata::nemochonk
