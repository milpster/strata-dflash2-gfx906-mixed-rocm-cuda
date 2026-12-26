// engine/src/nemochonk/nc_dflash2_compose_device.cuh
//
// Standalone CUDA/HIP composed DFlash2 draft forward: the pinned embed_norm
// prelude followed by all five per-layer blocks, on one stream and one device,
// with one shared scratch/resid set and five distinct per-layer K/V ring pairs.
// Not called by any engine runtime path yet. Build-wired in this tree: the source
// is listed in nemochonk_core's sources (engine/src/nemochonk/CMakeLists.txt:109)
// and compiled as a HIP translation unit under NEMOCHONK_HIP (:135). Those hunks
// appeared in the tree during this session and were not authored by this work.
// Historic note: "not build-wired here" was accurate when this file was written,
// before those hunks existed.
//
// Launch order, matching the pinned TensorFold pipeline
// (nemochonk_dflash2.zig:323-473) and reusing the existing launchers unchanged:
//   embed_norm(emb_rows, layers[0].input_layernorm, resid, x, 16, hidden, eps)
//   then for layer 0..4 the nc_dflash2_block_forward sequence:
//   attn_conv projection linear -> conv(side=0) -> qkv_fused linear -> prep ->
//   attend -> attend_merge when blocks>1 -> o_proj linear ->
//   conv_add_norm(post_attention_layernorm) -> mlp_conv projection linear ->
//   conv(side=0) -> gate_up_fused linear -> swiglu -> down_proj linear ->
//   conv_add_norm(next_norm).
// The embed weight is exactly weights->layers[0].input_layernorm. hidden_norm is
// never used as the embed weight; the host validation rejects any other pointer.
//
// Every host check runs once, before the first launch: the composition
// validation (nc_dflash2_compose.hpp) covers all five layers, the embed prelude
// and the cross-layer ring/alias rules, and each layer's own
// dflash2_block_validate ran inside it against the same shared buffer set. The
// per-layer device call then re-runs its own validation, which cannot newly fail
// for a layer that composition validation already accepted, because the
// arguments are identical. A false return from any layer is nevertheless treated
// as a post-validation failure and poisons the composition state.
//
// The caller supplies emb_rows as device memory; this composition does not stage
// embeddings and does not call the host staging helper. No allocation,
// synchronization, error query, ring reset, absorb, engine wiring or from/end
// mutation happens here. anchor and from are copied into the plan and passed
// through unchanged, so the caller's from is preserved exactly.
//
// Failure contract: true means validation passed and every launch was requested
// on ctx.stream, never that any kernel ran or succeeded. There is no rollback.
// A stream error, an asynchronous fault, or a false return after the first launch
// poisons the composition, and poison marks all ten rings of all five layers plus
// the shared scratch/resid indeterminate rather than only the rings of the layers
// counted so far: a partially issued layer sequence or an async fault gives the
// host no way to bound which queued writes reached memory. The caller must
// synchronize, check the stream, and rebuild (ring re-absorption plus scratch
// rewrite) before reuse. The state helper records that transition and the number
// of layer sequences requested; poison is never narrowed. No GPU-bit or
// numerical parity with pinned TensorFold is claimed: BF16 nc_linear dispatch
// differs by device (CUDA sm_80+ tensor cores, sm_70+ WMMA, otherwise 4-row GEMV
// chunks including gfx906), so reduction order differs even where the arithmetic
// matches, and the conv/norm kernels follow the merged implementations, not the
// pinned SPIR-V.
#pragma once

#include "strata/nemochonk/nc_dflash2_compose.hpp"

#include "nc_dflash2_block_device.cuh"
#include "nc_dflash2_checkpoint.hpp"
#include "nc_dflash2_draft_device.cuh"
#include "nc_kernels.cuh"

#include <cuda_runtime.h>

#include <string>

namespace strata::nemochonk {

struct Dflash2ComposeContext {
    const Dflash2Config* cfg = nullptr;
    const Dflash2DraftWeights* weights = nullptr;

    // Shared across all five layers.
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

    // Five distinct per-layer ring pairs.
    Dflash2ComposeRingActuals rings[nc_dflash2_layers] = {};

    // Caller-provided device embedding rows and the pinned embed weight binding.
    const __nv_bfloat16* emb_rows = nullptr;
    uint64_t emb_rows_bytes = 0;

    cublasHandle_t cublas = nullptr;
    cudaStream_t stream = nullptr;
    // Device the buffers live on, and its cached current-device requirement.
    // The composition does not query or switch devices; it validates that the
    // caller-declared device is the one the draft slab was loaded on.
    int device = -1;
};

// Converts the draft weights into the block wrapper's actuals form, exactly as the
// per-layer block wrapper does for one layer. Every field is copied; hidden_norm is
// intentionally absent because Dflash2BlockWeightsActuals has no such field.
//
// Exposed at namespace scope so a caller that needs the same actuals (for example to
// run validation or a block on its own) reuses this conversion instead of repeating
// it. Pure: no launch, no allocation, no state.
Dflash2BlockWeightsActuals
dflash2_draft_block_weight_actuals(const Dflash2DraftWeights& w);

// Copies the shared scratch/resid set out of a composition context into the block
// wrapper's actuals form. The K/V ring fields stay null: those are per layer and are
// bound by the caller of the per-layer block forward.
//
// Pure and additive, same reasons as above.
Dflash2BlockBufferActuals
dflash2_draft_shared_buffer_actuals(const Dflash2ComposeContext& ctx);

// Runs the composed forward once. On a validation rejection nothing is
// launched, *plan (when supplied) is untouched and state is unchanged. On
// success every host check passed and all launches were requested; state is
// Launched with the number of layer sequences requested. A post-launch failure
// poisons state, marks all rings and the shared scratch indeterminate, and
// returns false with the failing layer index in *err when it is a layer failure.
bool dflash2_compose_forward(const Dflash2ComposeContext& ctx,
                             const Dflash2ComposeOptions& opts,
                             Dflash2ComposeState& state,
                             Dflash2ComposePlan* plan = nullptr,
                             std::string* err = nullptr);

} // namespace strata::nemochonk
