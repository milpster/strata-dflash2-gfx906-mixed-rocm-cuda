// engine/src/nemochonk/nc_dflash2_checkpoint.hpp
//
// Native DFlash2 draft weight loader: one BF16 slab allocated on the selected
// target device, copied from the validated safetensors checkpoint, exposed as
// NcLinearWeight views (qtype=BF16, is_fp8=false) and raw BF16 pointers.
// Target head, host embedding table and tap ring are borrowed, never owned.
// No draft execution is wired here; the head projection contract requires
// chunked M <= 6 calls and a validated activation scratch for K-quant heads.
//
// One bind, one gate, one set of facts. load() observes the target views, gates
// them with dflash2_target_bind_ok() and retains the accepted
// Dflash2TargetBindFacts on the loaded draft, so a runtime reaches the head,
// hidden projection and embedding entry points through head_actuals(),
// hproj_actuals() and embedding_actuals() instead of re-deriving the facts or
// repeating the gate. Those builders translate; the approved head plan, hidden
// projection plan and embedding gather remain the validators. Both projections
// consume the base of the pinned 16-row draft block and add the pinned row-1
// offset themselves; a caller must not pre-advance those pointers. A table, head or
// slab that no longer agrees with the retained facts is refused, so a silent
// rebind has to go through load() again. reset() clears the facts with the rest
// of the binding, and every failed load leaves none behind.
#pragma once

#include "strata/nemochonk/nc_dflash2_head_wrapper.hpp"
#include "strata/nemochonk/nc_dflash2_hproj_plan.hpp"
#include "strata/nemochonk/nc_dflash2_model.hpp"
#include "strata/nemochonk/nc_dflash2_weights.hpp"

#include "nc_kernels.cuh"

#include <cuda_runtime.h>

#include <cstdint>
#include <string>
#include <vector>

namespace strata::nemochonk {

struct Dflash2DraftLayerWeights {
    const __nv_bfloat16* input_layernorm = nullptr;
    const __nv_bfloat16* post_attention_layernorm = nullptr;
    NcLinearWeight qkv_fused;
    NcLinearWeight kv_fused;
    NcLinearWeight o_proj;
    const __nv_bfloat16* q_norm = nullptr;
    const __nv_bfloat16* k_norm = nullptr;
    NcLinearWeight gate_up_fused;
    NcLinearWeight down_proj;
    const __nv_bfloat16* attention_conv_base_kernel = nullptr;
    NcLinearWeight attention_conv_kernel_projection;
    const __nv_bfloat16* mlp_conv_base_kernel = nullptr;
    NcLinearWeight mlp_conv_kernel_projection;
};

// Facts supplied by the target engine after target head, embedding source, tap
// ring and scratch exist. selected_device/head_device/taps_device are real
// device ids, never literal GPU 0.
struct Dflash2DraftTargetView {
    int gpu_count = 0;
    int peer_device = -1;
    // Opt-in --dflash2-multi-gpu: two compute GPUs, ring/stream/head all on the selected (head) device,
    // peer still refused. Default false keeps the single-GPU bind for every existing caller.
    bool multi_gpu = false;
    int selected_device = -1;
    int stream_device = -1;
    int target_blocks = 0;
    int target_hidden = 0;
    int target_vocab = 0;
    cudaStream_t stream = nullptr;
    const NcLinearWeight* head = nullptr;
    int head_device = -1;
    bool head_loaded = false;
    Dflash2EmbeddingSource embedding;
    bool embedding_present = false;
    const uint16_t* taps = nullptr;
    int taps_device = -1;
    bool tap_capture_enabled = false;
    const uint8_t* act_scratch = nullptr;
    size_t act_scratch_bytes = 0;
};

struct Dflash2DraftWeights {
    Dflash2Config config;
    Dflash2WeightPlan plan;
    std::string draft_dir;
    bool preflight_done = false;

    Dflash2DraftOwnership ownership;
    __nv_bfloat16* slab = nullptr;
    uint64_t slab_bytes = 0;
    int device_id = -1;
    cudaStream_t stream = nullptr;

    NcLinearWeight fc_weight;
    NcLinearWeight hidden_projection_weight;
    const __nv_bfloat16* predecessor_codebook = nullptr;
    const __nv_bfloat16* successor_codebook = nullptr;
    const __nv_bfloat16* hidden_norm = nullptr;
    const __nv_bfloat16* norm = nullptr;
    std::vector<Dflash2DraftLayerWeights> layers;

    const NcLinearWeight* target_head = nullptr;
    Dflash2EmbeddingSource target_embedding;
    const uint16_t* target_taps = nullptr;
    bool target_tap_capture_enabled = false;
    const uint8_t* target_act_scratch = nullptr;
    size_t target_act_scratch_bytes = 0;

    // Facts the successful load accepted, so the expensive gate runs once. Empty
    // until load() commits, cleared by reset() and by a failed load.
    Dflash2TargetBindFacts target_bind_facts;

    Dflash2DraftWeights() = default;
    ~Dflash2DraftWeights();
    Dflash2DraftWeights(const Dflash2DraftWeights&) = delete;
    Dflash2DraftWeights& operator=(const Dflash2DraftWeights&) = delete;
    Dflash2DraftWeights(Dflash2DraftWeights&&) = delete;
    Dflash2DraftWeights& operator=(Dflash2DraftWeights&&) = delete;

    // Host-only early gate: parses config.json, checks target geometry, builds
    // the plan, validates the checkpoint header, verifies report agreement and
    // rejects tensors above the staging cap. No device allocation happens here.
    // Any previously loaded draft state is reset first; returns false if a
    // retained slab cannot be released.
    bool preflight(const std::string& dir, int target_blocks, int target_hidden,
                   int target_vocab, std::string& err);

    // Re-runs preflight, binds the target views, allocates one direct-cudaMalloc
    // slab on selected_device, uploads every tensor through one reusable staging
    // buffer, builds all views and retains the accepted target-bind facts. On
    // failure logical binding is cleared and no facts are left behind; reset
    // releases the partial slab or retains only its ownership metadata when
    // release fails (has_pending_slab()). Restores the caller's current device.
    bool load(const std::string& dir, const Dflash2DraftTargetView& target, std::string& err);

    // Selects the stored device, synchronizes the borrowed stream while it is
    // valid, frees the direct slab and clears all views, config, plan, borrowed
    // pointers and the retained target-bind facts. Returns true when no slab
    // remains owned. On device selection or cudaFree failure, logical binding is
    // already cleared and only slab, slab_bytes and device_id are retained for
    // retry while this object lives; the borrowed stream and the facts are not
    // retained. Restores the caller's current device and logs CUDA failures.
    bool reset() noexcept;

    // Head projection actuals for the retained borrowed head. Fails closed when
    // the draft is not loaded or when the borrowed head no longer agrees with
    // target_bind_facts; the head plan/contract stay the validators. Activation,
    // logits, the cublas handle and the stream stay the caller's; the retained
    // K-quant scratch is served separately by head_buffer_actuals().
    bool head_actuals(Dflash2HeadWeightActuals& out, std::string& err) const;

    // Head buffer actuals for caller-supplied activation and logits. activation
    // must be the base of the pinned 16-row draft block (row 0 first), not the
    // first projected row: the head plan applies the pinned row-1 offset (6144 B
    // at K=3072) itself and measures its chunk byte offsets from the activation
    // base, so a pointer already advanced by one row would project rows 2..16.
    // logits is likewise the base of the 15-row output, where row 0 receives the
    // projection of draft row 1. Both pointers and their extents are passed
    // through unchanged. The K-quant activation scratch and its byte capacity come
    // from the retained binding, so the runtime cannot pair a head weight with a
    // scratch the load never saw; the head wrapper still decides whether that
    // scratch is required.
    bool head_buffer_actuals(const void* activation, uint64_t activation_bytes,
                             void* logits, uint64_t logits_bytes,
                             Dflash2HeadBufferActuals& out, std::string& err) const;

    // Hidden projection actuals for the retained BF16 hidden_projection_weight
    // view and its slab. Weight only; the activation is the caller's
    // Dflash2HprojBufferActuals.input and follows the head rule above: the base of
    // the pinned 16-row draft block, because dflash2_hproj_launch_args() applies
    // the pinned row-1 offset (6144 B at K=3072) itself to reach x_draft. A
    // pre-advanced input pointer shifts the projection by one row. Translation
    // only: dflash2_hproj_launch_args() or dflash2_hproj_plan() validate shape,
    // containment and buffers.
    bool hproj_actuals(Dflash2HprojWeightActuals& out, std::string& err) const;

    // Embedding actuals: the retained borrowed table, returned only when it still
    // matches the accepted facts. The gather itself stays dflash2_gather_embedding_row().
    bool embedding_actuals(Dflash2EmbeddingSource& out, std::string& err) const;

    bool is_loaded() const noexcept { return ownership.is_loaded(); }
    bool has_owned_slab() const noexcept { return ownership.owns_slab(); }
    bool has_pending_slab() const noexcept { return ownership.pending_release(); }
    // Estimated draft slab bytes for VRAM planning, not a live reservation or
    // allocation guarantee.
    uint64_t required_slab_bytes() const noexcept {
        return ownership.owns_slab() ? slab_bytes : plan.total_bytes;
    }
};

} // namespace strata::nemochonk
