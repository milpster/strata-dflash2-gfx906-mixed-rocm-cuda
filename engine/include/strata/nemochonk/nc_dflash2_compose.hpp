// engine/include/strata/nemochonk/nc_dflash2_compose.hpp
//
// Host-only (CUDA-free) validation and planning for the standalone, runtime
// unwired DFlash2 draft composition: one layer-0-to-4 sequence of the pinned
// TensorFold encodeBlock, preceded by the block's embed_norm prelude
// (tensorfold_pin/engines/vulkan_tf/src/nemochonk_dflash2.zig:323-347).
//
// Composition, in launch order:
//   1. embed_norm: emb_rows [16, hidden] BF16 -> resid [16, hidden] F32 (raw
//      widened copy) and x [16, hidden] BF16 (RMSNorm), weighted by exactly
//      layers[0].input_layernorm. This is the pinned binding; hidden_norm is
//      never the embed weight and a caller-supplied embed weight that differs
//      from layers[0].input_layernorm is rejected.
//   2. one five-layer loop over the pinned per-layer block sequence, layer 0..4,
//      each layer with its own K/V ring pair.
//
// Reuse: every per-layer check, geometry derivation, weight/slab/alignment and
// buffer rule comes from nc_dflash2_block_wrapper.hpp (dflash2_block_validate),
// and the embed prelude runs the same predicates its device launcher runs
// (embed_norm geometry plus the emb_rows/weight/resid/out disjointness). No
// kernel, launch sequence or per-layer rule is duplicated here. This header adds
// only what a multi-layer composition needs and a single layer cannot see:
// cross-layer ring distinctness and cross-layer alias checks.
//
// Scope: host-only. No CUDA types, allocation, staging, launch, synchronize,
// engine runtime wiring, ring reset, absorb, head, hproj, selector, taps or
// target views. emb_rows is caller-provided device memory: this composition does
// not stage it (the host staging helper in nc_dflash2_embed_stage.hpp is a
// separate path and is not called here). Shared scratch and resid are one buffer
// set for all five layers; only the K/V rings are per layer.
//
// Validation runs to completion before any launch and leaves the output plan
// untouched on rejection. It covers, in order:
//   1. Published config and span/ring plan, `from <= anchor`, u32 position bounds
//      and the full per-layer geometry, via dflash2_block_validate for each layer
//      0..4. That validator does not name the layer in its own report, so this
//      composition prefixes every per-layer rejection with the layer index.
//      The config rules are entirely inherited: this header adds no gate of its
//      own. In particular the shared published-geometry validator
//      (dflash2_buffer_detail::validate_published_geometry, reached through each
//      per-layer call) refuses a nonzero final_logit_softcapping, because the
//      draft walk implements no cap, so any config that gate refuses is refused
//      here too and a nonzero softcap never reaches a launch.
//   2. The shared scratch/resid set: per-layer ring pointers must arrive in the
//      composition ring set, so a null shared k_ring/v_ring is required, and all
//      five layers validate against that one shared set.
//   3. The embed prelude: emb_rows present, 8-byte aligned and at least
//      nc_dflash2_draft_embed_bytes; embed weight non-null, 16-byte aligned,
//      exactly layers[0].input_layernorm, inside the declared slab, hidden*2
//      bytes; embed_norm geometry (16 rows, width hidden, width % 4 == 0,
//      width <= 4096, finite eps); pairwise disjointness of emb_rows, embed
//      weight, resid and x, which is exactly the launcher's own overlap rule;
//      and, beyond that launcher, disjointness of emb_rows and the embed weight
//      from every shared scratch a later launch writes. The last check is
//      compose-specific because layers[0].input_layernorm is not one of any
//      layer's accessed weights (layer 0 normalizes with layers[1]'s), so no
//      per-layer validation covers it.
//   4. Cross-layer: the ten rings (k_ring[i], v_ring[i] for i=0..4) are pairwise
//      disjoint, so five distinct per-layer ring pairs are required; each ring is
//      disjoint from every accessed weight of every layer, from the embed weight
//      and from emb_rows; emb_rows is disjoint from every accessed weight.
//      Weights are read-only and are deliberately not required to be pairwise
//      disjoint across layers, so an intentionally shared norm identity between
//      two consumers is accepted. Ring-versus-shared-scratch and
//      weight-versus-shared-scratch pairs are already covered by each layer's
//      own validation, because all five layers validate against the same shared
//      buffer set, and are not re-checked here.
// Only accessed ranges are checked, and each shared scratch range is the largest
// range any layer actually accesses, never the caller's declared capacity:
// allocator slack, unused declared capacity, unused slab tensors and other
// tensors sharing one allocation remain caller preconditions.
//
// Device-path status: the launchers below a successful preflight are the
// existing block and embed launchers, unchanged. Their device behavior, the
// post-launch poison transition and the launch order are established here by
// inspection of those sources plus compile-only checks (nvcc and hipcc); no
// kernel from this composition has been executed, so neither the launch path nor
// the poison path carries runtime or GPU evidence.
//
// Failure and state contract. A validation rejection issues nothing. After the
// first launch request there is no rollback, no synchronization, no error query
// and no from/end mutation: true means the launches were requested, never that
// they ran or succeeded. The caller's anchor/from are copied into the plan and
// never modified, so `from` is preserved exactly as supplied. An asynchronous
// failure, a false return from a launcher after a launch was issued, or a stream
// error poisons the composition, and poison marks all ten rings of all five
// layers plus the shared scratch/resid indeterminate. Poison never narrows to
// the layers counted as requested: a failing layer sequence, an async fault or a
// stream error leaves the host unable to bound which queued writes reached
// memory, so presuming a lower-numbered ring clean would understate the damage.
// A caller must synchronize, check the stream, and rebuild (ring re-absorption
// plus scratch rewrite) before reuse. The small state machine below records that
// transition for the host; it performs no device work. No GPU-bit or numerical
// parity with the pinned TensorFold pipeline is claimed: matching launch order
// and arithmetic does not imply equal results, because reduction order differs
// between the pinned SPIR-V kernels and the merged CUDA/HIP kernels (tensor-core
// or WMMA tiles versus 4-row GEMV chunks).
#pragma once

#include "strata/nemochonk/nc_dflash2_block_wrapper.hpp"
#include "strata/nemochonk/nc_dflash2_buffers.hpp"
#include "strata/nemochonk/nc_dflash2_config.hpp"
#include "strata/nemochonk/nc_dflash2_draft.hpp"
#include "strata/nemochonk/nc_dflash2_weights.hpp"

#include <cmath>
#include <cstdint>
#include <string>

namespace strata::nemochonk {

// Host-visible phase of one composed forward. Nothing here launches or
// synchronizes; the device wrapper advances it.
enum class Dflash2ComposePhase : uint8_t {
    Idle = 0,
    Launched,
    Poisoned,
};

struct Dflash2ComposeState {
    Dflash2ComposePhase phase = Dflash2ComposePhase::Idle;
    // Layer block-launch requests issued, counted when the request is made so a
    // layer whose launcher then returned false is included (0..5).
    int requested_layers = 0;
    // Embed prelude launch request issued.
    bool embed_requested = false;
    // Every one of the ten rings and the shared scratch/resid are indeterminate.
    // Set by poison and cleared only by reset: a failing or asynchronous launch
    // gives the host no way to tell which queued writes landed.
    bool rings_indeterminate = false;
    uint32_t anchor = 0;
    // Names the step that stopped the composition; informational only.
    std::string failed_step;
};

inline void dflash2_compose_state_reset(Dflash2ComposeState& s) {
    s = Dflash2ComposeState{};
}

// Reuse is only safe from a clean idle state; a launched or poisoned state must
// be rebuilt by the caller.
inline bool dflash2_compose_state_can_reuse(const Dflash2ComposeState& s) {
    return s.phase == Dflash2ComposePhase::Idle;
}

// After a launch request the composition can no longer be reused as-is.
inline void dflash2_compose_state_begin(Dflash2ComposeState& s, uint32_t anchor) {
    s = Dflash2ComposeState{};
    s.phase = Dflash2ComposePhase::Launched;
    s.anchor = anchor;
}

inline void dflash2_compose_state_note_embed(Dflash2ComposeState& s) {
    s.embed_requested = true;
}

// Call this before requesting the layer's launches, so the layer that fails is
// counted as requested rather than silently dropped from the record.
inline void dflash2_compose_state_note_layer(Dflash2ComposeState& s, int layer) {
    if (layer >= s.requested_layers) s.requested_layers = layer + 1;
}

// All ten rings and the shared scratch/resid become indeterminate, not only the
// rings of the layers counted so far: an async failure, a stream error, or a
// partially issued layer sequence leaves the host unable to bound which queued
// writes reached memory, so nothing device-side may be presumed clean. Only a
// caller-side rebuild (ring re-absorption plus scratch rewrite) recovers.
inline void dflash2_compose_state_poison(Dflash2ComposeState& s, const std::string& step) {
    s.phase = Dflash2ComposePhase::Poisoned;
    s.rings_indeterminate = true;
    s.failed_step = step;
}

struct Dflash2ComposeOptions {
    uint32_t anchor = 0;
    uint32_t from = 0;
};

// Per-layer ring pair in absolute order: index 2*i is k_ring[i], 2*i+1 is
// v_ring[i]. Each layer must supply its own disjoint pair.
struct Dflash2ComposeRingActuals {
    void* k_ring = nullptr;
    uint64_t k_ring_bytes = 0;
    void* v_ring = nullptr;
    uint64_t v_ring_bytes = 0;
};

// emb_rows is caller-provided device memory holding the 16 staged BF16 rows.
// weight must equal weights.layers[0].input_layernorm.
struct Dflash2ComposeEmbedActuals {
    const void* emb_rows = nullptr;
    uint64_t emb_rows_bytes = 0;
    const void* weight = nullptr;
};

struct Dflash2ComposePlan {
    int rows = 0;
    uint32_t anchor = 0;
    uint32_t from = 0;
    int layers = 0;
    int hidden = 0;
    float eps = 0.0f;
    // Per-layer block plans, in launch order.
    Dflash2BlockPlan layer[nc_dflash2_layers] = {};
    uint64_t k_ring_bytes[nc_dflash2_layers] = {};
    uint64_t v_ring_bytes[nc_dflash2_layers] = {};
    uint64_t ring_bytes_total = 0;
    uint64_t emb_rows_bytes = 0;
    uint64_t embed_weight_bytes = 0;
    uint64_t resid_bytes = 0;
    uint64_t x_bytes = 0;
    // Primitive launch requests in the composed order (caller-visible host
    // launches, not the internal GEMV/tensor-core launches a BF16 nc_linear may
    // expand to): one embed prelude, plus 13 per layer (6 nc_linear, 2 conv, prep,
    // attend, 2 conv_add_norm, swiglu), plus one attend_merge per layer whose
    // blocks exceed 1.
    int launch_count = 0;
    int merge_count = 0;
    // Counted rings and cross-layer alias checks performed.
    int ring_count = 0;
    int weight_alias_checks = 0;
};

namespace dflash2_compose_detail {

// emb_rows is an activation-like staged row buffer: its launcher loads each
// 4-channel BF16 group as one 8-byte access, so 8 bytes is the primitive
// minimum. The embed weight is a BF16 model weight and follows the per-layer
// norm-weight convention of the block validation, which requires 16 bytes.
inline constexpr uint64_t embed_rows_alignment_bytes = 8;
inline constexpr uint64_t embed_weight_alignment_bytes = 16;

// One read-only weight range of one layer, as the block validation sized it.
struct WeightRange {
    std::string name;
    uintptr_t begin = 0;
    uint64_t bytes = 0;
};

inline bool push_weight(WeightRange* out, int& count, int max,
                        const std::string& name, const void* ptr, uint64_t bytes) {
    if (count >= max) return false;
    out[count].name = name;
    out[count].begin = reinterpret_cast<uintptr_t>(ptr);
    out[count].bytes = bytes;
    ++count;
    return true;
}

// The shared scratch is one buffer set, but each layer reports the bytes it
// actually accesses. The composition checks the largest of those, so a layer
// needing more than layer 0 is covered without rejecting unused capacity.
inline uint64_t used_across_layers(const Dflash2ComposePlan& plan,
                                   uint64_t Dflash2BlockPlan::*field) {
    uint64_t used = 0;
    for (int layer = 0; layer < nc_dflash2_layers; ++layer)
        if (plan.layer[layer].*field > used) used = plan.layer[layer].*field;
    return used;
}

// Enumerates exactly the weight ranges the block validation accessed for this
// layer, using the byte sizes it reported. Pointers are the caller's actuals.
inline bool collect_layer_weights(const Dflash2BlockWeightsActuals& w, int layer,
                                  const Dflash2BlockPlan& p,
                                  WeightRange* out, int& count, int max) {
    const Dflash2BlockLayerWeightsActuals& lw = w.layers[layer];
    const std::string pre = "layer" + std::to_string(layer) + ".";
    const void* next_norm = p.next_norm_is_global
        ? w.global_norm
        : w.layers[layer + 1].input_layernorm;
    if (!push_weight(out, count, max, pre + "attention_conv_kernel_projection",
                     lw.attention_conv_kernel_projection.bf16, p.attention_conv_weight_bytes))
        return false;
    if (!push_weight(out, count, max, pre + "qkv_fused", lw.qkv_fused.bf16, p.qkv_weight_bytes))
        return false;
    if (!push_weight(out, count, max, pre + "o_proj", lw.o_proj.bf16, p.o_weight_bytes))
        return false;
    if (!push_weight(out, count, max, pre + "mlp_conv_kernel_projection",
                     lw.mlp_conv_kernel_projection.bf16, p.mlp_conv_weight_bytes))
        return false;
    if (!push_weight(out, count, max, pre + "gate_up_fused", lw.gate_up_fused.bf16,
                     p.gate_up_weight_bytes))
        return false;
    if (!push_weight(out, count, max, pre + "down_proj", lw.down_proj.bf16, p.down_weight_bytes))
        return false;
    if (!push_weight(out, count, max, pre + "q_norm", lw.q_norm, p.q_norm_bytes))
        return false;
    if (!push_weight(out, count, max, pre + "k_norm", lw.k_norm, p.k_norm_bytes))
        return false;
    if (!push_weight(out, count, max, pre + "post_attention_layernorm",
                     lw.post_attention_layernorm, p.post_norm_bytes))
        return false;
    if (!push_weight(out, count, max, pre + "next_norm", next_norm, p.post_norm_bytes))
        return false;
    if (!push_weight(out, count, max, pre + "attention_conv_base_kernel",
                     lw.attention_conv_base_kernel, p.conv_base_bytes))
        return false;
    if (!push_weight(out, count, max, pre + "mlp_conv_base_kernel",
                     lw.mlp_conv_base_kernel, p.conv_base_bytes))
        return false;
    return true;
}

} // namespace dflash2_compose_detail

inline bool dflash2_compose_validate(const Dflash2Config& cfg,
                                     const Dflash2ComposeOptions& opts,
                                     const Dflash2BlockWeightsActuals& weights,
                                     const Dflash2BlockBufferActuals& shared,
                                     const Dflash2ComposeRingActuals rings[nc_dflash2_layers],
                                     const Dflash2ComposeEmbedActuals& embed,
                                     Dflash2ComposePlan& out,
                                     std::string& err) {
    using namespace dflash2_compose_detail;
    auto fail = [&](const std::string& m) {
        err = "compose wrapper: " + m;
        return false;
    };

    // 1. Published config and all five layers, using the per-layer validator.
    if (shared.k_ring != nullptr || shared.k_ring_bytes != 0 ||
        shared.v_ring != nullptr || shared.v_ring_bytes != 0) {
        return fail("shared buffer set must not carry k_ring/v_ring; supply per-layer rings "
                    "in the ring set");
    }

    Dflash2ComposePlan plan;
    plan.anchor = opts.anchor;
    plan.from = opts.from;
    plan.rows = nc_dflash2_block_size;
    for (int layer = 0; layer < nc_dflash2_layers; ++layer) {
        Dflash2BlockBufferActuals buffers = shared;
        buffers.k_ring = rings[layer].k_ring;
        buffers.k_ring_bytes = rings[layer].k_ring_bytes;
        buffers.v_ring = rings[layer].v_ring;
        buffers.v_ring_bytes = rings[layer].v_ring_bytes;

        Dflash2BlockOptions layer_opts;
        layer_opts.layer = layer;
        layer_opts.rows = nc_dflash2_block_size;
        layer_opts.anchor = opts.anchor;
        layer_opts.from = opts.from;

        std::string layer_err;
        if (!dflash2_block_validate(cfg, layer_opts, weights, buffers,
                                    plan.layer[layer], layer_err)) {
            // The per-layer validator reports the rule, not the layer, so its
            // report is prefixed here to name the layer that failed.
            err = "compose wrapper: layer " + std::to_string(layer) + ": " + layer_err;
            return false;
        }
        plan.k_ring_bytes[layer] = plan.layer[layer].k_ring_bytes;
        plan.v_ring_bytes[layer] = plan.layer[layer].v_ring_bytes;
        plan.ring_bytes_total += plan.k_ring_bytes[layer] + plan.v_ring_bytes[layer];
        plan.ring_count += 2;
        plan.launch_count += 13;
        if (plan.layer[layer].blocks > 1) {
            plan.launch_count += 1;
            plan.merge_count += 1;
        }
    }
    plan.layers = nc_dflash2_layers;
    plan.hidden = plan.layer[0].hidden;
    plan.eps = plan.layer[0].eps;
    plan.resid_bytes = used_across_layers(plan, &Dflash2BlockPlan::resid_bytes);
    plan.x_bytes = used_across_layers(plan, &Dflash2BlockPlan::x_bytes);
    plan.launch_count += 1;

    // 2. Embed prelude: same predicates its device launcher applies.
    const void* embed_weight = weights.layers[0].input_layernorm;
    if (embed.weight != embed_weight) {
        return fail("embed weight must be exactly layers[0].input_layernorm");
    }
    if (embed.emb_rows == nullptr) return fail("embedding rows pointer is null");
    if (!dflash2_block_detail::aligned_to(embed.emb_rows, embed_rows_alignment_bytes))
        return fail("embedding rows pointer is not 8-byte aligned");
    if (embed.emb_rows_bytes < nc_dflash2_draft_embed_bytes)
        return fail("embedding rows capacity " + std::to_string(embed.emb_rows_bytes) +
                    " is smaller than required " + std::to_string(nc_dflash2_draft_embed_bytes));
    if (embed_weight == nullptr) return fail("embed weight is null");
    if (!dflash2_block_detail::aligned_to(embed_weight, embed_weight_alignment_bytes))
        return fail("embed weight pointer is not 16-byte aligned");
    const uint64_t hidden64 = static_cast<uint64_t>(plan.hidden);
    uint64_t embed_weight_bytes = 0;
    if (!dflash2_block_detail::bytes_for_product(hidden64, 1ULL, 2ULL, embed_weight_bytes))
        return fail("embed weight byte size overflow");
    if (!dflash2_block_detail::within_slab(embed_weight, embed_weight_bytes,
                                           weights.slab, weights.slab_bytes))
        return fail("embed weight lies outside the declared weight slab");
    // The binding is checked as pointer identity with layers[0]'s
    // input_layernorm plus slab containment, not as a manifest byte offset: this
    // API cannot see hidden_norm at all (Dflash2BlockWeightsActuals has no such
    // member), so a caller that wants hidden_norm has no way to express it here,
    // and layering a manifest-offset rule on top would reject legitimately shared
    // read-only norm identities without adding a reachable guarantee. The
    // checkpoint loader already builds every view from the plan offsets, so an
    // identity-equal pointer is the manifest binding in practice.
    if (!dflash2_draft_detail::embed_norm_geometry_ok(nc_dflash2_block_size, plan.hidden,
                                                      plan.eps))
        return fail("embed_norm geometry unsupported");

    const uint64_t emb_rows_bytes = nc_dflash2_draft_embed_bytes;
    if (!dflash2_block_detail::ptr_range_fits(embed.emb_rows, emb_rows_bytes))
        return fail("embedding rows range overflow");
    if (dflash2_block_detail::ranges_overlap(
            reinterpret_cast<uintptr_t>(embed.emb_rows), emb_rows_bytes,
            reinterpret_cast<uintptr_t>(embed_weight), embed_weight_bytes))
        return fail("embedding rows and the embed weight overlap");
    if (dflash2_block_detail::ranges_overlap(
            reinterpret_cast<uintptr_t>(embed.emb_rows), emb_rows_bytes,
            reinterpret_cast<uintptr_t>(shared.resid), plan.resid_bytes))
        return fail("embedding rows and resid overlap");
    if (dflash2_block_detail::ranges_overlap(
            reinterpret_cast<uintptr_t>(embed.emb_rows), emb_rows_bytes,
            reinterpret_cast<uintptr_t>(shared.x), plan.x_bytes))
        return fail("embedding rows and x overlap");
    if (dflash2_block_detail::ranges_overlap(
            reinterpret_cast<uintptr_t>(embed_weight), embed_weight_bytes,
            reinterpret_cast<uintptr_t>(shared.resid), plan.resid_bytes))
        return fail("embed weight and resid overlap");
    if (dflash2_block_detail::ranges_overlap(
            reinterpret_cast<uintptr_t>(embed_weight), embed_weight_bytes,
            reinterpret_cast<uintptr_t>(shared.x), plan.x_bytes))
        return fail("embed weight and x overlap");
    // The embed weight is read from the read-only slab, so it must not overlap
    // any scratch a later launch writes; otherwise the model weights would be
    // corrupted. resid, x and the per-layer bounds above are already covered.
    // Each range is the largest range any layer actually accesses, never the
    // caller's declared capacity: capacity is only a floor checked by the
    // per-layer validation, and rejecting on unused slack would turn harmless
    // oversized buffers into hard failures. pm/pl/po are zero-length when no
    // layer has blocks>1, and a zero-length range never overlaps.
    struct SharedRange {
        const char* name;
        uintptr_t begin;
        uint64_t bytes;
    } shared_ranges[] = {
        {"xc", reinterpret_cast<uintptr_t>(shared.xc), used_across_layers(plan, &Dflash2BlockPlan::xc_bytes)},
        {"dyn", reinterpret_cast<uintptr_t>(shared.dyn), used_across_layers(plan, &Dflash2BlockPlan::dyn_bytes)},
        {"qkv", reinterpret_cast<uintptr_t>(shared.qkv), used_across_layers(plan, &Dflash2BlockPlan::qkv_bytes)},
        {"q", reinterpret_cast<uintptr_t>(shared.q), used_across_layers(plan, &Dflash2BlockPlan::q_bytes)},
        {"attn", reinterpret_cast<uintptr_t>(shared.attn), used_across_layers(plan, &Dflash2BlockPlan::attn_bytes)},
        {"y", reinterpret_cast<uintptr_t>(shared.y), used_across_layers(plan, &Dflash2BlockPlan::y_bytes)},
        {"gu", reinterpret_cast<uintptr_t>(shared.gu), used_across_layers(plan, &Dflash2BlockPlan::gu_bytes)},
        {"act", reinterpret_cast<uintptr_t>(shared.act), used_across_layers(plan, &Dflash2BlockPlan::act_bytes)},
        {"pm", reinterpret_cast<uintptr_t>(shared.pm), used_across_layers(plan, &Dflash2BlockPlan::pm_bytes)},
        {"pl", reinterpret_cast<uintptr_t>(shared.pl), used_across_layers(plan, &Dflash2BlockPlan::pl_bytes)},
        {"po", reinterpret_cast<uintptr_t>(shared.po), used_across_layers(plan, &Dflash2BlockPlan::po_bytes)},
    };
    // emb_rows is read-only for this forward but is expected to stay valid for
    // reuse, so it is treated like the embed weight here.
    const uintptr_t emb_rows_begin = reinterpret_cast<uintptr_t>(embed.emb_rows);
    auto check_embed_operand = [&](const char* operand, uintptr_t begin, uint64_t bytes) -> bool {
        for (const SharedRange& r : shared_ranges) {
            if (dflash2_block_detail::ranges_overlap(begin, bytes, r.begin, r.bytes)) {
                fail(std::string(operand) + " and " + r.name + " overlap");
                return false;
            }
        }
        return true;
    };
    if (!check_embed_operand("embed weight", reinterpret_cast<uintptr_t>(embed_weight),
                             embed_weight_bytes) ||
        !check_embed_operand("embedding rows", emb_rows_begin, emb_rows_bytes))
        return false;
    plan.emb_rows_bytes = emb_rows_bytes;
    plan.embed_weight_bytes = embed_weight_bytes;

    // 3. Cross-layer distinctness and aliasing.
    constexpr int k_ring_ranges = 2 * nc_dflash2_layers;
    struct RingRange {
        std::string name;
        uintptr_t begin = 0;
        uint64_t bytes = 0;
    } ring_ranges[k_ring_ranges];
    for (int layer = 0; layer < nc_dflash2_layers; ++layer) {
        RingRange& k = ring_ranges[2 * layer];
        k.name = "layer" + std::to_string(layer) + ".k_ring";
        k.begin = reinterpret_cast<uintptr_t>(rings[layer].k_ring);
        k.bytes = plan.k_ring_bytes[layer];
        RingRange& v = ring_ranges[2 * layer + 1];
        v.name = "layer" + std::to_string(layer) + ".v_ring";
        v.begin = reinterpret_cast<uintptr_t>(rings[layer].v_ring);
        v.bytes = plan.v_ring_bytes[layer];
    }
    for (int i = 0; i < k_ring_ranges; ++i) {
        for (int j = i + 1; j < k_ring_ranges; ++j) {
            if (dflash2_block_detail::ranges_overlap(ring_ranges[i].begin,
                                                     ring_ranges[i].bytes,
                                                     ring_ranges[j].begin,
                                                     ring_ranges[j].bytes)) {
                return fail(ring_ranges[i].name + " and " + ring_ranges[j].name +
                            " overlap; five distinct per-layer ring pairs are required");
            }
        }
    }

    constexpr int k_weight_ranges =
        nc_dflash2_layers * 12 + 1; // 12 per layer (see collect_layer_weights) + embed
    WeightRange weight_ranges[k_weight_ranges];
    int weight_count = 0;
    for (int layer = 0; layer < nc_dflash2_layers; ++layer) {
        if (!collect_layer_weights(weights, layer, plan.layer[layer], weight_ranges,
                                   weight_count, k_weight_ranges)) {
            return fail("internal weight range table overflow");
        }
    }
    if (!push_weight(weight_ranges, weight_count, k_weight_ranges, "embed weight",
                     embed_weight, embed_weight_bytes))
        return fail("internal weight range table overflow");

    for (const RingRange& ring : ring_ranges) {
        for (int wi = 0; wi < weight_count; ++wi) {
            ++plan.weight_alias_checks;
            if (dflash2_block_detail::ranges_overlap(ring.begin, ring.bytes,
                                                     weight_ranges[wi].begin,
                                                     weight_ranges[wi].bytes))
                return fail(ring.name + " and " + weight_ranges[wi].name + " overlap");
        }
        if (dflash2_block_detail::ranges_overlap(
                ring.begin, ring.bytes,
                reinterpret_cast<uintptr_t>(embed.emb_rows), emb_rows_bytes))
            return fail(ring.name + " and the embedding rows overlap");
    }
    for (int wi = 0; wi < weight_count; ++wi) {
        if (dflash2_block_detail::ranges_overlap(
                reinterpret_cast<uintptr_t>(embed.emb_rows), emb_rows_bytes,
                weight_ranges[wi].begin, weight_ranges[wi].bytes))
            return fail("embedding rows and " + weight_ranges[wi].name + " overlap");
    }

    out = plan;
    return true;
}

} // namespace strata::nemochonk
