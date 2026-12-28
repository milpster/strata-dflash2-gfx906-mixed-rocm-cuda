// engine/include/strata/nemochonk/nc_dflash2_buffers.hpp
//
// Host-only (CUDA-free) runtime buffer sizing and ownership plan for the
// published NemoChonk-Nano-95B-A7B-DFlash2 drafter in single-GPU linear mode.
//
// The plan mirrors the pinned TensorFold DFlash2Drafter allocations
// (tensorfold_pin/engines/vulkan_tf/src/nemochonk_dflash2.zig:81-210,
// nemochonk_dflash2_config.zig, nemochonk_dflash2_decode.zig):
//   - per-layer K/V rings use the span/ring plan from dflash2_span_ring_plan()
//   - prompt/decode absorption uses ABSORB_MAX = 256-row batches and the
//     pinned fcx/hctx/kv_abs workspaces
//   - draft scratch, selector and head workspaces use the pinned 16-row block
//     and 15-slot selector geometry
//   - the target tap ring is borrowed from the target (the engine already
//     allocates d_dflash2_taps); its row capacity is max_tap_rows, which the
//     caller must pass explicitly as the target's actual max_chunk() (engine
//     Tmax; observed 256/1024/2048/4096). There is no implicit default and zero
//     fails closed.
//
// Scope and exclusions (fail-closed):
//   - Linear mode only. Tree mode is not supported: tree_parents, gather_idx,
//     tap_gather (winning-path tap gather), tree walk/DFS plan buffers and the
//     tree kernel are excluded; tree_mode=true is rejected.
//   - KV ring snapshots (saveSnap/restoreSnap / Df2RingSnap copies) are excluded;
//     kv_snapshots=true is rejected.
//   - Shortlist head support is excluded; use_shortlist=true is rejected. The
//     published single-GPU path uses the full vocab head (head_vocab=vocab).
//   - Weights are planned separately by nc_dflash2_weights.hpp. Target model
//     buffers (including the target-owned head projection scratch required by
//     the K-quant head contract there) and verify-window / five-draft
//     integration are outside this plan (nc_verify_plan.hpp remains planning
//     only); no five-draft verification integration is implied. GPU
//     count/placement checks remain in nc_dflash2_taps.hpp and engine load;
//     this host plan sizes draft buffers and the borrowed target tap ring only.
//   - No CUDA types, allocations, launches or runtime wiring live here.
//
// Ownership and lifetime:
//   - DraftDevice entries are allocated/owned by the draft object on device and
//     live from draft init to draft deinit. They are reused across calls;
//     reset() resets only the logical ring range (from/end), not storage.
//   - DraftHostMapped entries are host buffers owned by the draft object: the
//     mapped state bound to compute pipelines (ids, seq, probs) and the staging
//     image the gather writes (emb_rows_host). They must be device-visible with
//     the pinned flush/invalidate discipline; they persist with the draft.
//     Exception: Dflash2BufferPlanOptions::seq_probs_device_local plans seq and
//     probs as DraftDevice instead, so a caller that copies across explicitly
//     (the draft probe) needs no mapped-visibility property for them. ids and
//     emb_rows_host stay mapped in both shapes.
//   - TargetTapRing is owned by the target (target load to unload) and borrowed
//     by the draft absorb path. Per nc_dflash2_taps.hpp it is valid only for the
//     immediately consumed single-chunk forward and is stale after reset/reuse/
//     failure/next forward; no prompt retention is added by this plan.
//   - Borrowed tap accounting: taps_buf bytes are counted once in
//     target_borrowed_bytes and in total_bytes, never in draft_owned_device_bytes
//     or draft_owned_host_bytes. total_bytes = draft_owned_device_bytes +
//     draft_owned_host_bytes + target_borrowed_bytes. Callers projecting target
//     plus draft VRAM must not add the target tap allocation a second time.
//   - Entries are separate allocations with no aliasing. Inside the kernels,
//     conv_add_norm reads and writes resid in place and resid must not alias any
//     other buffer (nc_dflash2_draft.hpp). All device allocations require
//     256-byte alignment (which satisfies every pinned access minimum); host
//     mapped allocations require the alignment their own entry declares, 4 bytes
//     for the ids/seq/probs state and 8 for the staged embedding rows. The staged
//     rows are the host side of the 98304-byte image nc_dflash2_draft_step.hpp
//     requires, so they live here and not in the device emb_rows buffer.
//     min_alignment_bytes records the documented consuming-primitive access
//     minimum (2, 4, 8 or 16; po requires 16; taps_buf keeps 8-byte BF16 block
//     alignment conservatively).
//
// Validation covers published geometry, dtype, tap, selector and layer
// schedule fields that affect sizing or supported mode; full checkpoint config
// parsing remains dflash2_config_parse(). All geometry products and the running
// total are overflow-checked; failure leaves the output plan untouched. Absorb
// batching is ceil(total_rows / 256) computed without overflow. Prompt chunk
// retention decisions remain in dflash2_prompt_chunk_plan() from
// nc_dflash2_config.hpp.
#pragma once

#include "strata/nemochonk/nc_dflash2_config.hpp"
#include "strata/nemochonk/nc_dflash2_taps.hpp"

#include <cstdint>
#include <initializer_list>
#include <string>
#include <vector>

namespace strata::nemochonk {

inline constexpr uint64_t nc_dflash2_absorb_max_rows = 256;
inline constexpr uint64_t nc_dflash2_linear_draft_rows = (uint64_t)nc_dflash2_block_size;
inline constexpr uint64_t nc_dflash2_linear_draft_slots = nc_dflash2_linear_draft_rows - 1;
inline constexpr uint64_t nc_dflash2_buffer_device_alignment_bytes = 256;
inline constexpr uint64_t nc_dflash2_buffer_host_alignment_bytes = 4;
// The staged draft embedding rows are consumed as 8-byte BF16 blocks, so they ask for more than
// the mapped state does. It is the same minimum nc_dflash2_draft_step.hpp enforces on the
// staging pair (nc_dflash2_draft_step_embed_alignment_bytes).
inline constexpr uint64_t nc_dflash2_buffer_host_stage_alignment_bytes = 8;
inline constexpr uint64_t nc_dflash2_selector_topk_chunk = 2048;
inline constexpr uint64_t nc_dflash2_selector_join_capacity = 4096;

enum class Dflash2BufferCategory : uint8_t {
    KvRing,
    TapCapture,
    Absorb,
    DraftScratch,
    Head,
    Selector,
    HostState,
};

enum class Dflash2BufferOwnership : uint8_t {
    DraftDevice,
    DraftHostMapped,
    TargetTapRing,
};

enum class Dflash2BufferLifetime : uint8_t {
    DraftObject,
    TargetObject,
};

struct Dflash2BufferEntry {
    std::string name;
    Dflash2BufferCategory category = Dflash2BufferCategory::DraftScratch;
    Dflash2BufferOwnership ownership = Dflash2BufferOwnership::DraftDevice;
    Dflash2BufferLifetime lifetime = Dflash2BufferLifetime::DraftObject;
    int layer = -1;
    uint64_t elements = 0;
    uint64_t element_bytes = 0;
    uint64_t bytes = 0;
    uint64_t min_alignment_bytes = 0;
    uint64_t allocation_alignment_bytes = 0;
};

struct Dflash2BufferPlanOptions {
    uint64_t max_tap_rows = 0;
    bool tree_mode = false;
    bool kv_snapshots = false;
    bool use_shortlist = false;
    // Opt-in: plan the seq and probs state as ordinary device buffers instead of mapped host
    // buffers. The draft probe then publishes seq[0] with a host-to-device copy and copies the
    // results back into its own host staging, so no mapped-visibility property is assumed.
    // Default false keeps the published plan byte-identical.
    bool seq_probs_device_local = false;
};

struct Dflash2BufferPlan {
    Dflash2SpanRingPlan span;
    uint64_t absorb_batch_rows = 0;
    uint64_t max_tap_rows = 0;
    uint64_t max_tap_absorb_batches = 0;
    uint64_t head_vocab = 0;
    uint64_t chunks = 0;
    uint64_t total_bytes = 0;
    uint64_t draft_owned_device_bytes = 0;
    uint64_t draft_owned_host_bytes = 0;
    uint64_t target_borrowed_bytes = 0;
    std::vector<Dflash2BufferEntry> entries;
};

inline uint64_t dflash2_absorb_batch_count(uint64_t total_rows) noexcept {
    return total_rows / nc_dflash2_absorb_max_rows +
           (total_rows % nc_dflash2_absorb_max_rows != 0 ? 1u : 0u);
}

namespace dflash2_buffer_detail {

// Half-open range intersection on absolute addresses. A range that would wrap the
// address space is treated as overlapping, because its extent cannot be trusted.
// Every DFlash2 host header that needs this rule uses this definition; it lives
// here so the wrappers, the plans and the buffer owner cannot drift apart.
inline bool ranges_overlap(uintptr_t a_base, uint64_t a_bytes,
                           uintptr_t b_base, uint64_t b_bytes) noexcept {
    if (a_bytes == 0 || b_bytes == 0) return false;
    // Both guards matter: the first rejects a last byte past the address space, the
    // second rejects a range that ends exactly at its top, where a_base + a_bytes
    // would wrap to 0 and compare as disjoint from everything.
    if (a_bytes - 1 > UINTPTR_MAX - a_base || b_bytes - 1 > UINTPTR_MAX - b_base)
        return true;
    if (a_bytes > UINTPTR_MAX - a_base || b_bytes > UINTPTR_MAX - b_base)
        return true;
    const uintptr_t a_end = a_base + a_bytes;
    const uintptr_t b_end = b_base + b_bytes;
    return a_base < b_end && b_base < a_end;
}

inline bool mul_checked(uint64_t a, uint64_t b, uint64_t& out) noexcept {
    if (a != 0 && b > UINT64_MAX / a) return false;
    out = a * b;
    return true;
}

inline bool add_checked(uint64_t a, uint64_t b, uint64_t& out) noexcept {
    if (b > UINT64_MAX - a) return false;
    out = a + b;
    return true;
}

inline bool validate_published_geometry(const Dflash2Config& cfg, std::string& msg) {
    auto bad = [&](const std::string& m) { msg = m; return false; };
    if (cfg.tap_mode != Dflash2TapMode::BlockReadout) return bad("unsupported tap_mode");
    if (cfg.conv_group_size != nc_dflash2_conv_group_size) return bad("unsupported conv_group_size");
    if (cfg.conv_kernel_size != nc_dflash2_conv_kernel_size) return bad("unsupported conv_kernel_size");
    if (cfg.selector_rank != nc_dflash2_selector_rank) return bad("unsupported selector_rank");
    if (cfg.selector_top_k != nc_dflash2_selector_top_k) return bad("unsupported selector_top_k");
    if (cfg.final_logit_softcapping != 0.0f) return bad("unsupported final_logit_softcapping");
    if (cfg.hidden_size != nc_dflash2_hidden_size) return bad("unsupported hidden_size");
    if (cfg.intermediate_size != nc_dflash2_intermediate_size) return bad("unsupported intermediate_size");
    if (cfg.num_attention_heads != nc_dflash2_attention_heads) return bad("unsupported num_attention_heads");
    if (cfg.num_key_value_heads != nc_dflash2_key_value_heads) return bad("unsupported num_key_value_heads");
    if (cfg.head_dim != nc_dflash2_head_dim) return bad("unsupported head_dim");
    if (cfg.num_hidden_layers != nc_dflash2_layers) return bad("unsupported num_hidden_layers");
    if (cfg.num_target_layers != nc_dflash2_target_layers) return bad("unsupported num_target_layers");
    if (cfg.vocab_size != nc_dflash2_vocab_size) return bad("unsupported vocab_size");
    if (cfg.draft_vocab_size != nc_dflash2_vocab_size) return bad("unsupported draft_vocab_size");
    if (cfg.hidden_act != "silu") return bad("unsupported hidden_act");
    if (cfg.dtype != "bfloat16") return bad("unsupported dtype");
    if (cfg.is_causal) return bad("is_causal must be false for block readout");
    if (cfg.attention_bias) return bad("unsupported attention_bias");
    if (cfg.tie_word_embeddings) return bad("unsupported tie_word_embeddings");
    if (cfg.num_taps() != nc_dflash2_tap_count) return bad("unsupported target tap count");
    for (int i = 0; i < nc_dflash2_tap_count; ++i) {
        if (cfg.target_layer_ids[(size_t)i] != nc_dflash2_target_taps[i])
            return bad("unsupported target_layer_ids");
    }
    return true;
}

} // namespace dflash2_buffer_detail

inline bool dflash2_buffer_plan(const Dflash2Config& cfg, const Dflash2BufferPlanOptions& opts,
                                Dflash2BufferPlan& out, std::string& err) {
    auto fail = [&](const std::string& m) { err = "buffer plan: " + m; return false; };
    if (opts.tree_mode) return fail("tree mode is not supported (published linear mode only)");
    if (opts.kv_snapshots) return fail("KV ring snapshots are not supported");
    if (opts.use_shortlist) return fail("shortlist head is not supported");
    if (opts.max_tap_rows == 0)
        return fail("max_tap_rows must be the target's explicit max_chunk() row capacity (got 0)");

    Dflash2SpanRingPlan span;
    if (!dflash2_span_ring_plan(cfg, span, err)) return false;
    std::string geom_msg;
    if (!dflash2_buffer_detail::validate_published_geometry(cfg, geom_msg)) return fail(geom_msg);

    const uint64_t H = (uint64_t)cfg.hidden_size;
    const uint64_t ffn = (uint64_t)cfg.intermediate_size;
    const uint64_t heads = (uint64_t)cfg.num_attention_heads;
    const uint64_t kv_heads = (uint64_t)cfg.num_key_value_heads;
    const uint64_t ranks = (uint64_t)cfg.selector_rank;
    const uint64_t top = (uint64_t)cfg.selector_top_k;
    const uint64_t vocab = (uint64_t)cfg.vocab_size;
    const uint64_t layers = (uint64_t)cfg.num_hidden_layers;
    const uint64_t draft_rows = (uint64_t)cfg.block_size;
    const uint64_t draft_slots = draft_rows - 1;
    const uint64_t absorb = nc_dflash2_absorb_max_rows;
    const uint64_t max_blocks = (uint64_t)span.max_key_blocks;

    uint64_t qw = 0;
    uint64_t kvw = 0;
    uint64_t two_kvw = 0;
    uint64_t qkv_width = 0;
    uint64_t conv_groups = 0;
    uint64_t dyn = 0;
    if (!dflash2_buffer_detail::mul_checked(heads, (uint64_t)cfg.head_dim, qw))
        return fail("q width overflow");
    if (!dflash2_buffer_detail::mul_checked(kv_heads, (uint64_t)cfg.head_dim, kvw))
        return fail("kv width overflow");
    if (!dflash2_buffer_detail::mul_checked(2, kvw, two_kvw))
        return fail("qkv width overflow");
    if (!dflash2_buffer_detail::add_checked(qw, two_kvw, qkv_width))
        return fail("qkv width overflow");
    conv_groups = H / (uint64_t)cfg.conv_group_size;
    uint64_t conv_span = 0;
    if (!dflash2_buffer_detail::mul_checked(2, (uint64_t)cfg.conv_kernel_size, conv_span) ||
        !dflash2_buffer_detail::mul_checked(conv_span, conv_groups, dyn))
        return fail("conv dyn width overflow");

    uint64_t chunks_num = 0;
    uint64_t chunks = 0;
    uint64_t chunks_top = 0;
    if (!dflash2_buffer_detail::add_checked(vocab, nc_dflash2_selector_topk_chunk - 1, chunks_num))
        return fail("selector chunk count overflow");
    chunks = chunks_num / nc_dflash2_selector_topk_chunk;
    if (chunks == 0) return fail("selector chunk count must be positive");
    if (!dflash2_buffer_detail::mul_checked(chunks, top, chunks_top)) return fail("selector chunk overflow");
    if (chunks_top > nc_dflash2_selector_join_capacity)
        return fail("selector chunk capacity exceeds join limit");

    Dflash2BufferPlan p;
    p.span = span;
    p.absorb_batch_rows = absorb;
    p.max_tap_rows = opts.max_tap_rows;
    p.max_tap_absorb_batches = dflash2_absorb_batch_count(opts.max_tap_rows);
    p.head_vocab = vocab;
    p.chunks = chunks;

    auto calc = [&](const char* what, std::initializer_list<uint64_t> factors, uint64_t& out_elems) -> bool {
        uint64_t v = 1;
        for (uint64_t f : factors) {
            if (!dflash2_buffer_detail::mul_checked(v, f, v))
                return fail(std::string(what) + " element count overflow");
        }
        out_elems = v;
        return true;
    };

    auto add_entry = [&](const std::string& name, Dflash2BufferCategory cat,
                         Dflash2BufferOwnership own, Dflash2BufferLifetime life, int layer,
                         uint64_t elements, uint64_t element_bytes, uint64_t min_align,
                         uint64_t alloc_align) -> bool {
        if (elements == 0 || element_bytes == 0) return fail(name + " has an empty size");
        if (alloc_align == 0 || alloc_align < min_align)
            return fail(name + " alignment is not satisfiable");
        uint64_t bytes = 0;
        if (!dflash2_buffer_detail::mul_checked(elements, element_bytes, bytes))
            return fail(name + " byte size overflow");
        Dflash2BufferEntry e;
        e.name = name;
        e.category = cat;
        e.ownership = own;
        e.lifetime = life;
        e.layer = layer;
        e.elements = elements;
        e.element_bytes = element_bytes;
        e.bytes = bytes;
        e.min_alignment_bytes = min_align;
        e.allocation_alignment_bytes = alloc_align;
        p.entries.push_back(e);
        uint64_t next = 0;
        if (!dflash2_buffer_detail::add_checked(p.total_bytes, bytes, next))
            return fail("total bytes overflow");
        p.total_bytes = next;
        // The bucket follows the entry's ownership, so opts.seq_probs_device_local moves the 64
        // and 60 state bytes from draft_owned_host_bytes to draft_owned_device_bytes with no
        // separate accounting.
        uint64_t* bucket = own == Dflash2BufferOwnership::DraftDevice
            ? &p.draft_owned_device_bytes
            : own == Dflash2BufferOwnership::DraftHostMapped
                ? &p.draft_owned_host_bytes
                : &p.target_borrowed_bytes;
        if (!dflash2_buffer_detail::add_checked(*bucket, bytes, next))
            return fail("ownership bytes overflow");
        *bucket = next;
        return true;
    };

    for (int i = 0; i < nc_dflash2_layers; ++i) {
        uint64_t ring_elems = 0;
        if (!calc("ring", { (uint64_t)span.layer[i].ring, kvw }, ring_elems)) return false;
        const std::string suffix = std::to_string(i);
        if (!add_entry("k_ring." + suffix, Dflash2BufferCategory::KvRing,
                       Dflash2BufferOwnership::DraftDevice, Dflash2BufferLifetime::DraftObject, i,
                       ring_elems, 2, 8, nc_dflash2_buffer_device_alignment_bytes)) return false;
        if (!add_entry("v_ring." + suffix, Dflash2BufferCategory::KvRing,
                       Dflash2BufferOwnership::DraftDevice, Dflash2BufferLifetime::DraftObject, i,
                       ring_elems, 2, 8, nc_dflash2_buffer_device_alignment_bytes)) return false;
    }

    uint64_t tap_elems = 0;
    if (!calc("taps_buf", { opts.max_tap_rows, (uint64_t)nc_dflash2_tap_row_elems() }, tap_elems))
        return false;
    if (!add_entry("taps_buf", Dflash2BufferCategory::TapCapture,
                   Dflash2BufferOwnership::TargetTapRing, Dflash2BufferLifetime::TargetObject, -1,
                   tap_elems, 2, 8, nc_dflash2_buffer_device_alignment_bytes)) return false;

    uint64_t absorb_h_elems = 0;
    if (!calc("absorb_h", { absorb, H }, absorb_h_elems)) return false;
    if (!add_entry("fcx", Dflash2BufferCategory::Absorb, Dflash2BufferOwnership::DraftDevice,
                   Dflash2BufferLifetime::DraftObject, -1, absorb_h_elems, 2, 8,
                   nc_dflash2_buffer_device_alignment_bytes)) return false;
    if (!add_entry("hctx", Dflash2BufferCategory::Absorb, Dflash2BufferOwnership::DraftDevice,
                   Dflash2BufferLifetime::DraftObject, -1, absorb_h_elems, 2, 8,
                   nc_dflash2_buffer_device_alignment_bytes)) return false;
    uint64_t kv_abs_elems = 0;
    if (!calc("kv_abs", { layers, absorb, 2, kvw }, kv_abs_elems)) return false;
    if (!add_entry("kv_abs", Dflash2BufferCategory::Absorb, Dflash2BufferOwnership::DraftDevice,
                   Dflash2BufferLifetime::DraftObject, -1, kv_abs_elems, 2, 2,
                   nc_dflash2_buffer_device_alignment_bytes)) return false;

    uint64_t e = 0;
    if (!calc("resid", { draft_rows, H }, e)) return false;
    if (!add_entry("resid", Dflash2BufferCategory::DraftScratch,
                   Dflash2BufferOwnership::DraftDevice, Dflash2BufferLifetime::DraftObject, -1,
                   e, 4, 4, nc_dflash2_buffer_device_alignment_bytes)) return false;
    if (!calc("x", { draft_rows, H }, e)) return false;
    if (!add_entry("x", Dflash2BufferCategory::DraftScratch, Dflash2BufferOwnership::DraftDevice,
                   Dflash2BufferLifetime::DraftObject, -1, e, 2, 8,
                   nc_dflash2_buffer_device_alignment_bytes)) return false;
    if (!calc("xc", { draft_rows, H }, e)) return false;
    if (!add_entry("xc", Dflash2BufferCategory::DraftScratch, Dflash2BufferOwnership::DraftDevice,
                   Dflash2BufferLifetime::DraftObject, -1, e, 2, 8,
                   nc_dflash2_buffer_device_alignment_bytes)) return false;
    if (!calc("dyn", { draft_rows, dyn }, e)) return false;
    if (!add_entry("dyn", Dflash2BufferCategory::DraftScratch, Dflash2BufferOwnership::DraftDevice,
                   Dflash2BufferLifetime::DraftObject, -1, e, 2, 2,
                   nc_dflash2_buffer_device_alignment_bytes)) return false;
    if (!calc("qkv", { draft_rows, qkv_width }, e)) return false;
    if (!add_entry("qkv", Dflash2BufferCategory::DraftScratch, Dflash2BufferOwnership::DraftDevice,
                   Dflash2BufferLifetime::DraftObject, -1, e, 2, 2,
                   nc_dflash2_buffer_device_alignment_bytes)) return false;
    if (!calc("q", { draft_rows, qw }, e)) return false;
    if (!add_entry("q", Dflash2BufferCategory::DraftScratch, Dflash2BufferOwnership::DraftDevice,
                   Dflash2BufferLifetime::DraftObject, -1, e, 2, 8,
                   nc_dflash2_buffer_device_alignment_bytes)) return false;
    // Embedding rows gathered for the draft block: one row per draft row, hidden-wide BF16.
    // Separate from x because the gather writes it and conv_add_norm reads x in place.
    if (!calc("emb_rows", { draft_rows, H }, e)) return false;
    if (!add_entry("emb_rows", Dflash2BufferCategory::DraftScratch,
                   Dflash2BufferOwnership::DraftDevice, Dflash2BufferLifetime::DraftObject, -1,
                   e, 2, 8, nc_dflash2_buffer_device_alignment_bytes)) return false;

    if (!calc("pm", { heads, draft_rows, max_blocks }, e)) return false;
    if (!add_entry("pm", Dflash2BufferCategory::DraftScratch, Dflash2BufferOwnership::DraftDevice,
                   Dflash2BufferLifetime::DraftObject, -1, e, 4, 4,
                   nc_dflash2_buffer_device_alignment_bytes)) return false;
    if (!add_entry("pl", Dflash2BufferCategory::DraftScratch, Dflash2BufferOwnership::DraftDevice,
                   Dflash2BufferLifetime::DraftObject, -1, e, 4, 4,
                   nc_dflash2_buffer_device_alignment_bytes)) return false;
    if (!calc("po", { heads, draft_rows, max_blocks, (uint64_t)nc_dflash2_head_dim }, e)) return false;
    if (!add_entry("po", Dflash2BufferCategory::DraftScratch, Dflash2BufferOwnership::DraftDevice,
                   Dflash2BufferLifetime::DraftObject, -1, e, 4, 16,
                   nc_dflash2_buffer_device_alignment_bytes)) return false;
    if (!calc("attn", { draft_rows, qw }, e)) return false;
    if (!add_entry("attn", Dflash2BufferCategory::DraftScratch, Dflash2BufferOwnership::DraftDevice,
                   Dflash2BufferLifetime::DraftObject, -1, e, 2, 8,
                   nc_dflash2_buffer_device_alignment_bytes)) return false;
    if (!calc("y", { draft_rows, H }, e)) return false;
    if (!add_entry("y", Dflash2BufferCategory::DraftScratch, Dflash2BufferOwnership::DraftDevice,
                   Dflash2BufferLifetime::DraftObject, -1, e, 2, 8,
                   nc_dflash2_buffer_device_alignment_bytes)) return false;
    if (!calc("gu", { draft_rows, 2, ffn }, e)) return false;
    if (!add_entry("gu", Dflash2BufferCategory::DraftScratch, Dflash2BufferOwnership::DraftDevice,
                   Dflash2BufferLifetime::DraftObject, -1, e, 2, 8,
                   nc_dflash2_buffer_device_alignment_bytes)) return false;
    if (!calc("act", { draft_rows, ffn }, e)) return false;
    if (!add_entry("act", Dflash2BufferCategory::DraftScratch, Dflash2BufferOwnership::DraftDevice,
                   Dflash2BufferLifetime::DraftObject, -1, e, 2, 8,
                   nc_dflash2_buffer_device_alignment_bytes)) return false;

    if (!calc("logits", { draft_slots, vocab }, e)) return false;
    if (!add_entry("logits", Dflash2BufferCategory::Head, Dflash2BufferOwnership::DraftDevice,
                   Dflash2BufferLifetime::DraftObject, -1, e, 2, 2,
                   nc_dflash2_buffer_device_alignment_bytes)) return false;
    if (!calc("hid", { draft_slots, ranks }, e)) return false;
    if (!add_entry("hid", Dflash2BufferCategory::Selector, Dflash2BufferOwnership::DraftDevice,
                   Dflash2BufferLifetime::DraftObject, -1, e, 2, 2,
                   nc_dflash2_buffer_device_alignment_bytes)) return false;
    if (!calc("pval", { draft_slots, chunks, top }, e)) return false;
    if (!add_entry("pval", Dflash2BufferCategory::Selector, Dflash2BufferOwnership::DraftDevice,
                   Dflash2BufferLifetime::DraftObject, -1, e, 4, 4,
                   nc_dflash2_buffer_device_alignment_bytes)) return false;
    if (!add_entry("pid", Dflash2BufferCategory::Selector, Dflash2BufferOwnership::DraftDevice,
                   Dflash2BufferLifetime::DraftObject, -1, e, 4, 4,
                   nc_dflash2_buffer_device_alignment_bytes)) return false;
    if (!calc("tval", { draft_slots, top }, e)) return false;
    if (!add_entry("tval", Dflash2BufferCategory::Selector, Dflash2BufferOwnership::DraftDevice,
                   Dflash2BufferLifetime::DraftObject, -1, e, 4, 4,
                   nc_dflash2_buffer_device_alignment_bytes)) return false;
    if (!add_entry("tid", Dflash2BufferCategory::Selector, Dflash2BufferOwnership::DraftDevice,
                   Dflash2BufferLifetime::DraftObject, -1, e, 4, 4,
                   nc_dflash2_buffer_device_alignment_bytes)) return false;

    if (!calc("ids", { draft_rows }, e)) return false;
    if (!add_entry("ids", Dflash2BufferCategory::HostState, Dflash2BufferOwnership::DraftHostMapped,
                   Dflash2BufferLifetime::DraftObject, -1, e, 4, 4,
                   nc_dflash2_buffer_host_alignment_bytes)) return false;
    // seq and probs are the two state buffers the draft step reads the walk's output from. They are
    // the only entries opts.seq_probs_device_local can move to the device; ids stays mapped so the
    // mapped allocation path is still exercised by the default plan.
    const Dflash2BufferOwnership state_own = opts.seq_probs_device_local
        ? Dflash2BufferOwnership::DraftDevice
        : Dflash2BufferOwnership::DraftHostMapped;
    const uint64_t state_align = opts.seq_probs_device_local
        ? nc_dflash2_buffer_device_alignment_bytes
        : nc_dflash2_buffer_host_alignment_bytes;
    if (!calc("seq", { draft_rows }, e)) return false;
    if (!add_entry("seq", Dflash2BufferCategory::HostState, state_own,
                   Dflash2BufferLifetime::DraftObject, -1, e, 4, 4, state_align)) return false;
    if (!calc("probs", { draft_slots }, e)) return false;
    if (!add_entry("probs", Dflash2BufferCategory::HostState, state_own,
                   Dflash2BufferLifetime::DraftObject, -1, e, 4, 4, state_align)) return false;

    // The host side of the draft step's staging image: 16 rows of 3072 BF16, exactly
    // nc_dflash2_draft_step_embed_bytes. It is a separate allocation from the device emb_rows
    // buffer, so the gather's host image is never a device pointer and vice versa.
    if (!calc("emb_rows_host", { draft_rows, H }, e)) return false;
    if (!add_entry("emb_rows_host", Dflash2BufferCategory::DraftScratch,
                   Dflash2BufferOwnership::DraftHostMapped, Dflash2BufferLifetime::DraftObject,
                   -1, e, 2, nc_dflash2_buffer_host_stage_alignment_bytes,
                   nc_dflash2_buffer_host_stage_alignment_bytes)) return false;

    out = p;
    return true;
}

} // namespace strata::nemochonk
