// engine/include/strata/nemochonk/nc_dflash2_block_wrapper.hpp
//
// CUDA-free validation and planning for the standalone one-layer DFlash2 draft
// block wrapper (pinned TensorFold nemochonk_dflash2.zig:307-475). A call
// validates one layer (0..4) for rows=16 at absolute position anchor with
// caller-owned from, derives lo/hi/first/blocks/span/ring/use_rope, and binds
// the next layer's input_layernorm (layers[i+1].input_layernorm for i<4) or the
// global norm (i==4). Layer 0 embed_norm, ids/seq/probs initialization, head,
// hproj, selector, target views, taps, allocations, ring reset and engine
// runtime wiring are outside this wrapper.
//
// Pinned order: attn_conv_kernel_projection linear -> conv(side=0) -> qkv_fused
// linear -> prep -> attend (direct attn when blocks==1) -> attend_merge when
// blocks>1 -> o_proj linear -> conv_add_norm(post_attention_layernorm) ->
// mlp_conv_kernel_projection linear -> conv(side=0) -> gate_up_fused linear ->
// swiglu -> down_proj linear -> conv_add_norm(next_norm). Six BF16 nc_linear
// calls all pass scratch=nullptr, A_act_img=nullptr, act_scratch=nullptr and
// scratch_elems=0. No bit-exact parity with pinned WMMA128 is claimed: CUDA
// sm_80+ uses BF16 tensor cores, sm_70+ can use WMMA when K%32==0 and A/W are
// 16-byte aligned, and otherwise (including gfx906 HIP) each linear falls back
// to four 4-row GEMV launches (24 per layer). A null stream is accepted as the
// default stream; the device wrapper rejects only a null cuBLAS handle.
//
// Validation fails closed before any launch and leaves the output plan
// untouched: published config/span/ring plus rms_norm_eps, rope_theta,
// max_position_embeddings, no_rope_layers and mask_token_id checks; layer
// 0..4 and rows=16; from<=anchor; u32 overflow for anchor+rows and last block;
// lo/hi/first/blocks/ring, grid and product overflow checks matching every
// primitive launcher; prep stride/offset coverage; six BF16 linear weights
// (qtype BF16, !is_fp8, exact N/K, 16-byte aligned, slab-contained); selected
// layer norms, conv base kernels and deterministic next_norm; null, 16-byte
// alignment for linear A/C buffers, 8-byte for conv/attend 4-channel BF16,
// 4-byte for resid/pm/pl, 16-byte for po; declared capacities; and pairwise
// disjointness of all accessed ranges. pm/pl/po are ignored when blocks==1 and
// required (with capacity for the actual blocks) when blocks>1. Unused layer
// views (notably kv_fused, which intentionally overlaps qkv_fused), unused slab
// capacity, allocator slack and other tensors in the same allocation are not
// checked and remain caller preconditions.
//
// State and failures: host validation failure means zero launches and zero
// wrapper state change. Once validation passes, launches are requested
// asynchronously; true means only that all launches were requested, never that
// they ran or succeeded. There is no sync, error query, allocation, rollback or
// from/end mutation. Any post-launch failure can leave used scratch buffers and
// the layer's ring slots poisoned; the caller owns stream-boundary error checks
// and must reset/re-absorb rings and scratch before reuse. nc_check_cublas can
// abort on FP32-path cuBLAS errors; BF16 cuBLAS statuses are ignored and GEMV
// launches are unchecked.
#pragma once

#include "strata/nemochonk/nc_dflash2_buffers.hpp"
#include "strata/nemochonk/nc_dflash2_config.hpp"
#include "strata/nemochonk/nc_dflash2_weights.hpp"

#include <cmath>
#include <cstdint>
#include <string>

namespace strata::nemochonk {

struct Dflash2BlockOptions {
    int layer = -1;
    int rows = 0;
    uint32_t anchor = 0;
    uint32_t from = 0;
};

struct Dflash2BlockLinearActuals {
    const void* bf16 = nullptr;
    const void* raw = nullptr;
    const void* e8m0 = nullptr;
    int64_t rows = 0;
    int64_t cols = 0;
    NcQuantType qtype = NcQuantType::UNKNOWN;
    bool is_fp8 = false;
};

struct Dflash2BlockLayerWeightsActuals {
    const void* input_layernorm = nullptr;
    const void* post_attention_layernorm = nullptr;
    Dflash2BlockLinearActuals qkv_fused;
    Dflash2BlockLinearActuals kv_fused;
    Dflash2BlockLinearActuals o_proj;
    const void* q_norm = nullptr;
    const void* k_norm = nullptr;
    Dflash2BlockLinearActuals gate_up_fused;
    Dflash2BlockLinearActuals down_proj;
    const void* attention_conv_base_kernel = nullptr;
    Dflash2BlockLinearActuals attention_conv_kernel_projection;
    const void* mlp_conv_base_kernel = nullptr;
    Dflash2BlockLinearActuals mlp_conv_kernel_projection;
};

struct Dflash2BlockWeightsActuals {
    const void* slab = nullptr;
    uint64_t slab_bytes = 0;
    const void* global_norm = nullptr;
    Dflash2BlockLayerWeightsActuals layers[nc_dflash2_layers];
};

struct Dflash2BlockBufferActuals {
    void* resid = nullptr;
    uint64_t resid_bytes = 0;
    void* x = nullptr;
    uint64_t x_bytes = 0;
    void* xc = nullptr;
    uint64_t xc_bytes = 0;
    void* dyn = nullptr;
    uint64_t dyn_bytes = 0;
    void* qkv = nullptr;
    uint64_t qkv_bytes = 0;
    void* q = nullptr;
    uint64_t q_bytes = 0;
    void* pm = nullptr;
    uint64_t pm_bytes = 0;
    void* pl = nullptr;
    uint64_t pl_bytes = 0;
    void* po = nullptr;
    uint64_t po_bytes = 0;
    void* attn = nullptr;
    uint64_t attn_bytes = 0;
    void* y = nullptr;
    uint64_t y_bytes = 0;
    void* gu = nullptr;
    uint64_t gu_bytes = 0;
    void* act = nullptr;
    uint64_t act_bytes = 0;
    void* k_ring = nullptr;
    uint64_t k_ring_bytes = 0;
    void* v_ring = nullptr;
    uint64_t v_ring_bytes = 0;
};

struct Dflash2BlockPlan {
    int layer = 0;
    int rows = 0;
    uint32_t anchor = 0;
    uint32_t from = 0;
    uint32_t lo = 0;
    uint32_t hi = 0;
    int first = 0;
    int blocks = 0;
    int span = 0;
    int ring = 0;
    bool global_layer = false;
    bool use_rope = false;
    bool next_norm_is_global = false;
    int heads = 0;
    int kv_heads = 0;
    int head_dim = 0;
    int key_block = 0;
    int hidden = 0;
    int intermediate = 0;
    int q_width = 0;
    int kv_width = 0;
    int qkv_width = 0;
    int dyn_width = 0;
    int conv_groups = 0;
    int conv_block = 0;
    int conv_taps = 0;
    float scale = 0.0f;
    float eps = 0.0f;
    float theta = 0.0f;
    uint64_t resid_bytes = 0;
    uint64_t x_bytes = 0;
    uint64_t xc_bytes = 0;
    uint64_t dyn_bytes = 0;
    uint64_t qkv_bytes = 0;
    uint64_t q_bytes = 0;
    uint64_t pm_bytes = 0;
    uint64_t pl_bytes = 0;
    uint64_t po_bytes = 0;
    uint64_t attn_bytes = 0;
    uint64_t y_bytes = 0;
    uint64_t gu_bytes = 0;
    uint64_t act_bytes = 0;
    uint64_t k_ring_bytes = 0;
    uint64_t v_ring_bytes = 0;
    uint64_t post_norm_bytes = 0;
    uint64_t q_norm_bytes = 0;
    uint64_t k_norm_bytes = 0;
    uint64_t conv_base_bytes = 0;
    uint64_t attention_conv_weight_bytes = 0;
    uint64_t qkv_weight_bytes = 0;
    uint64_t o_weight_bytes = 0;
    uint64_t mlp_conv_weight_bytes = 0;
    uint64_t gate_up_weight_bytes = 0;
    uint64_t down_weight_bytes = 0;
};

namespace dflash2_block_detail {

inline bool aligned_to(const void* p, uint64_t align) noexcept {
    if (align == 0 || (align & (align - 1u)) != 0) return false;
    return (reinterpret_cast<uintptr_t>(p) & (align - 1u)) == 0;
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

inline bool ptr_range_fits(const void* base, uint64_t bytes) noexcept {
    const uintptr_t b = reinterpret_cast<uintptr_t>(base);
    return bytes == 0 || bytes - 1 <= UINTPTR_MAX - b;
}

inline bool ranges_overlap(uintptr_t ap, uint64_t a_bytes,
                           uintptr_t bp, uint64_t b_bytes) noexcept {
    if (a_bytes == 0 || b_bytes == 0) return false;
    if (a_bytes - 1 > UINTPTR_MAX - ap || b_bytes - 1 > UINTPTR_MAX - bp)
        return true;
    const uintptr_t a_last = ap + (a_bytes - 1);
    const uintptr_t b_last = bp + (b_bytes - 1);
    return ap <= b_last && bp <= a_last;
}

inline bool within_slab(const void* ptr, uint64_t bytes,
                        const void* slab, uint64_t slab_bytes) noexcept {
    const uintptr_t p = reinterpret_cast<uintptr_t>(ptr);
    const uintptr_t s = reinterpret_cast<uintptr_t>(slab);
    if (!ptr_range_fits(ptr, bytes) || !ptr_range_fits(slab, slab_bytes))
        return false;
    if (p < s || bytes > slab_bytes) return false;
    const uint64_t rel = static_cast<uint64_t>(p - s);
    return rel <= slab_bytes && bytes <= slab_bytes - rel;
}

inline bool bytes_for_product(uint64_t a, uint64_t b, uint64_t elem_bytes,
                                       uint64_t& out) noexcept {
    uint64_t elems = 0;
    return mul_checked(a, b, elems) && mul_checked(elems, elem_bytes, out);
}

inline bool bytes_for_product3(uint64_t a, uint64_t b, uint64_t c,
                               uint64_t elem_bytes, uint64_t& out) noexcept {
    uint64_t elems = 0;
    return mul_checked(a, b, elems) && mul_checked(elems, c, elems) &&
           mul_checked(elems, elem_bytes, out);
}

inline bool bytes_for_product4(uint64_t a, uint64_t b, uint64_t c, uint64_t d,
                               uint64_t elem_bytes, uint64_t& out) noexcept {
    uint64_t elems = 0;
    return mul_checked(a, b, elems) && mul_checked(elems, c, elems) &&
           mul_checked(elems, d, elems) && mul_checked(elems, elem_bytes, out);
}

struct Range {
    const char* name = nullptr;
    uintptr_t begin = 0;
    uint64_t bytes = 0;
};

} // namespace dflash2_block_detail

inline bool dflash2_block_validate(const Dflash2Config& cfg,
                                   const Dflash2BlockOptions& opts,
                                   const Dflash2BlockWeightsActuals& weights,
                                   const Dflash2BlockBufferActuals& buffers,
                                   Dflash2BlockPlan& out,
                                   std::string& err) {
    auto fail = [&](const std::string& m) {
        err = "block wrapper: " + m;
        return false;
    };

    if (opts.layer < 0 || opts.layer >= nc_dflash2_layers)
        return fail("layer must be in [0, " + std::to_string(nc_dflash2_layers - 1) + "]");
    if (opts.rows != nc_dflash2_block_size)
        return fail("one-layer block requires rows=" + std::to_string(nc_dflash2_block_size) +
                    " (got " + std::to_string(opts.rows) + ")");

    Dflash2SpanRingPlan span;
    std::string span_err;
    if (!dflash2_span_ring_plan(cfg, span, span_err)) return fail(span_err);
    std::string geom_msg;
    if (!dflash2_buffer_detail::validate_published_geometry(cfg, geom_msg))
        return fail(geom_msg);
    if (!std::isfinite(cfg.rms_norm_eps) || cfg.rms_norm_eps != 1e-06f)
        return fail("unsupported rms_norm_eps (supported: 1e-06)");
    if (!std::isfinite(cfg.rope_theta) || cfg.rope_theta != 10000.0f)
        return fail("unsupported rope_theta (supported: 10000)");
    if (cfg.max_position_embeddings != nc_dflash2_max_positions)
        return fail("unsupported max_position_embeddings");
    if (cfg.no_rope_layers.size() != 1 || cfg.no_rope_layers[0] != 4)
        return fail("unsupported no_rope_layers (supported: 4)");
    if (cfg.mask_token_id != 999)
        return fail("unsupported mask_token_id (supported: 999)");

    const int layer = opts.layer;
    const int rows = opts.rows;
    const int hidden = cfg.hidden_size;
    const int ffn = cfg.intermediate_size;
    const int heads = cfg.num_attention_heads;
    const int kv_heads = cfg.num_key_value_heads;
    const int head_dim = cfg.head_dim;
    const int key_block = span.key_block;
    const int span_v = span.layer[layer].span;
    const int ring = span.layer[layer].ring;
    const bool global_layer = span.layer[layer].global;
    bool use_rope = true;
    for (int nr : cfg.no_rope_layers) {
        if (nr == layer) use_rope = false;
    }
    const float eps = cfg.rms_norm_eps;
    const float theta = cfg.rope_theta;
    const int q_width = cfg.q_width();
    const int kv_width = cfg.kv_width();
    const int qkv_width = q_width + 2 * kv_width;
    const int conv_groups = hidden / cfg.conv_group_size;
    const int conv_block = cfg.block_size;
    const int conv_taps = cfg.conv_kernel_size;
    const int dyn_width = cfg.conv_width();
    if (hidden <= 0 || ffn <= 0 || heads <= 0 || kv_heads <= 0 ||
        head_dim != 128 || hidden != heads * head_dim)
        return fail("unsupported published block geometry");
    if (q_width <= 0 || kv_width <= 0 || qkv_width <= 0 ||
        conv_groups <= 0 || conv_block <= 0 || conv_taps <= 0 ||
        dyn_width != 2 * conv_taps * conv_groups)
        return fail("unsupported conv/qkv geometry");

    const uint64_t rows64 = static_cast<uint64_t>(rows);
    const uint64_t anchor64 = static_cast<uint64_t>(opts.anchor);
    const uint64_t hi64 = anchor64 + rows64;
    if (hi64 > 0xFFFFFFFFull) return fail("anchor + rows overflows u32");
    if (opts.from > opts.anchor) return fail("from must be <= anchor");
    const uint64_t p1 = anchor64 + 1u;
    const uint64_t win_lo = p1 > static_cast<uint64_t>(span_v)
        ? p1 - static_cast<uint64_t>(span_v)
        : 0u;
    const uint64_t lo64 = win_lo > static_cast<uint64_t>(opts.from)
        ? win_lo
        : static_cast<uint64_t>(opts.from);
    if (span_v <= 0 || key_block <= 0 || ring <= 0)
        return fail("span/ring geometry is not positive");
    if (lo64 >= hi64) return fail("attention lo must be < hi");
    if (static_cast<uint64_t>(ring) < hi64 - lo64)
        return fail("ring does not cover attention range");
    const uint64_t first64 = lo64 / static_cast<uint64_t>(key_block);
    const uint64_t last_block = (hi64 - 1u) / static_cast<uint64_t>(key_block);
    if (last_block < first64)
        return fail("attention last block precedes first");
    const uint64_t blocks64 = last_block - first64 + 1u;
    if (blocks64 == 0 || blocks64 > 65535u)
        return fail("attention blocks out of range");
    if (blocks64 > static_cast<uint64_t>(span.max_key_blocks))
        return fail("attention blocks exceed published max_key_blocks");
    if (first64 > static_cast<uint64_t>(2147483647LL))
        return fail("attention first block out of range");
    const uint64_t last_blk_start =
        (first64 + blocks64 - 1u) * static_cast<uint64_t>(key_block);
    if (last_blk_start > 0xFFFFFFFFull ||
        last_blk_start + static_cast<uint64_t>(key_block) > 0xFFFFFFFFull)
        return fail("last attention block overflows u32");
    const uint32_t lo = static_cast<uint32_t>(lo64);
    const uint32_t hi = static_cast<uint32_t>(hi64);
    const int first = static_cast<int>(first64);
    const int blocks = static_cast<int>(blocks64);

    if (rows <= 0 || rows > 65535) return fail("rows out of conv/prep range");
    if (ring <= 0 || rows > ring) return fail("prep ring does not cover rows");
    if (rows > 65535) return fail("prep rows out of range");
    if (heads <= 0)
        return fail("attention heads out of range");
    if (kv_heads <= 0 || (heads % kv_heads) != 0)
        return fail("attention heads must be divisible by kv_heads");
    if (blocks <= 0 || blocks > 65535) return fail("attention blocks out of range");
    if (key_block <= 0 || first < 0 || ring <= 0)
        return fail("attention block geometry invalid");
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    if (!std::isfinite(scale)) return fail("attention scale is not finite");
    if (span_v <= 0 || opts.from > opts.anchor)
        return fail("attention window/floor invalid");
    if (anchor64 + rows64 > 0xFFFFFFFFull)
        return fail("attention hi overflow");
    if (lo64 != (win_lo > static_cast<uint64_t>(opts.from)
                     ? win_lo
                     : static_cast<uint64_t>(opts.from)))
        return fail("attention lo derivation mismatch");
    if (first64 != lo64 / static_cast<uint64_t>(key_block))
        return fail("attention first block mismatch");
    if (blocks64 != (hi64 - 1u) / static_cast<uint64_t>(key_block) - first64 + 1u)
        return fail("attention block count mismatch");
    const int q_off = 0;
    const int k_off = q_width;
    const int v_off = q_width + kv_width;
    const int stride = qkv_width;
    if (stride <= 0 || q_off < 0 || k_off < 0 || v_off < 0)
        return fail("prep stride/offsets invalid");
    if (!std::isfinite(eps)) return fail("rms_norm_eps is not finite");
    if (use_rope && (!std::isfinite(theta) || theta <= 0.0f))
        return fail("rope_theta must be finite and positive");
    if (static_cast<int64_t>(heads) + static_cast<int64_t>(kv_heads) <= 0 ||
        static_cast<int64_t>(heads) + static_cast<int64_t>(kv_heads) > 2147483647LL)
        return fail("prep units out of range");
    if (anchor64 + rows64 - 1u > 0xFFFFFFFFull)
        return fail("prep positions overflow u32");
    if (static_cast<int64_t>(q_off) + static_cast<int64_t>(heads) * 128 > stride ||
        static_cast<int64_t>(k_off) + static_cast<int64_t>(kv_heads) * 128 > stride ||
        static_cast<int64_t>(v_off) + static_cast<int64_t>(kv_heads) * 128 > stride)
        return fail("prep head offsets exceed qkv stride");

    auto grid_x_ok = [&](int width, int& gx) -> bool {
        if (width <= 0 || (width & 3) != 0) return false;
        const int64_t w4 = static_cast<int64_t>(width) >> 2;
        const int64_t g = (w4 + 255) / 256;
        if (g <= 0 || g > 2147483647LL) return false;
        gx = static_cast<int>(g);
        return true;
    };
    auto conv_geom_ok = [&](int side, int& gx) -> bool {
        if (rows <= 0 || rows > 65535) return false;
        if (!grid_x_ok(hidden, gx)) return false;
        if (conv_block <= 0 || conv_groups <= 0 || (hidden % conv_groups) != 0)
            return false;
        if (conv_taps < 0 || (side != 0 && side != 1)) return false;
        return true;
    };
    auto norm_geom_ok = [&](int width) -> bool {
        if (rows <= 0) return false;
        if (width <= 0 || (width & 3) != 0 || width > 4096) return false;
        return std::isfinite(eps);
    };
    int grid_x = 0;
    if (!conv_geom_ok(0, grid_x)) return fail("conv(side=0) geometry unsupported");
    if (!conv_geom_ok(1, grid_x)) return fail("conv(side=1) geometry unsupported");
    if (!norm_geom_ok(hidden)) return fail("conv_add_norm geometry unsupported");
    if (rows <= 0 || rows > 65535 || !grid_x_ok(ffn, grid_x))
        return fail("swiglu geometry unsupported");

    uint64_t rows_heads = 0;
    uint64_t ring_kv_heads = 0;
    uint64_t q_attn_elems = 0;
    uint64_t ring_kv_elems = 0;
    uint64_t slots = 0;
    uint64_t po_elems = 0;
    if (!dflash2_block_detail::mul_checked(rows64, static_cast<uint64_t>(heads), rows_heads) ||
        !dflash2_block_detail::mul_checked(rows_heads, static_cast<uint64_t>(head_dim), q_attn_elems) ||
        !dflash2_block_detail::mul_checked(static_cast<uint64_t>(ring), static_cast<uint64_t>(kv_heads), ring_kv_heads) ||
        !dflash2_block_detail::mul_checked(ring_kv_heads, static_cast<uint64_t>(head_dim), ring_kv_elems) ||
        !dflash2_block_detail::mul_checked(rows_heads, static_cast<uint64_t>(blocks), slots) ||
        !dflash2_block_detail::mul_checked(slots, static_cast<uint64_t>(head_dim), po_elems))
        return fail("attention size product overflow");

    const uint64_t hidden64 = static_cast<uint64_t>(hidden);
    const uint64_t ffn64 = static_cast<uint64_t>(ffn);
    const uint64_t q_width64 = static_cast<uint64_t>(q_width);
    const uint64_t kv_width64 = static_cast<uint64_t>(kv_width);
    const uint64_t qkv_width64 = static_cast<uint64_t>(qkv_width);
    const uint64_t dyn_width64 = static_cast<uint64_t>(dyn_width);
    const uint64_t head_dim64 = static_cast<uint64_t>(head_dim);
    const uint64_t conv_base64 = static_cast<uint64_t>(2 * conv_taps);
    uint64_t resid_bytes = 0;
    uint64_t x_bytes = 0;
    uint64_t xc_bytes = 0;
    uint64_t dyn_bytes = 0;
    uint64_t qkv_bytes = 0;
    uint64_t q_bytes = 0;
    uint64_t pm_bytes = 0;
    uint64_t pl_bytes = 0;
    uint64_t po_bytes = 0;
    uint64_t attn_bytes = 0;
    uint64_t y_bytes = 0;
    uint64_t gu_bytes = 0;
    uint64_t act_bytes = 0;
    uint64_t k_ring_bytes = 0;
    uint64_t v_ring_bytes = 0;
    if (!dflash2_block_detail::bytes_for_product(rows64, hidden64, 4ULL, resid_bytes) ||
        !dflash2_block_detail::bytes_for_product(rows64, hidden64, 2ULL, x_bytes) ||
        !dflash2_block_detail::bytes_for_product(rows64, hidden64, 2ULL, xc_bytes) ||
        !dflash2_block_detail::bytes_for_product(rows64, dyn_width64, 2ULL, dyn_bytes) ||
        !dflash2_block_detail::bytes_for_product(rows64, qkv_width64, 2ULL, qkv_bytes) ||
        !dflash2_block_detail::bytes_for_product(rows64, q_width64, 2ULL, q_bytes) ||
        !dflash2_block_detail::bytes_for_product(rows64, q_width64, 2ULL, attn_bytes) ||
        !dflash2_block_detail::bytes_for_product(rows64, hidden64, 2ULL, y_bytes) ||
        !dflash2_block_detail::bytes_for_product(rows64, ffn64 * 2ULL, 2ULL, gu_bytes) ||
        !dflash2_block_detail::bytes_for_product(rows64, ffn64, 2ULL, act_bytes) ||
        !dflash2_block_detail::bytes_for_product(static_cast<uint64_t>(ring),
                                                kv_width64, 2ULL, k_ring_bytes) ||
        !dflash2_block_detail::bytes_for_product(static_cast<uint64_t>(ring),
                                                kv_width64, 2ULL, v_ring_bytes))
        return fail("buffer byte size overflow");
    if (blocks > 1) {
        if (!dflash2_block_detail::bytes_for_product3(static_cast<uint64_t>(heads),
                                                      rows64,
                                                      static_cast<uint64_t>(blocks),
                                                      4ULL, pm_bytes) ||
            !dflash2_block_detail::bytes_for_product4(static_cast<uint64_t>(heads),
                                                      rows64,
                                                      static_cast<uint64_t>(blocks),
                                                      head_dim64, 4ULL, po_bytes))
            return fail("attention partial byte size overflow");
        pl_bytes = pm_bytes;
    }

    if (weights.slab == nullptr) return fail("weight slab pointer is null");
    if (!dflash2_block_detail::aligned_to(weights.slab, 16))
        return fail("weight slab base pointer is not 16-byte aligned");
    if (weights.slab_bytes == 0)
        return fail("weight slab byte capacity must be positive");
    if (!dflash2_block_detail::ptr_range_fits(weights.slab, weights.slab_bytes))
        return fail("weight slab range overflow");

    dflash2_block_detail::Range ranges[64] = {};
    int range_count = 0;
    auto add_range = [&](const char* name, uintptr_t begin, uint64_t bytes) -> bool {
        if (range_count >= 64) return fail("internal range table overflow");
        if (bytes == 0) return fail(std::string(name) + " accessed range is empty");
        if (bytes - 1 > UINTPTR_MAX - begin)
            return fail(std::string(name) + " accessed range overflow");
        ranges[range_count].name = name;
        ranges[range_count].begin = begin;
        ranges[range_count].bytes = bytes;
        ++range_count;
        return true;
    };
    auto add_weight_range = [&](const char* name, const void* ptr, uint64_t bytes) -> bool {
        if (ptr == nullptr) return fail(std::string(name) + " pointer is null");
        if (!dflash2_block_detail::aligned_to(ptr, 16))
            return fail(std::string(name) + " pointer is not 16-byte aligned");
        if (!dflash2_block_detail::ptr_range_fits(ptr, bytes))
            return fail(std::string(name) + " range overflow");
        if (!dflash2_block_detail::within_slab(ptr, bytes, weights.slab, weights.slab_bytes))
            return fail(std::string(name) + " lies outside the declared weight slab");
        return add_range(name, reinterpret_cast<uintptr_t>(ptr), bytes);
    };
    auto validate_linear = [&](const char* name, const Dflash2BlockLinearActuals& a,
                               uint64_t n, uint64_t k, uint64_t& out_bytes) -> bool {
        if (a.qtype != NcQuantType::BF16 || a.is_fp8)
            return fail(std::string(name) + " must be BF16 without is_fp8");
        if (a.rows != static_cast<int64_t>(n) || a.cols != static_cast<int64_t>(k))
            return fail(std::string(name) + " dimensions do not match expected [" +
                        std::to_string(n) + ", " + std::to_string(k) + "]");
        if (!dflash2_block_detail::bytes_for_product(n, k, 2ULL, out_bytes))
            return fail(std::string(name) + " byte size overflow");
        return add_weight_range(name, a.bf16, out_bytes);
    };

    const Dflash2BlockLayerWeightsActuals& lw = weights.layers[layer];
    uint64_t attention_conv_weight_bytes = 0;
    uint64_t qkv_weight_bytes = 0;
    uint64_t o_weight_bytes = 0;
    uint64_t mlp_conv_weight_bytes = 0;
    uint64_t gate_up_weight_bytes = 0;
    uint64_t down_weight_bytes = 0;
    uint64_t q_norm_bytes = 0;
    uint64_t k_norm_bytes = 0;
    uint64_t post_norm_bytes = 0;
    uint64_t next_norm_bytes = 0;
    uint64_t conv_base_bytes = 0;
    if (!dflash2_block_detail::bytes_for_product(head_dim64, 1ULL, 2ULL, q_norm_bytes) ||
        !dflash2_block_detail::bytes_for_product(head_dim64, 1ULL, 2ULL, k_norm_bytes) ||
        !dflash2_block_detail::bytes_for_product(hidden64, 1ULL, 2ULL, post_norm_bytes) ||
        !dflash2_block_detail::bytes_for_product(hidden64, 1ULL, 2ULL, next_norm_bytes) ||
        !dflash2_block_detail::bytes_for_product(conv_base64, hidden64, 2ULL, conv_base_bytes))
        return fail("norm/base byte size overflow");

    if (!validate_linear("attention_conv_kernel_projection",
                         lw.attention_conv_kernel_projection,
                         dyn_width64, hidden64, attention_conv_weight_bytes))
        return false;
    if (!validate_linear("qkv_fused", lw.qkv_fused, qkv_width64, hidden64,
                         qkv_weight_bytes))
        return false;
    if (!validate_linear("o_proj", lw.o_proj, hidden64, hidden64,
                         o_weight_bytes))
        return false;
    if (!validate_linear("mlp_conv_kernel_projection",
                         lw.mlp_conv_kernel_projection,
                         dyn_width64, hidden64, mlp_conv_weight_bytes))
        return false;
    if (!validate_linear("gate_up_fused", lw.gate_up_fused, ffn64 * 2ULL,
                         hidden64, gate_up_weight_bytes))
        return false;
    if (!validate_linear("down_proj", lw.down_proj, hidden64, ffn64,
                         down_weight_bytes))
        return false;

    const void* next_norm = layer + 1 < nc_dflash2_layers
        ? weights.layers[layer + 1].input_layernorm
        : weights.global_norm;
    if (!add_weight_range("q_norm", lw.q_norm, q_norm_bytes)) return false;
    if (!add_weight_range("k_norm", lw.k_norm, k_norm_bytes)) return false;
    if (!add_weight_range("post_attention_layernorm", lw.post_attention_layernorm,
                          post_norm_bytes)) return false;
    if (!add_weight_range("next_norm", next_norm, next_norm_bytes)) return false;
    if (!add_weight_range("attention_conv_base_kernel",
                          lw.attention_conv_base_kernel, conv_base_bytes))
        return false;
    if (!add_weight_range("mlp_conv_base_kernel", lw.mlp_conv_base_kernel,
                          conv_base_bytes))
        return false;

    Dflash2BlockBufferActuals const& b = buffers;
    auto check_buffer = [&](const char* name, void* ptr, uint64_t cap,
                            uint64_t required, uint64_t align) -> bool {
        if (ptr == nullptr) return fail(std::string(name) + " pointer is null");
        if (!dflash2_block_detail::aligned_to(ptr, align))
            return fail(std::string(name) + " base pointer is not " +
                        std::to_string(align) + "-byte aligned");
        if (!dflash2_block_detail::ptr_range_fits(ptr, cap))
            return fail(std::string(name) + " capacity range overflow");
        if (cap < required)
            return fail(std::string(name) + " capacity " + std::to_string(cap) +
                        " is smaller than required " + std::to_string(required));
        if (!dflash2_block_detail::ptr_range_fits(ptr, required))
            return fail(std::string(name) + " accessed range overflow");
        return add_range(name, reinterpret_cast<uintptr_t>(ptr), required);
    };

    if (!check_buffer("resid", b.resid, b.resid_bytes, resid_bytes, 4)) return false;
    if (!check_buffer("x", b.x, b.x_bytes, x_bytes, 16)) return false;
    if (!check_buffer("xc", b.xc, b.xc_bytes, xc_bytes, 16)) return false;
    if (!check_buffer("dyn", b.dyn, b.dyn_bytes, dyn_bytes, 16)) return false;
    if (!check_buffer("qkv", b.qkv, b.qkv_bytes, qkv_bytes, 16)) return false;
    if (!check_buffer("q", b.q, b.q_bytes, q_bytes, 8)) return false;
    if (!check_buffer("attn", b.attn, b.attn_bytes, attn_bytes, 16)) return false;
    if (!check_buffer("y", b.y, b.y_bytes, y_bytes, 16)) return false;
    if (!check_buffer("gu", b.gu, b.gu_bytes, gu_bytes, 16)) return false;
    if (!check_buffer("act", b.act, b.act_bytes, act_bytes, 16)) return false;
    if (!check_buffer("k_ring", b.k_ring, b.k_ring_bytes, k_ring_bytes, 8)) return false;
    if (!check_buffer("v_ring", b.v_ring, b.v_ring_bytes, v_ring_bytes, 8)) return false;
    if (blocks > 1) {
        if (!check_buffer("pm", b.pm, b.pm_bytes, pm_bytes, 4)) return false;
        if (!check_buffer("pl", b.pl, b.pl_bytes, pl_bytes, 4)) return false;
        if (!check_buffer("po", b.po, b.po_bytes, po_bytes, 16)) return false;
    }

    for (int i = 0; i < range_count; ++i) {
        for (int j = i + 1; j < range_count; ++j) {
            if (!dflash2_block_detail::ranges_overlap(
                    ranges[i].begin, ranges[i].bytes,
                    ranges[j].begin, ranges[j].bytes))
                continue;
            return fail(std::string(ranges[i].name) + " and " +
                        ranges[j].name + " ranges overlap");
        }
    }

    Dflash2BlockPlan p;
    p.layer = layer;
    p.rows = rows;
    p.anchor = opts.anchor;
    p.from = opts.from;
    p.lo = lo;
    p.hi = hi;
    p.first = first;
    p.blocks = blocks;
    p.span = span_v;
    p.ring = ring;
    p.global_layer = global_layer;
    p.use_rope = use_rope;
    p.next_norm_is_global = (layer + 1 >= nc_dflash2_layers);
    p.heads = heads;
    p.kv_heads = kv_heads;
    p.head_dim = head_dim;
    p.key_block = key_block;
    p.hidden = hidden;
    p.intermediate = ffn;
    p.q_width = q_width;
    p.kv_width = kv_width;
    p.qkv_width = qkv_width;
    p.dyn_width = dyn_width;
    p.conv_groups = conv_groups;
    p.conv_block = conv_block;
    p.conv_taps = conv_taps;
    p.scale = scale;
    p.eps = eps;
    p.theta = theta;
    p.resid_bytes = resid_bytes;
    p.x_bytes = x_bytes;
    p.xc_bytes = xc_bytes;
    p.dyn_bytes = dyn_bytes;
    p.qkv_bytes = qkv_bytes;
    p.q_bytes = q_bytes;
    p.pm_bytes = pm_bytes;
    p.pl_bytes = pl_bytes;
    p.po_bytes = po_bytes;
    p.attn_bytes = attn_bytes;
    p.y_bytes = y_bytes;
    p.gu_bytes = gu_bytes;
    p.act_bytes = act_bytes;
    p.k_ring_bytes = k_ring_bytes;
    p.v_ring_bytes = v_ring_bytes;
    p.post_norm_bytes = post_norm_bytes;
    p.q_norm_bytes = q_norm_bytes;
    p.k_norm_bytes = k_norm_bytes;
    p.conv_base_bytes = conv_base_bytes;
    p.attention_conv_weight_bytes = attention_conv_weight_bytes;
    p.qkv_weight_bytes = qkv_weight_bytes;
    p.o_weight_bytes = o_weight_bytes;
    p.mlp_conv_weight_bytes = mlp_conv_weight_bytes;
    p.gate_up_weight_bytes = gate_up_weight_bytes;
    p.down_weight_bytes = down_weight_bytes;

    out = p;
    return true;
}

} // namespace strata::nemochonk
