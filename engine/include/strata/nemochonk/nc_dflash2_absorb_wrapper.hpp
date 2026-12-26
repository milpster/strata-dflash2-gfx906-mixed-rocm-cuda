// engine/include/strata/nemochonk/nc_dflash2_absorb_wrapper.hpp
//
// CUDA-free validation and per-batch planning for the standalone DFlash2
// tap-absorption wrapper (pinned TensorFold nemochonk_dflash2.zig:242-305).
// Absorbing total_rows from absolute position start runs batches of at most
// 256 rows in the pinned order: fc (taps -> fcx), norm16 (fcx -> hctx), all
// layer kv_fused (hctx -> kv_abs layer slices), then all layer prep
// (kv_abs -> k/v rings, heads=0 so Q/q_norm are unused). Tap rows start at
// tap_offset_rows in the borrowed tap ring and are consumed in row order;
// kv_abs layer slices keep the fixed 256-row stride (1,048,576 bytes) even for
// partial batches. Rings and RoPE schedule follow the published config.
//
// Scratch policy: the device wrapper passes scratch=nullptr to nc_linear
// explicitly. BF16 nc_linear ignores scratch_elems, so no caller scratch is
// accepted here and an undersized scratch can never be passed. On gfx906
// (bf16_tc=false, no WMMA path, STRATA_USE_HIP) M=256 therefore falls back to
// 64 four-row BF16 GEMV launches per linear call (fc + 5 kv_fused = 384 per
// full batch); CUDA sm_80+ uses BF16 tensor cores and sm_70+ WMMA where its
// K/alignment conditions hold. Precision/ordering may differ from pinned
// WMMA128 STAGE; no bit-exact parity is claimed.
//
// Validation is host-only and fail-closed before any launch: published config
// and span/ring schedule, buffer-plan consistency (max_tap_rows equality,
// absorb batch geometry), explicit tap origin/capacity mapping
// (tap_offset_rows + total_rows <= min(max_tap_rows, captured_rows)),
// u32 start/total_rows bounds, actual BF16 weight geometry/byte sizes and
// slab containment, fixed workspace/ring capacities, 16-byte alignment for all
// accessed BF16 linear/weight buffers and bases, and pairwise disjointness of
// all accessed ranges (taps, fcx, hctx, kv_abs layer slices, k/v rings, weights
// and norms). Only accessed ranges are checked; allocator slack, unused
// capacity and other tensors in the same allocation remain caller
// preconditions. The caller owns tap freshness: taps are valid only for the
// immediately consumed direct forward (captured_rows explicit, never inferred).
//
// State and failures: this header never mutates from/end; absorb itself does
// not update from (only the prompt caller applies the floor rule) and the
// caller publishes end only after its stream boundary. Host validation failure
// means zero launches and zero wrapper state change. After any launch is
// requested, async device failure can leave partially written/poisoned rings,
// with no rollback and no atomic from/end guarantee; pinned decode also sets
// end before commit/wait. Callers must synchronize the stream, check errors,
// treat taps as stale, and rebuild/poison rings on failure. nc_check_cublas
// aborts the process on FP32-path cuBLAS errors; BF16 cuBLAS statuses are
// ignored and GEMV launches unchecked. No allocations, sync or engine runtime
// calls live here.
#pragma once

#include "strata/nemochonk/nc_dflash2_buffers.hpp"
#include "strata/nemochonk/nc_dflash2_config.hpp"
#include "strata/nemochonk/nc_dflash2_taps.hpp"
#include "strata/nemochonk/nc_dflash2_weights.hpp"

#include <cmath>
#include <cstdint>
#include <string>

namespace strata::nemochonk {

inline constexpr uint64_t nc_dflash2_absorb_alignment_bytes = 16;

struct Dflash2AbsorbOptions {
    uint32_t start = 0;
    uint64_t total_rows = 0;
    uint64_t tap_offset_rows = 0;
    uint64_t captured_rows = 0;
    uint64_t max_tap_rows = 0;
    bool tree_mode = false;
    bool kv_snapshots = false;
    bool use_shortlist = false;
};

struct Dflash2AbsorbLinearActuals {
    const void* bf16 = nullptr;
    const void* raw = nullptr;
    const void* e8m0 = nullptr;
    int64_t rows = 0;
    int64_t cols = 0;
    NcQuantType qtype = NcQuantType::UNKNOWN;
    bool is_fp8 = false;
};

struct Dflash2AbsorbLayerWeightActuals {
    Dflash2AbsorbLinearActuals kv_fused;
    const void* k_norm = nullptr;
};

struct Dflash2AbsorbWeightsActuals {
    const void* slab = nullptr;
    uint64_t slab_bytes = 0;
    Dflash2AbsorbLinearActuals fc;
    const void* hidden_norm = nullptr;
    Dflash2AbsorbLayerWeightActuals layers[nc_dflash2_layers];
};

struct Dflash2AbsorbBufferActuals {
    const void* taps = nullptr;
    uint64_t taps_bytes = 0;
    void* fcx = nullptr;
    uint64_t fcx_bytes = 0;
    void* hctx = nullptr;
    uint64_t hctx_bytes = 0;
    void* kv_abs = nullptr;
    uint64_t kv_abs_bytes = 0;
    void* k_ring[nc_dflash2_layers] = {};
    uint64_t k_ring_bytes[nc_dflash2_layers] = {};
    void* v_ring[nc_dflash2_layers] = {};
    uint64_t v_ring_bytes[nc_dflash2_layers] = {};
};

struct Dflash2AbsorbPlan {
    uint32_t start = 0;
    uint64_t total_rows = 0;
    uint64_t tap_offset_rows = 0;
    uint64_t captured_rows = 0;
    uint64_t max_tap_rows = 0;
    uint64_t batches = 0;
    uint64_t absorb_batch_rows = nc_dflash2_absorb_max_rows;
    uint64_t hidden = 0;
    uint64_t tap_count = 0;
    uint64_t tap_width = 0;
    uint64_t tap_row_elems = 0;
    uint64_t tap_row_bytes = 0;
    uint64_t q_width = 0;
    uint64_t kv_heads = 0;
    uint64_t kv_width = 0;
    uint64_t kv_stride = 0;
    uint64_t layers = 0;
    uint64_t block_size = 0;
    uint64_t key_block = 0;
    uint64_t fcx_bytes_required = 0;
    uint64_t hctx_bytes_required = 0;
    uint64_t kv_abs_layer_elems = 0;
    uint64_t kv_abs_layer_bytes = 0;
    uint64_t kv_abs_bytes_required = 0;
    uint64_t fc_weight_rows = 0;
    uint64_t fc_weight_cols = 0;
    uint64_t fc_weight_bytes = 0;
    uint64_t kv_weight_rows = 0;
    uint64_t kv_weight_cols = 0;
    uint64_t kv_weight_bytes = 0;
    uint64_t norm_bytes = 0;
    int span[nc_dflash2_layers] = {};
    int ring[nc_dflash2_layers] = {};
    bool global_layer[nc_dflash2_layers] = {};
    bool use_rope[nc_dflash2_layers] = {};
    float eps = 0.0f;
    float theta = 0.0f;
};

struct Dflash2AbsorbBatch {
    uint64_t index = 0;
    uint64_t done = 0;
    uint32_t rows = 0;
    uint32_t pos0 = 0;
    uint64_t tap_row = 0;
    uint64_t tap_elem_offset = 0;
    uint64_t tap_byte_offset = 0;
};

namespace dflash2_absorb_detail {

inline bool aligned16(const void* p) noexcept {
    return (reinterpret_cast<uintptr_t>(p) & 15u) == 0;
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

inline bool ptr_add_checked(const void* base, uint64_t offset, uintptr_t& out) noexcept {
    const uintptr_t b = reinterpret_cast<uintptr_t>(base);
    if (offset > UINTPTR_MAX - b) return false;
    out = b + offset;
    return true;
}

inline bool ranges_overlap(uintptr_t ap, uint64_t a_bytes,
                           uintptr_t bp, uint64_t b_bytes) noexcept {
    if (a_bytes == 0 || b_bytes == 0) return false;
    if (a_bytes - 1 > UINTPTR_MAX - ap || b_bytes - 1 > UINTPTR_MAX - bp)
        return true;
    if (a_bytes > UINTPTR_MAX - ap || b_bytes > UINTPTR_MAX - bp)
        return true;
    const uintptr_t ae = ap + a_bytes;
    const uintptr_t be = bp + b_bytes;
    return ap < be && bp < ae;
}

struct Range {
    const char* name = nullptr;
    int layer = -1;
    uintptr_t begin = 0;
    uint64_t bytes = 0;
};

inline bool within_slab(const void* ptr, uint64_t bytes,
                        const void* slab, uint64_t slab_bytes) noexcept {
    const uintptr_t p = reinterpret_cast<uintptr_t>(ptr);
    const uintptr_t s = reinterpret_cast<uintptr_t>(slab);
    if (!ptr_range_fits(ptr, bytes) || !ptr_range_fits(slab, slab_bytes))
        return false;
    if (p < s) return false;
    if (bytes > slab_bytes) return false;
    const uint64_t rel = static_cast<uint64_t>(p - s);
    return rel <= slab_bytes && bytes <= slab_bytes - rel;
}

} // namespace dflash2_absorb_detail

inline bool dflash2_absorb_batch_at(const Dflash2AbsorbPlan& plan,
                                    uint64_t batch_index,
                                    Dflash2AbsorbBatch& out,
                                    std::string& err) {
    if (plan.batches == 0 || plan.absorb_batch_rows == 0) {
        err = "absorb wrapper: plan has no batches";
        return false;
    }
    if (batch_index >= plan.batches) {
        err = "absorb wrapper: batch index out of range";
        return false;
    }
    uint64_t done = 0;
    if (!dflash2_absorb_detail::mul_checked(batch_index, plan.absorb_batch_rows, done) ||
        done >= plan.total_rows) {
        err = "absorb wrapper: batch offset overflow";
        return false;
    }
    const uint64_t remaining = plan.total_rows - done;
    const uint64_t rows64 = remaining < plan.absorb_batch_rows
        ? remaining
        : plan.absorb_batch_rows;
    if (rows64 == 0 || rows64 > UINT32_MAX) {
        err = "absorb wrapper: batch row count overflow";
        return false;
    }
    uint64_t tap_row = 0;
    uint64_t tap_elems = 0;
    uint64_t tap_bytes = 0;
    if (!dflash2_absorb_detail::add_checked(plan.tap_offset_rows, done, tap_row) ||
        !dflash2_absorb_detail::mul_checked(tap_row, plan.tap_row_elems, tap_elems) ||
        !dflash2_absorb_detail::mul_checked(tap_row, plan.tap_row_bytes, tap_bytes)) {
        err = "absorb wrapper: batch tap offset overflow";
        return false;
    }
    const uint64_t pos64 = static_cast<uint64_t>(plan.start) + done;
    if (pos64 > UINT32_MAX ||
        pos64 + (rows64 - 1) > UINT32_MAX) {
        err = "absorb wrapper: batch position overflow";
        return false;
    }
    Dflash2AbsorbBatch b;
    b.index = batch_index;
    b.done = done;
    b.rows = static_cast<uint32_t>(rows64);
    b.pos0 = static_cast<uint32_t>(pos64);
    b.tap_row = tap_row;
    b.tap_elem_offset = tap_elems;
    b.tap_byte_offset = tap_bytes;
    out = b;
    return true;
}

inline bool dflash2_absorb_validate(const Dflash2Config& cfg,
                                    const Dflash2BufferPlan& plan,
                                    const Dflash2AbsorbOptions& opts,
                                    const Dflash2AbsorbWeightsActuals& weights,
                                    const Dflash2AbsorbBufferActuals& buffers,
                                    Dflash2AbsorbPlan& out,
                                    std::string& err) {
    auto fail = [&](const std::string& m) {
        err = "absorb wrapper: " + m;
        return false;
    };

    if (opts.tree_mode) return fail("tree mode is not supported");
    if (opts.kv_snapshots) return fail("KV ring snapshots are not supported");
    if (opts.use_shortlist) return fail("shortlist head is not supported");

    Dflash2SpanRingPlan span;
    std::string span_err;
    if (!dflash2_span_ring_plan(cfg, span, span_err))
        return fail(span_err);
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

    if (plan.span.layers != span.layers ||
        plan.span.block_size != span.block_size ||
        plan.span.key_block != span.key_block ||
        plan.span.max_span != span.max_span ||
        plan.span.keep_window != span.keep_window ||
        plan.span.max_key_blocks != span.max_key_blocks)
        return fail("buffer plan span geometry does not match config");
    for (int i = 0; i < nc_dflash2_layers; ++i) {
        if (plan.span.layer[i].global != span.layer[i].global ||
            plan.span.layer[i].span != span.layer[i].span ||
            plan.span.layer[i].ring != span.layer[i].ring)
            return fail("buffer plan layer " + std::to_string(i) +
                        " span/ring does not match config");
    }
    if (plan.absorb_batch_rows != nc_dflash2_absorb_max_rows)
        return fail("buffer plan absorb_batch_rows is not 256");
    if (opts.max_tap_rows == 0)
        return fail("max_tap_rows must be the target's explicit max_chunk() row capacity (got 0)");
    if (opts.max_tap_rows > UINT32_MAX)
        return fail("max_tap_rows exceeds u32 target row capacity");
    if (plan.max_tap_rows != opts.max_tap_rows)
        return fail("buffer plan max_tap_rows " + std::to_string(plan.max_tap_rows) +
                    " does not match explicit max_tap_rows " +
                    std::to_string(opts.max_tap_rows));
    if (plan.max_tap_absorb_batches != dflash2_absorb_batch_count(opts.max_tap_rows))
        return fail("buffer plan absorb batch count does not match max_tap_rows");
    if (plan.head_vocab != (uint64_t)cfg.vocab_size)
        return fail("shortlist/head geometry is not supported");
    if (opts.captured_rows > opts.max_tap_rows)
        return fail("captured_rows exceeds max_tap_rows");
    if (opts.total_rows == 0) return fail("total_rows must be positive");
    if (opts.total_rows > UINT32_MAX) return fail("total_rows exceeds u32 range");
    if (opts.tap_offset_rows > opts.max_tap_rows)
        return fail("tap_offset_rows exceeds max_tap_rows");
    uint64_t tap_end = 0;
    if (!dflash2_absorb_detail::add_checked(opts.tap_offset_rows, opts.total_rows, tap_end))
        return fail("tap_offset_rows + total_rows overflow");
    if (tap_end > opts.max_tap_rows)
        return fail("tap_offset_rows + total_rows exceeds max_tap_rows");
    if (tap_end > opts.captured_rows)
        return fail("tap_offset_rows + total_rows exceeds captured_rows");
    if (opts.total_rows > UINT32_MAX - opts.start)
        return fail("start + total_rows overflows u32");

    const uint64_t hidden = (uint64_t)cfg.hidden_size;
    const uint64_t tap_count = (uint64_t)cfg.num_taps();
    const uint64_t tap_width = tap_count * hidden;
    const uint64_t q_width = (uint64_t)cfg.q_width();
    const uint64_t kv_heads = (uint64_t)cfg.num_key_value_heads;
    const uint64_t kv_width = (uint64_t)cfg.kv_width();
    const uint64_t kv_stride = 2 * kv_width;
    const uint64_t layers = (uint64_t)cfg.num_hidden_layers;
    const uint64_t absorb = nc_dflash2_absorb_max_rows;
    uint64_t tap_row_elems = 0;
    uint64_t tap_row_bytes = 0;
    if (!dflash2_absorb_detail::mul_checked(tap_count, hidden, tap_row_elems) ||
        !dflash2_absorb_detail::mul_checked(tap_row_elems, 2ULL, tap_row_bytes))
        return fail("tap row byte size overflow");
    if (tap_row_elems != (uint64_t)nc_dflash2_tap_row_elems() ||
        tap_row_bytes != (uint64_t)nc_dflash2_tap_row_bytes())
        return fail("tap row geometry disagrees with tap layout");
    if (layers != (uint64_t)nc_dflash2_layers || layers > (uint64_t)nc_dflash2_layers)
        return fail("unsupported layer count");

    uint64_t fcx_elems = 0, fcx_bytes = 0;
    uint64_t kv_abs_layer_elems = 0, kv_abs_layer_bytes = 0;
    uint64_t kv_abs_elems = 0, kv_abs_bytes = 0;
    uint64_t fc_elems = 0, fc_bytes = 0;
    uint64_t kvw_elems = 0, kvw_bytes = 0;
    uint64_t norm_bytes = 0;
    if (!dflash2_absorb_detail::mul_checked(absorb, hidden, fcx_elems) ||
        !dflash2_absorb_detail::mul_checked(fcx_elems, 2ULL, fcx_bytes))
        return fail("fcx/hctx byte size overflow");
    if (!dflash2_absorb_detail::mul_checked(absorb, kv_stride, kv_abs_layer_elems) ||
        !dflash2_absorb_detail::mul_checked(kv_abs_layer_elems, 2ULL, kv_abs_layer_bytes) ||
        !dflash2_absorb_detail::mul_checked(layers, kv_abs_layer_elems, kv_abs_elems) ||
        !dflash2_absorb_detail::mul_checked(layers, kv_abs_layer_bytes, kv_abs_bytes))
        return fail("kv_abs byte size overflow");
    if (!dflash2_absorb_detail::mul_checked(hidden, tap_width, fc_elems) ||
        !dflash2_absorb_detail::mul_checked(fc_elems, 2ULL, fc_bytes))
        return fail("fc weight byte size overflow");
    if (!dflash2_absorb_detail::mul_checked(kv_stride, hidden, kvw_elems) ||
        !dflash2_absorb_detail::mul_checked(kvw_elems, 2ULL, kvw_bytes))
        return fail("kv weight byte size overflow");
    if (!dflash2_absorb_detail::mul_checked(hidden, 2ULL, norm_bytes))
        return fail("norm byte size overflow");

    Dflash2AbsorbPlan p;
    p.start = opts.start;
    p.total_rows = opts.total_rows;
    p.tap_offset_rows = opts.tap_offset_rows;
    p.captured_rows = opts.captured_rows;
    p.max_tap_rows = opts.max_tap_rows;
    p.batches = dflash2_absorb_batch_count(opts.total_rows);
    if (p.batches == 0) return fail("absorb batch count is zero");
    p.absorb_batch_rows = absorb;
    p.hidden = hidden;
    p.tap_count = tap_count;
    p.tap_width = tap_width;
    p.tap_row_elems = tap_row_elems;
    p.tap_row_bytes = tap_row_bytes;
    p.q_width = q_width;
    p.kv_heads = kv_heads;
    p.kv_width = kv_width;
    p.kv_stride = kv_stride;
    p.layers = layers;
    p.block_size = (uint64_t)cfg.block_size;
    p.key_block = (uint64_t)span.key_block;
    p.fcx_bytes_required = fcx_bytes;
    p.hctx_bytes_required = fcx_bytes;
    p.kv_abs_layer_elems = kv_abs_layer_elems;
    p.kv_abs_layer_bytes = kv_abs_layer_bytes;
    p.kv_abs_bytes_required = kv_abs_bytes;
    p.fc_weight_rows = hidden;
    p.fc_weight_cols = tap_width;
    p.fc_weight_bytes = fc_bytes;
    p.kv_weight_rows = kv_stride;
    p.kv_weight_cols = hidden;
    p.kv_weight_bytes = kvw_bytes;
    p.norm_bytes = norm_bytes;
    p.eps = cfg.rms_norm_eps;
    p.theta = cfg.rope_theta;
    for (int i = 0; i < nc_dflash2_layers; ++i) {
        p.span[i] = span.layer[i].span;
        p.ring[i] = span.layer[i].ring;
        p.global_layer[i] = span.layer[i].global;
        p.use_rope[i] = (i != 4);
    }

    uint64_t max_batch_rows = opts.total_rows < absorb ? opts.total_rows : absorb;
    uint64_t taps_full_bytes = 0;
    if (!dflash2_absorb_detail::mul_checked(opts.max_tap_rows, tap_row_bytes, taps_full_bytes))
        return fail("tap ring byte capacity overflow");

    Dflash2AbsorbBufferActuals const& b = buffers;
    if (b.taps == nullptr) return fail("taps pointer is null");
    if (b.fcx == nullptr) return fail("fcx pointer is null");
    if (b.hctx == nullptr) return fail("hctx pointer is null");
    if (b.kv_abs == nullptr) return fail("kv_abs pointer is null");
    if (!dflash2_absorb_detail::aligned16(b.taps))
        return fail("taps base pointer is not 16-byte aligned");
    if (!dflash2_absorb_detail::aligned16(b.fcx))
        return fail("fcx base pointer is not 16-byte aligned");
    if (!dflash2_absorb_detail::aligned16(b.hctx))
        return fail("hctx base pointer is not 16-byte aligned");
    if (!dflash2_absorb_detail::aligned16(b.kv_abs))
        return fail("kv_abs base pointer is not 16-byte aligned");
    if (!dflash2_absorb_detail::ptr_range_fits(b.taps, b.taps_bytes))
        return fail("taps capacity range overflow");
    if (!dflash2_absorb_detail::ptr_range_fits(b.fcx, b.fcx_bytes))
        return fail("fcx capacity range overflow");
    if (!dflash2_absorb_detail::ptr_range_fits(b.hctx, b.hctx_bytes))
        return fail("hctx capacity range overflow");
    if (!dflash2_absorb_detail::ptr_range_fits(b.kv_abs, b.kv_abs_bytes))
        return fail("kv_abs capacity range overflow");
    if (b.taps_bytes < taps_full_bytes)
        return fail("taps capacity " + std::to_string(b.taps_bytes) +
                    " is smaller than required " + std::to_string(taps_full_bytes));
    if (b.fcx_bytes < fcx_bytes)
        return fail("fcx capacity " + std::to_string(b.fcx_bytes) +
                    " is smaller than required " + std::to_string(fcx_bytes));
    if (b.hctx_bytes < fcx_bytes)
        return fail("hctx capacity " + std::to_string(b.hctx_bytes) +
                    " is smaller than required " + std::to_string(fcx_bytes));
    if (b.kv_abs_bytes < kv_abs_bytes)
        return fail("kv_abs capacity " + std::to_string(b.kv_abs_bytes) +
                    " is smaller than required " + std::to_string(kv_abs_bytes));

    uintptr_t tap_start = 0;
    uint64_t tap_begin_bytes = 0;
    uint64_t tap_used_bytes = 0;
    if (!dflash2_absorb_detail::mul_checked(opts.tap_offset_rows, tap_row_bytes,
                                            tap_begin_bytes) ||
        !dflash2_absorb_detail::mul_checked(opts.total_rows, tap_row_bytes,
                                            tap_used_bytes))
        return fail("taps accessed range byte size overflow");
    if (!dflash2_absorb_detail::ptr_add_checked(b.taps, tap_begin_bytes, tap_start))
        return fail("taps accessed range offset overflow");
    if ((tap_start & 15u) != 0)
        return fail("taps batch base pointer is not 16-byte aligned");
    if (!dflash2_absorb_detail::ptr_range_fits(
            reinterpret_cast<const void*>(tap_start), tap_used_bytes))
        return fail("taps accessed range overflow");

    for (int i = 0; i < nc_dflash2_layers; ++i) {
        const uint64_t required = (uint64_t)p.ring[i] * kv_width * 2ULL;
        if (b.k_ring[i] == nullptr) return fail("k_ring[" + std::to_string(i) + "] pointer is null");
        if (b.v_ring[i] == nullptr) return fail("v_ring[" + std::to_string(i) + "] pointer is null");
        if (!dflash2_absorb_detail::aligned16(b.k_ring[i]))
            return fail("k_ring[" + std::to_string(i) + "] base pointer is not 16-byte aligned");
        if (!dflash2_absorb_detail::aligned16(b.v_ring[i]))
            return fail("v_ring[" + std::to_string(i) + "] base pointer is not 16-byte aligned");
        if (!dflash2_absorb_detail::ptr_range_fits(b.k_ring[i], b.k_ring_bytes[i]) ||
            !dflash2_absorb_detail::ptr_range_fits(b.v_ring[i], b.v_ring_bytes[i]))
            return fail("ring capacity range overflow for layer " + std::to_string(i));
        if (b.k_ring_bytes[i] < required)
            return fail("k_ring[" + std::to_string(i) + "] capacity " +
                        std::to_string(b.k_ring_bytes[i]) + " is smaller than required " +
                        std::to_string(required));
        if (b.v_ring_bytes[i] < required)
            return fail("v_ring[" + std::to_string(i) + "] capacity " +
                        std::to_string(b.v_ring_bytes[i]) + " is smaller than required " +
                        std::to_string(required));
    }

    for (int i = 0; i < nc_dflash2_layers; ++i) {
        uintptr_t layer_base = 0;
        if (!dflash2_absorb_detail::ptr_add_checked(
                b.kv_abs, (uint64_t)i * kv_abs_layer_bytes, layer_base))
            return fail("kv_abs layer offset overflow");
        if ((layer_base & 15u) != 0)
            return fail("kv_abs layer " + std::to_string(i) +
                        " base pointer is not 16-byte aligned");
    }

    if (weights.slab == nullptr) return fail("weight slab pointer is null");
    if (!dflash2_absorb_detail::aligned16(weights.slab))
        return fail("weight slab base pointer is not 16-byte aligned");
    if (weights.slab_bytes == 0)
        return fail("weight slab byte capacity must be positive");
    if (!dflash2_absorb_detail::ptr_range_fits(weights.slab, weights.slab_bytes))
        return fail("weight slab range overflow");

    dflash2_absorb_detail::Range ranges[64] = {};
    int range_count = 0;
    auto add_range = [&](const char* name, int layer, uintptr_t begin, uint64_t bytes) -> bool {
        if (range_count >= 64) return fail("internal range table overflow");
        if (bytes == 0) return fail(std::string(name) + " accessed range is empty");
        if (bytes - 1 > UINTPTR_MAX - begin)
            return fail(std::string(name) + " accessed range overflow");
        ranges[range_count].name = name;
        ranges[range_count].layer = layer;
        ranges[range_count].begin = begin;
        ranges[range_count].bytes = bytes;
        ++range_count;
        return true;
    };

    if (!add_range("taps", -1, tap_start, tap_used_bytes)) return false;

    uint64_t fcx_used_bytes = 0;
    if (!dflash2_absorb_detail::mul_checked(max_batch_rows, hidden * 2ULL, fcx_used_bytes))
        return fail("fcx accessed byte count overflow");
    if (!add_range("fcx", -1, reinterpret_cast<uintptr_t>(b.fcx), fcx_used_bytes)) return false;
    if (!add_range("hctx", -1, reinterpret_cast<uintptr_t>(b.hctx), fcx_used_bytes)) return false;

    uint64_t kv_abs_used_layer_bytes = 0;
    if (!dflash2_absorb_detail::mul_checked(max_batch_rows, kv_stride * 2ULL,
                                            kv_abs_used_layer_bytes))
        return fail("kv_abs accessed byte count overflow");
    for (int i = 0; i < nc_dflash2_layers; ++i) {
        uintptr_t layer_base = 0;
        if (!dflash2_absorb_detail::ptr_add_checked(
                b.kv_abs, (uint64_t)i * kv_abs_layer_bytes, layer_base))
            return fail("kv_abs layer offset overflow");
        if (!add_range("kv_abs", i, layer_base, kv_abs_used_layer_bytes)) return false;
    }

    for (int i = 0; i < nc_dflash2_layers; ++i) {
        const uint64_t required = (uint64_t)p.ring[i] * kv_width * 2ULL;
        if (!add_range("k_ring", i, reinterpret_cast<uintptr_t>(b.k_ring[i]), required))
            return false;
        if (!add_range("v_ring", i, reinterpret_cast<uintptr_t>(b.v_ring[i]), required))
            return false;
    }

    auto validate_linear = [&](const char* name, int layer,
                               const Dflash2AbsorbLinearActuals& a,
                               uint64_t rows, uint64_t cols) -> bool {
        if (a.qtype != NcQuantType::BF16 || a.is_fp8)
            return fail(std::string(name) + " must be BF16 without is_fp8");
        if (a.rows != (int64_t)rows || a.cols != (int64_t)cols)
            return fail(std::string(name) + " dimensions do not match expected [" +
                        std::to_string(rows) + ", " + std::to_string(cols) + "]");
        if (a.bf16 == nullptr) return fail(std::string(name) + " storage pointer is null");
        if (!dflash2_absorb_detail::aligned16(a.bf16))
            return fail(std::string(name) + " storage pointer is not 16-byte aligned");
        uint64_t elems = 0, bytes = 0;
        if (!dflash2_absorb_detail::mul_checked(rows, cols, elems) ||
            !dflash2_absorb_detail::mul_checked(elems, 2ULL, bytes))
            return fail(std::string(name) + " byte size overflow");
        if (!dflash2_absorb_detail::ptr_range_fits(a.bf16, bytes))
            return fail(std::string(name) + " range overflow");
        if (!dflash2_absorb_detail::within_slab(a.bf16, bytes, weights.slab,
                                                weights.slab_bytes))
            return fail(std::string(name) + " lies outside the declared weight slab");
        return add_range(name, layer, reinterpret_cast<uintptr_t>(a.bf16), bytes);
    };
    if (!validate_linear("fc weight", -1, weights.fc, hidden, tap_width)) return false;

    auto validate_norm = [&](const char* name, int layer, const void* ptr) -> bool {
        if (ptr == nullptr) return fail(std::string(name) + " pointer is null");
        if (!dflash2_absorb_detail::aligned16(ptr))
            return fail(std::string(name) + " pointer is not 16-byte aligned");
        if (!dflash2_absorb_detail::ptr_range_fits(ptr, norm_bytes))
            return fail(std::string(name) + " range overflow");
        if (!dflash2_absorb_detail::within_slab(ptr, norm_bytes, weights.slab,
                                                weights.slab_bytes))
            return fail(std::string(name) + " lies outside the declared weight slab");
        return add_range(name, layer, reinterpret_cast<uintptr_t>(ptr), norm_bytes);
    };
    if (!validate_norm("hidden_norm", -1, weights.hidden_norm)) return false;
    for (int i = 0; i < nc_dflash2_layers; ++i) {
        if (!validate_linear("kv_fused", i, weights.layers[i].kv_fused, kv_stride, hidden))
            return false;
        if (!validate_norm("k_norm", i, weights.layers[i].k_norm)) return false;
    }

    for (int i = 0; i < range_count; ++i) {
        for (int j = i + 1; j < range_count; ++j) {
            if (!dflash2_absorb_detail::ranges_overlap(
                    ranges[i].begin, ranges[i].bytes,
                    ranges[j].begin, ranges[j].bytes))
                continue;
            std::string a = ranges[i].name;
            std::string c = ranges[j].name;
            if (ranges[i].layer >= 0) a += "[" + std::to_string(ranges[i].layer) + "]";
            if (ranges[j].layer >= 0) c += "[" + std::to_string(ranges[j].layer) + "]";
            return fail(a + " and " + c + " ranges overlap");
        }
    }

    Dflash2AbsorbBatch probe;
    std::string batch_err;
    for (uint64_t bi = 0; bi < p.batches; ++bi) {
        if (!dflash2_absorb_batch_at(p, bi, probe, batch_err))
            return fail(batch_err);
        for (int i = 0; i < nc_dflash2_layers; ++i) {
            if (probe.rows == 0 || (int)probe.rows > p.ring[i])
                return fail("batch rows exceed ring capacity for layer " +
                            std::to_string(i));
        }
    }

    out = p;
    return true;
}

} // namespace strata::nemochonk
