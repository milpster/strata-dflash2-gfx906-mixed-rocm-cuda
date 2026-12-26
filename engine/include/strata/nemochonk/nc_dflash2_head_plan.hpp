// engine/include/strata/nemochonk/nc_dflash2_head_plan.hpp
//
// Host-only (CUDA-free) chunked head projection plan for the published
// NemoChonk-Nano-95B-A7B-DFlash2 drafter.
//
// Pinned TensorFold encodes the 16-row draft block and projects 15 draft slots
// from activation row 1 (x_draft = x.view(h * 2), nemochonk_dflash2.zig:482-487)
// into logits rows 0..14. Every projection call must stay at 1 <= M <= 6 so,
// when a runtime wrapper executes these chunks against the validated paths, the
// head stays on the row GEMV paths and K-quant heads use the validated
// activation scratch. This plan splits 1..15 contiguous rows into <= 6-row
// chunks (15 => 6+6+3), computes overflow-checked element and BF16 byte offsets
// from the full activation/logits buffer bases, requires every chunk's effective
// byte offset from those 16-byte-aligned bases to stay 16-byte aligned, and
// fails closed before mutating the output plan.
//
// Scope: planning only. No CUDA types, allocations, launches, runtime execution,
// GPU/device or engine wiring, and no stride/transpose support: every pinned
// draft call is contiguous row-major with x_stride=K and y_stride=N. Head
// presence, storage alignment, head type/dimensions, K alignment and K-quant
// scratch validation are reused from dflash2_head_projection_contract() and
// every chunk size is checked with dflash2_head_projection_call_ok() in
// nc_dflash2_weights.hpp. The pinned hproj projection on the same 15-row
// x_draft (nemochonk_dflash2.zig:486-487) is not planned here. Tree mode, KV
// snapshots, shortlist handling and five-draft verification integration are
// outside this plan.
#pragma once

#include "strata/nemochonk/nc_dflash2_weights.hpp"

#include <cstdint>
#include <string>

namespace strata::nemochonk {

// Pinned x[1..16] draft slot source rows and the 16-byte base requirement for
// the activation, head storage and logits buffers.
inline constexpr uint64_t nc_dflash2_draft_head_input_row_start = 1;
inline constexpr uint64_t nc_dflash2_head_plan_alignment_bytes = 16;
inline constexpr int nc_dflash2_draft_head_projection_max_chunks =
    (nc_dflash2_draft_head_projection_rows + nc_dflash2_draft_head_projection_chunk_rows - 1) /
    nc_dflash2_draft_head_projection_chunk_rows;

// input_aligned and output_aligned assert 16-byte alignment of the full buffer
// base pointers. Nonzero base element offsets are allowed only when every chunk
// keeps its effective pointer (base + chunk byte offset) 16-byte aligned.
struct Dflash2HeadPlanOptions {
    int rows = 0;
    bool input_present = false;
    bool input_aligned = false;
    bool output_present = false;
    bool output_aligned = false;
    uint64_t input_row_capacity = (uint64_t)nc_dflash2_block_size;
    uint64_t output_row_capacity = (uint64_t)nc_dflash2_draft_head_projection_rows;
    uint64_t input_base_element_offset = 0;
    uint64_t output_base_element_offset = 0;
};

struct Dflash2HeadProjectionChunk {
    int rows = 0;
    uint64_t input_row = 0;
    uint64_t output_row = 0;
    uint64_t input_element_offset = 0;
    uint64_t output_element_offset = 0;
    uint64_t input_byte_offset = 0;
    uint64_t output_byte_offset = 0;
};

struct Dflash2HeadProjectionPlan {
    int projected_rows = 0;
    int chunks = 0;
    Dflash2HeadKind head_kind = Dflash2HeadKind::Unknown;
    NcQuantType head_qtype = NcQuantType::UNKNOWN;
    uint64_t head_rows = 0;
    uint64_t head_cols = 0;
    uint64_t input_row_start = nc_dflash2_draft_head_input_row_start;
    uint64_t input_row_capacity = 0;
    uint64_t output_row_capacity = 0;
    uint64_t input_base_element_offset = 0;
    uint64_t output_base_element_offset = 0;
    uint64_t input_end_element_offset = 0;
    uint64_t output_end_element_offset = 0;
    uint64_t input_end_byte_offset = 0;
    uint64_t output_end_byte_offset = 0;
    uint64_t input_elements = 0;
    uint64_t output_elements = 0;
    uint64_t input_bytes = 0;
    uint64_t output_bytes = 0;
    uint64_t activation_scratch_bytes = 0;
    Dflash2HeadProjectionChunk chunk[nc_dflash2_draft_head_projection_max_chunks] = {};
};

namespace dflash2_head_detail {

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

} // namespace dflash2_head_detail

inline bool dflash2_head_projection_plan(const Dflash2Config& cfg,
                                         const Dflash2TargetBindFacts& facts,
                                         const Dflash2HeadPlanOptions& opts,
                                         Dflash2HeadProjectionPlan& out,
                                         std::string& err) {
    auto fail = [&](const std::string& m) { err = "head plan: " + m; return false; };
    if (opts.rows <= 0 || opts.rows > nc_dflash2_draft_head_projection_rows) {
        return fail("rows must be in 1.." +
                    std::to_string(nc_dflash2_draft_head_projection_rows) +
                    " (got " + std::to_string(opts.rows) + ")");
    }
    if (!opts.input_present) return fail("input activation buffer is required");
    if (!opts.input_aligned)
        return fail("input activation base pointer is not 16-byte aligned");
    if (!opts.output_present) return fail("output logits buffer is required");
    if (!opts.output_aligned)
        return fail("output logits base pointer is not 16-byte aligned");
    if (!dflash2_head_projection_contract(cfg, facts, err)) return false;
    if (facts.head_rows <= 0 || facts.head_rows > INT32_MAX)
        return fail("invalid head N");

    const uint64_t rows = (uint64_t)opts.rows;
    const uint64_t input_start = nc_dflash2_draft_head_input_row_start;
    const uint64_t K = (uint64_t)facts.head_cols;
    const uint64_t N = (uint64_t)facts.head_rows;
    uint64_t input_end_row = 0;
    if (!dflash2_head_detail::add_checked(input_start, rows, input_end_row))
        return fail("input row capacity overflow");
    if (opts.input_row_capacity < input_end_row) {
        return fail("input row capacity " + std::to_string(opts.input_row_capacity) +
                    " is smaller than required " + std::to_string(input_end_row));
    }
    if (opts.output_row_capacity < rows) {
        return fail("output row capacity " + std::to_string(opts.output_row_capacity) +
                    " is smaller than required " + std::to_string(rows));
    }

    Dflash2HeadProjectionPlan p;
    p.projected_rows = opts.rows;
    p.head_kind = facts.head_kind;
    p.head_qtype = facts.head_qtype;
    p.head_rows = N;
    p.head_cols = K;
    p.input_row_start = input_start;
    p.input_row_capacity = opts.input_row_capacity;
    p.output_row_capacity = opts.output_row_capacity;
    p.input_base_element_offset = opts.input_base_element_offset;
    p.output_base_element_offset = opts.output_base_element_offset;

    if (!dflash2_head_detail::mul_checked(rows, K, p.input_elements))
        return fail("input element count overflow");
    if (!dflash2_head_detail::mul_checked(rows, N, p.output_elements))
        return fail("output element count overflow");
    if (!dflash2_head_detail::mul_checked(p.input_elements, 2ULL, p.input_bytes))
        return fail("input byte count overflow");
    if (!dflash2_head_detail::mul_checked(p.output_elements, 2ULL, p.output_bytes))
        return fail("output byte count overflow");

    uint64_t input_end_elems = 0;
    uint64_t output_end_elems = 0;
    if (!dflash2_head_detail::mul_checked(input_end_row, K, input_end_elems))
        return fail("input end element offset overflow");
    if (!dflash2_head_detail::add_checked(opts.input_base_element_offset, input_end_elems,
                                          p.input_end_element_offset))
        return fail("input end element offset overflow");
    if (!dflash2_head_detail::mul_checked(rows, N, output_end_elems))
        return fail("output end element offset overflow");
    if (!dflash2_head_detail::add_checked(opts.output_base_element_offset, output_end_elems,
                                          p.output_end_element_offset))
        return fail("output end element offset overflow");
    if (!dflash2_head_detail::mul_checked(p.input_end_element_offset, 2ULL,
                                          p.input_end_byte_offset))
        return fail("input end byte offset overflow");
    if (!dflash2_head_detail::mul_checked(p.output_end_element_offset, 2ULL,
                                          p.output_end_byte_offset))
        return fail("output end byte offset overflow");

    int chunk_count = 0;
    for (int row = 0; row < opts.rows;) {
        int chunk_rows = opts.rows - row;
        if (chunk_rows > nc_dflash2_draft_head_projection_chunk_rows)
            chunk_rows = nc_dflash2_draft_head_projection_chunk_rows;
        std::string call_err;
        if (!dflash2_head_projection_call_ok(chunk_rows, call_err)) {
            err = call_err;
            return false;
        }
        if (chunk_count >= nc_dflash2_draft_head_projection_max_chunks)
            return fail("chunk count overflow");
        uint64_t input_row = 0;
        uint64_t output_row = 0;
        uint64_t input_row_elems = 0;
        uint64_t output_row_elems = 0;
        if (!dflash2_head_detail::add_checked(input_start, (uint64_t)row, input_row))
            return fail("input row overflow");
        output_row = (uint64_t)row;
        if (!dflash2_head_detail::mul_checked(input_row, K, input_row_elems))
            return fail("input element offset overflow");
        if (!dflash2_head_detail::mul_checked(output_row, N, output_row_elems))
            return fail("output element offset overflow");
        Dflash2HeadProjectionChunk c;
        c.rows = chunk_rows;
        c.input_row = input_row;
        c.output_row = output_row;
        if (!dflash2_head_detail::add_checked(opts.input_base_element_offset, input_row_elems,
                                              c.input_element_offset))
            return fail("input element offset overflow");
        if (!dflash2_head_detail::add_checked(opts.output_base_element_offset, output_row_elems,
                                              c.output_element_offset))
            return fail("output element offset overflow");
        if (!dflash2_head_detail::mul_checked(c.input_element_offset, 2ULL, c.input_byte_offset))
            return fail("input byte offset overflow");
        if (!dflash2_head_detail::mul_checked(c.output_element_offset, 2ULL, c.output_byte_offset))
            return fail("output byte offset overflow");
        if ((c.input_byte_offset % nc_dflash2_head_plan_alignment_bytes) != 0) {
            return fail("input chunk " + std::to_string(chunk_count) +
                        " effective pointer offset " + std::to_string(c.input_byte_offset) +
                        " is not 16-byte aligned");
        }
        if ((c.output_byte_offset % nc_dflash2_head_plan_alignment_bytes) != 0) {
            return fail("output chunk " + std::to_string(chunk_count) +
                        " effective pointer offset " + std::to_string(c.output_byte_offset) +
                        " is not 16-byte aligned");
        }
        p.chunk[chunk_count++] = c;
        row += chunk_rows;
    }
    p.chunks = chunk_count;
    if (facts.head_kind == Dflash2HeadKind::KQuant)
        p.activation_scratch_bytes = (uint64_t)nc_dflash2_draft_head_activation_scratch_bytes((int)K);

    out = p;
    return true;
}

} // namespace strata::nemochonk
