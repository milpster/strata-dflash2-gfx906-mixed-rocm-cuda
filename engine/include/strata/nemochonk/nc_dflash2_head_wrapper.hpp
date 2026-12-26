// engine/include/strata/nemochonk/nc_dflash2_head_wrapper.hpp
//
// CUDA-free validation for the standalone DFlash2 full-head projection wrapper.
// Planning, 15-row chunking (6+6+3 from input row 1), head presence/dtype/K
// contracts and K-quant scratch sizing reuse nc_dflash2_head_plan.hpp and
// nc_dflash2_weights.hpp. This header only checks the actual runtime objects
// and buffers before the device wrapper calls nc_linear:
//   - opts.rows must be the full 15 draft head rows; the approved plan supplies
//     contiguous chunk offsets and row capacities.
//   - Actual head storage/scales match the planned kind, qtype and dimensions,
//     are non-null, and the primary storage pointer is 16-byte aligned. The
//     actual kind is classified from the validated head record and the M<=6
//     nc_linear routes: BF16 without is_fp8 uses bf16; qtype FP8_B32 or BF16
//     with is_fp8 uses fp8/raw plus e8m0; F16, F32 and K-quant route by qtype
//     in nc_linear and ignore is_fp8, so this wrapper rejects is_fp8=true for
//     them as inconsistent. The resulting kind must match the plan.
//   - Actual activation/logits bases are non-null and 16-byte aligned; declared
//     byte capacities cover every chunk and row; every chunk and every row's
//     effective activation/logits pointer is 16-byte aligned.
//   - K-quant activation scratch is non-null, 16-byte aligned and at least
//     plan.activation_scratch_bytes; other heads do not use it.
//   - The actual accessed byte ranges are checked pairwise disjoint: the
//     activation rows read by the plan, the logits rows written by the plan,
//     K-quant activation scratch when used, head storage for the validated
//     kind/qtype, and FP8 UE8M0 scales when the head is FP8. Extents come from
//     the validated plan geometry and qtype row layout. Only those accessed
//     ranges are known to the wrapper: allocator slack, unused declared
//     capacity, and other tensors in the same allocation are not checked, so
//     the caller must still ensure those outside ranges do not alias.
// On failure the output plan is untouched. The device wrapper calls nc_linear
// only after this validation succeeds. nc_linear returns void and the M<=6
// GEMV launches are asynchronous: true means validation passed and launches
// were requested, never that they ran or succeeded.
#pragma once

#include "strata/nemochonk/nc_dflash2_head_plan.hpp"

#include <cstdint>
#include <string>

namespace strata::nemochonk {

struct Dflash2HeadWeightActuals {
    const void* bf16 = nullptr;
    const void* raw = nullptr;
    const void* e8m0 = nullptr;
    int64_t rows = 0;
    int64_t cols = 0;
    NcQuantType qtype = NcQuantType::UNKNOWN;
    bool is_fp8 = false;
};

struct Dflash2HeadBufferActuals {
    const void* activation = nullptr;
    uint64_t activation_bytes = 0;
    void* logits = nullptr;
    uint64_t logits_bytes = 0;
    uint8_t* activation_scratch = nullptr;
    uint64_t activation_scratch_bytes = 0;
};

namespace dflash2_head_wrapper_detail {

inline bool aligned16(const void* p) noexcept {
    return (reinterpret_cast<uintptr_t>(p) & 15u) == 0;
}

inline bool ptr_add_checked(const void* base, uint64_t offset, uintptr_t& out) noexcept {
    const uintptr_t b = reinterpret_cast<uintptr_t>(base);
    if (offset > UINTPTR_MAX - b) return false;
    out = b + offset;
    return true;
}

inline bool ptr_range_fits(const void* base, uint64_t bytes) noexcept {
    const uintptr_t b = reinterpret_cast<uintptr_t>(base);
    return bytes == 0 || bytes - 1 <= UINTPTR_MAX - b;
}

inline bool ranges_overlap(const void* a, uint64_t a_bytes,
                           const void* b, uint64_t b_bytes) noexcept {
    if (!a || !b || a_bytes == 0 || b_bytes == 0) return false;
    const uintptr_t ap = reinterpret_cast<uintptr_t>(a);
    const uintptr_t bp = reinterpret_cast<uintptr_t>(b);
    if (!ptr_range_fits(a, a_bytes) || !ptr_range_fits(b, b_bytes)) return true;
    if (a_bytes > UINTPTR_MAX - ap || b_bytes > UINTPTR_MAX - bp) return true;
    const uintptr_t ae = ap + a_bytes;
    const uintptr_t be = bp + b_bytes;
    return ap < be && bp < ae;
}

inline bool head_storage_extent(Dflash2HeadKind kind, NcQuantType qtype,
                                uint64_t rows, uint64_t cols,
                                uint64_t& storage_bytes,
                                uint64_t& scale_bytes) noexcept {
    storage_bytes = 0;
    scale_bytes = 0;
    if (rows == 0 || cols == 0) return false;
    uint64_t elems = 0;
    if (!dflash2_head_detail::mul_checked(rows, cols, elems)) return false;
    switch (kind) {
        case Dflash2HeadKind::BF16:
        case Dflash2HeadKind::F16:
            return dflash2_head_detail::mul_checked(elems, 2ULL, storage_bytes);
        case Dflash2HeadKind::F32:
            return dflash2_head_detail::mul_checked(elems, 4ULL, storage_bytes);
        case Dflash2HeadKind::FP8_B32:
            if ((cols % 32ULL) != 0) return false;
            if (!dflash2_head_detail::mul_checked(rows, cols, storage_bytes))
                return false;
            return dflash2_head_detail::mul_checked(rows, cols / 32ULL,
                                                    scale_bytes);
        case Dflash2HeadKind::KQuant: {
            const size_t row_bytes =
                nc_qtype_row_bytes(qtype, static_cast<int64_t>(cols));
            if (row_bytes == 0) return false;
            return dflash2_head_detail::mul_checked(
                rows, static_cast<uint64_t>(row_bytes), storage_bytes);
        }
        default:
            return false;
    }
}

} // namespace dflash2_head_wrapper_detail

inline bool dflash2_head_projection_validate(
    const Dflash2Config& cfg,
    const Dflash2TargetBindFacts& facts,
    const Dflash2HeadPlanOptions& opts,
    const Dflash2HeadWeightActuals& weight,
    const Dflash2HeadBufferActuals& buffers,
    Dflash2HeadProjectionPlan& out,
    std::string& err) {
    auto fail = [&](const std::string& m) {
        err = "head wrapper: " + m;
        return false;
    };
    if (opts.rows != nc_dflash2_draft_head_projection_rows) {
        return fail("full-head projection requires " +
                    std::to_string(nc_dflash2_draft_head_projection_rows) +
                    " rows (got " + std::to_string(opts.rows) + ")");
    }
    Dflash2HeadProjectionPlan plan;
    std::string plan_err;
    if (!dflash2_head_projection_plan(cfg, facts, opts, plan, plan_err)) {
        err = plan_err;
        return false;
    }
    if (weight.rows != static_cast<int64_t>(plan.head_rows) ||
        weight.cols != static_cast<int64_t>(plan.head_cols)) {
        return fail("actual head dimensions do not match the plan");
    }
    if (weight.qtype != plan.head_qtype) {
        return fail("actual head qtype does not match the plan");
    }
    const void* storage = nullptr;
    Dflash2HeadKind actual_kind = Dflash2HeadKind::Unknown;
    // Classify the actual head from the validated head record and the M<=6
    // nc_linear routes. BF16 without is_fp8 uses W.bf16; qtype FP8_B32 or
    // BF16 with is_fp8 uses W.fp8/W.e8m0; F16, F32 and K-quant route by qtype
    // in nc_linear and ignore is_fp8, so reject is_fp8=true for them.
    if (weight.qtype == NcQuantType::BF16) {
        if (weight.is_fp8) {
            actual_kind = Dflash2HeadKind::FP8_B32;
            storage = weight.raw;
        } else {
            actual_kind = Dflash2HeadKind::BF16;
            storage = weight.bf16;
        }
    } else if (weight.qtype == NcQuantType::FP8_B32) {
        actual_kind = Dflash2HeadKind::FP8_B32;
        storage = weight.raw;
    } else if (weight.qtype == NcQuantType::F16) {
        if (weight.is_fp8) return fail("F16 head has is_fp8 set");
        actual_kind = Dflash2HeadKind::F16;
        storage = weight.raw;
    } else if (weight.qtype == NcQuantType::F32) {
        if (weight.is_fp8) return fail("F32 head has is_fp8 set");
        actual_kind = Dflash2HeadKind::F32;
        storage = weight.raw;
    } else if (nc_qtype_is_kquant(weight.qtype)) {
        if (weight.is_fp8) return fail("K-quant head has is_fp8 set");
        actual_kind = Dflash2HeadKind::KQuant;
        storage = weight.raw;
    } else {
        return fail("unsupported actual head qtype");
    }
    if (actual_kind != plan.head_kind)
        return fail("actual head kind does not match the plan");
    if (actual_kind == Dflash2HeadKind::FP8_B32 && weight.e8m0 == nullptr)
        return fail("FP8 head scale pointer is null");
    if (storage == nullptr) return fail("actual head storage pointer is null");
    if (!dflash2_head_wrapper_detail::aligned16(storage))
        return fail("actual head storage pointer is not 16-byte aligned");
    uint64_t head_storage_bytes = 0;
    uint64_t head_scale_bytes = 0;
    if (!dflash2_head_wrapper_detail::head_storage_extent(
            actual_kind, weight.qtype, plan.head_rows, plan.head_cols,
            head_storage_bytes, head_scale_bytes))
        return fail("head storage extent overflow or unsupported layout");
    if (!dflash2_head_wrapper_detail::ptr_range_fits(storage, head_storage_bytes))
        return fail("head storage range overflow");
    if (actual_kind == Dflash2HeadKind::FP8_B32 &&
        !dflash2_head_wrapper_detail::ptr_range_fits(weight.e8m0,
                                                     head_scale_bytes))
        return fail("FP8 head scales range overflow");
    if (buffers.activation == nullptr)
        return fail("activation buffer pointer is null");
    if (buffers.logits == nullptr) return fail("logits buffer pointer is null");
    if (!dflash2_head_wrapper_detail::aligned16(buffers.activation))
        return fail("activation base pointer is not 16-byte aligned");
    if (!dflash2_head_wrapper_detail::aligned16(buffers.logits))
        return fail("logits base pointer is not 16-byte aligned");
    if (buffers.activation_bytes < plan.input_end_byte_offset)
        return fail("activation capacity " +
                    std::to_string(buffers.activation_bytes) +
                    " is smaller than required " +
                    std::to_string(plan.input_end_byte_offset));
    if (buffers.logits_bytes < plan.output_end_byte_offset)
        return fail("logits capacity " + std::to_string(buffers.logits_bytes) +
                    " is smaller than required " +
                    std::to_string(plan.output_end_byte_offset));
    uint64_t input_row_bytes = 0;
    uint64_t output_row_bytes = 0;
    if (!dflash2_head_detail::mul_checked(plan.head_cols, 2ULL, input_row_bytes))
        return fail("input row byte size overflow");
    if (!dflash2_head_detail::mul_checked(plan.head_rows, 2ULL, output_row_bytes))
        return fail("output row byte size overflow");
    if (plan.chunks <= 0) return fail("plan has no chunks");
    uint64_t input_begin = UINT64_MAX;
    uint64_t output_begin = UINT64_MAX;
    uint64_t input_max_end = 0;
    uint64_t output_max_end = 0;
    for (int i = 0; i < plan.chunks; ++i) {
        const Dflash2HeadProjectionChunk& c = plan.chunk[i];
        if (c.rows <= 0) {
            return fail("chunk " + std::to_string(i) + " has invalid row count");
        }
        uintptr_t in_chunk = 0;
        uintptr_t out_chunk = 0;
        if (!dflash2_head_wrapper_detail::ptr_add_checked(buffers.activation,
                                                          c.input_byte_offset,
                                                          in_chunk) ||
            !dflash2_head_wrapper_detail::ptr_add_checked(buffers.logits,
                                                          c.output_byte_offset,
                                                          out_chunk)) {
            return fail("chunk " + std::to_string(i) +
                        " effective pointer offset overflow");
        }
        if ((in_chunk & 15u) != 0) {
            return fail("input chunk " + std::to_string(i) +
                        " effective pointer is not 16-byte aligned");
        }
        if ((out_chunk & 15u) != 0) {
            return fail("output chunk " + std::to_string(i) +
                        " effective pointer is not 16-byte aligned");
        }
        if (c.input_byte_offset < input_begin) input_begin = c.input_byte_offset;
        if (c.output_byte_offset < output_begin) output_begin = c.output_byte_offset;
        for (int r = 0; r < c.rows; ++r) {
            uint64_t in_rel = 0;
            uint64_t out_rel = 0;
            uint64_t in_off = 0;
            uint64_t out_off = 0;
            uint64_t in_end = 0;
            uint64_t out_end = 0;
            if (!dflash2_head_detail::mul_checked(static_cast<uint64_t>(r),
                                                  input_row_bytes, in_rel) ||
                !dflash2_head_detail::add_checked(c.input_byte_offset, in_rel,
                                                  in_off) ||
                !dflash2_head_detail::mul_checked(static_cast<uint64_t>(r),
                                                  output_row_bytes, out_rel) ||
                !dflash2_head_detail::add_checked(c.output_byte_offset, out_rel,
                                                  out_off) ||
                !dflash2_head_detail::add_checked(in_off, input_row_bytes, in_end) ||
                !dflash2_head_detail::add_checked(out_off, output_row_bytes, out_end)) {
                return fail("chunk " + std::to_string(i) + " row " +
                            std::to_string(r) + " offset overflow");
            }
            if (in_end > buffers.activation_bytes) {
                return fail("input chunk " + std::to_string(i) + " row " +
                            std::to_string(r) + " exceeds activation capacity");
            }
            if (out_end > buffers.logits_bytes) {
                return fail("output chunk " + std::to_string(i) + " row " +
                            std::to_string(r) + " exceeds logits capacity");
            }
            if (in_end > input_max_end) input_max_end = in_end;
            if (out_end > output_max_end) output_max_end = out_end;
            uintptr_t in_addr = 0;
            uintptr_t out_addr = 0;
            if (!dflash2_head_wrapper_detail::ptr_add_checked(buffers.activation,
                                                              in_off, in_addr) ||
                !dflash2_head_wrapper_detail::ptr_add_checked(buffers.logits,
                                                              out_off, out_addr)) {
                return fail("chunk " + std::to_string(i) + " row " +
                            std::to_string(r) + " pointer offset overflow");
            }
            if ((in_addr & 15u) != 0) {
                return fail("input chunk " + std::to_string(i) + " row " +
                            std::to_string(r) +
                            " effective pointer is not 16-byte aligned");
            }
            if ((out_addr & 15u) != 0) {
                return fail("output chunk " + std::to_string(i) + " row " +
                            std::to_string(r) +
                            " effective pointer is not 16-byte aligned");
            }
        }
    }
    if (plan.activation_scratch_bytes != 0) {
        if (buffers.activation_scratch == nullptr)
            return fail("K-quant activation scratch pointer is null");
        if (!dflash2_head_wrapper_detail::aligned16(buffers.activation_scratch))
            return fail("K-quant activation scratch pointer is not 16-byte aligned");
        if (!dflash2_head_wrapper_detail::ptr_range_fits(
                buffers.activation_scratch, buffers.activation_scratch_bytes))
            return fail("K-quant activation scratch range overflow");
        if (buffers.activation_scratch_bytes < plan.activation_scratch_bytes)
            return fail("K-quant activation scratch capacity " +
                        std::to_string(buffers.activation_scratch_bytes) +
                        " is smaller than required " +
                        std::to_string(plan.activation_scratch_bytes));
    }
    if (input_max_end < input_begin || output_max_end < output_begin)
        return fail("accessed buffer range is invalid");
    if (!dflash2_head_wrapper_detail::ptr_range_fits(buffers.activation,
                                                     input_max_end))
        return fail("activation range overflow");
    if (!dflash2_head_wrapper_detail::ptr_range_fits(buffers.logits,
                                                     output_max_end))
        return fail("logits range overflow");
    uintptr_t activation_start = 0;
    uintptr_t logits_start = 0;
    if (!dflash2_head_wrapper_detail::ptr_add_checked(buffers.activation,
                                                      input_begin,
                                                      activation_start) ||
        !dflash2_head_wrapper_detail::ptr_add_checked(buffers.logits,
                                                      output_begin,
                                                      logits_start))
        return fail("accessed buffer start overflow");
    const uint64_t input_used_bytes = input_max_end - input_begin;
    const uint64_t output_used_bytes = output_max_end - output_begin;
    const void* activation_range =
        reinterpret_cast<const void*>(activation_start);
    const void* logits_range = reinterpret_cast<const void*>(logits_start);
    auto check_disjoint = [&](const char* a_name, const void* a, uint64_t a_bytes,
                              const char* b_name, const void* b,
                              uint64_t b_bytes) {
        if (!dflash2_head_wrapper_detail::ranges_overlap(a, a_bytes, b, b_bytes))
            return true;
        return fail(std::string(a_name) + " and " + b_name +
                    " ranges overlap");
    };
    if (!check_disjoint("activation", activation_range, input_used_bytes,
                        "logits", logits_range, output_used_bytes))
        return false;
    if (!check_disjoint("activation", activation_range, input_used_bytes,
                        "head storage", storage, head_storage_bytes))
        return false;
    if (!check_disjoint("logits", logits_range, output_used_bytes,
                        "head storage", storage, head_storage_bytes))
        return false;
    if (plan.activation_scratch_bytes != 0) {
        if (!check_disjoint("activation", activation_range, input_used_bytes,
                            "K-quant activation scratch",
                            buffers.activation_scratch,
                            plan.activation_scratch_bytes))
            return false;
        if (!check_disjoint("logits", logits_range, output_used_bytes,
                            "K-quant activation scratch",
                            buffers.activation_scratch,
                            plan.activation_scratch_bytes))
            return false;
        if (!check_disjoint("K-quant activation scratch",
                            buffers.activation_scratch,
                            plan.activation_scratch_bytes,
                            "head storage", storage, head_storage_bytes))
            return false;
    }
    if (actual_kind == Dflash2HeadKind::FP8_B32) {
        if (!check_disjoint("activation", activation_range, input_used_bytes,
                            "FP8 head scales", weight.e8m0, head_scale_bytes))
            return false;
        if (!check_disjoint("logits", logits_range, output_used_bytes,
                            "FP8 head scales", weight.e8m0, head_scale_bytes))
            return false;
        if (!check_disjoint("head storage", storage, head_storage_bytes,
                            "FP8 head scales", weight.e8m0, head_scale_bytes))
            return false;
    }
    out = plan;
    return true;
}

} // namespace strata::nemochonk
