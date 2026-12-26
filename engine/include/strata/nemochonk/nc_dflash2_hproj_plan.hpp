// engine/include/strata/nemochonk/nc_dflash2_hproj_plan.hpp
//
// Host-only (CUDA-free) validation and plan for the DFlash2 selector hidden
// projection (hproj).
//
// Pinned TensorFold (nemochonk_dflash2.zig:482-487) projects the 15 draft slots
// x_draft = x[1..16) through candidate_selector.hidden_projection.weight
// [selector_rank, hidden_size] = [256, 3072] BF16 into hid[0..15) [15, 256]
// BF16. The single M=15 call uses input row 1 (byte 6144 at K=3072) and output
// row 0, so the plan pins input row start 1, hidden K 3072, rank N 256, BF16
// elements, 15 contiguous rows and a 15x256 output.
//
// Scope: host-only validation/planning. No CUDA types, allocations, launches,
// runtime execution, device wrappers, concurrency scheduling or selector code.
// Published config geometry is validated with
// dflash2_buffer_detail::validate_published_geometry() from
// nc_dflash2_buffers.hpp, which pins the fields dflash2_expected_tensors() reads
// and that therefore size the manifest and the hidden-projection weight byte
// offset. That helper checks tap_mode, tap count and target_layer_ids,
// num_target_layers, hidden_size, intermediate_size, head counts and head_dim,
// conv_group_size and conv_kernel_size, num_hidden_layers, vocab_size and
// draft_vocab_size, selector_rank and selector_top_k, dtype, hidden_act,
// is_causal, attention_bias and tie_word_embeddings. The weight shape, extent
// and manifest offset are taken from dflash2_weight_plan_build() in
// nc_dflash2_weights.hpp. Validation covers:
//   - the config fields that helper pins, plus block_size 16 checked here because
//     the helper does not test it. Config fields the helper does not test
//     (mask_token_id, max_position_embeddings, sliding_window, rms_norm_eps,
//     rope_theta, layer_types, no_rope_layers, model_type, cross-field
//     consistency, block_size at parse time) are not validated here and stay the
//     config parser's responsibility;
//   - dense BF16 weight actuals (qtype BF16, !is_fp8, shape [256, 3072]),
//     non-null, 16-byte aligned and contained in the declared weight slab at
//     the manifest entry byte offset (slab present, 16-byte aligned, positive
//     capacity, range overflow);
//   - input/output presence, 16-byte alignment and declared byte capacities,
//     overflow-checked element/byte offsets and every accessed row pointer;
//   - pairwise disjoint accessed ranges: input rows 1..15, output rows 0..14
//     and the hidden-projection weight. Only those accessed ranges are checked;
//     allocator slack, unused declared capacity, input row 0 and other tensors
//     in the weight slab remain caller preconditions.
// Failure leaves the output plan untouched.
//
// M=15 nc_linear scratch-null policy:
//   The planned call is a single nc_linear M=15 BF16 call with scratch=nullptr
//   and scratch_elems=0 (BF16 ignores A_act_img/act_scratch and scratch_elems).
//   This header only plans; it does not launch or claim runtime execution. This
//   plan rejects a non-null scratch pointer or nonzero scratch_elems, and the
//   route statements below follow the merge nc_linear/nc_bf16_linear source in
//   nc_kernels.cu. In merge nc_linear, M > 6 with W.bf16 routes to
//   nc_bf16_linear(..., scratch).
//   With scratch=nullptr, nc_bf16_linear skips the M <= 8 GEMV early path
//   (M=15), skips the FP32 and F16 scratch conversion paths, and runs:
//   caps.bf16_tc -> cuBLAS BF16 GEMM (F32 compute); else on non-HIP CUDA
//   sm >= 70 with K % 32 == 0 and 16-byte-aligned A/W -> WMMA; else chunked
//   4-row BF16 GEMV (15 rows => 4+4+4+3). On HIP the WMMA branch is compiled
//   out, so without bf16_tc the path falls to the chunked 4-row GEMV. Passing
//   nullptr ensures no scratch conversion path dereferences scratch; the plan
//   reports scratch_elems=0 and scratch_bytes=0.
//
// sm_70/sm_75 FP16 staging precision (WMMA route, source-derived):
//   On CUDA sm_70 (Volta) and sm_75 (Turing) caps.bf16_tc is false and
//   caps.fp32_prefill is false, so with scratch=nullptr both scratch branches
//   are skipped and the WMMA branch is reached. This plan already guarantees
//   its conditions (K=3072 so K % 32 == 0, 16-byte-aligned A row, 16-byte-aligned
//   W), so for a device whose reported capability is sm_70 or sm_75 and that
//   matches the declared buffers, a plan-valid M=15 call always takes
//   k_bf16_gemm_wmma and never the chunked GEMV fallback. That statement is
//   read from nc_kernels.cu; it assumes the caller passes buffers on the device
//   nc_bf16_linear probes. That kernel has no FP32 or BF16 staging: it rounds
//   every staged A and W element BF16 -> FP16 in shared memory
//   (nc_kernels.cu k_bf16_gemm_wmma) before the FP16 tensor-core MMA.
//   The conversion is exact only where the value stays a normal FP16 number:
//     - |x| > 65504 saturates to +-65504, so larger BF16 magnitudes and BF16
//       infinities are clamped instead of overflowing;
//     - |x| < 2^-14 (about 6.10e-5) enters the FP16 subnormal range, where
//       round-to-nearest keeps only the few low bits the subnormal grid has, and
//       |x| at or below 2^-25 (half the smallest FP16 subnormal, about 2.98e-8)
//       rounds to zero (BF16 still holds values down to about 1.2e-38, so small
//       weights and activations survive in BF16 but not in the FP16 staging);
//     - a NaN operand passes through fmaxf/fminf into the clamp and becomes
//       -65504 rather than propagating.
//   Hidden-projection weights and the row-1 activations can hold such small or
//   large magnitudes, so this route is not numerically identical to the cuBLAS
//   BF16 route or to the pinned TensorFold GEMV path. No GPU-bit parity is
//   claimed for it.
//
// Route and numerical differences vs pinned TensorFold:
//   Pinned encodeDf2Dense(rows=15, N=256, K=3072) fails the WMMA64 gate because
//   N < 4096 and falls to nc_layers.encodeDense. With N=256 > 16 and rows=15,
//   the source-visible path is Pipelines.multiIdx(15) if that entry exists in
//   the runtime pipeline table (nemochonk_pipes.zig and spv.zig are absent from
//   the pin, so multiIdx(15) availability and exact kernel/SPIR-V semantics are
//   unverified), otherwise the rows <= 16 concurrent two-chunk 8+7 GEMV path
//   (gemv_multi[6] then gemv_r1/gemv_multi for rem=7). The merge M=15 route
//   above depends on device capabilities and can use cuBLAS BF16 TC, CUDA WMMA
//   or 4-row GEMV chunks; accumulation order and rounding therefore differ from
//   the pinned concurrent GEMV path. No GPU-bit parity is claimed; the output
//   feeds selector walk scores.
#pragma once

#include "strata/nemochonk/nc_dflash2_buffers.hpp"
#include "strata/nemochonk/nc_dflash2_weights.hpp"

#include <cstdint>
#include <string>

namespace strata::nemochonk {

inline constexpr int nc_dflash2_hproj_rows = nc_dflash2_block_size - 1;
inline constexpr int nc_dflash2_hproj_hidden_size = nc_dflash2_hidden_size;
inline constexpr int nc_dflash2_hproj_rank = nc_dflash2_selector_rank;
inline constexpr uint64_t nc_dflash2_hproj_input_row_start = 1;
inline constexpr uint64_t nc_dflash2_hproj_alignment_bytes = 16;

// Actual weight view and slab facts. The hidden projection weight is the dense
// BF16 [selector_rank, hidden_size] tensor built by the checkpoint view
// (nc_dflash2_checkpoint.cu: make_bf16_view(slab, entry.element_offset, ...)).
struct Dflash2HprojWeightActuals {
    const void* slab = nullptr;
    uint64_t slab_bytes = 0;
    const void* bf16 = nullptr;
    int64_t rows = 0;
    int64_t cols = 0;
    NcQuantType qtype = NcQuantType::UNKNOWN;
    bool is_fp8 = false;
};

// Actual activation/output buffers and the scratch policy facts. scratch must
// be null and scratch_elems zero for the pinned M=15 BF16 policy.
struct Dflash2HprojBufferActuals {
    const void* input = nullptr;
    uint64_t input_bytes = 0;
    void* output = nullptr;
    uint64_t output_bytes = 0;
    const void* scratch = nullptr;
    uint64_t scratch_elems = 0;
};

struct Dflash2HprojPlan {
    int m = 0;
    int n = 0;
    int k = 0;
    uint64_t input_row_start = 0;
    uint64_t input_rows = 0;
    uint64_t input_required_rows = 0;
    uint64_t input_element_offset = 0;
    uint64_t input_elements = 0;
    uint64_t input_end_element_offset = 0;
    uint64_t input_byte_offset = 0;
    uint64_t input_bytes = 0;
    uint64_t input_end_byte_offset = 0;
    uint64_t output_element_offset = 0;
    uint64_t output_elements = 0;
    uint64_t output_end_element_offset = 0;
    uint64_t output_byte_offset = 0;
    uint64_t output_bytes = 0;
    uint64_t output_end_byte_offset = 0;
    uint64_t weight_elements = 0;
    uint64_t weight_bytes = 0;
    uint64_t weight_plan_byte_offset = 0;
    uint64_t weight_slab_byte_offset = 0;
    uint64_t scratch_elems = 0;
    uint64_t scratch_bytes = 0;
    bool scratch_null = true;
};

namespace dflash2_hproj_detail {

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

inline bool ptr_add_checked(const void* base, uint64_t offset, uintptr_t& out) noexcept {
    const uintptr_t b = reinterpret_cast<uintptr_t>(base);
    if (offset > UINTPTR_MAX - b) return false;
    out = b + offset;
    return true;
}

inline bool range_fits(uintptr_t begin, uint64_t bytes) noexcept {
    return bytes == 0 || bytes - 1 <= UINTPTR_MAX - begin;
}

inline bool ptr_range_fits(const void* base, uint64_t bytes) noexcept {
    return range_fits(reinterpret_cast<uintptr_t>(base), bytes);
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

} // namespace dflash2_hproj_detail

inline bool dflash2_hproj_plan(const Dflash2Config& cfg,
                               const Dflash2HprojWeightActuals& weight,
                               const Dflash2HprojBufferActuals& buffers,
                               Dflash2HprojPlan& out,
                               std::string& err) {
    auto fail = [&](const std::string& m) { err = "hproj plan: " + m; return false; };

    std::string geom_err;
    if (!dflash2_buffer_detail::validate_published_geometry(cfg, geom_err))
        return fail(geom_err);
    if (cfg.block_size != nc_dflash2_block_size) {
        return fail("unsupported block_size " + std::to_string(cfg.block_size) +
                    " (supported: " + std::to_string(nc_dflash2_block_size) + ")");
    }

    Dflash2WeightPlan weight_plan;
    std::string weight_plan_err;
    if (!dflash2_weight_plan_build(cfg, weight_plan, weight_plan_err)) {
        err = weight_plan_err;
        return false;
    }
    const Dflash2WeightEntry* entry = nullptr;
    for (const Dflash2WeightEntry& e : weight_plan.entries) {
        if (e.name == "candidate_selector.hidden_projection.weight") {
            entry = &e;
            break;
        }
    }
    if (entry == nullptr)
        return fail("weight plan is missing candidate_selector.hidden_projection.weight");
    if (entry->shape.size() != 2 ||
        entry->shape[0] != (int64_t)nc_dflash2_hproj_rank ||
        entry->shape[1] != (int64_t)nc_dflash2_hproj_hidden_size) {
        return fail("hidden projection weight shape mismatch (expected [256, 3072])");
    }
    if ((entry->byte_offset % nc_dflash2_hproj_alignment_bytes) != 0)
        return fail("hidden projection weight manifest offset is not 16-byte aligned");

    const uint64_t M = (uint64_t)nc_dflash2_hproj_rows;
    const uint64_t N = (uint64_t)nc_dflash2_hproj_rank;
    const uint64_t K = (uint64_t)nc_dflash2_hproj_hidden_size;
    const uint64_t elem_bytes = nc_dflash2_weight_element_bytes;

    uint64_t weight_elements = 0;
    uint64_t weight_bytes = 0;
    if (!dflash2_hproj_detail::mul_checked(N, K, weight_elements) ||
        !dflash2_hproj_detail::mul_checked(weight_elements, elem_bytes, weight_bytes)) {
        return fail("hidden projection weight byte size overflow");
    }
    if (entry->elements != weight_elements || entry->bytes != weight_bytes)
        return fail("hidden projection weight manifest size mismatch");

    if (buffers.scratch != nullptr)
        return fail("M=15 hproj nc_linear policy requires scratch=nullptr");
    if (buffers.scratch_elems != 0)
        return fail("M=15 hproj nc_linear policy requires scratch_elems=0");

    Dflash2HprojPlan p;
    p.m = nc_dflash2_hproj_rows;
    p.n = nc_dflash2_hproj_rank;
    p.k = nc_dflash2_hproj_hidden_size;
    p.input_row_start = nc_dflash2_hproj_input_row_start;
    p.input_rows = M;
    p.weight_elements = weight_elements;
    p.weight_bytes = weight_bytes;
    p.weight_plan_byte_offset = entry->byte_offset;
    p.scratch_elems = 0;
    p.scratch_bytes = 0;
    p.scratch_null = true;

    uint64_t input_row_bytes = 0;
    uint64_t output_row_bytes = 0;
    if (!dflash2_hproj_detail::mul_checked(K, elem_bytes, input_row_bytes) ||
        !dflash2_hproj_detail::mul_checked(N, elem_bytes, output_row_bytes)) {
        return fail("row byte size overflow");
    }
    uint64_t input_end_row = 0;
    if (!dflash2_hproj_detail::add_checked(nc_dflash2_hproj_input_row_start, M,
                                           input_end_row)) {
        return fail("input row extent overflow");
    }
    p.input_required_rows = input_end_row;
    if (!dflash2_hproj_detail::mul_checked(M, K, p.input_elements) ||
        !dflash2_hproj_detail::mul_checked(p.input_elements, elem_bytes,
                                           p.input_bytes) ||
        !dflash2_hproj_detail::mul_checked(nc_dflash2_hproj_input_row_start, K,
                                           p.input_element_offset) ||
        !dflash2_hproj_detail::mul_checked(p.input_element_offset, elem_bytes,
                                           p.input_byte_offset) ||
        !dflash2_hproj_detail::mul_checked(input_end_row, K,
                                           p.input_end_element_offset) ||
        !dflash2_hproj_detail::mul_checked(p.input_end_element_offset, elem_bytes,
                                           p.input_end_byte_offset)) {
        return fail("input element or byte offset overflow");
    }
    uint64_t input_end_check = 0;
    if (!dflash2_hproj_detail::add_checked(p.input_byte_offset, p.input_bytes,
                                           input_end_check) ||
        input_end_check != p.input_end_byte_offset) {
        return fail("input accessed end offset overflow");
    }
    if (!dflash2_hproj_detail::mul_checked(M, N, p.output_elements) ||
        !dflash2_hproj_detail::mul_checked(p.output_elements, elem_bytes,
                                           p.output_bytes) ||
        !dflash2_hproj_detail::mul_checked(p.output_element_offset, elem_bytes,
                                           p.output_byte_offset) ||
        !dflash2_hproj_detail::add_checked(p.output_element_offset,
                                           p.output_elements,
                                           p.output_end_element_offset) ||
        !dflash2_hproj_detail::add_checked(p.output_byte_offset, p.output_bytes,
                                           p.output_end_byte_offset)) {
        return fail("output element or byte offset overflow");
    }

    if (buffers.input == nullptr) return fail("input x buffer pointer is null");
    if (!dflash2_hproj_detail::aligned16(buffers.input))
        return fail("input x base pointer is not 16-byte aligned");
    if (!dflash2_hproj_detail::ptr_range_fits(buffers.input, buffers.input_bytes))
        return fail("input x capacity range overflow");
    if (buffers.input_bytes < p.input_end_byte_offset) {
        return fail("input x capacity " + std::to_string(buffers.input_bytes) +
                    " is smaller than required " +
                    std::to_string(p.input_end_byte_offset));
    }
    uintptr_t input_begin = 0;
    if (!dflash2_hproj_detail::ptr_add_checked(buffers.input, p.input_byte_offset,
                                               input_begin))
        return fail("input x accessed range offset overflow");
    if (!dflash2_hproj_detail::range_fits(input_begin, p.input_bytes))
        return fail("input x accessed range overflow");
    for (uint64_t r = 0; r < M; ++r) {
        uint64_t row_index = 0;
        uint64_t row_elems = 0;
        uint64_t row_off = 0;
        uint64_t row_end = 0;
        if (!dflash2_hproj_detail::add_checked(nc_dflash2_hproj_input_row_start, r,
                                               row_index) ||
            !dflash2_hproj_detail::mul_checked(row_index, K, row_elems) ||
            !dflash2_hproj_detail::mul_checked(row_elems, elem_bytes, row_off) ||
            !dflash2_hproj_detail::add_checked(row_off, input_row_bytes, row_end)) {
            return fail("input row " + std::to_string(r) + " offset overflow");
        }
        if (row_end > p.input_end_byte_offset) {
            return fail("input row " + std::to_string(r) +
                        " exceeds input extent");
        }
        uintptr_t row_addr = 0;
        if (!dflash2_hproj_detail::ptr_add_checked(buffers.input, row_off, row_addr))
            return fail("input row " + std::to_string(r) +
                        " pointer offset overflow");
        if ((row_addr & 15u) != 0) {
            return fail("input row " + std::to_string(r) +
                        " effective pointer is not 16-byte aligned");
        }
    }

    if (buffers.output == nullptr) return fail("output hid buffer pointer is null");
    if (!dflash2_hproj_detail::aligned16(buffers.output))
        return fail("output hid base pointer is not 16-byte aligned");
    if (!dflash2_hproj_detail::ptr_range_fits(buffers.output, buffers.output_bytes))
        return fail("output hid capacity range overflow");
    if (buffers.output_bytes < p.output_end_byte_offset) {
        return fail("output hid capacity " + std::to_string(buffers.output_bytes) +
                    " is smaller than required " +
                    std::to_string(p.output_end_byte_offset));
    }
    uintptr_t output_addr = 0;
    if (!dflash2_hproj_detail::ptr_add_checked(buffers.output, p.output_byte_offset,
                                               output_addr))
        return fail("output hid accessed range offset overflow");
    if (!dflash2_hproj_detail::range_fits(output_addr, p.output_bytes))
        return fail("output hid accessed range overflow");
    for (uint64_t r = 0; r < M; ++r) {
        uint64_t row_off = 0;
        uint64_t row_end = 0;
        if (!dflash2_hproj_detail::mul_checked(r, output_row_bytes, row_off) ||
            !dflash2_hproj_detail::add_checked(row_off, output_row_bytes, row_end)) {
            return fail("output row " + std::to_string(r) + " offset overflow");
        }
        if (row_end > p.output_end_byte_offset) {
            return fail("output row " + std::to_string(r) +
                        " exceeds output extent");
        }
        uintptr_t row_addr = 0;
        if (!dflash2_hproj_detail::ptr_add_checked(buffers.output, row_off, row_addr))
            return fail("output row " + std::to_string(r) +
                        " pointer offset overflow");
        if ((row_addr & 15u) != 0) {
            return fail("output row " + std::to_string(r) +
                        " effective pointer is not 16-byte aligned");
        }
    }

    if (weight.slab == nullptr) return fail("weight slab pointer is null");
    if (!dflash2_hproj_detail::aligned16(weight.slab))
        return fail("weight slab base pointer is not 16-byte aligned");
    if (weight.slab_bytes == 0)
        return fail("weight slab byte capacity must be positive");
    if (!dflash2_hproj_detail::ptr_range_fits(weight.slab, weight.slab_bytes))
        return fail("weight slab range overflow");
    if (weight.qtype != NcQuantType::BF16 || weight.is_fp8)
        return fail("hidden projection weight must be dense BF16 without is_fp8");
    if (weight.rows != (int64_t)nc_dflash2_hproj_rank ||
        weight.cols != (int64_t)nc_dflash2_hproj_hidden_size) {
        return fail("hidden projection weight dimensions do not match expected "
                    "[256, 3072]");
    }
    if (weight.bf16 == nullptr)
        return fail("hidden projection weight pointer is null");
    if (!dflash2_hproj_detail::aligned16(weight.bf16))
        return fail("hidden projection weight pointer is not 16-byte aligned");
    if (!dflash2_hproj_detail::ptr_range_fits(weight.bf16, p.weight_bytes))
        return fail("hidden projection weight range overflow");
    if (!dflash2_hproj_detail::within_slab(weight.bf16, p.weight_bytes,
                                          weight.slab, weight.slab_bytes)) {
        return fail("hidden projection weight lies outside the declared weight slab");
    }
    const uintptr_t slab_addr = reinterpret_cast<uintptr_t>(weight.slab);
    const uintptr_t weight_addr = reinterpret_cast<uintptr_t>(weight.bf16);
    p.weight_slab_byte_offset = static_cast<uint64_t>(weight_addr - slab_addr);
    if (p.weight_slab_byte_offset != entry->byte_offset) {
        return fail("hidden projection weight slab offset " +
                    std::to_string(p.weight_slab_byte_offset) +
                    " does not match manifest offset " +
                    std::to_string(entry->byte_offset));
    }

    if (dflash2_hproj_detail::ranges_overlap(input_begin, p.input_bytes,
                                             output_addr, p.output_bytes)) {
        return fail("input x and output hid accessed ranges overlap");
    }
    if (dflash2_hproj_detail::ranges_overlap(input_begin, p.input_bytes,
                                             weight_addr, p.weight_bytes)) {
        return fail("input x and hidden projection weight accessed ranges overlap");
    }
    if (dflash2_hproj_detail::ranges_overlap(output_addr, p.output_bytes,
                                             weight_addr, p.weight_bytes)) {
        return fail("output hid and hidden projection weight accessed ranges overlap");
    }

    out = p;
    return true;
}

} // namespace strata::nemochonk
