// engine/include/strata/nemochonk/nc_dflash2_selector_launch.hpp
//
// CUDA-free validation and launch arguments for the standalone, full-vocabulary
// linear DFlash2 selector composition (Top-32 part -> Top-32 join -> bilinear
// greedy walk).
//
// Pinned TensorFold (tensorfold_pin/engines/vulkan_tf/src/nemochonk_dflash2.zig,
// non-tree branch of encodeBlock) runs exactly three selector dispatches on the
// 15 draft slots after the head projection:
//   topk32_part  grid (chunks, slots, 1) block 256
//   topk32_join  grid (slots, 1, 1)      block 256
//   walk         grid (1, 1, 1)          block (32, 32)
// with slots = block_size - 1 = 15, head_vocab = vocab = 262144 (the pinned
// published single-GPU path is the full head; the shortlist path that passes a
// draft_to_vocab LUT is out of scope), chunks = ceil(262144/2048) = 128,
// has_lut = false. Pinned non-shortlist actually binds lut = self.ids while
// has_lut is 0, so the pinned kernel never reads it; this composition passes
// lut = nullptr with has_lut = false instead, which the kernel and the launcher
// treat identically because the pointer is only required when has_lut is set.
// top_k = selector_top_k = 32, rank = selector_rank = 256, softcap from the
// pinned config (final_logit_softcapping, published default 0.0) and inv_t from
// the decoding call (pinned callers pass 1.0). This header only derives and
// validates those arguments; it launches nothing and allocates nothing.
//
// Reuse, not duplication:
//   - buffer geometry, categories and declared minimum access alignment come
//     from the caller's own dflash2_buffer_plan() (nc_dflash2_buffers.hpp), so
//     the selector consumes the same plan that sized its allocations;
//   - config geometry comes from
//     dflash2_buffer_detail::validate_published_geometry();
//   - codebook shape, byte extent and manifest byte offset come from
//     dflash2_weight_plan_build() (nc_dflash2_weights.hpp);
//   - the hidden-projection input extent comes from nc_dflash2_hproj_plan.hpp,
//     which is the producer of hid (hproj writes 15 x 256 BF16 = 7680 bytes);
//   - the three kernels stay in nc_dflash2_draft_device.cu/.cuh. No kernel,
//     no sizing formula for the pinned values, and no selector arithmetic is
//     duplicated here. The device TU keeps its own file-static predicate
//     copies (not shared with nc_dflash2_draft.hpp); they add grid bounds, so
//     this adapter checks the header predicates plus those same grid bounds.
//
// Validation, all of it before the first launch request:
//   - published config geometry, block_size, and the selector-side parameters
//     slots/rank/top_k/vocab/chunks against the frozen pinned values, plus
//     finite softcap >= 0 and finite inv_t > 0 (pinned kernels impose no
//     subnormal restriction, so subnormals are accepted);
//   - the caller plan is the full-vocabulary published plan: head_vocab and
//     chunks match, and the logits/hid/pval/pid/tval/tid/seq/probs entries
//     exist with the expected category, ownership, byte size and minimum
//     alignment;
//   - every passed buffer is non-null, aligned to its plan minimum, has a
//     declared byte capacity that covers the required extent, and its pointer
//     range does not overflow;
//   - both codebooks are located in the weight plan as
//     [vocab, rank] BF16 at their manifest byte offset, the actual pointers are
//     non-null, 16-byte aligned, inside the declared weight slab exactly at that
//     offset, and their 134,217,728-byte extents do not overflow;
//   - all accessed byte ranges are pairwise disjoint: the logits rows read by
//     part, the pval/pids scratch written by part and read by join, the
//     tval/tids output written by join and read by walk, the hid rows read by
//     walk, both codebooks read by walk, seq, and probs. seq is the single
//     documented in-place buffer: walk reads seq[0] (the staged pending token)
//     and writes seq[1..15], so it is checked as one range against every other
//     range and never aliases them;
//   - kernel grid/thread geometry (chunks <= 2147483647 and slots <= 65535 for
//     part, slots <= 2147483647 for join, one block for walk) and every size_t /
//     uint64 product are overflow-checked.
// On failure the output argument set is untouched, no launch is requested and no
// buffer is modified by this code.
//
// Caller-owned facts this header cannot check:
//   - device accessibility and lifetime of all buffers until the stream
//     completes, allocator slack, unused declared capacity, and other tensors
//     that share the same allocation or weight slab outside the accessed ranges;
//   - that logits were produced by a validated head projection for the same 15
//     rows, and that hid was produced by the validated hproj launcher;
//   - mapped-memory visibility: seq and probs are the pinned host-mapped
//     selector buffers (Dflash2BufferOwnership::DraftHostMapped). The caller must
//     stage seq[0] and flush that mapped range before the selector is enqueued,
//     and must wait for the stream before reading seq[1..15] or probs and must
//     invalidate the mapped ranges afterwards, exactly as the pinned decode loop
//     does (flushMapped(seq, 0, 4) before the block, waitIdle then
//     invalidateMapped(seq, 0, 16*4) and invalidateMapped(probs, 0, 15*4) after
//     it). A device-local seq/probs allocation needs no flush/invalidate but does
//     need a completed copy-back; the plan can now say so: with
//     Dflash2BufferPlanOptions::seq_probs_device_local both entries are
//     DraftDevice and this validator accepts them as a pair (never one of each);
//   - stream completion and error handling: the three launches are asynchronous
//     and ordered only by the single stream they are given (a null stream means
//     the default stream for all three). A true return means validation passed
//     and all three launch requests were issued; it never means a launch was
//     accepted, that the kernels ran, or that they succeeded. The composed
//     launcher does not synchronize, poll, allocate, or query CUDA/HIP errors;
//     the caller must check the stream error at its own stream boundary, and must
//     not read any selector output before that boundary;
//   - poison/no-parity: a device-side failure can leave pvals/pids/tval/tids/
//     seq/probs partially written with no rollback and no atomicity across the
//     three dispatches, so after a stream error every selector output (and any
//     target state that consumed it) must be treated as poisoned and rebuilt.
//     No GPU-bit parity with the pinned TensorFold selector is claimed: pinned
//     OpExp/OpFMax/OpTanh live in the missing spv.zig, and this composition runs
//     with the engine's fast-math/FTZ flags, whose expf/tanhf/fmaxf and denormal
//     flushing can differ from the pinned SPIR-V and from the host reference in
//     nc_dflash2_draft.hpp.
#pragma once

#include "strata/nemochonk/nc_dflash2_buffers.hpp"
#include "strata/nemochonk/nc_dflash2_draft.hpp"
#include "strata/nemochonk/nc_dflash2_hproj_plan.hpp"

#include <cmath>
#include <cstdint>
#include <string>

namespace strata::nemochonk {

inline constexpr int nc_dflash2_selector_linear_slots = nc_dflash2_block_size - 1;
inline constexpr int nc_dflash2_selector_linear_rank = nc_dflash2_selector_rank;
inline constexpr int nc_dflash2_selector_linear_top_k = nc_dflash2_selector_top_k;
inline constexpr int nc_dflash2_selector_linear_vocab = nc_dflash2_vocab_size;
inline constexpr int nc_dflash2_selector_linear_chunks =
    (nc_dflash2_selector_linear_vocab + (int)nc_dflash2_selector_topk_chunk - 1) /
    (int)nc_dflash2_selector_topk_chunk;
inline constexpr uint64_t nc_dflash2_selector_linear_elem_bytes_bf16 = 2;
inline constexpr uint64_t nc_dflash2_selector_linear_elem_bytes_word = 4;
inline constexpr uint64_t nc_dflash2_selector_linear_align_bf16 = 2;
inline constexpr uint64_t nc_dflash2_selector_linear_align_word = 4;
inline constexpr uint64_t nc_dflash2_selector_linear_codebook_align = 16;
inline constexpr uint64_t nc_dflash2_selector_linear_seq_write_element_offset = 1;
inline constexpr int nc_dflash2_selector_linear_max_grid_y = 65535;
inline constexpr int64_t nc_dflash2_selector_linear_max_grid_x = 2147483647LL;

inline constexpr uint64_t nc_dflash2_selector_linear_logits_bytes =
    (uint64_t)nc_dflash2_selector_linear_slots * (uint64_t)nc_dflash2_selector_linear_vocab *
    nc_dflash2_selector_linear_elem_bytes_bf16;
inline constexpr uint64_t nc_dflash2_selector_linear_part_bytes =
    (uint64_t)nc_dflash2_selector_linear_slots * (uint64_t)nc_dflash2_selector_linear_chunks *
    (uint64_t)nc_dflash2_selector_linear_top_k * nc_dflash2_selector_linear_elem_bytes_word;
inline constexpr uint64_t nc_dflash2_selector_linear_top_bytes =
    (uint64_t)nc_dflash2_selector_linear_slots * (uint64_t)nc_dflash2_selector_linear_top_k *
    nc_dflash2_selector_linear_elem_bytes_word;
// hid is the validated hproj output (nc_dflash2_hproj_plan.hpp): 15 rows of 256
// BF16, one row per draft slot, written from activation row 1.
inline constexpr uint64_t nc_dflash2_selector_linear_hid_bytes =
    (uint64_t)nc_dflash2_hproj_rows * (uint64_t)nc_dflash2_hproj_rank *
    nc_dflash2_weight_element_bytes;
inline constexpr uint64_t nc_dflash2_selector_linear_seq_bytes =
    ((uint64_t)nc_dflash2_selector_linear_slots + 1ULL) * nc_dflash2_selector_linear_elem_bytes_word;
inline constexpr uint64_t nc_dflash2_selector_linear_probs_bytes =
    (uint64_t)nc_dflash2_selector_linear_slots * nc_dflash2_selector_linear_elem_bytes_word;
inline constexpr uint64_t nc_dflash2_selector_linear_codebook_elements =
    (uint64_t)nc_dflash2_selector_linear_vocab * (uint64_t)nc_dflash2_selector_linear_rank;
inline constexpr uint64_t nc_dflash2_selector_linear_codebook_bytes =
    nc_dflash2_selector_linear_codebook_elements * nc_dflash2_selector_linear_elem_bytes_bf16;

static_assert(nc_dflash2_selector_linear_slots == 15,
              "the pinned linear selector always runs 15 draft slots");
static_assert(nc_dflash2_selector_linear_rank == 256,
              "the pinned walk requires rank 256");
static_assert(nc_dflash2_selector_linear_top_k == 32,
              "the pinned walk requires top_k 32");
static_assert(nc_dflash2_selector_linear_vocab == 262144,
              "the published full-vocabulary head is 262144 tokens");
static_assert(nc_dflash2_selector_linear_chunks == 128,
              "the published full-vocabulary head is 128 Top-32 chunks");
static_assert((uint64_t)nc_dflash2_selector_linear_chunks *
                      (uint64_t)nc_dflash2_selector_linear_top_k ==
                  nc_dflash2_selector_join_capacity,
              "the published chunk count fills the join capacity exactly");
static_assert(nc_dflash2_selector_linear_logits_bytes == 7864320ULL,
              "published logits extent");
static_assert(nc_dflash2_selector_linear_part_bytes == 245760ULL,
              "published pval/pid extent");
static_assert(nc_dflash2_selector_linear_top_bytes == 1920ULL,
              "published tval/tid extent");
static_assert(nc_dflash2_hproj_rows == nc_dflash2_selector_linear_slots,
              "hproj writes exactly one row per draft slot");
static_assert(nc_dflash2_hproj_rank == nc_dflash2_selector_linear_rank,
              "hproj output rank is the selector rank");
static_assert(nc_dflash2_selector_linear_hid_bytes == 7680ULL,
              "published hid extent");
static_assert(nc_dflash2_selector_linear_seq_bytes == 64ULL,
              "published seq extent");
static_assert(nc_dflash2_selector_linear_probs_bytes == 60ULL,
              "published probs extent");
static_assert(nc_dflash2_selector_linear_codebook_bytes == 134217728ULL,
              "published codebook extent");

// Actual codebook storage. The draft slab owns both codebooks; the selector only
// borrows them. Pointers must sit at the weight plan manifest offset inside the
// declared slab.
struct Dflash2SelectorCodebookActuals {
    const void* slab = nullptr;
    uint64_t slab_bytes = 0;
    const void* predecessor = nullptr;
    const void* successor = nullptr;
};

// Actual selector buffers and their declared byte capacities. slots/rank/top_k/
// vocab/chunks are derived, never passed by the caller.
struct Dflash2SelectorBufferActuals {
    const void* logits = nullptr;
    uint64_t logits_bytes = 0;
    void* pvals = nullptr;
    uint64_t pvals_bytes = 0;
    void* pids = nullptr;
    uint64_t pids_bytes = 0;
    void* tvals = nullptr;
    uint64_t tvals_bytes = 0;
    void* tids = nullptr;
    uint64_t tids_bytes = 0;
    const void* hid = nullptr;
    uint64_t hid_bytes = 0;
    void* seq = nullptr;
    uint64_t seq_bytes = 0;
    void* probs = nullptr;
    uint64_t probs_bytes = 0;
};

struct Dflash2SelectorPlan {
    int slots = 0;
    int rank = 0;
    int top_k = 0;
    int vocab = 0;
    int chunks = 0;
    uint64_t logits_bytes = 0;
    uint64_t pvals_bytes = 0;
    uint64_t pids_bytes = 0;
    uint64_t tvals_bytes = 0;
    uint64_t tids_bytes = 0;
    uint64_t hid_bytes = 0;
    uint64_t seq_bytes = 0;
    uint64_t seq_write_element_offset = 0;
    uint64_t seq_write_elements = 0;
    uint64_t probs_bytes = 0;
    uint64_t codebook_elements = 0;
    uint64_t codebook_bytes = 0;
    uint64_t predecessor_slab_byte_offset = 0;
    uint64_t successor_slab_byte_offset = 0;
    uint64_t part_grid_x = 0;
    uint64_t part_grid_y = 0;
    uint64_t part_block_x = 0;
    uint64_t join_grid_x = 0;
    uint64_t join_block_x = 0;
    uint64_t walk_grid_x = 0;
    uint64_t walk_grid_y = 0;
    uint64_t walk_block_x = 0;
    uint64_t walk_block_y = 0;
    float softcap = 0.0f;
    float inv_t = 0.0f;
};

// Validated launch arguments for the three selector dispatches. Every pointer is
// the validated base pointer; the byte fields are the accessed extents that were
// cross-checked against the caller's declared capacities.
struct Dflash2SelectorLaunchArgs {
    const void* logits = nullptr;
    uint64_t logits_bytes = 0;
    void* pvals = nullptr;
    uint64_t pvals_bytes = 0;
    void* pids = nullptr;
    uint64_t pids_bytes = 0;
    void* tvals = nullptr;
    uint64_t tvals_bytes = 0;
    void* tids = nullptr;
    uint64_t tids_bytes = 0;
    const void* hid = nullptr;
    uint64_t hid_bytes = 0;
    const void* predecessor = nullptr;
    uint64_t predecessor_bytes = 0;
    const void* successor = nullptr;
    uint64_t successor_bytes = 0;
    void* seq = nullptr;
    uint64_t seq_bytes = 0;
    void* probs = nullptr;
    uint64_t probs_bytes = 0;
    int slots = 0;
    int rank = 0;
    int top_k = 0;
    int vocab = 0;
    int chunks = 0;
    float softcap = 0.0f;
    float inv_t = 0.0f;
    Dflash2SelectorPlan plan;
};

namespace dflash2_selector_detail {

inline const Dflash2BufferEntry* find_entry(const Dflash2BufferPlan& plan,
                                            const char* name) noexcept {
    for (const Dflash2BufferEntry& e : plan.entries) {
        if (e.name == name) return &e;
    }
    return nullptr;
}

inline bool grid_limits_ok(int slots, int chunks) noexcept {
    if (slots <= 0 || static_cast<int64_t>(slots) > nc_dflash2_selector_linear_max_grid_x)
        return false;
    if (chunks <= 0 || static_cast<int64_t>(chunks) > nc_dflash2_selector_linear_max_grid_x)
        return false;
    if (slots > nc_dflash2_selector_linear_max_grid_y) return false;
    return true;
}

} // namespace dflash2_selector_detail

inline bool dflash2_selector_launch_args(const Dflash2Config& cfg,
                                         const Dflash2BufferPlan& plan,
                                         const Dflash2SelectorCodebookActuals& codebooks,
                                         const Dflash2SelectorBufferActuals& buffers,
                                         float inv_t,
                                         Dflash2SelectorLaunchArgs& out,
                                         std::string& err) {
    auto fail = [&](const std::string& m) { err = "selector launch: " + m; return false; };
    using dflash2_hproj_detail::add_checked;
    using dflash2_hproj_detail::aligned16;
    using dflash2_hproj_detail::mul_checked;
    using dflash2_hproj_detail::ptr_add_checked;
    using dflash2_hproj_detail::ptr_range_fits;
    using dflash2_hproj_detail::ranges_overlap;
    using dflash2_hproj_detail::range_fits;
    using dflash2_hproj_detail::within_slab;

    std::string geom_err;
    if (!dflash2_buffer_detail::validate_published_geometry(cfg, geom_err))
        return fail(geom_err);
    if (cfg.block_size != nc_dflash2_block_size) {
        return fail("unsupported block_size " + std::to_string(cfg.block_size) +
                    " (supported: " + std::to_string(nc_dflash2_block_size) + ")");
    }
    if (cfg.selector_rank != nc_dflash2_selector_linear_rank ||
        cfg.selector_top_k != nc_dflash2_selector_linear_top_k) {
        return fail("selector rank/top_k are not the pinned rank 256 / top_k 32");
    }
    if (cfg.vocab_size != nc_dflash2_selector_linear_vocab)
        return fail("unsupported vocab_size " + std::to_string(cfg.vocab_size));
    // softcap is the published config value, not a caller choice: the pinned
    // walk reads final_logit_softcapping, which the config parser already pins.
    const float softcap = cfg.final_logit_softcapping;
    if (!std::isfinite(softcap) || softcap < 0.0f)
        return fail("softcap must be finite and >= 0");
    if (!std::isfinite(inv_t) || inv_t <= 0.0f)
        return fail("inv_t must be finite and > 0");

    const int slots = nc_dflash2_selector_linear_slots;
    const int rank = nc_dflash2_selector_linear_rank;
    const int top_k = nc_dflash2_selector_linear_top_k;
    const int vocab = nc_dflash2_selector_linear_vocab;
    const int chunks = nc_dflash2_selector_linear_chunks;
    if (!dflash2_selector_detail::grid_limits_ok(slots, chunks))
        return fail("selector grid geometry exceeds the device limits");
    // Reuse the primitives' host predicates (nc_dflash2_draft.hpp) so the
    // composition cannot ask for a shape they reject. The device TU keeps its
    // own file-static copies of these predicates plus the grid limits, so
    // grid_limits_ok() above repeats those exact bounds (part: slots <= 65535
    // and chunks <= 2^31-1; join: slots <= 2^31-1) to keep the inner launchers
    // from rejecting the composition after part has been issued.
    if (!dflash2_draft_detail::topk32_part_geometry_ok(slots, vocab, top_k, chunks))
        return fail("topk32_part geometry is not the pinned 15 x 262144 x 32 x 128 shape");
    if (!dflash2_draft_detail::topk32_join_geometry_ok(slots, top_k, chunks))
        return fail("topk32_join geometry exceeds the 4096-item join capacity");
    if (!dflash2_draft_detail::walk_geometry_ok(slots, rank, top_k, vocab, softcap, inv_t))
        return fail("walk geometry is not the pinned slots 15 / rank 256 / top_k 32 / vocab 262144");

    // The caller's plan must be the full-vocabulary published plan, so the entry
    // sizes and alignments below describe these very allocations.
    if (plan.head_vocab != (uint64_t)vocab) {
        return fail("buffer plan head_vocab " + std::to_string(plan.head_vocab) +
                    " is not the full selector vocabulary " + std::to_string(vocab));
    }
    if (plan.chunks != (uint64_t)chunks) {
        return fail("buffer plan chunk count " + std::to_string(plan.chunks) +
                    " is not the published selector chunk count " + std::to_string(chunks));
    }
    if (plan.absorb_batch_rows != nc_dflash2_absorb_max_rows)
        return fail("buffer plan does not describe the published absorb batching");

    struct ExpectedEntry {
        const char* name;
        Dflash2BufferCategory category;
        Dflash2BufferOwnership ownership;
        uint64_t bytes;
        uint64_t min_alignment;
        // seq and probs only: the two state buffers may also be planned device-local
        // (Dflash2BufferPlanOptions::seq_probs_device_local). Every other row is pinned.
        bool device_local_ok;
    };
    const ExpectedEntry expected[] = {
        { "logits", Dflash2BufferCategory::Head, Dflash2BufferOwnership::DraftDevice,
          nc_dflash2_selector_linear_logits_bytes, nc_dflash2_selector_linear_align_bf16, false },
        { "hid", Dflash2BufferCategory::Selector, Dflash2BufferOwnership::DraftDevice,
          nc_dflash2_selector_linear_hid_bytes, nc_dflash2_selector_linear_align_bf16, false },
        { "pval", Dflash2BufferCategory::Selector, Dflash2BufferOwnership::DraftDevice,
          nc_dflash2_selector_linear_part_bytes, nc_dflash2_selector_linear_align_word, false },
        { "pid", Dflash2BufferCategory::Selector, Dflash2BufferOwnership::DraftDevice,
          nc_dflash2_selector_linear_part_bytes, nc_dflash2_selector_linear_align_word, false },
        { "tval", Dflash2BufferCategory::Selector, Dflash2BufferOwnership::DraftDevice,
          nc_dflash2_selector_linear_top_bytes, nc_dflash2_selector_linear_align_word, false },
        { "tid", Dflash2BufferCategory::Selector, Dflash2BufferOwnership::DraftDevice,
          nc_dflash2_selector_linear_top_bytes, nc_dflash2_selector_linear_align_word, false },
        { "seq", Dflash2BufferCategory::HostState, Dflash2BufferOwnership::DraftHostMapped,
          nc_dflash2_selector_linear_seq_bytes, nc_dflash2_selector_linear_align_word, true },
        { "probs", Dflash2BufferCategory::HostState, Dflash2BufferOwnership::DraftHostMapped,
          nc_dflash2_selector_linear_probs_bytes, nc_dflash2_selector_linear_align_word, true },
    };
    for (const ExpectedEntry& x : expected) {
        const Dflash2BufferEntry* e = dflash2_selector_detail::find_entry(plan, x.name);
        if (e == nullptr)
            return fail(std::string("buffer plan is missing the ") + x.name + " entry");
        if (e->category != x.category)
            return fail(std::string("buffer plan ") + x.name + " entry has the wrong category");
        if (e->ownership != x.ownership &&
            !(x.device_local_ok && e->ownership == Dflash2BufferOwnership::DraftDevice))
            return fail(std::string("buffer plan ") + x.name + " entry has the wrong ownership");
        if (e->bytes != x.bytes) {
            return fail(std::string("buffer plan ") + x.name + " entry is " +
                        std::to_string(e->bytes) + " bytes, expected " +
                        std::to_string(x.bytes));
        }
        if (e->min_alignment_bytes != x.min_alignment)
            return fail(std::string("buffer plan ") + x.name +
                        " entry declares the wrong minimum alignment");
        if (e->allocation_alignment_bytes < x.min_alignment)
            return fail(std::string("buffer plan ") + x.name +
                        " allocation alignment is below its access minimum");
    }
    // Pair consistency, required for fail-closed admission: the per-entry rule above admits a
    // device-local seq on its own, so a plan with one device and one mapped state buffer would
    // otherwise pass here and reach a device call with a mixed pair the probe gate refuses.
    {
        const Dflash2BufferEntry* seq_e = dflash2_selector_detail::find_entry(plan, "seq");
        const Dflash2BufferEntry* probs_e = dflash2_selector_detail::find_entry(plan, "probs");
        // Both are non-null: the loop above refused a missing entry.
        if (seq_e->ownership != probs_e->ownership)
            return fail("buffer plan seq and probs entries disagree on ownership: the two state "
                        "buffers must both be host-mapped or both be device-local");
    }

    // Codebook geometry and manifest placement from the weight plan.
    Dflash2WeightPlan weight_plan;
    std::string weight_plan_err;
    if (!dflash2_weight_plan_build(cfg, weight_plan, weight_plan_err)) {
        err = weight_plan_err;
        return false;
    }
    const Dflash2WeightEntry* pred_entry = nullptr;
    const Dflash2WeightEntry* succ_entry = nullptr;
    for (const Dflash2WeightEntry& e : weight_plan.entries) {
        if (e.name == "candidate_selector.predecessor_codebook") pred_entry = &e;
        if (e.name == "candidate_selector.successor_codebook") succ_entry = &e;
    }
    if (pred_entry == nullptr)
        return fail("weight plan is missing candidate_selector.predecessor_codebook");
    if (succ_entry == nullptr)
        return fail("weight plan is missing candidate_selector.successor_codebook");
    for (const Dflash2WeightEntry* e : { pred_entry, succ_entry }) {
        if (e->shape.size() != 2 || e->shape[0] != (int64_t)vocab ||
            e->shape[1] != (int64_t)rank) {
            return fail("codebook " + e->name + " shape is not [262144, 256]");
        }
        if (e->elements != nc_dflash2_selector_linear_codebook_elements ||
            e->bytes != nc_dflash2_selector_linear_codebook_bytes) {
            return fail("codebook " + e->name + " manifest size mismatch");
        }
        if ((e->byte_offset % nc_dflash2_selector_linear_codebook_align) != 0) {
            return fail("codebook " + e->name + " manifest offset is not 16-byte aligned");
        }
    }

    Dflash2SelectorPlan p;
    p.slots = slots;
    p.rank = rank;
    p.top_k = top_k;
    p.vocab = vocab;
    p.chunks = chunks;
    p.logits_bytes = nc_dflash2_selector_linear_logits_bytes;
    p.pvals_bytes = nc_dflash2_selector_linear_part_bytes;
    p.pids_bytes = nc_dflash2_selector_linear_part_bytes;
    p.tvals_bytes = nc_dflash2_selector_linear_top_bytes;
    p.tids_bytes = nc_dflash2_selector_linear_top_bytes;
    p.hid_bytes = nc_dflash2_selector_linear_hid_bytes;
    p.seq_bytes = nc_dflash2_selector_linear_seq_bytes;
    p.seq_write_element_offset = nc_dflash2_selector_linear_seq_write_element_offset;
    p.seq_write_elements = (uint64_t)slots;
    p.probs_bytes = nc_dflash2_selector_linear_probs_bytes;
    p.codebook_elements = nc_dflash2_selector_linear_codebook_elements;
    p.codebook_bytes = nc_dflash2_selector_linear_codebook_bytes;
    p.part_grid_x = (uint64_t)chunks;
    p.part_grid_y = (uint64_t)slots;
    p.part_block_x = 256;
    p.join_grid_x = (uint64_t)slots;
    p.join_block_x = 256;
    p.walk_grid_x = 1;
    p.walk_grid_y = 1;
    p.walk_block_x = 32;
    p.walk_block_y = 32;
    p.softcap = softcap;
    p.inv_t = inv_t;

    // Access extents must be whole aligned elements so the scalar accesses the
    // selector kernels perform stay inside the validated ranges.
    if ((p.logits_bytes % nc_dflash2_selector_linear_align_bf16) != 0 ||
        (p.hid_bytes % nc_dflash2_selector_linear_align_bf16) != 0 ||
        (p.pvals_bytes % nc_dflash2_selector_linear_align_word) != 0 ||
        (p.pids_bytes % nc_dflash2_selector_linear_align_word) != 0 ||
        (p.tvals_bytes % nc_dflash2_selector_linear_align_word) != 0 ||
        (p.tids_bytes % nc_dflash2_selector_linear_align_word) != 0 ||
        (p.seq_bytes % nc_dflash2_selector_linear_align_word) != 0 ||
        (p.probs_bytes % nc_dflash2_selector_linear_align_word) != 0) {
        return fail("selector access extent is not a whole aligned element count");
    }

    struct RangeCheck {
        const char* name;
        const void* ptr;
        uint64_t declared_bytes;
        uint64_t required_bytes;
        uint64_t alignment;
    };
    const RangeCheck checks[] = {
        { "logits", buffers.logits, buffers.logits_bytes, p.logits_bytes,
          nc_dflash2_selector_linear_align_bf16 },
        { "pval", buffers.pvals, buffers.pvals_bytes, p.pvals_bytes,
          nc_dflash2_selector_linear_align_word },
        { "pid", buffers.pids, buffers.pids_bytes, p.pids_bytes,
          nc_dflash2_selector_linear_align_word },
        { "tval", buffers.tvals, buffers.tvals_bytes, p.tvals_bytes,
          nc_dflash2_selector_linear_align_word },
        { "tid", buffers.tids, buffers.tids_bytes, p.tids_bytes,
          nc_dflash2_selector_linear_align_word },
        { "hid", buffers.hid, buffers.hid_bytes, p.hid_bytes,
          nc_dflash2_selector_linear_align_bf16 },
        { "seq", buffers.seq, buffers.seq_bytes, p.seq_bytes,
          nc_dflash2_selector_linear_align_word },
        { "probs", buffers.probs, buffers.probs_bytes, p.probs_bytes,
          nc_dflash2_selector_linear_align_word },
    };
    for (const RangeCheck& c : checks) {
        if (c.ptr == nullptr) return fail(std::string(c.name) + " pointer is null");
        if ((reinterpret_cast<uintptr_t>(c.ptr) % c.alignment) != 0) {
            return fail(std::string(c.name) + " pointer is not " +
                        std::to_string(c.alignment) + "-byte aligned");
        }
        if (!ptr_range_fits(c.ptr, c.declared_bytes))
            return fail(std::string(c.name) + " declared capacity range overflows");
        if (c.declared_bytes < c.required_bytes) {
            return fail(std::string(c.name) + " capacity " +
                        std::to_string(c.declared_bytes) +
                        " is smaller than required " +
                        std::to_string(c.required_bytes));
        }
        if (!range_fits(reinterpret_cast<uintptr_t>(c.ptr), c.required_bytes))
            return fail(std::string(c.name) + " accessed range overflows");
    }

    // Weight slab and codebook containment at the manifest offsets.
    if (codebooks.slab == nullptr) return fail("weight slab pointer is null");
    if (!aligned16(codebooks.slab))
        return fail("weight slab base pointer is not 16-byte aligned");
    if (codebooks.slab_bytes == 0)
        return fail("weight slab byte capacity must be positive");
    if (!ptr_range_fits(codebooks.slab, codebooks.slab_bytes))
        return fail("weight slab range overflows");
    uintptr_t pred_addr = 0;
    uintptr_t succ_addr = 0;
    if (!dflash2_hproj_detail::ptr_add_checked(codebooks.slab, pred_entry->byte_offset,
                                               pred_addr) ||
        !dflash2_hproj_detail::ptr_add_checked(codebooks.slab, succ_entry->byte_offset,
                                               succ_addr)) {
        return fail("codebook manifest offset overflows the slab base");
    }
    if (codebooks.predecessor == nullptr)
        return fail("predecessor codebook pointer is null");
    if (codebooks.successor == nullptr)
        return fail("successor codebook pointer is null");
    if (!aligned16(codebooks.predecessor))
        return fail("predecessor codebook pointer is not 16-byte aligned");
    if (!aligned16(codebooks.successor))
        return fail("successor codebook pointer is not 16-byte aligned");
    if (!ptr_range_fits(codebooks.predecessor, p.codebook_bytes))
        return fail("predecessor codebook range overflows");
    if (!ptr_range_fits(codebooks.successor, p.codebook_bytes))
        return fail("successor codebook range overflows");
    if (!within_slab(codebooks.predecessor, p.codebook_bytes, codebooks.slab,
                     codebooks.slab_bytes)) {
        return fail("predecessor codebook lies outside the declared weight slab");
    }
    if (!within_slab(codebooks.successor, p.codebook_bytes, codebooks.slab,
                     codebooks.slab_bytes)) {
        return fail("successor codebook lies outside the declared weight slab");
    }
    const uintptr_t slab_addr = reinterpret_cast<uintptr_t>(codebooks.slab);
    p.predecessor_slab_byte_offset =
        static_cast<uint64_t>(reinterpret_cast<uintptr_t>(codebooks.predecessor) - slab_addr);
    p.successor_slab_byte_offset =
        static_cast<uint64_t>(reinterpret_cast<uintptr_t>(codebooks.successor) - slab_addr);
    if (p.predecessor_slab_byte_offset != pred_entry->byte_offset) {
        return fail("predecessor codebook slab offset " +
                    std::to_string(p.predecessor_slab_byte_offset) +
                    " does not match manifest offset " +
                    std::to_string(pred_entry->byte_offset));
    }
    if (p.successor_slab_byte_offset != succ_entry->byte_offset) {
        return fail("successor codebook slab offset " +
                    std::to_string(p.successor_slab_byte_offset) +
                    " does not match manifest offset " +
                    std::to_string(succ_entry->byte_offset));
    }

    // Pairwise disjoint accessed ranges. seq is the documented in-place buffer
    // (walk reads seq[0] and writes seq[1..15]); it is compared as one range and
    // must not alias anything else.
    struct NamedRange {
        const char* name;
        const void* ptr;
        uint64_t bytes;
    };
    const NamedRange accessed[] = {
        { "logits", buffers.logits, p.logits_bytes },
        { "pval", buffers.pvals, p.pvals_bytes },
        { "pid", buffers.pids, p.pids_bytes },
        { "tval", buffers.tvals, p.tvals_bytes },
        { "tid", buffers.tids, p.tids_bytes },
        { "hid", buffers.hid, p.hid_bytes },
        { "predecessor codebook", codebooks.predecessor, p.codebook_bytes },
        { "successor codebook", codebooks.successor, p.codebook_bytes },
        { "seq", buffers.seq, p.seq_bytes },
        { "probs", buffers.probs, p.probs_bytes },
    };
    constexpr size_t accessed_count = sizeof(accessed) / sizeof(accessed[0]);
    for (size_t i = 0; i < accessed_count; ++i) {
        for (size_t j = i + 1; j < accessed_count; ++j) {
            if (ranges_overlap(reinterpret_cast<uintptr_t>(accessed[i].ptr), accessed[i].bytes,
                               reinterpret_cast<uintptr_t>(accessed[j].ptr), accessed[j].bytes)) {
                return fail(std::string(accessed[i].name) + " and " + accessed[j].name +
                            " accessed ranges overlap");
            }
        }
    }

    // seq must hold the caller-staged pending token plus every written slot
    // (pinned layout: read seq[0], write seq[1..15], 16 u32 total).
    uint64_t seq_write_start_bytes = 0;
    uint64_t seq_write_bytes = 0;
    uint64_t seq_end = 0;
    if (!mul_checked(p.seq_write_element_offset, nc_dflash2_selector_linear_elem_bytes_word,
                     seq_write_start_bytes) ||
        !mul_checked(p.seq_write_elements, nc_dflash2_selector_linear_elem_bytes_word,
                     seq_write_bytes) ||
        !add_checked(seq_write_start_bytes, seq_write_bytes, seq_end)) {
        return fail("seq write extent overflow");
    }
    if (seq_end != p.seq_bytes) {
        return fail("seq write extent does not cover the pinned 1 + 15 element layout");
    }

    Dflash2SelectorLaunchArgs args;
    args.logits = buffers.logits;
    args.logits_bytes = p.logits_bytes;
    args.pvals = buffers.pvals;
    args.pvals_bytes = p.pvals_bytes;
    args.pids = buffers.pids;
    args.pids_bytes = p.pids_bytes;
    args.tvals = buffers.tvals;
    args.tvals_bytes = p.tvals_bytes;
    args.tids = buffers.tids;
    args.tids_bytes = p.tids_bytes;
    args.hid = buffers.hid;
    args.hid_bytes = p.hid_bytes;
    args.predecessor = codebooks.predecessor;
    args.predecessor_bytes = p.codebook_bytes;
    args.successor = codebooks.successor;
    args.successor_bytes = p.codebook_bytes;
    args.seq = buffers.seq;
    args.seq_bytes = p.seq_bytes;
    args.probs = buffers.probs;
    args.probs_bytes = p.probs_bytes;
    args.slots = p.slots;
    args.rank = p.rank;
    args.top_k = p.top_k;
    args.vocab = p.vocab;
    args.chunks = p.chunks;
    args.softcap = softcap;
    args.inv_t = inv_t;
    args.plan = p;

    out = args;
    return true;
}

} // namespace strata::nemochonk
