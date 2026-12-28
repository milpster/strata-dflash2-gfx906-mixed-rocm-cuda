// engine/include/strata/nemochonk/nc_dflash2_draft_probe_wiring.hpp
//
// Host-only (CUDA-free) gate for the opt-in --dflash2-draft-probe path. It turns the
// engine's resolved pointers and session facts into the one draft-step request the probe
// may run, and refuses everything else before any device work.
//
// Three groups of checks, all before the first device call:
//   1. Mapped mode. The selector's four pointers are resolved by the caller (host views
//      from the owner's slots, device buffers from the allocator's live records) and this
//      header decides how they are made coherent. DeviceLocalCopyBack is the only mode
//      wired: both pairs distinct. Both pairs equal is HostMappedAlias, which this stack
//      has no flush/invalidate path for, so it is refused by name. A mixed pair, a missing
//      pointer or a lookup without a live record is refused too.
//   2. View identities. Head, hidden projection, compose and selector have to name one
//      pipeline: one x (head activation, hproj input), one logits (head output, selector
//      input), one hid (hproj output, selector input), one 98304-byte embedding row image
//      (staging host rows and the compose device rows) and one seq/probs pair. The F32 row
//      scratch is required only for a non-BF16 embedding table.
//   3. Preconditions. The probe flag, an installed and unparked session, loaded weights, no
//      failed forward, no stopped prefill, at least one whole 16-row block of retained
//      span, cur_pos at the ring end, a pending token inside the vocabulary, and N in 1..15
//      that also fits one chunk (N <= max_chunk - 1). N_eff is min(N, max_chunk - 1, 5).
//
// The ring start rule is not repeated here: dflash2_draft_step_ring_ready() decides it, so
// this header cannot approve a start the step would refuse.
//
// What this means for the published plan today, stated rather than left to be discovered: the
// "seq" and "probs" entries are declared Dflash2BufferOwnership::DraftHostMapped, so the
// allocator resolves their device pointers as mapped aliases of the host blocks, and on a stack
// with unified addressing those aliases ARE the host blocks. The gate then reads
// host_mapped_alias and refuses. That is the intended answer, not a defect here: HIP has no
// mapped-range flush or invalidate call, so a mapped alias has no path to a trustworthy read and
// refusing is the only answer that does not hand out mapped memory read stale.
//
// A plan built with Dflash2BufferPlanOptions::seq_probs_device_local declares seq and probs as
// Dflash2BufferOwnership::DraftDevice instead. The caller then passes its own host staging views
// (seq_host_is_probe_staging / probs_host_is_probe_staging) and the two pairs are distinct
// addresses, so the gate accepts them as DeviceLocalCopyBack and the alias branch is never
// reached. The plan ownership arrives through the lookup, never inferred here.
//
// Nothing here allocates, launches, copies, synchronizes or reads a device. The caller fills a
// Dflash2DraftStepRequest from the plan and runs dflash2_draft_step().
#pragma once

#include "strata/nemochonk/nc_dflash2_draft_step.hpp"

#include <cstdint>
#include <string>

namespace strata::nemochonk {

// The probe numbers, taken from the draft step so the two cannot drift.
inline constexpr int nc_dflash2_probe_rows = nc_dflash2_draft_step_rows;
inline constexpr int nc_dflash2_probe_slots = nc_dflash2_draft_step_slots;
inline constexpr int nc_dflash2_probe_max_drafts = nc_dflash2_draft_step_max_slots;
inline constexpr int nc_dflash2_probe_live_drafts = nc_dflash2_draft_step_live_verify_drafts;
inline constexpr uint64_t nc_dflash2_probe_embed_bytes = nc_dflash2_draft_step_embed_bytes;
inline constexpr uint64_t nc_dflash2_probe_embed_alignment_bytes =
    nc_dflash2_draft_step_embed_alignment_bytes;
inline constexpr uint64_t nc_dflash2_probe_seq_bytes = nc_dflash2_draft_step_seq_bytes;
inline constexpr uint64_t nc_dflash2_probe_probs_bytes = nc_dflash2_draft_step_probs_bytes;
inline constexpr uint64_t nc_dflash2_probe_mapped_alignment_bytes =
    nc_dflash2_draft_step_mapped_alignment_bytes;
// A probe needs a retained span it can read a whole block from: the 16 rows of the block.
inline constexpr int nc_dflash2_probe_min_cur_pos = nc_dflash2_draft_step_rows;

static_assert(nc_dflash2_probe_embed_bytes == 98304ULL,
              "16 rows of 3072 BF16 is the staged and uploaded extent");
static_assert(nc_dflash2_probe_seq_bytes == 64ULL && nc_dflash2_probe_probs_bytes == 60ULL,
              "the mapped outputs are 16 u32 seq and 15 f32 probs");
static_assert(nc_dflash2_probe_max_drafts == 15 && nc_dflash2_probe_live_drafts == 5,
              "the probe fills at most the 15 slots and can only verify the 5 live drafts");

// The four pointers the caller resolved, with one found flag each so a refusal names the
// lookup that produced nothing instead of only the pointer that stayed null.
struct Dflash2ProbeMappedLookup {
    uint32_t* seq_host = nullptr;
    uint64_t seq_host_bytes = 0;
    float* probs_host = nullptr;
    uint64_t probs_host_bytes = 0;
    void* seq_device = nullptr;
    uint64_t seq_device_bytes = 0;
    void* probs_device = nullptr;
    uint64_t probs_device_bytes = 0;
    // A host view exists at seq_host / probs_host: the owner slot when the plan is mapped, the
    // probe's own staging array when the plan is device-local.
    bool seq_host_found = false;
    bool probs_host_found = false;
    bool seq_device_found = false;   // the allocator record "seq" is Live
    bool probs_device_found = false; // the allocator record "probs" is Live
    // The plan shape the session validated, never the flag. Defaults are the published plan's
    // shape, so every existing aggregate initialisation keeps its exact meaning.
    Dflash2BufferOwnership seq_plan_ownership = Dflash2BufferOwnership::DraftHostMapped;
    Dflash2BufferOwnership probs_plan_ownership = Dflash2BufferOwnership::DraftHostMapped;
    // True when the host view above is the probe's own staging memory rather than an owner slot.
    bool seq_host_is_probe_staging = false;
    bool probs_host_is_probe_staging = false;

    // Convenience only: no check depends on it.
    bool both_state_entries_device_local() const noexcept {
        return seq_plan_ownership == Dflash2BufferOwnership::DraftDevice &&
               probs_plan_ownership == Dflash2BufferOwnership::DraftDevice;
    }
};

inline bool dflash2_probe_aligned(const void* p, uint64_t align) noexcept {
    if (p == nullptr || align == 0 || (align & (align - 1u)) != 0) return false;
    return (reinterpret_cast<uintptr_t>(p) & (align - 1u)) == 0;
}

inline bool dflash2_probe_range_fits(const void* base, uint64_t bytes) noexcept {
    const uintptr_t b = reinterpret_cast<uintptr_t>(base);
    return bytes == 0 || bytes - 1 <= UINTPTR_MAX - b;
}

namespace dflash2_probe_detail {

inline bool fail(std::string& err, const std::string& msg) {
    err = "draft probe: " + msg;
    return false;
}

}  // namespace dflash2_probe_detail

// Decides how the resolved seq/probs pointers are made coherent and writes the mapped
// declaration the step runs with. Refuses with the mode that would have been needed when
// the addresses say host_mapped_alias or a mixed pair, because neither is wired here. The
// lookup's plan-ownership and staging facts are checked first (stage 1 below), so a plan and a
// host view that disagree are refused by name instead of being read as an owner-slot problem.
inline bool dflash2_probe_select_mapped_mode(const Dflash2ProbeMappedLookup& in,
                                             Dflash2DraftStepMapped& out, std::string& err) {
    using namespace dflash2_probe_detail;
    err.clear();

    // Stage 1: the plan's shape against the staging facts. First, because a device-local plan
    // that declares no staging would otherwise fail at stage 2 with the owner-slot text, which
    // names the wrong cause. Both entries are state entries: a tap ring is not.
    const auto state_entry_ok = [](Dflash2BufferOwnership o) noexcept {
        return o == Dflash2BufferOwnership::DraftHostMapped ||
               o == Dflash2BufferOwnership::DraftDevice;
    };
    if (!state_entry_ok(in.seq_plan_ownership))
        return fail(err, "the plan declares seq a target tap ring, which is not a state entry, so "
                         "no mapped mode describes it");
    if (!state_entry_ok(in.probs_plan_ownership))
        return fail(err, "the plan declares probs a target tap ring, which is not a state entry, "
                         "so no mapped mode describes it");
    if (in.seq_host_is_probe_staging != in.probs_host_is_probe_staging)
        return fail(err, "the seq and probs host views disagree on staging: one is the probe's own "
                         "staging and the other is not, so no single mode describes them");
    if (in.seq_plan_ownership == Dflash2BufferOwnership::DraftDevice &&
        !in.seq_host_is_probe_staging)
        return fail(err, "the plan declares seq device-local but no probe staging host view is "
                         "declared, so there is nothing to copy back into");
    if (in.seq_plan_ownership == Dflash2BufferOwnership::DraftHostMapped &&
        in.seq_host_is_probe_staging)
        return fail(err, "the plan declares seq host-mapped but the host view is declared as probe "
                         "staging, so the two disagree on where seq is read from");
    if (in.probs_plan_ownership == Dflash2BufferOwnership::DraftDevice &&
        !in.probs_host_is_probe_staging)
        return fail(err, "the plan declares probs device-local but no probe staging host view is "
                         "declared, so there is nothing to copy back into");
    if (in.probs_plan_ownership == Dflash2BufferOwnership::DraftHostMapped &&
        in.probs_host_is_probe_staging)
        return fail(err, "the plan declares probs host-mapped but the host view is declared as "
                         "probe staging, so the two disagree on where probs is read from");

    if (!in.seq_host_found)
        return fail(err, "the owner has no owned seq slot, so the host seq view is missing");
    if (!in.probs_host_found)
        return fail(err, "the owner has no owned probs slot, so the host probs view is missing");
    if (!in.seq_device_found)
        return fail(err, "the allocator has no live seq record, so the device seq buffer is "
                         "missing");
    if (!in.probs_device_found)
        return fail(err, "the allocator has no live probs record, so the device probs buffer is "
                         "missing");
    if (in.seq_host == nullptr || in.probs_host == nullptr || in.seq_device == nullptr ||
        in.probs_device == nullptr)
        return fail(err, "a resolved seq/probs pointer is null");

    if (in.seq_host_bytes != nc_dflash2_probe_seq_bytes)
        return fail(err, "the host seq view is " + std::to_string(in.seq_host_bytes) +
                             " bytes, expected exactly " + std::to_string(nc_dflash2_probe_seq_bytes));
    if (in.probs_host_bytes != nc_dflash2_probe_probs_bytes)
        return fail(err, "the host probs view is " + std::to_string(in.probs_host_bytes) +
                             " bytes, expected exactly " +
                             std::to_string(nc_dflash2_probe_probs_bytes));
    if (in.seq_device_bytes != nc_dflash2_probe_seq_bytes)
        return fail(err, "the device seq buffer is " + std::to_string(in.seq_device_bytes) +
                             " bytes, expected exactly " + std::to_string(nc_dflash2_probe_seq_bytes));
    if (in.probs_device_bytes != nc_dflash2_probe_probs_bytes)
        return fail(err, "the device probs buffer is " + std::to_string(in.probs_device_bytes) +
                             " bytes, expected exactly " +
                             std::to_string(nc_dflash2_probe_probs_bytes));

    if (!dflash2_probe_aligned(in.seq_host, nc_dflash2_probe_mapped_alignment_bytes) ||
        !dflash2_probe_aligned(in.probs_host, nc_dflash2_probe_mapped_alignment_bytes) ||
        !dflash2_probe_aligned(in.seq_device, nc_dflash2_probe_mapped_alignment_bytes) ||
        !dflash2_probe_aligned(in.probs_device, nc_dflash2_probe_mapped_alignment_bytes))
        return fail(err, "a resolved seq/probs pointer is not " +
                             std::to_string(nc_dflash2_probe_mapped_alignment_bytes) +
                             "-byte aligned");
    if (!dflash2_probe_range_fits(in.seq_host, nc_dflash2_probe_seq_bytes) ||
        !dflash2_probe_range_fits(in.probs_host, nc_dflash2_probe_probs_bytes) ||
        !dflash2_probe_range_fits(in.seq_device, nc_dflash2_probe_seq_bytes) ||
        !dflash2_probe_range_fits(in.probs_device, nc_dflash2_probe_probs_bytes))
        return fail(err, "a resolved seq/probs range overflows the address space");

    const bool seq_same = static_cast<const void*>(in.seq_host) == in.seq_device;
    const bool probs_same = static_cast<const void*>(in.probs_host) == in.probs_device;
    if (seq_same != probs_same) {
        return fail(err, "the seq and probs pointers disagree on host/device identity: one pair is "
                         "the same address and the other is not, so no single mode describes "
                         "them");
    }
    if (seq_same) {
        return fail(err, "the host views are the device buffers themselves, which is "
                         "host_mapped_alias; that mode is not wired on this stack because no "
                         "flush/invalidate path exists here, so the probe refuses instead of "
                         "reading stale mapped memory");
    }

    struct Named {
        const char* name;
        uintptr_t begin;
        uint64_t bytes;
    };
    const Named ranges[4] = {
        {"the host seq view", reinterpret_cast<uintptr_t>(in.seq_host),
         nc_dflash2_probe_seq_bytes},
        {"the host probs view", reinterpret_cast<uintptr_t>(in.probs_host),
         nc_dflash2_probe_probs_bytes},
        {"the device seq buffer", reinterpret_cast<uintptr_t>(in.seq_device),
         nc_dflash2_probe_seq_bytes},
        {"the device probs buffer", reinterpret_cast<uintptr_t>(in.probs_device),
         nc_dflash2_probe_probs_bytes},
    };
    for (int i = 0; i < 4; ++i) {
        for (int j = i + 1; j < 4; ++j) {
            if (dflash2_buffer_detail::ranges_overlap(ranges[i].begin, ranges[i].bytes,
                                                      ranges[j].begin, ranges[j].bytes)) {
                return fail(err, std::string(ranges[i].name) + " and " + ranges[j].name +
                                     " overlap, so a copy-back between them is not a plain copy");
            }
        }
    }

    Dflash2DraftStepMapped mapped;
    mapped.seq_host = in.seq_host;
    mapped.seq_host_bytes = nc_dflash2_probe_seq_bytes;
    mapped.probs_host = in.probs_host;
    mapped.probs_host_bytes = nc_dflash2_probe_probs_bytes;
    mapped.seq_device = in.seq_device;
    mapped.probs_device = in.probs_device;
    mapped.mode = Dflash2DraftStepMappedMode::DeviceLocalCopyBack;
    out = mapped;
    return true;
}

// The buffers the probe's five stages read and write, as the caller resolved them. Every
// field is a plain pointer plus the bytes the caller declared for it.
struct Dflash2ProbeViewIdentities {
    // Head: activation is the base of the 16-row x block, logits the base of the 15-row output.
    const void* head_activation = nullptr;
    uint64_t head_activation_bytes = 0;
    void* head_logits = nullptr;
    uint64_t head_logits_bytes = 0;
    // Hidden projection: the same x base in, the selector's hid rows out.
    const void* hproj_input = nullptr;
    uint64_t hproj_input_bytes = 0;
    void* hproj_output = nullptr;
    uint64_t hproj_output_bytes = 0;
    // The composed forward's x row block.
    void* shared_x = nullptr;
    uint64_t shared_x_bytes = 0;
    // The compose embed prelude's device rows and the staging image they are uploaded from.
    const void* embed_rows = nullptr;
    uint64_t embed_rows_bytes = 0;
    const void* staging_host_rows = nullptr;
    uint64_t staging_host_rows_bytes = 0;
    const void* staging_device_rows = nullptr;
    uint64_t staging_device_rows_bytes = 0;
    // Selector inputs.
    void* selector_logits = nullptr;
    uint64_t selector_logits_bytes = 0;
    const void* selector_hid = nullptr;
    uint64_t selector_hid_bytes = 0;
    const void* selector_seq = nullptr;
    const void* selector_probs = nullptr;
    // Staging scratch: needed exactly when the embedding table is not BF16.
    bool embed_table_bf16 = true;
    const void* staging_scratch = nullptr;
    uint64_t staging_scratch_bytes = 0;
    // The hidden size the scratch has to hold one row of.
    int hidden_size = 0;
};

// One pipeline, not six views of different buffers. Everything the five stages share is
// compared by address, and the two embedding row images and the F32 scratch are checked for
// the exact extent and alignment the gather and the upload rely on.
inline bool dflash2_probe_check_view_identities(const Dflash2ProbeViewIdentities& v,
                                                std::string& err) {
    using namespace dflash2_probe_detail;
    err.clear();
    if (v.shared_x == nullptr) return fail(err, "the composed x buffer is missing");
    if (v.head_activation == nullptr) return fail(err, "the head activation view is missing");
    if (v.head_logits == nullptr) return fail(err, "the head logits view is missing");
    if (v.hproj_input == nullptr) return fail(err, "the hidden projection input is missing");
    if (v.hproj_output == nullptr) return fail(err, "the hidden projection output is missing");
    if (v.embed_rows == nullptr) return fail(err, "the compose embedding rows are missing");
    if (v.staging_host_rows == nullptr) return fail(err, "the staged host rows are missing");
    if (v.staging_device_rows == nullptr) return fail(err, "the staged device rows are missing");
    if (v.selector_logits == nullptr) return fail(err, "the selector logits view is missing");
    if (v.selector_hid == nullptr) return fail(err, "the selector hid view is missing");
    if (v.selector_seq == nullptr) return fail(err, "the selector seq buffer is missing");
    if (v.selector_probs == nullptr) return fail(err, "the selector probs buffer is missing");

    // The head projects row 1 of the composed x, and the hidden projection reads the same row
    // of the same buffer, so both must be the composed x itself.
    if (v.head_activation != v.shared_x)
        return fail(err, "the head activation is not the composed x buffer");
    if (v.hproj_input != v.shared_x)
        return fail(err, "the hidden projection input is not the composed x buffer");
    if (v.head_logits != v.selector_logits)
        return fail(err, "the selector logits are not the head's logits buffer");
    if (v.hproj_output != v.selector_hid)
        return fail(err, "the selector hid rows are not the hidden projection output");
    if (v.embed_rows != v.staging_device_rows)
        return fail(err, "the compose embedding rows are not the uploaded device rows");

    if (v.embed_rows_bytes != nc_dflash2_probe_embed_bytes)
        return fail(err, "the compose embedding rows are " + std::to_string(v.embed_rows_bytes) +
                             " bytes, expected exactly " +
                             std::to_string(nc_dflash2_probe_embed_bytes));
    if (v.staging_device_rows_bytes != nc_dflash2_probe_embed_bytes)
        return fail(err, "the staged device rows are " +
                             std::to_string(v.staging_device_rows_bytes) +
                             " bytes, expected exactly " +
                             std::to_string(nc_dflash2_probe_embed_bytes));
    if (v.staging_host_rows_bytes != nc_dflash2_probe_embed_bytes)
        return fail(err, "the staged host rows are " + std::to_string(v.staging_host_rows_bytes) +
                             " bytes, expected exactly " +
                             std::to_string(nc_dflash2_probe_embed_bytes));
    if (v.head_activation_bytes < nc_dflash2_probe_embed_bytes)
        return fail(err, "the head activation is " + std::to_string(v.head_activation_bytes) +
                             " bytes, expected at least the 16-row " +
                             std::to_string(nc_dflash2_probe_embed_bytes));
    if (v.hproj_input_bytes < nc_dflash2_probe_embed_bytes)
        return fail(err, "the hidden projection input is " + std::to_string(v.hproj_input_bytes) +
                             " bytes, expected at least the 16-row " +
                             std::to_string(nc_dflash2_probe_embed_bytes));

    if (!dflash2_probe_aligned(v.staging_host_rows, nc_dflash2_probe_embed_alignment_bytes))
        return fail(err, "the staged host rows are not " +
                             std::to_string(nc_dflash2_probe_embed_alignment_bytes) +
                             "-byte aligned");
    if (!dflash2_probe_aligned(v.staging_device_rows, nc_dflash2_probe_embed_alignment_bytes))
        return fail(err, "the staged device rows are not " +
                             std::to_string(nc_dflash2_probe_embed_alignment_bytes) +
                             "-byte aligned");
    if (!dflash2_probe_range_fits(v.staging_host_rows, nc_dflash2_probe_embed_bytes) ||
        !dflash2_probe_range_fits(v.staging_device_rows, nc_dflash2_probe_embed_bytes))
        return fail(err, "a staged embedding row range overflows the address space");

    // The gather writes the host image and the upload reads it; a shared range would make the
    // upload read what the gather is still writing.
    if (dflash2_buffer_detail::ranges_overlap(
            reinterpret_cast<uintptr_t>(v.staging_host_rows), nc_dflash2_probe_embed_bytes,
            reinterpret_cast<uintptr_t>(v.staging_device_rows), nc_dflash2_probe_embed_bytes))
        return fail(err, "the staged host rows and the device rows overlap");

    if (!v.embed_table_bf16) {
        if (v.hidden_size <= 0)
            return fail(err, "the hidden size is required to size the F32 row scratch");
        const uint64_t needed = static_cast<uint64_t>(v.hidden_size) * sizeof(float);
        if (v.staging_scratch == nullptr)
            return fail(err, "the embedding table is not BF16, so the gather needs the F32 row "
                             "scratch the request does not provide");
        if (v.staging_scratch_bytes < needed)
            return fail(err, "the F32 row scratch is " + std::to_string(v.staging_scratch_bytes) +
                                 " bytes, expected at least " + std::to_string(needed));
        if (!dflash2_probe_aligned(v.staging_scratch, alignof(float)))
            return fail(err, "the F32 row scratch is not float-aligned");
        if (dflash2_buffer_detail::ranges_overlap(
                reinterpret_cast<uintptr_t>(v.staging_scratch), needed,
                reinterpret_cast<uintptr_t>(v.staging_host_rows),
                nc_dflash2_probe_embed_bytes))
            return fail(err, "the F32 row scratch and the staged host rows overlap");
    }
    return true;
}

// The session and request facts the probe gates on, plus the ring it starts from.
struct Dflash2ProbePreconditions {
    // opts_.dflash2_draft_probe: absent is refused by name, never read as N = 0.
    bool probe_present = false;
    // session.installed / session.parked / session.active().
    bool session_installed = false;
    bool session_parked = false;
    // The draft weights are loaded and the session is not parked.
    bool weights_loaded = false;
    // session.forward_failed: sticky, outranks every substitute reason.
    bool forward_failed = false;
    // The last prefill stopped before its last slice. The engine derives it from the ring tail
    // (absorb recorded, taps fresh or an absorb launched), which is the same evidence the ring
    // start rule refuses on; this field carries the caller's version of that fact.
    bool prefill_stopped = false;
    int64_t cur_pos = -1;
    int pending_token = -1;
    int vocab_size = 0;
    int requested_drafts = 0;
    int max_chunk = 0;
    const Dflash2RingState* ring = nullptr;
};

// True only when a probe block may start. effective_drafts receives N_eff on success and is
// left untouched on refusal.
inline bool dflash2_probe_check_preconditions(const Dflash2ProbePreconditions& p,
                                              int& effective_drafts, std::string& err) {
    using namespace dflash2_probe_detail;
    err.clear();
    if (!p.probe_present) {
        return fail(err, "the probe is not enabled; run with --dflash2-draft-probe N to draft "
                         "from the loaded draft weights");
    }
    if (!p.session_installed)
        return fail(err, "the draft buffer session is not installed, so there is nothing to draft "
                         "into");
    if (p.session_parked) {
        return fail(err, "the draft session is parked after an allocation failure; nothing may be "
                         "drafted from it in this process");
    }
    if (!p.weights_loaded)
        return fail(err, "the draft weights are not loaded, so there is nothing to draft from");
    if (p.forward_failed) {
        return fail(err, "a previous forward failed after it had written device state, so the "
                         "retained span is of unknown content");
    }
    if (p.prefill_stopped) {
        return fail(err, "the prefill stopped before the ring committed its whole span, so the "
                         "retained rows cannot be drafted from");
    }
    if (p.vocab_size <= 0) return fail(err, "the vocabulary size is required");
    if (p.pending_token < 0 || p.pending_token >= p.vocab_size) {
        return fail(err, "the pending token " + std::to_string(p.pending_token) +
                             " is outside [0, " + std::to_string(p.vocab_size) + ")");
    }
    if (p.requested_drafts < 1) {
        return fail(err, "--dflash2-draft-probe needs a count in 1.." +
                             std::to_string(nc_dflash2_probe_max_drafts) + "; N=" +
                             std::to_string(p.requested_drafts) +
                             " states a count and does not switch the probe off");
    }
    if (p.requested_drafts > nc_dflash2_probe_max_drafts) {
        return fail(err, "--dflash2-draft-probe N=" + std::to_string(p.requested_drafts) +
                             " exceeds the " + std::to_string(nc_dflash2_probe_max_drafts) +
                             " draft slots of one 16-row draft block");
    }
    if (p.max_chunk <= 0)
        return fail(err, "max_chunk must be the resolved target row capacity (got " +
                             std::to_string(p.max_chunk) + ")");
    if (static_cast<int64_t>(p.requested_drafts) >
        static_cast<int64_t>(p.max_chunk) - 1) {
        return fail(err, "--dflash2-draft-probe N=" + std::to_string(p.requested_drafts) +
                             " fills N + 1 = " + std::to_string(p.requested_drafts + 1) +
                             " rows of one chunk, which does not fit max_chunk=" +
                             std::to_string(p.max_chunk) + " (N <= max_chunk - 1)");
    }
    if (p.cur_pos < static_cast<int64_t>(nc_dflash2_probe_min_cur_pos)) {
        return fail(err, "the retained span is " + std::to_string(p.cur_pos) +
                             " rows, and a probe block needs at least " +
                             std::to_string(nc_dflash2_probe_min_cur_pos) +
                             " committed rows before it starts");
    }
    if (p.cur_pos > static_cast<int64_t>(UINT32_MAX))
        return fail(err, "cur_pos " + std::to_string(p.cur_pos) + " does not fit the 32-bit ring "
                         "position space");
    if (p.ring == nullptr) return fail(err, "the ring state is required");
    // Named here as its own cause before the ring rule runs, so a caller that is one row off reads
    // that rather than a generic ring complaint. The ring rule re-checks it after this.
    if (static_cast<uint64_t>(p.cur_pos) != static_cast<uint64_t>(p.ring->end)) {
        return fail(err, "cur_pos " + std::to_string(p.cur_pos) +
                             " is not the ring's committed end " + std::to_string(p.ring->end) +
                             "; a probe block starts only at the ring end");
    }
    const uint32_t anchor = static_cast<uint32_t>(p.cur_pos);
    std::string ring_err;
    if (!dflash2_draft_step_ring_ready(*p.ring, anchor, anchor, ring_err)) {
        err = "draft probe: " + ring_err;
        return false;
    }
    effective_drafts = nc_max_verify_drafts(p.requested_drafts, p.max_chunk,
                                            nc_dflash2_probe_live_drafts);
    return true;
}

// Everything one probe step needs, as the caller resolved it.
struct Dflash2ProbeWiringRequest {
    Dflash2ProbePreconditions pre;
    Dflash2ProbeMappedLookup mapped;
    Dflash2ProbeViewIdentities views;
};

// The approved request, ready to be filled into a Dflash2DraftStepRequest.
struct Dflash2ProbeWiringPlan {
    int requested_drafts = 0;
    int effective_drafts = 0;
    int produced_slots = nc_dflash2_probe_slots;
    uint32_t anchor = 0;
    Dflash2DraftStepStaging staging;
    Dflash2DraftStepMapped mapped;
};

// The single entry point the engine calls: preconditions, then the mapped mode, then the view
// identities, then the staging image. Nothing is written to out on a refusal, so a caller
// cannot launch a half-approved request.
inline bool dflash2_draft_probe_wiring(const Dflash2ProbeWiringRequest& req,
                                       Dflash2ProbeWiringPlan& out, std::string& err) {
    using namespace dflash2_probe_detail;
    err.clear();

    int effective = 0;
    std::string pre_err;
    if (!dflash2_probe_check_preconditions(req.pre, effective, pre_err)) {
        err = pre_err;
        return false;
    }

    Dflash2DraftStepMapped mapped;
    std::string mapped_err;
    if (!dflash2_probe_select_mapped_mode(req.mapped, mapped, mapped_err)) {
        err = mapped_err;
        return false;
    }

    std::string view_err;
    if (!dflash2_probe_check_view_identities(req.views, view_err)) {
        err = view_err;
        return false;
    }

    // The selector runs on the declared device buffers, and the copy-back moves exactly those.
    if (static_cast<const void*>(req.views.selector_seq) != mapped.seq_device)
        return fail(err, "the selector seq buffer is not the resolved device seq buffer");
    if (static_cast<const void*>(req.views.selector_probs) != mapped.probs_device)
        return fail(err, "the selector probs buffer is not the resolved device probs buffer");

    Dflash2ProbeWiringPlan plan;
    plan.requested_drafts = req.pre.requested_drafts;
    plan.effective_drafts = effective;
    plan.produced_slots = nc_dflash2_probe_slots;
    plan.anchor = static_cast<uint32_t>(req.pre.cur_pos);
    plan.mapped = mapped;
    plan.staging.host_rows = const_cast<uint16_t*>(
        static_cast<const uint16_t*>(req.views.staging_host_rows));
    plan.staging.host_rows_bytes = nc_dflash2_probe_embed_bytes;
    plan.staging.device_rows = req.views.staging_device_rows;
    plan.staging.device_rows_bytes = nc_dflash2_probe_embed_bytes;
    plan.staging.scratch = req.views.embed_table_bf16
                               ? nullptr
                               : const_cast<float*>(static_cast<const float*>(
                                     req.views.staging_scratch));
    plan.staging.scratch_bytes =
        req.views.embed_table_bf16 ? 0 : static_cast<uint64_t>(req.views.hidden_size) * sizeof(float);
    out = plan;
    return true;
}

}  // namespace strata::nemochonk
