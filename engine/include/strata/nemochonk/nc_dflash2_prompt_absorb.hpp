// engine/include/strata/nemochonk/nc_dflash2_prompt_absorb.hpp
//
// Host-only (CUDA-free) per-slice driver for absorbing one prompt chunk's DFlash2
// capture taps into the KV ring. It is the one seam a prefill hook needs: given the
// NcPrefillSlice the caller just forwarded, decide from dflash2_prompt_chunk_plan()
// whether the chunk is absorbed, and if it is, borrow the target's tap ring for that
// forward, record the taps, launch the absorb, synchronize, publish the span and drop
// the borrow - in that order, with no state left half-published on any failure.
//
// Scope. This header owns ordering, the fail-closed checks a slice can be checked
// against without a device, and the ring/owner bookkeeping around one launch. It owns
// no session, no weights, no handle, no workspace and no allocation: the absorb
// workspace resolution, the weight actuals and the device callbacks are engine wiring
// that does not exist yet, and a caller supplies them as the callback seam below.
// Nothing here includes a CUDA header, allocates memory, reads a device or contacts a
// network.
//
// Why the driver is separate from the prefill seam. NcPrefillSlice is the hook
// argument of nc_prefill_chunk.hpp, which drives chunking for a caller that wants the
// taps of a whole prompt. This driver is what such a hook does per slice. Keeping it a
// separate type means the prefill seam stays a chunking seam, the hook signature does
// not change, and a capture-only run - capture on, no draft session at all - simply
// drives with a hook that does nothing: it must not construct a driver, because a
// driver needs a buffer owner and a ring that only exist when a session is loaded.
// There is deliberately no "no session" mode inside the driver and no fake session to
// stand in for one.
//
// Failure model, in the order the driver applies it:
//   - Pure checks first, before any callback and before any state change: slice rows,
//     the slice's own bounds inside prompt_end, the u32 range of the window, the
//     one-chunk bound, and a poisoned ring. A rejected slice changes nothing.
//   - A planned skip (the chunk ends at or before the keep window) returns success
//     having made no callback and changed nothing. That is the plan's decision, not a
//     failure, and a skipped chunk's captures are never recorded: see the
//     record_prompt_taps contract in nc_dflash2_ring_state.hpp.
//   - An absorbing slice synchronizes the forward that wrote the taps BEFORE it
//     records them. A failed synchronization poisons the ring with StreamFailure and
//     returns false: the taps describe a forward whose stream failed, so no span may
//     be published from them. This is the same rule the ring state applies to its own
//     record entry points, where a reported stream failure must never be masked by
//     later validation.
//   - The borrow is held by a guard whose destructor always drops it and, if the ring
//     is still waiting for an absorb, poisons it. So an early return or an exception
//     out of a callback cannot leave the ring in PendingAbsorb with no absorb coming,
//     and cannot leave the tap ring borrowed across the next forward attempt.
//   - Once dflash2_ring_begin_absorb() has consumed the taps there is no rollback. A
//     launch callback that returns false, or a post-launch synchronization that
//     fails, poisons the ring: the absorb may have written part of the ring and
//     nothing can tell how much. The driver never reports completion without an
//     actual successful launch callback.
//
// The first error message wins. Later steps still run their own cleanup, but the text
// a caller sees is the one that stopped the slice, not a follow-up from the cleanup
// path.
#pragma once

#include "strata/nemochonk/nc_dflash2_absorb_wrapper.hpp"
#include "strata/nemochonk/nc_dflash2_buffer_owner.hpp"
#include "strata/nemochonk/nc_dflash2_config.hpp"
#include "strata/nemochonk/nc_dflash2_ring_state.hpp"
#include "strata/nemochonk/nc_prefill_chunk.hpp"

#include <cstdint>
#include <string>

namespace strata::nemochonk {

// The device seam for one absorbing slice. Both callbacks return true on success and
// set err on failure. sync must return true once every access already issued on the
// consuming stream has completed - the same promise Dflash2AllocationHooks asks of its
// synchronize hook, and the reason the driver can record taps at all.
//
// taps and target_device describe the target's capture ring exactly as
// Dflash2TargetTaps does; the driver hands them to dflash2_owner_begin_forward(), which
// is where they are validated against the plan, the alignment every tap reader needs,
// the compute device and the owned buffers. A null or misaligned taps pointer, or one
// on another device, is therefore rejected by the owner with the ring untouched, and
// the driver does not duplicate those checks.
struct Dflash2PromptAbsorbDevice {
    void* ctx = nullptr;
    bool (*sync)(void* ctx, std::string& err) = nullptr;
    bool (*launch)(void* ctx, const Dflash2AbsorbOptions& opts, std::string& err) = nullptr;
    const void* taps = nullptr;
    int target_device = -1;
};

namespace dflash2_prompt_absorb_detail {

inline bool fail(std::string& err, const std::string& msg) {
    err = "prompt absorb: " + msg;
    return false;
}

// Holds the forward's borrow for the whole slice. The destructor is noexcept and does
// two things, in this order: drop the borrow if it is still open, then poison the ring
// if the slice left it waiting for an absorb that will never be launched. Doing it here
// rather than at each return is what makes an early return and a throwing callback
// behave the same as an ordinary failure.
struct ForwardBorrow {
    Dflash2BufferOwner& owner;
    Dflash2RingState& ring;
    bool open = false;

    // Not an aggregate: the deleted copy operations below would otherwise leave no
    // way to construct it with an open flag.
    ForwardBorrow(Dflash2BufferOwner& o, Dflash2RingState& r, bool is_open) noexcept
        : owner(o), ring(r), open(is_open) {}

    ~ForwardBorrow() noexcept {
        std::string ignored;
        if (open) dflash2_owner_end_forward(owner, ignored);
        if (ring.phase == Dflash2RingPhase::PendingAbsorb)
            dflash2_ring_poison(ring, Dflash2RingPoisonCause::PendingTermination);
    }

    ForwardBorrow(const ForwardBorrow&) = delete;
    ForwardBorrow& operator=(const ForwardBorrow&) = delete;
};

}  // namespace dflash2_prompt_absorb_detail

// Drives one prefill slice. Operator() may be called once per forwarded slice, in
// order; it keeps no state of its own beyond what the ring and the owner hold, so a
// driver can be reused across slices and across requests after the ring is reset.
//
// cfg and plan are the loaded session's published config and buffer plan. cfg is
// reserved for the future workspace and weight-actual validation, which needs device
// data this header does not have; plan is the authority for max_chunk here, because
// plan.max_tap_rows is the target's explicit row capacity and the same value
// dflash2_absorb_validate() compares the absorb options against.
struct Dflash2PromptAbsorbDriver {
    const Dflash2Config& cfg;
    const Dflash2BufferPlan& plan;
    Dflash2RingState& ring;
    Dflash2BufferOwner& owner;
    Dflash2SpanRingPlan span;
    Dflash2PromptAbsorbDevice dev;

    bool operator()(const NcPrefillSlice& slice, std::string& err) const;
};

inline bool Dflash2PromptAbsorbDriver::operator()(const NcPrefillSlice& slice,
                                                  std::string& err) const {
    using namespace dflash2_prompt_absorb_detail;
    err.clear();

    // Pure checks: nothing below this block may run on a request that cannot be
    // absorbed, and none of these touches the ring, the owner or a callback.
    if (slice.rows < 1) {
        return fail(err, "slice rows must be at least 1 (got " + std::to_string(slice.rows) + ")");
    }
    if (slice.start < 0) {
        return fail(err, "slice start must not be negative (got " +
                             std::to_string(slice.start) + ")");
    }
    if (slice.prompt_end < 0) {
        return fail(err, "prompt_end must not be negative (got " +
                             std::to_string(slice.prompt_end) + ")");
    }
    const int64_t slice_end = (int64_t)slice.start + (int64_t)slice.rows;
    if (slice_end > (int64_t)slice.prompt_end) {
        return fail(err, "slice [" + std::to_string(slice.start) + ", " +
                             std::to_string(slice_end) + ") ends past prompt_end=" +
                             std::to_string(slice.prompt_end));
    }
    // The ring and the plan work in u32 absolute positions, so a window that cannot be
    // represented there is refused rather than truncated on the way in.
    if ((uint64_t)slice.prompt_end > UINT32_MAX) {
        return fail(err, "prompt_end=" + std::to_string(slice.prompt_end) +
                             " does not fit an unsigned 32-bit position");
    }
    if ((uint64_t)slice_end > UINT32_MAX) {
        return fail(err, "slice end=" + std::to_string(slice_end) +
                             " does not fit an unsigned 32-bit position");
    }
    if (plan.max_tap_rows == 0) {
        return fail(err, "the buffer plan has no tap row capacity (max_tap_rows=0)");
    }
    if ((uint64_t)slice.rows > plan.max_tap_rows) {
        return fail(err, "slice rows=" + std::to_string(slice.rows) +
                             " exceeds max_chunk=" + std::to_string(plan.max_tap_rows) +
                             "; capture requires one chunk per forward");
    }
    if (ring.phase == Dflash2RingPhase::Poisoned) {
        return fail(err, "the ring is poisoned, so no slice may be absorbed");
    }
    if (dev.sync == nullptr || dev.launch == nullptr) {
        return fail(err, "the device seam is incomplete: both sync and launch are required");
    }

    // The plan is pure, so it runs before the first callback: a chunk the plan does not
    // absorb must cost the caller nothing at all, not even a synchronization.
    Dflash2PromptChunkPlan chunk;
    std::string plan_err;
    if (!dflash2_prompt_chunk_plan(span, (uint32_t)slice.prompt_end, (uint32_t)slice.start,
                                   (uint32_t)slice.rows, ring.from, ring.end, chunk, plan_err)) {
        return fail(err, plan_err);
    }
    if (!chunk.absorb) return true;

    // The forward that wrote these taps has to be synchronized before they are
    // recorded. A failure here is a stream failure, not a slice the caller may retry.
    std::string sync_err;
    if (!dev.sync(dev.ctx, sync_err)) {
        dflash2_ring_poison(ring, Dflash2RingPoisonCause::StreamFailure);
        return fail(err, sync_err.empty() ? "the pre-record synchronization failed" : sync_err);
    }

    ForwardBorrow borrow(owner, ring, false);
    Dflash2TargetTaps taps;
    taps.ptr = const_cast<void*>(dev.taps);
    taps.rows = (uint64_t)slice.rows;
    taps.device = dev.target_device;
    std::string borrow_err;
    if (!dflash2_owner_begin_forward(owner, taps, borrow_err)) return fail(err, borrow_err);
    borrow.open = true;

    // The plan above already said this chunk is absorbed, and record_prompt_taps
    // re-runs the same plan from the same ring state; a rejection here is therefore a
    // state inconsistency, and the guard closes the borrow either way.
    std::string record_err;
    if (!dflash2_ring_record_prompt_taps(ring, span, (uint32_t)slice.prompt_end,
                                        (uint32_t)slice.start, (uint32_t)slice.rows, true,
                                        record_err)) {
        return fail(err, record_err);
    }

    std::string begin_err;
    if (!dflash2_ring_begin_absorb(ring, begin_err)) return fail(err, begin_err);

    // From here the taps are consumed and there is no rollback, so every failure below
    // poisons the ring rather than leaving a published-looking span behind.
    Dflash2AbsorbOptions opts;
    opts.start = (uint32_t)slice.start;
    opts.total_rows = (uint64_t)slice.rows;
    opts.tap_offset_rows = 0;
    opts.captured_rows = (uint64_t)slice.rows;
    // The full capacity, never shrunk to this chunk: the wrapper checks
    // tap_offset_rows + total_rows against both max_tap_rows and captured_rows, and the
    // plan's value is the one dflash2_absorb_validate() requires to match the buffer
    // plan. Shrinking it here would make the launch disagree with the validated plan.
    opts.max_tap_rows = plan.max_tap_rows;
    opts.tree_mode = false;
    opts.kv_snapshots = false;
    opts.use_shortlist = false;

    std::string launch_err;
    if (!dev.launch(dev.ctx, opts, launch_err)) {
        dflash2_ring_poison(ring, Dflash2RingPoisonCause::StreamFailure);
        return fail(err, launch_err.empty() ? "the absorb launch failed" : launch_err);
    }

    std::string post_err;
    const bool post_ok = dev.sync(dev.ctx, post_err);
    std::string complete_err;
    if (!dflash2_ring_complete_absorb(ring, post_ok, complete_err)) {
        if (ring.phase != Dflash2RingPhase::Poisoned)
            dflash2_ring_poison(ring, Dflash2RingPoisonCause::StreamFailure);
        if (!post_ok)
            return fail(err, post_err.empty() ? "the post-launch synchronization failed" : post_err);
        return fail(err, complete_err);
    }
    if (!post_ok) {
        // complete_absorb(false) already poisoned the ring; report the sync text, which
        // is the first failure this slice actually hit.
        return fail(err, post_err.empty() ? "the post-launch synchronization failed" : post_err);
    }

    // A clean absorb is published, so the ring is Committed now and the guard will not
    // poison it. The borrow still has to be dropped, and a failure to drop it is a real
    // failure: the tap ring would stay borrowed into the next forward attempt.
    std::string end_err;
    if (!dflash2_owner_end_forward(owner, end_err)) {
        dflash2_ring_poison(ring, Dflash2RingPoisonCause::PendingTermination);
        return fail(err, end_err);
    }
    borrow.open = false;
    return true;
}

}  // namespace strata::nemochonk
