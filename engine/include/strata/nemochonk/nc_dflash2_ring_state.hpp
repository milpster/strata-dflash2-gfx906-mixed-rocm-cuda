// engine/include/strata/nemochonk/nc_dflash2_ring_state.hpp
//
// Host-only (CUDA-free) transition contract for the LINEAR TensorFold DFlash2
// KV-ring lifecycle (pinned nemochonk_dflash2.zig, nemochonk_dflash2_decode.zig
// and nemochonk_forward.zig, linear decode path only).
//
// Scope. Only the host-visible phase and position state is owned here. Nothing
// is allocated, launched, synchronized, downloaded or restored, and no snapshot
// capture or restore is implemented: snapshotting is out of scope, so this
// header exposes only a snapshot eligibility predicate and deliberately has no
// entry point that could install a ring state from unvalidated snapshot bytes.
// Tree mode (tap_gather, copy/compact, pending winning-path gather) is out of
// scope; the linear path never reorders rows.
//
// Phases.
//   Empty         from = end = 0 after reset; ring contents are not cleared;
//   Committed     synchronized rows [from, end), no dirty draft rows;
//   DraftDirty    a 16-row draft block at [end, end + 16) was requested or
//                 written, or accepted rows were absorbed while the previous
//                 draft tail still occupies ring slots beyond end and must be
//                 rewritten by the next 16-row draft before attention;
//   PendingAbsorb captured rows wait for a launched absorb; end and the prompt
//                 floor stay unpublished until the caller reports stream
//                 success;
//   Poisoned      a reported stream failure or pending termination; only reset
//                 recovers. from/end keep their last synchronized values as a
//                 record of the span a failure left behind; they are not a
//                 description of usable ring contents, because the failed
//                 absorb may have written part of its range.
//
// No ring-capacity rule is applied here, matching pinned saveSnap, which clamps
// with min(end - from, ring(layer)). end - from may exceed every ring, so no
// span cap and no per-layer capacity check exists in this contract; retention
// per layer is the caller's business and snapshot code owns the clamp.
//
// Streams. Two unrelated streams feed the stream_ok flags, and they are checked
// at different points.
//   Target forward  Prompt and target taps are valid only once the caller has
//                   drained the forward that wrote them (pinned prefill ends in
//                   waitIdle), so the flag passed to record_prompt_taps(),
//                   record_target_taps() and complete_draft() reports a result
//                   the caller already holds. false means that forward failed
//                   and poisons; it is never a request to wait for something.
//   Absorb stream   Bound and owned by the caller, never by this contract.
//                   begin_absorb() only authorizes the launches; the caller then
//                   synchronizes and checks that stream and reports the outcome
//                   to complete_absorb(). Until then end and the prompt floor
//                   stay unpublished.
// The pin is not uniform about when end becomes visible. absorbChunk()
// (nemochonk_dflash2.zig:291-305) drains its own command buffer and assigns end
// only after that waitIdle. The decode loops instead assign end while encoding,
// before cmd.commit() and waitIdle (nemochonk_dflash2_decode.zig:253 and :395),
// so there end names a submission that is not yet confirmed. The prefill loop
// also raises df.from just before it calls absorbChunk, so a failed absorb there
// leaves a floor that has already moved.
// This contract takes the stricter of the two: the caller owns the absorb
// stream, and end and the floor are published only after the caller reports
// success. A failed absorb therefore leaves the last synchronized span intact
// and never a partially advanced one.
// Every transition that publishes end, publishes the prompt floor, marks taps
// fresh or completes a draft block takes a caller-reported stream_ok flag. Host
// validation failures leave the state unchanged. After a launch is requested,
// there is no rollback: the caller must synchronize, check the stream, and
// either report success or move to Poisoned.
//
// Taps. Fresh taps describe exactly one captured range, are consumed when an
// absorb launch is requested, and are cleared by completion, poison and reset.
// The committed span is a non-empty prefix of the captured rows starting at the
// committed end: n accepted drafts commit n + 1 rows, because row 0 of the
// verified block is the pending/base row the target re-verifies. record_target_taps()
// takes that committed span, not the accepted draft count.
//
// Prompt eligibility and the floor come from dflash2_prompt_chunk_plan(), not
// from a second copy of that rule: a chunk the plan says is not absorbed is
// rejected, and from = max(from, chunk_start) is published only when the plan
// reports a floor update and the absorb stream succeeded.
//
// record_prompt_taps() is called for absorbing chunks only. This is a decision
// about what this contract tracks, not a claim about what the pin captures: the
// pinned prefill loop (nemochonk_forward.zig:222-239) passes capture_taps = use_df2
// for every chunk, so a skipped chunk does write taps. Those taps are simply
// never absorbed. Nothing consumes them, and the next chunk's capture rewrites
// the same slots starting at row 0, because encodeTap() stores at
// r * tap_count + slot for r in [0, rows) (nemochonk_dflash2.zig:219-230 and the
// nc_tap kernel at nemochonk_kernels_dflash2.zig:18-40). A shorter next capture
// overwrites only the first rows and leaves the rest as stale bytes, and the
// absorb reads exactly the rows it is given. A skipped chunk's taps must
// therefore never be treated as retainable.
//
// Skipping is the caller's decision, so recording a skipped chunk is refused
// rather than silently ignored: calling it would name a tap range that the
// contract would then report as pending while no absorb is coming. The first
// absorbed chunk may therefore start above 0, the rows below it are not
// retained, and the gap between a caller's last skipped chunk and the first
// absorbed chunk is expected rather than a contract violation. Chunk boundaries
// and the absorb decision itself remain the plan's business; this header never
// re-derives them.
#pragma once

#include "strata/nemochonk/nc_dflash2_config.hpp"

#include <algorithm>
#include <cstdint>
#include <string>

namespace strata::nemochonk {

enum class Dflash2RingPhase : uint8_t {
    Empty = 0,
    Committed,
    DraftDirty,
    PendingAbsorb,
    Poisoned,
};

enum class Dflash2RingPoisonCause : uint8_t {
    None = 0,
    StreamFailure,
    PendingTermination,
};

enum class Dflash2RingAbsorbOrigin : uint8_t {
    None = 0,
    Prompt,
    DraftVerify,
};

struct Dflash2RingState {
    Dflash2RingPhase phase = Dflash2RingPhase::Empty;
    Dflash2RingPoisonCause poison = Dflash2RingPoisonCause::None;

    // Last synchronized committed span. Both stay readable after poisoning so a
    // caller can record which span the failure left behind, but a poisoned
    // from/end is a record, not a usable span: the failed absorb may have
    // written part of [absorb_start, absorb_start + absorb_rows) over the ring,
    // so neither the retained rows nor the drafts that read them can be trusted.
    uint32_t from = 0;
    uint32_t end = 0;

    // Fresh tap range, valid only until an absorb launch consumes it.
    bool taps_fresh = false;
    uint32_t tap_start = 0;
    uint32_t tap_rows = 0;

    // draft_started is set only by a successful begin and is cleared by that
    // block's completion, by poison and by reset, so a completed block cannot be
    // completed twice and a fresh block cannot be started over one in flight.
    bool draft_started = false;
    bool draft_complete = false;
    bool draft_residue = false;
    uint32_t draft_anchor = 0;

    Dflash2RingAbsorbOrigin absorb_origin = Dflash2RingAbsorbOrigin::None;
    uint32_t absorb_start = 0;
    uint32_t absorb_rows = 0;
    uint32_t absorb_floor = 0;
    bool absorb_launched = false;
};

namespace dflash2_ring_detail {

inline bool fail(std::string& err, const char* msg) {
    err = msg;
    return false;
}

// Clears every transient field; from/end are the only durable facts.
inline void clear_transient(Dflash2RingState& s) {
    s.taps_fresh = false;
    s.tap_start = 0;
    s.tap_rows = 0;
    s.draft_started = false;
    s.draft_complete = false;
    s.draft_residue = false;
    s.draft_anchor = 0;
    s.absorb_origin = Dflash2RingAbsorbOrigin::None;
    s.absorb_start = 0;
    s.absorb_rows = 0;
    s.absorb_floor = 0;
    s.absorb_launched = false;
}

inline bool poison(Dflash2RingState& s, Dflash2RingPoisonCause cause,
                   std::string& err, const char* msg) {
    s.phase = Dflash2RingPhase::Poisoned;
    s.poison = cause;
    clear_transient(s);
    err = msg;
    return false;
}

} // namespace dflash2_ring_detail

inline void dflash2_ring_reset(Dflash2RingState& s) {
    s = Dflash2RingState{};
}

// Snapshotting requires a synchronized ring with no draft tail and no work in
// flight. The snapshot implementation and its storage stay out of scope. A
// poisoned state is never eligible, whatever from/end still say, because those
// values name a span the failure may have damaged.
inline bool dflash2_ring_can_snapshot(const Dflash2RingState& s) {
    return (s.phase == Dflash2RingPhase::Empty || s.phase == Dflash2RingPhase::Committed) &&
           !s.taps_fresh && !s.absorb_launched && !s.draft_started && !s.draft_residue &&
           s.from <= s.end;
}

// The next attention may read the ring only when no draft block is half-written
// and no absorb is pending.
inline bool dflash2_ring_can_continue(const Dflash2RingState& s) {
    if (s.phase == Dflash2RingPhase::Committed) return !s.draft_residue;
    if (s.phase == Dflash2RingPhase::DraftDirty) return s.draft_complete && !s.draft_residue;
    return false;
}

// Explicit failure path. Use for a stream error or for a launch call that failed
// after dflash2_ring_begin_absorb() consumed the taps.
inline void dflash2_ring_poison(Dflash2RingState& s, Dflash2RingPoisonCause cause) {
    if (cause == Dflash2RingPoisonCause::None) cause = Dflash2RingPoisonCause::StreamFailure;
    s.phase = Dflash2RingPhase::Poisoned;
    s.poison = cause;
    dflash2_ring_detail::clear_transient(s);
}

// Records one absorbing prompt chunk's capture taps. Eligibility (keep window),
// absorption decision and the forward-gap floor rule come from
// dflash2_prompt_chunk_plan(); a non-absorbing chunk must be skipped, not
// recorded, even though its forward did capture taps that nothing will absorb.
// The forward that wrote the taps is already synchronized.
inline bool dflash2_ring_record_prompt_taps(Dflash2RingState& s,
                                            const Dflash2SpanRingPlan& span_plan,
                                            uint32_t prompt_len, uint32_t chunk_start,
                                            uint32_t chunk_rows, bool stream_ok,
                                            std::string& err) {
    if (s.phase != Dflash2RingPhase::Empty && s.phase != Dflash2RingPhase::Committed)
        return dflash2_ring_detail::fail(err, "prompt taps: state is not clean");
    if (s.taps_fresh || s.absorb_launched || s.draft_started)
        return dflash2_ring_detail::fail(err, "prompt taps: prior work still recorded");
    // A reported stream failure must never be masked by later plan or argument
    // validation, which would leave the state looking clean.
    if (!stream_ok)
        return dflash2_ring_detail::poison(s, Dflash2RingPoisonCause::StreamFailure, err,
                                           "prompt taps: target stream failed");
    if (s.from > s.end)
        return dflash2_ring_detail::fail(err, "prompt taps: invalid floor/end");

    Dflash2PromptChunkPlan plan;
    std::string plan_err;
    if (!dflash2_prompt_chunk_plan(span_plan, prompt_len, chunk_start, chunk_rows, s.from, s.end,
                                   plan, plan_err))
        return dflash2_ring_detail::fail(err, ("prompt taps: " + plan_err).c_str());
    if (!plan.absorb)
        return dflash2_ring_detail::fail(err,
            "prompt taps: chunk ends at or before the keep window, so nothing may be absorbed");
    if (chunk_start < s.end)
        return dflash2_ring_detail::fail(err, "prompt taps: chunk overlaps committed rows");
    if (plan.floor < s.from)
        return dflash2_ring_detail::fail(err, "prompt taps: planned floor moves backwards");

    s.taps_fresh = true;
    s.tap_start = chunk_start;
    s.tap_rows = chunk_rows;
    s.draft_complete = false;
    s.draft_residue = false;
    s.draft_anchor = 0;
    s.absorb_origin = Dflash2RingAbsorbOrigin::Prompt;
    s.absorb_start = chunk_start;
    s.absorb_rows = chunk_rows;
    s.absorb_floor = plan.floor;
    s.absorb_launched = false;
    s.draft_started = false;
    s.phase = Dflash2RingPhase::PendingAbsorb;
    return true;
}

// Records the verified draft rows for the absorb.
//
// committed_rows is the count of rows the draft commits, NOT the accepted draft count.
// A verified block is row 0 (the pending/base row the target re-verifies) followed by
// the draft slots, so n accepted drafts commit n + 1 rows: the accepted drafts plus the
// base row. Passing the accepted draft count here under-advances end by exactly one row
// and leaves the base row unabsorbed - the sweep in the host test holds both numbers
// apart for that reason. It is named committed_rows so the mismatch is a compile-time
// mistake rather than a silent off-by-one.
inline bool dflash2_ring_record_target_taps(Dflash2RingState& s, uint32_t captured_rows,
                                            uint32_t committed_rows, bool stream_ok,
                                            std::string& err) {
    if (s.phase != Dflash2RingPhase::DraftDirty || !s.draft_complete || s.draft_residue ||
        s.draft_started)
        return dflash2_ring_detail::fail(err,
            "target taps: no completed draft block awaiting verification");
    if (s.taps_fresh || s.absorb_launched)
        return dflash2_ring_detail::fail(err, "target taps: prior absorb still recorded");
    if (!stream_ok)
        return dflash2_ring_detail::poison(s, Dflash2RingPoisonCause::StreamFailure, err,
                                           "target taps: target stream failed");
    if (s.draft_anchor != s.end)
        return dflash2_ring_detail::fail(err, "target taps: draft anchor does not match committed end");
    if (captured_rows == 0 || captured_rows > static_cast<uint32_t>(nc_dflash2_block_size))
        return dflash2_ring_detail::fail(err, "target taps: captured rows outside the 16-row block");
    if (committed_rows == 0 || committed_rows > captured_rows)
        return dflash2_ring_detail::fail(err,
            "target taps: the committed span must be a non-empty prefix of the captured rows");
    if (static_cast<uint64_t>(s.end) + static_cast<uint64_t>(committed_rows) > UINT32_MAX)
        return dflash2_ring_detail::fail(err, "target taps: committed row end overflow");

    s.taps_fresh = true;
    s.tap_start = s.end;
    s.tap_rows = captured_rows;
    s.draft_complete = false;
    s.absorb_origin = Dflash2RingAbsorbOrigin::DraftVerify;
    s.absorb_start = s.end;
    s.absorb_rows = committed_rows;
    s.absorb_floor = s.from;
    s.absorb_launched = false;
    s.phase = Dflash2RingPhase::PendingAbsorb;
    return true;
}

// Consumes the fresh taps for one absorb launch. true means the caller may issue
// the launches. If the launch call itself fails, call dflash2_ring_poison()
// before any other transition: the taps are gone and nothing is recoverable.
inline bool dflash2_ring_begin_absorb(Dflash2RingState& s, std::string& err) {
    if (s.phase != Dflash2RingPhase::PendingAbsorb)
        return dflash2_ring_detail::fail(err, "absorb launch: no pending absorb");
    if (!s.taps_fresh)
        return dflash2_ring_detail::fail(err, "absorb launch: taps are not fresh");
    if (s.absorb_launched)
        return dflash2_ring_detail::fail(err, "absorb launch: already launched");
    if (s.absorb_rows == 0 || s.absorb_rows > s.tap_rows || s.absorb_start != s.tap_start)
        return dflash2_ring_detail::fail(err, "absorb launch: pending rows do not match fresh taps");
    if (s.absorb_floor < s.from || s.absorb_floor > s.absorb_start)
        return dflash2_ring_detail::fail(err, "absorb launch: pending floor is inconsistent");
    if (static_cast<uint64_t>(s.absorb_start) + static_cast<uint64_t>(s.absorb_rows) > UINT32_MAX)
        return dflash2_ring_detail::fail(err, "absorb launch: row range overflow");
    s.taps_fresh = false;
    s.absorb_launched = true;
    return true;
}

// Publishes end (and, for a prompt absorb, the planned floor) after stream success.
inline bool dflash2_ring_complete_absorb(Dflash2RingState& s, bool stream_ok, std::string& err) {
    if (s.phase != Dflash2RingPhase::PendingAbsorb || !s.absorb_launched)
        return dflash2_ring_detail::fail(err, "absorb completion: no launched absorb");
    if (s.absorb_origin != Dflash2RingAbsorbOrigin::Prompt &&
        s.absorb_origin != Dflash2RingAbsorbOrigin::DraftVerify)
        return dflash2_ring_detail::fail(err, "absorb completion: missing origin");
    if (!stream_ok)
        return dflash2_ring_detail::poison(s, Dflash2RingPoisonCause::StreamFailure, err,
                                           "absorb completion: stream failed");
    const uint64_t new_end =
        static_cast<uint64_t>(s.absorb_start) + static_cast<uint64_t>(s.absorb_rows);
    if (new_end > UINT32_MAX)
        return dflash2_ring_detail::fail(err, "absorb completion: end overflow");
    if (s.absorb_origin == Dflash2RingAbsorbOrigin::Prompt) {
        s.from = std::max(s.from, s.absorb_floor);
        s.end = static_cast<uint32_t>(new_end);
        s.phase = Dflash2RingPhase::Committed;
        dflash2_ring_detail::clear_transient(s);
        return true;
    }
    s.end = static_cast<uint32_t>(new_end);
    s.phase = Dflash2RingPhase::DraftDirty;
    s.taps_fresh = false;
    s.tap_start = 0;
    s.tap_rows = 0;
    s.draft_complete = false;
    s.draft_residue = true;
    s.draft_anchor = s.end;
    s.absorb_origin = Dflash2RingAbsorbOrigin::None;
    s.absorb_start = 0;
    s.absorb_rows = 0;
    s.absorb_floor = 0;
    s.absorb_launched = false;
    s.draft_started = false;
    return true;
}

// Starts the 16-row draft block at the committed end. A dirty residue from the
// previous accepted span may only be replaced by this same 16-row rewrite.
inline bool dflash2_ring_begin_draft(Dflash2RingState& s, uint32_t anchor, std::string& err) {
    const bool clean_committed = s.phase == Dflash2RingPhase::Committed && !s.draft_residue;
    const bool rewrite_residue =
        s.phase == Dflash2RingPhase::DraftDirty && s.draft_residue && !s.draft_complete;
    if (!clean_committed && !rewrite_residue)
        return dflash2_ring_detail::fail(err, "draft start: state is not ready for a 16-row draft");
    if (s.taps_fresh || s.absorb_launched || s.draft_started)
        return dflash2_ring_detail::fail(err, "draft start: prior work still recorded");
    if (s.from > s.end)
        return dflash2_ring_detail::fail(err, "draft start: invalid floor/end");
    if (anchor != s.end)
        return dflash2_ring_detail::fail(err, "draft start: anchor must equal committed end");
    if (static_cast<uint64_t>(anchor) + static_cast<uint64_t>(nc_dflash2_block_size) > UINT32_MAX)
        return dflash2_ring_detail::fail(err, "draft start: 16-row block end overflow");
    s.phase = Dflash2RingPhase::DraftDirty;
    s.draft_started = true;
    s.draft_anchor = anchor;
    s.draft_complete = false;
    s.taps_fresh = false;
    s.absorb_origin = Dflash2RingAbsorbOrigin::None;
    s.absorb_start = 0;
    s.absorb_rows = 0;
    s.absorb_floor = 0;
    return true;
}

// Completes the started 16-row draft block. The started flag makes a second
// completion impossible, so a verify absorb that leaves a dirty residue can never
// be reported as a finished draft without the intervening rewrite.
inline bool dflash2_ring_complete_draft(Dflash2RingState& s, bool stream_ok, std::string& err) {
    if (s.phase != Dflash2RingPhase::DraftDirty || !s.draft_started || s.draft_complete)
        return dflash2_ring_detail::fail(err, "draft completion: no draft block in flight");
    if (!stream_ok)
        return dflash2_ring_detail::poison(s, Dflash2RingPoisonCause::StreamFailure, err,
                                           "draft completion: stream failed");
    s.draft_started = false;
    s.draft_complete = true;
    s.draft_residue = false;
    return true;
}

// Ends a run. Pending absorb work or any draft block in flight poisons the state,
// because the ring cannot be left in a state that attention or a snapshot could
// read. A clean committed span terminates without mutation.
inline bool dflash2_ring_terminate(Dflash2RingState& s, std::string& err) {
    if (s.phase == Dflash2RingPhase::Poisoned)
        return dflash2_ring_detail::fail(err, "termination: state is already poisoned");
    if (s.phase == Dflash2RingPhase::PendingAbsorb || s.phase == Dflash2RingPhase::DraftDirty) {
        dflash2_ring_detail::poison(s, Dflash2RingPoisonCause::PendingTermination, err,
                                    "termination: pending ring work blocks snapshot and continuation");
        return false;
    }
    return true;
}

} // namespace strata::nemochonk
