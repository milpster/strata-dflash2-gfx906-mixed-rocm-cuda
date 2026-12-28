// engine/src/nemochonk/nc_dflash2_session.hpp
//
// Private (engine-internal) draft buffer session: one DFlash2 buffer plan, one owner, one
// allocation pass and one ring state, held behind std::unique_ptr in NcEngine::Impl.
//
// Scope: this header installs and releases the draft-owned buffers and nothing else. It
// carries no draft behaviour: no tap borrow, no absorb, compose, head, hproj or selector
// call, no host-to-device copy, no launch, no cublas call. The borrowed cublas handle and
// the borrowed streams are stored for a future draft and are never called here. The target
// tap ring stays the target's: dflash2_owner_begin_forward() is never called.
//
// CUDA-free: allocation, release, stream synchronization and the current-device query
// arrive through Dflash2AllocOps, the consuming streams and the cublas handle arrive as
// void*, and the free device memory figure arrives already reduced by the caller's reserve.
// No CUDA type, call or header is used here, so the whole install/release/park state
// machine can be exercised on the host.
//
// Address stability: Dflash2AllocAdapter's hooks carry the adapter's own address, and the
// owner's hooks carry that adapter, so this object must never move. Copy and move are
// deleted and the engine holds it behind std::unique_ptr.
//
// Fail-closed rules:
//   - Nothing is allocated before the owner accepted the plan and the caller's free device
//     memory figure covers the plan's draft device bytes. A failure up to that point frees
//     nothing, because nothing was allocated.
//   - One acquire pass per session; there is no second attempt, no retry of a pending free
//     and no resolution of an unresolved one.
//   - A failure that leaves the owner or adapter holding records parks the session: the
//     records stay, nothing is retried, and the caller must not tear down the streams or
//     the target state those records were allocated on. release() then reports the park
//     reason instead of freeing.
//   - A park is not recoverable in this process. release() keeps refusing, the engine
//     refuses to load over the session and returns from unload() before tearing the target
//     down, so the device is only reclaimed by restarting the process. That is deliberate:
//     the alternative is guessing the fate of an allocation nobody can account for.
//   - The destructor frees nothing; it logs what is retained and leaves the caller's
//     report to name the count.
//
// The caller owns the environment: the allocation device must be current for init() and
// for release(), and the declared streams must outlive both.
#pragma once

#include "strata/nemochonk/nc_dflash2_alloc_adapter.hpp"
#include "strata/nemochonk/nc_dflash2_buffer_owner.hpp"
#include "strata/nemochonk/nc_dflash2_buffers.hpp"
#include "strata/nemochonk/nc_dflash2_ring_state.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>

namespace strata::nemochonk {

// What a session still holds. Counts only: nothing here is inferred, and a zero count means
// the corresponding structure reported no such record.
// The draft-owned buffers an absorb launch reads and writes, resolved from the owner's own slot
// table. Every pointer here is a slot the owner bound for DraftObject lifetime; nothing in this
// struct is target-owned, and the target's tap ring is deliberately absent because it is borrowed
// per forward rather than resolved once.
//
// The byte figures are the planned allocation sizes, which is what the absorb validation compares
// a workspace against. The rows an absorb actually consumes are the slice's, never these.
struct Dflash2SessionWorkspace {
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

// Why a request may or may not absorb its prompt into the draft ring, as one value a caller can act
// on and report. NoSession is the only benign answer: nothing is installed, so the run is capture-
// only and there is nothing to absorb into. Every other non-Ready value is a present-but-unready
// session, which a caller must refuse rather than silently serve without draft state.
enum class Dflash2PromptAbsorbState : uint8_t {
    NoSession = 0,
    Ready,
    NotInstalled,
    Parked,
    ForwardFailed,
    WeightsNotLoaded,
    TapsDisabled,
    RingNotContinuable,
};

inline const char* dflash2_prompt_absorb_state_name(Dflash2PromptAbsorbState s) noexcept {
    switch (s) {
        case Dflash2PromptAbsorbState::NoSession: return "no draft session";
        case Dflash2PromptAbsorbState::Ready: return "ready";
        case Dflash2PromptAbsorbState::NotInstalled: return "the session is not installed";
        case Dflash2PromptAbsorbState::Parked: return "the session is parked";
        case Dflash2PromptAbsorbState::ForwardFailed:
            return "a previous forward failed after it had written device state";
        case Dflash2PromptAbsorbState::WeightsNotLoaded: return "the draft weights are not loaded";
        case Dflash2PromptAbsorbState::TapsDisabled: return "target tap capture is disabled";
        case Dflash2PromptAbsorbState::RingNotContinuable: return "the ring cannot continue here";
    }
    return "unknown";
}

// True for the one state a caller may proceed from: everything else, NoSession included, must not
// route a prefill through an absorbing hook.
inline bool dflash2_prompt_absorb_state_benign(Dflash2PromptAbsorbState s) noexcept {
    return s == Dflash2PromptAbsorbState::NoSession || s == Dflash2PromptAbsorbState::Ready;
}

struct Dflash2DraftSessionRecords {
    size_t bound_slots = 0;
    size_t pending_frees = 0;
    size_t unresolved_frees = 0;
    size_t adapter_live = 0;
    size_t adapter_parked = 0;
    uint64_t owned_bytes = 0;
    uint64_t unresolved_bytes = 0;
    bool forward_open = false;

    bool any() const noexcept {
        return bound_slots != 0 || pending_frees != 0 || unresolved_frees != 0 ||
               adapter_live != 0 || adapter_parked != 0 || owned_bytes != 0 ||
               unresolved_bytes != 0 || forward_open;
    }
};

struct Dflash2DraftSession {
    Dflash2Config config;
    Dflash2BufferPlan plan;
    Dflash2OwnerFacts facts;
    Dflash2BufferOwner owner;
    Dflash2AllocAdapter adapter;
    Dflash2RingState ring;
    // Borrowed for a future draft. Never created, used or destroyed here.
    void* cublas = nullptr;
    void* compute_stream = nullptr;
    void* copy_stream = nullptr;
    // The plan, the adapter and the owner are installed. A parked session is installed too.
    bool installed = false;
    // A release or acquire failure left records that nothing may retry.
    bool parked = false;
    std::string park_reason;
    // A captured forward failed after it had begun writing device state, so the KV rows it was
    // building and the ring span behind them are both of unknown completeness. Sticky: nothing
    // clears it except a reset to an empty baseline, and while it is set no prompt may absorb and
    // no prefix may be reused. The failing forward's own error text is kept here so a later
    // refusal can name the original failure rather than only its consequence.
    bool forward_failed = false;
    std::string forward_failed_reason;

    Dflash2DraftSession() = default;
    ~Dflash2DraftSession();

    Dflash2DraftSession(const Dflash2DraftSession&) = delete;
    Dflash2DraftSession& operator=(const Dflash2DraftSession&) = delete;
    Dflash2DraftSession(Dflash2DraftSession&&) = delete;
    Dflash2DraftSession& operator=(Dflash2DraftSession&&) = delete;

    // Builds the buffer plan for the target's Tmax, installs the allocation adapter and the
    // owner, checks the caller's free device memory against the plan, acquires every
    // draft-owned buffer once and leaves the ring Empty.
    //
    // Both consuming streams are required, the compute stream and the copy stream, because a
    // draft that copies asynchronously must quiesce both and a missing one would only show up
    // as a nullptr in a later release.
    //
    // A failure before or during the acquire rolls back and leaves the session uninstalled:
    // config, plan, facts, streams and handle untouched, installed false, and no record held, so
    // no caller can mistake a refused session for a usable one and the same object may be offered
    // a corrected call. The adapter and the owner are initialised by then, and deliberately so:
    // each installs itself whole (built aside, then swapped in) once its own validation passes,
    // which leaves a refused session holding initialised but empty tables - no live record, no
    // bound slot, no owned byte. That is exactly the state dflash2_alloc_adapter_init() and
    // dflash2_owner_init() accept, so it is what makes the retry legal rather than exceptional.
    //
    // One failure is not retryable: an acquire whose rollback could not establish a free. That
    // one records its config, plan and facts, sets installed and parked together, and is
    // described in the rules above. A parked session refuses every later release and must not be
    // destroyed as if clean, because it is the only record of the allocations at issue.
    bool init(const Dflash2Config& cfg_in, const Dflash2OwnerFacts& facts_in,
              const Dflash2AllocOps& ops, void* const* streams, size_t stream_count,
              uint64_t free_device_bytes_after_reserve, void* cublas_handle,
              std::string& err);

    // Releases every owned buffer through the owner and reports whether nothing remains.
    // False parks the session; a parked session never frees again.
    bool release(std::string& err);

    // True only for an installed session that was not parked: its buffers are still the ones
    // the owner acquired and the ring may be reset.
    bool active() const noexcept { return installed && !parked; }

    // Clears the ring bookkeeping for an active session only. A parked session keeps its
    // state untouched, because its free outcomes are unknown. The forward-failure record survives:
    // the ring describes the draft's span, not the target's KV, and a forward that failed after it
    // started writing left target rows of unknown content that no ring reset can repair.
    void reset_ring() noexcept {
        if (active()) dflash2_ring_reset(ring);
    }

    // Records that a state mutation failed without a proven drain, and keeps the failing call's own
    // text. Idempotent: the first reason is the one that is kept, because it is the one that
    // describes the state the device was left in.
    void note_forward_failure(const std::string& why) {
        if (!active()) return;
        if (!forward_failed) {
            forward_failed = true;
            forward_failed_reason = why;
        }
        // The ring may have published nothing for the slice that failed, or part of it; either way
        // its recorded end no longer describes what the KV cache holds, so it is not continuable.
        if (ring.phase != Dflash2RingPhase::Poisoned)
            dflash2_ring_poison(ring, Dflash2RingPoisonCause::StreamFailure);
    }

    // Clears the forward-failure record, and is called only after the caller established the empty
    // baseline: cur_pos() 0, the ring reset and every consuming stream drained. Until that happened
    // the rows the failed forward wrote are still reachable, so the record must stay. The ring was
    // already reset by reset_ring() and is left alone here.
    void clear_forward_failure() noexcept {
        if (!active()) return;
        forward_failed = false;
        forward_failed_reason.clear();
    }

    // Classifies what a request may do, so a caller can refuse an unready session out loud instead
    // of quietly running capture-only. Every cause is named separately because the remedy differs:
    // a parked session is dead for the life of the process, a failed forward needs the target reset,
    // and a ring that cannot continue needs a full prefill from position 0.
    //
    // weights_loaded and taps_enabled are the caller's own predicates (an engine fact, not a
    // session one), passed in so this header stays CUDA-free and host-testable.
    Dflash2PromptAbsorbState prompt_absorb_state(bool weights_loaded, bool taps_enabled,
                                                 int64_t cur_pos) const noexcept;

    Dflash2DraftSessionRecords records() const noexcept;

    // True when anything above is still bound, pending, unresolved or live.
    bool holds_records() const noexcept { return records().any(); }

    // Resolves the draft-owned buffers one absorb launch reads and writes, from the owner's own
    // slot table: fcx, hctx and kv_abs by name and the five k_ring/v_ring pairs by layer suffix.
    // Only an active session can answer, and every one of those entries must be a slot the owner
    // bound as Owned, so a buffer that was never acquired, was freed or is unresolved is refused
    // rather than handed to a launch. The byte figures are the planned sizes the absorb validation
    // compares against; a slice's rows still decide how much of each buffer is touched.
    //
    // A failure writes nothing to out and names the entry that was missing, so a caller cannot
    // launch against a half-resolved workspace.
    bool workspace(Dflash2SessionWorkspace& out, std::string& err) const;

    // True when the draft ring may continue from absolute position pos: it is clean, its committed
    // end is exactly pos, and no transient work is recorded. The ring holds a contiguous span, so a
    // ring whose end is not pos would leave the rows in between unabsorbed forever; a poisoned,
    // pending or draft-dirty ring cannot be continued either. False for a parked or uninstalled
    // session, which is the answer that makes a caller fall back to a full prefill.
    bool ring_ready_at(uint32_t pos) const noexcept;
};

inline Dflash2PromptAbsorbState Dflash2DraftSession::prompt_absorb_state(
    bool weights_loaded, bool taps_enabled, int64_t cur_pos) const noexcept {
    if (!installed) return Dflash2PromptAbsorbState::NotInstalled;
    if (parked) return Dflash2PromptAbsorbState::Parked;
    // Sticky, and checked before every substitute reason: a failed forward left device state of
    // unknown content, so no later property of the session makes this request safe to absorb.
    if (forward_failed) return Dflash2PromptAbsorbState::ForwardFailed;
    if (!weights_loaded) return Dflash2PromptAbsorbState::WeightsNotLoaded;
    if (!taps_enabled) return Dflash2PromptAbsorbState::TapsDisabled;
    if (cur_pos < 0 || cur_pos > (int64_t)UINT32_MAX)
        return Dflash2PromptAbsorbState::RingNotContinuable;
    if (!ring_ready_at((uint32_t)cur_pos)) return Dflash2PromptAbsorbState::RingNotContinuable;
    return Dflash2PromptAbsorbState::Ready;
}

inline bool Dflash2DraftSession::ring_ready_at(uint32_t pos) const noexcept {
    if (!active()) return false;
    if (ring.phase != Dflash2RingPhase::Empty && ring.phase != Dflash2RingPhase::Committed)
        return false;
    if (ring.taps_fresh || ring.absorb_launched || ring.draft_started || ring.draft_residue)
        return false;
    return ring.end == pos && ring.from <= ring.end;
}

inline bool Dflash2DraftSession::workspace(Dflash2SessionWorkspace& out, std::string& err) const {
    err.clear();
    if (!active()) {
        err = "draft session: the workspace requires an installed, unparked session";
        return false;
    }
    const auto slot_for = [&](const std::string& name, size_t& index) -> bool {
        for (size_t i = 0; i < plan.entries.size(); ++i) {
            if (plan.entries[i].name != name) continue;
            index = i;
            return true;
        }
        err = "draft session: the buffer plan has no " + name + " entry";
        return false;
    };
    const auto bound = [&](const std::string& name, void*& ptr, uint64_t& bytes) -> bool {
        size_t index = 0;
        if (!slot_for(name, index)) return false;
        if (index >= owner.slots.size()) {
            err = "draft session: " + name + " has no slot";
            return false;
        }
        const Dflash2BufferSlot& s = owner.slots[index];
        if (s.state != Dflash2BufferState::Owned || s.ptr == nullptr) {
            err = "draft session: " + name + " is not an owned buffer";
            return false;
        }
        ptr = s.ptr;
        bytes = plan.entries[index].bytes;
        return true;
    };

    Dflash2SessionWorkspace w;
    if (!bound("fcx", w.fcx, w.fcx_bytes)) return false;
    if (!bound("hctx", w.hctx, w.hctx_bytes)) return false;
    if (!bound("kv_abs", w.kv_abs, w.kv_abs_bytes)) return false;
    for (int i = 0; i < nc_dflash2_layers; ++i) {
        const std::string suffix = "." + std::to_string(i);
        if (!bound("k_ring" + suffix, w.k_ring[i], w.k_ring_bytes[i])) return false;
        if (!bound("v_ring" + suffix, w.v_ring[i], w.v_ring_bytes[i])) return false;
    }
    out = w;
    return true;
}

inline Dflash2DraftSessionRecords Dflash2DraftSession::records() const noexcept {
    Dflash2DraftSessionRecords r;
    for (const Dflash2BufferSlot& s : owner.slots) {
        if (s.state != Dflash2BufferState::Unbound) ++r.bound_slots;
    }
    r.pending_frees = owner.pending_frees.size();
    r.unresolved_frees = owner.unresolved_frees.size();
    r.owned_bytes = owner.owned_bytes;
    r.unresolved_bytes = owner.unresolved_bytes;
    r.forward_open = owner.forward_open;
    for (const Dflash2AllocRecord& rec : adapter.records) {
        if (rec.state == Dflash2AllocRecordState::Live) ++r.adapter_live;
        if (rec.state == Dflash2AllocRecordState::Unresolved ||
            rec.state == Dflash2AllocRecordState::Orphan)
            ++r.adapter_parked;
    }
    return r;
}

inline bool Dflash2DraftSession::init(const Dflash2Config& cfg_in,
                                      const Dflash2OwnerFacts& facts_in,
                                      const Dflash2AllocOps& ops, void* const* streams,
                                      size_t stream_count,
                                      uint64_t free_device_bytes_after_reserve,
                                      void* cublas_handle, std::string& err) {
    err.clear();
    const auto fail = [&err](const std::string& what) {
        err = "draft session: " + what;
        return false;
    };
    if (installed) return fail("a buffer session is already installed; release it first");
    if (!facts_in.capture_enabled)
        return fail("target tap capture must be enabled, or no forward could borrow the taps");
    if (facts_in.compute_device < 0) return fail("no compute device");
    if (facts_in.allocation_device != facts_in.compute_device)
        return fail("allocation device " + std::to_string(facts_in.allocation_device) +
                    " does not match compute device " +
                    std::to_string(facts_in.compute_device));
    if (facts_in.observed_max_tap_rows == 0)
        return fail("observed max tap rows must be the target's Tmax (got 0)");
    // Second net, not the first word. Every path that can create a record also sets
    // installed (the acquire rollback that parks, and the successful install), and release()
    // clears installed only after proving no record remains, so a session that holds records is
    // always caught by the installed refusal above and a parked one is told it is installed
    // rather than given a fresh reason. This test therefore does not fire through the public
    // API; it stays because the tables are public members and it is the cheap way to keep a
    // hand-assembled session from being re-initialised over its own allocations. It refuses
    // and allocates nothing, exactly as the installed refusal does.
    if (holds_records())
        return fail("this session still holds records, so it is never re-initialised");
    // Both streams, not "at least one": the adapter would accept a single stream, and then the
    // copy stream this session hands a future draft would be a nullptr that only fails later,
    // during a release that must quiesce it. The engine always passes its two target streams.
    if (streams == nullptr) return fail("the declared stream list is missing");
    if (stream_count != 2)
        return fail("both consuming streams are required (compute and copy), got " +
                    std::to_string(stream_count));

    Dflash2BufferPlanOptions plan_opts;
    plan_opts.max_tap_rows = facts_in.observed_max_tap_rows;
    plan_opts.seq_probs_device_local = facts_in.device_local_state;
    Dflash2BufferPlan built;
    if (!dflash2_buffer_plan(cfg_in, plan_opts, built, err)) return false;

    if (!dflash2_alloc_adapter_init(adapter, built, ops, facts_in.compute_device, streams,
                                    stream_count, err))
        return false;
    const Dflash2AllocationHooks hooks = dflash2_alloc_adapter_hooks(adapter);
    if (!dflash2_owner_init(owner, facts_in, built, hooks, err)) return false;

    // Fail-closed headroom check before the first allocation: a refusal here frees nothing,
    // because nothing has been allocated.
    if (free_device_bytes_after_reserve < built.draft_owned_device_bytes) {
        return fail("insufficient free device memory for the draft buffers: free after reserve=" +
                    std::to_string(free_device_bytes_after_reserve) + " need=" +
                    std::to_string(built.draft_owned_device_bytes));
    }

    if (!dflash2_owner_acquire(owner, err)) {
        // A rollback that could not establish a free leaves the owner or adapter holding a
        // record. Park instead of dropping the only record of it; with nothing retained the
        // session stays uninstalled and the caller may destroy it.
        if (holds_records()) {
            config = cfg_in;
            plan = std::move(built);
            facts = facts_in;
            compute_stream = streams[0];
            copy_stream = streams[1];
            installed = true;
            parked = true;
            park_reason = err;
        }
        return false;
    }

    config = cfg_in;
    plan = std::move(built);
    facts = facts_in;
    cublas = cublas_handle;
    compute_stream = streams[0];
    copy_stream = streams[1];
    dflash2_ring_reset(ring);
    installed = true;
    parked = false;
    park_reason.clear();
    return true;
}

inline bool Dflash2DraftSession::release(std::string& err) {
    err.clear();
    if (parked) {
        err = park_reason.empty() ? std::string("draft session is parked") : park_reason;
        return false;
    }
    if (!installed) return true;
    std::string release_err;
    if (!dflash2_owner_release(owner, release_err)) {
        parked = true;
        park_reason = release_err;
        err = release_err;
        return false;
    }
    if (holds_records()) {
        // The owner reported a completed release; a surviving record means the tables
        // disagree, which is exactly a case where nothing may be freed again.
        parked = true;
        park_reason = "release reported success but records remain";
        err = park_reason;
        return false;
    }
    installed = false;
    return true;
}

inline Dflash2DraftSession::~Dflash2DraftSession() {
    const Dflash2DraftSessionRecords r = records();
    if (!r.any()) return;
    std::fprintf(stderr,
                 "[nc] DFlash2 draft session destroyed while retaining slots=%zu pending=%zu "
                 "unresolved=%zu adapter_live=%zu adapter_parked=%zu owned_bytes=%llu "
                 "unresolved_bytes=%llu forward_open=%d device=%d; nothing is freed here\n",
                 r.bound_slots, r.pending_frees, r.unresolved_frees, r.adapter_live,
                 r.adapter_parked, (unsigned long long)r.owned_bytes,
                 (unsigned long long)r.unresolved_bytes, (int)r.forward_open, facts.allocation_device);
}

} // namespace strata::nemochonk