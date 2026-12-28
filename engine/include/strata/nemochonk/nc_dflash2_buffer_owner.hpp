// engine/include/strata/nemochonk/nc_dflash2_buffer_owner.hpp
//
// Host-only (CUDA-free) ownership contract for the DFlash2 draft buffer plan in
// nc_dflash2_buffers.hpp. The plan says what must exist and how big it is; this
// header owns the runtime half of that contract for one host object: which
// allocation a slot is bound to, who may free it, and when.
//
// Scope and exclusions (fail-closed):
//   - No allocator, no CUDA/HIP type, no stream, no launch, no engine wiring and
//     no mapped-memory coherence claim. Allocation, release and stream
//     synchronization arrive through Dflash2AllocationHooks, which exists so the
//     owner state machine can be exercised on the host.
//   - Placement, sizing, geometry, absorb padding, dtype and the published
//     single-GPU linear-mode rules stay in dflash2_buffer_plan(); this header never
//     chooses them. It does revalidate the plan it is handed: it recomputes entry
//     bytes from elements and element size, the ownership buckets and the totals,
//     and it checks the tap row geometry, alignment and ownership/lifetime pairing.
//     A plan that disagrees with itself or with the observed target is refused.
//   - Entries are separate allocations. The owner rejects a returned pointer
//     that is misaligned for its entry or that overlaps another slot, so the
//     "no aliasing" rule in nc_dflash2_buffers.hpp is enforced rather than
//     assumed. Allocator slack inside one allocation is not modeled.
//
// Environment contract enforced before the first allocation:
//   - One GPU, or two with the opt-in multi_gpu fact (--dflash2-multi-gpu), and no
//     peer expert device (peer_device < 0). The owner binds one compute device and
//     one allocation device, and they must be the same device; a mismatch fails
//     closed instead of silently allocating the draft buffers somewhere the target
//     cannot see them. With two GPUs that one device is the head card, where the tap
//     ring sits, so nothing here depends on either card's index.
//   - The target's actual max_chunk() row capacity must equal plan.max_tap_rows.
//     A plan sized for another Tmax is rejected. A forward may capture fewer rows
//     than Tmax (1..Tmax), which is the normal short forward; the owner borrows
//     only the captured rows and never requires equality.
//   - The plan always carries exactly one TargetTapRing entry sized
//     max_tap_rows * nc_dflash2_tap_row_bytes(), because dflash2_buffer_plan()
//     sizes the target's ring whether or not capture runs. The owner never
//     allocates it.
//   - Tap capture: when capture is enabled the pinned capture gate
//     (nc_dflash2_tap_load_opts_ok) must also pass, and only then may a forward
//     borrow the ring. With capture disabled a borrow is rejected, so no target
//     pointer is ever held.
//
// Lifetimes:
//   - DraftDevice and DraftHostMapped entries are allocated by dflash2_owner_acquire()
//     and live until dflash2_owner_release(). They are reused across forwards and
//     are never allocated per forward.
//   - A TargetTapRing entry is never allocated, freed or retained by the owner.
//     It is the target's allocation and, when capture is enabled, is borrowed for
//     exactly one forward by dflash2_owner_begin_forward() and dropped by
//     dflash2_owner_end_forward(). After the forward the owner holds no pointer
//     to it, so the next forward must borrow the target's taps again. The borrow
//     claims only the captured rows; the slot keeps the planned ring size.
//   - dflash2_owner_init() writes nothing unless it succeeds, and refuses an owner
//     that still holds buffers, pending frees or unresolved frees. Overwriting such
//     an owner would drop the only record of allocations nobody could free
//     afterwards.
//   - The owner is the only record of its allocations and is not copyable: a copy
//     would carry the same live pointers and pending frees, and both objects would
//     try to free them. It is not assignable either, by copy or by move: an
//     assignment would have to put the record the destination already held somewhere,
//     and the only place left at the end of one is the source. From a temporary, that
//     record is destroyed with nothing freed and nothing reporting it.
//   - Move construction is the only public transfer: the destination is new and holds
//     no record, so nothing is displaced, and the source is left default-constructed in
//     every field, including its facts, its hook seam, its free lists and its forward
//     flag. dflash2_owner_init() installs its record with the same private transfer,
//     after it has refused a destination that still holds buffers, pending frees,
//     unresolved frees, a bound slot or an open forward. That transfer is private and
//     has no other caller, because a live destination or the owner itself would silently
//     drop allocations nobody could free afterwards.
//   - There is no destructor and nothing here frees on destruction. Destroying an
//     owner that still holds buffers loses the only record of them without a free, the
//     same way assignment would; call dflash2_owner_release() first. A moved-from owner
//     is a default-constructed owner, so dflash2_owner_init() accepts it again, which
//     is the documented way to reuse one after its record has moved. The same holds
//     after a move that happened while a forward was open: the flag and the borrowed
//     tap pointer move with the record, and the moved-from owner is init-able at once.
//   - The fields are public so an adapter can read the record and the tests can pin it.
//     They are also writable, and nothing here can tell a record that was never filled
//     from one whose fields were rewritten to look empty. Treat them as read-only: a
//     caller that binds a pointer, edits a slot or sets a counter by hand owns whatever
//     follows, and no function in this header can detect it. This is the limit the
//     private transfer above does not lift; it only removes the one operation where an
//     honest mistake loses allocations that are already live.
//   - The tap ring's allocation alignment is pinned to at least the published
//     device alignment, because every tap reader in this tree performs vector
//     accesses. A plan that asks for less cannot initialise, so a shifted ring can
//     never be accepted on the promise of a weaker plan.
//
// Failure behaviour:
//   - Checks that need no allocation run before the first hook call: a rejected
//     init allocates nothing, and a rejected begin_forward borrows nothing because
//     the borrow reaches the slot only after every check passed.
//   - Acquire also checks what the allocator returned (per-entry alignment, overlap
//     between slots, and the planned byte total), and those checks run after that
//     call has allocated. A rejected acquire therefore rolls back what it already
//     bound, in reverse plan order, and the rollback frees keep their own outcomes:
//     the owner ends empty only if every one of them reported Freed. A NotFreed
//     leaves a pending free for retry and an Unknown leaves an unresolved free with
//     its bytes still counted, so a failed acquire can leave the owner holding
//     allocations. Inspect the owner, not just the return value, before releasing
//     or reinitialising it.
//   - Release synchronizes the consuming stream before the first free, because
//     the device may still be reading those buffers. A failed synchronization
//     frees nothing and keeps ownership.
//   - Every free reports one of three outcomes and each is handled differently.
//     Freed releases the slot. NotFreed keeps it owned and retryable. Unknown keeps
//     it owned, records it as unresolved and never retries it, because the free may
//     already have happened. The pending list is rebuilt on every release, so
//     repeating a failed release cannot queue the same slot twice.
//   - A bool cannot carry these three outcomes, so the seam is an enum and no
//     boolean adapter is provided. See Dflash2FreeOutcome.
//   - Every entry point requires an owner that dflash2_owner_init() accepted: a
//     non-empty plan, one slot per entry and a usable acquire/release seam. That check
//     refuses a default-constructed owner and one whose plan, slot table and seam
//     disagree, so a half-built record cannot reach a hook pointer or index one of those
//     vectors by the other's length. It does not make a tampered owner safe: a caller
//     who edits the fields and keeps those three consistent, such as a plausible pointer
//     bound by hand or a counter rewritten to match, is not detected. See the public
//     fields bullet above for that limit.
#pragma once

#include "strata/nemochonk/nc_dflash2_buffers.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace strata::nemochonk {

enum class Dflash2BufferState : uint8_t {
    Unbound = 0,
    Owned,
    Borrowed,
    // A free reported NotFreed: the slot is still owned and a retry is safe.
    FreePending,
    // A free reported Unknown: the slot may or may not still be live. It keeps
    // counting as owned so the memory is never reported as released, and it is
    // never retried, because a retry could free it twice.
    FreeUnresolved,
};

// How a free can end. Three outcomes, because a free has three, and a bool cannot
// express them.
enum class Dflash2FreeOutcome : uint8_t {
    // The allocation is definitely gone and the caller no longer owns ptr.
    Freed = 0,
    // The allocation is definitely still held and the caller still owns ptr, so a
    // retry is safe.
    NotFreed,
    // The outcome is indeterminate: the free may or may not have happened. Neither
    // "freed" nor "not freed" may be reported here. Reporting Freed would hide a
    // leak and let the owner forget a possibly-live allocation; reporting NotFreed
    // would make the owner retry a free that may already have happened, which is a
    // double free. The owner keeps the slot as unresolved and never retries it.
    Unknown,
};

// Host-testable seam.
//
// acquire(ctx, bytes, alignment) returns a pointer aligned to alignment, or
// nullptr when nothing was allocated.
//
// release(ctx, ptr, bytes) must return the outcome that is actually known:
//   Freed    only when the hook can establish that the allocation is gone;
//   NotFreed only when it can establish that the allocation is still held and
//            therefore retry-safe;
//   Unknown  whenever it cannot establish either. Unknown is the correct answer for
//            any failure whose side of the free is not proven, including a free call
//            that reported an error. It is not a fallback for convenience: it is the
//            honest answer, and it permanently stops the owner from retrying that
//            pointer.
//
// The obligation is a contract, not a hint. Reporting Freed for a free that did not
// happen hides a live allocation, and reporting NotFreed for one that did happen
// makes the owner free it twice; neither is ever correct when the outcome is not
// established. Unknown is therefore not an optional third value that an adapter may
// replace with a guess.
//
// A bool cannot express this. One bit has no room for "I do not know", so any
// boolean adapter must collapse Unknown into Freed or NotFreed, and each choice is
// a real defect. Therefore no adapter in this tree uses a boolean seam, and none
// may be added unless it can establish the side of every failure before it answers.
// In particular, clearing a driver's last error and then calling the free does not
// prove the outcome of that free: the call can still fail, the clear says nothing
// about the allocation, and an error reported by a free can belong to an earlier
// asynchronous operation. A future CUDA adapter must map a failed cudaFree to
// Unknown unless it has stronger, verifiable evidence; it is deliberately not
// written here because this header makes no GPU claim.
//
// synchronize(ctx) returns true once every access already issued on the consuming
// stream has completed. It is required for release, because the device may still
// be reading the buffers while they are freed.
struct Dflash2AllocationHooks {
    void* (*acquire)(void* ctx, uint64_t bytes, uint64_t alignment) = nullptr;
    Dflash2FreeOutcome (*release)(void* ctx, void* ptr, uint64_t bytes) = nullptr;
    bool (*synchronize)(void* ctx) = nullptr;
    void* ctx = nullptr;
};

struct Dflash2OwnerFacts {
    int gpu_count = 0;
    int peer_device = -1;
    int compute_device = -1;
    int allocation_device = -1;
    bool capture_enabled = false;
    int target_blocks = 0;
    int target_hidden = 0;
    uint64_t observed_max_tap_rows = 0;
    // Opt-in --dflash2-multi-gpu: allows two compute GPUs. The allocation device must still equal the
    // compute device (the head GPU, where the tap ring sits) and a peer expert device is still refused.
    // Default false keeps the single-GPU rule for every existing caller.
    bool multi_gpu = false;
    // Opt-in --dflash2-draft-probe-device-state: plan the seq and probs state entries device-local
    // instead of mapped. A plan fact the session reads; ownership_lifetime_ok and plan_ok already
    // accept DraftDevice for any entry. Default false keeps the published plan byte-identical.
    bool device_local_state = false;
};

// The target's tap ring as it exists for one forward.
struct Dflash2TargetTaps {
    void* ptr = nullptr;
    uint64_t rows = 0;
    int device = -1;
};

// bytes is the planned allocation size and never changes, so a released slot can be
// acquired again. claimed_bytes is the range actually bound: the full allocation for
// an owned slot, and only the captured rows for a borrowed tap ring, whose slot is
// sized for the target's maximum chunk.
struct Dflash2BufferSlot {
    Dflash2BufferState state = Dflash2BufferState::Unbound;
    void* ptr = nullptr;
    uint64_t bytes = 0;
    uint64_t claimed_bytes = 0;
};

struct Dflash2BufferOwner {
    Dflash2BufferOwner() = default;
    // One owner owns one allocation record. A copy would carry the same slots, the
    // same pending frees and the same byte counters, and both objects would free the
    // same allocations, so copying is deleted instead of being left to convention.
    Dflash2BufferOwner(const Dflash2BufferOwner&) = delete;
    Dflash2BufferOwner& operator=(const Dflash2BufferOwner&) = delete;
    // Move construction hands the record to a new owner and leaves the source empty,
    // so no slot is ever reachable from two owners. Defined after the internal transfer
    // it uses.
    Dflash2BufferOwner(Dflash2BufferOwner&& other) noexcept;
    // No assignment, copy or move. Assigning one owner over another would have to put
    // the destination's record somewhere, and the only place left at the end of an
    // assignment is the source: from a temporary that record is destroyed with nothing
    // freed and nothing reporting it. Since this type has no destructor and never frees
    // by itself, that would be a silent leak of every allocation the destination held.
    // Assigning from a named owner is just as bad, so the operation is not offered:
    // dflash2_owner_init() installs a record only into an owner it has proven empty.
    Dflash2BufferOwner& operator=(Dflash2BufferOwner&& other) = delete;

    Dflash2OwnerFacts facts;
    Dflash2BufferPlan plan;
    Dflash2AllocationHooks hooks;
    std::vector<Dflash2BufferSlot> slots;
    // Slots whose release reported NotFreed. A retry is safe for these and only these.
    // Release fills this in reverse plan order; resolve_unresolved(NotFreed) appends a
    // single index later, so the order is only the release order and nothing may depend
    // on it. Retry frees each entry independently.
    std::vector<size_t> pending_frees;
    // Slots whose release reported Unknown, in reverse plan order of the release that
    // found them; resolving one removes it, so this stays in that relative order. These
    // are never retried; they exist so a caller can report exactly which allocations are
    // in an indeterminate state instead of silently forgetting them.
    std::vector<size_t> unresolved_frees;
    uint64_t owned_bytes = 0;
    // Bytes still counted as held because their free outcome is unknown.
    uint64_t unresolved_bytes = 0;
    bool forward_open = false;

private:
    // Installs other's record here and leaves other default-constructed.
    //
    // Private, and that is the whole defence. This is the one function that can
    // destroy an allocation record: a destination that still holds buffers has its
    // record overwritten and lost with nothing reporting it, and an owner passed as its
    // own source has the record cleared. A runtime check cannot repair either mistake
    // once the pointers are gone, and a transfer that answered "no" to a caller which
    // then ignored it would still have lost the record. Keeping the operation out of
    // reach is what prevents both, so it has exactly two callers and both satisfy the
    // preconditions by construction:
    //   - move construction, whose destination is a newly constructed object and whose
    //     source is a different object;
    //   - dflash2_owner_init(), a friend, which builds the new record in a local and
    //     refuses the destination when it has an open forward, owned bytes, pending
    //     frees, unresolved frees or a bound slot. Those are the same conditions that
    //     make a record live, so the destination is empty in the only sense that
    //     matters: it holds no allocation, while a released owner's plan and slot table
    //     may stay and are safely overwritten.
    void take_record(Dflash2BufferOwner& other) noexcept;

    friend bool dflash2_owner_init(Dflash2BufferOwner& o, const Dflash2OwnerFacts& facts,
                                   const Dflash2BufferPlan& plan,
                                   const Dflash2AllocationHooks& hooks, std::string& err);
};

// take_record() is noexcept and move construction promises not to throw, so every
// assignment it performs has to be non-throwing. These fail the build if a member type
// ever gains a throwing copy or move assignment, instead of letting the promise become
// a lie and terminating a caller.
static_assert(std::is_nothrow_copy_assignable<Dflash2OwnerFacts>::value,
              "take_record() assigns facts inside a noexcept transfer");
static_assert(std::is_nothrow_copy_assignable<Dflash2AllocationHooks>::value,
              "take_record() assigns hooks inside a noexcept transfer");
static_assert(std::is_nothrow_move_assignable<Dflash2BufferPlan>::value,
              "take_record() moves the plan inside a noexcept transfer");
static_assert(std::is_nothrow_move_assignable<std::vector<Dflash2BufferSlot>>::value,
              "take_record() moves the slot table inside a noexcept transfer");
static_assert(std::is_nothrow_move_assignable<std::vector<size_t>>::value,
              "take_record() moves the free lists inside a noexcept transfer");
static_assert(std::is_nothrow_default_constructible<Dflash2OwnerFacts>::value &&
                  std::is_nothrow_default_constructible<Dflash2BufferPlan>::value &&
                  std::is_nothrow_default_constructible<Dflash2AllocationHooks>::value,
              "take_record() resets the source inside a noexcept transfer");

namespace dflash2_owner_detail {

inline bool fail(std::string& err, const std::string& msg) {
    err = "buffer owner: " + msg;
    return false;
}

// Detail helpers report an unprefixed reason so the public entry point adds the
// "buffer owner: " prefix exactly once.
inline bool reject(std::string& msg, const std::string& text) {
    msg = text;
    return false;
}

inline bool is_pow2(uint64_t v) noexcept { return v != 0 && (v & (v - 1)) == 0; }

// Compares a plan entry name against a C string without building a std::string, so a
// lookup can stay noexcept: constructing one may allocate, and an allocation failure
// inside a noexcept helper would terminate.
inline bool name_equals(const std::string& a, const char* b) noexcept {
    if (b == nullptr) return false;
    size_t i = 0;
    for (; i < a.size(); ++i) {
        if (b[i] == '\0' || a[i] != b[i]) return false;
    }
    return b[i] == '\0';
}

// A TargetTapRing entry is target-owned; every other ownership is draft-owned.
inline bool is_borrowed(const Dflash2BufferEntry& e) noexcept {
    return e.ownership == Dflash2BufferOwnership::TargetTapRing;
}

inline bool ownership_lifetime_ok(const Dflash2BufferEntry& e) noexcept {
    if (is_borrowed(e))
        return e.lifetime == Dflash2BufferLifetime::TargetObject &&
               e.category == Dflash2BufferCategory::TapCapture;
    if (e.lifetime != Dflash2BufferLifetime::DraftObject) return false;
    return e.ownership == Dflash2BufferOwnership::DraftDevice ||
           e.ownership == Dflash2BufferOwnership::DraftHostMapped;
}

// True only for an owner that dflash2_owner_init() accepted: a non-empty plan, a
// slot per entry, and a usable acquire/release seam. A default-constructed owner
// has none of those, so it can never reach the allocator.
inline bool owner_ready(const Dflash2BufferOwner& o) noexcept {
    return !o.plan.entries.empty() && o.slots.size() == o.plan.entries.size() &&
           o.hooks.acquire != nullptr && o.hooks.release != nullptr && o.hooks.ctx != nullptr;
}

// True when any slot is bound in any way. Used to refuse operations on an owner
// that is not in a clean state, so a malformed or half-released owner cannot be
// pushed further.
inline bool any_slot_bound(const Dflash2BufferOwner& o) noexcept {
    for (const Dflash2BufferSlot& s : o.slots) {
        if (s.state != Dflash2BufferState::Unbound) return true;
    }
    return false;
}

inline size_t tap_entry_index(const Dflash2BufferPlan& plan) noexcept {
    for (size_t i = 0; i < plan.entries.size(); ++i) {
        if (is_borrowed(plan.entries[i])) return i;
    }
    return static_cast<size_t>(-1);
}

// owned_bytes counts every slot the owner still holds, including a slot whose
// release failed and is waiting for a retry. The sum cannot overflow: plan_ok
// has already bounded the owned slot bytes by plan.total_bytes.
inline void recount_owned(Dflash2BufferOwner& o) noexcept {
    uint64_t total = 0;
    uint64_t unresolved = 0;
    for (const Dflash2BufferSlot& s : o.slots) {
        if (s.state == Dflash2BufferState::FreeUnresolved) {
            total += s.claimed_bytes;
            unresolved += s.claimed_bytes;
            continue;
        }
        if (s.state == Dflash2BufferState::Owned || s.state == Dflash2BufferState::FreePending)
            total += s.claimed_bytes;
    }
    o.owned_bytes = total;
    o.unresolved_bytes = unresolved;
}

// Classifies the free of one owned or pending slot. Freed clears the slot; NotFreed
// leaves it retryable; Unknown parks it permanently and records it.
inline void apply_free_outcome(Dflash2BufferOwner& o, size_t index,
                               Dflash2FreeOutcome outcome) noexcept {
    Dflash2BufferSlot& s = o.slots[index];
    if (outcome == Dflash2FreeOutcome::Freed) {
        s.state = Dflash2BufferState::Unbound;
        s.ptr = nullptr;
        s.claimed_bytes = 0;
        return;
    }
    if (outcome == Dflash2FreeOutcome::NotFreed) {
        s.state = Dflash2BufferState::FreePending;
        return;
    }
    // Unknown: keep the bytes counted as held, remember the slot, never retry it.
    s.state = Dflash2BufferState::FreeUnresolved;
    for (size_t i = 0; i < o.unresolved_frees.size(); ++i) {
        if (o.unresolved_frees[i] != index) continue;
        return;
    }
    o.unresolved_frees.push_back(index);
}

inline bool plan_ok(const Dflash2BufferPlan& plan, const Dflash2OwnerFacts& facts,
                    std::string& msg) {
    if (plan.entries.empty()) return reject(msg, "plan has no entries");
    size_t tap_count = 0;
    for (size_t i = 0; i < plan.entries.size(); ++i) {
        const Dflash2BufferEntry& e = plan.entries[i];
        if (e.name.empty()) return reject(msg, "plan entry has no name");
        for (size_t j = 0; j < i; ++j) {
            if (plan.entries[j].name == e.name)
                return reject(msg, "duplicate plan entry name " + e.name);
        }
        if (e.elements == 0 || e.element_bytes == 0 || e.bytes == 0)
            return reject(msg, e.name + " has an empty size");
        uint64_t bytes = 0;
        if (!dflash2_buffer_detail::mul_checked(e.elements, e.element_bytes, bytes))
            return reject(msg, e.name + " byte size overflow");
        if (bytes != e.bytes) return reject(msg, e.name + " byte size is inconsistent");
        if (e.min_alignment_bytes == 0 || !is_pow2(e.min_alignment_bytes))
            return reject(msg, e.name + " access alignment is not a power of two");
        if (!is_pow2(e.allocation_alignment_bytes) ||
            e.allocation_alignment_bytes < e.min_alignment_bytes)
            return reject(msg, e.name + " allocation alignment is not satisfiable");
        if (!ownership_lifetime_ok(e)) return reject(msg, e.name + " ownership and lifetime disagree");
        if (is_borrowed(e) && ++tap_count > 1) return reject(msg, "plan has more than one tap ring");
    }

    uint64_t draft_device_only = 0;
    uint64_t draft_host = 0;
    uint64_t borrowed = 0;
    for (const Dflash2BufferEntry& e : plan.entries) {
        uint64_t* bucket = is_borrowed(e)
            ? &borrowed
            : e.ownership == Dflash2BufferOwnership::DraftHostMapped ? &draft_host
                                                                    : &draft_device_only;
        if (!dflash2_buffer_detail::add_checked(*bucket, e.bytes, *bucket))
            return reject(msg, "plan ownership bucket overflow");
    }
    if (plan.draft_owned_device_bytes != draft_device_only)
        return reject(msg, "plan draft device bytes do not match its entries");
    if (plan.draft_owned_host_bytes != draft_host)
        return reject(msg, "plan draft host bytes do not match its entries");
    if (plan.target_borrowed_bytes != borrowed)
        return reject(msg, "plan borrowed bytes do not match its entries");
    uint64_t total = 0;
    if (!dflash2_buffer_detail::add_checked(draft_device_only, draft_host, total) ||
        !dflash2_buffer_detail::add_checked(total, borrowed, total))
        return reject(msg, "plan total bytes overflow");
    if (plan.total_bytes != total) return reject(msg, "plan total bytes do not match its entries");

    // The plan always sizes the borrowed tap ring from the caller's explicit
    // max_tap_rows, so the target's actual max_chunk() row capacity must be known
    // whether or not capture is enabled.
    if (facts.observed_max_tap_rows == 0)
        return reject(msg, "the target's actual max tap rows are required");
    if (plan.max_tap_rows != facts.observed_max_tap_rows)
        return reject(msg, "plan is sized for " + std::to_string(plan.max_tap_rows) +
                             " tap rows but the target's max chunk is " +
                             std::to_string(facts.observed_max_tap_rows));
    if (tap_count != 1) return reject(msg, "the plan must carry one borrowed tap ring");
    // The owner exists to hold the draft allocations. A plan with only the target's
    // tap ring would let acquire succeed with nothing owned, after which no forward
    // could run; refuse it instead of half-initialising an owner.
    if (draft_device_only == 0 && draft_host == 0)
        return reject(msg, "the plan carries no draft-owned buffers");
    const Dflash2BufferEntry& tap = plan.entries[tap_entry_index(plan)];
    if (tap.layer != -1) return reject(msg, tap.name + " must not belong to a layer");
    const uint64_t row_bytes = (uint64_t)nc_dflash2_tap_row_bytes();
    if (row_bytes == 0) return reject(msg, tap.name + " has no tap row geometry");
    uint64_t expect = 0;
    if (!dflash2_buffer_detail::mul_checked(plan.max_tap_rows, row_bytes, expect))
        return reject(msg, tap.name + " byte size overflow");
    if (tap.bytes != expect)
        return reject(msg, tap.name + " does not cover the target's tap row capacity");
    uint64_t elems = 0;
    if (!dflash2_buffer_detail::mul_checked(plan.max_tap_rows,
                                            (uint64_t)nc_dflash2_tap_row_elems(), elems) ||
        tap.elements != elems || tap.element_bytes != 2)
        return reject(msg, tap.name + " element geometry does not match the tap row layout");
    if (tap.allocation_alignment_bytes < tap.min_alignment_bytes)
        return reject(msg, tap.name + " alignment is not satisfiable");
    // The published plan allocates the target's tap ring at the device alignment and
    // every tap read in the absorb/hproj adapters is a vector access. A plan that
    // asks for less would let a shifted ring pass the borrow check while those
    // readers still require 256/16 bytes, so the owner pins what it hands out
    // instead of trusting the plan.
    if (tap.allocation_alignment_bytes < nc_dflash2_buffer_device_alignment_bytes)
        return reject(msg, tap.name + " allocation alignment is below the device alignment");
    return true;
}

// The extent a tap ring actually holds for this forward. Capture writes 1..Tmax
// rows, so a smaller forward is legal; the parts the owner checks (row capacity,
// byte extent, start alignment, overlap) are all that it can know.
inline bool tap_extent(const Dflash2OwnerFacts& facts, const Dflash2BufferEntry& tap,
                       uint64_t rows, uint64_t& out_bytes, std::string& msg) {
    if (rows == 0)
        return reject(msg, "the target captured no tap rows");
    if (rows > facts.observed_max_tap_rows)
        return reject(msg, "the target captured " + std::to_string(rows) +
                             " tap rows but its max chunk is " +
                             std::to_string(facts.observed_max_tap_rows));
    uint64_t bytes = 0;
    if (!dflash2_buffer_detail::mul_checked(rows, (uint64_t)nc_dflash2_tap_row_bytes(), bytes))
        return reject(msg, "tap row extent overflow");
    if (bytes > tap.bytes)
        return reject(msg, "the captured tap rows exceed the planned tap ring");
    out_bytes = bytes;
    return true;
}

// Name of a slot's entry, or a stable stand-in when the plan no longer has that
// index. Unresolved and pending indices are recorded when a free is attempted, so a
// plan that is shrunk afterwards can leave an index pointing at nothing; reporting it
// must stay in bounds rather than prove the owner was not tampered with.
inline std::string entry_name(const Dflash2BufferOwner& o, size_t index) {
    if (index < o.plan.entries.size()) return o.plan.entries[index].name;
    return "slot " + std::to_string(index);
}

// Compares the ranges actually bound, so a short capture only claims its own rows.
inline bool overlaps(const Dflash2BufferSlot& a, const Dflash2BufferSlot& b) noexcept {
    if (a.ptr == nullptr || b.ptr == nullptr) return false;
    return dflash2_buffer_detail::ranges_overlap(
        reinterpret_cast<uintptr_t>(a.ptr), a.claimed_bytes,
        reinterpret_cast<uintptr_t>(b.ptr), b.claimed_bytes);
}

// Drops the borrow without freeing it and frees owned slots in reverse plan order.
// Each free keeps its own outcome: Freed clears, NotFreed becomes retryable and
// Unknown is parked permanently.
inline void rollback(Dflash2BufferOwner& o) noexcept {
    for (size_t i = o.slots.size(); i > 0;) { --i;
        Dflash2BufferSlot& s = o.slots[i];
        if (s.state == Dflash2BufferState::Borrowed) {
            s.state = Dflash2BufferState::Unbound;
            s.ptr = nullptr;
            s.claimed_bytes = 0;
            continue;
        }
        if (s.state != Dflash2BufferState::Owned) continue;
        apply_free_outcome(o, i, o.hooks.release(o.hooks.ctx, s.ptr, s.bytes));
    }
    // Keep the pending list in the reverse order the walk produced.
    o.pending_frees.clear();
    for (size_t i = o.slots.size(); i > 0;) { --i;
        if (o.slots[i].state == Dflash2BufferState::FreePending) o.pending_frees.push_back(i);
    }
    o.forward_open = false;
    recount_owned(o);
}

} // namespace dflash2_owner_detail

// The private transfer described on its declaration. It assigns no owner over another,
// only members, and it rewrites every field of the source afterwards, so the two records
// can never share a pointer or a counter.
inline void Dflash2BufferOwner::take_record(Dflash2BufferOwner& other) noexcept {
    facts = other.facts;
    plan = std::move(other.plan);
    hooks = other.hooks;
    slots = std::move(other.slots);
    pending_frees = std::move(other.pending_frees);
    unresolved_frees = std::move(other.unresolved_frees);
    owned_bytes = other.owned_bytes;
    unresolved_bytes = other.unresolved_bytes;
    forward_open = other.forward_open;
    // The record is reset member by member, so the moved-from owner is a
    // default-constructed owner in every field: no fact, plan, hook, slot, free list,
    // counter or forward flag survives in it.
    other.facts = Dflash2OwnerFacts{};
    other.plan = Dflash2BufferPlan{};
    other.hooks = Dflash2AllocationHooks{};
    other.slots.clear();
    other.pending_frees.clear();
    other.unresolved_frees.clear();
    other.owned_bytes = 0;
    other.unresolved_bytes = 0;
    other.forward_open = false;
}

// The destination is a new object and the source is a different object, so neither of
// the transfer's hazards can arise here.
inline Dflash2BufferOwner::Dflash2BufferOwner(Dflash2BufferOwner&& other) noexcept {
    take_record(other);
}

// Validates the environment and the plan, then sizes the slot table. Nothing is
// allocated.
//
// The output is only written on success, so a failed init leaves a caller's data
// untouched. An owner that already holds buffers or pending frees is rejected
// instead of being overwritten, because overwriting it would lose the only record
// of allocations nobody can free any more; release it first.
inline bool dflash2_owner_init(Dflash2BufferOwner& o, const Dflash2OwnerFacts& facts,
                               const Dflash2BufferPlan& plan,
                               const Dflash2AllocationHooks& hooks, std::string& err) {
    using namespace dflash2_owner_detail;
    err.clear();
    if (o.forward_open)
        return fail(err, "init: a forward is still open on this owner");
    if (o.owned_bytes != 0 || !o.pending_frees.empty() || !o.unresolved_frees.empty())
        return fail(err, "init: this owner still holds buffers; release it first");
    if (any_slot_bound(o))
        return fail(err, "init: this owner still holds a bound slot; release it first");
    if (facts.gpu_count < 1 || (!facts.multi_gpu && facts.gpu_count != 1) ||
        (facts.multi_gpu && facts.gpu_count > 2))
        return fail(err, facts.multi_gpu
                             ? "at most 2 GPUs with the multi-GPU opt-in (got " +
                                   std::to_string(facts.gpu_count) + ")"
                             : "single GPU required (got " + std::to_string(facts.gpu_count) + ")");
    if (facts.peer_device >= 0)
        return fail(err, "peer device " + std::to_string(facts.peer_device) +
                             (facts.multi_gpu ? " conflicts with the draft buffers"
                                              : " conflicts with single-GPU draft buffers"));
    if (facts.compute_device < 0) return fail(err, "no compute device");
    if (facts.allocation_device != facts.compute_device)
        return fail(err, "allocation device " + std::to_string(facts.allocation_device) +
                             " does not match compute device " +
                             std::to_string(facts.compute_device));
    if (facts.capture_enabled) {
        std::string gate_err;
        if (!nc_dflash2_tap_load_opts_ok(true, facts.gpu_count, facts.peer_device,
                                         facts.target_blocks, facts.target_hidden, gate_err,
                                         facts.multi_gpu))
            return fail(err, gate_err);
    }
    std::string plan_err;
    if (!plan_ok(plan, facts, plan_err)) return fail(err, plan_err);
    if (hooks.acquire == nullptr || hooks.release == nullptr)
        return fail(err, "allocation and release hooks are required");
    if (hooks.ctx == nullptr) return fail(err, "hook context is required");

    // Built aside, then installed whole, so no rejection above can leave the caller's
    // owner half-written. Every check has already passed, and the guards at the top
    // proved this owner holds no record, which is take_record()'s precondition.
    Dflash2BufferOwner next;
    next.facts = facts;
    next.plan = plan;
    next.hooks = hooks;
    next.slots.resize(plan.entries.size());
    for (size_t i = 0; i < next.slots.size(); ++i) next.slots[i].bytes = plan.entries[i].bytes;

    // Every rejection above has already passed; the destination holds no allocation
    // record, which is the transfer's precondition.
    o.take_record(next);
    return true;
}

// Allocates every draft-owned slot in plan order. The borrowed tap ring is left
// unbound: it belongs to the target and is acquired per forward. A failure rolls
// back in reverse plan order and leaves no owned bytes.
inline bool dflash2_owner_acquire(Dflash2BufferOwner& o, std::string& err) {
    using namespace dflash2_owner_detail;
    err.clear();
    if (!owner_ready(o)) return fail(err, "acquire: owner is not initialised");
    if (o.forward_open) return fail(err, "acquire: a forward is still open");
    if (o.owned_bytes != 0) return fail(err, "acquire: buffers are already owned");
    if (!o.pending_frees.empty())
        return fail(err, "acquire: pending frees must be retried first");

    for (size_t i = 0; i < o.plan.entries.size(); ++i) {
        const Dflash2BufferEntry& e = o.plan.entries[i];
        if (is_borrowed(e)) continue;
        void* ptr = o.hooks.acquire(o.hooks.ctx, e.bytes, e.allocation_alignment_bytes);
        if (ptr == nullptr) {
            rollback(o);
            return fail(err, "acquire: allocation failed for " + e.name);
        }
        if (reinterpret_cast<uintptr_t>(ptr) % e.allocation_alignment_bytes != 0) {
            Dflash2BufferSlot& s = o.slots[i];
            s.state = Dflash2BufferState::Owned;
            s.ptr = ptr;
            s.claimed_bytes = e.bytes;
            rollback(o);
            return fail(err, "acquire: " + e.name + " is not aligned to " +
                                 std::to_string(e.allocation_alignment_bytes) + " bytes");
        }
        Dflash2BufferSlot& s = o.slots[i];
        s.state = Dflash2BufferState::Owned;
        s.ptr = ptr;
        s.claimed_bytes = e.bytes;
    }

    for (size_t i = 0; i < o.slots.size(); ++i) {
        if (o.slots[i].state != Dflash2BufferState::Owned) continue;
        for (size_t j = 0; j < i; ++j) {
            if (!overlaps(o.slots[i], o.slots[j])) continue;
            rollback(o);
            return fail(err, "acquire: " + o.plan.entries[i].name + " overlaps " +
                                 o.plan.entries[j].name);
        }
    }

    recount_owned(o);
    uint64_t total = 0;
    for (const Dflash2BufferEntry& e : o.plan.entries) {
        if (is_borrowed(e)) continue;
        if (!dflash2_buffer_detail::add_checked(total, e.bytes, total)) {
            rollback(o);
            return fail(err, "acquire: owned byte total overflow");
        }
    }
    if (o.owned_bytes != total) {
        rollback(o);
        return fail(err, "acquire: bound bytes do not match the plan");
    }
    return true;
}

// Borrows the target's tap ring for one forward. The ring is validated against
// the plan and must not touch any owned buffer. Nothing is retained afterwards.
inline bool dflash2_owner_begin_forward(Dflash2BufferOwner& o, const Dflash2TargetTaps& taps,
                                        std::string& err) {
    using namespace dflash2_owner_detail;
    err.clear();
    if (!owner_ready(o)) return fail(err, "begin forward: owner is not initialised");
    if (o.owned_bytes == 0) return fail(err, "begin forward: no owned buffers");
    if (o.forward_open) return fail(err, "begin forward: the previous forward is still open");
    if (!o.unresolved_frees.empty())
        return fail(err, "begin forward: " + std::to_string(o.unresolved_frees.size()) +
                             " free outcome(s) are unresolved");
    if (!o.pending_frees.empty())
        return fail(err, "begin forward: pending frees are unresolved");
    if (!o.facts.capture_enabled)
        return fail(err, "begin forward: capture is disabled, so there are no target taps");
    const size_t tap = tap_entry_index(o.plan);
    if (tap == static_cast<size_t>(-1))
        return fail(err, "begin forward: the plan has no borrowed tap ring");
    if (taps.ptr == nullptr) return fail(err, "begin forward: the target taps are missing");
    if (taps.device != o.facts.compute_device)
        return fail(err, "begin forward: the target taps live on device " +
                             std::to_string(taps.device) + ", not compute device " +
                             std::to_string(o.facts.compute_device));
    const Dflash2BufferEntry& tap_entry = o.plan.entries[tap];
    uint64_t body = 0;
    std::string extent_err;
    if (!tap_extent(o.facts, tap_entry, taps.rows, body, extent_err))
        return fail(err, "begin forward: " + extent_err);
    // plan_ok already pinned the tap entry to at least the device alignment, so this
    // is the alignment every tap reader in this tree requires.
    const uint64_t tap_align = tap_entry.allocation_alignment_bytes;
    if (reinterpret_cast<uintptr_t>(taps.ptr) % tap_align != 0)
        return fail(err, "begin forward: the target taps are not aligned to " +
                             std::to_string(tap_align) + " bytes");
    if (o.slots[tap].state != Dflash2BufferState::Unbound)
        return fail(err, "begin forward: a tap ring is still retained");

    // The borrowed extent is the captured rows, not the whole ring: only what the
    // target actually wrote is read, and only that range must be disjoint.
    Dflash2BufferSlot borrow;
    borrow.state = Dflash2BufferState::Borrowed;
    borrow.ptr = taps.ptr;
    borrow.bytes = tap_entry.bytes;
    borrow.claimed_bytes = body;
    for (size_t i = 0; i < o.slots.size(); ++i) {
        if (i == tap) continue;
        if (!overlaps(borrow, o.slots[i])) continue;
        return fail(err, "begin forward: the target taps overlap " + o.plan.entries[i].name);
    }
    o.slots[tap] = borrow;
    o.forward_open = true;
    return true;
}

// Drops the borrow. Must be called for every started forward, including a failed
// one, because the tap ring is stale after the forward either way.
inline bool dflash2_owner_end_forward(Dflash2BufferOwner& o, std::string& err) {
    using namespace dflash2_owner_detail;
    err.clear();
    if (!owner_ready(o)) return fail(err, "end forward: owner is not initialised");
    if (!o.forward_open) return fail(err, "end forward: no forward is open");
    const size_t tap = tap_entry_index(o.plan);
    if (tap != static_cast<size_t>(-1) && tap < o.slots.size()) {
        o.slots[tap].state = Dflash2BufferState::Unbound;
        o.slots[tap].ptr = nullptr;
        o.slots[tap].claimed_bytes = 0;
    }
    o.forward_open = false;
    return true;
}

// Retries only the frees that reported NotFreed. An Unknown outcome is never
// retried, because the original free may already have happened. There is no second
// synchronization: the release that produced these slots already synchronized, and a
// NotFreed outcome promises the allocation is still held.
//
// true means this call ends with no pending and no unresolved frees, so every free the
// owner attempted is definitely done. Anything else is false, including the case where
// the retry itself produced a new Unknown: that made no progress on that allocation, so
// it must not be reported as success. false names every set that still remains.
// Nothing to retry is true only when both sets are empty.
inline bool dflash2_owner_retry_pending_frees(Dflash2BufferOwner& o, std::string& err) {
    using namespace dflash2_owner_detail;
    err.clear();
    if (!owner_ready(o)) return fail(err, "retry: owner is not initialised");
    if (o.pending_frees.empty() && o.unresolved_frees.empty()) return true;

    std::vector<size_t> remaining;
    std::string first;
    for (size_t idx : o.pending_frees) {
        if (idx >= o.slots.size()) return fail(err, "retry: pending free index is out of range");
        Dflash2BufferSlot& s = o.slots[idx];
        if (s.state != Dflash2BufferState::FreePending) continue;
        apply_free_outcome(o, idx, o.hooks.release(o.hooks.ctx, s.ptr, s.bytes));
        if (s.state == Dflash2BufferState::FreePending) {
            if (first.empty()) first = entry_name(o, idx);
            remaining.push_back(idx);
        }
    }
    o.pending_frees = std::move(remaining);
    recount_owned(o);
    // A retry that turned a NotFreed into an Unknown did not finish the release, so it
    // must not answer true. That is the same meaning release has, and the caller has to
    // see the unresolved set instead of a success.
    if (o.pending_frees.empty() && o.unresolved_frees.empty()) return true;
    std::string why;
    if (!o.pending_frees.empty()) {
        why = std::to_string(o.pending_frees.size()) + " pending free(s) still fail (first " +
              (first.empty() ? entry_name(o, o.pending_frees[0]) : first) + ")";
    }
    if (!o.unresolved_frees.empty()) {
        if (!why.empty()) why += "; ";
        why += std::to_string(o.unresolved_frees.size()) +
               " free outcome(s) are unresolved and were not retried (first " +
               entry_name(o, o.unresolved_frees[0]) + ")";
    }
    return fail(err, "retry: " + why);
}

// Synchronizes the consuming stream, then frees the draft-owned buffers in
// reverse plan order. The borrowed tap ring is never freed.
//
// A failed synchronization frees nothing. Each free's own outcome decides what
// happens to that slot: Freed clears it, NotFreed leaves it retryable, and Unknown
// parks it as unresolved and retains its bytes, so a possibly-live allocation is
// never reported as released and never retried. Once any outcome is Unknown, the
// release is reported as failed even if other slots were freed, because the caller
// must not treat the pass as complete.
//
// true therefore means every slot it had to free is definitely gone. false means at
// least one slot is not proven gone: either retryable (NotFreed) or unresolved
// (Unknown).
inline bool dflash2_owner_release(Dflash2BufferOwner& o, std::string& err) {
    using namespace dflash2_owner_detail;
    err.clear();
    if (!owner_ready(o)) return fail(err, "release: owner is not initialised");
    if (o.forward_open) return fail(err, "release: end the open forward first");
    if (o.hooks.synchronize == nullptr)
        return fail(err, "release: no synchronization hook, so freeing is unsafe");
    if (o.owned_bytes == 0 && o.pending_frees.empty() && o.unresolved_frees.empty()) return true;
    if (!o.hooks.synchronize(o.hooks.ctx))
        return fail(err, "release: stream synchronization failed, buffers retained");

    // Rebuilt, never appended to: a second release must not record the same slot
    // twice and then retry it twice. FreeUnresolved slots are skipped entirely.
    std::vector<size_t> pending;
    std::string first_pending;
    std::string first_unresolved;
    size_t failed = 0;
    for (size_t i = o.slots.size(); i > 0;) { --i;
        Dflash2BufferSlot& s = o.slots[i];
        if (s.state != Dflash2BufferState::Owned && s.state != Dflash2BufferState::FreePending)
            continue;
        apply_free_outcome(o, i, o.hooks.release(o.hooks.ctx, s.ptr, s.bytes));
        if (s.state == Dflash2BufferState::FreePending) {
            pending.push_back(i);
            if (first_pending.empty()) first_pending = entry_name(o, i);
            ++failed;
            continue;
        }
        if (s.state == Dflash2BufferState::FreeUnresolved) {
            if (first_unresolved.empty()) first_unresolved = entry_name(o, i);
            ++failed;
        }
    }
    o.pending_frees = std::move(pending);
    recount_owned(o);
    // An unresolved outcome is reported on every release, not only the one that
    // discovered it: while unresolved bytes remain, the release is not complete and
    // must never return true.
    if (!o.unresolved_frees.empty())
        return fail(err, "release: " + std::to_string(o.unresolved_frees.size()) +
                             " free(s) have an unknown outcome and are retained (first " +
                             (first_unresolved.empty() ? entry_name(o, o.unresolved_frees[0])
                                                       : first_unresolved) +
                             "); they must not be retried");
    if (failed != 0)
        return fail(err, "release: " + std::to_string(failed) + " free(s) failed, first " +
                             first_pending + "; retry the pending frees");
    return true;
}

// Records a fate for an unresolved free that the caller has actually established,
// outside this header. The owner cannot decide it: only whoever owns the allocator
// can, and only with evidence the header does not have (the allocator's own record of
// the allocation, a device-side leak report, a process-level accounting total).
//
// THIS IS AN ASSERTION OF FACT, NOT A GUESS, and it carries the same obligation as
// the release hook:
//   - Freed   means the allocation is definitely gone. Passing it for a free that did
//             not happen forgets a live allocation: nothing will ever free it and
//             nothing will report it.
//   - NotFreed means the allocation is definitely still held. Passing it for a free
//             that did happen re-arms the slot, and the next retry or release calls
//             the hook again on the same pointer - a double free.
// When the fate cannot be established, do not call this at all. The owner is designed
// to stay unresolved indefinitely: it keeps the bytes counted, refuses to retry, and
// refuses a new acquire or forward. That is the safe resting state, and leaving a
// process in it is correct. Resolving it so the owner "looks clean" is the one thing
// that turns an honest uncertainty into memory corruption.
//
// Accepted only when the owner still has an unresolved free. Freed drops the record
// and the retained bytes; NotFreed moves the slot back to retryable. Unknown is
// rejected, because resolving to "still unknown" changes nothing. This never retries
// and never touches the pointer.
inline bool dflash2_owner_resolve_unresolved(Dflash2BufferOwner& o, size_t index,
                                             Dflash2FreeOutcome outcome, std::string& err) {
    using namespace dflash2_owner_detail;
    err.clear();
    if (!owner_ready(o)) return fail(err, "resolve: owner is not initialised");
    if (index >= o.slots.size()) return fail(err, "resolve: slot index is out of range");
    Dflash2BufferSlot& s = o.slots[index];
    if (s.state != Dflash2BufferState::FreeUnresolved)
        return fail(err, "resolve: slot is not in an unresolved free state");
    if (outcome == Dflash2FreeOutcome::Unknown)
        return fail(err, "resolve: an unresolved free cannot be resolved to unknown");
    for (size_t i = 0; i < o.unresolved_frees.size(); ++i) {
        if (o.unresolved_frees[i] != index) continue;
        o.unresolved_frees.erase(o.unresolved_frees.begin() + static_cast<long>(i));
        break;
    }
    if (outcome == Dflash2FreeOutcome::Freed) {
        s.state = Dflash2BufferState::Unbound;
        s.ptr = nullptr;
        s.claimed_bytes = 0;
    } else {
        // NotFreed: the caller established the allocation survived, so it is held
        // and retryable again.
        s.state = Dflash2BufferState::FreePending;
        o.pending_frees.push_back(index);
    }
    recount_owned(o);
    return true;
}

inline bool dflash2_owner_is_acquired(const Dflash2BufferOwner& o) noexcept {
    return o.owned_bytes != 0;
}

inline bool dflash2_owner_capture_enabled(const Dflash2BufferOwner& o) noexcept {
    return o.facts.capture_enabled;
}

inline uint64_t dflash2_owner_owned_bytes(const Dflash2BufferOwner& o) noexcept {
    return o.owned_bytes;
}

inline size_t dflash2_owner_pending_free_count(const Dflash2BufferOwner& o) noexcept {
    return o.pending_frees.size();
}

// Frees whose outcome is unknown. These are never retried, and their bytes stay in
// dflash2_owner_owned_bytes() so a possibly-live allocation is never reported as
// released.
inline size_t dflash2_owner_unresolved_free_count(const Dflash2BufferOwner& o) noexcept {
    return o.unresolved_frees.size();
}

inline uint64_t dflash2_owner_unresolved_bytes(const Dflash2BufferOwner& o) noexcept {
    return o.unresolved_bytes;
}

// The tap ring currently borrowed for an open forward, or nullptr.
inline const void* dflash2_owner_borrowed_taps(const Dflash2BufferOwner& o) noexcept {
    const size_t tap = dflash2_owner_detail::tap_entry_index(o.plan);
    if (tap == static_cast<size_t>(-1) || tap >= o.slots.size()) return nullptr;
    if (o.slots[tap].state != Dflash2BufferState::Borrowed) return nullptr;
    return o.slots[tap].ptr;
}

// The bound pointer of one plan entry by name, or nullptr.
//
// Answers only for a slot whose state is Owned: a borrowed tap ring belongs to the
// target and is not this owner's to hand out, a FreePending or FreeUnresolved slot may
// already be gone, and an Unbound slot never held anything. An unknown name answers
// nullptr. Never throws and never reads past either vector: the plan and the slot table
// can disagree in a malformed owner, so the index is bounds-checked against slots.
//
// bytes receives the range actually bound to the slot, or 0 for every answer of
// nullptr; pass nullptr when the size is not needed. For an Owned slot the range is the
// whole planned allocation.
inline void* dflash2_owner_slot_ptr(const Dflash2BufferOwner& o, const char* name,
                                    uint64_t* bytes) noexcept {
    if (bytes != nullptr) *bytes = 0;
    if (name == nullptr) return nullptr;
    for (size_t i = 0; i < o.plan.entries.size(); ++i) {
        if (!dflash2_owner_detail::name_equals(o.plan.entries[i].name, name)) continue;
        if (i >= o.slots.size()) return nullptr;
        const Dflash2BufferSlot& s = o.slots[i];
        if (s.state != Dflash2BufferState::Owned) return nullptr;
        if (bytes != nullptr) *bytes = s.claimed_bytes;
        return s.ptr;
    }
    return nullptr;
}

inline size_t dflash2_owner_entry_index(const Dflash2BufferOwner& o,
                                        const std::string& name) noexcept {
    for (size_t i = 0; i < o.plan.entries.size(); ++i) {
        if (o.plan.entries[i].name == name) return i;
    }
    return static_cast<size_t>(-1);
}

} // namespace strata::nemochonk
