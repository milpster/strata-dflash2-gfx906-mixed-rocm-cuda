// engine/include/strata/nemochonk/nc_dflash2_buffer_view.hpp
//
// Host-only (CUDA-free) checked read-only view of one DFlash2 draft buffer: the lookup a launch
// performs before it is handed pointers, and nothing else.
//
// Scope and exclusions (fail-closed):
//   - Non-owning. Nothing here allocates, frees, binds, borrows, copies or launches, and no
//     pointer it returns survives the owner, the adapter or the plan it came from. There is no
//     destructor logic and no mutable state: both tables are read through const references and
//     nothing is written back through a cast.
//   - The view answers one plan entry at a time, keyed by plan index or by plan entry name. It
//     resolves draft buffers only. The target's tap ring is refused by ownership, because it is
//     target-owned, is stale after the forward that borrowed it, and is never resolved once.
//   - A view exists so a caller cannot launch against a buffer that was never acquired, was
//     freed, is waiting for a free retry, belongs to another plan, or has no device-visible
//     alias. Each of those is a refusal, not a plausible pointer.
//
// What it cross-checks, in order (every refusal writes nothing to the caller's output):
//   1. The pair is usable: the session is not parked (that fact is the caller's, because the park
//      flag lives on the session holding this pair) and the owner is initialised (a plan, one
//      slot per entry and a hook seam).
//   2. The caller's plan entry is the one the owner validated: the owner holds a plan of the same
//      length whose entry at that index agrees in name, category, ownership, lifetime, layer,
//      element geometry, planned bytes and both alignments. A caller holding a stale or rebuilt
//      plan is refused here, before any slot is looked at. Then no pending free, no unresolved
//      free and no orphan may exist in either table: an unresolved free may already have
//      happened, so no pointer from such a pair is handed out at all, not only the pointer whose
//      fate is unknown.
//   3. The entry is draft-owned and its slot is Owned with a pointer claiming exactly the planned
//      bytes. Unbound, borrowed, retry-pending and unresolved slots are refused, and each
//      refusal names the state it found.
//   4. The device is the one the plan was validated for: the owner's allocation device equals its
//      compute device, and the adapter's expected device equals it as well. A pair whose two
//      tables were taken on different devices is refused rather than resolved.
//   5. The adapter's own live record for this entry, found by name AND pinned to the record index
//      this plan entry owns, agrees with the slot and the plan: storage kind (device or mapped
//      host), planned bytes, planned alignment, and the slot pointer is that record's own
//      allocation. That index is counted from the owner's plan, which is the plan the adapter's
//      table was built from, so a caller plan that disagreed about ownership earlier cannot shift
//      the count onto a neighbouring record. A record that is released, unresolved, orphaned, or
//      sitting at another entry's index is refused.
//   6. Both pointers the record carries are present and aligned to the entry's planned
//      alignment, and the device-visible extent touches no other live record's. A mapped entry
//      whose device alias was never established has no device pointer and is refused. Nothing
//      here assumes the alias equals the host pointer, and nothing asserts that it does not.
//
// On success the output carries the host pointer (the allocation's identity) and the device
// pointer (the alias a launch must use), the planned bytes, the planned alignment, the device
// index, and the entry's category, ownership, layer and mapped flag. On refusal the output is
// untouched, so a caller reusing one view object cannot read a stale pointer as a success.
//
// Limits, stated rather than papered over:
//   - No runtime call, no allocation and no ownership: this header never becomes a second record
//     of what is owned. The owner and the adapter stay the only two.
//   - The owner's and the adapter's fields are public and writable. A record rewritten to look
//     consistent with a plan and a slot is not detected here, exactly as it is not detected
//     there. What this header does is refuse every disagreement the two tables can express.
//   - A pointer handed out is valid for as long as the pair holds it. Nothing here extends a
//     lifetime, and nothing re-checks it after the caller's launch.
#pragma once

#include "strata/nemochonk/nc_dflash2_alloc_adapter.hpp"
#include "strata/nemochonk/nc_dflash2_buffer_owner.hpp"

#include <cstddef>
#include <cstdint>
#include <string>

namespace strata::nemochonk {

// What the pair cannot know about itself: a park is recorded on the session that owns the owner
// and the adapter, not on either of them.
struct Dflash2BufferViewFacts {
    // The owning session is parked: an acquire or release failure left records that nothing may
    // retry or trust, so no buffer from the pair is used again.
    bool parked = false;
};

// One resolved draft buffer. Every field is read from the plan, the owner's slot and the
// adapter's live record, never inferred.
struct Dflash2BufferView {
    size_t plan_index = static_cast<size_t>(-1);
    Dflash2BufferCategory category = Dflash2BufferCategory::DraftScratch;
    Dflash2BufferOwnership ownership = Dflash2BufferOwnership::DraftDevice;
    int layer = -1;
    // The allocation's identity and the device-visible pointer a launch must use. For a device
    // entry both are the allocation. For a mapped entry host is the mapped host block the
    // runtime allocated and frees, and device is the alias the runtime resolved for that block.
    void* host = nullptr;
    void* device = nullptr;
    uint64_t bytes = 0;
    uint64_t alignment = 0;
    int device_index = -1;
    // True when the entry is a mapped host allocation, so the caller knows the flush and
    // invalidate discipline applies to host.
    bool mapped = false;
};

namespace dflash2_buffer_view_detail {

inline bool reject(std::string& err, const std::string& what) {
    err = "buffer view: " + what;
    return false;
}

// The caller's plan entry must be the owner's, field for field, so a view can never report the
// geometry of a plan the owner did not validate.
inline bool entry_matches(const Dflash2BufferEntry& a, const Dflash2BufferEntry& b) noexcept {
    return a.name == b.name && a.category == b.category && a.ownership == b.ownership &&
           a.lifetime == b.lifetime && a.layer == b.layer && a.elements == b.elements &&
           a.element_bytes == b.element_bytes && a.bytes == b.bytes &&
           a.min_alignment_bytes == b.min_alignment_bytes &&
           a.allocation_alignment_bytes == b.allocation_alignment_bytes;
}

// Where an entry's storage comes from, decided by ownership and never by alignment or category.
// This mirrors the adapter's own dispatch, and the check below refuses a record that disagrees.
inline Dflash2AllocKind kind_for(Dflash2BufferOwnership ownership) noexcept {
    return ownership == Dflash2BufferOwnership::DraftHostMapped ? Dflash2AllocKind::HostMapped
                                                                : Dflash2AllocKind::Device;
}

// The record index this plan entry owns: the adapter keeps one record per draft entry, in plan
// order, and skips the borrowed tap ring.
inline size_t record_index_for(const Dflash2BufferPlan& plan, size_t plan_index) noexcept {
    size_t n = 0;
    for (size_t i = 0; i < plan_index && i < plan.entries.size(); ++i) {
        if (plan.entries[i].ownership == Dflash2BufferOwnership::TargetTapRing) continue;
        ++n;
    }
    return n;
}

inline const char* state_text(Dflash2BufferState state) noexcept {
    switch (state) {
    case Dflash2BufferState::Unbound: return "unbound";
    case Dflash2BufferState::Owned: return "owned";
    case Dflash2BufferState::Borrowed: return "borrowed for a forward";
    case Dflash2BufferState::FreePending: return "waiting for a free retry";
    case Dflash2BufferState::FreeUnresolved: return "an unresolved free";
    }
    return "in an unrecognised state";
}

} // namespace dflash2_buffer_view_detail

// Resolves one plan entry by index. False writes nothing to out and names what it refused, so a
// caller cannot launch against a buffer that no table vouches for.
inline bool dflash2_buffer_view_at_index(const Dflash2BufferViewFacts& facts,
                                        const Dflash2BufferPlan& plan,
                                        const Dflash2BufferOwner& owner,
                                        const Dflash2AllocAdapter& adapter, size_t plan_index,
                                        Dflash2BufferView& out, std::string& err) {
    using namespace dflash2_buffer_view_detail;
    err.clear();
    if (plan_index >= plan.entries.size())
        return reject(err, "plan entry index " + std::to_string(plan_index) +
                               " is outside a plan of " + std::to_string(plan.entries.size()) +
                               " entries");
    const Dflash2BufferEntry& entry = plan.entries[plan_index];
    const std::string& name = entry.name;

    // 1. The pair must be usable at all: parked, uninitialised, or holding a free whose fate is
    // not established. A park outranks everything, because it is the reason nothing is trusted.
    if (facts.parked) return reject(err, name + " is refused: the session is parked");
    if (!dflash2_owner_detail::owner_ready(owner))
        return reject(err, name + " is refused: the owner is not initialised");

    // 2. The caller's plan entry must be the one the owner validated, field for field.
    if (owner.plan.entries.size() != plan.entries.size())
        return reject(err, name + " was asked of a plan of " +
                                   std::to_string(plan.entries.size()) +
                                   " entries, but the owner holds " +
                                   std::to_string(owner.plan.entries.size()));
    if (!entry_matches(owner.plan.entries[plan_index], entry))
        return reject(err, name + " does not match the entry the owner validated");
    if (!owner.pending_frees.empty())
        return reject(err, name + " is refused: " + std::to_string(owner.pending_frees.size()) +
                                   " free(s) are waiting for a retry");
    if (!owner.unresolved_frees.empty())
        return reject(err, name + " is refused: " +
                                   std::to_string(owner.unresolved_frees.size()) +
                                   " free outcome(s) are unresolved");
    if (dflash2_alloc_adapter_unresolved_count(adapter) != 0 ||
        dflash2_alloc_adapter_orphan_count(adapter) != 0)
        return reject(err, name + " is refused: the adapter retains a record it cannot account "
                                  "for");

    // 3. Draft buffers only: the target's tap ring is borrowed per forward, never resolved once.
    if (dflash2_owner_detail::is_borrowed(entry))
        return reject(err, name + " is the target's borrowed tap ring, not a draft buffer");
    if (plan_index >= owner.slots.size())
        return reject(err, name + " has no slot in the owner");
    const Dflash2BufferSlot& slot = owner.slots[plan_index];
    if (slot.state != Dflash2BufferState::Owned)
        return reject(err, name + " is not an owned buffer (" + state_text(slot.state) + ")");
    if (slot.ptr == nullptr) return reject(err, name + " is owned but carries no pointer");
    if (slot.bytes != entry.bytes || slot.claimed_bytes != entry.bytes)
        return reject(err, name + " does not claim the planned " + std::to_string(entry.bytes) +
                                   " bytes");

    // 4. The device the plan was validated for, cross-checked between the two tables.
    if (!dflash2_owner_detail::is_pow2(entry.allocation_alignment_bytes))
        return reject(err, name + " has no usable allocation alignment");
    if (owner.facts.allocation_device != owner.facts.compute_device)
        return reject(err, name + " is refused: the owner's allocation device is not its "
                                  "compute device");
    if (adapter.expected_device < 0 || adapter.expected_device != owner.facts.compute_device)
        return reject(err, name + " is refused: the adapter is bound to device " +
                                   std::to_string(adapter.expected_device) +
                                   ", the owner to " +
                                   std::to_string(owner.facts.compute_device));

    // 5. The adapter's own live record for this entry, at the index this entry owns. The record
    // index is counted from the owner's plan, because that is the plan the adapter's table was
    // built from: a caller plan that disagreed about ownership at an earlier index would count a
    // different number of borrowed tap rings and reach the wrong record.
    if (adapter.records.size() + 1 != owner.plan.entries.size())
        return reject(err, name + " is refused: the adapter's record table does not match the "
                                  "plan");
    const size_t record_index = record_index_for(owner.plan, plan_index);
    if (record_index >= adapter.records.size())
        return reject(err, name + " has no adapter record");
    const Dflash2AllocRecord* record = dflash2_alloc_adapter_find(adapter, name);
    if (record == nullptr)
        return reject(err, name + " has no live allocation record");
    if (record != &adapter.records[record_index])
        return reject(err, name + " resolved to a record belonging to another plan entry");
    if (record->kind != kind_for(entry.ownership))
        return reject(err, name + " was not allocated from the storage its ownership names");
    if (record->bytes != entry.bytes || record->alignment != entry.allocation_alignment_bytes)
        return reject(err, name + " is recorded with a size or alignment the plan does not ask "
                                  "for");
    if (slot.ptr != record->host_ptr)
        return reject(err, name + " slot pointer is not the record's own allocation");

    // 6. Both pointers present, aligned, and the device extent touching nothing else.
    if (record->host_ptr == nullptr) return reject(err, name + " has no host pointer");
    if (record->device_ptr == nullptr)
        return reject(err, name + " has no device alias, so no launch may use it");
    const uint64_t alignment = entry.allocation_alignment_bytes;
    if (reinterpret_cast<uintptr_t>(record->host_ptr) % alignment != 0 ||
        reinterpret_cast<uintptr_t>(record->device_ptr) % alignment != 0)
        return reject(err, name + " is not aligned to its planned " +
                                   std::to_string(alignment) + " bytes");
    for (size_t i = 0; i < adapter.records.size(); ++i) {
        const Dflash2AllocRecord& other = adapter.records[i];
        if (&other == record) continue;
        if (other.state != Dflash2AllocRecordState::Live || other.device_ptr == nullptr) continue;
        if (!dflash2_buffer_detail::ranges_overlap(
                reinterpret_cast<uintptr_t>(record->device_ptr), record->bytes,
                reinterpret_cast<uintptr_t>(other.device_ptr), other.bytes))
            continue;
        return reject(err, name + " overlaps " + other.name + " on the device");
    }

    Dflash2BufferView view;
    view.plan_index = plan_index;
    view.category = entry.category;
    view.ownership = entry.ownership;
    view.layer = entry.layer;
    view.host = record->host_ptr;
    view.device = record->device_ptr;
    view.bytes = entry.bytes;
    view.alignment = alignment;
    view.device_index = owner.facts.compute_device;
    view.mapped = record->kind == Dflash2AllocKind::HostMapped;
    out = view;
    return true;
}

// The same lookup keyed by plan entry name. The name is resolved against the caller's plan and
// then runs every check the index form runs, so a name can only ever reach the entry the index
// form would accept, and a plan whose entries changed is refused by that form either way.
inline bool dflash2_buffer_view_by_name(const Dflash2BufferViewFacts& facts,
                                       const Dflash2BufferPlan& plan,
                                       const Dflash2BufferOwner& owner,
                                       const Dflash2AllocAdapter& adapter, const std::string& name,
                                       Dflash2BufferView& out, std::string& err) {
    err.clear();
    if (name.empty()) return dflash2_buffer_view_detail::reject(err, "no entry name was given");
    for (size_t i = 0; i < plan.entries.size(); ++i) {
        if (plan.entries[i].name != name) continue;
        return dflash2_buffer_view_at_index(facts, plan, owner, adapter, i, out, err);
    }
    return dflash2_buffer_view_detail::reject(err, "the plan has no entry named " + name);
}

} // namespace strata::nemochonk