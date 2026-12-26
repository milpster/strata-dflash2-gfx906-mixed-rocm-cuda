// engine/include/strata/nemochonk/nc_dflash2_alloc_adapter.hpp
//
// Minimal real CUDA/HIP allocator adapter for the approved DFlash2 buffer owner in
// nc_dflash2_buffer_owner.hpp. It is the smallest thing that can answer
// Dflash2AllocationHooks on a real runtime, and it stays host-testable: the runtime
// calls arrive through Dflash2AllocOps, which the tests replace with a double and
// which has one ready-made implementation below when a device compiler is present.
//
// What this is not: not an allocator manager, not a pool, not a cache, and not a
// second owner. The owner remains the only record of what is owned. This adapter
// holds exactly one record per draft allocation of the plan, calls the runtime only
// from its three hook functions, and frees only what the owner asks it to free.
//
// Dispatch is decided once, at init, from the plan's ownership field:
//   DraftDevice      -> ops.alloc_device      (cudaMalloc)
//   DraftHostMapped  -> ops.alloc_host_mapped (cudaHostAlloc(mapped)) plus
//                       ops.mapped_device_ptr (cudaHostGetDevicePointer)
//   TargetTapRing    -> nothing; the target owns it and the owner never allocates it
// The decision is never taken from alignment or category. The published plan gives
// host-mapped entries 4-byte alignment and device entries 256-byte alignment, and a
// category such as HostState says what a buffer is for, not where it lives.
//
// Plan parity. The snapshot is only ever taken from a plan the owner would also accept,
// and the parts of that agreement this header can check are checked: exactly one borrowed
// tap ring (the owner refuses any other count, so a plan without one can never be run),
// at least one draft-owned entry, and a per-ownership byte total that agrees with the
// plan's own draft_owned_device_bytes and draft_owned_host_bytes. A snapshot that
// disagreed with the plan would hand out sizes the owner never validated.
//
// Ordering. The owner acquires in plan order, skipping the borrowed tap ring, and it
// only calls acquire when it owns nothing (no owned bytes, no pending frees). The
// adapter therefore takes one immutable snapshot of the draft entries in that same
// order and hands them out through a cursor. Rollback and retry do not disturb the
// cursor: when nothing is bound any more, the next acquire starts a new pass at the
// first entry and turns every released record back into available storage. A record
// that reached an unresolved free or became an orphan is never turned back, and while
// one of those exists no further allocation is made at all.
//
// Free outcomes. The owner needs to know which side of a free happened, so the answer
// here is only ever what the runtime established:
//   Freed    the runtime reported success, or an earlier call already established that
//            this pointer was freed;
//   Unknown  a free was attempted and did not report success. That includes every
//            driver error: a failed cudaFree/cudaFreeHost says the call did not
//            succeed, not that the allocation survived, and an error reported by a
//            free can belong to an earlier asynchronous operation.
//   NotFreed only when no free call was made at all, so nothing was freed and a retry
//            changes nothing.
// The adapter hook never answers NotFreed for a tracked pointer. The bundled runtime free
// calls answer NotFreed for exactly one case, an offered null pointer, which is the one case
// where no free call was made; every driver error is Unknown. A runtime that could prove a
// real allocation survived could answer NotFreed and would then re-enable the owner's retry
// path, and this one cannot.
//
// Runtime error state. Nothing in the bundled runtime calls clears the runtime's sticky
// error state: no cudaGetLastError, in allocation, release, synchronization or the device
// query. Clearing it would erase the record of what a failed call reported while saying
// nothing about the allocation, and the next caller would read a clean state that does not
// describe the box. A failure is reported through the outcome, the numeric code and this
// adapter's error fields, and the runtime's own record stays as the runtime left it.
//
// A NotFreed answer changes nothing about the record. The pointer is still held, so the
// record stays live with its size and its device-visible pointer intact, and it keeps being
// compared against every new allocation exactly like any other live record. Dropping the
// device pointer there would take the still-held buffer out of that comparison while leaving
// the allocation alive, which is the one way a live buffer could be overlapped without anyone
// noticing.
//
// Synchronization. The release hook does not synchronize anything: it frees, and it reports
// what the runtime said. The owner calls its synchronize hook first, so an owner-driven release
// is safe by construction. A caller that calls this hook directly takes over that obligation
// and must establish that every stream that touched the allocation is done before it does, or
// it hands the runtime a free while the device may still be reading. Nothing in the hook can
// check that for the caller, and nothing here pretends to.
//
// Identity. A pointer is freed only through the record that currently owns it. The lookup
// walks one order and stops at the first class that claims the pointer:
//   1. a live record. It is freed exactly once. More than one live claimant is a bookkeeping
//      break: the answer is Unknown, no runtime call is made, and both records stay live, so the
//      break is reported on every attempt instead of being papered over by freeing one of two
//      allocations that may be the same pointer. There is no repair path, and picking a winner
//      would be the double free this contract exists to prevent.
//   2. a record whose free is unresolved, or an orphan. The fate of that pointer is not
//      established, so nothing is freed, nothing is retried, and the answer is Unknown.
//   3. a released record that remembers the pointer. Its free was already established, so the
//      answer is Freed and the runtime is not called again.
// A parked record outranks a released one deliberately. Answering "already freed" for a
// pointer whose fate nobody established would erase the only record of it, and the caller
// would lose the one allocation it still has to account for. A released record's remembered
// pointer is cleared when the record goes back to being available storage for a new pass, so
// a pointer from an earlier pass cannot answer for a later allocation that reuses the address.
//
// No recovery API. This header offers no way to resolve, retract, re-arm or reconcile a
// parked record. A fate that cannot be established cannot be asserted from inside the
// adapter, and a second guess would be the double free this contract exists to prevent. An
// unresolved free or an orphan is therefore terminal: it keeps its pointer, its size and the
// last error, it is counted by the accessors at the bottom, it is refused by acquire for the
// rest of the adapter's life, and it is never retried.
//
// A fate recorded against the owner's own records does not reach this adapter and cannot be
// made to: the owner has its own bookkeeping, this record here stays parked, and the adapter
// keeps refusing to allocate for the rest of its life. That asymmetry is deliberate - this
// adapter is not a second opinion on a free, and it will not free something because another
// object decided it was gone.
//
// The integration contract is the three hooks, the accessors and the error code, nothing
// else. The owner has its own record of what it owns and its own way of asking about it; the
// adapter neither reads nor advances that record, and the tests drive the owner only through
// acquire, release and synchronize. When a free's fate is unknown the pair is in a terminal
// state by design: the owner refuses further work, the adapter refuses acquire, nothing is
// retried. A process that cannot establish the fate reports the retained pointer, its size
// and the last error and stops using the pair. That is the safe resting state, not a bug to
// paper over, and there is no other exit.

// Bookkeeping is allocation-free after init. The record table and the stream list are
// built once, sized once, and never grown, pushed to or reallocated, so a release path
// cannot fail for lack of memory and cannot lose a record to an exception while
// freeing. The error fields are scalars and a small enum, never a string, for the same
// reason. That is why the record table is one entry per plan entry: the owner never
// holds two allocations from the same entry at once, so the table can never overflow.
//
// Overlap of device-visible ranges. The owner compares the pointers it was given, which
// for a mapped entry is the host pointer; the device alias is not part of that comparison.
// This adapter therefore compares the device-visible extent of every new allocation against
// every live one, using the alias for a mapped entry and the allocation itself for a device
// entry, and refuses on a numerical overlap. It asserts nothing about unified addressing:
// two address spaces can be numerically disjoint while nothing about them is known, so an
// overlap is treated as a refusal and a non-overlap is not claimed to prove that the two
// ranges are different memory. Refusing costs one failed allocation; accepting a collision
// would let the draft write over another buffer.
//
// Device and stream lifetime:
//   - The adapter never binds a device and never creates or destroys a stream. Which device
//     cudaMalloc targets is whatever the calling thread has current; a thread with another
//     device current would allocate the draft buffers somewhere the target cannot see. The
//     caller must keep expected_device current on every thread that calls the hooks. When
//     ops.current_device is supplied the adapter checks it before each allocation and
//     refuses on a mismatch; without that op the obligation is the caller's alone.
//   - Streams are raw handles held for the adapter's whole life. They must stay valid and
//     must not be destroyed, replaced or re-created while the adapter is initialised,
//     because synchronize() would then wait on a handle that no longer means what it did.
//   - synchronize() is a stream barrier and nothing else. It does not flush or invalidate
//     mapped host memory: that discipline stays with the caller, exactly as
//     nc_dflash2_buffers.hpp states.
//
// Lifetime and use:
//   - The adapter must outlive every owner whose hooks came from it, and it must not
//     move: the hooks carry its address, so a moved adapter would leave the owner
//     calling a moved-from object. Copy and move are therefore deleted, and there is
//     no assignment of either kind. It is one adapter per owner.
//   - Init is build-aside-then-install, so a refused init leaves the adapter unchanged
//     and allocates nothing, and it refuses an adapter that still holds a live,
//     unresolved or orphan record instead of overwriting the only record of it. A refusal
//     returns its reason in the caller's string and writes nothing at all: ops, records,
//     streams, expected_device and the diagnostic error fields keep the values and the
//     meaning they had, so a refusal cannot erase the record of what the adapter is holding.
//   - Destroying an adapter is not a free. The type has no destructor logic: a live,
//     unresolved or orphan record is a fact the caller has to report and act on, and
//     silently freeing on destruction would report a release the owner never made.
//   - Hooks built by dflash2_alloc_adapter_hooks() are the only way in. Calling the
//     hook functions directly is supported for tests and is what the owner does.
//
// Limits, stated rather than papered over:
//   - Over-alignment is verified, not manufactured. The runtime documents at least
//     256-byte alignment for cudaMalloc and at least page alignment for cudaHostAlloc, which
//     covers every alignment the plan asks for (256 device, 4 host); that is a documented
//     guarantee, not a measurement (nothing here was run on a device). An entry asking for
//     more than the runtime delivered is refused and the allocation is freed again rather
//     than padded inside a bigger block.
//   - Mapped-memory coherence is asked for and reported, never proven. The bundled runtime ops
//     request coherent mapped host memory wherever the build can name coherent memory, retry
//     once as plain mapped memory when that request fails, and record whether each buffer
//     established coherence. Read the answer exactly this way: FALSE MEANS THE ADAPTER DID NOT
//     ESTABLISH COHERENCE. It does not mean the memory is provably incoherent. A runtime or shim
//     may make a mapped allocation coherent on its own, and this adapter can neither see that nor
//     claim it. The retry is allocation resilience and nothing more; deciding that a buffer whose
//     coherence was not established is good enough belongs to the owner or the caller, and
//     nothing here refuses a plan over it.
//   - The answer is per buffer, because a plan carries several mapped entries (the real plan has
//     three: ids, seq and probs). An aggregate is offered as well, true only when every live
//     mapped record established coherence, and it is the answer to trust before using the set: a
//     single buffer that fell back makes the set unsafe, and no later allocation can hide it.
//   - This adapter only guarantees that the device alias came from the runtime's own
//     mapped-pointer call.
//   - An orphan is adapter-only: the owner has no slot for it, so it is visible only through
//     this adapter's accessors, never in the owner's slot table.
//   - Nothing here proves a free at the driver or kernel level. The outcome is the runtime's
//     reported result and nothing more.
#pragma once

#if defined(__CUDACC__) || defined(__HIPCC__)
#include <cuda_runtime.h>
#define STRATA_NC_DFLASH2_ALLOC_RUNTIME 1
// Coherent mapped host memory is a HIP notion. Testing the flag name keeps this true on the
// plain CUDA toolkit, where the name does not exist, without naming HIP anywhere in the policy.
#ifdef hipHostMallocCoherent
#define STRATA_NC_DFLASH2_HOST_MAPPED_COHERENT 1
#endif
#endif

#include "strata/nemochonk/nc_dflash2_buffer_owner.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace strata::nemochonk {

// Where an entry's storage comes from. Fixed when the snapshot is taken.
enum class Dflash2AllocKind : uint8_t {
    Device = 0,
    HostMapped,
};

// What the adapter knows about one planned allocation. Pending and Released are the only
// two states a record returns to; Unresolved and Orphan are terminal and are never changed
// again by this adapter.
enum class Dflash2AllocRecordState : uint8_t {
    // Nothing is allocated for this entry in the current pass.
    Pending = 0,
    // Allocated and handed to the owner.
    Live,
    // Freed, and the free was established as having happened.
    Released,
    // A free was attempted and its outcome is not established. Parked: never freed,
    // never retried, and never turned back into available storage.
    Unresolved,
    // Allocated but never handed to the owner, and freeing it was not established as
    // having happened. Nothing in the tree owns this pointer, so it is retained and
    // reported rather than forgotten.
    Orphan,
};

enum class Dflash2AllocError : uint8_t {
    None = 0,
    NotInitialised,
    OrphanRetained,
    UnresolvedRetained,
    SlotNotPending,
    EntryMismatch,
    AllocationFailed,
    MisalignedAllocation,
    MisalignedAllocationKept,
    AliasLookupFailed,
    AliasLookupFailedKept,
    AddressRangeOverlap,
    AddressRangeOverlapKept,
    DeviceMismatch,
    PointerNotTracked,
    AmbiguousPointer,
    NullPointer,
    RecordNotLive,
    FreeNotEstablished,
    FreeOutcomeUnknown,
    StreamSyncFailed,
    NoConsumingStreamConfigured,
};

struct Dflash2AllocRecord {
    std::string name;
    Dflash2AllocKind kind = Dflash2AllocKind::Device;
    uint64_t bytes = 0;
    uint64_t alignment = 0;
    // The allocation's identity while it is live, unresolved or an orphan: for a mapped
    // entry the host pointer, because that is what the runtime allocates and frees.
    void* host_ptr = nullptr;
    // The device-visible pointer while the record is live: the allocation itself for a
    // device entry, the runtime's mapped alias for a mapped entry. Never assumed equal to
    // host_ptr, and cleared as soon as the record stops being live.
    void* device_ptr = nullptr;
    // The pointer this record's free was already established for, and only for the current
    // pass. It answers a repeated release last: a live record first, then a parked one, and
    // only then this. Cleared when the record goes back to being available storage.
    void* last_released_ptr = nullptr;
    Dflash2AllocRecordState state = Dflash2AllocRecordState::Pending;
    // Why an orphan is retained: the outcome of the cleanup attempt that did not
    // establish a free.
    Dflash2FreeOutcome orphan_outcome = Dflash2FreeOutcome::Unknown;
    // Whether this record's own allocation is held as coherent mapped memory, established when
    // it was acquired. Per record, not per adapter: a real plan carries several mapped entries
    // (ids, seq, probs), and a later allocation must never overwrite what an earlier one
    // established, which would hide a buffer obtained through the plain fallback. False means
    // coherence was not established here, never that the memory is provably incoherent.
    bool coherent_established = false;
};

// The runtime seam. Every call reports what the runtime established and nothing else.
//
// alloc_*   return an allocation of at least bytes, or nullptr when nothing was
//           allocated. *runtime_code may carry the runtime's numeric status.
// free_*    return Freed only on a reported success, Unknown on any error or on any
//           outcome that is not established, and NotFreed only when no free was made.
//           A free must not clear the runtime's error state to look cleaner: a cleared
//           error says nothing about the allocation.
// mapped_device_ptr resolves the device-visible alias of a mapped host allocation and
//           returns false when it cannot be established.
// sync_stream returns true once every access already issued on that stream completed.
// current_device is optional. When supplied, the adapter compares it with the device the
//           plan expects before every allocation and refuses on a mismatch.
struct Dflash2AllocOps {
    void* (*alloc_device)(void* ctx, uint64_t bytes, int64_t* runtime_code) = nullptr;
    void* (*alloc_host_mapped)(void* ctx, uint64_t bytes, int64_t* runtime_code) = nullptr;
    bool (*mapped_device_ptr)(void* ctx, void* host_ptr, void** device_ptr) = nullptr;
    Dflash2FreeOutcome (*free_device)(void* ctx, void* ptr, uint64_t bytes,
                                      int64_t* runtime_code) = nullptr;
    Dflash2FreeOutcome (*free_host)(void* ctx, void* ptr, uint64_t bytes,
                                    int64_t* runtime_code) = nullptr;
    bool (*sync_stream)(void* ctx, void* stream) = nullptr;
    int (*current_device)(void* ctx, int64_t* runtime_code) = nullptr;
    void* ctx = nullptr;
    // Optional, and appended so every existing field keeps its position: reports whether the
    // mapped host allocation this table most recently made is held as coherent memory. It is a
    // report about that one allocation, not a promise about the plan, and the adapter records
    // it per buffer at the moment the buffer is made.
    //
    // FALSE MEANS COHERENCE WAS NOT ESTABLISHED, not that the memory is provably incoherent: a
    // runtime or shim may make a mapped allocation coherent on its own and this call cannot see
    // that. With several mapped entries (ids, seq, probs) the per-buffer answers differ, which is
    // why the adapter keeps one per Dflash2AllocRecord and offers an aggregate over all live
    // mapped records; a single flag here can never describe a whole plan.
    //
    // The answer is only valid immediately after this table's own allocation call on the same
    // thread; it is a hand-off, not a durable record. A table that makes no mapped allocation may
    // leave it null, and the adapter then records that coherence was not established.
    bool (*host_mapped_coherent)(void* ctx) = nullptr;
};

// Mapped host allocation policy, kept in one place.
//
// The flags here are the adapter's own bits, not a runtime's, so this part of the header needs
// no device header at all and the tests drive every branch on the host.
//
// Policy. A mapped host allocation asks for coherence whenever the build can name coherent
// memory, which on a HIP build means hipHostMallocCoherent exists. A coherent request that
// fails is retried once as a plain mapped allocation, and the retry is reported as not
// coherent. That retry is allocation resilience and nothing more: it is not proof of
// coherence, and memory obtained through the fallback is usable only where the caller already
// tolerates a mapped buffer that is not coherent. On a build without coherent memory (plain
// CUDA) the request is the plain mapped flag and there is no second attempt, because there is
// nothing to fall back from.
namespace dflash2_host_mapped {

inline constexpr uint32_t flag_mapped = 1u << 0;
inline constexpr uint32_t flag_coherent = 1u << 1;

#if defined(STRATA_NC_DFLASH2_HOST_MAPPED_COHERENT)
inline constexpr bool coherent_available = true;
#else
inline constexpr bool coherent_available = false;
#endif

// The one shared flag builder. The mapped bit is always asked for. Coherent is added only when
// the caller wants it and this build can express it, so a build without coherent memory can
// never be handed a request that claims coherence it cannot deliver.
inline constexpr uint32_t host_mapped_flags(bool want_coherent, bool can_be_coherent) noexcept {
    return flag_mapped | ((want_coherent && can_be_coherent) ? flag_coherent : 0u);
}

inline constexpr uint32_t host_mapped_flags(bool want_coherent) noexcept {
    return host_mapped_flags(want_coherent, coherent_available);
}

inline constexpr uint32_t host_mapped_flags() noexcept {
    return host_mapped_flags(coherent_available, coherent_available);
}

// What the single retry asks for after a coherent request failed.
inline constexpr uint32_t fallback_flags() noexcept { return flag_mapped; }

inline constexpr bool is_coherent(uint32_t flags) noexcept {
    return (flags & flag_coherent) != 0u;
}

// What this build can ask for, for a caller that wants the answer before it allocates.
struct Capability {
    bool mapped = true;
    bool coherent_available = dflash2_host_mapped::coherent_available;
    uint32_t request_flags = dflash2_host_mapped::host_mapped_flags();
    uint32_t fallback_flags = dflash2_host_mapped::fallback_flags();
};

// One mapped host allocation and what the attempts established. coherent_established says the
// allocation that is actually held came from a coherent request; it is false both when the
// request was not coherent and when a coherent request failed and the fallback succeeded.
struct Outcome {
    void* host_ptr = nullptr;
    uint32_t flags = 0;
    int64_t runtime_code = 0;
    int attempts = 0;
    bool coherent_requested = false;
    bool coherent_established = false;
};

// The seam the tests replace: one runtime allocation call, handed the adapter's own flags.
using AllocFn = void* (*)(void* ctx, uint64_t bytes, uint32_t flags, int64_t* runtime_code);

// One mapped host allocation for an explicit request, so the retry is a pure state machine over
// the flags asked for: coherent first when the request is coherent, plain mapped once after it
// fails, and never a second attempt when there was no coherent request to fall back from. The
// answer says what was obtained, so a plain allocation is never reported as coherent.
inline Outcome allocate(AllocFn fn, void* ctx, uint64_t bytes, uint32_t request) noexcept {
    Outcome o;
    if (fn == nullptr) {
        o.runtime_code = -1;
        return o;
    }
    o.coherent_requested = is_coherent(request);
    o.flags = request;
    o.attempts = 1;
    int64_t code = 0;
    void* p = fn(ctx, bytes, o.flags, &code);
    o.runtime_code = code;
    if (p != nullptr) {
        o.host_ptr = p;
        o.coherent_established = o.coherent_requested;
        return o;
    }
    if (!o.coherent_requested) return o;
    o.flags = fallback_flags();
    o.attempts = 2;
    code = 0;
    p = fn(ctx, bytes, o.flags, &code);
    o.runtime_code = code;
    o.host_ptr = p;
    o.coherent_established = false;
    return o;
}

// The entry the runtime uses: the request this build can actually honour, so no allocation can
// ever be reported coherent on a build that cannot ask for coherence.
inline Outcome allocate(AllocFn fn, void* ctx, uint64_t bytes) noexcept {
    return allocate(fn, ctx, bytes, host_mapped_flags());
}

#if defined(STRATA_NC_DFLASH2_ALLOC_RUNTIME)
// The adapter's own bits in the runtime's own flag values. Coherent is only ever named where
// the build defines it, so this stays compilable on plain CUDA.
inline unsigned int runtime_flags(uint32_t flags) noexcept {
    unsigned int out = 0;
    if ((flags & flag_mapped) != 0u) out |= cudaHostAllocMapped;
#if defined(STRATA_NC_DFLASH2_HOST_MAPPED_COHERENT)
    if ((flags & flag_coherent) != 0u) out |= hipHostMallocCoherent;
#endif
    return out;
}
#endif

} // namespace dflash2_host_mapped

// The canonical free outcome policy, in one host-testable place. The runtime free calls take
// their answer from here, so the rule the tests check is the rule the engine runs.
//
//   an offered null pointer   NotFreed. No free call was made, so nothing was freed and a
//                             retry changes nothing.
//   the runtime reported ok   Freed.
//   anything else             Unknown. A failed call says the free did not succeed, not that
//                             the allocation survived, and an error reported by a free can
//                             belong to an earlier asynchronous operation.
// Nothing here clears the runtime's sticky error state, and neither does any caller.
namespace dflash2_free_policy {

inline Dflash2FreeOutcome from_result(void* ptr, bool runtime_success) noexcept {
    if (ptr == nullptr) return Dflash2FreeOutcome::NotFreed;
    return runtime_success ? Dflash2FreeOutcome::Freed : Dflash2FreeOutcome::Unknown;
}

} // namespace dflash2_free_policy

struct Dflash2AllocAdapter {
    Dflash2AllocAdapter() = default;
    // The hooks carry this object's address, so a copy or a move would leave an owner
    // calling a different object, and a moved-from adapter still owns nothing. One
    // adapter serves one owner at a fixed address.
    Dflash2AllocAdapter(const Dflash2AllocAdapter&) = delete;
    Dflash2AllocAdapter& operator=(const Dflash2AllocAdapter&) = delete;
    Dflash2AllocAdapter(Dflash2AllocAdapter&&) = delete;
    Dflash2AllocAdapter& operator=(Dflash2AllocAdapter&&) = delete;

    Dflash2AllocOps ops;
    // One record per draft entry, in plan order, sized at init and never resized.
    std::vector<Dflash2AllocRecord> records;
    // Every stream declared to consume these buffers, in declaration order.
    std::vector<void*> streams;
    // Next record the current pass will hand out.
    size_t next_index = 0;
    // Whether the snapshot contains a mapped entry. A device-only plan does not require
    // the mapped calls, and requiring them would refuse a usable ops table.
    bool needs_mapped = false;
    // The device the plan expects the calling thread to have current. -1 disables the
    // check, which is only honest when the caller verifies it itself.
    int expected_device = -1;
    // Diagnostics for the last failure. Scalars, because the failure paths must not
    // allocate.
    Dflash2AllocError error = Dflash2AllocError::None;
    size_t error_index = static_cast<size_t>(-1);
    int64_t error_runtime_code = 0;
};

namespace dflash2_alloc_detail {

inline constexpr size_t alloc_no_index = static_cast<size_t>(-1);



// True only for an ops table that can serve this snapshot. A device-only plan with a
// device-only table is usable; the mapped calls are required exactly when the snapshot has
// a mapped entry.
inline bool ready(const Dflash2AllocAdapter& a) noexcept {
    if (a.records.empty()) return false;
    if (a.ops.alloc_device == nullptr || a.ops.free_device == nullptr ||
        a.ops.sync_stream == nullptr)
        return false;
    if (!a.needs_mapped) return true;
    return a.ops.alloc_host_mapped != nullptr && a.ops.mapped_device_ptr != nullptr &&
           a.ops.free_host != nullptr;
}

inline void note(Dflash2AllocAdapter& a, Dflash2AllocError code, size_t index,
                 int64_t runtime_code) noexcept {
    a.error = code;
    a.error_index = index;
    a.error_runtime_code = runtime_code;
}

inline bool is_pow2(uint64_t v) noexcept { return v != 0 && (v & (v - 1)) == 0; }

// A live, unresolved or orphan record is an allocation that exists right now. Overwriting
// the table would lose the only record of it.
inline bool holds_records(const Dflash2AllocAdapter& a) noexcept {
    for (const Dflash2AllocRecord& r : a.records) {
        if (r.state == Dflash2AllocRecordState::Live ||
            r.state == Dflash2AllocRecordState::Unresolved ||
            r.state == Dflash2AllocRecordState::Orphan)
            return true;
    }
    return false;
}

inline std::string record_name(const Dflash2AllocAdapter& a, size_t index) {
    if (index < a.records.size()) return a.records[index].name;
    return "record " + std::to_string(index);
}

inline Dflash2FreeOutcome free_record(Dflash2AllocAdapter& a, Dflash2AllocRecord& r, void* ptr,
                                      uint64_t bytes, int64_t* runtime_code) noexcept {
    if (r.kind == Dflash2AllocKind::Device) {
        if (a.ops.free_device == nullptr) return Dflash2FreeOutcome::NotFreed;
        return a.ops.free_device(a.ops.ctx, ptr, bytes, runtime_code);
    }
    if (a.ops.free_host == nullptr) return Dflash2FreeOutcome::NotFreed;
    return a.ops.free_host(a.ops.ctx, ptr, bytes, runtime_code);
}

inline void* alloc_record(Dflash2AllocAdapter& a, const Dflash2AllocRecord& r, uint64_t bytes,
                          int64_t* runtime_code) noexcept {
    if (r.kind == Dflash2AllocKind::Device) {
        if (a.ops.alloc_device == nullptr) return nullptr;
        return a.ops.alloc_device(a.ops.ctx, bytes, runtime_code);
    }
    if (a.ops.alloc_host_mapped == nullptr) return nullptr;
    return a.ops.alloc_host_mapped(a.ops.ctx, bytes, runtime_code);
}

// Frees an allocation that is not going to be handed to the owner. A freed one leaves the
// record available for the next pass; anything else is retained as an orphan, because
// nothing else in the tree knows that pointer.
inline void discard_unusable(Dflash2AllocAdapter& a, Dflash2AllocRecord& r, size_t index,
                             void* ptr, uint64_t bytes, Dflash2AllocError freed_code,
                             Dflash2AllocError kept_code, int64_t runtime_code) noexcept {
    int64_t free_code = 0;
    const Dflash2FreeOutcome outcome = free_record(a, r, ptr, bytes, &free_code);
    if (outcome == Dflash2FreeOutcome::Freed) {
        r.host_ptr = nullptr;
        r.device_ptr = nullptr;
        r.last_released_ptr = ptr;
        note(a, freed_code, index, runtime_code);
        return;
    }
    r.host_ptr = ptr;
    r.device_ptr = nullptr;
    r.state = Dflash2AllocRecordState::Orphan;
    r.orphan_outcome = outcome;
    note(a, kept_code, index, runtime_code);
}

// The device-visible extent of a live record, or nothing when it has none.
inline bool device_extent(const Dflash2AllocRecord& r, uintptr_t& start,
                          uint64_t& bytes) noexcept {
    if (r.state != Dflash2AllocRecordState::Live || r.device_ptr == nullptr) return false;
    start = reinterpret_cast<uintptr_t>(r.device_ptr);
    bytes = r.bytes;
    return true;
}

// True when the device-visible extent of the candidate touches a live record's. Numerical
// only: no unified-addressing assumption is made, and a hit is a refusal.
inline bool device_extent_overlaps(const Dflash2AllocAdapter& a, const void* candidate,
                                   uint64_t bytes) noexcept {
    const uintptr_t start = reinterpret_cast<uintptr_t>(candidate);
    for (const Dflash2AllocRecord& r : a.records) {
        uintptr_t other_start = 0;
        uint64_t other_bytes = 0;
        if (!device_extent(r, other_start, other_bytes)) continue;
        if (dflash2_buffer_detail::ranges_overlap(start, bytes, other_start, other_bytes))
            return true;
    }
    return false;
}

} // namespace dflash2_alloc_detail

// Takes the plan's draft entries as an immutable snapshot and installs it together with
// the ops, the device the plan expects and the declared consuming streams. Allocates
// nothing from the runtime.
//
// Refused, with err set and the adapter untouched: an adapter that still holds a live,
// unresolved or orphan record; a plan with no draft entry, an unknown ownership, a
// duplicate name, an empty name or a size or alignment the snapshot cannot use; a plan
// whose tap ring count is not exactly one or whose ownership byte totals do not match its
// entries (the owner refuses both, so the snapshot would describe something the owner never
// runs); an ops table missing a call this plan needs; a negative expected device; and an
// empty consuming-stream list, because a release that cannot prove quiescence must not
// free.
inline bool dflash2_alloc_adapter_init(Dflash2AllocAdapter& a, const Dflash2BufferPlan& plan,
                                       const Dflash2AllocOps& ops, int expected_device,
                                       void* const* streams, size_t stream_count,
                                       std::string& err) {
    using namespace dflash2_alloc_detail;
    const auto fail = [&err](const std::string& what) {
        err = "alloc adapter: " + what;
        return false;
    };
    err.clear();
    if (holds_records(a)) {
        size_t live = 0;
        for (const Dflash2AllocRecord& r : a.records) {
            if (r.state == Dflash2AllocRecordState::Live) ++live;
        }
        return fail("this adapter still holds allocations (" + std::to_string(live) +
                    " live); release them first");
    }
    if (stream_count == 0)
        return fail("at least one consuming stream must be declared, or a release cannot "
                    "establish that the device is done with the buffers");
    if (streams == nullptr) return fail("the declared stream list is missing");
    if (expected_device < 0)
        return fail("the plan's device is required, or the allocation cannot be tied to the "
                    "device the owner validated");
    if (plan.entries.empty()) return fail("the plan has no entries");

    std::vector<Dflash2AllocRecord> built;
    size_t tap_rings = 0;
    bool needs_mapped = false;
    uint64_t device_bytes = 0;
    uint64_t host_bytes = 0;
    for (const Dflash2BufferEntry& e : plan.entries) {
        if (e.ownership == Dflash2BufferOwnership::TargetTapRing) {
            ++tap_rings;
            continue;
        }
        Dflash2AllocRecord r;
        r.name = e.name;
        if (r.name.empty()) return fail("a plan entry has no name");
        for (const Dflash2AllocRecord& other : built) {
            if (other.name == r.name)
                return fail("duplicate plan entry name " + r.name);
        }
        if (e.ownership == Dflash2BufferOwnership::DraftDevice) {
            r.kind = Dflash2AllocKind::Device;
            device_bytes += e.bytes;
        } else if (e.ownership == Dflash2BufferOwnership::DraftHostMapped) {
            r.kind = Dflash2AllocKind::HostMapped;
            needs_mapped = true;
            host_bytes += e.bytes;
        } else {
            return fail("plan entry " + r.name + " has an ownership this adapter does not "
                                                   "allocate");
        }
        if (e.bytes == 0) return fail("plan entry " + r.name + " has an empty size");
        if (!is_pow2(e.allocation_alignment_bytes))
            return fail("plan entry " + r.name + " asks for an alignment that is not a power "
                                                   "of two");
        r.bytes = e.bytes;
        r.alignment = e.allocation_alignment_bytes;
        built.push_back(std::move(r));
    }
    if (tap_rings != 1)
        return fail("the plan must carry exactly one borrowed tap ring (it carries " +
                    std::to_string(tap_rings) + "), which is what the owner requires too");
    if (built.empty()) return fail("the plan carries no draft-owned buffers");
    if (plan.draft_owned_device_bytes != device_bytes)
        return fail("the plan's draft device bytes do not match its entries");
    if (plan.draft_owned_host_bytes != host_bytes)
        return fail("the plan's draft host bytes do not match its entries");

    if (ops.alloc_device == nullptr || ops.free_device == nullptr)
        return fail("the device allocation and free calls are required");
    if (needs_mapped && (ops.alloc_host_mapped == nullptr || ops.free_host == nullptr ||
                         ops.mapped_device_ptr == nullptr))
        return fail("the plan has mapped host entries and their allocation, free and "
                    "device-pointer calls are required");
    if (ops.sync_stream == nullptr) return fail("the stream synchronization call is required");

    // Built aside and installed whole: a rejection above leaves the caller's adapter
    // exactly as it was, and no exception from the copy can leave it half-written.
    Dflash2AllocAdapter next;
    next.ops = ops;
    next.records = std::move(built);
    next.streams.assign(streams, streams + stream_count);
    next.next_index = 0;
    next.needs_mapped = needs_mapped;
    next.expected_device = expected_device;

    a.ops = next.ops;
    a.records = std::move(next.records);
    a.streams = std::move(next.streams);
    a.next_index = 0;
    a.needs_mapped = needs_mapped;
    a.expected_device = expected_device;
    note(a, Dflash2AllocError::None, alloc_no_index, 0);
    return true;
}

// The three hook functions below are the owner's seam. They are noexcept because the
// owner's rollback and release paths are noexcept: a throwing hook would terminate.

inline void* dflash2_alloc_adapter_acquire(void* ctx, uint64_t bytes,
                                           uint64_t alignment) noexcept {
    using namespace dflash2_alloc_detail;
    if (ctx == nullptr) return nullptr;
    Dflash2AllocAdapter& a = *static_cast<Dflash2AllocAdapter*>(ctx);
    if (!ready(a)) {
        note(a, Dflash2AllocError::NotInitialised, alloc_no_index, 0);
        return nullptr;
    }
    // An unresolved free or an orphan means an allocation's fate is not established.
    // Nothing new is allocated until the caller has reported it and dealt with it.
    for (size_t i = 0; i < a.records.size(); ++i) {
        if (a.records[i].state != Dflash2AllocRecordState::Unresolved) continue;
        note(a, Dflash2AllocError::UnresolvedRetained, i, 0);
        return nullptr;
    }
    for (size_t i = 0; i < a.records.size(); ++i) {
        if (a.records[i].state != Dflash2AllocRecordState::Orphan) continue;
        note(a, Dflash2AllocError::OrphanRetained, i, 0);
        return nullptr;
    }

    // The owner only calls acquire when it owns nothing, so a pass with no live record is
    // a new pass: released records become available again and the cursor restarts. A
    // partial pass keeps its cursor, which is what makes the next call the next entry.
    bool any_live = false;
    for (const Dflash2AllocRecord& r : a.records) {
        if (r.state == Dflash2AllocRecordState::Live) any_live = true;
    }
    if (!any_live) {
        for (Dflash2AllocRecord& r : a.records) {
            if (r.state != Dflash2AllocRecordState::Released) continue;
            r.state = Dflash2AllocRecordState::Pending;
            r.host_ptr = nullptr;
            r.device_ptr = nullptr;
            // The remembered pointer belongs to the pass that freed it. Keeping it would
            // let a later allocation at the same address be answered as already freed.
            r.last_released_ptr = nullptr;
            // A recycled record establishes nothing until it is allocated again.
            r.coherent_established = false;
        }
        a.next_index = 0;
    }

    if (a.next_index >= a.records.size()) {
        note(a, Dflash2AllocError::SlotNotPending, alloc_no_index, 0);
        return nullptr;
    }
    Dflash2AllocRecord& r = a.records[a.next_index];
    if (r.state != Dflash2AllocRecordState::Pending) {
        note(a, Dflash2AllocError::SlotNotPending, a.next_index, 0);
        return nullptr;
    }
    // The snapshot is the authority on what this entry needs. A caller asking for
    // anything else is not the owner this snapshot was taken for, so nothing is
    // allocated rather than binding the wrong size.
    if (r.bytes != bytes || r.alignment != alignment) {
        note(a, Dflash2AllocError::EntryMismatch, a.next_index, 0);
        return nullptr;
    }
    // A device the plan does not expect would put the draft buffers somewhere the target
    // cannot see. Checked only when the ops table can answer.
    if (a.ops.current_device != nullptr && a.expected_device >= 0) {
        int64_t device_code = 0;
        const int current = a.ops.current_device(a.ops.ctx, &device_code);
        if (current != a.expected_device) {
            note(a, Dflash2AllocError::DeviceMismatch, a.next_index, device_code);
            return nullptr;
        }
    }

    int64_t runtime_code = 0;
    void* host = alloc_record(a, r, bytes, &runtime_code);
    if (host == nullptr) {
        note(a, Dflash2AllocError::AllocationFailed, a.next_index, runtime_code);
        return nullptr;
    }
    if (reinterpret_cast<uintptr_t>(host) % r.alignment != 0) {
        discard_unusable(a, r, a.next_index, host, bytes,
                         Dflash2AllocError::MisalignedAllocation,
                         Dflash2AllocError::MisalignedAllocationKept, runtime_code);
        return nullptr;
    }
    // A mapped entry is only usable once the device-visible alias is known. Without it the
    // host block cannot be handed out, so it is freed again - and if that free is not
    // established, it is retained as an orphan with its cleanup outcome.
    void* device = host;
    if (r.kind == Dflash2AllocKind::HostMapped) {
        void* alias = nullptr;
        if (a.ops.mapped_device_ptr == nullptr ||
            !a.ops.mapped_device_ptr(a.ops.ctx, host, &alias) || alias == nullptr) {
            discard_unusable(a, r, a.next_index, host, bytes,
                             Dflash2AllocError::AliasLookupFailed,
                             Dflash2AllocError::AliasLookupFailedKept, runtime_code);
            return nullptr;
        }
        device = alias;
    }
    // The owner compares the pointers it was given, which for a mapped entry is the host
    // pointer, so the device-visible extent is compared here instead of being assumed
    // disjoint. A numerical hit is a refusal, never an acceptance.
    if (device_extent_overlaps(a, device, bytes)) {
        discard_unusable(a, r, a.next_index, host, bytes,
                         Dflash2AllocError::AddressRangeOverlap,
                         Dflash2AllocError::AddressRangeOverlapKept, runtime_code);
        return nullptr;
    }

    r.host_ptr = host;
    r.device_ptr = device;
    r.state = Dflash2AllocRecordState::Live;
    r.orphan_outcome = Dflash2FreeOutcome::Unknown;
    // The per-buffer answer, taken from the runtime table at the moment this buffer was made. A
    // device entry is not mapped memory, so coherence does not apply to it and it records
    // nothing; the aggregate only ever looks at mapped records anyway.
    r.coherent_established = r.kind == Dflash2AllocKind::HostMapped &&
                             a.ops.host_mapped_coherent != nullptr &&
                             a.ops.host_mapped_coherent(a.ops.ctx);
    ++a.next_index;
    note(a, Dflash2AllocError::None, alloc_no_index, 0);
    return host;
}

inline Dflash2FreeOutcome dflash2_alloc_adapter_release(void* ctx, void* ptr,
                                                        uint64_t bytes) noexcept {
    using namespace dflash2_alloc_detail;
    if (ctx == nullptr) return Dflash2FreeOutcome::Unknown;
    Dflash2AllocAdapter& a = *static_cast<Dflash2AllocAdapter*>(ctx);
    if (!ready(a)) {
        note(a, Dflash2AllocError::NotInitialised, alloc_no_index, 0);
        return Dflash2FreeOutcome::Unknown;
    }
    if (ptr == nullptr) {
        note(a, Dflash2AllocError::NullPointer, alloc_no_index, 0);
        return Dflash2FreeOutcome::Unknown;
    }
    // A pointer is freed only through the record that owns it right now. Live records are
    // searched first, so a released record left behind at a reused address can never answer
    // for a live allocation.
    size_t live_match = alloc_no_index;
    size_t live_matches = 0;
    for (size_t i = 0; i < a.records.size(); ++i) {
        const Dflash2AllocRecord& rec = a.records[i];
        if (rec.state != Dflash2AllocRecordState::Live || rec.host_ptr != ptr) continue;
        if (live_matches == 0) live_match = i;
        ++live_matches;
    }
    if (live_matches > 1) {
        // Two live records claiming one pointer is a bookkeeping break, and freeing either
        // of them could free the other's allocation. Refuse without calling the runtime.
        note(a, Dflash2AllocError::AmbiguousPointer, live_match, 0);
        return Dflash2FreeOutcome::Unknown;
    }
    if (live_matches == 0) {
        // A parked record outranks a released one. Its pointer is an allocation nobody has
        // accounted for yet, and answering "already freed" here would drop the last record of
        // it. Nothing is freed and nothing is retried.
        for (size_t i = 0; i < a.records.size(); ++i) {
            const Dflash2AllocRecord& rec = a.records[i];
            if (rec.host_ptr != ptr) continue;
            if (rec.state != Dflash2AllocRecordState::Unresolved &&
                rec.state != Dflash2AllocRecordState::Orphan)
                continue;
            note(a, Dflash2AllocError::RecordNotLive, i, 0);
            return Dflash2FreeOutcome::Unknown;
        }
        for (size_t i = 0; i < a.records.size(); ++i) {
            const Dflash2AllocRecord& rec = a.records[i];
            if (rec.last_released_ptr != ptr) continue;
            if (rec.state != Dflash2AllocRecordState::Released) continue;
            // This pointer's free was already established in this pass, so the answer is
            // Freed and the runtime is not called again.
            return Dflash2FreeOutcome::Freed;
        }
        note(a, Dflash2AllocError::PointerNotTracked, alloc_no_index, 0);
        return Dflash2FreeOutcome::Unknown;
    }

    Dflash2AllocRecord& r = a.records[live_match];
    // A size the snapshot does not know is worth reporting, but it does not change the
    // free: the runtime frees by pointer, and the pointer is the one this record owns.
    if (r.bytes != bytes) note(a, Dflash2AllocError::EntryMismatch, live_match, 0);

    int64_t runtime_code = 0;
    const Dflash2FreeOutcome outcome = free_record(a, r, ptr, bytes, &runtime_code);
    if (outcome == Dflash2FreeOutcome::Freed) {
        r.state = Dflash2AllocRecordState::Released;
        r.host_ptr = nullptr;
        r.device_ptr = nullptr;
        r.last_released_ptr = ptr;
        // The buffer is gone, so the coherence it was allocated with is part of history.
        r.coherent_established = false;
        if (a.error == Dflash2AllocError::EntryMismatch) {
            a.error_runtime_code = runtime_code;
        } else {
            note(a, Dflash2AllocError::None, alloc_no_index, runtime_code);
        }
        return outcome;
    }
    if (outcome == Dflash2FreeOutcome::NotFreed) {
        // Established as still held: the record stays live and a retry is a no-op or a
        // real free, never a second free.
        note(a, Dflash2AllocError::FreeNotEstablished, live_match, runtime_code);
        return outcome;
    }
    // Unknown: the slot may or may not be live. It stays in the table, is never retried and
    // blocks every further allocation.
    r.state = Dflash2AllocRecordState::Unresolved;
    r.device_ptr = nullptr;
    note(a, Dflash2AllocError::FreeOutcomeUnknown, live_match, runtime_code);
    return Dflash2FreeOutcome::Unknown;
}

inline bool dflash2_alloc_adapter_synchronize(void* ctx) noexcept {
    using namespace dflash2_alloc_detail;
    if (ctx == nullptr) return false;
    Dflash2AllocAdapter& a = *static_cast<Dflash2AllocAdapter*>(ctx);
    if (!ready(a)) {
        note(a, Dflash2AllocError::NotInitialised, alloc_no_index, 0);
        return false;
    }
    if (a.streams.empty()) {
        note(a, Dflash2AllocError::NoConsumingStreamConfigured, alloc_no_index, 0);
        return false;
    }
    // Every declared stream, in declaration order, and the first failure stops the pass:
    // a release must free nothing unless every one of them is known to be done.
    for (size_t i = 0; i < a.streams.size(); ++i) {
        if (a.ops.sync_stream(a.ops.ctx, a.streams[i])) continue;
        note(a, Dflash2AllocError::StreamSyncFailed, i, 0);
        return false;
    }
    note(a, Dflash2AllocError::None, alloc_no_index, 0);
    return true;
}

inline Dflash2AllocationHooks dflash2_alloc_adapter_hooks(Dflash2AllocAdapter& a) {
    Dflash2AllocationHooks h;
    h.acquire = &dflash2_alloc_adapter_acquire;
    h.release = &dflash2_alloc_adapter_release;
    h.synchronize = &dflash2_alloc_adapter_synchronize;
    h.ctx = &a;
    return h;
}

// The record of a live entry, or nullptr. Only a live entry has a usable pointer, so a
// released, unresolved or orphan entry is not handed out by this lookup.
inline const Dflash2AllocRecord* dflash2_alloc_adapter_find(const Dflash2AllocAdapter& a,
                                                            const std::string& name) noexcept {
    for (const Dflash2AllocRecord& r : a.records) {
        if (r.state != Dflash2AllocRecordState::Live) continue;
        if (r.name == name) return &r;
    }
    return nullptr;
}

inline size_t dflash2_alloc_adapter_live_count(const Dflash2AllocAdapter& a) noexcept {
    size_t n = 0;
    for (const Dflash2AllocRecord& r : a.records) {
        if (r.state == Dflash2AllocRecordState::Live) ++n;
    }
    return n;
}

inline uint64_t dflash2_alloc_adapter_live_bytes(const Dflash2AllocAdapter& a) noexcept {
    uint64_t n = 0;
    for (const Dflash2AllocRecord& r : a.records) {
        if (r.state != Dflash2AllocRecordState::Live) continue;
        n += r.bytes;
    }
    return n;
}

// Allocations whose free was never established. Their bytes are never reported as
// released, and their count is what a caller reports instead of forgetting them.
inline size_t dflash2_alloc_adapter_unresolved_count(const Dflash2AllocAdapter& a) noexcept {
    size_t n = 0;
    for (const Dflash2AllocRecord& r : a.records) {
        if (r.state == Dflash2AllocRecordState::Unresolved) ++n;
    }
    return n;
}

inline uint64_t dflash2_alloc_adapter_unresolved_bytes(const Dflash2AllocAdapter& a) noexcept {
    uint64_t n = 0;
    for (const Dflash2AllocRecord& r : a.records) {
        if (r.state != Dflash2AllocRecordState::Unresolved) continue;
        n += r.bytes;
    }
    return n;
}

// Allocations that were made for this plan, never handed to the owner, and not
// established as freed. Nothing in the tree owns them, so they are retained and reported.
inline size_t dflash2_alloc_adapter_orphan_count(const Dflash2AllocAdapter& a) noexcept {
    size_t n = 0;
    for (const Dflash2AllocRecord& r : a.records) {
        if (r.state == Dflash2AllocRecordState::Orphan) ++n;
    }
    return n;
}

inline uint64_t dflash2_alloc_adapter_orphan_bytes(const Dflash2AllocAdapter& a) noexcept {
    uint64_t n = 0;
    for (const Dflash2AllocRecord& r : a.records) {
        if (r.state != Dflash2AllocRecordState::Orphan) continue;
        n += r.bytes;
    }
    return n;
}

// The n-th orphan in plan order, with its pointer, size and cleanup outcome. This is the
// report a caller needs to hand the leak to whoever owns the allocator.
inline const Dflash2AllocRecord* dflash2_alloc_adapter_orphan_at(const Dflash2AllocAdapter& a,
                                                                 size_t n) noexcept {
    for (const Dflash2AllocRecord& r : a.records) {
        if (r.state != Dflash2AllocRecordState::Orphan) continue;
        if (n == 0) return &r;
        --n;
    }
    return nullptr;
}

inline bool dflash2_alloc_adapter_holds_records(const Dflash2AllocAdapter& a) noexcept {
    return dflash2_alloc_detail::holds_records(a);
}

// Whether a live mapped record should be trusted as coherent memory. Per record, because the
// plan holds several mapped buffers and they are allocated separately: one of them coming from
// the plain fallback says nothing about the others, and the others say nothing about it.
inline bool dflash2_alloc_adapter_record_coherent(const Dflash2AllocRecord& r) noexcept {
    if (r.state != Dflash2AllocRecordState::Live) return false;
    if (r.kind != Dflash2AllocKind::HostMapped) return false;
    return r.coherent_established;
}

// The aggregate over the plan's mapped buffers: true only when every live mapped record
// established coherence. A plan with no live mapped record answers true, because there is
// nothing that is not coherent. This is the answer to use before trusting the whole set: a
// single buffer obtained through the plain fallback makes it false, and that buffer cannot be
// hidden by a later allocation that happened to be coherent.
inline bool dflash2_alloc_adapter_all_mapped_coherent(const Dflash2AllocAdapter& a) noexcept {
    for (const Dflash2AllocRecord& r : a.records) {
        if (r.state != Dflash2AllocRecordState::Live) continue;
        if (r.kind != Dflash2AllocKind::HostMapped) continue;
        if (!r.coherent_established) return false;
    }
    return true;
}

// The live mapped records that did not establish coherence, in plan order. This is the list a
// caller reports when the aggregate is false, so the reason is visible rather than inferred.
inline size_t dflash2_alloc_adapter_mapped_not_coherent_count(
    const Dflash2AllocAdapter& a) noexcept {
    size_t n = 0;
    for (const Dflash2AllocRecord& r : a.records) {
        if (r.state != Dflash2AllocRecordState::Live) continue;
        if (r.kind != Dflash2AllocKind::HostMapped) continue;
        if (!r.coherent_established) ++n;
    }
    return n;
}

inline const char* dflash2_alloc_error_text(Dflash2AllocError code) noexcept {
    switch (code) {
    case Dflash2AllocError::None: return "no error";
    case Dflash2AllocError::NotInitialised: return "the adapter is not initialised";
    case Dflash2AllocError::OrphanRetained: return "an unowned allocation from an earlier attempt is retained";
    case Dflash2AllocError::UnresolvedRetained: return "a free outcome is unresolved";
    case Dflash2AllocError::SlotNotPending: return "the entry at the cursor is not available";
    case Dflash2AllocError::EntryMismatch: return "the request disagrees with the plan snapshot";
    case Dflash2AllocError::AllocationFailed: return "the allocation call returned nothing";
    case Dflash2AllocError::MisalignedAllocation: return "the allocation was misaligned and was freed";
    case Dflash2AllocError::MisalignedAllocationKept: return "the allocation was misaligned and its cleanup is not established";
    case Dflash2AllocError::AliasLookupFailed: return "the mapped device pointer was not established and the allocation was freed";
    case Dflash2AllocError::AliasLookupFailedKept: return "the mapped device pointer was not established and its cleanup is not established";
    case Dflash2AllocError::AddressRangeOverlap: return "the device-visible range overlaps a live record and the allocation was freed";
    case Dflash2AllocError::AddressRangeOverlapKept: return "the device-visible range overlaps a live record and its cleanup is not established";
    case Dflash2AllocError::DeviceMismatch: return "the calling thread does not have the plan's device current";
    case Dflash2AllocError::PointerNotTracked: return "the pointer belongs to no live record";
    case Dflash2AllocError::AmbiguousPointer: return "more than one live record claims the pointer";
    case Dflash2AllocError::NullPointer: return "a null pointer was offered for release";
    case Dflash2AllocError::RecordNotLive: return "the record is not in a state that may be freed";
    case Dflash2AllocError::FreeNotEstablished: return "the free did not happen and the record stays live";
    case Dflash2AllocError::FreeOutcomeUnknown: return "the free outcome is not established";
    case Dflash2AllocError::StreamSyncFailed: return "a consuming stream did not synchronize";
    case Dflash2AllocError::NoConsumingStreamConfigured: return "the declared stream list is empty";
    }
    return "unrecognised error code";
}

#if defined(STRATA_NC_DFLASH2_ALLOC_RUNTIME)
namespace dflash2_alloc_runtime {

// What the ops table itself remembers: whether the mapped host allocation it most recently
// handed out is held as coherent memory. This is only the hand-off between one allocation call
// and the adapter that consumes its answer immediately, so it is thread-local: a session
// allocates on the thread that drives it, and a per-thread slot means two threads cannot
// overwrite each other's answer. It is deliberately NOT the record of the plan's mapped
// buffers; that record is per Dflash2AllocRecord, because a plan carries several mapped entries
// (ids, seq, probs) and one shared flag would let a later allocation mask an earlier fallback.
struct MappedState {
    bool coherent_established = false;
};

// Thread-local, so parallel callers each get their own hand-off slot. The ctx is deliberately
// not read: a table's ctx belongs to whatever the caller put in it, and this must not
// reinterpret it. When the engine lane collapses onto this table it can move this state onto
// its own ctx; until then this is where the answer lives.
inline MappedState& state_of() noexcept {
    static thread_local MappedState local;
    return local;
}

// The runtime implementation of the seam. cudaMalloc and cudaHostAlloc are reached through
// the tree's HIP shim on a HIP build, so the same code serves CUDA and ROCm. No call below
// clears the runtime's sticky error state: the outcome and the numeric code carry the report.
inline void* alloc_device(void*, uint64_t bytes, int64_t* runtime_code) noexcept {
    void* ptr = nullptr;
    const cudaError_t e = cudaMalloc(&ptr, static_cast<size_t>(bytes));
    if (runtime_code != nullptr) *runtime_code = static_cast<int64_t>(e);
    if (e != cudaSuccess) return nullptr;
    return ptr;
}

// The one raw mapped allocation call the policy drives, in the adapter's own flag bits.
inline void* raw_host_alloc(void*, uint64_t bytes, uint32_t flags,
                            int64_t* runtime_code) noexcept {
    void* ptr = nullptr;
    const cudaError_t e = cudaHostAlloc(&ptr, static_cast<size_t>(bytes),
                                       dflash2_host_mapped::runtime_flags(flags));
    if (runtime_code != nullptr) *runtime_code = static_cast<int64_t>(e);
    if (e != cudaSuccess) return nullptr;
    return ptr;
}

// Coherent when the build can ask for it, plain mapped once if that request fails, and the
// answer recorded either way.
//
// What the reported answer means, and what it does not. False means coherence was not
// established by this adapter, never that the memory is provably incoherent: a runtime or shim
// may itself make a mapped allocation coherent, and this records only what the adapter asked
// for and obtained.
//
// The fallback's error state, stated plainly because it cannot be hidden. When attempt 1 (the
// coherent request) fails and attempt 2 (plain mapped) succeeds, the returned *runtime_code is
// attempt 2's, which on success is cudaSuccess. The failed coherent attempt has still left the
// runtime's sticky error state set, and by the approved policy nothing here clears it. A caller
// that reads the failure code afterwards (cudaGetLastError, cudaPeekAtLastError) will therefore
// see the coherent attempt's error on a path that in fact succeeded. The adapter reports the
// allocation as obtained and remembers it as not coherent; it does not and must not erase the
// runtime's record of the first attempt. The caller boundary has to tolerate that stale error,
// the same way it has to tolerate every other sticky error the no-sticky-clear policy leaves.
//
// Dflash2AllocOps cannot carry attempts or coherent_requested: its alloc call returns a pointer
// and a code only. That is why the per-buffer answer is kept on Dflash2AllocRecord, which the
// adapter fills from the Outcome, rather than being inferred by the caller from the code.
inline void* alloc_host_mapped(void*, uint64_t bytes, int64_t* runtime_code) noexcept {
    const dflash2_host_mapped::Outcome o =
        dflash2_host_mapped::allocate(&raw_host_alloc, nullptr, bytes);
    state_of().coherent_established = o.coherent_established;
    if (runtime_code != nullptr) *runtime_code = o.runtime_code;
    return o.host_ptr;
}

// The hand-off answer for the allocation just made on this thread, and nothing more. It exists
// because the ops table's allocation call can only return a pointer and a code. A caller that
// needs the per-buffer truth across the plan's several mapped entries reads it from
// Dflash2AllocRecord.coherent_established (per record) or from the adapter's aggregate
// accessor dflash2_alloc_adapter_all_mapped_coherent(), never from here: one flag cannot
// describe three buffers.
inline bool host_mapped_coherent(void*) noexcept {
    return state_of().coherent_established;
}

inline bool mapped_device_ptr(void*, void* host_ptr, void** device_ptr) noexcept {
    if (host_ptr == nullptr || device_ptr == nullptr) return false;
    void* alias = nullptr;
    if (cudaHostGetDevicePointer(&alias, host_ptr, 0) != cudaSuccess) return false;
    if (alias == nullptr) return false;
    *device_ptr = alias;
    return true;
}

// Both frees take their answer from dflash2_free_policy, so the rule the host tests check is
// the rule this code runs: Freed only on cudaSuccess, Unknown for every error, NotFreed only
// when no free call was made. The runtime's sticky error state is never cleared.
inline Dflash2FreeOutcome free_device(void*, void* ptr, uint64_t,
                                      int64_t* runtime_code) noexcept {
    if (ptr == nullptr) return dflash2_free_policy::from_result(ptr, false);
    const cudaError_t e = cudaFree(ptr);
    if (runtime_code != nullptr) *runtime_code = static_cast<int64_t>(e);
    return dflash2_free_policy::from_result(ptr, e == cudaSuccess);
}

inline Dflash2FreeOutcome free_host(void*, void* ptr, uint64_t,
                                    int64_t* runtime_code) noexcept {
    if (ptr == nullptr) return dflash2_free_policy::from_result(ptr, false);
    const cudaError_t e = cudaFreeHost(ptr);
    if (runtime_code != nullptr) *runtime_code = static_cast<int64_t>(e);
    return dflash2_free_policy::from_result(ptr, e == cudaSuccess);
}

inline bool sync_stream(void*, void* stream) noexcept {
    return cudaStreamSynchronize(reinterpret_cast<cudaStream_t>(stream)) == cudaSuccess;
}

// The device the calling thread has current, so the adapter can refuse an allocation that
// would land on a card the plan was not validated for.
inline int current_device(void*, int64_t* runtime_code) noexcept {
    int device = -1;
    const cudaError_t e = cudaGetDevice(&device);
    if (e != cudaSuccess) {
        if (runtime_code != nullptr) *runtime_code = static_cast<int64_t>(e);
        return -1;
    }
    return device;
}

} // namespace dflash2_alloc_runtime

// The one canonical CUDA/HIP ops table, and the only place a real table is built. A stream is
// passed as its handle cast to void*. The engine's own builder in nc_engine.cu still installs
// its seven functions; it delegates here when its lane is free to collapse.
inline Dflash2AllocOps dflash2_runtime_alloc_ops() {
    Dflash2AllocOps o;
    o.alloc_device = &dflash2_alloc_runtime::alloc_device;
    o.alloc_host_mapped = &dflash2_alloc_runtime::alloc_host_mapped;
    o.mapped_device_ptr = &dflash2_alloc_runtime::mapped_device_ptr;
    o.free_device = &dflash2_alloc_runtime::free_device;
    o.free_host = &dflash2_alloc_runtime::free_host;
    o.sync_stream = &dflash2_alloc_runtime::sync_stream;
    o.current_device = &dflash2_alloc_runtime::current_device;
    o.ctx = nullptr;
    o.host_mapped_coherent = &dflash2_alloc_runtime::host_mapped_coherent;
    return o;
}
#endif

} // namespace strata::nemochonk
