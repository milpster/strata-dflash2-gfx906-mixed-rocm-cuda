// include/strata/core/ptr_guard.hpp - opt-in pointer guard for the managed RAM pool.
//
// HOW TO READ A RUN (gfx906/HIP).  Device allocations are named /dev/dri
// mappings in the SAME process address space as the pool, so a device address and
// the pool's 32 GiB VMA cannot overlap.  A pool-range hit is host pool memory.
// The discriminator is the kernel's own line: a TRUE HIT is one where
// pool_base + offset from a guard line EQUALS the "Memory access fault ... on
// address 0x..." value.  A run whose only hits are the known host handoffs and
// which then faults elsewhere while holding those pointers is a carry through
// one of them; a run with no line at the fault address at all rules the guard's
// seams out.  State both readings in the run book rather than assuming either.
//
// DEFAULT OFF.  STRATA_PTR_GUARD unset (or empty/0) makes every entry point a
// cached-boolean test: no allocation, no output, no state change.
//
// Three strengths:
//   * ptr_guard_check          - UNEXPECTED seams (device aliases, plan fields,
//                                lease pointers at a fill/copy).  LOSSLESS: every
//                                hit is printed.  STRATA_PTR_GUARD_ABORT=1 aborts
//                                after the first.
//   * ptr_guard_check_expected - KNOWN-host seams that fire thousands of times
//                                (blob parts, DMA sources, cudaHostRegister).
//                                LOSSLESS, but ABORT never applies.
//   * ptr_guard_check_dedup    - the two HIGH-FREQUENCY expected seams
//                                (pool_store:acquire, pool_adapter:blob_stable).
//                                Prints the FIRST hit of each (where, offset)
//                                pair and counts repeats; an atexit summary
//                                prints "repeated: where=... offset=0x... hits=N".
//                                Deduplication hides no DISTINCT offset; only a
//                                repeated acquire of the same blob is folded.
//                                At 1<<20 distinct offsets new offsets stop
//                                printing and ONE line says the output is a lower
//                                bound.  Never aborts.
//
// Diagnostic only: it never changes a pointer, an error code or a control-flow
// decision other than the opt-in abort on an unexpected seam.

#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::core {

/// Hard ceiling on distinct (where, offset) pairs the dedup seams track.  On
/// reaching it, one line says the output is a lower bound; nothing is dropped
/// silently.
constexpr size_t kDedupDistinctCeiling = size_t{1} << 20;

/// Full lines printed per conversation seam before the lower-bound notice.
constexpr unsigned kConversationPerWhere = 4;

/// True when STRATA_PTR_GUARD is set and non-zero.  Read once per process.
bool ptr_guard_enabled() noexcept;

/// Register the managed pool's host mapping [base, base + bytes).  Called once
/// by PoolExpertStore::open() from the pool's own Pool::base()/capacity(); no
/// second copy of the mapping state is kept.  Safe from any thread; a later
/// call replaces the range.
void ptr_guard_set_pool_range(const void* base, uint64_t bytes) noexcept;

/// Lossless check for seams where a pool pointer is never legitimate.  Prints
/// every in-range hit (where, pointer, offset into the pool, pool size, detail).
/// With STRATA_PTR_GUARD_ABORT=1 each hit also std::abort()s.
void ptr_guard_check(const void* p, const char* where, const char* detail = nullptr);

/// Lossless check for seams where a pool host pointer is EXPECTED (blob
/// handoffs, DMA sources, cudaHostRegister).  Prints every in-range hit; never
/// aborts, whatever STRATA_PTR_GUARD_ABORT says.  Inert when the guard is off.
void ptr_guard_check_expected(const void* p, const char* where, const char* detail = nullptr);

/// Lossless check for a FILL/COPY boundary: same as ptr_guard_check, but the
/// detail is built here as "layer=<l> expert=<e> slot=<s> fill=<how> bytes=<n>"
/// where n is the exact byte count passed to the copy.  Never deduplicated and
/// never capped; ABORT applies (an escaped pool pointer at a fill is unexpected).
void ptr_guard_check_fill(const void* p, const char* where, int64_t layer, int64_t expert,
                          int32_t slot, const char* how, uint64_t bytes);

/// Capped check for the conversation-cache copy seams.  Line form:
/// where=conversation:<site> detail=<role> buf=<name> bytes=<n>, with role src
/// or dst.  At most kConversationPerWhere full lines per where string; further hits
/// are counted and reported once as a LOWER BOUND (an atexit summary adds the
/// exact totals).  Never aborts; inert when the guard is off.
void ptr_guard_check_copy(const void* p, const char* where, const char* role, const char* buf, uint64_t bytes);

/// Deduplicated check for the two high-frequency expected seams.  The first hit
/// of each (where, offset) prints one line (detail is built only then); repeats
/// only increment a counter, with no formatting and no flush.  An atexit summary
/// prints "repeated: where=... offset=0x... hits=N" for every reused offset.
/// Never aborts; inert when the guard is off.
void ptr_guard_check_dedup(const void* p, const char* where, int64_t layer, int64_t expert);

}  // namespace strata::core
