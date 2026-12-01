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
// NO EXPECTED SEAM IS GATED ON POOL MEMBERSHIP.  Every line carries in_pool=0|1;
// a pointer outside the pool prints with pool_base=0x0 offset=0 rather than being
// dropped.  So "no line" always means "this seam was not reached", never "reached
// with a pointer outside the VMA".
//
// DEFAULT OFF.  STRATA_PTR_GUARD unset (or empty/0) makes every entry point a
// cached-boolean test: no allocation, no output, no state change.
//
// Strengths:
//   * ptr_guard_check          - UNEXPECTED seams (device aliases, plan fields,
//                                lease pointers at a fill/copy).  LOSSLESS; only
//                                in-pool hits print.  STRATA_PTR_GUARD_ABORT=1
//                                aborts after the first.
//   * ptr_guard_check_fill     - fill/copy boundaries: lossless, in-pool gated,
//                                detail ends with the copy's exact bytes=<n>.
//                                ABORT applies.
//   * ptr_guard_check_expected - KNOWN-host seams (blob parts, DMA sources,
//                                cudaHostRegister).  LOSSLESS and NOT gated:
//                                every operand prints with in_pool=0|1.  ABORT
//                                never applies.
//   * ptr_guard_check_copy     - conversation-cache copy operands.  NOT gated;
//                                deduplicated on (where, role, buf, pointer):
//                                the first sight prints a full line, a repeat
//                                only counts (reported by the atexit summary).
//                                A distinct pointer always prints.  At the tuple
//                                ceiling new tuples stop with ONE lower-bound
//                                line.  ABORT never applies.
//   * ptr_guard_check_dedup    - the two high-frequency pool seams
//                                (pool_store:acquire, pool_adapter:blob_stable),
//                                deduplicated on (where, pointer).  A repeat only
//                                counts; an atexit summary reports it.  ABORT
//                                never applies.
//
// Diagnostic only: it never changes a pointer, an error code or a control-flow
// decision other than the opt-in abort on an unexpected seam.

#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::core {

/// Hard ceiling on distinct tuples the dedup seams track (default).  Overridable
/// once per process with STRATA_PTR_GUARD_CEILING=<n> (tests/diagnostics only).
/// On reaching it, ONE line says new tuples are no longer printed and the
/// output is a lower bound; nothing is dropped silently.
constexpr size_t kDedupDistinctCeiling = size_t{1} << 20;

/// True when STRATA_PTR_GUARD is set and non-zero.  Read once per process.
bool ptr_guard_enabled() noexcept;

/// Register the managed pool's host mapping [base, base + bytes).  Called once
/// by PoolExpertStore::open() from the pool's own Pool::base()/capacity(); no
/// second copy of the mapping state is kept.  Safe from any thread; a later
/// call replaces the range.
void ptr_guard_set_pool_range(const void* base, uint64_t bytes) noexcept;

/// True when p lies inside the managed pool's host mapping, REGARDLESS of
/// STRATA_PTR_GUARD.  The range is published unconditionally by PoolExpertStore::open(),
/// so this is the query a copy boundary uses to keep a pool pointer away from a copy
/// engine.  Inert (false) when no pool exists: two relaxed loads and a compare.
bool ptr_guard_in_pool(const void* p) noexcept;

/// Offset of p inside the pool mapping, or 0 when p is outside it.  Same lifetime
/// rule as ptr_guard_in_pool; for diagnostics only.
uint64_t ptr_guard_pool_offset(const void* p) noexcept;

/// Lossless check for seams where a pool pointer is never legitimate.  Prints
/// every in-pool hit (where, pointer, offset, pool size, in_pool=1, detail).
/// With STRATA_PTR_GUARD_ABORT=1 each hit also std::abort()s.
void ptr_guard_check(const void* p, const char* where, const char* detail = nullptr);

/// Lossless and UNGATED check for seams where a host pointer is expected (blob
/// handoffs, DMA sources, cudaHostRegister).  Every operand prints with
/// in_pool=0|1; outside the pool base=0 offset=0.  Never aborts.
void ptr_guard_check_expected(const void* p, const char* where, const char* detail = nullptr);

/// Lossless check for a FILL/COPY boundary: as ptr_guard_check, with the detail
/// built here as "layer=<l> expert=<e> slot=<s> fill=<how> bytes=<n>" where n is
/// the exact byte count passed to the copy.  ABORT applies.
void ptr_guard_check_fill(const void* p, const char* where, int64_t layer, int64_t expert,
                          int32_t slot, const char* how, uint64_t bytes);

/// Conversation-cache copy operand.  Line form:
/// where=conversation:<site> in_pool=0|1 detail=role=src|dst buf=<name> bytes=<n>.
/// NOT gated on pool membership.  Deduplicated on (where, role, buf, pointer):
/// a repeat only counts; the atexit summary reports reused tuples.  Never aborts.
void ptr_guard_check_copy(const void* p, const char* where, const char* role, const char* buf, uint64_t bytes);

/// Deduplicated check for the two high-frequency pool seams.  First sight of
/// (where, pointer) prints; repeats only count, reported at exit.  Never aborts.
void ptr_guard_check_dedup(const void* p, const char* where, int64_t layer, int64_t expert);

}  // namespace strata::core
