// include/strata/core/ptr_guard.hpp - opt-in pointer guard for the managed RAM pool.
//
// HOW TO READ A RUN (gfx906/HIP).  Device allocations are named /dev/dri
// mappings in the SAME process address space as the pool, so a device address and
// the pool's 32 GiB VMA cannot overlap.  A pool-range hit is host pool memory.
// The discriminator is still the kernel's own line: a TRUE HIT is one where
// pool_base + offset from a guard line EQUALS the "Memory access fault ... on
// address 0x..." value.  A run whose only hits are the known host handoffs and
// which then faults elsewhere while holding those pointers is a carry through
// one of them; a run with no line at the fault address at all rules the guard's
// seams out.  State both readings in the run book rather than assuming either.
//
// DEFAULT OFF.  STRATA_PTR_GUARD unset (or empty/0) makes every entry point a
// cached-boolean test: no allocation, no output, no state change.
//
// NO HIT IS EVER SUPPRESSED.  Both entry points print every in-range hit with its
// pointer, offset into the pool, pool size and detail (a cold read produces
// thousands of hits, not millions).  They differ only in what ABORT may do:
//   * ptr_guard_check          - UNEXPECTED seams (device aliases, plan fields,
//                                lease pointers at a fill/copy).  LOSSLESS, and
//                                STRATA_PTR_GUARD_ABORT=1 aborts after the hit.
//   * ptr_guard_check_expected - KNOWN-host seams (pool blob handoffs, DMA
//                                sources, cudaHostRegister).  LOSSLESS, but ABORT
//                                never applies: aborting on the profile fill's
//                                first handoff would kill the boot early.
//
// Diagnostic only: it never changes a pointer, an error code or a control-flow
// decision other than the opt-in abort on an unexpected seam.

#pragma once

#include <cstdint>

namespace strata::core {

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

}  // namespace strata::core
