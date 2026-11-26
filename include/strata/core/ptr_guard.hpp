// include/strata/core/ptr_guard.hpp - opt-in pointer guard for the managed RAM pool.
//
// HOW TO READ A RUN (gfx906/HIP).  Device virtual addresses live in the process
// address space, so a legitimate VRAM pointer - and the faulting address itself -
// can numerically fall inside the pool's host range.  A TRUE HIT is therefore one
// where pool_base + offset from a guard line EQUALS the address printed by
// "Memory access fault ... on address 0x...".  A run that shows only the
// expected handoff lines and then faults is a NEGATIVE RESULT (a device-VA
// collision, not an escaped host pointer), not a failed catch.
//
// DEFAULT OFF.  STRATA_PTR_GUARD unset (or empty/0) makes every entry point a
// cached-boolean test: no allocation, no output, no state change.
//
// Two strengths, because two kinds of seam exist:
//   * ptr_guard_check          - UNEXPECTED seams (device-alias / plan / kernel
//                                arguments).  LOSSLESS: every hit is printed with
//                                its pointer, pool offset and detail, because the
//                                next step is to grep the log for the fault
//                                address.  STRATA_PTR_GUARD_ABORT=1 aborts after
//                                the first such hit; it cannot fire on a
//                                legitimate handoff.
//   * ptr_guard_check_expected - KNOWN-host seams (pool blob handoffs, DMA
//                                sources, cudaHostRegister).  Capped per where
//                                (kExpectedPerWhere lines, then one summary):
//                                a hot path cannot flood stderr, and ABORT never
//                                applies here.
//
// Diagnostic only: it never changes a pointer, an error code or a control-flow
// decision other than the opt-in abort on an unexpected seam.

#pragma once

#include <cstdint>

namespace strata::core {

/// Full lines printed per `where` by ptr_guard_check_expected(); the rest of
/// that where's hits are counted and summarised once.
constexpr unsigned kExpectedPerWhere = 4;

/// True when STRATA_PTR_GUARD is set and non-zero.  Read once per process.
bool ptr_guard_enabled() noexcept;

/// Register the managed pool's host mapping [base, base + bytes).  Called once
/// by PoolExpertStore::open() from the pool's own Pool::base()/capacity(); no
/// second copy of the mapping state is kept.  Safe from any thread; a later
/// call replaces the range.
void ptr_guard_set_pool_range(const void* base, uint64_t bytes) noexcept;

/// Lossless check for seams where a pool pointer is never legitimate.  Prints
/// every in-range hit (where, pointer, offset into the pool, pool size, detail).
/// With STRATA_PTR_GUARD_ABORT=1 the first hit also std::abort()s.
void ptr_guard_check(const void* p, const char* where, const char* detail = nullptr);

/// Capped check for seams where a pool host pointer is EXPECTED (blob handoffs,
/// DMA sources, cudaHostRegister).  Prints at most kExpectedPerWhere full lines
/// per `where` string, then one summary; never aborts.  Inert when off.
void ptr_guard_check_expected(const void* p, const char* where, const char* detail = nullptr);

}  // namespace strata::core
