// include/strata/core/ptr_guard.hpp - opt-in pointer guard for the managed RAM pool.
//
// The pool store is one anonymous, mlocked host mapping.  A host pointer into
// it that reaches a kernel as if it were a device address faults with "page not
// present" on this box's gfx906:sramecc+:xnack-, which cannot retry.  This
// module answers one question at the seams where a pointer becomes a device
// pointer: does this value fall inside the pool's host range?
//
// DEFAULT OFF.  STRATA_PTR_GUARD unset (or empty/0) makes every entry point a
// cached-boolean test: no allocation, no output, no state change.
// STRATA_PTR_GUARD_ABORT=1 additionally aborts after the first line, so a
// caught case can be pinned in place.
//
// Diagnostic only: it never changes a pointer, an error code or a control-flow
// decision other than the opt-in abort.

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

/// If `p` lies inside the registered pool range, print ONE line naming
/// `where` (the first time that string is seen - a hot loop cannot flood
/// stderr) with the pointer, its offset into the pool and the pool size.
/// `detail` (layer/expert/pair) is included when the call site knows it.
/// Returns at once when the guard is off.  With STRATA_PTR_GUARD_ABORT=1 the
/// first hit also std::abort()s.
void ptr_guard_check(const void* p, const char* where, const char* detail = nullptr);

}  // namespace strata::core
