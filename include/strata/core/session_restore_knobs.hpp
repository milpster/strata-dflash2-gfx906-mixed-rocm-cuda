// include/strata/core/session_restore_knobs.hpp - pure parser for the memory-fault fix's restore gate.
//
// STRATA_SESSION_RESTORE_PINNED (default OFF): the conversation disk restore's two 16 MiB transfer blocks are
// page-locked and each block's queued H2D copies are ordered by an event.  Unset, empty, "0" and garbage leave the
// blocks PAGEABLE - but not necessarily unordered: see session_restore_order_on.
#pragma once

#include <cstdlib>

namespace strata::core {

inline bool session_restore_pinned_on(const char* env) {
    return env != nullptr && env[0] != '\0' && std::atoi(env) != 0;
}

/// The block-reuse ORDERING (one event + one wait per block) is on whenever pinning is on, or whenever the runtime
/// may DMA pageable host memory asynchronously.  HSA_USERPTR_FOR_PAGED_MEM=0 makes a pageable H2D staged and
/// effectively synchronous at enqueue (the old code's accidental safety); unset/empty (the ROCclr default) or any
/// non-zero value makes it pin-in-place/userptr and truly asynchronous, so the ordering is required.  Only an
/// explicit "0" with the pin gate off leaves the default path byte-identical.
inline bool session_restore_order_on(const char* pinned_env, const char* hsa_userptr_env) {
    if (session_restore_pinned_on(pinned_env)) return true;
    // "staged" only for an explicit, well-formed zero; unset, empty, non-zero and garbage are the risky runtime.
    bool staged = false;
    if (hsa_userptr_env != nullptr && hsa_userptr_env[0] != '\0') {
        char* end = nullptr;
        const long v = std::strtol(hsa_userptr_env, &end, 10);
        staged = end != hsa_userptr_env && end != nullptr && *end == '\0' && v == 0;
    }
    return !staged;
}

}  // namespace strata::core
