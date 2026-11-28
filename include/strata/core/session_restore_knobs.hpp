// include/strata/core/session_restore_knobs.hpp - pure parser for the memory-fault fix's restore gate.
//
// STRATA_SESSION_RESTORE_PINNED (default OFF): the conversation disk restore's two 16 MiB transfer blocks are
// page-locked and each block's queued H2D copies are ordered by an event.  Unset, empty, "0" and garbage leave
// today's pageable, event-free path.  Kept in its own cuda-free header so a CPU test can walk the matrix.
#pragma once

#include <cstdlib>

namespace strata::core {

inline bool session_restore_pinned_on(const char* env) {
    return env != nullptr && env[0] != '\0' && std::atoi(env) != 0;
}

}  // namespace strata::core
