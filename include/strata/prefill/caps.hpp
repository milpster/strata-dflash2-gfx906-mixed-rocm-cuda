// include/strata/prefill/caps.hpp - pure row-cap arithmetic and the P4a FP16 gate decision (CPU-testable).
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace strata::prefill {

/// The group-scratch path's cap (STRATA_PF_GROUP_SCRATCH): T + 3*avg, unchanged - its sub-ranges are bit-affecting.
inline int64_t scratch_cap_rows(std::size_t T, int64_t n_expert, int64_t k, int64_t group) {
    const int64_t avg = (int64_t) T * k * group / std::max<int64_t>(n_expert, 1);
    return ((int64_t) T + 3 * avg + 63) / 64 * 64;
}

/// P4a's Dm cap: T + 4*avg (the 2026-11-28 W6 bundle measured the hottest group at +1.5 % past T + 3*avg).  A
/// heuristic, not a bound; Dm has its own constant so the scratch path's cap does not move with it.
inline int64_t dm_cap_rows(std::size_t T, int64_t n_expert, int64_t k, int64_t group) {
    const int64_t avg = (int64_t) T * k * group / std::max<int64_t>(n_expert, 1);
    return ((int64_t) T + 4 * avg + 63) / 64 * 64;
}

/// The layer-major walk's group bound: its own group size G, or the P4a arm's Dm cap when that is smaller.  A group
/// the cap cannot hold is split into more groups (sub-ranging), never written past Dm.  dm_cap <= 0 means "no arm".
inline int64_t lm_group_bound(int64_t G, int64_t dm_cap) { return dm_cap > 0 ? std::min<int64_t>(G, dm_cap) : G; }

/// The STRATA_PF_DM_GROUP_F16 decision: on only for the FP16 path, with no group scratch, no tail scales, and only
/// when the layer-major walk will actually run (its group-relative FP16 branch is the arm's only live branch).
inline bool dm_f16_gate_ok(bool env_on, bool mmq_path, bool group_scratch, bool tail_scale, bool layer_major_runs) {
    return env_on && !mmq_path && !group_scratch && !tail_scale && layer_major_runs;
}

}  // namespace strata::prefill
