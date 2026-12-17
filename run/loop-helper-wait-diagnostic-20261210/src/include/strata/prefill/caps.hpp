// include/strata/prefill/caps.hpp - pure row-cap arithmetic and the P4a FP16 gate decision (CPU-testable).
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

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

/// One sub-range of a group: experts [a, b) of the layer's order (as the group's own bounds index them).
struct GroupRange { int32_t a, b; };

/// Split the experts [j0, j1) of a group so no range's rows pass cap.  bounds[i] is the first row of the i-th expert
/// of the group (bounds[j1] its last row's end), so a range [a, b) holds bounds[b] - bounds[a] rows.  A range takes
/// as many further experts as fit; a single expert that alone passes cap stays alone (the caller's fail-closed check
/// names it).  The chunk-major walk forms its 16-expert groups without a row bound, so this is what makes the fold's
/// group fit a group-sized Dm.  cap <= 0: the whole group is one range.
inline std::vector<GroupRange> group_sub_ranges(const int64_t* bounds, int32_t j0, int32_t j1, int64_t cap) {
    std::vector<GroupRange> out;
    if (cap <= 0) {
        if (j1 > j0) out.push_back({j0, j1});
        return out;
    }
    for (int32_t a = j0; a < j1;) {
        int32_t b = a + 1;
        while (b < j1 && bounds[b + 1] - bounds[a] <= cap) ++b;
        out.push_back({a, b});
        a = b;
    }
    return out;
}

/// The STRATA_PF_DM_GROUP_F16 decision: on only for the FP16 path, with no group scratch, no tail scales, and only
/// when the layer-major walk will actually run (its group-relative FP16 branch is the arm's only live branch).
inline bool dm_f16_gate_ok(bool env_on, bool mmq_path, bool group_scratch, bool tail_scale, bool layer_major_runs) {
    return env_on && !mmq_path && !group_scratch && !tail_scale && layer_major_runs;
}

}  // namespace strata::prefill
