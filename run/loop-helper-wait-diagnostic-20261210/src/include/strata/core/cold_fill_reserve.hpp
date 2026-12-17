// include/strata/core/cold_fill_reserve.hpp - the STRATA_COLD_FILL reserve, the fill cap and their
// clamp, as pure host arithmetic (no device, no files, no links), so the engine and its test compile
// ONE copy of the decision (the pattern of expert_helper_reserve.hpp).
//
// The fill cap is what the pool may pin before the request loop starts.  The request path can still
// need three things afterwards, so the reserve is:
//
//   reserved = 2 * lent + ring + blob_max                            (see the k=2 note below)
//   cap      = usable - reserved - slack, saturating at 0, then capped by STRATA_COLD_FILL_MAX_MIB
//
// WHY 2 * lent (the k=2 derivation, so the formula and its identity cannot diverge again).  With a
// reserve R = k * lent + ring + blob_max and a stager floor F (slack >= F), the fill pins
// usable - R - F - blob_max, and the post-prompt refill's peak adds the outstanding loan AND its
// re-acquire back:
//
//   pinned = usable - R - F - blob_max
//   peak   = pinned + 2 * lent + ring = usable - (k - 2) * lent - 2 * blob_max - F
//   spare  = (k - 2) * lent + 2 * blob_max + F
//
// The spare is INDEPENDENT of the loan size only at k = 2, where spare = 2 * blob_max + F: on the
// measured shape 2 * 2.54 + 325 = 330.08 MiB, unchanged across a lent sweep of 1 GiB..16.3 GiB
// (peak stays 32416 MiB and every case fits).  k = 1 is the defect this removes: spare goes negative
// as soon as the loan passes 2 * blob_max + F, because lending an expert slot destroys the resident
// copy in it and the refill re-acquires the whole loan as a MISS (measured 2026-12-05: 6667 MiB to
// re-acquire with 484 MiB free).  k = 3 also fits (spare = lent + 330.08) but over-reserves and cuts
// residency again for nothing, so the coefficient is 2, not "as much as fits".
//
// THE FLOOR STAYS.  F is the stager's transient (kCopyLeaseWindow 4 leases x 32 threads = 128
// blobs); it is a floor on the slack, and this reserve is ADDED to it, never replaces it - replacing
// it would leave 2 * blob_max = 5.08 MiB against a stager that needs 325 and the fill would still
// refuse.
//
// THE cap == 0 CLAMP (cap_zero_means_no_cap / fill_may_run).  A cap of 0 means two OPPOSITE things
// to the two fillers, which is why the engine must never hand it to them:
//   - PoolExpertStore::preload reads max_bytes == 0 as NO CAP AT ALL (its guard is
//     `max_bytes != 0 && ...`, pool_expert_store.cpp:267), so arms 2 and 3 fill until the pool
//     REFUSES;
//   - the arm-1 loop reads cap == 0 as FILL NOTHING (`pinned_bytes + blob > cap` is true at once).
// Reserved >= usable yields 0, and the slack subtraction zeroes it too.  Before this change that
// needed lent >= 31.96 GiB (unreachable here); 2 * lent halves the threshold to 15.98 GiB - still
// above the observed loans (4.89 / 6.64 GiB), so it stays latent, but it is an aggravated hazard.
// The clamp therefore treats cap == 0 as "nothing fits": the fill is skipped on EVERY arm, which is
// arm 1's reading and the honest one.  The refusal path itself stays terminal (dump_pool_at_refusal
// still prints the requested size) - the clamp does not gate requests.
#pragma once

#include <cstdint>

namespace strata::core::cold_fill_reserve {

/// The stager's transient floor, in MiB: 4 leases x 32 threads x the largest blob, rounded up.
/// This is the same expression the engine has always used; it is here so the test can pin it.
inline constexpr uint64_t transient_floor_mib(uint64_t blob_bytes_max) {
    return (uint64_t)((4 * 32 * blob_bytes_max + ((uint64_t) 1 << 20) - 1) >> 20);
}

/// The reserve: the loan k times (k = 2, the shipped coefficient: out + re-acquired), one ring per
/// lending stage, and the one blob a first post-fill miss needs before eviction can free anything.
/// k is a parameter for the A/B arms only (STRATA_COLD_FILL_LEND_K, a build-time option); the default
/// keeps every shipped call site's arithmetic byte for byte.
inline constexpr uint64_t reserved_bytes(uint64_t lent_bytes, uint64_t ring_bytes, uint64_t blob_bytes_max,
                                         uint64_t k = 2) {
    return k * lent_bytes + ring_bytes + blob_bytes_max;
}

/// The fill cap in bytes: usable - reserved - slack (saturating at 0), then capped by max_mib
/// (0 = uncapped).  Identical arithmetic to the engine's three lines, in one place.
inline constexpr uint64_t fill_cap_bytes(uint64_t usable_bytes, uint64_t reserved, uint64_t slack_mib,
                                         uint64_t max_mib) {
    const uint64_t after_reserve = usable_bytes > reserved ? usable_bytes - reserved : 0;
    const uint64_t slack_bytes = slack_mib << 20;
    const uint64_t after_slack = after_reserve > slack_bytes ? after_reserve - slack_bytes : 0;
    return max_mib > 0 && (max_mib << 20) < after_slack ? (max_mib << 20) : after_slack;
}

/// The bytes the request loop still has at the refill's peak, for any k (the derivation above).
inline constexpr uint64_t spare_at_peak_k(uint64_t usable_bytes, uint64_t lent_bytes, uint64_t ring_bytes,
                                          uint64_t blob_bytes_max, uint64_t slack_mib, uint64_t k) {
    const uint64_t reserved = k * lent_bytes + ring_bytes + blob_bytes_max;
    const uint64_t slack_bytes = slack_mib << 20;
    const uint64_t pinned = usable_bytes > reserved + slack_bytes + blob_bytes_max
                                ? usable_bytes - reserved - slack_bytes - blob_bytes_max
                                : 0;
    const uint64_t peak = pinned + 2 * lent_bytes + ring_bytes;
    return usable_bytes > peak ? usable_bytes - peak : 0;
}

/// k = 2, the shipped reserve: the spare at the refill's peak, which is lent-INDEPENDENT by design.
inline constexpr uint64_t spare_at_peak(uint64_t usable_bytes, uint64_t lent_bytes, uint64_t ring_bytes,
                                        uint64_t blob_bytes_max, uint64_t slack_mib) {
    return spare_at_peak_k(usable_bytes, lent_bytes, ring_bytes, blob_bytes_max, slack_mib, 2);
}

/// What PoolExpertStore::preload does with a 0 cap: NO CAP AT ALL (pool_expert_store.cpp:267).
/// True means "this filler would fill until the pool refuses" - the hazard, kept here so the test
/// asserts the asymmetry instead of trusting a comment.
inline constexpr bool cap_zero_means_no_cap(uint64_t max_bytes) { return max_bytes == 0; }

/// What the arm-1 loop does with a 0 cap: FILL NOTHING (its first `pinned + blob > cap` breaks).
inline constexpr bool cap_zero_fills_nothing(uint64_t cap) { return cap == 0; }

/// The clamp's decision, used by the engine: a 0 cap means nothing fits, so NO filler runs and 0 is
/// never handed to the store.  This is what makes the two readings above agree.
inline constexpr bool fill_may_run(uint64_t cap_bytes) { return cap_bytes != 0; }

}  // namespace strata::core::cold_fill_reserve
