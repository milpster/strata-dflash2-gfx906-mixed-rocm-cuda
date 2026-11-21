// include/strata/core/expert_helper_reserve.hpp - the CUDA helper's --reserve-mib floor, honest.
//
// The helper's fill budget is `device free (live) - reserve - headroom - late allocations` (see
// fill_budget_bytes at the bottom of this file; the scratch and the window buffers are NOT in that
// sum - they are already net of the live free figure, and subtracting them again is the double
// count the helper carried until 2026-11-21).  Separately, until v0232 the
// reserve the budget ACTUALLY used was never the helper's own --reserve-mib: the option was parsed
// and validated, then simply never read, and the engine's kHello value (--expert-helper-reserve-mib,
// the engine's own 512 default) overwrote the helper's global on every connect.  Measured: a helper
// launched with --reserve-mib 300 or 320 still preflighted "reserve 512 MiB" - the launcher's 300
// default was dead and occupancy was code-capped, not config-capped.
//
// From v0232 the helper's own --reserve-mib is the budget's reserve, clamped to a representable,
// sane range [0, 4096]: the helper owns its card, so the process that owns the device owns its
// headroom knob (STRATA_HELPER_RESERVE on the launcher).  The kHello field stays on the wire
// unchanged (its layout is pinned) and stays read by pre-v0232 helpers; the v0232 helper ignores
// it in favour of its own option.
//
// THE FLOOR IS 0 (2026-11-21): --reserve-mib 0 means 0, literally - the fill spends every byte the
// budget leaves.  A card dedicated to the helper has no display and no peer to protect, so the
// operator asked for the last spare MiB rather than a floor they could not get past.  What protects
// the card instead is the 16 MiB context headroom (kFillContextHeadroomBytes below): it is the ONLY
// thing left between a full fill and a card with nothing spare.  A 0 reserve therefore leaves a late
// CUDA module load (each tier's kernels load at that tier's first launch) only that headroom to land
// in.  That is smaller than it sounds, and it was measured rather than assumed (2026-11-21): this
// helper's device code is 14 sm_86 cubins totalling 1.08 MiB, the largest 0.21 MiB, and the prod
// fill's post-arena work - its warmup launch included - cost 2 MiB of the 116 MiB the arithmetic
// left it.  16 MiB is therefore ~15x the process's whole kernel code, and no module-load failure has
// ever been recorded in this tree's logs.  The trade is stated anyway so nobody thinks the reserve
// is quietly still 64.  Values under 256 MiB still warn once at startup (kReserveWarnBelowMiB) - a
// warning, never a refusal.
#pragma once

#include <algorithm>
#include <cstdint>

namespace strata::core::expert_helper {

/// The clamp's range.  0: the floor is the operator's own 0 - an explicit `--reserve-mib 0` is
/// honoured literally (it used to be raised to a silent 64 MiB floor), for a card dedicated to the
/// helper where the last spare MiB is wanted; the 16 MiB context headroom below is what is left
/// between that and a card with nothing spare.  4096: past this the reserve is no longer a headroom
/// but the card's whole budget, and a typo (51200) should not empty the fill.
inline constexpr int64_t kReserveFloorMiB = 0;
inline constexpr int64_t kReserveCeilMiB = 4096;
/// Below this the fill has little room to survive the card's other users; warned once, not refused.
inline constexpr int64_t kReserveWarnBelowMiB = 256;

/// The reserve the fill budget uses: `given` clamped into [kReserveFloorMiB, kReserveCeilMiB].
inline int64_t clamp_reserve_mib(int64_t given) {
    return std::clamp(given, kReserveFloorMiB, kReserveCeilMiB);
}

// ---- THE FILL BUDGET'S RULE ----------------------------------------------------------------
//
// A kFill spends against the card's LIVE free memory, read by the probe in
// `serve_fill` (`cudaMemGetInfo`).  That probe is taken in a process that has ALREADY allocated
// every staging buffer it owns, all of it in `main` before the socket is bound: the expert scratch
// (`d_scratch`), the activation window (`d_q8`), the pinned rows (`d_out`), the prompt tier
// (`d_q8_p`, `d_out_p`, `d_scratch_p`), the drafter's weights/pools/session and the pinned tap
// staging (`h_taps`).  So the
// free figure is already NET of those bytes, and subtracting `scratch_bytes` / `buffers_bytes` from
// it again - what the budget did until 2026-11-21 - counted them TWICE.  Part of `buffers_bytes`
// is not even device memory: `d_out`, `d_meta`, `h_meta_p`, `d_out_p` and `h_taps` are
// `cudaHostAlloc` pinned HOST memory, which never occupied VRAM at all.
//
// What the budget may subtract is only what is genuinely still unspent:
//   * the operator's reserve (`--reserve-mib`, clamped into [0, 4096] above) - a guarantee, never a
//     measurement.  It is often 0 on a dedicated card: nothing is subtracted, and the 16 MiB
//     context headroom below is then the only slack the card keeps;
//   * `late_bytes`: device memory expected AFTER the probe.  Today nothing in the fill path
//     allocates device memory except the slot arena the budget buys: `open_sized` is the only
//     `cudaMalloc` (ExpertCache::fill_slot_blocking copies into slots that already exist, and its
//     HIP staging is pinned host memory).  Two things do land late and are named rather than
//     measured: the CUDA module the fill's own first grouped launch loads, and - only with
//     `--dflash` - the drafter's kernels at the first kDraft.  Both come out of the context
//     headroom below, exactly as they did before this rule was extracted;
//   * the context's own growth headroom, kFillContextHeadroomBytes (16 MiB, unchanged).
//
// The result may be <= 0: a card with no room buys no slot, and the caller says so by name.
inline constexpr int64_t kBytesPerMiB = 1ll << 20;
inline constexpr int64_t kFillContextHeadroomBytes = 16ll << 20;

namespace detail {
/// `a - b` for `b >= 0`, saturating at INT64_MIN instead of wrapping.
inline int64_t sat_sub_nonneg(int64_t a, int64_t b) {
    return a < INT64_MIN + b ? INT64_MIN : a - b;
}
/// `mib * 1 MiB` for `mib >= 0`, saturating at INT64_MAX instead of wrapping.
inline int64_t sat_mib_to_bytes(int64_t mib) {
    return mib > INT64_MAX / kBytesPerMiB ? INT64_MAX : mib * kBytesPerMiB;
}
}  // namespace detail

/// What a kFill may spend on expert slots: the LIVE free bytes less the reserve, less `late_bytes`
/// (device memory still to come; 0 when nothing does), less the 16 MiB context headroom.
/// NEGATIVE inputs are read as 0 (a reserve or a late allocation cannot be negative memory).
inline int64_t fill_budget_bytes(int64_t free_bytes, int64_t reserve_mib, int64_t late_bytes) {
    if (reserve_mib < 0) reserve_mib = 0;
    if (late_bytes < 0) late_bytes = 0;
    int64_t b = detail::sat_sub_nonneg(free_bytes, detail::sat_mib_to_bytes(reserve_mib));
    b = detail::sat_sub_nonneg(b, late_bytes);
    return detail::sat_sub_nonneg(b, kFillContextHeadroomBytes);
}

}  // namespace strata::core::expert_helper
