// engine/include/strata/nemochonk/nc_verify_plan.hpp - CUDA-free verify-window planning for the NemoChonk engine.
//
// Shared by the GPU engine (nc_engine.hpp / nc_engine.cu) and the host test suite (engine/tests/nemochonk).
// Keep this header free of CUDA, cuBLAS and third-party tensor-backend includes so it builds and runs on a CPU-only box.
#pragma once
#include <algorithm>

namespace strata::nemochonk {

// Planned verify window in rows, including the verified last token. Planning only: nothing allocates, records or
// executes this many rows yet. The buffers a pass would write are named, not line-numbered, because nc_engine.cu
// moves under other lanes:
//   - the GDP history buffers, one set of four per GDP layer slot: GdpState::q_conv_hist,
//     k_conv_hist, v_conv_hist and ssm_hist, each allocated as 6 rows in NcEngine::load's two loading
//     branches. They exist only when the load armed drafting (MTP or --lookup); with both off the four pointers
//     are null and no history can be recorded at all.
//   - the lm_head logits buffer: GpuCtx::d_logits, 6 * cfg_.vocab_size floats, in the same load.
//   - the decoder activation image: GpuCtx::d_act_q8, 6 rows (act_q8_bytes = 6 * column bytes), which is
//     the scratch the T <= 6 write path reuses. Only this image is 6 rows: the MoE q8 buffers
//     d_moe_lat_q8, d_moe_glat_q8 and d_moe_inter_q8 are sized Tmax * column bytes, so they bound a
//     pass by chunk, not by 6.
// GdpState and GpuCtx are file-scope structs in nc_engine.cu; NcEngine::Impl holds vectors of them.
inline constexpr int nc_max_verify_rows = 16;

// Rows the pre-TensorFold verify path actually has: the per-layer history buffers, the logits buffer and d_act_q8 are
// 6-row allocations (the MoE q8 buffers are Tmax rows and are not part of this bound). Named so a reader can say "the
// legacy size" without repeating the literal, and so the 16-row plan and the 6-row reality cannot be confused.
// Raising the buffers is a separate, measured change; nothing here allocates.
inline constexpr int nc_verify_legacy_rows = 6;

// Drafts a TensorFold verify window can carry. The draft block is the TensorFold block of nc_dflash2_block_size rows:
// row 0 is the pending/base row the target re-verifies and rows 1..15 are the fifteen draft slots, so a full block is
// drafts + 1 = 16 rows and the draft count is one less than the row ceiling. This is the ceiling the row buffers are
// being raised for; it is not the cap in force today, which stays nc_max_verify_drafts_live below.
inline constexpr int nc_max_verify_drafts_tensorfold = nc_max_verify_rows - 1;

static_assert(nc_max_verify_rows == 16, "the TensorFold verify block is 16 rows: the pending row plus 15 draft slots");
static_assert(nc_max_verify_drafts_tensorfold == 15,
              "15 drafts fill the 16-row TensorFold block: row 0 pending/base, rows 1..15 drafts");
static_assert(nc_max_verify_drafts_tensorfold == nc_max_verify_rows - 1,
              "a full draft block is drafts + 1 rows, so the draft ceiling is the row ceiling - 1");
static_assert(nc_verify_legacy_rows == 6,
              "the GDP history buffers, d_logits and d_act_q8 are 6-row allocations; a different value needs the "
              "allocations in NcEngine::load widened in the same change");

// Drafts one verify pass may check today. One pass runs last + drafts as a single chunk and must fit the 6-row
// buffers and the T <= 6 write path. Those gates are host-side, in nc_engine.cu: the "T <= 6" conditions in
// run_dsa_mixer, run_gdp_mixer (including the record_gdp_hist gate that writes
// q_conv_hist/k_conv_hist/v_conv_hist/ssm_hist), queue_moe_router, queue_moe_shared and finish_moe_routed.
// The kernel-side Q8 fusion gates are a separate set and are NOT in that list: nc_kernels.cu tests
// "out_act_q8 != nullptr && T <= 6" on its own (and "M <= 6" for its DP4A paths), so widening the host
// gates alone would leave those kernels acting as if the pass were still 6 rows. Both sets need raising,
// and so do the 6-row allocations, before the live limit can move. The limit therefore stays at 5.
inline constexpr int nc_max_verify_drafts_live = 5;

// Guard for the conversion above: raising the live limit before the T <= 6 write path is widened would make the verify
// pass read history slots and logits rows that were never written. Fail the build instead of producing silent garbage.
static_assert(nc_max_verify_drafts_live <= 5,
              "nc_max_verify_drafts_live > 5 needs 16-row logits and GDP history allocations, the T <= 6 history "
              "recording gate raised, a wider Q8 activation image scratch, a larger lookup buffer and a sliced lm_head first");

// Rows a load must allocate for the verify path, chosen by ONE explicit fact: whether
// that load intends to run target verification at all (the 16-row TensorFold window).
// It is deliberately NOT keyed on DFlash2 tap capture or on a non-empty dflash2_dir.
// Capture is a readout, not a verify capability: NcEngine::load turns it on with
// "capture_taps = opts.capture_dflash2_taps || !opts.dflash2_dir.empty()", so every
// capture-only load would silently widen six allocations if sizing followed it. A load
// that only reads taps keeps the 6-row path; only a load that means to verify 16 rows
// asks for 16 here.
//
// Nothing calls this yet: no load, allocation or gate in the tree is sized from it, and
// these row counts are still planning only. It exists so the 6/16 mapping and the
// opt-in it hangs on have one home instead of a literal repeated across six allocation
// sites and the host/kernel T <= 6 gates when that widening is measured.
inline constexpr int nc_verify_rows_for(bool target_verify_opt_in) {
    return target_verify_opt_in ? nc_max_verify_rows : nc_verify_legacy_rows;
}

static_assert(nc_verify_rows_for(false) == nc_verify_legacy_rows,
              "a load without the target-verify opt-in keeps the 6-row path");
static_assert(nc_verify_rows_for(true) == nc_max_verify_rows,
              "a load with the target-verify opt-in sizes the TensorFold 16-row block");
static_assert(nc_verify_rows_for(true) - 1 == nc_max_verify_drafts_tensorfold,
              "the opt-in row count and the 15-draft TensorFold ceiling are one number apart");
static_assert(nc_verify_rows_for(false) - 1 == nc_max_verify_drafts_live,
              "the 6-row path carries exactly the 5 drafts in force today; if this fails, the live cap and the "
              "6-row allocations have drifted apart and one of them is wrong");

// Longest draft (MTP depth or --lookup proposal) one verify pass can check: the verify runs [last, drafts...] as ONE
// forward of `drafts + 1` tokens and must stay one chunk, since each chunk would restart the GDP history at slot 0.
// `live_cap` is the effective limit in force: nc_max_verify_drafts_live today, nc_max_verify_rows - 1 once the
// row buffers land. 0 means plain decode.
//
// max_chunk < 1 saturates to "no drafts" in int before the subtraction, so max_chunk - 1 cannot wrap (INT_MIN - 1 is
// signed-overflow UB and wrapped to INT_MAX here, which admitted a full pass on a nonsense chunk) and every invalid
// chunk means plain decode. Valid chunks (>= 1) are unchanged: the bound is still max_chunk - 1.
inline int nc_max_verify_drafts(int requested, int max_chunk, int live_cap = nc_max_verify_drafts_live) {
    const int chunk_drafts = max_chunk >= 1 ? max_chunk - 1 : 0;
    return std::max(0, std::min({requested, chunk_drafts, live_cap, nc_max_verify_rows - 1}));
}

// --decode-verify N, the operator's request turned into a draft width the buffers can hold. requested <= 0 means the
// flag is absent and MUST return 0: nc_max_verify_drafts(0, c) is 0, but nc_max_verify_drafts_live at requested 0 would
// have been 1..4 for chunk 2..5 and would have widened a default-off flag on its own.
inline int nc_resolve_verify_drafts(int requested, int max_chunk, int live_cap = nc_max_verify_drafts_live) {
    if (requested <= 0) return 0;
    return nc_max_verify_drafts(requested, max_chunk, live_cap);
}

// Width a decode verify pass runs at: forward_tokens' chunk loop bound inside one verify window, and the chunk argument
// the three verify caps use. It is the wider of the resolved chunk and --decode-chunk, so it can never be narrower than
// the window the caps allow: a 6-row window split across two chunks restarts the GDP history at row 0 and the rollback
// then restores a state that never existed. decode_chunk <= 0 is the prefill chunk, i.e. today's bound.
inline int nc_decode_verify_width(int decode_chunk, int max_chunk) {
    return decode_chunk > 0 ? std::max(decode_chunk, max_chunk) : max_chunk;
}

} // namespace strata::nemochonk
