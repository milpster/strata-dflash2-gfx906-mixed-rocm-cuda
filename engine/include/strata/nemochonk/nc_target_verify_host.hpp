// engine/include/strata/nemochonk/nc_target_verify_host.hpp
//
// Host-only (CUDA-free) glue between the engine's own facts and the verify
// admission/commit planner in nc_verify_commit_plan.hpp, plus the exact greedy
// compare the planner refuses to re-derive.
//
// Planning only: nothing here allocates, launches, synchronizes, downloads,
// records GDP history or mutates engine state. No CUDA, cuBLAS or third-party
// tensor-backend include, so it builds and runs on a CPU-only box.
//
// What this header is for. nc_verify_admit() takes a request in its own terms
// (drafts, masks, chunk and context limits) and nc_verify_commit() takes an
// accepted count the caller produced. An engine that wants to run the 16-row
// TensorFold window has those facts in its own form - a token position, a
// requested draft count, a per-layer buffer table, a capture flag - and a compare
// loop that today lives inline in NcEngine::step_mtp_impl. This header keeps the
// two translations out of the engine file:
//   1. nc_target_verify_admit(): engine facts -> NcVerifyAdmission -> admitted
//      NcVerifyWindow, failing closed on the facts this layer can check.
//   2. nc_target_verify_greedy_compare(): the engine's exact greedy loop
//      ("accept drafts while they equal the target argmax") over a result struct
//      that also carries the rows it compared.
//
// Nothing in this tree calls either helper yet. The engine still runs its own
// loop in step_mtp_impl and no load allocates 16 rows, so this is the host-side
// half of a change whose device half is not made.
//
// Intent versus capability, which this header keeps apart on purpose (audit B1). An
// opt-in says a load MEANT to build the 16-row window; it is not evidence that 16 rows
// exist, that the history write path records more than 6, or that the head path is
// verified at parity. So the draft cap comes from the caller's measured
// NcTargetVerifyCapacity, and while the device half is absent it is additionally
// hard-bounded by nc_target_verify_max_drafts (= nc_max_verify_drafts_live, 5). The seam
// therefore supplies at most 5 drafts today even when the caller states 16 rows and both
// multi-row facts, because those statements alone do not make the engine able to run a
// 16-row pass.
//
// What a window of each width needs, which is the Oracle-adjudicated split:
//   1..6 rows   the legacy path. The existing GEMV/head route projects the block and the
//               recording gates already cover T <= 6, so NO vocabulary slicing, no
//               multi-row head parity and no widened-recording assertion is required.
//               history_record_rows_ok and lm_head_sliced_ok are not read at this width.
//   above 6     the multi-row path, and only here are those two facts required. Supplying
//               a wider window without them would hand the planner rows read unwritten
//               (7..16) or logits that disagree with the row-by-row projection.
// The current hard live bound of 5 drafts is 6 rows - exactly the legacy width - so
// today the seam never leaves that path. Widening the bound is a separate measured change
// and needs all three of: real allocations for the wider block, the host AND kernel
// history-recording gates widened past T <= 6, and the multi-row head path verified at
// parity. The planner still supports 16 rows for a caller that builds its request
// directly, and the test keeps that path covered with explicit fixtures.
//
// Two facts are deliberately NOT here, because neither can be checked on the host:
// whether the buffers in the table are still allocated and mapped when the pass
// runs, and whether the history in them belongs to this model and this run. Both
// are caller work, exactly as nc_verify_commit_plan.hpp states them.
#pragma once

#include "strata/nemochonk/nc_verify_commit_plan.hpp"
#include "strata/nemochonk/nc_verify_plan.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <type_traits>
#include <utility>

namespace strata::nemochonk {

// Rows and drafts one target-verify window exchanges with the planner. The draft
// list is one per draft slot and the target id list is one per row, row 0 being the
// re-verified base row, so the target list is sized by the row ceiling and the draft
// list by the draft ceiling. Both are compile-time constants from nc_verify_plan.hpp,
// never a caller-supplied length.
inline constexpr int nc_target_verify_draft_slots = nc_max_verify_drafts_tensorfold;  // 15
inline constexpr int nc_target_verify_row_slots = nc_max_verify_rows;                 // 16

// One verified window's outcome, as the host side of a step would report it.
//
// drafts and target_ids are the rows that were compared, copied in so a result is
// self-describing evidence of one compare rather than a pointer into a caller's
// vector that may move. Only entries [0, drafts_count) of drafts and [0, vlen) of
// target_ids are meaningful; the rest stay 0.
//
// accepted is the number of drafts that matched the target argmax exactly, and
// committed_rows is accepted + 1 - the base row plus the accepted draft rows. That
// is the same translation nc_verify_commit() performs; it is restated here only
// because the compare produces it before a commit record exists.
//
// An aggregate, filled by member name or by nc_target_verify_greedy_compare().
// test_target_verify_host.cpp pins the offsets for the reason the planner's structs
// pin theirs: a field inserted in the middle would silently reinterpret a
// positional initializer.
struct NcTargetVerifyResult {
    int vlen = 0;            // rows compared, drafts + 1
    int accepted = 0;        // drafts whose target argmax matched
    int committed_rows = 0;  // accepted + 1
    int drafts[nc_target_verify_draft_slots] = {};
    int32_t target_ids[nc_target_verify_row_slots] = {};
};

// What the caller's buffers and write path can ACTUALLY carry, stated as measured
// facts rather than inferred from intent. Every field names something this header
// cannot see and therefore cannot assume:
//
//   history_rows / logits_rows / act_rows   rows actually allocated for the per-layer
//       GDP history (q_conv_hist/k_conv_hist/v_conv_hist/ssm_hist), the lm_head logits
//       rows (GpuCtx::d_logits) and the Q8 activation image the T <= 6 write path
//       reuses (GpuCtx::d_act_q8). In this tree all three are 6-row allocations, so 6 is
//       what an honest caller states today.
//   history_record_rows_ok   the caller's assertion that the HOST gates that record
//       history during a verify pass (record_gdp_hist with "T <= 6") and the KERNEL Q8
//       fusion gates that test "T <= 6"/"M <= 6" have both been widened to at least
//       the row count the pass runs. Consulted ONLY for a window wider than 6 rows: a
//       1..6-row window is the legacy path, whose gates already cover it, so it needs no
//       such assertion. False is the honest value for any wider window in this tree: the
//       gates are unchanged, so rows past 6 would record nothing for the rollback to read.
//   lm_head_sliced_ok   the caller's assertion that the MULTI-ROW HEAD PATH has been
//       verified at parity with the row-by-row projection, meaning a pass of this many
//       rows produces the same logits as projecting one row at a time. The name is kept
//       because this struct's layout is pinned by offsetof asserts in
//       tests/nemochonk/test_target_verify_host.cpp (NcTargetVerifyCapacity, the
//       lm_head_sliced_ok offset among them); read it as "the head path is verified at
//       parity for this width", not as "slicing exists". Consulted ONLY for a window
//       wider than 6 rows: a 1..6-row window uses the existing legacy GEMV/head route,
//       which needs no vocabulary slicing and no multi-row parity claim. False is the
//       honest value for any wider window here.
//
// All five default to 0/false, so a caller that states nothing is refused rather than
// admitted by omission. This struct answers "what exists"; NcTargetVerifyFacts.
// target_verify_opt_in answers "what the load meant to build". They are separate types
// on purpose so the two cannot be confused at a call site.
struct NcTargetVerifyCapacity {
    int history_rows = 0;
    int logits_rows = 0;
    int act_rows = 0;
    bool history_record_rows_ok = false;
    bool lm_head_sliced_ok = false;
};

// The largest draft count this seam will ever supply while the device half is absent.
// It is the live limit the engine enforces today (nc_max_verify_drafts_live, 5), not
// the TensorFold ceiling: supplying 15 would hand the planner a window the tree cannot
// fill. Raising it is a separate measured change that must move the allocations, both
// recording gate sets and the multi-row head path together; until then this is a wall, and
// the static_assert below keeps it at the live limit.
inline constexpr int nc_target_verify_max_drafts = nc_max_verify_drafts_live;

static_assert(nc_target_verify_max_drafts == nc_max_verify_drafts_live,
              "this seam supplies at most the drafts the 6-row path can carry; raising it needs wider "
              "allocations, the host and kernel history-recording gates widened and a multi-row head "
              "path verified at parity");
static_assert(nc_target_verify_max_drafts < nc_max_verify_drafts_tensorfold,
              "the seam must stay below the 15-draft TensorFold ceiling while the device half is absent");

// Rows the verify path actually has, from the caller's capacity facts: the smallest of
// the three allocations the pass writes through, because a window is bounded by its
// scarcest buffer. Zero or negative means "not stated" and is reported as 0, never
// widened.
inline constexpr int nc_target_verify_actual_rows(const NcTargetVerifyCapacity& cap) {
    if (cap.history_rows < 1 || cap.logits_rows < 1 || cap.act_rows < 1) return 0;
    int rows = cap.history_rows;
    if (cap.logits_rows < rows) rows = cap.logits_rows;
    if (cap.act_rows < rows) rows = cap.act_rows;
    return rows;
}

// Whether a window of this many rows leaves the legacy path and therefore needs the
// multi-row facts. A 1..6-row window is the path the tree already runs: the existing
// GEMV/head route projects it and the recording gates already cover T <= 6, so it needs
// neither a vocabulary slicing claim nor a multi-row parity claim. Only a wider window
// depends on the head path being verified at parity and on the history gates being
// widened, which is what NcTargetVerifyCapacity::lm_head_sliced_ok and
// history_record_rows_ok assert. Stated as one function so the builder and any caller
// ask the same question in the same place.
inline constexpr bool nc_target_verify_needs_multi_row_path(int rows) {
    return rows > nc_verify_legacy_rows;
}

// The engine facts one window needs, named as the engine names them. Every field is
// something the caller already owns; nothing is derived behind its back.
//
// target_verify_opt_in states that this load INTENDS the 16-row verify window. It is
// deliberately not capture and not a configured DFlash2 directory - but it is also
// NOT proof that 16 rows exist anywhere. Intent is a plan; capability is a
// measurement, and only the caller's own capacity facts (NcTargetVerifyCapacity below)
// carry that. nc_verify_rows_for() in nc_verify_plan.hpp stays a planning helper: it
// names the row count a widened load would use, and this header no longer spends it on
// a draft cap.
//
// Until the device half of the widening exists - allocations for a block wider than 6
// rows, the host AND kernel history-recording gates widened past T <= 6, and the
// multi-row head path verified at parity - no capacity fact can produce a cap above
// nc_target_verify_max_drafts, which is nc_max_verify_drafts_live (5). That bound is a
// constant with a static_assert, not a comment: a builder that supplied 15 today would
// admit a window whose rows 7..16 are read unwritten, so it refuses 6 and above even
// when the caller claims 16 rows. The bound is not a statement that a 6-row window needs
// those facts: at 6 rows the seam is on the legacy path, which needs none of them.
//
// window_pos and active_pos are kept as two facts, not one, so a caller that read
// them at different times fails here instead of admitting a window at the wrong
// base. nc_verify_admit() checks the same equality again; the builder checks it so
// the error names the engine fields the caller filled in.
struct NcTargetVerifyFacts {
    bool capture_enabled = false;
    bool target_verify_opt_in = false;
    // The --dflash2-multi-gpu opt-in, as the engine holds it. Default false, which is the one-GPU rule
    // nc_verify_admit applied to every caller before this fact existed. A caller with a two-card tap
    // capture must state it here; a caller that leaves it false while loading two cards is refused
    // rather than silently admitted on the old rule.
    bool multi_gpu = false;
    int n_gpus = 0;
    int peer_device = -1;
    int num_blocks = 0;
    int hidden = 0;
    int requested_drafts = 0;
    int max_chunk = 0;
    int max_ctx = 0;
    int64_t window_pos = 0;
    int64_t active_pos = 0;
    int gdp_layer_slots = 0;
    uint64_t gdp_layers_needed = 0;
    uint64_t gdp_history_valid = 0;
    // Caller's table of at least gdp_layer_slots entries; entry k describes dense GDP
    // layer k and holds that layer's four history buffers. Only entries whose bit is
    // set in gdp_layers_needed are read.
    const NcVerifyGdpHistoryPointers* gdp_history = nullptr;
    // What the buffers and write path actually carry. Required: a window cannot be
    // admitted on intent, so an unstated (all-zero/false) capacity refuses every draft
    // count. See NcTargetVerifyCapacity.
    NcTargetVerifyCapacity capacity;
};

static_assert(std::is_trivially_copyable<NcTargetVerifyResult>::value,
              "a verify result is plain data: a step must be able to copy or return it without a hook");
static_assert(std::is_trivially_copyable<NcTargetVerifyFacts>::value,
              "the facts are plain data and own nothing, so copying them cannot duplicate a resource");
static_assert(std::is_aggregate<NcTargetVerifyResult>::value &&
                  std::is_aggregate<NcTargetVerifyFacts>::value,
              "both structures stay aggregates so a caller can fill them by member name");

static_assert(sizeof(NcTargetVerifyResult::drafts) == sizeof(int) * 15, "drafts holds 15 draft slots");
static_assert(sizeof(NcTargetVerifyResult::target_ids) == sizeof(int32_t) * 16,
              "target_ids holds one argmax id per row of the 16-row block");

// Layout pin on the result, the type a caller reads after a step. The three counters
// lead so a caller can read a summary without touching the arrays, and the arrays
// follow in the order they are indexed. The literal offsets are ABI-neutral: int and
// int32_t use their natural 4-byte alignment on every target this engine builds for.
static_assert(offsetof(NcTargetVerifyResult, vlen) == 0, "vlen must stay first, at offset 0");
static_assert(offsetof(NcTargetVerifyResult, accepted) == 4, "accepted must stay at offset 4");
static_assert(offsetof(NcTargetVerifyResult, committed_rows) == 8, "committed_rows must stay at offset 8");
static_assert(offsetof(NcTargetVerifyResult, drafts) == 12, "drafts must stay at offset 12, right after the counters");
static_assert(offsetof(NcTargetVerifyResult, target_ids) == 12 + 15 * 4,
              "target_ids must directly follow the 15 draft slots");

namespace nc_target_verify_detail {

inline bool tv_fail(std::string& err, std::string msg) {
    err = std::move(msg);
    return false;
}

inline std::string tv_num(long long v) { return std::to_string(v); }

}  // namespace nc_target_verify_detail

// Builds the planner's admission request from the engine's facts, failing closed on
// every fact this layer can check. Does not admit: it fills out and returns true, and
// the caller passes out to nc_verify_admit() - or calls nc_target_verify_admit()
// below, which does both.
//
// Checked here, in this order, because the order is what the error text promises:
//   - capture_enabled: without the capture ring the window has no readout;
//   - the caller's capacity facts: all three row counts stated, positive, and at least as
//     large as the window this request needs - and, only when the window is wider than 6
//     rows, both multi-row facts, since a 1..6-row window is the legacy path that already
//     projects and records at that width. A capacity that is unstated, too small, or
//     inconsistent with the opt-in is refused here, before any draft count is judged, so
//     "16 rows" can never be a claim the caller makes with a flag alone;
//   - the cap is then min(actual rows, what the opt-in plans, the live bound) - 1, so
//     neither intent nor an over-generous capacity statement can raise it past
//     nc_target_verify_max_drafts while the device half is absent;
//   - requested_drafts in 1..cap, and vlen = drafts + 1 <= nc_target_verify_row_slots;
//   - window_pos == active_pos and window_pos >= 0;
//   - gdp_layer_slots in 1..64, gdp_layers_needed non-empty and both masks inside the
//     declared slots, gdp_history non-null, and every needed layer carrying all four
//     buffers.
//
// Not checked here, left to nc_verify_admit() so the rule lives in one place: the
// draft-source refusal (MTP, lookup, suffix), the greedy-target requirement, the
// pinned capture geometry, the one-chunk bound against max_chunk, the context bound,
// and buffer aliasing.
//
// out is only written on success, so a rejected build cannot leave a half-filled
// request behind for a caller that drops the error.
inline bool nc_target_verify_build_admission(const NcTargetVerifyFacts& facts, NcVerifyAdmission& out,
                                             std::string& err) {
    using namespace nc_target_verify_detail;

    err.clear();
    if (!facts.capture_enabled) {
        return tv_fail(err, "target verify: DFlash2 tap capture is not enabled, so the window has no readout");
    }

    if (facts.requested_drafts < 1) {
        return tv_fail(err, "target verify: needs at least one draft (got " +
                                tv_num(facts.requested_drafts) +
                                "); plain decode is not substituted here");
    }
    // Upper-bound the count BEFORE any arithmetic touches it. requested_drafts is a
    // caller value and every later use (wanted rows, vlen) is that count plus one, so a
    // count of INT_MAX would overflow in int on the very next line. The ceiling is the
    // draft slots this seam can ever carry, which is the largest valid count; anything
    // above it is refused by value, so no addition is ever performed on a bad input.
    // This mirrors the planner's own order (bound first, widen after) rather than
    // adding first and bounding later.
    if (facts.requested_drafts > nc_target_verify_draft_slots) {
        return tv_fail(err, "target verify: drafts=" + tv_num(facts.requested_drafts) +
                                " exceed the " + tv_num(nc_target_verify_draft_slots) +
                                " draft slots a verify window can carry; the count is refused as stated, "
                                "not clamped");
    }

    // What the buffers and write path ACTUALLY carry, from the caller's facts. Intent
    // (target_verify_opt_in) is not read for the cap at all: an opt-in with no stated
    // rows is a load that meant to widen and did not, which is exactly the case that
    // would read unwritten logits and history above row 6.
    const NcTargetVerifyCapacity& capacity = facts.capacity;
    if (capacity.history_rows < 1 || capacity.logits_rows < 1 || capacity.act_rows < 1) {
        return tv_fail(err, "target verify: the allocated rows are not stated (history=" +
                                tv_num(capacity.history_rows) + ", logits=" +
                                tv_num(capacity.logits_rows) + ", act_q8=" + tv_num(capacity.act_rows) +
                                "); a draft cap cannot be inferred from the opt-in, so state what exists");
    }
    const int actual_rows = nc_target_verify_actual_rows(capacity);
    // In int64_t, the way the planner sums its own rows: the count is bounded above by
    // nc_target_verify_draft_slots just above, so this cannot overflow, and keeping the
    // sum wide means a later widening of that ceiling cannot reintroduce the arithmetic
    // in int. wanted_rows fits int once the bound holds, so it is narrowed explicitly
    // after the comparison.
    const int64_t wanted_rows64 = static_cast<int64_t>(facts.requested_drafts) + 1;
    if (actual_rows < wanted_rows64) {
        return tv_fail(err, "target verify: vlen=" + tv_num(wanted_rows64) +
                                " needs " + tv_num(wanted_rows64) + " rows but the buffers carry " +
                                tv_num(actual_rows) + " (history=" + tv_num(capacity.history_rows) +
                                ", logits=" + tv_num(capacity.logits_rows) + ", act_q8=" +
                                tv_num(capacity.act_rows) + ")");
    }
    // The write path is a separate fact from the allocation, but only for a window that
    // leaves the legacy path. This window runs wanted_rows64 rows; at 6 or fewer it is
    // exactly the pass the tree already runs - the existing GEMV/head route projects it
    // and the recording gates already cover T <= 6 - so demanding a slicing or parity
    // claim here would refuse a window the engine can serve today. Above 6 rows the two
    // facts are required: rows that exist are useless if the gates still record only
    // T <= 6, because the rows past 6 would never hold what the commit reads back, and a
    // head path not verified at parity could disagree with the row-by-row projection.
    //
    // Honest limit of what this gate can do today: because the cap below is at most 5
    // drafts, no request above 6 rows is admissible through this builder, so this check
    // can only ever choose WHICH refusal a wide request gets - never grant one. It is
    // still worth stating and testing, because it is the rule that must hold the moment
    // the live bound moves, and because ordering it after the row check means a wide
    // request that lacks the facts is refused for the reason that would actually bite;
    // see stage 15 of the test. It must stay inside this width condition: applied
    // unconditionally it would start refusing the 6-row windows the engine serves today.
    if (nc_target_verify_needs_multi_row_path(static_cast<int>(wanted_rows64))) {
        if (!capacity.history_record_rows_ok) {
            return tv_fail(err, "target verify: the history write path is not widened past T <= 6, so "
                                "rows above 6 would never be recorded for the rollback to read");
        }
        if (!capacity.lm_head_sliced_ok) {
            return tv_fail(err, "target verify: the multi-row head path is not verified at parity, so a "
                                "pass above 6 rows cannot be trusted against the row-by-row projection");
        }
    }

    // The cap, from measured rows and the plan, never above the live bound. Intent can
    // only ever meet or undercut this: with the device half absent it cannot raise it.
    // The live bound is what keeps a capacity claim from widening this window: 5 drafts,
    // 6 rows, the same width the legacy path already runs.
    const int planned_rows = nc_verify_rows_for(facts.target_verify_opt_in);
    int rows_for_cap = actual_rows < planned_rows ? actual_rows : planned_rows;
    const int live_bound_rows = nc_target_verify_max_drafts + 1;
    if (rows_for_cap > live_bound_rows) rows_for_cap = live_bound_rows;
    const int cap = rows_for_cap - 1;

    if (facts.requested_drafts > cap) {
        return tv_fail(err, "target verify: drafts=" + tv_num(facts.requested_drafts) +
                                " exceed the " + tv_num(cap) + " draft slots this seam supplies (actual "
                                "rows=" + tv_num(actual_rows) + ", planned=" + tv_num(planned_rows) +
                                ", live bound=" + tv_num(nc_target_verify_max_drafts) +
                                "); a window wider than 6 rows needs its allocations, widened "
                                "recording gates and a head path verified at parity before it can be "
                                "requested");
    }

    const int vlen = facts.requested_drafts + 1;  // bounded above, so this cannot overflow
    if (vlen > nc_target_verify_row_slots) {
        return tv_fail(err, "target verify: vlen=" + tv_num(vlen) + " exceeds the " +
                                tv_num(nc_target_verify_row_slots) + "-row TensorFold block");
    }

    if (facts.window_pos != facts.active_pos) {
        return tv_fail(err, "target verify: window base " + tv_num(facts.window_pos) +
                                " does not match the live position " + tv_num(facts.active_pos));
    }
    if (facts.window_pos < 0) {
        return tv_fail(err, "target verify: window base must not be negative (got " +
                                tv_num(facts.window_pos) + ")");
    }

    if (facts.gdp_layer_slots < 1 || facts.gdp_layer_slots > 64) {
        return tv_fail(err, "target verify: gdp_layer_slots must be in 1..64 (got " +
                                tv_num(facts.gdp_layer_slots) + ")");
    }
    const uint64_t in_range =
        facts.gdp_layer_slots == 64 ? ~0ull : ((1ull << facts.gdp_layer_slots) - 1ull);
    if (facts.gdp_layers_needed == 0) {
        return tv_fail(err, "target verify: no GDP layer is declared for the pass");
    }
    if ((facts.gdp_layers_needed | facts.gdp_history_valid) & ~in_range) {
        return tv_fail(err, "target verify: a GDP layer bit lies outside the declared " +
                                tv_num(facts.gdp_layer_slots) + " layer slots");
    }
    if (facts.gdp_history == nullptr) {
        return tv_fail(err, "target verify: no GDP history buffer table is supplied for the declared layers");
    }
    for (int slot = 0; slot < facts.gdp_layer_slots; ++slot) {
        if (((facts.gdp_layers_needed >> slot) & 1ull) == 0) continue;
        const int field = nc_verify_gdp_history_first_missing(facts.gdp_history[slot]);
        if (field >= 0) {
            return tv_fail(err, "target verify: GDP layer slot " + tv_num(slot) + " has no " +
                                    nc_verify_gdp_history_field_name(field) + " history buffer");
        }
    }

    NcVerifyAdmission built;
    built.capture_enabled = facts.capture_enabled;
    built.n_gpus = facts.n_gpus;
    built.peer_device = facts.peer_device;
    built.num_blocks = facts.num_blocks;
    built.hidden = facts.hidden;
    built.requested_drafts = facts.requested_drafts;
    built.max_chunk = facts.max_chunk;
    built.max_ctx = facts.max_ctx;
    built.window_pos = facts.window_pos;
    built.active_pos = facts.active_pos;
    built.gdp_layer_slots = facts.gdp_layer_slots;
    built.gdp_layers_needed = facts.gdp_layers_needed;
    built.gdp_history_valid = facts.gdp_history_valid;
    built.gdp_history = facts.gdp_history;
    // The cap the planner clamps against. It is derived from measured rows and can be
    // at most nc_target_verify_max_drafts, so this seam never supplies 15 while the
    // device half is absent - even when the caller's opt-in says 16 rows were meant.
    built.draft_cap_for_allocated_rows = cap;
    // The exact greedy compare is what this seam IS, not a caller toggle: the whole
    // point of a target-verify window is that its accepted count comes from comparing
    // the target argmax against each draft, and nc_target_verify_greedy_compare() below
    // is that compare. Stating it here is therefore a fact about the seam, and a
    // sampled-acceptance caller does not use this seam at all (it has no field to ask
    // through). The planner still checks the field, so the rule stays in one place.
    built.greedy_target_compare = true;
    // The three draft-source flags are left at "not active". This seam has no field
    // for them on purpose: a window with MTP, lookup or suffix drafting active is not
    // a window it describes, so a caller cannot request one through these facts. The
    // planner's refusals stay reachable for a caller that fills an NcVerifyAdmission
    // itself.

    out = built;
    return true;
}

// The whole admission in one call: build the request, then let the planner judge it.
// Keeping nc_verify_admit() as the only judge means this header adds no second copy
// of the placement, geometry, chunk or history rules; it only translates.
inline bool nc_target_verify_admit(const NcTargetVerifyFacts& facts, NcVerifyWindow& window,
                                   std::string& err) {
    NcVerifyAdmission request;
    if (!nc_target_verify_build_admission(facts, request, err)) return false;
    return nc_verify_admit(request, window, err, facts.multi_gpu);
}

// The engine's exact greedy compare over one admitted window, as a pure function.
//
// This is the loop NcEngine::step_mtp_impl runs after its verify forward: walk the
// drafts in order and accept each while its id equals the target argmax for that row,
// stop at the first mismatch (that row's target token is the correction), and treat a
// full match as accepting every draft. Only the count is returned; the tokens the
// engine appends to its output stay the engine's business.
//
// Target ids are the argmax of row r and row r predicts the token after row r, so the
// id that decides draft d is target_ids[d]: draft 0 is checked against the base row's
// prediction. target_ids therefore needs drafts + 1 entries, the last one being the
// bonus token's prediction.
//
// Be precise about that last entry, because it is easy to misread: ALL vlen target ids
// are copied into the result, the bonus one included, whether or not the compare matched
// every draft. What is conditional is not the copy but the ACCEPTANCE - the bonus entry
// takes no part in the accept loop, which only ever reads target_ids[0, draft_count), so
// it can neither grant nor deny an acceptance. It matters only as the token a caller
// appends when every draft matched, and it is the rejected row's own prediction in the
// mismatch case. A caller that appends it unconditionally would append a token from a row
// the window never accepted, so reading it is the caller's decision, not this function's.
//
// Fail closed on anything this function cannot compare: a null array, a draft count
// outside 1..nc_target_verify_draft_slots, or a mismatched vlen. Result fields beyond
// the compared prefix stay 0, and out is written only on success.
inline bool nc_target_verify_greedy_compare(const int* drafts, int draft_count, const int32_t* target_ids,
                                            int vlen, NcTargetVerifyResult& out, std::string& err) {
    using namespace nc_target_verify_detail;

    err.clear();
    if (drafts == nullptr) return tv_fail(err, "target verify: the draft list is null");
    if (target_ids == nullptr) return tv_fail(err, "target verify: the target id list is null");
    if (draft_count < 1 || draft_count > nc_target_verify_draft_slots) {
        return tv_fail(err, "target verify: draft count " + tv_num(draft_count) + " is outside 1.." +
                                tv_num(nc_target_verify_draft_slots));
    }
    // One target id per draft plus the bonus row: a caller that read fewer rows than
    // the window holds would compare a draft against a row it never produced.
    if (vlen != draft_count + 1 || vlen > nc_target_verify_row_slots) {
        return tv_fail(err, "target verify: vlen " + tv_num(vlen) + " does not describe " +
                                tv_num(draft_count) + " drafts plus the base row");
    }

    NcTargetVerifyResult r;
    r.vlen = vlen;
    for (int d = 0; d < draft_count; ++d) r.drafts[d] = drafts[d];
    for (int row = 0; row < vlen; ++row) r.target_ids[row] = target_ids[row];

    int accepted = 0;
    for (int d = 0; d < draft_count; ++d) {
        if (r.target_ids[d] != drafts[d]) break;
        ++accepted;
    }
    r.accepted = accepted;
    r.committed_rows = accepted + 1;

    out = r;
    return true;
}

// Translates a compare result into the planner's commit record. Kept separate from
// the compare so the compare stays pure over its arrays and the commit stays the
// planner's call; this is only the argument order the two already share.
inline bool nc_target_verify_commit(const NcTargetVerifyResult& result, NcVerifyWindow& window,
                                    bool stream_ok, NcVerifyCommit& out, std::string& err) {
    return nc_verify_commit(window, result.accepted, stream_ok, out, err);
}

}  // namespace strata::nemochonk
