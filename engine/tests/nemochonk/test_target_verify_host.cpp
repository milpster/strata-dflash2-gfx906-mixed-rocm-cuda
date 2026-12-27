// engine/tests/nemochonk/test_target_verify_host.cpp
//
// Focused host-only (CUDA-free) checks for
// strata/nemochonk/nc_target_verify_host.hpp and the row helper it sizes itself from
// in strata/nemochonk/nc_verify_plan.hpp. No GPU, no device, no allocation and no
// engine wiring: this file states caller facts and reads plan results.
//
// Covered:
//   1. nc_verify_rows_for() maps the one target-verify opt-in to 6 or 16 rows and
//      agrees with the legacy row count, the draft ceiling and the live cap in force;
//      the live cap itself is still 5 and nothing here raises it;
//   2. the result and facts structures are plain aggregates with pinned layout and
//      array extents, and neither owns anything;
//   3. the admission builder maps every engine fact onto NcVerifyAdmission and takes the
//      draft cap from the CAPACITY the caller measured, never from the opt-in:
//      cap = min(actual rows, planned rows, live drafts + 1 = 6 rows) - 1, so at most 5
//      drafts. The opt-in can only lower the planned-rows term, so it may narrow this
//      window but can never widen it past the hard live wall of 5 drafts;
//   3b. the multi-row facts are required ONLY above 6 rows: a 1..6-row window is the
//      legacy path, which the existing GEMV/head route already projects and whose
//      recording gates already cover T <= 6, so it is admitted with
//      history_record_rows_ok and lm_head_sliced_ok both false. A window wider than 6
//      rows requires both, and stating them still cannot buy more than 5 drafts;
//   4. the builder fails closed on capture off, zero or negative drafts, a draft count
//      above the cap, a null buffer table, a missing history buffer, layer masks
//      outside the declared slots, an empty layer mask, a bad slot count, a window
//      base that differs from the live position and a negative base;
//   5. a rejected build leaves the output request untouched, so a caller that drops
//      the error cannot admit a half-filled window;
//   6. nc_target_verify_admit() admits a valid fact set end to end, and refuses a
//      fact set the builder accepts when the planner's own rules reject it - the
//      builder translates, it does not judge;
//   7. the exact greedy compare accepts the matching prefix and stops at the first
//      mismatch, copies ALL vlen target ids (the bonus entry included) even on a mismatch,
//      takes target_ids[accepted] as the next token - the bonus one only on a full match -
//      and reports committed_rows = accepted + 1;
//   8. the compare fails closed on a null array, a draft count outside 1..15 and a
//      vlen that does not describe the drafts, leaving its result untouched; and
//   9. a compare result translates into the planner's commit record unchanged.
//
// Direct build and run:
//   c++ -std=c++20 -O2 -Wall -Wextra -Werror -I engine/include
//       engine/tests/nemochonk/test_target_verify_host.cpp -o <build>/test_target_verify_host
// =============================================================================

#include "strata/nemochonk/nc_target_verify_host.hpp"

#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>
#include <type_traits>

using namespace strata::nemochonk;

namespace {

int g_failures = 0;

#define CHECK(cond) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        ++g_failures; \
    } \
} while (0)

// One distinct stand-in address per (dense layer slot, history field). Nothing
// dereferences these: admission compares and reports the pointers, so stand-in
// addresses are enough.
int g_gdp_storage[64][nc_verify_gdp_history_fields] = {};
NcVerifyGdpHistoryPointers g_gdp_history[64];

void fill_gdp_history() {
    for (int layer = 0; layer < 64; ++layer) {
        g_gdp_history[layer].q_conv_hist = &g_gdp_storage[layer][0];
        g_gdp_history[layer].k_conv_hist = &g_gdp_storage[layer][1];
        g_gdp_history[layer].v_conv_hist = &g_gdp_storage[layer][2];
        g_gdp_history[layer].ssm_hist = &g_gdp_storage[layer][3];
    }
}

// A fact set the builder and the planner both accept as written; each case perturbs
// one field. Callers that patch the shared buffer table must call this first, because
// it refills the table.
NcTargetVerifyFacts valid_facts() {
    fill_gdp_history();
    NcTargetVerifyFacts f;
    f.capture_enabled = true;
    f.target_verify_opt_in = false;
    f.n_gpus = 1;
    f.peer_device = -1;
    f.num_blocks = 40;
    f.hidden = 3072;
    f.requested_drafts = 3;
    f.max_chunk = 16;
    f.max_ctx = 4096;
    f.window_pos = 1000;
    f.active_pos = 1000;
    f.gdp_layer_slots = 32;
    f.gdp_layers_needed = 0x5ull;
    f.gdp_history_valid = 0x5ull;
    f.gdp_history = g_gdp_history;
    // What this tree actually has: the GDP history, lm_head logits and d_act_q8 are all
    // 6-row allocations, so the pass stays on the legacy 6-row path. That path needs no
    // multi-row facts - it projects through the existing GEMV/head route and the
    // recording gates already cover T <= 6 - so both multi-row assertions are honestly
    // FALSE here: nothing is recorded past 6 rows and no multi-row head parity is
    // established. Setting them true beside 6-row buffers (an earlier revision of this
    // fixture did that) claimed a capability the allocations do not have. Cases that
    // widen the window past 6 rows set the two facts themselves.
    f.capacity.history_rows = nc_verify_legacy_rows;
    f.capacity.logits_rows = nc_verify_legacy_rows;
    f.capacity.act_rows = nc_verify_legacy_rows;
    f.capacity.history_record_rows_ok = false;
    f.capacity.lm_head_sliced_ok = false;
    return f;
}

bool same_request(const NcVerifyAdmission& a, const NcVerifyAdmission& b) {
    return a.capture_enabled == b.capture_enabled && a.n_gpus == b.n_gpus &&
           a.peer_device == b.peer_device && a.num_blocks == b.num_blocks && a.hidden == b.hidden &&
           a.requested_drafts == b.requested_drafts && a.max_chunk == b.max_chunk &&
           a.max_ctx == b.max_ctx && a.window_pos == b.window_pos && a.active_pos == b.active_pos &&
           a.gdp_layer_slots == b.gdp_layer_slots && a.gdp_layers_needed == b.gdp_layers_needed &&
           a.gdp_history_valid == b.gdp_history_valid && a.gdp_history == b.gdp_history &&
           a.mtp_active == b.mtp_active && a.lookup_active == b.lookup_active &&
           a.suffix_drafter_active == b.suffix_drafter_active &&
           a.greedy_target_compare == b.greedy_target_compare &&
           a.draft_cap_for_allocated_rows == b.draft_cap_for_allocated_rows;
}

bool same_window(const NcVerifyWindow& a, const NcVerifyWindow& b) {
    return a.base_pos == b.base_pos && a.drafts == b.drafts && a.vlen == b.vlen &&
           a.max_chunk == b.max_chunk && a.max_ctx == b.max_ctx &&
           a.gdp_layers == b.gdp_layers && a.gdp_history_layers == b.gdp_history_layers &&
           a.committed == b.committed && a.poisoned == b.poisoned;
}

bool same_result(const NcTargetVerifyResult& a, const NcTargetVerifyResult& b) {
    if (a.vlen != b.vlen || a.accepted != b.accepted || a.committed_rows != b.committed_rows) return false;
    for (int i = 0; i < nc_target_verify_draft_slots; ++i) {
        if (a.drafts[i] != b.drafts[i]) return false;
    }
    for (int i = 0; i < nc_target_verify_row_slots; ++i) {
        if (a.target_ids[i] != b.target_ids[i]) return false;
    }
    return true;
}

// A rejected build must not leave a half-filled request behind.
void expect_build_reject(const char* what, const NcTargetVerifyFacts& facts, const char* needle) {
    NcVerifyAdmission request;
    const NcVerifyAdmission untouched = request;
    std::string err;
    if (nc_target_verify_build_admission(facts, request, err)) {
        std::fprintf(stderr, "FAIL %s: the builder accepted a rejected case\n", what);
        ++g_failures;
        return;
    }
    if (err.empty() || err.rfind("target verify:", 0) != 0) {
        std::fprintf(stderr, "FAIL %s: error '%s' does not start with 'target verify:'\n", what, err.c_str());
        ++g_failures;
    }
    if (needle != nullptr && err.find(needle) == std::string::npos) {
        std::fprintf(stderr, "FAIL %s: error '%s' lacks '%s'\n", what, err.c_str(), needle);
        ++g_failures;
    }
    if (!same_request(request, untouched)) {
        std::fprintf(stderr, "FAIL %s: rejected build mutated the request\n", what);
        ++g_failures;
    }
}

// Stage 0: the row helper is the plan's one 6/16 mapping, and the live cap is untouched.
void test_row_helper_and_live_cap() {
    static_assert(nc_verify_rows_for(false) == nc_verify_legacy_rows,
                  "no opt-in keeps the 6-row path");
    static_assert(nc_verify_rows_for(true) == nc_max_verify_rows, "the opt-in selects the 16-row block");
    static_assert(nc_verify_rows_for(false) == 6, "the legacy path stays 6 rows");
    static_assert(nc_verify_rows_for(true) == 16, "the opt-in path stays 16 rows");
    static_assert(nc_verify_rows_for(true) - 1 == nc_max_verify_drafts_tensorfold,
                  "the opt-in rows and the 15-draft ceiling are one apart");
    static_assert(nc_verify_rows_for(false) - 1 == nc_max_verify_drafts_live,
                  "the 6-row path carries exactly the live cap");

    // The live cap is still 5: this lane adds the rows-for mapping and changes no limit.
    static_assert(nc_max_verify_drafts_live == 5, "nc_max_verify_drafts_live stays 5 in this change");
    static_assert(nc_max_verify_rows == 16, "nc_max_verify_rows stays 16 in this change");
    static_assert(nc_max_verify_drafts_tensorfold == 15, "the draft ceiling stays 15");

    CHECK(nc_verify_rows_for(false) == 6);
    CHECK(nc_verify_rows_for(true) == 16);
    // The default cap of nc_max_verify_drafts() is still the live 5, not the tensorfold 15.
    CHECK(nc_max_verify_drafts(15, 16) == nc_max_verify_drafts_live);
    CHECK(nc_max_verify_drafts(15, 16, nc_max_verify_drafts_tensorfold) == 15);
    std::puts("[PASS 0/19] rows_for maps the one opt-in to 6 or 16 and the live cap is still 5.");
}

// Stage 1: the result is plain data with pinned counters, extents and order.
void test_result_layout() {
    static_assert(std::is_trivially_copyable<NcTargetVerifyResult>::value,
                  "a result must be copyable plain data");
    static_assert(std::is_aggregate<NcTargetVerifyResult>::value, "a result stays an aggregate");
    static_assert(std::is_trivially_copyable<NcTargetVerifyFacts>::value, "facts are plain data");
    static_assert(std::is_aggregate<NcTargetVerifyFacts>::value, "facts stay an aggregate");

    static_assert(nc_target_verify_draft_slots == 15, "fifteen draft slots");
    static_assert(nc_target_verify_row_slots == 16, "sixteen row slots");
    static_assert(sizeof(NcTargetVerifyResult::drafts) == sizeof(int) * 15, "drafts holds 15 ints");
    static_assert(sizeof(NcTargetVerifyResult::target_ids) == sizeof(int32_t) * 16,
                  "target_ids holds 16 int32 ids");

    static_assert(offsetof(NcTargetVerifyResult, vlen) == 0, "vlen stays first");
    static_assert(offsetof(NcTargetVerifyResult, accepted) == 4, "accepted stays at 4");
    static_assert(offsetof(NcTargetVerifyResult, committed_rows) == 8, "committed_rows stays at 8");
    static_assert(offsetof(NcTargetVerifyResult, drafts) == 12, "drafts follows the counters");
    static_assert(offsetof(NcTargetVerifyResult, target_ids) == 72, "target_ids follows the 15 draft slots");
    static_assert(sizeof(NcTargetVerifyResult) == 136, "the result is 12 bytes of counters plus 60 plus 64");

    // The facts own nothing: every pointer they carry is a caller's, and copying them
    // cannot duplicate a resource. capacity is the tail by design - it is the one group
    // of facts a caller must state about its buffers rather than about its request.
    static_assert(sizeof(NcTargetVerifyFacts) ==
                      offsetof(NcTargetVerifyFacts, capacity) + sizeof(NcTargetVerifyCapacity),
                  "capacity must be the last member: nothing may be appended after it");
    static_assert(offsetof(NcTargetVerifyFacts, gdp_history) + sizeof(const NcVerifyGdpHistoryPointers*) <=
                      offsetof(NcTargetVerifyFacts, capacity),
                  "capacity follows the buffer table");
    static_assert(offsetof(NcTargetVerifyFacts, window_pos) + sizeof(int64_t) <=
                      offsetof(NcTargetVerifyFacts, active_pos),
                  "window_pos must precede active_pos");

    // The capacity struct is the "what exists" half, pinned so a field cannot be
    // inserted between the row counts and the two write-path assertions.
    static_assert(std::is_trivially_copyable<NcTargetVerifyCapacity>::value,
                  "capacity is plain data");
    static_assert(std::is_aggregate<NcTargetVerifyCapacity>::value, "capacity stays an aggregate");
    static_assert(offsetof(NcTargetVerifyCapacity, history_rows) == 0, "history_rows stays first");
    static_assert(offsetof(NcTargetVerifyCapacity, logits_rows) == 4, "logits_rows stays at 4");
    static_assert(offsetof(NcTargetVerifyCapacity, act_rows) == 8, "act_rows stays at 8");
    static_assert(offsetof(NcTargetVerifyCapacity, history_record_rows_ok) == 12,
                  "history_record_rows_ok directly follows the three row counts");
    static_assert(offsetof(NcTargetVerifyCapacity, lm_head_sliced_ok) == 13,
                  "lm_head_sliced_ok directly follows history_record_rows_ok");
    // The seam's hard bound is the live limit, not the TensorFold ceiling.
    static_assert(nc_target_verify_max_drafts == nc_max_verify_drafts_live,
                  "the seam supplies at most the live draft count");
    static_assert(nc_target_verify_max_drafts == 5, "the seam supplies at most 5 drafts in this tree");
    static_assert(nc_target_verify_max_drafts < nc_max_verify_drafts_tensorfold,
                  "the seam stays below the 15-draft ceiling while the device half is absent");

    NcTargetVerifyResult r;
    CHECK(r.vlen == 0 && r.accepted == 0 && r.committed_rows == 0);
    for (int i = 0; i < nc_target_verify_draft_slots; ++i) CHECK(r.drafts[i] == 0);
    for (int i = 0; i < nc_target_verify_row_slots; ++i) CHECK(r.target_ids[i] == 0);

    NcTargetVerifyFacts f;
    CHECK(!f.capture_enabled && !f.target_verify_opt_in);
    CHECK(f.peer_device == -1 && f.gdp_history == nullptr);
    CHECK(f.requested_drafts == 0 && f.window_pos == 0);
    std::puts("[PASS 1/19] the result and facts are plain aggregates with pinned layout and extents.");
}

// Stage 2: the builder translates every fact, and takes the cap from the opt-in.
void test_builder_maps_every_fact() {
    NcVerifyAdmission request;
    std::string err = "stale error from an earlier call";
    NcTargetVerifyFacts f = valid_facts();
    CHECK(nc_target_verify_build_admission(f, request, err));
    CHECK(err.empty());
    CHECK(request.capture_enabled == f.capture_enabled);
    CHECK(request.n_gpus == f.n_gpus);
    CHECK(request.peer_device == f.peer_device);
    CHECK(request.num_blocks == f.num_blocks);
    CHECK(request.hidden == f.hidden);
    CHECK(request.requested_drafts == f.requested_drafts);
    CHECK(request.max_chunk == f.max_chunk);
    CHECK(request.max_ctx == f.max_ctx);
    CHECK(request.window_pos == f.window_pos);
    CHECK(request.active_pos == f.active_pos);
    CHECK(request.gdp_layer_slots == f.gdp_layer_slots);
    CHECK(request.gdp_layers_needed == f.gdp_layers_needed);
    CHECK(request.gdp_history_valid == f.gdp_history_valid);
    CHECK(request.gdp_history == f.gdp_history);
    // No opt-in: the cap is the live 5, not the 15 the buffer ceiling names.
    CHECK(request.draft_cap_for_allocated_rows == nc_max_verify_drafts_live);
    // The exact greedy compare is what this seam is, so the builder states it. The three
    // draft-source flags have no field in the facts and stay "not active".
    CHECK(request.greedy_target_compare);
    CHECK(!request.mtp_active && !request.lookup_active && !request.suffix_drafter_active);
    std::puts("[PASS 2/19] the builder maps every engine fact and caps at 5 without the opt-in.");
}

// Stage 3: intent does NOT raise the cap. This is the B1 regression: an opt-in alone,
// with the tree's real 6-row buffers, must not admit 15 drafts.
void test_builder_opt_in_alone_does_not_raise_cap() {
    NcVerifyAdmission request;
    std::string err;

    // The auditor's exact case (probes/nc_target_verify_host_20261224/b1_regression.cpp):
    // opt_in=true, drafts=15, the rows the tree really has. Before the B1 repair this
    // admitted with cap 15 and a window of vlen 16; it must now be refused.
    NcTargetVerifyFacts f = valid_facts();
    f.target_verify_opt_in = true;
    f.requested_drafts = 15;
    f.max_chunk = nc_max_verify_rows;
    expect_build_reject("opt-in alone, fifteen drafts", f, "the buffers carry 6");
    {
        NcVerifyAdmission rejected;
        std::string why;
        CHECK(!nc_target_verify_build_admission(f, rejected, why));
        // The refusal names the rows actually stated, so a caller can see the buffers are
        // the gate rather than guess that the flag was wrong.
        CHECK(why.find("history=6, logits=6, act_q8=6") != std::string::npos);
        // The row refusal fires before the slicing one: too few rows is the fact that
        // decides this window, and the slicing refusal is reached below on its own.
        CHECK(why.find("needs 16 rows but the buffers carry 6") != std::string::npos);
    }

    // The opt-in with NO capacity stated at all is refused for the missing facts, not
    // silently given the plan's 16 rows.
    f = valid_facts();
    f.target_verify_opt_in = true;
    f.requested_drafts = 5;
    f.capacity = NcTargetVerifyCapacity{};
    expect_build_reject("opt-in with unstated rows", f, "cannot be inferred from the opt-in");

    // The seam's own hard bound is the live 5, and it is a compile-time wall.
    static_assert(nc_target_verify_max_drafts == 5, "the seam supplies at most 5 drafts");
    CHECK(nc_target_verify_max_drafts == nc_max_verify_drafts_live);

    // So the highest admitted count is 5 even with the opt-in set and rows claimed.
    f = valid_facts();
    f.target_verify_opt_in = true;
    f.requested_drafts = 5;
    f.max_chunk = nc_max_verify_rows;
    CHECK(nc_target_verify_build_admission(f, request, err));
    CHECK(request.draft_cap_for_allocated_rows == nc_target_verify_max_drafts);
    CHECK(request.draft_cap_for_allocated_rows == nc_max_verify_drafts_live);
    std::puts("[PASS 3/19] an opt-in alone cannot raise the cap: fifteen drafts are refused, five is the ceiling.");
}

// Stage 4: capture off, and a draft count below one.
void test_builder_capture_and_draft_count() {
    NcTargetVerifyFacts f = valid_facts();
    f.capture_enabled = false;
    expect_build_reject("capture disabled", f, "tap capture is not enabled");

    f = valid_facts();
    f.requested_drafts = 0;
    expect_build_reject("zero drafts", f, "needs at least one draft");

    f = valid_facts();
    f.requested_drafts = -3;
    expect_build_reject("negative drafts", f, "needs at least one draft");
    std::puts("[PASS 4/19] capture off and a draft count below one are refused.");
}

// Stage 5: the buffer table must exist and every needed layer must fill it.
void test_builder_gdp_buffers() {
    NcTargetVerifyFacts f = valid_facts();
    f.gdp_history = nullptr;
    expect_build_reject("null buffer table", f, "no GDP history buffer table is supplied");

    f = valid_facts();
    g_gdp_history[0].ssm_hist = nullptr;  // layer 0 is needed
    f.gdp_history = g_gdp_history;
    expect_build_reject("missing ssm history", f, "layer slot 0 has no ssm_hist history buffer");

    // A hole in a layer the pass does not advance is not a fact this window needs.
    f = valid_facts();
    g_gdp_history[1].q_conv_hist = nullptr;  // layer 1 is not in the mask
    f.gdp_history = g_gdp_history;
    NcVerifyAdmission request;
    std::string err;
    CHECK(nc_target_verify_build_admission(f, request, err));

    // Presence is not validity: a full table with an unset valid mask still builds, and
    // the planner is the one that refuses it.
    f = valid_facts();
    f.gdp_history_valid = 0x1ull;  // layer 2 declared but not valid
    CHECK(nc_target_verify_build_admission(f, request, err));
    NcVerifyWindow w;
    CHECK(!nc_target_verify_admit(f, w, err));
    CHECK(err.find("no valid GDP conv/ssm history for layer slot 2") != std::string::npos);
    std::puts("[PASS 5/19] a missing buffer is refused, an unused hole is not, and validity stays the planner's.");
}

// Stage 6: the layer mask and the slot count are bounded the planner's way.
void test_builder_layer_masks() {
    NcTargetVerifyFacts f = valid_facts();
    f.gdp_layer_slots = 0;
    expect_build_reject("zero slots", f, "gdp_layer_slots must be in 1..64");

    f = valid_facts();
    f.gdp_layer_slots = 65;
    expect_build_reject("sixty-five slots", f, "gdp_layer_slots must be in 1..64");

    f = valid_facts();
    f.gdp_layers_needed = 0;
    expect_build_reject("no layer declared", f, "no GDP layer is declared");

    f = valid_facts();
    f.gdp_layer_slots = 2;
    f.gdp_layers_needed = 0x5ull;  // bit 2 is outside two slots
    f.gdp_history_valid = 0x5ull;
    expect_build_reject("needed bit outside the slots", f, "lies outside the declared 2 layer slots");

    f = valid_facts();
    f.gdp_layer_slots = 2;
    f.gdp_layers_needed = 0x1ull;
    f.gdp_history_valid = 0x4ull;  // valid bit outside the slots, needed bit not
    expect_build_reject("valid bit outside the slots", f, "lies outside the declared 2 layer slots");

    // 64 slots is the last count, and the range mask must not shift by 64.
    f = valid_facts();
    f.gdp_layer_slots = 64;
    f.gdp_layers_needed = 0x1ull;
    f.gdp_history_valid = 0x1ull;
    NcVerifyAdmission request;
    std::string err;
    CHECK(nc_target_verify_build_admission(f, request, err));
    f.gdp_layers_needed = 0x8000000000000000ull;  // bit 63 is inside 64 slots
    f.gdp_history_valid = f.gdp_layers_needed;
    CHECK(nc_target_verify_build_admission(f, request, err));
    std::puts("[PASS 6/19] the layer masks are bounded to the declared slots at both ends of 1..64.");
}

// Stage 7: the window base is one fact stated twice, and it cannot be negative.
void test_builder_window_base() {
    NcTargetVerifyFacts f = valid_facts();
    f.active_pos = 1001;
    expect_build_reject("base does not match the live position", f, "does not match the live position");

    f = valid_facts();
    f.window_pos = -1;
    f.active_pos = -1;
    expect_build_reject("negative base", f, "window base must not be negative");

    f = valid_facts();
    f.window_pos = 0;
    f.active_pos = 0;
    NcVerifyAdmission request;
    std::string err;
    CHECK(nc_target_verify_build_admission(f, request, err));
    std::puts("[PASS 7/19] a mismatched or negative window base is refused before any request is written.");
}

// Stage 8: end to end through the builder, the answer follows the capacity facts.
// The 16-row capability itself is proven separately, with explicit planner fixtures, so
// this stage stays honest about what the tree can do today.
void test_admit_end_to_end() {
    NcVerifyWindow w;
    std::string err = "stale error from an earlier call";
    NcTargetVerifyFacts f = valid_facts();
    f.requested_drafts = 5;
    f.max_chunk = nc_max_verify_rows;
    CHECK(nc_target_verify_admit(f, w, err));
    CHECK(err.empty());
    CHECK(w.base_pos == f.window_pos && w.drafts == 5 && w.vlen == 6);
    CHECK(w.gdp_layers == f.gdp_layers_needed);
    CHECK(w.gdp_history_layers == 2);
    CHECK(!w.committed && !w.poisoned);

    // The same facts at one draft, so the bottom of the admitted range is exercised too.
    f.requested_drafts = 1;
    NcVerifyWindow w1;
    CHECK(nc_target_verify_admit(f, w1, err));
    CHECK(w1.drafts == 1 && w1.vlen == 2);

    // Six drafts is one past what the stated 6-row buffers carry, whether or not the
    // caller claims the 16-row intent.
    for (int opt_in = 0; opt_in < 2; ++opt_in) {
        f = valid_facts();
        f.target_verify_opt_in = (opt_in == 1);
        f.requested_drafts = 6;
        f.max_chunk = nc_max_verify_rows;
        NcVerifyWindow w6;
        const NcVerifyWindow untouched = w6;
        CHECK(!nc_target_verify_admit(f, w6, err));
        CHECK(err.find("the buffers carry 6") != std::string::npos);
        CHECK(same_window(w6, untouched));
    }
    std::puts("[PASS 8/19] end to end the builder admits 1..5 drafts and refuses 6 with or without the opt-in.");
}

// Stage 9: the builder translates and does not judge - the planner still refuses.
void test_builder_does_not_judge() {
    NcVerifyAdmission request;
    std::string err;

    // The builder states the exact greedy compare because that compare is what this
    // seam is, but the planner still judges the field: a caller that builds a request
    // and then clears it is refused, so the rule did not move into this header.
    NcTargetVerifyFacts f = valid_facts();
    CHECK(nc_target_verify_build_admission(f, request, err));
    CHECK(request.greedy_target_compare);
    request.greedy_target_compare = false;
    NcVerifyWindow w;
    CHECK(!nc_verify_admit(request, w, err));
    CHECK(err.find("not the exact greedy compare") != std::string::npos);

    // The same holds for the draft sources, which this seam has no field for: a caller
    // cannot request MTP, lookup or suffix drafting through the facts, and the planner
    // refuses such a request if one is assembled by hand.
    f = valid_facts();
    CHECK(nc_target_verify_build_admission(f, request, err));
    request.mtp_active = true;
    NcVerifyWindow wm;
    CHECK(!nc_verify_admit(request, wm, err));
    CHECK(err.find("the MTP head is active") != std::string::npos);

    // A window the builder accepts can still break the planner's one-chunk bound.
    f = valid_facts();
    f.requested_drafts = 4;
    f.max_chunk = 4;  // Vlen 5 would need two chunks
    CHECK(nc_target_verify_build_admission(f, request, err));
    NcVerifyWindow w2;
    CHECK(!nc_target_verify_admit(f, w2, err));
    CHECK(err.find("one-chunk limit") != std::string::npos);

    // And the pinned capture geometry, which the builder does not restate.
    f = valid_facts();
    f.hidden = 4096;
    CHECK(nc_target_verify_build_admission(f, request, err));
    NcVerifyWindow w3;
    CHECK(!nc_target_verify_admit(f, w3, err));
    CHECK(err.find("hidden=3072") != std::string::npos);
    std::puts("[PASS 9/19] the builder translates only; the planner still owns geometry, chunk and target rules.");
}

// Stage 10: the exact greedy compare accepts the matching prefix and the bonus row.
void test_greedy_compare_full_match() {
    const int drafts[3] = {10, 11, 12};
    const int32_t target[4] = {10, 11, 12, 99};
    NcTargetVerifyResult r;
    std::string err = "stale error from an earlier call";
    CHECK(nc_target_verify_greedy_compare(drafts, 3, target, 4, r, err));
    CHECK(err.empty());
    CHECK(r.vlen == 4);
    CHECK(r.accepted == 3);
    CHECK(r.committed_rows == 4);
    CHECK(r.drafts[0] == 10 && r.drafts[1] == 11 && r.drafts[2] == 12);
    CHECK(r.target_ids[0] == 10 && r.target_ids[3] == 99);
    // The rows past the compared prefix stay 0, so the arrays are self-describing.
    for (int i = 3; i < nc_target_verify_draft_slots; ++i) CHECK(r.drafts[i] == 0);
    for (int i = 4; i < nc_target_verify_row_slots; ++i) CHECK(r.target_ids[i] == 0);

    // Careful with the bonus entry: it is copied into the result here, on a full match, and
    // stage 11 shows it is copied on a mismatch too - the copy is unconditional. What a full
    // match decides is only that target_ids[accepted], the next id after the accepted prefix,
    // is the bonus token's prediction a caller may append. committed_rows counts the base row
    // plus one row per accepted draft.
    CHECK(r.committed_rows == r.accepted + 1);
    CHECK(r.accepted == r.vlen - 1);  // a full match accepts every draft it compared
    std::puts("[PASS 10/19] a full match accepts every draft; all vlen ids are copied, the bonus entry included.");
}

// Stage 11: a mismatch stops the walk and fixes committed_rows at accepted + 1.
void test_greedy_compare_partial() {
    const int drafts[5] = {10, 11, 12, 13, 14};

    // First draft wrong: nothing is accepted and the correction is the base row's token.
    {
        const int32_t target[6] = {7, 11, 12, 13, 14, 21};
        NcTargetVerifyResult r;
        std::string err;
        CHECK(nc_target_verify_greedy_compare(drafts, 5, target, 6, r, err));
        CHECK(r.accepted == 0);
        CHECK(r.committed_rows == 1);
        CHECK(r.vlen == 6);
    }
    // Third draft wrong: two accepted, the third row is the correction.
    {
        const int32_t target[6] = {10, 11, 99, 13, 14, 21};
        NcTargetVerifyResult r;
        std::string err;
        CHECK(nc_target_verify_greedy_compare(drafts, 5, target, 6, r, err));
        CHECK(r.accepted == 2);
        CHECK(r.committed_rows == 3);
        CHECK(r.target_ids[2] == 99);
    }
    // A single draft is the smallest window the compare accepts.
    {
        const int one[1] = {10};
        const int32_t target[2] = {10, 21};
        NcTargetVerifyResult r;
        std::string err;
        CHECK(nc_target_verify_greedy_compare(one, 1, target, 2, r, err));
        CHECK(r.accepted == 1 && r.committed_rows == 2);
        const int32_t miss[2] = {7, 21};
        CHECK(nc_target_verify_greedy_compare(one, 1, miss, 2, r, err));
        CHECK(r.accepted == 0 && r.committed_rows == 1);
    }
    // Fifteen drafts is the largest window the compare accepts.
    {
        int many[15];
        int32_t target[16];
        for (int i = 0; i < 15; ++i) many[i] = 100 + i;
        for (int i = 0; i < 15; ++i) target[i] = 100 + i;
        target[15] = 777;
        NcTargetVerifyResult r;
        std::string err;
        CHECK(nc_target_verify_greedy_compare(many, 15, target, 16, r, err));
        CHECK(r.accepted == 15 && r.committed_rows == 16);
        CHECK(r.target_ids[15] == 777);
    }
    // The bonus entry is COPIED even when the walk stops early, and the correction a caller
    // takes is a different token. This is the case that makes the distinction load-bearing: a
    // caller that appended target_ids[accepted] on a mismatch would append the bonus entry, so
    // the two indices have to be told apart here rather than described in prose.
    {
        // Draft 2 (value 12) is wrong: accepted stops at 2, and the correction is
        // target_ids[accepted] = target_ids[2] = 99 - the rejected row's own prediction.
        const int32_t target[6] = {10, 11, 99, 13, 14, 777};
        NcTargetVerifyResult r;
        std::string err;
        CHECK(nc_target_verify_greedy_compare(drafts, 5, target, 6, r, err));
        CHECK(r.accepted == 2);
        CHECK(r.committed_rows == 3);
        // All six ids were copied, the tail included, despite the early stop.
        CHECK(r.vlen == 6);
        for (int i = 0; i < 6; ++i) CHECK(r.target_ids[i] == target[i]);
        // The distinctive bonus entry survived the mismatch untouched...
        CHECK(r.target_ids[5] == 777);
        // ...and it is NOT the correction: index accepted selects the rejected row's token.
        CHECK(r.target_ids[r.accepted] == 99);
        CHECK(r.target_ids[r.accepted] != r.target_ids[5]);
        // The bonus index is the row one past the last compared draft, never the correction
        // index, so a caller reaching for a correction cannot land on it by accident.
        CHECK(r.accepted + 1 != 5);
    }
    // The same distinction at the smallest window: one draft, one mismatch, and the bonus
    // entry (index 1) is still copied while the correction is index 0.
    {
        const int one[1] = {10};
        const int32_t target[2] = {7, 321};
        NcTargetVerifyResult r;
        std::string err;
        CHECK(nc_target_verify_greedy_compare(one, 1, target, 2, r, err));
        CHECK(r.accepted == 0 && r.committed_rows == 1);
        CHECK(r.target_ids[0] == 7 && r.target_ids[1] == 321);
        CHECK(r.target_ids[r.accepted] == 7);   // correction: the base row's own prediction
        CHECK(r.target_ids[r.accepted] != r.target_ids[1]);  // not the bonus entry
    }
    // And on a full match the bonus entry IS what the next index selects, which is the
    // complement of the two cases above and keeps both readings pinned.
    {
        const int32_t target[6] = {10, 11, 12, 13, 14, 777};
        NcTargetVerifyResult r;
        std::string err;
        CHECK(nc_target_verify_greedy_compare(drafts, 5, target, 6, r, err));
        CHECK(r.accepted == 5 && r.committed_rows == 6);
        CHECK(r.target_ids[r.accepted] == 777);  // full match: next id is the bonus token
    }
    std::puts("[PASS 11/19] the compare stops at the first mismatch; every id is copied, and the next id is the bonus only on a full match.");
}

// Stage 12: the compare fails closed and never writes a partial result.
void test_greedy_compare_failures() {
    const int drafts[3] = {10, 11, 12};
    const int32_t target[4] = {10, 11, 12, 99};
    NcTargetVerifyResult r;
    const NcTargetVerifyResult untouched = r;
    std::string err;

    CHECK(!nc_target_verify_greedy_compare(nullptr, 3, target, 4, r, err));
    CHECK(err.find("draft list is null") != std::string::npos);
    CHECK(!nc_target_verify_greedy_compare(drafts, 3, nullptr, 4, r, err));
    CHECK(err.find("target id list is null") != std::string::npos);
    CHECK(!nc_target_verify_greedy_compare(drafts, 0, target, 1, r, err));
    CHECK(err.find("outside 1..15") != std::string::npos);
    CHECK(!nc_target_verify_greedy_compare(drafts, 16, target, 17, r, err));
    CHECK(err.find("outside 1..15") != std::string::npos);
    // vlen must describe the drafts plus the base row, so a short read is refused rather
    // than comparing a draft against a row that was never produced.
    CHECK(!nc_target_verify_greedy_compare(drafts, 3, target, 3, r, err));
    CHECK(err.find("does not describe 3 drafts plus the base row") != std::string::npos);
    CHECK(!nc_target_verify_greedy_compare(drafts, 3, target, 5, r, err));
    CHECK(err.find("does not describe 3 drafts plus the base row") != std::string::npos);
    // Every one of those refusals must leave the result as it was, so a caller that
    // ignores the error cannot publish a partially compared window.
    CHECK(same_result(r, untouched));
    std::puts("[PASS 12/19] the compare refuses null arrays, an out-of-range draft count and a bad vlen.");
}

// Stage 13: a compare result is what the planner's commit takes, unchanged.
void test_commit_translation() {
    // The builder leaves greedy_target_compare unset, so state it for the planner the
    // way an engine caller would have to.
    std::string err;
    NcTargetVerifyFacts f = valid_facts();
    f.requested_drafts = 3;
    NcVerifyAdmission request;
    CHECK(nc_target_verify_build_admission(f, request, err));
    request.greedy_target_compare = true;
    NcVerifyWindow w2;
    CHECK(nc_verify_admit(request, w2, err));

    const int drafts[3] = {10, 11, 42};
    const int32_t target[4] = {10, 11, 99, 99};
    NcTargetVerifyResult r;
    CHECK(nc_target_verify_greedy_compare(drafts, 3, target, 4, r, err));
    CHECK(r.accepted == 2 && r.committed_rows == 3);

    NcVerifyCommit c;
    CHECK(nc_target_verify_commit(r, w2, true, c, err));
    CHECK(c.accepted == r.accepted);
    CHECK(c.committed_rows == r.committed_rows);
    CHECK(c.tap_row_count == r.committed_rows);
    CHECK(c.tap_pos_first == w2.base_pos);
    CHECK(c.commit_pos == w2.base_pos + r.committed_rows);

    // The window is now committed, so the same object refuses a second commit - the
    // translation does not bypass the planner's per-object guard.
    NcVerifyCommit c2;
    CHECK(!nc_target_verify_commit(r, w2, true, c2, err));
    std::puts("[PASS 13/19] a compare result commits through the planner and the guard still holds.");
}

// Stage 15 (B1, re-cut for the adjudicated width split): the multi-row facts gate ONLY a
// window wider than the legacy 6 rows, and the seam still cannot carry one, so a caller
// can neither skip the write-path assertions for a wide pass nor be refused a legacy pass
// for facts it does not need.
void test_capacity_facts_gate_independently() {
    NcVerifyAdmission request;
    std::string err;

    // The predicate is the one place the width question is answered, so its boundary is
    // pinned first: 1..6 rows is the legacy path, 7 and above is the multi-row path.
    static_assert(!nc_target_verify_needs_multi_row_path(1), "one row is the legacy path");
    static_assert(!nc_target_verify_needs_multi_row_path(6), "six rows is the legacy path");
    static_assert(nc_target_verify_needs_multi_row_path(7), "seven rows leaves the legacy path");
    static_assert(nc_target_verify_needs_multi_row_path(16), "the 16-row block is the wide path");
    CHECK(!nc_target_verify_needs_multi_row_path(0));
    CHECK(!nc_target_verify_needs_multi_row_path(nc_verify_legacy_rows));
    CHECK(nc_target_verify_needs_multi_row_path(nc_verify_legacy_rows + 1));
    CHECK(nc_target_verify_needs_multi_row_path(nc_max_verify_rows));

    // A legacy 6-row window on the tree's real 6-row buffers, with BOTH multi-row facts
    // false, is admitted. That is the point of the adjudication: this pass uses the
    // existing GEMV/head route and needs no vocabulary slicing and no multi-row parity
    // claim, so demanding one would refuse a window the engine already serves.
    NcTargetVerifyFacts f = valid_facts();
    f.target_verify_opt_in = false;
    f.requested_drafts = 5;
    f.max_chunk = nc_max_verify_rows;
    CHECK(f.capacity.history_rows == nc_verify_legacy_rows);
    CHECK(!f.capacity.history_record_rows_ok && !f.capacity.lm_head_sliced_ok);
    CHECK(nc_target_verify_build_admission(f, request, err));
    CHECK(request.draft_cap_for_allocated_rows == nc_target_verify_max_drafts);
    // The same at the smallest window, and at the largest the legacy path carries.
    for (int drafts = 1; drafts <= nc_max_verify_drafts_live; ++drafts) {
        NcTargetVerifyFacts g = valid_facts();
        g.requested_drafts = drafts;
        NcVerifyWindow w;
        CHECK(nc_target_verify_admit(g, w, err));
        CHECK(w.drafts == drafts && w.vlen == drafts + 1);
    }

    // Wider than 6 rows the facts are required. Rows are claimed to exist (16), and the
    // request is 7 drafts - a 8-row window - so the write path is what decides.
    f = valid_facts();
    f.target_verify_opt_in = true;
    f.requested_drafts = 7;
    f.max_chunk = nc_max_verify_rows;
    f.capacity.history_rows = nc_max_verify_rows;
    f.capacity.logits_rows = nc_max_verify_rows;
    f.capacity.act_rows = nc_max_verify_rows;
    f.capacity.history_record_rows_ok = false;
    f.capacity.lm_head_sliced_ok = true;
    expect_build_reject("wide window, recording not widened", f, "not widened past T <= 6");

    // The head-parity fact on its own, with the recording gate stated wide.
    f.capacity.history_record_rows_ok = true;
    f.capacity.lm_head_sliced_ok = false;
    expect_build_reject("wide window, head path not at parity", f, "not verified at parity");

    // Both facts stated wide, 16 rows claimed: still refused, because the live wall is 5
    // drafts and an 8-row window is past it. The wide facts never buy a wider window.
    f.capacity.lm_head_sliced_ok = true;
    expect_build_reject("wide window, every fact stated", f, "exceed the 5 draft slots this seam supplies");
    {
        NcVerifyAdmission rejected;
        std::string why;
        CHECK(!nc_target_verify_build_admission(f, rejected, why));
        // The wide facts were consulted and satisfied; the cap is what refuses.
        CHECK(why.find("not widened past T <= 6") == std::string::npos);
        CHECK(why.find("actual rows=16") != std::string::npos);
        CHECK(why.find("live bound=5") != std::string::npos);
    }

    // Every capacity fact wide open, opt-in set: still refused, because the seam's hard
    // bound is the live 5 regardless of what the caller claims. This is the case the
    // auditor measured: below the B1 repair it admitted 15 drafts. Both multi-row facts
    // are stated true here, so the refusal is unambiguously the cap and not the gate.
    f = valid_facts();
    f.target_verify_opt_in = true;
    f.requested_drafts = 15;
    f.max_chunk = nc_max_verify_rows;
    f.capacity.history_rows = nc_max_verify_rows;
    f.capacity.logits_rows = nc_max_verify_rows;
    f.capacity.act_rows = nc_max_verify_rows;
    f.capacity.history_record_rows_ok = true;
    f.capacity.lm_head_sliced_ok = true;
    expect_build_reject("everything claimed, fifteen drafts", f, "exceed the 5 draft slots this seam supplies");
    {
        NcVerifyAdmission rejected;
        std::string why;
        CHECK(!nc_target_verify_build_admission(f, rejected, why));
        CHECK(why.find("actual rows=16") != std::string::npos);
        CHECK(why.find("live bound=5") != std::string::npos);
        // The cap message names what a wider window would need, so a caller reading it
        // is told the truth about the head path rather than about slicing that this
        // header no longer requires at any width it can supply.
        CHECK(why.find("a head path verified at parity") != std::string::npos);
        CHECK(why.find("sliced lm_head") == std::string::npos);
    }
    // Six drafts is refused the same way: the bound is below 6, not just below 16.
    f.requested_drafts = 6;
    expect_build_reject("everything claimed, six drafts", f, "exceed the 5 draft slots this seam supplies");

    // Five drafts with the same wide-open facts is admitted, so the wall is at 5 and not
    // lower, and the cap it supplies is the live cap rather than the claim.
    f.requested_drafts = 5;
    CHECK(nc_target_verify_build_admission(f, request, err));
    CHECK(request.draft_cap_for_allocated_rows == nc_target_verify_max_drafts);
    CHECK(request.draft_cap_for_allocated_rows == nc_max_verify_drafts_live);

    // Five drafts on 16 claimed rows is the widest window this seam is allowed to hand
    // over, and it is still the legacy 6-row path - so it must not require the two
    // multi-row facts either. Stated false here on purpose.
    f.capacity.history_record_rows_ok = false;
    f.capacity.lm_head_sliced_ok = false;
    CHECK(nc_target_verify_build_admission(f, request, err));
    CHECK(request.requested_drafts == 5);

    // The wall is what stops the window widening, not the facts: 6 drafts is refused even
    // with both facts true and 16 rows claimed, and the refusal names the cap.
    f.capacity.history_record_rows_ok = true;
    f.capacity.lm_head_sliced_ok = true;
    f.requested_drafts = 6;
    expect_build_reject("five-plus-one drafts, every fact stated", f,
                        "exceed the 5 draft slots this seam supplies");

    // The opt-in never widens anything: with it set and only 6 rows allocated, 6 drafts is
    // refused for the rows, so the planned-rows term is inert above the live bound.
    f = valid_facts();
    f.target_verify_opt_in = true;
    f.requested_drafts = 6;
    f.max_chunk = nc_max_verify_rows;
    expect_build_reject("opt-in, six rows, six drafts", f, "the buffers carry 6");

    // A small allocation still bounds the window even when the intent and the write path
    // are stated wide: the scarcest buffer decides, so 5 drafts is refused on 4 rows.
    f = valid_facts();
    f.requested_drafts = 5;
    f.capacity.history_rows = 4;
    expect_build_reject("history too small", f, "the buffers carry 4");
    // And an unstated single buffer is "not stated", never "wide".
    f = valid_facts();
    f.capacity.logits_rows = 0;
    expect_build_reject("logits rows unstated", f, "the allocated rows are not stated");
    f = valid_facts();
    f.capacity.act_rows = -2;
    expect_build_reject("act rows negative", f, "the allocated rows are not stated");

    // The matrix the adjudication turns on, stated once as a sweep. Every case here has
    // BOTH multi-row facts false, because the question is only whether the WIDTH decides.
    //   rows 1..6  -> legacy path, admitted: the facts are never read.
    //   rows 7+    -> multi-row path, refused for the missing facts (or, once stated, for
    //                 the live cap).
    for (int drafts = 1; drafts <= nc_max_verify_drafts_live; ++drafts) {
        // 6-row buffers, exactly what the tree has: admitted at the legacy width.
        NcTargetVerifyFacts g = valid_facts();
        g.requested_drafts = drafts;
        g.capacity.history_record_rows_ok = false;
        g.capacity.lm_head_sliced_ok = false;
        NcVerifyWindow w;
        CHECK(nc_target_verify_admit(g, w, err));
        CHECK(w.drafts == drafts && w.vlen == drafts + 1);

        // The same count on 16 claimed rows and the same false facts: still admitted,
        // because the window is still 6 rows or fewer. A wide allocation does not drag a
        // caller onto the multi-row path; only a wide WINDOW does.
        NcTargetVerifyFacts h = valid_facts();
        h.requested_drafts = drafts;
        h.capacity.history_rows = nc_max_verify_rows;
        h.capacity.logits_rows = nc_max_verify_rows;
        h.capacity.act_rows = nc_max_verify_rows;
        h.capacity.history_record_rows_ok = false;
        h.capacity.lm_head_sliced_ok = false;
        NcVerifyWindow wh;
        CHECK(nc_target_verify_admit(h, wh, err));
        CHECK(wh.drafts == drafts && wh.vlen == drafts + 1);
    }
    // One row past the legacy width, on 16 claimed rows, both facts false: the gate is
    // what refuses, and it names the recording side first.
    {
        NcTargetVerifyFacts g = valid_facts();
        g.requested_drafts = nc_verify_legacy_rows;  // 6 drafts -> 7 rows, one past legacy
        g.capacity.history_rows = nc_max_verify_rows;
        g.capacity.logits_rows = nc_max_verify_rows;
        g.capacity.act_rows = nc_max_verify_rows;
        g.capacity.history_record_rows_ok = false;
        g.capacity.lm_head_sliced_ok = false;
        expect_build_reject("7 rows, no multi-row facts", g, "not widened past T <= 6");
        // With the recording fact alone it is the head parity that refuses.
        g.capacity.history_record_rows_ok = true;
        expect_build_reject("7 rows, recording only", g, "not verified at parity");
        // With both it is the cap, so the two gates are distinguishable from the wall.
        g.capacity.lm_head_sliced_ok = true;
        expect_build_reject("7 rows, both facts", g, "exceed the 5 draft slots this seam supplies");
    }

    // The helper reports the minimum of the three, and 0 for anything unstated.
    NcTargetVerifyCapacity cap;
    CHECK(nc_target_verify_actual_rows(cap) == 0);
    cap.history_rows = 16;
    cap.logits_rows = 8;
    cap.act_rows = 12;
    CHECK(nc_target_verify_actual_rows(cap) == 8);
    cap.logits_rows = 32;
    CHECK(nc_target_verify_actual_rows(cap) == 12);
    cap.act_rows = 0;
    CHECK(nc_target_verify_actual_rows(cap) == 0);
    std::puts("[PASS 15/19] a window of 6 rows or fewer needs no multi-row facts; wider ones do, and still lose to the 5-draft wall.");
}

// Stage 16 (new, B1): the 16-row path stays covered as a PLANNER capability, with an
// explicit hand-built request, so the seam's hard bound does not cost us the coverage of
// what a widened device half would allow. Nothing here goes through the builder, so the
// two facts stay separate: the planner can do 16 rows, the seam does not supply them yet.
void test_sixteen_row_capability_stays_covered() {
    // A full 16-row window built directly for the planner, at position 0 so the context
    // bound is exactly the block.
    NcVerifyAdmission wide;
    wide.capture_enabled = true;
    wide.n_gpus = 1;
    wide.peer_device = -1;
    wide.num_blocks = 40;
    wide.hidden = 3072;
    wide.requested_drafts = nc_max_verify_drafts_tensorfold;
    wide.max_chunk = nc_max_verify_rows;
    wide.max_ctx = nc_max_verify_rows;
    wide.window_pos = 0;
    wide.active_pos = 0;
    wide.gdp_layer_slots = 32;
    wide.gdp_layers_needed = 0x5ull;
    wide.gdp_history_valid = 0x5ull;
    fill_gdp_history();
    wide.gdp_history = g_gdp_history;
    wide.greedy_target_compare = true;
    wide.draft_cap_for_allocated_rows = nc_max_verify_drafts_tensorfold;

    NcVerifyWindow w;
    std::string err;
    CHECK(nc_verify_admit(wide, w, err));
    CHECK(w.drafts == 15 && w.vlen == 16);
    CHECK(w.base_pos == 0 && w.base_pos + w.vlen == wide.max_ctx);

    // Sixteen drafts is still one past the ceiling, so the planner itself is the bound
    // here - not the seam.
    wide.requested_drafts = 16;
    NcVerifyWindow w16;
    const NcVerifyWindow untouched = w16;
    CHECK(!nc_verify_admit(wide, w16, err));
    CHECK(err.find("one-chunk limit 15") != std::string::npos);
    CHECK(same_window(w16, untouched));

    // The compare and commit of a 15-draft window stay covered through the same explicit
    // fixture, so a full 16-row pass is exercised end to end at the planner level.
    int drafts[15];
    int32_t target[16];
    for (int i = 0; i < 15; ++i) drafts[i] = 500 + i;
    for (int i = 0; i < 15; ++i) target[i] = 500 + i;
    target[15] = 999;
    NcTargetVerifyResult r;
    CHECK(nc_target_verify_greedy_compare(drafts, 15, target, 16, r, err));
    CHECK(r.accepted == 15 && r.committed_rows == 16);

    wide.requested_drafts = nc_max_verify_drafts_tensorfold;
    NcVerifyWindow wfull;
    CHECK(nc_verify_admit(wide, wfull, err));
    NcVerifyCommit c;
    CHECK(nc_target_verify_commit(r, wfull, true, c, err));
    CHECK(c.accepted == 15 && c.committed_rows == 16);
    CHECK(c.commit_pos == 16);

    // A fabricated cap above the ceiling is clamped DOWN by the planner, and the refusal
    // names the cap actually in force, so a caller cannot widen the planner by lying about
    // its allocations (audit O2's coverage-placement note).
    wide.draft_cap_for_allocated_rows = nc_max_verify_rows;  // 16, one past the ceiling
    wide.requested_drafts = nc_max_verify_drafts_tensorfold;
    NcVerifyWindow wclamp;
    CHECK(nc_verify_admit(wide, wclamp, err));
    CHECK(wclamp.drafts == nc_max_verify_drafts_tensorfold);
    wide.draft_cap_for_allocated_rows = INT_MAX;
    wide.requested_drafts = nc_max_verify_drafts_tensorfold + 1;
    NcVerifyWindow wclamp2;
    CHECK(!nc_verify_admit(wide, wclamp2, err));
    CHECK(err.find("live cap=15") != std::string::npos);
    wide.draft_cap_for_allocated_rows = nc_max_verify_drafts_tensorfold;

    // The contrast that keeps B1 visible: the same 16-row request is refused through the
    // builder, which is what makes this stage a capability fixture and not a gate bypass.
    NcTargetVerifyFacts f = valid_facts();
    f.target_verify_opt_in = true;
    f.requested_drafts = 15;
    f.max_chunk = nc_max_verify_rows;
    f.max_ctx = nc_max_verify_rows;
    f.window_pos = 0;
    f.active_pos = 0;
    f.capacity.history_rows = nc_max_verify_rows;
    f.capacity.logits_rows = nc_max_verify_rows;
    f.capacity.act_rows = nc_max_verify_rows;
    // Both multi-row facts are stated, so the refusal below is the live cap and nothing
    // else: this stage is about the wall, not about the write path. Without them the
    // 16-row request would stop at the write-path gate instead, which stage 15 shows.
    f.capacity.history_record_rows_ok = true;
    f.capacity.lm_head_sliced_ok = true;
    NcVerifyWindow wb;
    CHECK(!nc_target_verify_admit(f, wb, err));
    CHECK(err.find("5 draft slots this seam supplies") != std::string::npos);
    std::puts("[PASS 16/19] a hand-built 16-row planner fixture still verifies and commits; the seam refuses it.");
}

// Stage 17 (new, B2): every extreme draft count is refused BY VALUE, before any arithmetic
// touches it. The builder used to compute requested_drafts + 1 before bounding the count,
// so INT_MAX signed-overflowed (audit B2, measured under clang -fsanitize=undefined,integer).
// Nothing here may reach an addition: each of these counts is refused as stated.
void test_extreme_draft_counts_refused_before_arithmetic() {
    NcVerifyAdmission request;

    // INT_MAX is the measured case. It must be refused with the count quoted back, and the
    // arithmetic that used to overflow must not be reached at all.
    NcTargetVerifyFacts f = valid_facts();
    f.requested_drafts = INT_MAX;
    {
        const NcVerifyAdmission untouched = request;
        std::string err;
        CHECK(!nc_target_verify_build_admission(f, request, err));
        CHECK(err.find("drafts=" + std::to_string(INT_MAX)) != std::string::npos);
        CHECK(err.find("exceed the 15 draft slots") != std::string::npos);
        CHECK(err.find("refused as stated, not clamped") != std::string::npos);
        CHECK(same_request(request, untouched));
    }
    // One below INT_MAX must give the same refusal, so the boundary is the count and not
    // the overflow wrapping round to something that looks in range.
    f.requested_drafts = INT_MAX - 1;
    {
        std::string err;
        CHECK(!nc_target_verify_build_admission(f, request, err));
        CHECK(err.find("exceed the 15 draft slots") != std::string::npos);
    }
    // The rest of the extreme values, all refused, none reachable as a valid window.
    for (int count : {16, 17, 4096, INT_MAX / 2, INT_MAX}) {
        NcTargetVerifyFacts g = valid_facts();
        g.target_verify_opt_in = true;
        g.requested_drafts = count;
        g.max_chunk = nc_max_verify_rows;
        g.capacity.history_rows = nc_max_verify_rows;
        g.capacity.logits_rows = nc_max_verify_rows;
        g.capacity.act_rows = nc_max_verify_rows;
        std::string err;
        NcVerifyAdmission local;
        const NcVerifyAdmission before = local;
        CHECK(!nc_target_verify_build_admission(g, local, err));
        CHECK(!err.empty());
        CHECK(same_request(local, before));
    }
    // The lower extreme keeps its own message, so a nonsense count is still reported as
    // what it is rather than as an overflow or a cap failure.
    f = valid_facts();
    f.requested_drafts = INT_MIN;
    {
        std::string err;
        CHECK(!nc_target_verify_build_admission(f, request, err));
        CHECK(err.find("needs at least one draft") != std::string::npos);
        CHECK(err.find(std::to_string(INT_MIN)) != std::string::npos);
    }

    // The window is untouched on every one of those refusals: a caller that drops the
    // error must not be able to admit a window built from a wrapped count.
    NcVerifyWindow w;
    const NcVerifyWindow untouched_window = w;
    f = valid_facts();
    f.requested_drafts = INT_MAX;
    std::string err;
    CHECK(!nc_target_verify_admit(f, w, err));
    CHECK(same_window(w, untouched_window));

    // And the valid boundary is still exactly where it was: 15 is the ceiling the planner
    // serves, 5 is what this seam supplies, and both still behave.
    static_assert(nc_target_verify_draft_slots == 15, "the count ceiling a window can carry is 15");
    f = valid_facts();
    f.requested_drafts = 5;
    CHECK(nc_target_verify_build_admission(f, request, err));
    CHECK(request.draft_cap_for_allocated_rows == nc_max_verify_drafts_live);
    std::puts("[PASS 17/19] INT_MAX and every other extreme draft count are refused by value, before any arithmetic.");
}

// Stage 14: the facts structure is filled by member name, and nothing in it is defaulted
// in a way that would admit a window by omission.
void test_facts_defaults_fail_closed() {
    NcTargetVerifyFacts f;  // all defaults
    NcVerifyAdmission request;
    std::string err;
    // Capture off is the first refusal, so a caller that never states the facts cannot
    // reach a device path by forgetting them.
    CHECK(!nc_target_verify_build_admission(f, request, err));
    CHECK(err.find("tap capture is not enabled") != std::string::npos);

    // Even with capture on, an unset window still fails: no drafts, no layers, no table.
    f.capture_enabled = true;
    CHECK(!nc_target_verify_build_admission(f, request, err));
    CHECK(err.find("needs at least one draft") != std::string::npos);

    f.requested_drafts = 1;
    // Capacity comes next, before any placement or layer fact: an unstated buffer size is
    // the first thing a request cannot be judged without, so it is reported first.
    CHECK(!nc_target_verify_build_admission(f, request, err));
    CHECK(err.find("the allocated rows are not stated") != std::string::npos);
    f.capacity = valid_facts().capacity;
    // Then the layer facts: the slot count before the mask.
    CHECK(!nc_target_verify_build_admission(f, request, err));
    CHECK(err.find("gdp_layer_slots must be in 1..64") != std::string::npos);
    f.gdp_layer_slots = 32;
    CHECK(!nc_target_verify_build_admission(f, request, err));
    CHECK(err.find("no GDP layer is declared") != std::string::npos);
    f.gdp_layers_needed = 0x5ull;
    f.gdp_history_valid = 0x5ull;
    f.window_pos = 0;
    f.active_pos = 0;
    f.num_blocks = 40;
    f.hidden = 3072;
    CHECK(!nc_target_verify_build_admission(f, request, err));
    CHECK(err.find("no GDP history buffer table is supplied") != std::string::npos);

    // The optimum of the defaults is still not an admitted window: the planner refuses
    // it for the target selection, so a default-filled fact set can never forward.
    NcVerifyWindow w;
    CHECK(!nc_target_verify_admit(f, w, err));
    CHECK(!w.committed && !w.poisoned && w.drafts == 0);
    std::puts("[PASS 14/19] the default facts fail closed at every step and admit nothing.");
}

// Stage 18: the multi_gpu fact reaches the planner. Before this stage existed the seam passed
// the default "false" itself, so a two-card caller was silently judged by the one-GPU rule and
// the mistake was invisible until a load failed somewhere else. These cases pin both halves: the
// fact travels, and leaving it false on two cards is still refused.
void test_multi_gpu_fact_reaches_the_planner() {
    NcVerifyWindow w;
    std::string err;

    // One card, no opt-in: the rule every earlier caller lived under, unchanged.
    NcTargetVerifyFacts one = valid_facts();
    CHECK(!one.multi_gpu);
    CHECK(nc_target_verify_admit(one, w, err));

    // One card with the opt-in stated: the planner allows 1 card under the widened rule too, so
    // this must admit. It is the case a caller hits when the flag is given but only one card loads.
    NcTargetVerifyFacts one_opt = valid_facts();
    one_opt.multi_gpu = true;
    err.clear();
    CHECK(nc_target_verify_admit(one_opt, w, err));

    // Two cards WITHOUT the fact: refused by the one-GPU rule. This is the trap the fact closes.
    NcTargetVerifyFacts two_stale = valid_facts();
    two_stale.n_gpus = 2;
    err.clear();
    CHECK(!nc_target_verify_admit(two_stale, w, err));
    CHECK(err.find("single GPU") != std::string::npos);

    // The same two cards WITH the fact: admitted, which is the whole point of threading it.
    NcTargetVerifyFacts two = valid_facts();
    two.n_gpus = 2;
    two.multi_gpu = true;
    err.clear();
    CHECK(nc_target_verify_admit(two, w, err));
    CHECK(err.empty());

    // The opt-in does not buy a peer expert device or a third card: those stay refusals, so
    // widening the count never widened anything else.
    NcTargetVerifyFacts two_peer = two;
    two_peer.peer_device = 0;
    err.clear();
    CHECK(!nc_target_verify_admit(two_peer, w, err));
    CHECK(err.find("peer_device=0") != std::string::npos);

    NcTargetVerifyFacts three = two;
    three.n_gpus = 3;
    err.clear();
    CHECK(!nc_target_verify_admit(three, w, err));
    CHECK(err.find("at most 2 GPUs") != std::string::npos);

    // Geometry still decides, with the fact on: the opt-in is not a bypass.
    NcTargetVerifyFacts bad_geom = two;
    bad_geom.num_blocks = 39;
    err.clear();
    CHECK(!nc_target_verify_admit(bad_geom, w, err));
    CHECK(err.find("40 target blocks") != std::string::npos);

    // And the fact is part of the plain-data aggregate, so a caller can fill it by name.
    static_assert(std::is_aggregate<NcTargetVerifyFacts>::value,
                  "multi_gpu was added as a member, so the type must stay an aggregate");
    std::puts("[PASS 18/19] the multi_gpu fact reaches the planner: two cards need it, and it widens nothing else.");
}

}  // namespace

int main() {
    test_row_helper_and_live_cap();
    test_result_layout();
    test_builder_maps_every_fact();
    test_builder_opt_in_alone_does_not_raise_cap();
    test_builder_capture_and_draft_count();
    test_builder_gdp_buffers();
    test_builder_layer_masks();
    test_builder_window_base();
    test_admit_end_to_end();
    test_builder_does_not_judge();
    test_greedy_compare_full_match();
    test_greedy_compare_partial();
    test_greedy_compare_failures();
    test_commit_translation();
    test_facts_defaults_fail_closed();
    test_capacity_facts_gate_independently();
    test_sixteen_row_capability_stays_covered();
    test_extreme_draft_counts_refused_before_arithmetic();
    test_multi_gpu_fact_reaches_the_planner();

    if (g_failures != 0) {
        std::fprintf(stderr, "FAILED: test_target_verify_host (%d failed checks)\n", g_failures);
        return 1;
    }
    std::puts("PASS: test_target_verify_host");
    return 0;
}
