// engine/tests/nemochonk/test_host_expert_budget.cpp
//
// Host-only checks for engine/include/strata/nemochonk/nc_host_expert_budget.hpp: the opt-in --host-experts-gb
// planner, the value rule and the two message helpers. No CUDA, no GPU, no files, no network.
//
// The planner is the whole decision the engine makes about the host expert arena, so the cases here are the
// contract the loader relies on: a full budget reproduces the historical ascending-index 64-byte layout byte
// for byte, a smaller budget keeps the hot head and leaves the tail at the SIZE_MAX sentinel, host-only experts
// always win over VRAM residents, an expert that does not fit is skipped rather than ending the walk, an exempt
// expert is never charged, and an empty needed set is a layout rather than a refusal.
//
// Registered as the CTest target test_host_expert_budget: in engine/CMakeLists.txt for host builds, and when
// STRATA_BUILD_NEMOCHONK_PACK is on in engine/src/nemochonk/pack/CMakeLists.txt through nemochonk_add_test.
// Run it with ctest -R '^test_host_expert_budget$'.
// =============================================================================

#include "strata/nemochonk/nc_grouped_tokens.hpp"
#include "strata/nemochonk/nc_host_expert_budget.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

using namespace strata::nemochonk;

namespace {

int g_failures = 0;

#define CHECK(cond) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        ++g_failures; \
    } \
} while (0)

constexpr uint64_t kMiB = 1024ull * 1024ull;
constexpr uint64_t kGiB = 1024ull * kMiB;
constexpr uint64_t kNoCap = std::numeric_limits<uint64_t>::max();

NcHostExpertSizes uniform_expert(uint64_t total) {
    return NcHostExpertSizes{total, total * 3 / 4, total / 8, total / 8};
}

std::vector<NcHostExpertSizes> uniform_sizes(int n, uint64_t total) {
    return std::vector<NcHostExpertSizes>((size_t)n, uniform_expert(total));
}

std::vector<int> ascending(int n) {
    std::vector<int> o((size_t)n);
    for (int i = 0; i < n; ++i) o[(size_t)i] = i;
    return o;
}

// Case 1: the full budget must reproduce today's layout, so the default path cannot move.
void case_full_budget_matches_todays_layout() {
    const int E = 512;
    const uint64_t total = 3194 * 1024ull + 512ull;   // 3.18694 MiB, an odd size so alignment matters
    auto sz = uniform_sizes(E, total);
    std::vector<uint8_t> klass((size_t)E, NcHostExpertClass::HostOnly);
    const auto lay = nc_plan_host_arena(sz, klass, ascending(E), kNoCap, 64);

    uint64_t cursor = 0;
    for (int e = 0; e < E; ++e) {
        CHECK(lay.w1_off[(size_t)e] == cursor);
        CHECK(lay.s1_off[(size_t)e] == cursor + sz[(size_t)e].w1_packed);
        CHECK(lay.w2_off[(size_t)e] == cursor + sz[(size_t)e].w1_packed + sz[(size_t)e].w1_scale);
        CHECK(lay.s2_off[(size_t)e] == cursor + sz[(size_t)e].w1_packed + sz[(size_t)e].w1_scale +
                                       sz[(size_t)e].w2_packed);
        cursor = (cursor + total + 63u) & ~(uint64_t)63;
    }
    CHECK(lay.w1_off[0] == 0);
    CHECK(lay.arena_bytes == cursor);
    CHECK(lay.resident_host_only == E);
    CHECK(lay.streamed_host_only() == 0);
    CHECK(lay.streamed_host_only_bytes() == 0);
    for (int e = 0; e < E; ++e) CHECK(lay.resident[(size_t)e] == 1);
}

// Case 2: a cap keeps the hot head and leaves the tail at the sentinel.
void case_a_cap_keeps_the_hot_head() {
    const int E = 16;
    const uint64_t total = 4 * kMiB;
    auto sz = uniform_sizes(E, total);
    std::vector<uint8_t> klass((size_t)E, NcHostExpertClass::HostOnly);
    std::vector<int> order = ascending(E);
    std::swap(order[0], order[9]);            // expert 9 is the hottest, expert 0 is not
    const auto lay = nc_plan_host_arena(sz, klass, order, 3 * total + 64 * 4, 64);

    CHECK(lay.resident[(size_t)9] == 1);
    CHECK(lay.resident[(size_t)1] == 1);
    CHECK(lay.resident[(size_t)0] == 0);      // the tail is sentinel, not expert 0
    CHECK(lay.w1_off[(size_t)0] == nc_host_expert_not_resident);
    CHECK(lay.s2_off[(size_t)0] == nc_host_expert_not_resident);
    CHECK(lay.resident_host_only == 3);
    CHECK(lay.streamed_host_only() == E - 3);
    CHECK(lay.arena_bytes <= 3 * total + 64 * 4);
}

// Case 3: skip-if-not-fit, so a hole a big expert cannot use is filled by a smaller colder one.
void case_skip_if_not_fit() {
    std::vector<NcHostExpertSizes> sz(3);
    sz[0] = uniform_expert(10 * kMiB);        // hottest, but too big
    sz[1] = uniform_expert(2 * kMiB);
    sz[2] = uniform_expert(2 * kMiB);
    std::vector<uint8_t> klass(3, NcHostExpertClass::HostOnly);
    const auto lay = nc_plan_host_arena(sz, klass, {0, 1, 2}, 5 * kMiB, 64);

    CHECK(lay.resident[(size_t)0] == 0);
    CHECK(lay.resident[(size_t)1] == 1 && lay.resident[(size_t)2] == 1);
    CHECK(lay.w1_off[(size_t)1] == 0);
    CHECK(lay.w1_off[(size_t)2] == 2 * kMiB);
    CHECK(lay.streamed_host_only() == 1);
    CHECK(lay.streamed_host_only_bytes() == 10 * kMiB);
}

// Case 4: the planner's zero-fit output. The loader refuses this case before it allocates; the planner itself
// keeps its contract: nothing selected, everything sentinel, an empty arena, and the streamed counts honest.
void case_zero_fit_layout() {
    auto sz = uniform_sizes(4, 8 * kMiB);
    std::vector<uint8_t> klass(4, NcHostExpertClass::HostOnly);
    const auto lay = nc_plan_host_arena(sz, klass, ascending(4), 7 * kMiB, 64);

    CHECK(lay.arena_bytes == 0);
    CHECK(lay.resident_host_only == 0);
    CHECK(lay.streamed_host_only() == 4);
    CHECK(lay.streamed_host_only_bytes() == 32 * kMiB);
    for (int e = 0; e < 4; ++e) {
        CHECK(lay.w1_off[(size_t)e] == nc_host_expert_not_resident);
        CHECK(lay.s1_off[(size_t)e] == nc_host_expert_not_resident);
        CHECK(lay.w2_off[(size_t)e] == nc_host_expert_not_resident);
        CHECK(lay.s2_off[(size_t)e] == nc_host_expert_not_resident);
        CHECK(lay.resident[(size_t)e] == 0);
    }
}

// Case 5: hot order. Ties keep ascending expert index, and no profile (ascending index) is the same order.
void case_hot_order_ties() {
    const int E = 6;
    auto sz = uniform_sizes(E, 2 * kMiB);
    std::vector<uint8_t> klass((size_t)E, NcHostExpertClass::HostOnly);
    // A profile that is flat is the same as no profile, so both spend in ascending index.
    const auto flat = nc_plan_host_arena(sz, klass, ascending(E), 2 * 2 * kMiB, 64);
    std::vector<int> shuffled{0, 1, 2, 3, 4, 5};
    const auto same = nc_plan_host_arena(sz, klass, shuffled, 2 * 2 * kMiB, 64);
    for (int e = 0; e < E; ++e) {
        CHECK(flat.w1_off[(size_t)e] == same.w1_off[(size_t)e]);
        CHECK(flat.resident[(size_t)e] == same.resident[(size_t)e]);
    }
    CHECK(flat.resident[(size_t)0] == 1 && flat.resident[(size_t)1] == 1);   // the two hottest by index
    CHECK(flat.resident[(size_t)2] == 0);
    // An empty order is read as "no profile, ascending index", never as "nothing fits".
    const auto empty_order = nc_plan_host_arena(sz, klass, {}, kNoCap, 64);
    CHECK(empty_order.resident_host_only == E);
}

// Case 6: exempt experts (peer, or a VRAM slot with skip_host_for_vram) are never charged, always sentinel.
void case_exempt_never_charged() {
    const int E = 8;
    auto sz = uniform_sizes(E, 4 * kMiB);
    std::vector<uint8_t> klass((size_t)E, NcHostExpertClass::Exempt);
    klass[3] = NcHostExpertClass::HostOnly;
    klass[5] = NcHostExpertClass::VramCopy;
    const auto lay = nc_plan_host_arena(sz, klass, ascending(E), kNoCap, 64);

    CHECK(lay.arena_bytes == 8 * kMiB);
    CHECK(lay.needed_host_only == 1 && lay.needed_vram_copy == 1);
    for (int e = 0; e < E; ++e) {
        if (e == 3 || e == 5) continue;
        CHECK(lay.w1_off[(size_t)e] == nc_host_expert_not_resident);
        CHECK(lay.s2_off[(size_t)e] == nc_host_expert_not_resident);
        CHECK(lay.resident[(size_t)e] == 0);
    }
    CHECK(lay.resident_host_only == 1 && lay.resident_vram_copy == 1);
}

// Case 7: variable sizes, the resident sum stays inside the cap and every offset is 64-byte aligned.
void case_variable_sizes_and_alignment() {
    const int E = 24;
    std::vector<NcHostExpertSizes> sz((size_t)E);
    for (int e = 0; e < E; ++e) sz[(size_t)e] = uniform_expert((uint64_t)(1 + (e * 7) % 11) * kMiB + (uint64_t)e);
    std::vector<uint8_t> klass((size_t)E, NcHostExpertClass::HostOnly);
    const uint64_t cap = 60 * kMiB;
    const auto lay = nc_plan_host_arena(sz, klass, ascending(E), cap, 64);

    uint64_t resident_sum = 0;
    for (int e = 0; e < E; ++e) {
        if (!lay.resident[(size_t)e]) continue;
        resident_sum += sz[(size_t)e].total;
        CHECK(lay.w1_off[(size_t)e] % 64 == 0);
        CHECK(lay.w1_off[(size_t)e] + sz[(size_t)e].total <= cap);
        CHECK(lay.w1_off[(size_t)e] + sz[(size_t)e].total <= lay.arena_bytes);
    }
    CHECK(resident_sum <= cap);
    CHECK(lay.resident_host_only_bytes == resident_sum);
    CHECK(lay.streamed_host_only_bytes() == lay.total_host_only_bytes - resident_sum);
}

// Case 8: an empty needed set is a layout, not a refusal.
void case_empty_needed_set() {
    const int E = 5;
    auto sz = uniform_sizes(E, 4 * kMiB);
    std::vector<uint8_t> klass((size_t)E, NcHostExpertClass::Exempt);
    const auto lay = nc_plan_host_arena(sz, klass, ascending(E), kNoCap, 64);
    CHECK(lay.arena_bytes == 0);
    CHECK(lay.needed_host_only == 0 && lay.needed_vram_copy == 0);
    CHECK(lay.resident_host_only == 0 && lay.resident_vram_copy == 0);
    CHECK(lay.streamed_host_only() == 0);
    for (int e = 0; e < E; ++e) CHECK(lay.w1_off[(size_t)e] == nc_host_expert_not_resident);
    // Same answer for an empty model, so a caller with no MoE layer needs no special case.
    const auto none = nc_plan_host_arena({}, {}, {}, kNoCap, 64);
    CHECK(none.arena_bytes == 0 && none.w1_off.empty());
}

// Case 9: the value rule and the parse. Numbers only: "auto" or "off" cannot pass for a limit.
void case_value_rule_and_parse() {
    std::string err;
    CHECK(nc_host_experts_gb_value_ok(-1.0, err));
    CHECK(nc_host_experts_gb_value_ok(0.5, err));
    CHECK(nc_host_experts_gb_value_ok(24.0, err));
    CHECK(!nc_host_experts_gb_value_ok(0.0, err));
    CHECK(!nc_host_experts_gb_value_ok(-0.5, err));
    CHECK(!nc_host_experts_gb_value_ok(-2.0, err));
    CHECK(!nc_host_experts_gb_value_ok(std::nan(""), err));
    CHECK(!nc_host_experts_gb_value_ok(std::numeric_limits<double>::infinity(), err));
    CHECK(!err.empty());
    CHECK(err.find("--host-experts-gb") != std::string::npos);
    CHECK(err.find("finite") != std::string::npos);      // the NaN argument's own sentence
    CHECK(!nc_host_experts_gb_value_ok(0.0, err));
    CHECK(err.find("positive") != std::string::npos);     // zero and negative say how to spell "no cap"

    double v = 0.0;
    CHECK(nc_parse_host_experts_gb("24", v, err) && v == 24.0);
    CHECK(nc_parse_host_experts_gb("0.25", v, err) && v == 0.25);
    CHECK(nc_parse_host_experts_gb("-1", v, err) && v == -1.0);
    for (const char* bad : {"", "0", "-2", "-1.5", "nan", "inf", "auto", "off", "12x", "x12", "1e999"}) {
        double out = 0.0;
        const bool accepted = nc_parse_host_experts_gb(bad, out, err);
        CHECK(!accepted);
        CHECK(!err.empty() && err.find("--host-experts-gb") != std::string::npos);
    }
    double out = 0.0;
    CHECK(!nc_parse_host_experts_gb("auto", out, err));
    CHECK(err.find("needs a number of GiB") != std::string::npos);
}

// Case 10: the report line, wording pinned field by field.
void case_report_line() {
    const std::string line = nc_host_budget_report_line(
        24 * kGiB, 24 * kGiB, 7672, 7672, 25634ull * kMiB, 38, 6664, 123ull * kMiB, 0, 0);
    CHECK(line == "[nc] Host expert budget: 24.00 GiB | host-only 7672/7672 resident (25.03 GiB) | "
                  "vram copies 38/6664 (0.12 GiB, promotion source) | arena 24.00 GiB total | "
                  "streamed 0 experts (0.00 GiB)");
    CHECK(line.find("promotion source") != std::string::npos);
    CHECK(line.find("streamed") != std::string::npos);
    const std::string streaming = nc_host_budget_report_line(
        12 * kGiB, 12 * kGiB, 3856, 7672, 12300ull * kMiB, 0, 6664, 0, 3816, 12163ull * kMiB);
    CHECK(streaming.find("host-only 3856/7672 resident") != std::string::npos);
    CHECK(streaming.find("streamed 3816 experts") != std::string::npos);
    CHECK(streaming.find("vram copies 0/6664 (0.00 GiB") != std::string::npos);
    // A zero-cap line (nothing fits) still names every field rather than printing a shortened one.
    const std::string empty = nc_host_budget_report_line(1 * kGiB, 0, 0, 4, 0, 0, 0, 0, 4, 32 * kMiB);
    CHECK(empty.find("host-only 0/4 resident (0.00 GiB)") != std::string::npos);
    CHECK(empty.find("arena 0.00 GiB total") != std::string::npos);
}

// Case 11: two-phase priority. No host-only expert ever loses to a hotter VRAM resident.
void case_two_phase_priority() {
    const int E = 8;
    const uint64_t total = 4 * kMiB;
    auto sz = uniform_sizes(E, total);
    std::vector<uint8_t> klass((size_t)E, NcHostExpertClass::HostOnly);
    klass[0] = NcHostExpertClass::VramCopy;    // the hottest expert is a VRAM resident
    klass[1] = NcHostExpertClass::VramCopy;
    std::vector<int> order{0, 1, 2, 3, 4, 5, 6, 7};
    const auto lay = nc_plan_host_arena(sz, klass, order, 2 * total, 64);

    CHECK(lay.resident[(size_t)0] == 0);       // hotter, but phase 2 waits
    CHECK(lay.resident[(size_t)1] == 0);
    CHECK(lay.resident[(size_t)2] == 1 && lay.resident[(size_t)3] == 1);
    CHECK(lay.resident_host_only == 2 && lay.resident_vram_copy == 0);

    // With room for all host-only experts, phase 2 spends the remainder on the hot VRAM residents.
    const auto roomy = nc_plan_host_arena(sz, klass, order, 8 * total, 64);
    CHECK(roomy.resident_host_only == 6);
    CHECK(roomy.resident[(size_t)0] == 1 && roomy.resident[(size_t)1] == 1);
    CHECK(roomy.resident_vram_copy == 2);
    CHECK(roomy.resident_host_only_bytes == 6 * total);
    CHECK(roomy.resident_vram_copy_bytes == 2 * total);
}

// Case 12: the operator's 24 GiB case. 7672 host-only experts of 3.18694 MiB are 23.88 GiB, so all of them fit
// and only the leftover 0.12 GiB goes to VRAM residents (38 of them here).
void case_target_24_gib() {
    const uint64_t expert_b = 3341947ull;   // 3.18694 MiB, the operator figure
    const int host_only = 7672, vram_copy = 6664;
    const int E = host_only + vram_copy;
    std::vector<NcHostExpertSizes> sz((size_t)E, uniform_expert(expert_b));
    std::vector<uint8_t> klass((size_t)E, NcHostExpertClass::HostOnly);
    for (int e = host_only; e < E; ++e) klass[(size_t)e] = NcHostExpertClass::VramCopy;
    const auto lay = nc_plan_host_arena(sz, klass, ascending(E), 24 * kGiB, 64);

    CHECK(lay.resident_host_only == host_only);
    CHECK(lay.streamed_host_only() == 0);
    CHECK(lay.resident_host_only_bytes <= 24 * kGiB);
    const uint64_t left = 24 * kGiB - lay.resident_host_only_bytes;
    CHECK(left < 256ull * kMiB);               // the design's "about 0.12 GiB left over"
    CHECK(lay.resident_vram_copy > 0);         // phase 2 spends that leftover on VRAM residents
    CHECK(lay.resident_vram_copy < 100);
    CHECK(lay.resident_vram_copy_bytes <= left);
    CHECK(lay.arena_bytes <= 24 * kGiB);
    // Every host-only expert is placed, so nothing streams in a step.
    CHECK(lay.streamed_host_only_bytes() == 0);
}

// Case 13: a tighter budget spends nothing on VRAM residents and reports the streamed remainder.
void case_tight_budget_streams() {
    const uint64_t expert_b = 3341947ull;
    const int host_only = 7672, vram_copy = 6664;
    const int E = host_only + vram_copy;
    std::vector<NcHostExpertSizes> sz((size_t)E, uniform_expert(expert_b));
    std::vector<uint8_t> klass((size_t)E, NcHostExpertClass::HostOnly);
    for (int e = host_only; e < E; ++e) klass[(size_t)e] = NcHostExpertClass::VramCopy;
    const auto lay = nc_plan_host_arena(sz, klass, ascending(E), 12 * kGiB, 64);

    const int fits = (int)(12 * kGiB / expert_b);
    CHECK(lay.resident_host_only == fits);
    CHECK(lay.resident_vram_copy == 0);
    CHECK(lay.streamed_host_only() == host_only - fits);
    CHECK(lay.streamed_host_only_bytes() == (uint64_t)(host_only - fits) * expert_b);
    CHECK(lay.resident_host_only_bytes + lay.streamed_host_only_bytes() == lay.total_host_only_bytes);
}

// Case 14: the refusal rule. Only a cap below the model-wide smallest needed expert is refused; anything the
// size of one expert or larger is never refused, however small the remainder of a later layer happens to be
// (amendment 2026-12-28: the old rule compared remaining(), which made every finite cap fail on two GPUs).
void case_refusal_rule() {
    const uint64_t min_eb = 3194 * kMiB;               // an example 3194 MiB expert: the helper takes bytes
    CHECK(nc_host_budget_below_one_expert(1 * kGiB, min_eb));
    CHECK(nc_host_budget_below_one_expert(min_eb - 1, min_eb));
    CHECK(!nc_host_budget_below_one_expert(min_eb, min_eb));       // exactly one expert fits
    CHECK(!nc_host_budget_below_one_expert(12 * kGiB, min_eb));
    CHECK(!nc_host_budget_below_one_expert(24 * kGiB, min_eb));
    CHECK(!nc_host_budget_below_one_expert(1 * kGiB, 0));          // no routed expert: nothing to refuse
    CHECK(!nc_host_budget_below_one_expert(0, 0));

    // The message names the cap and the smallest expert, and no longer claims an empty remainder is the reason.
    const std::string msg = nc_host_budget_zero_fit_error(1 * kGiB, min_eb);
    CHECK(msg.find("--host-experts-gb") != std::string::npos);
    CHECK(msg.find("too small") != std::string::npos);
    CHECK(msg.find("1.00 GiB") != std::string::npos);
    CHECK(msg.find("smallest needed expert") != std::string::npos);
    CHECK(msg.find("3.12 GiB") != std::string::npos);
    CHECK(msg.find("raise it or leave it unset") != std::string::npos);
    CHECK(msg.find("left") == std::string::npos);                 // the remainder is not part of the rule
}

// Case 15: a GPU or layer that finds nothing left plans zero resident experts and streams them, with no
// refusal and no arena. This is the exact 12 GiB / 2 GPU shape of the 2026-12-28 hardware failure.
void case_exhausted_remainder_streams_everything() {
    const uint64_t expert_b = 3341947ull;
    const int E = 512;
    auto sz = uniform_sizes(E, expert_b);
    std::vector<uint8_t> klass((size_t)E, NcHostExpertClass::HostOnly);
    // The remainder of a later layer: 0. Nothing is selected, everything is a sentinel, the arena is empty.
    const uint64_t remainders[] = {0ull, expert_b - 1};
    for (const uint64_t left : remainders) {
        const auto lay = nc_plan_host_arena(sz, klass, ascending(E), left, 64);
        CHECK(lay.arena_bytes == 0);
        CHECK(lay.resident_host_only == 0 && lay.resident_vram_copy == 0);
        CHECK(lay.streamed_host_only() == E);
        CHECK(lay.streamed_host_only_bytes() == (uint64_t)E * expert_b);
        CHECK(lay.resident_host_only_bytes == 0);
        for (int e = 0; e < E; ++e) {
            CHECK(lay.w1_off[(size_t)e] == nc_host_expert_not_resident);
            CHECK(lay.s1_off[(size_t)e] == nc_host_expert_not_resident);
            CHECK(lay.w2_off[(size_t)e] == nc_host_expert_not_resident);
            CHECK(lay.s2_off[(size_t)e] == nc_host_expert_not_resident);
            CHECK(lay.resident[(size_t)e] == 0);
        }
    }
}

// Case 16: the loader's global sequence, modelled exactly. Layers fill until the cap runs out (about 7 layers of
// 512 experts at this size), later layers stream; the refusal rule never fires, and the summed counts are the
// report line's figures.
void case_global_budget_second_layer_streams() {
    struct Sum {
        uint64_t used = 0, host_only = 0, resident = 0, resident_b = 0, streamed = 0, streamed_b = 0;
        int layers = 0;
        void absorb(const NcHostArenaLayout& lay) {
            used += lay.arena_bytes;
            host_only += (uint64_t)lay.needed_host_only;
            resident += (uint64_t)lay.resident_host_only;
            resident_b += lay.resident_host_only_bytes;
            streamed += (uint64_t)lay.streamed_host_only();
            streamed_b += lay.streamed_host_only_bytes();
            ++layers;
        }
        uint64_t remaining(uint64_t cap) const { return cap > used ? cap - used : 0; }
    };

    const uint64_t expert_b = 3341947ull;
    const uint64_t cap = 12 * kGiB;
    const int E = 512;
    const int layers = 28;                      // the NemoChonk MoE layer count
    auto sz = uniform_sizes(E, expert_b);
    std::vector<uint8_t> klass((size_t)E, NcHostExpertClass::HostOnly);

    Sum sum;
    const bool refuse = nc_host_budget_below_one_expert(cap, expert_b);
    CHECK(!refuse);                             // a 12 GiB cap is far above one expert, so the load proceeds
    bool exhausted = false;
    for (int l = 0; l < layers; ++l) {
        const uint64_t left = sum.remaining(cap);
        const auto lay = nc_plan_host_arena(sz, klass, ascending(E), left, 64);
        sum.absorb(lay);
        if (!exhausted) {
            CHECK(lay.resident_host_only > 0);  // this layer took what it could
            exhausted = sum.remaining(cap) < expert_b;
        } else {
            CHECK(lay.arena_bytes == 0);        // nothing left: every later layer streams, no refusal
            CHECK(lay.resident_host_only == 0);
            CHECK(lay.streamed_host_only() == E);
        }
    }
    CHECK(exhausted);                           // the cap did run out inside the layer sequence
    CHECK(sum.layers == layers);
    CHECK(sum.used <= cap);
    CHECK(sum.resident > 0 && sum.resident < (uint64_t)(layers * E));
    CHECK(sum.streamed > 0);
    CHECK(sum.resident + sum.streamed == sum.host_only);
    CHECK(sum.resident_b + sum.streamed_b == (uint64_t)(layers * E) * expert_b);
    CHECK(sum.host_only == (uint64_t)(layers * E));
    // The report line for that sum says what happened, and says it without a refusal.
    const std::string line = nc_host_budget_report_line(cap, sum.used, (int)sum.resident, (int)sum.host_only,
                                                        sum.resident_b, 0, 0, 0, (int)sum.streamed, sum.streamed_b);
    CHECK(line.find("host-only " + std::to_string(sum.resident) + "/" + std::to_string(sum.host_only)) !=
          std::string::npos);
    CHECK(line.find("streamed " + std::to_string(sum.streamed) + " experts") != std::string::npos);
}

// Case 17: the cold-stage group cap and use_tc are one decision, taken from the shape AND nc_tc_ok.
// On gfx906 nc_tc_ok is false and the WMMA grouped kernels are compiled out, so a TC-shaped group must stay at
// the 8 tokens the non-TC kernels hold; asking for 64 there wrote past s_toks[8] and dropped tokens 8..63.
void case_grouped_token_plan() {
    const NcMxfp4GroupedPlan hip = nc_plan_mxfp4_grouped(true, false);
    CHECK(hip.max_tokens == 8);
    CHECK(!hip.use_tc);

    const NcMxfp4GroupedPlan cuda_tc = nc_plan_mxfp4_grouped(true, true);
    CHECK(cuda_tc.max_tokens == 64);
    CHECK(cuda_tc.use_tc);

    for (int shape = 0; shape < 2; ++shape) {
        for (int ok = 0; ok < 2; ++ok) {
            const NcMxfp4GroupedPlan p = nc_plan_mxfp4_grouped(shape != 0, ok != 0);
            CHECK(p.use_tc == (shape != 0 && ok != 0));                    // the shape alone never selects TC
            CHECK(p.max_tokens == (p.use_tc ? nc_mxfp4_grouped_tokens_tc
                                            : nc_mxfp4_grouped_tokens_non_tc));
        }
    }
    CHECK(nc_mxfp4_grouped_tokens_non_tc == 8);                            // s_toks[8] in the non-TC kernels
    CHECK(nc_mxfp4_grouped_tokens_tc == 64);                               // s_toks[64] in the WMMA kernels
}

// Case 18: the total-cap value rule and parse, same shape as the arena cap.
void case_total_value_rule_and_parse() {
    std::string err;
    CHECK(nc_host_total_gb_value_ok(-1.0, err));
    CHECK(nc_host_total_gb_value_ok(0.5, err));
    CHECK(nc_host_total_gb_value_ok(12.0, err));
    CHECK(!nc_host_total_gb_value_ok(0.0, err));
    CHECK(!nc_host_total_gb_value_ok(-0.5, err));
    CHECK(!nc_host_total_gb_value_ok(-2.0, err));
    CHECK(!nc_host_total_gb_value_ok(std::nan(""), err));
    CHECK(!nc_host_total_gb_value_ok(std::numeric_limits<double>::infinity(), err));
    CHECK(err.find("--host-total-gb") != std::string::npos);
    CHECK(err.find("finite") != std::string::npos);
    CHECK(!nc_host_total_gb_value_ok(0.0, err));
    CHECK(err.find("positive") != std::string::npos);

    double v = 0.0;
    CHECK(nc_parse_host_total_gb("12", v, err) && v == 12.0);
    CHECK(nc_parse_host_total_gb("0.25", v, err) && v == 0.25);
    CHECK(nc_parse_host_total_gb("-1", v, err) && v == -1.0);
    for (const char* bad : {"", "0", "-2", "-1.5", "nan", "inf", "auto", "off", "12x", "x12", "1e999"}) {
        double out = 0.0;
        CHECK(!nc_parse_host_total_gb(bad, out, err));
        CHECK(!err.empty() && err.find("--host-total-gb") != std::string::npos);
    }
}

// Case 19: the derived arena cap. A 12 GiB total cap with 2.5 GiB of planned non-arena host bytes leaves
// 9.5 GiB for the arena; with both flags the smaller wins; a total cap below the non-arena bytes leaves 0.
void case_total_arena_cap_derivation() {
    const uint64_t total = 12 * kGiB;
    const uint64_t non_arena = 5 * kGiB / 2;                 // 2.5 GiB
    CHECK(nc_host_total_arena_cap(total, non_arena, 0, false) == 9 * kGiB + kGiB / 2);
    // Both flags: the smaller of the explicit arena cap and the derived one.
    CHECK(nc_host_total_arena_cap(total, non_arena, 24 * kGiB, true) == 9 * kGiB + kGiB / 2);
    CHECK(nc_host_total_arena_cap(total, non_arena, 4 * kGiB, true) == 4 * kGiB);
    CHECK(nc_host_total_arena_cap(total, non_arena, 9 * kGiB + kGiB / 2, true) == 9 * kGiB + kGiB / 2);
    // Non-arena alone at or above the cap: nothing left for the arena, never an underflow.
    CHECK(nc_host_total_arena_cap(total, total, 0, false) == 0);
    CHECK(nc_host_total_arena_cap(total, total + kGiB, 0, false) == 0);
    CHECK(nc_host_total_arena_cap(total, total + kGiB, 24 * kGiB, true) == 0);
    // The fixed slack is a documented constant, not a model figure.
    CHECK(nc_host_total_slack_bytes == 256ull * kMiB);
}

// Case 20: the total zero-fit refusal names the total cap, the planned non-arena bytes, the derived arena and
// the smallest needed expert, so the operator sees which figure to raise.
void case_total_zero_fit_error() {
    const uint64_t min_eb = 3194 * kMiB;
    const std::string msg = nc_host_total_zero_fit_error(12 * kGiB, 11 * kGiB, 1 * kGiB, min_eb);
    CHECK(msg.find("--host-total-gb") != std::string::npos);
    CHECK(msg.find("too little") != std::string::npos);
    CHECK(msg.find("total cap 12.00 GiB") != std::string::npos);
    CHECK(msg.find("planned non-arena 11.00 GiB") != std::string::npos);
    CHECK(msg.find("arena 1.00 GiB") != std::string::npos);
    CHECK(msg.find("smallest needed expert 3.12 GiB") != std::string::npos);
    CHECK(msg.find("raise it or leave it unset") != std::string::npos);
    // The refusal rule itself is the same one-expert rule, applied to the derived arena cap.
    CHECK(nc_host_budget_below_one_expert(1 * kGiB, min_eb));
    CHECK(!nc_host_budget_below_one_expert(9 * kGiB + kGiB / 2, min_eb));
}

// Case 21: the per-allocation refusal names the allocation, its size, the cap and what is already planned.
void case_total_exceeded_error() {
    const std::string msg = nc_host_total_exceeded_error(12 * kGiB, 11 * kGiB + kGiB / 2, 1 * kGiB,
                                                         "the pinned cold staging buffers");
    CHECK(msg.find("--host-total-gb") != std::string::npos);
    CHECK(msg.find("the pinned cold staging buffers") != std::string::npos);
    CHECK(msg.find("1.00 GiB") != std::string::npos);
    CHECK(msg.find("cap 12.00 GiB") != std::string::npos);
    CHECK(msg.find("already planned 11.50 GiB") != std::string::npos);
    CHECK(msg.find("raise it or leave it unset") != std::string::npos);
}

// Case 22: the report line grows a total field only when a total cap is set; the unset line is byte-identical
// to the pinned one above.
void case_report_line_total_suffix() {
    const std::string unset = nc_host_budget_report_line(
        24 * kGiB, 24 * kGiB, 7672, 7672, 25634ull * kMiB, 38, 6664, 123ull * kMiB, 0, 0);
    const std::string unset_explicit = nc_host_budget_report_line(
        24 * kGiB, 24 * kGiB, 7672, 7672, 25634ull * kMiB, 38, 6664, 123ull * kMiB, 0, 0, 0, 0);
    CHECK(unset == unset_explicit);
    CHECK(unset.find(" | total ") == std::string::npos);
    const std::string with_total = nc_host_budget_report_line(
        9 * kGiB + kGiB / 2, 9 * kGiB + kGiB / 2, 3000, 7672, 9000ull * kMiB, 0, 6664, 0, 4672, 14000ull * kMiB,
        12 * kGiB, 11 * kGiB + kGiB / 2);
    CHECK(with_total.find("Host expert budget: 9.50 GiB") != std::string::npos);
    CHECK(with_total.find(" | total 11.50 / 12.00 GiB") != std::string::npos);
    CHECK(with_total.rfind(" | total ") > with_total.find("streamed "));
}

// Case 23: the per-request host buffers charged at the planning point. The CPU pool work buffers are the
// growth maxima over one chunk (n_tokens <= tmax, grouped tokens <= tmax * experts_per_tok); the prefix
// checkpoint snapshots are max_checkpoints copies of the GDP state plus the saved row and token vectors.
void case_request_time_host_buffers() {
    // tmax 8, k 4, latent 256, inter 512, 2 threads:
    //   inter_buf_   32 * 512 * 4 = 65536
    //   tls_out_      2 * 8 * 256 * 4 = 16384
    //   kq_x_q8_      8 * 8 * 40 = 2560
    //   kq_inter_q8_ 32 * 16 * 40 = 20480
    //   sk_x_q8_      8 * 4 * 128 = 4096
    CHECK(nc_host_cpu_pool_bytes(8, 4, 256, 512, 2) == 65536 + 16384 + 2560 + 20480 + 4096);
    CHECK(nc_host_cpu_pool_bytes(0, 4, 256, 512, 2) == 0);          // no chunk: nothing to size
    CHECK(nc_host_cpu_pool_bytes(8, 0, 256, 512, 2) == 2 * 8 * 256 * 4 + 8 * 8 * 40 + 8 * 4 * 128);
    CHECK(nc_host_cpu_pool_bytes(8, 4, 256, 512, 0) == nc_host_cpu_pool_bytes(8, 4, 256, 512, 1));

    // 4 checkpoints, 2 GDP layers of 1000 bytes, dim 3072, ctx 8192:
    //   per checkpoint = 2 * 1000 + 3072 * 2 + 2 * 8192 * 4 = 2000 + 6144 + 65536 = 73680
    CHECK(nc_host_prefix_checkpoint_bytes(4, 2, 1000, 3072, 8192) == 4 * 73680);
    CHECK(nc_host_prefix_checkpoint_bytes(0, 2, 1000, 3072, 8192) == 0);
    CHECK(nc_host_prefix_checkpoint_bytes(4, 0, 1000, 3072, 8192) == 4 * (3072 * 2 + 2 * 8192 * 4));
}

}  // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    case_full_budget_matches_todays_layout();
    case_a_cap_keeps_the_hot_head();
    case_skip_if_not_fit();
    case_zero_fit_layout();
    case_hot_order_ties();
    case_exempt_never_charged();
    case_variable_sizes_and_alignment();
    case_empty_needed_set();
    case_value_rule_and_parse();
    case_report_line();
    case_two_phase_priority();
    case_target_24_gib();
    case_tight_budget_streams();
    case_refusal_rule();
    case_exhausted_remainder_streams_everything();
    case_global_budget_second_layer_streams();
    case_grouped_token_plan();
    case_total_value_rule_and_parse();
    case_total_arena_cap_derivation();
    case_total_zero_fit_error();
    case_total_exceeded_error();
    case_report_line_total_suffix();
    case_request_time_host_buffers();
    std::printf("[%s] Host expert budget planner: %s\n", g_failures == 0 ? "PASS" : "FAIL",
                g_failures == 0 ? "23 cases OK" : "see the FAIL lines above");
    return g_failures == 0 ? 0 : 1;
}
