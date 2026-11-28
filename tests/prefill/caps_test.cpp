// tests/prefill/caps_test.cpp - the pure row-cap arithmetic and the P4a FP16 gate's truth table (CPU only).
#include "strata/prefill/caps.hpp"

#include <cstdio>

namespace {
int failures = 0;
void check(bool ok, const char* what) {
    if (!ok) { std::printf("FAIL: %s\n", what); ++failures; }
}
}  // namespace

int main() {
    using namespace strata::prefill;
    const int64_t K = 10, G = 16;

    // the two measured shapes: T = 16,384 / 512 experts -> avg 5,120; T = 8,192 -> avg 2,560
    check(scratch_cap_rows(16384, 512, K, G) == 31744, "scratch cap T=16384 stays T+3*avg = 31,744 (unchanged)");
    check(dm_cap_rows(16384, 512, K, G) == 36864, "Dm cap T=16384 is T+4*avg = 36,864");
    check(scratch_cap_rows(8192, 512, K, G) == 15872, "scratch cap T=8192 = 15,872");
    check(dm_cap_rows(8192, 512, K, G) == 18432, "Dm cap T=8192 = 18,432");
    check(dm_cap_rows(16384, 512, K, G) > 32230, "Dm cap passes the W6 bundle's hottest group (32,230 rows)");
    check(scratch_cap_rows(16384, 512, K, G) < 32230, "the scratch cap is NOT the arm that moved (it would still refuse)");

    // the F16 gate's truth table: env AND not-MMQ AND no group scratch AND no tail scales AND layer-major runs
    check(dm_f16_gate_ok(true, false, false, false, true), "all terms true: the gate arms");
    check(!dm_f16_gate_ok(false, false, false, false, true), "env off: inert");
    check(!dm_f16_gate_ok(true, true, false, false, true), "MMQ path: inert");
    check(!dm_f16_gate_ok(true, false, true, false, true), "group scratch on: inert");
    check(!dm_f16_gate_ok(true, false, false, true, true), "tail scales: inert");
    check(!dm_f16_gate_ok(true, false, false, false, false),
          "layer-major not running: inert (the served per-expert FP16 branch cannot fold) - R1");

    // F1: the layer-major group bound.  A group's rows must be capped by the arm's Dm, not just the walk's G
    // (16*T = 163,840 rows can be 4.4x the cap).  dm_cap <= 0 means no arm: G is unchanged.
    check(lm_group_bound(163840, 36864) == 36864, "layer-major group bound = the Dm cap when the arm is armed");
    check(lm_group_bound(163840, 0) == 163840, "no arm (dm_cap 0): G is untouched");
    check(lm_group_bound(163840, -1) == 163840, "no arm (dm_cap -1): G is untouched");
    check(lm_group_bound(8192, 36864) == 8192, "a G below the cap is not raised by it");
    const int64_t g_cap = dm_cap_rows(16384, 512, K, G);
    check(lm_group_bound(163840, g_cap) == 36864, "layer-major at T=16,384: groups bound to 36,864 rows");
    check(32230 <= lm_group_bound(163840, g_cap), "the W6 bundle's hottest group (32,230) fits the bound");
    check(32230 > scratch_cap_rows(16384, 512, K, G),
          "and it would NOT fit the scratch cap - the scratch arm's numbers are unrelated (R2)");

    // The chunk-major walk's group FORMATION (the combined window's A1.1).  The 16-expert groups are formed with no
    // row bound of their own, so P4a's fold (whose Dm holds one group's rows) must split a hot group at its cap.
    // This is the shape the window refused on: T=16,384, K=10, 512 experts -> cap 36,864; its hottest 16-expert
    // group measured 39,840 rows (24% of the chunk's 163,840 routed pairs in 16 of 512 experts) - a real skew,
    // NOT a 64-row round-up.
    const int64_t dcap = dm_cap_rows(16384, 512, K, G);
    check(dcap == 36864, "the refused shape's cap is 36,864 rows");
    int64_t hot[17];
    for (int i = 0; i <= 16; ++i) hot[i] = (int64_t) i * 2490;   // sixteen 2,490-row experts = 39,840 rows
    check(hot[16] == 39840, "the refused group's rows are 39,840 (16 x 2,490)");
    {
        const auto rs = group_sub_ranges(hot, 0, 16, dcap);
        check(rs.size() == 2, "39,840 rows split into two ranges at the 36,864 cap");
        check(rs[0].a == 0 && rs[0].b == 14, "the first range holds 14 experts (34,860 rows)");
        check(rs[1].a == 14 && rs[1].b == 16, "the second holds the remaining 2 (4,980 rows)");
        int64_t covered = 0;
        bool within = true;
        for (const auto& r : rs) {
            const int64_t rows = hot[r.b] - hot[r.a];
            within = within && rows <= dcap;
            covered += rows;
        }
        check(within, "no formed range passes the cap");
        check(covered == hot[16], "the ranges cover the group's rows exactly once");
    }
    {
        int64_t fit[17];
        for (int i = 0; i <= 16; ++i) fit[i] = (int64_t) i * 2300;   // 36,800 rows: under the cap
        const auto rs = group_sub_ranges(fit, 0, 16, dcap);
        check(rs.size() == 1 && rs[0].a == 0 && rs[0].b == 16, "a group within the cap stays whole (one range)");
    }
    {
        const int64_t one[2] = {0, 39840};   // one expert alone over the cap: it cannot be split
        const auto rs = group_sub_ranges(one, 0, 1, dcap);
        check(rs.size() == 1 && rs[0].a == 0 && rs[0].b == 1, "one expert over the cap stays alone (the caller refuses)");
    }
    {
        int64_t p[6] = {0, 0, 30000, 30010, 60000, 60020};   // a last, partial group with a zero-row expert
        const auto rs = group_sub_ranges(p, 0, 5, dcap);
        bool inside = true;
        int64_t covered = 0;
        for (const auto& r : rs) {
            inside = inside && r.a >= 0 && r.b <= 5 && r.a < r.b && p[r.b] - p[r.a] <= dcap;
            covered += p[r.b] - p[r.a];
        }
        check(inside, "every range stays inside the group and within the cap (a partial last group too)");
        check(covered == p[5], "and they cover the partial group exactly once");
        check(rs.size() == 2, "50,020 rows: two ranges");
    }
    {
        const auto rs = group_sub_ranges(hot, 0, 16, 0);
        check(rs.size() == 1 && rs[0].a == 0 && rs[0].b == 16, "cap 0 (the default path): the group is not split");
    }

    if (failures == 0) std::printf("caps_test: all checks passed\n");
    return failures == 0 ? 0 : 1;
}
