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

    if (failures == 0) std::printf("caps_test: all checks passed\n");
    return failures == 0 ? 0 : 1;
}
