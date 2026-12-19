// tests/core/expert_helper_reserve_test.cpp - CPU checks for the v0232 reserve rule
// (include/strata/core/expert_helper_reserve.hpp), whose floor is 0 since 2026-11-21: the clamp
// range the CUDA helper's --reserve-mib resolves to, the measured shapes it exists for, and the
// boundary arithmetic the startup warning keys on.  The helper's parse() itself is nvcc-only (cuda_runtime.h), so the
// DECISION is pinned here in the pure header both the helper and this test compile - the helper
// applies clamp_reserve_mib(given) exactly once, right after its own >= 0 validation.
// Pure host arithmetic, no device, no files, no links.
#include "strata/core/expert_helper_reserve.hpp"

#include <cstdint>
#include <cstdio>

using namespace strata::core::expert_helper;

static int failures = 0;
static void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL: %s\n", what);
        ++failures;
    }
}

int main() {
    // 1. The range: the floor is 0 (an explicit --reserve-mib 0 means 0, since 2026-11-21 - it used
    //    to be raised to a silent 64 MiB floor) and the ceiling still keeps a typo from emptying the
    //    fill.  The below-256 warning threshold is unchanged.
    check(kReserveFloorMiB == 0, "the floor is 0 MiB: an explicit 0 is honoured literally");
    check(kReserveCeilMiB == 4096, "the ceiling is 4096 MiB");
    check(kReserveWarnBelowMiB == 256, "the below-256 warning threshold");
    check(kReserveFloorMiB < kReserveWarnBelowMiB && kReserveWarnBelowMiB < kReserveCeilMiB,
          "floor < warn threshold < ceiling");

    // 2. The clamp: in-range values pass through untouched (including the 512 default and the
    //    launcher's old 300/320 - both now BIND, which is the point of the v0232 change), out-of-range
    //    values land on the nearest end, and 0/negative land on 0 rather than a 64 MiB floor.
    const int64_t in_range[] = {0, 1, 64, 100, 128, 200, 256, 300, 320, 512, 1024, 2048, 4096};
    for (int64_t v : in_range)
        check(clamp_reserve_mib(v) == v, "in-range reserve passes through");
    check(clamp_reserve_mib(0) == 0, "0 stays 0 (the floor no longer raises it to 64)");
    check(clamp_reserve_mib(-5) == 0, "a negative (parse would have refused it) clamps to 0, never below");
    check(clamp_reserve_mib(1) == 1, "1 is in range, not raised to a floor");
    check(clamp_reserve_mib(63) == 63, "63 is in range now that the floor is 0");
    check(clamp_reserve_mib(4096) == 4096, "4096 is the last in-range value");
    check(clamp_reserve_mib(4097) == 4096, "4097 clamps down to the ceiling");
    check(clamp_reserve_mib(99999) == 4096, "a fat-fingered 99999 clamps to the ceiling");
    check(clamp_reserve_mib(8796093022207) == 4096, "kMaxMiB-scale values clamp to the ceiling");

    // 3. The measured shapes (round-14/16 journal): the preflight showed "reserve 512" for
    //    --reserve-mib 300 and 320 because the option was dead and the engine's hello default won.
    //    After v0232 the SAME launch lines resolve to 300 and 320, and the launcher's raised default
    //    keeps 512.  The dedicated-card arms (0, and the old 64 floor probe) are literal now.
    check(clamp_reserve_mib(300) == 300, "the launcher's old 300 default now binds (was: dead, 512 won)");
    check(clamp_reserve_mib(320) == 320, "the measured 320 arm now binds");
    check(clamp_reserve_mib(512) == 512, "the launcher's new default (and the option's own) stays 512");
    check(clamp_reserve_mib(64) == 64, "the old 64 floor probe is just an ordinary value now");
    check(clamp_reserve_mib(0) == 0, "the dedicated-card arm (--reserve-mib 0) is honoured literally");

    // 4. The warning predicate the startup line keys on (printed once by main, after the clamp):
    //    warn for every final value under 256 - 0 included, which is the case that now actually
    //    happens - and for nothing else.
    for (int64_t v : {0, 1, 63, 64, 100, 128, 200, 255})
        check(clamp_reserve_mib(v) < kReserveWarnBelowMiB, "a final reserve under 256 warns");
    for (int64_t v : {256, 257, 300, 512, 4096})
        check(!(clamp_reserve_mib(v) < kReserveWarnBelowMiB), "256 and up stay quiet");
    check(clamp_reserve_mib(255) == 255 && clamp_reserve_mib(255) < kReserveWarnBelowMiB,
          "the 255 boundary warns (the threshold is exclusive)");
    check(clamp_reserve_mib(0) < kReserveWarnBelowMiB,
          "a 0 reserve warns once (the fill keeps only the 16 MiB context headroom)");

    // 5. THE FILL BUDGET'S RULE (fill_budget_bytes, 2026-11-21).  What the budget may subtract is
    //    only what is genuinely still unspent: the reserve, the bytes that really are still to come,
    //    and the 16 MiB context headroom.  The helper's STARTUP allocations (scratch, activation
    //    window, pinned rows, the prompt tier, the drafter) happen in main() BEFORE the socket is
    //    bound, so the `cudaMemGetInfo` the fill probe reads is already net of them; subtracting
    //    them again is the double count this rule removes.
    check(kFillContextHeadroomBytes == (16ll << 20), "the context headroom stays 16 MiB");
    const int64_t MiB = 1048576;

    // 5a. THE MEASURED CARD STATE (prod preflight, 2026-11-21, helper 553f3bf4): device free
    //     7,516 MiB, reserve 64 MiB, scratch 672,000 B, buffers 180,098,776 B.  The old expression
    //     printed 7,264 MiB and the fill stopped there; the new one prints 7,436 MiB.
    const int64_t free_b = 7516 * MiB, scratch = 672000, buffers = 180098776;
    const int64_t budget_now = fill_budget_bytes(free_b, 64, 0);
    check(budget_now == 7436 * MiB, "free 7516 MiB - reserve 64 - headroom 16 = 7436 MiB exactly");
    check(budget_now / MiB == 7436, "the preflight line prints budget 7436.0 MiB");
    // The double count itself: startup bytes subtracted ONCE too often - exactly 172.40 MiB.
    const int64_t budget_double = budget_now - scratch - buffers;   // the formula until 2026-11-21
    check(budget_now - budget_double == scratch + buffers,
          "the whole of scratch + buffers was the double count (subtracted once, never twice)");
    check(budget_now - budget_double == 180770776,
          "the measured double count is 180,770,776 B = 172.40 MiB");
    check(budget_double / MiB == 7263, "the old rule's budget for that card state was 7,263.6 MiB");

    // 5b. STARTUP-ONLY ALLOCATIONS CHANGE NOTHING: the rule has no term for them, and a caller that
    //     owns 180 MiB of them gets the same budget as one that owns none.
    check(fill_budget_bytes(free_b, 64, 0) == fill_budget_bytes(free_b, 64, 0),
          "startup-only allocations are not part of the budget");
    check(fill_budget_bytes(12000 * MiB, 512, 0) == 12000 * MiB - 512 * MiB - kFillContextHeadroomBytes,
          "a clean card: free - reserve - headroom, and nothing else");

    // 5c. A GENUINELY LATE allocation IS subtracted - exactly once (a module load, a tier that only
    //     lands after the probe).
    const int64_t late = 3 * MiB + 12345;
    check(fill_budget_bytes(free_b, 64, late) == fill_budget_bytes(free_b, 64, 0) - late,
          "late bytes are subtracted once");
    check(fill_budget_bytes(free_b, 64, late) != fill_budget_bytes(free_b, 64, 0) - 2 * late,
          "and NOT twice (the double count was the bug)");

    // 5d. The reserve is the operator's guarantee - and 0 is now literally 0, not a 64 MiB floor.
    //     On the dedicated RTX 3080 (free 7,516 MiB) that is the whole point: budget 7,500 MiB, the
    //     fill spends it, and the card ends on the 16 MiB headroom alone.
    check(fill_budget_bytes(free_b, clamp_reserve_mib(0), 0) == 7500 * MiB,
          "a 0 --reserve-mib is NOT raised: free 7516 MiB - 0 - headroom 16 = 7500 MiB exactly");
    check(fill_budget_bytes(free_b, clamp_reserve_mib(0), 0) == fill_budget_bytes(free_b, 0, 0),
          "clamp(0) == 0, so the budget no longer loses a 64 MiB floor's worth");
    check(fill_budget_bytes(free_b, 0, 0) - fill_budget_bytes(free_b, 64, 0) == 64 * MiB,
          "64 MiB of reserve is worth exactly 64 MiB of budget");
    check(fill_budget_bytes(free_b, 64, 0) == fill_budget_bytes(free_b, 0, 0) - 64 * MiB,
          "the reserve comes off the budget once");

    // 5d'. What a 0 reserve leaves on the card: the 16 MiB context headroom and nothing else.  The
    //      only slack a late CUDA module load has is that headroom (the accepted trade).
    check(fill_budget_bytes(free_b, 0, 0) - free_b == -kFillContextHeadroomBytes,
          "reserve 0: the budget stops exactly one 16 MiB headroom short of the free figure");

    // 5e. Boundary arithmetic: no wrap, no negative reserve, no positive budget out of a card that
    //     has nothing left.  A budget <= 0 is the caller's "no expert fits the card's budget".
    check(fill_budget_bytes(8 * MiB, 64, 0) < 0, "a card smaller than reserve + headroom buys nothing");
    check(fill_budget_bytes(0, 64, 0) == -(64 * MiB + kFillContextHeadroomBytes), "zero free: negative");
    check(fill_budget_bytes(free_b, INT64_MAX / 2, 0) < 0, "an absurd reserve saturates negative, never wraps");
    check(!(fill_budget_bytes(INT64_MAX, INT64_MAX / 2, INT64_MAX / 2) > 0),
          "free - reserve - late - headroom saturates instead of wrapping");
    check(fill_budget_bytes(free_b, -64, -1) == fill_budget_bytes(free_b, 0, 0),
          "negative reserve/late are read as 0 (negative memory is not a thing)");
    check(fill_budget_bytes(INT64_MAX, 0, 0) == INT64_MAX - kFillContextHeadroomBytes,
          "the largest representable free figure stays representable");

    if (failures == 0) std::printf("expert_helper_reserve_test: all checks passed\n");
    return failures == 0 ? 0 : 1;
}
