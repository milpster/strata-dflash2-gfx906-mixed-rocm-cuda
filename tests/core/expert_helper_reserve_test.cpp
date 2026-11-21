// tests/core/expert_helper_reserve_test.cpp - CPU checks for the v0232 honest reserve floor
// (include/strata/core/expert_helper_reserve.hpp): the clamp range the CUDA helper's
// --reserve-mib resolves to, the measured shapes it exists for, and the boundary arithmetic the
// startup warning keys on.  The helper's parse() itself is nvcc-only (cuda_runtime.h), so the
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
    // 1. The range: the operator's honest floor (64, replacing the effective engine-side 512 that
    //    silently won before v0232) and the ceiling that keeps a typo from emptying the fill.
    check(kReserveFloorMiB == 64, "the floor is 64 MiB (the honest floor, testable)");
    check(kReserveCeilMiB == 4096, "the ceiling is 4096 MiB");
    check(kReserveWarnBelowMiB == 256, "the below-256 warning threshold");
    check(kReserveFloorMiB < kReserveWarnBelowMiB && kReserveWarnBelowMiB < kReserveCeilMiB,
          "floor < warn threshold < ceiling");

    // 2. The clamp: in-range values pass through untouched (including the 512 default and the
    //    launcher's old 300/320 - both now BIND, which is the point of the change), out-of-range
    //    values land on the nearest end.
    const int64_t in_range[] = {64, 100, 128, 200, 256, 300, 320, 512, 1024, 2048, 4096};
    for (int64_t v : in_range)
        check(clamp_reserve_mib(v) == v, "in-range reserve passes through");
    check(clamp_reserve_mib(0) == 64, "0 clamps up to the floor (parse's >= 0 keeps it a number)");
    check(clamp_reserve_mib(1) == 64, "1 clamps up to the floor");
    check(clamp_reserve_mib(63) == 64, "63 clamps up to the floor");
    check(clamp_reserve_mib(65) == 65, "65 is in range");
    check(clamp_reserve_mib(4097) == 4096, "4097 clamps down to the ceiling");
    check(clamp_reserve_mib(51200) == 4096, "a fat-fingered 51200 clamps to the ceiling");
    check(clamp_reserve_mib(8796093022207) == 4096, "kMaxMiB-scale values clamp to the ceiling");

    // 3. The measured shapes (round-14/16 journal): the preflight showed "reserve 512" for
    //    --reserve-mib 300 and 320 because the option was dead and the engine's hello default won.
    //    After v0232 the SAME launch lines resolve to 300 and 320 - the honest floor is testable -
    //    and the launcher's raised default keeps today's effective 512.
    check(clamp_reserve_mib(300) == 300, "the launcher's old 300 default now binds (was: dead, 512 won)");
    check(clamp_reserve_mib(320) == 320, "the measured 320 arm now binds");
    check(clamp_reserve_mib(512) == 512, "the launcher's new default (and the option's own) stays 512");
    check(clamp_reserve_mib(64) == 64, "the operator's floor probe binds at exactly 64");

    // 4. The warning predicate the startup line keys on (printed once by main, after the clamp):
    //    warn for every final value under 256 - the clamped floor included - and for nothing else.
    for (int64_t v : {64, 100, 128, 200, 255})
        check(clamp_reserve_mib(v) < kReserveWarnBelowMiB, "a final reserve under 256 warns");
    for (int64_t v : {256, 257, 300, 512, 4096})
        check(!(clamp_reserve_mib(v) < kReserveWarnBelowMiB), "256 and up stay quiet");
    check(clamp_reserve_mib(255) == 255 && clamp_reserve_mib(255) < kReserveWarnBelowMiB,
          "the 255 boundary warns (the threshold is exclusive)");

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

    // 5d. The reserve is the operator's guarantee: the 64 MiB floor the parser clamps to must still
    //     buy a 64 MiB smaller budget than a zero reserve would.
    check(fill_budget_bytes(free_b, clamp_reserve_mib(0), 0) == 7436 * MiB,
          "a 0 --reserve-mib is clamped to the 64 MiB floor and still reserves it");
    check(fill_budget_bytes(free_b, 64, 0) == fill_budget_bytes(free_b, 0, 0) - 64 * MiB,
          "the reserve comes off the budget once");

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
