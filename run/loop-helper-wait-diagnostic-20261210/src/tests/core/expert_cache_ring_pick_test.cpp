// tests/core/expert_cache_ring_pick_test.cpp - the device-free part of the
// queued fill staging ring: which slot the next fill may stage into.
//
// The rest of the ring (host allocation, the async copy, the completion event)
// needs a device and is NOT covered here.  This test covers the rule that
// decides whether a slot may be reused at all - the one a failed event record
// changes - so a poisoned slot can never be handed out again.
//
// No GPU: ExpertCache::queued_ring_pick() is a pure function of (next, depth,
// poison).

#include "strata/core/expert_cache.hpp"

#include <cstdio>
#include <vector>

using strata::core::ExpertCache;

namespace {

int g_failures = 0;

void expect_eq(const char* what, int got, int want) {
    if (got == want) return;
    std::fprintf(stderr, "FAIL: %s: got %d, want %d\n", what, got, want);
    ++g_failures;
}

}  // namespace

int main() {
    using V = std::vector<uint8_t>;

    // A fresh ring hands out slots in order and wraps.
    expect_eq("fresh 0", ExpertCache::queued_ring_pick(0, 8, V(8, 0)), 0);
    expect_eq("fresh 3", ExpertCache::queued_ring_pick(3, 8, V(8, 0)), 3);
    expect_eq("wrap 7", ExpertCache::queued_ring_pick(7, 8, V(8, 0)), 7);
    expect_eq("wrap 8", ExpertCache::queued_ring_pick(8, 8, V(8, 0)), 0);

    // A poisoned slot is skipped, and the ring keeps moving.
    V p(8, 0);
    p[0] = 1;
    expect_eq("skip 0", ExpertCache::queued_ring_pick(0, 8, p), 1);
    p[5] = 1;
    expect_eq("skip 0 and 5", ExpertCache::queued_ring_pick(5, 8, p), 6);
    expect_eq("free slot 7", ExpertCache::queued_ring_pick(7, 8, p), 7);
    V q(8, 0);
    q[7] = 1;
    q[0] = 1;
    expect_eq("skip wraps 7->1", ExpertCache::queued_ring_pick(7, 8, q), 1);

    // Every slot poisoned: refuse (-1), never a silent reuse.
    expect_eq("all poisoned", ExpertCache::queued_ring_pick(0, 8, V(8, 1)), -1);
    expect_eq("every slot poisoned from 4", ExpertCache::queued_ring_pick(4, 4, V(4, 1)), -1);

    // Degenerate rings.
    expect_eq("empty ring", ExpertCache::queued_ring_pick(0, 0, V{}), -1);
    expect_eq("depth 1 fresh", ExpertCache::queued_ring_pick(0, 1, V(1, 0)), 0);
    expect_eq("depth 1 poisoned", ExpertCache::queued_ring_pick(0, 1, V(1, 1)), -1);

    // A short poison vector (never written by a real path) means "none poisoned".
    expect_eq("short poison vector", ExpertCache::queued_ring_pick(2, 4, V{}), 2);

    // Three-state ring (round 4): 0 free, 1 RESERVED by a take that has not recorded yet, 2 IN FLIGHT
    // (recorded; its event must complete before reuse).  A reserved slot is never picked - even when its old
    // event has completed - because a second take would then memcpy over the first take's staging buffer.
    const auto pick3 = [](std::size_t next, const V& poison, const V& state) {
        return ExpertCache::queued_ring_pick(next, state.empty() ? poison.size() : state.size(), poison, state);
    };
    expect_eq("reserved 0 is skipped", pick3(0, V(4, 0), V{1, 0, 0, 0}), 1);
    expect_eq("reserved row: next free after 0", pick3(0, V(4, 0), V{1, 1, 0, 0}), 2);
    expect_eq("reserved wraps", pick3(3, V(4, 0), V{0, 1, 1, 1}), 0);
    expect_eq("all reserved: refuse", pick3(0, V(4, 0), V(4, 1)), -1);
    expect_eq("in flight is pickable (its caller waits)", pick3(0, V(4, 0), V{2, 0, 1, 1}), 0);
    expect_eq("all in flight: pick for the wait", pick3(2, V(4, 0), V(4, 2)), 2);
    expect_eq("poison beats in flight", pick3(0, V{1, 0, 0, 0}, V{2, 0, 0, 0}), 1);
    expect_eq("reserved and poisoned: next free", pick3(0, V{0, 1, 0, 0}, V{1, 1, 0, 0}), 2);

    // STRATA_REFILL_STAGE_ALL's knob matrix (the memory-fault fix's gate): unset, empty, "0" and
    // garbage are OFF (the bare copies, byte-identical); any truthy integer is ON (the pinned ring).
    // The staged copy itself needs a device and is not covered here; this is the decision the three
    // call sites (fill_slot, the elastic-K/V refill, the peer swap fill) read.
    expect_eq("stage-all unset", strata::core::refill_stage_all_on(nullptr), 0);
    expect_eq("stage-all empty", strata::core::refill_stage_all_on(""), 0);
    expect_eq("stage-all 0", strata::core::refill_stage_all_on("0"), 0);
    expect_eq("stage-all garbage", strata::core::refill_stage_all_on("garbage"), 0);
    expect_eq("stage-all 1", strata::core::refill_stage_all_on("1"), 1);
    expect_eq("stage-all 2", strata::core::refill_stage_all_on("2"), 1);
    expect_eq("stage-all -1", strata::core::refill_stage_all_on("-1"), 1);

    if (g_failures == 0) {
        std::printf("expert_cache_ring_pick_test: all checks passed\n");
        return 0;
    }
    std::fprintf(stderr, "expert_cache_ring_pick_test: %d failure(s)\n", g_failures);
    return 1;
}
