// engine/tests/nemochonk/test_dflash2_prompt_absorb.cpp
//
// Host-only (CUDA-free) checks for the DFlash2 prompt-tap absorption driver in
// engine/include/strata/nemochonk/nc_dflash2_prompt_absorb.hpp. The ring, the buffer
// owner and the buffer plan are the real host implementations; the allocation seam is
// the same style of CPU double the owner test uses, and the synchronize/launch seam of
// the driver is a call-recording double that can fail or throw on demand.
// =============================================================================

#include "strata/nemochonk/nc_dflash2_prompt_absorb.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <stdexcept>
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

constexpr uint64_t kTapRows = 256;

struct FakeAllocator {
    struct Block {
        void* ptr = nullptr;
        uint64_t bytes = 0;
        bool live = false;
    };
    std::vector<Block> blocks;
    int alloc_calls = 0;

    Dflash2AllocationHooks hooks() {
        Dflash2AllocationHooks h;
        h.acquire = &FakeAllocator::acquire;
        h.release = &FakeAllocator::release;
        h.synchronize = &FakeAllocator::synchronize;
        h.ctx = this;
        return h;
    }

    static void* acquire(void* ctx, uint64_t bytes, uint64_t alignment) {
        FakeAllocator& a = *static_cast<FakeAllocator*>(ctx);
        ++a.alloc_calls;
        const uint64_t align = alignment > 256 ? alignment : 256;
        const size_t sz = static_cast<size_t>((bytes + align - 1) / align * align);
        void* ptr = std::aligned_alloc(static_cast<size_t>(align), sz);
        if (ptr == nullptr) return nullptr;
        a.blocks.push_back(Block{ptr, bytes, true});
        return ptr;
    }

    static Dflash2FreeOutcome release(void* ctx, void* ptr, uint64_t) {
        FakeAllocator& a = *static_cast<FakeAllocator*>(ctx);
        for (Block& b : a.blocks) {
            if (b.ptr != ptr || !b.live) continue;
            b.live = false;
            std::free(b.ptr);
            b.ptr = nullptr;
            return Dflash2FreeOutcome::Freed;
        }
        return Dflash2FreeOutcome::Unknown;
    }

    static bool synchronize(void* ctx) {
        return static_cast<FakeAllocator*>(ctx) != nullptr;
    }

    void free_all_live() {
        for (Block& b : blocks) {
            if (!b.live) continue;
            b.live = false;
            std::free(b.ptr);
            b.ptr = nullptr;
        }
    }
};

// The driver's device seam as a recording double. Every observed call is appended, so
// the tests assert order and count, and the ring's own phase is sampled at each call so
// ordering is also checked from the state side.
struct FakeDevice {
    std::vector<std::string> calls;
    Dflash2RingState* ring = nullptr;
    Dflash2BufferOwner* owner = nullptr;

    int sync_calls = 0;
    int launch_calls = 0;
    int fail_sync_at = -1;
    int fail_launch_at = -1;
    bool throw_from_sync = false;
    bool throw_from_launch = false;
    std::vector<Dflash2AbsorbOptions> seen;
    std::vector<Dflash2RingPhase> phase_at_sync;
    std::vector<Dflash2RingPhase> phase_at_launch;
    std::vector<bool> forward_open_at_launch;

    Dflash2PromptAbsorbDevice device(const void* taps, int device_index) {
        Dflash2PromptAbsorbDevice d;
        d.ctx = this;
        d.sync = &FakeDevice::sync;
        d.launch = &FakeDevice::launch;
        d.taps = taps;
        d.target_device = device_index;
        return d;
    }

    static bool sync(void* ctx, std::string& err) {
        FakeDevice& f = *static_cast<FakeDevice*>(ctx);
        ++f.sync_calls;
        f.calls.push_back("sync");
        if (f.ring != nullptr) f.phase_at_sync.push_back(f.ring->phase);
        if (f.throw_from_sync) throw std::runtime_error("sync threw");
        if (f.fail_sync_at > 0 && f.sync_calls == f.fail_sync_at) {
            err = "sync failed as requested";
            return false;
        }
        return true;
    }

    static bool launch(void* ctx, const Dflash2AbsorbOptions& opts, std::string& err) {
        FakeDevice& f = *static_cast<FakeDevice*>(ctx);
        ++f.launch_calls;
        f.calls.push_back("launch");
        f.seen.push_back(opts);
        if (f.ring != nullptr) f.phase_at_launch.push_back(f.ring->phase);
        if (f.owner != nullptr) f.forward_open_at_launch.push_back(f.owner->forward_open);
        if (f.throw_from_launch) throw std::runtime_error("launch threw");
        if (f.fail_launch_at > 0 && f.launch_calls == f.fail_launch_at) {
            err = "launch failed as requested";
            return false;
        }
        return true;
    }

    int count(const char* name) const {
        int n = 0;
        for (const std::string& c : calls) {
            if (c == name) ++n;
        }
        return n;
    }
};

Dflash2Config published_config() {
    Dflash2Config c;
    c.tap_mode = Dflash2TapMode::BlockReadout;
    c.block_size = 16;
    c.conv_group_size = 16;
    c.conv_kernel_size = 4;
    c.mask_token_id = 999;
    c.selector_rank = 256;
    c.selector_top_k = 32;
    for (int v : nc_dflash2_target_taps) c.target_layer_ids.push_back(v);
    c.num_target_layers = 40;
    c.hidden_size = 3072;
    c.intermediate_size = 12288;
    c.num_attention_heads = 24;
    c.num_key_value_heads = 8;
    c.head_dim = 128;
    c.num_hidden_layers = 5;
    c.vocab_size = 262144;
    c.draft_vocab_size = 262144;
    c.max_position_embeddings = 1048576;
    c.sliding_window = 4096;
    c.rms_norm_eps = 1e-06f;
    c.rope_theta = 10000.0f;
    c.is_causal = false;
    c.attention_bias = false;
    c.tie_word_embeddings = false;
    c.dtype = "bfloat16";
    c.hidden_act = "silu";
    c.model_type = "qwen3";
    c.layer_types = {"sliding_attention", "sliding_attention", "sliding_attention",
                     "sliding_attention", "full_attention"};
    c.no_rope_layers = {4};
    return c;
}

bool make_plan(const Dflash2Config& cfg, Dflash2BufferPlan& plan,
               uint64_t max_tap_rows = kTapRows) {
    Dflash2BufferPlanOptions opts;
    opts.max_tap_rows = max_tap_rows;
    std::string err;
    return dflash2_buffer_plan(cfg, opts, plan, err);
}

Dflash2OwnerFacts capturing_facts(uint64_t max_tap_rows = kTapRows) {
    Dflash2OwnerFacts f;
    f.gpu_count = 1;
    f.peer_device = -1;
    f.compute_device = 0;
    f.allocation_device = 0;
    f.capture_enabled = true;
    f.target_blocks = nc_dflash2_tap_target_layers;
    f.target_hidden = nc_dflash2_tap_hidden_size;
    f.observed_max_tap_rows = max_tap_rows;
    return f;
}

// A heap block sized and aligned like the target's tap ring. The borrow checks the
// alignment every tap reader requires and the captured-row extent.
struct TapRing {
    void* raw = nullptr;
    void* ptr = nullptr;

    TapRing(uint64_t rows = kTapRows, bool misaligned = false) {
        const uint64_t bytes = rows * nc_dflash2_tap_row_bytes();
        const size_t sz = static_cast<size_t>((bytes + 255) / 256 * 256) + 256;
        raw = std::aligned_alloc(256, sz);
        ptr = raw;
        if (misaligned) ptr = static_cast<char*>(raw) + 8;
    }
    ~TapRing() { std::free(raw); }
    TapRing(const TapRing&) = delete;
    TapRing& operator=(const TapRing&) = delete;
};

// One initialised session fixture: config, plan, span plan, owner, ring, taps.
struct Fixture {
    Dflash2Config cfg = published_config();
    Dflash2BufferPlan plan;
    Dflash2SpanRingPlan span;
    FakeAllocator alloc;
    Dflash2BufferOwner owner;
    Dflash2RingState ring;
    TapRing taps;
    std::string err;
    bool ok = false;

    explicit Fixture(uint64_t max_tap_rows = kTapRows) : taps(max_tap_rows) {
        ok = make_plan(cfg, plan, max_tap_rows);
        if (!ok) {
            std::fprintf(stderr, "fixture: buffer plan failed: %s\n", err.c_str());
            ++g_failures;
            return;
        }
        std::string span_err;
        if (!dflash2_span_ring_plan(cfg, span, span_err)) {
            std::fprintf(stderr, "fixture: span plan failed: %s\n", span_err.c_str());
            ++g_failures;
            ok = false;
            return;
        }
        std::string init_err;
        if (!dflash2_owner_init(owner, capturing_facts(max_tap_rows), plan, alloc.hooks(),
                                init_err)) {
            std::fprintf(stderr, "fixture: owner init failed: %s\n", init_err.c_str());
            ++g_failures;
            ok = false;
            return;
        }
        // The record has to hold its allocations before a forward can borrow: the owner
        // refuses to open a forward with no owned buffers.
        if (!dflash2_owner_acquire(owner, init_err)) {
            std::fprintf(stderr, "fixture: owner acquire failed: %s\n", init_err.c_str());
            ++g_failures;
            ok = false;
        }
    }

    ~Fixture() {
        std::string ignored;
        if (owner.forward_open) dflash2_owner_end_forward(owner, ignored);
        dflash2_owner_release(owner, ignored);
        alloc.free_all_live();
    }

    TapRing& tap_ring() { return taps; }
};

Dflash2PromptAbsorbDriver driver_for(Fixture& f, FakeDevice& dev, int target_device = 0) {
    dev.ring = &f.ring;
    dev.owner = &f.owner;
    Dflash2PromptAbsorbDriver d{f.cfg, f.plan, f.ring, f.owner, f.span,
                                dev.device(f.taps.ptr, target_device)};
    return d;
}

NcPrefillSlice slice_of(int start, int rows, int prompt_end) {
    NcPrefillSlice s;
    s.index = 0;
    s.start = start;
    s.rows = rows;
    s.prompt_end = prompt_end;
    return s;
}

// Stage 1: a chunk the plan does not absorb costs nothing at all.
void test_skip_when_plan_says_no_absorb() {
    Fixture f;
    CHECK(f.ok);
    FakeDevice dev;
    auto driver = driver_for(f, dev);

    // A prompt longer than the keep window puts keep_from above zero, so an early
    // chunk that ends at or below it is not absorbed. That chunk's forward did capture
    // taps, but nothing retains them and the ring must stay exactly as it was.
    const int keep = f.span.keep_window;
    CHECK(keep > 0);
    const uint32_t prompt = (uint32_t)keep + 100u;
    Dflash2PromptChunkPlan chunk;
    std::string plan_err;
    CHECK(dflash2_prompt_chunk_plan(f.span, prompt, 0u, 8u, f.ring.from, f.ring.end, chunk,
                                    plan_err));
    CHECK(!chunk.absorb);

    std::string err;
    const Dflash2RingState before = f.ring;
    CHECK(driver(slice_of(0, 8, (int)prompt), err));
    CHECK(err.empty());
    CHECK(dev.calls.empty());
    CHECK(f.ring.phase == before.phase && f.ring.from == before.from &&
          f.ring.end == before.end && f.ring.taps_fresh == false);
    CHECK(f.owner.forward_open == false);

    // The same prompt with a chunk past keep_from is absorbed, so the skip above came
    // from the plan and not from a driver that never absorbs early chunks.
    CHECK(driver(slice_of((int)prompt - 8, 8, (int)prompt), err));
    CHECK(err.empty());
    CHECK(dev.count("launch") == 1);
    std::puts("[PASS 1/15] a planned skip makes no call and changes nothing; the rest absorbs.");
}

// Stage 2: the absorbing path calls the seam in the required order and publishes the
// span. This is the base case every other stage builds on.
void test_absorbing_slice_order_and_publish() {
    Fixture f;
    CHECK(f.ok);
    FakeDevice dev;
    auto driver = driver_for(f, dev);
    std::string err;

    const uint32_t prompt = (uint32_t)f.span.keep_window + 64u;
    const int start = (int)prompt - 8;
    const NcPrefillSlice slice = slice_of(start, 8, (int)prompt);
    CHECK(driver(slice, err));

    CHECK(err.empty());
    CHECK(f.ring.phase == Dflash2RingPhase::Committed);
    CHECK(f.ring.end == (uint32_t)(start + 8));
    CHECK(f.ring.from <= f.ring.end);
    CHECK(f.ring.taps_fresh == false);
    CHECK(f.ring.absorb_launched == false);
    CHECK(f.owner.forward_open == false);

    CHECK(dev.count("sync") == 2);
    CHECK(dev.count("launch") == 1);
    // sync, launch, sync: the record/begin/complete calls are ring calls, observed
    // through the ring's phase at each sync.
    CHECK(dev.phase_at_sync.size() == 2);
    CHECK(dev.phase_at_sync[0] == Dflash2RingPhase::Empty ||
          dev.phase_at_sync[0] == Dflash2RingPhase::Committed);
    CHECK(dev.phase_at_sync[1] == Dflash2RingPhase::PendingAbsorb);
    CHECK(dev.forward_open_at_launch.size() == 1);
    CHECK(dev.forward_open_at_launch[0] == true);
    std::puts("[PASS 2/15] an absorbing slice syncs before recording, borrows, launches once and publishes.");
}

// Stage 3: a second, contiguous slice absorbs cleanly after the first.
void test_repeated_slices_stay_clean() {
    Fixture f;
    CHECK(f.ok);
    FakeDevice dev;
    auto driver = driver_for(f, dev);
    std::string err;

    const uint32_t prompt = (uint32_t)f.span.keep_window + 256u;
    uint32_t expect_end = 0;
    for (int i = 0; i < 4; ++i) {
        const int start = (int)prompt - 64 + i * 16;
        const NcPrefillSlice slice = slice_of(start, 16, (int)prompt);
        CHECK(driver(slice, err));
        CHECK(err.empty());
        CHECK(f.ring.phase == Dflash2RingPhase::Committed);
        CHECK(f.ring.end == (uint32_t)(start + 16));
        expect_end = (uint32_t)(start + 16);
        CHECK(f.owner.forward_open == false);
    }
    CHECK(f.ring.end == expect_end);
    CHECK(dev.count("launch") == 4);
    std::puts("[PASS 3/15] repeated contiguous slices each absorb and leave the ring committed.");
}

// Stage 4: the gap rule. A slice that starts above the committed end still absorbs and
// publishes, and the floor moves according to the plan.
void test_gap_floor_and_end_rules() {
    Fixture f;
    CHECK(f.ok);
    FakeDevice dev;
    auto driver = driver_for(f, dev);
    std::string err;

    const uint32_t prompt = (uint32_t)f.span.keep_window + 512u;
    const int first = (int)prompt - 128;
    CHECK(driver(slice_of(first, 16, (int)prompt), err));
    CHECK(f.ring.end == (uint32_t)(first + 16));
    const uint32_t floor_after_first = f.ring.from;

    // A gap: the next slice starts well above the committed end.
    const int second = first + 16 + 64;
    CHECK(driver(slice_of(second, 16, (int)prompt), err));
    CHECK(f.ring.end == (uint32_t)(second + 16));
    CHECK(f.ring.from >= floor_after_first);
    CHECK(f.ring.phase == Dflash2RingPhase::Committed);
    std::puts("[PASS 4/15] a gapped slice absorbs, advances end and never moves the floor backwards.");
}

// Stage 5: a pre-record synchronization failure poisons the ring and borrows nothing.
void test_pre_sync_failure_poisons_without_borrow() {
    Fixture f;
    CHECK(f.ok);
    FakeDevice dev;
    auto driver = driver_for(f, dev);
    dev.fail_sync_at = 1;
    std::string err;

    const uint32_t prompt = (uint32_t)f.span.keep_window + 64u;
    const NcPrefillSlice slice = slice_of((int)prompt - 8, 8, (int)prompt);
    const Dflash2RingState before = f.ring;
    CHECK(!driver(slice, err));
    CHECK(!err.empty());
    CHECK(f.ring.phase == Dflash2RingPhase::Poisoned);
    CHECK(f.ring.poison == Dflash2RingPoisonCause::StreamFailure);
    CHECK(f.ring.from == before.from && f.ring.end == before.end);
    CHECK(dev.count("launch") == 0);
    CHECK(f.owner.forward_open == false);
    CHECK(err == "prompt absorb: sync failed as requested");
    std::puts("[PASS 5/15] a pre-record sync failure poisons with StreamFailure and launches nothing.");
}

// Stage 6: begin_forward rejections leave the ring untouched and the forward closed.
void test_begin_forward_rejections() {
    struct Case {
        const char* what;
        int rows;            // slice rows; 0 means "keep the caller's"
        bool null_taps;
        bool misaligned_taps;
        int device;
        int slot_rows;       // tap ring capacity in rows
    };
    const Case cases[] = {
        {"null taps", 8, true, false, 0, (int)kTapRows},
        {"misaligned taps", 8, false, true, 0, (int)kTapRows},
        {"taps on another device", 8, false, false, 1, (int)kTapRows},
        // A tap ring smaller than the captured extent is deliberately NOT a case here:
        // the driver refuses slice.rows > plan.max_tap_rows before any callback, and the
        // owner's own extent check compares against the same capacity, so that rejection
        // is unreachable through this seam. It stays covered in the owner's test.
    };
    for (const Case& c : cases) {
        Fixture f;
        CHECK(f.ok);
        FakeDevice dev;
        dev.ring = &f.ring;
        dev.owner = &f.owner;
        TapRing taps((uint64_t)c.slot_rows, c.misaligned_taps);
        Dflash2PromptAbsorbDriver driver{
            f.cfg, f.plan, f.ring, f.owner, f.span,
            dev.device(c.null_taps ? nullptr : taps.ptr, c.device)};
        std::string err;

        const uint32_t prompt = (uint32_t)f.span.keep_window + 64u;
        const int start = (int)prompt - c.rows;
        const Dflash2RingState before = f.ring;
        CHECK(!driver(slice_of(start, c.rows, (int)prompt), err));
        if (err.empty()) std::fprintf(stderr, "case %s produced no error\n", c.what);
        CHECK(!err.empty());
        CHECK(dev.count("launch") == 0);
        CHECK(f.owner.forward_open == false);
        const bool unchanged = f.ring.phase == before.phase && f.ring.from == before.from &&
                               f.ring.end == before.end && f.ring.taps_fresh == before.taps_fresh;
        if (!unchanged)
            std::fprintf(stderr, "case %s changed the ring: phase %d from %u end %u\n", c.what,
                         (int)f.ring.phase, f.ring.from, f.ring.end);
        CHECK(unchanged);
    }

    // An already-open forward is rejected too, and the pre-existing one is left open.
    {
        Fixture f;
        CHECK(f.ok);
        std::string err;
        Dflash2TargetTaps borrow;
        borrow.ptr = f.taps.ptr;
        borrow.rows = 8;
        borrow.device = 0;
        CHECK(dflash2_owner_begin_forward(f.owner, borrow, err));
        err.clear();
        const uint32_t prompt = (uint32_t)f.span.keep_window + 64u;
        const Dflash2RingState before = f.ring;
        FakeDevice dev2;
        auto driver2 = driver_for(f, dev2);
        CHECK(!driver2(slice_of((int)prompt - 8, 8, (int)prompt), err));
        CHECK(err.find("still open") != std::string::npos);
        CHECK(f.owner.forward_open == true);
        CHECK(f.ring.phase == before.phase && f.ring.from == before.from &&
              f.ring.end == before.end);
        std::string ignored;
        CHECK(dflash2_owner_end_forward(f.owner, ignored));
    }
    std::puts("[PASS 6/15] begin_forward rejections leave the ring unchanged and launch nothing.");
}

// Stage 7: a record rejection closes the borrow and poisons nothing by itself, because
// the record entry point only rejects on a state or plan inconsistency.
void test_record_error_closes_borrow() {
    Fixture f;
    CHECK(f.ok);
    FakeDevice dev;
    auto driver = driver_for(f, dev);
    std::string err;

    // Make the ring look like it already holds fresh taps, so record_prompt_taps
    // rejects while begin_forward still succeeds.
    const uint32_t prompt = (uint32_t)f.span.keep_window + 64u;
    CHECK(driver(slice_of((int)prompt - 16, 16, (int)prompt), err));
    CHECK(err.empty());

    // To reach a record rejection the ring has to be consistent enough for the driver's
    // own pre-checks and inconsistent for record_prompt_taps. A valid Committed ring
    // whose end sits above the slice start does that: the driver's checks pass, the
    // owner borrows, and the record call refuses the overlap.
    Fixture g;
    CHECK(g.ok);
    FakeDevice dev2;
    auto driver2 = driver_for(g, dev2);
    g.ring.phase = Dflash2RingPhase::Committed;
    g.ring.from = (uint32_t)prompt - 32u;
    g.ring.end = (uint32_t)prompt - 16u;
    const Dflash2RingState before = g.ring;
    CHECK(!driver2(slice_of((int)prompt - 24, 8, (int)prompt), err));
    CHECK(err.find("overlaps committed rows") != std::string::npos);
    CHECK(dev2.count("launch") == 0);
    CHECK(g.owner.forward_open == false);
    // record_prompt_taps rejects before it mutates, so the ring is still Committed here
    // and the guard has nothing to poison. Unchanged is the property that matters: the
    // slice borrowed and launched nothing, and no span was published.
    CHECK(g.ring.phase == Dflash2RingPhase::Committed);
    CHECK(g.ring.from == before.from && g.ring.end == before.end);
    std::puts("[PASS 7/15] a record rejection closes the borrow and launches nothing.");
}

// Stage 8: a launch failure after begin poisons the ring, because the taps are gone.
void test_launch_failure_poisons_and_closes() {
    Fixture f;
    CHECK(f.ok);
    FakeDevice dev;
    auto driver = driver_for(f, dev);
    dev.fail_launch_at = 1;
    std::string err;

    const uint32_t prompt = (uint32_t)f.span.keep_window + 64u;
    const Dflash2RingState before = f.ring;
    CHECK(!driver(slice_of((int)prompt - 8, 8, (int)prompt), err));
    CHECK(err == "prompt absorb: launch failed as requested");
    CHECK(f.ring.phase == Dflash2RingPhase::Poisoned);
    CHECK(f.ring.poison == Dflash2RingPoisonCause::StreamFailure);
    CHECK(f.ring.from == before.from && f.ring.end == before.end);
    CHECK(f.owner.forward_open == false);
    CHECK(dev.count("sync") == 1);
    std::puts("[PASS 8/15] a failed launch poisons with StreamFailure and drops the borrow exactly once.");
}

// Stage 9: a post-launch sync failure poisons through complete_absorb(false).
void test_post_sync_failure_poisons() {
    Fixture f;
    CHECK(f.ok);
    FakeDevice dev;
    auto driver = driver_for(f, dev);
    dev.fail_sync_at = 2;
    std::string err;

    const uint32_t prompt = (uint32_t)f.span.keep_window + 64u;
    const Dflash2RingState before = f.ring;
    CHECK(!driver(slice_of((int)prompt - 8, 8, (int)prompt), err));
    CHECK(err == "prompt absorb: sync failed as requested");
    CHECK(f.ring.phase == Dflash2RingPhase::Poisoned);
    CHECK(f.ring.poison == Dflash2RingPoisonCause::StreamFailure);
    CHECK(f.ring.from == before.from && f.ring.end == before.end);
    CHECK(dev.count("launch") == 1);
    CHECK(f.owner.forward_open == false);
    std::puts("[PASS 9/15] a post-launch sync failure poisons without publishing end.");
}

// Stage 10: a poisoned ring is refused before any callback.
void test_poisoned_ring_refused() {
    Fixture f;
    CHECK(f.ok);
    FakeDevice dev;
    auto driver = driver_for(f, dev);
    dflash2_ring_poison(f.ring, Dflash2RingPoisonCause::StreamFailure);
    std::string err;

    const uint32_t prompt = (uint32_t)f.span.keep_window + 64u;
    const Dflash2RingState before = f.ring;
    CHECK(!driver(slice_of((int)prompt - 8, 8, (int)prompt), err));
    CHECK(err.find("poisoned") != std::string::npos);
    CHECK(dev.calls.empty());
    CHECK(f.ring.phase == before.phase && f.ring.poison == before.poison);
    std::puts("[PASS 10/15] a poisoned ring is refused before any callback or state change.");
}

// Stage 11: argument and geometry rejections are pure.
void test_pure_rejections() {
    struct Case {
        const char* what;
        int start;
        int rows;
        int prompt_end;
    };
    const Case cases[] = {
        {"zero rows", 0, 0, 100},
        {"negative rows", 0, -1, 100},
        {"negative start", -4, 4, 100},
        {"negative prompt_end", 0, 4, -1},
        {"slice past prompt_end", 98, 8, 100},
    };
    for (const Case& c : cases) {
        Fixture f;
        CHECK(f.ok);
        FakeDevice dev;
        auto driver = driver_for(f, dev);
        std::string err;
        const Dflash2RingState before = f.ring;
        CHECK(!driver(slice_of(c.start, c.rows, c.prompt_end), err));
        if (err.empty()) std::fprintf(stderr, "case %s produced no error\n", c.what);
        CHECK(!err.empty());
        CHECK(dev.calls.empty());
        CHECK(f.ring.phase == before.phase && f.ring.from == before.from &&
              f.ring.end == before.end);
        CHECK(f.owner.forward_open == false);
    }

    // rows > max_chunk is refused before any callback.
    {
        Fixture f;
        CHECK(f.ok);
        FakeDevice dev;
        auto driver = driver_for(f, dev);
        std::string err;
        const int rows = (int)f.plan.max_tap_rows + 1;
        const Dflash2RingState before = f.ring;
        CHECK(!driver(slice_of(0, rows, rows + 1), err));
        CHECK(err.find("exceeds max_chunk") != std::string::npos);
        CHECK(dev.calls.empty());
        CHECK(f.ring.phase == before.phase && f.ring.from == before.from &&
              f.ring.end == before.end);
    }

    // An incomplete seam is refused, so a null callback cannot reach a ring call.
    {
        Fixture f;
        CHECK(f.ok);
        std::string err;
        Dflash2PromptAbsorbDriver driver{f.cfg, f.plan, f.ring, f.owner, f.span,
                                         Dflash2PromptAbsorbDevice{}};
        CHECK(!driver(slice_of(0, 8, 100), err));
        CHECK(err.find("device seam is incomplete") != std::string::npos);
        CHECK(f.ring.phase == Dflash2RingPhase::Empty);
    }
    std::puts("[PASS 11/15] argument, chunk-bound and seam rejections are pure and launch nothing.");
}

// Stage 12: a slice that straddles the keep-window boundary is absorbed in full. The
// rule is the plan's, and this holds the driver to it: no partial slice, no trimming of
// total_rows to the part above keep_from.
void test_straddling_keep_window_absorbs_whole_slice() {
    Fixture f;
    CHECK(f.ok);
    FakeDevice dev;
    auto driver = driver_for(f, dev);
    std::string err;

    const uint32_t prompt = (uint32_t)f.span.keep_window + 256u;
    const Dflash2PromptChunkPlan chunk_keep = [&] {
        Dflash2PromptChunkPlan c;
        std::string e;
        CHECK(dflash2_prompt_chunk_plan(f.span, prompt, 0u, 16u, 0u, 0u, c, e));
        return c;
    }();
    // keep_from is prompt_end - keep_window; start below it, end above it.
    const int start = (int)chunk_keep.keep_from - 8;
    CHECK(start >= 0);
    const int rows = 16;
    CHECK((uint32_t)(start + rows) > chunk_keep.keep_from);

    CHECK(driver(slice_of(start, rows, (int)prompt), err));
    CHECK(err.empty());
    CHECK(f.ring.phase == Dflash2RingPhase::Committed);
    CHECK(f.ring.end == (uint32_t)(start + rows));
    CHECK(dev.seen.size() == 1);
    // The WHOLE slice absorbs: start is the slice start and the row count is the slice
    // row count, not the rows above keep_from.
    CHECK(dev.seen[0].start == (uint32_t)start);
    CHECK(dev.seen[0].total_rows == (uint64_t)rows);
    CHECK(dev.seen[0].captured_rows == (uint64_t)rows);
    std::puts("[PASS 12/15] a slice straddling keep_window absorbs in full, never trimmed.");
}

// Stage 13: the RAII guard. An exception out of a callback closes the borrow and
// poisons a ring left waiting for an absorb.
void test_raii_guard_on_exception() {
    {
        Fixture f;
        CHECK(f.ok);
        FakeDevice dev;
        auto driver = driver_for(f, dev);
        dev.throw_from_sync = true;
        std::string err;
        const uint32_t prompt = (uint32_t)f.span.keep_window + 64u;
        bool threw = false;
        try {
            (void)driver(slice_of((int)prompt - 8, 8, (int)prompt), err);
        } catch (const std::exception&) {
            threw = true;
        }
        CHECK(threw);
        CHECK(f.owner.forward_open == false);
        CHECK(f.ring.phase != Dflash2RingPhase::PendingAbsorb);
    }
    {
        Fixture f;
        CHECK(f.ok);
        FakeDevice dev;
        auto driver = driver_for(f, dev);
        dev.throw_from_launch = true;
        std::string err;
        const uint32_t prompt = (uint32_t)f.span.keep_window + 64u;
        bool threw = false;
        try {
            (void)driver(slice_of((int)prompt - 8, 8, (int)prompt), err);
        } catch (const std::exception&) {
            threw = true;
        }
        CHECK(threw);
        CHECK(f.owner.forward_open == false);
        CHECK(f.ring.phase == Dflash2RingPhase::Poisoned);
    }
    std::puts("[PASS 13/15] an exception out of a callback drops the borrow and leaves no pending ring.");
}

// Stage 13: the absorb options map the slice and keep the plan's full tap capacity.
void test_options_mapping() {
    Fixture f;
    CHECK(f.ok);
    FakeDevice dev;
    auto driver = driver_for(f, dev);
    std::string err;
    const uint32_t prompt = (uint32_t)f.span.keep_window + 64u;
    const int start = (int)prompt - 12;
    CHECK(driver(slice_of(start, 12, (int)prompt), err));
    CHECK(dev.seen.size() == 1);
    const Dflash2AbsorbOptions& o = dev.seen[0];
    CHECK(o.start == (uint32_t)start);
    CHECK(o.total_rows == 12u);
    CHECK(o.tap_offset_rows == 0u);
    CHECK(o.captured_rows == 12u);
    CHECK(o.max_tap_rows == f.plan.max_tap_rows);
    CHECK(o.max_tap_rows == kTapRows);
    CHECK(o.tree_mode == false);
    CHECK(o.kv_snapshots == false);
    CHECK(o.use_shortlist == false);
    std::puts("[PASS 14/15] absorb options carry the slice window and the plan's full tap capacity.");
}

// Stage 14: a slice that is not one chunk is refused, and a full-capacity slice is the
// largest window the driver will absorb.
void test_chunk_bound_and_full_capacity() {
    Fixture f;
    CHECK(f.ok);
    FakeDevice dev;
    auto driver = driver_for(f, dev);
    std::string err;

    const uint32_t prompt = (uint32_t)f.span.keep_window + (uint32_t)kTapRows + 64u;
    const int rows = (int)kTapRows;
    const int start = (int)prompt - rows - 1;
    std::string capacity_err;
    // One row over the chunk bound, still inside prompt_end, so the chunk check is the
    // one that fires rather than the slice-bounds check.
    CHECK(!driver(slice_of(start, rows + 1, (int)prompt), capacity_err));
    CHECK(capacity_err.find("exceeds max_chunk") != std::string::npos);
    CHECK(dev.calls.empty());

    CHECK(driver(slice_of(start + 1, rows, (int)prompt), err));
    CHECK(err.empty());
    CHECK(f.ring.end == (uint32_t)(start + 1 + rows));
    CHECK(dev.seen.size() == 1);
    CHECK(dev.seen[0].max_tap_rows == kTapRows);
    CHECK(dev.seen[0].captured_rows == (uint64_t)rows);
    std::puts("[PASS 15/15] the largest absorbed window is max_chunk rows and one row more is refused.");
}

// Stage 0: the driver holds no session state, and a capture-only run never builds one.
void test_driver_is_a_seam_not_a_session() {
    static_assert(sizeof(Dflash2PromptAbsorbDriver) <=
                      sizeof(const Dflash2Config&) + sizeof(const Dflash2BufferPlan&) +
                          sizeof(Dflash2RingState&) + sizeof(Dflash2BufferOwner&) +
                          sizeof(Dflash2SpanRingPlan) + sizeof(Dflash2PromptAbsorbDevice) + 8,
                  "the driver carries references and value fields only, no owned workspace");
    std::puts("[PASS 0/15] the driver is a seam over caller-owned state, not a session.");
}

}  // namespace

int main() {
    test_driver_is_a_seam_not_a_session();
    test_skip_when_plan_says_no_absorb();
    test_absorbing_slice_order_and_publish();
    test_repeated_slices_stay_clean();
    test_gap_floor_and_end_rules();
    test_pre_sync_failure_poisons_without_borrow();
    test_begin_forward_rejections();
    test_record_error_closes_borrow();
    test_launch_failure_poisons_and_closes();
    test_post_sync_failure_poisons();
    test_poisoned_ring_refused();
    test_pure_rejections();
    test_straddling_keep_window_absorbs_whole_slice();
    test_raii_guard_on_exception();
    test_options_mapping();
    test_chunk_bound_and_full_capacity();

    if (g_failures != 0) {
        std::fprintf(stderr, "FAILED: test_dflash2_prompt_absorb (%d failed checks)\n", g_failures);
        return 1;
    }
    std::puts("PASS: test_dflash2_prompt_absorb");
    return 0;
}
