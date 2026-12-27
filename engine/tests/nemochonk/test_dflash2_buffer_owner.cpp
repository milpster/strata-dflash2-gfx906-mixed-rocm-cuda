// engine/tests/nemochonk/test_dflash2_buffer_owner.cpp
//
// Host-only (CUDA-free) checks for the DFlash2 buffer ownership contract in
// engine/include/strata/nemochonk/nc_dflash2_buffer_owner.hpp. No CUDA, GPU,
// engine runtime, network or production service is used. Allocation, release and
// synchronization are a fault-injecting CPU double.
// =============================================================================

#include "strata/nemochonk/nc_dflash2_buffer_owner.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <type_traits>
#include <unordered_set>
#include <utility>
#include <vector>

using namespace strata::nemochonk;

// The owner is the only record of its allocations, so the type itself has to refuse
// to duplicate that record: a copy that compiled would be a double free waiting for a
// caller. These are compile-time checks, not documentation.
static_assert(!std::is_copy_constructible<Dflash2BufferOwner>::value,
              "a copy would carry the same live slots and free them twice");
static_assert(!std::is_copy_assignable<Dflash2BufferOwner>::value,
              "a copy would carry the same live slots and free them twice");
static_assert(!std::is_move_assignable<Dflash2BufferOwner>::value,
              "assignment would drop the destination's live record");
static_assert(!std::is_assignable<Dflash2BufferOwner&, Dflash2BufferOwner&&>::value,
              "assignment would drop the destination's live record");
// The record transfer is private and must stay private: a public one lets any caller
// install a record over a live destination, or onto the owner itself, and lose it
// without a report. Naming the member is only well-formed when access is allowed, so
// this fails the build if the private section is widened.
template <typename T, typename = void>
struct transfer_is_reachable : std::false_type {};
template <typename T>
struct transfer_is_reachable<T, decltype(void(&T::take_record))> : std::true_type {};
static_assert(!transfer_is_reachable<Dflash2BufferOwner>::value,
              "take_record() must stay private; a reachable transfer drops records");

static_assert(std::is_move_constructible<Dflash2BufferOwner>::value,
              "move construction is the one transfer of a record");
static_assert(std::is_nothrow_move_constructible<Dflash2BufferOwner>::value,
              "a move hands the record over and must not fail half way");

namespace {

int g_failures = 0;

#define CHECK(cond) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        ++g_failures; \
    } \
} while (0)

constexpr uint64_t kDeviceAlignment = 256;

struct Block {
    void* ptr = nullptr;      // pointer handed to the owner
    void* base = nullptr;     // real allocation, freed exactly once
    uint64_t bytes = 0;
    bool live = false;
};

// Fault-injecting host double for the allocation seam. It records every call so
// the tests can assert "nothing was allocated", check alignment and overlap, and
// observe free order.
struct FakeAllocator {
    std::vector<Block> blocks;
    std::vector<void*> free_order;
    // Pointers whose free definitely fails without touching the allocation, so the
    // owner may safely retry them.
    std::unordered_set<void*> refuse_free;
    // Pointers whose free outcome is indeterminate: the double deliberately does
    // NOT free them and reports Unknown, modelling a driver call whose side of the
    // free cannot be established.
    std::unordered_set<void*> unknown_free;
    int alloc_calls = 0;
    int alloc_fail_at = -1;      // 1-based call index that returns nullptr
    int release_calls = 0;
    int release_fail_at = -1;    // 1-based call index that reports NotFreed
    int sync_calls = 0;
    bool sync_ok = true;
    bool force_misaligned = false;
    bool share_last_block = false;
    uint64_t live_bytes = 0;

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
        if (a.alloc_fail_at > 0 && a.alloc_calls == a.alloc_fail_at) return nullptr;
        void* ptr = nullptr;
        const uint64_t align = alignment > kDeviceAlignment ? alignment : kDeviceAlignment;
        if (a.share_last_block && !a.blocks.empty()) {
            ptr = a.blocks.back().ptr;
        } else {
            const size_t sz = static_cast<size_t>((bytes + align - 1) / align * align);
            ptr = std::aligned_alloc(static_cast<size_t>(align), sz);
        }
        if (ptr == nullptr) return nullptr;
        void* base = ptr;
        if (a.force_misaligned) {
            ptr = static_cast<char*>(ptr) + 8;
            a.force_misaligned = false;
        }
        Block b;
        b.ptr = ptr;
        b.base = base;
        b.bytes = bytes;
        b.live = true;
        a.blocks.push_back(b);
        a.live_bytes += bytes;
        return ptr;
    }

    static Dflash2FreeOutcome release(void* ctx, void* ptr, uint64_t bytes) {
        FakeAllocator& a = *static_cast<FakeAllocator*>(ctx);
        for (Block& b : a.blocks) {
            if (b.ptr != ptr || !b.live) continue;
            ++a.release_calls;
            // Indeterminate: leave the allocation alone and say so honestly.
            if (a.unknown_free.count(ptr) != 0) return Dflash2FreeOutcome::Unknown;
            // Definitely still held, so a retry is safe.
            if (a.release_fail_at > 0 && a.release_calls == a.release_fail_at)
                return Dflash2FreeOutcome::NotFreed;
            if (a.refuse_free.count(ptr) != 0) return Dflash2FreeOutcome::NotFreed;
            b.live = false;
            b.ptr = nullptr;
            a.live_bytes -= bytes;
            a.free_order.push_back(ptr);
            // The overlapping-allocation case hands one pointer to two slots; the
            // real allocation is freed by whichever slot releases last.
            bool shared = false;
            for (const Block& other : a.blocks) {
                if (other.live && other.base == b.base) shared = true;
            }
            if (!shared) std::free(b.base);
            return Dflash2FreeOutcome::Freed;
        }
        std::fprintf(stderr, "release of an untracked pointer\n");
        ++g_failures;
        // The double cannot claim this pointer is freed, and it must not claim a
        // retry is safe either, so the honest answer is Unknown.
        return Dflash2FreeOutcome::Unknown;
    }

    static bool synchronize(void* ctx) {
        FakeAllocator& a = *static_cast<FakeAllocator*>(ctx);
        ++a.sync_calls;
        return a.sync_ok;
    }

    size_t live_count() const {
        size_t n = 0;
        for (const Block& b : blocks) {
            if (b.live) ++n;
        }
        return n;
    }

    // Test teardown only. An unresolved free is intentionally never retried by the
    // owner, so a test that exercises one must release the real allocation itself or
    // the sanitizer run would report a leak belonging to the double.
    void free_all_live() {
        for (Block& b : blocks) {
            if (!b.live) continue;
            b.live = false;
            bool shared = false;
            for (const Block& other : blocks) {
                if (other.live && other.base == b.base) shared = true;
            }
            if (!shared) std::free(b.base);
            b.base = nullptr;
        }
        live_bytes = 0;
    }
};

// The target's tap ring is a real device allocation and is 256-byte aligned; a
// std::vector<unsigned char> is not. Ownership checks include that alignment.
struct AlignedRing {
    void* ptr = nullptr;
    uint64_t bytes = 0;

    explicit AlignedRing(uint64_t n, uint64_t alignment = kDeviceAlignment) {
        bytes = n;
        const size_t sz = static_cast<size_t>((n + alignment - 1) / alignment * alignment);
        ptr = std::aligned_alloc(static_cast<size_t>(alignment), sz);
    }
    ~AlignedRing() { std::free(ptr); }
    AlignedRing(const AlignedRing&) = delete;
    AlignedRing& operator=(const AlignedRing&) = delete;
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

// The published plan with tap capture on at an explicit 1024-row Tmax.
bool make_plan(Dflash2BufferPlan& plan, uint64_t max_tap_rows = 1024) {
    Dflash2BufferPlanOptions opts;
    opts.max_tap_rows = max_tap_rows;
    std::string err;
    return dflash2_buffer_plan(published_config(), opts, plan, err);
}

size_t tap_entry_index_for_test(const Dflash2BufferPlan& plan) {
    for (size_t i = 0; i < plan.entries.size(); ++i) {
        if (plan.entries[i].ownership == Dflash2BufferOwnership::TargetTapRing) return i;
    }
    return static_cast<size_t>(-1);
}

Dflash2OwnerFacts capturing_facts(uint64_t max_tap_rows = 1024) {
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

std::vector<const Dflash2BufferEntry*> owned_entries(const Dflash2BufferPlan& plan) {
    std::vector<const Dflash2BufferEntry*> out;
    for (const Dflash2BufferEntry& e : plan.entries) {
        if (e.ownership != Dflash2BufferOwnership::TargetTapRing) out.push_back(&e);
    }
    return out;
}

// A moved-from owner must be a default-constructed owner in every field, not only in
// its byte counter. A fact, hook, slot, free list, counter or the forward flag left
// behind would let the old object act on, or claim, a record that now belongs to
// someone else.
void check_moved_from_is_empty(const Dflash2BufferOwner& from) {
    CHECK(from.facts.gpu_count == 0);
    CHECK(from.facts.compute_device == -1);
    CHECK(from.facts.capture_enabled == false);
    CHECK(!dflash2_owner_capture_enabled(from));
    // The plan's scalars too, not only its entry list: a reset that kept the geometry
    // would leave the moved-from owner looking like a plan without slots.
    CHECK(from.plan.span.layers == 0);
    CHECK(from.plan.span.block_size == 0);
    CHECK(from.plan.span.key_block == 0);
    CHECK(from.plan.span.max_span == 0);
    CHECK(from.plan.span.keep_window == 0);
    CHECK(from.plan.span.max_key_blocks == 0);
    for (int i = 0; i < nc_dflash2_layers; ++i) {
        CHECK(from.plan.span.layer[i].span == 0);
        CHECK(from.plan.span.layer[i].ring == 0);
    }
    CHECK(from.plan.absorb_batch_rows == 0);
    CHECK(from.plan.max_tap_rows == 0);
    CHECK(from.plan.max_tap_absorb_batches == 0);
    CHECK(from.plan.head_vocab == 0);
    CHECK(from.plan.chunks == 0);
    CHECK(from.plan.total_bytes == 0);
    CHECK(from.plan.draft_owned_device_bytes == 0);
    CHECK(from.plan.draft_owned_host_bytes == 0);
    CHECK(from.plan.target_borrowed_bytes == 0);
    CHECK(from.plan.entries.empty());
    CHECK(from.slots.empty());
    CHECK(from.hooks.acquire == nullptr);
    CHECK(from.hooks.release == nullptr);
    CHECK(from.hooks.synchronize == nullptr);
    CHECK(from.hooks.ctx == nullptr);
    CHECK(from.pending_frees.empty());
    CHECK(from.unresolved_frees.empty());
    CHECK(from.owned_bytes == 0);
    CHECK(from.unresolved_bytes == 0);
    CHECK(from.forward_open == false);
    CHECK(dflash2_owner_owned_bytes(from) == 0);
    CHECK(dflash2_owner_unresolved_bytes(from) == 0);
    CHECK(dflash2_owner_pending_free_count(from) == 0);
    CHECK(dflash2_owner_unresolved_free_count(from) == 0);
    CHECK(dflash2_owner_borrowed_taps(from) == nullptr);
}

// Stage 1: environment and plan rejection must never reach the allocator.
void test_rejections_allocate_nothing() {
    Dflash2BufferPlan plan;
    CHECK(make_plan(plan));

    struct Case {
        const char* what;
        Dflash2OwnerFacts facts;
        Dflash2BufferPlan plan;
        Dflash2AllocationHooks hooks;
    };
    FakeAllocator alloc;
    const Dflash2AllocationHooks good = alloc.hooks();

    std::vector<Case> cases;
    {
        Case c{"two GPUs", capturing_facts(), plan, good};
        c.facts.gpu_count = 2;
        cases.push_back(c);
    }
    {
        Case c{"zero GPUs", capturing_facts(), plan, good};
        c.facts.gpu_count = 0;
        cases.push_back(c);
    }
    {
        Case c{"peer device", capturing_facts(), plan, good};
        c.facts.peer_device = 1;
        cases.push_back(c);
    }
    {
        Case c{"device mismatch", capturing_facts(), plan, good};
        c.facts.allocation_device = 1;
        cases.push_back(c);
    }
    {
        Case c{"no compute device", capturing_facts(), plan, good};
        c.facts.compute_device = -1;
        cases.push_back(c);
    }
    {
        Case c{"capture without target max rows", capturing_facts(), plan, good};
        c.facts.observed_max_tap_rows = 0;
        cases.push_back(c);
    }
    {
        Case c{"plan sized for another Tmax", capturing_facts(), plan, good};
        c.facts.observed_max_tap_rows = 2048;
        cases.push_back(c);
    }
    {
        Case c{"capture with wrong target blocks", capturing_facts(), plan, good};
        c.facts.target_blocks = 32;
        cases.push_back(c);
    }
    {
        Case c{"capture with wrong target hidden", capturing_facts(), plan, good};
        c.facts.target_hidden = 4096;
        cases.push_back(c);
    }
    {
        Dflash2BufferPlanOptions opts;
        opts.max_tap_rows = 1024;
        Dflash2BufferPlan untapped;
        std::string err;
        CHECK(dflash2_buffer_plan(published_config(), opts, untapped, err));
        for (Dflash2BufferEntry& e : untapped.entries) {
            if (e.ownership != Dflash2BufferOwnership::TargetTapRing) continue;
            e.ownership = Dflash2BufferOwnership::DraftDevice;
        }
        Case c{"capture enabled without a tap ring", capturing_facts(), untapped, good};
        cases.push_back(c);
    }
    {
        Dflash2BufferPlan captured;
        CHECK(make_plan(captured));
        Dflash2OwnerFacts f = capturing_facts();
        f.capture_enabled = false;
        f.observed_max_tap_rows = 0;
        Case c{"tap rows unknown", f, captured, good};
        cases.push_back(c);
        f.observed_max_tap_rows = 512;
        cases.push_back({"plan for another Tmax while untapped", f, captured, good});
    }
    {
        // Dropping the tap ring must not silently succeed: the plan totals and
        // the borrowed bucket no longer agree with its entries.
        Dflash2BufferPlan no_ring;
        CHECK(make_plan(no_ring));
        for (size_t i = 0; i < no_ring.entries.size(); ++i) {
            if (no_ring.entries[i].ownership != Dflash2BufferOwnership::TargetTapRing) continue;
            no_ring.entries.erase(no_ring.entries.begin() + static_cast<long>(i));
            break;
        }
        Case c{"plan without a tap ring", capturing_facts(), no_ring, good};
        cases.push_back(c);
    }
    {
        Dflash2BufferPlan empty;
        Case c{"empty plan", capturing_facts(), empty, good};
        cases.push_back(c);
    }
    {
        // Only the target's tap ring: init would succeed with nothing to own and no
        // forward could ever run, so the owner refuses the plan.
        Dflash2BufferPlan tap_only;
        CHECK(make_plan(tap_only));
        for (size_t i = 0; i < tap_only.entries.size();) {
            const Dflash2BufferEntry& e = tap_only.entries[i];
            if (e.ownership == Dflash2BufferOwnership::TargetTapRing) {
                ++i;
                continue;
            }
            if (e.ownership == Dflash2BufferOwnership::DraftHostMapped)
                tap_only.draft_owned_host_bytes -= e.bytes;
            else
                tap_only.draft_owned_device_bytes -= e.bytes;
            tap_only.total_bytes -= e.bytes;
            tap_only.entries.erase(tap_only.entries.begin() + static_cast<long>(i));
        }
        Case c{"plan with only the tap ring", capturing_facts(), tap_only, good};
        cases.push_back(c);
    }
    {
        Dflash2BufferPlan tampered = plan;
        tampered.total_bytes += 1;
        Case c{"total bytes disagree", capturing_facts(), tampered, good};
        cases.push_back(c);
    }
    {
        Dflash2BufferPlan tampered = plan;
        tampered.target_borrowed_bytes += 1;
        Case c{"borrowed bytes disagree", capturing_facts(), tampered, good};
        cases.push_back(c);
    }
    {
        Dflash2BufferPlan tampered = plan;
        tampered.draft_owned_host_bytes += 1;
        Case c{"host bytes disagree", capturing_facts(), tampered, good};
        cases.push_back(c);
    }
    {
        Dflash2BufferPlan tampered = plan;
        for (Dflash2BufferEntry& e : tampered.entries) {
            if (e.ownership != Dflash2BufferOwnership::TargetTapRing) continue;
            e.lifetime = Dflash2BufferLifetime::DraftObject;
            break;
        }
        Case c{"tap ring with draft lifetime", capturing_facts(), tampered, good};
        cases.push_back(c);
    }
    {
        Dflash2BufferPlan tampered = plan;
        for (Dflash2BufferEntry& e : tampered.entries) {
            if (e.ownership != Dflash2BufferOwnership::TargetTapRing) continue;
            e.bytes -= 2;
            break;
        }
        Case c{"tap ring too small for Tmax", capturing_facts(), tampered, good};
        cases.push_back(c);
    }
    {
        Dflash2BufferPlan tampered = plan;
        tampered.entries.push_back(tampered.entries.back());
        Case c{"duplicate entry name", capturing_facts(), tampered, good};
        cases.push_back(c);
    }
    {
        Dflash2BufferPlan tampered = plan;
        for (Dflash2BufferEntry& e : tampered.entries) {
            if (e.ownership == Dflash2BufferOwnership::TargetTapRing) continue;
            e.allocation_alignment_bytes = 3;
            break;
        }
        Case c{"alignment not a power of two", capturing_facts(), tampered, good};
        cases.push_back(c);
    }
    {
        Dflash2BufferPlan tampered = plan;
        for (Dflash2BufferEntry& e : tampered.entries) {
            if (e.ownership == Dflash2BufferOwnership::TargetTapRing) continue;
            e.allocation_alignment_bytes = 4;
            if (e.min_alignment_bytes <= 4) continue;
            break;
        }
        Case c{"alignment below access minimum", capturing_facts(), tampered, good};
        cases.push_back(c);
    }
    {
        Case c{"no hooks at all", capturing_facts(), plan, Dflash2AllocationHooks{}};
        cases.push_back(c);
    }
    {
        Dflash2AllocationHooks null_ctx = good;
        null_ctx.ctx = nullptr;
        Case c{"null hook context", capturing_facts(), plan, null_ctx};
        cases.push_back(c);
    }

    for (const Case& c : cases) {
        const int before = alloc.alloc_calls;
        Dflash2BufferOwner o;
        std::string err;
        const bool ok = dflash2_owner_init(o, c.facts, c.plan, c.hooks, err);
        if (ok) std::fprintf(stderr, "FAIL: %s was accepted\n", c.what);
        CHECK(!ok);
        CHECK(!err.empty());
        CHECK(alloc.alloc_calls == before);
        CHECK(o.slots.empty());
        CHECK(alloc.live_count() == 0);
    }
}

// The multi-GPU opt-in (--dflash2-multi-gpu) widens the placement gate to two compute
// GPUs, but the owner still binds ONE device for both compute and allocation: the head
// card, where the tap ring sits. A mismatch is refused with the flag on exactly as it is
// with the flag off, and so is a peer expert card or a third card.
void test_multi_gpu_opt_in_two_cards() {
    Dflash2BufferPlan plan;
    CHECK(make_plan(plan));
    FakeAllocator alloc;
    Dflash2OwnerFacts two = capturing_facts();
    two.gpu_count = 2;
    two.multi_gpu = true;
    two.compute_device = 1;
    two.allocation_device = 1;

    Dflash2BufferOwner o;
    std::string err;
    CHECK(dflash2_owner_init(o, two, plan, alloc.hooks(), err));
    CHECK(err.empty());
    CHECK(o.facts.gpu_count == 2);
    CHECK(o.facts.multi_gpu);
    CHECK(o.facts.allocation_device == o.facts.compute_device);
    CHECK(alloc.alloc_calls == 0);
    CHECK(dflash2_owner_acquire(o, err));
    CHECK(alloc.live_bytes == plan.draft_owned_device_bytes + plan.draft_owned_host_bytes);
    CHECK(dflash2_owner_release(o, err));
    CHECK(alloc.live_count() == 0);

    struct Case {
        const char* what;
        Dflash2OwnerFacts facts;
        const char* needle;
    };
    std::vector<Case> cases;
    {
        // Same two cards, flag off: the single-GPU rule still answers.
        Dflash2OwnerFacts f = two;
        f.multi_gpu = false;
        cases.push_back(Case{"two GPUs without the opt-in", f, "single GPU required"});
    }
    {
        // Flag on, but the ring would be allocated off the compute card.
        Dflash2OwnerFacts f = two;
        f.allocation_device = 0;
        cases.push_back(Case{"opt-in allocation mismatch", f, "does not match compute device"});
    }
    {
        Dflash2OwnerFacts f = two;
        f.peer_device = 0;
        cases.push_back(Case{"opt-in with a peer expert card", f, "peer device 0"});
    }
    {
        Dflash2OwnerFacts f = two;
        f.gpu_count = 3;
        cases.push_back(Case{"opt-in with three cards", f, "at most 2 GPUs"});
    }
    {
        Dflash2OwnerFacts f = two;
        f.gpu_count = 0;
        cases.push_back(Case{"opt-in with no cards", f, "at most 2 GPUs"});
    }
    for (const Case& c : cases) {
        const int before = alloc.alloc_calls;
        Dflash2BufferOwner bad;
        std::string berr;
        const bool ok = dflash2_owner_init(bad, c.facts, plan, alloc.hooks(), berr);
        if (ok) std::fprintf(stderr, "FAIL: %s was accepted\n", c.what);
        CHECK(!ok);
        CHECK(berr.find(c.needle) != std::string::npos);
        CHECK(alloc.alloc_calls == before);
        CHECK(alloc.live_count() == 0);
    }
}

// Stage 2: a good acquire allocates every draft-owned slot, aligned and disjoint,
// and leaves the borrowed tap ring to the target.
void test_acquire_binds_separate_aligned_allocations() {
    Dflash2BufferPlan plan;
    CHECK(make_plan(plan));
    FakeAllocator alloc;
    Dflash2BufferOwner o;
    std::string err;
    CHECK(dflash2_owner_init(o, capturing_facts(), plan, alloc.hooks(), err));
    CHECK(o.slots.size() == plan.entries.size());
    CHECK(alloc.alloc_calls == 0);
    CHECK(dflash2_owner_acquire(o, err));
    CHECK(err.empty());

    const uint64_t expect_owned = plan.draft_owned_device_bytes + plan.draft_owned_host_bytes;
    CHECK(plan.total_bytes == expect_owned + plan.target_borrowed_bytes);
    CHECK(dflash2_owner_owned_bytes(o) == expect_owned);
    CHECK(alloc.alloc_calls == static_cast<int>(owned_entries(plan).size()));
    CHECK(alloc.live_count() == owned_entries(plan).size());
    CHECK(alloc.live_bytes == expect_owned);

    for (size_t i = 0; i < plan.entries.size(); ++i) {
        const Dflash2BufferEntry& e = plan.entries[i];
        const Dflash2BufferSlot& s = o.slots[i];
        if (dflash2_owner_detail::is_borrowed(e)) {
            CHECK(s.state == Dflash2BufferState::Unbound);
            CHECK(s.ptr == nullptr);
            continue;
        }
        CHECK(s.state == Dflash2BufferState::Owned);
        CHECK(s.ptr != nullptr);
        CHECK(s.bytes == e.bytes);
        CHECK(reinterpret_cast<uintptr_t>(s.ptr) % e.allocation_alignment_bytes == 0);
        for (size_t j = 0; j < i; ++j) {
            CHECK(!dflash2_owner_detail::overlaps(o.slots[i], o.slots[j]));
        }
    }
    CHECK(dflash2_owner_borrowed_taps(o) == nullptr);
    CHECK(dflash2_owner_pending_free_count(o) == 0);

    CHECK(dflash2_owner_release(o, err));
    CHECK(err.empty());
    CHECK(alloc.sync_calls == 1);
    CHECK(alloc.live_count() == 0);
    CHECK(dflash2_owner_owned_bytes(o) == 0);
}

// Stage 3: every borrow rejection leaves no borrow behind.
void test_begin_forward_rejections_borrow_nothing() {
    Dflash2BufferPlan plan;
    CHECK(make_plan(plan));
    FakeAllocator alloc;
    Dflash2BufferOwner o;
    std::string err;
    CHECK(dflash2_owner_init(o, capturing_facts(), plan, alloc.hooks(), err));
    const size_t row_bytes = static_cast<size_t>(nc_dflash2_tap_row_bytes());
    AlignedRing ring(plan.target_borrowed_bytes);
    CHECK(ring.ptr != nullptr);

    Dflash2TargetTaps taps;
    taps.ptr = ring.ptr;
    taps.rows = plan.max_tap_rows;
    taps.device = 0;
    {
        Dflash2TargetTaps none;
        none.rows = plan.max_tap_rows;
        none.device = 0;
        CHECK(!dflash2_owner_begin_forward(o, none, err));
        CHECK(dflash2_owner_borrowed_taps(o) == nullptr);
    }

    CHECK(dflash2_owner_acquire(o, err));
    const uint64_t owned_before = dflash2_owner_owned_bytes(o);

    {
        Dflash2TargetTaps missing = taps;
        missing.ptr = nullptr;
        CHECK(!dflash2_owner_begin_forward(o, missing, err));
        CHECK(!err.empty());
        CHECK(dflash2_owner_borrowed_taps(o) == nullptr);
    }
    {
        // Capture writes at least one row; zero rows means the forward captured
        // nothing and there is nothing to borrow.
        Dflash2TargetTaps no_rows = taps;
        no_rows.rows = 0;
        CHECK(!dflash2_owner_begin_forward(o, no_rows, err));
        CHECK(dflash2_owner_borrowed_taps(o) == nullptr);
    }
    {
        // One row past the target's max chunk cannot have been captured.
        Dflash2TargetTaps over = taps;
        over.rows = plan.max_tap_rows + 1;
        CHECK(!dflash2_owner_begin_forward(o, over, err));
        CHECK(dflash2_owner_borrowed_taps(o) == nullptr);
    }
    {
        Dflash2TargetTaps wrong_device = taps;
        wrong_device.device = 1;
        CHECK(!dflash2_owner_begin_forward(o, wrong_device, err));
        CHECK(dflash2_owner_borrowed_taps(o) == nullptr);
    }
    {
        // Only whole captured rows are read; a partial row cannot be a real capture.
        Dflash2TargetTaps rows_overflow = taps;
        rows_overflow.rows = UINT64_MAX / row_bytes + 1;
        CHECK(!dflash2_owner_begin_forward(o, rows_overflow, err));
        CHECK(dflash2_owner_borrowed_taps(o) == nullptr);
    }
    {
        // The target's ring is 256-byte aligned; a shifted start is not a real
        // allocation and would break every vectorized tap read.
        Dflash2TargetTaps misaligned = taps;
        misaligned.ptr = static_cast<void*>(static_cast<char*>(ring.ptr) + 8);
        CHECK(!dflash2_owner_begin_forward(o, misaligned, err));
        CHECK(dflash2_owner_borrowed_taps(o) == nullptr);
    }
    {
        // A tap ring overlapping an owned buffer is stale or aliased.
        Dflash2TargetTaps overlapping = taps;
        overlapping.ptr = o.slots[0].ptr;
        CHECK(!dflash2_owner_begin_forward(o, overlapping, err));
        CHECK(dflash2_owner_borrowed_taps(o) == nullptr);
    }
    CHECK(dflash2_owner_owned_bytes(o) == owned_before);
    CHECK(alloc.live_count() == owned_entries(plan).size());
    CHECK(dflash2_owner_release(o, err));
}

// Stage 4: the borrow is used for exactly one forward and is never retained,
// owned or freed.
void test_borrow_is_scoped_to_one_forward() {
    Dflash2BufferPlan plan;
    CHECK(make_plan(plan));
    FakeAllocator alloc;
    Dflash2BufferOwner o;
    std::string err;
    CHECK(dflash2_owner_init(o, capturing_facts(), plan, alloc.hooks(), err));
    CHECK(dflash2_owner_acquire(o, err));
    const uint64_t owned_before = dflash2_owner_owned_bytes(o);

    AlignedRing target_ring(plan.target_borrowed_bytes);
    Dflash2TargetTaps taps;
    taps.ptr = target_ring.ptr;
    taps.rows = plan.max_tap_rows;
    taps.device = 0;

    CHECK(dflash2_owner_begin_forward(o, taps, err));
    CHECK(err.empty());
    CHECK(dflash2_owner_borrowed_taps(o) == target_ring.ptr);
    CHECK(dflash2_owner_owned_bytes(o) == owned_before);
    CHECK(!dflash2_owner_begin_forward(o, taps, err));
    CHECK(dflash2_owner_borrowed_taps(o) == target_ring.ptr);

    CHECK(!dflash2_owner_release(o, err));
    CHECK(dflash2_owner_borrowed_taps(o) == target_ring.ptr);

    CHECK(dflash2_owner_end_forward(o, err));
    CHECK(err.empty());
    CHECK(dflash2_owner_borrowed_taps(o) == nullptr);
    CHECK(!dflash2_owner_end_forward(o, err));
    const size_t tap = dflash2_owner_detail::tap_entry_index(o.plan);
    CHECK(o.slots[tap].ptr == nullptr);
    CHECK(o.slots[tap].state == Dflash2BufferState::Unbound);
    CHECK(dflash2_owner_owned_bytes(o) == owned_before);

    // A second forward must borrow again; the first borrow was not kept.
    CHECK(dflash2_owner_begin_forward(o, taps, err));
    CHECK(dflash2_owner_borrowed_taps(o) == target_ring.ptr);
    CHECK(dflash2_owner_end_forward(o, err));

    CHECK(dflash2_owner_release(o, err));
    for (void* p : alloc.free_order) CHECK(p != target_ring.ptr);
    CHECK(alloc.live_count() == 0);
    CHECK(alloc.live_bytes == 0);
}

// Stage 5: release frees in reverse plan order after one synchronization.
void test_release_is_reverse_order_after_sync() {
    Dflash2BufferPlan plan;
    CHECK(make_plan(plan));
    FakeAllocator alloc;
    Dflash2BufferOwner o;
    std::string err;
    CHECK(dflash2_owner_init(o, capturing_facts(), plan, alloc.hooks(), err));
    CHECK(dflash2_owner_acquire(o, err));

    std::vector<void*> expected;
    for (size_t i = o.slots.size(); i > 0;) { --i;
        if (o.slots[i].state == Dflash2BufferState::Owned) expected.push_back(o.slots[i].ptr);
    }
    CHECK(dflash2_owner_release(o, err));
    CHECK(err.empty());
    CHECK(alloc.sync_calls == 1);
    CHECK(alloc.free_order.size() == expected.size());
    CHECK(alloc.free_order == expected);
}

// Stage 6: a failed allocation at any stage rolls back everything it created.
void test_partial_acquire_failure_reverses_cleanly() {
    Dflash2BufferPlan plan;
    CHECK(make_plan(plan));
    const size_t count = owned_entries(plan).size();
    for (size_t fail_at = 1; fail_at <= count; ++fail_at) {
        FakeAllocator alloc;
        alloc.alloc_fail_at = static_cast<int>(fail_at);
        Dflash2BufferOwner o;
        std::string err;
        CHECK(dflash2_owner_init(o, capturing_facts(), plan, alloc.hooks(), err));
        CHECK(!dflash2_owner_acquire(o, err));
        CHECK(!err.empty());
        CHECK(dflash2_owner_owned_bytes(o) == 0);
        CHECK(dflash2_owner_pending_free_count(o) == 0);
        CHECK(alloc.live_count() == 0);
        CHECK(alloc.live_bytes == 0);
        CHECK(alloc.alloc_calls == static_cast<int>(fail_at));
        // Freed in reverse order up to the failure point.
        CHECK(alloc.free_order.size() == fail_at - 1);
        for (size_t i = 0; i + 1 < o.slots.size(); ++i) {
            CHECK(o.slots[i].state == Dflash2BufferState::Unbound);
        }
        CHECK(dflash2_owner_acquire(o, err));
        CHECK(dflash2_owner_owned_bytes(o) != 0);
        CHECK(dflash2_owner_release(o, err));
    }
}

// Stage 7: a misaligned or overlapping allocation is rejected and undone.
void test_bad_allocation_is_rejected() {
    Dflash2BufferPlan plan;
    CHECK(make_plan(plan));
    {
        FakeAllocator alloc;
        alloc.force_misaligned = true;
        Dflash2BufferOwner o;
        std::string err;
        CHECK(dflash2_owner_init(o, capturing_facts(), plan, alloc.hooks(), err));
        CHECK(!dflash2_owner_acquire(o, err));
        CHECK(err.find("aligned") != std::string::npos);
        CHECK(dflash2_owner_owned_bytes(o) == 0);
        CHECK(alloc.live_count() == 0);
    }
    {
        FakeAllocator alloc;
        alloc.share_last_block = true;
        Dflash2BufferOwner o;
        std::string err;
        CHECK(dflash2_owner_init(o, capturing_facts(), plan, alloc.hooks(), err));
        CHECK(!dflash2_owner_acquire(o, err));
        CHECK(err.find("overlaps") != std::string::npos);
        CHECK(dflash2_owner_owned_bytes(o) == 0);
        CHECK(alloc.live_count() == 0);
    }
    {
        FakeAllocator alloc;
        alloc.force_misaligned = true;
        Dflash2BufferOwner o;
        std::string err;
        CHECK(dflash2_owner_init(o, capturing_facts(), plan, alloc.hooks(), err));
        CHECK(alloc.alloc_calls == 0);
        CHECK(!dflash2_owner_begin_forward(o, Dflash2TargetTaps{}, err));
        CHECK(alloc.alloc_calls == 0);
    }
}

// Stage 8: a failed free during rollback stays pending and retryable.
void test_failed_free_during_rollback_is_retryable() {
    Dflash2BufferPlan plan;
    CHECK(make_plan(plan));
    const size_t count = owned_entries(plan).size();
    FakeAllocator alloc;
    alloc.alloc_fail_at = static_cast<int>(count);
    alloc.release_fail_at = 1;
    Dflash2BufferOwner o;
    std::string err;
    CHECK(dflash2_owner_init(o, capturing_facts(), plan, alloc.hooks(), err));
    CHECK(!dflash2_owner_acquire(o, err));
    CHECK(dflash2_owner_pending_free_count(o) == 1);
    CHECK(alloc.live_count() == 1);
    // The slot that could not be freed is still owned, so its bytes still count.
    const size_t stuck = o.pending_frees[0];
    CHECK(dflash2_owner_owned_bytes(o) == o.plan.entries[stuck].bytes);
    CHECK(o.slots[stuck].state == Dflash2BufferState::FreePending);

    // Ownership is retained until the retry succeeds, and a new acquire waits.
    CHECK(!dflash2_owner_acquire(o, err));
    CHECK(dflash2_owner_pending_free_count(o) == 1);
    CHECK(dflash2_owner_owned_bytes(o) == o.plan.entries[stuck].bytes);
    alloc.release_fail_at = -1;
    CHECK(dflash2_owner_retry_pending_frees(o, err));
    CHECK(err.empty());
    CHECK(dflash2_owner_pending_free_count(o) == 0);
    CHECK(dflash2_owner_owned_bytes(o) == 0);
    CHECK(alloc.live_count() == 0);
}

// Stage 9: synchronization happens before the first free; a failed
// synchronization frees nothing and keeps ownership.
void test_sync_before_free_and_sync_failure() {
    Dflash2BufferPlan plan;
    CHECK(make_plan(plan));
    {
        FakeAllocator alloc;
        alloc.sync_ok = false;
        Dflash2BufferOwner o;
        std::string err;
        CHECK(dflash2_owner_init(o, capturing_facts(), plan, alloc.hooks(), err));
        CHECK(dflash2_owner_acquire(o, err));
        const uint64_t owned = dflash2_owner_owned_bytes(o);
        CHECK(!dflash2_owner_release(o, err));
        CHECK(err.find("synchroniz") != std::string::npos);
        CHECK(alloc.sync_calls == 1);
        CHECK(alloc.release_calls == 0);
        CHECK(alloc.free_order.empty());
        CHECK(alloc.live_count() == owned_entries(plan).size());
        CHECK(dflash2_owner_owned_bytes(o) == owned);

        alloc.sync_ok = true;
        CHECK(dflash2_owner_release(o, err));
        CHECK(alloc.sync_calls == 2);
        CHECK(alloc.live_count() == 0);
    }
    {
        // No synchronization hook at all: releasing would be unsafe.
        FakeAllocator alloc;
        Dflash2AllocationHooks hooks = alloc.hooks();
        hooks.synchronize = nullptr;
        Dflash2BufferOwner o;
        std::string err;
        CHECK(dflash2_owner_init(o, capturing_facts(), plan, hooks, err));
        CHECK(dflash2_owner_acquire(o, err));
        CHECK(!dflash2_owner_release(o, err));
        CHECK(alloc.live_count() == owned_entries(plan).size());
        CHECK(alloc.free_order.empty());
        // Ownership survived: supply the missing seam and release for real.
        o.hooks.synchronize = &FakeAllocator::synchronize;
        CHECK(dflash2_owner_release(o, err));
        CHECK(alloc.live_count() == 0);
    }
}

// Stage 10: a failed free during release keeps ownership and is retryable; a
// refused pointer never disappears silently.
void test_failed_free_during_release_is_retryable() {
    Dflash2BufferPlan plan;
    CHECK(make_plan(plan));
    FakeAllocator alloc;
    Dflash2BufferOwner o;
    std::string err;
    CHECK(dflash2_owner_init(o, capturing_facts(), plan, alloc.hooks(), err));
    CHECK(dflash2_owner_acquire(o, err));

    // Refuse one owned pointer: the allocator keeps reporting that it is held.
    const size_t held = 3;
    CHECK(o.slots[held].state == Dflash2BufferState::Owned);
    const uint64_t held_bytes = o.slots[held].bytes;
    alloc.refuse_free.insert(o.slots[held].ptr);

    CHECK(!dflash2_owner_release(o, err));
    CHECK(err.find("retry") != std::string::npos);
    CHECK(dflash2_owner_pending_free_count(o) == 1);
    CHECK(alloc.live_count() == 1);
    CHECK(alloc.live_bytes == held_bytes);
    CHECK(dflash2_owner_owned_bytes(o) == held_bytes);

    // Retrying before the allocator recovers keeps the slot.
    CHECK(!dflash2_owner_retry_pending_frees(o, err));
    CHECK(dflash2_owner_pending_free_count(o) == 1);
    CHECK(alloc.live_count() == 1);

    alloc.refuse_free.clear();
    CHECK(dflash2_owner_retry_pending_frees(o, err));
    CHECK(err.empty());
    CHECK(dflash2_owner_pending_free_count(o) == 0);
    CHECK(dflash2_owner_owned_bytes(o) == 0);
    CHECK(alloc.live_count() == 0);
}

// Stage 11: acquisition can be repeated after a clean release.
void test_reacquire_after_release() {
    Dflash2BufferPlan plan;
    CHECK(make_plan(plan));
    FakeAllocator alloc;
    Dflash2BufferOwner o;
    std::string err;
    CHECK(dflash2_owner_init(o, capturing_facts(), plan, alloc.hooks(), err));
    for (int round = 0; round < 3; ++round) {
        CHECK(dflash2_owner_acquire(o, err));
        CHECK(dflash2_owner_owned_bytes(o) ==
              plan.draft_owned_device_bytes + plan.draft_owned_host_bytes);
        CHECK(!dflash2_owner_acquire(o, err));
            AlignedRing ring(plan.target_borrowed_bytes);
        Dflash2TargetTaps taps;
        taps.ptr = ring.ptr;
        taps.rows = plan.max_tap_rows;
        taps.device = 0;
        CHECK(dflash2_owner_begin_forward(o, taps, err));
        CHECK(dflash2_owner_end_forward(o, err));
        CHECK(dflash2_owner_release(o, err));
        CHECK(alloc.live_count() == 0);
    }
    CHECK(alloc.sync_calls == 3);
}

// Stage 12: capture disabled still sizes the borrowed ring in the plan, so the
// plan needs the target's Tmax; the ring is never borrowed or freed.
void test_capture_disabled_never_touches_the_tap_ring() {
    Dflash2BufferPlan plan;
    CHECK(make_plan(plan));
    Dflash2OwnerFacts f = capturing_facts();
    f.capture_enabled = false;
    FakeAllocator alloc;
    Dflash2BufferOwner o;
    std::string err;
    CHECK(dflash2_owner_init(o, f, plan, alloc.hooks(), err));
    const size_t tap = dflash2_owner_detail::tap_entry_index(o.plan);
    CHECK(tap != static_cast<size_t>(-1));
    CHECK(!dflash2_owner_capture_enabled(o));

    CHECK(dflash2_owner_acquire(o, err));
    const uint64_t owned = dflash2_owner_owned_bytes(o);
    CHECK(owned == plan.draft_owned_device_bytes + plan.draft_owned_host_bytes);
    CHECK(o.slots[tap].state == Dflash2BufferState::Unbound);

    AlignedRing ring(plan.target_borrowed_bytes);
    Dflash2TargetTaps taps;
    taps.ptr = ring.ptr;
    taps.rows = plan.max_tap_rows;
    taps.device = 0;
    CHECK(!dflash2_owner_begin_forward(o, taps, err));
    CHECK(dflash2_owner_borrowed_taps(o) == nullptr);
    CHECK(dflash2_owner_owned_bytes(o) == owned);

    CHECK(dflash2_owner_release(o, err));
    for (void* p : alloc.free_order) CHECK(p != ring.ptr);
    CHECK(alloc.live_bytes == 0);
    CHECK(alloc.live_count() == 0);
}

// Stage 13: the audit reproduction for a stale pending free. Releasing twice with a
// failing free must not record the same slot twice, so one retry frees it exactly
// once and a second retry is a no-op.
void test_repeated_release_does_not_duplicate_pending() {
    Dflash2BufferPlan plan;
    CHECK(make_plan(plan));
    FakeAllocator alloc;
    Dflash2BufferOwner o;
    std::string err;
    CHECK(dflash2_owner_init(o, capturing_facts(), plan, alloc.hooks(), err));
    CHECK(dflash2_owner_acquire(o, err));

    const size_t held = 2;
    CHECK(o.slots[held].state == Dflash2BufferState::Owned);
    void* held_ptr = o.slots[held].ptr;
    const uint64_t held_bytes = o.slots[held].bytes;
    alloc.refuse_free.insert(held_ptr);

    CHECK(!dflash2_owner_release(o, err));
    CHECK(dflash2_owner_pending_free_count(o) == 1);
    // Repeating the release must not grow the pending list.
    CHECK(!dflash2_owner_release(o, err));
    CHECK(dflash2_owner_pending_free_count(o) == 1);
    CHECK(!dflash2_owner_release(o, err));
    CHECK(dflash2_owner_pending_free_count(o) == 1);
    CHECK(dflash2_owner_owned_bytes(o) == held_bytes);
    CHECK(alloc.live_count() == 1);

    // The pending index must be the held slot and not a duplicate of it.
    CHECK(o.pending_frees.size() == 1);
    CHECK(o.pending_frees[0] == held);

    alloc.refuse_free.clear();
    const int frees_before = alloc.release_calls;
    CHECK(dflash2_owner_retry_pending_frees(o, err));
    CHECK(err.empty());
    CHECK(dflash2_owner_pending_free_count(o) == 0);
    CHECK(dflash2_owner_owned_bytes(o) == 0);
    CHECK(alloc.live_count() == 0);
    // Exactly one real release for the stuck slot, so no double free happened.
    CHECK(alloc.release_calls - frees_before == 1);
    // A further retry has nothing to do and must not touch the seam.
    const int calls_after = alloc.release_calls;
    CHECK(dflash2_owner_retry_pending_frees(o, err));
    CHECK(alloc.release_calls == calls_after);
}

// Stage 14: a short forward is legal. Capture writes 1..max_chunk rows, so T below
// Tmax must borrow successfully and the borrowed extent is only the captured rows.
void test_short_forward_borrows_only_captured_rows() {
    Dflash2BufferPlan plan;
    CHECK(make_plan(plan));
    const size_t row_bytes = static_cast<size_t>(nc_dflash2_tap_row_bytes());
    FakeAllocator alloc;
    Dflash2BufferOwner o;
    std::string err;
    CHECK(dflash2_owner_init(o, capturing_facts(), plan, alloc.hooks(), err));
    CHECK(dflash2_owner_acquire(o, err));
    AlignedRing ring(plan.target_borrowed_bytes);
    const size_t tap = dflash2_owner_detail::tap_entry_index(o.plan);

    for (uint64_t rows = 1; rows <= plan.max_tap_rows; rows += 97) {
        Dflash2TargetTaps taps;
        taps.ptr = ring.ptr;
        taps.rows = rows;
        taps.device = 0;
        CHECK(dflash2_owner_begin_forward(o, taps, err));
        CHECK(err.empty());
        CHECK(dflash2_owner_borrowed_taps(o) == ring.ptr);
        // The borrow covers the captured rows, not the whole ring, while the
        // slot keeps the planned ring size.
        CHECK(o.slots[tap].claimed_bytes == rows * row_bytes);
        CHECK(o.slots[tap].claimed_bytes <= plan.target_borrowed_bytes);
        CHECK(o.slots[tap].bytes == plan.entries[tap].bytes);
        CHECK(dflash2_owner_end_forward(o, err));
        CHECK(o.slots[tap].claimed_bytes == 0);
        CHECK(o.slots[tap].bytes == plan.entries[tap].bytes);
    }
    // Exactly Tmax is still accepted.
    Dflash2TargetTaps full;
    full.ptr = ring.ptr;
    full.rows = plan.max_tap_rows;
    full.device = 0;
    CHECK(dflash2_owner_begin_forward(o, full, err));
    CHECK(o.slots[tap].claimed_bytes == plan.target_borrowed_bytes);
    CHECK(dflash2_owner_end_forward(o, err));
    CHECK(dflash2_owner_release(o, err));
}

// Stage 15: re-initialising an owner that still holds buffers is refused and does
// not leak or corrupt the existing accounting.
void test_reinit_with_held_buffers_is_refused() {
    Dflash2BufferPlan plan;
    CHECK(make_plan(plan));
    FakeAllocator first;
    FakeAllocator second;
    Dflash2BufferOwner o;
    std::string err;
    CHECK(dflash2_owner_init(o, capturing_facts(), plan, first.hooks(), err));
    CHECK(dflash2_owner_acquire(o, err));
    const uint64_t owned = dflash2_owner_owned_bytes(o);
    const size_t slot_count = o.slots.size();
    CHECK(owned != 0);

    // Re-init over a live owner must fail before touching anything.
    const int second_calls = second.alloc_calls;
    CHECK(!dflash2_owner_init(o, capturing_facts(), plan, second.hooks(), err));
    CHECK(err.find("release it first") != std::string::npos);
    CHECK(second.alloc_calls == second_calls);
    // The original owner, hooks and accounting are intact.
    CHECK(dflash2_owner_owned_bytes(o) == owned);
    CHECK(o.slots.size() == slot_count);
    CHECK(o.hooks.ctx == &first);
    CHECK(first.live_count() == owned_entries(plan).size());

    // An open forward is refused too, and the forward survives.
    AlignedRing ring(plan.target_borrowed_bytes);
    Dflash2TargetTaps taps;
    taps.ptr = ring.ptr;
    taps.rows = plan.max_tap_rows;
    taps.device = 0;
    CHECK(dflash2_owner_begin_forward(o, taps, err));
    CHECK(!dflash2_owner_init(o, capturing_facts(), plan, second.hooks(), err));
    CHECK(err.find("forward is still open") != std::string::npos);
    CHECK(dflash2_owner_borrowed_taps(o) == ring.ptr);
    CHECK(dflash2_owner_end_forward(o, err));

    // Pending frees block re-init as well, and remain retryable afterwards.
    const size_t held = 4;
    first.refuse_free.insert(o.slots[held].ptr);
    CHECK(!dflash2_owner_release(o, err));
    CHECK(dflash2_owner_pending_free_count(o) == 1);
    CHECK(!dflash2_owner_init(o, capturing_facts(), plan, second.hooks(), err));
    CHECK(dflash2_owner_pending_free_count(o) == 1);
    first.refuse_free.clear();
    CHECK(dflash2_owner_retry_pending_frees(o, err));
    CHECK(dflash2_owner_pending_free_count(o) == 0);

    // Only now is a clean re-init allowed, and the old allocator is empty.
    CHECK(dflash2_owner_owned_bytes(o) == 0);
    CHECK(first.live_count() == 0);
    CHECK(dflash2_owner_init(o, capturing_facts(), plan, second.hooks(), err));
    CHECK(o.hooks.ctx == &second);
    CHECK(dflash2_owner_acquire(o, err));
    CHECK(second.live_count() == owned_entries(plan).size());
    CHECK(dflash2_owner_release(o, err));
    CHECK(second.live_count() == 0);
}

// Stage 16: failed init must preserve the caller's existing data byte for byte.
void test_failed_init_preserves_existing_data() {
    Dflash2BufferPlan plan;
    CHECK(make_plan(plan));
    FakeAllocator alloc;
    Dflash2BufferOwner o;
    std::string err;
    CHECK(dflash2_owner_init(o, capturing_facts(), plan, alloc.hooks(), err));

    // Give the owner a distinctive, still-valid state we can compare against. The
    // owner is not copyable, so the reference state is read field by field.
    const size_t entries_before = o.plan.entries.size();
    const size_t slots_before = o.slots.size();
    const void* first_slot_before = o.slots[0].ptr;
    const uint64_t owned_before = o.owned_bytes;
    const size_t pending_before = o.pending_frees.size();
    const bool forward_before = o.forward_open;
    const void* ctx_before = o.hooks.ctx;
    const int compute_before = o.facts.compute_device;
    const bool capture_before = o.facts.capture_enabled;
    Dflash2OwnerFacts bad = capturing_facts();
    bad.gpu_count = 2;
    std::string sentinel = "unchanged";
    const bool ok = dflash2_owner_init(o, bad, plan, alloc.hooks(), sentinel);
    CHECK(!ok);
    CHECK(sentinel != "unchanged");
    CHECK(o.plan.entries.size() == entries_before);
    CHECK(o.slots.size() == slots_before);
    CHECK(o.slots[0].ptr == first_slot_before);
    CHECK(o.owned_bytes == owned_before);
    CHECK(o.pending_frees.size() == pending_before);
    CHECK(o.forward_open == forward_before);
    CHECK(o.hooks.ctx == ctx_before);
    CHECK(o.facts.compute_device == compute_before);
    CHECK(o.facts.capture_enabled == capture_before);

    // The preserved owner still works end to end.
    CHECK(dflash2_owner_acquire(o, err));
    CHECK(dflash2_owner_release(o, err));
    CHECK(alloc.live_count() == 0);
}

// Stage 17: a default-constructed owner never reaches the allocator, and neither
// does an owner whose plan was tampered with after init.
void test_uninitialised_owner_cannot_allocate() {
    FakeAllocator alloc;
    {
        Dflash2BufferOwner fresh;
        std::string err;
        CHECK(!dflash2_owner_acquire(fresh, err));
        CHECK(err.find("not initialised") != std::string::npos);
        CHECK(alloc.alloc_calls == 0);
        // A malformed owner is refused by every other entry point too, including
        // release and retry, rather than treating it as an empty no-op.
        CHECK(!dflash2_owner_release(fresh, err));
        CHECK(err.find("not initialised") != std::string::npos);
        CHECK(!dflash2_owner_retry_pending_frees(fresh, err));
        CHECK(!dflash2_owner_begin_forward(fresh, Dflash2TargetTaps{}, err));
        CHECK(!dflash2_owner_end_forward(fresh, err));
        CHECK(dflash2_owner_pending_free_count(fresh) == 0);
        CHECK(dflash2_owner_unresolved_free_count(fresh) == 0);
        CHECK(dflash2_owner_owned_bytes(fresh) == 0);
        CHECK(alloc.alloc_calls == 0);
        CHECK(alloc.release_calls == 0);
    }
    {
        // An owner with a plan but no seam cannot allocate either.
        Dflash2BufferPlan plan;
        CHECK(make_plan(plan));
        Dflash2BufferOwner o;
        o.plan = plan;
        o.slots.resize(plan.entries.size());
        std::string err;
        CHECK(!dflash2_owner_acquire(o, err));
        CHECK(alloc.alloc_calls == 0);
    }
    {
        // A plan whose entry list no longer matches the slot table is refused.
        Dflash2BufferPlan plan;
        CHECK(make_plan(plan));
        Dflash2BufferOwner o;
        std::string err;
        CHECK(dflash2_owner_init(o, capturing_facts(), plan, alloc.hooks(), err));
        o.plan.entries.pop_back();
        CHECK(!dflash2_owner_acquire(o, err));
        CHECK(alloc.alloc_calls == 0);
    }
}

// Stage 18: an Unknown free outcome is never reported as freed, is never retried,
// and keeps its bytes counted as held. This is the audit reproduction for a boolean
// seam collapsing "indeterminate" into a confident answer.
void test_unknown_free_outcome_is_never_retried() {
    Dflash2BufferPlan plan;
    CHECK(make_plan(plan));
    FakeAllocator alloc;
    Dflash2BufferOwner o;
    std::string err;
    CHECK(dflash2_owner_init(o, capturing_facts(), plan, alloc.hooks(), err));
    CHECK(dflash2_owner_acquire(o, err));
    const uint64_t owned = dflash2_owner_owned_bytes(o);

    const size_t held = 5;
    void* held_ptr = o.slots[held].ptr;
    const uint64_t held_bytes = o.slots[held].bytes;
    CHECK(held_bytes != 0);
    alloc.unknown_free.insert(held_ptr);

    CHECK(!dflash2_owner_release(o, err));
    CHECK(err.find("unknown outcome") != std::string::npos);
    // The indeterminate allocation is still counted as held, not reported freed.
    CHECK(dflash2_owner_owned_bytes(o) == held_bytes);
    CHECK(dflash2_owner_unresolved_bytes(o) == held_bytes);
    CHECK(dflash2_owner_unresolved_free_count(o) == 1);
    // It is not on the retryable list.
    CHECK(dflash2_owner_pending_free_count(o) == 0);
    CHECK(o.slots[held].state == Dflash2BufferState::FreeUnresolved);
    // Everything else was freed normally.
    CHECK(alloc.live_count() == 1);
    CHECK(alloc.live_bytes == held_bytes);

    // A retry must refuse to touch it rather than free a pointer that may be gone.
    const int calls_before = alloc.release_calls;
    CHECK(!dflash2_owner_retry_pending_frees(o, err));
    CHECK(err.find("unresolved") != std::string::npos);
    CHECK(alloc.release_calls == calls_before);
    CHECK(alloc.live_count() == 1);

    // Repeating the release must also not retry it, and must stay unresolved.
    CHECK(!dflash2_owner_release(o, err));
    CHECK(dflash2_owner_unresolved_free_count(o) == 1);
    CHECK(dflash2_owner_unresolved_bytes(o) == held_bytes);
    CHECK(alloc.release_calls == calls_before);
    CHECK(alloc.live_count() == 1);

    // The owner cannot be quietly reused or re-initialised while it is unresolved.
    CHECK(!dflash2_owner_acquire(o, err));
    CHECK(!dflash2_owner_begin_forward(o, Dflash2TargetTaps{}, err));
    CHECK(!dflash2_owner_init(o, capturing_facts(), plan, alloc.hooks(), err));
    CHECK(err.find("release it first") != std::string::npos);
    CHECK(dflash2_owner_unresolved_free_count(o) == 1);

    // Resolving to Unknown is refused: it changes nothing.
    CHECK(!dflash2_owner_resolve_unresolved(o, held, Dflash2FreeOutcome::Unknown, err));
    CHECK(dflash2_owner_unresolved_free_count(o) == 1);

    // The owner cannot prove the allocation survived, so claiming the caller now holds
    // it must be a deliberate decision. Resolving to NotFreed makes it retryable and
    // keeps the bytes counted, which is the honest path back to a clean state.
    CHECK(dflash2_owner_resolve_unresolved(o, held, Dflash2FreeOutcome::NotFreed, err));
    CHECK(dflash2_owner_unresolved_free_count(o) == 0);
    CHECK(dflash2_owner_pending_free_count(o) == 1);
    CHECK(dflash2_owner_owned_bytes(o) == held_bytes);
    alloc.unknown_free.clear();
    CHECK(dflash2_owner_retry_pending_frees(o, err));
    CHECK(alloc.live_count() == 0);
    CHECK(dflash2_owner_owned_bytes(o) == 0);
    (void)owned;
}

// Stage 19: an Unknown outcome during acquire rollback is parked too, never
// retried, and the acquire still reports failure. Uses a purpose-built hook so the
// first rollback free is indeterminate.
void test_unknown_outcome_during_rollback() {
    Dflash2BufferPlan plan;
    CHECK(make_plan(plan));
    FakeAllocator alloc;
    // Forwards acquire and synchronize to the allocator and answers Unknown once.
    struct RollbackUnknown {
        Dflash2AllocationHooks inner;
        int frees = 0;
        static void* acquire(void* ctx, uint64_t bytes, uint64_t alignment) {
            RollbackUnknown& r = *static_cast<RollbackUnknown*>(ctx);
            return r.inner.acquire(r.inner.ctx, bytes, alignment);
        }
        static Dflash2FreeOutcome release(void* ctx, void* ptr, uint64_t bytes) {
            RollbackUnknown& r = *static_cast<RollbackUnknown*>(ctx);
            ++r.frees;
            if (r.frees == 1) return Dflash2FreeOutcome::Unknown;
            return r.inner.release(r.inner.ctx, ptr, bytes);
        }
        static bool synchronize(void* ctx) {
            RollbackUnknown& r = *static_cast<RollbackUnknown*>(ctx);
            return r.inner.synchronize(r.inner.ctx);
        }
    } proxy;
    proxy.inner = alloc.hooks();
    Dflash2AllocationHooks hooks;
    hooks.acquire = &RollbackUnknown::acquire;
    hooks.release = &RollbackUnknown::release;
    hooks.synchronize = &RollbackUnknown::synchronize;
    hooks.ctx = &proxy;

    Dflash2BufferOwner o;
    std::string err;
    CHECK(dflash2_owner_init(o, capturing_facts(), plan, hooks, err));
    // Fail the last allocation so a rollback has real frees to attempt.
    const size_t count = owned_entries(plan).size();
    alloc.alloc_fail_at = static_cast<int>(count);
    CHECK(!dflash2_owner_acquire(o, err));
    CHECK(err.find("allocation failed") != std::string::npos);
    CHECK(proxy.frees >= 1);
    CHECK(dflash2_owner_unresolved_free_count(o) == 1);
    CHECK(dflash2_owner_pending_free_count(o) == 0);
    CHECK(dflash2_owner_unresolved_bytes(o) != 0);
    // The indeterminate allocation still counts as held.
    CHECK(dflash2_owner_owned_bytes(o) == dflash2_owner_unresolved_bytes(o));
    CHECK(alloc.live_count() == 1);
    // Retrying cannot free it.
    const int calls_before = alloc.release_calls;
    CHECK(!dflash2_owner_retry_pending_frees(o, err));
    CHECK(alloc.release_calls == calls_before);
    CHECK(alloc.live_count() == 1);
    // The owner never frees it; the double releases its own memory at teardown.
    alloc.free_all_live();
}

// Stage 20: the borrowed tap extent must be disjoint from every owned buffer, and a
// captured extent that only partly overlaps one must be rejected. This is the
// captured-extent overlap reproduction; the full-ring overlap was already covered.
void test_captured_extent_must_be_disjoint() {
    Dflash2BufferPlan plan;
    CHECK(make_plan(plan));
    const size_t row_bytes = static_cast<size_t>(nc_dflash2_tap_row_bytes());
    FakeAllocator alloc;
    Dflash2BufferOwner o;
    std::string err;
    CHECK(dflash2_owner_init(o, capturing_facts(), plan, alloc.hooks(), err));
    CHECK(dflash2_owner_acquire(o, err));

    // Find an owned buffer large enough to host a short captured extent.
    size_t victim = static_cast<size_t>(-1);
    for (size_t i = 0; i < o.slots.size(); ++i) {
        if (o.slots[i].state != Dflash2BufferState::Owned) continue;
        if (o.slots[i].bytes >= row_bytes) { victim = i; break; }
    }
    CHECK(victim != static_cast<size_t>(-1));

    // A one-row capture placed inside an owned buffer: the extent, not the ring, is
    // what must be disjoint, so a short capture that lands on owned memory must be
    // rejected just like a full overlap.
    Dflash2TargetTaps inside;
    inside.ptr = o.slots[victim].ptr;
    inside.rows = 1;
    inside.device = 0;
    CHECK(!dflash2_owner_begin_forward(o, inside, err));
    CHECK(err.find("overlap") != std::string::npos);
    CHECK(dflash2_owner_borrowed_taps(o) == nullptr);

    // Starting one row before an owned buffer and running into it. The captured
    // extent, not the planned ring, is what has to be clear, so a capture that starts
    // outside and reaches inside must be rejected. The precondition is asserted rather
    // than guarded: a row is a whole number of alignment units, so this address is
    // aligned whenever the owned buffer is, and a silent skip would delete the check.
    CHECK(row_bytes % kDeviceAlignment == 0);
    char* owned = static_cast<char*>(o.slots[victim].ptr);
    CHECK(reinterpret_cast<uintptr_t>(owned) % kDeviceAlignment == 0);
    Dflash2TargetTaps into;
    into.ptr = owned - static_cast<std::ptrdiff_t>(row_bytes);
    into.rows = 2;   // one full row outside, one row inside the owned buffer
    into.device = 0;
    CHECK(reinterpret_cast<uintptr_t>(into.ptr) % kDeviceAlignment == 0);
    CHECK(!dflash2_owner_begin_forward(o, into, err));
    CHECK(err.find("overlap") != std::string::npos);
    CHECK(dflash2_owner_borrowed_taps(o) == nullptr);

    // A clear, aligned ring is accepted, which proves the check is about the captured
    // extent and not about rejecting everything near owned memory.
    AlignedRing ring(plan.target_borrowed_bytes);
    Dflash2TargetTaps ok;
    ok.ptr = ring.ptr;
    ok.rows = 1;
    ok.device = 0;
    CHECK(dflash2_owner_begin_forward(o, ok, err));
    CHECK(dflash2_owner_borrowed_taps(o) == ring.ptr);
    CHECK(dflash2_owner_end_forward(o, err));
    CHECK(dflash2_owner_release(o, err));
}

// Stage 21: every free outcome is distinct at the seam. A build that silently maps
// Unknown onto Freed or NotFreed cannot satisfy all three assertions.
void test_free_outcomes_are_distinct() {
    Dflash2BufferPlan plan;
    CHECK(make_plan(plan));

    // Freed: the slot is released and the byte count drops.
    {
        FakeAllocator alloc;
        Dflash2BufferOwner o;
        std::string err;
        CHECK(dflash2_owner_init(o, capturing_facts(), plan, alloc.hooks(), err));
        CHECK(dflash2_owner_acquire(o, err));
        CHECK(dflash2_owner_release(o, err));
        CHECK(dflash2_owner_owned_bytes(o) == 0);
        CHECK(dflash2_owner_unresolved_free_count(o) == 0);
        CHECK(dflash2_owner_pending_free_count(o) == 0);
    }
    // NotFreed: still owned, retryable, no unknown recorded.
    {
        FakeAllocator alloc;
        Dflash2BufferOwner o;
        std::string err;
        CHECK(dflash2_owner_init(o, capturing_facts(), plan, alloc.hooks(), err));
        CHECK(dflash2_owner_acquire(o, err));
        alloc.refuse_free.insert(o.slots[1].ptr);
        CHECK(!dflash2_owner_release(o, err));
        CHECK(dflash2_owner_pending_free_count(o) == 1);
        CHECK(dflash2_owner_unresolved_free_count(o) == 0);
        CHECK(dflash2_owner_owned_bytes(o) == o.slots[1].bytes);
        alloc.refuse_free.clear();
        CHECK(dflash2_owner_retry_pending_frees(o, err));
        CHECK(dflash2_owner_owned_bytes(o) == 0);
    }
    // Unknown: still owned, never retried, no pending recorded.
    {
        FakeAllocator alloc;
        Dflash2BufferOwner o;
        std::string err;
        CHECK(dflash2_owner_init(o, capturing_facts(), plan, alloc.hooks(), err));
        CHECK(dflash2_owner_acquire(o, err));
        alloc.unknown_free.insert(o.slots[1].ptr);
        CHECK(!dflash2_owner_release(o, err));
        CHECK(dflash2_owner_unresolved_free_count(o) == 1);
        CHECK(dflash2_owner_pending_free_count(o) == 0);
        CHECK(dflash2_owner_owned_bytes(o) == o.slots[1].bytes);
        CHECK(!dflash2_owner_retry_pending_frees(o, err));
        // Resolved as definitely freed, which clears the retained bytes without a
        // retry touching the pointer again.
        const int calls_before = alloc.release_calls;
        CHECK(dflash2_owner_resolve_unresolved(o, 1, Dflash2FreeOutcome::Freed, err));
        CHECK(alloc.release_calls == calls_before);
        CHECK(dflash2_owner_owned_bytes(o) == 0);
        CHECK(dflash2_owner_unresolved_free_count(o) == 0);
        alloc.unknown_free.clear();
        alloc.free_all_live();
    }
}

// Stage 22: a malformed owner never reaches a hook pointer. An owner whose seam was
// cleared, or whose plan no longer matches its slots, is refused by every entry
// point instead of dereferencing a null function pointer or reading past a vector.
void test_malformed_owner_is_refused_by_every_entry_point() {
    Dflash2BufferPlan plan;
    CHECK(make_plan(plan));
    {
        // Cleared release hook on an otherwise valid owner.
        FakeAllocator alloc;
        Dflash2BufferOwner o;
        std::string err;
        CHECK(dflash2_owner_init(o, capturing_facts(), plan, alloc.hooks(), err));
        CHECK(dflash2_owner_acquire(o, err));
        o.hooks.release = nullptr;
        const int calls_before = alloc.release_calls;
        CHECK(!dflash2_owner_release(o, err));
        CHECK(err.find("not initialised") != std::string::npos);
        CHECK(!dflash2_owner_retry_pending_frees(o, err));
        CHECK(err.find("not initialised") != std::string::npos);
        CHECK(!dflash2_owner_begin_forward(o, Dflash2TargetTaps{}, err));
        CHECK(err.find("not initialised") != std::string::npos);
        CHECK(!dflash2_owner_end_forward(o, err));
        CHECK(err.find("not initialised") != std::string::npos);
        CHECK(alloc.release_calls == calls_before);
        // Restore the seam so the real allocations can be freed.
        o.hooks.release = &FakeAllocator::release;
        CHECK(dflash2_owner_release(o, err));
    }
    {
        // Plan entries removed after init: the slots no longer line up with the
        // plan, so nothing may index either vector by the other's length.
        FakeAllocator alloc;
        Dflash2BufferOwner o;
        std::string err;
        CHECK(dflash2_owner_init(o, capturing_facts(), plan, alloc.hooks(), err));
        CHECK(dflash2_owner_acquire(o, err));
        const int calls_before = alloc.release_calls;
        o.plan.entries.pop_back();
        CHECK(!dflash2_owner_release(o, err));
        CHECK(!err.empty());
        CHECK(!dflash2_owner_retry_pending_frees(o, err));
        CHECK(!dflash2_owner_begin_forward(o, Dflash2TargetTaps{}, err));
        CHECK(!dflash2_owner_end_forward(o, err));
        CHECK(alloc.release_calls == calls_before);
        // The real allocations are still the caller's, so the double frees them.
        alloc.free_all_live();
    }
    {
        // Slots removed after init: the same mismatch from the other side.
        FakeAllocator alloc;
        Dflash2BufferOwner o;
        std::string err;
        CHECK(dflash2_owner_init(o, capturing_facts(), plan, alloc.hooks(), err));
        o.slots.clear();
        CHECK(!dflash2_owner_release(o, err));
        CHECK(!dflash2_owner_retry_pending_frees(o, err));
        CHECK(!dflash2_owner_begin_forward(o, Dflash2TargetTaps{}, err));
        CHECK(!dflash2_owner_end_forward(o, err));
        CHECK(alloc.live_count() == 0);
    }
}

// Stage 23: the borrowed extent is what the overlap check uses. A ring whose tail
// overlaps an owned buffer but whose captured rows stop exactly where that buffer
// starts must be accepted; using the whole planned ring would reject it.
void test_overlap_uses_the_captured_extent_not_the_ring() {
    Dflash2BufferPlan plan;
    CHECK(make_plan(plan));
    const uint64_t row_bytes = (uint64_t)nc_dflash2_tap_row_bytes();
    CHECK(row_bytes % kDeviceAlignment == 0);
    FakeAllocator alloc;
    Dflash2BufferOwner o;
    std::string err;
    CHECK(dflash2_owner_init(o, capturing_facts(), plan, alloc.hooks(), err));
    CHECK(dflash2_owner_acquire(o, err));

    // Find an owned buffer such that a one-row capture ending exactly at its start
    // is aligned and clear of every other owned buffer. The whole planned ring then
    // runs through that buffer, so only a captured-extent check can accept this.
    char* ring_start = nullptr;
    for (size_t i = 0; i < o.slots.size() && ring_start == nullptr; ++i) {
        if (o.slots[i].state != Dflash2BufferState::Owned) continue;
        char* candidate = static_cast<char*>(o.slots[i].ptr) - (std::ptrdiff_t)row_bytes;
        if (reinterpret_cast<uintptr_t>(candidate) % kDeviceAlignment != 0) continue;
        bool clear = true;
        for (size_t j = 0; j < o.slots.size(); ++j) {
            if (j == i || o.slots[j].state != Dflash2BufferState::Owned) continue;
            if (dflash2_buffer_detail::ranges_overlap(
                    reinterpret_cast<uintptr_t>(candidate), row_bytes,
                    reinterpret_cast<uintptr_t>(o.slots[j].ptr), o.slots[j].claimed_bytes))
                clear = false;
        }
        if (clear) ring_start = candidate;
    }
    CHECK(ring_start != nullptr);

    Dflash2TargetTaps taps;
    taps.ptr = ring_start;
    taps.rows = 1;
    taps.device = 0;
    CHECK(dflash2_owner_begin_forward(o, taps, err));
    CHECK(dflash2_owner_borrowed_taps(o) == ring_start);
    CHECK(o.slots[tap_entry_index_for_test(plan)].claimed_bytes == row_bytes);
    CHECK(dflash2_owner_end_forward(o, err));

    // Two rows from the same start now reach into the owned buffer, so the extent
    // that actually grew is the one that must be rejected.
    taps.rows = 2;
    CHECK(!dflash2_owner_begin_forward(o, taps, err));
    CHECK(err.find("overlap") != std::string::npos);
    CHECK(dflash2_owner_borrowed_taps(o) == nullptr);
    CHECK(dflash2_owner_release(o, err));
}

// Stage 24: the owner pins the tap ring alignment it hands out, so a plan that asks
// for less than the device alignment cannot initialise.
void test_tap_alignment_is_pinned_by_the_owner() {
    Dflash2BufferPlan plan;
    CHECK(make_plan(plan));
    FakeAllocator alloc;
    const size_t tap = tap_entry_index_for_test(plan);
    CHECK(tap != static_cast<size_t>(-1));

    for (uint64_t align : {1ull, 8ull, 16ull, 64ull, 128ull}) {
        Dflash2BufferPlan tampered = plan;
        tampered.entries[tap].allocation_alignment_bytes = align;
        Dflash2BufferOwner o;
        std::string err;
        const int before = alloc.alloc_calls;
        CHECK(!dflash2_owner_init(o, capturing_facts(), tampered, alloc.hooks(), err));
        CHECK(err.find("alignment") != std::string::npos);
        CHECK(alloc.alloc_calls == before);
        CHECK(o.slots.empty());
    }

    Dflash2BufferPlan accepted = plan;
    accepted.entries[tap].allocation_alignment_bytes = nc_dflash2_buffer_device_alignment_bytes;
    Dflash2BufferOwner ok;
    std::string err;
    CHECK(dflash2_owner_init(ok, capturing_facts(), accepted, alloc.hooks(), err));
    CHECK(dflash2_owner_acquire(ok, err));
    CHECK(dflash2_owner_release(ok, err));
}

// Stage 25: a rejection reports exactly one "buffer owner: " prefix, whether it
// comes from the owner itself or from a detail helper.
void test_rejections_have_one_error_prefix() {
    FakeAllocator alloc;
    Dflash2BufferPlan empty;
    Dflash2BufferOwner o;
    std::string err;
    CHECK(!dflash2_owner_init(o, capturing_facts(), empty, alloc.hooks(), err));
    CHECK(err.rfind("buffer owner: ", 0) == 0);
    CHECK(err.find("buffer owner: ", 1) == std::string::npos);

    Dflash2BufferPlan plan;
    CHECK(make_plan(plan));
    Dflash2BufferOwner owned;
    CHECK(dflash2_owner_init(owned, capturing_facts(), plan, alloc.hooks(), err));
    CHECK(dflash2_owner_acquire(owned, err));
    Dflash2TargetTaps too_many;
    too_many.ptr = owned.slots[0].ptr;
    too_many.rows = plan.max_tap_rows + 1;
    too_many.device = 0;
    CHECK(!dflash2_owner_begin_forward(owned, too_many, err));
    CHECK(err.rfind("buffer owner: ", 0) == 0);
    CHECK(err.find("buffer owner: ", 1) == std::string::npos);
    CHECK(dflash2_owner_release(owned, err));
}

// Stage 26: a retry that turns a NotFreed into an Unknown must not report success.
// It made no progress on that allocation, so the caller must see the unresolved set
// rather than a true it would read as "everything is released now".
void test_retry_does_not_report_success_with_an_unresolved_free() {
    Dflash2BufferPlan plan;
    CHECK(make_plan(plan));
    FakeAllocator alloc;
    Dflash2BufferOwner o;
    std::string err;
    CHECK(dflash2_owner_init(o, capturing_facts(), plan, alloc.hooks(), err));
    CHECK(dflash2_owner_acquire(o, err));

    const size_t held = 3;
    void* held_ptr = o.slots[held].ptr;
    const uint64_t held_bytes = o.slots[held].bytes;
    CHECK(held_bytes != 0);

    // The release reports NotFreed, so the slot is retryable.
    alloc.refuse_free.insert(held_ptr);
    CHECK(!dflash2_owner_release(o, err));
    CHECK(dflash2_owner_pending_free_count(o) == 1);
    CHECK(dflash2_owner_unresolved_free_count(o) == 0);

    // The retry now gets an Unknown. That is not a completed retry.
    alloc.refuse_free.clear();
    alloc.unknown_free.insert(held_ptr);
    CHECK(!dflash2_owner_retry_pending_frees(o, err));
    CHECK(err.find("unresolved") != std::string::npos);
    CHECK(err.find("not retried") != std::string::npos);
    CHECK(dflash2_owner_pending_free_count(o) == 0);
    CHECK(dflash2_owner_unresolved_free_count(o) == 1);
    CHECK(dflash2_owner_unresolved_bytes(o) == held_bytes);
    CHECK(dflash2_owner_owned_bytes(o) == held_bytes);
    CHECK(alloc.live_count() == 1);

    // Repeating the retry still answers false and still does not touch the pointer.
    const int calls_before = alloc.release_calls;
    CHECK(!dflash2_owner_retry_pending_frees(o, err));
    CHECK(alloc.release_calls == calls_before);
    CHECK(dflash2_owner_unresolved_free_count(o) == 1);

    // A later release reports the same unresolved set and never true.
    CHECK(!dflash2_owner_release(o, err));
    CHECK(err.find("unknown outcome") != std::string::npos);
    CHECK(alloc.release_calls == calls_before);

    // Resolving it to Freed is the proof path: the double has freed it, so dropping
    // the record is accurate and the owner becomes clean again.
    alloc.unknown_free.clear();
    alloc.free_all_live();
    CHECK(dflash2_owner_resolve_unresolved(o, held, Dflash2FreeOutcome::Freed, err));
    CHECK(dflash2_owner_owned_bytes(o) == 0);
    CHECK(dflash2_owner_unresolved_free_count(o) == 0);
    CHECK(dflash2_owner_release(o, err));
}

// Stage 27: an unresolved record stays reportable when the plan and the slot table are
// shrunk together. A matched shrink passes owner_ready, so the name lookup cannot
// assume the recorded index still exists. Compiled here with _GLIBCXX_ASSERTIONS in the
// matrix, an unguarded lookup aborts instead of returning a name.
void test_unresolved_name_lookup_survives_a_lockstep_shrink() {
    Dflash2BufferPlan plan;
    CHECK(make_plan(plan));
    FakeAllocator alloc;
    Dflash2BufferOwner o;
    std::string err;
    CHECK(dflash2_owner_init(o, capturing_facts(), plan, alloc.hooks(), err));
    CHECK(dflash2_owner_acquire(o, err));

    // Index 10 is the borrowed tap ring, which the owner never frees; use an owned one.
    const size_t held = 11;
    CHECK(held < o.slots.size());
    CHECK(o.slots[held].state == Dflash2BufferState::Owned);
    alloc.unknown_free.insert(o.slots[held].ptr);
    CHECK(!dflash2_owner_release(o, err));
    CHECK(dflash2_owner_unresolved_free_count(o) == 1);

    // Shrink both vectors by the same amount so owner_ready still passes, then make the
    // recorded index point past the new end.
    const size_t shrink_to = 3;
    CHECK(held >= shrink_to);
    o.plan.entries.resize(shrink_to);
    o.slots.resize(shrink_to);
    CHECK(o.plan.entries.size() == o.slots.size());

    CHECK(!dflash2_owner_release(o, err));
    CHECK(err.find("unknown outcome") != std::string::npos);
    // The name is a bounded stand-in, not a read past the vector.
    CHECK(err.find("slot " + std::to_string(held)) != std::string::npos);

    CHECK(!dflash2_owner_retry_pending_frees(o, err));
    CHECK(err.find("unresolved") != std::string::npos);
    CHECK(err.find("slot " + std::to_string(held)) != std::string::npos);

    alloc.unknown_free.clear();
    alloc.free_all_live();
}

// Stage 28: the owner is the only record of its allocations, so a move hands that
// record over whole. The source cannot free, acquire or reinit what now belongs to the
// destination, and the destination cannot forget it.
void test_owner_moves_as_one_record() {
    Dflash2BufferPlan plan;
    CHECK(make_plan(plan));
    FakeAllocator alloc;
    std::string err;

    // Two empty owners transfer nothing.
    {
        Dflash2BufferOwner from;
        Dflash2BufferOwner to(std::move(from));
        check_moved_from_is_empty(from);
        CHECK(dflash2_owner_owned_bytes(to) == 0);
        CHECK(!dflash2_owner_acquire(from, err));
        CHECK(err.find("not initialised") != std::string::npos);
        CHECK(!dflash2_owner_release(to, err));
        CHECK(err.find("not initialised") != std::string::npos);
    }

    // A live record moves with its slots and byte counters.
    Dflash2BufferOwner source;
    CHECK(dflash2_owner_init(source, capturing_facts(), plan, alloc.hooks(), err));
    CHECK(dflash2_owner_acquire(source, err));
    const uint64_t live_bytes = dflash2_owner_owned_bytes(source);
    const size_t live_slots = owned_entries(plan).size();
    CHECK(live_bytes > 0);
    CHECK(alloc.live_count() == live_slots);
    CHECK(dflash2_owner_capture_enabled(source));

    Dflash2BufferOwner moved(std::move(source));
    check_moved_from_is_empty(source);
    CHECK(dflash2_owner_owned_bytes(moved) == live_bytes);
    CHECK(dflash2_owner_unresolved_bytes(moved) == 0);
    CHECK(dflash2_owner_pending_free_count(moved) == 0);
    CHECK(dflash2_owner_capture_enabled(moved));
    CHECK(alloc.live_count() == live_slots);
    // The moved-from owner holds no record, so every entry point refuses it instead
    // of reaching a hook with a pointer it no longer owns.
    CHECK(!dflash2_owner_release(source, err));
    CHECK(err.find("not initialised") != std::string::npos);
    CHECK(!dflash2_owner_acquire(source, err));
    CHECK(err.find("not initialised") != std::string::npos);
    CHECK(!dflash2_owner_retry_pending_frees(source, err));
    CHECK(err.find("not initialised") != std::string::npos);
    CHECK(!dflash2_owner_begin_forward(source, Dflash2TargetTaps{}, err));
    CHECK(err.find("not initialised") != std::string::npos);
    CHECK(alloc.release_calls == 0);

    // Reinit of the moved-in record is refused: a move cannot be used to drop a record.
    CHECK(!dflash2_owner_init(moved, capturing_facts(), plan, alloc.hooks(), err));
    CHECK(err.find("still holds buffers") != std::string::npos);
    CHECK(dflash2_owner_owned_bytes(moved) == live_bytes);

    // The moved-in owner is the one that releases, and each allocation is freed once.
    CHECK(dflash2_owner_release(moved, err));
    CHECK(alloc.live_count() == 0);
    CHECK(alloc.release_calls == static_cast<int>(live_slots));
    CHECK(alloc.live_bytes == 0);
    CHECK(alloc.free_order.size() == live_slots);
    for (size_t i = 0; i < alloc.free_order.size(); ++i) {
        for (size_t j = i + 1; j < alloc.free_order.size(); ++j) {
            CHECK(alloc.free_order[i] != alloc.free_order[j]);
        }
    }

    // A moved-from owner is a default-constructed owner, so init accepts it again. That
    // is the documented way to reuse one after its record has moved, and the new record
    // is independent of the one the destination owns.
    CHECK(dflash2_owner_init(source, capturing_facts(), plan, alloc.hooks(), err));
    CHECK(dflash2_owner_acquire(source, err));
    CHECK(alloc.live_count() == live_slots);
    CHECK(dflash2_owner_release(source, err));
    CHECK(alloc.live_count() == 0);
    CHECK(alloc.release_calls == static_cast<int>(2 * live_slots));
}

// Stage 29: a move carries the pending-free list, the unresolved-free list and their
// bytes, and the moved owner is the one that may retry or resolve them. Nothing is
// freed twice and nothing is forgotten.
void test_move_carries_pending_and_unresolved_records() {
    Dflash2BufferPlan plan;
    CHECK(make_plan(plan));

    // Pending (NotFreed): the moved owner retries and frees exactly once.
    {
        FakeAllocator alloc;
        Dflash2BufferOwner o;
        std::string err;
        CHECK(dflash2_owner_init(o, capturing_facts(), plan, alloc.hooks(), err));
        CHECK(dflash2_owner_acquire(o, err));
        const size_t held = 3;
        CHECK(o.slots[held].state == Dflash2BufferState::Owned);
        const uint64_t held_bytes = o.slots[held].bytes;
        alloc.refuse_free.insert(o.slots[held].ptr);
        CHECK(!dflash2_owner_release(o, err));
        CHECK(dflash2_owner_pending_free_count(o) == 1);
        CHECK(dflash2_owner_owned_bytes(o) == held_bytes);

        Dflash2BufferOwner moved(std::move(o));
        check_moved_from_is_empty(o);
        CHECK(dflash2_owner_pending_free_count(moved) == 1);
        CHECK(dflash2_owner_owned_bytes(moved) == held_bytes);
        CHECK(dflash2_owner_unresolved_free_count(moved) == 0);
        CHECK(alloc.live_count() == 1);
        const int retries_before = alloc.release_calls;

        // The moved-from owner cannot retry a pending free it no longer records.
        CHECK(!dflash2_owner_retry_pending_frees(o, err));
        CHECK(err.find("not initialised") != std::string::npos);
        CHECK(alloc.release_calls == retries_before);

        alloc.refuse_free.clear();
        CHECK(dflash2_owner_retry_pending_frees(moved, err));
        CHECK(err.empty());
        CHECK(dflash2_owner_pending_free_count(moved) == 0);
        CHECK(dflash2_owner_owned_bytes(moved) == 0);
        CHECK(alloc.live_count() == 0);
        CHECK(alloc.release_calls == retries_before + 1);
    }

    // Unresolved (Unknown): the moved owner keeps reporting it, never retries it, and
    // stays the only owner that can resolve it.
    {
        FakeAllocator alloc;
        Dflash2BufferOwner o;
        std::string err;
        CHECK(dflash2_owner_init(o, capturing_facts(), plan, alloc.hooks(), err));
        CHECK(dflash2_owner_acquire(o, err));
        const size_t held = 5;
        void* held_ptr = o.slots[held].ptr;
        const uint64_t held_bytes = o.slots[held].bytes;
        alloc.unknown_free.insert(held_ptr);
        CHECK(!dflash2_owner_release(o, err));
        CHECK(dflash2_owner_unresolved_free_count(o) == 1);
        CHECK(dflash2_owner_unresolved_bytes(o) == held_bytes);

        Dflash2BufferOwner moved(std::move(o));
        check_moved_from_is_empty(o);
        CHECK(dflash2_owner_unresolved_free_count(moved) == 1);
        CHECK(dflash2_owner_unresolved_bytes(moved) == held_bytes);
        CHECK(dflash2_owner_owned_bytes(moved) == held_bytes);
        CHECK(moved.slots[held].state == Dflash2BufferState::FreeUnresolved);

        // Not retryable, and the source has nothing to retry either.
        const int calls_before = alloc.release_calls;
        CHECK(!dflash2_owner_retry_pending_frees(moved, err));
        CHECK(err.find("unresolved") != std::string::npos);
        CHECK(alloc.release_calls == calls_before);
        CHECK(!dflash2_owner_retry_pending_frees(o, err));
        CHECK(err.find("not initialised") != std::string::npos);
        CHECK(alloc.release_calls == calls_before);
        CHECK(!dflash2_owner_release(moved, err));
        CHECK(err.find("unknown outcome") != std::string::npos);
        CHECK(alloc.release_calls == calls_before);

        // Resolving on the moved owner drops the record; the destination is then clean.
        alloc.unknown_free.clear();
        alloc.free_all_live();
        CHECK(dflash2_owner_resolve_unresolved(moved, held, Dflash2FreeOutcome::Freed, err));
        CHECK(dflash2_owner_unresolved_free_count(moved) == 0);
        CHECK(dflash2_owner_owned_bytes(moved) == 0);
        CHECK(dflash2_owner_release(moved, err));
        CHECK(alloc.live_count() == 0);
        CHECK(alloc.release_calls == calls_before);
    }
}

// Stage 30: a move carries an open forward and its borrow. The destination owns the
// borrow afterwards, can end it, and never frees the target's ring; the source cannot
// end a forward it no longer has.
void test_move_carries_an_open_forward() {
    Dflash2BufferPlan plan;
    CHECK(make_plan(plan));
    FakeAllocator alloc;
    Dflash2BufferOwner o;
    std::string err;
    CHECK(dflash2_owner_init(o, capturing_facts(), plan, alloc.hooks(), err));
    CHECK(dflash2_owner_acquire(o, err));
    const uint64_t owned_before = dflash2_owner_owned_bytes(o);

    AlignedRing target_ring(plan.target_borrowed_bytes);
    Dflash2TargetTaps taps;
    taps.ptr = target_ring.ptr;
    taps.rows = plan.max_tap_rows;
    taps.device = 0;
    CHECK(dflash2_owner_begin_forward(o, taps, err));
    CHECK(dflash2_owner_borrowed_taps(o) == target_ring.ptr);

    Dflash2BufferOwner moved(std::move(o));
    check_moved_from_is_empty(o);
    CHECK(dflash2_owner_borrowed_taps(moved) == target_ring.ptr);
    CHECK(dflash2_owner_owned_bytes(moved) == owned_before);
    CHECK(alloc.live_count() == owned_entries(plan).size());

    // The moved-from owner cannot end the forward, so the borrow cannot be dropped
    // twice or by the wrong object.
    CHECK(!dflash2_owner_end_forward(o, err));
    CHECK(err.find("not initialised") != std::string::npos);
    CHECK(dflash2_owner_borrowed_taps(moved) == target_ring.ptr);

    // Reinit is refused while the forward is open on the moved record.
    CHECK(!dflash2_owner_init(moved, capturing_facts(), plan, alloc.hooks(), err));
    CHECK(err.find("forward is still open") != std::string::npos);

    CHECK(dflash2_owner_end_forward(moved, err));
    CHECK(dflash2_owner_borrowed_taps(moved) == nullptr);
    CHECK(dflash2_owner_release(moved, err));
    for (void* p : alloc.free_order) CHECK(p != target_ring.ptr);
    CHECK(alloc.live_count() == 0);
    CHECK(alloc.live_bytes == 0);
}

// Stage 31: a move made while a forward was open leaves the source init-able at once,
// with the same facts and hook seam as a fresh owner, while the moved record owns the
// open forward and its borrow. Re-init must not be refused by a flag left behind, and
// must not inherit the forward it did not receive.
void test_reinit_after_open_forward_move() {
    Dflash2BufferPlan plan;
    CHECK(make_plan(plan));
    FakeAllocator alloc;
    Dflash2BufferOwner o;
    std::string err;
    CHECK(dflash2_owner_init(o, capturing_facts(), plan, alloc.hooks(), err));
    CHECK(dflash2_owner_acquire(o, err));

    AlignedRing target_ring(plan.target_borrowed_bytes);
    Dflash2TargetTaps taps;
    taps.ptr = target_ring.ptr;
    taps.rows = plan.max_tap_rows;
    taps.device = 0;
    CHECK(dflash2_owner_begin_forward(o, taps, err));

    Dflash2BufferOwner moved(std::move(o));
    check_moved_from_is_empty(o);

    // The moved-from owner cannot be held back by the forward that moved away.
    CHECK(dflash2_owner_init(o, capturing_facts(), plan, alloc.hooks(), err));
    CHECK(err.empty());
    CHECK(dflash2_owner_capture_enabled(o) == dflash2_owner_capture_enabled(moved));
    CHECK(dflash2_owner_borrowed_taps(o) == nullptr);
    CHECK(dflash2_owner_borrowed_taps(moved) == target_ring.ptr);
    // The fresh record is usable and independent of the moved one.
    CHECK(dflash2_owner_acquire(o, err));
    CHECK(alloc.live_count() == 2 * owned_entries(plan).size());

    CHECK(dflash2_owner_end_forward(moved, err));
    CHECK(dflash2_owner_borrowed_taps(moved) == nullptr);
    CHECK(dflash2_owner_release(moved, err));
    CHECK(dflash2_owner_release(o, err));
    for (void* p : alloc.free_order) CHECK(p != target_ring.ptr);
    CHECK(alloc.live_count() == 0);
    CHECK(alloc.live_bytes == 0);
    CHECK(alloc.release_calls == static_cast<int>(2 * owned_entries(plan).size()));
}

// Stage 32: init installs through the same private transfer, so its own refusal path
// has to stay honest: a destination holding an allocation record is refused with the
// release-first reason, nothing is allocated, and no pointer is forgotten. A failed
// init must never report success while dropping the record it was given.
void test_init_never_silently_drops_a_record() {
    Dflash2BufferPlan plan;
    CHECK(make_plan(plan));
    FakeAllocator first;
    FakeAllocator second;
    Dflash2BufferOwner o;
    std::string err;
    CHECK(dflash2_owner_init(o, capturing_facts(), plan, first.hooks(), err));
    CHECK(dflash2_owner_acquire(o, err));
    const uint64_t owned = dflash2_owner_owned_bytes(o);
    void* const first_ptr = o.slots[0].ptr;
    CHECK(owned != 0);
    CHECK(first_ptr != nullptr);

    // Live record: refused, allocation counts untouched, every slot still bound.
    CHECK(!dflash2_owner_init(o, capturing_facts(), plan, second.hooks(), err));
    CHECK(err.find("release it first") != std::string::npos);
    CHECK(dflash2_owner_owned_bytes(o) == owned);
    CHECK(o.slots[0].ptr == first_ptr);
    CHECK(o.hooks.ctx == &first);
    CHECK(second.alloc_calls == 0);
    CHECK(first.live_count() == owned_entries(plan).size());

    // Pending and unresolved records are refused the same way, and the counts survive.
    first.refuse_free.insert(o.slots[1].ptr);
    CHECK(!dflash2_owner_release(o, err));
    CHECK(dflash2_owner_pending_free_count(o) == 1);
    const uint64_t pending_bytes = dflash2_owner_owned_bytes(o);
    CHECK(!dflash2_owner_init(o, capturing_facts(), plan, second.hooks(), err));
    CHECK(err.find("release it first") != std::string::npos);
    CHECK(dflash2_owner_pending_free_count(o) == 1);
    CHECK(dflash2_owner_owned_bytes(o) == pending_bytes);
    CHECK(second.alloc_calls == 0);
    first.refuse_free.clear();
    CHECK(dflash2_owner_retry_pending_frees(o, err));
    CHECK(dflash2_owner_owned_bytes(o) == 0);
    CHECK(first.live_count() == 0);

    // Only a clean owner can be re-initialised, and it ends up with the new seam.
    CHECK(dflash2_owner_init(o, capturing_facts(), plan, second.hooks(), err));
    CHECK(o.hooks.ctx == &second);
    CHECK(dflash2_owner_acquire(o, err));
    CHECK(second.live_count() == owned_entries(plan).size());
    CHECK(dflash2_owner_release(o, err));
    CHECK(second.live_count() == 0);
}

} // namespace

int main() {
    struct Stage {
        const char* name;
        void (*run)();
    };
    const Stage stages[] = {
        {"rejections allocate nothing", test_rejections_allocate_nothing},
        {"multi-GPU opt-in binds one device",
         test_multi_gpu_opt_in_two_cards},
        {"acquire binds separate aligned allocations",
         test_acquire_binds_separate_aligned_allocations},
        {"borrow rejections borrow nothing", test_begin_forward_rejections_borrow_nothing},
        {"borrow is scoped to one forward", test_borrow_is_scoped_to_one_forward},
        {"release is reverse order after sync", test_release_is_reverse_order_after_sync},
        {"partial acquire failure reverses cleanly",
         test_partial_acquire_failure_reverses_cleanly},
        {"bad allocation is rejected", test_bad_allocation_is_rejected},
        {"failed free during rollback is retryable",
         test_failed_free_during_rollback_is_retryable},
        {"sync before free and sync failure", test_sync_before_free_and_sync_failure},
        {"failed free during release is retryable",
         test_failed_free_during_release_is_retryable},
        {"reacquire after release", test_reacquire_after_release},
        {"capture disabled never touches the tap ring",
         test_capture_disabled_never_touches_the_tap_ring},
        {"repeated release does not duplicate pending",
         test_repeated_release_does_not_duplicate_pending},
        {"short forward borrows only captured rows",
         test_short_forward_borrows_only_captured_rows},
        {"reinit with held buffers is refused", test_reinit_with_held_buffers_is_refused},
        {"failed init preserves existing data", test_failed_init_preserves_existing_data},
        {"uninitialised owner cannot allocate", test_uninitialised_owner_cannot_allocate},
        {"unknown free outcome is never retried", test_unknown_free_outcome_is_never_retried},
        {"unknown outcome during rollback", test_unknown_outcome_during_rollback},
        {"captured extent must be disjoint", test_captured_extent_must_be_disjoint},
        {"free outcomes are distinct", test_free_outcomes_are_distinct},
        {"malformed owner is refused", test_malformed_owner_is_refused_by_every_entry_point},
        {"overlap uses the captured extent", test_overlap_uses_the_captured_extent_not_the_ring},
        {"tap alignment is pinned", test_tap_alignment_is_pinned_by_the_owner},
        {"rejections have one error prefix", test_rejections_have_one_error_prefix},
        {"retry does not report success with unresolved", test_retry_does_not_report_success_with_an_unresolved_free},
        {"unresolved name survives a lockstep shrink", test_unresolved_name_lookup_survives_a_lockstep_shrink},
        {"owner moves as one record", test_owner_moves_as_one_record},
        {"move carries pending and unresolved records",
         test_move_carries_pending_and_unresolved_records},
        {"move carries an open forward", test_move_carries_an_open_forward},
        {"reinit after an open-forward move", test_reinit_after_open_forward_move},
        {"init never silently drops a record", test_init_never_silently_drops_a_record},
    };
    const int total = static_cast<int>(sizeof(stages) / sizeof(stages[0]));
    for (int i = 0; i < total; ++i) {
        const int before = g_failures;
        stages[i].run();
        if (g_failures != before) {
            std::fprintf(stderr, "FAIL %d/%d: %s\n", i + 1, total, stages[i].name);
            continue;
        }
        std::printf("PASS %d/%d: %s\n", i + 1, total, stages[i].name);
    }

    if (g_failures != 0) {
        std::fprintf(stderr, "FAIL: test_dflash2_buffer_owner %d check(s)\n", g_failures);
        return 1;
    }
    std::printf("PASS: test_dflash2_buffer_owner\n");
    return 0;
}
