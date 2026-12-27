// journal/s3-unblocking-helpers-2026-12-24/dflash2_owner_slot_ptr_check.cpp
// Host-only check for dflash2_owner_slot_ptr(). Includes the buffer owner header on its
// own, drives a real published plan through the public entry points with a CPU
// allocation double, and asserts the accessor contract. No CUDA, GPU, network or
// production service.
#include "strata/nemochonk/nc_dflash2_buffer_owner.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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

constexpr uint64_t kDeviceAlignment = 256;

struct FakeAllocator {
    struct Block {
        void* ptr = nullptr;
        void* base = nullptr;
        bool live = false;
    };
    std::vector<Block> blocks;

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
        const uint64_t align = alignment > kDeviceAlignment ? alignment : kDeviceAlignment;
        const size_t sz = static_cast<size_t>((bytes + align - 1) / align * align);
        void* ptr = std::aligned_alloc(static_cast<size_t>(align), sz);
        if (ptr == nullptr) return nullptr;
        Block b;
        b.ptr = ptr;
        b.base = ptr;
        b.live = true;
        a.blocks.push_back(b);
        return ptr;
    }

    static Dflash2FreeOutcome release(void* ctx, void* ptr, uint64_t) {
        FakeAllocator& a = *static_cast<FakeAllocator*>(ctx);
        for (Block& b : a.blocks) {
            if (b.ptr != ptr || !b.live) continue;
            b.live = false;
            bool shared = false;
            for (const Block& other : a.blocks) {
                if (other.live && other.base == b.base) shared = true;
            }
            if (!shared) std::free(b.base);
            b.base = nullptr;
            return Dflash2FreeOutcome::Freed;
        }
        ++g_failures;
        return Dflash2FreeOutcome::Unknown;
    }

    static bool synchronize(void*) { return true; }

    void free_all_live() {
        for (Block& b : blocks) {
            if (!b.live) continue;
            b.live = false;
            std::free(b.base);
            b.base = nullptr;
        }
    }
};

struct AlignedRing {
    void* ptr = nullptr;

    explicit AlignedRing(uint64_t n, uint64_t alignment = kDeviceAlignment) {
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

bool make_plan(Dflash2BufferPlan& plan, uint64_t max_tap_rows = 1024) {
    Dflash2BufferPlanOptions opts;
    opts.max_tap_rows = max_tap_rows;
    std::string err;
    return dflash2_buffer_plan(published_config(), opts, plan, err);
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

const Dflash2BufferEntry* find_entry(const Dflash2BufferPlan& plan, const char* name) {
    for (const Dflash2BufferEntry& e : plan.entries) {
        if (e.name == name) return &e;
    }
    return nullptr;
}

} // namespace

int main() {
    Dflash2BufferPlan plan;
    CHECK(make_plan(plan));
    CHECK(!plan.entries.empty());

    const Dflash2BufferEntry* resid_entry = find_entry(plan, "resid");
    const Dflash2BufferEntry* x_entry = find_entry(plan, "x");
    const Dflash2BufferEntry* tap_entry = find_entry(plan, "taps_buf");
    CHECK(resid_entry != nullptr);
    CHECK(x_entry != nullptr);
    CHECK(tap_entry != nullptr);
    CHECK(tap_entry->ownership == Dflash2BufferOwnership::TargetTapRing);

    FakeAllocator allocator;
    const Dflash2AllocationHooks hooks = allocator.hooks();

    Dflash2BufferOwner owner;
    std::string err;

    uint64_t bytes = 4242;
    CHECK(dflash2_owner_slot_ptr(owner, "resid", &bytes) == nullptr);
    CHECK(bytes == 0);

    CHECK(dflash2_owner_init(owner, capturing_facts(), plan, hooks, err));

    bytes = 4242;
    CHECK(dflash2_owner_slot_ptr(owner, "resid", &bytes) == nullptr);
    CHECK(bytes == 0);

    CHECK(dflash2_owner_acquire(owner, err));

    uint64_t resid_bytes = 0;
    void* resid = dflash2_owner_slot_ptr(owner, resid_entry->name.c_str(), &resid_bytes);
    CHECK(resid != nullptr);
    CHECK(resid_bytes == resid_entry->bytes);
    CHECK(reinterpret_cast<uintptr_t>(resid) % resid_entry->allocation_alignment_bytes == 0);

    void* x = dflash2_owner_slot_ptr(owner, "x", nullptr);
    CHECK(x != nullptr);
    CHECK(x != resid);
    CHECK(x_entry->bytes != 0);

    bytes = 4242;
    CHECK(dflash2_owner_slot_ptr(owner, "taps_buf", &bytes) == nullptr);
    CHECK(bytes == 0);

    AlignedRing ring(tap_entry->bytes);
    Dflash2TargetTaps taps;
    taps.ptr = ring.ptr;
    taps.rows = 64;
    taps.device = 0;
    CHECK(dflash2_owner_begin_forward(owner, taps, err));
    CHECK(dflash2_owner_borrowed_taps(owner) == ring.ptr);
    bytes = 4242;
    CHECK(dflash2_owner_slot_ptr(owner, "taps_buf", &bytes) == nullptr);
    CHECK(bytes == 0);
    CHECK(dflash2_owner_end_forward(owner, err));
    CHECK(dflash2_owner_slot_ptr(owner, "taps_buf", nullptr) == nullptr);

    bytes = 4242;
    CHECK(dflash2_owner_slot_ptr(owner, "no_such_entry", &bytes) == nullptr);
    CHECK(bytes == 0);
    bytes = 4242;
    CHECK(dflash2_owner_slot_ptr(owner, nullptr, &bytes) == nullptr);
    CHECK(bytes == 0);
    CHECK(dflash2_owner_slot_ptr(owner, "", nullptr) == nullptr);

    bytes = 4242;
    CHECK(dflash2_owner_slot_ptr(owner, "resi", &bytes) == nullptr);
    CHECK(bytes == 0);
    bytes = 4242;
    CHECK(dflash2_owner_slot_ptr(owner, "residX", &bytes) == nullptr);
    CHECK(bytes == 0);

    CHECK(dflash2_owner_release(owner, err));
    bytes = 4242;
    CHECK(dflash2_owner_slot_ptr(owner, "resid", &bytes) == nullptr);
    CHECK(bytes == 0);
    CHECK(allocator.blocks.size() > 0);

    allocator.free_all_live();

    if (g_failures != 0) {
        std::fprintf(stderr, "FAIL: dflash2_owner_slot_ptr %d check(s)\n", g_failures);
        return 1;
    }
    std::printf("PASS: dflash2_owner_slot_ptr\n");
    return 0;
}
