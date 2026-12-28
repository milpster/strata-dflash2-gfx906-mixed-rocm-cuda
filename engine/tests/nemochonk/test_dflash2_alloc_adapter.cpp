// engine/tests/nemochonk/test_dflash2_alloc_adapter.cpp
//
// Host-only checks for engine/include/strata/nemochonk/nc_dflash2_alloc_adapter.hpp,
// the minimal allocator adapter for the DFlash2 buffer owner. No CUDA, GPU, engine
// runtime, network or production service is used: the runtime seam is a fault-injecting
// CPU double, and the owner that drives the adapter is the real header.
// =============================================================================

#include "strata/nemochonk/nc_dflash2_alloc_adapter.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

using namespace strata::nemochonk;

// The hooks carry the adapter's address, so a copy or a move would leave an owner calling
// an object that no longer owns the record.
static_assert(!std::is_copy_constructible<Dflash2AllocAdapter>::value,
              "the owner's hooks carry this address; a copy would serve two records");
static_assert(!std::is_copy_assignable<Dflash2AllocAdapter>::value,
              "assigning over a live adapter would drop its records");
static_assert(!std::is_move_constructible<Dflash2AllocAdapter>::value,
              "a moved adapter leaves the owner's ctx pointing at the moved-from object");
static_assert(!std::is_move_assignable<Dflash2AllocAdapter>::value,
              "a moved adapter leaves the owner's ctx pointing at the moved-from object");

static_assert(noexcept(std::declval<const Dflash2AllocAdapter&>().records.size()),
              "reading the record table is noexcept");

// There is no resolution, reconciliation or index surface to exercise: the owner drives the
// adapter through the three hooks and reads its own slot table, and nothing else exists.
static_assert(std::is_same<decltype(dflash2_alloc_adapter_hooks(std::declval<Dflash2AllocAdapter&>())),
                           Dflash2AllocationHooks>::value,
              "the hooks are the only way in");

// The owner's rollback and release paths are noexcept, so a throwing hook would terminate.
static_assert(noexcept(dflash2_alloc_adapter_acquire(nullptr, 0, 0)),
              "the acquire hook runs inside noexcept owner paths");
static_assert(noexcept(dflash2_alloc_adapter_release(nullptr, nullptr, 0)),
              "the release hook runs inside noexcept owner paths");
static_assert(noexcept(dflash2_alloc_adapter_synchronize(nullptr)),
              "the synchronize hook runs inside noexcept owner paths");

namespace {

int g_failures = 0;

#define CHECK(cond) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        ++g_failures; \
    } \
} while (0)

constexpr uint64_t kDeviceAlignment = 256;
constexpr uint64_t kAliasOffset = 0x1000;

struct Block {
    void* host = nullptr;
    void* base = nullptr;
    uint64_t bytes = 0;
    Dflash2AllocKind kind = Dflash2AllocKind::Device;
    bool live = false;
};

// Fault-injecting double for Dflash2AllocOps. It logs every call so a test can assert the
// dispatch order, that nothing was allocated, and that synchronization precedes the first
// free.
struct FakeRuntime {
    std::vector<Block> blocks;
    std::vector<Dflash2AllocKind> alloc_log;
    std::vector<void*> free_log;
    std::vector<void*> sync_log;
    std::unordered_set<void*> unknown_free;
    std::unordered_set<void*> notfreed_free;
    std::unordered_set<void*> alias_fail;
    std::unordered_map<void*, void*> forced_alias;
    int alias_calls = 0;
    bool device_op_enabled = false;
    int device_value = 0;
    int64_t device_code = 0;
    void* sync_fail_stream = nullptr;
    int alloc_calls = 0;
    int alloc_fail_at = -1;
    // One-shot faults: each clears itself when it fires, so a stage can fail one call and
    // then let the next attempt succeed.
    bool force_misaligned = false;
    void* reuse_addr = nullptr;
    bool alias_fail_once = false;
    bool alias_null_once = false;
    void* alias_once_value = nullptr;
    bool free_unknown_once = false;
    // The per-allocation coherent answer this double gives, in call order. An entry left out
    // answers true, which is the ordinary case; a false entry models a buffer that fell back to
    // plain mapped memory.
    std::vector<bool> coherent_answers;
    int coherent_default = 1;
    std::vector<void*> coherent_asked_for;
    bool coherent_op_enabled = true;

    Dflash2AllocOps ops() {
        Dflash2AllocOps o;
        o.alloc_device = &FakeRuntime::alloc_device;
        o.alloc_host_mapped = &FakeRuntime::alloc_host_mapped;
        o.mapped_device_ptr = &FakeRuntime::mapped_device_ptr;
        o.free_device = &FakeRuntime::free_device;
        o.free_host = &FakeRuntime::free_host;
        o.sync_stream = &FakeRuntime::sync_stream;
        if (device_op_enabled) o.current_device = &FakeRuntime::current_device;
        o.ctx = this;
        if (coherent_op_enabled) o.host_mapped_coherent = &FakeRuntime::host_mapped_coherent;
        return o;
    }

    // Answers for the buffer just allocated. The double models the runtime truthfully enough for
    // these tests: it is asked once per mapped allocation and returns that allocation's own
    // answer, so a later call cannot change what an earlier buffer reported.
    static bool host_mapped_coherent(void* ctx) {
        FakeRuntime& f = *static_cast<FakeRuntime*>(ctx);
        const size_t i = f.coherent_asked_for.size();
        f.coherent_asked_for.push_back(nullptr);
        if (i < f.coherent_answers.size()) return f.coherent_answers[i];
        return f.coherent_default != 0;
    }

    void* allocate(uint64_t bytes, Dflash2AllocKind kind, int64_t* runtime_code) {
        ++alloc_calls;
        if (alloc_fail_at > 0 && alloc_calls == alloc_fail_at) {
            if (runtime_code != nullptr) *runtime_code = 2;
            return nullptr;
        }
        const uint64_t align = kind == Dflash2AllocKind::Device ? kDeviceAlignment : 4096;
        const size_t sz = static_cast<size_t>((bytes + align - 1) / align * align);
        void* base = nullptr;
        void* host = nullptr;
        if (reuse_addr != nullptr) {
            // The runtime hands back an address it has already given out before. Nothing is
            // allocated for it here, so nothing is freed with it either.
            host = reuse_addr;
            reuse_addr = nullptr;
        } else {
            base = std::aligned_alloc(static_cast<size_t>(align), sz);
            if (base == nullptr) return nullptr;
            host = base;
        }
        if (force_misaligned) {
            force_misaligned = false;
            host = static_cast<char*>(base) + 8;
        }
        Block b;
        b.host = host;
        b.base = base;
        b.bytes = bytes;
        b.kind = kind;
        b.live = true;
        blocks.push_back(b);
        alloc_log.push_back(kind);
        return host;
    }

    static void* alloc_device(void* ctx, uint64_t bytes, int64_t* runtime_code) {
        return static_cast<FakeRuntime*>(ctx)->allocate(bytes, Dflash2AllocKind::Device,
                                                        runtime_code);
    }

    static void* alloc_host_mapped(void* ctx, uint64_t bytes, int64_t* runtime_code) {
        return static_cast<FakeRuntime*>(ctx)->allocate(bytes, Dflash2AllocKind::HostMapped,
                                                        runtime_code);
    }

    static bool mapped_device_ptr(void* ctx, void* host_ptr, void** device_ptr) {
        FakeRuntime& f = *static_cast<FakeRuntime*>(ctx);
        if (host_ptr == nullptr || device_ptr == nullptr) return false;
        if (f.alias_fail_once) {
            f.alias_fail_once = false;
            return false;
        }
        if (f.alias_null_once) {
            // The runtime claims success and produces no device pointer. That is a refused
            // result, not an accepted one.
            f.alias_null_once = false;
            *device_ptr = nullptr;
            return true;
        }
        if (f.alias_once_value != nullptr) {
            *device_ptr = f.alias_once_value;
            f.alias_once_value = nullptr;
            return true;
        }
        if (f.alias_fail.count(host_ptr) != 0) return false;
        ++f.alias_calls;
        const auto forced = f.forced_alias.find(host_ptr);
        if (forced != f.forced_alias.end()) {
            *device_ptr = forced->second;
            return true;
        }
        // Deliberately distinct from the host pointer: the adapter must never assume the
        // alias equals the allocation.
        *device_ptr = static_cast<char*>(host_ptr) + kAliasOffset;
        return true;
    }

    Dflash2FreeOutcome free_block(void* ptr, int64_t* runtime_code) {
        for (Block& b : blocks) {
            if (b.host != ptr || !b.live) continue;
            if (free_unknown_once) {
                free_unknown_once = false;
                if (runtime_code != nullptr) *runtime_code = 4;
                return Dflash2FreeOutcome::Unknown;
            }
            if (unknown_free.count(ptr) != 0) {
                if (runtime_code != nullptr) *runtime_code = 4;
                return Dflash2FreeOutcome::Unknown;
            }
            if (notfreed_free.count(ptr) != 0) {
                if (runtime_code != nullptr) *runtime_code = 0;
                return Dflash2FreeOutcome::NotFreed;
            }
            b.live = false;
            std::free(b.base);
            b.base = nullptr;
            free_log.push_back(ptr);
            if (runtime_code != nullptr) *runtime_code = 0;
            return Dflash2FreeOutcome::Freed;
        }
        std::fprintf(stderr, "double asked to free an untracked pointer\n");
        ++g_failures;
        if (runtime_code != nullptr) *runtime_code = 1;
        return Dflash2FreeOutcome::Unknown;
    }

    static Dflash2FreeOutcome free_device(void* ctx, void* ptr, uint64_t, int64_t* code) {
        return static_cast<FakeRuntime*>(ctx)->free_block(ptr, code);
    }

    static Dflash2FreeOutcome free_host(void* ctx, void* ptr, uint64_t, int64_t* code) {
        return static_cast<FakeRuntime*>(ctx)->free_block(ptr, code);
    }

    static int current_device(void* ctx, int64_t* runtime_code) {
        FakeRuntime& f = *static_cast<FakeRuntime*>(ctx);
        if (runtime_code != nullptr) *runtime_code = f.device_code;
        return f.device_value;
    }

    static bool sync_stream(void* ctx, void* stream) {
        FakeRuntime& f = *static_cast<FakeRuntime*>(ctx);
        f.sync_log.push_back(stream);
        return stream != f.sync_fail_stream;
    }

    size_t live_count() const {
        size_t n = 0;
        for (const Block& b : blocks) {
            if (b.live) ++n;
        }
        return n;
    }

    // Test teardown only: an unresolved or orphan record is deliberately never freed by the
    // adapter, so the double releases its own blocks or the sanitizer run would report a
    // leak that belongs to the double.
    void free_all_live() {
        for (Block& b : blocks) {
            if (!b.live) continue;
            b.live = false;
            std::free(b.base);
            b.base = nullptr;
        }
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

Dflash2BufferEntry entry(const std::string& name, Dflash2BufferCategory cat,
                         Dflash2BufferOwnership own, uint64_t bytes, uint64_t align) {
    Dflash2BufferEntry e;
    e.name = name;
    e.category = cat;
    e.ownership = own;
    e.lifetime = own == Dflash2BufferOwnership::TargetTapRing
        ? Dflash2BufferLifetime::TargetObject
        : Dflash2BufferLifetime::DraftObject;
    e.layer = -1;
    e.element_bytes = 2;
    e.elements = bytes / 2;
    e.bytes = bytes;
    e.min_alignment_bytes = align;
    e.allocation_alignment_bytes = align;
    return e;
}

// A plan whose ownership, category and alignment disagree on purpose, so a dispatch that
// reads the wrong field cannot pass.
Dflash2BufferPlan mixed_trap_plan() {
    Dflash2BufferPlan p;
    p.entries.push_back(entry("ring_look_alike", Dflash2BufferCategory::KvRing,
                              Dflash2BufferOwnership::DraftDevice, 4096, kDeviceAlignment));
    p.entries.push_back(entry("host_state_with_device_alignment", Dflash2BufferCategory::HostState,
                              Dflash2BufferOwnership::DraftHostMapped, 2048, kDeviceAlignment));
    p.entries.push_back(entry("selector_on_host", Dflash2BufferCategory::Selector,
                              Dflash2BufferOwnership::DraftHostMapped, 1024, 4));
    p.entries.push_back(entry("absorb_with_host_alignment", Dflash2BufferCategory::Absorb,
                              Dflash2BufferOwnership::DraftDevice, 512, 4));
    p.entries.push_back(entry("taps_buf", Dflash2BufferCategory::TapCapture,
                              Dflash2BufferOwnership::TargetTapRing, 8192, kDeviceAlignment));
    // The ownership totals the owner's plan check requires, so the snapshot describes the
    // same plan the owner would accept.
    p.draft_owned_device_bytes = 4096 + 512;
    p.draft_owned_host_bytes = 2048 + 1024;
    p.target_borrowed_bytes = 8192;
    p.total_bytes = p.draft_owned_device_bytes + p.draft_owned_host_bytes + p.target_borrowed_bytes;
    p.max_tap_rows = 4096;
    return p;
}

// A plan with no mapped entry at all: a device-only ops table must be enough for it.
Dflash2BufferPlan device_only_plan() {
    Dflash2BufferPlan p;
    p.entries.push_back(entry("scratch", Dflash2BufferCategory::DraftScratch,
                              Dflash2BufferOwnership::DraftDevice, 2048, kDeviceAlignment));
    p.entries.push_back(entry("taps_buf", Dflash2BufferCategory::TapCapture,
                              Dflash2BufferOwnership::TargetTapRing, 8192, kDeviceAlignment));
    p.draft_owned_device_bytes = 2048;
    p.draft_owned_host_bytes = 0;
    p.target_borrowed_bytes = 8192;
    p.total_bytes = 2048 + 8192;
    p.max_tap_rows = 4096;
    return p;
}

size_t draft_entry_count(const Dflash2BufferPlan& plan) {
    size_t n = 0;
    for (const Dflash2BufferEntry& e : plan.entries) {
        if (e.ownership != Dflash2BufferOwnership::TargetTapRing) ++n;
    }
    return n;
}

bool init_adapter(Dflash2AllocAdapter& a, const Dflash2BufferPlan& plan, FakeRuntime& f,
                  std::vector<void*>& streams, int expected_device = 0) {
    std::string err;
    return dflash2_alloc_adapter_init(a, plan, f.ops(), expected_device, streams.data(),
                                      streams.size(), err);
}

// ---------------------------------------------------------------------------
// stages
// ---------------------------------------------------------------------------

void test_init_refusals_allocate_nothing() {
    FakeRuntime f;
    std::vector<void*> streams{reinterpret_cast<void*>(0x10)};
    const Dflash2BufferPlan plan = mixed_trap_plan();
    std::string err;

    {
        Dflash2AllocAdapter a;
        Dflash2AllocOps ops = f.ops();
        ops.alloc_host_mapped = nullptr;
        CHECK(!dflash2_alloc_adapter_init(a, plan, ops, 0, streams.data(), streams.size(), err));
        CHECK(err.rfind("alloc adapter: ", 0) == 0);
        CHECK(err.find("alloc adapter: alloc adapter:") == std::string::npos);
        CHECK(a.records.empty());
    }
    {
        Dflash2AllocAdapter a;
        Dflash2AllocOps ops = f.ops();
        ops.sync_stream = nullptr;
        CHECK(!dflash2_alloc_adapter_init(a, plan, ops, 0, streams.data(), streams.size(), err));
        CHECK(a.records.empty());
    }
    {
        Dflash2AllocAdapter a;
        CHECK(!dflash2_alloc_adapter_init(a, plan, f.ops(), 0, streams.data(), 0, err));
        CHECK(err.find("consuming stream") != std::string::npos);
        CHECK(a.records.empty());
    }
    {
        Dflash2AllocAdapter a;
        CHECK(!dflash2_alloc_adapter_init(a, plan, f.ops(), 0, nullptr, 1, err));
        CHECK(a.records.empty());
    }
    {
        Dflash2BufferPlan empty;
        Dflash2AllocAdapter a;
        CHECK(!dflash2_alloc_adapter_init(a, empty, f.ops(), 0, streams.data(), streams.size(), err));
        CHECK(err.find("plan has no entries") != std::string::npos);
    }
    {
        Dflash2BufferPlan bad = mixed_trap_plan();
        bad.entries[0].name = "";
        Dflash2AllocAdapter a;
        CHECK(!dflash2_alloc_adapter_init(a, bad, f.ops(), 0, streams.data(), streams.size(), err));
    }
    {
        Dflash2BufferPlan dup = mixed_trap_plan();
        dup.entries[1].name = dup.entries[0].name;
        Dflash2AllocAdapter a;
        CHECK(!dflash2_alloc_adapter_init(a, dup, f.ops(), 0, streams.data(), streams.size(), err));
        CHECK(err.find("duplicate") != std::string::npos);
    }
    {
        Dflash2BufferPlan bad = mixed_trap_plan();
        bad.entries[0].bytes = 0;
        Dflash2AllocAdapter a;
        CHECK(!dflash2_alloc_adapter_init(a, bad, f.ops(), 0, streams.data(), streams.size(), err));
    }
    {
        Dflash2BufferPlan bad = mixed_trap_plan();
        bad.entries[0].allocation_alignment_bytes = 48;
        Dflash2AllocAdapter a;
        CHECK(!dflash2_alloc_adapter_init(a, bad, f.ops(), 0, streams.data(), streams.size(), err));
        CHECK(err.find("power of two") != std::string::npos);
    }
    {
        Dflash2BufferPlan bad = mixed_trap_plan();
        bad.entries[0].ownership = static_cast<Dflash2BufferOwnership>(7);
        Dflash2AllocAdapter a;
        CHECK(!dflash2_alloc_adapter_init(a, bad, f.ops(), 0, streams.data(), streams.size(), err));
        CHECK(err.find("ownership") != std::string::npos);
    }
    {
        Dflash2BufferPlan two_rings = mixed_trap_plan();
        two_rings.entries.push_back(entry("second_ring", Dflash2BufferCategory::TapCapture,
                                          Dflash2BufferOwnership::TargetTapRing, 8192,
                                          kDeviceAlignment));
        Dflash2AllocAdapter a;
        CHECK(!dflash2_alloc_adapter_init(a, two_rings, f.ops(), 0, streams.data(), streams.size(), err));
        CHECK(err.find("tap ring") != std::string::npos);
    }
    {
        Dflash2BufferPlan only_ring;
        only_ring.entries.push_back(entry("taps_buf", Dflash2BufferCategory::TapCapture,
                                          Dflash2BufferOwnership::TargetTapRing, 8192,
                                          kDeviceAlignment));
        Dflash2AllocAdapter a;
        CHECK(!dflash2_alloc_adapter_init(a, only_ring, f.ops(), 0, streams.data(), streams.size(), err));
    }
    CHECK(f.alloc_calls == 0);
    CHECK(f.blocks.empty());
}

void test_snapshot_follows_ownership_not_alignment_or_category() {
    FakeRuntime f;
    std::vector<void*> streams{reinterpret_cast<void*>(0x10)};
    Dflash2AllocAdapter a;
    const Dflash2BufferPlan plan = mixed_trap_plan();
    CHECK(init_adapter(a, plan, f, streams));
    // One record per draft entry, in plan order, and the tap ring is not one of them.
    CHECK(a.records.size() == 4);
    CHECK(a.records[0].name == "ring_look_alike");
    CHECK(a.records[0].kind == Dflash2AllocKind::Device);
    CHECK(a.records[1].name == "host_state_with_device_alignment");
    CHECK(a.records[1].kind == Dflash2AllocKind::HostMapped);
    CHECK(a.records[2].name == "selector_on_host");
    CHECK(a.records[2].kind == Dflash2AllocKind::HostMapped);
    CHECK(a.records[3].name == "absorb_with_host_alignment");
    CHECK(a.records[3].kind == Dflash2AllocKind::Device);

    for (size_t i = 0; i < a.records.size(); ++i) {
        void* ptr = dflash2_alloc_adapter_acquire(&a, a.records[i].bytes, a.records[i].alignment);
        CHECK(ptr != nullptr);
        const Dflash2AllocRecord& r = a.records[i];
        CHECK(r.state == Dflash2AllocRecordState::Live);
        CHECK(r.host_ptr == ptr);
        if (r.kind == Dflash2AllocKind::HostMapped) {
            CHECK(r.device_ptr == static_cast<char*>(ptr) + kAliasOffset);
            CHECK(r.device_ptr != ptr);
        } else {
            CHECK(r.device_ptr == ptr);
        }
    }
    // The dispatch order on the runtime side is the ownership order of the plan.
    CHECK(f.alloc_log.size() == 4);
    if (f.alloc_log.size() == 4) {
        CHECK(f.alloc_log[0] == Dflash2AllocKind::Device);
        CHECK(f.alloc_log[1] == Dflash2AllocKind::HostMapped);
        CHECK(f.alloc_log[2] == Dflash2AllocKind::HostMapped);
        CHECK(f.alloc_log[3] == Dflash2AllocKind::Device);
    }
    CHECK(dflash2_alloc_adapter_live_count(a) == 4);
    CHECK(dflash2_alloc_adapter_live_bytes(a) == 4096 + 2048 + 1024 + 512);
    // The cursor refuses a sixth call rather than wrapping around.
    CHECK(dflash2_alloc_adapter_acquire(&a, 4096, kDeviceAlignment) == nullptr);
    CHECK(a.error == Dflash2AllocError::SlotNotPending);
    for (size_t i = a.records.size(); i > 0;) {
        --i;
        CHECK(dflash2_alloc_adapter_release(&a, a.records[i].host_ptr, a.records[i].bytes) ==
              Dflash2FreeOutcome::Freed);
    }
    CHECK(dflash2_alloc_adapter_live_count(a) == 0);
    CHECK(f.live_count() == 0);
}

void test_acquire_refuses_a_request_that_disagrees_with_the_snapshot() {
    FakeRuntime f;
    std::vector<void*> streams{reinterpret_cast<void*>(0x10)};
    Dflash2AllocAdapter a;
    CHECK(init_adapter(a, mixed_trap_plan(), f, streams));
    CHECK(dflash2_alloc_adapter_acquire(&a, 4095, kDeviceAlignment) == nullptr);
    CHECK(a.error == Dflash2AllocError::EntryMismatch);
    CHECK(dflash2_alloc_adapter_acquire(&a, 4096, 4096) == nullptr);
    CHECK(a.error == Dflash2AllocError::EntryMismatch);
    CHECK(f.alloc_calls == 0);
    CHECK(a.records[0].state == Dflash2AllocRecordState::Pending);
    CHECK(a.records[0].host_ptr == nullptr);
    // The refusal did not move the cursor, so the correct request still works.
    CHECK(dflash2_alloc_adapter_acquire(&a, 4096, kDeviceAlignment) != nullptr);
    CHECK(a.records[0].state == Dflash2AllocRecordState::Live);
    f.free_all_live();
}

void test_release_outcomes_and_untracked_pointers() {
    FakeRuntime f;
    std::vector<void*> streams{reinterpret_cast<void*>(0x10)};
    Dflash2AllocAdapter a;
    CHECK(init_adapter(a, mixed_trap_plan(), f, streams));
    CHECK(dflash2_alloc_adapter_acquire(&a, 4096, kDeviceAlignment) != nullptr);
    void* device_ptr = a.records[0].host_ptr;
    CHECK(dflash2_alloc_adapter_acquire(&a, 2048, kDeviceAlignment) != nullptr);
    void* host_ptr = a.records[1].host_ptr;
    CHECK(a.records[1].device_ptr == static_cast<char*>(host_ptr) + kAliasOffset);

    // The device alias is not the allocation's identity: the runtime frees the host pointer,
    // so an alias offered for release establishes nothing and the record stays live.
    CHECK(dflash2_alloc_adapter_release(&a, a.records[1].device_ptr, 2048) ==
          Dflash2FreeOutcome::Unknown);
    CHECK(a.error == Dflash2AllocError::PointerNotTracked);
    CHECK(a.records[1].state == Dflash2AllocRecordState::Live);

    CHECK(dflash2_alloc_adapter_release(&a, host_ptr, 2048) == Dflash2FreeOutcome::Freed);
    CHECK(a.records[1].state == Dflash2AllocRecordState::Released);
    // A second release of an established free reports the free that already happened and
    // does not call the runtime again.
    const size_t frees_before = f.free_log.size();
    CHECK(dflash2_alloc_adapter_release(&a, host_ptr, 2048) == Dflash2FreeOutcome::Freed);
    CHECK(f.free_log.size() == frees_before);
    // A pointer this adapter never handed out establishes nothing, so it is Unknown.
    CHECK(dflash2_alloc_adapter_release(&a, reinterpret_cast<void*>(0xdead0), 4096) ==
          Dflash2FreeOutcome::Unknown);
    CHECK(a.error == Dflash2AllocError::PointerNotTracked);
    CHECK(dflash2_alloc_adapter_release(&a, nullptr, 4096) == Dflash2FreeOutcome::Unknown);
    CHECK(a.error == Dflash2AllocError::NullPointer);
    CHECK(dflash2_alloc_adapter_release(&a, device_ptr, 4096) == Dflash2FreeOutcome::Freed);
    CHECK(dflash2_alloc_adapter_live_count(a) == 0);
    CHECK(f.live_count() == 0);
}

void test_driver_error_is_unknown_and_never_retried() {
    FakeRuntime f;
    std::vector<void*> streams{reinterpret_cast<void*>(0x10)};
    Dflash2AllocAdapter a;
    CHECK(init_adapter(a, mixed_trap_plan(), f, streams));
    CHECK(dflash2_alloc_adapter_acquire(&a, 4096, kDeviceAlignment) != nullptr);
    void* ptr = a.records[0].host_ptr;
    f.unknown_free.insert(ptr);
    CHECK(dflash2_alloc_adapter_release(&a, ptr, 4096) == Dflash2FreeOutcome::Unknown);
    CHECK(a.error == Dflash2AllocError::FreeOutcomeUnknown);
    CHECK(a.error_runtime_code == 4);
    CHECK(a.records[0].state == Dflash2AllocRecordState::Unresolved);
    CHECK(dflash2_alloc_adapter_unresolved_count(a) == 1);
    CHECK(dflash2_alloc_adapter_unresolved_bytes(a) == 4096);
    CHECK(dflash2_alloc_adapter_live_count(a) == 0);
    CHECK(dflash2_alloc_adapter_live_bytes(a) == 0);
    // Never retried: a second release establishes nothing and does not call the runtime.
    const size_t frees_before = f.free_log.size();
    CHECK(dflash2_alloc_adapter_release(&a, ptr, 4096) == Dflash2FreeOutcome::Unknown);
    CHECK(a.error == Dflash2AllocError::RecordNotLive);
    CHECK(f.free_log.size() == frees_before);
    // And no new allocation is made while the outcome is unresolved.
    CHECK(dflash2_alloc_adapter_acquire(&a, a.records[1].bytes, a.records[1].alignment) == nullptr);
    CHECK(a.error == Dflash2AllocError::UnresolvedRetained);
    CHECK(f.alloc_calls == 1);
    f.free_all_live();
}

void test_not_freed_keeps_the_record_and_a_retry_frees_it() {
    FakeRuntime f;
    std::vector<void*> streams{reinterpret_cast<void*>(0x10)};
    Dflash2AllocAdapter a;
    CHECK(init_adapter(a, mixed_trap_plan(), f, streams));
    CHECK(dflash2_alloc_adapter_acquire(&a, 4096, kDeviceAlignment) != nullptr);
    void* ptr = a.records[0].host_ptr;
    f.notfreed_free.insert(ptr);
    CHECK(dflash2_alloc_adapter_release(&a, ptr, 4096) == Dflash2FreeOutcome::NotFreed);
    CHECK(a.error == Dflash2AllocError::FreeNotEstablished);
    CHECK(a.records[0].state == Dflash2AllocRecordState::Live);
    CHECK(dflash2_alloc_adapter_live_bytes(a) == 4096);
    f.notfreed_free.clear();
    CHECK(dflash2_alloc_adapter_release(&a, ptr, 4096) == Dflash2FreeOutcome::Freed);
    CHECK(a.records[0].state == Dflash2AllocRecordState::Released);
    CHECK(f.live_count() == 0);
}

void test_misaligned_allocation_is_freed_not_handed_out() {
    FakeRuntime f;
    std::vector<void*> streams{reinterpret_cast<void*>(0x10)};
    Dflash2AllocAdapter a;
    CHECK(init_adapter(a, mixed_trap_plan(), f, streams));
    f.force_misaligned = true;
    CHECK(dflash2_alloc_adapter_acquire(&a, 4096, kDeviceAlignment) == nullptr);
    CHECK(a.error == Dflash2AllocError::MisalignedAllocation);
    CHECK(a.records[0].state == Dflash2AllocRecordState::Pending);
    CHECK(f.free_log.size() == 1);
    CHECK(dflash2_alloc_adapter_orphan_count(a) == 0);
    CHECK(f.live_count() == 0);
    // The entry is still available, so the next attempt can succeed.
    CHECK(dflash2_alloc_adapter_acquire(&a, 4096, kDeviceAlignment) != nullptr);
    CHECK(a.records[0].state == Dflash2AllocRecordState::Live);
    f.free_all_live();
}

void test_misaligned_allocation_with_unknown_cleanup_is_an_orphan() {
    FakeRuntime f;
    std::vector<void*> streams{reinterpret_cast<void*>(0x10)};
    Dflash2AllocAdapter a;
    CHECK(init_adapter(a, mixed_trap_plan(), f, streams));
    f.force_misaligned = true;
    f.free_unknown_once = true;
    CHECK(dflash2_alloc_adapter_acquire(&a, 4096, kDeviceAlignment) == nullptr);
    CHECK(a.error == Dflash2AllocError::MisalignedAllocationKept);
    CHECK(a.records[0].state == Dflash2AllocRecordState::Orphan);
    CHECK(a.records[0].orphan_outcome == Dflash2FreeOutcome::Unknown);
    CHECK(a.records[0].host_ptr != nullptr);
    CHECK(dflash2_alloc_adapter_orphan_count(a) == 1);
    CHECK(dflash2_alloc_adapter_orphan_bytes(a) == 4096);
    const Dflash2AllocRecord* orphan = dflash2_alloc_adapter_orphan_at(a, 0);
    CHECK(orphan != nullptr && orphan->host_ptr == a.records[0].host_ptr);
    CHECK(orphan != nullptr && orphan->name == "ring_look_alike");
    CHECK(dflash2_alloc_adapter_orphan_at(a, 1) == nullptr);
    // The orphan is reported, not forgotten, and it blocks further allocation instead of
    // being silently replaced.
    CHECK(dflash2_alloc_adapter_acquire(&a, 2048, kDeviceAlignment) == nullptr);
    CHECK(a.error == Dflash2AllocError::OrphanRetained);
    CHECK(dflash2_alloc_adapter_find(a, "ring_look_alike") == nullptr);
    CHECK(dflash2_alloc_adapter_holds_records(a));
    // The orphan is terminal. Nothing in this header resolves, retracts or re-arms it, so it
    // keeps its pointer and its outcome for the rest of the adapter's life, and offering that
    // pointer for release changes nothing: it is not freed and not retried.
    const void* orphan_ptr = a.records[0].host_ptr;
    const size_t frees_before = f.free_log.size();
    CHECK(dflash2_alloc_adapter_release(&a, a.records[0].host_ptr, 4096) ==
          Dflash2FreeOutcome::Unknown);
    CHECK(a.error == Dflash2AllocError::RecordNotLive);
    CHECK(f.free_log.size() == frees_before);
    CHECK(a.records[0].state == Dflash2AllocRecordState::Orphan);
    CHECK(a.records[0].host_ptr == orphan_ptr);
    CHECK(a.records[0].orphan_outcome == Dflash2FreeOutcome::Unknown);
    CHECK(dflash2_alloc_adapter_orphan_count(a) == 1);
    CHECK(dflash2_alloc_adapter_orphan_bytes(a) == 4096);
    CHECK(dflash2_alloc_adapter_holds_records(a));
    // The double still holds the orphaned block: the adapter never freed it, so the test must.
    CHECK(f.live_count() == 1);
    f.free_all_live();
}

void test_mapped_alias_failure_frees_or_retains() {
    FakeRuntime f;
    std::vector<void*> streams{reinterpret_cast<void*>(0x10)};
    Dflash2AllocAdapter a;
    CHECK(init_adapter(a, mixed_trap_plan(), f, streams));
    // Entry 0 is a device entry, entry 1 is the first mapped one.
    CHECK(dflash2_alloc_adapter_acquire(&a, 4096, kDeviceAlignment) != nullptr);
    // The alias cannot be established, and the cleanup does happen: the entry is available
    // again and nothing is retained.
    f.alias_fail_once = true;
    CHECK(dflash2_alloc_adapter_acquire(&a, 2048, kDeviceAlignment) == nullptr);
    CHECK(a.error == Dflash2AllocError::AliasLookupFailed);
    CHECK(a.records[1].state == Dflash2AllocRecordState::Pending);
    CHECK(a.records[1].host_ptr == nullptr);
    CHECK(dflash2_alloc_adapter_orphan_count(a) == 0);
    CHECK(f.live_count() == 1);
    // Retryable once the runtime can answer, and the alias is never assumed equal.
    CHECK(dflash2_alloc_adapter_acquire(&a, 2048, kDeviceAlignment) != nullptr);
    CHECK(a.records[1].state == Dflash2AllocRecordState::Live);
    CHECK(a.records[1].device_ptr == static_cast<char*>(a.records[1].host_ptr) + kAliasOffset);
    CHECK(a.records[1].device_ptr != a.records[1].host_ptr);
    CHECK(dflash2_alloc_adapter_release(&a, a.records[1].host_ptr, 2048) ==
          Dflash2FreeOutcome::Freed);

    // The same failure with a cleanup that is not established: the mapped allocation is
    // retained as an orphan and reported with the outcome that left it unclear.
    f.alias_fail_once = true;
    f.free_unknown_once = true;
    CHECK(dflash2_alloc_adapter_acquire(&a, 1024, 4) == nullptr);
    CHECK(a.error == Dflash2AllocError::AliasLookupFailedKept);
    CHECK(a.records[2].state == Dflash2AllocRecordState::Orphan);
    CHECK(a.records[2].orphan_outcome == Dflash2FreeOutcome::Unknown);
    CHECK(dflash2_alloc_adapter_orphan_count(a) == 1);
    CHECK(dflash2_alloc_adapter_orphan_bytes(a) == 1024);
    CHECK(dflash2_alloc_adapter_orphan_at(a, 0) != nullptr);
    CHECK(dflash2_alloc_adapter_orphan_at(a, 0)->name == "selector_on_host");
    CHECK(dflash2_alloc_adapter_release(&a, a.records[0].host_ptr, 4096) ==
          Dflash2FreeOutcome::Freed);
    CHECK(f.live_count() == 1);  // the orphaned block, which the double still holds
    f.free_all_live();
}

void test_synchronizes_every_declared_stream_and_fails_closed() {
    FakeRuntime f;
    void* s0 = reinterpret_cast<void*>(0x100);
    void* s1 = reinterpret_cast<void*>(0x200);
    void* s2 = reinterpret_cast<void*>(0x300);
    std::vector<void*> streams{s0, s1, s2};
    Dflash2AllocAdapter a;
    CHECK(init_adapter(a, mixed_trap_plan(), f, streams));
    CHECK(a.streams.size() == 3);
    CHECK(dflash2_alloc_adapter_synchronize(&a));
    CHECK(f.sync_log.size() == 3);
    if (f.sync_log.size() == 3) {
        CHECK(f.sync_log[0] == s0);
        CHECK(f.sync_log[1] == s1);
        CHECK(f.sync_log[2] == s2);
    }
    f.sync_log.clear();
    f.sync_fail_stream = s1;
    CHECK(!dflash2_alloc_adapter_synchronize(&a));
    CHECK(a.error == Dflash2AllocError::StreamSyncFailed);
    CHECK(a.error_index == 1);
    CHECK(f.sync_log.size() == 2);
    f.sync_fail_stream = nullptr;
    // A tampered empty list cannot be reported as synchronized.
    a.streams.clear();
    CHECK(!dflash2_alloc_adapter_synchronize(&a));
    CHECK(a.error == Dflash2AllocError::NoConsumingStreamConfigured);
}

void test_release_path_allocates_nothing() {
    FakeRuntime f;
    std::vector<void*> streams{reinterpret_cast<void*>(0x100)};
    Dflash2AllocAdapter a;
    Dflash2BufferPlan plan;
    CHECK(make_plan(plan));
    CHECK(init_adapter(a, plan, f, streams));
    Dflash2BufferOwner owner;
    std::string err;
    CHECK(dflash2_owner_init(owner, capturing_facts(), plan, dflash2_alloc_adapter_hooks(a), err));
    CHECK(dflash2_owner_acquire(owner, err));
    const void* data_before = static_cast<const void*>(a.records.data());
    const size_t cap_before = a.records.capacity();
    const int allocs_before = f.alloc_calls;
    CHECK(dflash2_owner_release(owner, err));
    CHECK(static_cast<const void*>(a.records.data()) == data_before);
    CHECK(a.records.capacity() == cap_before);
    CHECK(f.alloc_calls == allocs_before);
    CHECK(dflash2_alloc_adapter_live_count(a) == 0);
    CHECK(f.live_count() == 0);
}

void test_published_plan_through_the_owner() {
    FakeRuntime f;
    std::vector<void*> streams{reinterpret_cast<void*>(0x100), reinterpret_cast<void*>(0x200)};
    Dflash2AllocAdapter a;
    Dflash2BufferPlan plan;
    CHECK(make_plan(plan));
    CHECK(init_adapter(a, plan, f, streams));
    CHECK(a.records.size() == draft_entry_count(plan));

    Dflash2OwnerFacts facts = capturing_facts();
    Dflash2BufferOwner owner;
    std::string err;
    CHECK(dflash2_owner_init(owner, facts, plan, dflash2_alloc_adapter_hooks(a), err));
    CHECK(dflash2_owner_acquire(owner, err));

    // The runtime saw exactly one call per draft entry, in plan order.
    CHECK(f.alloc_log.size() == draft_entry_count(plan));
    size_t seen = 0;
    for (const Dflash2BufferEntry& e : plan.entries) {
        if (e.ownership == Dflash2BufferOwnership::TargetTapRing) continue;
        if (seen >= f.alloc_log.size()) break;
        const Dflash2AllocKind expect = e.ownership == Dflash2BufferOwnership::DraftDevice
            ? Dflash2AllocKind::Device
            : Dflash2AllocKind::HostMapped;
        CHECK(f.alloc_log[seen] == expect);
        ++seen;
    }
    CHECK(dflash2_alloc_adapter_live_bytes(a) ==
          plan.draft_owned_device_bytes + plan.draft_owned_host_bytes);

    // The mapped host entries expose a device-visible pointer that is the runtime's alias,
    // and the device entries expose the allocation itself.
    const char* mapped_names[] = {"ids", "seq", "probs"};
    for (const char* name : mapped_names) {
        const Dflash2AllocRecord* r = dflash2_alloc_adapter_find(a, name);
        CHECK(r != nullptr);
        if (r == nullptr) continue;
        CHECK(r->kind == Dflash2AllocKind::HostMapped);
        CHECK(r->device_ptr == static_cast<char*>(r->host_ptr) + kAliasOffset);
        CHECK(r->device_ptr != r->host_ptr);
    }
    const Dflash2AllocRecord* ring = dflash2_alloc_adapter_find(a, "k_ring.0");
    CHECK(ring != nullptr);
    if (ring != nullptr) {
        CHECK(ring->kind == Dflash2AllocKind::Device);
        CHECK(ring->device_ptr == ring->host_ptr);
    }

    CHECK(dflash2_owner_release(owner, err));
    CHECK(dflash2_alloc_adapter_live_count(a) == 0);
    CHECK(dflash2_alloc_adapter_unresolved_count(a) == 0);
    CHECK(dflash2_alloc_adapter_orphan_count(a) == 0);
    CHECK(f.live_count() == 0);
    // Every declared stream was synchronized before the first free.
    CHECK(!f.sync_log.empty());
    CHECK(f.sync_log.size() == 2);
}

void test_owner_rollback_then_a_fresh_pass() {
    FakeRuntime f;
    std::vector<void*> streams{reinterpret_cast<void*>(0x100)};
    Dflash2AllocAdapter a;
    Dflash2BufferPlan plan;
    CHECK(make_plan(plan));
    CHECK(init_adapter(a, plan, f, streams));
    Dflash2BufferOwner owner;
    std::string err;
    CHECK(dflash2_owner_init(owner, capturing_facts(), plan, dflash2_alloc_adapter_hooks(a), err));

    f.alloc_fail_at = 3;
    std::string failing_name;
    size_t draft_seen = 0;
    for (const Dflash2BufferEntry& e : plan.entries) {
        if (e.ownership == Dflash2BufferOwnership::TargetTapRing) continue;
        if (++draft_seen == 3) failing_name = e.name;
    }
    CHECK(!dflash2_owner_acquire(owner, err));
    CHECK(!failing_name.empty());
    CHECK(err.find(failing_name) != std::string::npos);
    // The owner rolled back what it had bound, so the adapter holds nothing live and the
    // cursor is ready for a fresh pass.
    CHECK(dflash2_alloc_adapter_live_count(a) == 0);
    CHECK(dflash2_alloc_adapter_orphan_count(a) == 0);
    CHECK(f.live_count() == 0);
    CHECK(f.free_log.size() == 2);

    f.alloc_fail_at = -1;
    const size_t log_before = f.alloc_log.size();
    CHECK(dflash2_owner_acquire(owner, err));
    CHECK(f.alloc_log.size() == log_before + draft_entry_count(plan));
    CHECK(dflash2_alloc_adapter_live_count(a) == draft_entry_count(plan));
    CHECK(dflash2_owner_release(owner, err));
    CHECK(f.live_count() == 0);
}

void test_owner_sync_failure_frees_nothing() {
    FakeRuntime f;
    void* s0 = reinterpret_cast<void*>(0x100);
    std::vector<void*> streams{s0};
    Dflash2AllocAdapter a;
    Dflash2BufferPlan plan;
    CHECK(make_plan(plan));
    CHECK(init_adapter(a, plan, f, streams));
    Dflash2BufferOwner owner;
    std::string err;
    CHECK(dflash2_owner_init(owner, capturing_facts(), plan, dflash2_alloc_adapter_hooks(a), err));
    CHECK(dflash2_owner_acquire(owner, err));
    const size_t live = f.live_count();
    f.sync_fail_stream = s0;
    CHECK(!dflash2_owner_release(owner, err));
    CHECK(f.live_count() == live);
    CHECK(dflash2_alloc_adapter_live_count(a) == draft_entry_count(plan));
    CHECK(a.error == Dflash2AllocError::StreamSyncFailed);
    f.sync_fail_stream = nullptr;
    CHECK(dflash2_owner_release(owner, err));
    CHECK(f.live_count() == 0);
}

void test_owner_unresolved_free_blocks_both_layers() {
    FakeRuntime f;
    std::vector<void*> streams{reinterpret_cast<void*>(0x100)};
    Dflash2AllocAdapter a;
    Dflash2BufferPlan plan;
    CHECK(make_plan(plan));
    CHECK(init_adapter(a, plan, f, streams));
    Dflash2BufferOwner owner;
    std::string err;
    CHECK(dflash2_owner_init(owner, capturing_facts(), plan, dflash2_alloc_adapter_hooks(a), err));
    CHECK(dflash2_owner_acquire(owner, err));
    // The release frees in reverse plan order, so the last draft entry goes first.
    const Dflash2AllocRecord& last = a.records.back();
    f.unknown_free.insert(last.host_ptr);
    CHECK(!dflash2_owner_release(owner, err));
    CHECK(owner.unresolved_frees.size() == 1);
    CHECK(a.records.back().state == Dflash2AllocRecordState::Unresolved);
    CHECK(dflash2_alloc_adapter_unresolved_count(a) == 1);
    CHECK(dflash2_alloc_adapter_unresolved_bytes(a) == last.bytes);
    CHECK(dflash2_owner_unresolved_free_count(owner) == 1);
    // Both layers refuse to go on, and no free is retried.
    const size_t frees_before = f.free_log.size();
    CHECK(!dflash2_owner_acquire(owner, err));
    CHECK(!dflash2_owner_release(owner, err));
    CHECK(f.free_log.size() == frees_before);
    CHECK(dflash2_alloc_adapter_acquire(&a, a.records[0].bytes, a.records[0].alignment) == nullptr);
    CHECK(a.error == Dflash2AllocError::UnresolvedRetained);
    f.free_all_live();
}

void test_owner_retry_after_definitely_still_held_free() {
    FakeRuntime f;
    std::vector<void*> streams{reinterpret_cast<void*>(0x100)};
    Dflash2AllocAdapter a;
    Dflash2BufferPlan plan;
    CHECK(make_plan(plan));
    CHECK(init_adapter(a, plan, f, streams));
    Dflash2BufferOwner owner;
    std::string err;
    CHECK(dflash2_owner_init(owner, capturing_facts(), plan, dflash2_alloc_adapter_hooks(a), err));
    CHECK(dflash2_owner_acquire(owner, err));
    const Dflash2AllocRecord& last = a.records.back();
    f.notfreed_free.insert(last.host_ptr);
    CHECK(!dflash2_owner_release(owner, err));
    CHECK(owner.pending_frees.size() == 1);
    CHECK(dflash2_owner_pending_free_count(owner) == 1);
    CHECK(a.records.back().state == Dflash2AllocRecordState::Live);
    CHECK(dflash2_alloc_adapter_live_count(a) == 1);
    f.notfreed_free.clear();
    CHECK(dflash2_owner_retry_pending_frees(owner, err));
    CHECK(dflash2_owner_pending_free_count(owner) == 0);
    CHECK(dflash2_alloc_adapter_live_count(a) == 0);
    CHECK(f.live_count() == 0);
}

void test_reinit_is_refused_while_holding_records() {
    FakeRuntime f;
    std::vector<void*> streams{reinterpret_cast<void*>(0x100)};
    Dflash2AllocAdapter a;
    Dflash2BufferPlan plan;
    CHECK(make_plan(plan));
    CHECK(init_adapter(a, plan, f, streams));
    Dflash2BufferOwner owner;
    std::string err;
    const Dflash2AllocationHooks hooks = dflash2_alloc_adapter_hooks(a);
    CHECK(dflash2_owner_init(owner, capturing_facts(), plan, hooks, err));
    CHECK(dflash2_owner_acquire(owner, err));

    std::vector<void*> other_streams{reinterpret_cast<void*>(0x400)};
    std::string init_err;
    CHECK(!dflash2_alloc_adapter_init(a, plan, f.ops(), 0, other_streams.data(),
                                      other_streams.size(), init_err));
    CHECK(init_err.find("still holds") != std::string::npos);
    // The refused init changed nothing: the owner's seam still works on the same adapter.
    CHECK(a.streams.size() == 1 && a.streams[0] == streams[0]);
    CHECK(dflash2_owner_release(owner, err));

    CHECK(dflash2_alloc_adapter_init(a, plan, f.ops(), 0, other_streams.data(),
                                      other_streams.size(), init_err));
    CHECK(a.streams.size() == 1 && a.streams[0] == other_streams[0]);
    CHECK(dflash2_alloc_adapter_live_count(a) == 0);
    CHECK(f.live_count() == 0);
}

void test_lookup_only_returns_live_records() {
    FakeRuntime f;
    std::vector<void*> streams{reinterpret_cast<void*>(0x100)};
    Dflash2AllocAdapter a;
    Dflash2BufferPlan plan;
    CHECK(make_plan(plan));
    CHECK(init_adapter(a, plan, f, streams));
    CHECK(dflash2_alloc_adapter_find(a, "ids") == nullptr);
    Dflash2BufferOwner owner;
    std::string err;
    CHECK(dflash2_owner_init(owner, capturing_facts(), plan, dflash2_alloc_adapter_hooks(a), err));
    CHECK(dflash2_owner_acquire(owner, err));
    CHECK(dflash2_alloc_adapter_find(a, "ids") != nullptr);
    CHECK(dflash2_alloc_adapter_find(a, "no_such_entry") == nullptr);
    CHECK(dflash2_owner_release(owner, err));
    CHECK(dflash2_alloc_adapter_find(a, "ids") == nullptr);
    CHECK(f.live_count() == 0);
}

void test_device_local_state_plan_keeps_ids_mapped() {
    // The probe's opt-in moves seq and probs to device buffers. Every other entry keeps its own
    // dispatch, so ids and emb_rows_host must still go through the mapped path.
    Dflash2BufferPlan plan;
    Dflash2BufferPlanOptions opts;
    opts.max_tap_rows = 1024;
    opts.seq_probs_device_local = true;
    std::string err;
    CHECK(dflash2_buffer_plan(published_config(), opts, plan, err));
    FakeRuntime f;
    std::vector<void*> streams{reinterpret_cast<void*>(0x10)};
    Dflash2AllocAdapter a;
    CHECK(dflash2_alloc_adapter_init(a, plan, f.ops(), 0, streams.data(), streams.size(), err));
    CHECK(a.needs_mapped);
    Dflash2BufferOwner owner;
    CHECK(dflash2_owner_init(owner, capturing_facts(), plan, dflash2_alloc_adapter_hooks(a), err));
    CHECK(dflash2_owner_acquire(owner, err));

    const Dflash2AllocRecord* seq = dflash2_alloc_adapter_find(a, "seq");
    const Dflash2AllocRecord* probs = dflash2_alloc_adapter_find(a, "probs");
    const Dflash2AllocRecord* ids = dflash2_alloc_adapter_find(a, "ids");
    const Dflash2AllocRecord* staged = dflash2_alloc_adapter_find(a, "emb_rows_host");
    CHECK(seq != nullptr && probs != nullptr && ids != nullptr && staged != nullptr);
    if (seq) {
        CHECK(seq->kind == Dflash2AllocKind::Device);
        CHECK(seq->bytes == 64ULL);
        CHECK(seq->alignment == kDeviceAlignment);
        // A device entry's device pointer is the allocation itself, with no alias resolution.
        CHECK(seq->device_ptr == seq->host_ptr);
        CHECK(!seq->coherent_established);
    }
    if (probs) {
        CHECK(probs->kind == Dflash2AllocKind::Device);
        CHECK(probs->bytes == 60ULL);
        CHECK(probs->alignment == kDeviceAlignment);
        CHECK(probs->device_ptr == probs->host_ptr);
    }
    if (ids) {
        CHECK(ids->kind == Dflash2AllocKind::HostMapped);
        CHECK(ids->bytes == 64ULL);
        CHECK(ids->device_ptr != ids->host_ptr);
    }
    if (staged) {
        CHECK(staged->kind == Dflash2AllocKind::HostMapped);
        CHECK(staged->bytes == 98304ULL);
    }
    // No mapped allocation call happened for seq/probs: exactly one mapped allocation per mapped
    // entry of the plan, and seq/probs are not among them.
    size_t mapped_allocs = 0;
    for (Dflash2AllocKind k : f.alloc_log) {
        if (k == Dflash2AllocKind::HostMapped) ++mapped_allocs;
    }
    size_t mapped_entries = 0;
    for (const Dflash2BufferEntry& e : plan.entries) {
        if (e.ownership == Dflash2BufferOwnership::DraftHostMapped) ++mapped_entries;
    }
    CHECK(mapped_allocs == mapped_entries);
    CHECK(mapped_entries == 2ULL);

    // The free path matches: seq/probs release through free_device, ids through free_host, and
    // nothing is left holding memory.
    CHECK(dflash2_owner_release(owner, err));
    CHECK(f.live_count() == 0);
    f.free_all_live();
}

void test_device_only_plan_needs_only_device_ops() {
    FakeRuntime f;
    std::vector<void*> streams{reinterpret_cast<void*>(0x10)};
    Dflash2AllocAdapter a;
    // The mapped calls are absent: a device-only snapshot must still work, which is what init
    // accepted and what ready() has to agree with.
    Dflash2AllocOps ops = f.ops();
    ops.alloc_host_mapped = nullptr;
    ops.mapped_device_ptr = nullptr;
    ops.free_host = nullptr;
    std::string err;
    const Dflash2BufferPlan plan = device_only_plan();
    CHECK(dflash2_alloc_adapter_init(a, plan, ops, 0, streams.data(), streams.size(), err));
    CHECK(!a.needs_mapped);
    CHECK(dflash2_alloc_adapter_acquire(&a, 2048, kDeviceAlignment) != nullptr);
    CHECK(a.records[0].state == Dflash2AllocRecordState::Live);
    CHECK(a.records[0].device_ptr == a.records[0].host_ptr);
    CHECK(dflash2_alloc_adapter_release(&a, a.records[0].host_ptr, 2048) ==
          Dflash2FreeOutcome::Freed);
    CHECK(f.live_count() == 0);
    // A mapped plan with that same table is refused at init, and a table whose mapped call is
    // cleared afterwards is refused at acquire instead of dereferencing null.
    Dflash2AllocAdapter mapped;
    CHECK(!dflash2_alloc_adapter_init(mapped, mixed_trap_plan(), ops, 0, streams.data(),
                                      streams.size(), err));
    CHECK(mapped.records.empty());
    Dflash2AllocAdapter tampered;
    CHECK(init_adapter(tampered, mixed_trap_plan(), f, streams));
    const int allocs_before = f.alloc_calls;
    tampered.ops.mapped_device_ptr = nullptr;
    CHECK(dflash2_alloc_adapter_acquire(&tampered, 4096, kDeviceAlignment) == nullptr);
    CHECK(tampered.error == Dflash2AllocError::NotInitialised);
    CHECK(f.alloc_calls == allocs_before);
    f.free_all_live();
}

void test_release_identity_prefers_the_live_record() {
    FakeRuntime f;
    std::vector<void*> streams{reinterpret_cast<void*>(0x10)};
    Dflash2AllocAdapter a;
    CHECK(init_adapter(a, mixed_trap_plan(), f, streams));
    CHECK(dflash2_alloc_adapter_acquire(&a, 4096, kDeviceAlignment) != nullptr);
    CHECK(dflash2_alloc_adapter_acquire(&a, 2048, kDeviceAlignment) != nullptr);
    void* first_ptr = a.records[0].host_ptr;
    void* live_ptr = a.records[1].host_ptr;
    CHECK(dflash2_alloc_adapter_release(&a, first_ptr, 4096) == Dflash2FreeOutcome::Freed);
    CHECK(a.records[0].state == Dflash2AllocRecordState::Released);
    CHECK(a.records[0].host_ptr == nullptr);
    CHECK(a.records[0].last_released_ptr == first_ptr);

    // A released record left pointing at the live allocation's address (what a reused address
    // looks like) must not answer for the live one. The live record comes second, so a lookup
    // that took the first pointer match would answer Freed and never free the block.
    a.records[0].host_ptr = live_ptr;
    const size_t frees_before = f.free_log.size();
    CHECK(dflash2_alloc_adapter_release(&a, live_ptr, 2048) == Dflash2FreeOutcome::Freed);
    CHECK(f.free_log.size() == frees_before + 1);
    CHECK(!f.free_log.empty() && f.free_log.back() == live_ptr);
    CHECK(a.records[1].state == Dflash2AllocRecordState::Released);
    CHECK(f.live_count() == 0);
    // The released record that was made to look live is still released.
    CHECK(a.records[0].state == Dflash2AllocRecordState::Released);

    // Two live records claiming one pointer is a bookkeeping break: no free is made and the
    // caller is told the outcome is not established.
    Dflash2AllocAdapter b;
    CHECK(init_adapter(b, mixed_trap_plan(), f, streams));
    CHECK(dflash2_alloc_adapter_acquire(&b, 4096, kDeviceAlignment) != nullptr);
    CHECK(dflash2_alloc_adapter_acquire(&b, 2048, kDeviceAlignment) != nullptr);
    void* shared = b.records[0].host_ptr;
    b.records[1].host_ptr = shared;
    const size_t frees_mid = f.free_log.size();
    CHECK(dflash2_alloc_adapter_release(&b, shared, 4096) == Dflash2FreeOutcome::Unknown);
    CHECK(b.error == Dflash2AllocError::AmbiguousPointer);
    CHECK(f.free_log.size() == frees_mid);
    CHECK(b.records[0].state == Dflash2AllocRecordState::Live);
    f.free_all_live();
}

void test_tap_ring_and_totals_parity_with_the_owner() {
    FakeRuntime f;
    std::vector<void*> streams{reinterpret_cast<void*>(0x10)};
    std::string err;
    {
        // The owner requires exactly one tap ring, so a plan with none can never run and the
        // adapter must not accept it either.
        Dflash2BufferPlan no_ring;
        no_ring.entries.push_back(entry("scratch", Dflash2BufferCategory::DraftScratch,
                                        Dflash2BufferOwnership::DraftDevice, 1024,
                                        kDeviceAlignment));
        no_ring.draft_owned_device_bytes = 1024;
        Dflash2AllocAdapter a;
        CHECK(!dflash2_alloc_adapter_init(a, no_ring, f.ops(), 0, streams.data(),
                                          streams.size(), err));
        CHECK(err.find("exactly one borrowed tap ring") != std::string::npos);
        CHECK(a.records.empty());
    }
    {
        Dflash2BufferPlan bad = mixed_trap_plan();
        bad.draft_owned_device_bytes -= 512;
        Dflash2AllocAdapter a;
        CHECK(!dflash2_alloc_adapter_init(a, bad, f.ops(), 0, streams.data(),
                                          streams.size(), err));
        CHECK(err.find("do not match its entries") != std::string::npos);
        CHECK(a.records.empty());
    }
    {
        Dflash2BufferPlan bad = mixed_trap_plan();
        bad.draft_owned_host_bytes += 1;
        Dflash2AllocAdapter a;
        CHECK(!dflash2_alloc_adapter_init(a, bad, f.ops(), 0, streams.data(),
                                          streams.size(), err));
        CHECK(a.records.empty());
    }
    {
        Dflash2BufferPlan bad = mixed_trap_plan();
        Dflash2AllocAdapter a;
        CHECK(!dflash2_alloc_adapter_init(a, bad, f.ops(), -1, streams.data(),
                                          streams.size(), err));
        CHECK(err.find("device is required") != std::string::npos);
    }
    CHECK(f.alloc_calls == 0);
}

void test_device_mismatch_is_refused_before_allocating() {
    FakeRuntime f;
    std::vector<void*> streams{reinterpret_cast<void*>(0x10)};
    Dflash2AllocAdapter a;
    f.device_op_enabled = true;
    f.device_value = 1;
    CHECK(init_adapter(a, mixed_trap_plan(), f, streams, 0));
    CHECK(dflash2_alloc_adapter_acquire(&a, 4096, kDeviceAlignment) == nullptr);
    CHECK(a.error == Dflash2AllocError::DeviceMismatch);
    CHECK(f.alloc_calls == 0);
    CHECK(a.records[0].state == Dflash2AllocRecordState::Pending);
    f.device_value = 0;
    CHECK(dflash2_alloc_adapter_acquire(&a, 4096, kDeviceAlignment) != nullptr);
    CHECK(a.records[0].state == Dflash2AllocRecordState::Live);
    // Without the optional call the obligation is the caller's alone: nothing is refused, and
    // that limit is documented instead of being claimed as checked.
    Dflash2AllocAdapter b;
    FakeRuntime g;
    CHECK(init_adapter(b, mixed_trap_plan(), g, streams, 0));
    CHECK(dflash2_alloc_adapter_acquire(&b, 4096, kDeviceAlignment) != nullptr);
    f.free_all_live();
    g.free_all_live();
}

void test_device_visible_overlap_is_refused() {
    FakeRuntime f;
    std::vector<void*> streams{reinterpret_cast<void*>(0x10)};
    Dflash2AllocAdapter a;
    CHECK(init_adapter(a, mixed_trap_plan(), f, streams));
    CHECK(dflash2_alloc_adapter_acquire(&a, 4096, kDeviceAlignment) != nullptr);
    char* start = static_cast<char*>(a.records[0].device_ptr);
    CHECK(a.records[0].device_ptr == a.records[0].host_ptr);

    // The mapped entry's alias lands inside the live device entry's range. The owner compares
    // host pointers and would not see it, so the adapter refuses it and frees the block.
    f.alias_once_value = start;
    CHECK(dflash2_alloc_adapter_acquire(&a, 2048, kDeviceAlignment) == nullptr);
    CHECK(a.error == Dflash2AllocError::AddressRangeOverlap);
    CHECK(a.records[1].state == Dflash2AllocRecordState::Pending);
    CHECK(dflash2_alloc_adapter_orphan_count(a) == 0);
    CHECK(f.live_count() == 1);

    // Starting exactly at the end of the live range is not an overlap and is accepted.
    f.alias_once_value = start + 4096;
    CHECK(dflash2_alloc_adapter_acquire(&a, 2048, kDeviceAlignment) != nullptr);
    CHECK(a.records[1].state == Dflash2AllocRecordState::Live);
    CHECK(a.records[1].device_ptr == start + 4096);
    CHECK(dflash2_alloc_adapter_release(&a, a.records[1].host_ptr, 2048) ==
          Dflash2FreeOutcome::Freed);

    // One byte inside the range is an overlap, and an overlap whose cleanup is not established
    // is retained as an orphan with that outcome.
    f.alias_once_value = start + 2047;
    CHECK(dflash2_alloc_adapter_acquire(&a, 1024, 4) == nullptr);
    CHECK(a.error == Dflash2AllocError::AddressRangeOverlap);
    f.alias_once_value = start + 2047;
    f.free_unknown_once = true;
    CHECK(dflash2_alloc_adapter_acquire(&a, 1024, 4) == nullptr);
    CHECK(a.error == Dflash2AllocError::AddressRangeOverlapKept);
    CHECK(a.records[2].state == Dflash2AllocRecordState::Orphan);
    CHECK(dflash2_alloc_adapter_orphan_count(a) == 1);
    f.free_all_live();
}

// A plan with thirteen draft entries and the borrowed tap ring, so the records the two
// halves of an address-reuse case touch have distinct numbers and neither is next to the
// other in the table.
Dflash2BufferPlan thirteen_entry_plan() {
    Dflash2BufferPlan p;
    for (int i = 0; i < 13; ++i) {
        p.entries.push_back(entry("h" + std::to_string(i), Dflash2BufferCategory::DraftScratch,
                                  Dflash2BufferOwnership::DraftDevice, 256, kDeviceAlignment));
    }
    p.entries.push_back(entry("taps_buf", Dflash2BufferCategory::TapCapture,
                              Dflash2BufferOwnership::TargetTapRing, 8192, kDeviceAlignment));
    p.draft_owned_device_bytes = 13 * 256;
    p.draft_owned_host_bytes = 0;
    p.target_borrowed_bytes = 8192;
    p.total_bytes = p.draft_owned_device_bytes + p.target_borrowed_bytes;
    p.max_tap_rows = 4096;
    return p;
}

// An allocator hands the same address back after a free, and two different records end up
// holding it: record 9 released there, record 12 parked there. The parked record is the one
// fact nobody has accounted for, so offering that pointer again must not be answered as
// "already freed" by record 9's memory of it.
void test_parked_pointer_outranks_released_across_records() {
    FakeRuntime f;
    std::vector<void*> streams{reinterpret_cast<void*>(0x10)};
    Dflash2AllocAdapter a;
    CHECK(init_adapter(a, thirteen_entry_plan(), f, streams));
    CHECK(a.records.size() == 13);

    // Every allocation in this stage is handed an address the stage chooses, so the reuse is
    // the thing under test and not whatever the C allocator happened to do.
    auto addr = [](int i) {
        return reinterpret_cast<void*>(static_cast<uintptr_t>(0x10000000) +
                                       static_cast<uintptr_t>(i) * 0x1000);
    };
    for (int i = 0; i < 9; ++i) {
        f.reuse_addr = addr(i);
        CHECK(dflash2_alloc_adapter_acquire(&a, 256, kDeviceAlignment) != nullptr);
        CHECK(a.records[static_cast<size_t>(i)].host_ptr == addr(i));
    }
    CHECK(a.records[9].state == Dflash2AllocRecordState::Pending);
    f.reuse_addr = addr(9);
    CHECK(dflash2_alloc_adapter_acquire(&a, 256, kDeviceAlignment) != nullptr);
    void* shared = a.records[9].host_ptr;
    CHECK(shared == addr(9));
    CHECK(dflash2_alloc_adapter_release(&a, shared, 256) == Dflash2FreeOutcome::Freed);
    CHECK(a.records[9].state == Dflash2AllocRecordState::Released);
    CHECK(a.records[9].host_ptr == nullptr);
    CHECK(a.records[9].last_released_ptr == shared);

    // Records 10, 11 and 12; the last of them is handed the address record 9 just gave back.
    f.reuse_addr = addr(10);
    CHECK(dflash2_alloc_adapter_acquire(&a, 256, kDeviceAlignment) != nullptr);
    f.reuse_addr = addr(11);
    CHECK(dflash2_alloc_adapter_acquire(&a, 256, kDeviceAlignment) != nullptr);
    f.reuse_addr = shared;
    CHECK(dflash2_alloc_adapter_acquire(&a, 256, kDeviceAlignment) != nullptr);
    CHECK(a.records[12].host_ptr == shared);
    CHECK(a.records[12].state == Dflash2AllocRecordState::Live);

    // Record 12's free is not established, so it is parked at that address.
    f.unknown_free.insert(shared);
    CHECK(dflash2_alloc_adapter_release(&a, shared, 256) == Dflash2FreeOutcome::Unknown);
    CHECK(a.records[12].state == Dflash2AllocRecordState::Unresolved);
    CHECK(a.records[12].host_ptr == shared);
    CHECK(a.records[9].state == Dflash2AllocRecordState::Released);

    // Now the same pointer is offered again. Record 9 would happily report it as already
    // freed; the parked record 12 outranks it, so nothing is freed and nothing is retried.
    const size_t frees_before = f.free_log.size();
    CHECK(dflash2_alloc_adapter_release(&a, shared, 256) == Dflash2FreeOutcome::Unknown);
    CHECK(a.error == Dflash2AllocError::RecordNotLive);
    CHECK(f.free_log.size() == frees_before);
    CHECK(a.records[9].state == Dflash2AllocRecordState::Released);
    CHECK(a.records[12].state == Dflash2AllocRecordState::Unresolved);
    CHECK(dflash2_alloc_adapter_unresolved_count(a) == 1);
    CHECK(dflash2_alloc_adapter_live_count(a) == 11);
    f.free_all_live();
}

// The remembered pointer belongs to the pass that freed it. Once the pass is over it is
// dropped, so a pointer from an earlier pass cannot answer for itself later.
void test_stale_released_identity_is_dropped_between_passes() {
    FakeRuntime f;
    std::vector<void*> streams{reinterpret_cast<void*>(0x10)};
    Dflash2AllocAdapter a;
    CHECK(init_adapter(a, mixed_trap_plan(), f, streams));
    CHECK(dflash2_alloc_adapter_acquire(&a, 4096, kDeviceAlignment) != nullptr);
    void* first = a.records[0].host_ptr;
    CHECK(dflash2_alloc_adapter_release(&a, first, 4096) == Dflash2FreeOutcome::Freed);
    CHECK(a.records[0].last_released_ptr == first);
    // Inside the same pass the pointer is still spoken for, and that answer costs no call.
    const size_t frees_before = f.free_log.size();
    CHECK(dflash2_alloc_adapter_release(&a, first, 4096) == Dflash2FreeOutcome::Freed);
    CHECK(f.free_log.size() == frees_before);

    // A refused acquire still starts the new pass, because nothing is bound any more. The
    // released record becomes available storage and forgets the old pointer.
    CHECK(dflash2_alloc_adapter_acquire(&a, 4096, kDeviceAlignment + 256) == nullptr);
    CHECK(a.error == Dflash2AllocError::EntryMismatch);
    CHECK(a.records[0].state == Dflash2AllocRecordState::Pending);
    CHECK(a.records[0].host_ptr == nullptr);
    CHECK(a.records[0].last_released_ptr == nullptr);
    CHECK(f.free_log.size() == frees_before);

    // So the old pointer is no longer spoken for by anyone.
    CHECK(dflash2_alloc_adapter_release(&a, first, 4096) == Dflash2FreeOutcome::Unknown);
    CHECK(a.error == Dflash2AllocError::PointerNotTracked);
    CHECK(f.free_log.size() == frees_before);

    // And the entry is genuinely reusable: the allocator may hand the same address back and
    // the new record is freed through its own record, once.
    f.reuse_addr = first;
    CHECK(dflash2_alloc_adapter_acquire(&a, 4096, kDeviceAlignment) != nullptr);
    CHECK(a.records[0].host_ptr == first);
    CHECK(a.records[0].state == Dflash2AllocRecordState::Live);
    CHECK(dflash2_alloc_adapter_release(&a, first, 4096) == Dflash2FreeOutcome::Freed);
    CHECK(a.records[0].state == Dflash2AllocRecordState::Released);
    CHECK(f.free_log.size() == frees_before + 1);
    CHECK(f.free_log.back() == first);
    f.free_all_live();
}

// Every live record must be usable by the draft: a device-visible pointer that exists, that
// is the allocation for a device entry and the runtime's alias for a mapped one, and no two
// live device-visible extents may overlap.
void test_every_live_record_carries_a_device_alias() {
    FakeRuntime f;
    std::vector<void*> streams{reinterpret_cast<void*>(0x10)};
    Dflash2AllocAdapter a;
    CHECK(init_adapter(a, mixed_trap_plan(), f, streams));
    const uint64_t sizes[] = {4096, 2048, 1024, 512};
    const uint64_t aligns[] = {kDeviceAlignment, kDeviceAlignment, 4, 4};
    for (int i = 0; i < 4; ++i) {
        CHECK(dflash2_alloc_adapter_acquire(&a, sizes[i], aligns[i]) != nullptr);
    }
    CHECK(dflash2_alloc_adapter_live_count(a) == 4);
    size_t mapped = 0;
    for (const Dflash2AllocRecord& r : a.records) {
        CHECK(r.state == Dflash2AllocRecordState::Live);
        CHECK(r.host_ptr != nullptr);
        CHECK(r.device_ptr != nullptr);
        if (r.kind == Dflash2AllocKind::Device) {
            CHECK(r.device_ptr == r.host_ptr);
        } else {
            ++mapped;
            CHECK(r.device_ptr != r.host_ptr);
            CHECK(r.device_ptr == static_cast<char*>(r.host_ptr) + kAliasOffset);
        }
    }
    CHECK(mapped == 2);
    CHECK(f.alias_calls == static_cast<int>(mapped));

    // The overlap guard's postcondition, checked on what it accepted: every pair of live
    // device-visible extents is disjoint.
    for (size_t i = 0; i < a.records.size(); ++i) {
        for (size_t j = i + 1; j < a.records.size(); ++j) {
            const uintptr_t si = reinterpret_cast<uintptr_t>(a.records[i].device_ptr);
            const uintptr_t sj = reinterpret_cast<uintptr_t>(a.records[j].device_ptr);
            CHECK(!dflash2_buffer_detail::ranges_overlap(si, a.records[i].bytes, sj,
                                                         a.records[j].bytes));
        }
    }
    // A released record carries no device pointer, so nothing can be freed through it twice.
    CHECK(dflash2_alloc_adapter_release(&a, a.records[1].host_ptr, 2048) ==
          Dflash2FreeOutcome::Freed);
    CHECK(a.records[1].device_ptr == nullptr);
    CHECK(a.records[1].host_ptr == nullptr);
    f.free_all_live();
}

// The owner counts what it holds, and only an established free takes bytes out of that
// count. The adapter cannot make the owner drop a parked slot without one, and it cannot
// take one out itself.
void test_owner_cannot_silently_unbind_a_parked_allocation() {
    FakeRuntime f;
    std::vector<void*> streams{reinterpret_cast<void*>(0x100)};
    Dflash2AllocAdapter a;
    Dflash2BufferPlan plan;
    CHECK(make_plan(plan));
    CHECK(init_adapter(a, plan, f, streams));
    Dflash2BufferOwner owner;
    std::string err;
    CHECK(dflash2_owner_init(owner, capturing_facts(), plan, dflash2_alloc_adapter_hooks(a), err));
    CHECK(dflash2_owner_acquire(owner, err));
    uint64_t all_bytes = 0;
    for (const Dflash2BufferSlot& slot : owner.slots) {
        if (slot.state == Dflash2BufferState::Owned) all_bytes += slot.bytes;
    }
    CHECK(owner.owned_bytes == all_bytes);
    CHECK(dflash2_alloc_adapter_live_bytes(a) == owner.owned_bytes);
    CHECK(owner.unresolved_bytes == 0);
    size_t owned_slots = 0;
    for (const Dflash2BufferSlot& slot : owner.slots) {
        if (slot.state == Dflash2BufferState::Owned) ++owned_slots;
    }
    CHECK(owned_slots == a.records.size());
    for (const Dflash2AllocRecord& r : a.records) {
        bool found = false;
        for (const Dflash2BufferSlot& slot : owner.slots) {
            if (slot.state == Dflash2BufferState::Owned && slot.ptr == r.host_ptr) found = true;
        }
        CHECK(found);
    }

    // One free that is not established, in the middle of the reverse pass. The owner frees
    // everything it still owns (it does not stop at the failure) and keeps the parked slot
    // counted and bound.
    const size_t parked = 1;
    void* parked_ptr = a.records[parked].host_ptr;
    const uint64_t parked_bytes = a.records[parked].bytes;
    f.unknown_free.insert(parked_ptr);
    CHECK(!dflash2_owner_release(owner, err));
    uint64_t freed_bytes = 0;
    for (size_t i = 0; i < a.records.size(); ++i) {
        if (i == parked) continue;
        freed_bytes += a.records[i].bytes;
    }
    CHECK(all_bytes == freed_bytes + parked_bytes);
    // The owner counts what it holds, and the parked slot is still counted: owned_bytes
    // includes it and unresolved_bytes is the part of that count whose fate is unknown.
    CHECK(owner.owned_bytes == parked_bytes);
    CHECK(owner.unresolved_bytes == parked_bytes);
    CHECK(owner.owned_bytes - owner.unresolved_bytes == 0);
    // Every freed byte left the count through a record that reported the free.
    CHECK(freed_bytes + owner.unresolved_bytes == all_bytes);
    CHECK(owner.slots[parked].state == Dflash2BufferState::FreeUnresolved);
    CHECK(owner.slots[parked].ptr == parked_ptr);
    CHECK(owner.unresolved_frees.size() == 1);
    CHECK(dflash2_alloc_adapter_live_bytes(a) == 0);
    CHECK(dflash2_alloc_adapter_unresolved_bytes(a) == owner.unresolved_bytes);
    for (size_t i = 0; i < owner.slots.size(); ++i) {
        if (i == parked) continue;
        CHECK(owner.slots[i].state == Dflash2BufferState::Unbound ||
              owner.slots[i].state == Dflash2BufferState::Borrowed);
    }

    // Offering the parked pointer again frees nothing and unbinds nothing on either side.
    const size_t frees_before = f.free_log.size();
    CHECK(dflash2_alloc_adapter_release(&a, parked_ptr, parked_bytes) ==
          Dflash2FreeOutcome::Unknown);
    CHECK(f.free_log.size() == frees_before);
    CHECK(owner.slots[parked].state == Dflash2BufferState::FreeUnresolved);
    CHECK(owner.slots[parked].ptr == parked_ptr);
    CHECK(owner.owned_bytes == parked_bytes);
    CHECK(owner.unresolved_bytes == parked_bytes);
    CHECK(owner.unresolved_frees.size() == 1);
    // Neither layer will go on, so no slot can be dropped quietly later either.
    CHECK(!dflash2_owner_acquire(owner, err));
    CHECK(dflash2_alloc_adapter_acquire(&a, a.records[0].bytes, a.records[0].alignment) ==
          nullptr);
    CHECK(a.error == Dflash2AllocError::UnresolvedRetained);
    f.free_all_live();
}

// A free that reported NotFreed leaves the allocation in place, so its device-visible
// extent has to stay in the table. If it did not, a later allocation could be accepted
// inside a buffer that is still live.
void test_not_freed_keeps_a_usable_device_alias() {
    FakeRuntime f;
    std::vector<void*> streams{reinterpret_cast<void*>(0x10)};
    Dflash2AllocAdapter a;
    CHECK(init_adapter(a, mixed_trap_plan(), f, streams));
    CHECK(dflash2_alloc_adapter_acquire(&a, 4096, kDeviceAlignment) != nullptr);
    CHECK(dflash2_alloc_adapter_acquire(&a, 2048, kDeviceAlignment) != nullptr);
    void* host = a.records[1].host_ptr;
    void* alias = a.records[1].device_ptr;
    CHECK(alias != nullptr);
    CHECK(alias == static_cast<char*>(host) + kAliasOffset);

    f.notfreed_free.insert(host);
    CHECK(dflash2_alloc_adapter_release(&a, host, 2048) == Dflash2FreeOutcome::NotFreed);
    CHECK(a.error == Dflash2AllocError::FreeNotEstablished);
    CHECK(a.records[1].state == Dflash2AllocRecordState::Live);
    CHECK(a.records[1].host_ptr == host);
    // The still-held buffer keeps its device-visible pointer and its byte count.
    CHECK(a.records[1].device_ptr == alias);
    CHECK(a.records[1].bytes == 2048);
    CHECK(dflash2_alloc_adapter_live_bytes(a) == 4096 + 2048);

    // And it is still part of the overlap comparison: an alias landing inside it is refused.
    f.alias_once_value = alias;
    CHECK(dflash2_alloc_adapter_acquire(&a, 1024, 4) == nullptr);
    CHECK(a.error == Dflash2AllocError::AddressRangeOverlap);
    CHECK(a.records[2].state == Dflash2AllocRecordState::Pending);
    CHECK(a.records[1].device_ptr == alias);
    CHECK(a.records[1].state == Dflash2AllocRecordState::Live);
    // Exactly at the end of that range is not an overlap.
    f.alias_once_value = static_cast<char*>(alias) + 2048;
    CHECK(dflash2_alloc_adapter_acquire(&a, 1024, 4) != nullptr);
    CHECK(a.records[2].state == Dflash2AllocRecordState::Live);
    CHECK(a.records[2].device_ptr == static_cast<char*>(alias) + 2048);

    // The retry still frees the held allocation exactly once.
    f.notfreed_free.clear();
    CHECK(dflash2_alloc_adapter_release(&a, host, 2048) == Dflash2FreeOutcome::Freed);
    CHECK(a.records[1].state == Dflash2AllocRecordState::Released);
    f.free_all_live();
}

// A mapped-pointer call that reports success and produces no pointer has not established an
// alias, so the allocation is not usable and must not become live.
void test_alias_success_with_a_null_pointer_is_refused() {
    FakeRuntime f;
    std::vector<void*> streams{reinterpret_cast<void*>(0x10)};
    Dflash2AllocAdapter a;
    CHECK(init_adapter(a, mixed_trap_plan(), f, streams));
    CHECK(dflash2_alloc_adapter_acquire(&a, 4096, kDeviceAlignment) != nullptr);
    f.alias_null_once = true;
    CHECK(dflash2_alloc_adapter_acquire(&a, 2048, kDeviceAlignment) == nullptr);
    CHECK(a.error == Dflash2AllocError::AliasLookupFailed);
    CHECK(a.records[1].state == Dflash2AllocRecordState::Pending);
    CHECK(a.records[1].host_ptr == nullptr);
    CHECK(a.records[1].device_ptr == nullptr);
    // Nothing live carries a null device pointer, and the block was freed again.
    for (const Dflash2AllocRecord& r : a.records) {
        if (r.state != Dflash2AllocRecordState::Live) continue;
        CHECK(r.device_ptr != nullptr);
    }
    CHECK(f.live_count() == 1);
    CHECK(dflash2_alloc_adapter_orphan_count(a) == 0);
    // The same when the cleanup cannot be established: the record is parked, never live.
    f.alias_null_once = true;
    f.free_unknown_once = true;
    CHECK(dflash2_alloc_adapter_acquire(&a, 2048, kDeviceAlignment) == nullptr);
    CHECK(a.error == Dflash2AllocError::AliasLookupFailedKept);
    CHECK(a.records[1].state == Dflash2AllocRecordState::Orphan);
    CHECK(a.records[1].device_ptr == nullptr);
    CHECK(dflash2_alloc_adapter_orphan_count(a) == 1);
    f.free_all_live();
}

// One pointer claimed by two live records is a bookkeeping break. It is refused, it stays
// refused, and neither allocation is freed on a guess.
void test_ambiguous_pointer_is_refused_until_the_table_is_sound() {
    FakeRuntime f;
    std::vector<void*> streams{reinterpret_cast<void*>(0x10)};
    Dflash2AllocAdapter a;
    CHECK(init_adapter(a, mixed_trap_plan(), f, streams));
    CHECK(dflash2_alloc_adapter_acquire(&a, 4096, kDeviceAlignment) != nullptr);
    CHECK(dflash2_alloc_adapter_acquire(&a, 2048, kDeviceAlignment) != nullptr);
    void* shared = a.records[0].host_ptr;
    CHECK(shared != a.records[1].host_ptr);
    // Two live claimants, which no correct sequence can produce.
    a.records[1].host_ptr = shared;
    const size_t frees_before = f.free_log.size();
    for (int attempt = 0; attempt < 3; ++attempt) {
        CHECK(dflash2_alloc_adapter_release(&a, shared, 4096) == Dflash2FreeOutcome::Unknown);
        CHECK(a.error == Dflash2AllocError::AmbiguousPointer);
    }
    CHECK(f.free_log.size() == frees_before);
    CHECK(a.records[0].state == Dflash2AllocRecordState::Live);
    CHECK(a.records[1].state == Dflash2AllocRecordState::Live);
    CHECK(dflash2_alloc_adapter_live_count(a) == 2);
    CHECK(dflash2_alloc_adapter_unresolved_count(a) == 0);
    CHECK(dflash2_alloc_adapter_orphan_count(a) == 0);
    // The ambiguity does not stop unrelated work, and it never becomes a free.
    CHECK(dflash2_alloc_adapter_acquire(&a, 1024, 4) != nullptr);
    CHECK(a.records[2].state == Dflash2AllocRecordState::Live);
    CHECK(f.free_log.size() == frees_before);
    a.records[1].host_ptr = nullptr;
    f.free_all_live();
}

// The owner has a resolver of its own. Using it to declare a fate the runtime never
// established is a misuse, and the adapter must not be moved by it: its record stays parked,
// it keeps refusing to allocate, and no free comes out of it.
void test_owner_resolver_misuse_does_not_move_the_adapter() {
    for (int scenario = 0; scenario < 2; ++scenario) {
        FakeRuntime f;
        std::vector<void*> streams{reinterpret_cast<void*>(0x100)};
        Dflash2AllocAdapter a;
        Dflash2BufferPlan plan;
        CHECK(make_plan(plan));
        CHECK(init_adapter(a, plan, f, streams));
        Dflash2BufferOwner owner;
        std::string err;
        CHECK(dflash2_owner_init(owner, capturing_facts(), plan,
                                 dflash2_alloc_adapter_hooks(a), err));
        CHECK(dflash2_owner_acquire(owner, err));
        const size_t victim = 1;
        void* ptr = a.records[victim].host_ptr;
        f.unknown_free.insert(ptr);
        CHECK(!dflash2_owner_release(owner, err));
        CHECK(a.records[victim].state == Dflash2AllocRecordState::Unresolved);
        const uint64_t parked_bytes = a.records[victim].bytes;
        CHECK(dflash2_alloc_adapter_unresolved_bytes(a) == parked_bytes);
        CHECK(owner.unresolved_bytes == parked_bytes);
        const size_t frees_before = f.free_log.size();
        const int allocs_before = f.alloc_calls;

        // The misuse: the owner is told a fate the runtime never reported.
        const Dflash2FreeOutcome invented =
            scenario == 0 ? Dflash2FreeOutcome::Freed : Dflash2FreeOutcome::NotFreed;
        CHECK(dflash2_owner_resolve_unresolved(owner, victim, invented, err));

        // Whatever the owner now believes, the adapter is unmoved.
        CHECK(a.records[victim].state == Dflash2AllocRecordState::Unresolved);
        CHECK(a.records[victim].host_ptr == ptr);
        CHECK(dflash2_alloc_adapter_unresolved_count(a) == 1);
        CHECK(dflash2_alloc_adapter_unresolved_bytes(a) == parked_bytes);
        CHECK(dflash2_alloc_adapter_holds_records(a));
        CHECK(dflash2_alloc_adapter_acquire(&a, a.records[0].bytes, a.records[0].alignment) ==
              nullptr);
        CHECK(a.error == Dflash2AllocError::UnresolvedRetained);
        CHECK(f.alloc_calls == allocs_before);
        // Offering the parked pointer to the adapter frees nothing, whatever the owner says.
        CHECK(dflash2_alloc_adapter_release(&a, ptr, parked_bytes) ==
              Dflash2FreeOutcome::Unknown);
        CHECK(a.error == Dflash2AllocError::RecordNotLive);
        CHECK(f.free_log.size() == frees_before);
        CHECK(a.records[victim].state == Dflash2AllocRecordState::Unresolved);

        if (invented == Dflash2FreeOutcome::NotFreed) {
            // The owner re-arms its slot and retries. The hook answers Unknown because the
            // record is parked, so the retry fails and the slot is parked again: the misuse
            // cannot turn into a free.
            CHECK(!dflash2_owner_retry_pending_frees(owner, err));
            CHECK(f.free_log.size() == frees_before);
            CHECK(a.records[victim].state == Dflash2AllocRecordState::Unresolved);
            CHECK(dflash2_alloc_adapter_unresolved_count(a) == 1);
        }
        f.free_all_live();
    }
}

// The release hook frees and reports; it never synchronizes. An owner-driven release calls
// sync first, and a caller that releases directly carries that obligation itself.
void test_release_hook_does_not_synchronize() {
    FakeRuntime f;
    std::vector<void*> streams{reinterpret_cast<void*>(0x10), reinterpret_cast<void*>(0x20)};
    Dflash2AllocAdapter a;
    CHECK(init_adapter(a, mixed_trap_plan(), f, streams));
    CHECK(dflash2_alloc_adapter_acquire(&a, 4096, kDeviceAlignment) != nullptr);
    CHECK(f.sync_log.empty());
    CHECK(dflash2_alloc_adapter_release(&a, a.records[0].host_ptr, 4096) ==
          Dflash2FreeOutcome::Freed);
    CHECK(f.sync_log.empty());
    CHECK(dflash2_alloc_adapter_synchronize(&a));
    CHECK(f.sync_log.size() == 2);
    f.free_all_live();

    // Through the owner the barrier comes first, and a failed barrier frees nothing.
    FakeRuntime g;
    Dflash2AllocAdapter b;
    Dflash2BufferPlan plan;
    CHECK(make_plan(plan));
    CHECK(init_adapter(b, plan, g, streams));
    Dflash2BufferOwner owner;
    std::string err;
    CHECK(dflash2_owner_init(owner, capturing_facts(), plan, dflash2_alloc_adapter_hooks(b), err));
    CHECK(dflash2_owner_acquire(owner, err));
    const size_t syncs_before = g.sync_log.size();
    g.sync_fail_stream = streams[1];
    CHECK(!dflash2_owner_release(owner, err));
    CHECK(g.free_log.empty());
    // The owner's barrier visits every declared stream and stops at the first failure.
    CHECK(g.sync_log.size() == syncs_before + 2);
    CHECK(g.sync_log[g.sync_log.size() - 2] == streams[0]);
    CHECK(g.sync_log[g.sync_log.size() - 1] == streams[1]);
    g.sync_fail_stream = nullptr;
    g.free_all_live();
}

// A refused init writes nothing, so it cannot erase the record of what the adapter holds or
// the diagnostics of the last failure.
void test_refused_init_preserves_the_adapter() {
    FakeRuntime f;
    std::vector<void*> streams{reinterpret_cast<void*>(0x10)};
    std::string err;
    Dflash2AllocAdapter fresh;
    CHECK(!dflash2_alloc_adapter_init(fresh, mixed_trap_plan(), f.ops(), 0, nullptr, 0, err));
    CHECK(!err.empty());
    CHECK(fresh.records.empty());
    CHECK(fresh.streams.empty());
    CHECK(fresh.error == Dflash2AllocError::None);
    CHECK(fresh.ops.alloc_device == nullptr);

    Dflash2AllocAdapter a;
    CHECK(init_adapter(a, mixed_trap_plan(), f, streams));
    CHECK(dflash2_alloc_adapter_acquire(&a, 4096, kDeviceAlignment) != nullptr);
    const size_t records = a.records.size();
    void* first = a.records[0].host_ptr;
    const Dflash2AllocOps ops = a.ops;
    // A diagnostic from the last failure, so the refusal has something to preserve.
    CHECK(dflash2_alloc_adapter_release(&a, reinterpret_cast<void*>(0xdead), 4096) ==
          Dflash2FreeOutcome::Unknown);
    CHECK(a.error == Dflash2AllocError::PointerNotTracked);
    // A refused re-init reports why, and leaves the live state and the last diagnostic alone.
    CHECK(!dflash2_alloc_adapter_init(a, mixed_trap_plan(), f.ops(), 0, streams.data(),
                                      streams.size(), err));
    CHECK(err.find("still holds allocations") != std::string::npos);
    CHECK(a.records.size() == records);
    CHECK(a.records[0].host_ptr == first);
    CHECK(a.records[0].state == Dflash2AllocRecordState::Live);
    CHECK(a.error == Dflash2AllocError::PointerNotTracked);
    CHECK(a.error_runtime_code == 0);
    CHECK(a.ops.alloc_device == ops.alloc_device);
    CHECK(a.streams.size() == 1);
    f.free_all_live();
}

// ---------------------------------------------------------------------------
// T1-T5: coherent mapped flags, fallback reporting, error-state policy, one shared
// implementation, and the split between the host seam and the device runtime branch.
// ---------------------------------------------------------------------------

// Drives the shared mapped-allocation policy through its seam. The pointer is only ever
// compared against null, so a fixed non-null value is enough.
struct MappedAllocSpy {
    int calls = 0;
    int fail_at = -1;
    uint64_t last_bytes = 0;
    uint32_t flags[4] = {0, 0, 0, 0};

    static void* fn(void* ctx, uint64_t bytes, uint32_t flags, int64_t* runtime_code) {
        MappedAllocSpy& s = *static_cast<MappedAllocSpy*>(ctx);
        ++s.calls;
        if (s.calls < 4) s.flags[s.calls - 1] = flags;
        s.last_bytes = bytes;
        if (runtime_code != nullptr) *runtime_code = (s.calls == s.fail_at) ? 2 : 0;
        if (s.calls == s.fail_at) return nullptr;
        return MappedAllocSpy::marker();
    }

    static void* marker() noexcept {
        static int here = 0;
        return &here;
    }
};

void test_mapped_flag_selection_follows_the_build() {
    using namespace dflash2_host_mapped;
    // The mapped bit is always asked for, and coherent is asked for exactly when this build
    // can name coherent memory. A CUDA-only build names none, so it never asks.
    const uint32_t plain = host_mapped_flags(false);
    CHECK(is_coherent(plain) == false);
    CHECK((plain & flag_mapped) != 0u);
    if (coherent_available) {
        const uint32_t coherent = host_mapped_flags(true);
        CHECK(is_coherent(coherent));
        CHECK((coherent & flag_mapped) != 0u);
        // The build default is the coherent request, because the build can make it.
        CHECK(host_mapped_flags() == host_mapped_flags(true));
        CHECK(is_coherent(host_mapped_flags()));
    } else {
        // Nothing to fall back from: the default request is the plain one, and a caller asking
        // for coherence is still only promised the mapped bit, never a coherent claim.
        CHECK(host_mapped_flags() == host_mapped_flags(false));
        CHECK(is_coherent(host_mapped_flags()) == false);
    }
    // Coherence a build cannot express is never produced, whatever the caller asks for: the
    // two-argument builder drops the coherent bit when the build cannot honour it.
    CHECK(host_mapped_flags(true, false) == flag_mapped);
    CHECK(is_coherent(host_mapped_flags(true, false)) == false);
    CHECK(host_mapped_flags(false, true) == flag_mapped);
    CHECK(is_coherent(host_mapped_flags(false, true)) == false);
    CHECK(host_mapped_flags(true, true) == (flag_mapped | flag_coherent));
    CHECK(is_coherent(host_mapped_flags(true, true)));
    // The retry after a failed coherent request asks for plain mapped memory and nothing else.
    CHECK(fallback_flags() == flag_mapped);
    CHECK(is_coherent(fallback_flags()) == false);

    const Capability cap;
    CHECK(cap.mapped);
    CHECK(cap.coherent_available == coherent_available);
    CHECK(cap.request_flags == host_mapped_flags());
    CHECK(cap.fallback_flags == fallback_flags());
    CHECK(is_coherent(cap.request_flags) == coherent_available);
}

// The retry is allocation resilience, and it is reported as such: a buffer that came from the
// plain fallback is never claimed to be coherent.
void test_mapped_allocation_fallback_is_reported() {
    using namespace dflash2_host_mapped;

    // A coherent request that succeeds: one call, and the answer is coherent.
    {
        MappedAllocSpy s;
        const Outcome o = allocate(&MappedAllocSpy::fn, &s, 4096, host_mapped_flags(true, true));
        CHECK(o.host_ptr != nullptr);
        CHECK(o.attempts == 1);
        CHECK(s.calls == 1);
        CHECK(s.last_bytes == 4096);
        CHECK(o.coherent_requested);
        CHECK(o.coherent_established);
        CHECK(o.flags == host_mapped_flags(true, true));
        if (s.calls == 1) CHECK(s.flags[0] == host_mapped_flags(true, true));
    }
    // A coherent request that fails: exactly one plain retry, and the answer is not coherent.
    {
        MappedAllocSpy s;
        s.fail_at = 1;
        const Outcome o = allocate(&MappedAllocSpy::fn, &s, 2048, host_mapped_flags(true, true));
        CHECK(o.host_ptr != nullptr);
        CHECK(o.attempts == 2);
        CHECK(s.calls == 2);
        CHECK(!o.coherent_established);
        CHECK(o.coherent_requested);
        CHECK(o.flags == fallback_flags());
        if (s.calls == 2) {
            CHECK(s.flags[0] == host_mapped_flags(true, true));
            CHECK(s.flags[1] == fallback_flags());
            CHECK(!is_coherent(s.flags[1]));
        }
    }
    // Both attempts fail: nothing is held, the count says two calls were made, and no
    // coherence is claimed for an allocation that does not exist.
    {
        struct TwoFails {
            int calls = 0;
            static void* fn(void* ctx, uint64_t, uint32_t, int64_t* runtime_code) {
                TwoFails& f = *static_cast<TwoFails*>(ctx);
                ++f.calls;
                if (runtime_code != nullptr) *runtime_code = 3;
                return nullptr;
            }
        } two;
        const Outcome o = allocate(&TwoFails::fn, &two, 512, host_mapped_flags(true, true));
        CHECK(o.host_ptr == nullptr);
        CHECK(o.attempts == 2);
        CHECK(two.calls == 2);
        CHECK(!o.coherent_established);
        CHECK(o.runtime_code == 3);
    }
    // Without a coherent request there is no retry: one call, and its failure is final.
    {
        MappedAllocSpy s;
        s.fail_at = 1;
        const Outcome o = allocate(&MappedAllocSpy::fn, &s, 1024, host_mapped_flags(false));
        CHECK(o.host_ptr == nullptr);
        CHECK(o.attempts == 1);
        CHECK(s.calls == 1);
        CHECK(!o.coherent_requested);
        CHECK(!o.coherent_established);
        CHECK(o.flags == host_mapped_flags(false));
    }
    // The build-default entry point uses this build's capability, never more.
    {
        MappedAllocSpy s;
        const Outcome o = allocate(&MappedAllocSpy::fn, &s, 64);
        CHECK(o.host_ptr != nullptr);
        CHECK(o.coherent_requested == coherent_available);
        CHECK(o.coherent_established == coherent_available);
        CHECK(o.flags == host_mapped_flags());
        CHECK(o.attempts == 1);
    }
    // A request for coherence that the build cannot express is not silently upgraded: the
    // plain request is made, once, and nothing coherent is claimed.
    {
        MappedAllocSpy s;
        const Outcome o = allocate(&MappedAllocSpy::fn, &s, 64, host_mapped_flags(true, false));
        CHECK(o.host_ptr != nullptr);
        CHECK(!o.coherent_requested);
        CHECK(!o.coherent_established);
        CHECK(o.flags == flag_mapped);
        CHECK(s.calls == 1);
        CHECK(o.attempts == 1);
    }
    // No call at all: reported, and nothing is claimed.
    {
        const Outcome o = allocate(nullptr, nullptr, 64, host_mapped_flags(true, true));
        CHECK(o.host_ptr == nullptr);
        CHECK(o.attempts == 0);
        CHECK(!o.coherent_established);
        CHECK(o.runtime_code != 0);
    }
}

// The free outcome policy is one rule with four cases, and no case clears the runtime's sticky
// error state because the policy has nothing to clear it with.
void test_free_outcome_policy_is_the_documented_one() {
    int here = 0;
    void* p = &here;
    CHECK(dflash2_free_policy::from_result(p, true) == Dflash2FreeOutcome::Freed);
    CHECK(dflash2_free_policy::from_result(p, false) == Dflash2FreeOutcome::Unknown);
    // A null pointer is the one case where no free call is made, so it is NotFreed whatever the
    // runtime result says. The runtime frees answer NotFreed for it, and the adapter hook
    // answers Unknown with NullPointer because it tracks no such allocation.
    CHECK(dflash2_free_policy::from_result(nullptr, true) == Dflash2FreeOutcome::NotFreed);
    CHECK(dflash2_free_policy::from_result(nullptr, false) == Dflash2FreeOutcome::NotFreed);

    // The same rule through the adapter: a failed free is Unknown and parks the record, an
    // offered null is Unknown and allocates and frees nothing, and neither retries.
    FakeRuntime f;
    std::vector<void*> streams{reinterpret_cast<void*>(0x10)};
    Dflash2AllocAdapter a;
    CHECK(init_adapter(a, mixed_trap_plan(), f, streams));
    CHECK(dflash2_alloc_adapter_acquire(&a, 4096, kDeviceAlignment) != nullptr);
    void* ptr = a.records[0].host_ptr;
    const size_t frees_before = f.free_log.size();
    CHECK(dflash2_alloc_adapter_release(&a, nullptr, 4096) == Dflash2FreeOutcome::Unknown);
    CHECK(a.error == Dflash2AllocError::NullPointer);
    CHECK(f.free_log.size() == frees_before);
    CHECK(a.records[0].state == Dflash2AllocRecordState::Live);
    f.unknown_free.insert(ptr);
    CHECK(dflash2_alloc_adapter_release(&a, ptr, 4096) == Dflash2FreeOutcome::Unknown);
    CHECK(a.error == Dflash2AllocError::FreeOutcomeUnknown);
    CHECK(a.records[0].state == Dflash2AllocRecordState::Unresolved);
    f.free_all_live();
}

// One implementation of each policy, and an ops table whose existing fields and positional
// initialisers are untouched. The engine's seven-function builder is still its own for now; the
// adapter carries no second, dead copy of it.
void test_one_shared_implementation_and_an_unchanged_seam() {
    using namespace dflash2_host_mapped;
    // The flag builder is the only place a mapped request is composed: every arity agrees,
    // and the one-argument form never promises more than this build can express.
    CHECK(host_mapped_flags() == host_mapped_flags(coherent_available));
    CHECK(host_mapped_flags(true) ==
          host_mapped_flags(true, coherent_available));
    CHECK(host_mapped_flags(false) == flag_mapped);
    CHECK(host_mapped_flags(true, true) == (flag_mapped | flag_coherent));
    CHECK(host_mapped_flags(true, false) == flag_mapped);

    // The ops table keeps every original field, in order, with null defaults, and its
    // positional initialiser for the original fields still compiles and lands where it did.
    const Dflash2AllocOps empty;
    CHECK(empty.alloc_device == nullptr);
    CHECK(empty.alloc_host_mapped == nullptr);
    CHECK(empty.mapped_device_ptr == nullptr);
    CHECK(empty.free_device == nullptr);
    CHECK(empty.free_host == nullptr);
    CHECK(empty.sync_stream == nullptr);
    CHECK(empty.current_device == nullptr);
    CHECK(empty.ctx == nullptr);
    CHECK(empty.host_mapped_coherent == nullptr);

    void* const ctx_token = MappedAllocSpy::marker();
    Dflash2AllocOps positional{&FakeRuntime::alloc_device,
                               &FakeRuntime::alloc_host_mapped,
                               &FakeRuntime::mapped_device_ptr,
                               &FakeRuntime::free_device,
                               &FakeRuntime::free_host,
                               &FakeRuntime::sync_stream,
                               &FakeRuntime::current_device,
                               ctx_token};
    // Every original field landed in its own slot, which is what "source compatible" means
    // for a positional initialiser: the order did not move.
    CHECK(positional.alloc_device == &FakeRuntime::alloc_device);
    CHECK(positional.alloc_host_mapped == &FakeRuntime::alloc_host_mapped);
    CHECK(positional.mapped_device_ptr == &FakeRuntime::mapped_device_ptr);
    CHECK(positional.free_device == &FakeRuntime::free_device);
    CHECK(positional.free_host == &FakeRuntime::free_host);
    CHECK(positional.sync_stream == &FakeRuntime::sync_stream);
    CHECK(positional.current_device == &FakeRuntime::current_device);
    CHECK(positional.ctx == ctx_token);
    CHECK(positional.host_mapped_coherent == nullptr);
    // The optional report is additive: a table without it stays usable, and the adapter
    // refuses nothing because of it.
    FakeRuntime f;
    positional.ctx = &f;
    std::vector<void*> streams{reinterpret_cast<void*>(0x10)};
    Dflash2AllocAdapter a;
    std::string err;
    CHECK(dflash2_alloc_adapter_init(a, mixed_trap_plan(), positional, 0, streams.data(),
                                     streams.size(), err));
    CHECK(dflash2_alloc_adapter_acquire(&a, 4096, kDeviceAlignment) != nullptr);
    f.free_all_live();

    // The mapped allocation the adapter makes goes through the table's mapped call and the
    // shared policy is what decides the flags underneath it, so there is one decision, not two.
    CHECK(f.alloc_log.size() == 1);
    CHECK(f.alloc_log[0] == Dflash2AllocKind::Device);
}

// The host build has no device header and no device runtime branch, and that is the split the
// header is written for: the seam, the flag policy and the free policy compile and run here,
// and the runtime branch is a separate translation unit checked by a device compiler (T5, in
// the evidence report: nvcc and ROCm 6.1 hipcc compile-only).
void test_host_build_carries_the_policy_without_the_runtime_branch() {
#if defined(STRATA_NC_DFLASH2_ALLOC_RUNTIME)
    CHECK(false); // a host-only build must not define the device runtime branch
#endif
#if defined(STRATA_NC_DFLASH2_HOST_MAPPED_COHERENT)
    // Only a device build that can name coherent memory defines this. CI's host build cannot.
    CHECK(dflash2_host_mapped::coherent_available);
#else
    CHECK(!dflash2_host_mapped::coherent_available);
#endif
    // The policy the host build runs is the same policy the device branch runs, so the flags it
    // asks for are the ones the run-time translation would turn into real bits.
    CHECK(dflash2_host_mapped::host_mapped_flags() ==
          dflash2_host_mapped::host_mapped_flags(dflash2_host_mapped::coherent_available,
                                                 dflash2_host_mapped::coherent_available));
    // A default-constructed table is the only table this build can build, and it is inert.
    const Dflash2AllocOps ops;
    CHECK(ops.ctx == nullptr);
    CHECK(ops.host_mapped_coherent == nullptr);
}

// A plan shaped like the real one: three mapped host entries and one device entry. This is what
// makes a single shared coherence flag wrong, because the three buffers are allocated
// separately and can disagree.
Dflash2BufferPlan three_mapped_plan() {
    Dflash2BufferPlan p;
    p.entries.push_back(entry("ids", Dflash2BufferCategory::HostState,
                              Dflash2BufferOwnership::DraftHostMapped, 4096, 4));
    p.entries.push_back(entry("seq", Dflash2BufferCategory::HostState,
                              Dflash2BufferOwnership::DraftHostMapped, 4096, 4));
    p.entries.push_back(entry("probs", Dflash2BufferCategory::HostState,
                              Dflash2BufferOwnership::DraftHostMapped, 4096, 4));
    p.entries.push_back(entry("scratch", Dflash2BufferCategory::DraftScratch,
                              Dflash2BufferOwnership::DraftDevice, 2048, kDeviceAlignment));
    p.entries.push_back(entry("taps_buf", Dflash2BufferCategory::TapCapture,
                              Dflash2BufferOwnership::TargetTapRing, 8192, kDeviceAlignment));
    p.draft_owned_device_bytes = 2048;
    p.draft_owned_host_bytes = 4096 * 3;
    p.target_borrowed_bytes = 8192;
    p.total_bytes = p.draft_owned_device_bytes + p.draft_owned_host_bytes + p.target_borrowed_bytes;
    p.max_tap_rows = 4096;
    return p;
}

// A fallback buffer cannot be hidden by a later coherent one. This is the bug a single
// "most recent allocation" flag had: the first buffer fell back to plain mapped memory, the
// second and third were coherent, and the shared flag said "coherent" for the plan.
void test_a_fallback_buffer_cannot_be_hidden_by_a_later_coherent_one() {
    FakeRuntime f;
    // ids falls back, seq and probs are coherent.
    f.coherent_answers = {false, true, true};
    std::vector<void*> streams{reinterpret_cast<void*>(0x10)};
    Dflash2AllocAdapter a;
    CHECK(init_adapter(a, three_mapped_plan(), f, streams));

    CHECK(dflash2_alloc_adapter_acquire(&a, 4096, 4) != nullptr); // ids
    CHECK(dflash2_alloc_adapter_acquire(&a, 4096, 4) != nullptr); // seq
    CHECK(dflash2_alloc_adapter_acquire(&a, 4096, 4) != nullptr); // probs
    CHECK(dflash2_alloc_adapter_acquire(&a, 2048, kDeviceAlignment) != nullptr); // scratch

    // Each buffer carries its own answer, and they are not the same answer.
    CHECK(dflash2_alloc_adapter_find(a, "ids") != nullptr);
    CHECK(!dflash2_alloc_adapter_record_coherent(*dflash2_alloc_adapter_find(a, "ids")));
    CHECK(dflash2_alloc_adapter_record_coherent(*dflash2_alloc_adapter_find(a, "seq")));
    CHECK(dflash2_alloc_adapter_record_coherent(*dflash2_alloc_adapter_find(a, "probs")));

    // The aggregate is false, and it stays false: the two later coherent buffers do not mask the
    // first one. This is the assertion the old shared flag failed.
    CHECK(!dflash2_alloc_adapter_all_mapped_coherent(a));
    CHECK(dflash2_alloc_adapter_mapped_not_coherent_count(a) == 1);

    // A device record is not mapped memory, so it never makes the aggregate false on its own.
    CHECK(!dflash2_alloc_adapter_record_coherent(*dflash2_alloc_adapter_find(a, "scratch")));
    f.free_all_live();
}

// The mirror image, so "always false" cannot pass the test above: all three coherent means the
// aggregate is true.
void test_all_coherent_mapped_buffers_aggregate_true() {
    FakeRuntime f;
    f.coherent_answers = {true, true, true};
    std::vector<void*> streams{reinterpret_cast<void*>(0x10)};
    Dflash2AllocAdapter a;
    CHECK(init_adapter(a, three_mapped_plan(), f, streams));
    CHECK(dflash2_alloc_adapter_acquire(&a, 4096, 4) != nullptr);
    CHECK(dflash2_alloc_adapter_acquire(&a, 4096, 4) != nullptr);
    CHECK(dflash2_alloc_adapter_acquire(&a, 4096, 4) != nullptr);
    CHECK(dflash2_alloc_adapter_all_mapped_coherent(a));
    CHECK(dflash2_alloc_adapter_mapped_not_coherent_count(a) == 0);
    // Every mapped buffer was asked exactly once, in allocation order.
    CHECK(f.coherent_asked_for.size() == 3);
    f.free_all_live();
}

// A table without the optional report establishes nothing, so it must never be read as coherent.
void test_no_coherence_op_means_coherence_not_established() {
    FakeRuntime f;
    f.coherent_op_enabled = false;
    std::vector<void*> streams{reinterpret_cast<void*>(0x10)};
    Dflash2AllocAdapter a;
    CHECK(init_adapter(a, three_mapped_plan(), f, streams));
    CHECK(dflash2_alloc_adapter_acquire(&a, 4096, 4) != nullptr);
    CHECK(!dflash2_alloc_adapter_record_coherent(*dflash2_alloc_adapter_find(a, "ids")));
    CHECK(!dflash2_alloc_adapter_all_mapped_coherent(a));
    // The adapter still works: a missing report is not a refusal.
    CHECK(dflash2_alloc_adapter_acquire(&a, 4096, 4) != nullptr);
    f.free_all_live();
}

// A released buffer no longer contributes, and a fresh pass does not inherit the old answer.
void test_coherence_answer_is_per_pass_not_carried_over() {
    FakeRuntime f;
    f.coherent_answers = {false, true, true};
    std::vector<void*> streams{reinterpret_cast<void*>(0x10)};
    Dflash2AllocAdapter a;
    CHECK(init_adapter(a, three_mapped_plan(), f, streams));
    CHECK(dflash2_alloc_adapter_acquire(&a, 4096, 4) != nullptr);
    void* ids = a.records[0].host_ptr;
    CHECK(!dflash2_alloc_adapter_all_mapped_coherent(a));
    CHECK(dflash2_alloc_adapter_release(&a, ids, 4096) == Dflash2FreeOutcome::Freed);
    // With no live mapped record left, there is nothing that is not coherent.
    CHECK(dflash2_alloc_adapter_all_mapped_coherent(a));
    CHECK(a.records[0].coherent_established == false);

    // The next pass is a coherent buffer, and it is reported as one: the old answer was not
    // carried into the recycled record.
    f.coherent_answers.clear();
    f.coherent_default = 1;
    CHECK(dflash2_alloc_adapter_acquire(&a, 4096, 4) != nullptr);
    CHECK(dflash2_alloc_adapter_record_coherent(*dflash2_alloc_adapter_find(a, "ids")));
    f.free_all_live();
}

// What a fallback leaves behind in the runtime's sticky error state, and that the adapter still
// reports the allocation as obtained. Nothing here clears the sticky error; this test pins the
// consequence the header documents so the caller boundary is written against it.
void test_fallback_succeeds_and_leaves_the_failed_attempt_error_set() {
    using namespace dflash2_host_mapped;
    int calls = 0;
    struct Spy {
        int* calls = nullptr;
        int64_t codes[2] = {-1, -1};
        uint32_t flags[2] = {0, 0};
        static void* fn(void* ctx, uint64_t, uint32_t flags, int64_t* runtime_code) {
            Spy& s = *static_cast<Spy*>(ctx);
            const int i = (*s.calls)++;
            if (i < 2) {
                s.flags[i] = flags;
                s.codes[i] = (i == 0) ? 35 : 0;
            }
            if (runtime_code != nullptr) *runtime_code = (i == 0) ? 35 : 0;
            if (i == 0) return nullptr;
            return MappedAllocSpy::marker();
        }
    } spy;
    spy.calls = &calls;
    const Outcome o = allocate(&Spy::fn, &spy, 4096, host_mapped_flags(true, true));

    // Attempt 1 (coherent) failed, attempt 2 (plain) succeeded, and the allocation is held.
    CHECK(o.host_ptr != nullptr);
    CHECK(o.attempts == 2);
    CHECK(o.coherent_requested);
    CHECK(!o.coherent_established);
    CHECK(o.flags == fallback_flags());
    CHECK(calls == 2);
    // The reported code is attempt 2's success, not attempt 1's failure. The failed coherent
    // attempt's code is gone from the Outcome on the success path, which is exactly why the
    // header says the caller must tolerate the runtime's own sticky error.
    CHECK(o.runtime_code == 0);
    CHECK(spy.codes[0] == 35);
    CHECK(spy.codes[1] == 0);
    CHECK(is_coherent(spy.flags[0]));
    CHECK(!is_coherent(spy.flags[1]));
}

} // namespace

int main() {
    struct Stage {
        const char* name;
        void (*run)();
    };
    const Stage stages[] = {
        {"init refusals allocate nothing", test_init_refusals_allocate_nothing},
        {"snapshot follows ownership, not alignment or category",
         test_snapshot_follows_ownership_not_alignment_or_category},
        {"acquire refuses a request that disagrees with the snapshot",
         test_acquire_refuses_a_request_that_disagrees_with_the_snapshot},
        {"release outcomes and untracked pointers", test_release_outcomes_and_untracked_pointers},
        {"driver error is unknown and never retried",
         test_driver_error_is_unknown_and_never_retried},
        {"not freed keeps the record and a retry frees it",
         test_not_freed_keeps_the_record_and_a_retry_frees_it},
        {"misaligned allocation is freed, not handed out",
         test_misaligned_allocation_is_freed_not_handed_out},
        {"misaligned allocation with unknown cleanup is an orphan",
         test_misaligned_allocation_with_unknown_cleanup_is_an_orphan},
        {"mapped alias failure frees or retains",
         test_mapped_alias_failure_frees_or_retains},
        {"synchronizes every declared stream and fails closed",
         test_synchronizes_every_declared_stream_and_fails_closed},
        {"release path allocates nothing", test_release_path_allocates_nothing},
        {"published plan through the owner", test_published_plan_through_the_owner},
        {"owner rollback then a fresh pass", test_owner_rollback_then_a_fresh_pass},
        {"owner sync failure frees nothing", test_owner_sync_failure_frees_nothing},
        {"owner unresolved free blocks both layers",
         test_owner_unresolved_free_blocks_both_layers},
        {"owner retry after a definitely still held free",
         test_owner_retry_after_definitely_still_held_free},
        {"reinit is refused while holding records", test_reinit_is_refused_while_holding_records},
        {"lookup only returns live records", test_lookup_only_returns_live_records},
        {"device-only plan needs only device ops", test_device_only_plan_needs_only_device_ops},
        {"device-local state plan keeps ids mapped", test_device_local_state_plan_keeps_ids_mapped},
        {"release identity prefers the live record", test_release_identity_prefers_the_live_record},
        {"tap ring and totals parity with the owner", test_tap_ring_and_totals_parity_with_the_owner},
        {"device mismatch is refused before allocating",
         test_device_mismatch_is_refused_before_allocating},
        {"device-visible overlap is refused", test_device_visible_overlap_is_refused},
        {"parked pointer outranks a released one across records",
         test_parked_pointer_outranks_released_across_records},
        {"stale released identity is dropped between passes",
         test_stale_released_identity_is_dropped_between_passes},
        {"every live record carries a usable device alias",
         test_every_live_record_carries_a_device_alias},
        {"owner cannot silently unbind a parked allocation",
         test_owner_cannot_silently_unbind_a_parked_allocation},
        {"not freed keeps a usable device alias",
         test_not_freed_keeps_a_usable_device_alias},
        {"alias success with a null pointer is refused",
         test_alias_success_with_a_null_pointer_is_refused},
        {"ambiguous pointer is refused until the table is sound",
         test_ambiguous_pointer_is_refused_until_the_table_is_sound},
        {"owner resolver misuse does not move the adapter",
         test_owner_resolver_misuse_does_not_move_the_adapter},
        {"release hook does not synchronize", test_release_hook_does_not_synchronize},
        {"refused init preserves the adapter", test_refused_init_preserves_the_adapter},
        {"T1 mapped flag selection follows the build",
         test_mapped_flag_selection_follows_the_build},
        {"T2 mapped allocation fallback is reported",
         test_mapped_allocation_fallback_is_reported},
        {"T3 free outcome policy is the documented one",
         test_free_outcome_policy_is_the_documented_one},
        {"T4 one shared implementation and an unchanged seam",
         test_one_shared_implementation_and_an_unchanged_seam},
        {"T5 host build carries the policy without the runtime branch",
         test_host_build_carries_the_policy_without_the_runtime_branch},
        {"T6 a fallback buffer cannot be hidden by a later coherent one",
         test_a_fallback_buffer_cannot_be_hidden_by_a_later_coherent_one},
        {"T6b all coherent mapped buffers aggregate true",
         test_all_coherent_mapped_buffers_aggregate_true},
        {"T6c no coherence op means coherence not established",
         test_no_coherence_op_means_coherence_not_established},
        {"T6d coherence answer is per pass, not carried over",
         test_coherence_answer_is_per_pass_not_carried_over},
        {"T6e fallback succeeds and leaves the failed attempt error set",
         test_fallback_succeeds_and_leaves_the_failed_attempt_error_set},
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
        std::fprintf(stderr, "FAIL: test_dflash2_alloc_adapter %d check(s)\n", g_failures);
        return 1;
    }
    std::printf("PASS: test_dflash2_alloc_adapter\n");
    return 0;
}
