// engine/tests/nemochonk/test_dflash2_buffer_view.cpp
//
// Host-only (CUDA-free) checks for the checked DFlash2 buffer view in
// engine/include/strata/nemochonk/nc_dflash2_buffer_view.hpp: the lookup a launch performs
// before it is handed pointers. The plan, the owner and the allocation adapter are the real
// headers; the runtime seam is a CPU arena whose mapped alias is a distinct address, so a view
// can never pass by assuming host and device pointers are the same value.
//
// Covered: a resolved device entry and a resolved mapped entry with distinct host/device
// pointers, the byte/alignment/device/category/ownership/layer facts, both lookup keys, the
// untouched output on every refusal, and one negative case for each way the three tables can
// disagree or fall short.
// =============================================================================
#include "strata/nemochonk/nc_dflash2_buffer_view.hpp"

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

// First-fit arena over one block, so a test may install, release and install again.
struct Arena {
    uint8_t* mem = nullptr;
    size_t capacity = 0;
    size_t cursor = 0;
    int allocs = 0;
    int frees = 0;
    std::vector<std::pair<size_t, size_t>> free_blocks;

    explicit Arena(size_t bytes) {
        capacity = bytes;
        const size_t rounded = ((bytes + 4095) / 4096) * 4096;
        mem = static_cast<uint8_t*>(::aligned_alloc(4096, rounded));
        if (mem == nullptr) std::abort();
        std::memset(mem, 0, rounded);
    }
    ~Arena() { std::free(mem); }
    Arena(const Arena&) = delete;
    Arena& operator=(const Arena&) = delete;

    void* take(uint64_t bytes, uint64_t align) {
        long pick = -1;
        for (size_t i = 0; i < free_blocks.size(); ++i) {
            if ((size_t)(mem + free_blocks[i].first) % align != 0) continue;
            if (free_blocks[i].second < bytes) continue;
            if (free_blocks[i].second == bytes) { pick = (long)i; break; }
            if (pick < 0) pick = (long)i;
        }
        if (pick >= 0) {
            const size_t off = free_blocks[(size_t)pick].first;
            free_blocks.erase(free_blocks.begin() + pick);
            ++allocs;
            return mem + off;
        }
        const size_t base = (cursor + (size_t)align - 1) & ~((size_t)align - 1);
        if (base + (size_t)bytes > capacity) return nullptr;
        ++allocs;
        cursor = base + (size_t)bytes;
        return mem + base;
    }

    void give_back(void* ptr, uint64_t bytes) {
        free_blocks.emplace_back((size_t)((uint8_t*)ptr - mem), (size_t)bytes);
    }
};

// The device arena, the mapped host arena and the alias region are three separate blocks, so a
// device pointer, a host pointer and a mapped alias are three distinct addresses and none of
// them numerically overlaps another by accident.
struct Seam {
    Arena device{220u << 20};
    // The mapped side now carries the 98304-byte staged embedding rows beside the small state
    // entries, so it needs room for two installs of the whole mapped set plus first-fit slack.
    Arena host{1u << 18};
    Arena alias{1u << 18};
    int device_now = 0;
    bool sync_ok = true;
    bool alias_ok = true;
    bool alias_is_host = false;
    int device_frees = 0;
    int host_frees = 0;
    int syncs = 0;
    int alias_calls = 0;
};

void* seam_alloc_device(void* ctx, uint64_t bytes, int64_t* code) {
    Seam& s = *static_cast<Seam*>(ctx);
    void* p = s.device.take(bytes, 256);
    if (code) *code = p ? 0 : 1;
    return p;
}

// The runtime's mapped allocation is not told an alignment, so the double serves the largest
// alignment the published plan asks of any mapped entry: the owner then checks the returned
// pointer against the entry's own field and a smaller answer would be refused there.
void* seam_alloc_host(void* ctx, uint64_t bytes, int64_t* code) {
    Seam& s = *static_cast<Seam*>(ctx);
    void* p = s.host.take(bytes, nc_dflash2_buffer_host_stage_alignment_bytes);
    if (code) *code = p ? 0 : 1;
    return p;
}

// A mapped alias that is not the host pointer: it keeps the offset inside the host block but
// lives in the alias region.
bool seam_mapped(void* ctx, void* host_ptr, void** device_ptr) {
    Seam& s = *static_cast<Seam*>(ctx);
    ++s.alias_calls;
    if (device_ptr == nullptr) return false;
    if (!s.alias_ok) return false;
    if (s.alias_is_host) {
        *device_ptr = host_ptr;
        return true;
    }
    const size_t off = (size_t)((uint8_t*)host_ptr - s.host.mem);
    if (off >= s.alias.capacity) return false;
    *device_ptr = s.alias.mem + off;
    return true;
}

Dflash2FreeOutcome seam_free_device(void* ctx, void* ptr, uint64_t bytes, int64_t*) {
    Seam& s = *static_cast<Seam*>(ctx);
    ++s.device_frees;
    s.device.give_back(ptr, bytes);
    return Dflash2FreeOutcome::Freed;
}

Dflash2FreeOutcome seam_free_host(void* ctx, void* ptr, uint64_t bytes, int64_t*) {
    Seam& s = *static_cast<Seam*>(ctx);
    ++s.host_frees;
    s.host.give_back(ptr, bytes);
    return Dflash2FreeOutcome::Freed;
}

bool seam_sync(void* ctx, void*) {
    Seam& s = *static_cast<Seam*>(ctx);
    ++s.syncs;
    return s.sync_ok;
}

int seam_current_device(void* ctx, int64_t*) { return static_cast<Seam*>(ctx)->device_now; }

Dflash2AllocOps seam_ops(Seam& seam) {
    Dflash2AllocOps ops;
    ops.alloc_device = &seam_alloc_device;
    ops.alloc_host_mapped = &seam_alloc_host;
    ops.mapped_device_ptr = &seam_mapped;
    ops.free_device = &seam_free_device;
    ops.free_host = &seam_free_host;
    ops.sync_stream = &seam_sync;
    ops.current_device = &seam_current_device;
    ops.ctx = &seam;
    return ops;
}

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

int stream_a = 0;
int stream_b = 0;

Dflash2OwnerFacts facts_for(uint64_t tmax) {
    Dflash2OwnerFacts f;
    f.gpu_count = 1;
    f.peer_device = -1;
    f.compute_device = 0;
    f.allocation_device = 0;
    f.capture_enabled = true;
    f.target_blocks = 40;
    f.target_hidden = 3072;
    f.observed_max_tap_rows = tmax;
    return f;
}

// One installed pair: the real plan, the real adapter, the real owner, acquired once.
struct Pair {
    Dflash2BufferPlan plan;
    Dflash2AllocAdapter adapter;
    Dflash2BufferOwner owner;
    bool ok = false;
    std::string err;

    explicit Pair(Seam& seam, uint64_t tmax = 256) {
        Dflash2BufferPlanOptions opts;
        opts.max_tap_rows = tmax;
        std::string plan_err;
        if (!dflash2_buffer_plan(published_config(), opts, plan, plan_err)) {
            err = plan_err;
            return;
        }
        void* streams[2] = {&stream_a, &stream_b};
        const Dflash2AllocOps ops = seam_ops(seam);
        if (!dflash2_alloc_adapter_init(adapter, plan, ops, facts_for(tmax).compute_device, streams,
                                       2, err))
            return;
        const Dflash2AllocationHooks hooks = dflash2_alloc_adapter_hooks(adapter);
        if (!dflash2_owner_init(owner, facts_for(tmax), plan, hooks, err)) return;
        if (!dflash2_owner_acquire(owner, err)) return;
        ok = true;
    }
};

void release(Pair& p) {
    std::string err;
    CHECK(dflash2_owner_release(p.owner, err));
}

size_t index_of(const Dflash2BufferPlan& plan, const std::string& name) {
    for (size_t i = 0; i < plan.entries.size(); ++i) {
        if (plan.entries[i].name == name) return i;
    }
    return static_cast<size_t>(-1);
}

// The adapter's record index for a plan entry: one record per draft entry, tap ring skipped.
size_t record_index_of(const Dflash2BufferPlan& plan, size_t plan_index) {
    size_t n = 0;
    for (size_t i = 0; i < plan_index && i < plan.entries.size(); ++i) {
        if (plan.entries[i].ownership == Dflash2BufferOwnership::TargetTapRing) continue;
        ++n;
    }
    return n;
}

// A view that was never filled must stay distinguishable from one that was. Every one of the ten
// fields carries a sentinel, so a refusal that wrote any field at all is caught rather than only a
// changed pointer.
Dflash2BufferView sentinel_view() {
    Dflash2BufferView v;
    v.plan_index = 99;
    v.category = Dflash2BufferCategory::Selector;
    v.ownership = Dflash2BufferOwnership::DraftHostMapped;
    v.layer = 42;
    v.host = (void*)(uintptr_t)0x1111;
    v.device = (void*)(uintptr_t)0x2222;
    v.bytes = 7;
    v.alignment = 3;
    v.device_index = 42;
    v.mapped = true;
    return v;
}

bool untouched(const Dflash2BufferView& v) {
    return v.plan_index == 99 && v.category == Dflash2BufferCategory::Selector &&
           v.ownership == Dflash2BufferOwnership::DraftHostMapped && v.layer == 42 &&
           v.host == (void*)(uintptr_t)0x1111 && v.device == (void*)(uintptr_t)0x2222 &&
           v.bytes == 7 && v.alignment == 3 && v.device_index == 42 && v.mapped;
}

void test_resolution() {
    Seam seam;
    Pair p(seam);
    CHECK(p.ok);
    if (!p.ok) { std::fprintf(stderr, "pair error: %s\n", p.err.c_str()); return; }

    const Dflash2BufferViewFacts facts;
    Dflash2BufferView v;
    std::string err;

    // A device entry: one address, used for both, with the plan's 256-byte alignment.
    const size_t fcx = index_of(p.plan, "fcx");
    CHECK(fcx != static_cast<size_t>(-1));
    CHECK(dflash2_buffer_view_by_name(facts, p.plan, p.owner, p.adapter, "fcx", v, err));
    CHECK(err.empty());
    CHECK(v.plan_index == fcx);
    CHECK(v.host != nullptr);
    CHECK(v.host == v.device);
    CHECK(v.host == p.owner.slots[fcx].ptr);
    CHECK(v.bytes == p.plan.entries[fcx].bytes);
    CHECK(v.alignment == p.plan.entries[fcx].allocation_alignment_bytes);
    CHECK(v.device_index == 0);
    CHECK(v.category == Dflash2BufferCategory::Absorb);
    CHECK(v.ownership == Dflash2BufferOwnership::DraftDevice);
    CHECK(v.layer == -1);
    CHECK(!v.mapped);

    // The index form reaches the same entry.
    Dflash2BufferView by_index;
    CHECK(dflash2_buffer_view_at_index(facts, p.plan, p.owner, p.adapter, fcx, by_index, err));
    CHECK(by_index.host == v.host && by_index.device == v.device && by_index.bytes == v.bytes);

    // A mapped entry: the alias is a different address from the host block, so a view that
    // returned one value for both could not pass here.
    const size_t ids = index_of(p.plan, "ids");
    CHECK(ids != static_cast<size_t>(-1));
    CHECK(dflash2_buffer_view_by_name(facts, p.plan, p.owner, p.adapter, "ids", v, err));
    CHECK(v.mapped);
    CHECK(v.host != nullptr && v.device != nullptr);
    CHECK(v.host != v.device);
    CHECK(v.ownership == Dflash2BufferOwnership::DraftHostMapped);
    CHECK(v.category == Dflash2BufferCategory::HostState);
    CHECK(v.alignment == nc_dflash2_buffer_host_alignment_bytes);
    CHECK(v.host == p.owner.slots[ids].ptr);

    // A per-layer entry keeps its layer, and the five ring pairs are five buffers.
    const size_t k2 = index_of(p.plan, "k_ring.2");
    CHECK(dflash2_buffer_view_by_name(facts, p.plan, p.owner, p.adapter, "k_ring.2", v, err));
    CHECK(v.plan_index == k2);
    CHECK(v.layer == 2);
    CHECK(v.category == Dflash2BufferCategory::KvRing);
    Dflash2BufferView v0;
    CHECK(dflash2_buffer_view_by_name(facts, p.plan, p.owner, p.adapter, "k_ring.0", v0, err));
    CHECK(v0.device != v.device && v0.host != v.host);

    // The lookup is pure: no allocation, no free, no synchronization, and the same answer twice.
    const int device_allocs = seam.device.allocs;
    const int host_allocs = seam.host.allocs;
    const int alias_calls = seam.alias_calls;
    const int device_frees = seam.device_frees;
    const int host_frees = seam.host_frees;
    const int syncs = seam.syncs;
    const uint64_t owned = p.owner.owned_bytes;
    const size_t live = dflash2_alloc_adapter_live_count(p.adapter);
    Dflash2BufferView again;
    CHECK(dflash2_buffer_view_by_name(facts, p.plan, p.owner, p.adapter, "fcx", again, err));
    CHECK(again.host == v.host || again.host == by_index.host);
    CHECK(seam.device_frees == device_frees && seam.host_frees == host_frees);
    CHECK(seam.device.allocs == device_allocs && seam.host.allocs == host_allocs);
    CHECK(seam.alias_calls == alias_calls);
    CHECK(seam.syncs == syncs);
    CHECK(p.owner.owned_bytes == owned);
    CHECK(dflash2_alloc_adapter_live_count(p.adapter) == live);
    CHECK(p.owner.pending_frees.empty() && p.owner.unresolved_frees.empty());

    release(p);
}

// The published plan pins two alignments per entry: min_alignment_bytes is the access minimum of
// the consuming primitive (2, 4, 8 or 16) and allocation_alignment_bytes is what the allocator must
// return (256 for device, 8 for the staged embedding rows, 4 for the mapped state). Twenty
// draft-owned entries carry min 8 with allocation 256, so an 8-byte access minimum must never be
// mistaken for the allocation alignment: a view that reported min_alignment_bytes as the alignment,
// or that accepted a pointer only 8-byte aligned, would be wrong for the majority of the plan. The
// twenty-first min-8 entry is the mapped staged rows, which is the only place where the two fields
// hold the same number, and it must still resolve as mapped storage with host and device apart.
void test_eight_byte_min_alignment_on_real_plan() {
    Seam seam;
    Pair p(seam);
    CHECK(p.ok);
    if (!p.ok) { std::fprintf(stderr, "pair error: %s\n", p.err.c_str()); return; }
    const Dflash2BufferViewFacts facts;
    std::string err;

    // Count the real plan's entries by (min_alignment, allocation_alignment) so the case is pinned to
    // measured geometry rather than to a remembered one.
    size_t min8_draft = 0;
    size_t min8_alloc256 = 0;
    size_t min2 = 0;
    size_t min4_alloc256 = 0;
    size_t min16 = 0;
    for (const Dflash2BufferEntry& e : p.plan.entries) {
        const bool draft = e.ownership != Dflash2BufferOwnership::TargetTapRing;
        if (draft && e.min_alignment_bytes == 8) ++min8_draft;
        if (draft && e.min_alignment_bytes == 8 &&
            e.allocation_alignment_bytes == nc_dflash2_buffer_device_alignment_bytes)
            ++min8_alloc256;
        if (draft && e.min_alignment_bytes == 2) ++min2;
        if (draft && e.min_alignment_bytes == 4 &&
            e.allocation_alignment_bytes == nc_dflash2_buffer_device_alignment_bytes)
            ++min4_alloc256;
        if (draft && e.min_alignment_bytes == 16) ++min16;
    }
    CHECK(min8_draft == 21);
    CHECK(min8_alloc256 == 20);
    CHECK(min16 == 1);
    CHECK(min2 > 0);
    CHECK(min4_alloc256 > 0);

    // Every 8-byte-min draft entry resolves, reports its allocation alignment and not its access
    // minimum, and carries a pointer aligned to the allocation alignment.
    Dflash2BufferView v;
    for (size_t i = 0; i < p.plan.entries.size(); ++i) {
        const Dflash2BufferEntry& e = p.plan.entries[i];
        if (e.ownership == Dflash2BufferOwnership::TargetTapRing) continue;
        if (e.min_alignment_bytes != 8) continue;
        CHECK(dflash2_buffer_view_at_index(facts, p.plan, p.owner, p.adapter, i, v, err));
        CHECK(err.empty());
        CHECK(v.plan_index == i);
        CHECK(v.alignment == e.allocation_alignment_bytes);
        CHECK(v.alignment >= e.min_alignment_bytes);
        CHECK(v.bytes == e.bytes);
        CHECK(v.device_index == 0);
        CHECK(reinterpret_cast<uintptr_t>(v.host) % e.allocation_alignment_bytes == 0);
        CHECK(reinterpret_cast<uintptr_t>(v.device) % e.allocation_alignment_bytes == 0);
        // One of the min-8 entries is mapped: the staged embedding rows. Every other one is a
        // device buffer and must report the device alignment, not its 8-byte access minimum.
        if (e.ownership == Dflash2BufferOwnership::DraftHostMapped) {
            CHECK(e.name == "emb_rows_host");
            CHECK(v.mapped);
            CHECK(v.alignment == nc_dflash2_buffer_host_stage_alignment_bytes);
            CHECK(v.host != v.device);
        } else {
            CHECK(v.alignment == nc_dflash2_buffer_device_alignment_bytes);
            CHECK(v.alignment != e.min_alignment_bytes);
            CHECK(!v.mapped);
        }
        // A per-layer ring keeps its layer; the layer-less scratch entries keep -1.
        CHECK(v.layer == e.layer);
    }

    // One named 8-byte-min per-layer ring and one layer-less scratch, spelled out, so the case reads
    // as the geometry it covers and not only as a loop over the plan.
    const size_t k3 = index_of(p.plan, "k_ring.3");
    CHECK(k3 != static_cast<size_t>(-1));
    CHECK(p.plan.entries[k3].min_alignment_bytes == 8);
    CHECK(dflash2_buffer_view_by_name(facts, p.plan, p.owner, p.adapter, "k_ring.3", v, err));
    CHECK(v.alignment == nc_dflash2_buffer_device_alignment_bytes);
    CHECK(v.layer == 3);
    CHECK(v.category == Dflash2BufferCategory::KvRing);
    CHECK(v.host == p.owner.slots[k3].ptr);

    const size_t act = index_of(p.plan, "act");
    CHECK(act != static_cast<size_t>(-1));
    CHECK(p.plan.entries[act].min_alignment_bytes == 8);
    CHECK(dflash2_buffer_view_by_name(facts, p.plan, p.owner, p.adapter, "act", v, err));
    CHECK(v.alignment == nc_dflash2_buffer_device_alignment_bytes);
    CHECK(v.layer == -1);
    CHECK(v.category == Dflash2BufferCategory::DraftScratch);

    // The staged embedding rows: the one min-8 entry that is mapped storage, so the view must
    // report the mapped kind and keep host and device apart while carrying the exact 98304 bytes
    // the draft step's staging pair requires.
    const size_t staged = index_of(p.plan, "emb_rows_host");
    CHECK(staged != static_cast<size_t>(-1));
    CHECK(p.plan.entries[staged].bytes == 98304ULL);
    CHECK(p.plan.entries[staged].min_alignment_bytes == 8);
    CHECK(p.plan.entries[staged].allocation_alignment_bytes ==
          nc_dflash2_buffer_host_stage_alignment_bytes);
    CHECK(dflash2_buffer_view_by_name(facts, p.plan, p.owner, p.adapter, "emb_rows_host", v, err));
    CHECK(err.empty());
    CHECK(v.mapped);
    CHECK(v.host != nullptr && v.device != nullptr && v.host != v.device);
    CHECK(v.bytes == 98304ULL);
    CHECK(v.alignment == nc_dflash2_buffer_host_stage_alignment_bytes);
    CHECK(reinterpret_cast<uintptr_t>(v.host) % 8 == 0);
    CHECK(reinterpret_cast<uintptr_t>(v.device) % 8 == 0);
    CHECK(v.ownership == Dflash2BufferOwnership::DraftHostMapped);
    CHECK(v.category == Dflash2BufferCategory::DraftScratch);
    CHECK(v.layer == -1);
    CHECK(v.host == p.owner.slots[staged].ptr);

    // The 16-byte access minimum is the one entry where min and allocation agree, so it pins that
    // the reported alignment is still the allocation field and not a coincidence of the entry.
    const size_t po = index_of(p.plan, "po");
    CHECK(po != static_cast<size_t>(-1));
    CHECK(p.plan.entries[po].min_alignment_bytes == 16);
    CHECK(dflash2_buffer_view_by_name(facts, p.plan, p.owner, p.adapter, "po", v, err));
    CHECK(v.alignment == nc_dflash2_buffer_device_alignment_bytes);
    CHECK(v.alignment != p.plan.entries[po].min_alignment_bytes);

    // An 8-byte-min entry whose pointer is only 8-byte aligned, not 256, must be refused: the
    // access minimum is not enough to satisfy the allocation contract, so accepting it would hand a
    // launch a pointer the plan never allowed.
    {
        const size_t off = record_index_of(p.plan, k3);
        void* const host = p.adapter.records[off].host_ptr;
        void* const device = p.adapter.records[off].device_ptr;
        p.adapter.records[off].host_ptr = (uint8_t*)host + 8;
        p.owner.slots[k3].ptr = p.adapter.records[off].host_ptr;
        CHECK(reinterpret_cast<uintptr_t>(p.adapter.records[off].host_ptr) % 8 == 0);
        CHECK(reinterpret_cast<uintptr_t>(p.adapter.records[off].host_ptr) % 256 != 0);
        Dflash2BufferView bad = sentinel_view();
        CHECK(!dflash2_buffer_view_at_index(facts, p.plan, p.owner, p.adapter, k3, bad, err));
        CHECK(err.find("not aligned to its planned 256 bytes") != std::string::npos);
        CHECK(untouched(bad));
        p.adapter.records[off].host_ptr = host;
        p.adapter.records[off].device_ptr = device;
        p.owner.slots[k3].ptr = host;
        CHECK(dflash2_buffer_view_at_index(facts, p.plan, p.owner, p.adapter, k3, v, err));
    }

    // A caller plan that disagrees about an EARLIER entry's ownership must not be able to move this
    // entry's adapter record. The index is counted from the owner's plan, which is the plan the
    // adapter's table was built from, so a shifted count in the caller's plan cannot reach the
    // neighbour's record: the entry still resolves to its own record, unchanged.
    {
        Dflash2BufferPlan shifted = p.plan;
        shifted.entries[0].ownership = Dflash2BufferOwnership::TargetTapRing;
        CHECK(p.plan.entries[0].ownership == Dflash2BufferOwnership::DraftDevice);
        // The two plans really do count this entry differently, so the case is not vacuous.
        CHECK(record_index_of(p.plan, k3) != record_index_of(shifted, k3));
        Dflash2BufferView shifted_view = sentinel_view();
        CHECK(dflash2_buffer_view_at_index(facts, shifted, p.owner, p.adapter, k3, shifted_view,
                                           err));
        CHECK(err.empty());
        CHECK(shifted_view.host == p.owner.slots[k3].ptr);
        CHECK(shifted_view.alignment == nc_dflash2_buffer_device_alignment_bytes);
    }

    // A plan and owner that agree on a non-power-of-two allocation alignment are refused before any
    // record is consulted: an alignment the allocator cannot honour is not a usable one.
    {
        Dflash2BufferPlan odd = p.plan;
        odd.entries[k3].allocation_alignment_bytes = 200;
        const uint64_t kept = p.owner.plan.entries[k3].allocation_alignment_bytes;
        p.owner.plan.entries[k3].allocation_alignment_bytes = 200;
        Dflash2BufferView bad = sentinel_view();
        CHECK(!dflash2_buffer_view_at_index(facts, odd, p.owner, p.adapter, k3, bad, err));
        CHECK(err.find("no usable allocation alignment") != std::string::npos);
        CHECK(untouched(bad));
        p.owner.plan.entries[k3].allocation_alignment_bytes = kept;
        CHECK(dflash2_buffer_view_at_index(facts, p.plan, p.owner, p.adapter, k3, v, err));
    }

    // A caller plan that lowers this entry's access minimum is still refused by the entry agreement,
    // so the alignment a caller reads can never be one the owner did not validate.
    {
        Dflash2BufferPlan stale = p.plan;
        stale.entries[k3].min_alignment_bytes = 4;
        Dflash2BufferView bad = sentinel_view();
        CHECK(!dflash2_buffer_view_at_index(facts, stale, p.owner, p.adapter, k3, bad, err));
        CHECK(err.find("does not match the entry the owner validated") != std::string::npos);
        CHECK(untouched(bad));
        stale = p.plan;
        stale.entries[k3].allocation_alignment_bytes = 8;
        CHECK(!dflash2_buffer_view_at_index(facts, stale, p.owner, p.adapter, k3, bad, err));
        CHECK(untouched(bad));
    }

    release(p);
}

void test_refusals() {
    Seam seam;
    Pair p(seam);
    CHECK(p.ok);
    if (!p.ok) return;
    const size_t fcx = index_of(p.plan, "fcx");
    const size_t ids = index_of(p.plan, "ids");
    const size_t k0 = index_of(p.plan, "k_ring.0");
    const size_t v0 = index_of(p.plan, "v_ring.0");
    const size_t taps = index_of(p.plan, "taps_buf");
    CHECK(fcx != static_cast<size_t>(-1) && ids != static_cast<size_t>(-1));
    CHECK(k0 != static_cast<size_t>(-1) && v0 != static_cast<size_t>(-1));
    // The adapter's record index for a plan entry: one record per draft entry, tap ring skipped.
    const size_t fcx_rec = record_index_of(p.plan, fcx);
    const size_t ids_rec = record_index_of(p.plan, ids);
    const size_t k0_rec = record_index_of(p.plan, k0);
    CHECK(p.adapter.records[fcx_rec].name == "fcx");
    CHECK(p.adapter.records[k0_rec].name == "k_ring.0");
    CHECK(p.adapter.records[ids_rec].name == "ids");

    const Dflash2BufferViewFacts facts;
    const Dflash2BufferViewFacts parked_facts = [] { Dflash2BufferViewFacts f; f.parked = true; return f; }();
    std::string err;

    // Out of range and unknown names, on both keys.
    {
        Dflash2BufferView v = sentinel_view();
        CHECK(!dflash2_buffer_view_at_index(facts, p.plan, p.owner, p.adapter,
                                            p.plan.entries.size(), v, err));
        CHECK(err.find("outside a plan") != std::string::npos);
        CHECK(untouched(v));
        CHECK(!dflash2_buffer_view_by_name(facts, p.plan, p.owner, p.adapter, "no_such_buffer", v,
                                           err));
        CHECK(err.find("no entry named") != std::string::npos);
        CHECK(untouched(v));
    }
    // A parked session is refused before anything is read.
    {
        Dflash2BufferView v = sentinel_view();
        CHECK(!dflash2_buffer_view_at_index(parked_facts, p.plan, p.owner, p.adapter, fcx, v, err));
        CHECK(err.find("parked") != std::string::npos);
        CHECK(untouched(v));
    }
    // The target's borrowed tap ring is never resolved, whether or not a forward holds it.
    {
        Dflash2BufferView v = sentinel_view();
        CHECK(!dflash2_buffer_view_by_name(facts, p.plan, p.owner, p.adapter, "taps_buf", v, err));
        CHECK(err.find("tap ring") != std::string::npos);
        CHECK(untouched(v));
        Dflash2TargetTaps borrowed;
        borrowed.ptr = seam.device.take(p.plan.entries[taps].bytes, 256);
        borrowed.rows = 256;
        borrowed.device = 0;
        std::string ferr;
        CHECK(dflash2_owner_begin_forward(p.owner, borrowed, ferr));
        CHECK(p.owner.slots[taps].state == Dflash2BufferState::Borrowed);
        CHECK(!dflash2_buffer_view_by_name(facts, p.plan, p.owner, p.adapter, "taps_buf", v, err));
        CHECK(untouched(v));
        CHECK(dflash2_owner_end_forward(p.owner, ferr));
        seam.device.give_back(borrowed.ptr, p.plan.entries[taps].bytes);
    }
    // A caller plan the owner never validated: same length, one field different.
    {
        Dflash2BufferPlan stale = p.plan;
        stale.entries[fcx].bytes += 2;
        Dflash2BufferView v = sentinel_view();
        CHECK(!dflash2_buffer_view_at_index(facts, stale, p.owner, p.adapter, fcx, v, err));
        CHECK(err.find("does not match the entry the owner validated") != std::string::npos);
        CHECK(untouched(v));

        stale = p.plan;
        stale.entries[fcx].category = Dflash2BufferCategory::Head;
        CHECK(!dflash2_buffer_view_at_index(facts, stale, p.owner, p.adapter, fcx, v, err));
        stale = p.plan;
        stale.entries[fcx].ownership = Dflash2BufferOwnership::DraftHostMapped;
        CHECK(!dflash2_buffer_view_at_index(facts, stale, p.owner, p.adapter, fcx, v, err));
        stale = p.plan;
        stale.entries[fcx].lifetime = Dflash2BufferLifetime::TargetObject;
        CHECK(!dflash2_buffer_view_at_index(facts, stale, p.owner, p.adapter, fcx, v, err));
        stale = p.plan;
        stale.entries[k0].layer = 4;
        CHECK(!dflash2_buffer_view_at_index(facts, stale, p.owner, p.adapter, k0, v, err));
        stale = p.plan;
        stale.entries[fcx].elements += 1;
        CHECK(!dflash2_buffer_view_at_index(facts, stale, p.owner, p.adapter, fcx, v, err));
        stale = p.plan;
        stale.entries[fcx].element_bytes = 4;
        CHECK(!dflash2_buffer_view_at_index(facts, stale, p.owner, p.adapter, fcx, v, err));
        stale = p.plan;
        stale.entries[fcx].allocation_alignment_bytes = 128;
        CHECK(!dflash2_buffer_view_at_index(facts, stale, p.owner, p.adapter, fcx, v, err));
        stale = p.plan;
        stale.entries[fcx].min_alignment_bytes = 16;
        CHECK(!dflash2_buffer_view_at_index(facts, stale, p.owner, p.adapter, fcx, v, err));
        CHECK(untouched(v));
    }
    // A slot table that was shrunk is refused rather than indexed: the lookup never reads past a
    // table, so a half-built owner cannot be walked out of bounds.
    {
        Dflash2BufferView v = sentinel_view();
        std::vector<Dflash2BufferSlot> kept = p.owner.slots;
        p.owner.slots.resize(3);
        CHECK(!dflash2_buffer_view_at_index(facts, p.plan, p.owner, p.adapter, fcx, v, err));
        CHECK(err.find("not initialised") != std::string::npos);
        CHECK(untouched(v));
        p.owner.slots = kept;
        CHECK(dflash2_buffer_view_at_index(facts, p.plan, p.owner, p.adapter, fcx, v, err));
    }
    // A plan of another length, and an entry renamed under the caller: both are refused.
    {
        Dflash2BufferPlan shorter = p.plan;
        shorter.entries.pop_back();
        Dflash2BufferView v = sentinel_view();
        CHECK(!dflash2_buffer_view_at_index(facts, shorter, p.owner, p.adapter, fcx, v, err));
        CHECK(err.find("the owner holds") != std::string::npos);
        CHECK(untouched(v));
        Dflash2BufferPlan renamed = p.plan;
        renamed.entries[fcx].name = "fcx_renamed";
        CHECK(!dflash2_buffer_view_at_index(facts, renamed, p.owner, p.adapter, fcx, v, err));
        CHECK(err.find("does not match the entry the owner validated") != std::string::npos);
        CHECK(untouched(v));
        CHECK(!dflash2_buffer_view_by_name(facts, renamed, p.owner, p.adapter, "fcx_renamed", v,
                                           err));
        CHECK(untouched(v));
        CHECK(dflash2_buffer_view_by_name(facts, p.plan, p.owner, p.adapter, "fcx", v, err));
    }
    // Every slot state other than Owned is refused and named.
    {
        const Dflash2BufferState bad[] = {Dflash2BufferState::Unbound, Dflash2BufferState::Borrowed,
                                          Dflash2BufferState::FreePending,
                                          Dflash2BufferState::FreeUnresolved};
        for (Dflash2BufferState state : bad) {
            p.owner.slots[fcx].state = state;
            Dflash2BufferView v = sentinel_view();
            CHECK(!dflash2_buffer_view_at_index(facts, p.plan, p.owner, p.adapter, fcx, v, err));
            CHECK(err.find("is not an owned buffer") != std::string::npos);
            CHECK(untouched(v));
            p.owner.slots[fcx].state = Dflash2BufferState::Owned;
        }
        p.owner.slots[fcx].ptr = nullptr;
        Dflash2BufferView v = sentinel_view();
        CHECK(!dflash2_buffer_view_at_index(facts, p.plan, p.owner, p.adapter, fcx, v, err));
        CHECK(err.find("carries no pointer") != std::string::npos);
        CHECK(untouched(v));
        p.owner.slots[fcx].ptr = p.adapter.records[fcx_rec].host_ptr;
    }
    // A slot that claims fewer bytes than the plan asks for.
    {
        const uint64_t claimed = p.owner.slots[fcx].claimed_bytes;
        p.owner.slots[fcx].claimed_bytes = claimed - 256;
        Dflash2BufferView v = sentinel_view();
        CHECK(!dflash2_buffer_view_at_index(facts, p.plan, p.owner, p.adapter, fcx, v, err));
        CHECK(err.find("does not claim the planned") != std::string::npos);
        CHECK(untouched(v));
        p.owner.slots[fcx].claimed_bytes = claimed;
    }
    // Owner and adapter bound to different devices, and an unset expected device.
    {
        Dflash2BufferView v = sentinel_view();
        const int expected = p.adapter.expected_device;
        p.adapter.expected_device = 1;
        CHECK(!dflash2_buffer_view_at_index(facts, p.plan, p.owner, p.adapter, fcx, v, err));
        CHECK(err.find("adapter is bound to device 1") != std::string::npos);
        CHECK(untouched(v));
        p.adapter.expected_device = -1;
        CHECK(!dflash2_buffer_view_at_index(facts, p.plan, p.owner, p.adapter, fcx, v, err));
        CHECK(untouched(v));
        p.adapter.expected_device = expected;
        const int allocation = p.owner.facts.allocation_device;
        p.owner.facts.allocation_device = 1;
        CHECK(!dflash2_buffer_view_at_index(facts, p.plan, p.owner, p.adapter, fcx, v, err));
        CHECK(err.find("allocation device") != std::string::npos);
        CHECK(untouched(v));
        p.owner.facts.allocation_device = allocation;
    }
    // Free bookkeeping that has not settled: no pointer from such a pair is handed out.
    {
        Dflash2BufferView v = sentinel_view();
        p.owner.pending_frees.push_back(v0);
        CHECK(!dflash2_buffer_view_at_index(facts, p.plan, p.owner, p.adapter, fcx, v, err));
        CHECK(err.find("waiting for a retry") != std::string::npos);
        CHECK(untouched(v));
        p.owner.pending_frees.clear();
        p.owner.unresolved_frees.push_back(v0);
        CHECK(!dflash2_buffer_view_at_index(facts, p.plan, p.owner, p.adapter, fcx, v, err));
        CHECK(err.find("unresolved") != std::string::npos);
        CHECK(untouched(v));
        p.owner.unresolved_frees.clear();
    }

    // An adapter record that is not live, then one that is parked instead.
    {
        Dflash2BufferView v = sentinel_view();
        const Dflash2AllocRecordState state = p.adapter.records[fcx_rec].state;
        p.adapter.records[fcx_rec].state = Dflash2AllocRecordState::Released;
        CHECK(!dflash2_buffer_view_at_index(facts, p.plan, p.owner, p.adapter, fcx, v, err));
        CHECK(err.find("no live allocation record") != std::string::npos);
        CHECK(untouched(v));
        p.adapter.records[fcx_rec].state = Dflash2AllocRecordState::Unresolved;
        CHECK(!dflash2_buffer_view_at_index(facts, p.plan, p.owner, p.adapter, fcx, v, err));
        CHECK(err.find("cannot account for") != std::string::npos);
        CHECK(untouched(v));
        p.adapter.records[fcx_rec].state = Dflash2AllocRecordState::Orphan;
        CHECK(!dflash2_buffer_view_at_index(facts, p.plan, p.owner, p.adapter, fcx, v, err));
        CHECK(err.find("cannot account for") != std::string::npos);
        CHECK(untouched(v));
        p.adapter.records[fcx_rec].state = state;
    }
    // A record whose name now belongs to another entry: the two ring entries have identical
    // sizes, alignments and kinds, so only the record-index check can catch the swap.
    {
        CHECK(p.adapter.records[k0_rec].bytes == p.adapter.records[k0_rec + 1].bytes);
        const std::string n0 = p.adapter.records[k0_rec].name;
        const std::string n1 = p.adapter.records[k0_rec + 1].name;
        p.adapter.records[k0_rec].name = n1;
        p.adapter.records[k0_rec + 1].name = n0;
        Dflash2BufferView v = sentinel_view();
        CHECK(!dflash2_buffer_view_by_name(facts, p.plan, p.owner, p.adapter, "k_ring.0", v, err));
        CHECK(err.find("another plan entry") != std::string::npos);
        CHECK(untouched(v));
        p.adapter.records[k0_rec].name = n0;
        p.adapter.records[k0_rec + 1].name = n1;
    }
    // Storage kind, planned size and planned alignment recorded against the entry.
    {
        Dflash2BufferView v = sentinel_view();
        p.adapter.records[fcx_rec].kind = Dflash2AllocKind::HostMapped;
        CHECK(!dflash2_buffer_view_at_index(facts, p.plan, p.owner, p.adapter, fcx, v, err));
        CHECK(err.find("storage its ownership names") != std::string::npos);
        CHECK(untouched(v));
        p.adapter.records[fcx_rec].kind = Dflash2AllocKind::Device;
        p.adapter.records[fcx_rec].bytes -= 256;
        CHECK(!dflash2_buffer_view_at_index(facts, p.plan, p.owner, p.adapter, fcx, v, err));
        CHECK(err.find("size or alignment") != std::string::npos);
        CHECK(untouched(v));
        p.adapter.records[fcx_rec].bytes += 256;
        p.adapter.records[fcx_rec].alignment = 128;
        CHECK(!dflash2_buffer_view_at_index(facts, p.plan, p.owner, p.adapter, fcx, v, err));
        CHECK(err.find("size or alignment") != std::string::npos);
        CHECK(untouched(v));
        p.adapter.records[fcx_rec].alignment = 256;
    }
    // A slot pointing at a different allocation than the record's own.
    {
        Dflash2BufferView v = sentinel_view();
        void* const own = p.owner.slots[fcx].ptr;
        p.owner.slots[fcx].ptr = p.owner.slots[k0].ptr;
        CHECK(!dflash2_buffer_view_at_index(facts, p.plan, p.owner, p.adapter, fcx, v, err));
        CHECK(err.find("not the record's own allocation") != std::string::npos);
        CHECK(untouched(v));
        p.owner.slots[fcx].ptr = own;
    }
    // A record table that does not match the plan.
    {
        Dflash2BufferView v = sentinel_view();
        const Dflash2AllocRecord extra = p.adapter.records[fcx_rec];
        p.adapter.records.push_back(extra);
        CHECK(!dflash2_buffer_view_at_index(facts, p.plan, p.owner, p.adapter, fcx, v, err));
        CHECK(err.find("record table does not match") != std::string::npos);
        CHECK(untouched(v));
        p.adapter.records.pop_back();
    }
    // A mapped entry whose alias was never established has no device pointer.
    {
        Dflash2BufferView v = sentinel_view();
        void* const alias = p.adapter.records[ids_rec].device_ptr;
        p.adapter.records[ids_rec].device_ptr = nullptr;
        CHECK(!dflash2_buffer_view_at_index(facts, p.plan, p.owner, p.adapter, ids, v, err));
        CHECK(err.find("no device alias") != std::string::npos);
        CHECK(untouched(v));
        p.adapter.records[ids_rec].device_ptr = alias;
    }
    // Misaligned pointers, on the host side and on the device side.
    {
        Dflash2BufferView v = sentinel_view();
        void* const host = p.adapter.records[fcx_rec].host_ptr;
        void* const device = p.adapter.records[fcx_rec].device_ptr;
        p.adapter.records[fcx_rec].host_ptr = (uint8_t*)host + 4;
        p.owner.slots[fcx].ptr = p.adapter.records[fcx_rec].host_ptr;
        CHECK(!dflash2_buffer_view_at_index(facts, p.plan, p.owner, p.adapter, fcx, v, err));
        CHECK(err.find("not aligned") != std::string::npos);
        CHECK(untouched(v));
        p.adapter.records[fcx_rec].host_ptr = host;
        p.owner.slots[fcx].ptr = host;
        p.adapter.records[fcx_rec].device_ptr = (uint8_t*)device + 4;
        CHECK(!dflash2_buffer_view_at_index(facts, p.plan, p.owner, p.adapter, fcx, v, err));
        CHECK(err.find("not aligned") != std::string::npos);
        CHECK(untouched(v));
        p.adapter.records[fcx_rec].device_ptr = device;
    }
    // A device extent that overlaps another live record.
    {
        Dflash2BufferView v = sentinel_view();
        void* const device = p.adapter.records[fcx_rec].device_ptr;
        p.adapter.records[fcx_rec].device_ptr = p.adapter.records[k0_rec].device_ptr;
        CHECK(!dflash2_buffer_view_at_index(facts, p.plan, p.owner, p.adapter, fcx, v, err));
        CHECK(err.find("overlaps") != std::string::npos);
        CHECK(untouched(v));
        p.adapter.records[fcx_rec].device_ptr = device;
    }
    // The pair still answers correctly after every table was restored.
    {
        Dflash2BufferView v;
        CHECK(dflash2_buffer_view_by_name(facts, p.plan, p.owner, p.adapter, "fcx", v, err));
        CHECK(err.empty());
        CHECK(v.host == p.owner.slots[fcx].ptr);
        CHECK(dflash2_buffer_view_by_name(facts, p.plan, p.owner, p.adapter, "ids", v, err));
        CHECK(v.mapped && v.host != v.device);
    }
    release(p);
}

// A pair that was never installed, in every partial state: no plan, no slots, no seam.
void test_uninitialised_pair() {
    const Dflash2BufferViewFacts facts;
    std::string err;
    Dflash2BufferView v = sentinel_view();

    Dflash2BufferPlan plan;
    Dflash2AllocAdapter adapter;
    Dflash2BufferOwner owner;
    CHECK(!dflash2_buffer_view_at_index(facts, plan, owner, adapter, 0, v, err));
    CHECK(err.find("outside a plan") != std::string::npos);
    CHECK(untouched(v));

    // A plan but no owner record: refused at the owner check, not at a slot read.
    Seam seam;
    Dflash2BufferPlanOptions opts;
    opts.max_tap_rows = 256;
    CHECK(dflash2_buffer_plan(published_config(), opts, plan, err));
    CHECK(!dflash2_buffer_view_by_name(facts, plan, owner, adapter, "fcx", v, err));
    CHECK(err.find("not initialised") != std::string::npos);
    CHECK(untouched(v));

    // An owner initialised and acquired, but an adapter that was never initialised: the record
    // table cannot match the plan.
    Dflash2AllocationHooks empty_hooks;
    CHECK(!dflash2_owner_init(owner, facts_for(256), plan, empty_hooks, err));
    CHECK(!err.empty());
    CHECK(!dflash2_buffer_view_by_name(facts, plan, owner, adapter, "fcx", v, err));
    CHECK(untouched(v));
}

} // namespace

int main() {
    test_resolution();
    test_eight_byte_min_alignment_on_real_plan();
    test_refusals();
    test_uninitialised_pair();
    if (g_failures == 0) {
        std::printf("test_dflash2_buffer_view: all checks passed\n");
        return 0;
    }
    std::fprintf(stderr, "test_dflash2_buffer_view: %d failure(s)\n", g_failures);
    return 1;
}