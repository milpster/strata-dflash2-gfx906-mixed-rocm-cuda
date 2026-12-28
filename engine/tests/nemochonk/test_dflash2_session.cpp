// engine/tests/nemochonk/test_dflash2_session.cpp
//
// Host-only (CUDA-free) checks for the DFlash2 draft buffer session in
// engine/src/nemochonk/nc_dflash2_session.hpp: the buffer plan for the target's Tmax, the
// allocation adapter and owner, one acquisition of every draft-owned buffer, the ring
// starting Empty, the fail-closed free-memory refusal, and parking on any free whose outcome
// could not be established. No CUDA, GPU, engine runtime, network or production service is
// used: the runtime seam is a fault-injecting CPU arena, and the owner and adapter are the
// real headers.
// =============================================================================
#include "../../src/nemochonk/nc_dflash2_session.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <utility>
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

struct Arena {
    uint8_t* mem = nullptr;
    size_t capacity = 0;
    size_t cursor = 0;
    int allocs = 0;
    int frees = 0;
    int fail_on_alloc = -1;
    Dflash2FreeOutcome free_outcome = Dflash2FreeOutcome::Freed;

    explicit Arena(size_t bytes) {
        capacity = bytes;
        mem = static_cast<uint8_t*>(::aligned_alloc(4096, ((bytes + 4095) / 4096) * 4096));
        if (mem == nullptr) std::abort();
    }
    ~Arena() { std::free(mem); }
    Arena(const Arena&) = delete;
    Arena& operator=(const Arena&) = delete;

    // First fit over blocks a release confirmed: a session may be installed more than once, and
    // a bump allocator alone would run out of arena on the second install. Only a free reported
    // Freed returns a block here, so a retried or unknown free can never hand the same bytes out
    // twice.
    std::vector<std::pair<size_t, size_t>> free_blocks;

    // An exact-size block is preferred, and only then any larger one. A second install repeats
    // the first one's request sequence, so exact matching reuses the whole arena instead of
    // drifting into fragmentation that a small test arena cannot absorb.
    void* take(uint64_t bytes, uint64_t align) {
        if (fail_on_alloc >= 0 && allocs == fail_on_alloc) return nullptr;
        long pick = -1;
        for (size_t i = 0; i < free_blocks.size(); ++i) {
            if (free_blocks[i].first % align != 0) continue;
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
        const size_t off = (size_t)((uint8_t*)ptr - mem);
        free_blocks.emplace_back(off, (size_t)bytes);
    }
};

struct Seam {
    Arena device{200u << 20};
    // The mapped side carries the 98304-byte staged embedding rows beside the small state
    // entries, and the arena is reused by a second install, so it holds both passes.
    Arena host{1u << 18};
    int device_now = 0;
    bool sync_ok = true;
    int device_frees = 0;
    int host_frees = 0;
    int syncs = 0;
};

void* seam_alloc_device(void* ctx, uint64_t bytes, int64_t* code) {
    Seam& s = *static_cast<Seam*>(ctx);
    void* p = s.device.take(bytes, 256);
    if (code) *code = p ? 0 : 1;
    return p;
}

// The runtime's mapped allocation is not told an alignment, so the double serves the largest
// alignment the published plan asks of any mapped entry; the owner checks the returned pointer
// against each entry's own field and would refuse a smaller answer.
void* seam_alloc_host(void* ctx, uint64_t bytes, int64_t* code) {
    Seam& s = *static_cast<Seam*>(ctx);
    void* p = s.host.take(bytes, nc_dflash2_buffer_host_stage_alignment_bytes);
    if (code) *code = p ? 0 : 1;
    return p;
}

bool seam_mapped(void* ctx, void* host_ptr, void** device_ptr) {
    (void)ctx;
    if (device_ptr) *device_ptr = host_ptr;
    return true;
}

Dflash2FreeOutcome seam_free_device(void* ctx, void* ptr, uint64_t bytes, int64_t*) {
    Seam& s = *static_cast<Seam*>(ctx);
    ++s.device_frees;
    if (s.device.free_outcome == Dflash2FreeOutcome::Freed && ptr != nullptr)
        s.device.give_back(ptr, bytes);
    return s.device.free_outcome;
}

Dflash2FreeOutcome seam_free_host(void* ctx, void* ptr, uint64_t bytes, int64_t*) {
    Seam& s = *static_cast<Seam*>(ctx);
    ++s.host_frees;
    if (s.host.free_outcome == Dflash2FreeOutcome::Freed && ptr != nullptr)
        s.host.give_back(ptr, bytes);
    return s.host.free_outcome;
}

// A free hook that always reports a completed free and touches nothing, used only to force
// the owner table and the adapter table apart: the owner then believes every slot was
// released while the adapter record stays as it was.
Dflash2FreeOutcome seam_always_freed(void*, void*, uint64_t) {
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

// Stand-in stream identities. The session stores them and never calls through them; the seam
// only counts synchronizations, so an address is all these need to be.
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

void test_install_and_release() {
    Seam seam;
    const Dflash2AllocOps ops = seam_ops(seam);
    Dflash2DraftSession session;
    std::string err;
    void* streams[2] = {&stream_a, &stream_b};
    const bool ok = session.init(published_config(), facts_for(1024), ops, streams, 2,
                                 4ull << 30, &stream_a, err);
    if (!ok) std::fprintf(stderr, "init error: %s", err.c_str());
    CHECK(ok);
    CHECK(session.installed);
    CHECK(!session.parked);
    CHECK(session.active());
    CHECK(session.ring.phase == Dflash2RingPhase::Empty);
    CHECK(session.cublas == &stream_a);
    CHECK(session.compute_stream == &stream_a);
    CHECK(session.copy_stream == &stream_b);
    CHECK(session.plan.max_tap_rows == 1024ULL);
    CHECK(session.plan.total_bytes == 213288380ULL);
    CHECK(session.plan.draft_owned_device_bytes == 181732608ULL);
    CHECK(session.plan.draft_owned_host_bytes == 98492ULL);
    CHECK(session.owner.owned_bytes ==
          session.plan.draft_owned_device_bytes + session.plan.draft_owned_host_bytes);
    size_t device_entries = 0;
    size_t host_entries = 0;
    for (const Dflash2BufferEntry& e : session.plan.entries) {
        if (e.ownership == Dflash2BufferOwnership::DraftDevice) ++device_entries;
        if (e.ownership == Dflash2BufferOwnership::DraftHostMapped) ++host_entries;
    }
    CHECK(seam.device.allocs == (int)device_entries);
    CHECK(seam.host.allocs == (int)host_entries);
    CHECK(session.adapter.streams.size() == 2);
    CHECK(session.adapter.expected_device == 0);
    const Dflash2DraftSessionRecords live = session.records();
    CHECK(live.adapter_live == device_entries + host_entries);
    CHECK(live.bound_slots == device_entries + host_entries);
    CHECK(live.unresolved_frees == 0);
    CHECK(live.pending_frees == 0);
    CHECK(!live.forward_open);

    session.ring.phase = Dflash2RingPhase::Committed;
    session.reset_ring();
    CHECK(session.ring.phase == Dflash2RingPhase::Empty);

    CHECK(session.release(err));
    CHECK(!session.installed);
    CHECK(!session.holds_records());
    CHECK(session.records().adapter_live == 0);
    CHECK(seam.device_frees == (int)device_entries);
    CHECK(seam.host_frees == (int)host_entries);
    CHECK(session.release(err));
}

void test_device_local_state_fact_shapes_the_plan() {
    // The probe's device-state opt-in is a plan fact: the session turns it into the plan option, so
    // the plan the session validates is the one source of truth for the gate.
    Seam seam;
    const Dflash2AllocOps ops = seam_ops(seam);
    Dflash2DraftSession session;
    std::string err;
    void* streams[2] = {&stream_a, &stream_b};
    Dflash2OwnerFacts facts = facts_for(1024);
    facts.device_local_state = true;
    if (!session.init(published_config(), facts, ops, streams, 2, 4ull << 30, &stream_a, err)) {
        std::fprintf(stderr, "init error: %s", err.c_str());
        ++g_failures;
        return;
    }
    CHECK(session.plan.draft_owned_device_bytes == 181732732ULL);
    CHECK(session.plan.draft_owned_host_bytes == 98368ULL);
    const Dflash2BufferEntry* seq = nullptr;
    const Dflash2BufferEntry* probs = nullptr;
    for (const Dflash2BufferEntry& e : session.plan.entries) {
        if (e.name == "seq") seq = &e;
        if (e.name == "probs") probs = &e;
    }
    CHECK(seq != nullptr && probs != nullptr);
    if (seq && probs) {
        CHECK(seq->ownership == Dflash2BufferOwnership::DraftDevice);
        CHECK(probs->ownership == Dflash2BufferOwnership::DraftDevice);
        CHECK(seq->bytes == 64ULL && probs->bytes == 60ULL);
    }
    // seq/probs were acquired as device buffers, so the device frees one more entry than in the
    // default plan and host frees one fewer.
    size_t device_entries = 0;
    size_t host_entries = 0;
    for (const Dflash2BufferEntry& e : session.plan.entries) {
        if (e.ownership == Dflash2BufferOwnership::DraftDevice) ++device_entries;
        if (e.ownership == Dflash2BufferOwnership::DraftHostMapped) ++host_entries;
    }
    CHECK(seam.device.allocs == (int)device_entries);
    CHECK(seam.host.allocs == (int)host_entries);
    CHECK(host_entries == 2ULL);
    CHECK(session.release(err));
    CHECK(seam.device_frees == (int)device_entries);
    CHECK(seam.host_frees == (int)host_entries);
    CHECK(!session.holds_records());
}

void test_free_memory_refusal() {
    Seam seam;
    const Dflash2AllocOps ops = seam_ops(seam);
    Dflash2DraftSession session;
    std::string err;
    void* streams[2] = {&stream_a, &stream_b};
    const uint64_t need = 181732608ULL;
    CHECK(!session.init(published_config(), facts_for(1024), ops, streams, 2, need - 1, nullptr,
                        err));
    CHECK(err.find("insufficient free device memory") != std::string::npos);
    CHECK(!session.installed);
    CHECK(!session.holds_records());
    CHECK(seam.device.allocs == 0);
    CHECK(seam.host.allocs == 0);
    CHECK(seam.device_frees == 0);
    CHECK(seam.host_frees == 0);
}

void test_environment_refusals() {
    Seam seam;
    const Dflash2AllocOps ops = seam_ops(seam);
    std::string err;
    void* streams[2] = {&stream_a, &stream_b};
    {
        Dflash2DraftSession s;
        Dflash2OwnerFacts f = facts_for(1024);
        f.capture_enabled = false;
        CHECK(!s.init(published_config(), f, ops, streams, 2, 4ull << 30, nullptr, err));
        CHECK(err.find("capture") != std::string::npos);
        CHECK(seam.device.allocs == 0);
    }
    {
        Dflash2DraftSession s;
        Dflash2OwnerFacts f = facts_for(1024);
        f.allocation_device = 1;
        CHECK(!s.init(published_config(), f, ops, streams, 2, 4ull << 30, nullptr, err));
        CHECK(err.find("does not match compute device") != std::string::npos);
    }
    {
        Dflash2DraftSession s;
        CHECK(!s.init(published_config(), facts_for(0), ops, streams, 2, 4ull << 30, nullptr, err));
        CHECK(err.find("Tmax") != std::string::npos);
    }
    {
        Dflash2DraftSession s;
        Dflash2OwnerFacts f = facts_for(1024);
        f.gpu_count = 2;
        CHECK(!s.init(published_config(), f, ops, streams, 2, 4ull << 30, nullptr, err));
        CHECK(err.find("single GPU") != std::string::npos);
    }
    {
        Dflash2DraftSession s;
        CHECK(!s.init(published_config(), facts_for(1024), ops, nullptr, 0, 4ull << 30, nullptr,
                      err));
        CHECK(!err.empty());
    }
    // One stream is refused, not accepted: the session stores a copy stream for a future
    // draft, and accepting a single stream would leave that member null until a release
    // tried to quiesce it.
    {
        Dflash2DraftSession s;
        CHECK(!s.init(published_config(), facts_for(1024), ops, streams, 1, 4ull << 30, nullptr,
                      err));
        if (err.find("both consuming streams") == std::string::npos)
            std::fprintf(stderr, "unexpected stream error: %s\n", err.c_str());
        CHECK(err.find("both consuming streams") != std::string::npos);
        CHECK(!s.installed);
        CHECK(!s.holds_records());
    }
    CHECK(seam.device.allocs == 0);
    CHECK(seam.device_frees == 0);
}

void test_unverifiable_free_parks() {
    Seam seam;
    seam.device.free_outcome = Dflash2FreeOutcome::Unknown;
    const Dflash2AllocOps ops = seam_ops(seam);
    Dflash2DraftSession session;
    std::string err;
    void* streams[2] = {&stream_a, &stream_b};
    CHECK(session.init(published_config(), facts_for(256), ops, streams, 2, 4ull << 30, nullptr,
                       err));
    CHECK(session.active());
    CHECK(!session.release(err));
    CHECK(session.parked);
    CHECK(session.installed);
    CHECK(!session.active());
    CHECK(session.holds_records());
    const int device_frees_first = seam.device_frees;
    const int host_frees_first = seam.host_frees;
    CHECK(device_frees_first > 0);
    const Dflash2DraftSessionRecords rec = session.records();
    CHECK(rec.unresolved_frees > 0);
    CHECK(rec.adapter_parked > 0);
    session.ring.phase = Dflash2RingPhase::Committed;
    session.reset_ring();
    CHECK(session.ring.phase == Dflash2RingPhase::Committed);

    const int syncs_first = seam.syncs;
    std::string again;
    CHECK(!session.release(again));
    CHECK(seam.device_frees == device_frees_first);
    CHECK(seam.host_frees == host_frees_first);
    CHECK(again == err);
    // A parked session does not reach the owner again: no second synchronization and no
    // second free attempt, which is what keeps an unknown outcome from being freed twice.
    CHECK(seam.syncs == syncs_first);
}

void test_acquire_failure_paths() {
    {
        Seam seam;
        seam.device.fail_on_alloc = 3;
        const Dflash2AllocOps ops = seam_ops(seam);
        Dflash2DraftSession session;
        std::string err;
        void* streams[2] = {&stream_a, &stream_b};
        CHECK(!session.init(published_config(), facts_for(256), ops, streams, 2, 4ull << 30,
                            nullptr, err));
        CHECK(!session.installed);
        CHECK(!session.holds_records());
        CHECK(seam.device_frees == 3);
    }
    {
        Seam seam;
        seam.device.fail_on_alloc = 3;
        seam.device.free_outcome = Dflash2FreeOutcome::Unknown;
        const Dflash2AllocOps ops = seam_ops(seam);
        Dflash2DraftSession session;
        std::string err;
        void* streams[2] = {&stream_a, &stream_b};
        CHECK(!session.init(published_config(), facts_for(256), ops, streams, 2, 4ull << 30,
                            nullptr, err));
        CHECK(session.installed);
        CHECK(session.parked);
        CHECK(session.holds_records());
        CHECK(session.records().adapter_parked > 0);
    }
}

// X1 (reviewer): a second install on the same object must leave the ring Empty. The first
// release clears installed but not the ring, so a re-init that merely flipped installed back to
// true would carry the previous commit forward, and a later draft would read rows the new
// session never committed. The failure path matters too: a refused init leaves installed false
// and no records, which is exactly the state a retry is allowed from.
void test_reinit_resets_ring() {
    Seam seam;
    const Dflash2AllocOps ops = seam_ops(seam);
    Dflash2DraftSession session;
    std::string err;
    void* streams[2] = {&stream_a, &stream_b};

    CHECK(session.init(published_config(), facts_for(256), ops, streams, 2, 4ull << 30, nullptr,
                       err));
    CHECK(session.active());
    CHECK(session.ring.phase == Dflash2RingPhase::Empty);
    session.ring.phase = Dflash2RingPhase::Committed;
    session.ring.from = 0;
    session.ring.end = 96;
    session.ring.taps_fresh = true;
    session.ring.draft_complete = true;
    CHECK(session.ring.phase == Dflash2RingPhase::Committed);

    CHECK(session.release(err));
    CHECK(!session.installed);
    // release() deliberately leaves the ring alone, so the stale commit is still there now.
    CHECK(session.ring.phase == Dflash2RingPhase::Committed);

    const bool re = session.init(published_config(), facts_for(256), ops, streams, 2,
                                 4ull << 30, nullptr, err);
    if (!re) std::fprintf(stderr, "re-init error: %s\n", err.c_str());
    CHECK(re);
    CHECK(session.active());
    CHECK(session.ring.phase == Dflash2RingPhase::Empty);
    CHECK(session.ring.from == 0);
    CHECK(session.ring.end == 0);
    CHECK(!session.ring.taps_fresh);
    CHECK(!session.ring.draft_complete);
    CHECK(session.ring.poison == Dflash2RingPoisonCause::None);

    // The retry-after-refusal path, on one object: refused for headroom, then accepted by the
    // same object with the shortfall corrected. This is the claim the header documents - the
    // adapter and owner stay initialised but empty, which is the state their own init accepts.
    CHECK(session.release(err));
    CHECK(!session.installed);
    session.ring.phase = Dflash2RingPhase::DraftDirty;
    session.ring.draft_started = true;
    CHECK(!session.init(published_config(), facts_for(256), ops, streams, 2, 176ULL, nullptr,
                        err));
    CHECK(err.find("insufficient free device memory") != std::string::npos);
    CHECK(!session.installed);
    CHECK(!session.holds_records());
    // Initialised but empty: the adapter names every draft-owned entry and omits the borrowed
    // tap ring, the owner has a slot for each plan entry, and neither holds a byte.
    CHECK(session.adapter.records.size() == session.owner.slots.size() - 1);
    CHECK(session.owner.owned_bytes == 0);
    CHECK(session.adapter.expected_device == 0);
    CHECK(session.init(published_config(), facts_for(256), ops, streams, 2, 4ull << 30, nullptr,
                       err));
    CHECK(session.active());
    CHECK(session.ring.phase == Dflash2RingPhase::Empty);
    CHECK(session.ring.from == 0);
    CHECK(session.ring.end == 0);
    CHECK(!session.ring.taps_fresh);
    CHECK(!session.ring.draft_started);
    CHECK(!session.ring.draft_complete);
}

// A stream synchronization failure must park before any free is attempted: the device may
// still be reading the buffers, so no pointer may be handed to the free hook at all.
void test_sync_failure_parks_before_freeing() {
    Seam seam;
    seam.sync_ok = false;
    const Dflash2AllocOps ops = seam_ops(seam);
    Dflash2DraftSession session;
    std::string err;
    void* streams[2] = {nullptr, nullptr};
    CHECK(session.init(published_config(), facts_for(256), ops, streams, 2, 4ull << 30, nullptr,
                       err));
    CHECK(session.active());
    CHECK(seam.syncs == 0);
    CHECK(!session.release(err));
    CHECK(session.parked);
    CHECK(!session.active());
    // The first failing stream stops the pass: the second is never touched, because a
    // release must free nothing unless every stream is known idle.
    CHECK(seam.syncs == 1);
    if (!err.empty() && err.find("synchronization") == std::string::npos)
        std::fprintf(stderr, "unexpected sync error: %s\n", err.c_str());
    CHECK(err.find("synchronization") != std::string::npos);
    // Nothing was freed, and every slot is still owned: an unsynchronized stream must never
    // be followed by a free, so the park keeps the memory rather than guessing it is idle.
    CHECK(seam.device_frees == 0);
    CHECK(seam.host_frees == 0);
    CHECK(session.owner.owned_bytes ==
          session.plan.draft_owned_device_bytes + session.plan.draft_owned_host_bytes);
    seam.sync_ok = true;
    const int syncs_before = seam.syncs;
    std::string again;
    CHECK(!session.release(again));
    CHECK(seam.syncs == syncs_before);
    CHECK(seam.device_frees == 0);
}

// The release() guard for the case where the owner reports a complete release but the
// adapter table still names a record. The two tables are written by the same acquisition,
// so this cannot arise from the public calls; the state is forced here to prove the guard
// runs. The adapter record is flipped to Unresolved, which is the state that must never be
// reported as released.
void test_release_refuses_when_tables_disagree() {
    Seam seam;
    const Dflash2AllocOps ops = seam_ops(seam);
    Dflash2DraftSession session;
    std::string err;
    void* streams[2] = {&stream_a, &stream_b};
    CHECK(session.init(published_config(), facts_for(256), ops, streams, 2, 4ull << 30, nullptr,
                       err));
    CHECK(session.active());
    CHECK(!session.adapter.records.empty());
    session.adapter.records[0].state = Dflash2AllocRecordState::Unresolved;
    session.owner.hooks.release = &seam_always_freed;
    CHECK(session.holds_records());
    CHECK(!session.release(err));
    CHECK(session.parked);
    CHECK(!session.active());
    if (err.find("records remain") == std::string::npos)
        std::fprintf(stderr, "unexpected release error: %s\n", err.c_str());
    CHECK(err.find("records remain") != std::string::npos);
    const int frees = seam.device_frees + seam.host_frees;
    std::string again;
    CHECK(!session.release(again));
    CHECK(seam.device_frees + seam.host_frees == frees);
}

// The absorb workspace is resolved from the owner's own slot table, so a pointer only comes back
// for a buffer the owner bound as Owned. Every entry the launch reads or writes must appear, and a
// session that was never installed, or was parked, must resolve nothing at all.
void test_workspace_resolves_every_absorb_buffer() {
    Seam seam;
    const Dflash2AllocOps ops = seam_ops(seam);
    void* streams[2] = {&stream_a, &stream_b};
    std::string err;
    Dflash2DraftSession session;
    Dflash2SessionWorkspace ws;
    // Refused before install: nothing is bound, so there is nothing a launch may read.
    CHECK(!session.workspace(ws, err));
    CHECK(err.find("installed, unparked") != std::string::npos);
    CHECK(ws.fcx == nullptr && ws.kv_abs == nullptr);

    CHECK(session.init(published_config(), facts_for(256), ops, streams, 2, 4ull << 30, nullptr,
                       err));
    CHECK(session.active());
    CHECK(session.workspace(ws, err));
    CHECK(err.empty());
    CHECK(ws.fcx != nullptr && ws.hctx != nullptr && ws.kv_abs != nullptr);
    // The byte figures are the planned sizes the absorb validation compares a workspace against,
    // not the rows a slice touched.
    size_t fcx_index = 0;
    size_t kv_abs_index = 0;
    for (size_t i = 0; i < session.plan.entries.size(); ++i) {
        if (session.plan.entries[i].name == "fcx") fcx_index = i;
        if (session.plan.entries[i].name == "kv_abs") kv_abs_index = i;
    }
    CHECK(ws.fcx_bytes == session.plan.entries[fcx_index].bytes);
    CHECK(ws.kv_abs_bytes == session.plan.entries[kv_abs_index].bytes);
    // Every ring pair, and each one is the owner's own pointer rather than a second allocation.
    for (int i = 0; i < nc_dflash2_layers; ++i) {
        CHECK(ws.k_ring[i] != nullptr && ws.v_ring[i] != nullptr);
        CHECK(ws.k_ring[i] != ws.v_ring[i]);
        CHECK(ws.k_ring_bytes[i] > 0 && ws.v_ring_bytes[i] > 0);
    }
    // The five pairs are distinct buffers, so a launch cannot write one layer's ring into another's.
    for (int i = 0; i < nc_dflash2_layers; ++i) {
        for (int j = i + 1; j < nc_dflash2_layers; ++j) {
            CHECK(ws.k_ring[i] != ws.k_ring[j]);
            CHECK(ws.v_ring[i] != ws.v_ring[j]);
        }
    }
    // Nothing the target owns appears here: the tap ring is borrowed per forward, never resolved.
    for (int i = 0; i < nc_dflash2_layers; ++i) {
        CHECK(ws.k_ring[i] != ws.fcx && ws.k_ring[i] != ws.hctx && ws.k_ring[i] != ws.kv_abs);
    }

    // A slot the owner no longer holds as Owned is refused, naming the entry, and nothing is
    // written: a launch must never start from a half-resolved workspace.
    session.owner.slots[fcx_index].state = Dflash2BufferState::Unbound;
    Dflash2SessionWorkspace bad;
    bad.fcx = &seam;
    CHECK(!session.workspace(bad, err));
    CHECK(err.find("fcx") != std::string::npos);
    CHECK(bad.fcx == &seam);
    session.owner.slots[fcx_index].state = Dflash2BufferState::Owned;
    CHECK(session.workspace(bad, err));
    CHECK(bad.fcx == ws.fcx);
}

// ring_ready_at is the one question a caller asks before absorbing a prompt from cur_pos(): does the
// ring describe exactly the prefix the KV cache already holds? A parked or uninstalled session, a
// poisoned ring, work in flight and any other committed end must all answer no, because each of them
// would publish a span with rows nothing absorbed.
void test_ring_ready_only_at_the_committed_end() {
    Seam seam;
    const Dflash2AllocOps ops = seam_ops(seam);
    void* streams[2] = {&stream_a, &stream_b};
    std::string err;
    Dflash2DraftSession session;
    CHECK(!session.ring_ready_at(0));
    CHECK(session.init(published_config(), facts_for(256), ops, streams, 2, 4ull << 30, nullptr,
                       err));
    CHECK(session.active());
    // Empty: from = end = 0, so only position 0 continues it.
    CHECK(session.ring.phase == Dflash2RingPhase::Empty);
    CHECK(session.ring_ready_at(0));
    CHECK(!session.ring_ready_at(1));
    // Committed at 12: 0..11 are absorbed, so 12 continues the span and nothing else does.
    session.ring.phase = Dflash2RingPhase::Committed;
    session.ring.end = 12;
    session.ring.from = 4;
    CHECK(session.ring_ready_at(12));
    CHECK(!session.ring_ready_at(11));
    CHECK(!session.ring_ready_at(13));
    CHECK(!session.ring_ready_at(0));
    // Work in flight is never a continuation point, whatever end says.
    session.ring.taps_fresh = true;
    CHECK(!session.ring_ready_at(12));
    session.ring.taps_fresh = false;
    session.ring.absorb_launched = true;
    CHECK(!session.ring_ready_at(12));
    session.ring.absorb_launched = false;
    session.ring.draft_started = true;
    CHECK(!session.ring_ready_at(12));
    session.ring.draft_started = false;
    session.ring.draft_residue = true;
    CHECK(!session.ring_ready_at(12));
    session.ring.draft_residue = false;
    // A floor above the end is not a span at all.
    session.ring.from = 13;
    CHECK(!session.ring_ready_at(12));
    session.ring.from = 4;
    CHECK(session.ring_ready_at(12));
    // A dirty draft block and a pending absorb are phases, not continuation points.
    session.ring.phase = Dflash2RingPhase::DraftDirty;
    CHECK(!session.ring_ready_at(12));
    session.ring.phase = Dflash2RingPhase::PendingAbsorb;
    CHECK(!session.ring_ready_at(12));
    // Poisoned: end keeps its record value, and that record is exactly what must not be continued.
    session.ring.phase = Dflash2RingPhase::Poisoned;
    session.ring.poison = Dflash2RingPoisonCause::StreamFailure;
    CHECK(!session.ring_ready_at(12));
    // reset_ring clears it for an active session only, and then position 0 is the only answer again.
    session.reset_ring();
    CHECK(session.ring.phase == Dflash2RingPhase::Empty);
    CHECK(session.ring_ready_at(0));

    // A parked session answers no at every position: its free outcomes are unknown, so its ring is
    // not a description of anything.
    session.parked = true;
    CHECK(!session.ring_ready_at(0));
    CHECK(!session.ring_ready_at(12));
    session.parked = false;
    CHECK(session.ring_ready_at(0));
    Dflash2SessionWorkspace ws;
    CHECK(session.workspace(ws, err));
    CHECK(session.release(err));
}

// The readiness classification is what lets a caller tell a capture-only run from a session that is
// present but cannot absorb. Only "no session at all" is benign; every other non-Ready answer is a
// present-but-unready session that must be refused out loud, because the run would otherwise return
// a normal answer with none of the draft state it was configured for.
void test_absorb_state_names_every_refusal() {
    Seam seam;
    const Dflash2AllocOps ops = seam_ops(seam);
    void* streams[2] = {&stream_a, &stream_b};
    std::string err;
    Dflash2DraftSession session;

    // Absent: benign, and the only value a caller may silently proceed from.
    CHECK(session.prompt_absorb_state(true, true, 0) == Dflash2PromptAbsorbState::NotInstalled);
    CHECK(dflash2_prompt_absorb_state_benign(Dflash2PromptAbsorbState::NoSession));
    CHECK(!dflash2_prompt_absorb_state_benign(Dflash2PromptAbsorbState::NotInstalled));

    CHECK(session.init(published_config(), facts_for(256), ops, streams, 2, 4ull << 30, nullptr,
                       err));
    // Ready needs all three: the caller's own two facts and a ring that ends at cur_pos.
    CHECK(session.prompt_absorb_state(false, true, 0) == Dflash2PromptAbsorbState::WeightsNotLoaded);
    CHECK(session.prompt_absorb_state(true, false, 0) == Dflash2PromptAbsorbState::TapsDisabled);
    CHECK(session.prompt_absorb_state(true, true, 0) == Dflash2PromptAbsorbState::Ready);
    CHECK(dflash2_prompt_absorb_state_benign(Dflash2PromptAbsorbState::Ready));
    // A ring that ends somewhere else is not continuable from here, and neither is a negative
    // position or one that cannot be a ring offset at all.
    CHECK(session.prompt_absorb_state(true, true, 1) ==
          Dflash2PromptAbsorbState::RingNotContinuable);
    CHECK(session.prompt_absorb_state(true, true, -1) ==
          Dflash2PromptAbsorbState::RingNotContinuable);
    CHECK(session.prompt_absorb_state(true, true, (int64_t)UINT32_MAX + 1) ==
          Dflash2PromptAbsorbState::RingNotContinuable);
    session.ring.phase = Dflash2RingPhase::Committed;
    session.ring.end = 8;
    CHECK(session.prompt_absorb_state(true, true, 8) == Dflash2PromptAbsorbState::Ready);
    CHECK(session.prompt_absorb_state(true, true, 4) ==
          Dflash2PromptAbsorbState::RingNotContinuable);
    // A poisoned ring is not continuable whatever its record says.
    session.ring.phase = Dflash2RingPhase::Poisoned;
    session.ring.poison = Dflash2RingPoisonCause::StreamFailure;
    CHECK(session.prompt_absorb_state(true, true, 8) ==
          Dflash2PromptAbsorbState::RingNotContinuable);
    session.reset_ring();
    // Parked outranks every other cause: the buffers themselves are of unknown fate, so no fact
    // about weights, taps or the ring can make this request safe.
    session.parked = true;
    session.park_reason = "free outcome unknown";
    CHECK(session.prompt_absorb_state(true, true, 0) == Dflash2PromptAbsorbState::Parked);
    CHECK(session.prompt_absorb_state(false, false, 99) == Dflash2PromptAbsorbState::Parked);
    session.parked = false;
    CHECK(session.prompt_absorb_state(true, true, 0) == Dflash2PromptAbsorbState::Ready);
    // Every cause has a name, because that name is what the operator is told.
    for (int i = 0; i <= (int)Dflash2PromptAbsorbState::RingNotContinuable; ++i) {
        const char* name = dflash2_prompt_absorb_state_name((Dflash2PromptAbsorbState)i);
        CHECK(name != nullptr && name[0] != '\0');
        CHECK(std::string(name) != "unknown");
    }
    CHECK(session.release(err));
}

// A forward that failed after it began writing leaves target rows of unknown content and a ring that
// no longer describes what the KV cache holds. The record is sticky, keeps the failing call's own
// text, and is cleared only by a reset to a verified empty baseline.
void test_forward_failure_is_sticky_until_a_verified_reset() {
    Seam seam;
    const Dflash2AllocOps ops = seam_ops(seam);
    void* streams[2] = {&stream_a, &stream_b};
    std::string err;
    Dflash2DraftSession session;
    CHECK(session.init(published_config(), facts_for(256), ops, streams, 2, 4ull << 30, nullptr,
                       err));
    CHECK(session.prompt_absorb_state(true, true, 0) == Dflash2PromptAbsorbState::Ready);

    session.ring.phase = Dflash2RingPhase::Committed;
    session.ring.end = 16;
    session.note_forward_failure("CUDA error at nc_engine.cu:5266: an illegal memory access");
    CHECK(session.forward_failed);
    CHECK(session.forward_failed_reason.find("illegal memory access") != std::string::npos);
    // Poisoned as well, so even a caller that only consults ring_ready_at is answered no.
    CHECK(session.ring.phase == Dflash2RingPhase::Poisoned);
    CHECK(!session.ring_ready_at(16));
    CHECK(session.prompt_absorb_state(true, true, 16) == Dflash2PromptAbsorbState::ForwardFailed);
    CHECK(!dflash2_prompt_absorb_state_benign(Dflash2PromptAbsorbState::ForwardFailed));
    // The first reason is the one kept: it describes the state the device was left in, and a later
    // failure is a consequence of it.
    session.note_forward_failure("CUDA error at nc_engine.cu:5278: a second failure");
    CHECK(session.forward_failed_reason.find("illegal memory access") != std::string::npos);
    // A ring reset does not repair the target: the ring describes the draft's span, not the KV rows
    // the failed forward wrote, so the record must survive it.
    session.reset_ring();
    CHECK(session.forward_failed);
    CHECK(session.prompt_absorb_state(true, true, 0) == Dflash2PromptAbsorbState::ForwardFailed);
    // Only the verified empty baseline clears it, and then the session is usable again at position 0.
    session.clear_forward_failure();
    CHECK(!session.forward_failed);
    CHECK(session.forward_failed_reason.empty());
    CHECK(session.prompt_absorb_state(true, true, 0) == Dflash2PromptAbsorbState::Ready);
    // The call is idempotent and harmless on a healthy session.
    session.clear_forward_failure();
    CHECK(!session.forward_failed);
    // A parked session never takes the record either: its free outcomes are unknown, and a note
    // that changed its state would be a second claim on top of that.
    session.parked = true;
    session.note_forward_failure("late failure");
    CHECK(!session.forward_failed);
    CHECK(session.prompt_absorb_state(true, true, 0) == Dflash2PromptAbsorbState::Parked);
}
void test_destructor_does_not_free() {
    Seam seam;
    const Dflash2AllocOps ops = seam_ops(seam);
    void* streams[2] = {&stream_a, &stream_b};
    std::string err;
    {
        Dflash2DraftSession session;
        CHECK(session.init(published_config(), facts_for(256), ops, streams, 2, 4ull << 30,
                           nullptr, err));
        CHECK(session.active());
    }
    CHECK(seam.device_frees == 0);
    CHECK(seam.host_frees == 0);
}

} // namespace

int main() {
    // Each case reports its own verdict, so a case that fails some checks cannot print a PASS
    // line under a mutation and be mistaken for a survivor at a glance.
    struct Case {
        const char* label;
        void (*fn)();
    };
    const Case cases[] = {
        {"install: plan for Tmax, one acquire, ring Empty, release frees every owned entry once",
         test_install_and_release},
        {"free-memory refusal happens before the first allocation and frees nothing",
         test_free_memory_refusal},
        {"the device-local state fact shapes the plan and its allocation counts",
         test_device_local_state_fact_shapes_the_plan},
        {"capture, device, Tmax, GPU count and stream refusals install nothing",
         test_environment_refusals},
        {"an unverifiable free parks the session: no retry, no ring reset, records kept",
         test_unverifiable_free_parks},
        {"acquire failure rolls back cleanly, or parks when a rollback free is unproven",
         test_acquire_failure_paths},
        {"an owner release that leaves an adapter record behind is refused and parked",
         test_release_refuses_when_tables_disagree},
        {"a stream synchronization failure parks before freeing and is not retried",
         test_sync_failure_parks_before_freeing},
        {"a re-initialised session leaves the ring Empty, never a stale commit",
         test_reinit_resets_ring},
        {"the absorb workspace resolves fcx, hctx, kv_abs and the five ring pairs from the owner",
         test_workspace_resolves_every_absorb_buffer},
        {"the ring only continues from its own committed end, and never from a poisoned state",
         test_ring_ready_only_at_the_committed_end},
        {"an absent session is benign, every present-but-unready cause is named and refused",
         test_absorb_state_names_every_refusal},
        {"a failed forward is sticky, keeps its own text, and clears only on a verified reset",
         test_forward_failure_is_sticky_until_a_verified_reset},
        {"destroying an owner that still holds buffers frees nothing", test_destructor_does_not_free},
    };
    const size_t total = sizeof(cases) / sizeof(cases[0]);
    for (size_t i = 0; i < total; ++i) {
        const int before = g_failures;
        cases[i].fn();
        std::printf("[%s %zu/%zu] %s\n", g_failures == before ? "PASS" : "FAILED", i + 1,
                    total, cases[i].label);
    }
    if (g_failures != 0) {
        std::fprintf(stderr, "FAIL: dflash2 draft session (%d failed checks)\n", g_failures);
        return 1;
    }
    std::puts("PASS: test_dflash2_session");
    return 0;
}