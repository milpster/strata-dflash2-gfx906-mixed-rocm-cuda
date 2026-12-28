// engine/tests/nemochonk/test_dflash2_draft_step.cpp
//
// Host-only (CUDA-free) checks for the fixed 16-row linear DFlash2 draft step in
// engine/include/strata/nemochonk/nc_dflash2_draft_step.hpp. The ring and the compose
// state are the real host implementations advanced through real transitions; every
// device stage is a recording double that can fail or throw on demand; the two mapped
// host views and the staged rows are real arrays, so the publish/acquire and aliasing
// story is exercised end to end.
// =============================================================================

#include "strata/nemochonk/nc_dflash2_draft_step.hpp"

#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>

using namespace strata::nemochonk;

namespace {

int g_failures = 0;

#define CHECK(cond) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        ++g_failures; \
    } \
} while (0)

constexpr uintptr_t kResidBase = 0x1000000000ULL;
constexpr uintptr_t kXBase = 0x1010000000ULL;
constexpr uintptr_t kXcBase = 0x1020000000ULL;
constexpr uintptr_t kDynBase = 0x1030000000ULL;
constexpr uintptr_t kQkvBase = 0x1040000000ULL;
constexpr uintptr_t kQBase = 0x1050000000ULL;
constexpr uintptr_t kPmBase = 0x1060000000ULL;
constexpr uintptr_t kPlBase = 0x1070000000ULL;
constexpr uintptr_t kPoBase = 0x1080000000ULL;
constexpr uintptr_t kAttnBase = 0x1090000000ULL;
constexpr uintptr_t kYBase = 0x10A0000000ULL;
constexpr uintptr_t kGuBase = 0x10B0000000ULL;
constexpr uintptr_t kActBase = 0x10C0000000ULL;
constexpr uintptr_t kRingsBase = 0x1100000000ULL;
constexpr uintptr_t kEmbRowsBase = 0x1300000000ULL;
constexpr uintptr_t kLogitsBase = 0x1400000000ULL;
constexpr uintptr_t kHidBase = 0x1500000000ULL;
constexpr uintptr_t kPvalBase = 0x1600000000ULL;
constexpr uintptr_t kPidBase = 0x1610000000ULL;
constexpr uintptr_t kTvalBase = 0x1620000000ULL;
constexpr uintptr_t kTidBase = 0x1630000000ULL;
constexpr uintptr_t kSeqAliasBase = 0x1700000000ULL;
constexpr uintptr_t kProbsAliasBase = 0x1710000000ULL;
constexpr uintptr_t kHeadStorageBase = 0x3000000000ULL;
constexpr uintptr_t kSlabBase = 0x4000000000ULL;

constexpr uint64_t kHprojWeightOffset = 94371840ULL;
constexpr uint64_t kPredCodebookOffset = 95944704ULL;
constexpr uint64_t kSuccCodebookOffset = 230162432ULL;
constexpr uint64_t kSlabBytes = 1843440128ULL;

constexpr int kMaxChunk = 256;
constexpr uint32_t kAnchor = 2000;
constexpr int kPending = 4242;

uint8_t* fake_ptr(uintptr_t p) { return reinterpret_cast<uint8_t*>(p); }
const void* fake_cptr(uintptr_t p) { return reinterpret_cast<const void*>(p); }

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

void set_linear(Dflash2BlockLinearActuals& a, const void* bf16, int64_t rows, int64_t cols) {
    a.bf16 = bf16;
    a.raw = nullptr;
    a.e8m0 = nullptr;
    a.rows = rows;
    a.cols = cols;
    a.qtype = NcQuantType::BF16;
    a.is_fp8 = false;
}

struct Fixture {
    Dflash2Config cfg;
    Dflash2BufferPlan plan;
    Dflash2BlockWeightsActuals weights;
    Dflash2BlockBufferActuals shared;
    Dflash2ComposeRingActuals rings[nc_dflash2_layers];
    Dflash2ComposeEmbedActuals embed;
    Dflash2EmbeddingSource embed_table;
    Dflash2TargetBindFacts head_facts;
    Dflash2HeadWeightActuals head_weight;
    Dflash2HeadBufferActuals head_buffers;
    Dflash2HprojWeightActuals hproj_weight;
    Dflash2HprojBufferActuals hproj_buffers;
    Dflash2SelectorCodebookActuals codebooks;
    Dflash2SelectorBufferActuals selector;
    Dflash2DraftStepViews views;
    Dflash2DraftStepFacts facts;
    Dflash2DraftStepStaging staging;
    Dflash2DraftStepMapped mapped;

    // Plain arrays, not std::vector: the container's own fill loop trips the integer
    // sanitizer inside libstdc++, which would hide findings in this test's code.
    std::unique_ptr<uint16_t[]> host_rows;
    std::unique_ptr<uint32_t[]> seq_host;
    std::unique_ptr<float[]> probs_host;
    // Host memory standing in for the two device buffers, so a copy-back run has a
    // real second range to copy from and an alias run has one range behind both views.
    std::unique_ptr<uint32_t[]> seq_device_store;
    std::unique_ptr<float[]> probs_device_store;
};

Fixture make_fixture(int max_chunk = kMaxChunk) {
    Fixture f;
    f.cfg = published_config();

    const auto ring_bytes = [](int layer) -> uint64_t {
        return (layer == 4 ? 16512ULL : 4224ULL) * 1024ULL * 2ULL;
    };
    for (int i = 0; i < nc_dflash2_layers; ++i) {
        f.rings[i].k_ring = fake_ptr(kRingsBase + (uintptr_t)i * 0x10000000ULL);
        f.rings[i].k_ring_bytes = ring_bytes(i);
        f.rings[i].v_ring = fake_ptr(kRingsBase + 0x08000000ULL + (uintptr_t)i * 0x10000000ULL);
        f.rings[i].v_ring_bytes = ring_bytes(i);
    }

    f.shared.resid = fake_ptr(kResidBase);
    f.shared.resid_bytes = 16ULL * 3072ULL * 4ULL;
    f.shared.x = fake_ptr(kXBase);
    f.shared.x_bytes = 98304ULL;
    f.shared.xc = fake_ptr(kXcBase);
    f.shared.xc_bytes = 98304ULL;
    f.shared.dyn = fake_ptr(kDynBase);
    f.shared.dyn_bytes = 16ULL * 1536ULL * 2ULL;
    f.shared.qkv = fake_ptr(kQkvBase);
    f.shared.qkv_bytes = 16ULL * 5120ULL * 2ULL;
    f.shared.q = fake_ptr(kQBase);
    f.shared.q_bytes = 98304ULL;
    f.shared.pm = fake_ptr(kPmBase);
    f.shared.pm_bytes = 24ULL * 16ULL * 130ULL * 4ULL;
    f.shared.pl = fake_ptr(kPlBase);
    f.shared.pl_bytes = 24ULL * 16ULL * 130ULL * 4ULL;
    f.shared.po = fake_ptr(kPoBase);
    f.shared.po_bytes = 24ULL * 16ULL * 130ULL * 128ULL * 4ULL;
    f.shared.attn = fake_ptr(kAttnBase);
    f.shared.attn_bytes = 98304ULL;
    f.shared.y = fake_ptr(kYBase);
    f.shared.y_bytes = 98304ULL;
    f.shared.gu = fake_ptr(kGuBase);
    f.shared.gu_bytes = 16ULL * 24576ULL * 2ULL;
    f.shared.act = fake_ptr(kActBase);
    f.shared.act_bytes = 16ULL * 12288ULL * 2ULL;

    f.weights.slab = fake_cptr(kSlabBase);
    f.weights.slab_bytes = kSlabBytes;
    uintptr_t woff = 0x1000;
    const auto wplace = [&](uint64_t bytes) -> uint8_t* {
        woff = (woff + 255ULL) & ~(uintptr_t)255ULL;
        uint8_t* p = fake_ptr(kSlabBase + woff);
        woff += bytes;
        return p;
    };
    for (int i = 0; i < nc_dflash2_layers; ++i) {
        Dflash2BlockLayerWeightsActuals& lw = f.weights.layers[i];
        lw.input_layernorm = wplace(3072ULL * 2ULL);
        lw.post_attention_layernorm = wplace(3072ULL * 2ULL);
        set_linear(lw.qkv_fused, wplace(5120ULL * 3072ULL * 2ULL), 5120, 3072);
        lw.kv_fused.bf16 = fake_ptr(reinterpret_cast<uintptr_t>(lw.qkv_fused.bf16) +
                                    3072ULL * 3072ULL * 2ULL);
        lw.kv_fused.rows = 2048;
        lw.kv_fused.cols = 3072;
        lw.kv_fused.qtype = NcQuantType::BF16;
        set_linear(lw.o_proj, wplace(3072ULL * 3072ULL * 2ULL), 3072, 3072);
        lw.q_norm = wplace(128ULL * 2ULL);
        lw.k_norm = wplace(128ULL * 2ULL);
        set_linear(lw.gate_up_fused, wplace(24576ULL * 3072ULL * 2ULL), 24576, 3072);
        set_linear(lw.down_proj, wplace(3072ULL * 12288ULL * 2ULL), 3072, 12288);
        lw.attention_conv_base_kernel = wplace(2ULL * 4ULL * 3072ULL * 2ULL);
        set_linear(lw.attention_conv_kernel_projection, wplace(1536ULL * 3072ULL * 2ULL), 1536,
                   3072);
        lw.mlp_conv_base_kernel = wplace(2ULL * 4ULL * 3072ULL * 2ULL);
        set_linear(lw.mlp_conv_kernel_projection, wplace(1536ULL * 3072ULL * 2ULL), 1536, 3072);
    }
    f.weights.global_norm = wplace(3072ULL * 2ULL);

    f.embed.emb_rows = fake_cptr(kEmbRowsBase);
    f.embed.emb_rows_bytes = 98304ULL;
    f.embed.weight = f.weights.layers[0].input_layernorm;

    f.head_facts.head_present = true;
    f.head_facts.head_storage_present = true;
    f.head_facts.head_storage_aligned = true;
    f.head_facts.head_rows = 262144;
    f.head_facts.head_cols = 3072;
    f.head_facts.head_kind = Dflash2HeadKind::BF16;
    f.head_facts.head_qtype = NcQuantType::BF16;
    f.head_facts.embedding_source_present = true;
    f.head_facts.embedding_vocab_size = 262144;
    f.head_facts.embedding_hidden_size = 3072;
    f.head_facts.embedding_row_bytes = 3072ULL * 2ULL;
    f.head_facts.embedding_qtype = NcQuantType::BF16;
    f.head_facts.gpu_count = 1;
    f.head_facts.selected_device = 0;
    f.head_facts.stream_device = 0;
    f.head_facts.target_blocks = 40;
    f.head_facts.hidden_size = 3072;
    f.head_facts.vocab_size = 262144;

    f.head_weight.bf16 = fake_cptr(kHeadStorageBase);
    f.head_weight.rows = 262144;
    f.head_weight.cols = 3072;
    f.head_weight.qtype = NcQuantType::BF16;
    f.head_weight.is_fp8 = false;

    f.head_buffers.activation = fake_cptr(kXBase);
    f.head_buffers.activation_bytes = 98304ULL;
    f.head_buffers.logits = fake_ptr(kLogitsBase);
    f.head_buffers.logits_bytes = nc_dflash2_selector_linear_logits_bytes;

    f.hproj_weight.slab = fake_cptr(kSlabBase);
    f.hproj_weight.slab_bytes = kSlabBytes;
    f.hproj_weight.bf16 = fake_cptr(kSlabBase + kHprojWeightOffset);
    f.hproj_weight.rows = 256;
    f.hproj_weight.cols = 3072;
    f.hproj_weight.qtype = NcQuantType::BF16;
    f.hproj_weight.is_fp8 = false;

    f.hproj_buffers.input = fake_cptr(kXBase);
    f.hproj_buffers.input_bytes = 98304ULL;
    f.hproj_buffers.output = fake_ptr(kHidBase);
    f.hproj_buffers.output_bytes = nc_dflash2_selector_linear_hid_bytes;

    f.codebooks.slab = fake_cptr(kSlabBase);
    f.codebooks.slab_bytes = kSlabBytes;
    f.codebooks.predecessor = fake_cptr(kSlabBase + kPredCodebookOffset);
    f.codebooks.successor = fake_cptr(kSlabBase + kSuccCodebookOffset);

    f.selector.logits = fake_cptr(kLogitsBase);
    f.selector.logits_bytes = nc_dflash2_selector_linear_logits_bytes;
    f.selector.pvals = fake_ptr(kPvalBase);
    f.selector.pvals_bytes = nc_dflash2_selector_linear_part_bytes;
    f.selector.pids = fake_ptr(kPidBase);
    f.selector.pids_bytes = nc_dflash2_selector_linear_part_bytes;
    f.selector.tvals = fake_ptr(kTvalBase);
    f.selector.tvals_bytes = nc_dflash2_selector_linear_top_bytes;
    f.selector.tids = fake_ptr(kTidBase);
    f.selector.tids_bytes = nc_dflash2_selector_linear_top_bytes;
    f.selector.hid = fake_cptr(kHidBase);
    f.selector.hid_bytes = nc_dflash2_selector_linear_hid_bytes;


    // A BF16 embedding table matching the published config: the pinned case, which
    // needs no F32 scratch.
    f.embed_table.raw = reinterpret_cast<const uint8_t*>(kSlabBase);
    f.embed_table.row_bytes = 3072ULL * 2ULL;
    f.embed_table.vocab_size = 262144;
    f.embed_table.hidden_size = 3072;
    f.embed_table.qtype = NcQuantType::BF16;

    f.views.embed_table = &f.embed_table;
    f.views.block_weights = &f.weights;
    f.views.shared = &f.shared;
    f.views.rings = f.rings;
    f.views.embed = &f.embed;
    f.views.head_facts = &f.head_facts;
    f.views.head_weight = &f.head_weight;
    f.views.head_buffers = &f.head_buffers;
    f.views.hproj_weight = &f.hproj_weight;
    f.views.hproj_buffers = &f.hproj_buffers;
    f.views.codebooks = &f.codebooks;
    f.views.selector = &f.selector;
    f.views.inv_t = 1.0f;

    f.facts.max_chunk = max_chunk;
    f.facts.device = 0;
    f.facts.stream_device = 0;
    f.facts.handle_device = 0;
    f.facts.stream = fake_ptr(0x7000000000ULL);
    f.facts.cublas = fake_ptr(0x7000001000ULL);
    f.facts.stream_is_session_compute = true;
    f.facts.handle_is_session_borrow = true;

    Dflash2BufferPlanOptions plan_opts;
    plan_opts.max_tap_rows = static_cast<uint64_t>(max_chunk);
    std::string err;
    if (!dflash2_buffer_plan(f.cfg, plan_opts, f.plan, err))
        std::fprintf(stderr, "buffer plan failed: %s\n", err.c_str());

    f.host_rows.reset(new uint16_t[16 * 3072]());
    f.seq_host.reset(new uint32_t[16]());
    f.probs_host.reset(new float[15]());
    f.seq_device_store.reset(new uint32_t[16]());
    f.probs_device_store.reset(new float[15]());

    // The selector runs on the declared device buffers, not on the host views.
    f.selector.seq = f.seq_device_store.get();
    f.selector.seq_bytes = nc_dflash2_selector_linear_seq_bytes;
    f.selector.probs = f.probs_device_store.get();
    f.selector.probs_bytes = nc_dflash2_selector_linear_probs_bytes;

    f.staging.host_rows = f.host_rows.get();
    f.staging.host_rows_bytes = 98304ULL;
    f.staging.device_rows = fake_cptr(kEmbRowsBase);
    f.staging.device_rows_bytes = 98304ULL;

    f.mapped.seq_host = f.seq_host.get();
    f.mapped.seq_host_bytes = 64ULL;
    f.mapped.probs_host = f.probs_host.get();
    f.mapped.probs_host_bytes = 60ULL;
    // Two distinct ranges: the host views and the device buffers. That is the
    // device_local_copy_back configuration.
    f.mapped.seq_device = f.seq_device_store.get();
    f.mapped.probs_device = f.probs_device_store.get();
    f.mapped.mode = Dflash2DraftStepMappedMode::DeviceLocalCopyBack;
    return f;
}

// The pinned host-mapped configuration: one range behind both views, so the host view
// and the device buffer are the same address and the selector runs on it.
void use_alias_mode(Fixture& f) {
    f.mapped.seq_device = f.seq_host.get();
    f.mapped.probs_device = f.probs_host.get();
    f.selector.seq = f.seq_host.get();
    f.selector.seq_bytes = nc_dflash2_selector_linear_seq_bytes;
    f.selector.probs = f.probs_host.get();
    f.selector.probs_bytes = nc_dflash2_selector_linear_probs_bytes;
    f.mapped.mode = Dflash2DraftStepMappedMode::HostMappedAlias;
}

// A ring a finished retained prefill can actually leave: one absorbed prompt chunk
// from the real prompt transitions, Committed at end with the plan's floor.
Dflash2RingState committed_ring(const Fixture& f, uint32_t rows, uint32_t& floor_out) {
    Dflash2RingState ring;
    Dflash2SpanRingPlan span;
    std::string err;
    if (!dflash2_span_ring_plan(f.cfg, span, err))
        std::fprintf(stderr, "span plan failed: %s\n", err.c_str());
    if (!dflash2_ring_record_prompt_taps(ring, span, rows, 0, rows, true, err))
        std::fprintf(stderr, "record prompt taps failed: %s\n", err.c_str());
    if (!dflash2_ring_begin_absorb(ring, err))
        std::fprintf(stderr, "begin absorb failed: %s\n", err.c_str());
    if (!dflash2_ring_complete_absorb(ring, true, err))
        std::fprintf(stderr, "complete absorb failed: %s\n", err.c_str());
    floor_out = ring.from;
    return ring;
}

Dflash2DraftStepRequest base_request(const Fixture& f, int requested_slots = 15) {
    Dflash2DraftStepRequest req;
    req.cfg = &f.cfg;
    req.plan = &f.plan;
    req.facts = f.facts;
    req.staging = f.staging;
    req.mapped = f.mapped;
    req.views = f.views;
    req.requested_slots = requested_slots;
    req.anchor = kAnchor;
    req.cur_pos = kAnchor;
    req.pending_token = kPending;
    return req;
}

Dflash2DraftStepResult sentinel_result() {
    Dflash2DraftStepResult r;
    r.outcome = Dflash2DraftStepOutcome::Drafted;
    r.requested_slots = 91;
    r.produced_slots = 92;
    r.verify_slots = 93;
    r.verified = true;
    r.accepted_drafts = 94;
    r.committed_rows = 95;
    r.anchor = 96;
    for (int i = 0; i < nc_dflash2_draft_step_slots; ++i) {
        r.ids[i] = 1000u + (uint32_t)i;
        r.probs[i] = 0.5f;
    }
    return r;
}

bool same_result(const Dflash2DraftStepResult& a, const Dflash2DraftStepResult& b) {
    if (a.outcome != b.outcome || a.requested_slots != b.requested_slots ||
        a.produced_slots != b.produced_slots || a.verify_slots != b.verify_slots ||
        a.verified != b.verified || a.accepted_drafts != b.accepted_drafts ||
        a.committed_rows != b.committed_rows || a.anchor != b.anchor ||
        a.mapped_mode != b.mapped_mode)
        return false;
    for (int i = 0; i < nc_dflash2_draft_step_slots; ++i) {
        if (a.ids[i] != b.ids[i] || a.probs[i] != b.probs[i]) return false;
    }
    return true;
}

struct FakeDevice {
    std::vector<std::string> calls;
    Dflash2RingState* ring = nullptr;
    Dflash2ComposeState* compose_state = nullptr;
    std::vector<Dflash2RingPhase> ring_phase_at_call;
    std::vector<Dflash2ComposePhase> compose_phase_at_call;
    std::vector<uint32_t> seq0_at_publish;
    std::vector<uint32_t> seq0_seen_by_selector;
    std::vector<uint32_t> staged_ids;
    std::vector<std::string> sync_stages;
    bool stage_saw_compose_state = false;
    bool clobber_seq0 = false;
    bool clobber_device_seq0 = false;
    bool inspect_plan = false;
    int seen_hproj_m = 0;
    int seen_hproj_n = 0;
    int seen_hproj_k = 0;
    uint64_t seen_hproj_row_start = 0;
    uint64_t seen_hproj_input_byte_offset = 0;
    int seen_head_rows = 0;
    uint64_t seen_head_input_row_start = 0;
    uint64_t seen_head_input_byte_offset = 0;
    uint64_t seen_head_input_row_capacity = 0;
    uint64_t seen_head_output_row_capacity = 0;
    int seen_selector_slots = 0;
    int seen_selector_vocab = 0;
    int seen_selector_chunks = 0;
    int seen_device_stages = 0;
    Dflash2DraftStepMappedMode publish_mode = Dflash2DraftStepMappedMode::HostMappedAlias;
    Dflash2DraftStepMappedMode acquire_mode = Dflash2DraftStepMappedMode::HostMappedAlias;
    bool acquire_saw_views = false;
    bool seq0_published_before_selector = false;

    Dflash2DraftStepStage fail_stage = Dflash2DraftStepStage::StageEmbed;
    bool fail_enabled = false;
    Dflash2DraftStepStage throw_stage = Dflash2DraftStepStage::StageEmbed;
    bool throw_enabled = false;

    bool sync_fails = false;
    bool sync_throws = false;
    int sync_calls = 0;
    bool acquire_fails = false;
    bool acquire_throws = false;
    int acquire_calls = 0;

    int park_calls = 0;
    std::string park_stage;
    std::string park_reason;

    uint32_t publish_value = 0;
    // What the fake selector writes into the mapped views, emulating the device walk.
    uint32_t first_id = 7000;
    bool write_exhausted_marker = false;
    bool write_out_of_vocab = false;
    bool write_bad_probability = false;

    Dflash2DraftStepDevice device() {
        Dflash2DraftStepDevice d;
        d.ctx = this;
        d.stage_embed = &FakeDevice::stage_embed;
        d.upload = &FakeDevice::upload;
        d.compose = &FakeDevice::compose;
        d.head = &FakeDevice::head;
        d.hproj = &FakeDevice::hproj;
        d.publish_seq0 = &FakeDevice::publish_seq0;
        d.selector = &FakeDevice::selector;
        d.sync = &FakeDevice::sync;
        d.acquire = &FakeDevice::acquire;
        d.park = &FakeDevice::park;
        return d;
    }

    void record(Dflash2DraftStepStage stage) {
        calls.push_back(dflash2_draft_step_stage_name(stage));
        ring_phase_at_call.push_back(ring->phase);
        if (compose_state != nullptr) compose_phase_at_call.push_back(compose_state->phase);
    }

    bool gate(Dflash2DraftStepStage stage, std::string& err) {
        record(stage);
        if (throw_enabled && stage == throw_stage) throw 42;
        if (fail_enabled && stage == fail_stage) {
            err = "injected failure";
            return false;
        }
        return true;
    }

    static bool stage_embed(void* ctx, const Dflash2DraftStepCall& call, std::string& err) {
        FakeDevice& d = *static_cast<FakeDevice*>(ctx);
        if (!d.gate(call.stage, err)) return false;
        if (call.staging == nullptr || call.staging->host_rows == nullptr) return false;
        // The staging callback is the caller's gather, so the table view must be there.
        if (call.views == nullptr || call.views->embed_table == nullptr) {
            err = "no embedding table view";
            return false;
        }
        d.stage_saw_compose_state = call.compose_state != nullptr;
        const Dflash2EmbeddingSource& table = *call.views->embed_table;
        if (table.qtype != NcQuantType::BF16 &&
            (call.staging->scratch == nullptr ||
             call.staging->scratch_bytes < (uint64_t)table.hidden_size * sizeof(float))) {
            err = "non-BF16 table without F32 scratch";
            return false;
        }
        // The gather lands the pending row and 15 mask rows in the real host view, and
        // records which ids it was given so the test can check the mask policy.
        d.staged_ids.clear();
        d.staged_ids.push_back((uint32_t)call.pending_token);
        for (int r = 1; r < nc_dflash2_draft_step_rows; ++r)
            d.staged_ids.push_back(999u);
        for (int r = 0; r < nc_dflash2_draft_step_rows; ++r)
            call.staging->host_rows[r * 3072] = static_cast<uint16_t>(r);
        return true;
    }

    static bool upload(void* ctx, const Dflash2DraftStepCall& call, std::string& err) {
        FakeDevice& d = *static_cast<FakeDevice*>(ctx);
        if (!d.gate(call.stage, err)) return false;
        return call.plan != nullptr && call.plan->upload_bytes == 98304ULL;
    }

    static bool compose(void* ctx, const Dflash2DraftStepCall& call, std::string& err) {
        FakeDevice& d = *static_cast<FakeDevice*>(ctx);
        if (!d.gate(call.stage, err)) return false;
        // A real callee needs the live state record; a step that does not pass it cannot
        // be wired to dflash2_compose_forward at all.
        if (call.compose_state == nullptr) {
            err = "the compose callback got no compose state";
            return false;
        }
        // The real device wrapper advances the compose state; the double does the same so
        // reuse and poison are observable exactly as they would be after a launch.
        dflash2_compose_state_begin(*d.compose_state, call.plan->compose_options.anchor);
        dflash2_compose_state_note_embed(*d.compose_state);
        for (int layer = 0; layer < nc_dflash2_layers; ++layer)
            dflash2_compose_state_note_layer(*d.compose_state, layer);
        return call.plan->compose.launch_count > 0;
    }

    static bool head(void* ctx, const Dflash2DraftStepCall& call, std::string& err) {
        FakeDevice& d = *static_cast<FakeDevice*>(ctx);
        if (!d.gate(call.stage, err)) return false;
        if (d.inspect_plan) {
            d.seen_head_rows = call.plan->head_options.rows;
            d.seen_head_input_row_start = call.plan->head.input_row_start;
            d.seen_head_input_byte_offset = call.plan->head.chunk[0].input_byte_offset;
            d.seen_head_input_row_capacity = call.plan->head_options.input_row_capacity;
            d.seen_head_output_row_capacity = call.plan->head_options.output_row_capacity;
            d.seen_device_stages = call.plan->device_stages;
        }
        return call.plan->head.projected_rows == 15;
    }

    static bool hproj(void* ctx, const Dflash2DraftStepCall& call, std::string& err) {
        FakeDevice& d = *static_cast<FakeDevice*>(ctx);
        if (!d.gate(call.stage, err)) return false;
        if (d.inspect_plan) {
            d.seen_hproj_m = call.plan->hproj.m;
            d.seen_hproj_n = call.plan->hproj.n;
            d.seen_hproj_k = call.plan->hproj.k;
            d.seen_hproj_row_start = call.plan->hproj.plan.input_row_start;
            d.seen_hproj_input_byte_offset = call.plan->hproj.plan.input_byte_offset;
        }
        return call.plan->hproj.m == 15;
    }

    static bool publish_seq0(void* ctx, const Dflash2DraftStepCall& call, std::string& err) {
        FakeDevice& d = *static_cast<FakeDevice*>(ctx);
        if (!d.gate(call.stage, err)) return false;
        d.publish_value = call.pending_token;
        d.publish_mode = call.mapped->mode;
        d.seq0_at_publish.push_back(call.pending_token);
        // Write the host view, and in copy-back mode also the value the device buffer
        // must hold before the walk reads it.
        call.mapped->seq_host[0] = call.pending_token;
        if (call.mapped->mode == Dflash2DraftStepMappedMode::DeviceLocalCopyBack)
            static_cast<uint32_t*>(call.mapped->seq_device)[0] = call.pending_token;
        return true;
    }

    static bool selector(void* ctx, const Dflash2DraftStepCall& call, std::string& err) {
        FakeDevice& d = *static_cast<FakeDevice*>(ctx);
        if (!d.gate(call.stage, err)) return false;
        // The walk runs on the declared device buffers and reads seq[0] from there: after
        // a publish in copy-back mode that buffer already holds the pending token, and in
        // alias mode it is the host view itself.
        uint32_t* seq = static_cast<uint32_t*>(call.mapped->seq_device);
        float* probs = static_cast<float*>(call.mapped->probs_device);
        d.seq0_seen_by_selector.push_back(seq[0]);
        d.seq0_published_before_selector = d.publish_value != 0 && seq[0] == d.publish_value;
        for (int i = 0; i < nc_dflash2_draft_step_slots; ++i) {
            uint32_t id = d.first_id + static_cast<uint32_t>(i);
            if (d.write_exhausted_marker && i == 3) id = nc_dflash2_draft_step_exhausted_id;
            if (d.write_out_of_vocab && i == 7) id = 262144u;
            seq[1 + i] = id;
            probs[i] = 0.25f;
        }
        if (d.write_bad_probability) probs[9] = 1.5f;
        // A walk that scribbles over its own base row after reading it.
        if (d.clobber_seq0) seq[0] = 1u;
        if (d.clobber_device_seq0) seq[0] = 1u;
        d.seen_selector_slots = call.plan->selector.slots;
        d.seen_selector_vocab = call.plan->selector.vocab;
        d.seen_selector_chunks = call.plan->selector.chunks;
        return true;
    }

    static bool sync(void* ctx, const Dflash2DraftStepCall& call, std::string& err) {
        FakeDevice& d = *static_cast<FakeDevice*>(ctx);
        d.record(call.stage);
        d.sync_stages.push_back(dflash2_draft_step_stage_name(call.stage));
        if (call.stream == nullptr || call.plan == nullptr) {
            err = "the drain was not told which stream or plan to drain";
            return false;
        }
        if (call.stage == Dflash2DraftStepStage::Sync) ++d.sync_calls;
        if (d.sync_throws) throw 7;
        if (d.sync_fails) {
            err = "injected drain failure";
            return false;
        }
        return true;
    }

    static bool acquire(void* ctx, const Dflash2DraftStepCall& call, std::string& err) {
        FakeDevice& d = *static_cast<FakeDevice*>(ctx);
        d.record(call.stage);
        ++d.acquire_calls;
        d.acquire_saw_views = call.views != nullptr && call.compose_state != nullptr;
        d.acquire_mode = call.mapped == nullptr ? Dflash2DraftStepMappedMode::HostMappedAlias
                                                : call.mapped->mode;
        if (call.mapped == nullptr || call.views == nullptr) {
            err = "the acquire was not told which buffers to make readable";
            return false;
        }
        if (d.acquire_throws) throw 9;
        if (d.acquire_fails) {
            err = "injected acquire failure";
            return false;
        }
        // Copy-back mode is the only one that moves data here; an alias pair is already
        // the host view. The whole seq range comes back, seq[0] included, because step 12
        // checks it.
        if (call.mapped->mode == Dflash2DraftStepMappedMode::DeviceLocalCopyBack) {
            const uint32_t* seq_device = static_cast<const uint32_t*>(call.mapped->seq_device);
            const float* probs_device = static_cast<const float*>(call.mapped->probs_device);
            for (int i = 0; i < nc_dflash2_draft_step_rows; ++i)
                call.mapped->seq_host[i] = seq_device[i];
            for (int i = 0; i < nc_dflash2_draft_step_slots; ++i)
                call.mapped->probs_host[i] = probs_device[i];
        }
        return true;
    }

    static void park(void* ctx, const char* stage, const std::string& reason) noexcept {
        FakeDevice& d = *static_cast<FakeDevice*>(ctx);
        ++d.park_calls;
        d.park_stage = stage == nullptr ? std::string() : std::string(stage);
        d.park_reason = reason;
    }
};

const char* kStageOrder[] = {"stage_embed", "upload",  "compose",   "head", "hproj",
                             "publish_seq0", "selector", "sync",   "acquire"};

bool expect_reject(const char* what, Fixture& f, Dflash2RingState& ring,
                   Dflash2ComposeState& compose, Dflash2DraftStepRequest& req,
                   FakeDevice& dev, const char* needle) {
    Dflash2DraftStepResult result = sentinel_result();
    std::string err;
    if (dflash2_draft_step(ring, compose, req, dev.device(), result, err)) {
        std::fprintf(stderr, "FAIL %s: accepted, want rejection\n", what);
        ++g_failures;
        return false;
    }
    if (err.find(needle) == std::string::npos) {
        std::fprintf(stderr, "FAIL %s: message \"%s\" lacks \"%s\"\n", what, err.c_str(),
                     needle);
        ++g_failures;
    }
    if (!same_result(result, sentinel_result())) {
        std::fprintf(stderr, "FAIL %s: result written on rejection\n", what);
        ++g_failures;
    }
    if (!dev.calls.empty()) {
        std::fprintf(stderr, "FAIL %s: %zu callback(s) ran on a pure rejection\n", what,
                     dev.calls.size());
        ++g_failures;
    }
    (void)f;
    return true;
}

void test_happy_path_order_and_result() {
    Fixture f = make_fixture();
    uint32_t floor = 0;
    Dflash2RingState ring = committed_ring(f, kAnchor, floor);
    Dflash2ComposeState compose;
    FakeDevice dev;
    dev.ring = &ring;
    dev.compose_state = &compose;
    Dflash2DraftStepRequest req = base_request(f);
    Dflash2DraftStepResult result;
    std::string err;
    const bool ok = dflash2_draft_step(ring, compose, req, dev.device(), result, err);
    CHECK(ok);
    CHECK(err.empty());

    const size_t expected = sizeof(kStageOrder) / sizeof(kStageOrder[0]);
    CHECK(dev.calls.size() == expected);
    for (size_t i = 0; i < expected && i < dev.calls.size(); ++i)
        CHECK(dev.calls[i] == kStageOrder[i]);

    // Every device stage after the staging gather ran with the block already started.
    for (size_t i = 1; i < dev.ring_phase_at_call.size(); ++i)
        CHECK(dev.ring_phase_at_call[i] == Dflash2RingPhase::DraftDirty);
    CHECK(!dev.ring_phase_at_call.empty() &&
          dev.ring_phase_at_call[0] == Dflash2RingPhase::Committed);

    CHECK(dev.seq0_published_before_selector);
    CHECK(dev.seq0_seen_by_selector.size() == 1 &&
          dev.seq0_seen_by_selector[0] == (uint32_t)kPending);
    CHECK(dev.sync_calls == 1);
    CHECK(dev.acquire_calls == 1);
    CHECK(dev.park_calls == 0);

    CHECK(ring.phase == Dflash2RingPhase::DraftDirty);
    CHECK(ring.draft_complete);
    CHECK(!ring.draft_started);
    CHECK(!ring.draft_residue);
    CHECK(ring.draft_anchor == kAnchor);
    CHECK(ring.end == kAnchor);
    CHECK(ring.from == floor);

    CHECK(result.outcome == Dflash2DraftStepOutcome::Drafted);
    CHECK(result.produced_slots == 15);
    CHECK(result.requested_slots == 15);
    CHECK(result.verify_slots == 5);
    CHECK(!result.verified);
    CHECK(result.accepted_drafts == -1);
    CHECK(result.committed_rows == -1);
    CHECK(result.anchor == kAnchor);
    for (int i = 0; i < 15; ++i) {
        CHECK(result.ids[i] == (uint32_t)(7000 + i));
        CHECK(result.probs[i] == 0.25f);
    }
    CHECK(f.seq_host[0] == (uint32_t)kPending);

    CHECK(compose.phase == Dflash2ComposePhase::Launched);
    CHECK(!dflash2_compose_state_can_reuse(compose));
    // The copy-back pair was used, the publish targeted the device buffer, and only the
    // acquire moved the device slots into the host views.
    CHECK(dev.publish_mode == Dflash2DraftStepMappedMode::DeviceLocalCopyBack);
    CHECK(dev.acquire_mode == Dflash2DraftStepMappedMode::DeviceLocalCopyBack);
    CHECK(dev.acquire_saw_views);
    CHECK(result.mapped_mode == Dflash2DraftStepMappedMode::DeviceLocalCopyBack);
    // The staging callback ran before the block existed, so it saw no compose state,
    // and it was given the pending token plus 15 mask ids.
    CHECK(!dev.stage_saw_compose_state);
    CHECK(dev.staged_ids.size() == 16);
    CHECK(dev.staged_ids[0] == (uint32_t)kPending);
    for (size_t i = 1; i < dev.staged_ids.size(); ++i) CHECK(dev.staged_ids[i] == 999u);
    // One success drain, told which stream and plan it was draining.
    CHECK(dev.sync_stages.size() == 1 && dev.sync_stages[0] == "sync");
    std::puts("[PASS 1/29] one ordered run: stage order, one completion, validated slots, published seq[0].");
}

void test_host_mapped_alias_mode() {
    Fixture f = make_fixture();
    use_alias_mode(f);
    uint32_t floor = 0;
    Dflash2RingState ring = committed_ring(f, kAnchor, floor);
    Dflash2ComposeState compose;
    FakeDevice dev;
    dev.ring = &ring;
    dev.compose_state = &compose;
    Dflash2DraftStepRequest req = base_request(f);
    Dflash2DraftStepResult result = sentinel_result();
    std::string err;
    CHECK(dflash2_draft_step(ring, compose, req, dev.device(), result, err));
    CHECK(err.empty());
    CHECK(result.outcome == Dflash2DraftStepOutcome::Drafted);
    CHECK(result.mapped_mode == Dflash2DraftStepMappedMode::HostMappedAlias);
    CHECK(dev.publish_mode == Dflash2DraftStepMappedMode::HostMappedAlias);
    CHECK(dev.acquire_mode == Dflash2DraftStepMappedMode::HostMappedAlias);
    // The alias is one range: the walk wrote the host view directly, and no copy-back was
    // needed for step 12 to see the slots.
    for (int i = 0; i < 15; ++i) {
        CHECK(result.ids[i] == (uint32_t)(7000 + i));
        CHECK(result.probs[i] == 0.25f);
    }
    CHECK(f.seq_host.get()[0] == (uint32_t)kPending);
    std::puts("[PASS 7/29] the pinned host-mapped alias pair runs without a copy and reports its mode.");
}

void test_device_local_plan_ownership_is_not_read() {
    // The step decides the mode from the addresses it is handed, never from the plan's seq/probs
    // ownership. A plan built with the device-local option declares DraftDevice and the selector
    // validator accepts it, and the step then runs the same copy-back path.
    Fixture f = make_fixture();
    Dflash2BufferPlanOptions plan_opts;
    plan_opts.max_tap_rows = f.plan.max_tap_rows;
    plan_opts.seq_probs_device_local = true;
    Dflash2BufferPlan device_plan;
    std::string plan_err;
    CHECK(dflash2_buffer_plan(f.cfg, plan_opts, device_plan, plan_err));
    for (size_t i = 0; i < device_plan.entries.size(); ++i) {
        if (device_plan.entries[i].name == "seq")
            CHECK(device_plan.entries[i].ownership == Dflash2BufferOwnership::DraftDevice);
        if (device_plan.entries[i].name == "probs")
            CHECK(device_plan.entries[i].ownership == Dflash2BufferOwnership::DraftDevice);
    }
    uint32_t floor = 0;
    Dflash2RingState ring = committed_ring(f, kAnchor, floor);
    Dflash2ComposeState compose;
    FakeDevice dev;
    dev.ring = &ring;
    dev.compose_state = &compose;
    Dflash2DraftStepRequest req = base_request(f);
    req.plan = &device_plan;
    Dflash2DraftStepResult result;
    std::string err;
    const bool ok = dflash2_draft_step(ring, compose, req, dev.device(), result, err);
    CHECK(ok);
    if (!ok) std::fprintf(stderr, "device-local plan step refused: %s\n", err.c_str());
    CHECK(result.outcome == Dflash2DraftStepOutcome::Drafted);
    CHECK(result.mapped_mode == Dflash2DraftStepMappedMode::DeviceLocalCopyBack);
    CHECK(dev.publish_mode == Dflash2DraftStepMappedMode::DeviceLocalCopyBack);
    CHECK(dev.acquire_mode == Dflash2DraftStepMappedMode::DeviceLocalCopyBack);
    for (int i = 0; i < 15; ++i) {
        CHECK(result.ids[i] == (uint32_t)(7000 + i));
        CHECK(result.probs[i] == 0.25f);
    }
    CHECK(f.seq_host.get()[0] == (uint32_t)kPending);
    std::puts("[PASS 29/29] a device-local plan runs the same copy-back path: the step reads the addresses, never the plan ownership.");
}

void test_mapped_mode_must_match_the_declared_pair() {
    Fixture f = make_fixture();
    uint32_t floor = 0;
    Dflash2RingState ring = committed_ring(f, kAnchor, floor);
    Dflash2ComposeState compose;
    FakeDevice dev;
    dev.ring = &ring;
    dev.compose_state = &compose;

    {
        // Copy-back declared while the host view is the device buffer: the mode is wrong.
        Fixture local = make_fixture();
        use_alias_mode(local);
        local.mapped.mode = Dflash2DraftStepMappedMode::DeviceLocalCopyBack;
        uint32_t local_floor = 0;
        Dflash2RingState local_ring = committed_ring(local, kAnchor, local_floor);
        dev.ring = &local_ring;
        Dflash2DraftStepRequest req = base_request(local);
        CHECK(expect_reject("alias pair declared as copy-back", local, local_ring, compose, req,
                            dev, "that pair is host_mapped_alias"));
        dev.ring = &ring;
    }
    {
        // Alias declared while the host view and the device buffer are separate.
        Fixture local = make_fixture();
        local.mapped.mode = Dflash2DraftStepMappedMode::HostMappedAlias;
        uint32_t local_floor = 0;
        Dflash2RingState local_ring = committed_ring(local, kAnchor, local_floor);
        dev.ring = &local_ring;
        Dflash2DraftStepRequest req = base_request(local);
        CHECK(expect_reject("copy pair declared as alias", local, local_ring, compose, req, dev,
                            "that pair needs device_local_copy_back"));
        dev.ring = &ring;
    }
    {
        // One pair an alias, the other a copy: no single mode describes it.
        Fixture local = make_fixture();
        local.mapped.seq_device = local.seq_host.get();
        local.selector.seq = local.seq_host.get();
        uint32_t local_floor = 0;
        Dflash2RingState local_ring = committed_ring(local, kAnchor, local_floor);
        dev.ring = &local_ring;
        Dflash2DraftStepRequest req = base_request(local);
        CHECK(expect_reject("mixed pairs", local, local_ring, compose, req, dev,
                            "disagree on host/device identity"));
        dev.ring = &ring;
    }
    {
        // The selector must run on the declared device buffers, not on the host views.
        Fixture local = make_fixture();
        local.selector.seq = fake_ptr(kSeqAliasBase);
        uint32_t local_floor = 0;
        Dflash2RingState local_ring = committed_ring(local, kAnchor, local_floor);
        dev.ring = &local_ring;
        Dflash2DraftStepRequest req = base_request(local);
        CHECK(expect_reject("selector on the host view", local, local_ring, compose, req, dev,
                            "is not the declared device buffer"));
        dev.ring = &ring;
    }
    std::puts("[PASS 8/29] the declared mode must match the real host/device pair, and the selector must run on the device buffers.");
}

void test_success_from_a_rewritable_draft_residue() {
    // The other legal start state: a verify absorb left a residue the next 16-row block
    // rewrites. Proving ring_ready() accepts it is not enough; a full step must run and
    // must leave a completed block with the residue cleared.
    Fixture f = make_fixture();
    std::string err;
    uint32_t floor = 0;
    Dflash2RingState ring = committed_ring(f, kAnchor, floor);
    CHECK(dflash2_ring_begin_draft(ring, kAnchor, err));
    CHECK(dflash2_ring_complete_draft(ring, true, err));
    CHECK(dflash2_ring_record_target_taps(ring, 16, 3, true, err));
    CHECK(dflash2_ring_begin_absorb(ring, err));
    CHECK(dflash2_ring_complete_absorb(ring, true, err));
    CHECK(ring.phase == Dflash2RingPhase::DraftDirty);
    CHECK(ring.draft_residue);
    CHECK(!ring.draft_complete);
    CHECK(ring.end == kAnchor + 3);
    const uint32_t residue_end = ring.end;
    const uint32_t residue_floor = ring.from;

    Dflash2ComposeState compose;
    FakeDevice dev;
    dev.ring = &ring;
    dev.compose_state = &compose;
    Dflash2DraftStepRequest req = base_request(f);
    req.anchor = residue_end;
    req.cur_pos = residue_end;
    Dflash2DraftStepResult result = sentinel_result();
    std::string step_err;
    const bool ok = dflash2_draft_step(ring, compose, req, dev.device(), result, step_err);
    if (!ok) std::fprintf(stderr, "FAIL residue step rejected: %s\n", step_err.c_str());
    CHECK(ok);

    // The block completed on the new anchor and the residue it rewrote is gone.
    CHECK(ring.phase == Dflash2RingPhase::DraftDirty);
    CHECK(ring.draft_complete);
    CHECK(!ring.draft_residue);
    CHECK(!ring.draft_started);
    CHECK(ring.draft_anchor == residue_end);
    CHECK(ring.end == residue_end);
    CHECK(ring.from == residue_floor);

    CHECK(result.outcome == Dflash2DraftStepOutcome::Drafted);
    CHECK(result.produced_slots == 15);
    CHECK(result.requested_slots == 15);
    CHECK(result.anchor == residue_end);
    CHECK(!result.verified);
    CHECK(result.accepted_drafts == -1);
    CHECK(result.committed_rows == -1);
    for (int i = 0; i < 15; ++i) CHECK(result.ids[i] == (uint32_t)(7000 + i));
    CHECK(dev.park_calls == 0);
    CHECK(dev.sync_stages.size() == 1);
    std::puts("[PASS 2/29] a full step starts from a rewritable draft residue and leaves a completed block with the residue cleared.");
}

void test_plans_pin_row_one_and_the_6144_byte_offset() {
    Fixture f = make_fixture();
    uint32_t floor = 0;
    Dflash2RingState ring = committed_ring(f, kAnchor, floor);
    Dflash2ComposeState compose;
    FakeDevice dev;
    dev.ring = &ring;
    dev.compose_state = &compose;
    // The callback is the only place the validated plan is visible, so assert its
    // pinned row-1 geometry from inside a stage rather than trusting a post-hoc copy.
    dev.inspect_plan = true;
    Dflash2DraftStepRequest req = base_request(f);
    Dflash2DraftStepResult result;
    std::string err;
    CHECK(dflash2_draft_step(ring, compose, req, dev.device(), result, err));

    // Hidden projection: M=15, N=256, K=3072, reading row 1 at byte 6144.
    CHECK(dev.seen_hproj_m == 15);
    CHECK(dev.seen_hproj_n == 256);
    CHECK(dev.seen_hproj_k == 3072);
    CHECK(dev.seen_hproj_row_start == 1);
    CHECK(dev.seen_hproj_input_byte_offset == 6144ULL);
    CHECK(dev.seen_hproj_input_byte_offset ==
          dev.seen_hproj_row_start * (uint64_t)dev.seen_hproj_k * 2ULL);
    // Head: 15 rows from activation row 1, and the same activation row as the hproj.
    CHECK(dev.seen_head_rows == 15);
    CHECK(dev.seen_head_input_row_start == 1);
    CHECK(dev.seen_head_input_byte_offset == dev.seen_hproj_input_byte_offset);
    CHECK(dev.seen_head_input_row_capacity == 16);
    CHECK(dev.seen_head_output_row_capacity == 15);
    // Selector: 15 slots over the full vocabulary.
    CHECK(dev.seen_selector_slots == 15);
    CHECK(dev.seen_selector_vocab == 262144);
    CHECK(dev.seen_selector_chunks == 128);
    // The plan's stage count is the enum-derived value, not a magic 7.
    CHECK(dev.seen_device_stages == dflash2_draft_step_device_stage_count);
    CHECK(dev.seen_device_stages == (int)Dflash2DraftStepStage::Acquire);
    std::puts("[PASS 3/29] the validated plans pin head/hproj row 1 at byte 6144 and the enum-derived device stage count.");
}

void test_bad_slots_after_acquire_are_rejected_in_order() {
    {
        // The walk writes an out-of-vocabulary id; the drain succeeds and the acquire
        // runs, and only then is the block refused. The order is the contract.
        Fixture f = make_fixture();
        uint32_t floor = 0;
        Dflash2RingState ring = committed_ring(f, kAnchor, floor);
        Dflash2ComposeState compose;
        FakeDevice dev;
        dev.ring = &ring;
        dev.compose_state = &compose;
        dev.write_out_of_vocab = true;
        Dflash2DraftStepRequest req = base_request(f);
        Dflash2DraftStepResult result = sentinel_result();
        std::string err;
        CHECK(!dflash2_draft_step(ring, compose, req, dev.device(), result, err));
        // Both the drain and the acquire completed before the values were judged; the
        // rejection is post-acquire, so it must not try to park.
        CHECK(dev.sync_stages.size() == 1);
        CHECK(dev.acquire_calls == 1);
        CHECK(dev.park_calls == 0);
        CHECK(err.find("outside the vocabulary") != std::string::npos);
        CHECK(ring.phase == Dflash2RingPhase::Poisoned);
        CHECK(!ring.draft_complete);
        CHECK(same_result(result, sentinel_result()));
    }
    {
        // Same ordering for a poisoned probability: acquire ran, then the value was
        // refused.
        Fixture f = make_fixture();
        uint32_t floor = 0;
        Dflash2RingState ring = committed_ring(f, kAnchor, floor);
        Dflash2ComposeState compose;
        FakeDevice dev;
        dev.ring = &ring;
        dev.compose_state = &compose;
        dev.write_bad_probability = true;
        Dflash2DraftStepRequest req = base_request(f);
        Dflash2DraftStepResult result = sentinel_result();
        std::string err;
        CHECK(!dflash2_draft_step(ring, compose, req, dev.device(), result, err));
        CHECK(dev.acquire_calls == 1);
        CHECK(dev.park_calls == 0);
        CHECK(err.find("probability outside [0, 1]") != std::string::npos);
        CHECK(!ring.draft_complete);
    }
    std::puts("[PASS 4/29] bad slots are rejected only after the drain and the acquire, and never parked.");
}

void test_seq0_must_still_hold_the_pending_token() {
    // The publish postcondition. A walk that overwrote seq[0], or a publish that never
    // landed, means the 15 slots were drafted from a base this step cannot describe.
    Fixture f = make_fixture();
    use_alias_mode(f);
    uint32_t floor = 0;
    Dflash2RingState ring = committed_ring(f, kAnchor, floor);
    Dflash2ComposeState compose;
    FakeDevice dev;
    dev.ring = &ring;
    dev.compose_state = &compose;
    // The walk scribbles over its own base row after reading it.
    dev.clobber_seq0 = true;
    Dflash2DraftStepRequest req = base_request(f);
    Dflash2DraftStepResult result = sentinel_result();
    std::string err;
    CHECK(!dflash2_draft_step(ring, compose, req, dev.device(), result, err));
    CHECK(err.find("seq[0] holds") != std::string::npos);
    CHECK(err.find("did not draft from the pending token") != std::string::npos);
    CHECK(dev.acquire_calls == 1);
    CHECK(dev.park_calls == 0);
    CHECK(ring.phase == Dflash2RingPhase::Poisoned);
    CHECK(!ring.draft_complete);
    CHECK(same_result(result, sentinel_result()));

    // The same check has teeth in copy-back mode: a walk that left the device seq[0]
    // wrong is only visible after the acquire copies the whole seq range back. The host
    // view still holds what the publish wrote, so without the seq[0] copy and check this
    // block would pass.
    {
        Fixture g = make_fixture();
        uint32_t gfloor = 0;
        Dflash2RingState gring = committed_ring(g, kAnchor, gfloor);
        Dflash2ComposeState gcompose;
        FakeDevice gdev;
        gdev.ring = &gring;
        gdev.compose_state = &gcompose;
        // A walk that corrupts the device base row after reading it.
        gdev.clobber_device_seq0 = true;
        Dflash2DraftStepRequest greq = base_request(g);
        Dflash2DraftStepResult gresult = sentinel_result();
        CHECK(!dflash2_draft_step(gring, gcompose, greq, gdev.device(), gresult, err));
        CHECK(err.find("seq[0] holds") != std::string::npos);
        CHECK(gdev.acquire_calls == 1);
        CHECK(gdev.park_calls == 0);
        // The host view now shows the corrupted device base row, and the block is a
        // failed block: nothing was handed out and the ring is poisoned.
        CHECK(g.seq_host.get()[0] == 1u);
        CHECK(same_result(gresult, sentinel_result()));
        CHECK(gring.phase == Dflash2RingPhase::Poisoned);
        CHECK(!gring.draft_complete);
    }

    // With a correct walk the same configuration succeeds and seq[0] is unchanged.
    Fixture g = make_fixture();
    use_alias_mode(g);
    uint32_t gfloor = 0;
    Dflash2RingState gring = committed_ring(g, kAnchor, gfloor);
    Dflash2ComposeState gcompose;
    FakeDevice gdev;
    gdev.ring = &gring;
    gdev.compose_state = &gcompose;
    Dflash2DraftStepRequest greq = base_request(g);
    Dflash2DraftStepResult gresult;
    CHECK(dflash2_draft_step(gring, gcompose, greq, gdev.device(), gresult, err));
    CHECK(g.seq_host.get()[0] == (uint32_t)kPending);
    std::puts("[PASS 5/29] seq[0] must still hold the pending token after the drain, or the block is abandoned.");
}

void test_device_stage_count_and_stage_order_agree() {
    // The plan's stage count is a fact a caller may size a record from, so it must match
    // the number of device callbacks a successful step actually makes.
    Fixture f = make_fixture();
    uint32_t floor = 0;
    Dflash2RingState ring = committed_ring(f, kAnchor, floor);
    Dflash2ComposeState compose;
    FakeDevice dev;
    dev.ring = &ring;
    dev.compose_state = &compose;
    Dflash2DraftStepRequest req = base_request(f);
    Dflash2DraftStepResult result;
    std::string err;
    CHECK(dflash2_draft_step(ring, compose, req, dev.device(), result, err));
    // The staging gather is host work; everything after it is a device stage.
    CHECK(dev.calls.size() == (size_t)dflash2_draft_step_device_stage_count + 1);
    CHECK(dev.calls.front() == "stage_embed");
    for (size_t i = 1; i < dev.calls.size(); ++i)
        CHECK(dev.calls[i] == kStageOrder[i]);
    std::puts("[PASS 6/29] the enum-derived device stage count matches the number of device callbacks a step makes.");
}

void test_ring_ready_requires_a_finished_retained_prefill() {
    Fixture f = make_fixture();
    Dflash2ComposeState compose;
    FakeDevice dev;
    dev.compose_state = &compose;
    std::string err;

    {
        Dflash2RingState ring;
        dev.ring = &ring;
        Dflash2DraftStepRequest req = base_request(f);
        CHECK(expect_reject("empty ring", f, ring, compose, req, dev,
                            "the retained prefill has not committed a span yet"));
    }
    {
        uint32_t floor = 0;
        Dflash2RingState ring = committed_ring(f, kAnchor, floor);
        dev.ring = &ring;
        Dflash2DraftStepRequest req = base_request(f);
        req.anchor = kAnchor - 1;
        req.cur_pos = kAnchor - 1;
        CHECK(expect_reject("anchor behind the ring end", f, ring, compose, req, dev,
                            "the anchor must equal the committed end"));
    }
    {
        uint32_t floor = 0;
        Dflash2RingState ring = committed_ring(f, kAnchor, floor);
        dev.ring = &ring;
        Dflash2DraftStepRequest req = base_request(f);
        req.cur_pos = kAnchor + 1;
        CHECK(expect_reject("cur_pos ahead of the anchor", f, ring, compose, req, dev,
                            "the anchor must equal the live position"));
    }
    {
        Dflash2RingState ring;
        Dflash2SpanRingPlan span;
        std::string span_err;
        CHECK(dflash2_span_ring_plan(f.cfg, span, span_err));
        CHECK(dflash2_ring_record_prompt_taps(ring, span, kAnchor, 0, kAnchor, true, span_err));
        dev.ring = &ring;
        Dflash2DraftStepRequest req = base_request(f);
        CHECK(expect_reject("pending absorb", f, ring, compose, req, dev,
                            "an absorb is still pending"));
    }
    {
        uint32_t floor = 0;
        Dflash2RingState ring = committed_ring(f, kAnchor, floor);
        dflash2_ring_poison(ring, Dflash2RingPoisonCause::StreamFailure);
        dev.ring = &ring;
        Dflash2DraftStepRequest req = base_request(f);
        CHECK(expect_reject("poisoned ring", f, ring, compose, req, dev, "the ring is poisoned"));
        CHECK(dflash2_draft_step_abandoned(ring));
    }
    {
        uint32_t floor = 0;
        Dflash2RingState ring = committed_ring(f, kAnchor, floor);
        CHECK(dflash2_ring_begin_draft(ring, kAnchor, err));
        dev.ring = &ring;
        Dflash2DraftStepRequest req = base_request(f);
        CHECK(expect_reject("draft in flight", f, ring, compose, req, dev,
                            "nor holding a rewritable draft residue"));
        CHECK(dflash2_ring_complete_draft(ring, true, err));
        Dflash2DraftStepRequest second = base_request(f);
        CHECK(expect_reject("completed but unverified block", f, ring, compose, second, dev,
                            "nor holding a rewritable draft residue"));
    }
    {
        // A verify absorb's residue is a legal start: the next block rewrites the tail.
        uint32_t floor = 0;
        Dflash2RingState ring = committed_ring(f, kAnchor, floor);
        CHECK(dflash2_ring_begin_draft(ring, kAnchor, err));
        CHECK(dflash2_ring_complete_draft(ring, true, err));
        CHECK(dflash2_ring_record_target_taps(ring, 16, 3, true, err));
        CHECK(dflash2_ring_begin_absorb(ring, err));
        CHECK(dflash2_ring_complete_absorb(ring, true, err));
        CHECK(ring.phase == Dflash2RingPhase::DraftDirty);
        CHECK(ring.draft_residue);
        CHECK(ring.end == kAnchor + 3);
        CHECK(dflash2_draft_step_ring_ready(ring, ring.end, ring.end, err));
    }
    std::puts("[PASS 9/29] only a finished retained prefill at anchor == cur_pos == end starts a block; a residue rewrite is admitted.");
}

void test_bounds_and_modes() {
    Fixture f = make_fixture();
    uint32_t floor = 0;
    Dflash2RingState ring = committed_ring(f, kAnchor, floor);
    Dflash2ComposeState compose;
    FakeDevice dev;
    dev.ring = &ring;
    dev.compose_state = &compose;

    {
        Dflash2DraftStepRequest req = base_request(f, 0);
        CHECK(expect_reject("zero drafts", f, ring, compose, req, dev,
                            "requested drafts must be in 1..15"));
    }
    {
        Dflash2DraftStepRequest req = base_request(f, 16);
        CHECK(expect_reject("sixteen drafts", f, ring, compose, req, dev,
                            "requested drafts must be in 1..15"));
    }
    {
        Dflash2DraftStepRequest req = base_request(f, -3);
        CHECK(expect_reject("negative drafts", f, ring, compose, req, dev,
                            "requested drafts must be in 1..15"));
    }
    {
        Fixture small = make_fixture(8);
        uint32_t small_floor = 0;
        Dflash2RingState small_ring = committed_ring(small, kAnchor, small_floor);
        dev.ring = &small_ring;
        Dflash2DraftStepRequest req = base_request(small, 8);
        CHECK(expect_reject("eight drafts on an eight-row chunk", small, small_ring, compose, req,
                            dev, "exceed max_chunk - 1 = 7"));
        Dflash2DraftStepRequest wide = base_request(small, 15);
        CHECK(expect_reject("fifteen drafts on an eight-row chunk", small, small_ring, compose,
                            wide, dev, "exceed max_chunk - 1 = 7"));
        dev.ring = &ring;
    }
    {
        Fixture one = make_fixture(1);
        uint32_t one_floor = 0;
        Dflash2RingState one_ring = committed_ring(one, kAnchor, one_floor);
        dev.ring = &one_ring;
        Dflash2DraftStepRequest req = base_request(one, 1);
        CHECK(expect_reject("one draft on a one-row chunk", one, one_ring, compose, req, dev,
                            "exceed max_chunk - 1 = 0"));
        dev.ring = &ring;
    }
    {
        Dflash2DraftStepRequest req = base_request(f);
        req.facts.tree_mode = true;
        CHECK(expect_reject("tree mode", f, ring, compose, req, dev,
                            "tree mode is not supported"));
    }
    {
        Dflash2DraftStepRequest req = base_request(f);
        req.facts.kv_snapshots = true;
        CHECK(expect_reject("kv snapshots", f, ring, compose, req, dev,
                            "KV ring snapshots are not supported"));
    }
    {
        Dflash2DraftStepRequest req = base_request(f);
        req.facts.use_shortlist = true;
        CHECK(expect_reject("shortlist", f, ring, compose, req, dev,
                            "the shortlist head is not supported"));
    }
    {
        Dflash2DraftStepRequest req = base_request(f);
        req.facts.mtp_active = true;
        CHECK(expect_reject("mtp active", f, ring, compose, req, dev,
                            "another drafter is active"));
    }
    {
        Dflash2DraftStepRequest req = base_request(f);
        req.facts.lookup_active = true;
        CHECK(expect_reject("lookup active", f, ring, compose, req, dev,
                            "another drafter is active"));
    }
    {
        Dflash2DraftStepRequest req = base_request(f);
        req.facts.suffix_active = true;
        CHECK(expect_reject("suffix active", f, ring, compose, req, dev,
                            "another drafter is active"));
    }
    {
        // Extreme integers are refused by value, before any arithmetic touches them.
        Dflash2DraftStepRequest req = base_request(f, INT_MAX);
        CHECK(expect_reject("INT_MAX drafts", f, ring, compose, req, dev,
                            "requested drafts must be in 1..15"));
        Dflash2DraftStepRequest low = base_request(f, INT_MIN);
        CHECK(expect_reject("INT_MIN drafts", f, ring, compose, low, dev,
                            "requested drafts must be in 1..15"));
    }
    {
        // A block that would run past the 32-bit position space is refused, and the ring
        // reached that position through a real absorb.
        const uint32_t rows = 0xFFFFFFFBu;
        uint32_t near_floor = 0;
        Dflash2RingState near_ring = committed_ring(f, rows, near_floor);
        CHECK(near_ring.end == rows);
        dev.ring = &near_ring;
        Dflash2DraftStepRequest req = base_request(f);
        req.anchor = rows;
        req.cur_pos = rows;
        CHECK(expect_reject("block past the position space", f, near_ring, compose, req, dev,
                            "would run past the 32-bit position space"));
        dev.ring = &ring;
    }
    std::puts("[PASS 10/29] the draft bound is 1..15 and max_chunk - 1; out-of-range counts and positions are refused by value.");
}

void test_device_stream_and_handle_facts() {
    Fixture f = make_fixture();
    uint32_t floor = 0;
    Dflash2RingState ring = committed_ring(f, kAnchor, floor);
    Dflash2ComposeState compose;
    FakeDevice dev;
    dev.ring = &ring;
    dev.compose_state = &compose;

    const auto reject_with = [&](const char* what, void (*mutate)(Dflash2DraftStepFacts&),
                                 const char* needle) {
        Dflash2DraftStepRequest req = base_request(f);
        mutate(req.facts);
        CHECK(expect_reject(what, f, ring, compose, req, dev, needle));
    };
    reject_with("stream on another device",
                [](Dflash2DraftStepFacts& x) { x.stream_device = 1; },
                "the launch stream is on device 1");
    reject_with("handle on another device",
                [](Dflash2DraftStepFacts& x) { x.handle_device = 2; },
                "the BLAS handle is on device 2");
    reject_with("negative device", [](Dflash2DraftStepFacts& x) { x.device = -1; },
                "a real device id is required");
    reject_with("missing stream", [](Dflash2DraftStepFacts& x) { x.stream = nullptr; },
                "the launch stream is missing");
    reject_with("missing handle", [](Dflash2DraftStepFacts& x) { x.cublas = nullptr; },
                "the borrowed BLAS handle is missing");
    reject_with("stream not the session's",
                [](Dflash2DraftStepFacts& x) { x.stream_is_session_compute = false; },
                "must be the session's compute stream");
    reject_with("handle not the session's",
                [](Dflash2DraftStepFacts& x) { x.handle_is_session_borrow = false; },
                "must be the session's borrowed handle");
    reject_with("zero chunk", [](Dflash2DraftStepFacts& x) { x.max_chunk = 0; },
                "max_chunk must be the target's row capacity");
    {
        Dflash2DraftStepRequest req = base_request(f);
        req.facts.max_chunk = kMaxChunk + 1;
        CHECK(expect_reject("plan sized for another chunk", f, ring, compose, req, dev,
                            "the buffer plan is sized for max_chunk"));
    }
    std::puts("[PASS 11/29] device, stream and handle must be one device and the session's own; the plan must match max_chunk.");
}

void test_staging_and_mapped_bounds() {
    Fixture f = make_fixture();
    uint32_t floor = 0;
    Dflash2RingState ring = committed_ring(f, kAnchor, floor);
    Dflash2ComposeState compose;
    FakeDevice dev;
    dev.ring = &ring;
    dev.compose_state = &compose;

    const auto reject_staging = [&](const char* what, void (*mutate)(Dflash2DraftStepStaging&),
                                    const char* needle) {
        Dflash2DraftStepRequest req = base_request(f);
        mutate(req.staging);
        CHECK(expect_reject(what, f, ring, compose, req, dev, needle));
    };
    reject_staging("missing host rows",
                   [](Dflash2DraftStepStaging& s) { s.host_rows = nullptr; },
                   "the host staging rows are missing");
    reject_staging("missing device rows",
                   [](Dflash2DraftStepStaging& s) { s.device_rows = nullptr; },
                   "the device embedding rows are missing");
    reject_staging("short host rows",
                   [](Dflash2DraftStepStaging& s) { s.host_rows_bytes = 98302; },
                   "bytes, expected exactly 98304");
    reject_staging("long device rows",
                   [](Dflash2DraftStepStaging& s) { s.device_rows_bytes = 98306; },
                   "bytes, expected exactly 98304");
    reject_staging("misaligned host rows",
                   [](Dflash2DraftStepStaging& s) {
                       s.host_rows = reinterpret_cast<uint16_t*>(
                           reinterpret_cast<uintptr_t>(s.host_rows) + 2u);
                   },
                   "the host staging rows are not 8-byte aligned");

    const auto reject_mapped = [&](const char* what, void (*mutate)(Dflash2DraftStepMapped&),
                                   const char* needle) {
        Dflash2DraftStepRequest req = base_request(f);
        mutate(req.mapped);
        CHECK(expect_reject(what, f, ring, compose, req, dev, needle));
    };
    reject_mapped("missing seq host", [](Dflash2DraftStepMapped& m) { m.seq_host = nullptr; },
                  "the mapped seq host view is missing");
    reject_mapped("missing probs host", [](Dflash2DraftStepMapped& m) { m.probs_host = nullptr; },
                  "the mapped probs host view is missing");
    reject_mapped("missing seq device buffer",
                  [](Dflash2DraftStepMapped& m) { m.seq_device = nullptr; },
                  "the mapped seq device buffer is missing");
    reject_mapped("missing probs device buffer",
                  [](Dflash2DraftStepMapped& m) { m.probs_device = nullptr; },
                  "the mapped probs device buffer is missing");
    reject_mapped("short seq host", [](Dflash2DraftStepMapped& m) { m.seq_host_bytes = 60; },
                  "the mapped seq host view is 60 bytes");
    reject_mapped("long probs host", [](Dflash2DraftStepMapped& m) { m.probs_host_bytes = 64; },
                  "the mapped probs host view is 64 bytes");
    reject_mapped("overlapping mapped views",
                  [](Dflash2DraftStepMapped& m) {
                      m.probs_host = reinterpret_cast<float*>(m.seq_host + 8);
                  },
                  "the mapped seq host view and probs host view overlap");
    reject_mapped("host view inside the device buffer",
                  [](Dflash2DraftStepMapped& m) {
                      // A copy-back whose host view lies inside the device range would
                      // copy a buffer onto itself.
                      m.seq_host = reinterpret_cast<uint32_t*>(
                          reinterpret_cast<uintptr_t>(m.seq_device) + 4u);
                  },
                  "overlap");

    // Equal begins are only an exemption for the two same-role pairs. A cross-role pair
    // that starts at the same address is one allocation handed in under two roles, and
    // the host-host case is caught by nothing else at all.
    reject_mapped("seq host is the probs host",
                  [](Dflash2DraftStepMapped& m) {
                      m.probs_host = reinterpret_cast<float*>(m.seq_host);
                  },
                  "the mapped seq host view and probs host view overlap");
    reject_mapped("seq host is the probs device buffer",
                  [](Dflash2DraftStepMapped& m) {
                      m.probs_device = reinterpret_cast<float*>(m.seq_host);
                  },
                  "the mapped seq host view and probs device buffer overlap");
    reject_mapped("probs host is the seq device buffer",
                  [](Dflash2DraftStepMapped& m) {
                      m.seq_device = reinterpret_cast<uint32_t*>(m.probs_host);
                  },
                  "the mapped probs host view and seq device buffer overlap");
    reject_mapped("seq device buffer is the probs device buffer",
                  [](Dflash2DraftStepMapped& m) {
                      m.probs_device = reinterpret_cast<float*>(m.seq_device);
                  },
                  "the mapped seq device buffer and probs device buffer overlap");
    std::puts("[PASS 12/29] the staged extents are exactly 98304 bytes and the mapped views exactly 64/60 bytes at 4-byte alignment.");
}

void test_cross_stage_identity_is_one_pipeline() {
    Fixture f = make_fixture();
    uint32_t floor = 0;
    Dflash2RingState ring = committed_ring(f, kAnchor, floor);
    Dflash2ComposeState compose;
    FakeDevice dev;
    dev.ring = &ring;
    dev.compose_state = &compose;

    const auto reject = [&](const char* what, void (*mutate)(Fixture&), const char* needle) {
        Fixture local = make_fixture();
        uint32_t local_floor = 0;
        Dflash2RingState local_ring = committed_ring(local, kAnchor, local_floor);
        dev.ring = &local_ring;
        mutate(local);
        Dflash2DraftStepRequest req = base_request(local);
        CHECK(expect_reject(what, local, local_ring, compose, req, dev, needle));
        dev.ring = &ring;
    };
    reject("embed rows are not the uploaded rows",
           [](Fixture& x) { x.embed.emb_rows = fake_cptr(kEmbRowsBase + 98304ULL); },
           "the compose embedding rows are not the uploaded device rows");
    reject("embed rows extent",
           [](Fixture& x) { x.embed.emb_rows_bytes = 98302ULL; },
           "capacity 98302 is smaller than required 98304");
    reject("head activation is not x",
           [](Fixture& x) { x.head_buffers.activation = fake_cptr(kXcBase); },
           "the head activation is not the composed x buffer");
    reject("hproj input is not x",
           [](Fixture& x) { x.hproj_buffers.input = fake_cptr(kXcBase); },
           "the hidden projection input is not the composed x buffer");
    reject("head activation capacity",
           [](Fixture& x) { x.head_buffers.activation_bytes = 98302ULL; },
           "activation capacity 98302 is smaller than required");
    reject("selector logits are not the head logits",
           [](Fixture& x) { x.selector.logits = fake_cptr(kLogitsBase + 16ULL); },
           "the selector logits are not the head's logits buffer");
    reject("selector hid is not the hproj output",
           [](Fixture& x) { x.selector.hid = fake_cptr(kHidBase + 7680ULL); },
           "the selector hid rows are not the hidden projection output");
    reject("selector seq is not the declared device buffer",
           [](Fixture& x) { x.selector.seq = fake_ptr(kSeqAliasBase + 64ULL); },
           "the selector seq pointer is not the declared device buffer");
    reject("selector probs is not the declared device buffer",
           [](Fixture& x) { x.selector.probs = fake_ptr(kProbsAliasBase + 60ULL); },
           "the selector probs pointer is not the declared device buffer");
    reject("missing views",
           [](Fixture& x) { x.views.codebooks = nullptr; },
           "the selector codebook view is required");
    std::puts("[PASS 13/29] the four stage views must describe one pipeline, not four unrelated buffer sets.");
}

void test_each_stage_failure_poisons_and_never_exposes_output() {
    const Dflash2DraftStepStage stages[] = {
        Dflash2DraftStepStage::Upload,      Dflash2DraftStepStage::Compose,
        Dflash2DraftStepStage::Head,        Dflash2DraftStepStage::Hproj,
        Dflash2DraftStepStage::PublishSeq0, Dflash2DraftStepStage::Selector,
    };
    for (Dflash2DraftStepStage stage : stages) {
        Fixture f = make_fixture();
        uint32_t floor = 0;
        Dflash2RingState ring = committed_ring(f, kAnchor, floor);
        Dflash2ComposeState compose;
        FakeDevice dev;
        dev.ring = &ring;
        dev.compose_state = &compose;
        dev.fail_enabled = true;
        dev.fail_stage = stage;
        Dflash2DraftStepRequest req = base_request(f);
        Dflash2DraftStepResult result = sentinel_result();
        std::string err;
        const bool ok = dflash2_draft_step(ring, compose, req, dev.device(), result, err);
        const char* name = dflash2_draft_step_stage_name(stage);
        if (ok) {
            std::fprintf(stderr, "FAIL failing %s: reported success\n", name);
            ++g_failures;
        }
        if (err.find(name) == std::string::npos) {
            std::fprintf(stderr, "FAIL failing %s: message \"%s\" does not name the stage\n", name,
                         err.c_str());
            ++g_failures;
        }
        if (!same_result(result, sentinel_result())) {
            std::fprintf(stderr, "FAIL failing %s: partial output was exposed\n", name);
            ++g_failures;
        }
        CHECK(ring.phase == Dflash2RingPhase::Poisoned);
        CHECK(ring.poison == Dflash2RingPoisonCause::StreamFailure);
        CHECK(dflash2_draft_step_abandoned(ring));
        // Exactly one drain was issued for the abort, it was told the failing stage, and
        // the caller is not parked when it succeeded.
        CHECK(dev.sync_stages.size() == 1);
        if (!dev.sync_stages.empty()) CHECK(dev.sync_stages[0] == name);
        CHECK(dev.park_calls == 0);
        CHECK(dev.acquire_calls == 0);
        if (stage != Dflash2DraftStepStage::Upload) {
            CHECK(compose.phase == Dflash2ComposePhase::Poisoned);
            CHECK(compose.rings_indeterminate);
        }
    }
    {
        // A staging failure happens before the ring is touched: nothing is poisoned,
        // nothing is drained, nothing is parked and the result stays untouched.
        Fixture f = make_fixture();
        uint32_t floor = 0;
        Dflash2RingState ring = committed_ring(f, kAnchor, floor);
        Dflash2ComposeState compose;
        FakeDevice dev;
        dev.ring = &ring;
        dev.compose_state = &compose;
        dev.fail_enabled = true;
        dev.fail_stage = Dflash2DraftStepStage::StageEmbed;
        Dflash2DraftStepRequest req = base_request(f);
        Dflash2DraftStepResult result = sentinel_result();
        std::string err;
        CHECK(!dflash2_draft_step(ring, compose, req, dev.device(), result, err));
        CHECK(err.find("stage_embed") != std::string::npos);
        CHECK(ring.phase == Dflash2RingPhase::Committed);
        CHECK(!ring.draft_started);
        CHECK(dev.sync_stages.empty());
        CHECK(dev.park_calls == 0);
        CHECK(same_result(result, sentinel_result()));
    }
    std::puts("[PASS 14/29] each device-stage failure poisons the ring, drains once and never exposes a partial result.");
}

void test_exceptions_at_each_boundary() {
    const Dflash2DraftStepStage stages[] = {
        Dflash2DraftStepStage::StageEmbed, Dflash2DraftStepStage::Upload,
        Dflash2DraftStepStage::Compose,    Dflash2DraftStepStage::Head,
        Dflash2DraftStepStage::Hproj,      Dflash2DraftStepStage::PublishSeq0,
        Dflash2DraftStepStage::Selector,
    };
    for (Dflash2DraftStepStage stage : stages) {
        Fixture f = make_fixture();
        uint32_t floor = 0;
        Dflash2RingState ring = committed_ring(f, kAnchor, floor);
        Dflash2ComposeState compose;
        FakeDevice dev;
        dev.ring = &ring;
        dev.compose_state = &compose;
        dev.throw_enabled = true;
        dev.throw_stage = stage;
        Dflash2DraftStepRequest req = base_request(f);
        Dflash2DraftStepResult result = sentinel_result();
        std::string err;
        const bool ok = dflash2_draft_step(ring, compose, req, dev.device(), result, err);
        const char* name = dflash2_draft_step_stage_name(stage);
        if (ok) {
            std::fprintf(stderr, "FAIL throwing %s: reported success\n", name);
            ++g_failures;
        }
        if (err.find(name) == std::string::npos) {
            std::fprintf(stderr, "FAIL throwing %s: message \"%s\" does not name the stage\n", name,
                         err.c_str());
            ++g_failures;
        }
        if (err.find("threw") == std::string::npos) {
            std::fprintf(stderr, "FAIL throwing %s: message does not say it threw\n", name);
            ++g_failures;
        }
        CHECK(same_result(result, sentinel_result()));
        if (stage == Dflash2DraftStepStage::StageEmbed) {
            // Before the ring start: nothing poisoned, nothing drained.
            CHECK(ring.phase == Dflash2RingPhase::Committed);
            CHECK(dev.sync_stages.empty());
            CHECK(dev.park_calls == 0);
        } else {
            CHECK(ring.phase == Dflash2RingPhase::Poisoned);
            CHECK(dev.sync_stages.size() == 1);
            CHECK(dev.park_calls == 0);
        }
    }
    std::puts("[PASS 15/29] a throwing callback at every boundary aborts the block without exposing output.");
}

void test_uncertain_drain_parks_the_caller() {
    const Dflash2DraftStepStage stages[] = {Dflash2DraftStepStage::Compose,
                                            Dflash2DraftStepStage::Selector,
                                            Dflash2DraftStepStage::Sync};
    for (Dflash2DraftStepStage stage : stages) {
        Fixture f = make_fixture();
        uint32_t floor = 0;
        Dflash2RingState ring = committed_ring(f, kAnchor, floor);
        Dflash2ComposeState compose;
        FakeDevice dev;
        dev.ring = &ring;
        dev.compose_state = &compose;
        if (stage == Dflash2DraftStepStage::Sync) {
            dev.sync_fails = true;
        } else {
            dev.fail_enabled = true;
            dev.fail_stage = stage;
            dev.sync_fails = true;
        }
        Dflash2DraftStepRequest req = base_request(f);
        Dflash2DraftStepResult result = sentinel_result();
        std::string err;
        CHECK(!dflash2_draft_step(ring, compose, req, dev.device(), result, err));
        const char* name = dflash2_draft_step_stage_name(stage);
        CHECK(err.find("parked") != std::string::npos);
        CHECK(err.find(name) != std::string::npos);
        CHECK(dev.park_calls == 1);
        CHECK(dev.park_stage == name);
        CHECK(dev.park_reason.find("parked") != std::string::npos);
        CHECK(ring.phase == Dflash2RingPhase::Poisoned);
        CHECK(same_result(result, sentinel_result()));
        // A failing success-path drain is not drained twice.
        if (stage == Dflash2DraftStepStage::Sync) CHECK(dev.sync_stages.size() == 1);
    }
    {
        // The drain itself throws: the outcome is just as uncertain, so the caller parks.
        Fixture f = make_fixture();
        uint32_t floor = 0;
        Dflash2RingState ring = committed_ring(f, kAnchor, floor);
        Dflash2ComposeState compose;
        FakeDevice dev;
        dev.ring = &ring;
        dev.compose_state = &compose;
        dev.fail_enabled = true;
        dev.fail_stage = Dflash2DraftStepStage::Head;
        dev.sync_throws = true;
        Dflash2DraftStepRequest req = base_request(f);
        Dflash2DraftStepResult result = sentinel_result();
        std::string err;
        CHECK(!dflash2_draft_step(ring, compose, req, dev.device(), result, err));
        CHECK(dev.park_calls == 1);
        CHECK(err.find("parked") != std::string::npos);
        CHECK(ring.phase == Dflash2RingPhase::Poisoned);
        CHECK(same_result(result, sentinel_result()));
    }
    std::puts("[PASS 16/29] an uncertain drain parks the caller through the mandatory callback and never reports a plain failure.");
}

void test_failing_final_drain_is_parked_not_retried() {
    Fixture f = make_fixture();
    uint32_t floor = 0;
    Dflash2RingState ring = committed_ring(f, kAnchor, floor);
    Dflash2ComposeState compose;
    FakeDevice dev;
    dev.ring = &ring;
    dev.compose_state = &compose;
    dev.sync_fails = true;
    Dflash2DraftStepRequest req = base_request(f);
    Dflash2DraftStepResult result = sentinel_result();
    std::string err;
    // The success-path drain fails. That drain was already attempted, so the abort does
    // not issue a second one; the state is uncertain, so the caller parks.
    CHECK(!dflash2_draft_step(ring, compose, req, dev.device(), result, err));
    CHECK(dev.park_calls == 1);
    CHECK(dev.sync_stages.size() == 1);
    CHECK(dev.park_stage == "sync");
    CHECK(ring.phase == Dflash2RingPhase::Poisoned);
    CHECK(same_result(result, sentinel_result()));
    std::puts("[PASS 17/29] a failing final drain parks once and is never retried.");
}

void test_output_validation_refuses_partial_or_out_of_range_slots() {
    {
        Fixture f = make_fixture();
        uint32_t floor = 0;
        Dflash2RingState ring = committed_ring(f, kAnchor, floor);
        Dflash2ComposeState compose;
        FakeDevice dev;
        dev.ring = &ring;
        dev.compose_state = &compose;
        dev.write_exhausted_marker = true;
        Dflash2DraftStepRequest req = base_request(f);
        Dflash2DraftStepResult result = sentinel_result();
        std::string err;
        CHECK(!dflash2_draft_step(ring, compose, req, dev.device(), result, err));
        CHECK(err.find("exhausted marker") != std::string::npos);
        CHECK(ring.phase == Dflash2RingPhase::Poisoned);
        CHECK(same_result(result, sentinel_result()));
    }
    {
        Fixture f = make_fixture();
        uint32_t floor = 0;
        Dflash2RingState ring = committed_ring(f, kAnchor, floor);
        Dflash2ComposeState compose;
        FakeDevice dev;
        dev.ring = &ring;
        dev.compose_state = &compose;
        dev.write_out_of_vocab = true;
        Dflash2DraftStepRequest req = base_request(f);
        Dflash2DraftStepResult result = sentinel_result();
        std::string err;
        CHECK(!dflash2_draft_step(ring, compose, req, dev.device(), result, err));
        CHECK(err.find("outside the vocabulary") != std::string::npos);
        CHECK(same_result(result, sentinel_result()));
    }
    {
        Fixture f = make_fixture();
        uint32_t floor = 0;
        Dflash2RingState ring = committed_ring(f, kAnchor, floor);
        Dflash2ComposeState compose;
        FakeDevice dev;
        dev.ring = &ring;
        dev.compose_state = &compose;
        dev.write_bad_probability = true;
        Dflash2DraftStepRequest req = base_request(f);
        Dflash2DraftStepResult result = sentinel_result();
        std::string err;
        CHECK(!dflash2_draft_step(ring, compose, req, dev.device(), result, err));
        CHECK(err.find("probability outside [0, 1]") != std::string::npos);
        CHECK(same_result(result, sentinel_result()));
    }
    std::puts("[PASS 18/29] all 15 slots are validated before exposure; the exhausted marker, an out-of-vocabulary id and a bad probability each abandon the block.");
}

void test_pending_token_and_mask_policy() {
    Fixture f = make_fixture();
    uint32_t floor = 0;
    Dflash2RingState ring = committed_ring(f, kAnchor, floor);
    Dflash2ComposeState compose;
    FakeDevice dev;
    dev.ring = &ring;
    dev.compose_state = &compose;
    {
        Dflash2DraftStepRequest req = base_request(f);
        req.pending_token = -1;
        CHECK(expect_reject("negative pending token", f, ring, compose, req, dev,
                            "is outside [0, 262144)"));
    }
    {
        Dflash2DraftStepRequest req = base_request(f);
        req.pending_token = 262144;
        CHECK(expect_reject("pending token past vocabulary", f, ring, compose, req, dev,
                            "is outside [0, 262144)"));
    }
    {
        Fixture local = make_fixture();
        local.cfg.mask_token_id = 0;
        uint32_t local_floor = 0;
        Dflash2RingState local_ring = committed_ring(local, kAnchor, local_floor);
        dev.ring = &local_ring;
        Dflash2DraftStepRequest req = base_request(local);
        CHECK(expect_reject("mask id 0", local, local_ring, compose, req, dev,
                            "unsupported mask token id"));
        dev.ring = &ring;
    }
    std::puts("[PASS 19/29] the pending token must be a real row and the mask id stays the pinned 999.");
}

void test_embed_table_view_is_required_and_checked() {
    Fixture f = make_fixture();
    uint32_t floor = 0;
    Dflash2RingState ring = committed_ring(f, kAnchor, floor);
    Dflash2ComposeState compose;
    FakeDevice dev;
    dev.ring = &ring;
    dev.compose_state = &compose;

    {
        Dflash2DraftStepRequest req = base_request(f);
        req.views.embed_table = nullptr;
        CHECK(expect_reject("no embedding table view", f, ring, compose, req, dev,
                            "the embedding table view is required"));
    }
    {
        Fixture local = make_fixture();
        local.embed_table.raw = nullptr;
        uint32_t local_floor = 0;
        Dflash2RingState local_ring = committed_ring(local, kAnchor, local_floor);
        dev.ring = &local_ring;
        Dflash2DraftStepRequest req = base_request(local);
        CHECK(expect_reject("table storage missing", local, local_ring, compose, req, dev,
                            "the embedding table storage is missing"));
        dev.ring = &ring;
    }
    {
        Fixture local = make_fixture();
        local.embed_table.hidden_size = 4096;
        uint32_t local_floor = 0;
        Dflash2RingState local_ring = committed_ring(local, kAnchor, local_floor);
        dev.ring = &local_ring;
        Dflash2DraftStepRequest req = base_request(local);
        CHECK(expect_reject("table width mismatch", local, local_ring, compose, req, dev,
                            "expected 262144x3072"));
        dev.ring = &ring;
    }
    {
        Fixture local = make_fixture();
        local.embed_table.row_bytes = 1000;
        uint32_t local_floor = 0;
        Dflash2RingState local_ring = committed_ring(local, kAnchor, local_floor);
        dev.ring = &local_ring;
        Dflash2DraftStepRequest req = base_request(local);
        CHECK(expect_reject("table row extent mismatch", local, local_ring, compose, req, dev,
                            "bytes, expected 6144"));
        dev.ring = &ring;
    }
    {
        // A non-BF16 table needs the caller's F32 scratch, exactly as the gather documents.
        Fixture local = make_fixture();
        local.embed_table.qtype = NcQuantType::F16;
        uint32_t local_floor = 0;
        Dflash2RingState local_ring = committed_ring(local, kAnchor, local_floor);
        dev.ring = &local_ring;
        Dflash2DraftStepRequest req = base_request(local);
        CHECK(expect_reject("non-BF16 table without scratch", local, local_ring, compose, req, dev,
                            "needs the F32 row scratch"));
        dev.ring = &ring;
    }
    {
        // With the scratch supplied, the same non-BF16 table is admitted.
        Fixture local = make_fixture();
        local.embed_table.qtype = NcQuantType::F16;
        std::unique_ptr<float[]> scratch(new float[4096]());
        local.staging.scratch = scratch.get();
        local.staging.scratch_bytes = 4096ULL * sizeof(float);
        uint32_t local_floor = 0;
        Dflash2RingState local_ring = committed_ring(local, kAnchor, local_floor);
        Dflash2ComposeState local_compose;
        FakeDevice local_dev;
        local_dev.ring = &local_ring;
        local_dev.compose_state = &local_compose;
        Dflash2DraftStepRequest req = base_request(local);
        Dflash2DraftStepResult result;
        std::string err;
        CHECK(dflash2_draft_step(local_ring, local_compose, req, local_dev.device(), result, err));
        CHECK(result.outcome == Dflash2DraftStepOutcome::Drafted);
    }

    // The gather reads exactly two table rows - the pending token's and the mask id's -
    // and writes the staged rows, plus the F32 scratch for a non-BF16 table. Those
    // ranges must be pairwise disjoint, so the same three overlaps the gather refuses
    // are refused here, before any callback runs.
    // Each case gets its own ring, compose state and device: a case that is wrongly
    // accepted must not leave a started block behind for the next one.
    const auto reject_table_overlap = [&](const char* what,
                                          void (*mutate)(Fixture&, std::unique_ptr<float[]>&),
                                          const char* needle) {
        Fixture local = make_fixture();
        std::unique_ptr<float[]> scratch;
        mutate(local, scratch);
        uint32_t local_floor = 0;
        Dflash2RingState local_ring = committed_ring(local, kAnchor, local_floor);
        Dflash2ComposeState local_compose;
        FakeDevice local_dev;
        local_dev.ring = &local_ring;
        local_dev.compose_state = &local_compose;
        Dflash2DraftStepRequest req = base_request(local);
        CHECK(expect_reject(what, local, local_ring, local_compose, req, local_dev, needle));
    };
    reject_table_overlap(
        "pending table row over the staged rows",
        [](Fixture& x, std::unique_ptr<float[]>&) {
            // The pending row starts pending_token rows past the table base, so the base
            // has to sit that far below the staged rows for the accessed row to land on
            // them.
            x.embed_table.raw = reinterpret_cast<const uint8_t*>(
                reinterpret_cast<uintptr_t>(x.staging.host_rows) -
                (uintptr_t)kPending * 6144ULL);
        },
        "the staged embedding rows and the accessed embedding table rows overlap");
    reject_table_overlap(
        "mask table row over the staged rows",
        [](Fixture& x, std::unique_ptr<float[]>&) {
            // The mask row is 999 * 6144 bytes past the table base, so the base has to
            // sit that far below the staged rows for the mask row to land on them.
            x.embed_table.raw = reinterpret_cast<const uint8_t*>(
                reinterpret_cast<uintptr_t>(x.staging.host_rows) - 999ULL * 6144ULL);
            // Only the mask row lands on the staged rows: the pending row is 4242 rows
            // past the base and stays clear of them.
        },
        "the staged embedding rows and the accessed embedding table rows overlap");
    reject_table_overlap(
        "table row over the F32 scratch",
        [](Fixture& x, std::unique_ptr<float[]>&) {
            // Put the scratch exactly on the pending token's table row. Both addresses are
            // chosen rather than allocated, so the pair is deterministic and no real
            // allocation can accidentally land next to the table.
            x.embed_table.qtype = NcQuantType::F16;
            x.staging.scratch = reinterpret_cast<float*>(
                reinterpret_cast<uintptr_t>(x.embed_table.raw) + (uintptr_t)kPending * 6144ULL);
            x.staging.scratch_bytes = 4096ULL * sizeof(float);
        },
        "the F32 row scratch and the accessed embedding table rows overlap");
    reject_table_overlap(
        "F32 scratch over the staged rows",
        [](Fixture& x, std::unique_ptr<float[]>&) {
            x.embed_table.qtype = NcQuantType::F16;
            x.staging.scratch = reinterpret_cast<float*>(x.staging.host_rows);
            x.staging.scratch_bytes = 4096ULL * sizeof(float);
        },
        "the staged embedding rows and the F32 row scratch overlap");

    // The same table and a disjoint scratch are still admitted: the checks reject only
    // real overlap, not a BF16 table without scratch or a non-BF16 table with one.
    {
        Fixture local = make_fixture();
        std::unique_ptr<float[]> scratch(new float[4096]());
        local.embed_table.qtype = NcQuantType::F16;
        local.staging.scratch = scratch.get();
        local.staging.scratch_bytes = 4096ULL * sizeof(float);
        uint32_t local_floor = 0;
        Dflash2RingState local_ring = committed_ring(local, kAnchor, local_floor);
        Dflash2ComposeState local_compose;
        FakeDevice local_dev;
        local_dev.ring = &local_ring;
        local_dev.compose_state = &local_compose;
        Dflash2DraftStepRequest req = base_request(local);
        Dflash2DraftStepResult result;
        std::string err;
        CHECK(dflash2_draft_step(local_ring, local_compose, req, local_dev.device(), result, err));
        CHECK(result.outcome == Dflash2DraftStepOutcome::Drafted);
    }
    std::puts("[PASS 20/29] the embed table view is required, its geometry and row extent are checked, a non-BF16 table needs the declared F32 scratch, and the gather's three overlap checks are enforced.");
}

void test_compose_state_must_be_idle() {
    Fixture f = make_fixture();
    uint32_t floor = 0;
    Dflash2RingState ring = committed_ring(f, kAnchor, floor);
    Dflash2ComposeState compose;
    dflash2_compose_state_begin(compose, kAnchor);
    FakeDevice dev;
    dev.ring = &ring;
    dev.compose_state = &compose;
    Dflash2DraftStepRequest req = base_request(f);
    CHECK(expect_reject("compose already launched", f, ring, compose, req, dev,
                        "the compose state is not idle"));

    Dflash2ComposeState poisoned;
    dflash2_compose_state_poison(poisoned, "layer2");
    FakeDevice dev2;
    dev2.ring = &ring;
    dev2.compose_state = &poisoned;
    Dflash2DraftStepRequest req2 = base_request(f);
    CHECK(expect_reject("compose poisoned", f, ring, poisoned, req2, dev2,
                        "the compose state is not idle"));
    std::puts("[PASS 21/29] a launched or poisoned compose state refuses a new block until the caller rebuilds.");
}

void test_incomplete_device_seam_is_refused_before_anything_runs() {
    Fixture f = make_fixture();
    uint32_t floor = 0;
    Dflash2RingState ring = committed_ring(f, kAnchor, floor);
    Dflash2ComposeState compose;
    FakeDevice dev;
    dev.ring = &ring;
    dev.compose_state = &compose;
    Dflash2DraftStepRequest req = base_request(f);

    Dflash2DraftStepResult result = sentinel_result();
    std::string err;
    {
        Dflash2DraftStepDevice seam = dev.device();
        seam.park = nullptr;
        CHECK(!dflash2_draft_step(ring, compose, req, seam, result, err));
        CHECK(err.find("the park callback") != std::string::npos);
        CHECK(ring.phase == Dflash2RingPhase::Committed);
        CHECK(same_result(result, sentinel_result()));
        CHECK(dev.calls.empty());
    }
    {
        Dflash2DraftStepDevice seam = dev.device();
        seam.acquire = nullptr;
        CHECK(!dflash2_draft_step(ring, compose, req, seam, result, err));
        CHECK(err.find("the acquire") != std::string::npos);
        CHECK(dev.calls.empty());
    }
    {
        // A missing context cannot be dispatched: every callback reaches the session
        // through it, so a step with no context is refused before any call.
        Dflash2DraftStepDevice seam = dev.device();
        seam.ctx = nullptr;
        CHECK(!dflash2_draft_step(ring, compose, req, seam, result, err));
        CHECK(err.find("the device context is missing") != std::string::npos);
        CHECK(ring.phase == Dflash2RingPhase::Committed);
        CHECK(same_result(result, sentinel_result()));
        CHECK(dev.calls.empty());
    }
    std::puts("[PASS 22/29] an incomplete seam or a null context is refused up front: no partial run and no dispatch without state.");
}

void test_second_step_needs_a_verify_in_between() {
    Fixture f = make_fixture();
    uint32_t floor = 0;
    Dflash2RingState ring = committed_ring(f, kAnchor, floor);
    Dflash2ComposeState compose;
    FakeDevice dev;
    dev.ring = &ring;
    dev.compose_state = &compose;
    Dflash2DraftStepRequest req = base_request(f);
    Dflash2DraftStepResult result;
    std::string err;
    CHECK(dflash2_draft_step(ring, compose, req, dev.device(), result, err));
    CHECK(ring.draft_complete);

    dev.calls.clear();
    Dflash2ComposeState rebuilt;
    dev.compose_state = &rebuilt;
    Dflash2DraftStepRequest again = base_request(f);
    Dflash2DraftStepResult second = sentinel_result();
    CHECK(!dflash2_draft_step(ring, rebuilt, again, dev.device(), second, err));
    CHECK(err.find("rewritable draft residue") != std::string::npos);
    CHECK(same_result(second, sentinel_result()));
    CHECK(dev.calls.empty());
    std::puts("[PASS 23/29] a completed block is never drafted twice; verify must come first.");
}

void test_legacy_verify_cap_is_five() {
    Fixture f = make_fixture();
    uint32_t floor = 0;
    for (int requested = 1; requested <= 15; ++requested) {
        Dflash2RingState ring = committed_ring(f, kAnchor, floor);
        Dflash2ComposeState compose;
        FakeDevice dev;
        dev.ring = &ring;
        dev.compose_state = &compose;
        Dflash2DraftStepRequest req = base_request(f, requested);
        Dflash2DraftStepResult result;
        std::string err;
        CHECK(dflash2_draft_step(ring, compose, req, dev.device(), result, err));
        CHECK(result.requested_slots == requested);
        CHECK(result.produced_slots == 15);
        const int expected =
            requested < nc_max_verify_drafts_live ? requested : nc_max_verify_drafts_live;
        CHECK(result.verify_slots == expected);
        CHECK(!result.verified);
        CHECK(result.accepted_drafts == -1);
        CHECK(result.committed_rows == -1);
    }
    CHECK(nc_max_verify_drafts_live == 5);
    CHECK(nc_max_verify_drafts(15, kMaxChunk, 5) == 5);
    CHECK(nc_max_verify_drafts(15, kMaxChunk) == 5);
    std::puts("[PASS 24/29] N in 1..15 produces 15 slots while verify_slots stays at the legacy cap of 5.");
}

void test_result_layout_and_abandoned_helper() {
    CHECK(offsetof(Dflash2DraftStepResult, outcome) == 0);
    CHECK(sizeof(Dflash2DraftStepResult::ids) == sizeof(uint32_t) * 15);
    CHECK(sizeof(Dflash2DraftStepResult::probs) == sizeof(float) * 15);
    Dflash2RingState clean;
    CHECK(!dflash2_draft_step_abandoned(clean));
    Dflash2RingState torn;
    torn.phase = Dflash2RingPhase::DraftDirty;
    torn.draft_started = true;
    CHECK(!dflash2_draft_step_abandoned(torn));
    dflash2_ring_poison(torn, Dflash2RingPoisonCause::PendingTermination);
    CHECK(dflash2_draft_step_abandoned(torn));
    CHECK(torn.poison == Dflash2RingPoisonCause::PendingTermination);

    Dflash2DraftStepResult fresh;
    CHECK(fresh.accepted_drafts == -1);
    CHECK(fresh.committed_rows == -1);
    CHECK(!fresh.verified);
    CHECK(fresh.outcome == Dflash2DraftStepOutcome::Abandoned);
    CHECK(fresh.mapped_mode == Dflash2DraftStepMappedMode::HostMappedAlias);
    // The comparison helper gates every sentinel assertion, so it has to see a
    // mapped-mode difference: two results that differ only in how seq/probs were made
    // coherent are not the same result.
    {
        Dflash2DraftStepResult alias = sentinel_result();
        Dflash2DraftStepResult copy_back = sentinel_result();
        copy_back.mapped_mode = Dflash2DraftStepMappedMode::DeviceLocalCopyBack;
        CHECK(!same_result(alias, copy_back));
        CHECK(same_result(alias, sentinel_result()));
    }
    std::puts("[PASS 25/29] the result layout is pinned and abandoned is distinct from a verified zero.");
}

void test_failed_step_leaves_the_mapped_host_views_untouched() {
    Fixture f = make_fixture();
    uint32_t seq_before[16];
    float probs_before[15];
    std::memcpy(seq_before, f.seq_host.get(), sizeof seq_before);
    std::memcpy(probs_before, f.probs_host.get(), sizeof probs_before);
    uint32_t floor = 0;
    Dflash2RingState ring = committed_ring(f, kAnchor, floor);
    Dflash2ComposeState compose;
    FakeDevice dev;
    dev.ring = &ring;
    dev.compose_state = &compose;
    dev.fail_enabled = true;
    dev.fail_stage = Dflash2DraftStepStage::Hproj;
    Dflash2DraftStepRequest req = base_request(f);
    Dflash2DraftStepResult result;
    std::string err;
    CHECK(!dflash2_draft_step(ring, compose, req, dev.device(), result, err));
    // The failure is before the publish, so no slot and no probability changed.
    CHECK(std::memcmp(seq_before + 1, f.seq_host.get() + 1, sizeof(uint32_t) * 15) == 0);
    CHECK(std::memcmp(probs_before, f.probs_host.get(), sizeof probs_before) == 0);
    std::puts("[PASS 26/29] a failed step never writes a slot or a probability into the host views.");
}

void test_staging_fills_the_exact_rows() {
    Fixture f = make_fixture();
    uint32_t floor = 0;
    Dflash2RingState ring = committed_ring(f, kAnchor, floor);
    Dflash2ComposeState compose;
    FakeDevice dev;
    dev.ring = &ring;
    dev.compose_state = &compose;
    Dflash2DraftStepRequest req = base_request(f);
    Dflash2DraftStepResult result;
    std::string err;
    CHECK(dflash2_draft_step(ring, compose, req, dev.device(), result, err));
    for (int r = 0; r < nc_dflash2_draft_step_rows; ++r)
        CHECK(f.host_rows.get()[(size_t)r * 3072] == (uint16_t)r);
    CHECK(dev.publish_value == (uint32_t)kPending);
    CHECK(f.seq_host.get()[0] == (uint32_t)kPending);
    CHECK(f.seq_host.get()[15] == 7014u);
    CHECK(f.probs_host.get()[14] == 0.25f);
    std::puts("[PASS 27/29] staging fills all 16 rows, publish writes seq[0] and the walk fills the 15 slots.");
}

void test_acquisition_failure_is_a_known_poison() {
    Fixture f = make_fixture();
    uint32_t floor = 0;
    Dflash2RingState ring = committed_ring(f, kAnchor, floor);
    Dflash2ComposeState compose;
    FakeDevice dev;
    dev.ring = &ring;
    dev.compose_state = &compose;
    dev.acquire_fails = true;
    Dflash2DraftStepRequest req = base_request(f);
    Dflash2DraftStepResult result = sentinel_result();
    std::string err;
    CHECK(!dflash2_draft_step(ring, compose, req, dev.device(), result, err));
    CHECK(err.find("acquire") != std::string::npos);
    // The drain succeeded, so the failure is known: poisoned, parked nowhere, and no
    // second drain.
    CHECK(dev.sync_stages.size() == 1);
    CHECK(dev.park_calls == 0);
    CHECK(ring.phase == Dflash2RingPhase::Poisoned);
    CHECK(same_result(result, sentinel_result()));

    Fixture g = make_fixture();
    uint32_t gfloor = 0;
    Dflash2RingState gring = committed_ring(g, kAnchor, gfloor);
    Dflash2ComposeState gcompose;
    FakeDevice gdev;
    gdev.ring = &gring;
    gdev.compose_state = &gcompose;
    gdev.acquire_throws = true;
    Dflash2DraftStepRequest greq = base_request(g);
    Dflash2DraftStepResult gresult = sentinel_result();
    CHECK(!dflash2_draft_step(gring, gcompose, greq, gdev.device(), gresult, err));
    CHECK(gdev.park_calls == 0);
    CHECK(gring.phase == Dflash2RingPhase::Poisoned);
    CHECK(same_result(gresult, sentinel_result()));
    std::puts("[PASS 28/29] a failed or throwing acquire is a known poison: neither parks, and neither exposes output.");
}

}  // namespace

int main() {
    test_happy_path_order_and_result();
    test_success_from_a_rewritable_draft_residue();
    test_plans_pin_row_one_and_the_6144_byte_offset();
    test_bad_slots_after_acquire_are_rejected_in_order();
    test_seq0_must_still_hold_the_pending_token();
    test_device_stage_count_and_stage_order_agree();
    test_host_mapped_alias_mode();
    test_mapped_mode_must_match_the_declared_pair();
    test_ring_ready_requires_a_finished_retained_prefill();
    test_bounds_and_modes();
    test_device_stream_and_handle_facts();
    test_staging_and_mapped_bounds();
    test_cross_stage_identity_is_one_pipeline();
    test_each_stage_failure_poisons_and_never_exposes_output();
    test_exceptions_at_each_boundary();
    test_uncertain_drain_parks_the_caller();
    test_failing_final_drain_is_parked_not_retried();
    test_output_validation_refuses_partial_or_out_of_range_slots();
    test_pending_token_and_mask_policy();
    test_embed_table_view_is_required_and_checked();
    test_compose_state_must_be_idle();
    test_incomplete_device_seam_is_refused_before_anything_runs();
    test_device_local_plan_ownership_is_not_read();
    test_second_step_needs_a_verify_in_between();
    test_legacy_verify_cap_is_five();
    test_result_layout_and_abandoned_helper();
    test_failed_step_leaves_the_mapped_host_views_untouched();
    test_staging_fills_the_exact_rows();
    test_acquisition_failure_is_a_known_poison();
    if (g_failures != 0) {
        std::fprintf(stderr, "FAILED: %d check(s)\n", g_failures);
        return 1;
    }
    std::puts("test_dflash2_draft_step: OK");
    return 0;
}
