// engine/tests/nemochonk/test_dflash2_buffers.cpp
//
// Host-only (CUDA-free) checks for the DFlash2 linear-mode runtime buffer plan
// (engine/include/strata/nemochonk/nc_dflash2_buffers.hpp). No CUDA, GPU,
// network or production service is used.
// =============================================================================

#include "strata/nemochonk/nc_dflash2_buffers.hpp"

#include <cstdint>
#include <cstdio>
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

const Dflash2BufferEntry* find_entry(const Dflash2BufferPlan& plan, const std::string& name) {
    for (const Dflash2BufferEntry& e : plan.entries) {
        if (e.name == name) return &e;
    }
    return nullptr;
}

struct ExpectedBuffer {
    const char* name;
    Dflash2BufferCategory category;
    Dflash2BufferOwnership ownership;
    Dflash2BufferLifetime lifetime;
    int layer;
    uint64_t elements;
    uint64_t element_bytes;
    uint64_t bytes;
    uint64_t min_alignment;
    uint64_t allocation_alignment;
};

// Independent pinned numbers derived from the TensorFold DFlash2Drafter init
// (nemochonk_dflash2.zig:81-210) at the published config geometry.
const ExpectedBuffer kExpected[] = {
    {"k_ring.0", Dflash2BufferCategory::KvRing, Dflash2BufferOwnership::DraftDevice,
     Dflash2BufferLifetime::DraftObject, 0, 4325376ULL, 2ULL, 8650752ULL, 8ULL, 256ULL},
    {"v_ring.0", Dflash2BufferCategory::KvRing, Dflash2BufferOwnership::DraftDevice,
     Dflash2BufferLifetime::DraftObject, 0, 4325376ULL, 2ULL, 8650752ULL, 8ULL, 256ULL},
    {"k_ring.1", Dflash2BufferCategory::KvRing, Dflash2BufferOwnership::DraftDevice,
     Dflash2BufferLifetime::DraftObject, 1, 4325376ULL, 2ULL, 8650752ULL, 8ULL, 256ULL},
    {"v_ring.1", Dflash2BufferCategory::KvRing, Dflash2BufferOwnership::DraftDevice,
     Dflash2BufferLifetime::DraftObject, 1, 4325376ULL, 2ULL, 8650752ULL, 8ULL, 256ULL},
    {"k_ring.2", Dflash2BufferCategory::KvRing, Dflash2BufferOwnership::DraftDevice,
     Dflash2BufferLifetime::DraftObject, 2, 4325376ULL, 2ULL, 8650752ULL, 8ULL, 256ULL},
    {"v_ring.2", Dflash2BufferCategory::KvRing, Dflash2BufferOwnership::DraftDevice,
     Dflash2BufferLifetime::DraftObject, 2, 4325376ULL, 2ULL, 8650752ULL, 8ULL, 256ULL},
    {"k_ring.3", Dflash2BufferCategory::KvRing, Dflash2BufferOwnership::DraftDevice,
     Dflash2BufferLifetime::DraftObject, 3, 4325376ULL, 2ULL, 8650752ULL, 8ULL, 256ULL},
    {"v_ring.3", Dflash2BufferCategory::KvRing, Dflash2BufferOwnership::DraftDevice,
     Dflash2BufferLifetime::DraftObject, 3, 4325376ULL, 2ULL, 8650752ULL, 8ULL, 256ULL},
    {"k_ring.4", Dflash2BufferCategory::KvRing, Dflash2BufferOwnership::DraftDevice,
     Dflash2BufferLifetime::DraftObject, 4, 16908288ULL, 2ULL, 33816576ULL, 8ULL, 256ULL},
    {"v_ring.4", Dflash2BufferCategory::KvRing, Dflash2BufferOwnership::DraftDevice,
     Dflash2BufferLifetime::DraftObject, 4, 16908288ULL, 2ULL, 33816576ULL, 8ULL, 256ULL},
    {"taps_buf", Dflash2BufferCategory::TapCapture, Dflash2BufferOwnership::TargetTapRing,
     Dflash2BufferLifetime::TargetObject, -1, 15728640ULL, 2ULL, 31457280ULL, 8ULL, 256ULL},
    {"fcx", Dflash2BufferCategory::Absorb, Dflash2BufferOwnership::DraftDevice,
     Dflash2BufferLifetime::DraftObject, -1, 786432ULL, 2ULL, 1572864ULL, 8ULL, 256ULL},
    {"hctx", Dflash2BufferCategory::Absorb, Dflash2BufferOwnership::DraftDevice,
     Dflash2BufferLifetime::DraftObject, -1, 786432ULL, 2ULL, 1572864ULL, 8ULL, 256ULL},
    {"kv_abs", Dflash2BufferCategory::Absorb, Dflash2BufferOwnership::DraftDevice,
     Dflash2BufferLifetime::DraftObject, -1, 2621440ULL, 2ULL, 5242880ULL, 2ULL, 256ULL},
    {"resid", Dflash2BufferCategory::DraftScratch, Dflash2BufferOwnership::DraftDevice,
     Dflash2BufferLifetime::DraftObject, -1, 49152ULL, 4ULL, 196608ULL, 4ULL, 256ULL},
    {"x", Dflash2BufferCategory::DraftScratch, Dflash2BufferOwnership::DraftDevice,
     Dflash2BufferLifetime::DraftObject, -1, 49152ULL, 2ULL, 98304ULL, 8ULL, 256ULL},
    {"xc", Dflash2BufferCategory::DraftScratch, Dflash2BufferOwnership::DraftDevice,
     Dflash2BufferLifetime::DraftObject, -1, 49152ULL, 2ULL, 98304ULL, 8ULL, 256ULL},
    {"dyn", Dflash2BufferCategory::DraftScratch, Dflash2BufferOwnership::DraftDevice,
     Dflash2BufferLifetime::DraftObject, -1, 24576ULL, 2ULL, 49152ULL, 2ULL, 256ULL},
    {"qkv", Dflash2BufferCategory::DraftScratch, Dflash2BufferOwnership::DraftDevice,
     Dflash2BufferLifetime::DraftObject, -1, 81920ULL, 2ULL, 163840ULL, 2ULL, 256ULL},
    {"q", Dflash2BufferCategory::DraftScratch, Dflash2BufferOwnership::DraftDevice,
     Dflash2BufferLifetime::DraftObject, -1, 49152ULL, 2ULL, 98304ULL, 8ULL, 256ULL},
    {"emb_rows", Dflash2BufferCategory::DraftScratch, Dflash2BufferOwnership::DraftDevice,
     Dflash2BufferLifetime::DraftObject, -1, 49152ULL, 2ULL, 98304ULL, 8ULL, 256ULL},
    {"pm", Dflash2BufferCategory::DraftScratch, Dflash2BufferOwnership::DraftDevice,
     Dflash2BufferLifetime::DraftObject, -1, 49920ULL, 4ULL, 199680ULL, 4ULL, 256ULL},
    {"pl", Dflash2BufferCategory::DraftScratch, Dflash2BufferOwnership::DraftDevice,
     Dflash2BufferLifetime::DraftObject, -1, 49920ULL, 4ULL, 199680ULL, 4ULL, 256ULL},
    {"po", Dflash2BufferCategory::DraftScratch, Dflash2BufferOwnership::DraftDevice,
     Dflash2BufferLifetime::DraftObject, -1, 6389760ULL, 4ULL, 25559040ULL, 16ULL, 256ULL},
    {"attn", Dflash2BufferCategory::DraftScratch, Dflash2BufferOwnership::DraftDevice,
     Dflash2BufferLifetime::DraftObject, -1, 49152ULL, 2ULL, 98304ULL, 8ULL, 256ULL},
    {"y", Dflash2BufferCategory::DraftScratch, Dflash2BufferOwnership::DraftDevice,
     Dflash2BufferLifetime::DraftObject, -1, 49152ULL, 2ULL, 98304ULL, 8ULL, 256ULL},
    {"gu", Dflash2BufferCategory::DraftScratch, Dflash2BufferOwnership::DraftDevice,
     Dflash2BufferLifetime::DraftObject, -1, 393216ULL, 2ULL, 786432ULL, 8ULL, 256ULL},
    {"act", Dflash2BufferCategory::DraftScratch, Dflash2BufferOwnership::DraftDevice,
     Dflash2BufferLifetime::DraftObject, -1, 196608ULL, 2ULL, 393216ULL, 8ULL, 256ULL},
    {"logits", Dflash2BufferCategory::Head, Dflash2BufferOwnership::DraftDevice,
     Dflash2BufferLifetime::DraftObject, -1, 3932160ULL, 2ULL, 7864320ULL, 2ULL, 256ULL},
    {"hid", Dflash2BufferCategory::Selector, Dflash2BufferOwnership::DraftDevice,
     Dflash2BufferLifetime::DraftObject, -1, 3840ULL, 2ULL, 7680ULL, 2ULL, 256ULL},
    {"pval", Dflash2BufferCategory::Selector, Dflash2BufferOwnership::DraftDevice,
     Dflash2BufferLifetime::DraftObject, -1, 61440ULL, 4ULL, 245760ULL, 4ULL, 256ULL},
    {"pid", Dflash2BufferCategory::Selector, Dflash2BufferOwnership::DraftDevice,
     Dflash2BufferLifetime::DraftObject, -1, 61440ULL, 4ULL, 245760ULL, 4ULL, 256ULL},
    {"tval", Dflash2BufferCategory::Selector, Dflash2BufferOwnership::DraftDevice,
     Dflash2BufferLifetime::DraftObject, -1, 480ULL, 4ULL, 1920ULL, 4ULL, 256ULL},
    {"tid", Dflash2BufferCategory::Selector, Dflash2BufferOwnership::DraftDevice,
     Dflash2BufferLifetime::DraftObject, -1, 480ULL, 4ULL, 1920ULL, 4ULL, 256ULL},
    {"ids", Dflash2BufferCategory::HostState, Dflash2BufferOwnership::DraftHostMapped,
     Dflash2BufferLifetime::DraftObject, -1, 16ULL, 4ULL, 64ULL, 4ULL, 4ULL},
    {"seq", Dflash2BufferCategory::HostState, Dflash2BufferOwnership::DraftHostMapped,
     Dflash2BufferLifetime::DraftObject, -1, 16ULL, 4ULL, 64ULL, 4ULL, 4ULL},
    {"probs", Dflash2BufferCategory::HostState, Dflash2BufferOwnership::DraftHostMapped,
     Dflash2BufferLifetime::DraftObject, -1, 15ULL, 4ULL, 60ULL, 4ULL, 4ULL},
    // The host side of the 16-row staging image the draft step requires: 98304 bytes, 8-byte
    // aligned so the BF16 block gather and upload can read it in 8-byte units.
    {"emb_rows_host", Dflash2BufferCategory::DraftScratch,
     Dflash2BufferOwnership::DraftHostMapped, Dflash2BufferLifetime::DraftObject, -1,
     49152ULL, 2ULL, 98304ULL, 8ULL, 8ULL},
};

void test_published_plan() {
    Dflash2Config cfg = published_config();
    Dflash2BufferPlanOptions opts;
    opts.max_tap_rows = 1024;
    Dflash2BufferPlan plan;
    std::string err;
    if (!dflash2_buffer_plan(cfg, opts, plan, err)) {
        std::fprintf(stderr, "FAIL buffer plan rejected published config: %s\n", err.c_str());
        ++g_failures;
        return;
    }

    CHECK(nc_dflash2_absorb_max_rows == 256ULL);
    CHECK(nc_dflash2_linear_draft_rows == 16ULL);
    CHECK(nc_dflash2_linear_draft_slots == 15ULL);
    CHECK(Dflash2BufferPlanOptions{}.max_tap_rows == 0ULL);
    CHECK(nc_dflash2_buffer_device_alignment_bytes == 256ULL);
    CHECK(nc_dflash2_buffer_host_alignment_bytes == 4ULL);
    CHECK(nc_dflash2_selector_topk_chunk == 2048ULL);
    CHECK(nc_dflash2_selector_join_capacity == 4096ULL);
    CHECK(plan.span.layers == 5);
    CHECK(plan.span.block_size == 16);
    CHECK(plan.span.key_block == 128);
    CHECK(plan.span.max_span == 16384);
    CHECK(plan.span.keep_window == 16400);
    CHECK(plan.span.max_key_blocks == 130);
    for (int i = 0; i < 4; ++i) {
        CHECK(!plan.span.layer[i].global);
        CHECK(plan.span.layer[i].span == 4096);
        CHECK(plan.span.layer[i].ring == 4224);
    }
    CHECK(plan.span.layer[4].global);
    CHECK(plan.span.layer[4].span == 16384);
    CHECK(plan.span.layer[4].ring == 16512);

    CHECK(plan.absorb_batch_rows == 256ULL);
    CHECK(plan.max_tap_rows == 1024ULL);
    CHECK(plan.max_tap_absorb_batches == 4ULL);
    CHECK(plan.head_vocab == 262144ULL);
    CHECK(plan.chunks == 128ULL);

    const size_t expected_count = sizeof(kExpected) / sizeof(kExpected[0]);
    CHECK(plan.entries.size() == expected_count);
    uint64_t entry_bytes_sum = 0;
    for (size_t i = 0; i < plan.entries.size(); ++i) {
        const Dflash2BufferEntry& e = plan.entries[i];
        entry_bytes_sum += e.bytes;
        CHECK(e.bytes == e.elements * e.element_bytes);
        // The allocation alignment is per entry, not per ownership: the mapped state asks for 4
        // bytes, the staged embedding rows ask for 8, and every device entry asks for 256.
        uint64_t expected_alloc = nc_dflash2_buffer_device_alignment_bytes;
        if (e.ownership == Dflash2BufferOwnership::DraftHostMapped)
            expected_alloc = e.name == "emb_rows_host"
                ? nc_dflash2_buffer_host_stage_alignment_bytes
                : nc_dflash2_buffer_host_alignment_bytes;
        CHECK(e.allocation_alignment_bytes == expected_alloc);
        CHECK(e.min_alignment_bytes <= e.allocation_alignment_bytes);
        CHECK(e.name.find("tree") == std::string::npos);
        CHECK(e.name.find("snap") == std::string::npos);
        for (size_t j = i + 1; j < plan.entries.size(); ++j) {
            CHECK(e.name != plan.entries[j].name);
        }
    }
    CHECK(entry_bytes_sum == 213288380ULL);
    CHECK(plan.total_bytes == 213288380ULL);
    CHECK(plan.draft_owned_device_bytes == 181732608ULL);
    CHECK(plan.draft_owned_host_bytes == 98492ULL);
    CHECK(plan.target_borrowed_bytes == 31457280ULL);
    CHECK(plan.total_bytes == plan.draft_owned_device_bytes + plan.draft_owned_host_bytes +
                                  plan.target_borrowed_bytes);
    CHECK(find_entry(plan, "tree_parents") == nullptr);
    CHECK(find_entry(plan, "gather_idx") == nullptr);
    CHECK(find_entry(plan, "tap_gather") == nullptr);

    for (const ExpectedBuffer& x : kExpected) {
        const Dflash2BufferEntry* got = find_entry(plan, x.name);
        if (!got) {
            std::fprintf(stderr, "FAIL missing planned buffer %s\n", x.name);
            ++g_failures;
            continue;
        }
        CHECK(got->category == x.category);
        CHECK(got->ownership == x.ownership);
        CHECK(got->lifetime == x.lifetime);
        CHECK(got->layer == x.layer);
        CHECK(got->elements == x.elements);
        CHECK(got->element_bytes == x.element_bytes);
        CHECK(got->bytes == x.bytes);
        CHECK(got->min_alignment_bytes == x.min_alignment);
        CHECK(got->allocation_alignment_bytes == x.allocation_alignment);
    }

    uint64_t ring_total = 0;
    for (int i = 0; i < 5; ++i) {
        const Dflash2BufferEntry* k = find_entry(plan, "k_ring." + std::to_string(i));
        const Dflash2BufferEntry* v = find_entry(plan, "v_ring." + std::to_string(i));
        CHECK(k != nullptr && v != nullptr);
        if (k && v) ring_total += k->bytes + v->bytes;
    }
    CHECK(ring_total == 136839168ULL);

    // The staged embedding rows are the one mapped entry that is not HostState, and the only one
    // that asks for more than the 4-byte mapped state alignment: the draft step's gather and
    // upload pair requires exactly 98304 bytes at 8-byte alignment
    // (nc_dflash2_draft_step.hpp, staging_ok).
    const Dflash2BufferEntry* staged = find_entry(plan, "emb_rows_host");
    CHECK(staged != nullptr);
    if (staged) {
        CHECK(staged->ownership == Dflash2BufferOwnership::DraftHostMapped);
        CHECK(staged->category == Dflash2BufferCategory::DraftScratch);
        CHECK(staged->lifetime == Dflash2BufferLifetime::DraftObject);
        CHECK(staged->layer == -1);
        CHECK(staged->elements == 49152ULL);
        CHECK(staged->element_bytes == 2ULL);
        CHECK(staged->bytes == 98304ULL);
        // The same extent the draft step's staging pair requires
        // (nc_dflash2_draft_step_embed_bytes, asserted 98304 in nc_dflash2_draft_step.hpp).
        CHECK(staged->bytes == 16ULL * 3072ULL * 2ULL);
        CHECK(staged->min_alignment_bytes == 8ULL);
        CHECK(staged->allocation_alignment_bytes == 8ULL);
    }
    // Its device twin keeps its own entry, its own storage and its own alignment.
    const Dflash2BufferEntry* staged_device = find_entry(plan, "emb_rows");
    CHECK(staged_device != nullptr);
    if (staged_device && staged) {
        CHECK(staged_device->ownership == Dflash2BufferOwnership::DraftDevice);
        CHECK(staged_device->bytes == staged->bytes);
        CHECK(staged_device->allocation_alignment_bytes ==
              nc_dflash2_buffer_device_alignment_bytes);
        CHECK(staged->allocation_alignment_bytes != staged_device->allocation_alignment_bytes);
    }
    // The three mapped state entries keep the smaller alignment, so 8 is the staging entry's own
    // requirement and not a silent change to ids/seq/probs.
    for (const char* state : {"ids", "seq", "probs"}) {
        const Dflash2BufferEntry* e = find_entry(plan, state);
        CHECK(e != nullptr);
        if (e) {
            CHECK(e->min_alignment_bytes == nc_dflash2_buffer_host_alignment_bytes);
            CHECK(e->allocation_alignment_bytes == nc_dflash2_buffer_host_alignment_bytes);
        }
    }
    // The plan carries one entry per buffer, staged rows included.
    CHECK(plan.entries.size() == 38ULL);
    std::puts("[PASS 1/4] published linear buffer plan matches pinned sizes, alignment, ownership and lifetime; tree/snapshot buffers absent.");
}

struct TapGeometryCase {
    uint64_t rows;
    uint64_t elements;
    uint64_t bytes;
    uint64_t batches;
    uint64_t total;
};

void test_engine_tmax_geometries() {
    Dflash2Config cfg = published_config();
    const TapGeometryCase cases[] = {
        {256ULL, 3932160ULL, 7864320ULL, 1ULL, 189695420ULL},
        {1024ULL, 15728640ULL, 31457280ULL, 4ULL, 213288380ULL},
        {2048ULL, 31457280ULL, 62914560ULL, 8ULL, 244745660ULL},
        {4096ULL, 62914560ULL, 125829120ULL, 16ULL, 307660220ULL},
    };
    for (const TapGeometryCase& c : cases) {
        Dflash2BufferPlanOptions opts;
        opts.max_tap_rows = c.rows;
        Dflash2BufferPlan plan;
        std::string err;
        if (!dflash2_buffer_plan(cfg, opts, plan, err)) {
            std::fprintf(stderr, "FAIL buffer plan rejected max_chunk %llu: %s\n",
                         (unsigned long long)c.rows, err.c_str());
            ++g_failures;
            continue;
        }
        CHECK(plan.max_tap_rows == c.rows);
        CHECK(plan.max_tap_absorb_batches == c.batches);
        const Dflash2BufferEntry* taps = find_entry(plan, "taps_buf");
        CHECK(taps != nullptr);
        if (taps) {
            CHECK(taps->category == Dflash2BufferCategory::TapCapture);
            CHECK(taps->ownership == Dflash2BufferOwnership::TargetTapRing);
            CHECK(taps->lifetime == Dflash2BufferLifetime::TargetObject);
            CHECK(taps->layer == -1);
            CHECK(taps->elements == c.elements);
            CHECK(taps->bytes == c.bytes);
        }
        CHECK(plan.target_borrowed_bytes == c.bytes);
        CHECK(plan.draft_owned_device_bytes == 181732608ULL);
        CHECK(plan.draft_owned_host_bytes == 98492ULL);
        CHECK(plan.total_bytes == c.total);
        CHECK(plan.total_bytes == plan.draft_owned_device_bytes +
                                      plan.draft_owned_host_bytes +
                                      plan.target_borrowed_bytes);
    }
    std::puts("[PASS 2/4] explicit engine max_chunk 256/1024/2048/4096 sizes the borrowed target tap ring and absorb batching without double counting.");
}

void test_absorb_batching() {
    CHECK(dflash2_absorb_batch_count(0) == 0ULL);
    CHECK(dflash2_absorb_batch_count(1) == 1ULL);
    CHECK(dflash2_absorb_batch_count(255) == 1ULL);
    CHECK(dflash2_absorb_batch_count(256) == 1ULL);
    CHECK(dflash2_absorb_batch_count(257) == 2ULL);
    CHECK(dflash2_absorb_batch_count(1024) == 4ULL);
    CHECK(dflash2_absorb_batch_count(UINT64_MAX) == (UINT64_MAX / 256ULL) + 1ULL);
    std::puts("[PASS 3/4] absorb batch count is 256-row ceil and overflow-safe at UINT64_MAX.");
}

void test_rejections_and_overflow() {
    Dflash2Config cfg = published_config();
    Dflash2BufferPlanOptions valid_opts;
    valid_opts.max_tap_rows = 1024;
    Dflash2BufferPlan baseline;
    std::string err;
    CHECK(dflash2_buffer_plan(cfg, valid_opts, baseline, err));
    if (baseline.entries.empty()) return;

    auto check_unchanged = [&](const Dflash2BufferPlan& trial) {
        CHECK(trial.total_bytes == baseline.total_bytes);
        CHECK(trial.entries.size() == baseline.entries.size());
        CHECK(trial.draft_owned_device_bytes == baseline.draft_owned_device_bytes);
        CHECK(trial.draft_owned_host_bytes == baseline.draft_owned_host_bytes);
        CHECK(trial.target_borrowed_bytes == baseline.target_borrowed_bytes);
        if (!trial.entries.empty() && !baseline.entries.empty()) {
            CHECK(trial.entries.front().name == baseline.entries.front().name);
            CHECK(trial.entries.back().name == baseline.entries.back().name);
        }
    };

    auto expect_opts_reject = [&](Dflash2BufferPlanOptions opts, const char* needle) {
        Dflash2BufferPlan trial = baseline;
        std::string e;
        CHECK(!dflash2_buffer_plan(cfg, opts, trial, e));
        if (e.find(needle) == std::string::npos) {
            std::fprintf(stderr, "FAIL expected options rejection containing \"%s\", got \"%s\"\n", needle, e.c_str());
            ++g_failures;
        }
        check_unchanged(trial);
    };
    Dflash2BufferPlanOptions opts = valid_opts;
    opts.tree_mode = true;
    expect_opts_reject(opts, "tree mode");
    opts = valid_opts;
    opts.kv_snapshots = true;
    expect_opts_reject(opts, "snapshot");
    opts = valid_opts;
    opts.use_shortlist = true;
    expect_opts_reject(opts, "shortlist");
    expect_opts_reject(Dflash2BufferPlanOptions{}, "max_chunk");
    opts = valid_opts;
    opts.max_tap_rows = 0;
    expect_opts_reject(opts, "max_chunk");

    auto expect_cfg_reject = [&](Dflash2Config c, const char* needle) {
        Dflash2BufferPlan trial = baseline;
        std::string e;
        CHECK(!dflash2_buffer_plan(c, valid_opts, trial, e));
        if (e.find(needle) == std::string::npos) {
            std::fprintf(stderr, "FAIL expected config rejection containing \"%s\", got \"%s\"\n", needle, e.c_str());
            ++g_failures;
        }
        check_unchanged(trial);
    };

    {
        Dflash2Config c = cfg; c.block_size = 8;
        expect_cfg_reject(c, "block_size");
    }
    {
        Dflash2Config c = cfg; c.layer_types[4] = "sliding_attention";
        expect_cfg_reject(c, "layer_types");
    }
    {
        Dflash2Config c = cfg; c.sliding_window = 8192;
        expect_cfg_reject(c, "sliding_window");
    }
    {
        Dflash2Config c = cfg; c.hidden_size = 4096;
        expect_cfg_reject(c, "hidden_size");
    }
    {
        Dflash2Config c = cfg; c.intermediate_size = 8192;
        expect_cfg_reject(c, "intermediate_size");
    }
    {
        Dflash2Config c = cfg; c.num_attention_heads = 16;
        expect_cfg_reject(c, "num_attention_heads");
    }
    {
        Dflash2Config c = cfg; c.num_key_value_heads = 4;
        expect_cfg_reject(c, "num_key_value_heads");
    }
    {
        Dflash2Config c = cfg; c.head_dim = 64;
        expect_cfg_reject(c, "head_dim");
    }
    {
        Dflash2Config c = cfg; c.num_hidden_layers = 4;
        expect_cfg_reject(c, "layer schedule");
    }
    {
        Dflash2Config c = cfg; c.num_target_layers = 39;
        expect_cfg_reject(c, "num_target_layers");
    }
    {
        Dflash2Config c = cfg; c.vocab_size = 131072;
        expect_cfg_reject(c, "vocab_size");
    }
    {
        Dflash2Config c = cfg; c.draft_vocab_size = 131072;
        expect_cfg_reject(c, "draft_vocab_size");
    }
    {
        Dflash2Config c = cfg; c.selector_rank = 128;
        expect_cfg_reject(c, "selector_rank");
    }
    {
        Dflash2Config c = cfg; c.selector_top_k = 64;
        expect_cfg_reject(c, "selector_top_k");
    }
    {
        Dflash2Config c = cfg; c.conv_group_size = 8;
        expect_cfg_reject(c, "conv_group_size");
    }
    {
        Dflash2Config c = cfg; c.conv_kernel_size = 2;
        expect_cfg_reject(c, "conv_kernel_size");
    }
    {
        Dflash2Config c = cfg; c.target_layer_ids[0] = 1;
        expect_cfg_reject(c, "target_layer_ids");
    }
    {
        Dflash2Config c = cfg; c.hidden_act = "gelu";
        expect_cfg_reject(c, "hidden_act");
    }
    {
        Dflash2Config c = cfg; c.dtype = "float16";
        expect_cfg_reject(c, "dtype");
    }
    {
        Dflash2Config c = cfg; c.is_causal = true;
        expect_cfg_reject(c, "is_causal");
    }
    {
        Dflash2Config c = cfg; c.attention_bias = true;
        expect_cfg_reject(c, "attention_bias");
    }
    {
        Dflash2Config c = cfg; c.tie_word_embeddings = true;
        expect_cfg_reject(c, "tie_word_embeddings");
    }

    {
        Dflash2BufferPlan trial = baseline;
        Dflash2BufferPlanOptions o = valid_opts;
        o.max_tap_rows = UINT64_MAX;
        std::string e;
        CHECK(!dflash2_buffer_plan(cfg, o, trial, e));
        CHECK(e.find("overflow") != std::string::npos);
        check_unchanged(trial);
    }
    {
        Dflash2BufferPlan trial = baseline;
        Dflash2BufferPlanOptions o = valid_opts;
        o.max_tap_rows = UINT64_MAX / 30720ULL;
        std::string e;
        CHECK(!dflash2_buffer_plan(cfg, o, trial, e));
        CHECK(e.find("overflow") != std::string::npos);
        check_unchanged(trial);
    }
    std::puts("[PASS 4/4] mode/config rejections and tap-row/sum overflows fail closed without modifying the output.");
}

} // namespace

int main() {
    test_published_plan();
    test_engine_tmax_geometries();
    test_absorb_batching();
    test_rejections_and_overflow();
    if (g_failures != 0) {
        std::fprintf(stderr, "FAIL: test_dflash2_buffers (%d failed checks)\n", g_failures);
        return 1;
    }
    std::puts("PASS: test_dflash2_buffers");
    return 0;
}
