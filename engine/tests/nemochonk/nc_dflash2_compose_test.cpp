// engine/tests/nemochonk/nc_dflash2_compose_test.cpp
//
// Host-only (CUDA-free) checks for the standalone composed DFlash2 draft
// validation header in engine/include/strata/nemochonk/nc_dflash2_compose.hpp:
// the embed prelude binding plus the five-layer block composition. Covers the
// five distinct per-layer ring requirement, the exact layers[0].input_layernorm
// embed binding, preserved from/anchor, shared scratch/resid with per-layer
// rings, cross-layer ring/weight/embed-operand aliasing, intentional shared norm
// identities, blocks==1 vs >1 partial buffers, launch counting and fail-closed
// output non-mutation. No GPU runtime, allocation or launch is exercised.
#include "strata/nemochonk/nc_dflash2_compose.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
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

constexpr uintptr_t kSpaceBase = 0x1000000000ULL;

uintptr_t align_up(uintptr_t v, uintptr_t a) {
    return (v + a - 1u) & ~(a - 1u);
}

uint8_t* fake_ptr(uintptr_t p) {
    return reinterpret_cast<uint8_t*>(p);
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

void set_linear(Dflash2BlockLinearActuals& a, const void* bf16,
                int64_t rows, int64_t cols) {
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
    Dflash2ComposeOptions opts;
    Dflash2BlockWeightsActuals weights;
    Dflash2BlockBufferActuals shared;
    Dflash2ComposeRingActuals rings[nc_dflash2_layers];
    Dflash2ComposeEmbedActuals embed;
    // Separate in-slab norm views that are not the layer-0 input_layernorm.
    void* hidden_norm = nullptr;
};

Fixture make_fixture() {
    Fixture f;
    f.cfg = published_config();
    f.opts.anchor = 0;
    f.opts.from = 0;

    uintptr_t cursor = align_up(kSpaceBase, 4096);
    const auto place = [&](uint64_t bytes) -> uint8_t* {
        cursor = align_up(cursor, 4096);
        const uintptr_t p = cursor;
        cursor += bytes;
        return fake_ptr(p);
    };

    const uint64_t resid_bytes = 16ULL * 3072ULL * 4ULL;
    const uint64_t hidden_bytes = 16ULL * 3072ULL * 2ULL;
    const uint64_t dyn_bytes = 16ULL * 1536ULL * 2ULL;
    const uint64_t qkv_bytes = 16ULL * 5120ULL * 2ULL;
    const uint64_t gu_bytes = 16ULL * 24576ULL * 2ULL;
    const uint64_t act_bytes = 16ULL * 12288ULL * 2ULL;
    const uint64_t pm_max = 24ULL * 16ULL * 130ULL * 4ULL;
    const uint64_t po_max = 24ULL * 16ULL * 130ULL * 128ULL * 4ULL;

    f.shared.resid = place(resid_bytes);
    f.shared.resid_bytes = resid_bytes;
    f.shared.x = place(hidden_bytes);
    f.shared.x_bytes = hidden_bytes;
    f.shared.xc = place(hidden_bytes);
    f.shared.xc_bytes = hidden_bytes;
    f.shared.dyn = place(dyn_bytes);
    f.shared.dyn_bytes = dyn_bytes;
    f.shared.qkv = place(qkv_bytes);
    f.shared.qkv_bytes = qkv_bytes;
    f.shared.q = place(hidden_bytes);
    f.shared.q_bytes = hidden_bytes;
    f.shared.pm = place(pm_max);
    f.shared.pm_bytes = pm_max;
    f.shared.pl = place(pm_max);
    f.shared.pl_bytes = pm_max;
    f.shared.po = place(po_max);
    f.shared.po_bytes = po_max;
    f.shared.attn = place(hidden_bytes);
    f.shared.attn_bytes = hidden_bytes;
    f.shared.y = place(hidden_bytes);
    f.shared.y_bytes = hidden_bytes;
    f.shared.gu = place(gu_bytes);
    f.shared.gu_bytes = gu_bytes;
    f.shared.act = place(act_bytes);
    f.shared.act_bytes = act_bytes;

    for (int i = 0; i < nc_dflash2_layers; ++i) {
        const uint64_t ring_bytes = (i == 4 ? 16512ULL : 4224ULL) * 1024ULL * 2ULL;
        f.rings[i].k_ring = place(ring_bytes);
        f.rings[i].k_ring_bytes = ring_bytes;
        f.rings[i].v_ring = place(ring_bytes);
        f.rings[i].v_ring_bytes = ring_bytes;
    }

    f.embed.emb_rows = place(16ULL * 3072ULL * 2ULL);
    f.embed.emb_rows_bytes = 16ULL * 3072ULL * 2ULL;

    const uintptr_t slab_base = align_up(cursor, 4096);
    f.weights.slab = fake_ptr(slab_base);
    f.weights.slab_bytes = 8ULL * 295809536ULL;
    uint64_t woff = 0x1000;
    const auto wplace = [&](uint64_t bytes) -> uint8_t* {
        woff = (woff + 255ULL) & ~255ULL;
        const uintptr_t p = slab_base + (uintptr_t)woff;
        woff += bytes;
        return fake_ptr(p);
    };

    for (int i = 0; i < nc_dflash2_layers; ++i) {
        Dflash2BlockLayerWeightsActuals& lw = f.weights.layers[i];
        lw.input_layernorm = wplace(3072ULL * 2ULL);
        lw.post_attention_layernorm = wplace(3072ULL * 2ULL);
        set_linear(lw.qkv_fused, wplace(5120ULL * 3072ULL * 2ULL), 5120, 3072);
        lw.kv_fused.bf16 = fake_ptr(reinterpret_cast<uintptr_t>(lw.qkv_fused.bf16) +
                                    3072ULL * 3072ULL * 2ULL);
        lw.kv_fused.raw = nullptr;
        lw.kv_fused.e8m0 = nullptr;
        lw.kv_fused.rows = 2048;
        lw.kv_fused.cols = 3072;
        lw.kv_fused.qtype = NcQuantType::BF16;
        lw.kv_fused.is_fp8 = false;
        set_linear(lw.o_proj, wplace(3072ULL * 3072ULL * 2ULL), 3072, 3072);
        lw.q_norm = wplace(128ULL * 2ULL);
        lw.k_norm = wplace(128ULL * 2ULL);
        set_linear(lw.gate_up_fused, wplace(24576ULL * 3072ULL * 2ULL), 24576, 3072);
        set_linear(lw.down_proj, wplace(3072ULL * 12288ULL * 2ULL), 3072, 12288);
        lw.attention_conv_base_kernel = wplace(2ULL * 4ULL * 3072ULL * 2ULL);
        set_linear(lw.attention_conv_kernel_projection,
                   wplace(1536ULL * 3072ULL * 2ULL), 1536, 3072);
        lw.mlp_conv_base_kernel = wplace(2ULL * 4ULL * 3072ULL * 2ULL);
        set_linear(lw.mlp_conv_kernel_projection,
                   wplace(1536ULL * 3072ULL * 2ULL), 1536, 3072);
    }
    f.hidden_norm = wplace(3072ULL * 2ULL);
    f.weights.global_norm = wplace(3072ULL * 2ULL);
    f.embed.weight = f.weights.layers[0].input_layernorm;
    return f;
}

Dflash2ComposePlan sentinel_plan() {
    Dflash2ComposePlan p;
    p.rows = 16;
    p.anchor = 777;
    p.from = 11;
    p.layers = 3;
    p.hidden = 4096;
    p.eps = 0.25f;
    p.ring_bytes_total = 4321;
    p.launch_count = 99;
    p.merge_count = 7;
    p.ring_count = 4;
    p.weight_alias_checks = 5;
    p.emb_rows_bytes = 1234;
    return p;
}

bool same_sentinel(const Dflash2ComposePlan& p) {
    const Dflash2ComposePlan s = sentinel_plan();
    return p.rows == s.rows && p.anchor == s.anchor && p.from == s.from &&
           p.layers == s.layers && p.hidden == s.hidden && p.eps == s.eps &&
           p.ring_bytes_total == s.ring_bytes_total &&
           p.launch_count == s.launch_count && p.merge_count == s.merge_count &&
           p.ring_count == s.ring_count &&
           p.weight_alias_checks == s.weight_alias_checks &&
           p.emb_rows_bytes == s.emb_rows_bytes;
}

bool validate(const Fixture& f, Dflash2ComposePlan& out, std::string& err) {
    return dflash2_compose_validate(f.cfg, f.opts, f.weights, f.shared, f.rings,
                                    f.embed, out, err);
}

Dflash2ComposePlan expect_valid(const Fixture& f, const char* label) {
    Dflash2ComposePlan out;
    std::string err;
    if (!validate(f, out, err)) {
        std::fprintf(stderr, "FAIL expected valid (%s): %s\n", label, err.c_str());
        ++g_failures;
    }
    return out;
}

void expect_reject(const Fixture& f, const char* needle, const char* label) {
    Dflash2ComposePlan out = sentinel_plan();
    std::string err;
    if (validate(f, out, err)) {
        std::fprintf(stderr, "FAIL expected reject (%s)\n", label);
        ++g_failures;
        return;
    }
    if (err.find("overlap") == std::string::npos &&
        err.rfind("compose wrapper:", 0) != 0 &&
        err.rfind("block wrapper:", 0) != 0) {
        std::fprintf(stderr, "FAIL bad error prefix (%s): %s\n", label, err.c_str());
        ++g_failures;
    }
    if (needle != nullptr && err.find(needle) == std::string::npos) {
        std::fprintf(stderr, "FAIL error missing '%s' (%s): %s\n", needle, label,
                     err.c_str());
        ++g_failures;
    }
    if (!same_sentinel(out)) {
        std::fprintf(stderr, "FAIL rejected validation mutated output plan (%s)\n", label);
        ++g_failures;
    }
}

void test_composed_plan() {
    Fixture f = make_fixture();
    Dflash2ComposePlan p = expect_valid(f, "five layers base");
    CHECK(p.rows == 16);
    CHECK(p.anchor == 0);
    CHECK(p.from == 0);
    CHECK(p.layers == 5);
    CHECK(p.hidden == 3072);
    CHECK(p.eps == 1e-06f);
    CHECK(p.ring_count == 10);
    CHECK(p.merge_count == 0);
    CHECK(p.launch_count == 1 + 5 * 13);
    CHECK(p.emb_rows_bytes == 16ULL * 3072ULL * 2ULL);
    CHECK(p.embed_weight_bytes == 3072ULL * 2ULL);
    CHECK(p.resid_bytes == 16ULL * 3072ULL * 4ULL);
    CHECK(p.x_bytes == 16ULL * 3072ULL * 2ULL);
    uint64_t expected_ring_total = 0;
    for (int l = 0; l < nc_dflash2_layers; ++l) {
        CHECK(p.layer[l].layer == l);
        CHECK(p.layer[l].rows == 16);
        CHECK(p.layer[l].from == 0);
        CHECK(p.k_ring_bytes[l] == p.layer[l].k_ring_bytes);
        CHECK(p.v_ring_bytes[l] == p.layer[l].v_ring_bytes);
        expected_ring_total += p.k_ring_bytes[l] + p.v_ring_bytes[l];
    }
    CHECK(p.ring_bytes_total == expected_ring_total);
    CHECK(p.layer[0].span == 4096);
    CHECK(p.layer[0].ring == 4224);
    CHECK(p.layer[0].use_rope);
    CHECK(!p.layer[0].next_norm_is_global);
    CHECK(p.layer[4].span == 16384);
    CHECK(p.layer[4].ring == 16512);
    CHECK(p.layer[4].global_layer);
    CHECK(!p.layer[4].use_rope);
    CHECK(p.layer[4].next_norm_is_global);
    CHECK(p.layer[0].k_ring_bytes == 4224ULL * 1024ULL * 2ULL);
    CHECK(p.layer[4].k_ring_bytes == 16512ULL * 1024ULL * 2ULL);

    {
        Fixture q = f;
        q.opts.anchor = 4096;
        q.opts.from = 0;
        Dflash2ComposePlan m = expect_valid(q, "windowed multi-block");
        CHECK(m.layers == 5);
        for (int l = 0; l < nc_dflash2_layers; ++l) {
            CHECK(m.layer[l].blocks > 1);
            CHECK(m.layer[l].anchor == 4096);
            CHECK(m.layer[l].from == 0);
        }
        CHECK(m.merge_count == 5);
        CHECK(m.launch_count == 1 + 5 * 13 + 5);
    }
    {
        Fixture q = f;
        q.shared.pm = nullptr;
        q.shared.pm_bytes = 0;
        q.shared.pl = nullptr;
        q.shared.pl_bytes = 0;
        q.shared.po = nullptr;
        q.shared.po_bytes = 0;
        Dflash2ComposePlan s = expect_valid(q, "blocks==1 shared partials null");
        CHECK(s.merge_count == 0);
    }
    std::puts("[PASS 1/6] composed five-layer plan, per-layer rings, layer4 global geometry, "
              "multi-block merge counting and null shared partials pass.");
}

void test_from_and_anchor_preserved() {
    Fixture f = make_fixture();
    {
        Fixture q = f;
        q.opts.anchor = 20000;
        q.opts.from = 5000;
        Dflash2ComposePlan p = expect_valid(q, "anchor/from preserved");
        CHECK(p.anchor == 20000);
        CHECK(p.from == 5000);
        for (int l = 0; l < nc_dflash2_layers; ++l) {
            CHECK(p.layer[l].anchor == 20000);
            CHECK(p.layer[l].from == 5000);
        }
        CHECK(q.opts.anchor == 20000);
        CHECK(q.opts.from == 5000);
        CHECK(q.embed.emb_rows != nullptr);
    }
    {
        Fixture q = f;
        q.opts.anchor = 0;
        q.opts.from = 1;
        expect_reject(q, "from must be <= anchor", "from after anchor");
    }
    std::puts("[PASS 2/6] caller anchor/from are copied unchanged into the plan and never "
              "mutated; from>anchor fails closed.");
}

void test_distinct_rings() {
    Fixture f = make_fixture();
    {
        Fixture q = f;
        q.rings[2].k_ring = q.rings[1].k_ring;
        expect_reject(q, "five distinct per-layer ring pairs are required",
                      "duplicate k ring across layers");
    }
    {
        Fixture q = f;
        q.rings[4].v_ring = q.rings[0].v_ring;
        expect_reject(q, "five distinct per-layer ring pairs are required",
                      "duplicate v ring across layers");
    }
    {
        // A k/v pair inside one layer sharing a buffer is caught first by that
        // layer's own block validation, before the cross-layer ring sweep.
        Fixture q = f;
        q.rings[3].v_ring = q.rings[3].k_ring;
        expect_reject(q, "k_ring and v_ring ranges overlap",
                      "k and v ring of one layer share a buffer");
    }
    {
        Fixture q = f;
        const uint64_t half = q.rings[1].k_ring_bytes / 2;
        q.rings[1].k_ring = fake_ptr(reinterpret_cast<uintptr_t>(q.rings[0].k_ring) + half);
        expect_reject(q, "five distinct per-layer ring pairs are required",
                      "partially overlapping rings");
    }
    {
        Fixture q = f;
        q.rings[1].k_ring = fake_ptr(reinterpret_cast<uintptr_t>(q.rings[0].v_ring) +
                                     q.rings[0].v_ring_bytes);
        q.rings[1].k_ring_bytes = q.rings[0].v_ring_bytes;
        expect_valid(q, "adjacent rings accepted");
    }
    {
        Fixture q = f;
        q.shared.k_ring = q.rings[0].k_ring;
        q.shared.k_ring_bytes = q.rings[0].k_ring_bytes;
        expect_reject(q, "must not carry k_ring/v_ring", "shared set carries k_ring");
    }
    {
        Fixture q = f;
        q.shared.v_ring = q.rings[0].v_ring;
        q.shared.v_ring_bytes = q.rings[0].v_ring_bytes;
        expect_reject(q, "must not carry k_ring/v_ring", "shared set carries v_ring");
    }
    {
        Fixture q = f;
        q.rings[1].k_ring = const_cast<void*>(q.weights.layers[2].qkv_fused.bf16);
        expect_reject(q, "overlap", "ring aliases a layer weight");
    }
    {
        Fixture q = f;
        q.rings[0].v_ring = const_cast<void*>(q.weights.global_norm);
        expect_reject(q, "overlap", "ring aliases the global norm");
    }
    std::puts("[PASS 3/6] ten rings must be pairwise disjoint per layer, shared set must not "
              "carry rings, adjacency accepted, ring-weight aliasing rejected.");
}

void test_embed_binding() {
    Fixture f = make_fixture();
    {
        Fixture q = f;
        q.embed.weight = q.hidden_norm;
        expect_reject(q, "embed weight must be exactly layers[0].input_layernorm",
                      "hidden_norm used as embed weight");
    }
    {
        Fixture q = f;
        q.embed.weight = q.weights.global_norm;
        expect_reject(q, "embed weight must be exactly layers[0].input_layernorm",
                      "global norm used as embed weight");
    }
    {
        Fixture q = f;
        q.embed.emb_rows = nullptr;
        expect_reject(q, "embedding rows pointer is null", "null emb_rows");
    }
    {
        Fixture q = f;
        q.embed.emb_rows = fake_ptr(reinterpret_cast<uintptr_t>(q.embed.emb_rows) + 2);
        expect_reject(q, "embedding rows pointer is not 8-byte aligned", "misaligned emb_rows");
    }
    {
        Fixture q = f;
        q.embed.emb_rows_bytes = nc_dflash2_draft_embed_bytes - 1;
        expect_reject(q, "embedding rows capacity", "short emb_rows capacity");
    }
    {
        Fixture q = f;
        q.embed.emb_rows = q.shared.resid;
        expect_reject(q, "embedding rows and resid overlap", "emb_rows aliases resid");
    }
    {
        Fixture q = f;
        q.embed.emb_rows = q.shared.x;
        expect_reject(q, "embedding rows and x overlap", "emb_rows aliases x");
    }
    {
        Fixture q = f;
        q.embed.emb_rows = q.shared.act;
        expect_reject(q, "embedding rows and act overlap", "emb_rows aliases act");
    }
    {
        Fixture q = f;
        q.embed.emb_rows = q.rings[2].k_ring;
        expect_reject(q, "embedding rows overlap", "emb_rows aliases a ring");
    }
    {
        Fixture q = f;
        q.embed.emb_rows = q.weights.layers[3].down_proj.bf16;
        expect_reject(q, "embedding rows and layer3.down_proj overlap",
                      "emb_rows aliases a weight");
    }
    {
        // The embed weight's own range, not the slab placement, is what escapes:
        // layers[0].input_layernorm is not one of any layer's accessed weights,
        // so only the composition's embed check can reject this.
        Fixture q = f;
        q.weights.layers[0].input_layernorm = fake_ptr(
            reinterpret_cast<uintptr_t>(q.weights.slab) + q.weights.slab_bytes - 1024);
        q.embed.weight = q.weights.layers[0].input_layernorm;
        expect_reject(q, "embed weight lies outside the declared weight slab",
                      "embed weight range crosses the slab end");
    }
    {
        // Also composition-specific: no per-layer validation reads
        // layers[0].input_layernorm, so a scratch alias of it is caught here.
        Fixture q = f;
        q.weights.layers[0].input_layernorm = fake_ptr(
            reinterpret_cast<uintptr_t>(q.weights.slab) + q.weights.slab_bytes - 0x100000);
        q.embed.weight = q.weights.layers[0].input_layernorm;
        q.shared.q = const_cast<void*>(q.embed.weight);
        q.shared.q_bytes = 16ULL * 3072ULL * 2ULL;
        expect_reject(q, "embed weight and q overlap", "scratch q aliases the embed weight");
    }
    {
        Fixture q = f;
        q.weights.layers[0].input_layernorm = fake_ptr(
            reinterpret_cast<uintptr_t>(q.weights.slab) + q.weights.slab_bytes - 0x100000);
        q.embed.weight = q.weights.layers[0].input_layernorm;
        q.shared.act = const_cast<void*>(q.embed.weight);
        q.shared.act_bytes = 16ULL * 12288ULL * 2ULL;
        expect_reject(q, "embed weight and act overlap", "scratch act aliases the embed weight");
    }
    {
        Fixture q = f;
        q.weights.layers[0].input_layernorm = fake_ptr(
            reinterpret_cast<uintptr_t>(q.weights.layers[0].input_layernorm) + 8);
        q.embed.weight = q.weights.layers[0].input_layernorm;
        expect_reject(q, "embed weight pointer is not 16-byte aligned",
                      "misaligned embed weight");
    }
    {
        // dyn starts on a layer-0 weight inside the slab, so slab containment
        // passes and the per-layer validation catches the weight/scratch alias.
        Fixture q = f;
        q.shared.dyn = const_cast<void*>(q.weights.layers[0].post_attention_layernorm);
        q.shared.dyn_bytes = 49152;
        expect_reject(q, "overlap", "shared dyn aliases a layer weight");
    }
    {
        // Only the used partial bytes are checked, never the declared capacity:
        // pm sits flush against the embed weight and its oversized capacity
        // reaches into it, which must still be accepted.
        Fixture q = f;
        q.opts.anchor = 4096;
        q.weights.layers[0].input_layernorm = fake_ptr(
            reinterpret_cast<uintptr_t>(q.weights.slab) + q.weights.slab_bytes - 0x100000);
        q.embed.weight = q.weights.layers[0].input_layernorm;
        const uint64_t pm_used = 24ULL * 16ULL * 33ULL * 4ULL;
        q.shared.pm = fake_ptr(reinterpret_cast<uintptr_t>(q.embed.weight) - pm_used);
        q.shared.pm_bytes = pm_used + 0x10000ULL;
        Dflash2ComposePlan p = expect_valid(q, "oversized pm capacity reaches a weight");
        CHECK(p.layer[0].pm_bytes == pm_used);
    }
    {
        // The same placement shifted by 16 bytes makes the used range overlap.
        Fixture q = f;
        q.opts.anchor = 4096;
        q.weights.layers[0].input_layernorm = fake_ptr(
            reinterpret_cast<uintptr_t>(q.weights.slab) + q.weights.slab_bytes - 0x100000);
        q.embed.weight = q.weights.layers[0].input_layernorm;
        const uint64_t pm_used = 24ULL * 16ULL * 33ULL * 4ULL;
        q.shared.pm = fake_ptr(reinterpret_cast<uintptr_t>(q.embed.weight) - pm_used + 16);
        q.shared.pm_bytes = pm_used;
        expect_reject(q, "embed weight and pm overlap", "used pm bytes reach the embed weight");
    }
    std::puts("[PASS 4/6] embed weight is exactly layers[0].input_layernorm; hidden_norm, "
              "global norm, null/misaligned/short/aliased emb_rows rejected; embed weight "
              "and emb_rows are checked against the full shared scratch, and only the used "
              "partial bytes are checked, never the declared capacity.");
}

void test_shared_norm_identity() {
    Fixture f = make_fixture();
    {
        // Two layers deliberately share one input_layernorm tensor: layer 1's
        // next_norm and layer 2's next_norm then read the same weights. That is
        // an intentionally shared, read-only identity and must be accepted.
        Fixture q = f;
        q.weights.layers[2].input_layernorm = q.weights.layers[1].input_layernorm;
        expect_valid(q, "shared input_layernorm identity across layers");
    }
    {
        // The same read-only tensor used as both a post norm and a next norm.
        Fixture q = f;
        q.weights.layers[3].post_attention_layernorm =
            q.weights.layers[2].input_layernorm;
        expect_valid(q, "shared post/next norm identity");
    }
    {
        // A shared identity inside one layer is still the per-layer validation's
        // business: that validation requires the accessed ranges of one layer,
        // weights included, to be pairwise disjoint. This composition neither
        // relaxes nor re-checks that rule.
        Fixture q = f;
        q.weights.layers[4].k_norm = q.weights.layers[4].q_norm;
        expect_reject(q, "q_norm and k_norm ranges overlap",
                      "within-layer shared norm identity stays per-layer policy");
    }
    {
        // Sharing the layer-0 input_layernorm as another layer's next_norm is the
        // only way it can be read twice, and it is accepted because the
        // composition never compares weights across layers.
        Fixture q = f;
        q.weights.layers[0].post_attention_layernorm =
            q.weights.layers[0].input_layernorm;
        expect_valid(q, "layer0 input_layernorm shared with its post norm");
    }
    std::puts("[PASS 5/6] intentionally shared read-only norm identities across layers are "
              "accepted; weights are never forced pairwise disjoint by the composition, "
              "while within-layer rules stay with the per-layer validation.");
}

void test_state_and_rejection() {
    Fixture f = make_fixture();
    {
        Dflash2ComposeState s;
        CHECK(dflash2_compose_state_can_reuse(s));
        CHECK(!s.rings_indeterminate);
        dflash2_compose_state_begin(s, 4096);
        CHECK(!dflash2_compose_state_can_reuse(s));
        CHECK(s.anchor == 4096);
        CHECK(s.phase == Dflash2ComposePhase::Launched);
        dflash2_compose_state_note_embed(s);
        CHECK(s.embed_requested);
        dflash2_compose_state_note_layer(s, 0);
        dflash2_compose_state_note_layer(s, 1);
        CHECK(s.requested_layers == 2);
        dflash2_compose_state_note_layer(s, 0);
        CHECK(s.requested_layers == 2);
        // A launched composition that has not failed leaves the ring status
        // unasserted; only poison makes it explicit.
        CHECK(!s.rings_indeterminate);
        dflash2_compose_state_poison(s, "layer2");
        CHECK(!dflash2_compose_state_can_reuse(s));
        CHECK(s.phase == Dflash2ComposePhase::Poisoned);
        CHECK(s.failed_step == "layer2");
        // Poison marks every ring indeterminate, not only the two requested.
        CHECK(s.rings_indeterminate);
        dflash2_compose_state_reset(s);
        CHECK(dflash2_compose_state_can_reuse(s));
        CHECK(!s.embed_requested);
        CHECK(s.requested_layers == 0);
        CHECK(!s.rings_indeterminate);
    }
    {
        // Poison after zero requested layers (an embed failure) still marks all
        // rings indeterminate, so no ring can be presumed clean.
        Dflash2ComposeState s;
        dflash2_compose_state_begin(s, 0);
        dflash2_compose_state_note_embed(s);
        dflash2_compose_state_poison(s, "embed_norm");
        CHECK(s.requested_layers == 0);
        CHECK(s.rings_indeterminate);
    }
    {
        Fixture q = f;
        q.cfg.mask_token_id = 998;
        expect_reject(q, "mask_token_id", "config mask id");
    }
    {
        // Inherited gate, not a composition rule: dflash2_buffer_detail::
        // validate_published_geometry rejects a nonzero final_logit_softcapping
        // because the draft walk implements no cap. The composition calls it only
        // through dflash2_block_validate, so it must surface unchanged, prefixed
        // with the layer that reported it (the first layer, 0).
        Fixture q = f;
        q.cfg.final_logit_softcapping = 30.0f;
        expect_reject(q, "unsupported final_logit_softcapping",
                      "inherited nonzero softcap gate");
        Dflash2ComposePlan out = sentinel_plan();
        std::string err;
        dflash2_compose_validate(q.cfg, q.opts, q.weights, q.shared, q.rings, q.embed,
                                 out, err);
        CHECK(err.rfind("compose wrapper: layer 0: block wrapper: "
                        "unsupported final_logit_softcapping", 0) == 0);
    }
    {
        Fixture q = f;
        q.cfg.hidden_size = 4096;
        expect_reject(q, "hidden_size", "config hidden size");
    }
    {
        Fixture q = f;
        q.opts.anchor = 0xFFFFFFF0u;
        expect_reject(q, "anchor + rows overflows u32", "anchor overflow");
    }
    {
        Fixture q = f;
        q.weights.layers[3].gate_up_fused.qtype = NcQuantType::F16;
        expect_reject(q, "gate_up_fused must be BF16 without is_fp8", "layer3 qtype");
        // The per-layer validator does not name the layer, so the composition
        // prefixes it; that prefix is what makes the diagnostic usable.
        Dflash2ComposePlan out = sentinel_plan();
        std::string err;
        dflash2_compose_validate(q.cfg, q.opts, q.weights, q.shared, q.rings, q.embed,
                                 out, err);
        CHECK(err.rfind("compose wrapper: layer 3: ", 0) == 0);
    }
    {
        Fixture q = f;
        q.rings[1].k_ring = nullptr;
        q.rings[1].k_ring_bytes = 0;
        Dflash2ComposePlan out = sentinel_plan();
        std::string err;
        dflash2_compose_validate(q.cfg, q.opts, q.weights, q.shared, q.rings, q.embed,
                                 out, err);
        CHECK(err.rfind("compose wrapper: layer 1: ", 0) == 0);
    }
    {
        // A failure on the last layer still leaves the output untouched.
        Fixture q = f;
        q.rings[4].v_ring = nullptr;
        q.rings[4].v_ring_bytes = 0;
        expect_reject(q, "v_ring pointer is null", "layer4 ring null");
    }
    std::puts("[PASS 6/6] compose state machine (request-before-call counting, poison marks "
              "all rings indeterminate even at zero requested layers), per-layer rejections "
              "carrying the layer index, and the inherited nonzero-softcap gate surfaced "
              "unchanged under that index fail closed without mutating the plan.");
}

} // namespace

int main() {
    test_composed_plan();
    test_from_and_anchor_preserved();
    test_distinct_rings();
    test_embed_binding();
    test_shared_norm_identity();
    test_state_and_rejection();
    if (g_failures != 0) {
        std::fprintf(stderr, "nc_dflash2_compose_test: %d failure(s)\n", g_failures);
        return 1;
    }
    std::puts("nc_dflash2_compose_test: all checks passed");
    return 0;
}
