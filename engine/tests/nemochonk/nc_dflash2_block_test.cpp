// engine/tests/nemochonk/nc_dflash2_block_test.cpp
//
// Host-only (CUDA-free) checks for the standalone one-layer DFlash2 draft
// block validation/planning header in
// engine/include/strata/nemochonk/nc_dflash2_block_wrapper.hpp. Covers pinned
// geometry derivation, from/overflow/last-block bounds, blocks==1 vs >1
// pm/pl/po requirements, deterministic next_norm binding, selected-layer weight
// geometry/slab checks, 16-byte linear alignment, primitive alignment minimums,
// capacities, pairwise range disjointness, ignored kv_fused overlap, adjacency
// acceptance and fail-closed output non-mutation. No GPU runtime, allocation or
// launch is exercised.
#include "strata/nemochonk/nc_dflash2_block_wrapper.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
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
constexpr uint64_t kLayerWeightBytes = 295809536ULL;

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
    Dflash2BlockOptions opts;
    Dflash2BlockWeightsActuals weights;
    Dflash2BlockBufferActuals buffers;
};

Fixture make_fixture() {
    Fixture f;
    f.cfg = published_config();
    f.opts.layer = 0;
    f.opts.rows = 16;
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
    const uint64_t ring_bytes = 16512ULL * 1024ULL * 2ULL;
    const uint64_t pm_max = 24ULL * 16ULL * 130ULL * 4ULL;
    const uint64_t po_max = 24ULL * 16ULL * 130ULL * 128ULL * 4ULL;

    f.buffers.resid = place(resid_bytes);
    f.buffers.resid_bytes = resid_bytes;
    f.buffers.x = place(hidden_bytes);
    f.buffers.x_bytes = hidden_bytes;
    f.buffers.xc = place(hidden_bytes);
    f.buffers.xc_bytes = hidden_bytes;
    f.buffers.dyn = place(dyn_bytes);
    f.buffers.dyn_bytes = dyn_bytes;
    f.buffers.qkv = place(qkv_bytes);
    f.buffers.qkv_bytes = qkv_bytes;
    f.buffers.q = place(hidden_bytes);
    f.buffers.q_bytes = hidden_bytes;
    f.buffers.pm = place(pm_max);
    f.buffers.pm_bytes = pm_max;
    f.buffers.pl = place(pm_max);
    f.buffers.pl_bytes = pm_max;
    f.buffers.po = place(po_max);
    f.buffers.po_bytes = po_max;
    f.buffers.attn = place(hidden_bytes);
    f.buffers.attn_bytes = hidden_bytes;
    f.buffers.y = place(hidden_bytes);
    f.buffers.y_bytes = hidden_bytes;
    f.buffers.gu = place(gu_bytes);
    f.buffers.gu_bytes = gu_bytes;
    f.buffers.act = place(act_bytes);
    f.buffers.act_bytes = act_bytes;
    f.buffers.k_ring = place(ring_bytes);
    f.buffers.k_ring_bytes = ring_bytes;
    f.buffers.v_ring = place(ring_bytes);
    f.buffers.v_ring_bytes = ring_bytes;

    const uintptr_t slab_base = align_up(cursor, 4096);
    const uint64_t slab_bytes = 5ULL * kLayerWeightBytes + 0x20000ULL;
    f.weights.slab = fake_ptr(slab_base);
    f.weights.slab_bytes = slab_bytes;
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
    f.weights.global_norm = wplace(3072ULL * 2ULL);
    return f;
}

Dflash2BlockPlan sentinel_plan() {
    Dflash2BlockPlan p{};
    p.layer = 3;
    p.rows = 16;
    p.anchor = 777;
    p.from = 11;
    p.lo = 22;
    p.hi = 99;
    p.first = 5;
    p.blocks = 7;
    p.span = 4096;
    p.ring = 4224;
    p.global_layer = true;
    p.use_rope = true;
    p.next_norm_is_global = true;
    p.heads = 24;
    p.eps = 0.25f;
    p.theta = 0.5f;
    p.x_bytes = 1234;
    p.down_weight_bytes = 4321;
    return p;
}

bool same_sentinel(const Dflash2BlockPlan& p) {
    const Dflash2BlockPlan s = sentinel_plan();
    return p.layer == s.layer && p.rows == s.rows && p.anchor == s.anchor &&
           p.from == s.from && p.lo == s.lo && p.hi == s.hi &&
           p.first == s.first && p.blocks == s.blocks && p.span == s.span &&
           p.ring == s.ring && p.global_layer == s.global_layer &&
           p.use_rope == s.use_rope &&
           p.next_norm_is_global == s.next_norm_is_global &&
           p.heads == s.heads && p.eps == s.eps && p.theta == s.theta &&
           p.x_bytes == s.x_bytes &&
           p.down_weight_bytes == s.down_weight_bytes &&
           p.k_ring_bytes == s.k_ring_bytes;
}

bool validate(const Fixture& f, Dflash2BlockPlan& out, std::string& err) {
    return dflash2_block_validate(f.cfg, f.opts, f.weights, f.buffers,
                                  out, err);
}

Dflash2BlockPlan expect_valid(const Fixture& f, const char* label) {
    Dflash2BlockPlan out;
    std::string err;
    const bool ok = validate(f, out, err);
    if (!ok) {
        std::fprintf(stderr, "FAIL expected valid (%s): %s\n", label, err.c_str());
        ++g_failures;
    }
    return out;
}

void expect_reject(const Fixture& f, const char* needle, const char* label) {
    Dflash2BlockPlan out = sentinel_plan();
    std::string err;
    const bool ok = validate(f, out, err);
    if (ok) {
        std::fprintf(stderr, "FAIL expected reject (%s)\n", label);
        ++g_failures;
        return;
    }
    if (err.rfind("block wrapper:", 0) != 0) {
        std::fprintf(stderr, "FAIL bad error prefix (%s): %s\n", label, err.c_str());
        ++g_failures;
    }
    if (needle != nullptr && err.find(needle) == std::string::npos) {
        std::fprintf(stderr, "FAIL error missing '%s' (%s): %s\n",
                     needle, label, err.c_str());
        ++g_failures;
    }
    if (!same_sentinel(out)) {
        std::fprintf(stderr, "FAIL rejected validation mutated output plan (%s)\n", label);
        ++g_failures;
    }
}
void test_geometry() {
    Fixture f = make_fixture();
    Dflash2BlockPlan p = expect_valid(f, "layer0 base");
    CHECK(p.layer == 0);
    CHECK(p.rows == 16);
    CHECK(p.anchor == 0);
    CHECK(p.from == 0);
    CHECK(p.lo == 0);
    CHECK(p.hi == 16);
    CHECK(p.first == 0);
    CHECK(p.blocks == 1);
    CHECK(p.span == 4096);
    CHECK(p.ring == 4224);
    CHECK(!p.global_layer);
    CHECK(p.use_rope);
    CHECK(!p.next_norm_is_global);
    CHECK(p.heads == 24);
    CHECK(p.kv_heads == 8);
    CHECK(p.head_dim == 128);
    CHECK(p.key_block == 128);
    CHECK(p.hidden == 3072);
    CHECK(p.intermediate == 12288);
    CHECK(p.q_width == 3072);
    CHECK(p.kv_width == 1024);
    CHECK(p.qkv_width == 5120);
    CHECK(p.dyn_width == 1536);
    CHECK(p.conv_groups == 192);
    CHECK(p.conv_block == 16);
    CHECK(p.conv_taps == 4);
    CHECK(p.eps == 1e-06f);
    CHECK(p.theta == 10000.0f);
    CHECK(std::fabs(p.scale - 1.0f / std::sqrt(128.0f)) < 1e-7f);
    CHECK(p.resid_bytes == 16ULL * 3072ULL * 4ULL);
    CHECK(p.x_bytes == 16ULL * 3072ULL * 2ULL);
    CHECK(p.xc_bytes == 16ULL * 3072ULL * 2ULL);
    CHECK(p.dyn_bytes == 16ULL * 1536ULL * 2ULL);
    CHECK(p.qkv_bytes == 16ULL * 5120ULL * 2ULL);
    CHECK(p.q_bytes == 16ULL * 3072ULL * 2ULL);
    CHECK(p.pm_bytes == 0);
    CHECK(p.pl_bytes == 0);
    CHECK(p.po_bytes == 0);
    CHECK(p.attn_bytes == 16ULL * 3072ULL * 2ULL);
    CHECK(p.y_bytes == 16ULL * 3072ULL * 2ULL);
    CHECK(p.gu_bytes == 16ULL * 24576ULL * 2ULL);
    CHECK(p.act_bytes == 16ULL * 12288ULL * 2ULL);
    CHECK(p.k_ring_bytes == 4224ULL * 1024ULL * 2ULL);
    CHECK(p.v_ring_bytes == 4224ULL * 1024ULL * 2ULL);
    CHECK(p.post_norm_bytes == 3072ULL * 2ULL);
    CHECK(p.q_norm_bytes == 128ULL * 2ULL);
    CHECK(p.k_norm_bytes == 128ULL * 2ULL);
    CHECK(p.conv_base_bytes == 2ULL * 4ULL * 3072ULL * 2ULL);
    CHECK(p.attention_conv_weight_bytes == 1536ULL * 3072ULL * 2ULL);
    CHECK(p.qkv_weight_bytes == 5120ULL * 3072ULL * 2ULL);
    CHECK(p.o_weight_bytes == 3072ULL * 3072ULL * 2ULL);
    CHECK(p.mlp_conv_weight_bytes == 1536ULL * 3072ULL * 2ULL);
    CHECK(p.gate_up_weight_bytes == 24576ULL * 3072ULL * 2ULL);
    CHECK(p.down_weight_bytes == 3072ULL * 12288ULL * 2ULL);

    {
        Fixture q = f;
        q.opts.layer = 4;
        Dflash2BlockPlan g = expect_valid(q, "layer4 global");
        CHECK(g.span == 16384);
        CHECK(g.ring == 16512);
        CHECK(g.global_layer);
        CHECK(!g.use_rope);
        CHECK(g.next_norm_is_global);
        CHECK(g.k_ring_bytes == 16512ULL * 1024ULL * 2ULL);
        CHECK(g.v_ring_bytes == 16512ULL * 1024ULL * 2ULL);
    }
    {
        Fixture q = f;
        q.opts.layer = 4;
        q.opts.anchor = 20000;
        q.opts.from = 100;
        Dflash2BlockPlan g = expect_valid(q, "layer4 mid");
        CHECK(g.lo == 3617);
        CHECK(g.hi == 20016);
        CHECK(g.first == 28);
        CHECK(g.blocks == 129);
    }
    {
        Fixture q = f;
        q.opts.anchor = 4096;
        q.opts.from = 0;
        Dflash2BlockPlan s = expect_valid(q, "layer0 sliding window");
        CHECK(s.lo == 1);
        CHECK(s.hi == 4112);
        CHECK(s.first == 0);
        CHECK(s.blocks == 33);
    }
    {
        Fixture q = f;
        q.opts.anchor = 20000;
        q.opts.from = 5000;
        Dflash2BlockPlan s = expect_valid(q, "layer0 window bounds floor");
        CHECK(s.lo == 15905);
        CHECK(s.hi == 20016);
        CHECK(s.first == 124);
        CHECK(s.blocks == 33);
    }
    {
        Fixture q = f;
        q.opts.anchor = 20000;
        q.opts.from = 17000;
        Dflash2BlockPlan s = expect_valid(q, "layer0 floor above window");
        CHECK(s.lo == 17000);
        CHECK(s.hi == 20016);
        CHECK(s.first == 132);
        CHECK(s.blocks == 25);
    }
    {
        Fixture q = f;
        q.buffers.pm = nullptr;
        q.buffers.pm_bytes = 0;
        q.buffers.pl = nullptr;
        q.buffers.pl_bytes = 0;
        q.buffers.po = nullptr;
        q.buffers.po_bytes = 0;
        Dflash2BlockPlan s = expect_valid(q, "blocks==1 nullable partials");
        CHECK(s.blocks == 1);
        CHECK(s.pm_bytes == 0);
        CHECK(s.po_bytes == 0);
    }
    {
        Fixture q = f;
        q.buffers.pm = q.buffers.x;
        q.buffers.pl = q.buffers.x;
        q.buffers.po = q.buffers.x;
        expect_valid(q, "blocks==1 partials ignored even when aliased");
    }
    std::puts("[PASS 1/6] pinned geometry, window/floor derivation, layer4 global span/ring, blocks==1 partial rules pass.");
}

void test_options_overflow_config() {
    Fixture f = make_fixture();
    {
        Fixture q = f; q.opts.layer = -1;
        expect_reject(q, "layer must be in", "negative layer");
    }
    {
        Fixture q = f; q.opts.layer = nc_dflash2_layers;
        expect_reject(q, "layer must be in", "layer too large");
    }
    {
        Fixture q = f; q.opts.rows = 8;
        expect_reject(q, "rows=16", "wrong rows");
    }
    {
        Fixture q = f; q.opts.anchor = 0; q.opts.from = 1;
        expect_reject(q, "from must be <= anchor", "from after anchor");
    }
    {
        Fixture q = f; q.opts.anchor = 0xFFFFFFF0u;
        expect_reject(q, "anchor + rows overflows u32", "anchor+rows overflow");
    }
    {
        Fixture q = f; q.opts.anchor = 0xFFFFFFFFu;
        expect_reject(q, "anchor + rows overflows u32", "anchor u32 max overflow");
    }
    {
        Fixture q = f; q.opts.anchor = 0xFFFFFFEFu;
        expect_reject(q, "last attention block overflows u32", "last block overflow");
    }
    {
        Fixture q = f; q.cfg.rms_norm_eps = 2e-06f;
        expect_reject(q, "rms_norm_eps", "eps");
    }
    {
        Fixture q = f; q.cfg.rope_theta = 20000.0f;
        expect_reject(q, "rope_theta", "theta");
    }
    {
        Fixture q = f; q.cfg.max_position_embeddings = 2048;
        expect_reject(q, "max_position_embeddings", "max positions");
    }
    {
        Fixture q = f; q.cfg.no_rope_layers = {3};
        expect_reject(q, "no_rope_layers", "no rope");
    }
    {
        Fixture q = f; q.cfg.no_rope_layers = {4, 3};
        expect_reject(q, "no_rope_layers", "no rope extra");
    }
    {
        Fixture q = f; q.cfg.mask_token_id = 998;
        expect_reject(q, "mask_token_id", "mask token");
    }
    {
        Fixture q = f; q.cfg.hidden_size = 4096;
        expect_reject(q, "hidden_size", "hidden size");
    }
    {
        Fixture q = f; q.cfg.layer_types[4] = "sliding_attention";
        expect_reject(q, "layer_types", "layer types");
    }
    {
        Fixture q = f; q.cfg.tap_mode = static_cast<Dflash2TapMode>(1);
        expect_reject(q, "tap_mode", "tap mode");
    }
    std::puts("[PASS 2/6] option/config limits, from<=anchor and u32/last-block overflow fail closed.");
}

void test_weights() {
    Fixture f = make_fixture();
    expect_valid(f, "weights valid");
    {
        Fixture q = f;
        q.weights.layers[0].qkv_fused.qtype = NcQuantType::FP8_B32;
        expect_reject(q, "qkv_fused must be BF16 without is_fp8", "qkv qtype");
    }
    {
        Fixture q = f;
        q.weights.layers[0].o_proj.is_fp8 = true;
        expect_reject(q, "o_proj must be BF16 without is_fp8", "o is_fp8");
    }
    {
        Fixture q = f;
        q.weights.layers[0].down_proj.qtype = NcQuantType::F16;
        expect_reject(q, "down_proj must be BF16 without is_fp8", "down qtype");
    }
    {
        Fixture q = f;
        q.weights.layers[0].gate_up_fused.rows = 12288;
        expect_reject(q, "gate_up_fused dimensions do not match expected [24576, 3072]", "gate_up rows");
    }
    {
        Fixture q = f;
        q.weights.layers[0].o_proj.cols = 1536;
        expect_reject(q, "o_proj dimensions do not match expected [3072, 3072]", "o cols");
    }
    {
        Fixture q = f;
        q.weights.layers[0].attention_conv_kernel_projection.rows = 3072;
        expect_reject(q, "attention_conv_kernel_projection dimensions do not match expected [1536, 3072]", "attn conv rows");
    }
    {
        Fixture q = f;
        q.weights.layers[0].mlp_conv_kernel_projection.bf16 = nullptr;
        expect_reject(q, "mlp_conv_kernel_projection pointer is null", "mlp conv null");
    }
    {
        Fixture q = f;
        q.weights.layers[0].qkv_fused.bf16 = fake_ptr(
            reinterpret_cast<uintptr_t>(q.weights.layers[0].qkv_fused.bf16) + 8);
        expect_reject(q, "qkv_fused pointer is not 16-byte aligned", "qkv misaligned");
    }
    {
        Fixture q = f;
        q.weights.layers[0].q_norm = fake_ptr(
            reinterpret_cast<uintptr_t>(q.weights.layers[0].q_norm) + 8);
        expect_reject(q, "q_norm pointer is not 16-byte aligned", "q_norm misaligned");
    }
    {
        Fixture q = f;
        q.weights.layers[0].k_norm = fake_ptr(
            reinterpret_cast<uintptr_t>(q.weights.layers[0].k_norm) + 8);
        expect_reject(q, "k_norm pointer is not 16-byte aligned", "k_norm misaligned");
    }
    {
        Fixture q = f;
        q.weights.layers[0].post_attention_layernorm = fake_ptr(
            reinterpret_cast<uintptr_t>(q.weights.layers[0].post_attention_layernorm) + 8);
        expect_reject(q, "post_attention_layernorm pointer is not 16-byte aligned", "post norm misaligned");
    }
    {
        Fixture q = f;
        q.weights.layers[1].input_layernorm = fake_ptr(
            reinterpret_cast<uintptr_t>(q.weights.layers[1].input_layernorm) + 8);
        expect_reject(q, "next_norm pointer is not 16-byte aligned", "next norm misaligned");
    }
    {
        Fixture q = f;
        q.weights.layers[0].attention_conv_base_kernel = fake_ptr(
            reinterpret_cast<uintptr_t>(q.weights.layers[0].attention_conv_base_kernel) + 8);
        expect_reject(q, "attention_conv_base_kernel pointer is not 16-byte aligned", "attn base misaligned");
    }
    {
        Fixture q = f;
        q.weights.layers[0].mlp_conv_base_kernel = nullptr;
        expect_reject(q, "mlp_conv_base_kernel pointer is null", "mlp base null");
    }
    {
        Fixture q = f;
        q.weights.slab = nullptr;
        expect_reject(q, "weight slab pointer is null", "slab null");
    }
    {
        Fixture q = f;
        q.weights.slab_bytes = 0;
        expect_reject(q, "weight slab byte capacity must be positive", "slab empty");
    }
    {
        Fixture q = f;
        q.weights.slab = fake_ptr(reinterpret_cast<uintptr_t>(q.weights.slab) + 8);
        expect_reject(q, "weight slab base pointer is not 16-byte aligned", "slab misaligned");
    }
    {
        Fixture q = f;
        q.weights.slab = fake_ptr(UINTPTR_MAX - 15);
        q.weights.slab_bytes = 32;
        expect_reject(q, "weight slab range overflow", "slab range overflow");
    }
    {
        Fixture q = f;
        q.weights.layers[0].o_proj.bf16 =
            fake_ptr(reinterpret_cast<uintptr_t>(q.weights.slab) - 16);
        expect_reject(q, "o_proj lies outside the declared weight slab", "weight before slab");
    }
    {
        Fixture q = f;
        const uintptr_t end = reinterpret_cast<uintptr_t>(q.weights.slab) +
                              q.weights.slab_bytes - 16;
        q.weights.layers[0].o_proj.bf16 = fake_ptr(end & ~uintptr_t(15));
        expect_reject(q, "o_proj lies outside the declared weight slab", "weight past slab");
    }
    {
        Fixture q = f;
        q.weights.layers[0].input_layernorm = nullptr;
        q.weights.layers[2].input_layernorm = nullptr;
        q.weights.layers[2].post_attention_layernorm = nullptr;
        q.weights.layers[2].qkv_fused.bf16 = nullptr;
        q.weights.layers[2].o_proj.bf16 = nullptr;
        q.weights.layers[2].gate_up_fused.bf16 = nullptr;
        q.weights.layers[2].down_proj.bf16 = nullptr;
        q.weights.layers[2].q_norm = nullptr;
        q.weights.layers[2].k_norm = nullptr;
        q.weights.layers[2].attention_conv_base_kernel = nullptr;
        q.weights.layers[2].attention_conv_kernel_projection.bf16 = nullptr;
        q.weights.layers[2].mlp_conv_base_kernel = nullptr;
        q.weights.layers[2].mlp_conv_kernel_projection.bf16 = nullptr;
        q.weights.layers[3].input_layernorm = nullptr;
        q.weights.layers[4].input_layernorm = nullptr;
        q.weights.global_norm = nullptr;
        q.weights.layers[0].kv_fused.bf16 = nullptr;
        q.weights.layers[0].kv_fused.qtype = NcQuantType::UNKNOWN;
        expect_valid(q, "unused layers, input norm, global norm and kv_fused ignored for layer0");
    }
    {
        Fixture q = f;
        q.weights.layers[1].input_layernorm = nullptr;
        expect_reject(q, "next_norm pointer is null", "layer0 next norm missing");
    }
    {
        Fixture q = f;
        q.opts.layer = 3;
        q.weights.global_norm = nullptr;
        expect_valid(q, "layer3 uses layer4 input norm not global norm");
    }
    {
        Fixture q = f;
        q.opts.layer = 3;
        q.weights.layers[4].input_layernorm = nullptr;
        expect_reject(q, "next_norm pointer is null", "layer3 next norm missing");
    }
    {
        Fixture q = f;
        q.opts.layer = 4;
        q.weights.layers[4].input_layernorm = nullptr;
        expect_valid(q, "layer4 ignores layer4 input norm");
    }
    {
        Fixture q = f;
        q.opts.layer = 4;
        q.weights.global_norm = nullptr;
        expect_reject(q, "next_norm pointer is null", "layer4 global norm missing");
    }
    {
        Fixture q = f;
        q.weights.layers[0].o_proj.bf16 = q.weights.layers[0].qkv_fused.bf16;
        expect_reject(q, "ranges overlap", "selected weights overlap");
    }
    {
        Fixture q = f;
        q.weights.layers[0].q_norm = q.weights.layers[0].k_norm;
        expect_reject(q, "ranges overlap", "norms overlap");
    }
    {
        Fixture q = f;
        q.weights.layers[0].post_attention_layernorm = q.weights.layers[1].input_layernorm;
        expect_reject(q, "ranges overlap", "post norm aliases next norm");
    }
    std::puts("[PASS 3/6] selected-layer BF16 weight, norm/base, slab, alignment, next_norm binding and overlap checks pass.");
}

void test_buffers() {
    Fixture f = make_fixture();
    expect_valid(f, "buffers valid");
    CHECK(reinterpret_cast<uintptr_t>(f.buffers.xc) ==
          reinterpret_cast<uintptr_t>(f.buffers.x) + f.buffers.x_bytes);
    CHECK(reinterpret_cast<uintptr_t>(f.weights.layers[0].k_norm) ==
          reinterpret_cast<uintptr_t>(f.weights.layers[0].q_norm) +
              128ULL * 2ULL);
    {
        Fixture q = f; q.buffers.resid = nullptr;
        expect_reject(q, "resid pointer is null", "resid null");
    }
    {
        Fixture q = f; q.buffers.x = nullptr;
        expect_reject(q, "x pointer is null", "x null");
    }
    {
        Fixture q = f; q.buffers.xc = nullptr;
        expect_reject(q, "xc pointer is null", "xc null");
    }
    {
        Fixture q = f; q.buffers.dyn = nullptr;
        expect_reject(q, "dyn pointer is null", "dyn null");
    }
    {
        Fixture q = f; q.buffers.qkv = nullptr;
        expect_reject(q, "qkv pointer is null", "qkv null");
    }
    {
        Fixture q = f; q.buffers.q = nullptr;
        expect_reject(q, "q pointer is null", "q null");
    }
    {
        Fixture q = f; q.buffers.attn = nullptr;
        expect_reject(q, "attn pointer is null", "attn null");
    }
    {
        Fixture q = f; q.buffers.y = nullptr;
        expect_reject(q, "y pointer is null", "y null");
    }
    {
        Fixture q = f; q.buffers.gu = nullptr;
        expect_reject(q, "gu pointer is null", "gu null");
    }
    {
        Fixture q = f; q.buffers.act = nullptr;
        expect_reject(q, "act pointer is null", "act null");
    }
    {
        Fixture q = f; q.buffers.k_ring = nullptr;
        expect_reject(q, "k_ring pointer is null", "k_ring null");
    }
    {
        Fixture q = f; q.buffers.v_ring = nullptr;
        expect_reject(q, "v_ring pointer is null", "v_ring null");
    }
    {
        Fixture q = f;
        q.buffers.resid = fake_ptr(reinterpret_cast<uintptr_t>(q.buffers.resid) + 2);
        expect_reject(q, "resid base pointer is not 4-byte aligned", "resid misaligned");
    }
    {
        Fixture q = f;
        q.buffers.x = fake_ptr(reinterpret_cast<uintptr_t>(q.buffers.x) + 8);
        expect_reject(q, "x base pointer is not 16-byte aligned", "x misaligned");
    }
    {
        Fixture q = f;
        q.buffers.xc = fake_ptr(reinterpret_cast<uintptr_t>(q.buffers.xc) + 8);
        expect_reject(q, "xc base pointer is not 16-byte aligned", "xc misaligned");
    }
    {
        Fixture q = f;
        q.buffers.dyn = fake_ptr(reinterpret_cast<uintptr_t>(q.buffers.dyn) + 8);
        expect_reject(q, "dyn base pointer is not 16-byte aligned", "dyn misaligned");
    }
    {
        Fixture q = f;
        q.buffers.qkv = fake_ptr(reinterpret_cast<uintptr_t>(q.buffers.qkv) + 8);
        expect_reject(q, "qkv base pointer is not 16-byte aligned", "qkv misaligned");
    }
    {
        Fixture q = f;
        q.buffers.q = fake_ptr(reinterpret_cast<uintptr_t>(q.buffers.q) + 4);
        expect_reject(q, "q base pointer is not 8-byte aligned", "q misaligned");
    }
    {
        Fixture q = f;
        q.buffers.attn = fake_ptr(reinterpret_cast<uintptr_t>(q.buffers.attn) + 8);
        expect_reject(q, "attn base pointer is not 16-byte aligned", "attn misaligned");
    }
    {
        Fixture q = f;
        q.buffers.y = fake_ptr(reinterpret_cast<uintptr_t>(q.buffers.y) + 8);
        expect_reject(q, "y base pointer is not 16-byte aligned", "y misaligned");
    }
    {
        Fixture q = f;
        q.buffers.gu = fake_ptr(reinterpret_cast<uintptr_t>(q.buffers.gu) + 8);
        expect_reject(q, "gu base pointer is not 16-byte aligned", "gu misaligned");
    }
    {
        Fixture q = f;
        q.buffers.act = fake_ptr(reinterpret_cast<uintptr_t>(q.buffers.act) + 8);
        expect_reject(q, "act base pointer is not 16-byte aligned", "act misaligned");
    }
    {
        Fixture q = f;
        q.buffers.k_ring = fake_ptr(reinterpret_cast<uintptr_t>(q.buffers.k_ring) + 4);
        expect_reject(q, "k_ring base pointer is not 8-byte aligned", "k_ring misaligned");
    }
    {
        Fixture q = f;
        q.buffers.v_ring = fake_ptr(reinterpret_cast<uintptr_t>(q.buffers.v_ring) + 4);
        expect_reject(q, "v_ring base pointer is not 8-byte aligned", "v_ring misaligned");
    }
    {
        Fixture q = f; q.buffers.resid_bytes--;
        expect_reject(q, "resid capacity", "resid short");
    }
    {
        Fixture q = f; q.buffers.x_bytes--;
        expect_reject(q, "x capacity", "x short");
    }
    {
        Fixture q = f; q.buffers.xc_bytes--;
        expect_reject(q, "xc capacity", "xc short");
    }
    {
        Fixture q = f; q.buffers.dyn_bytes--;
        expect_reject(q, "dyn capacity", "dyn short");
    }
    {
        Fixture q = f; q.buffers.qkv_bytes--;
        expect_reject(q, "qkv capacity", "qkv short");
    }
    {
        Fixture q = f; q.buffers.q_bytes--;
        expect_reject(q, "q capacity", "q short");
    }
    {
        Fixture q = f; q.buffers.attn_bytes--;
        expect_reject(q, "attn capacity", "attn short");
    }
    {
        Fixture q = f; q.buffers.y_bytes--;
        expect_reject(q, "y capacity", "y short");
    }
    {
        Fixture q = f; q.buffers.gu_bytes--;
        expect_reject(q, "gu capacity", "gu short");
    }
    {
        Fixture q = f; q.buffers.act_bytes--;
        expect_reject(q, "act capacity", "act short");
    }
    {
        Fixture q = f;
        q.buffers.k_ring_bytes = 4224ULL * 1024ULL * 2ULL - 1;
        expect_reject(q, "k_ring capacity", "k_ring short");
    }
    {
        Fixture q = f;
        q.buffers.v_ring_bytes = 4224ULL * 1024ULL * 2ULL - 1;
        expect_reject(q, "v_ring capacity", "v_ring short");
    }
    {
        Fixture q = f;
        q.buffers.resid = fake_ptr(UINTPTR_MAX - 15);
        q.buffers.resid_bytes = 32;
        expect_reject(q, "resid capacity range overflow", "resid capacity overflow");
    }
    {
        Fixture q = f;
        q.buffers.y = q.buffers.x;
        expect_reject(q, "ranges overlap", "y aliases x");
    }
    {
        Fixture q = f;
        q.buffers.xc = q.buffers.x;
        expect_reject(q, "ranges overlap", "xc aliases x");
    }
    {
        Fixture q = f;
        q.buffers.k_ring = q.buffers.v_ring;
        expect_reject(q, "ranges overlap", "rings alias");
    }
    {
        Fixture q = f;
        q.buffers.dyn = const_cast<void*>(q.weights.layers[0].qkv_fused.bf16);
        expect_reject(q, "ranges overlap", "buffer aliases weight");
    }
    std::puts("[PASS 4/6] buffer null/alignment/primitive-minimum/capacity/overflow/overlap/adjacency checks pass.");
}

void test_blocks_gt_one() {
    Fixture f = make_fixture();
    f.opts.anchor = 200;
    f.opts.from = 0;
    Dflash2BlockPlan p = expect_valid(f, "blocks==2 valid");
    CHECK(p.blocks == 2);
    CHECK(p.pm_bytes == 24ULL * 16ULL * 2ULL * 4ULL);
    CHECK(p.pl_bytes == 24ULL * 16ULL * 2ULL * 4ULL);
    CHECK(p.po_bytes == 24ULL * 16ULL * 2ULL * 128ULL * 4ULL);
    {
        Fixture q = f; q.buffers.pm = nullptr;
        expect_reject(q, "pm pointer is null", "pm null blocks>1");
    }
    {
        Fixture q = f; q.buffers.pl = nullptr;
        expect_reject(q, "pl pointer is null", "pl null blocks>1");
    }
    {
        Fixture q = f; q.buffers.po = nullptr;
        expect_reject(q, "po pointer is null", "po null blocks>1");
    }
    {
        Fixture q = f; q.buffers.pm_bytes = 24ULL * 16ULL * 2ULL * 4ULL - 1;
        expect_reject(q, "pm capacity", "pm short blocks>1");
    }
    {
        Fixture q = f; q.buffers.pl_bytes = 24ULL * 16ULL * 2ULL * 4ULL - 1;
        expect_reject(q, "pl capacity", "pl short blocks>1");
    }
    {
        Fixture q = f;
        q.buffers.po_bytes = 24ULL * 16ULL * 2ULL * 128ULL * 4ULL - 1;
        expect_reject(q, "po capacity", "po short blocks>1");
    }
    {
        Fixture q = f;
        q.buffers.pm = fake_ptr(reinterpret_cast<uintptr_t>(q.buffers.pm) + 2);
        expect_reject(q, "pm base pointer is not 4-byte aligned", "pm misaligned");
    }
    {
        Fixture q = f;
        q.buffers.pl = fake_ptr(reinterpret_cast<uintptr_t>(q.buffers.pl) + 2);
        expect_reject(q, "pl base pointer is not 4-byte aligned", "pl misaligned");
    }
    {
        Fixture q = f;
        q.buffers.po = fake_ptr(reinterpret_cast<uintptr_t>(q.buffers.po) + 8);
        expect_reject(q, "po base pointer is not 16-byte aligned", "po misaligned");
    }
    {
        Fixture q = f;
        q.buffers.pl = q.buffers.pm;
        expect_reject(q, "ranges overlap", "pl aliases pm");
    }
    {
        Fixture q = f;
        q.buffers.po = q.buffers.pm;
        expect_reject(q, "ranges overlap", "po aliases pm");
    }
    {
        Fixture q = f;
        q.opts.anchor = 20000;
        q.opts.from = 100;
        q.opts.layer = 4;
        const uint64_t pm_req = 24ULL * 16ULL * 129ULL * 4ULL;
        const uint64_t po_req = 24ULL * 16ULL * 129ULL * 128ULL * 4ULL;
        q.buffers.pm_bytes = pm_req;
        q.buffers.pl_bytes = pm_req;
        q.buffers.po_bytes = po_req;
        Dflash2BlockPlan g = expect_valid(q, "layer4 blocks==129 actual partial capacities");
        CHECK(g.blocks == 129);
        CHECK(g.pm_bytes == pm_req);
        CHECK(g.pl_bytes == pm_req);
        CHECK(g.po_bytes == po_req);
        q.buffers.pm_bytes = pm_req - 1;
        expect_reject(q, "pm capacity", "layer4 actual blocks capacity");
    }
    std::puts("[PASS 5/6] blocks>1 requires aligned/null-checked pm/pl/po with capacity for actual blocks.");
}

void test_fail_closed_state() {
    Fixture f = make_fixture();
    f.opts.anchor = 100;
    {
        Dflash2BlockPlan out = sentinel_plan();
        std::string err = "pre-filled";
        Fixture q = f;
        q.opts.from = q.opts.anchor + 1;
        CHECK(!validate(q, out, err));
        CHECK(err.rfind("block wrapper:", 0) == 0);
        CHECK(same_sentinel(out));
    }
    {
        Dflash2BlockPlan out = sentinel_plan();
        std::string err;
        Fixture q = f;
        q.buffers.gu = nullptr;
        CHECK(!validate(q, out, err));
        CHECK(same_sentinel(out));
    }
    {
        Dflash2BlockPlan out;
        std::string err;
        CHECK(validate(f, out, err));
        CHECK(out.blocks == 1);
        CHECK(out.lo == 0);
    }
    std::puts("[PASS 6/6] rejected validation leaves output plan untouched; success writes plan.");
}

} // namespace

int main() {
    test_geometry();
    test_options_overflow_config();
    test_weights();
    test_buffers();
    test_blocks_gt_one();
    test_fail_closed_state();
    if (g_failures != 0) {
        std::fprintf(stderr, "%d failure(s)\n", g_failures);
        return 1;
    }
    std::puts("nc_dflash2_block_test: all checks passed");
    return 0;
}
