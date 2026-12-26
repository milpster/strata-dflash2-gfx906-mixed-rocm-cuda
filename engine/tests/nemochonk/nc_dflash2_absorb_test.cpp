// engine/tests/nemochonk/nc_dflash2_absorb_test.cpp
//
// Host-only (CUDA-free) checks for the DFlash2 absorption validation/planning
// header in engine/include/strata/nemochonk/nc_dflash2_absorb_wrapper.hpp.
// Covers batch/size geometry, tap origin/offsets, absolute positions and ring
// wrap, config/plan/mode fail-closed checks, buffer and weight geometry,
// alignment/capacity, slab containment, accessed-range disjointness, adjacency
// acceptance, and output-plan non-mutation on failure. No GPU runtime,
// allocation or nc_linear launch is exercised here.
#include "strata/nemochonk/nc_dflash2_absorb_wrapper.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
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

struct Fixture {
    Dflash2Config cfg;
    Dflash2BufferPlan plan;
    Dflash2AbsorbOptions opts;
    Dflash2AbsorbWeightsActuals weights;
    Dflash2AbsorbBufferActuals buffers;
};

Fixture make_fixture(uint64_t max_tap_rows = 256, uint64_t total_rows = 256,
                     uint32_t start = 0, uint64_t tap_offset = 0) {
    Fixture f;
    f.cfg = published_config();
    std::string err;
    Dflash2BufferPlanOptions po;
    po.max_tap_rows = max_tap_rows;
    if (!dflash2_buffer_plan(f.cfg, po, f.plan, err)) {
        std::fprintf(stderr, "fixture buffer plan failed: %s\n", err.c_str());
        std::exit(1);
    }
    f.opts.max_tap_rows = max_tap_rows;
    f.opts.total_rows = total_rows;
    f.opts.start = start;
    f.opts.tap_offset_rows = tap_offset;
    f.opts.captured_rows = tap_offset + total_rows;

    uintptr_t cursor = align_up(kSpaceBase, 4096);
    const auto place = [&](uint64_t bytes) -> uint8_t* {
        cursor = align_up(cursor, 4096);
        const uintptr_t p = cursor;
        cursor += bytes;
        return fake_ptr(p);
    };

    const uint64_t tap_row_bytes = (uint64_t)nc_dflash2_tap_row_bytes();
    const uint64_t taps_bytes = max_tap_rows * tap_row_bytes;
    const uint64_t fcx_bytes = 256ULL * 3072ULL * 2ULL;
    const uint64_t kv_abs_layer_bytes = 256ULL * 2048ULL * 2ULL;
    const uint64_t kv_abs_bytes = 5ULL * kv_abs_layer_bytes;

    f.buffers.taps = place(taps_bytes);
    f.buffers.taps_bytes = taps_bytes;
    f.buffers.fcx = place(fcx_bytes);
    f.buffers.fcx_bytes = fcx_bytes;
    f.buffers.hctx = place(fcx_bytes);
    f.buffers.hctx_bytes = fcx_bytes;
    f.buffers.kv_abs = place(kv_abs_bytes);
    f.buffers.kv_abs_bytes = kv_abs_bytes;
    for (int i = 0; i < nc_dflash2_layers; ++i) {
        const uint64_t ring_bytes =
            (uint64_t)f.plan.span.layer[i].ring * 1024ULL * 2ULL;
        f.buffers.k_ring[i] = place(ring_bytes);
        f.buffers.k_ring_bytes[i] = ring_bytes;
        f.buffers.v_ring[i] = place(ring_bytes);
        f.buffers.v_ring_bytes[i] = ring_bytes;
    }

    const uintptr_t slab_base = align_up(cursor, 4096);
    const uint64_t slab_bytes = 0x20000000ULL;
    f.weights.slab = fake_ptr(slab_base);
    f.weights.slab_bytes = slab_bytes;
    uint64_t woff = 0x1000;
    const auto wplace = [&](uint64_t bytes) -> uint8_t* {
        woff = (woff + 255ULL) & ~255ULL;
        const uintptr_t p = slab_base + (uintptr_t)woff;
        woff += bytes;
        return fake_ptr(p);
    };
    const auto set_linear = [&](Dflash2AbsorbLinearActuals& a, const void* bf16,
                                int64_t rows, int64_t cols) {
        a.bf16 = bf16;
        a.raw = nullptr;
        a.e8m0 = nullptr;
        a.rows = rows;
        a.cols = cols;
        a.qtype = NcQuantType::BF16;
        a.is_fp8 = false;
    };
    set_linear(f.weights.fc, wplace(3072ULL * 15360ULL * 2ULL), 3072, 15360);
    f.weights.hidden_norm = wplace(3072ULL * 2ULL);
    for (int i = 0; i < nc_dflash2_layers; ++i) {
        set_linear(f.weights.layers[i].kv_fused,
                   wplace(2048ULL * 3072ULL * 2ULL), 2048, 3072);
        f.weights.layers[i].k_norm = wplace(3072ULL * 2ULL);
    }
    return f;
}

Dflash2AbsorbPlan sentinel_plan() {
    Dflash2AbsorbPlan p;
    p.start = 777;
    p.total_rows = 888;
    p.tap_offset_rows = 999;
    p.captured_rows = 1111;
    p.max_tap_rows = 2222;
    p.batches = 3333;
    p.absorb_batch_rows = 4444;
    p.hidden = 5555;
    p.tap_row_bytes = 6666;
    p.fcx_bytes_required = 1234;
    p.kv_abs_layer_bytes = 4321;
    p.span[0] = 123;
    p.ring[4] = 456;
    p.use_rope[4] = true;
    p.eps = 0.25f;
    p.theta = 0.5f;
    return p;
}

bool same_sentinel(const Dflash2AbsorbPlan& p) {
    const Dflash2AbsorbPlan s = sentinel_plan();
    return p.start == s.start && p.total_rows == s.total_rows &&
           p.tap_offset_rows == s.tap_offset_rows &&
           p.captured_rows == s.captured_rows &&
           p.max_tap_rows == s.max_tap_rows && p.batches == s.batches &&
           p.absorb_batch_rows == s.absorb_batch_rows &&
           p.hidden == s.hidden && p.tap_row_bytes == s.tap_row_bytes &&
           p.fcx_bytes_required == s.fcx_bytes_required &&
           p.kv_abs_layer_bytes == s.kv_abs_layer_bytes &&
           p.span[0] == s.span[0] && p.ring[4] == s.ring[4] &&
           p.use_rope[4] == s.use_rope[4] && p.eps == s.eps &&
           p.theta == s.theta;
}

bool validate(const Fixture& f, Dflash2AbsorbPlan& out, std::string& err) {
    return dflash2_absorb_validate(f.cfg, f.plan, f.opts, f.weights,
                                   f.buffers, out, err);
}

Dflash2AbsorbPlan expect_valid(const Fixture& f, const char* label) {
    Dflash2AbsorbPlan out;
    std::string err;
    const bool ok = validate(f, out, err);
    if (!ok) {
        std::fprintf(stderr, "FAIL expected valid (%s): %s\n", label, err.c_str());
        ++g_failures;
    }
    return out;
}

void expect_reject(const Fixture& f, const char* needle, const char* label) {
    Dflash2AbsorbPlan out = sentinel_plan();
    std::string err;
    const bool ok = validate(f, out, err);
    if (ok) {
        std::fprintf(stderr, "FAIL expected reject (%s)\n", label);
        ++g_failures;
        return;
    }
    if (err.rfind("absorb wrapper:", 0) != 0) {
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

void test_batches_and_geometry() {
    Fixture f = make_fixture(1024, 1, 100);
    Dflash2AbsorbPlan p = expect_valid(f, "1 row");
    CHECK(p.batches == 1);
    CHECK(p.hidden == 3072);
    CHECK(p.tap_count == 5);
    CHECK(p.tap_width == 15360);
    CHECK(p.tap_row_elems == 15360);
    CHECK(p.tap_row_bytes == 30720);
    CHECK(p.q_width == 3072);
    CHECK(p.kv_heads == 8);
    CHECK(p.kv_width == 1024);
    CHECK(p.kv_stride == 2048);
    CHECK(p.layers == 5);
    CHECK(p.block_size == 16);
    CHECK(p.key_block == 128);
    CHECK(p.fcx_bytes_required == 1572864);
    CHECK(p.hctx_bytes_required == 1572864);
    CHECK(p.kv_abs_layer_bytes == 1048576);
    CHECK(p.kv_abs_bytes_required == 5242880);
    CHECK(p.fc_weight_rows == 3072 && p.fc_weight_cols == 15360);
    CHECK(p.fc_weight_bytes == 94371840);
    CHECK(p.kv_weight_rows == 2048 && p.kv_weight_cols == 3072);
    CHECK(p.kv_weight_bytes == 12582912);
    CHECK(p.norm_bytes == 6144);
    for (int i = 0; i < 5; ++i) {
        CHECK(p.span[i] == (i == 4 ? 16384 : 4096));
        CHECK(p.ring[i] == (i == 4 ? 16512 : 4224));
        CHECK(p.global_layer[i] == (i == 4));
        CHECK(p.use_rope[i] == (i != 4));
    }
    CHECK(p.eps == 1e-06f);
    CHECK(p.theta == 10000.0f);

    const uint64_t totals[] = {1, 255, 256, 257, 1024};
    const uint64_t wanted[] = {1, 1, 1, 2, 4};
    for (int k = 0; k < 5; ++k) {
        Fixture q = make_fixture(totals[k] + 3, totals[k], 50, 3);
        std::string err;
        Dflash2AbsorbPlan qp;
        CHECK(validate(q, qp, err));
        CHECK(qp.batches == wanted[k]);
        Dflash2AbsorbBatch b;
        CHECK(dflash2_absorb_batch_at(qp, 0, b, err));
        CHECK(b.rows == (uint32_t)(totals[k] < 256 ? totals[k] : 256));
        CHECK(b.pos0 == 50);
        CHECK(b.tap_row == 3);
        CHECK(b.tap_elem_offset == 3ULL * 15360ULL);
        CHECK(b.tap_byte_offset == 3ULL * 30720ULL);
        if (totals[k] == 257) {
            CHECK(dflash2_absorb_batch_at(qp, 1, b, err));
            CHECK(b.index == 1);
            CHECK(b.done == 256);
            CHECK(b.rows == 1);
            CHECK(b.pos0 == 306);
            CHECK(b.tap_row == 259);
            CHECK(b.tap_byte_offset == 259ULL * 30720ULL);
        }
        Dflash2AbsorbBatch bad;
        std::string bad_err;
        CHECK(!dflash2_absorb_batch_at(qp, qp.batches, bad, bad_err));
        CHECK(dflash2_absorb_batch_at(qp, 0, bad, bad_err));
    }

    Fixture wrap = make_fixture(256, 10, 4220);
    Dflash2AbsorbPlan wp = expect_valid(wrap, "ring wrap start");
    CHECK(wp.ring[0] == 4224);
    Dflash2AbsorbBatch wb;
    std::string werr;
    CHECK(dflash2_absorb_batch_at(wp, 0, wb, werr));
    CHECK(wb.pos0 == 4220 && wb.rows == 10);

    Fixture end_ok = make_fixture(256, 2, 0xFFFFFFFDu);
    Dflash2AbsorbPlan ep = expect_valid(end_ok, "start+rows at u32 max");
    CHECK(ep.total_rows == 2);
    Dflash2AbsorbBatch eb;
    CHECK(dflash2_absorb_batch_at(ep, 0, eb, werr));
    CHECK(eb.pos0 == 0xFFFFFFFDu);
    CHECK(eb.pos0 + eb.rows - 1u == 0xFFFFFFFEu);
    std::puts("[PASS 1/7] batch geometry, tap origin/offsets, positions, ring schedule and u32 boundary validated.");
}

void test_fail_closed_options() {
    Fixture f = make_fixture(256, 16, 32);
    {
        Fixture q = f; q.opts.total_rows = 0;
        expect_reject(q, "total_rows must be positive", "zero rows");
    }
    {
        Fixture q = f; q.opts.tree_mode = true;
        expect_reject(q, "tree mode", "tree mode");
    }
    {
        Fixture q = f; q.opts.kv_snapshots = true;
        expect_reject(q, "snapshots", "snapshot");
    }
    {
        Fixture q = f; q.opts.use_shortlist = true;
        expect_reject(q, "shortlist", "shortlist");
    }
    {
        Fixture q = f; q.opts.max_tap_rows = 0;
        expect_reject(q, "max_tap_rows", "zero max_tap_rows");
    }
    {
        Fixture q = f; q.opts.max_tap_rows = 1024;
        expect_reject(q, "does not match explicit max_tap_rows", "max_tap_rows mismatch");
    }
    {
        Fixture q = f; q.opts.captured_rows = 257;
        expect_reject(q, "captured_rows exceeds max_tap_rows", "captured above max");
    }
    {
        Fixture q = f; q.opts.captured_rows = 15;
        expect_reject(q, "exceeds captured_rows", "captured too small");
    }
    {
        Fixture q = f; q.opts.tap_offset_rows = 250; q.opts.captured_rows = 256;
        expect_reject(q, "exceeds max_tap_rows", "tap offset plus rows");
    }
    {
        Fixture q = f; q.opts.start = 0xFFFFFFFFu; q.opts.total_rows = 1;
        expect_reject(q, "overflows u32", "start+rows overflow");
    }
    {
        Fixture q = f; q.opts.start = 0xFFFFFFFEu; q.opts.total_rows = 2;
        expect_reject(q, "overflows u32", "start+rows overflow at max");
    }
    {
        Fixture q = f; q.opts.total_rows = 257; q.opts.captured_rows = 256;
        expect_reject(q, "exceeds max_tap_rows", "rows above max");
    }

    Fixture p = make_fixture(256, 16, 32);
    {
        Fixture q = p; q.plan.max_tap_rows = 128;
        expect_reject(q, "max_tap_rows", "plan max tap mismatch");
    }
    {
        Fixture q = p; q.plan.absorb_batch_rows = 128;
        expect_reject(q, "absorb_batch_rows", "plan absorb batch mismatch");
    }
    {
        Fixture q = p; q.plan.max_tap_absorb_batches = 9;
        expect_reject(q, "absorb batch count", "plan batch count mismatch");
    }
    {
        Fixture q = p; q.plan.head_vocab = 4096;
        expect_reject(q, "shortlist", "plan shortlist vocab");
    }
    {
        Fixture q = p; q.plan.span.layer[4].ring = 4096;
        expect_reject(q, "span/ring", "plan ring mismatch");
    }
    {
        Fixture q = p; q.plan.span.max_span = 4096;
        expect_reject(q, "span geometry", "plan span mismatch");
    }
    {
        Fixture q = p; q.cfg.hidden_size = 4096;
        expect_reject(q, "hidden_size", "config hidden");
    }
    {
        Fixture q = p; q.cfg.num_hidden_layers = 4;
        expect_reject(q, "layer schedule", "config layers");
    }
    {
        Fixture q = p; q.cfg.no_rope_layers = {3};
        expect_reject(q, "no_rope_layers", "config no_rope");
    }
    {
        Fixture q = p; q.cfg.rms_norm_eps = 2e-06f;
        expect_reject(q, "rms_norm_eps", "config eps");
    }
    {
        Fixture q = p; q.cfg.rope_theta = 20000.0f;
        expect_reject(q, "rope_theta", "config theta");
    }
    {
        Fixture q = p; q.cfg.layer_types[4] = "sliding_attention";
        expect_reject(q, "layer_types", "config layer type");
    }
    {
        Fixture q = p; q.cfg.max_position_embeddings = 2048;
        expect_reject(q, "max_position_embeddings", "config max positions");
    }
    std::puts("[PASS 2/7] options, mode flags, parameter boundaries, plan/config mismatches fail closed with untouched output.");
}

void test_buffer_validation() {
    Fixture f = make_fixture(256, 256, 0);
    expect_valid(f, "buffers valid");
    {
        Fixture q = f; q.buffers.taps = nullptr;
        expect_reject(q, "taps pointer is null", "null taps");
    }
    {
        Fixture q = f; q.buffers.fcx = nullptr;
        expect_reject(q, "fcx pointer is null", "null fcx");
    }
    {
        Fixture q = f; q.buffers.hctx = nullptr;
        expect_reject(q, "hctx pointer is null", "null hctx");
    }
    {
        Fixture q = f; q.buffers.kv_abs = nullptr;
        expect_reject(q, "kv_abs pointer is null", "null kv_abs");
    }
    {
        Fixture q = f; q.buffers.k_ring[2] = nullptr;
        expect_reject(q, "k_ring[2] pointer is null", "null k_ring");
    }
    {
        Fixture q = f; q.buffers.v_ring[4] = nullptr;
        expect_reject(q, "v_ring[4] pointer is null", "null v_ring");
    }
    {
        Fixture q = f;
        q.buffers.taps = fake_ptr(reinterpret_cast<uintptr_t>(q.buffers.taps) + 1);
        expect_reject(q, "taps base pointer is not 16-byte aligned", "misaligned taps");
    }
    {
        Fixture q = f;
        q.buffers.fcx = fake_ptr(reinterpret_cast<uintptr_t>(q.buffers.fcx) + 1);
        expect_reject(q, "fcx base pointer is not 16-byte aligned", "misaligned fcx");
    }
    {
        Fixture q = f;
        q.buffers.hctx = fake_ptr(reinterpret_cast<uintptr_t>(q.buffers.hctx) + 1);
        expect_reject(q, "hctx base pointer is not 16-byte aligned", "misaligned hctx");
    }
    {
        Fixture q = f;
        q.buffers.kv_abs = fake_ptr(reinterpret_cast<uintptr_t>(q.buffers.kv_abs) + 1);
        expect_reject(q, "kv_abs base pointer is not 16-byte aligned", "misaligned kv_abs");
    }
    {
        Fixture q = f;
        q.buffers.k_ring[0] = fake_ptr(reinterpret_cast<uintptr_t>(q.buffers.k_ring[0]) + 1);
        expect_reject(q, "k_ring[0] base pointer is not 16-byte aligned", "misaligned k_ring");
    }
    {
        Fixture q = f; q.buffers.v_ring[4] = fake_ptr(reinterpret_cast<uintptr_t>(q.buffers.v_ring[4]) + 1);
        expect_reject(q, "v_ring[4] base pointer is not 16-byte aligned", "misaligned v_ring");
    }
    {
        Fixture q = f; q.buffers.taps_bytes--;
        expect_reject(q, "taps capacity", "taps short");
    }
    {
        Fixture q = f; q.buffers.fcx_bytes--;
        expect_reject(q, "fcx capacity", "fcx short");
    }
    {
        Fixture q = f; q.buffers.hctx_bytes--;
        expect_reject(q, "hctx capacity", "hctx short");
    }
    {
        Fixture q = f; q.buffers.kv_abs_bytes--;
        expect_reject(q, "kv_abs capacity", "kv_abs short");
    }
    {
        Fixture q = f; q.buffers.k_ring_bytes[1]--;
        expect_reject(q, "k_ring[1] capacity", "k_ring short");
    }
    {
        Fixture q = f; q.buffers.v_ring_bytes[4]--;
        expect_reject(q, "v_ring[4] capacity", "v_ring short");
    }
    {
        Fixture q = make_fixture(256, 1, 0);
        expect_valid(q, "partial batch buffers");
    }
    std::puts("[PASS 3/7] buffer null/alignment/capacity validation and full fixed workspace checks pass.");
}

void test_weight_validation() {
    Fixture f = make_fixture(256, 16, 0);
    expect_valid(f, "weights valid");
    {
        Fixture q = f; q.weights.fc.qtype = NcQuantType::FP8_B32;
        expect_reject(q, "fc weight must be BF16", "fc qtype");
    }
    {
        Fixture q = f; q.weights.fc.is_fp8 = true;
        expect_reject(q, "fc weight must be BF16", "fc is_fp8");
    }
    {
        Fixture q = f; q.weights.fc.bf16 = nullptr;
        expect_reject(q, "fc weight storage pointer is null", "fc null");
    }
    {
        Fixture q = f;
        q.weights.fc.bf16 = fake_ptr(reinterpret_cast<uintptr_t>(q.weights.fc.bf16) + 1);
        expect_reject(q, "fc weight storage pointer is not 16-byte aligned", "fc misaligned");
    }
    {
        Fixture q = f; q.weights.fc.rows = 3071;
        expect_reject(q, "fc weight dimensions", "fc rows");
    }
    {
        Fixture q = f; q.weights.fc.cols = 15359;
        expect_reject(q, "fc weight dimensions", "fc cols");
    }
    {
        Fixture q = f; q.weights.hidden_norm = nullptr;
        expect_reject(q, "hidden_norm pointer is null", "hidden norm null");
    }
    {
        Fixture q = f;
        q.weights.hidden_norm = fake_ptr(reinterpret_cast<uintptr_t>(q.weights.hidden_norm) + 1);
        expect_reject(q, "hidden_norm pointer is not 16-byte aligned", "hidden norm misaligned");
    }
    {
        Fixture q = f; q.weights.layers[2].kv_fused.qtype = NcQuantType::F16;
        expect_reject(q, "kv_fused must be BF16", "kv qtype");
    }
    {
        Fixture q = f; q.weights.layers[2].kv_fused.is_fp8 = true;
        expect_reject(q, "kv_fused must be BF16", "kv is_fp8");
    }
    {
        Fixture q = f; q.weights.layers[2].kv_fused.bf16 = nullptr;
        expect_reject(q, "kv_fused storage pointer is null", "kv null");
    }
    {
        Fixture q = f;
        q.weights.layers[2].kv_fused.bf16 =
            fake_ptr(reinterpret_cast<uintptr_t>(q.weights.layers[2].kv_fused.bf16) + 1);
        expect_reject(q, "kv_fused storage pointer is not 16-byte aligned", "kv misaligned");
    }
    {
        Fixture q = f; q.weights.layers[2].kv_fused.rows = 2047;
        expect_reject(q, "kv_fused dimensions", "kv rows");
    }
    {
        Fixture q = f; q.weights.layers[2].kv_fused.cols = 3071;
        expect_reject(q, "kv_fused dimensions", "kv cols");
    }
    {
        Fixture q = f; q.weights.layers[2].k_norm = nullptr;
        expect_reject(q, "k_norm pointer is null", "k norm null");
    }
    {
        Fixture q = f;
        q.weights.layers[2].k_norm =
            fake_ptr(reinterpret_cast<uintptr_t>(q.weights.layers[2].k_norm) + 1);
        expect_reject(q, "k_norm pointer is not 16-byte aligned", "k norm misaligned");
    }
    {
        Fixture q = f; q.weights.slab = nullptr;
        expect_reject(q, "weight slab pointer is null", "slab null");
    }
    {
        Fixture q = f;
        q.weights.slab = fake_ptr(reinterpret_cast<uintptr_t>(q.weights.slab) + 1);
        expect_reject(q, "weight slab base pointer is not 16-byte aligned", "slab misaligned");
    }
    {
        Fixture q = f; q.weights.slab_bytes = 0;
        expect_reject(q, "weight slab byte capacity", "slab zero");
    }
    {
        Fixture q = f;
        q.weights.fc.bf16 = fake_ptr(reinterpret_cast<uintptr_t>(q.weights.slab) - 256);
        expect_reject(q, "lies outside the declared weight slab", "fc before slab");
    }
    {
        Fixture q = f;
        q.weights.layers[4].k_norm =
            fake_ptr(reinterpret_cast<uintptr_t>(q.weights.slab) + q.weights.slab_bytes - 16);
        expect_reject(q, "lies outside the declared weight slab", "k norm past slab");
    }
    {
        Fixture q = f;
        q.weights.fc.raw = q.weights.fc.bf16;
        q.weights.fc.e8m0 = q.weights.fc.bf16;
        expect_valid(q, "unused raw/e8m0 ignored for BF16");
    }
    std::puts("[PASS 4/7] actual BF16 weights/norms geometry, qtype, alignment and slab containment validated.");
}

void test_overlap_validation() {
    Fixture f = make_fixture(256, 256, 0);
    expect_valid(f, "overlap valid");
    {
        Fixture q = f;
        q.buffers.hctx = q.buffers.fcx;
        expect_reject(q, "fcx and hctx ranges overlap", "fcx hctx overlap");
    }
    {
        Fixture q = f;
        q.buffers.taps = q.buffers.fcx;
        expect_reject(q, "taps and fcx ranges overlap", "taps fcx overlap");
    }
    {
        Fixture q = f;
        q.buffers.k_ring[1] = q.buffers.k_ring[0];
        q.buffers.k_ring_bytes[1] = q.buffers.k_ring_bytes[0];
        expect_reject(q, "k_ring[0] and k_ring[1] ranges overlap", "rings overlap");
    }
    {
        Fixture q = f;
        q.buffers.v_ring[0] = q.buffers.k_ring[0];
        expect_reject(q, "k_ring[0] and v_ring[0] ranges overlap", "k/v ring overlap");
    }
    {
        Fixture q = f;
        q.buffers.hctx = fake_ptr(reinterpret_cast<uintptr_t>(q.weights.fc.bf16));
        expect_reject(q, "hctx and fc weight ranges overlap", "hctx weight overlap");
    }
    {
        Fixture q = f;
        q.weights.hidden_norm = q.weights.layers[0].k_norm;
        expect_reject(q, "hidden_norm and k_norm[0] ranges overlap", "norm overlap");
    }
    {
        Fixture q = f;
        q.buffers.kv_abs = q.buffers.hctx;
        expect_reject(q, "hctx and kv_abs[0] ranges overlap", "hctx kv_abs overlap");
    }
    {
        Fixture q = f;
        q.buffers.hctx = fake_ptr(reinterpret_cast<uintptr_t>(q.buffers.fcx) + 1572864ULL);
        Dflash2AbsorbPlan out;
        std::string err;
        CHECK(validate(q, out, err));
    }
    std::puts("[PASS 5/7] accessed ranges including taps/fcx/hctx/kv_abs slices/rings/weights/norms are pairwise checked; adjacency accepted.");
}

void test_output_and_scratch_contract() {
    Fixture f = make_fixture(256, 16, 0);
    Dflash2AbsorbPlan out = sentinel_plan();
    std::string err;
    {
        Fixture q = f; q.opts.total_rows = 0;
        CHECK(!validate(q, out, err));
        CHECK(same_sentinel(out));
    }
    {
        Fixture q = f; q.buffers.fcx = nullptr;
        CHECK(!validate(q, out, err));
        CHECK(same_sentinel(out));
    }
    Dflash2AbsorbPlan good = expect_valid(f, "valid after failures");
    CHECK(good.batches == 1 && good.total_rows == 16);
    std::puts("[PASS 6/7] rejected validation leaves output plan untouched and valid calls produce batch plan without scratch inputs.");
}

void test_batch_schedule_and_state_contract() {
    Fixture f = make_fixture(1030, 1024, 123, 5);
    Dflash2AbsorbOptions before = f.opts;
    Dflash2AbsorbPlan p = expect_valid(f, "multi-batch schedule");
    CHECK(p.start == 123 && p.total_rows == 1024);
    CHECK(p.tap_offset_rows == 5 && p.captured_rows == 1029);
    CHECK(p.batches == 4);
    CHECK(f.opts.start == before.start && f.opts.total_rows == before.total_rows);
    CHECK(f.opts.tap_offset_rows == before.tap_offset_rows &&
          f.opts.captured_rows == before.captured_rows &&
          f.opts.max_tap_rows == before.max_tap_rows);
    for (uint64_t i = 0; i < p.batches; ++i) {
        Dflash2AbsorbBatch b;
        std::string err;
        CHECK(dflash2_absorb_batch_at(p, i, b, err));
        CHECK(b.index == i);
        CHECK(b.done == i * 256ULL);
        CHECK(b.rows == 256);
        CHECK(b.pos0 == 123u + (uint32_t)(i * 256ULL));
        CHECK(b.tap_row == 5ULL + i * 256ULL);
        CHECK(b.tap_elem_offset == b.tap_row * 15360ULL);
        CHECK(b.tap_byte_offset == b.tap_row * 30720ULL);
        CHECK(b.pos0 + b.rows - 1u == 123u + (uint32_t)((i + 1) * 256ULL) - 1u);
    }
    Dflash2AbsorbBatch last;
    std::string err;
    CHECK(dflash2_absorb_batch_at(p, 3, last, err));
    CHECK(last.tap_byte_offset + 256ULL * 30720ULL == 1029ULL * 30720ULL);

    Fixture q = make_fixture(300, 257, 1000, 10);
    Dflash2AbsorbPlan qp = expect_valid(q, "partial multi-batch schedule");
    CHECK(qp.batches == 2);
    Dflash2AbsorbBatch b0, b1;
    CHECK(dflash2_absorb_batch_at(qp, 0, b0, err));
    CHECK(dflash2_absorb_batch_at(qp, 1, b1, err));
    CHECK(b0.rows == 256 && b0.pos0 == 1000u && b0.tap_row == 10);
    CHECK(b1.done == 256 && b1.rows == 1 && b1.pos0 == 1256u && b1.tap_row == 266);
    CHECK(b0.tap_byte_offset + 256ULL * 30720ULL == b1.tap_byte_offset);
    CHECK(b1.pos0 + b1.rows - 1u == 1256u);

    CHECK(p.start + (uint32_t)p.total_rows == 1147u);
    CHECK(p.eps == 1e-06f && p.theta == 10000.0f);
    std::puts("[PASS 7/7] full multi-batch schedule covers absolute positions/tap rows without mutating caller opts or publishing from/end state.");
}

} // namespace

int main() {
    test_batches_and_geometry();
    test_fail_closed_options();
    test_buffer_validation();
    test_weight_validation();
    test_overlap_validation();
    test_output_and_scratch_contract();
    test_batch_schedule_and_state_contract();
    if (g_failures != 0) {
        std::fprintf(stderr, "FAILED: %d check(s)\n", g_failures);
        return 1;
    }
    return 0;
}
