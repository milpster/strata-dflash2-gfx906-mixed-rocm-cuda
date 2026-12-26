// engine/tests/nemochonk/nc_dflash2_head_test.cpp
//
// Host-only (CUDA-free) checks for the DFlash2 full-head wrapper validation in
// engine/include/strata/nemochonk/nc_dflash2_head_wrapper.hpp. It verifies the
// approved 15-row 6+6+3 plan binding, actual weight/buffer/scratch validation,
// effective chunk and per-row alignment, capacities, accessed-range overlap
// checks, adjacent-range acceptance and fail-closed behavior. No GPU runtime,
// allocation by wrapper, or nc_linear call is exercised here.
#include "strata/nemochonk/nc_dflash2_head_wrapper.hpp"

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

constexpr uint64_t kActBytes = 16ULL * 3072ULL * 2ULL;
constexpr uint64_t kLogBytes = 15ULL * 262144ULL * 2ULL;
constexpr size_t kBigBytes = 16u << 20;

uint8_t* at_offset(uint8_t* base, uint64_t offset) {
    return reinterpret_cast<uint8_t*>(
        reinterpret_cast<uintptr_t>(base) + static_cast<uintptr_t>(offset));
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

Dflash2TargetBindFacts bf16_facts() {
    Dflash2TargetBindFacts f;
    f.gpu_count = 1;
    f.peer_device = -1;
    f.selected_device = 0;
    f.stream_device = 0;
    f.target_blocks = 40;
    f.hidden_size = 3072;
    f.vocab_size = 262144;
    f.head_present = true;
    f.head_storage_present = true;
    f.head_storage_aligned = true;
    f.head_device = 0;
    f.head_rows = 262144;
    f.head_cols = 3072;
    f.head_kind = Dflash2HeadKind::BF16;
    f.head_qtype = NcQuantType::BF16;
    f.embedding_source_present = true;
    f.embedding_vocab_size = 262144;
    f.embedding_hidden_size = 3072;
    f.embedding_row_bytes = 3072ULL * 2ULL;
    f.embedding_qtype = NcQuantType::BF16;
    f.tap_capture_enabled = true;
    f.taps_present = true;
    f.taps_device = 0;
    return f;
}

Dflash2HeadPlanOptions valid_opts() {
    Dflash2HeadPlanOptions o;
    o.rows = 15;
    o.input_present = true;
    o.input_aligned = true;
    o.output_present = true;
    o.output_aligned = true;
    return o;
}

Dflash2HeadWeightActuals bf16_weight(uint8_t* big) {
    Dflash2HeadWeightActuals w;
    w.bf16 = big + (14u << 20);
    w.rows = 262144;
    w.cols = 3072;
    w.qtype = NcQuantType::BF16;
    return w;
}

Dflash2HeadBufferActuals default_buffers(uint8_t* big) {
    Dflash2HeadBufferActuals b;
    b.activation = big;
    b.activation_bytes = kActBytes;
    b.logits = big + (1u << 20);
    b.logits_bytes = kLogBytes;
    return b;
}

Dflash2HeadProjectionPlan sentinel() {
    Dflash2HeadProjectionPlan p;
    p.projected_rows = 77;
    p.chunks = 9;
    p.head_kind = Dflash2HeadKind::F32;
    p.head_qtype = NcQuantType::F32;
    p.head_rows = 11;
    p.head_cols = 13;
    p.input_row_start = 99;
    p.input_row_capacity = 17;
    p.output_row_capacity = 18;
    p.input_base_element_offset = 21;
    p.output_base_element_offset = 22;
    p.input_end_element_offset = 19;
    p.output_end_element_offset = 20;
    p.input_end_byte_offset = 31;
    p.output_end_byte_offset = 32;
    p.input_elements = 23;
    p.output_elements = 25;
    p.input_bytes = 27;
    p.output_bytes = 29;
    p.activation_scratch_bytes = 33;
    for (int i = 0; i < nc_dflash2_draft_head_projection_max_chunks; ++i) {
        p.chunk[i].rows = 100 + i;
        p.chunk[i].input_row = 200 + i;
        p.chunk[i].output_row = 300 + i;
        p.chunk[i].input_element_offset = 400 + i;
        p.chunk[i].output_element_offset = 500 + i;
        p.chunk[i].input_byte_offset = 600 + i;
        p.chunk[i].output_byte_offset = 700 + i;
    }
    return p;
}

bool same_sentinel(const Dflash2HeadProjectionPlan& p) {
    const Dflash2HeadProjectionPlan s = sentinel();
    if (p.projected_rows != s.projected_rows || p.chunks != s.chunks ||
        p.head_kind != s.head_kind || p.head_qtype != s.head_qtype ||
        p.head_rows != s.head_rows || p.head_cols != s.head_cols ||
        p.input_row_start != s.input_row_start ||
        p.input_row_capacity != s.input_row_capacity ||
        p.output_row_capacity != s.output_row_capacity ||
        p.input_base_element_offset != s.input_base_element_offset ||
        p.output_base_element_offset != s.output_base_element_offset ||
        p.input_end_element_offset != s.input_end_element_offset ||
        p.output_end_element_offset != s.output_end_element_offset ||
        p.input_end_byte_offset != s.input_end_byte_offset ||
        p.output_end_byte_offset != s.output_end_byte_offset ||
        p.input_elements != s.input_elements ||
        p.output_elements != s.output_elements ||
        p.input_bytes != s.input_bytes || p.output_bytes != s.output_bytes ||
        p.activation_scratch_bytes != s.activation_scratch_bytes) {
        return false;
    }
    for (int i = 0; i < nc_dflash2_draft_head_projection_max_chunks; ++i) {
        const Dflash2HeadProjectionChunk& a = p.chunk[i];
        const Dflash2HeadProjectionChunk& b = s.chunk[i];
        if (a.rows != b.rows || a.input_row != b.input_row ||
            a.output_row != b.output_row ||
            a.input_element_offset != b.input_element_offset ||
            a.output_element_offset != b.output_element_offset ||
            a.input_byte_offset != b.input_byte_offset ||
            a.output_byte_offset != b.output_byte_offset) {
            return false;
        }
    }
    return true;
}

void test_full_head_plan_and_bf16_binding(uint8_t* big) {
    const Dflash2Config cfg = published_config();
    const Dflash2TargetBindFacts facts = bf16_facts();
    const Dflash2HeadPlanOptions opts = valid_opts();
    const Dflash2HeadWeightActuals weight = bf16_weight(big);
    const Dflash2HeadBufferActuals buffers = default_buffers(big);
    Dflash2HeadProjectionPlan plan = sentinel();
    std::string err;
    CHECK(dflash2_head_projection_validate(cfg, facts, opts, weight, buffers,
                                           plan, err));
    CHECK(err.empty());
    CHECK(plan.projected_rows == 15);
    CHECK(plan.chunks == 3);
    CHECK(plan.head_kind == Dflash2HeadKind::BF16);
    CHECK(plan.head_qtype == NcQuantType::BF16);
    CHECK(plan.head_rows == 262144ULL);
    CHECK(plan.head_cols == 3072ULL);
    CHECK(plan.input_row_start == 1ULL);
    CHECK(plan.input_row_capacity == 16ULL);
    CHECK(plan.output_row_capacity == 15ULL);
    CHECK(plan.activation_scratch_bytes == 0ULL);
    const int want_rows[3] = {6, 6, 3};
    const uint64_t want_in_row[3] = {1ULL, 7ULL, 13ULL};
    const uint64_t want_out_row[3] = {0ULL, 6ULL, 12ULL};
    const uint64_t want_in_elem[3] = {3072ULL, 21504ULL, 39936ULL};
    const uint64_t want_in_byte[3] = {6144ULL, 43008ULL, 79872ULL};
    const uint64_t want_out_elem[3] = {0ULL, 1572864ULL, 3145728ULL};
    const uint64_t want_out_byte[3] = {0ULL, 3145728ULL, 6291456ULL};
    for (int i = 0; i < 3; ++i) {
        CHECK(plan.chunk[i].rows == want_rows[i]);
        CHECK(plan.chunk[i].input_row == want_in_row[i]);
        CHECK(plan.chunk[i].output_row == want_out_row[i]);
        CHECK(plan.chunk[i].input_element_offset == want_in_elem[i]);
        CHECK(plan.chunk[i].input_byte_offset == want_in_byte[i]);
        CHECK(plan.chunk[i].output_element_offset == want_out_elem[i]);
        CHECK(plan.chunk[i].output_byte_offset == want_out_byte[i]);
    }
    CHECK(plan.input_end_element_offset == 49152ULL);
    CHECK(plan.input_end_byte_offset == 98304ULL);
    CHECK(plan.output_end_element_offset == 3932160ULL);
    CHECK(plan.output_end_byte_offset == 7864320ULL);
    std::puts("[PASS 1/7] 15 rows validate as contiguous 6+6+3 from input row 1 with actual BF16 objects.");
}

void test_weight_actuals(uint8_t* big) {
    const Dflash2Config base_cfg = published_config();
    const Dflash2TargetBindFacts base_facts = bf16_facts();
    const Dflash2HeadPlanOptions opts = valid_opts();
    const Dflash2HeadBufferActuals buffers = default_buffers(big);
    void* storage = big + (14u << 20);
    void* scales = at_offset(big, 1ULL << 30);
    auto expect_reject = [&](const char* what, Dflash2Config cfg,
                             Dflash2TargetBindFacts facts,
                             Dflash2HeadWeightActuals w,
                             Dflash2HeadBufferActuals b, const char* needle) {
        Dflash2HeadProjectionPlan plan = sentinel();
        std::string e;
        if (dflash2_head_projection_validate(cfg, facts, opts, w, b, plan, e)) {
            std::fprintf(stderr, "FAIL %s: accepted, want rejection\n", what);
            ++g_failures;
            return;
        }
        if (e.find(needle) == std::string::npos) {
            std::fprintf(stderr, "FAIL %s: message \"%s\" lacks \"%s\"\n",
                         what, e.c_str(), needle);
            ++g_failures;
        }
        if (!same_sentinel(plan)) {
            std::fprintf(stderr, "FAIL %s: output plan mutated on rejection\n", what);
            ++g_failures;
        }
    };
    {
        Dflash2HeadWeightActuals w = bf16_weight(big);
        Dflash2HeadProjectionPlan plan = sentinel();
        std::string e;
        CHECK(dflash2_head_projection_validate(base_cfg, base_facts, opts, w,
                                               buffers, plan, e));
    }
    {
        Dflash2TargetBindFacts f = base_facts;
        f.head_kind = Dflash2HeadKind::FP8_B32;
        f.head_qtype = NcQuantType::FP8_B32;
        Dflash2HeadWeightActuals w;
        w.raw = storage;
        w.e8m0 = scales;
        w.rows = 262144;
        w.cols = 3072;
        w.qtype = NcQuantType::FP8_B32;
        Dflash2HeadProjectionPlan plan = sentinel();
        std::string e;
        CHECK(dflash2_head_projection_validate(base_cfg, f, opts, w, buffers,
                                               plan, e));
        CHECK(plan.head_kind == Dflash2HeadKind::FP8_B32);
        w.e8m0 = nullptr;
        expect_reject("FP8 missing scales", base_cfg, f, w, buffers, "scale");
        w.e8m0 = scales;
        w.raw = big + (14u << 20) + 8;
        expect_reject("FP8 misaligned storage", base_cfg, f, w, buffers,
                      "16-byte aligned");
        w.raw = nullptr;
        expect_reject("FP8 null storage", base_cfg, f, w, buffers, "storage");
    }
    {
        Dflash2TargetBindFacts f = base_facts;
        f.head_kind = Dflash2HeadKind::F16;
        f.head_qtype = NcQuantType::F16;
        Dflash2HeadWeightActuals w;
        w.raw = storage;
        w.rows = 262144;
        w.cols = 3072;
        w.qtype = NcQuantType::F16;
        Dflash2HeadProjectionPlan plan = sentinel();
        std::string e;
        CHECK(dflash2_head_projection_validate(base_cfg, f, opts, w, buffers,
                                               plan, e));
    }
    {
        Dflash2TargetBindFacts f = base_facts;
        f.head_kind = Dflash2HeadKind::F32;
        f.head_qtype = NcQuantType::F32;
        Dflash2HeadWeightActuals w;
        w.raw = storage;
        w.rows = 262144;
        w.cols = 3072;
        w.qtype = NcQuantType::F32;
        Dflash2HeadProjectionPlan plan = sentinel();
        std::string e;
        CHECK(dflash2_head_projection_validate(base_cfg, f, opts, w, buffers,
                                               plan, e));
    }
    {
        Dflash2TargetBindFacts f = base_facts;
        f.head_kind = Dflash2HeadKind::FP8_B32;
        Dflash2HeadWeightActuals w;
        w.raw = storage;
        w.e8m0 = scales;
        w.rows = 262144;
        w.cols = 3072;
        w.qtype = NcQuantType::BF16;
        w.is_fp8 = true;
        Dflash2HeadProjectionPlan plan = sentinel();
        std::string e;
        CHECK(dflash2_head_projection_validate(base_cfg, f, opts, w, buffers,
                                               plan, e));
        CHECK(plan.head_kind == Dflash2HeadKind::FP8_B32);
        CHECK(plan.head_qtype == NcQuantType::BF16);
    }
    {
        Dflash2TargetBindFacts f = base_facts;
        f.head_kind = Dflash2HeadKind::F16;
        f.head_qtype = NcQuantType::Q4_K;
        Dflash2HeadWeightActuals w;
        w.raw = storage;
        w.rows = 262144;
        w.cols = 3072;
        w.qtype = NcQuantType::Q4_K;
        expect_reject("planned/actual kind mismatch", base_cfg, f, w, buffers,
                      "kind");
    }
    {
        Dflash2TargetBindFacts f = base_facts;
        f.head_kind = Dflash2HeadKind::FP8_B32;
        f.head_qtype = NcQuantType::Q4_K;
        Dflash2HeadWeightActuals w;
        w.raw = storage;
        w.e8m0 = scales;
        w.rows = 262144;
        w.cols = 3072;
        w.qtype = NcQuantType::Q4_K;
        w.is_fp8 = true;
        expect_reject("FP8 plan K-quant actual is_fp8", base_cfg, f, w, buffers,
                      "is_fp8");
    }
    {
        Dflash2TargetBindFacts f = base_facts;
        f.head_kind = Dflash2HeadKind::FP8_B32;
        f.head_qtype = NcQuantType::F16;
        Dflash2HeadWeightActuals w;
        w.raw = storage;
        w.e8m0 = scales;
        w.rows = 262144;
        w.cols = 3072;
        w.qtype = NcQuantType::F16;
        w.is_fp8 = true;
        expect_reject("FP8 plan F16 actual is_fp8", base_cfg, f, w, buffers,
                      "is_fp8");
    }
    {
        Dflash2TargetBindFacts f = base_facts;
        f.head_kind = Dflash2HeadKind::FP8_B32;
        f.head_qtype = NcQuantType::F32;
        Dflash2HeadWeightActuals w;
        w.raw = storage;
        w.e8m0 = scales;
        w.rows = 262144;
        w.cols = 3072;
        w.qtype = NcQuantType::F32;
        w.is_fp8 = true;
        expect_reject("FP8 plan F32 actual is_fp8", base_cfg, f, w, buffers,
                      "is_fp8");
    }
    {
        Dflash2HeadWeightActuals w = bf16_weight(big);
        w.is_fp8 = true;
        expect_reject("BF16 is_fp8 set", base_cfg, base_facts, w, buffers,
                      "kind");
        w = bf16_weight(big);
        w.bf16 = nullptr;
        expect_reject("BF16 null storage", base_cfg, base_facts, w, buffers,
                      "storage");
        w = bf16_weight(big);
        w.bf16 = big + (14u << 20) + 8;
        expect_reject("BF16 misaligned storage", base_cfg, base_facts, w,
                      buffers, "16-byte aligned");
        w = bf16_weight(big);
        w.rows = 262143;
        expect_reject("weight row mismatch", base_cfg, base_facts, w, buffers,
                      "dimensions");
        w = bf16_weight(big);
        w.cols = 3064;
        expect_reject("weight col mismatch", base_cfg, base_facts, w, buffers,
                      "dimensions");
        w = bf16_weight(big);
        w.qtype = NcQuantType::F32;
        expect_reject("weight qtype mismatch", base_cfg, base_facts, w, buffers,
                      "qtype");
    }
    std::puts("[PASS 2/7] actual head kind/qtype/storage/dimensions validation accepts consistent combinations and rejects mismatches.");
}

void test_buffers_capacities_and_plan_fail_closed(uint8_t* big) {
    const Dflash2Config cfg = published_config();
    const Dflash2TargetBindFacts facts = bf16_facts();
    const Dflash2HeadPlanOptions opts = valid_opts();
    const Dflash2HeadWeightActuals weight = bf16_weight(big);
    const Dflash2HeadBufferActuals base_buffers = default_buffers(big);
    auto expect_reject = [&](const char* what, Dflash2Config c,
                             Dflash2TargetBindFacts f, Dflash2HeadPlanOptions o,
                             Dflash2HeadWeightActuals w,
                             Dflash2HeadBufferActuals b, const char* needle) {
        Dflash2HeadProjectionPlan plan = sentinel();
        std::string e;
        if (dflash2_head_projection_validate(c, f, o, w, b, plan, e)) {
            std::fprintf(stderr, "FAIL %s: accepted, want rejection\n", what);
            ++g_failures;
            return;
        }
        if (e.find(needle) == std::string::npos) {
            std::fprintf(stderr, "FAIL %s: message \"%s\" lacks \"%s\"\n",
                         what, e.c_str(), needle);
            ++g_failures;
        }
        if (!same_sentinel(plan)) {
            std::fprintf(stderr, "FAIL %s: output plan mutated on rejection\n", what);
            ++g_failures;
        }
    };
    auto b = base_buffers;
    b.activation = nullptr;
    expect_reject("null activation", cfg, facts, opts, weight, b, "activation");
    b = base_buffers;
    b.logits = nullptr;
    expect_reject("null logits", cfg, facts, opts, weight, b, "logits");
    b = base_buffers;
    b.activation = big + 8;
    expect_reject("misaligned activation base", cfg, facts, opts, weight, b,
                  "activation base");
    b = base_buffers;
    b.logits = big + (1u << 20) + 8;
    expect_reject("misaligned logits base", cfg, facts, opts, weight, b,
                  "logits base");
    b = base_buffers;
    b.activation_bytes = kActBytes - 1;
    expect_reject("activation capacity short", cfg, facts, opts, weight, b,
                  "activation capacity");
    b = base_buffers;
    b.logits_bytes = kLogBytes - 1;
    expect_reject("logits capacity short", cfg, facts, opts, weight, b,
                  "logits capacity");
    {
        Dflash2HeadPlanOptions o = opts;
        o.rows = 14;
        expect_reject("rows 14", cfg, facts, o, weight, base_buffers, "15 rows");
        o.rows = 16;
        expect_reject("rows 16", cfg, facts, o, weight, base_buffers, "15 rows");
    }
    {
        Dflash2HeadPlanOptions o = opts;
        o.input_present = false;
        expect_reject("input present flag false", cfg, facts, o, weight,
                      base_buffers, "input activation");
    }
    {
        Dflash2TargetBindFacts f = facts;
        f.head_storage_aligned = false;
        expect_reject("head contract fail", cfg, f, opts, weight, base_buffers,
                      "16-byte aligned");
    }
    std::puts("[PASS 3/7] actual null/misaligned pointers and short capacities reject without mutating the plan.");
}

void test_effective_chunk_and_per_row_alignment(uint8_t* big) {
    {
        Dflash2Config cfg = published_config();
        cfg.vocab_size = 262148;
        Dflash2TargetBindFacts facts = bf16_facts();
        facts.vocab_size = 262148;
        facts.head_rows = 262148;
        Dflash2HeadPlanOptions opts = valid_opts();
        Dflash2HeadWeightActuals w = bf16_weight(big);
        w.rows = 262148;
        Dflash2HeadBufferActuals b = default_buffers(big);
        b.logits_bytes = 15ULL * 262148ULL * 2ULL;
        Dflash2HeadProjectionPlan plan_check;
        std::string e;
        CHECK(dflash2_head_projection_plan(cfg, facts, opts, plan_check, e));
        CHECK(plan_check.chunks == 3);
        Dflash2HeadProjectionPlan plan = sentinel();
        CHECK(!dflash2_head_projection_validate(cfg, facts, opts, w, b, plan, e));
        CHECK(e.find("output chunk 0 row 1") != std::string::npos);
        CHECK(e.find("16-byte aligned") != std::string::npos);
        CHECK(same_sentinel(plan));
    }
    {
        Dflash2Config cfg = published_config();
        cfg.hidden_size = 4;
        Dflash2TargetBindFacts facts = bf16_facts();
        facts.hidden_size = 4;
        facts.head_cols = 4;
        facts.head_kind = Dflash2HeadKind::F32;
        facts.head_qtype = NcQuantType::F32;
        Dflash2HeadPlanOptions opts = valid_opts();
        opts.input_base_element_offset = 4;
        Dflash2HeadWeightActuals w;
        w.raw = big + (14u << 20);
        w.rows = 262144;
        w.cols = 4;
        w.qtype = NcQuantType::F32;
        Dflash2HeadBufferActuals b = default_buffers(big);
        b.activation_bytes = 136ULL;
        Dflash2HeadProjectionPlan plan_check;
        std::string e;
        CHECK(dflash2_head_projection_plan(cfg, facts, opts, plan_check, e));
        Dflash2HeadProjectionPlan plan = sentinel();
        CHECK(!dflash2_head_projection_validate(cfg, facts, opts, w, b, plan, e));
        CHECK(e.find("input chunk 0 row 1") != std::string::npos);
        CHECK(e.find("16-byte aligned") != std::string::npos);
        CHECK(same_sentinel(plan));
    }
    std::puts("[PASS 4/7] chunk-aligned plans with misaligned inner rows are rejected by actual row checks.");
}

void test_scratch_validation(uint8_t* big) {
    const Dflash2Config cfg = published_config();
    Dflash2TargetBindFacts facts = bf16_facts();
    facts.head_kind = Dflash2HeadKind::KQuant;
    facts.head_qtype = NcQuantType::Q4_K;
    facts.head_act_scratch_present = true;
    facts.head_act_scratch_aligned = true;
    facts.head_act_scratch_bytes = 23040ULL;
    Dflash2HeadPlanOptions opts = valid_opts();
    Dflash2HeadWeightActuals w;
    w.raw = big + (14u << 20);
    w.rows = 262144;
    w.cols = 3072;
    w.qtype = NcQuantType::Q4_K;
    Dflash2HeadBufferActuals b = default_buffers(big);
    b.activation_scratch = big + (12u << 20);
    b.activation_scratch_bytes = 23040ULL;
    auto expect_scratch_reject = [&](const char* what, uint8_t* scratch,
                                     uint64_t bytes, const char* needle) {
        Dflash2HeadBufferActuals bad = b;
        bad.activation_scratch = scratch;
        bad.activation_scratch_bytes = bytes;
        Dflash2HeadProjectionPlan plan = sentinel();
        std::string e;
        if (dflash2_head_projection_validate(cfg, facts, opts, w, bad, plan, e)) {
            std::fprintf(stderr, "FAIL %s: accepted, want rejection\n", what);
            ++g_failures;
            return;
        }
        if (e.find(needle) == std::string::npos) {
            std::fprintf(stderr, "FAIL %s: message \"%s\" lacks \"%s\"\n",
                         what, e.c_str(), needle);
            ++g_failures;
        }
        if (!same_sentinel(plan)) {
            std::fprintf(stderr, "FAIL %s: output plan mutated on rejection\n", what);
            ++g_failures;
        }
    };
    {
        Dflash2HeadProjectionPlan plan = sentinel();
        std::string e;
        CHECK(dflash2_head_projection_validate(cfg, facts, opts, w, b, plan, e));
        CHECK(plan.activation_scratch_bytes == 23040ULL);
    }
    expect_scratch_reject("null scratch", nullptr, 23040ULL, "scratch pointer");
    expect_scratch_reject("misaligned scratch", big + (12u << 20) + 8,
                          23040ULL, "16-byte aligned");
    expect_scratch_reject("short scratch", b.activation_scratch, 23039ULL,
                          "scratch capacity");
    std::puts("[PASS 5/7] K-quant activation scratch presence/alignment/capacity validated; exact acceptance.");
}

void test_non_kquant_scratch_unused(uint8_t* big) {
    const Dflash2Config cfg = published_config();
    const Dflash2TargetBindFacts facts = bf16_facts();
    const Dflash2HeadPlanOptions opts = valid_opts();
    const Dflash2HeadWeightActuals w = bf16_weight(big);
    Dflash2HeadBufferActuals b = default_buffers(big);
    b.activation_scratch = nullptr;
    b.activation_scratch_bytes = 0;
    Dflash2HeadProjectionPlan plan = sentinel();
    std::string e;
    CHECK(dflash2_head_projection_validate(cfg, facts, opts, w, b, plan, e));
    CHECK(plan.activation_scratch_bytes == 0ULL);
    std::puts("[PASS 6/7] non-K-quant validation accepts absent activation scratch.");
}

Dflash2Config overlap_config() {
    Dflash2Config c = published_config();
    c.hidden_size = 256;
    c.vocab_size = 128;
    return c;
}

Dflash2TargetBindFacts overlap_facts(Dflash2HeadKind kind, NcQuantType qt) {
    Dflash2TargetBindFacts f = bf16_facts();
    f.hidden_size = 256;
    f.vocab_size = 128;
    f.head_rows = 128;
    f.head_cols = 256;
    f.head_kind = kind;
    f.head_qtype = qt;
    if (kind == Dflash2HeadKind::KQuant) {
        f.head_act_scratch_present = true;
        f.head_act_scratch_aligned = true;
        f.head_act_scratch_bytes = 1920ULL;
    }
    return f;
}

Dflash2HeadWeightActuals overlap_weight(Dflash2HeadKind kind, NcQuantType qt,
                                        uint8_t* storage, uint8_t* scales) {
    Dflash2HeadWeightActuals w;
    w.rows = 128;
    w.cols = 256;
    w.qtype = qt;
    if (kind == Dflash2HeadKind::BF16) {
        w.bf16 = storage;
        return w;
    }
    w.raw = storage;
    if (kind == Dflash2HeadKind::FP8_B32) w.e8m0 = scales;
    return w;
}

Dflash2HeadBufferActuals overlap_buffers(uint8_t* big, uint8_t* logits,
                                         uint8_t* scratch) {
    Dflash2HeadBufferActuals b;
    b.activation = big;
    b.activation_bytes = 16ULL * 256ULL * 2ULL;
    b.logits = logits;
    b.logits_bytes = 15ULL * 128ULL * 2ULL;
    b.activation_scratch = scratch;
    b.activation_scratch_bytes = scratch != nullptr ? 1920ULL : 0ULL;
    return b;
}

void test_overlap_validation(uint8_t* big) {
    const Dflash2Config cfg = overlap_config();
    const Dflash2HeadPlanOptions opts = valid_opts();
    auto expect_overlap = [&](const char* what, Dflash2HeadKind kind,
                              NcQuantType qt, uint8_t* storage, uint8_t* scales,
                              uint8_t* logits, uint8_t* scratch,
                              const char* needle) {
        Dflash2TargetBindFacts f = overlap_facts(kind, qt);
        Dflash2HeadWeightActuals w = overlap_weight(kind, qt, storage, scales);
        Dflash2HeadBufferActuals b = overlap_buffers(big, logits, scratch);
        Dflash2HeadProjectionPlan plan = sentinel();
        std::string e;
        if (dflash2_head_projection_validate(cfg, f, opts, w, b, plan, e)) {
            std::fprintf(stderr, "FAIL %s: accepted, want overlap rejection\n", what);
            ++g_failures;
            return;
        }
        if (e.find(needle) == std::string::npos) {
            std::fprintf(stderr, "FAIL %s: message \"%s\" lacks \"%s\"\n",
                         what, e.c_str(), needle);
            ++g_failures;
        }
        if (!same_sentinel(plan)) {
            std::fprintf(stderr, "FAIL %s: output plan mutated on rejection\n", what);
            ++g_failures;
        }
    };
    auto expect_accept = [&](const char* what, Dflash2HeadKind kind,
                             NcQuantType qt, uint8_t* storage, uint8_t* scales,
                             uint8_t* logits, uint8_t* scratch) {
        Dflash2TargetBindFacts f = overlap_facts(kind, qt);
        Dflash2HeadWeightActuals w = overlap_weight(kind, qt, storage, scales);
        Dflash2HeadBufferActuals b = overlap_buffers(big, logits, scratch);
        Dflash2HeadProjectionPlan plan = sentinel();
        std::string e;
        if (!dflash2_head_projection_validate(cfg, f, opts, w, b, plan, e)) {
            std::fprintf(stderr, "FAIL %s: rejected: %s\n", what, e.c_str());
            ++g_failures;
        }
    };
    uint8_t* const logits_default = big + (16u << 10);
    uint8_t* const scratch_default = big + (32u << 10);
    uint8_t* const storage_default = big + (64u << 10);
    uint8_t* const scales_default = big + (192u << 10);
    expect_accept("disjoint BF16 ranges", Dflash2HeadKind::BF16,
                  NcQuantType::BF16, storage_default, nullptr, logits_default,
                  scratch_default);
    expect_overlap("activation/logits overlap", Dflash2HeadKind::BF16,
                   NcQuantType::BF16, storage_default, nullptr, big + 8176,
                   scratch_default, "activation and logits ranges overlap");
    expect_overlap("activation/head storage overlap", Dflash2HeadKind::BF16,
                   NcQuantType::BF16, big + 1024, nullptr,
                   big + (200u << 10), scratch_default,
                   "activation and head storage ranges overlap");
    expect_overlap("logits/head storage overlap", Dflash2HeadKind::BF16,
                   NcQuantType::BF16, logits_default + 1024, nullptr,
                   logits_default, scratch_default,
                   "logits and head storage ranges overlap");
    expect_accept("disjoint K-quant ranges", Dflash2HeadKind::KQuant,
                  NcQuantType::Q4_K, storage_default, nullptr, logits_default,
                  scratch_default);
    expect_overlap("activation/scratch overlap", Dflash2HeadKind::KQuant,
                   NcQuantType::Q4_K, storage_default, nullptr, logits_default,
                   big + 8176,
                   "activation and K-quant activation scratch ranges overlap");
    expect_overlap("logits/scratch overlap", Dflash2HeadKind::KQuant,
                   NcQuantType::Q4_K, storage_default, nullptr, logits_default,
                   logits_default + 512,
                   "logits and K-quant activation scratch ranges overlap");
    expect_overlap("scratch/head storage overlap", Dflash2HeadKind::KQuant,
                   NcQuantType::Q4_K, storage_default, nullptr, logits_default,
                   storage_default + 512,
                   "K-quant activation scratch and head storage ranges overlap");
    expect_accept("disjoint FP8 ranges", Dflash2HeadKind::FP8_B32,
                  NcQuantType::FP8_B32, storage_default, scales_default,
                  logits_default, scratch_default);
    expect_overlap("activation/FP8 scales overlap", Dflash2HeadKind::FP8_B32,
                   NcQuantType::FP8_B32, storage_default, big + 1024,
                   logits_default, scratch_default,
                   "activation and FP8 head scales ranges overlap");
    expect_overlap("logits/FP8 scales overlap", Dflash2HeadKind::FP8_B32,
                   NcQuantType::FP8_B32, storage_default,
                   logits_default + 512, logits_default, scratch_default,
                   "logits and FP8 head scales ranges overlap");
    expect_overlap("head storage/FP8 scales overlap", Dflash2HeadKind::FP8_B32,
                   NcQuantType::FP8_B32, storage_default,
                   storage_default + 512, logits_default, scratch_default,
                   "head storage and FP8 head scales ranges overlap");
    expect_accept("adjacent accessed ranges", Dflash2HeadKind::BF16,
                  NcQuantType::BF16, big + 12032, nullptr, big + 8192,
                  scratch_default);
    std::puts("[PASS 7/7] accessed ranges for activation/logits/scratch/head storage/FP8 scales are checked pairwise; adjacency accepted.");
}

} // namespace

int main() {
    void* raw = std::aligned_alloc(16, kBigBytes);
    if (raw == nullptr) {
        std::fprintf(stderr, "FAIL: aligned_alloc failed\n");
        return 1;
    }
    uint8_t* big = static_cast<uint8_t*>(raw);
    std::memset(big, 0xA5, kBigBytes);
    test_full_head_plan_and_bf16_binding(big);
    test_weight_actuals(big);
    test_buffers_capacities_and_plan_fail_closed(big);
    test_effective_chunk_and_per_row_alignment(big);
    test_scratch_validation(big);
    test_non_kquant_scratch_unused(big);
    test_overlap_validation(big);
    std::free(raw);
    if (g_failures != 0) {
        std::fprintf(stderr, "FAILED: %d check(s)\n", g_failures);
        return 1;
    }
    return 0;
}
