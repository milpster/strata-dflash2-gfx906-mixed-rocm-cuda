// engine/tests/nemochonk/test_dflash2_head_plan.cpp
//
// Host-only (CUDA-free) checks for the DFlash2 chunked head projection plan
// (engine/include/strata/nemochonk/nc_dflash2_head_plan.hpp).
// =============================================================================

#include "strata/nemochonk/nc_dflash2_head_plan.hpp"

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
    p.input_elements = 19;
    p.output_elements = 21;
    p.input_bytes = 23;
    p.output_bytes = 25;
    p.activation_scratch_bytes = 27;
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
        p.input_elements != s.input_elements || p.output_elements != s.output_elements ||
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

void test_fifteen_rows_6_6_3_and_row1_offset() {
    const Dflash2Config cfg = published_config();
    const Dflash2TargetBindFacts facts = bf16_facts();
    const Dflash2HeadPlanOptions opts = valid_opts();
    Dflash2HeadProjectionPlan plan;
    std::string err;
    CHECK(dflash2_head_projection_plan(cfg, facts, opts, plan, err));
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
    const uint64_t want_input_row[3] = {1ULL, 7ULL, 13ULL};
    const uint64_t want_output_row[3] = {0ULL, 6ULL, 12ULL};
    const uint64_t want_input_elem[3] = {3072ULL, 21504ULL, 39936ULL};
    const uint64_t want_input_byte[3] = {6144ULL, 43008ULL, 79872ULL};
    const uint64_t want_output_elem[3] = {0ULL, 1572864ULL, 3145728ULL};
    const uint64_t want_output_byte[3] = {0ULL, 3145728ULL, 6291456ULL};
    for (int i = 0; i < 3; ++i) {
        CHECK(plan.chunk[i].rows == want_rows[i]);
        CHECK(plan.chunk[i].input_row == want_input_row[i]);
        CHECK(plan.chunk[i].output_row == want_output_row[i]);
        CHECK(plan.chunk[i].input_element_offset == want_input_elem[i]);
        CHECK(plan.chunk[i].input_byte_offset == want_input_byte[i]);
        CHECK(plan.chunk[i].output_element_offset == want_output_elem[i]);
        CHECK(plan.chunk[i].output_byte_offset == want_output_byte[i]);
    }
    CHECK(plan.input_elements == 46080ULL);
    CHECK(plan.input_bytes == 92160ULL);
    CHECK(plan.output_elements == 3932160ULL);
    CHECK(plan.output_bytes == 7864320ULL);
    CHECK(plan.input_end_element_offset == 49152ULL);
    CHECK(plan.input_end_byte_offset == 98304ULL);
    CHECK(plan.output_end_element_offset == 3932160ULL);
    CHECK(plan.output_end_byte_offset == 7864320ULL);

    // Pinned TensorFold x_draft = self.x.view(h * 2): row 1 starts at byte 3072 * 2.
    CHECK(plan.chunk[0].input_byte_offset == 3072ULL * 2ULL);
    CHECK(plan.chunk[0].input_row == 1ULL);
    CHECK(plan.chunk[0].output_row == 0ULL);

    std::puts("[PASS 1/6] 15 rows split into 6+6+3 with pinned row-1 input and row-0 logits offsets.");
}

void test_other_row_counts() {
    const Dflash2Config cfg = published_config();
    const Dflash2TargetBindFacts facts = bf16_facts();
    const int want_chunks[16] = {0, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 3, 3, 3};
    const int want_seq[16][3] = {
        {0, 0, 0}, {1, 0, 0}, {2, 0, 0}, {3, 0, 0}, {4, 0, 0}, {5, 0, 0},
        {6, 0, 0}, {6, 1, 0}, {6, 2, 0}, {6, 3, 0}, {6, 4, 0}, {6, 5, 0},
        {6, 6, 0}, {6, 6, 1}, {6, 6, 2}, {6, 6, 3},
    };
    for (int rows = 1; rows <= 15; ++rows) {
        Dflash2HeadPlanOptions opts = valid_opts();
        opts.rows = rows;
        Dflash2HeadProjectionPlan plan;
        std::string err;
        CHECK(dflash2_head_projection_plan(cfg, facts, opts, plan, err));
        CHECK(plan.projected_rows == rows);
        CHECK(plan.chunks == want_chunks[rows]);
        int covered = 0;
        for (int i = 0; i < want_chunks[rows]; ++i) {
            CHECK(plan.chunk[i].rows == want_seq[rows][i]);
            CHECK(plan.chunk[i].rows >= 1);
            CHECK(plan.chunk[i].rows <= 6);
            CHECK(plan.chunk[i].input_row == 1ULL + (uint64_t)covered);
            CHECK(plan.chunk[i].output_row == (uint64_t)covered);
            CHECK(plan.chunk[i].input_element_offset == (1ULL + (uint64_t)covered) * 3072ULL);
            CHECK(plan.chunk[i].output_element_offset == (uint64_t)covered * 262144ULL);
            CHECK(plan.chunk[i].input_byte_offset == plan.chunk[i].input_element_offset * 2ULL);
            CHECK(plan.chunk[i].output_byte_offset == plan.chunk[i].output_element_offset * 2ULL);
            covered += plan.chunk[i].rows;
        }
        CHECK(covered == rows);
        CHECK(plan.input_elements == (uint64_t)rows * 3072ULL);
        CHECK(plan.output_elements == (uint64_t)rows * 262144ULL);
    }
    std::puts("[PASS 2/6] every row count 1..15 is contiguous, covers all rows, and chunks at <= 6.");
}

void test_head_kinds_and_scratch() {
    const Dflash2Config cfg = published_config();
    const Dflash2HeadPlanOptions opts = valid_opts();
    std::string err;

    {
        auto f = bf16_facts();
        Dflash2HeadProjectionPlan plan;
        CHECK(dflash2_head_projection_plan(cfg, f, opts, plan, err));
        f.head_kind = Dflash2HeadKind::FP8_B32;
        f.head_qtype = NcQuantType::FP8_B32;
        CHECK(dflash2_head_projection_plan(cfg, f, opts, plan, err));
        CHECK(plan.head_kind == Dflash2HeadKind::FP8_B32);
        CHECK(plan.activation_scratch_bytes == 0ULL);
        f.head_kind = Dflash2HeadKind::F16;
        f.head_qtype = NcQuantType::F16;
        CHECK(dflash2_head_projection_plan(cfg, f, opts, plan, err));
        f.head_kind = Dflash2HeadKind::F32;
        f.head_qtype = NcQuantType::F32;
        CHECK(dflash2_head_projection_plan(cfg, f, opts, plan, err));
        f.head_kind = Dflash2HeadKind::Unknown;
        CHECK(!dflash2_head_projection_plan(cfg, f, opts, plan, err));
        CHECK(err.find("head plan:") == std::string::npos);
    }
    {
        auto f = bf16_facts();
        f.head_kind = Dflash2HeadKind::KQuant;
        f.head_qtype = NcQuantType::Q4_K;
        Dflash2HeadProjectionPlan plan;
        CHECK(!dflash2_head_projection_plan(cfg, f, opts, plan, err));
        CHECK(err.find("activation scratch") != std::string::npos);
        f.head_act_scratch_present = true;
        f.head_act_scratch_aligned = true;
        f.head_act_scratch_bytes = 23039ULL;
        CHECK(!dflash2_head_projection_plan(cfg, f, opts, plan, err));
        CHECK(err.find("23040") != std::string::npos);
        f.head_act_scratch_bytes = 23040ULL;
        CHECK(dflash2_head_projection_plan(cfg, f, opts, plan, err));
        CHECK(plan.head_kind == Dflash2HeadKind::KQuant);
        CHECK(plan.head_qtype == NcQuantType::Q4_K);
        CHECK(plan.activation_scratch_bytes == 23040ULL);
        CHECK(plan.chunks == 3);
        f.head_act_scratch_aligned = false;
        CHECK(!dflash2_head_projection_plan(cfg, f, opts, plan, err));
        CHECK(err.find("16-byte-aligned activation scratch") != std::string::npos);
    }
    {
        auto f = bf16_facts();
        f.head_storage_aligned = false;
        Dflash2HeadProjectionPlan plan;
        CHECK(!dflash2_head_projection_plan(cfg, f, opts, plan, err));
        CHECK(err.find("16-byte aligned") != std::string::npos);
    }
    {
        Dflash2Config bad = cfg;
        bad.hidden_size = 30;
        auto f = bf16_facts();
        f.head_cols = 30;
        Dflash2HeadProjectionPlan plan;
        CHECK(!dflash2_head_projection_plan(bad, f, opts, plan, err));
        CHECK(err.find("BF16 head") != std::string::npos);
        f.head_kind = Dflash2HeadKind::FP8_B32;
        CHECK(!dflash2_head_projection_plan(bad, f, opts, plan, err));
        f.head_kind = Dflash2HeadKind::F16;
        CHECK(!dflash2_head_projection_plan(bad, f, opts, plan, err));
        f.head_kind = Dflash2HeadKind::F32;
        CHECK(!dflash2_head_projection_plan(bad, f, opts, plan, err));
    }
    std::puts("[PASS 3/6] head kinds and K-quant activation scratch validation reuse the weights contract.");
}

void test_options_capacity_and_fail_closed() {
    const Dflash2Config cfg = published_config();
    const Dflash2TargetBindFacts facts = bf16_facts();
    const Dflash2HeadPlanOptions base = valid_opts();
    std::string err;

    auto expect_reject = [&](const char* what, Dflash2Config c, Dflash2TargetBindFacts f,
                             Dflash2HeadPlanOptions o, const char* needle) {
        Dflash2HeadProjectionPlan plan = sentinel();
        std::string e;
        if (dflash2_head_projection_plan(c, f, o, plan, e)) {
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
        Dflash2HeadPlanOptions o = base;
        o.rows = 0;
        expect_reject("rows 0", cfg, facts, o, "rows must be in 1..15");
        o.rows = -1;
        expect_reject("rows negative", cfg, facts, o, "rows must be in 1..15");
        o.rows = 16;
        expect_reject("rows 16", cfg, facts, o, "rows must be in 1..15");
    }
    {
        Dflash2HeadPlanOptions o = base;
        o.input_present = false;
        expect_reject("input absent", cfg, facts, o, "input activation");
        o = base;
        o.input_aligned = false;
        expect_reject("input alignment", cfg, facts, o, "16-byte aligned");
        o = base;
        o.output_present = false;
        expect_reject("output absent", cfg, facts, o, "output logits");
        o = base;
        o.output_aligned = false;
        expect_reject("output alignment", cfg, facts, o, "16-byte aligned");
    }
    {
        Dflash2HeadPlanOptions o = base;
        o.input_row_capacity = 15;
        expect_reject("input capacity", cfg, facts, o, "input row capacity");
        o.input_row_capacity = 16;
        Dflash2HeadProjectionPlan plan = sentinel();
        CHECK(dflash2_head_projection_plan(cfg, facts, o, plan, err));
        o = base;
        o.output_row_capacity = 14;
        expect_reject("output capacity", cfg, facts, o, "output row capacity");
        o.output_row_capacity = 15;
        CHECK(dflash2_head_projection_plan(cfg, facts, o, plan, err));
    }
    {
        Dflash2HeadPlanOptions o = base;
        o.rows = 12;
        o.input_row_capacity = 13;
        o.input_base_element_offset = 16ULL * 3072ULL;
        o.output_base_element_offset = 15ULL * 262144ULL;
        Dflash2HeadProjectionPlan plan = sentinel();
        CHECK(dflash2_head_projection_plan(cfg, facts, o, plan, err));
        CHECK(plan.input_base_element_offset == 16ULL * 3072ULL);
        CHECK(plan.output_base_element_offset == 15ULL * 262144ULL);
        CHECK(plan.chunk[0].input_element_offset == 17ULL * 3072ULL);
        CHECK(plan.chunk[0].output_element_offset == 15ULL * 262144ULL);
        CHECK(plan.chunk[0].input_byte_offset == 17ULL * 3072ULL * 2ULL);
        CHECK(plan.chunk[1].input_row == 7ULL);
        CHECK(plan.chunk[1].input_element_offset == 23ULL * 3072ULL);
        CHECK(plan.input_end_element_offset == 29ULL * 3072ULL);
        CHECK(plan.output_end_element_offset == 27ULL * 262144ULL);
    }
    {
        auto f = facts;
        f.head_rows = 262143;
        expect_reject("head rows mismatch", cfg, f, base, "head dimensions");
    }
    std::puts("[PASS 4/6] invalid rows, buffers, base-pointer alignment, capacity and head failures preserve output.");
}

void test_effective_chunk_alignment() {
    const Dflash2Config cfg = published_config();
    const Dflash2TargetBindFacts facts = bf16_facts();
    const Dflash2HeadPlanOptions base = valid_opts();
    std::string err;

    auto expect_align_reject = [&](const char* what, Dflash2Config c,
                                   Dflash2TargetBindFacts f,
                                   Dflash2HeadPlanOptions o, const char* needle) {
        Dflash2HeadProjectionPlan plan = sentinel();
        std::string e;
        if (dflash2_head_projection_plan(c, f, o, plan, e)) {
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
        Dflash2HeadPlanOptions o = base;
        o.input_base_element_offset = 8ULL;
        o.output_base_element_offset = 8ULL;
        Dflash2HeadProjectionPlan plan = sentinel();
        CHECK(dflash2_head_projection_plan(cfg, facts, o, plan, err));
        CHECK(plan.input_base_element_offset == 8ULL);
        CHECK(plan.output_base_element_offset == 8ULL);
        CHECK(plan.chunk[0].input_byte_offset == (8ULL + 3072ULL) * 2ULL);
        CHECK(plan.chunk[0].output_byte_offset == 8ULL * 2ULL);
        CHECK(plan.chunk[1].input_byte_offset == (8ULL + 21504ULL) * 2ULL);
        CHECK(plan.chunk[1].output_byte_offset == (8ULL + 1572864ULL) * 2ULL);
        for (int i = 0; i < plan.chunks; ++i) {
            CHECK(plan.chunk[i].input_byte_offset % 16ULL == 0ULL);
            CHECK(plan.chunk[i].output_byte_offset % 16ULL == 0ULL);
        }
    }
    {
        Dflash2HeadPlanOptions o = base;
        o.input_base_element_offset = 1ULL;
        expect_align_reject("input base misalignment", cfg, facts, o,
                            "input chunk 0 effective pointer offset 6146 is not 16-byte aligned");
    }
    {
        Dflash2HeadPlanOptions o = base;
        o.output_base_element_offset = 5ULL;
        expect_align_reject("output base misalignment", cfg, facts, o,
                            "output chunk 0 effective pointer offset 10 is not 16-byte aligned");
    }
    {
        Dflash2Config odd = cfg;
        odd.vocab_size = 257;
        auto f = facts;
        f.vocab_size = 257;
        f.head_rows = 257;
        Dflash2HeadPlanOptions o = base;
        expect_align_reject("later output chunk misalignment", odd, f, o,
                            "output chunk 1 effective pointer offset 3084 is not 16-byte aligned");
    }
    std::puts("[PASS 5/6] effective input/output chunk pointer offsets reject nonzero base misalignment.");
}

void test_overflow() {
    const Dflash2Config cfg = published_config();
    const Dflash2TargetBindFacts facts = bf16_facts();
    const Dflash2HeadPlanOptions base = valid_opts();
    std::string err;

    auto expect_overflow = [&](const char* what, Dflash2HeadPlanOptions o) {
        Dflash2HeadProjectionPlan plan = sentinel();
        std::string e;
        if (dflash2_head_projection_plan(cfg, facts, o, plan, e)) {
            std::fprintf(stderr, "FAIL %s: accepted, want overflow rejection\n", what);
            ++g_failures;
            return;
        }
        if (e.find("overflow") == std::string::npos) {
            std::fprintf(stderr, "FAIL %s: message \"%s\" lacks overflow\n", what, e.c_str());
            ++g_failures;
        }
        if (!same_sentinel(plan)) {
            std::fprintf(stderr, "FAIL %s: output plan mutated on overflow\n", what);
            ++g_failures;
        }
    };
    {
        Dflash2HeadPlanOptions o = base;
        o.input_base_element_offset = UINT64_MAX;
        expect_overflow("input end element overflow", o);
    }
    {
        Dflash2HeadPlanOptions o = base;
        o.output_base_element_offset = UINT64_MAX;
        expect_overflow("output end element overflow", o);
    }
    {
        Dflash2HeadPlanOptions o = base;
        o.rows = 1;
        o.input_base_element_offset = (1ULL << 63);
        expect_overflow("input end byte overflow (high base)", o);
    }
    {
        Dflash2HeadPlanOptions o = base;
        o.rows = 1;
        o.input_base_element_offset = 0ULL;
        o.output_base_element_offset = (1ULL << 63);
        expect_overflow("output end byte overflow (high base)", o);
    }
    {
        Dflash2HeadPlanOptions o = base;
        o.rows = 1;
        o.input_base_element_offset = UINT64_MAX / 2ULL;
        o.output_base_element_offset = 0ULL;
        o.input_row_capacity = 16;
        expect_overflow("input end byte overflow", o);
    }
    std::puts("[PASS 6/6] element and byte offsets reject overflow and preserve output.");
}

} // namespace

int main() {
    test_fifteen_rows_6_6_3_and_row1_offset();
    test_other_row_counts();
    test_head_kinds_and_scratch();
    test_options_capacity_and_fail_closed();
    test_effective_chunk_alignment();
    test_overflow();
    if (g_failures != 0) {
        std::fprintf(stderr, "FAILED: %d check(s)\n", g_failures);
        return 1;
    }
    return 0;
}
