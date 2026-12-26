// engine/tests/nemochonk/test_dflash2_hproj_plan.cpp
//
// Host-only (CUDA-free) checks for the DFlash2 selector hidden projection
// validation/plan (engine/include/strata/nemochonk/nc_dflash2_hproj_plan.hpp).
// =============================================================================

#include "strata/nemochonk/nc_dflash2_hproj_plan.hpp"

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

constexpr uintptr_t kInputBase = 0x1000000000ULL;
constexpr uintptr_t kOutputBase = 0x1000200000ULL;
constexpr uintptr_t kSlabBase = 0x2000000000ULL;
constexpr uint64_t kSlabBytes = 0x20000000ULL;
constexpr uint64_t kWeightPlanOffset = 94371840ULL;
constexpr uint64_t kWeightBytes = 1572864ULL;
constexpr uint64_t kInputRequiredBytes = 98304ULL;
constexpr uint64_t kOutputRequiredBytes = 7680ULL;

uint8_t* fake_ptr(uintptr_t p) {
    return reinterpret_cast<uint8_t*>(p);
}

const void* fake_cptr(uintptr_t p) {
    return reinterpret_cast<const void*>(p);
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

Dflash2HprojWeightActuals valid_weight() {
    Dflash2HprojWeightActuals w;
    w.slab = fake_cptr(kSlabBase);
    w.slab_bytes = kSlabBytes;
    w.bf16 = fake_cptr(kSlabBase + kWeightPlanOffset);
    w.rows = 256;
    w.cols = 3072;
    w.qtype = NcQuantType::BF16;
    w.is_fp8 = false;
    return w;
}

Dflash2HprojBufferActuals valid_buffers() {
    Dflash2HprojBufferActuals b;
    b.input = fake_cptr(kInputBase);
    b.input_bytes = kInputRequiredBytes;
    b.output = fake_ptr(kOutputBase);
    b.output_bytes = kOutputRequiredBytes;
    b.scratch = nullptr;
    b.scratch_elems = 0;
    return b;
}

Dflash2HprojPlan sentinel() {
    Dflash2HprojPlan p;
    p.m = 71;
    p.n = 72;
    p.k = 73;
    p.input_row_start = 74;
    p.input_rows = 75;
    p.input_required_rows = 76;
    p.input_element_offset = 77;
    p.input_elements = 78;
    p.input_end_element_offset = 79;
    p.input_byte_offset = 80;
    p.input_bytes = 81;
    p.input_end_byte_offset = 82;
    p.output_element_offset = 83;
    p.output_elements = 84;
    p.output_end_element_offset = 85;
    p.output_byte_offset = 86;
    p.output_bytes = 87;
    p.output_end_byte_offset = 88;
    p.weight_elements = 89;
    p.weight_bytes = 90;
    p.weight_plan_byte_offset = 91;
    p.weight_slab_byte_offset = 92;
    p.scratch_elems = 93;
    p.scratch_bytes = 94;
    p.scratch_null = false;
    return p;
}

bool same_sentinel(const Dflash2HprojPlan& p) {
    const Dflash2HprojPlan s = sentinel();
    return p.m == s.m && p.n == s.n && p.k == s.k &&
           p.input_row_start == s.input_row_start &&
           p.input_rows == s.input_rows &&
           p.input_required_rows == s.input_required_rows &&
           p.input_element_offset == s.input_element_offset &&
           p.input_elements == s.input_elements &&
           p.input_end_element_offset == s.input_end_element_offset &&
           p.input_byte_offset == s.input_byte_offset &&
           p.input_bytes == s.input_bytes &&
           p.input_end_byte_offset == s.input_end_byte_offset &&
           p.output_element_offset == s.output_element_offset &&
           p.output_elements == s.output_elements &&
           p.output_end_element_offset == s.output_end_element_offset &&
           p.output_byte_offset == s.output_byte_offset &&
           p.output_bytes == s.output_bytes &&
           p.output_end_byte_offset == s.output_end_byte_offset &&
           p.weight_elements == s.weight_elements &&
           p.weight_bytes == s.weight_bytes &&
           p.weight_plan_byte_offset == s.weight_plan_byte_offset &&
           p.weight_slab_byte_offset == s.weight_slab_byte_offset &&
           p.scratch_elems == s.scratch_elems &&
           p.scratch_bytes == s.scratch_bytes &&
           p.scratch_null == s.scratch_null;
}

bool expect_reject(const char* what, const Dflash2Config& cfg,
                   const Dflash2HprojWeightActuals& weight,
                   const Dflash2HprojBufferActuals& buffers,
                   const char* needle) {
    Dflash2HprojPlan plan = sentinel();
    std::string e;
    if (dflash2_hproj_plan(cfg, weight, buffers, plan, e)) {
        std::fprintf(stderr, "FAIL %s: accepted, want rejection\n", what);
        ++g_failures;
        return false;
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
    return true;
}

void test_pinned_geometry_and_offsets() {
    const Dflash2Config cfg = published_config();
    const Dflash2HprojWeightActuals weight = valid_weight();
    const Dflash2HprojBufferActuals buffers = valid_buffers();
    Dflash2HprojPlan plan;
    std::string err;
    CHECK(dflash2_hproj_plan(cfg, weight, buffers, plan, err));
    CHECK(err.empty());
    CHECK(plan.m == 15);
    CHECK(plan.n == 256);
    CHECK(plan.k == 3072);
    CHECK(plan.input_row_start == 1ULL);
    CHECK(plan.input_rows == 15ULL);
    CHECK(plan.input_required_rows == 16ULL);
    CHECK(plan.input_element_offset == 3072ULL);
    CHECK(plan.input_elements == 46080ULL);
    CHECK(plan.input_end_element_offset == 49152ULL);
    CHECK(plan.input_byte_offset == 6144ULL);
    CHECK(plan.input_bytes == 92160ULL);
    CHECK(plan.input_end_byte_offset == 98304ULL);
    CHECK(plan.output_element_offset == 0ULL);
    CHECK(plan.output_elements == 3840ULL);
    CHECK(plan.output_end_element_offset == 3840ULL);
    CHECK(plan.output_byte_offset == 0ULL);
    CHECK(plan.output_bytes == 7680ULL);
    CHECK(plan.output_end_byte_offset == 7680ULL);
    CHECK(plan.weight_elements == 786432ULL);
    CHECK(plan.weight_bytes == 1572864ULL);
    // Manifest: fc.weight [3072, 5*3072] BF16 = 94,371,840 bytes, 256-aligned.
    CHECK(plan.weight_plan_byte_offset == 94371840ULL);
    CHECK(plan.weight_slab_byte_offset == 94371840ULL);
    CHECK(plan.scratch_elems == 0ULL);
    CHECK(plan.scratch_bytes == 0ULL);
    CHECK(plan.scratch_null);
    std::puts("[PASS 1/6] pinned M=15/N=256/K=3072 offsets, extents, slab offset and scratch policy.");
}

void test_adjacent_ranges_and_exact_capacity() {
    const Dflash2Config cfg = published_config();
    const Dflash2HprojWeightActuals weight = valid_weight();

    auto b = valid_buffers();
    b.input = fake_cptr(kInputBase);
    b.input_bytes = kInputRequiredBytes;
    b.output = fake_ptr(kInputBase + kInputRequiredBytes);
    b.output_bytes = kOutputRequiredBytes;
    Dflash2HprojPlan plan;
    std::string err;
    CHECK(dflash2_hproj_plan(cfg, weight, b, plan, err));
    CHECK(plan.input_byte_offset == 6144ULL);
    CHECK(plan.input_end_byte_offset == 98304ULL);
    CHECK(plan.output_end_byte_offset == 7680ULL);

    auto wide = valid_buffers();
    wide.input_bytes = kInputRequiredBytes + 4096ULL;
    wide.output_bytes = kOutputRequiredBytes + 512ULL;
    CHECK(dflash2_hproj_plan(cfg, weight, wide, plan, err));
    CHECK(plan.input_bytes == 92160ULL);
    CHECK(plan.output_bytes == 7680ULL);
    std::puts("[PASS 2/6] adjacent input/output accessed ranges and exact/oversized capacities accepted.");
}

void test_config_and_weight_contract_rejections() {
    const Dflash2Config cfg = published_config();
    const Dflash2HprojWeightActuals weight = valid_weight();
    const Dflash2HprojBufferActuals buffers = valid_buffers();

    {
        Dflash2Config bad = cfg;
        bad.block_size = 15;
        expect_reject("block_size 15", bad, weight, buffers, "unsupported block_size");
    }
    {
        Dflash2Config bad = cfg;
        bad.hidden_size = 2048;
        expect_reject("hidden_size 2048", bad, weight, buffers, "unsupported hidden_size");
    }
    {
        Dflash2Config bad = cfg;
        bad.selector_rank = 128;
        expect_reject("selector_rank 128", bad, weight, buffers, "unsupported selector_rank");
    }
    {
        Dflash2Config bad = cfg;
        bad.target_layer_ids.push_back(40);
        expect_reject("extra target tap", bad, weight, buffers, "unsupported target tap count");
    }
    {
        Dflash2Config bad = cfg;
        bad.target_layer_ids[1] = 11;
        expect_reject("changed target layer id", bad, weight, buffers,
                      "unsupported target_layer_ids");
    }
    {
        Dflash2Config bad = cfg;
        bad.num_target_layers = 39;
        expect_reject("changed num_target_layers", bad, weight, buffers,
                      "unsupported num_target_layers");
    }
    {
        auto w = weight;
        w.qtype = NcQuantType::F32;
        expect_reject("weight qtype F32", cfg, w, buffers, "dense BF16");
    }
    {
        auto w = weight;
        w.is_fp8 = true;
        expect_reject("weight is_fp8", cfg, w, buffers, "dense BF16");
    }
    {
        auto w = weight;
        w.rows = 255;
        expect_reject("weight rows 255", cfg, w, buffers, "dimensions do not match");
    }
    {
        auto w = weight;
        w.cols = 1536;
        expect_reject("weight cols 1536", cfg, w, buffers, "dimensions do not match");
    }
    std::puts("[PASS 3/6] config geometry and dense BF16 [256,3072] weight contract rejections preserve output.");
}

void test_weight_slab_rejections() {
    const Dflash2Config cfg = published_config();
    const Dflash2HprojWeightActuals base_weight = valid_weight();
    const Dflash2HprojBufferActuals buffers = valid_buffers();

    {
        auto w = base_weight;
        w.slab = nullptr;
        expect_reject("slab null", cfg, w, buffers, "weight slab pointer is null");
    }
    {
        auto w = base_weight;
        w.slab = fake_cptr(kSlabBase + 1);
        expect_reject("slab misaligned", cfg, w, buffers,
                      "weight slab base pointer is not 16-byte aligned");
    }
    {
        auto w = base_weight;
        w.slab_bytes = 0;
        expect_reject("slab bytes 0", cfg, w, buffers, "weight slab byte capacity must be positive");
    }
    {
        auto w = base_weight;
        w.slab = fake_cptr(0xFFFFFFFFFFFFF000ULL);
        w.slab_bytes = UINT64_MAX;
        expect_reject("slab range overflow", cfg, w, buffers, "weight slab range overflow");
    }
    {
        auto w = base_weight;
        w.bf16 = nullptr;
        expect_reject("weight null", cfg, w, buffers, "hidden projection weight pointer is null");
    }
    {
        auto w = base_weight;
        w.bf16 = fake_cptr(kSlabBase + kWeightPlanOffset + 1);
        expect_reject("weight misaligned", cfg, w, buffers,
                      "hidden projection weight pointer is not 16-byte aligned");
    }
    {
        auto w = base_weight;
        w.slab = fake_cptr(0xFFFFFFFFFFFFFFF0ULL);
        w.slab_bytes = 16;
        w.bf16 = fake_cptr(0xFFFFFFFFFFFFFFF0ULL);
        expect_reject("weight range overflow", cfg, w, buffers,
                      "hidden projection weight range overflow");
    }
    {
        auto w = base_weight;
        w.bf16 = fake_cptr(kSlabBase + kSlabBytes);
        expect_reject("weight outside slab", cfg, w, buffers,
                      "hidden projection weight lies outside the declared weight slab");
    }
    {
        auto w = base_weight;
        w.bf16 = fake_cptr(kSlabBase);
        expect_reject("weight manifest offset mismatch (slab base)", cfg, w, buffers,
                      "does not match manifest offset 94371840");
    }
    {
        auto w = base_weight;
        w.bf16 = fake_cptr(kSlabBase + kWeightPlanOffset + 256ULL);
        expect_reject("weight manifest offset mismatch (shifted)", cfg, w, buffers,
                      "does not match manifest offset 94371840");
    }
    std::puts("[PASS 4/6] weight slab presence/alignment/capacity/overflow, weight containment and manifest offset.");
}

void test_buffer_and_scratch_rejections() {
    const Dflash2Config cfg = published_config();
    const Dflash2HprojWeightActuals weight = valid_weight();
    const Dflash2HprojBufferActuals base_buffers = valid_buffers();

    {
        auto b = base_buffers;
        b.input = nullptr;
        expect_reject("input null", cfg, weight, b, "input x buffer pointer is null");
    }
    {
        auto b = base_buffers;
        b.input = fake_cptr(kInputBase + 1);
        expect_reject("input misaligned", cfg, weight, b,
                      "input x base pointer is not 16-byte aligned");
    }
    {
        auto b = base_buffers;
        b.input_bytes = kInputRequiredBytes - 1ULL;
        expect_reject("input capacity short", cfg, weight, b,
                      "input x capacity 98303 is smaller than required 98304");
    }
    {
        auto b = base_buffers;
        b.input_bytes = UINT64_MAX;
        expect_reject("input capacity range overflow", cfg, weight, b,
                      "input x capacity range overflow");
    }
    {
        auto b = base_buffers;
        b.input = fake_cptr(0xFFFFFFFFFFFFF000ULL);
        b.input_bytes = kInputRequiredBytes;
        expect_reject("input pointer near top capacity overflow", cfg, weight, b,
                      "input x capacity range overflow");
    }
    {
        auto b = base_buffers;
        b.output = nullptr;
        expect_reject("output null", cfg, weight, b, "output hid buffer pointer is null");
    }
    {
        auto b = base_buffers;
        b.output = fake_ptr(kOutputBase + 1);
        expect_reject("output misaligned", cfg, weight, b,
                      "output hid base pointer is not 16-byte aligned");
    }
    {
        auto b = base_buffers;
        b.output_bytes = kOutputRequiredBytes - 1ULL;
        expect_reject("output capacity short", cfg, weight, b,
                      "output hid capacity 7679 is smaller than required 7680");
    }
    {
        auto b = base_buffers;
        b.output_bytes = UINT64_MAX;
        expect_reject("output capacity range overflow", cfg, weight, b,
                      "output hid capacity range overflow");
    }
    {
        auto b = base_buffers;
        b.scratch = fake_cptr(kInputBase);
        expect_reject("scratch non-null", cfg, weight, b,
                      "requires scratch=nullptr");
    }
    {
        auto b = base_buffers;
        b.scratch_elems = 1;
        expect_reject("scratch_elems nonzero", cfg, weight, b,
                      "requires scratch_elems=0");
    }
    std::puts("[PASS 5/6] input/output presence/alignment/capacity/overflow and scratch-null policy rejections.");
}

void test_overlap_rejections() {
    const Dflash2Config cfg = published_config();
    const Dflash2HprojWeightActuals weight = valid_weight();
    const Dflash2HprojBufferActuals base_buffers = valid_buffers();

    {
        auto b = base_buffers;
        b.output = fake_ptr(kInputBase + kInputRequiredBytes - kOutputRequiredBytes);
        expect_reject("output overlaps input accessed rows", cfg, weight, b,
                      "input x and output hid accessed ranges overlap");
    }
    {
        auto b = base_buffers;
        b.input = fake_cptr(kSlabBase + kWeightPlanOffset - 6144ULL);
        expect_reject("input accessed rows overlap weight", cfg, weight, b,
                      "input x and hidden projection weight accessed ranges overlap");
    }
    {
        auto b = base_buffers;
        b.output = fake_ptr(kSlabBase + kWeightPlanOffset);
        expect_reject("output overlaps weight", cfg, weight, b,
                      "output hid and hidden projection weight accessed ranges overlap");
    }
    std::puts("[PASS 6/6] pairwise accessed-range overlaps rejected and output preserved.");
}

} // namespace

int main() {
    test_pinned_geometry_and_offsets();
    test_adjacent_ranges_and_exact_capacity();
    test_config_and_weight_contract_rejections();
    test_weight_slab_rejections();
    test_buffer_and_scratch_rejections();
    test_overlap_rejections();
    if (g_failures != 0) {
        std::fprintf(stderr, "FAILED: %d check(s)\n", g_failures);
        return 1;
    }
    return 0;
}
