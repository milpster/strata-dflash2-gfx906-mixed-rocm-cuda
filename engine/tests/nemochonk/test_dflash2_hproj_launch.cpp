// engine/tests/nemochonk/test_dflash2_hproj_launch.cpp
//
// Host-only (CUDA-free) checks for the DFlash2 selector hidden projection launch
// adapter (engine/include/strata/nemochonk/nc_dflash2_hproj_launch.hpp): pinned
// M=15 argument derivation, plan enforcement and fail-closed behavior.
// =============================================================================

#include "strata/nemochonk/nc_dflash2_hproj_launch.hpp"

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

Dflash2HprojLaunchArgs sentinel() {
    Dflash2HprojLaunchArgs a;
    a.a = fake_cptr(0x1234ULL);
    a.c = fake_ptr(0x5678ULL);
    a.m = 91;
    a.n = 92;
    a.k = 93;
    a.a_accessed_bytes = 94;
    a.c_accessed_bytes = 95;
    a.scratch_elems = 96;
    a.scratch_null = false;
    a.plan.m = 97;
    a.plan.n = 98;
    a.plan.k = 99;
    a.plan.input_byte_offset = 100;
    a.plan.input_bytes = 101;
    a.plan.output_bytes = 102;
    return a;
}

bool same_sentinel(const Dflash2HprojLaunchArgs& a) {
    const Dflash2HprojLaunchArgs s = sentinel();
    return a.a == s.a && a.c == s.c && a.m == s.m && a.n == s.n && a.k == s.k &&
           a.a_accessed_bytes == s.a_accessed_bytes &&
           a.c_accessed_bytes == s.c_accessed_bytes &&
           a.scratch_elems == s.scratch_elems && a.scratch_null == s.scratch_null &&
           a.plan.m == s.plan.m && a.plan.n == s.plan.n && a.plan.k == s.plan.k &&
           a.plan.input_byte_offset == s.plan.input_byte_offset &&
           a.plan.input_bytes == s.plan.input_bytes &&
           a.plan.output_bytes == s.plan.output_bytes;
}

bool expect_reject(const char* what, const Dflash2Config& cfg,
                   const Dflash2HprojWeightActuals& weight,
                   const Dflash2HprojBufferActuals& buffers,
                   const char* needle) {
    Dflash2HprojLaunchArgs args = sentinel();
    std::string e;
    if (dflash2_hproj_launch_args(cfg, weight, buffers, args, e)) {
        std::fprintf(stderr, "FAIL %s: accepted, want rejection\n", what);
        ++g_failures;
        return false;
    }
    if (e.find(needle) == std::string::npos) {
        std::fprintf(stderr, "FAIL %s: message \"%s\" lacks \"%s\"\n",
                     what, e.c_str(), needle);
        ++g_failures;
    }
    if (!same_sentinel(args)) {
        std::fprintf(stderr, "FAIL %s: launch args mutated on rejection\n", what);
        ++g_failures;
    }
    return true;
}

void test_pinned_launch_arguments() {
    const Dflash2Config cfg = published_config();
    const Dflash2HprojWeightActuals weight = valid_weight();
    const Dflash2HprojBufferActuals buffers = valid_buffers();
    Dflash2HprojLaunchArgs args;
    std::string err;
    CHECK(dflash2_hproj_launch_args(cfg, weight, buffers, args, err));
    CHECK(err.empty());
    CHECK(args.a == fake_cptr(kInputBase + 6144ULL));
    CHECK(args.c == fake_ptr(kOutputBase));
    CHECK(args.m == 15);
    CHECK(args.n == 256);
    CHECK(args.k == 3072);
    CHECK(args.a_accessed_bytes == 92160ULL);
    CHECK(args.c_accessed_bytes == 7680ULL);
    CHECK(args.scratch_elems == 0ULL);
    CHECK(args.scratch_null);
    CHECK(args.plan.input_byte_offset == 6144ULL);
    CHECK(args.plan.output_byte_offset == 0ULL);
    CHECK(args.plan.weight_slab_byte_offset == kWeightPlanOffset);

    auto moved = buffers;
    moved.input = fake_cptr(kInputBase + 32768ULL);
    moved.output = fake_ptr(kOutputBase + 8192ULL);
    CHECK(dflash2_hproj_launch_args(cfg, weight, moved, args, err));
    CHECK(args.a == fake_cptr(kInputBase + 32768ULL + 6144ULL));
    CHECK(args.c == fake_ptr(kOutputBase + 8192ULL));
    std::puts("[PASS 1/4] derived A/C pointers, M/N/K, extents and null-scratch policy match the approved plan.");
}

void test_plan_failures_preserve_args() {
    const Dflash2Config cfg = published_config();
    const Dflash2HprojWeightActuals weight = valid_weight();
    const Dflash2HprojBufferActuals buffers = valid_buffers();

    {
        Dflash2Config bad = cfg;
        bad.target_layer_ids.push_back(40);
        expect_reject("extra target tap", bad, weight, buffers, "unsupported target tap count");
    }
    {
        auto w = weight;
        w.slab = fake_cptr(kSlabBase + 16ULL);
        expect_reject("weight not at manifest offset", cfg, w, buffers,
                      "does not match manifest offset 94371840");
    }
    {
        auto b = buffers;
        b.input = fake_cptr(kInputBase + 2ULL);
        expect_reject("misaligned input", cfg, weight, b,
                      "input x base pointer is not 16-byte aligned");
    }
    {
        auto b = buffers;
        b.output_bytes = kOutputRequiredBytes - 2ULL;
        expect_reject("short output capacity", cfg, weight, b,
                      "output hid capacity 7678 is smaller than required 7680");
    }
    {
        auto b = buffers;
        b.output = fake_ptr(kInputBase + kInputRequiredBytes - kOutputRequiredBytes);
        expect_reject("overlapping buffers", cfg, weight, b,
                      "input x and output hid accessed ranges overlap");
    }
    std::puts("[PASS 2/4] plan rejections propagate and leave launch arguments untouched.");
}

void test_scratch_policy_is_mandatory() {
    const Dflash2Config cfg = published_config();
    const Dflash2HprojWeightActuals weight = valid_weight();

    auto b = valid_buffers();
    b.scratch = fake_cptr(kInputBase);
    expect_reject("non-null scratch", cfg, weight, b, "requires scratch=nullptr");

    auto b2 = valid_buffers();
    b2.scratch_elems = 4;
    expect_reject("nonzero scratch_elems", cfg, weight, b2, "requires scratch_elems=0");
    std::puts("[PASS 3/4] M=15 null-scratch policy is enforced before any launch argument is produced.");
}

void test_weight_actuals_rejections() {
    const Dflash2Config cfg = published_config();
    const Dflash2HprojBufferActuals buffers = valid_buffers();

    {
        auto w = valid_weight();
        w.qtype = NcQuantType::Q4_K;
        expect_reject("kquant weight", cfg, w, buffers, "dense BF16");
    }
    {
        auto w = valid_weight();
        w.rows = 512;
        expect_reject("wrong weight rows", cfg, w, buffers, "dimensions do not match");
    }
    {
        auto w = valid_weight();
        w.bf16 = fake_cptr(kSlabBase);
        w.is_fp8 = true;
        expect_reject("fp8 flag on weight", cfg, w, buffers, "dense BF16");
    }
    std::puts("[PASS 4/4] actual NcLinearWeight facts must be dense BF16 [256,3072] for the launch.");
}

} // namespace

int main() {
    test_pinned_launch_arguments();
    test_plan_failures_preserve_args();
    test_scratch_policy_is_mandatory();
    test_weight_actuals_rejections();
    if (g_failures != 0) {
        std::fprintf(stderr, "FAILED: %d check(s)\n", g_failures);
        return 1;
    }
    return 0;
}
