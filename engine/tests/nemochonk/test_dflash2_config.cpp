// engine/tests/nemochonk/test_dflash2_config.cpp
//
// Host (CUDA-free) coverage for the DFlash2 draft loader. This is structural
// validation of the published config.json and of the safetensors header table; it
// never reads or hashes weight bytes.
//
//   1. the published config.json parses and yields the verified geometry;
//   2. unsupported settings, malformed numbers, out-of-range integers, duplicate
//      keys and trailing text are rejected;
//   3. the derived tensor manifest equals the manifest of the verified checkpoint;
//   4. the checkpoint header validator accepts a matching manifest and fails closed
//      on missing, mis-shaped, non-BF16, mis-sized and unexpected tensors, on
//      duplicate names within a header and across shards, on duplicate fields, on
//      gaps, overlaps and unclaimed trailing data, on malformed integer offsets, on
//      over-deep nesting and on trailing header bytes;
//   5. the verified artifact on this box, when present, matches structurally.
//
// Section 4 uses a reduced synthetic geometry (a few KB on disk) so the test needs
// no sparse-file support and runs anywhere; the published geometry is covered by
// sections 3 and 5. Section 4 also keeps positive cases for the shared header
// reader (padded headers, __metadata__, unknown fields, empty shards, zero-size
// tensors, multi-shard split) so the stricter duplicate, overlap, gap and trailing
// data checks added for this lane do not regress valid files.
//
// Two registrations, both host-only:
//   cpu-check preset, what tools/check and CI run (engine/CMakeLists.txt):
//     cd engine && cmake --preset cpu-check -B <build>
//     cmake --build <build> --target test_dflash2_config -j
//     ctest --test-dir <build> -R '^test_dflash2_config$' --output-on-failure
//   NemoChonk pack suite (engine/src/nemochonk/pack/CMakeLists.txt):
//     cmake -S engine/src/nemochonk/pack -B <build>
//           -DNEMOCHONK_CUDA=OFF -DNEMOCHONK_HIP=OFF -DNEMOCHONK_SYCL=OFF
//     cmake --build <build> --target test_dflash2_config -j
//     ctest --test-dir <build> -R test_dflash2_config --output-on-failure
// With STRATA_BUILD_NEMOCHONK_PACK=ON the engine registration is skipped, so exactly one
// test_dflash2_config exists in either configuration.
// =============================================================================

#include "strata/nemochonk/nc_dflash2_model.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

namespace fs = std::filesystem;
using strata::nemochonk::Dflash2CheckpointReport;
using strata::nemochonk::Dflash2Config;
using strata::nemochonk::Dflash2TensorSpec;

namespace {

int g_failures = 0;

#define CHECK(cond) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        ++g_failures; \
    } \
} while (0)

// Published config.json fixture for NemoChonk-Nano-95B-A7B-DFlash2. Unread
// fields retained here (for example attention_dropout) are ignored by the parser.
const char* kPublishedConfig = R"JSON({
  "architectures": [
    "DFlash2DraftModel"
  ],
  "attention_bias": false,
  "attention_dropout": 0.0,
  "bos_token_id": 1,
  "dflash_config": {
    "block_size": 16,
    "conv_group_size": 16,
    "conv_kernel_size": 4,
    "mask_token_id": 999,
    "selector_rank": 256,
    "selector_top_k": 32,
    "tap_mode": "block_readout",
    "target_layer_ids": [
      0,
      10,
      19,
      29,
      39
    ]
  },
  "draft_vocab_size": 262144,
  "dtype": "bfloat16",
  "eos_token_id": 2,
  "head_dim": 128,
  "hidden_act": "silu",
  "hidden_size": 3072,
  "initializer_range": 0.02,
  "intermediate_size": 12288,
  "is_causal": false,
  "layer_types": [
    "sliding_attention",
    "sliding_attention",
    "sliding_attention",
    "sliding_attention",
    "full_attention"
  ],
  "max_position_embeddings": 1048576,
  "max_window_layers": 5,
  "model_type": "qwen3",
  "no_rope_layers": [
    4
  ],
  "num_attention_heads": 24,
  "num_hidden_layers": 5,
  "num_key_value_heads": 8,
  "num_target_layers": 40,
  "pad_token_id": 11,
  "rms_norm_eps": 1e-06,
  "rope_parameters": {
    "rope_theta": 10000.0,
    "rope_type": "default"
  },
  "rope_theta": 10000.0,
  "sliding_window": 4096,
  "tie_word_embeddings": false,
  "use_cache": true,
  "use_sliding_window": true,
  "vocab_size": 262144
})JSON";

// A different architecture (block 8, 2 layers, 64 hidden), not a scaled variant of
// the supported one.
const char* kSyntheticSmallConfig = R"JSON({"num_hidden_layers": 2, "hidden_size": 64, "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 32, "intermediate_size": 96, "sliding_window": 128, "rope_parameters": {"rope_theta": 1000000.0}, "rms_norm_eps": 1e-06, "vocab_size": 128, "dflash_config": {"block_size": 8, "conv_group_size": 16, "conv_kernel_size": 2, "mask_token_id": 7, "selector_rank": 32, "selector_top_k": 4, "target_layer_ids": [1, 2, 3]}})JSON";

struct ManifestRow {
    const char* name;
    std::vector<int64_t> shape;
};

const ManifestRow kArtifactManifest[] = {
    {"fc.weight", {3072, 15360}},
    {"candidate_selector.hidden_projection.weight", {256, 3072}},
    {"candidate_selector.predecessor_codebook", {262144, 256}},
    {"candidate_selector.successor_codebook", {262144, 256}},
    {"hidden_norm.weight", {3072}},
    {"norm.weight", {3072}},
    {"layers.0.input_layernorm.weight", {3072}},
    {"layers.0.post_attention_layernorm.weight", {3072}},
    {"layers.0.self_attn.q_proj.weight", {3072, 3072}},
    {"layers.0.self_attn.k_proj.weight", {1024, 3072}},
    {"layers.0.self_attn.v_proj.weight", {1024, 3072}},
    {"layers.0.self_attn.o_proj.weight", {3072, 3072}},
    {"layers.0.self_attn.q_norm.weight", {128}},
    {"layers.0.self_attn.k_norm.weight", {128}},
    {"layers.0.mlp.gate_proj.weight", {12288, 3072}},
    {"layers.0.mlp.up_proj.weight", {12288, 3072}},
    {"layers.0.mlp.down_proj.weight", {3072, 12288}},
    {"layers.0.attention_conv.base_kernel", {2, 4, 3072}},
    {"layers.0.attention_conv.kernel_projection.weight", {1536, 3072}},
    {"layers.0.mlp_conv.base_kernel", {2, 4, 3072}},
    {"layers.0.mlp_conv.kernel_projection.weight", {1536, 3072}},
    {"layers.1.input_layernorm.weight", {3072}},
    {"layers.1.post_attention_layernorm.weight", {3072}},
    {"layers.1.self_attn.q_proj.weight", {3072, 3072}},
    {"layers.1.self_attn.k_proj.weight", {1024, 3072}},
    {"layers.1.self_attn.v_proj.weight", {1024, 3072}},
    {"layers.1.self_attn.o_proj.weight", {3072, 3072}},
    {"layers.1.self_attn.q_norm.weight", {128}},
    {"layers.1.self_attn.k_norm.weight", {128}},
    {"layers.1.mlp.gate_proj.weight", {12288, 3072}},
    {"layers.1.mlp.up_proj.weight", {12288, 3072}},
    {"layers.1.mlp.down_proj.weight", {3072, 12288}},
    {"layers.1.attention_conv.base_kernel", {2, 4, 3072}},
    {"layers.1.attention_conv.kernel_projection.weight", {1536, 3072}},
    {"layers.1.mlp_conv.base_kernel", {2, 4, 3072}},
    {"layers.1.mlp_conv.kernel_projection.weight", {1536, 3072}},
    {"layers.2.input_layernorm.weight", {3072}},
    {"layers.2.post_attention_layernorm.weight", {3072}},
    {"layers.2.self_attn.q_proj.weight", {3072, 3072}},
    {"layers.2.self_attn.k_proj.weight", {1024, 3072}},
    {"layers.2.self_attn.v_proj.weight", {1024, 3072}},
    {"layers.2.self_attn.o_proj.weight", {3072, 3072}},
    {"layers.2.self_attn.q_norm.weight", {128}},
    {"layers.2.self_attn.k_norm.weight", {128}},
    {"layers.2.mlp.gate_proj.weight", {12288, 3072}},
    {"layers.2.mlp.up_proj.weight", {12288, 3072}},
    {"layers.2.mlp.down_proj.weight", {3072, 12288}},
    {"layers.2.attention_conv.base_kernel", {2, 4, 3072}},
    {"layers.2.attention_conv.kernel_projection.weight", {1536, 3072}},
    {"layers.2.mlp_conv.base_kernel", {2, 4, 3072}},
    {"layers.2.mlp_conv.kernel_projection.weight", {1536, 3072}},
    {"layers.3.input_layernorm.weight", {3072}},
    {"layers.3.post_attention_layernorm.weight", {3072}},
    {"layers.3.self_attn.q_proj.weight", {3072, 3072}},
    {"layers.3.self_attn.k_proj.weight", {1024, 3072}},
    {"layers.3.self_attn.v_proj.weight", {1024, 3072}},
    {"layers.3.self_attn.o_proj.weight", {3072, 3072}},
    {"layers.3.self_attn.q_norm.weight", {128}},
    {"layers.3.self_attn.k_norm.weight", {128}},
    {"layers.3.mlp.gate_proj.weight", {12288, 3072}},
    {"layers.3.mlp.up_proj.weight", {12288, 3072}},
    {"layers.3.mlp.down_proj.weight", {3072, 12288}},
    {"layers.3.attention_conv.base_kernel", {2, 4, 3072}},
    {"layers.3.attention_conv.kernel_projection.weight", {1536, 3072}},
    {"layers.3.mlp_conv.base_kernel", {2, 4, 3072}},
    {"layers.3.mlp_conv.kernel_projection.weight", {1536, 3072}},
    {"layers.4.input_layernorm.weight", {3072}},
    {"layers.4.post_attention_layernorm.weight", {3072}},
    {"layers.4.self_attn.q_proj.weight", {3072, 3072}},
    {"layers.4.self_attn.k_proj.weight", {1024, 3072}},
    {"layers.4.self_attn.v_proj.weight", {1024, 3072}},
    {"layers.4.self_attn.o_proj.weight", {3072, 3072}},
    {"layers.4.self_attn.q_norm.weight", {128}},
    {"layers.4.self_attn.k_norm.weight", {128}},
    {"layers.4.mlp.gate_proj.weight", {12288, 3072}},
    {"layers.4.mlp.up_proj.weight", {12288, 3072}},
    {"layers.4.mlp.down_proj.weight", {3072, 12288}},
    {"layers.4.attention_conv.base_kernel", {2, 4, 3072}},
    {"layers.4.attention_conv.kernel_projection.weight", {1536, 3072}},
    {"layers.4.mlp_conv.base_kernel", {2, 4, 3072}},
    {"layers.4.mlp_conv.kernel_projection.weight", {1536, 3072}},
};

bool replace_once(std::string& s, const std::string& from, const std::string& to) {
    const size_t p = s.find(from);
    if (p == std::string::npos) return false;
    s.replace(p, from.size(), to);
    return true;
}

bool parse_published(Dflash2Config& cfg) {
    std::string err;
    if (strata::nemochonk::dflash2_config_parse(kPublishedConfig, cfg, err)) return true;
    std::fprintf(stderr, "unexpected reject of the published config: %s\n", err.c_str());
    ++g_failures;
    return false;
}

void test_published_config() {
    Dflash2Config cfg;
    if (!parse_published(cfg)) return;

    CHECK(cfg.tap_mode == strata::nemochonk::Dflash2TapMode::BlockReadout);
    CHECK(cfg.block_size == 16);
    CHECK(cfg.conv_group_size == 16);
    CHECK(cfg.conv_kernel_size == 4);
    CHECK(cfg.mask_token_id == 999);
    CHECK(cfg.selector_rank == 256);
    CHECK(cfg.selector_top_k == 32);
    CHECK(cfg.target_layer_ids == (std::vector<int>{0, 10, 19, 29, 39}));
    CHECK(cfg.num_target_layers == 40);
    CHECK(cfg.hidden_size == 3072);
    CHECK(cfg.intermediate_size == 12288);
    CHECK(cfg.num_attention_heads == 24);
    CHECK(cfg.num_key_value_heads == 8);
    CHECK(cfg.head_dim == 128);
    CHECK(cfg.num_hidden_layers == 5);
    CHECK(cfg.vocab_size == 262144);
    CHECK(cfg.draft_vocab_size == 262144);
    CHECK(cfg.max_position_embeddings == 1048576);
    CHECK(cfg.sliding_window == 4096);
    CHECK(cfg.rms_norm_eps == 1e-06f);
    CHECK(cfg.rope_theta == 10000.0f);
    CHECK(!cfg.is_causal);
    CHECK(!cfg.attention_bias);
    CHECK(!cfg.tie_word_embeddings);
    CHECK(cfg.dtype == "bfloat16");
    CHECK(cfg.hidden_act == "silu");
    CHECK(cfg.model_type == "qwen3");
    CHECK(cfg.layer_types == (std::vector<std::string>{"sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention", "full_attention"}));
    CHECK(cfg.no_rope_layers == (std::vector<int>{4}));
    CHECK(cfg.num_taps() == 5);
    CHECK(cfg.q_width() == 3072);
    CHECK(cfg.kv_width() == 1024);
    CHECK(cfg.conv_width() == 1536);
    CHECK(cfg.final_logit_softcapping == 0.0f);

    // final_logit_softcapping absent (this fixture), explicit null and explicit
    // zero all mean "not set" and read as 0.0. The Qwen4 pin publishes the null.
    for (const char* value : {"null", "0.0", "0"}) {
        std::string text = kPublishedConfig;
        CHECK(replace_once(text, "\"mask_token_id\": 999,",
                           std::string("\"final_logit_softcapping\": ") + value +
                               ",\n    \"mask_token_id\": 999,"));
        Dflash2Config c;
        std::string e;
        CHECK(strata::nemochonk::dflash2_config_parse(text, c, e));
        CHECK(c.final_logit_softcapping == 0.0f);
    }
    {
        // A flattened (top-level) key is held to the same rule.
        std::string text = kPublishedConfig;
        CHECK(replace_once(text, "\"model_type\": \"qwen3\",",
                           "\"final_logit_softcapping\": null,\n  \"model_type\": \"qwen3\","));
        Dflash2Config c;
        std::string e;
        CHECK(strata::nemochonk::dflash2_config_parse(text, c, e));
        CHECK(c.final_logit_softcapping == 0.0f);
    }

    strata::nemochonk::Dflash2SpanRingPlan plan;
    std::string plan_err;
    CHECK(strata::nemochonk::dflash2_span_ring_plan(cfg, plan, plan_err));
    CHECK(strata::nemochonk::nc_dflash2_global_window == 16384);
    CHECK(strata::nemochonk::nc_dflash2_key_block == 128);
    CHECK(plan.layers == 5);
    CHECK(plan.block_size == 16);
    CHECK(plan.key_block == 128);
    CHECK(plan.max_span == 16384);
    CHECK(plan.keep_window == 16400);
    CHECK(plan.max_key_blocks == 130);
    for (int i = 0; i < 4; ++i) {
        CHECK(!plan.layer[i].global);
        CHECK(plan.layer[i].span == 4096);
        CHECK(plan.layer[i].ring == 4224);
    }
    CHECK(plan.layer[4].global);
    CHECK(plan.layer[4].span == 16384);
    CHECK(plan.layer[4].ring == 16512);
    for (int i = 0; i < plan.layers; ++i) {
        CHECK(plan.layer[i].ring % plan.key_block == 0);
        CHECK(plan.layer[i].ring >= plan.layer[i].span + plan.block_size);
    }

    strata::nemochonk::Dflash2PromptChunkPlan chunk;
    std::string chunk_err;
    CHECK(strata::nemochonk::dflash2_prompt_chunk_plan(plan, 100, 0, 100, 0, 0, chunk, chunk_err));
    CHECK(chunk.keep_from == 0);
    CHECK(chunk.absorb);
    CHECK(!chunk.update_floor);
    CHECK(chunk.floor == 0);

    CHECK(strata::nemochonk::dflash2_prompt_chunk_plan(plan, 32768, 0, 8192, 0, 0, chunk, chunk_err));
    CHECK(chunk.keep_from == 16368);
    CHECK(!chunk.absorb);
    CHECK(!chunk.update_floor);
    CHECK(chunk.floor == 0);

    CHECK(strata::nemochonk::dflash2_prompt_chunk_plan(plan, 32768, 8192, 8192, 0, 0, chunk, chunk_err));
    CHECK(chunk.absorb);
    CHECK(chunk.update_floor);
    CHECK(chunk.floor == 8192);

    CHECK(strata::nemochonk::dflash2_prompt_chunk_plan(plan, 20000, 0, 3600, 0, 0, chunk, chunk_err));
    CHECK(chunk.keep_from == 3600);
    CHECK(!chunk.absorb);
    CHECK(strata::nemochonk::dflash2_prompt_chunk_plan(plan, 20000, 3599, 16, 0, 0, chunk, chunk_err));
    CHECK(chunk.absorb);
    CHECK(chunk.update_floor);
    CHECK(chunk.floor == 3599);
    CHECK(strata::nemochonk::dflash2_prompt_chunk_plan(plan, 20000, 5000, 100, 100, 6000, chunk, chunk_err));
    CHECK(chunk.absorb);
    CHECK(!chunk.update_floor);
    CHECK(chunk.floor == 100);
    CHECK(strata::nemochonk::dflash2_prompt_chunk_plan(plan, 20000, 6500, 100, 7000, 6000, chunk, chunk_err));
    CHECK(chunk.absorb);
    CHECK(chunk.update_floor);
    CHECK(chunk.floor == 7000);
    CHECK(strata::nemochonk::dflash2_prompt_chunk_plan(plan, 0xFFFFFFFFu, 0xFFFFFFFEu, 1, 0, 0, chunk, chunk_err));
    CHECK(chunk.keep_from == 0xFFFFFFFFu - 16400u);
    CHECK(chunk.absorb);
    CHECK(chunk.update_floor);
    CHECK(chunk.floor == 0xFFFFFFFEu);

    std::puts("[PASS 1/5] published config.json accepted, geometry pinned.");
}

void expect_reject(const char* what, const std::string& text, const char* needle) {
    Dflash2Config cfg;
    std::string err;
    if (strata::nemochonk::dflash2_config_parse(text, cfg, err)) {
        std::fprintf(stderr, "FAIL %s: accepted, want rejection\n", what);
        ++g_failures;
        return;
    }
    if (err.find(needle) == std::string::npos) {
        std::fprintf(stderr, "FAIL %s: message \"%s\" lacks \"%s\"\n", what, err.c_str(), needle);
        ++g_failures;
    }
}

void expect_span_plan_reject(const char* what, const Dflash2Config& cfg, const char* needle) {
    strata::nemochonk::Dflash2SpanRingPlan plan;
    plan.layers = -1;
    std::string err;
    if (strata::nemochonk::dflash2_span_ring_plan(cfg, plan, err)) {
        std::fprintf(stderr, "FAIL %s: span plan accepted, want rejection\n", what);
        ++g_failures;
        return;
    }
    if (err.find(needle) == std::string::npos) {
        std::fprintf(stderr, "FAIL %s: message \"%s\" lacks \"%s\"\n", what, err.c_str(), needle);
        ++g_failures;
    }
    CHECK(plan.layers == -1);
}

void expect_prompt_chunk_reject(const char* what, const strata::nemochonk::Dflash2SpanRingPlan& plan,
                                uint32_t prompt_len, uint32_t chunk_start, uint32_t chunk_rows,
                                const char* needle) {
    strata::nemochonk::Dflash2PromptChunkPlan chunk;
    chunk.keep_from = 0xDEADu;
    std::string err;
    if (strata::nemochonk::dflash2_prompt_chunk_plan(plan, prompt_len, chunk_start, chunk_rows, 0, 0, chunk, err)) {
        std::fprintf(stderr, "FAIL %s: prompt chunk plan accepted, want rejection\n", what);
        ++g_failures;
        return;
    }
    if (err.find(needle) == std::string::npos) {
        std::fprintf(stderr, "FAIL %s: message \"%s\" lacks \"%s\"\n", what, err.c_str(), needle);
        ++g_failures;
    }
    CHECK(chunk.keep_from == 0xDEADu);
}

void test_rejections() {
    struct Case {
        const char* what;
        const char* from;
        const char* to;
        const char* needle;
    };
    const Case cases[] = {
        // Unsupported settings.
        {"tap_mode", "\"tap_mode\": \"block_readout\"", "\"tap_mode\": \"token_readout\"", "tap_mode"},
        {"block_size", "\"block_size\": 16,", "\"block_size\": 8,", "block_size"},
        {"conv_group_size", "\"conv_group_size\": 16,", "\"conv_group_size\": 8,", "conv_group_size"},
        {"conv_kernel_size", "\"conv_kernel_size\": 4,", "\"conv_kernel_size\": 2,", "conv_kernel_size"},
        {"selector_rank", "\"selector_rank\": 256,", "\"selector_rank\": 128,", "selector_rank"},
        {"selector_top_k", "\"selector_top_k\": 32,", "\"selector_top_k\": 16,", "selector_top_k"},
        {"reordered taps", "      0,\n      10,\n      19,\n      29,\n      39\n", "      39,\n      10,\n      19,\n      29,\n      0\n", "target_layer_ids"},
        {"hidden_size", "\"hidden_size\": 3072,", "\"hidden_size\": 4096,", "hidden_size"},
        {"intermediate_size", "\"intermediate_size\": 12288,", "\"intermediate_size\": 8192,", "intermediate_size"},
        {"num_attention_heads", "\"num_attention_heads\": 24,", "\"num_attention_heads\": 16,", "num_attention_heads"},
        {"num_key_value_heads", "\"num_key_value_heads\": 8,", "\"num_key_value_heads\": 4,", "num_key_value_heads"},
        {"head_dim", "\"head_dim\": 128,", "\"head_dim\": 256,", "head_dim"},
        {"num_hidden_layers", "\"num_hidden_layers\": 5,", "\"num_hidden_layers\": 6,", "num_hidden_layers"},
        {"num_target_layers", "\"num_target_layers\": 40,", "\"num_target_layers\": 39,", "num_target_layers"},
        {"vocab_size", "\"vocab_size\": 262144\n", "\"vocab_size\": 32000\n", "vocab_size"},
        {"draft_vocab_size", "\"draft_vocab_size\": 262144,", "\"draft_vocab_size\": 32000,", "draft_vocab_size"},
        {"max_position_embeddings", "\"max_position_embeddings\": 1048576,", "\"max_position_embeddings\": 32768,", "max_position_embeddings"},
        {"sliding_window", "\"sliding_window\": 4096,", "\"sliding_window\": 8192,", "sliding_window"},
        {"rms_norm_eps", "\"rms_norm_eps\": 1e-06,", "\"rms_norm_eps\": 1e-05,", "rms_norm_eps"},
        {"rope_theta", "\"rope_theta\": 10000.0,", "\"rope_theta\": 500000.0,", "rope_theta"},
        {"rope_type", "\"rope_type\": \"default\"", "\"rope_type\": \"linear\"", "rope_type"},
        {"is_causal", "\"is_causal\": false,", "\"is_causal\": true,", "is_causal"},
        {"attention_bias", "\"attention_bias\": false,", "\"attention_bias\": true,", "attention_bias"},
        {"tie_word_embeddings", "\"tie_word_embeddings\": false,", "\"tie_word_embeddings\": true,", "tie_word_embeddings"},
        {"dtype", "\"dtype\": \"bfloat16\",", "\"dtype\": \"float16\",", "dtype"},
        {"hidden_act", "\"hidden_act\": \"silu\",", "\"hidden_act\": \"gelu\",", "hidden_act"},
        {"architectures", "\"DFlash2DraftModel\"", "\"OtherDraft\"", "architectures"},
        {"model_type", "\"model_type\": \"qwen3\",", "\"model_type\": \"qwen2\",", "model_type"},
        {"dflash_config", "\"dflash_config\": {", "\"dflash_cfg\": {", "dflash_config"},
        {"no_rope_layers", "\"no_rope_layers\": [", "\"no_rope_layers\": [1,", "no_rope_layers"},
        {"use_sliding_window", "\"use_sliding_window\": true,", "\"use_sliding_window\": false,", "use_sliding_window"},
        {"full attention layer", "    \"full_attention\"\n", "    \"sliding_attention\"\n", "layer_types[4]"},
        // Number handling: out of range, non-integral, malformed and non-finite tokens.
        {"int overflow", "\"block_size\": 16,", "\"block_size\": 4294967312,", "out of int range: block_size"},
        {"negative int overflow", "\"block_size\": 16,", "\"block_size\": -4294967280,", "out of int range: block_size"},
        {"array element overflow", "      0,\n      10,", "      4294967296,\n      10,", "out of int range in target_layer_ids"},
        {"non-integral", "\"block_size\": 16,", "\"block_size\": 16.5,", "not an integer: block_size"},
        {"infinite integer", "\"block_size\": 16,", "\"block_size\": 1e999,", "not an integer: block_size"},
        {"infinite float", "\"rms_norm_eps\": 1e-06,", "\"rms_norm_eps\": 1e999,", "not a finite number: rms_norm_eps"},
        {"broken number token", "\"block_size\": 16,", "\"block_size\": 1-2,", "at offset"},
        {"lone minus", "\"block_size\": 16,", "\"block_size\": -,", "bad number"},
        {"nan literal", "\"block_size\": 16,", "\"block_size\": nan,", "bad literal"},
        // JSON structure: duplicate keys, trailing text, truncation.
        {"duplicate key", "\"hidden_size\": 3072,", "\"hidden_size\": 3072,\n  \"hidden_size\": 4096,", "duplicate key: hidden_size"},
        {"duplicate nested key", "\"block_size\": 16,", "\"block_size\": 16,\n    \"block_size\": 8,", "duplicate key: block_size"},
    };

    for (const Case& c : cases) {
        std::string text = kPublishedConfig;
        if (!replace_once(text, c.from, c.to)) {
            std::fprintf(stderr, "FAIL %s: fixture mutation not applicable\n", c.what);
            ++g_failures;
            continue;
        }
        expect_reject(c.what, text, c.needle);
    }

    expect_reject("synthetic block-8 draft", kSyntheticSmallConfig, "architectures");
    expect_reject("truncated json", std::string(kPublishedConfig).substr(0, 64), "at offset");
    expect_reject("empty json", "", "at offset");
    expect_reject("trailing brace", std::string(kPublishedConfig) + "}", "trailing text");
    expect_reject("trailing object", std::string(kPublishedConfig) + "{\"hidden_size\": 0}", "trailing text");
    expect_reject("trailing garbage closing brace", std::string(kPublishedConfig) + " garbage }", "trailing text");

    // final_logit_softcapping is pinned to the published 0.0; anything else is
    // refused instead of being ignored.
    {
        struct SoftcapCase { const char* what; const char* value; const char* needle; };
        const SoftcapCase nested[] = {
            {"non-zero softcapping", "30.0", "unsupported final_logit_softcapping 30"},
            {"negative softcapping", "-1", "unsupported final_logit_softcapping -1"},
            {"infinite softcapping", "1e999", "final_logit_softcapping is not a finite number"},
            {"string softcapping", "\"30.0\"", "final_logit_softcapping is not a number or null"},
            {"bool softcapping", "true", "final_logit_softcapping is not a number or null"},
            {"array softcapping", "[0]", "final_logit_softcapping is not a number or null"},
            {"object softcapping", "{}", "final_logit_softcapping is not a number or null"},
        };
        for (const SoftcapCase& c : nested) {
            std::string text = kPublishedConfig;
            if (!replace_once(text, "\"mask_token_id\": 999,",
                              std::string("\"final_logit_softcapping\": ") + c.value +
                                  ",\n    \"mask_token_id\": 999,")) {
                std::fprintf(stderr, "FAIL %s: fixture mutation not applicable\n", c.what);
                ++g_failures;
                continue;
            }
            expect_reject(c.what, text, c.needle);
        }
        std::string root = kPublishedConfig;
        CHECK(replace_once(root, "\"model_type\": \"qwen3\",",
                           "\"final_logit_softcapping\": 30.0,\n  \"model_type\": \"qwen3\","));
        expect_reject("root non-zero softcapping", root, "unsupported root final_logit_softcapping 30");
    }

    Dflash2Config good;
    if (parse_published(good)) {
        {
            Dflash2Config bad = good;
            bad.block_size = 8;
            expect_span_plan_reject("span block_size", bad, "block_size");
        }
        {
            Dflash2Config bad = good;
            bad.sliding_window = 8192;
            expect_span_plan_reject("span sliding_window", bad, "sliding_window");
        }
        {
            Dflash2Config bad = good;
            bad.num_hidden_layers = 4;
            expect_span_plan_reject("span layer count", bad, "layer schedule");
        }
        {
            Dflash2Config bad = good;
            bad.layer_types[4] = "sliding_attention";
            expect_span_plan_reject("span missing full layer", bad, "layer_types[4]");
        }
        {
            Dflash2Config bad = good;
            bad.layer_types[0] = "full_attention";
            expect_span_plan_reject("span early full layer", bad, "layer_types[0]");
        }
        {
            Dflash2Config bad = good;
            bad.layer_types.push_back("sliding_attention");
            expect_span_plan_reject("span layer_types length", bad, "layer schedule");
        }

        strata::nemochonk::Dflash2SpanRingPlan plan;
        std::string plan_err;
        if (strata::nemochonk::dflash2_span_ring_plan(good, plan, plan_err)) {
            strata::nemochonk::Dflash2SpanRingPlan empty;
            expect_prompt_chunk_reject("prompt uninitialized plan", empty, 100, 0, 1, "not initialized");
            strata::nemochonk::Dflash2SpanRingPlan negative_keep = plan;
            negative_keep.keep_window = -1;
            expect_prompt_chunk_reject("prompt negative keep window", negative_keep, 100, 0, 1, "not initialized");
            expect_prompt_chunk_reject("prompt zero rows", plan, 100, 0, 0, "chunk rows");
            expect_prompt_chunk_reject("prompt start past len", plan, 100, 101, 1, "chunk start");
            expect_prompt_chunk_reject("prompt chunk past len", plan, 100, 50, 51, "chunk extends");
            expect_prompt_chunk_reject("prompt end overflow", plan, 0xFFFFFFFEu, 0xFFFFFFFEu, 2, "chunk extends");
        } else {
            std::fprintf(stderr, "FAIL span plan for good config: %s\n", plan_err.c_str());
            ++g_failures;
        }
    }

    std::puts("[PASS 2/5] unsupported settings, malformed/out-of-range numbers, duplicate keys and trailing text rejected.");
}

void test_manifest_derivation() {
    Dflash2Config cfg;
    if (!parse_published(cfg)) return;

    const auto expected = strata::nemochonk::dflash2_expected_tensors(cfg);
    CHECK(expected.size() == 81);

    std::vector<std::pair<std::string, std::vector<int64_t>>> got;
    got.reserve(expected.size());
    for (const Dflash2TensorSpec& s : expected) got.emplace_back(s.name, s.shape);

    std::vector<std::pair<std::string, std::vector<int64_t>>> want;
    for (const ManifestRow& r : kArtifactManifest) want.emplace_back(r.name, r.shape);

    if (got.size() != want.size()) {
        std::fprintf(stderr, "FAIL manifest size: got %zu, want %zu\n", got.size(), want.size());
        ++g_failures;
    }

    std::sort(got.begin(), got.end());
    std::sort(want.begin(), want.end());

    const size_t n = std::min(got.size(), want.size());
    for (size_t i = 0; i < n; ++i) {
        if (got[i].first != want[i].first) {
            std::fprintf(stderr, "FAIL manifest name at %zu: got \"%s\", want \"%s\"\n", i, got[i].first.c_str(), want[i].first.c_str());
            ++g_failures;
        } else if (got[i].second != want[i].second) {
            std::fprintf(stderr, "FAIL manifest shape of \"%s\": got [%lld, %lld], want [%lld, %lld]\n", got[i].first.c_str(),
                         (long long)got[i].second[0], (long long)got[i].second[1],
                         (long long)want[i].second[0], (long long)want[i].second[1]);
            ++g_failures;
        }
    }

    uint64_t bytes = 0;
    for (size_t i = 0; i < expected.size(); ++i) {
        uint64_t elems = 1;
        for (int64_t d : expected[i].shape) elems *= (uint64_t)d;
        bytes += elems * 2;
    }
    CHECK(bytes == 1843440128ULL);

    std::puts("[PASS 3/5] derived manifest equals the verified checkpoint manifest (81 tensors).");
}

struct Entry {
    std::string name;
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t bytes = 0;
};

std::vector<Entry> default_entries(const Dflash2Config& cfg) {
    std::vector<Entry> entries;
    for (const Dflash2TensorSpec& s : strata::nemochonk::dflash2_expected_tensors(cfg)) {
        Entry e;
        e.name = s.name;
        e.dtype = "BF16";
        e.shape = s.shape;
        uint64_t elems = 1;
        for (int64_t d : s.shape) elems *= (uint64_t)d;
        e.bytes = elems * 2;
        entries.push_back(std::move(e));
    }
    return entries;
}

std::string build_header(const std::vector<Entry>& entries) {
    std::string h = "{";
    uint64_t off = 0;
    for (size_t i = 0; i < entries.size(); ++i) {
        const Entry& e = entries[i];
        if (i) h += ",";
        h += "\"" + e.name + "\":{\"dtype\":\"" + e.dtype + "\",\"shape\":[";
        for (size_t k = 0; k < e.shape.size(); ++k) {
            if (k) h += ",";
            h += std::to_string(e.shape[k]);
        }
        h += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off + e.bytes) + "]}";
        off += e.bytes;
    }
    return h + "}";
}

uint64_t total_bytes(const std::vector<Entry>& entries) {
    uint64_t t = 0;
    for (const Entry& e : entries) t += e.bytes;
    return t;
}

bool write_raw(const fs::path& file, const std::string& header, uint64_t data_bytes) {
    const uint64_t n = header.size();
    std::ofstream f(file, std::ios::binary | std::ios::trunc);
    if (!f) return false;
    char len8[8];
    for (int i = 0; i < 8; ++i) len8[i] = (char)((n >> (8 * i)) & 0xff);
    f.write(len8, 8);
    f.write(header.data(), (std::streamsize)header.size());
    f.close();
    std::error_code ec;
    fs::resize_file(file, 8 + n + data_bytes, ec);
    return !ec;
}

bool write_fixture(const fs::path& file, const std::vector<Entry>& entries) {
    return write_raw(file, build_header(entries), total_bytes(entries));
}

bool validate_dir(const fs::path& dir, const Dflash2Config& cfg, Dflash2CheckpointReport& rep, std::string& err) {
    return strata::nemochonk::dflash2_checkpoint_open_validate(dir.string(), cfg, rep, err);
}

bool prepare_dir(const fs::path& dir) {
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir, ec);
    return !ec;
}

// Reduced synthetic geometry: same tensor set and same structural rules as the
// published draft, sized to a few KB so the fixture is portable. Fields are set
// directly because the parser (correctly) accepts only the published config.
Dflash2Config small_config() {
    Dflash2Config c;
    c.block_size = 16;
    c.conv_group_size = 4;
    c.conv_kernel_size = 2;
    c.mask_token_id = 3;
    c.selector_rank = 8;
    c.selector_top_k = 4;
    c.target_layer_ids = {0, 4};
    c.num_target_layers = 40;
    c.hidden_size = 32;
    c.intermediate_size = 48;
    c.num_attention_heads = 4;
    c.num_key_value_heads = 2;
    c.head_dim = 8;
    c.num_hidden_layers = 1;
    c.vocab_size = 16;
    c.draft_vocab_size = 16;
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
    c.layer_types = {"full_attention"};
    c.no_rope_layers = {0};
    return c;
}

void test_checkpoint_validation(const fs::path& scratch) {
    const Dflash2Config cfg = small_config();

    std::error_code ec;
    const fs::path dir = scratch / "manifest";
    if (!prepare_dir(dir)) {
        std::fprintf(stderr, "SKIP 4/5: cannot create %s\n", dir.string().c_str());
        return;
    }

    const fs::path file = dir / "model.safetensors";
    Dflash2CheckpointReport rep;
    std::string err;
    const auto base = default_entries(cfg);
    CHECK(base.size() == 21);
    CHECK(cfg.conv_width() == 32);
    CHECK(cfg.q_width() == 32);
    CHECK(cfg.kv_width() == 16);

    // Positive: a header matching the geometry is accepted and bound.
    if (!write_fixture(file, base)) {
        std::fprintf(stderr, "SKIP 4/5: cannot create the fixture under %s\n", dir.string().c_str());
        fs::remove_all(dir, ec);
        return;
    }
    CHECK(validate_dir(dir, cfg, rep, err));
    if (!err.empty()) std::fprintf(stderr, "unexpected error: %s\n", err.c_str());
    CHECK(rep.tensors.size() == 21);
    CHECK(rep.total_bytes == total_bytes(base));
    CHECK(rep.tensors.front().shape == (std::vector<int64_t>{32, 64}));

    // Positive: the shared header reader still accepts a space-padded header
    // (the reference writer pads), __metadata__ and unknown per-tensor fields, and
    // a manifest split over several shards.
    {
        const fs::path pdir = scratch / "padded";
        CHECK(prepare_dir(pdir));
        CHECK(write_raw(pdir / "model.safetensors", build_header(base) + "        ", total_bytes(base)));
        err.clear();
        CHECK(validate_dir(pdir, cfg, rep, err));
    }
    {
        const fs::path sdir = scratch / "shards_ok";
        CHECK(prepare_dir(sdir));
        const std::vector<Entry> first(base.begin(), base.begin() + 9);
        const std::vector<Entry> second(base.begin() + 9, base.end());
        CHECK(write_fixture(sdir / "model-00001-of-00002.safetensors", first));
        CHECK(write_fixture(sdir / "model-00002-of-00002.safetensors", second));
        // An empty shard (header {} with no data section) is valid in the reference reader
        // and must not disturb the merged manifest.
        CHECK(write_raw(sdir / "zzz-empty.safetensors", "{}", 0));
        err.clear();
        CHECK(validate_dir(sdir, cfg, rep, err));
        CHECK(rep.tensors.size() == 21);
        CHECK(rep.total_bytes == total_bytes(base));
    }
    {
        const fs::path mdir = scratch / "metadata";
        CHECK(prepare_dir(mdir));
        const std::string header =
            "{\"__metadata__\":{\"format\":\"pt\",\"note\":[1,2]},"
            "\"a\":{\"dtype\":\"BF16\",\"shape\":[4],\"data_offsets\":[0,8]},"
            "\"b\":{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[8,16],\"extra\":true}}";
        CHECK(write_raw(mdir / "model.safetensors", header, 16));
        strata::nemochonk::SafetensorsDir probe;
        std::string perr;
        CHECK(probe.open(mdir.string(), perr));
        CHECK(probe.find("a") != nullptr);
        CHECK(probe.find("b") != nullptr);
        CHECK(probe.find("a") != nullptr && probe.find("a")->nbytes == 8);
        CHECK(probe.find("b") != nullptr && probe.find("b")->nbytes == 8);
    }

    // A config that does not declare bfloat16 must not be paired with a BF16 file.
    {
        Dflash2Config f32 = cfg;
        f32.dtype = "float32";
        CHECK(write_fixture(file, base));
        err.clear();
        CHECK(!validate_dir(dir, f32, rep, err));
        CHECK(err.find("unsupported config dtype") != std::string::npos);
    }

    // Missing tensor.
    {
        auto e = base;
        e.erase(e.begin());
        CHECK(write_fixture(file, e));
        err.clear();
        CHECK(!validate_dir(dir, cfg, rep, err));
        CHECK(err.find("missing tensor: fc.weight") != std::string::npos);
    }

    // Mis-shaped tensor.
    {
        auto e = base;
        e[0].shape = {32, 62};
        e[0].bytes = 32ULL * 62ULL * 2;
        CHECK(write_fixture(file, e));
        err.clear();
        CHECK(!validate_dir(dir, cfg, rep, err));
        CHECK(err.find("shape mismatch for fc.weight") != std::string::npos);
    }

    // Any non-BF16 dtype is rejected even when the payload is self-consistent: the
    // config pins bfloat16, so an F32/F16 file is a different artifact.
    {
        auto e = base;
        e[5].dtype = "F32";  // norm.weight
        e[5].bytes = 32 * 4;
        CHECK(write_fixture(file, e));
        err.clear();
        CHECK(!validate_dir(dir, cfg, rep, err));
        CHECK(err.find("unsupported dtype for norm.weight: F32") != std::string::npos);
    }
    {
        auto e = base;
        e[4].dtype = "F16";  // hidden_norm.weight
        CHECK(write_fixture(file, e));
        err.clear();
        CHECK(!validate_dir(dir, cfg, rep, err));
        CHECK(err.find("unsupported dtype for hidden_norm.weight: F16") != std::string::npos);
    }

    // Declared BF16 payload disagrees with the element count.
    {
        auto e = base;
        e[5].bytes = 32 * 4;  // norm.weight: BF16 declared, 4 bytes per element
        CHECK(write_fixture(file, e));
        err.clear();
        CHECK(!validate_dir(dir, cfg, rep, err));
        CHECK(err.find("payload size mismatch for norm.weight") != std::string::npos);
    }

    // Unexpected extra tensor.
    {
        auto e = base;
        Entry extra;
        extra.name = "extra.weight";
        extra.dtype = "BF16";
        extra.shape = {32, 32};
        extra.bytes = 32ULL * 32ULL * 2;
        e.push_back(extra);
        CHECK(write_fixture(file, e));
        err.clear();
        CHECK(!validate_dir(dir, cfg, rep, err));
        CHECK(err.find("unexpected tensor: extra.weight") != std::string::npos);
    }

    // Duplicate tensor name inside one header.
    {
        auto e = base;
        e[1].name = e[0].name;
        CHECK(write_fixture(file, e));
        err.clear();
        CHECK(!validate_dir(dir, cfg, rep, err));
        CHECK(err.find("duplicate tensor name in header") != std::string::npos);
    }

    // Truncated data section: the reader must not accept a declared payload that
    // extends past the end of the shard.
    {
        CHECK(write_fixture(file, base));
        const uint64_t full = 8 + build_header(base).size() + total_bytes(base);
        std::error_code tec;
        fs::resize_file(file, full - 1, tec);
        CHECK(!tec);
        err.clear();
        CHECK(!validate_dir(dir, cfg, rep, err));
        CHECK(!err.empty());
    }

    // Unclaimed trailing bytes in the checkpoint file itself.
    {
        CHECK(write_fixture(file, base));
        const uint64_t full = 8 + build_header(base).size() + total_bytes(base);
        std::error_code tec;
        fs::resize_file(file, full + 8, tec);
        CHECK(!tec);
        err.clear();
        CHECK(!validate_dir(dir, cfg, rep, err));
        CHECK(err.find("unclaimed trailing bytes") != std::string::npos);
    }

    // Malformed numeric offsets must be header errors, not exceptions: the
    // safetensors header reader is called directly by wan_vae.cu, the inkling loader
    // and the metal loop adapter, none of which catch.
    {
        struct BadNumber {
            const char* what;
            const char* header;
            const char* needle;
        };
        const BadNumber bad[] = {
            {"lone minus", "{\"a\":{\"dtype\":\"BF16\",\"shape\":[4],\"data_offsets\":[-,8]}}",
             "bad data_offsets: number expected"},
            {"oversized integer",
             "{\"a\":{\"dtype\":\"BF16\",\"shape\":[4],\"data_offsets\":[0,18446744073709551616]}}",
             "bad data_offsets: integer out of range"},
        };
        const fs::path ndir = scratch / "bad_number";
        CHECK(prepare_dir(ndir));
        for (const BadNumber& b : bad) {
            CHECK(write_raw(ndir / "model.safetensors", b.header, 8));
            bool threw = false;
            std::string serr;
            try {
                strata::image::StFile st;
                serr = strata::image::st_read_header((ndir / "model.safetensors").string(), st);
            } catch (...) {
                threw = true;
            }
            if (threw) std::fprintf(stderr, "FAIL %s: st_read_header threw\n", b.what);
            CHECK(!threw);
            if (serr.find(b.needle) == std::string::npos)
                std::fprintf(stderr, "FAIL %s: message \"%s\" lacks \"%s\"\n", b.what, serr.c_str(), b.needle);
            CHECK(serr.find(b.needle) != std::string::npos);
            err.clear();
            CHECK(!validate_dir(ndir, cfg, rep, err));
            CHECK(err.find(b.needle) != std::string::npos);
        }
    }

    // Over-deep __metadata__ nesting is a header error, not a stack overflow.
    {
        const fs::path ddir = scratch / "deep_metadata";
        CHECK(prepare_dir(ddir));
        std::string header = "{\"__metadata__\":";
        for (int k = 0; k < 200; ++k) header += "[";
        header += "1";
        for (int k = 0; k < 200; ++k) header += "]";
        header += ",\"a\":{\"dtype\":\"BF16\",\"shape\":[4],\"data_offsets\":[0,8]}}";
        CHECK(write_raw(ddir / "model.safetensors", header, 8));
        bool threw = false;
        std::string serr;
        try {
            strata::image::StFile st;
            serr = strata::image::st_read_header((ddir / "model.safetensors").string(), st);
        } catch (...) {
            threw = true;
        }
        if (threw) std::fprintf(stderr, "FAIL deep metadata: st_read_header threw\n");
        CHECK(!threw);
        CHECK(serr.find("value nesting too deep") != std::string::npos);
        err.clear();
        CHECK(!validate_dir(ddir, cfg, rep, err));
    }

    // A tensor entry that repeats a field is malformed, as in the reference reader.
    {
        const fs::path fdir = scratch / "dup_field";
        CHECK(prepare_dir(fdir));
        const std::string header =
            "{\"a\":{\"dtype\":\"BF16\",\"shape\":[4],\"data_offsets\":[0,8],\"dtype\":\"F32\"}}";
        CHECK(write_raw(fdir / "model.safetensors", header, 8));
        err.clear();
        CHECK(!validate_dir(fdir, cfg, rep, err));
        CHECK(err.find("duplicate field dtype") != std::string::npos);
    }

    // A hole in the data section, at the front and in the middle.
    {
        const fs::path gdir = scratch / "gap";
        CHECK(prepare_dir(gdir));
        const std::string leading = "{\"a\":{\"dtype\":\"BF16\",\"shape\":[4],\"data_offsets\":[8,16]}}";
        CHECK(write_raw(gdir / "model.safetensors", leading, 16));
        err.clear();
        CHECK(!validate_dir(gdir, cfg, rep, err));
        CHECK(err.find("gap in tensor data") != std::string::npos);

        const std::string middle =
            "{\"a\":{\"dtype\":\"BF16\",\"shape\":[4],\"data_offsets\":[0,8]},"
            "\"b\":{\"dtype\":\"BF16\",\"shape\":[4],\"data_offsets\":[16,24]}}";
        CHECK(write_raw(gdir / "model.safetensors", middle, 24));
        err.clear();
        CHECK(!validate_dir(gdir, cfg, rep, err));
        CHECK(err.find("gap in tensor data") != std::string::npos);
    }

    // Overlapping payload ranges in one header.
    {
        const fs::path odir = scratch / "overlap";
        CHECK(prepare_dir(odir));
        const std::string header =
            "{\"a\":{\"dtype\":\"BF16\",\"shape\":[1024],\"data_offsets\":[0,2048]},"
            "\"b\":{\"dtype\":\"BF16\",\"shape\":[1024],\"data_offsets\":[0,2048]}}";
        CHECK(write_raw(odir / "model.safetensors", header, 2048));
        err.clear();
        CHECK(!validate_dir(odir, cfg, rep, err));
        CHECK(err.find("overlapping") != std::string::npos);
    }

    // Coverage of the data section. These are the reference reader's answers, measured
    // against safetensors 0.7.0: unclaimed trailing bytes are rejected ("file not fully
    // covered"), a zero-size tensor at the start or end is valid, and one inside another
    // tensor's range is invalid.
    {
        struct CoverCase {
            const char* what;
            const char* header;
            uint64_t data_bytes;
            bool accept;
            const char* needle;
        };
        const CoverCase cases[] = {
            {"trailing after the last tensor",
             "{\"a\":{\"dtype\":\"BF16\",\"shape\":[4],\"data_offsets\":[0,8]}}", 16, false,
             "unclaimed trailing bytes"},
            {"empty header with data", "{}", 8, false, "unclaimed trailing bytes"},
            {"zero-size at the end",
             "{\"a\":{\"dtype\":\"BF16\",\"shape\":[4],\"data_offsets\":[0,8]},"
             "\"z\":{\"dtype\":\"BF16\",\"shape\":[0],\"data_offsets\":[8,8]}}", 8, true, ""},
            {"zero-size before the first tensor",
             "{\"z\":{\"dtype\":\"BF16\",\"shape\":[0],\"data_offsets\":[0,0]},"
             "\"a\":{\"dtype\":\"BF16\",\"shape\":[4],\"data_offsets\":[0,8]}}", 8, true, ""},
            {"two zero-size tensors",
             "{\"y\":{\"dtype\":\"BF16\",\"shape\":[0],\"data_offsets\":[0,0]},"
             "\"z\":{\"dtype\":\"BF16\",\"shape\":[0],\"data_offsets\":[0,0]}}", 0, true, ""},
            {"empty header without data", "{}", 0, true, ""},
            {"zero-size inside another tensor",
             "{\"a\":{\"dtype\":\"BF16\",\"shape\":[8],\"data_offsets\":[0,16]},"
             "\"z\":{\"dtype\":\"BF16\",\"shape\":[0],\"data_offsets\":[8,8]}}", 16, false,
             "overlapping"},
        };
        const fs::path cdir = scratch / "coverage";
        CHECK(prepare_dir(cdir));
        for (const CoverCase& c : cases) {
            CHECK(write_raw(cdir / "model.safetensors", c.header, c.data_bytes));
            strata::nemochonk::SafetensorsDir probe;
            std::string perr;
            const bool ok = probe.open(cdir.string(), perr);
            if (ok != c.accept) {
                std::fprintf(stderr, "FAIL %s: open returned %d (%s), want %d\n", c.what, (int)ok,
                             perr.c_str(), (int)c.accept);
                ++g_failures;
                continue;
            }
            if (!c.accept && perr.find(c.needle) == std::string::npos) {
                std::fprintf(stderr, "FAIL %s: message \"%s\" lacks \"%s\"\n", c.what, perr.c_str(), c.needle);
                ++g_failures;
            }
        }
    }

    // Trailing bytes inside the declared header length.
    {
        const fs::path tdir = scratch / "header_trailing";
        CHECK(prepare_dir(tdir));
        CHECK(write_raw(tdir / "model.safetensors", build_header(base) + " x", total_bytes(base)));
        err.clear();
        CHECK(!validate_dir(tdir, cfg, rep, err));
        CHECK(err.find("trailing bytes after the header object") != std::string::npos);
    }

    // The same tensor defined in two shards.
    {
        const fs::path ddir = scratch / "dup_shards";
        CHECK(prepare_dir(ddir));
        CHECK(write_fixture(ddir / "model.safetensors", base));
        CHECK(write_fixture(ddir / "zzz.safetensors", base));
        err.clear();
        CHECK(!validate_dir(ddir, cfg, rep, err));
        CHECK(err.find("duplicate tensor name across shards") != std::string::npos);
    }

    std::puts("[PASS 4/5] header validator accepts the manifest (and empty shards, zero-size tensors, padded headers) and rejects shape/dtype/size drift, extras, duplicate names and fields, gaps, overlaps, unclaimed trailing data, bad integers, deep nesting and trailing header bytes.");
}

void test_verified_artifact() {
    const char* env = std::getenv("NEMOCHONK_DFLASH2_ARTIFACT_DIR");
    const fs::path dir = env ? fs::path(env) : fs::path("/mnt/srcds/ai/NemoChonk-Nano-95B-A7B-DFlash2");
    std::error_code ec;
    if (!fs::exists(dir / "config.json", ec)) {
        std::printf("SKIP 5/5: no artifact config.json at %s\n", dir.string().c_str());
        return;
    }

    bool any_shard = false;
    for (const auto& ent : fs::directory_iterator(dir, ec)) {
        if (ent.is_regular_file(ec) && ent.path().extension() == ".safetensors") any_shard = true;
    }
    if (!any_shard) {
        std::fprintf(stderr, "FAIL artifact layout at %s: config.json without any .safetensors shard\n", dir.string().c_str());
        ++g_failures;
        return;
    }

    Dflash2Config cfg;
    std::string err;
    if (!strata::nemochonk::dflash2_config_load((dir / "config.json").string(), cfg, err)) {
        std::fprintf(stderr, "FAIL artifact config: %s\n", err.c_str());
        ++g_failures;
        return;
    }
    Dflash2CheckpointReport rep;
    if (!strata::nemochonk::dflash2_checkpoint_open_validate(dir.string(), cfg, rep, err)) {
        std::fprintf(stderr, "FAIL artifact header: %s\n", err.c_str());
        ++g_failures;
        return;
    }
    CHECK(rep.tensors.size() == 81);
    CHECK(rep.total_bytes == 1843440128ULL);
    std::printf("[PASS 5/5] artifact at %s matches structurally (config + safetensors header: %zu tensors, %llu bytes); weight bytes not read.\n",
                dir.string().c_str(), rep.tensors.size(), (unsigned long long)rep.total_bytes);
}

}  // namespace

int main() {
    const fs::path scratch = fs::path(NEMOCHONK_TEST_FIXTURE_DIR) / "dflash2_config_scratch";

    test_published_config();
    test_rejections();
    test_manifest_derivation();
    test_checkpoint_validation(scratch);
    test_verified_artifact();

    std::error_code ec;
    fs::remove_all(scratch, ec);

    if (g_failures != 0) {
        std::fprintf(stderr, "FAIL: test_dflash2_config (%d failed checks)\n", g_failures);
        return 1;
    }
    std::puts("PASS: test_dflash2_config");
    return 0;
}
