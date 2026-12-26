// engine/include/strata/nemochonk/nc_dflash2_config.hpp
//
// Host-only (CUDA-free) reader, validator and span/ring planner for the DFlash2
// drafter config.json published with NemoChonk-Nano-95B-A7B-DFlash2 (DFlash2DraftModel).
//
// Scope: the published draft checkpoint only. Every setting the draft forward pass
// depends on is pinned to the published value, so a different variant is rejected
// here instead of loading into a geometry the kernels do not implement. Values the
// pass does not read (token ids, dropout, cache flags) are accepted and ignored.
//
// JSON is parsed by engine/src/mgpu/json_lite.hpp, the in-tree strict parser: it
// consumes the whole text, rejects trailing text, and only accepts a number token
// whose entire prefix parses. ling32_json.hpp was not used because it stops after
// the first value and treats any digit run as an integer. The parser is included
// as-is.
//
// Integer fields are validated as exact doubles within int range (the parser holds
// numbers as doubles, and every accepted value here is below 2^53). Non-canonical
// but numerically exact literals such as 016 or 0x10 are accepted as their value,
// which cannot select a different configuration: the value must still equal the
// pinned constant. No new configuration format is introduced.
#pragma once

#include <climits>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

// json_lite.hpp uses uint64_t without including <cstdint>, so the standard headers
// above come first.
#include "../../../src/mgpu/json_lite.hpp"

namespace strata::nemochonk {

// Supported drafting readout. block_readout is the only mode with a verified
// checkpoint and kernel path; token-level readouts need their own loaders.
enum class Dflash2TapMode : uint8_t {
    BlockReadout = 0,
};

// Published geometry of NemoChonk-Nano-95B-A7B-DFlash2.
inline constexpr int nc_dflash2_block_size = 16;
inline constexpr int nc_dflash2_conv_group_size = 16;
inline constexpr int nc_dflash2_conv_kernel_size = 4;
inline constexpr int nc_dflash2_selector_rank = 256;
inline constexpr int nc_dflash2_selector_top_k = 32;
inline constexpr int nc_dflash2_hidden_size = 3072;
inline constexpr int nc_dflash2_intermediate_size = 12288;
inline constexpr int nc_dflash2_attention_heads = 24;
inline constexpr int nc_dflash2_key_value_heads = 8;
inline constexpr int nc_dflash2_head_dim = 128;
inline constexpr int nc_dflash2_layers = 5;
inline constexpr int nc_dflash2_target_layers = 40;
inline constexpr int nc_dflash2_vocab_size = 262144;
inline constexpr int nc_dflash2_max_positions = 1048576;
inline constexpr int nc_dflash2_sliding_window = 4096;
inline constexpr int nc_dflash2_global_window = 16384;
inline constexpr int nc_dflash2_key_block = 128;
inline constexpr int nc_dflash2_target_taps[] = {0, 10, 19, 29, 39};

struct Dflash2Config {
    Dflash2TapMode tap_mode = Dflash2TapMode::BlockReadout;

    // dflash_config
    int block_size = 0;
    int conv_group_size = 0;
    int conv_kernel_size = 0;
    int mask_token_id = 0;
    int selector_rank = 0;
    int selector_top_k = 0;
    std::vector<int> target_layer_ids;
    int num_target_layers = 0;
    // Published as absent or explicit null (both mean "not set"). The walk
    // kernels do implement a positive cap, but this engine's integration pins the
    // published checkpoint to 0.0 (its logit path scales no logits), so a non-zero
    // value is refused rather than carried into a mix the engine does not
    // implement end to end.
    float final_logit_softcapping = 0.0f;

    // Backbone geometry
    int hidden_size = 0;
    int intermediate_size = 0;
    int num_attention_heads = 0;
    int num_key_value_heads = 0;
    int head_dim = 0;
    int num_hidden_layers = 0;
    int vocab_size = 0;
    int draft_vocab_size = 0;
    int max_position_embeddings = 0;
    int sliding_window = 0;
    float rms_norm_eps = 0.0f;
    float rope_theta = 0.0f;
    bool is_causal = true;
    bool attention_bias = true;
    bool tie_word_embeddings = true;
    std::string dtype;
    std::string hidden_act;
    std::string model_type;
    std::vector<std::string> layer_types;
    std::vector<int> no_rope_layers;

    int num_taps() const { return (int)target_layer_ids.size(); }
    // Two convolutions (attention, mlp) of conv_kernel_size taps each over
    // hidden_size / conv_group_size groups; this is the width the published
    // *_conv.kernel_projection.weight tensors project from.
    int conv_width() const { return 2 * conv_kernel_size * (hidden_size / conv_group_size); }
    int q_width() const { return num_attention_heads * head_dim; }
    int kv_width() const { return num_key_value_heads * head_dim; }
};

// Pinned TensorFold span/ring plan (nemochonk_dflash2_config.zig). Fixed-size and
// CPU-only; the planner rejects any geometry outside the supported schedule.
struct Dflash2LayerSpanRing {
    bool global = false;
    int span = 0;
    int ring = 0;
};

struct Dflash2SpanRingPlan {
    int layers = 0;
    int block_size = 0;
    int key_block = 0;
    int max_span = 0;
    int keep_window = 0;
    int max_key_blocks = 0;
    Dflash2LayerSpanRing layer[nc_dflash2_layers] = {};
};

// Decision for one prompt chunk with absolute ring positions.
struct Dflash2PromptChunkPlan {
    uint32_t keep_from = 0;
    bool absorb = false;
    bool update_floor = false;
    uint32_t floor = 0;
};

namespace dflash2_detail {

using strata::mgpu::json::Value;

inline bool read_int(const Value& obj, const char* key, int& out, std::string& msg) {
    const Value* v = obj.get(key);
    if (!v) { msg = std::string("missing key: ") + key; return false; }
    if (v->type != Value::Number) { msg = std::string("not a number: ") + key; return false; }
    if (!std::isfinite(v->n) || v->n != std::trunc(v->n)) { msg = std::string("not an integer: ") + key; return false; }
    if (v->n < (double)INT_MIN || v->n > (double)INT_MAX) { msg = std::string("out of int range: ") + key; return false; }
    out = (int)v->n;
    return true;
}

inline bool read_float(const Value& obj, const char* key, double& out, std::string& msg) {
    const Value* v = obj.get(key);
    if (!v) { msg = std::string("missing key: ") + key; return false; }
    if (v->type != Value::Number) { msg = std::string("not a number: ") + key; return false; }
    if (!std::isfinite(v->n)) { msg = std::string("not a finite number: ") + key; return false; }
    out = v->n;
    return true;
}

// final_logit_softcapping is published absent or as explicit null, and the pinned
// reader (nemochonk_dflash2_config.zig) then keeps its 0.0 default; a number is
// used as the cap and any non-numeric value falls through to the same default.
// The walk kernels do implement a positive cap, but this engine's integration
// pins the published checkpoint to 0.0 (src/core/dflash.cpp and
// tools/dflash2_pack.py refuse a non-zero value; the logit path scales no
// logits), so 0.0 is the only value this integration can carry: absent/null give
// 0.0, a finite number must be exactly 0.0, and any other type or value is
// refused instead of being read as "not set". The pinned reader only looks
// inside dflash_config; a flattened config (the GGUF converters' shape) keeps
// the key at the root, so a root value is held to the same rule and can never be
// dropped in silence.
inline bool read_final_logit_softcapping(const Value& obj, const char* path, float& out,
                                        std::string& msg) {
    const Value* v = obj.get("final_logit_softcapping");
    if (!v || v->type == Value::Null) { out = 0.0f; return true; }
    if (v->type != Value::Number) {
        msg = std::string(path) + " is not a number or null (supported: absent, null, or 0.0)";
        return false;
    }
    if (!std::isfinite(v->n)) {
        msg = std::string(path) + " is not a finite number";
        return false;
    }
    if (v->n != 0.0) {
        std::ostringstream os;
        os << "unsupported " << path << " " << v->n << " (supported: absent, null, or 0.0)";
        msg = os.str();
        return false;
    }
    out = 0.0f;
    return true;
}

inline bool read_bool(const Value& obj, const char* key, bool& out, std::string& msg) {
    const Value* v = obj.get(key);
    if (!v) { msg = std::string("missing key: ") + key; return false; }
    if (v->type != Value::Bool) { msg = std::string("not a bool: ") + key; return false; }
    out = v->b;
    return true;
}

inline bool read_string(const Value& obj, const char* key, std::string& out, std::string& msg) {
    const Value* v = obj.get(key);
    if (!v) { msg = std::string("missing key: ") + key; return false; }
    if (v->type != Value::String) { msg = std::string("not a string: ") + key; return false; }
    out = v->s;
    return true;
}

inline bool read_int_array(const Value& obj, const char* key, std::vector<int>& out, std::string& msg) {
    const Value* v = obj.get(key);
    if (!v) { msg = std::string("missing key: ") + key; return false; }
    if (v->type != Value::Array) { msg = std::string("not an array: ") + key; return false; }
    out.clear();
    for (const Value& e : v->a) {
        if (e.type != Value::Number) { msg = std::string("non-numeric entry in ") + key; return false; }
        if (!std::isfinite(e.n) || e.n != std::trunc(e.n)) { msg = std::string("non-integer entry in ") + key; return false; }
        if (e.n < (double)INT_MIN || e.n > (double)INT_MAX) { msg = std::string("out of int range in ") + key; return false; }
        out.push_back((int)e.n);
    }
    return true;
}

// The DOM keeps every member, so a repeated key is visible instead of silently
// resolving to the first or last one.
inline const std::string* find_duplicate_key(const Value& v, std::string& where) {
    if (v.type == Value::Object) {
        for (size_t a = 0; a < v.o.size(); ++a) {
            for (size_t b = a + 1; b < v.o.size(); ++b) {
                if (v.o[a].first == v.o[b].first) return &(where = v.o[a].first);
            }
        }
        for (const auto& kv : v.o) {
            if (const std::string* hit = find_duplicate_key(kv.second, where)) return hit;
        }
    } else if (v.type == Value::Array) {
        for (const Value& e : v.a) {
            if (const std::string* hit = find_duplicate_key(e, where)) return hit;
        }
    }
    return nullptr;
}

inline std::string join_ints(const std::vector<int>& v) {
    std::string s = "[";
    for (size_t i = 0; i < v.size(); ++i) {
        if (i) s += ", ";
        s += std::to_string(v[i]);
    }
    return s + "]";
}

} // namespace dflash2_detail

// Parses the published draft config.json text. Fails closed on any value the draft
// forward pass depends on that differs from the verified checkpoint, on malformed or
// truncated JSON, on trailing text and on duplicate keys.
inline bool dflash2_config_parse(const std::string& text, Dflash2Config& cfg, std::string& err) {
    using strata::mgpu::json::Value;

    Value root;
    {
        std::string perr;
        strata::mgpu::json::Parser parser(text);
        if (!parser.parse(root, perr)) {
            err = "config.json: " + perr;
            return false;
        }
    }
    if (root.type != Value::Object) {
        err = "config.json: root value is not an object";
        return false;
    }
    {
        std::string dup;
        if (dflash2_detail::find_duplicate_key(root, dup)) {
            err = "config.json: duplicate key: " + dup;
            return false;
        }
    }

    auto fail = [&](const std::string& m) { err = "config.json: " + m; return false; };
    std::string msg;

    const Value* arch = root.get("architectures");
    if (!arch || arch->type != Value::Array || arch->a.size() != 1 || arch->a[0].type != Value::String ||
        arch->a[0].s != "DFlash2DraftModel") {
        return fail("architectures is not exactly [\"DFlash2DraftModel\"]");
    }

    Dflash2Config c;
    if (!dflash2_detail::read_string(root, "model_type", c.model_type, msg)) return fail(msg);
    if (c.model_type != "qwen3") return fail("unsupported model_type \"" + c.model_type + "\" (supported: qwen3)");

    const Value* dc = root.get("dflash_config");
    if (!dc || dc->type != Value::Object) return fail("missing dflash_config object");

    std::string tap_mode;
    if (!dflash2_detail::read_string(*dc, "tap_mode", tap_mode, msg)) return fail(msg);
    if (tap_mode != "block_readout") return fail("unsupported tap_mode \"" + tap_mode + "\" (supported: block_readout)");
    c.tap_mode = Dflash2TapMode::BlockReadout;

    if (!dflash2_detail::read_int(*dc, "block_size", c.block_size, msg)) return fail(msg);
    if (!dflash2_detail::read_int(*dc, "conv_group_size", c.conv_group_size, msg)) return fail(msg);
    if (!dflash2_detail::read_int(*dc, "conv_kernel_size", c.conv_kernel_size, msg)) return fail(msg);
    if (!dflash2_detail::read_int(*dc, "mask_token_id", c.mask_token_id, msg)) return fail(msg);
    if (!dflash2_detail::read_int(*dc, "selector_rank", c.selector_rank, msg)) return fail(msg);
    if (!dflash2_detail::read_int(*dc, "selector_top_k", c.selector_top_k, msg)) return fail(msg);
    if (!dflash2_detail::read_int_array(*dc, "target_layer_ids", c.target_layer_ids, msg)) return fail(msg);
    if (!dflash2_detail::read_final_logit_softcapping(*dc, "final_logit_softcapping",
                                                      c.final_logit_softcapping, msg)) {
        return fail(msg);
    }
    if (!dflash2_detail::read_final_logit_softcapping(root, "root final_logit_softcapping",
                                                      c.final_logit_softcapping, msg)) {
        return fail(msg);
    }

    if (!dflash2_detail::read_int(root, "num_target_layers", c.num_target_layers, msg)) return fail(msg);
    if (!dflash2_detail::read_int(root, "hidden_size", c.hidden_size, msg)) return fail(msg);
    if (!dflash2_detail::read_int(root, "intermediate_size", c.intermediate_size, msg)) return fail(msg);
    if (!dflash2_detail::read_int(root, "num_attention_heads", c.num_attention_heads, msg)) return fail(msg);
    if (!dflash2_detail::read_int(root, "num_key_value_heads", c.num_key_value_heads, msg)) return fail(msg);
    if (!dflash2_detail::read_int(root, "head_dim", c.head_dim, msg)) return fail(msg);
    if (!dflash2_detail::read_int(root, "num_hidden_layers", c.num_hidden_layers, msg)) return fail(msg);
    if (!dflash2_detail::read_int(root, "vocab_size", c.vocab_size, msg)) return fail(msg);
    if (!dflash2_detail::read_int(root, "draft_vocab_size", c.draft_vocab_size, msg)) return fail(msg);
    if (!dflash2_detail::read_int(root, "max_position_embeddings", c.max_position_embeddings, msg)) return fail(msg);
    if (!dflash2_detail::read_int(root, "sliding_window", c.sliding_window, msg)) return fail(msg);
    if (!dflash2_detail::read_bool(root, "is_causal", c.is_causal, msg)) return fail(msg);
    if (!dflash2_detail::read_bool(root, "attention_bias", c.attention_bias, msg)) return fail(msg);
    if (!dflash2_detail::read_bool(root, "tie_word_embeddings", c.tie_word_embeddings, msg)) return fail(msg);
    if (!dflash2_detail::read_string(root, "dtype", c.dtype, msg)) return fail(msg);
    if (!dflash2_detail::read_string(root, "hidden_act", c.hidden_act, msg)) return fail(msg);
    if (!dflash2_detail::read_int_array(root, "no_rope_layers", c.no_rope_layers, msg)) return fail(msg);

    bool use_sliding_window = false;
    if (!dflash2_detail::read_bool(root, "use_sliding_window", use_sliding_window, msg)) return fail(msg);

    double rms_eps = 0.0, rope_theta = 0.0;
    if (!dflash2_detail::read_float(root, "rms_norm_eps", rms_eps, msg)) return fail(msg);
    if (!dflash2_detail::read_float(root, "rope_theta", rope_theta, msg)) return fail(msg);
    c.rms_norm_eps = (float)rms_eps;
    c.rope_theta = (float)rope_theta;

    const Value* rp = root.get("rope_parameters");
    if (!rp || rp->type != Value::Object) return fail("missing rope_parameters object");
    std::string rope_type;
    double rope_params_theta = 0.0;
    if (!dflash2_detail::read_string(*rp, "rope_type", rope_type, msg)) return fail("rope_parameters: " + msg);
    if (!dflash2_detail::read_float(*rp, "rope_theta", rope_params_theta, msg)) return fail("rope_parameters: " + msg);
    if (rope_type != "default") return fail("unsupported rope_type \"" + rope_type + "\" (supported: default)");

    const Value* lt = root.get("layer_types");
    if (!lt || lt->type != Value::Array) return fail("missing layer_types array");
    if ((int)lt->a.size() != nc_dflash2_layers) {
        return fail("unsupported layer_types length " + std::to_string(lt->a.size()) +
                    " (supported: " + std::to_string(nc_dflash2_layers) + ")");
    }
    for (size_t i = 0; i < lt->a.size(); ++i) {
        if (lt->a[i].type != Value::String) return fail("layer_types entry is not a string");
        const bool last = (i + 1 == lt->a.size());
        const char* want = last ? "full_attention" : "sliding_attention";
        if (lt->a[i].s != want) {
            return fail("unsupported layer_types[" + std::to_string(i) + "] = \"" + lt->a[i].s + "\" (supported: " + want + ")");
        }
        c.layer_types.push_back(lt->a[i].s);
    }

    // --- Pinned geometry ---------------------------------------------------
    if (c.block_size != nc_dflash2_block_size) {
        return fail("unsupported block_size " + std::to_string(c.block_size) + " (supported: " + std::to_string(nc_dflash2_block_size) + ")");
    }
    if (c.conv_group_size != nc_dflash2_conv_group_size) {
        return fail("unsupported conv_group_size " + std::to_string(c.conv_group_size) + " (supported: " + std::to_string(nc_dflash2_conv_group_size) + ")");
    }
    if (c.conv_kernel_size != nc_dflash2_conv_kernel_size) {
        return fail("unsupported conv_kernel_size " + std::to_string(c.conv_kernel_size) + " (supported: " + std::to_string(nc_dflash2_conv_kernel_size) + ")");
    }
    if (c.selector_rank != nc_dflash2_selector_rank) {
        return fail("unsupported selector_rank " + std::to_string(c.selector_rank) + " (supported: " + std::to_string(nc_dflash2_selector_rank) + ")");
    }
    if (c.selector_top_k != nc_dflash2_selector_top_k) {
        return fail("unsupported selector_top_k " + std::to_string(c.selector_top_k) + " (supported: " + std::to_string(nc_dflash2_selector_top_k) + ")");
    }
    if (c.hidden_size != nc_dflash2_hidden_size) {
        return fail("unsupported hidden_size " + std::to_string(c.hidden_size) + " (supported: " + std::to_string(nc_dflash2_hidden_size) + ")");
    }
    if (c.intermediate_size != nc_dflash2_intermediate_size) {
        return fail("unsupported intermediate_size " + std::to_string(c.intermediate_size) + " (supported: " + std::to_string(nc_dflash2_intermediate_size) + ")");
    }
    if (c.num_attention_heads != nc_dflash2_attention_heads) {
        return fail("unsupported num_attention_heads " + std::to_string(c.num_attention_heads) + " (supported: " + std::to_string(nc_dflash2_attention_heads) + ")");
    }
    if (c.num_key_value_heads != nc_dflash2_key_value_heads) {
        return fail("unsupported num_key_value_heads " + std::to_string(c.num_key_value_heads) + " (supported: " + std::to_string(nc_dflash2_key_value_heads) + ")");
    }
    if (c.head_dim != nc_dflash2_head_dim) {
        return fail("unsupported head_dim " + std::to_string(c.head_dim) + " (supported: " + std::to_string(nc_dflash2_head_dim) + ")");
    }
    if (c.num_hidden_layers != nc_dflash2_layers) {
        return fail("unsupported num_hidden_layers " + std::to_string(c.num_hidden_layers) + " (supported: " + std::to_string(nc_dflash2_layers) + ")");
    }
    if (c.num_target_layers != nc_dflash2_target_layers) {
        return fail("unsupported num_target_layers " + std::to_string(c.num_target_layers) + " (supported: " + std::to_string(nc_dflash2_target_layers) + ")");
    }
    if (c.vocab_size != nc_dflash2_vocab_size) {
        return fail("unsupported vocab_size " + std::to_string(c.vocab_size) + " (supported: " + std::to_string(nc_dflash2_vocab_size) + ")");
    }
    if (c.max_position_embeddings != nc_dflash2_max_positions) {
        return fail("unsupported max_position_embeddings " + std::to_string(c.max_position_embeddings) +
                    " (supported: " + std::to_string(nc_dflash2_max_positions) + ")");
    }
    if (c.sliding_window != nc_dflash2_sliding_window) {
        return fail("unsupported sliding_window " + std::to_string(c.sliding_window) + " (supported: " + std::to_string(nc_dflash2_sliding_window) + ")");
    }
    if (!use_sliding_window) return fail("use_sliding_window must be true for the supported layer schedule");
    if (c.is_causal) return fail("is_causal must be false for the supported block readout");
    if (c.attention_bias) return fail("unsupported attention_bias == true");
    if (c.tie_word_embeddings) return fail("unsupported tie_word_embeddings == true");
    if (c.dtype != "bfloat16") return fail("unsupported dtype \"" + c.dtype + "\" (supported: bfloat16)");
    if (c.hidden_act != "silu") return fail("unsupported hidden_act \"" + c.hidden_act + "\" (supported: silu)");
    if (rms_eps != 1e-06) return fail("unsupported rms_norm_eps (supported: 1e-06)");
    if (rope_theta != 10000.0 || rope_params_theta != 10000.0) {
        return fail("unsupported rope_theta (supported: 10000.0 in rope_theta and rope_parameters)");
    }

    const std::vector<int> want_taps(std::begin(nc_dflash2_target_taps), std::end(nc_dflash2_target_taps));
    if (c.target_layer_ids != want_taps) {
        return fail("unsupported target_layer_ids " + dflash2_detail::join_ints(c.target_layer_ids) +
                    " (supported: " + dflash2_detail::join_ints(want_taps) + ")");
    }
    const std::vector<int> want_no_rope = {4};
    if (c.no_rope_layers != want_no_rope) {
        return fail("unsupported no_rope_layers " + dflash2_detail::join_ints(c.no_rope_layers) +
                    " (supported: " + dflash2_detail::join_ints(want_no_rope) + ")");
    }

    // --- Cross-field consistency ------------------------------------------
    if (c.hidden_size != c.num_attention_heads * c.head_dim) {
        return fail("hidden_size != num_attention_heads * head_dim");
    }
    if (c.conv_group_size <= 0 || c.hidden_size % c.conv_group_size != 0) {
        return fail("conv_group_size does not divide hidden_size");
    }
    if (c.conv_width() <= 0) return fail("derived conv width is not positive");
    if (c.draft_vocab_size != c.vocab_size) {
        return fail("draft_vocab_size " + std::to_string(c.draft_vocab_size) +
                    " != vocab_size " + std::to_string(c.vocab_size) +
                    " (the draft shares the target head)");
    }
    if (c.selector_top_k <= 0 || c.selector_top_k > c.selector_rank) {
        return fail("selector_top_k must be in (0, selector_rank]");
    }
    if (c.mask_token_id < 0 || c.mask_token_id >= c.draft_vocab_size) {
        return fail("mask_token_id is outside the draft vocabulary");
    }

    cfg = c;
    return true;
}

// Derives per-layer span/ring and the prompt retention window from a parsed config.
// Supported: four sliding layers followed by one full-attention layer.
inline bool dflash2_span_ring_plan(const Dflash2Config& cfg, Dflash2SpanRingPlan& out, std::string& err) {
    auto fail = [&](const std::string& m) { err = "span plan: " + m; return false; };
    if (cfg.block_size != nc_dflash2_block_size) {
        return fail("unsupported block_size " + std::to_string(cfg.block_size) +
                    " (supported: " + std::to_string(nc_dflash2_block_size) + ")");
    }
    if (cfg.sliding_window != nc_dflash2_sliding_window) {
        return fail("unsupported sliding_window " + std::to_string(cfg.sliding_window) +
                    " (supported: " + std::to_string(nc_dflash2_sliding_window) + ")");
    }
    if (cfg.num_hidden_layers != nc_dflash2_layers || cfg.layer_types.size() != (size_t)nc_dflash2_layers) {
        return fail("unsupported layer schedule (supported: " + std::to_string(nc_dflash2_layers) +
                    " layers, sliding then full attention)");
    }
    for (int i = 0; i < nc_dflash2_layers; ++i) {
        const char* want = (i + 1 == nc_dflash2_layers) ? "full_attention" : "sliding_attention";
        if (cfg.layer_types[(size_t)i] != want) {
            return fail("unsupported layer_types[" + std::to_string(i) + "] = \"" +
                        cfg.layer_types[(size_t)i] + "\" (supported: " + want + ")");
        }
    }

    Dflash2SpanRingPlan p;
    p.layers = nc_dflash2_layers;
    p.block_size = cfg.block_size;
    p.key_block = nc_dflash2_key_block;
    p.max_span = cfg.sliding_window;
    for (int i = 0; i < nc_dflash2_layers; ++i) {
        const bool global = cfg.layer_types[(size_t)i] == "full_attention";
        const int span = global ? nc_dflash2_global_window : cfg.sliding_window;
        const int64_t need = (int64_t)span + (int64_t)p.block_size;
        const int64_t ring = ((need + p.key_block - 1) / p.key_block) * p.key_block;
        if (need <= 0 || need > INT_MAX || ring <= 0 || ring > INT_MAX) {
            return fail("span/ring exceeds int range");
        }
        p.layer[i].global = global;
        p.layer[i].span = span;
        p.layer[i].ring = (int)ring;
        if (span > p.max_span) p.max_span = span;
    }
    const int64_t keep_window = (int64_t)p.max_span + (int64_t)p.block_size;
    const int64_t max_key_blocks = (keep_window + p.key_block - 1) / p.key_block + 1;
    if (keep_window <= 0 || keep_window > INT_MAX || max_key_blocks <= 0 || max_key_blocks > INT_MAX) {
        return fail("keep window exceeds int range");
    }
    p.keep_window = (int)keep_window;
    p.max_key_blocks = (int)max_key_blocks;
    out = p;
    return true;
}

// Plans one prompt chunk against the retained suffix boundary and absolute draft floor.
// The plan argument must be produced by dflash2_span_ring_plan(); nonpositive plan fields
// are rejected fail-closed so a default-constructed plan cannot silently skip absorption.
// A chunk ending past keep_from is absorbed in full. When it starts past draft_end the
// floor advances to max(draft_from, chunk_start), matching nemochonk_forward.zig.
inline bool dflash2_prompt_chunk_plan(const Dflash2SpanRingPlan& plan,
                                      uint32_t prompt_len, uint32_t chunk_start, uint32_t chunk_rows,
                                      uint32_t draft_from, uint32_t draft_end,
                                      Dflash2PromptChunkPlan& out, std::string& err) {
    auto fail = [&](const std::string& m) { err = "prompt chunk plan: " + m; return false; };
    if (plan.layers <= 0 || plan.block_size <= 0 || plan.key_block <= 0 || plan.keep_window <= 0) {
        return fail("span/ring plan is not initialized");
    }
    if (chunk_rows == 0) return fail("chunk rows must be positive");
    if (chunk_start > prompt_len) return fail("chunk start exceeds prompt length");
    const uint64_t chunk_end = (uint64_t)chunk_start + (uint64_t)chunk_rows;
    if (chunk_end > prompt_len) return fail("chunk extends past prompt length");

    Dflash2PromptChunkPlan p;
    p.keep_from = prompt_len > (uint32_t)plan.keep_window
        ? prompt_len - (uint32_t)plan.keep_window
        : 0u;
    p.absorb = chunk_end > (uint64_t)p.keep_from;
    p.floor = draft_from;
    if (p.absorb && chunk_start > draft_end) {
        p.update_floor = true;
        p.floor = chunk_start > draft_from ? chunk_start : draft_from;
    }
    out = p;
    return true;
}

inline bool dflash2_config_load(const std::string& path, Dflash2Config& cfg, std::string& err) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        err = "cannot open " + path;
        return false;
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return dflash2_config_parse(oss.str(), cfg, err);
}

} // namespace strata::nemochonk
