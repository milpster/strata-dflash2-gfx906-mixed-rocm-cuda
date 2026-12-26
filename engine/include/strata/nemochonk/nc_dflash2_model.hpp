// engine/include/strata/nemochonk/nc_dflash2_model.hpp
//
// Host-only (CUDA-free) tensor manifest and checkpoint header validator for the
// verified NemoChonk-Nano-95B-A7B-DFlash2 draft checkpoint.
//
// This validates structure, not weight content: it reads the safetensors header
// table and the declared payload sizes, and never reads or hashes tensor bytes.
//
// The expected tensor set is derived from Dflash2Config and compared with the
// reader's table, so a checkpoint whose names, shapes, dtype or payload sizes
// disagree with the configuration is rejected before any weight is bound.
// Duplicate tensor names (within a header or across shards), overlapping data
// ranges and trailing bytes in a header are rejected by the shared reader
// (nc_safetensors.hpp plus the safetensors_lite.hpp parsing it reuses).
//
// The safetensors table is read through the existing multi-shard reader
// engine/src/nemochonk/nc_safetensors.hpp (which reuses
// engine/src/image/vae/safetensors_lite.hpp); no new artifact format is added.
// No embedding, output-head or target weights are expected here: the draft shares
// the target model's head and embeddings.
//
// Binding: the returned TensorLoc entries reference the SafetensorsDir passed in.
// Callers that will read weights open the directory themselves and keep it alive
// (dflash2_checkpoint_validate); dflash2_checkpoint_open_validate is a convenience
// for structure-only checks because it closes the directory before returning.
#pragma once

#include "strata/nemochonk/nc_dflash2_config.hpp"

#include "../../../src/nemochonk/nc_safetensors.hpp"

#include <cstdint>
#include <string>
#include <unordered_set>
#include <vector>

namespace strata::nemochonk {

struct Dflash2TensorSpec {
    std::string name;
    std::vector<int64_t> shape;
};

struct Dflash2CheckpointReport {
    std::vector<TensorLoc> tensors;  // manifest order; valid for the SafetensorsDir that produced them
    uint64_t total_bytes = 0;
};

namespace dflash2_detail {

inline std::string shape_to_string(const std::vector<int64_t>& shape) {
    std::string s = "[";
    for (size_t i = 0; i < shape.size(); ++i) {
        if (i) s += ", ";
        s += std::to_string(shape[i]);
    }
    return s + "]";
}

inline bool shape_elements(const std::vector<int64_t>& shape, uint64_t& elems) {
    elems = 1;
    for (int64_t d : shape) {
        if (d <= 0) return false;
        if (elems > UINT64_MAX / (uint64_t)d) return false;
        elems *= (uint64_t)d;
    }
    return true;
}

} // namespace dflash2_detail

// Full tensor set of the published checkpoint, in binding order.
inline std::vector<Dflash2TensorSpec> dflash2_expected_tensors(const Dflash2Config& c) {
    const int64_t h = c.hidden_size;
    const int64_t inter = c.intermediate_size;
    const int64_t qw = c.q_width();
    const int64_t kvw = c.kv_width();
    const int64_t convw = c.conv_width();

    std::vector<Dflash2TensorSpec> t;
    t.push_back({"fc.weight", {h, (int64_t)c.num_taps() * h}});
    t.push_back({"candidate_selector.hidden_projection.weight", {(int64_t)c.selector_rank, h}});
    t.push_back({"candidate_selector.predecessor_codebook", {(int64_t)c.draft_vocab_size, (int64_t)c.selector_rank}});
    t.push_back({"candidate_selector.successor_codebook", {(int64_t)c.draft_vocab_size, (int64_t)c.selector_rank}});
    t.push_back({"hidden_norm.weight", {h}});
    t.push_back({"norm.weight", {h}});
    for (int l = 0; l < c.num_hidden_layers; ++l) {
        const std::string p = "layers." + std::to_string(l) + ".";
        t.push_back({p + "input_layernorm.weight", {h}});
        t.push_back({p + "post_attention_layernorm.weight", {h}});
        t.push_back({p + "self_attn.q_proj.weight", {qw, h}});
        t.push_back({p + "self_attn.k_proj.weight", {kvw, h}});
        t.push_back({p + "self_attn.v_proj.weight", {kvw, h}});
        t.push_back({p + "self_attn.o_proj.weight", {h, qw}});
        t.push_back({p + "self_attn.q_norm.weight", {(int64_t)c.head_dim}});
        t.push_back({p + "self_attn.k_norm.weight", {(int64_t)c.head_dim}});
        t.push_back({p + "mlp.gate_proj.weight", {inter, h}});
        t.push_back({p + "mlp.up_proj.weight", {inter, h}});
        t.push_back({p + "mlp.down_proj.weight", {h, inter}});
        t.push_back({p + "attention_conv.base_kernel", {2, (int64_t)c.conv_kernel_size, h}});
        t.push_back({p + "attention_conv.kernel_projection.weight", {convw, h}});
        t.push_back({p + "mlp_conv.base_kernel", {2, (int64_t)c.conv_kernel_size, h}});
        t.push_back({p + "mlp_conv.kernel_projection.weight", {convw, h}});
    }
    return t;
}

// Validates an opened checkpoint header against the manifest. Fails closed on a
// missing, unexpected, mis-shaped, non-BF16 or mis-sized tensor; on success rep
// holds every located tensor in manifest order.
inline bool dflash2_checkpoint_validate(const SafetensorsDir& dir, const Dflash2Config& cfg,
                                        Dflash2CheckpointReport& rep, std::string& err) {
    rep = Dflash2CheckpointReport{};
    // The manifest below is BF16-only. A config that declares another dtype would
    // otherwise accept a BF16 file (or reject every file), so pin the two together.
    if (cfg.dtype != "bfloat16") {
        err = "unsupported config dtype \"" + cfg.dtype + "\" (supported: bfloat16)";
        return false;
    }
    const auto expected = dflash2_expected_tensors(cfg);

    std::unordered_set<std::string> names;
    names.reserve(expected.size());
    for (const auto& spec : expected) names.insert(spec.name);

    for (const auto& spec : expected) {
        const TensorLoc* loc = dir.find(spec.name);
        if (!loc) {
            err = "missing tensor: " + spec.name;
            return false;
        }
        if (loc->shape != spec.shape) {
            err = "shape mismatch for " + spec.name + ": got " +
                  dflash2_detail::shape_to_string(loc->shape) + " expected " +
                  dflash2_detail::shape_to_string(spec.shape);
            return false;
        }
        uint64_t elems = 0;
        if (!dflash2_detail::shape_elements(loc->shape, elems)) {
            err = "invalid shape for " + spec.name + ": " + dflash2_detail::shape_to_string(loc->shape);
            return false;
        }
        // config.json pins dtype bfloat16, so an F16/F32 checkpoint is a different
        // artifact, not a convertible one.
        if (loc->dtype != "BF16") {
            err = "unsupported dtype for " + spec.name + ": " + loc->dtype +
                  " (the published checkpoint is bfloat16)";
            return false;
        }
        if (loc->nbytes != elems * 2) {
            err = "payload size mismatch for " + spec.name + ": got " + std::to_string(loc->nbytes) +
                  " expected " + std::to_string(elems * 2);
            return false;
        }
        rep.total_bytes += loc->nbytes;
        rep.tensors.push_back(*loc);
    }

    if (dir.tensors.size() != expected.size()) {
        for (const auto& kv : dir.tensors) {
            if (names.count(kv.first) == 0) {
                err = "unexpected tensor: " + kv.first;
                return false;
            }
        }
        err = "tensor count mismatch: got " + std::to_string(dir.tensors.size()) +
              " expected " + std::to_string(expected.size());
        return false;
    }
    return true;
}

// Opens model_dir (single or multi-shard), validates the header, then closes it.
// Structure-only: the report's TensorLoc entries are not readable after return.
inline bool dflash2_checkpoint_open_validate(const std::string& model_dir, const Dflash2Config& cfg,
                                             Dflash2CheckpointReport& rep, std::string& err) {
    SafetensorsDir dir;
    if (!dir.open(model_dir, err)) return false;
    return dflash2_checkpoint_validate(dir, cfg, rep, err);
}

} // namespace strata::nemochonk
