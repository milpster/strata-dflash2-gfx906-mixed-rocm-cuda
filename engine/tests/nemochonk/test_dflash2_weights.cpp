// engine/tests/nemochonk/test_dflash2_weights.cpp
//
// Host-only (CUDA-free) checks for the DFlash2 destination weight plan
// (engine/include/strata/nemochonk/nc_dflash2_weights.hpp), including the
// target-bind facts and the CPU-safe head/embedding guards the checkpoint
// loader and its retained actuals share. No CUDA, GPU, network, or production
// service. Compilable directly:
//   c++ -std=c++20 -Wall -Wextra -Werror -I engine/include
//       -DNEMOCHONK_TEST_FIXTURE_DIR=<dir>
//       engine/tests/nemochonk/test_dflash2_weights.cpp -o <build>/test_dflash2_weights
// =============================================================================

#include "strata/nemochonk/nc_dflash2_model.hpp"
#include "strata/nemochonk/nc_dflash2_weights.hpp"

#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#ifndef NEMOCHONK_TEST_FIXTURE_DIR
#define NEMOCHONK_TEST_FIXTURE_DIR "nc_test_fixtures"
#endif

namespace fs = std::filesystem;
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
    c.block_size = nc_dflash2_block_size;
    c.conv_group_size = nc_dflash2_conv_group_size;
    c.conv_kernel_size = nc_dflash2_conv_kernel_size;
    c.mask_token_id = 999;
    c.selector_rank = nc_dflash2_selector_rank;
    c.selector_top_k = nc_dflash2_selector_top_k;
    for (int v : nc_dflash2_target_taps) c.target_layer_ids.push_back(v);
    c.num_target_layers = nc_dflash2_target_layers;
    c.hidden_size = nc_dflash2_hidden_size;
    c.intermediate_size = nc_dflash2_intermediate_size;
    c.num_attention_heads = nc_dflash2_attention_heads;
    c.num_key_value_heads = nc_dflash2_key_value_heads;
    c.head_dim = nc_dflash2_head_dim;
    c.num_hidden_layers = nc_dflash2_layers;
    c.vocab_size = nc_dflash2_vocab_size;
    c.draft_vocab_size = nc_dflash2_vocab_size;
    c.max_position_embeddings = nc_dflash2_max_positions;
    c.sliding_window = nc_dflash2_sliding_window;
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

// Same reduced synthetic geometry as test_dflash2_config.cpp's small_config().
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

const Dflash2FusedView* find_view(const Dflash2WeightPlan& plan, Dflash2FusedViewKind kind,
                                  int layer) {
    for (const Dflash2FusedView& v : plan.fused_views) {
        if (v.kind == kind && v.layer == layer) return &v;
    }
    return nullptr;
}

void check_plan_invariants(const Dflash2WeightPlan& plan) {
    CHECK(plan.alignment_bytes == nc_dflash2_weight_alignment_bytes);
    CHECK(plan.alignment_bytes == 256);
    CHECK(nc_dflash2_weight_alignment_elements == 128);
    CHECK(plan.total_bytes % nc_dflash2_weight_element_bytes == 0);
    CHECK(plan.total_elements == plan.total_bytes / nc_dflash2_weight_element_bytes);

    uint64_t next = 0;
    uint64_t covered = 0;
    uint64_t padding = 0;
    for (const Dflash2WeightEntry& e : plan.entries) {
        CHECK(e.elements > 0);
        CHECK(e.bytes == e.elements * nc_dflash2_weight_element_bytes);
        CHECK(e.byte_offset == e.element_offset * nc_dflash2_weight_element_bytes);
        CHECK(e.byte_offset + e.bytes <= plan.total_bytes);
        CHECK(e.byte_offset >= next);
        if (e.region_start) {
            CHECK(e.byte_offset % plan.alignment_bytes == 0);
            CHECK(e.padding_before_bytes == e.byte_offset - next);
        } else {
            CHECK(e.padding_before_bytes == 0);
            CHECK(e.byte_offset == next);
        }
        covered += e.bytes;
        padding += e.padding_before_bytes;
        next = e.byte_offset + e.bytes;
    }
    CHECK(next == plan.total_bytes);
    CHECK(covered == plan.source_bytes);
    CHECK(padding == plan.padding_bytes);
    CHECK(covered + padding == plan.total_bytes);

    for (const Dflash2FusedView& v : plan.fused_views) {
        CHECK(v.rows > 0 && v.cols > 0);
        CHECK(v.elements == (uint64_t)v.rows * (uint64_t)v.cols);
        CHECK(v.bytes == v.elements * nc_dflash2_weight_element_bytes);
        CHECK(v.byte_offset == v.element_offset * nc_dflash2_weight_element_bytes);
        CHECK(v.byte_offset + v.bytes <= plan.total_bytes);
        if (v.kind != Dflash2FusedViewKind::Kv) {
            CHECK(v.byte_offset % plan.alignment_bytes == 0);
        }
    }
}

void test_published_layout() {
    const Dflash2Config cfg = published_config();
    Dflash2WeightPlan plan;
    std::string err;
    CHECK(dflash2_weight_plan_build(cfg, plan, err));
    CHECK(err.empty());

    CHECK(plan.entries.size() == 81);
    CHECK(plan.fused_views.size() == 15);
    CHECK(plan.total_elements == 921720064ULL);
    CHECK(plan.total_bytes == 1843440128ULL);
    CHECK(plan.source_bytes == plan.total_bytes);
    CHECK(plan.padding_bytes == 0);
    check_plan_invariants(plan);

    const auto manifest = dflash2_expected_tensors(cfg);
    CHECK(manifest.size() == 81);
    for (size_t i = 0; i < manifest.size() && i < plan.entries.size(); ++i) {
        CHECK(plan.entries[i].name == manifest[i].name);
        CHECK(plan.entries[i].shape == manifest[i].shape);
        CHECK(plan.entries[i].bytes % nc_dflash2_weight_alignment_bytes == 0);
        CHECK(plan.entries[i].byte_offset % nc_dflash2_weight_alignment_bytes == 0);
    }

    CHECK(plan.entries[0].name == "fc.weight");
    CHECK(plan.entries[0].shape == (std::vector<int64_t>{3072, 15360}));
    CHECK(plan.entries[0].role == Dflash2WeightRole::Dense);
    CHECK(plan.entries[0].byte_offset == 0);
    CHECK(plan.entries[1].name == "candidate_selector.hidden_projection.weight");
    CHECK(plan.entries[1].shape == (std::vector<int64_t>{256, 3072}));
    CHECK(plan.entries[2].shape == (std::vector<int64_t>{262144, 256}));
    CHECK(plan.entries[3].shape == (std::vector<int64_t>{262144, 256}));
    CHECK(plan.entries[4].shape == (std::vector<int64_t>{3072}));
    CHECK(plan.entries[5].shape == (std::vector<int64_t>{3072}));

    const int64_t h = cfg.hidden_size;
    const int64_t inter = cfg.intermediate_size;
    const int64_t qw = cfg.q_width();
    const int64_t kvw = cfg.kv_width();
    const char* global_names[6] = {
        "fc.weight", "candidate_selector.hidden_projection.weight",
        "candidate_selector.predecessor_codebook", "candidate_selector.successor_codebook",
        "hidden_norm.weight", "norm.weight"};
    for (size_t i = 0; i < 6; ++i) CHECK(plan.entries[i].name == global_names[i]);

    const char* layer_suffixes[15] = {
        "input_layernorm.weight", "post_attention_layernorm.weight",
        "self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight",
        "self_attn.o_proj.weight", "self_attn.q_norm.weight", "self_attn.k_norm.weight",
        "mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight",
        "attention_conv.base_kernel", "attention_conv.kernel_projection.weight",
        "mlp_conv.base_kernel", "mlp_conv.kernel_projection.weight"};
    for (int l = 0; l < cfg.num_hidden_layers; ++l) {
        const size_t base = (size_t)6 + (size_t)l * (size_t)15;
        const std::string prefix = "layers." + std::to_string(l) + ".";
        for (size_t i = 0; i < 15; ++i) {
            CHECK(plan.entries[base + i].name == prefix + layer_suffixes[i]);
            CHECK(plan.entries[base + i].layer == l);
        }
        CHECK(plan.entries[base + 2].region_start);
        CHECK(!plan.entries[base + 3].region_start);
        CHECK(!plan.entries[base + 4].region_start);
        CHECK(plan.entries[base + 8].region_start);
        CHECK(!plan.entries[base + 9].region_start);
        const Dflash2WeightEntry& q = plan.entries[base + 2];
        const Dflash2WeightEntry& k = plan.entries[base + 3];
        const Dflash2WeightEntry& v = plan.entries[base + 4];
        CHECK(q.role == Dflash2WeightRole::QkvQ);
        CHECK(k.role == Dflash2WeightRole::QkvK);
        CHECK(v.role == Dflash2WeightRole::QkvV);
        CHECK(q.shape == (std::vector<int64_t>{qw, h}));
        CHECK(k.shape == (std::vector<int64_t>{kvw, h}));
        CHECK(v.shape == (std::vector<int64_t>{kvw, h}));
        CHECK(k.byte_offset == q.byte_offset + q.bytes);
        CHECK(v.byte_offset == k.byte_offset + k.bytes);

        const Dflash2FusedView* qkv = find_view(plan, Dflash2FusedViewKind::Qkv, l);
        const Dflash2FusedView* kv = find_view(plan, Dflash2FusedViewKind::Kv, l);
        const Dflash2FusedView* gate_up = find_view(plan, Dflash2FusedViewKind::GateUp, l);
        CHECK(qkv != nullptr);
        CHECK(kv != nullptr);
        CHECK(gate_up != nullptr);
        if (!qkv || !kv) continue;
        CHECK(qkv->element_offset == q.element_offset);
        CHECK(qkv->byte_offset == q.byte_offset);
        CHECK(qkv->rows == qw + 2 * kvw);
        CHECK(qkv->cols == h);
        CHECK(qkv->bytes == q.bytes + k.bytes + v.bytes);
        CHECK(kv->element_offset == qkv->element_offset + (uint64_t)qw * (uint64_t)h);
        CHECK(kv->element_offset == k.element_offset);
        CHECK(kv->byte_offset == kv->element_offset * 2);
        CHECK(kv->rows == 2 * kvw);
        CHECK(kv->cols == h);
        CHECK(kv->bytes == k.bytes + v.bytes);

        const Dflash2WeightEntry& gate = plan.entries[base + 8];
        const Dflash2WeightEntry& up = plan.entries[base + 9];
        CHECK(gate.role == Dflash2WeightRole::Gate);
        CHECK(up.role == Dflash2WeightRole::Up);
        CHECK(gate.shape == (std::vector<int64_t>{inter, h}));
        CHECK(up.shape == (std::vector<int64_t>{inter, h}));
        CHECK(up.byte_offset == gate.byte_offset + gate.bytes);
        if (gate_up) {
            CHECK(gate_up->element_offset == gate.element_offset);
            CHECK(gate_up->byte_offset == gate.byte_offset);
            CHECK(gate_up->rows == 2 * inter);
            CHECK(gate_up->cols == h);
            CHECK(gate_up->bytes == gate.bytes + up.bytes);
        }
    }

    Dflash2WeightPlan bad_plan;
    std::string bad_err;
    CHECK(!dflash2_weight_plan_build(Dflash2Config{}, bad_plan, bad_err));
    CHECK(!bad_err.empty());
    {
        Dflash2Config bad = small_config();
        bad.conv_group_size = 0;
        Dflash2WeightPlan p;
        std::string e;
        CHECK(!dflash2_weight_plan_build(bad, p, e));
        CHECK(e.find("conv") != std::string::npos || e.find("geometry") != std::string::npos);
    }
    {
        Dflash2Config bad = small_config();
        bad.conv_group_size = 3;
        Dflash2WeightPlan p;
        std::string e;
        CHECK(!dflash2_weight_plan_build(bad, p, e));
        CHECK(e.find("conv_group_size") != std::string::npos);
    }
    {
        Dflash2Config bad = small_config();
        bad.conv_kernel_size = 0;
        Dflash2WeightPlan p;
        std::string e;
        CHECK(!dflash2_weight_plan_build(bad, p, e));
        CHECK(e.find("conv") != std::string::npos || e.find("geometry") != std::string::npos);
    }

    CHECK(nc_dflash2_draft_max_tensor_bytes == 134217728ULL);
    CHECK(nc_dflash2_draft_embed_rows == 16);
    CHECK(nc_dflash2_draft_embed_bytes == 98304ULL);
    CHECK(nc_dflash2_draft_head_projection_rows == 15);
    CHECK(nc_dflash2_draft_head_projection_chunk_rows == 6);
    uint64_t max_entry_bytes = 0;
    for (const Dflash2WeightEntry& e : plan.entries) {
        CHECK(e.bytes <= nc_dflash2_draft_max_tensor_bytes);
        max_entry_bytes = (e.bytes > max_entry_bytes) ? e.bytes : max_entry_bytes;
    }
    CHECK(max_entry_bytes == nc_dflash2_draft_max_tensor_bytes);
    CHECK(plan.entries[2].bytes == nc_dflash2_draft_max_tensor_bytes);
    CHECK(plan.entries[3].bytes == nc_dflash2_draft_max_tensor_bytes);

    {
        std::string serr;
        CHECK(dflash2_plan_staging_bound_ok(plan, serr));
        CHECK(serr.empty());
        auto over = plan;
        over.entries[2].bytes = nc_dflash2_draft_max_tensor_bytes + 1;
        CHECK(!dflash2_plan_staging_bound_ok(over, serr));
        CHECK(serr.find("128 MiB staging bound") != std::string::npos);
        auto empty = plan;
        empty.entries.clear();
        CHECK(!dflash2_plan_staging_bound_ok(empty, serr));
        CHECK(serr.find("no tensor entries") != std::string::npos);
    }

    std::puts("[PASS 1/8] published layout: 81 entries, 15 fused views, 1,843,440,128 bytes, no padding; fragment order and staging bound.");
}

void test_generic_layout() {
    const Dflash2Config cfg = small_config();
    Dflash2WeightPlan plan;
    std::string err;
    CHECK(dflash2_weight_plan_build(cfg, plan, err));
    CHECK(err.empty());
    CHECK(plan.entries.size() == 21);
    CHECK(plan.fused_views.size() == 3);
    CHECK(plan.padding_bytes > 0);
    CHECK(plan.total_bytes == plan.source_bytes + plan.padding_bytes);
    check_plan_invariants(plan);

    uint64_t next = 0;
    for (const Dflash2WeightEntry& e : plan.entries) {
        if (e.region_start) {
            const uint64_t rem = next % plan.alignment_bytes;
            const uint64_t aligned = rem == 0 ? next : next + (plan.alignment_bytes - rem);
            CHECK(e.byte_offset == aligned);
            CHECK(e.padding_before_bytes == aligned - next);
        } else {
            CHECK(e.byte_offset == next);
            CHECK(e.padding_before_bytes == 0);
        }
        next = e.byte_offset + e.bytes;
    }
    CHECK(next == plan.total_bytes);

    const int64_t qw = cfg.q_width();
    const int64_t kvw = cfg.kv_width();
    const int64_t h = cfg.hidden_size;
    const int64_t inter = cfg.intermediate_size;
    const Dflash2WeightEntry& q = plan.entries[6 + 2];
    const Dflash2WeightEntry& k = plan.entries[6 + 3];
    const Dflash2WeightEntry& v = plan.entries[6 + 4];
    const Dflash2WeightEntry& gate = plan.entries[6 + 8];
    const Dflash2WeightEntry& up = plan.entries[6 + 9];
    const Dflash2FusedView* qkv = find_view(plan, Dflash2FusedViewKind::Qkv, 0);
    const Dflash2FusedView* kv = find_view(plan, Dflash2FusedViewKind::Kv, 0);
    const Dflash2FusedView* gate_up = find_view(plan, Dflash2FusedViewKind::GateUp, 0);
    CHECK(qkv != nullptr && kv != nullptr && gate_up != nullptr);
    CHECK(k.byte_offset == q.byte_offset + q.bytes);
    CHECK(v.byte_offset == k.byte_offset + k.bytes);
    CHECK(up.byte_offset == gate.byte_offset + gate.bytes);
    if (qkv && kv && gate_up) {
        CHECK(qkv->rows == qw + 2 * kvw);
        CHECK(qkv->cols == h);
        CHECK(kv->element_offset == qkv->element_offset + (uint64_t)qw * (uint64_t)h);
        CHECK(kv->element_offset == k.element_offset);
        CHECK(kv->rows == 2 * kvw);
        CHECK(gate_up->rows == 2 * inter);
        CHECK(gate_up->cols == h);
    }

    std::puts("[PASS 2/8] synthetic layout: 256-byte region alignment with explicit padding; fused rows contiguous.");
}

bool prepare_dir(const fs::path& dir) {
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir, ec);
    return !ec;
}

bool write_fixture(const fs::path& file, const Dflash2Config& cfg) {
    const auto specs = dflash2_expected_tensors(cfg);
    std::string header = "{";
    uint64_t offset = 0;
    for (size_t i = 0; i < specs.size(); ++i) {
        const Dflash2TensorSpec& s = specs[i];
        uint64_t elems = 0;
        if (!dflash2_detail::shape_elements(s.shape, elems)) return false;
        const uint64_t bytes = elems * nc_dflash2_weight_element_bytes;
        if (i) header += ",";
        header += "\"" + s.name + "\":{\"dtype\":\"BF16\",\"shape\":[";
        for (size_t d = 0; d < s.shape.size(); ++d) {
            if (d) header += ",";
            header += std::to_string(s.shape[d]);
        }
        header += "],\"data_offsets\":[" + std::to_string(offset) + "," +
                  std::to_string(offset + bytes) + "]}";
        offset += bytes;
    }
    header += "}";
    const uint64_t n = header.size();
    char len8[8];
    for (int i = 0; i < 8; ++i) len8[i] = (char)((n >> (8 * i)) & 0xff);
    std::ofstream f(file, std::ios::binary | std::ios::trunc);
    if (!f) return false;
    f.write(len8, 8);
    f.write(header.data(), (std::streamsize)header.size());
    f.close();
    std::error_code ec;
    fs::resize_file(file, 8 + n + offset, ec);
    return !ec;
}

void test_report_agreement(const fs::path& scratch) {
    const Dflash2Config cfg = small_config();
    Dflash2WeightPlan plan;
    std::string err;
    CHECK(dflash2_weight_plan_build(cfg, plan, err));
    CHECK(err.empty());

    const fs::path dir = scratch / "manifest";
    if (!prepare_dir(dir)) {
        std::fprintf(stderr, "FAIL report fixture: cannot prepare %s\n", dir.string().c_str());
        ++g_failures;
        return;
    }
    const fs::path file = dir / "model.safetensors";
    if (!write_fixture(file, cfg)) {
        std::fprintf(stderr, "FAIL report fixture: cannot write %s\n", file.string().c_str());
        ++g_failures;
        return;
    }

    Dflash2CheckpointReport rep;
    err.clear();
    CHECK(dflash2_checkpoint_open_validate(dir.string(), cfg, rep, err));
    if (!err.empty()) std::fprintf(stderr, "unexpected validation error: %s\n", err.c_str());
    CHECK(rep.tensors.size() == plan.entries.size());
    CHECK(rep.tensors.size() == 21);
    CHECK(rep.total_bytes == plan.source_bytes);
    CHECK(rep.total_bytes == plan.total_bytes - plan.padding_bytes);

    err.clear();
    CHECK(dflash2_weight_plan_verify_report(plan, rep, err));
    CHECK(err.empty());
    if (rep.tensors.empty()) return;

    auto expect_reject = [&](const char* what, const Dflash2CheckpointReport& bad,
                             const char* needle) {
        std::string rerr;
        if (dflash2_weight_plan_verify_report(plan, bad, rerr)) {
            std::fprintf(stderr, "FAIL report %s: accepted, want rejection\n", what);
            ++g_failures;
            return;
        }
        if (rerr.find(needle) == std::string::npos) {
            std::fprintf(stderr, "FAIL report %s: message \"%s\" lacks \"%s\"\n",
                         what, rerr.c_str(), needle);
            ++g_failures;
        }
    };
    {
        Dflash2CheckpointReport bad = rep;
        bad.tensors.pop_back();
        expect_reject("missing entry", bad, "count mismatch");
    }
    {
        Dflash2CheckpointReport bad = rep;
        bad.tensors[0].shape = {1, 1};
        expect_reject("shape drift", bad, "shape mismatch");
    }
    {
        Dflash2CheckpointReport bad = rep;
        bad.tensors[0].nbytes += 2;
        expect_reject("byte drift", bad, "payload size mismatch");
    }
    {
        Dflash2CheckpointReport bad = rep;
        bad.tensors[0].dtype = "F32";
        expect_reject("dtype drift", bad, "dtype mismatch");
    }
    {
        Dflash2CheckpointReport bad = rep;
        bad.total_bytes += 1;
        expect_reject("total drift", bad, "total bytes mismatch");
    }

    std::puts("[PASS 3/8] plan/report agreement: synthetic safetensors validated and consumed entry-for-entry.");
}

void test_target_bind() {
    const Dflash2Config cfg = published_config();
    Dflash2TargetBindFacts base;
    base.gpu_count = 1;
    base.peer_device = -1;
    base.selected_device = 1;
    base.stream_device = 1;
    base.target_blocks = 40;
    base.hidden_size = 3072;
    base.vocab_size = 262144;
    base.head_present = true;
    base.head_storage_present = true;
    base.head_storage_aligned = true;
    base.head_device = 1;
    base.head_rows = 262144;
    base.head_cols = 3072;
    base.head_kind = Dflash2HeadKind::BF16;
    base.head_qtype = NcQuantType::BF16;
    base.head_act_scratch_aligned = true;
    base.embedding_source_present = true;
    base.embedding_vocab_size = 262144;
    base.embedding_hidden_size = 3072;
    base.embedding_row_bytes = 3072ULL * 2ULL;
    base.embedding_qtype = NcQuantType::BF16;
    base.tap_capture_enabled = true;
    base.taps_present = true;
    base.taps_device = 1;

    std::string err;
    CHECK(dflash2_target_bind_ok(cfg, base, err));
    CHECK(err.empty());

    auto expect_reject = [&](const char* what, Dflash2TargetBindFacts f,
                             const char* needle) {
        std::string berr;
        if (dflash2_target_bind_ok(cfg, f, berr)) {
            std::fprintf(stderr, "FAIL target bind %s: accepted, want rejection\n", what);
            ++g_failures;
            return;
        }
        if (berr.find(needle) == std::string::npos) {
            std::fprintf(stderr, "FAIL target bind %s: message \"%s\" lacks \"%s\"\n",
                         what, berr.c_str(), needle);
            ++g_failures;
        }
    };
    { auto f = base; f.gpu_count = 2; expect_reject("multi gpu", f, "single GPU"); }
    // Opt-in two-GPU bind: the gate widens to two cards, and every device fact (ring, stream, head)
    // must still name the same card - the head GPU where the ring lives. One card with the flag set
    // is still fine, a third is not, and a peer expert device is refused with the flag on too.
    {
        auto f = base;
        f.multi_gpu = true;
        CHECK(dflash2_target_bind_ok(cfg, f, err));          // gpu_count 1, flag on
        f.gpu_count = 2;
        CHECK(dflash2_target_bind_ok(cfg, f, err));          // two cards, all four devices on device 1
        CHECK(err.empty());
        auto mismatched = f;
        mismatched.taps_device = 0;
        expect_reject("multi gpu taps device", mismatched, "tap ring device");
        mismatched = f;
        mismatched.stream_device = 0;
        expect_reject("multi gpu stream device", mismatched, "compute stream device");
        mismatched = f;
        mismatched.head_device = 0;
        expect_reject("multi gpu head device", mismatched, "head device");
        mismatched = f;
        mismatched.selected_device = 3;
        mismatched.taps_device = 1;
        expect_reject("multi gpu selected device", mismatched, "tap ring device");
        auto peer = f;
        peer.peer_device = 0;
        expect_reject("multi gpu peer device", peer, "peer_device=0");
        auto three = f;
        three.gpu_count = 3;
        expect_reject("multi gpu three cards", three, "at most 2 GPUs");
        auto zero = f;
        zero.gpu_count = 0;
        expect_reject("multi gpu zero cards", zero, "at most 2 GPUs");
        auto geometry = f;
        geometry.target_blocks = 39;
        expect_reject("multi gpu geometry", geometry, "40 target blocks");
    }
    { auto f = base; f.peer_device = 0; expect_reject("peer device", f, "peer_device=0"); }
    { auto f = base; f.target_blocks = 39; expect_reject("wrong blocks", f, "40 target blocks"); }
    { auto f = base; f.hidden_size = 2048; expect_reject("wrong hidden", f, "hidden=3072"); }
    { auto f = base; f.selected_device = -1; expect_reject("missing device", f, "selected target device"); }
    { auto f = base; f.stream_device = 0; expect_reject("stream device", f, "compute stream device"); }
    { auto f = base; f.vocab_size = 32000; expect_reject("wrong vocab", f, "vocabulary"); }
    { auto f = base; f.tap_capture_enabled = false; expect_reject("capture off", f, "tap capture"); }
    { auto f = base; f.taps_present = false; expect_reject("missing taps", f, "tap ring"); }
    { auto f = base; f.taps_device = 0; expect_reject("taps device", f, "tap ring device"); }
    { auto f = base; f.head_present = false; expect_reject("missing head", f, "target head"); }
    { auto f = base; f.head_storage_present = false; expect_reject("missing head storage", f, "head storage"); }
    { auto f = base; f.head_storage_aligned = false; expect_reject("head alignment", f, "16-byte aligned"); }
    { auto f = base; f.head_device = 0; expect_reject("head device", f, "head device"); }
    { auto f = base; f.head_rows = 32000; expect_reject("head rows", f, "head dimensions"); }
    { auto f = base; f.head_cols = 2048; expect_reject("head cols", f, "head dimensions"); }
    { auto f = base; f.embedding_source_present = false; expect_reject("missing embedding", f, "embedding source"); }
    { auto f = base; f.embedding_vocab_size = 32000; expect_reject("embedding vocab", f, "embedding dimensions"); }
    { auto f = base; f.embedding_hidden_size = 2048; expect_reject("embedding hidden", f, "embedding dimensions"); }
    { auto f = base; f.embedding_row_bytes = 3072; expect_reject("embedding row", f, "embedding row size"); }
    { auto f = base; f.embedding_qtype = NcQuantType::UNKNOWN; expect_reject("embedding dtype unknown", f, "embedding dtype"); }
    { auto f = base; f.embedding_qtype = NcQuantType::MXFP4_OCP; expect_reject("embedding dtype unsupported", f, "embedding dtype"); }
    { auto f = base; f.embedding_qtype = NcQuantType::S4_K; expect_reject("embedding dtype sk", f, "embedding dtype"); }
    {
        auto f = base;
        f.embedding_qtype = NcQuantType::Q8_0;
        f.embedding_row_bytes = nc_qtype_row_bytes(NcQuantType::Q8_0, 3072);
        CHECK(dflash2_target_bind_ok(cfg, f, err));
        f.embedding_qtype = NcQuantType::Q4_K;
        f.embedding_row_bytes = nc_qtype_row_bytes(NcQuantType::Q4_K, 3072);
        CHECK(dflash2_target_bind_ok(cfg, f, err));
        f.embedding_qtype = NcQuantType::MXFP4_BLK;
        f.embedding_row_bytes = nc_qtype_row_bytes(NcQuantType::MXFP4_BLK, 3072);
        CHECK(dflash2_target_bind_ok(cfg, f, err));
    }
    { auto f = base; f.head_kind = Dflash2HeadKind::Unknown; expect_reject("head kind", f, "head dtype"); }

    std::puts("[PASS 4/8] target bind: accepts actual device id; rejects device, vocab, head, embedding and tap mismatches; the multi-GPU opt-in adds a second card but keeps one device for ring, stream and head.");
}

void test_f3_contract_and_embedding() {
    std::string err;
    CHECK(dflash2_head_projection_call_ok(1, err));
    CHECK(dflash2_head_projection_call_ok(6, err));
    CHECK(!dflash2_head_projection_call_ok(0, err));
    CHECK(!dflash2_head_projection_call_ok(7, err));
    CHECK(!dflash2_head_projection_call_ok(15, err));

    const Dflash2Config cfg = published_config();
    Dflash2TargetBindFacts base;
    base.gpu_count = 1;
    base.peer_device = -1;
    base.selected_device = 2;
    base.stream_device = 2;
    base.target_blocks = 40;
    base.hidden_size = 3072;
    base.vocab_size = 262144;
    base.head_present = true;
    base.head_storage_present = true;
    base.head_storage_aligned = true;
    base.head_device = 2;
    base.head_rows = 262144;
    base.head_cols = 3072;
    base.head_kind = Dflash2HeadKind::BF16;
    base.head_qtype = NcQuantType::BF16;
    base.head_act_scratch_aligned = true;
    base.embedding_source_present = true;
    base.embedding_vocab_size = 262144;
    base.embedding_hidden_size = 3072;
    base.embedding_row_bytes = 3072ULL * 2ULL;
    base.embedding_qtype = NcQuantType::BF16;
    base.tap_capture_enabled = true;
    base.taps_present = true;
    base.taps_device = 2;

    CHECK(dflash2_head_projection_contract(cfg, base, err));
    {
        auto f = base;
        f.head_kind = Dflash2HeadKind::FP8_B32;
        CHECK(dflash2_head_projection_contract(cfg, f, err));
    }
    {
        auto f = base;
        f.head_kind = Dflash2HeadKind::F16;
        CHECK(dflash2_head_projection_contract(cfg, f, err));
    }
    {
        auto f = base;
        f.head_kind = Dflash2HeadKind::F32;
        CHECK(dflash2_head_projection_contract(cfg, f, err));
    }
    {
        auto f = base;
        f.head_storage_aligned = false;
        CHECK(!dflash2_head_projection_contract(cfg, f, err));
        CHECK(err.find("16-byte aligned") != std::string::npos);
    }
    {
        auto f = base;
        f.head_kind = Dflash2HeadKind::KQuant;
        f.head_qtype = NcQuantType::Q4_K;
        CHECK(!dflash2_head_projection_contract(cfg, f, err));
        CHECK(err.find("activation scratch") != std::string::npos);
        f.head_act_scratch_present = true;
        f.head_act_scratch_bytes = nc_dflash2_draft_head_activation_scratch_bytes(3072) - 1;
        CHECK(!dflash2_head_projection_contract(cfg, f, err));
        f.head_act_scratch_aligned = false;
        f.head_act_scratch_bytes = nc_dflash2_draft_head_activation_scratch_bytes(3072);
        CHECK(!dflash2_head_projection_contract(cfg, f, err));
        CHECK(err.find("16-byte-aligned activation scratch") != std::string::npos);
        f.head_act_scratch_aligned = true;
        CHECK(dflash2_head_projection_contract(cfg, f, err));
        CHECK(f.head_act_scratch_bytes == 6ULL * (3072ULL + 2ULL * (((96ULL * 4ULL) + 15ULL) & ~15ULL)));
        f.head_qtype = NcQuantType::Q4_0;
        CHECK(dflash2_head_projection_contract(cfg, f, err));
        f.head_qtype = NcQuantType::Q2_K;
        CHECK(dflash2_head_projection_contract(cfg, f, err));
        f.head_qtype = NcQuantType::Q6_K;
        CHECK(dflash2_head_projection_contract(cfg, f, err));
        f.head_qtype = NcQuantType::UNKNOWN;
        CHECK(!dflash2_head_projection_contract(cfg, f, err));
        CHECK(err.find("head_qtype") != std::string::npos);
        f.head_qtype = NcQuantType::BF16;
        CHECK(!dflash2_head_projection_contract(cfg, f, err));
        CHECK(err.find("head_qtype") != std::string::npos);
    }
    {
        Dflash2Config bad = cfg;
        bad.hidden_size = 30;
        auto f = base;
        f.head_cols = 30;
        f.head_kind = Dflash2HeadKind::BF16;
        CHECK(!dflash2_head_projection_contract(bad, f, err));
        CHECK(err.find("BF16 head") != std::string::npos);
        f.head_kind = Dflash2HeadKind::FP8_B32;
        CHECK(!dflash2_head_projection_contract(bad, f, err));
        f.head_kind = Dflash2HeadKind::F16;
        CHECK(!dflash2_head_projection_contract(bad, f, err));
        f.head_kind = Dflash2HeadKind::F32;
        CHECK(!dflash2_head_projection_contract(bad, f, err));
        f.head_kind = Dflash2HeadKind::KQuant;
        CHECK(!dflash2_head_projection_contract(bad, f, err));
    }
    {
        Dflash2Config bad = cfg;
        bad.hidden_size = 3070;
        auto f = base;
        f.head_cols = 3070;
        f.head_kind = Dflash2HeadKind::F32;
        CHECK(!dflash2_head_projection_contract(bad, f, err));
        f.head_kind = Dflash2HeadKind::FP8_B32;
        CHECK(!dflash2_head_projection_contract(bad, f, err));
        CHECK(err.find("FP8 head requires K % 32") != std::string::npos);
    }
    {
        Dflash2Config bad = cfg;
        bad.hidden_size = 3088;
        auto f = base;
        f.head_cols = 3088;
        f.head_kind = Dflash2HeadKind::FP8_B32;
        CHECK(!dflash2_head_projection_contract(bad, f, err));
        CHECK(err.find("FP8 head requires K % 32") != std::string::npos);
        f.head_kind = Dflash2HeadKind::BF16;
        CHECK(dflash2_head_projection_contract(bad, f, err));
        f.head_kind = Dflash2HeadKind::KQuant;
        f.head_qtype = NcQuantType::Q4_0;
        f.head_act_scratch_present = true;
        f.head_act_scratch_bytes = nc_dflash2_draft_head_activation_scratch_bytes(3088);
        CHECK(!dflash2_head_projection_contract(bad, f, err));
        CHECK(err.find("Q4_0 head requires K % 32") != std::string::npos);
        f.head_qtype = NcQuantType::Q4_K;
        f.head_act_scratch_bytes = nc_dflash2_draft_head_activation_scratch_bytes(3104);
        CHECK(!dflash2_head_projection_contract(bad, f, err));
        CHECK(err.find("Q4_K head requires K % 256") != std::string::npos);
    }
    {
        Dflash2Config bad = cfg;
        bad.hidden_size = 3104;
        auto f = base;
        f.head_cols = 3104;
        f.head_kind = Dflash2HeadKind::KQuant;
        f.head_qtype = NcQuantType::Q4_K;
        f.head_act_scratch_present = true;
        f.head_act_scratch_bytes = nc_dflash2_draft_head_activation_scratch_bytes(3104);
        CHECK(!dflash2_head_projection_contract(bad, f, err));
        CHECK(err.find("Q4_K head requires K % 256") != std::string::npos);
        f.head_qtype = NcQuantType::Q8_0;
        CHECK(dflash2_head_projection_contract(bad, f, err));
    }

    CHECK(dflash2_draft_target_geometry_ok(cfg, 40, 3072, 262144, err));
    CHECK(!dflash2_draft_target_geometry_ok(cfg, 39, 3072, 262144, err));
    CHECK(!dflash2_draft_target_geometry_ok(cfg, 40, 2048, 262144, err));
    CHECK(!dflash2_draft_target_geometry_ok(cfg, 40, 3072, 32000, err));

    {
        const int H = 4;
        std::vector<uint16_t> raw(3 * (size_t)H);
        for (size_t i = 0; i < raw.size(); ++i) raw[i] = (uint16_t)(0x3f80u + i);
        Dflash2EmbeddingSource src;
        src.raw = reinterpret_cast<const uint8_t*>(raw.data());
        src.row_bytes = (size_t)H * 2;
        src.vocab_size = 3;
        src.hidden_size = H;
        src.qtype = NcQuantType::BF16;
        std::vector<uint16_t> dst((size_t)H, 0);
        std::vector<float> tmp;
        CHECK(dflash2_gather_embedding_row(src, 1, dst.data(), tmp));
        CHECK(dst[0] == raw[(size_t)H]);
        CHECK(dst[H - 1] == raw[2 * (size_t)H - 1]);
        CHECK(dflash2_gather_embedding_row(src, -5, dst.data(), tmp));
        CHECK(dst[0] == raw[0]);
        CHECK(dflash2_gather_embedding_row(src, 99, dst.data(), tmp));
        CHECK(dst[0] == raw[0]);

        std::vector<uint16_t> untouched((size_t)H, 0xbeefu);
        auto bad = src;
        bad.row_bytes = (size_t)H * 2 - 1;
        CHECK(!dflash2_gather_embedding_row(bad, 0, untouched.data(), tmp));
        CHECK(untouched[0] == 0xbeefu);
        bad = src;
        bad.qtype = NcQuantType::S4_K;
        bad.hidden_size = 256;
        bad.row_bytes = 134;
        CHECK(!dflash2_gather_embedding_row(bad, 0, untouched.data(), tmp));
        CHECK(untouched[0] == 0xbeefu);

        const float vals[2][H] = {{1.0f, -2.0f, 0.5f, 3.25f}, {4.0f, 5.0f, 6.0f, 7.0f}};
        Dflash2EmbeddingSource fsrc;
        fsrc.raw = reinterpret_cast<const uint8_t*>(vals);
        fsrc.row_bytes = (size_t)H * 4;
        fsrc.vocab_size = 2;
        fsrc.hidden_size = H;
        fsrc.qtype = NcQuantType::F32;
        CHECK(dflash2_gather_embedding_row(fsrc, 1, dst.data(), tmp));
        CHECK(tmp.size() == (size_t)H);
        for (int i = 0; i < H; ++i)
            CHECK(dst[(size_t)i] == nc_dq::f32_to_bf16_rn(vals[1][i]));

        CHECK(dflash2_embedding_qtype_supported(NcQuantType::BF16));
        CHECK(dflash2_embedding_qtype_supported(NcQuantType::F32));
        CHECK(dflash2_embedding_qtype_supported(NcQuantType::F16));
        CHECK(dflash2_embedding_qtype_supported(NcQuantType::Q4_0));
        CHECK(dflash2_embedding_qtype_supported(NcQuantType::Q8_0));
        CHECK(dflash2_embedding_qtype_supported(NcQuantType::Q2_K));
        CHECK(dflash2_embedding_qtype_supported(NcQuantType::Q6_K));
        CHECK(dflash2_embedding_qtype_supported(NcQuantType::MXFP4_BLK));
        CHECK(!dflash2_embedding_qtype_supported(NcQuantType::FP8_B32));
        CHECK(!dflash2_embedding_qtype_supported(NcQuantType::MXFP4_OCP));
        CHECK(!dflash2_embedding_qtype_supported(NcQuantType::S4_K));
        CHECK(!dflash2_embedding_qtype_supported(NcQuantType::S3_K));
        CHECK(!dflash2_embedding_qtype_supported(NcQuantType::S2_K));
        CHECK(!dflash2_embedding_qtype_supported(NcQuantType::UNKNOWN));
    }

    std::puts("[PASS 5/8] F3 head contract: M <= 6 chunking, kind-specific K alignment and K-quant activation scratch; embedding gather and clamp.");
}

void test_ownership_failure_paths() {
    Dflash2DraftOwnership o;
    CHECK(!o.is_loaded());
    CHECK(!o.owns_slab());
    CHECK(!o.pending_release());

    o.slab_allocated();
    CHECK(o.owns_slab());
    CHECK(!o.is_loaded());
    CHECK(o.pending_release());

    o.bind_loaded();
    CHECK(o.is_loaded());
    CHECK(o.owns_slab());
    CHECK(!o.pending_release());

    o.clear_binding();
    CHECK(!o.is_loaded());
    CHECK(o.owns_slab());
    CHECK(o.pending_release());
    CHECK(!o.finish_release(false));
    CHECK(!o.is_loaded());
    CHECK(o.owns_slab());
    CHECK(o.pending_release());

    CHECK(!o.finish_release(false));
    CHECK(o.owns_slab());
    CHECK(o.pending_release());
    CHECK(o.finish_release(true));
    CHECK(!o.is_loaded());
    CHECK(!o.owns_slab());
    CHECK(!o.pending_release());

    o.slab_allocated();
    o.bind_loaded();
    CHECK(o.is_loaded());
    CHECK(o.finish_release(true));
    CHECK(!o.is_loaded());
    CHECK(!o.owns_slab());
    CHECK(!o.pending_release());

    o.bind_loaded();
    o.clear_binding();
    o.finish_release(false);
    CHECK(o.pending_release());
    CHECK(!o.is_loaded());

    std::puts("[PASS 6/8] ownership failure path: failed release clears loaded state and retains slab ownership for retry.");
}

void test_load_vram_estimate() {
    constexpr uint64_t MiB = 1024ULL * 1024ULL;
    constexpr uint64_t GiB = 1024ULL * MiB;
    constexpr uint64_t model = 1000ULL;
    constexpr uint64_t kv = 2000ULL;
    constexpr uint64_t draft = 3000ULL;
    constexpr uint64_t base = model + kv + draft;
    constexpr uint64_t row_bytes = (uint64_t)nc_dflash2_tap_row_bytes();
    CHECK(row_bytes == 30720ULL);

    Dflash2LoadVramEstimate e;
    std::string err;
    CHECK(dflash2_load_vram_estimate(model, kv, draft, false, 4096, e, err));
    CHECK(e.model_bytes == model);
    CHECK(e.kv_bytes == kv);
    CHECK(e.draft_slab_bytes == draft);
    CHECK(e.tap_ring_bytes == 0);
    CHECK(e.total_bytes == base);

    CHECK(dflash2_load_vram_estimate(model, kv, draft, true, 256, e, err));
    CHECK(e.tap_ring_bytes == 256ULL * row_bytes);
    CHECK(e.tap_ring_bytes == 7864320ULL);
    CHECK(e.total_bytes == base + e.tap_ring_bytes);

    CHECK(dflash2_load_vram_estimate(model, kv, draft, true, 512, e, err));
    CHECK(e.tap_ring_bytes == 512ULL * row_bytes);
    CHECK(e.tap_ring_bytes == 15728640ULL);
    CHECK(e.total_bytes == base + 512ULL * row_bytes);

    int chosen = -1;
    uint64_t need = 0;
    CHECK(dflash2_auto_max_chunk_estimate(base + 8ULL * GiB, model, kv, draft,
                                          false, false, chosen, need, err));
    CHECK(chosen == 4096);
    CHECK(need == base);
    CHECK(dflash2_auto_max_chunk_estimate(base + 4ULL * GiB, model, kv, draft,
                                          false, false, chosen, need, err));
    CHECK(chosen == 2048);
    CHECK(need == base);
    CHECK(dflash2_auto_max_chunk_estimate(base + 1536ULL * MiB, model, kv, draft,
                                          false, false, chosen, need, err));
    CHECK(chosen == 1024);
    CHECK(need == base);
    CHECK(dflash2_auto_max_chunk_estimate(base + 1024ULL * MiB, model, kv, draft,
                                          false, false, chosen, need, err));
    CHECK(chosen == 256);
    CHECK(need == base);
    CHECK(dflash2_auto_max_chunk_estimate(12ULL * GiB, 11ULL * GiB, 0, 0,
                                          false, false, chosen, need, err));
    CHECK(chosen == 256);
    CHECK(need == 11ULL * GiB);
    CHECK(dflash2_auto_max_chunk_estimate(12ULL * GiB, 11ULL * GiB, 0, 0,
                                          false, true, chosen, need, err));
    CHECK(chosen == 1024);
    CHECK(need == 11ULL * GiB);

    const uint64_t tap4096 = 4096ULL * row_bytes;
    const uint64_t tap2048 = 2048ULL * row_bytes;
    const uint64_t tap1024 = 1024ULL * row_bytes;
    CHECK(tap4096 == 125829120ULL);
    CHECK(tap2048 == 62914560ULL);
    CHECK(tap1024 == 31457280ULL);

    CHECK(dflash2_auto_max_chunk_estimate(base + 8ULL * GiB + tap2048, model, kv, draft,
                                          false, false, chosen, need, err));
    CHECK(chosen == 4096);
    CHECK(need == base);
    CHECK(dflash2_auto_max_chunk_estimate(base + 8ULL * GiB + tap2048, model, kv, draft,
                                          true, false, chosen, need, err));
    CHECK(chosen == 2048);
    CHECK(need == base + tap2048);

    CHECK(dflash2_auto_max_chunk_estimate(base + 2ULL * GiB, model, kv, draft,
                                          true, false, chosen, need, err));
    CHECK(chosen == 1024);
    CHECK(need == base + tap1024);
    CHECK(dflash2_auto_max_chunk_estimate(base + 1ULL * GiB, model, kv, draft,
                                          true, false, chosen, need, err));
    CHECK(chosen == 256);
    CHECK(need == base + 256ULL * row_bytes);

    Dflash2LoadVramEstimate untouched;
    untouched.total_bytes = 0x1234ULL;
    err.clear();
    CHECK(!dflash2_load_vram_estimate(std::numeric_limits<uint64_t>::max(), 1, 0, false, 256,
                                      untouched, err));
    CHECK(untouched.total_bytes == 0x1234ULL);
    CHECK(err.find("overflow") != std::string::npos);

    err.clear();
    CHECK(!dflash2_load_vram_estimate(100, 200,
                                      std::numeric_limits<uint64_t>::max() - 100, false, 256,
                                      untouched, err));
    CHECK(untouched.total_bytes == 0x1234ULL);
    CHECK(err.find("overflow") != std::string::npos);

    err.clear();
    const uint64_t too_many_rows = std::numeric_limits<uint64_t>::max() / row_bytes + 1;
    CHECK(!dflash2_load_vram_estimate(0, 0, 0, true, too_many_rows, untouched, err));
    CHECK(untouched.total_bytes == 0x1234ULL);
    CHECK(err.find("overflow") != std::string::npos);

    err.clear();
    CHECK(!dflash2_load_vram_estimate(0, 0, 0, true, 0, untouched, err));
    CHECK(untouched.total_bytes == 0x1234ULL);
    CHECK(err.find("max_chunk") != std::string::npos);

    err.clear();
    int bad_chosen = 777;
    uint64_t bad_need = 888;
    CHECK(!dflash2_auto_max_chunk_estimate(0, std::numeric_limits<uint64_t>::max() - 10, 11, 0,
                                           false, false, bad_chosen, bad_need, err));
    CHECK(bad_chosen == 777);
    CHECK(bad_need == 888);
    CHECK(err.find("overflow") != std::string::npos);

    // Host-placed experts (--dflash2-multi-gpu): the routed-expert tensors leave the VRAM figure.
    // Names are the two real shapes this engine reads: GGUF ffn_up_exps/ffn_down_exps and the
    // Safetensors .experts.<e>. form.
    {
        const std::vector<std::pair<std::string, uint64_t>> tensors = {
            {"token_embd.weight", 1000},
            {"blk.0.attn_q.weight", 200},
            {"blk.0.ffn_up_exps.weight", 5000},
            {"blk.0.ffn_down_exps.weight", 4000},
            {"output.weight", 300},
        };
        CHECK(nc_dflash2_host_expert_tensor_name("blk.0.ffn_up_exps.weight"));
        CHECK(nc_dflash2_host_expert_tensor_name("blk.0.ffn_down_exps.weight"));
        CHECK(nc_dflash2_host_expert_tensor_name("model.layers.3.experts.7.w1.weight"));
        CHECK(!nc_dflash2_host_expert_tensor_name("blk.0.attn_q.weight"));
        CHECK(!nc_dflash2_host_expert_tensor_name("output.weight"));
        CHECK(nc_dflash2_estimate_model_bytes(tensors, false) == 10500ULL);   // every tensor
        CHECK(nc_dflash2_estimate_model_bytes(tensors, true) == 1500ULL);     // experts left out
        CHECK(nc_dflash2_estimate_model_bytes({}, false) == 0ULL);
        CHECK(nc_dflash2_estimate_model_bytes({}, true) == 0ULL);
        // The estimate is what the load feeds the helper: total with the residents only must be small
        // enough that the same free VRAM admits a capture it would refuse with the expert bytes in.
        const uint64_t residents = nc_dflash2_estimate_model_bytes(tensors, true);
        Dflash2LoadVramEstimate with_experts, without_experts;
        CHECK(dflash2_load_vram_estimate(nc_dflash2_estimate_model_bytes(tensors, false), kv, draft, true,
                                         256, with_experts, err));
        CHECK(dflash2_load_vram_estimate(residents, kv, draft, true, 256, without_experts, err));
        CHECK(without_experts.total_bytes + 9000ULL == with_experts.total_bytes);
    }

    // Free VRAM budget: the first card alone by default (unchanged), both cards summed with the opt-in.
    {
        const uint64_t reserve = 384ULL * MiB;
        const std::vector<uint64_t> one = {4ULL * GiB};
        const std::vector<uint64_t> two = {4ULL * GiB, 3ULL * GiB};
        CHECK(nc_dflash2_estimate_avail_bytes(one, reserve, false) == 4ULL * GiB - reserve);
        CHECK(nc_dflash2_estimate_avail_bytes(two, reserve, false) == 4ULL * GiB - reserve);
        CHECK(nc_dflash2_estimate_avail_bytes(two, reserve, true) == 7ULL * GiB - 2ULL * reserve);
        const std::vector<uint64_t> short_card = {4ULL * GiB, reserve / 2};
        CHECK(nc_dflash2_estimate_avail_bytes(short_card, reserve, true) == 4ULL * GiB - reserve);
        const std::vector<uint64_t> below = {reserve / 2};
        CHECK(nc_dflash2_estimate_avail_bytes(below, reserve, false) == 0ULL);
        CHECK(nc_dflash2_estimate_avail_bytes(below, reserve, true) == 0ULL);
        CHECK(nc_dflash2_estimate_avail_bytes({}, reserve, true) == 0ULL);
    }

    std::puts("[PASS 7/8] load VRAM estimate: draft slab and capture tap ring counted once per candidate/explicit Tmax, auto thresholds preserved, host-placed experts excluded, free VRAM summed only with the opt-in, overflow rejected.");
}

// CPU-safe half of the retained target-bind facts: the head storage
// classification the loader and the head actuals share, and the stale-bind
// guards a runtime calls before serving retained facts. The retention itself
// lives on the CUDA-side loader object and is not exercised here.
void test_bind_fact_helpers() {
    using namespace dflash2_detail;

    uint8_t* const aligned = reinterpret_cast<uint8_t*>(0x1000000000ULL);
    uint8_t* const misaligned = aligned + 1;

    // Classification, exactly the loader's pre-existing rule: BF16 needs
    // !is_fp8, qtype FP8_B32 or a stray is_fp8 wins over every other qtype, and
    // K-quant follows nc_qtype_is_kquant().
    CHECK(head_kind_of(NcQuantType::BF16, false) == Dflash2HeadKind::BF16);
    CHECK(head_kind_of(NcQuantType::BF16, true) == Dflash2HeadKind::FP8_B32);
    CHECK(head_kind_of(NcQuantType::FP8_B32, false) == Dflash2HeadKind::FP8_B32);
    CHECK(head_kind_of(NcQuantType::FP8_B32, true) == Dflash2HeadKind::FP8_B32);
    CHECK(head_kind_of(NcQuantType::F16, false) == Dflash2HeadKind::F16);
    CHECK(head_kind_of(NcQuantType::F16, true) == Dflash2HeadKind::FP8_B32);
    CHECK(head_kind_of(NcQuantType::F32, false) == Dflash2HeadKind::F32);
    CHECK(head_kind_of(NcQuantType::F32, true) == Dflash2HeadKind::FP8_B32);
    for (NcQuantType qt : {NcQuantType::Q4_0, NcQuantType::Q4_1, NcQuantType::Q5_0,
                           NcQuantType::Q5_1, NcQuantType::Q8_0, NcQuantType::Q2_K,
                           NcQuantType::Q3_K, NcQuantType::Q4_K, NcQuantType::Q5_K,
                           NcQuantType::Q6_K}) {
        CHECK(nc_qtype_is_kquant(qt));
        CHECK(head_kind_of(qt, false) == Dflash2HeadKind::KQuant);
        CHECK(head_kind_of(qt, true) == Dflash2HeadKind::FP8_B32);
    }
    CHECK(head_kind_of(NcQuantType::UNKNOWN, false) == Dflash2HeadKind::Unknown);
    CHECK(head_kind_of(NcQuantType::UNKNOWN, true) == Dflash2HeadKind::FP8_B32);
    CHECK(head_kind_of(NcQuantType::MXFP4_BLK, false) == Dflash2HeadKind::Unknown);

    // Storage pointer selection and validity per kind.
    CHECK(head_storage_ptr(Dflash2HeadKind::BF16, aligned, misaligned) == aligned);
    CHECK(head_storage_ptr(Dflash2HeadKind::FP8_B32, aligned, misaligned) == misaligned);
    CHECK(head_storage_ptr(Dflash2HeadKind::KQuant, aligned, misaligned) == misaligned);
    CHECK(head_storage_ptr(Dflash2HeadKind::F16, aligned, misaligned) == misaligned);
    CHECK(head_storage_ptr(Dflash2HeadKind::F32, aligned, misaligned) == misaligned);
    CHECK(head_storage_ptr(Dflash2HeadKind::Unknown, aligned, misaligned) == nullptr);
    CHECK(head_storage_ok(Dflash2HeadKind::BF16, aligned, misaligned, nullptr));
    CHECK(!head_storage_ok(Dflash2HeadKind::BF16, nullptr, misaligned, nullptr));
    CHECK(head_storage_ok(Dflash2HeadKind::FP8_B32, nullptr, aligned, aligned));
    CHECK(!head_storage_ok(Dflash2HeadKind::FP8_B32, nullptr, aligned, nullptr));
    CHECK(!head_storage_ok(Dflash2HeadKind::FP8_B32, nullptr, nullptr, aligned));
    CHECK(head_storage_ok(Dflash2HeadKind::KQuant, nullptr, aligned, nullptr));
    CHECK(!head_storage_ok(Dflash2HeadKind::KQuant, aligned, nullptr, nullptr));
    CHECK(!head_storage_ok(Dflash2HeadKind::Unknown, aligned, aligned, aligned));
    CHECK(head_storage_aligned(Dflash2HeadKind::BF16, aligned, misaligned));
    CHECK(!head_storage_aligned(Dflash2HeadKind::BF16, misaligned, aligned));
    CHECK(head_storage_aligned(Dflash2HeadKind::FP8_B32, misaligned, aligned));
    CHECK(!head_storage_aligned(Dflash2HeadKind::FP8_B32, aligned, misaligned));
    CHECK(!head_storage_aligned(Dflash2HeadKind::Unknown, aligned, aligned));

    // is_fp8 is a storage form only for BF16-as-FP8 and for qtype FP8_B32. F16,
    // F32, K-quant and unknown qtypes route by qtype alone, so the head wrapper
    // refuses a stray flag; every combination that was valid before stays valid.
    CHECK(head_fp8_flag_ok(NcQuantType::BF16, true));
    CHECK(head_fp8_flag_ok(NcQuantType::BF16, false));
    CHECK(head_fp8_flag_ok(NcQuantType::FP8_B32, true));
    CHECK(head_fp8_flag_ok(NcQuantType::FP8_B32, false));
    for (NcQuantType qt : {NcQuantType::F16, NcQuantType::F32, NcQuantType::UNKNOWN,
                           NcQuantType::MXFP4_BLK, NcQuantType::Q4_0, NcQuantType::Q5_1,
                           NcQuantType::Q8_0, NcQuantType::Q2_K, NcQuantType::Q4_K,
                           NcQuantType::Q6_K}) {
        CHECK(head_fp8_flag_ok(qt, false));
        CHECK(!head_fp8_flag_ok(qt, true));
    }

    // Facts accepted by the bind gate, then the same borrowed head observed again.
    const Dflash2Config cfg = published_config();
    Dflash2TargetBindFacts facts;
    facts.gpu_count = 1;
    facts.peer_device = -1;
    facts.selected_device = 1;
    facts.stream_device = 1;
    facts.target_blocks = 40;
    facts.hidden_size = 3072;
    facts.vocab_size = 262144;
    facts.head_present = true;
    facts.head_storage_present = true;
    facts.head_storage_aligned = true;
    facts.head_device = 1;
    facts.head_rows = 262144;
    facts.head_cols = 3072;
    facts.head_kind = Dflash2HeadKind::BF16;
    facts.head_qtype = NcQuantType::BF16;
    facts.head_act_scratch_aligned = true;
    facts.embedding_source_present = true;
    facts.embedding_vocab_size = 262144;
    facts.embedding_hidden_size = 3072;
    facts.embedding_row_bytes = 3072ULL * 2ULL;
    facts.embedding_qtype = NcQuantType::BF16;
    facts.tap_capture_enabled = true;
    facts.taps_present = true;
    facts.taps_device = 1;
    std::string err;
    CHECK(dflash2_target_bind_ok(cfg, facts, err));

    {
        // The loader keeps its historical rule and classifies F16+is_fp8 as
        // FP8_B32, so retained facts can name FP8_B32 while the borrowed view
        // routes as F16. The guard refuses that pair early instead of letting a
        // runtime reach a head wrapper that can only fail.
        Dflash2TargetBindFacts stray = facts;
        stray.head_kind = Dflash2HeadKind::FP8_B32;
        stray.head_qtype = NcQuantType::F16;
        CHECK(!head_matches_facts(stray, NcQuantType::F16, true, 262144, 3072, nullptr,
                                  aligned, aligned));
        // Dropping the flag changes the storage kind the view routes to, so the
        // same qtype is still refused as drift against the stored FP8_B32 facts.
        CHECK(!head_matches_facts(stray, NcQuantType::F16, false, 262144, 3072, nullptr,
                                  aligned, nullptr));
        stray.head_qtype = NcQuantType::Q4_K;
        CHECK(!head_matches_facts(stray, NcQuantType::Q4_K, true, 262144, 3072, nullptr,
                                  aligned, nullptr));
        // The two storage forms that do use is_fp8 are unaffected.
        Dflash2TargetBindFacts bf16_as_fp8 = facts;
        bf16_as_fp8.head_kind = Dflash2HeadKind::FP8_B32;
        bf16_as_fp8.head_qtype = NcQuantType::BF16;
        CHECK(head_matches_facts(bf16_as_fp8, NcQuantType::BF16, true, 262144, 3072,
                                 nullptr, aligned, aligned));
    }

    CHECK(head_matches_facts(facts, NcQuantType::BF16, false, 262144, 3072, aligned,
                             nullptr, nullptr));
    CHECK(head_matches_facts(facts, NcQuantType::BF16, false, 262144, 3072, aligned,
                             aligned, aligned));
    CHECK(!head_matches_facts(facts, NcQuantType::BF16, false, 262144, 3072, nullptr,
                              nullptr, nullptr));
    CHECK(!head_matches_facts(facts, NcQuantType::BF16, false, 262144, 3072, misaligned,
                              nullptr, nullptr));
    CHECK(!head_matches_facts(facts, NcQuantType::BF16, true, 262144, 3072, aligned,
                              nullptr, nullptr));
    CHECK(!head_matches_facts(facts, NcQuantType::F16, false, 262144, 3072, aligned,
                              nullptr, nullptr));
    CHECK(!head_matches_facts(facts, NcQuantType::Q4_K, false, 262144, 3072, aligned,
                              nullptr, nullptr));
    CHECK(!head_matches_facts(facts, NcQuantType::BF16, false, 262143, 3072, aligned,
                              nullptr, nullptr));
    CHECK(!head_matches_facts(facts, NcQuantType::BF16, false, 262144, 3070, aligned,
                              nullptr, nullptr));
    CHECK(!head_matches_facts(facts, NcQuantType::UNKNOWN, false, 262144, 3072, aligned,
                              nullptr, nullptr));
    {
        Dflash2TargetBindFacts no_head = facts;
        no_head.head_present = false;
        CHECK(!head_matches_facts(no_head, NcQuantType::BF16, false, 262144, 3072, aligned,
                                  nullptr, nullptr));
    }
    {
        // FP8 facts demand both storage pointers; dropping either must not match.
        Dflash2TargetBindFacts fp8 = facts;
        fp8.head_kind = Dflash2HeadKind::FP8_B32;
        fp8.head_qtype = NcQuantType::FP8_B32;
        CHECK(head_matches_facts(fp8, NcQuantType::FP8_B32, false, 262144, 3072, nullptr,
                                 aligned, aligned));
        CHECK(!head_matches_facts(fp8, NcQuantType::FP8_B32, false, 262144, 3072, nullptr,
                                  aligned, nullptr));
        CHECK(!head_matches_facts(fp8, NcQuantType::FP8_B32, false, 262144, 3072, nullptr,
                                  misaligned, aligned));
    }

    {
        // Same kind, different qtype: the kind comparison alone cannot separate
        // the K-quant block layouts, so the qtype must be compared as well.
        Dflash2TargetBindFacts kq = facts;
        kq.head_kind = Dflash2HeadKind::KQuant;
        kq.head_qtype = NcQuantType::Q4_K;
        CHECK(head_matches_facts(kq, NcQuantType::Q4_K, false, 262144, 3072, nullptr,
                                 aligned, nullptr));
        CHECK(!head_matches_facts(kq, NcQuantType::Q5_K, false, 262144, 3072, nullptr,
                                  aligned, nullptr));
        CHECK(!head_matches_facts(kq, NcQuantType::Q6_K, false, 262144, 3072, nullptr,
                                  aligned, nullptr));
        CHECK(!head_matches_facts(kq, NcQuantType::Q8_0, false, 262144, 3072, nullptr,
                                  aligned, nullptr));
        CHECK(!head_matches_facts(kq, NcQuantType::BF16, false, 262144, 3072, aligned,
                                  nullptr, nullptr));
        // Kind parity but different qtype: BF16 storage with is_fp8 set classifies
        // as FP8_B32, which an FP8 qtype fact must still reject on qtype equality.
        Dflash2TargetBindFacts fp8q = facts;
        fp8q.head_kind = Dflash2HeadKind::FP8_B32;
        fp8q.head_qtype = NcQuantType::FP8_B32;
        CHECK(!head_matches_facts(fp8q, NcQuantType::BF16, true, 262144, 3072, aligned,
                                  nullptr, aligned));
    }

    // Embedding table guard.
    Dflash2EmbeddingSource src;
    src.raw = aligned;
    src.row_bytes = 3072ULL * 2ULL;
    src.vocab_size = 262144;
    src.hidden_size = 3072;
    src.qtype = NcQuantType::BF16;
    CHECK(embedding_matches_facts(facts, src));
    {
        Dflash2EmbeddingSource absent;
        CHECK(!embedding_matches_facts(facts, absent));
        Dflash2TargetBindFacts no_embedding = facts;
        no_embedding.embedding_source_present = false;
        CHECK(embedding_matches_facts(no_embedding, absent));
        CHECK(!embedding_matches_facts(no_embedding, src));
    }
    { auto s = src; s.vocab_size = 32000; CHECK(!embedding_matches_facts(facts, s)); }
    { auto s = src; s.hidden_size = 2048; CHECK(!embedding_matches_facts(facts, s)); }
    { auto s = src; s.row_bytes = 3072; CHECK(!embedding_matches_facts(facts, s)); }
    { auto s = src; s.qtype = NcQuantType::Q8_0; CHECK(!embedding_matches_facts(facts, s)); }
    { auto s = src; s.raw = nullptr; CHECK(!embedding_matches_facts(facts, s)); }

    std::puts("[PASS 8/8] bind-fact helpers: head kind/storage truth table, is_fp8-vs-qtype rule, stale-head and stale-embedding guards reject every drift and accept an identical re-observation.");
}

} // namespace

int main() {
    const fs::path scratch = fs::path(NEMOCHONK_TEST_FIXTURE_DIR) / "dflash2_weights_scratch";

    test_published_layout();
    test_generic_layout();
    test_report_agreement(scratch);
    test_target_bind();
    test_f3_contract_and_embedding();
    test_ownership_failure_paths();
    test_load_vram_estimate();
    test_bind_fact_helpers();

    std::error_code ec;
    fs::remove_all(scratch, ec);

    if (g_failures != 0) {
        std::fprintf(stderr, "FAIL: test_dflash2_weights (%d failed checks)\n", g_failures);
        return 1;
    }
    std::puts("PASS: test_dflash2_weights (published layout, synthetic alignment, report agreement, target bind, F3 contract, ownership failure path, load VRAM estimate, bind-fact helpers)");
    return 0;
}
