// engine/src/nemochonk/nc_dflash2_checkpoint.cu
//
// Native DFlash2 draft weight loader implementation. One direct cudaMalloc BF16
// slab on the actual selected target device, staged through one reusable host
// buffer, exposed as BF16/fused NcLinearWeight views. No draft execution.
#include "nc_dflash2_checkpoint.hpp"

#include <algorithm>
#include <climits>
#include <cstdio>
#include <cstring>
#include <memory>
#include <new>
#include <utility>

namespace strata::nemochonk {
namespace {

// The classification and alignment rules live in nc_dflash2_weights.hpp
// (dflash2_detail::head_kind_of/head_storage_ok/head_storage_aligned) so the
// retained facts, the head actuals and the host tests share one definition.
Dflash2HeadKind head_kind_of(const NcLinearWeight& w) {
    return dflash2_detail::head_kind_of(w.qtype, w.is_fp8);
}

bool head_storage_ok(const NcLinearWeight& w) {
    return dflash2_detail::head_storage_ok(head_kind_of(w), w.bf16, w.raw, w.e8m0);
}

bool head_storage_aligned(const NcLinearWeight& w) {
    return dflash2_detail::head_storage_aligned(head_kind_of(w), w.bf16, w.raw);
}

struct CurrentDeviceGuard {
    int previous = -1;
    bool active = false;
    ~CurrentDeviceGuard() {
        if (!active) return;
        const cudaError_t ce = cudaSetDevice(previous);
        if (ce != cudaSuccess) {
            std::fprintf(stderr,
                         "[nc] DFlash2 draft load: failed to restore device %d: %s\n",
                         previous, cudaGetErrorString(ce));
            (void)cudaGetLastError();
        }
    }
};

const Dflash2FusedView* find_fused(const Dflash2WeightPlan& plan, Dflash2FusedViewKind kind,
                                   int layer) {
    for (const Dflash2FusedView& v : plan.fused_views) {
        if (v.kind == kind && v.layer == layer) return &v;
    }
    return nullptr;
}

bool entry_rows_cols(const Dflash2WeightEntry& e, int& rows, int& cols) {
    if (e.shape.size() != 2 || e.shape[0] <= 0 || e.shape[1] <= 0 ||
        e.shape[0] > INT_MAX || e.shape[1] > INT_MAX) {
        return false;
    }
    rows = (int)e.shape[0];
    cols = (int)e.shape[1];
    return true;
}

NcLinearWeight make_bf16_view(__nv_bfloat16* slab, uint64_t element_offset, int rows, int cols) {
    NcLinearWeight w;
    w.qtype = NcQuantType::BF16;
    w.bf16 = slab + (size_t)element_offset;
    w.raw = nullptr;
    w.e8m0 = nullptr;
    w.N = rows;
    w.K = cols;
    w.is_fp8 = false;
    return w;
}

bool build_views(Dflash2DraftWeights& out, std::string& err) {
    const auto& entries = out.plan.entries;
    const size_t layers = (size_t)out.config.num_hidden_layers;
    if (entries.size() != (size_t)6 + layers * (size_t)15) {
        err = "DFlash2 draft weights: plan entry count disagrees with config";
        return false;
    }
    __nv_bfloat16* slab = out.slab;
    const auto raw_at = [&](size_t idx) -> const __nv_bfloat16* {
        return slab + (size_t)entries[idx].element_offset;
    };
    const auto dense_at = [&](size_t idx, NcLinearWeight& dst) -> bool {
        int rows = 0, cols = 0;
        if (!entry_rows_cols(entries[idx], rows, cols)) return false;
        dst = make_bf16_view(slab, entries[idx].element_offset, rows, cols);
        return true;
    };

    if (!dense_at(0, out.fc_weight) || !dense_at(1, out.hidden_projection_weight)) {
        err = "DFlash2 draft weights: invalid dense global tensor geometry";
        return false;
    }
    out.predecessor_codebook = raw_at(2);
    out.successor_codebook = raw_at(3);
    out.hidden_norm = raw_at(4);
    out.norm = raw_at(5);

    out.layers.assign(layers, Dflash2DraftLayerWeights{});
    for (size_t l = 0; l < layers; ++l) {
        const size_t base = (size_t)6 + l * (size_t)15;
        Dflash2DraftLayerWeights& lw = out.layers[l];
        lw.input_layernorm = raw_at(base + 0);
        lw.post_attention_layernorm = raw_at(base + 1);

        const Dflash2FusedView* qkv = find_fused(out.plan, Dflash2FusedViewKind::Qkv, (int)l);
        const Dflash2FusedView* kv = find_fused(out.plan, Dflash2FusedViewKind::Kv, (int)l);
        const Dflash2FusedView* gate_up = find_fused(out.plan, Dflash2FusedViewKind::GateUp, (int)l);
        if (!qkv || !kv || !gate_up || qkv->rows <= 0 || qkv->rows > INT_MAX ||
            qkv->cols <= 0 || qkv->cols > INT_MAX || gate_up->rows <= 0 ||
            gate_up->rows > INT_MAX || gate_up->cols <= 0 || gate_up->cols > INT_MAX) {
            err = "DFlash2 draft weights: missing or invalid fused view for layer " +
                  std::to_string(l);
            return false;
        }
        lw.qkv_fused = make_bf16_view(slab, qkv->element_offset, (int)qkv->rows,
                                       (int)qkv->cols);
        const uint64_t kv_off = qkv->element_offset +
                                (uint64_t)out.config.q_width() * (uint64_t)out.config.hidden_size;
        if (kv_off != kv->element_offset ||
            kv->rows != 2 * out.config.kv_width() || kv->cols != out.config.hidden_size) {
            err = "DFlash2 draft weights: kv_fused view disagrees with qkv rows";
            return false;
        }
        lw.kv_fused = make_bf16_view(slab, kv->element_offset, (int)kv->rows, (int)kv->cols);

        if (!dense_at(base + 5, lw.o_proj)) {
            err = "DFlash2 draft weights: invalid o_proj geometry";
            return false;
        }
        lw.q_norm = raw_at(base + 6);
        lw.k_norm = raw_at(base + 7);
        lw.gate_up_fused = make_bf16_view(slab, gate_up->element_offset, (int)gate_up->rows,
                                          (int)gate_up->cols);
        if (!dense_at(base + 10, lw.down_proj)) {
            err = "DFlash2 draft weights: invalid down_proj geometry";
            return false;
        }
        lw.attention_conv_base_kernel = raw_at(base + 11);
        if (!dense_at(base + 12, lw.attention_conv_kernel_projection)) {
            err = "DFlash2 draft weights: invalid attention conv projection geometry";
            return false;
        }
        lw.mlp_conv_base_kernel = raw_at(base + 13);
        if (!dense_at(base + 14, lw.mlp_conv_kernel_projection)) {
            err = "DFlash2 draft weights: invalid mlp conv projection geometry";
            return false;
        }
    }
    return true;
}

} // namespace

Dflash2DraftWeights::~Dflash2DraftWeights() {
    if (!reset()) {
        std::fprintf(stderr,
                     "[nc] DFlash2 draft destructor: slab release failed on device %d; allocation leaked at destruction\n",
                     device_id);
    }
}

bool Dflash2DraftWeights::preflight(const std::string& dir, int target_blocks,
                                    int target_hidden, int target_vocab, std::string& err) {
    if (!reset() || has_owned_slab()) {
        err = "DFlash2 draft weights: previous slab could not be released";
        return false;
    }
    Dflash2Config cfg;
    if (!dflash2_config_load(dir + "/config.json", cfg, err)) return false;
    if (!dflash2_draft_target_geometry_ok(cfg, target_blocks, target_hidden, target_vocab, err))
        return false;
    Dflash2WeightPlan p;
    if (!dflash2_weight_plan_build(cfg, p, err)) return false;

    SafetensorsDir reader;
    if (!reader.open(dir, err)) return false;
    Dflash2CheckpointReport rep;
    if (!dflash2_checkpoint_validate(reader, cfg, rep, err)) return false;
    if (!dflash2_weight_plan_verify_report(p, rep, err)) return false;
    if (p.total_bytes == 0 || (uint64_t)(size_t)p.total_bytes != p.total_bytes) {
        err = "DFlash2 draft weights: slab size is not addressable";
        return false;
    }
    if (!dflash2_plan_staging_bound_ok(p, err)) return false;

    config = std::move(cfg);
    plan = std::move(p);
    draft_dir = dir;
    preflight_done = true;
    return true;
}

bool Dflash2DraftWeights::load(const std::string& dir, const Dflash2DraftTargetView& target,
                               std::string& err) {
    if (slab != nullptr || ownership.owns_slab()) {
        err = "DFlash2 draft weights already loaded or previous slab is pending release; unload before rebinding";
        return false;
    }
    if (!preflight(dir, target.target_blocks, target.target_hidden, target.target_vocab, err))
        return false;

    Dflash2TargetBindFacts facts;
    facts.gpu_count = target.gpu_count;
    facts.peer_device = target.peer_device;
    facts.selected_device = target.selected_device;
    facts.stream_device = target.stream_device;
    facts.target_blocks = target.target_blocks;
    facts.hidden_size = target.target_hidden;
    facts.vocab_size = target.target_vocab;
    facts.head_present = target.head_loaded && target.head != nullptr;
    if (target.head != nullptr) {
        facts.head_storage_present = head_storage_ok(*target.head);
        facts.head_storage_aligned = head_storage_aligned(*target.head);
        facts.head_kind = head_kind_of(*target.head);
        facts.head_qtype = target.head->qtype;
        facts.head_rows = target.head->N;
        facts.head_cols = target.head->K;
    }
    facts.head_device = target.head_device;
    facts.head_act_scratch_present = target.act_scratch != nullptr;
    facts.head_act_scratch_aligned =
        target.act_scratch != nullptr &&
        (reinterpret_cast<uintptr_t>(target.act_scratch) & 15u) == 0;
    facts.head_act_scratch_bytes = target.act_scratch_bytes;
    facts.embedding_source_present = target.embedding_present && target.embedding.raw != nullptr;
    facts.embedding_vocab_size = target.embedding.vocab_size;
    facts.embedding_hidden_size = target.embedding.hidden_size;
    facts.embedding_row_bytes = (uint64_t)target.embedding.row_bytes;
    facts.embedding_qtype = target.embedding.qtype;
    facts.tap_capture_enabled = target.tap_capture_enabled;
    facts.taps_present = target.taps != nullptr;
    facts.taps_device = target.taps_device;
    facts.multi_gpu = target.multi_gpu;
    // Gate once. The accepted facts are retained with the binding below, so the
    // head, hidden projection and embedding entry points do not re-derive them.
    if (!dflash2_target_bind_ok(config, facts, err)) return false;
    if (target.stream == nullptr) {
        err = "DFlash2 draft weights require the target compute stream";
        return false;
    }

    SafetensorsDir reader;
    if (!reader.open(dir, err)) return false;
    Dflash2CheckpointReport rep;
    if (!dflash2_checkpoint_validate(reader, config, rep, err)) return false;
    if (!dflash2_weight_plan_verify_report(plan, rep, err)) return false;

    if (!dflash2_plan_staging_bound_ok(plan, err)) return false;
    size_t max_bytes = 0;
    for (const Dflash2WeightEntry& e : plan.entries) {
        max_bytes = std::max(max_bytes, (size_t)e.bytes);
    }

    CurrentDeviceGuard device_guard;
    cudaError_t ce = cudaGetDevice(&device_guard.previous);
    if (ce != cudaSuccess) {
        err = std::string("DFlash2 draft weights: cudaGetDevice failed: ") +
              cudaGetErrorString(ce);
        return false;
    }
    ce = cudaSetDevice(target.selected_device);
    if (ce != cudaSuccess) {
        err = std::string("DFlash2 draft weights: cudaSetDevice(") +
              std::to_string(target.selected_device) + ") failed: " +
              cudaGetErrorString(ce);
        return false;
    }
    device_guard.active = true;

    void* raw = nullptr;
    ce = cudaMalloc(&raw, (size_t)plan.total_bytes);
    if (ce != cudaSuccess) {
        err = std::string("DFlash2 draft cudaMalloc failed: ") + cudaGetErrorString(ce);
        return false;
    }
    slab = static_cast<__nv_bfloat16*>(raw);
    slab_bytes = plan.total_bytes;
    device_id = target.selected_device;
    stream = target.stream;
    ownership.slab_allocated();

    std::unique_ptr<uint8_t[]> staging(new (std::nothrow) uint8_t[max_bytes]);
    if (!staging) {
        err = "DFlash2 draft weights: failed to allocate host staging buffer";
        reset();
        return false;
    }
    for (size_t i = 0; i < plan.entries.size(); ++i) {
        const Dflash2WeightEntry& e = plan.entries[i];
        const TensorLoc& loc = rep.tensors[i];
        if (!reader.read_into(loc, staging.get(), (size_t)e.bytes, err)) {
            reset();
            return false;
        }
        uint8_t* dst = reinterpret_cast<uint8_t*>(slab) + (size_t)e.byte_offset;
        ce = cudaMemcpyAsync(dst, staging.get(), (size_t)e.bytes,
                             cudaMemcpyHostToDevice, stream);
        if (ce != cudaSuccess) {
            err = std::string("DFlash2 draft upload failed for ") + e.name + ": " +
                  cudaGetErrorString(ce);
            reset();
            return false;
        }
        ce = cudaStreamSynchronize(stream);
        if (ce != cudaSuccess) {
            err = std::string("DFlash2 draft upload synchronization failed for ") + e.name +
                  ": " + cudaGetErrorString(ce);
            reset();
            return false;
        }
    }

    if (!build_views(*this, err)) {
        reset();
        return false;
    }

    target_head = target.head;
    target_embedding = target.embedding;
    target_taps = target.taps;
    target_tap_capture_enabled = target.tap_capture_enabled;
    target_act_scratch = target.act_scratch;
    target_act_scratch_bytes = target.act_scratch_bytes;
    // Committed with the binding, never before: a load that failed anywhere above
    // leaves target_bind_facts empty, so no caller can read facts for a draft that
    // is not serving this exact bind.
    target_bind_facts = facts;
    ownership.bind_loaded();
    return true;
}

bool Dflash2DraftWeights::reset() noexcept {
    __nv_bfloat16* old_slab = slab;
    const uint64_t old_bytes = slab_bytes;
    const int old_device = device_id;
    const cudaStream_t old_stream = stream;

    ownership.clear_binding();
    slab = nullptr;
    slab_bytes = 0;
    device_id = -1;
    stream = nullptr;
    config = Dflash2Config{};
    plan = Dflash2WeightPlan{};
    draft_dir.clear();
    preflight_done = false;
    fc_weight = NcLinearWeight{};
    hidden_projection_weight = NcLinearWeight{};
    predecessor_codebook = nullptr;
    successor_codebook = nullptr;
    hidden_norm = nullptr;
    norm = nullptr;
    layers.clear();
    target_head = nullptr;
    target_embedding = Dflash2EmbeddingSource{};
    target_taps = nullptr;
    target_tap_capture_enabled = false;
    target_act_scratch = nullptr;
    target_act_scratch_bytes = 0;
    target_bind_facts = Dflash2TargetBindFacts{};

    if (old_slab == nullptr) {
        ownership.finish_release(true);
        return true;
    }

    int previous = -1;
    const cudaError_t ge = cudaGetDevice(&previous);
    const bool have_previous = ge == cudaSuccess;
    if (!have_previous) {
        std::fprintf(stderr, "[nc] DFlash2 draft reset: cudaGetDevice failed: %s\n",
                     cudaGetErrorString(ge));
        (void)cudaGetLastError();
    }
    bool device_selected = false;
    if (old_device < 0) {
        std::fprintf(stderr, "[nc] DFlash2 draft reset: missing device id for retained slab\n");
    } else {
        const cudaError_t se = cudaSetDevice(old_device);
        if (se != cudaSuccess) {
            std::fprintf(stderr, "[nc] DFlash2 draft reset: cudaSetDevice(%d) failed: %s\n",
                         old_device, cudaGetErrorString(se));
            (void)cudaGetLastError();
        } else {
            device_selected = true;
        }
    }

    bool freed = false;
    if (device_selected) {
        if (old_stream != nullptr) {
            const cudaError_t sy = cudaStreamSynchronize(old_stream);
            if (sy != cudaSuccess) {
                std::fprintf(stderr,
                             "[nc] DFlash2 draft reset: stream synchronization failed: %s\n",
                             cudaGetErrorString(sy));
                (void)cudaGetLastError();
            }
        }
        const cudaError_t ds = cudaDeviceSynchronize();
        if (ds != cudaSuccess) {
            std::fprintf(stderr,
                         "[nc] DFlash2 draft reset: device synchronization failed: %s\n",
                         cudaGetErrorString(ds));
            (void)cudaGetLastError();
        }
        const cudaError_t fe = cudaFree(old_slab);
        if (fe != cudaSuccess) {
            std::fprintf(stderr, "[nc] DFlash2 draft reset: cudaFree failed: %s\n",
                         cudaGetErrorString(fe));
            (void)cudaGetLastError();
        } else {
            freed = true;
        }
    }
    if (!freed) {
        slab = old_slab;
        slab_bytes = old_bytes;
        device_id = old_device;
        stream = nullptr;
    }
    ownership.finish_release(freed);
    if (have_previous && device_selected && old_device >= 0 && previous != old_device) {
        const cudaError_t re = cudaSetDevice(previous);
        if (re != cudaSuccess) {
            std::fprintf(stderr,
                         "[nc] DFlash2 draft reset: failed to restore device %d: %s\n",
                         previous, cudaGetErrorString(re));
            (void)cudaGetLastError();
        }
    }
    return freed;
}

bool Dflash2DraftWeights::head_actuals(Dflash2HeadWeightActuals& out,
                                       std::string& err) const {
    if (!is_loaded()) {
        err = "DFlash2 draft head actuals: draft weights are not loaded";
        return false;
    }
    const NcLinearWeight* head = target_head;
    if (head == nullptr) {
        err = "DFlash2 draft head actuals: no borrowed target head is bound";
        return false;
    }
    // is_fp8 on a qtype nc_linear routes by qtype alone is refused before the
    // facts guard: load() keeps the loader's historical classification for such a
    // view, so the facts alone cannot tell a runtime that the head wrapper will
    // reject it. This is the wrapper's own rule, checked early.
    if (!dflash2_detail::head_fp8_flag_ok(head->qtype, head->is_fp8)) {
        err = "DFlash2 draft head actuals: borrowed target head has is_fp8 set on a "
              "qtype the head projection routes by qtype alone; the head wrapper "
              "refuses this head, so the retained facts cannot serve it";
        return false;
    }
    // Reclassify the observed view instead of trusting the retained kind: a head
    // swapped or re-uploaded since load() must not be served through facts that
    // described the old one.
    if (!dflash2_detail::head_matches_facts(target_bind_facts, head->qtype, head->is_fp8,
                                            head->N, head->K, head->bf16, head->raw,
                                            head->e8m0)) {
        err = "DFlash2 draft head actuals: borrowed target head no longer matches the "
              "facts accepted at load; reload the draft weights";
        return false;
    }
    Dflash2HeadWeightActuals w;
    w.bf16 = head->bf16;
    w.raw = head->raw;
    w.e8m0 = head->e8m0;
    w.rows = head->N;
    w.cols = head->K;
    w.qtype = head->qtype;
    w.is_fp8 = head->is_fp8;
    out = w;
    return true;
}

bool Dflash2DraftWeights::head_buffer_actuals(const void* activation,
                                              uint64_t activation_bytes, void* logits,
                                              uint64_t logits_bytes,
                                              Dflash2HeadBufferActuals& out,
                                              std::string& err) const {
    if (!is_loaded()) {
        err = "DFlash2 draft head buffer actuals: draft weights are not loaded";
        return false;
    }
    // Activation and logits are the caller's buffers and are passed through
    // unchanged, starting at the base of the 16-row draft block: the head plan
    // adds the pinned row-1 offset itself, so neither pointer is advanced here.
    // Only the scratch is the binding's, so it is not re-derived.
    Dflash2HeadBufferActuals b;
    b.activation = activation;
    b.activation_bytes = activation_bytes;
    b.logits = logits;
    b.logits_bytes = logits_bytes;
    // A K-quant head writes its activation image through this pointer, so the
    // borrowed const view is handed over writable; the load gate already pinned
    // its 16-byte alignment and six-row capacity.
    b.activation_scratch = const_cast<uint8_t*>(target_act_scratch);
    b.activation_scratch_bytes = target_act_scratch_bytes;
    out = b;
    return true;
}

bool Dflash2DraftWeights::hproj_actuals(Dflash2HprojWeightActuals& out,
                                        std::string& err) const {
    if (!is_loaded()) {
        err = "DFlash2 draft hproj actuals: draft weights are not loaded";
        return false;
    }
    if (slab == nullptr || slab_bytes == 0) {
        err = "DFlash2 draft hproj actuals: draft weight slab is not owned";
        return false;
    }
    if (hidden_projection_weight.bf16 == nullptr) {
        err = "DFlash2 draft hproj actuals: hidden projection weight view is empty";
        return false;
    }
    // Translation only. dflash2_hproj_plan()/dflash2_hproj_launch_args() own the
    // shape, alignment, containment and buffer validation for this view, so the
    // manifest offset is not recomputed here. The hproj activation is the
    // caller's buffer at the base of the same 16-row block, and the plan adds the
    // pinned row-1 offset; this builder never touches it.
    Dflash2HprojWeightActuals w;
    w.slab = slab;
    w.slab_bytes = slab_bytes;
    w.bf16 = hidden_projection_weight.bf16;
    w.rows = hidden_projection_weight.N;
    w.cols = hidden_projection_weight.K;
    w.qtype = hidden_projection_weight.qtype;
    w.is_fp8 = hidden_projection_weight.is_fp8;
    out = w;
    return true;
}

bool Dflash2DraftWeights::embedding_actuals(Dflash2EmbeddingSource& out,
                                            std::string& err) const {
    if (!is_loaded()) {
        err = "DFlash2 draft embedding actuals: draft weights are not loaded";
        return false;
    }
    if (!dflash2_detail::embedding_matches_facts(target_bind_facts, target_embedding)) {
        err = "DFlash2 draft embedding actuals: borrowed target embedding no longer matches "
              "the facts accepted at load; reload the draft weights";
        return false;
    }
    out = target_embedding;
    return true;
}

} // namespace strata::nemochonk
