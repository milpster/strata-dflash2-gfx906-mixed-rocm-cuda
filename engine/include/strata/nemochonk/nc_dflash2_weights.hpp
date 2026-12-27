// engine/include/strata/nemochonk/nc_dflash2_weights.hpp
//
// Host-only (CUDA-free) destination plan for the 81 BF16 tensors of the
// published NemoChonk-Nano-95B-A7B-DFlash2 draft checkpoint. The manifest is
// derived from Dflash2Config by dflash2_expected_tensors(); this header only
// decides destination offsets, fused layouts and alignment.
//
// Destination policy:
//   - One BF16 slab. Row-major source bytes are copied without transposing.
//   - Every standalone tensor and every fused region starts at a 256-byte
//     aligned element offset (nc_dflash2_weight_alignment_bytes).
//   - Inside qkv_fused and gate_up_fused, source rows are packed contiguously
//     with no internal padding: qkv is [q; k; v], kv_fused starts at
//     q_width * hidden elements and gate_up is [gate; up].
//   - Padding only appears before a new standalone tensor or fused region;
//     total_bytes ends at the last tensor byte (no trailing pad).
//
// No CUDA types, device allocation or checkpoint I/O live here.
#pragma once

#include "strata/nemochonk/nc_dflash2_model.hpp"
#include "strata/nemochonk/nc_dflash2_taps.hpp"
#include "../../../src/nemochonk/nc_gguf.hpp"

#include <cstdint>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace strata::nemochonk {

inline constexpr uint64_t nc_dflash2_weight_element_bytes = 2;
inline constexpr uint64_t nc_dflash2_weight_alignment_bytes = 256;
inline constexpr uint64_t nc_dflash2_weight_alignment_elements =
    nc_dflash2_weight_alignment_bytes / nc_dflash2_weight_element_bytes;
inline constexpr uint64_t nc_dflash2_draft_max_tensor_bytes = 134217728ULL;
inline constexpr int nc_dflash2_draft_embed_rows = 16;
inline constexpr uint64_t nc_dflash2_draft_embed_bytes =
    (uint64_t)nc_dflash2_draft_embed_rows * (uint64_t)nc_dflash2_hidden_size * 2ULL;

enum class Dflash2WeightRole : uint8_t {
    Raw,
    Dense,
    QkvQ,
    QkvK,
    QkvV,
    Gate,
    Up,
};

enum class Dflash2FusedViewKind : uint8_t {
    Qkv,
    Kv,
    GateUp,
};

struct Dflash2WeightEntry {
    std::string name;
    std::vector<int64_t> shape;
    Dflash2WeightRole role = Dflash2WeightRole::Raw;
    int layer = -1;
    bool region_start = false;
    uint64_t element_offset = 0;
    uint64_t byte_offset = 0;
    uint64_t elements = 0;
    uint64_t bytes = 0;
    uint64_t padding_before_bytes = 0;
};

struct Dflash2FusedView {
    std::string name;
    Dflash2FusedViewKind kind = Dflash2FusedViewKind::Qkv;
    int layer = -1;
    uint64_t element_offset = 0;
    uint64_t byte_offset = 0;
    uint64_t elements = 0;
    uint64_t bytes = 0;
    int64_t rows = 0;
    int64_t cols = 0;
};

struct Dflash2WeightPlan {
    uint64_t alignment_bytes = nc_dflash2_weight_alignment_bytes;
    uint64_t total_elements = 0;
    uint64_t total_bytes = 0;
    uint64_t source_bytes = 0;
    uint64_t padding_bytes = 0;
    std::vector<Dflash2WeightEntry> entries;
    std::vector<Dflash2FusedView> fused_views;
};

// Logical load state and slab ownership are separate. A failed slab release
// clears the logical binding first, so is_loaded() is false and no views or
// borrowed target pointers remain, while slab ownership is retained for a
// retry while the loader object is alive. Destruction cannot retry after the
// object is gone; a final failure is logged as a leaked allocation.
struct Dflash2DraftOwnership {
    bool bound = false;
    bool slab_owned = false;

    bool is_loaded() const noexcept { return bound && slab_owned; }
    bool owns_slab() const noexcept { return slab_owned; }
    bool pending_release() const noexcept { return slab_owned && !bound; }

    void slab_allocated() noexcept {
        bound = false;
        slab_owned = true;
    }
    void bind_loaded() noexcept {
        bound = true;
        slab_owned = true;
    }
    void clear_binding() noexcept { bound = false; }
    bool finish_release(bool freed) noexcept {
        bound = false;
        slab_owned = !freed;
        return !slab_owned;
    }
};

// Pre-allocation VRAM estimate for the target model/KV, optional draft slab
// and optional target capture tap ring. The tap ring is counted once at
// [max_chunk][tap_count][hidden] bf16, matching the engine capture allocation
// (capture requires hidden=3072 and 40 target blocks). This is only an
// estimate for auto-Tmax selection and early headroom checks: it reserves no
// VRAM, allocates no draft runtime buffers, and does not guarantee that later
// cudaMalloc calls fit.
struct Dflash2LoadVramEstimate {
    uint64_t model_bytes = 0;
    uint64_t kv_bytes = 0;
    uint64_t draft_slab_bytes = 0;
    uint64_t tap_ring_bytes = 0;
    uint64_t total_bytes = 0;
};

inline bool dflash2_load_vram_estimate(uint64_t model_bytes, uint64_t kv_bytes,
                                       uint64_t draft_slab_bytes, bool capture_taps,
                                       uint64_t max_chunk, Dflash2LoadVramEstimate& out,
                                       std::string& err) {
    if (max_chunk == 0) {
        err = "DFlash2 load VRAM estimate: max_chunk must be > 0";
        return false;
    }
    uint64_t tap_bytes = 0;
    if (capture_taps) {
        const uint64_t row_bytes = (uint64_t)nc_dflash2_tap_row_bytes();
        if (row_bytes == 0 || max_chunk > UINT64_MAX / row_bytes) {
            err = "DFlash2 load VRAM estimate: tap ring byte size overflow";
            return false;
        }
        tap_bytes = max_chunk * row_bytes;
    }
    uint64_t total = model_bytes;
    if (kv_bytes > UINT64_MAX - total) {
        err = "DFlash2 load VRAM estimate: total byte size overflow";
        return false;
    }
    total += kv_bytes;
    if (draft_slab_bytes > UINT64_MAX - total) {
        err = "DFlash2 load VRAM estimate: total byte size overflow";
        return false;
    }
    total += draft_slab_bytes;
    if (tap_bytes > UINT64_MAX - total) {
        err = "DFlash2 load VRAM estimate: total byte size overflow";
        return false;
    }
    total += tap_bytes;
    out.model_bytes = model_bytes;
    out.kv_bytes = kv_bytes;
    out.draft_slab_bytes = draft_slab_bytes;
    out.tap_ring_bytes = tap_bytes;
    out.total_bytes = total;
    return true;
}

// True for a checkpoint tensor that holds routed-expert weights: GGUF writes them as
// "<blk>.ffn_up_exps.weight" / "<blk>.ffn_down_exps.weight" (nc_engine.cu, gguf_up_exps/gguf_down_exps) and
// Safetensors as "<prefix>.experts.<e>.w1.weight" (nc_engine.cu, ckpt_prefix + ".experts."). The opt-in two-GPU
// capture (--dflash2-multi-gpu) runs with those experts in host RAM, so the early VRAM estimate must not
// reserve their bytes on either card.
inline bool nc_dflash2_host_expert_tensor_name(const std::string& name) {
    return name.find("ffn_up_exps") != std::string::npos ||
           name.find("ffn_down_exps") != std::string::npos ||
           name.find(".experts.") != std::string::npos;
}

// Model bytes the early estimate has to fit in VRAM, from the checkpoint's (name, bytes) pairs. With
// host_experts every routed-expert tensor is left out (see nc_dflash2_host_expert_tensor_name above); without
// it every tensor counts, which is the single-GPU flag-off behaviour. An empty list yields 0, so a caller that
// never builds one gets the no-tensor estimate rather than a silent extra.
//
// Limit of the host_experts figure: the loader does not have a "no expert VRAM" mode. It sizes each layer's
// VRAM expert slots from the free VRAM left after dense and KV, so experts do occupy VRAM whenever there is
// room, and this figure is deliberately optimistic about them. What that costs is expert residency, not
// correctness: a smaller model_bytes picks a larger auto chunk and passes the headroom check more easily, and
// the pool is then cut down to what is actually free (nc_engine.cu, slots_per_layer), so the cold remainder
// stays in host RAM and is LRU-promoted on use. Allocations past the estimate still fail closed on their own
// dev_alloc, so an over-optimistic figure ends in a load error, never in a wrong result.
inline uint64_t nc_dflash2_estimate_model_bytes(
    const std::vector<std::pair<std::string, uint64_t>>& tensors, bool host_experts) {
    uint64_t total = 0;
    for (const auto& t : tensors) {
        if (host_experts && nc_dflash2_host_expert_tensor_name(t.first)) continue;
        total += t.second;
    }
    return total;
}

// Free VRAM the estimate may spend: the first card's figure after its reserve by default, or the sum over
// every listed card after its own reserve when the opt-in spreads the model across both (multi_gpu). A card
// whose free figure is below the reserve contributes 0 rather than a negative figure.
inline uint64_t nc_dflash2_estimate_avail_bytes(const std::vector<uint64_t>& free_b, uint64_t reserve_b,
                                                bool multi_gpu) {
    if (free_b.empty()) return 0;
    if (!multi_gpu) return free_b[0] > reserve_b ? free_b[0] - reserve_b : 0;
    uint64_t total = 0;
    for (uint64_t f : free_b) total += f > reserve_b ? f - reserve_b : 0;
    return total;
}

// Preserves the engine's auto-Tmax threshold order (4096/2048/1024/256) and
// allow_1024 fallback while evaluating each candidate with its own capture
// tap ring estimate. Returns false only on estimate overflow; tight VRAM is
// reported by the caller's need check.
inline bool dflash2_auto_max_chunk_estimate(uint64_t sum_free_bytes, uint64_t model_bytes,
                                            uint64_t kv_bytes, uint64_t draft_slab_bytes,
                                            bool capture_taps, bool allow_1024,
                                            int& out_max_chunk, uint64_t& out_need_bytes,
                                            std::string& err) {
    auto estimate = [&](int candidate, uint64_t& need) -> bool {
        Dflash2LoadVramEstimate e;
        if (!dflash2_load_vram_estimate(model_bytes, kv_bytes, draft_slab_bytes, capture_taps,
                                        (uint64_t)candidate, e, err))
            return false;
        need = e.total_bytes;
        return true;
    };
    uint64_t need = 0;
    if (!estimate(4096, need)) return false;
    uint64_t headroom = sum_free_bytes > need ? sum_free_bytes - need : 0;
    if (headroom >= (8ULL << 30)) {
        out_max_chunk = 4096;
        out_need_bytes = need;
        return true;
    }
    if (!estimate(2048, need)) return false;
    headroom = sum_free_bytes > need ? sum_free_bytes - need : 0;
    if (headroom >= (4ULL << 30)) {
        out_max_chunk = 2048;
        out_need_bytes = need;
        return true;
    }
    if (!estimate(1024, need)) return false;
    headroom = sum_free_bytes > need ? sum_free_bytes - need : 0;
    if (headroom >= (1536ULL << 20) ||
        (allow_1024 && sum_free_bytes >= (12ULL << 30))) {
        out_max_chunk = 1024;
        out_need_bytes = need;
        return true;
    }
    if (!estimate(256, need)) return false;
    out_max_chunk = 256;
    out_need_bytes = need;
    return true;
}

// Target head storage family, mirrored from NcLinearWeight by the CUDA side.
enum class Dflash2HeadKind : uint8_t {
    Unknown,
    BF16,
    FP8_B32,
    KQuant,
    F16,
    F32,
};

// Draft head projection geometry: the pinned block embeds 16 rows and projects
// 15 rows. Every projection call must stay at M <= 6 so BF16/FP8/F16/F32 heads
// use the row GEMV path and never reach the non-TC BF16 GEMM scratch path that
// writes N*K elements through an unchecked pointer. K-quant heads still require
// a validated activation scratch for the <= 6 chunk.
inline constexpr int nc_dflash2_draft_head_projection_rows = 15;
inline constexpr int nc_dflash2_draft_head_projection_chunk_rows = 6;

// Mirrors nc_act_img_col_bytes() in nc_kernels.cuh without depending on CUDA.
inline size_t nc_dflash2_draft_act_img_col_bytes(int K) noexcept {
    if (K <= 0) return 0;
    const size_t dsz = ((((size_t)(K >> 5)) * 4u) + 15u) & ~size_t(15);
    return (size_t)K + 2u * dsz;
}

inline size_t nc_dflash2_draft_head_activation_scratch_bytes(int K) noexcept {
    if (K <= 0 || K % 32 != 0) return 0;
    return (size_t)nc_dflash2_draft_head_projection_chunk_rows *
           nc_dflash2_draft_act_img_col_bytes(K);
}

// Borrowed target host embedding table used by the draft row gather. The target
// keeps ownership; the draft never retains a SafetensorsDir or TensorLoc.
struct Dflash2EmbeddingSource {
    const uint8_t* raw = nullptr;
    size_t row_bytes = 0;
    int vocab_size = 0;
    int hidden_size = 0;
    NcQuantType qtype = NcQuantType::BF16;
};

// Embedding row gather supports only the qtypes implemented by nc_dq::dequant_row_f32.
inline bool dflash2_embedding_qtype_supported(NcQuantType qt) noexcept {
    switch (qt) {
        case NcQuantType::F32:
        case NcQuantType::F16:
        case NcQuantType::BF16:
        case NcQuantType::Q8_0:
        case NcQuantType::Q2_K:
        case NcQuantType::Q3_K:
        case NcQuantType::Q4_K:
        case NcQuantType::Q5_K:
        case NcQuantType::Q6_K:
        case NcQuantType::Q4_0:
        case NcQuantType::Q4_1:
        case NcQuantType::Q5_0:
        case NcQuantType::Q5_1:
        case NcQuantType::MXFP4_BLK:
            return true;
        default:
            return false;
    }
}

// Shared row gather: BF16 rows are copied verbatim; quantized rows use the
// target's GEMV dequant plus RN BF16 conversion. Out-of-range token ids clamp
// to row 0, matching the target staging contract. Returns false without writing
// dst_bf16 when the source geometry or qtype is unsupported.
inline bool dflash2_gather_embedding_row(const Dflash2EmbeddingSource& src, int token_id,
                                         uint16_t* dst_bf16, std::vector<float>& f32_tmp) {
    if (!src.raw || !dst_bf16 || src.hidden_size <= 0 || src.vocab_size <= 0) return false;
    if (!dflash2_embedding_qtype_supported(src.qtype)) return false;
    const size_t expected_row =
        nc_qtype_row_bytes(src.qtype, (int64_t)src.hidden_size);
    if (expected_row == 0 || src.row_bytes != expected_row) return false;
    const int tid = (token_id >= 0 && token_id < src.vocab_size) ? token_id : 0;
    const uint8_t* row = src.raw + (size_t)tid * src.row_bytes;
    if (src.qtype == NcQuantType::BF16) {
        std::memcpy(dst_bf16, row, (size_t)src.hidden_size * 2);
        return true;
    }
    if ((int)f32_tmp.size() < src.hidden_size) f32_tmp.resize((size_t)src.hidden_size);
    if (!nc_dq::dequant_row_f32(src.qtype, row, f32_tmp.data(), src.hidden_size)) return false;
    for (int i = 0; i < src.hidden_size; ++i)
        dst_bf16[i] = nc_dq::f32_to_bf16_rn(f32_tmp[(size_t)i]);
    return true;
}

// Explicit CUDA-free facts the loader checks before allocating the draft slab.
// head_storage_present is true when the qtype-appropriate head storage is
// valid (BF16 .bf16, FP8 both .fp8 and .e8m0 pointers, quantized .raw); device
// ids are real IDs, not the literal GPU 0.
struct Dflash2TargetBindFacts {
    int gpu_count = 0;
    int peer_device = -1;
    int selected_device = -1;
    int stream_device = -1;
    int target_blocks = 0;
    int hidden_size = 0;
    int vocab_size = 0;
    bool head_present = false;
    bool head_storage_present = false;
    bool head_storage_aligned = false;
    int head_device = -1;
    int64_t head_rows = 0;
    int64_t head_cols = 0;
    Dflash2HeadKind head_kind = Dflash2HeadKind::Unknown;
    NcQuantType head_qtype = NcQuantType::UNKNOWN;
    bool head_act_scratch_present = false;
    bool head_act_scratch_aligned = false;
    size_t head_act_scratch_bytes = 0;
    bool embedding_source_present = false;
    int embedding_vocab_size = 0;
    int embedding_hidden_size = 0;
    uint64_t embedding_row_bytes = 0;
    NcQuantType embedding_qtype = NcQuantType::UNKNOWN;
    bool tap_capture_enabled = false;
    bool taps_present = false;
    int taps_device = -1;
    // Opt-in --dflash2-multi-gpu: allows two compute GPUs, keeps the ring/head/stream on the same
    // selected device (the head GPU) and still refuses a peer expert device. Default false, so every
    // existing caller keeps the single-GPU answer.
    bool multi_gpu = false;
};

namespace dflash2_detail {

// Head storage classification shared by the checkpoint loader's bind facts and
// the retained head actuals. Exactly the loader's pre-existing rule: BF16
// without is_fp8 is plain BF16 storage; qtype FP8_B32 or is_fp8 selects the raw
// FP8 storage plus e8m0 block scales; F16, F32 and K-quant ignore is_fp8 and use
// the raw pointer; every other qtype stays Unknown. Kept CUDA-free (pointers as
// const void*) so host tests can pin the truth table the loader depends on.
//
// Because a stray is_fp8 wins here, a view that nc_linear routes by qtype alone
// would classify as FP8_B32. The loader keeps that classification (it is the
// pre-existing rule and drives dflash2_head_projection_contract()), and
// head_fp8_flag_ok() below refuses the combination before a runtime can serve
// actuals for a head that dflash2_head_projection_validate() rejects.
inline Dflash2HeadKind head_kind_of(NcQuantType qtype, bool is_fp8) noexcept {
    if (qtype == NcQuantType::BF16 && !is_fp8) return Dflash2HeadKind::BF16;
    if (qtype == NcQuantType::FP8_B32 || is_fp8) return Dflash2HeadKind::FP8_B32;
    if (qtype == NcQuantType::F16) return Dflash2HeadKind::F16;
    if (qtype == NcQuantType::F32) return Dflash2HeadKind::F32;
    if (nc_qtype_is_kquant(qtype)) return Dflash2HeadKind::KQuant;
    return Dflash2HeadKind::Unknown;
}

// is_fp8 is a storage form only for BF16 tensors uploaded as block-32 FP8 and for
// qtype FP8_B32. F16, F32 and K-quant heads are routed by qtype alone in
// nc_linear, so dflash2_head_projection_validate() fails them with "F16/F32/
// K-quant head has is_fp8 set" and an unknown qtype cannot be routed at all. The
// loader's classification and every valid head type are unchanged; this is the
// same rule the head wrapper already applies, checked early.
inline bool head_fp8_flag_ok(NcQuantType qtype, bool is_fp8) noexcept {
    if (!is_fp8) return true;
    switch (qtype) {
        case NcQuantType::BF16:
        case NcQuantType::FP8_B32:
            return true;
        default:
            return false;
    }
}

inline const void* head_storage_ptr(Dflash2HeadKind kind, const void* bf16,
                                    const void* raw) noexcept {
    switch (kind) {
        case Dflash2HeadKind::BF16: return bf16;
        case Dflash2HeadKind::FP8_B32:
        case Dflash2HeadKind::KQuant:
        case Dflash2HeadKind::F16:
        case Dflash2HeadKind::F32: return raw;
        default: return nullptr;
    }
}

inline bool head_storage_ok(Dflash2HeadKind kind, const void* bf16, const void* raw,
                            const void* e8m0) noexcept {
    switch (kind) {
        case Dflash2HeadKind::BF16: return bf16 != nullptr;
        case Dflash2HeadKind::FP8_B32: return raw != nullptr && e8m0 != nullptr;
        case Dflash2HeadKind::KQuant:
        case Dflash2HeadKind::F16:
        case Dflash2HeadKind::F32: return raw != nullptr;
        default: return false;
    }
}

inline bool head_storage_aligned(Dflash2HeadKind kind, const void* bf16,
                                 const void* raw) noexcept {
    const void* p = head_storage_ptr(kind, bf16, raw);
    return p != nullptr && (reinterpret_cast<uintptr_t>(p) & 15u) == 0;
}

// CUDA-free stale-bind guard for a borrowed head view against the facts accepted
// at load time. It reclassifies the observed view instead of trusting it: a
// swapped head, a changed qtype/is_fp8, different dimensions, storage that
// appeared or vanished, a newly unaligned storage pointer, or an is_fp8 flag on a
// qtype the head wrapper routes by qtype alone all fail, so a runtime cannot
// serve actuals that disagree with the facts it validated. An identical re-upload
// of the same head still matches.
inline bool head_matches_facts(const Dflash2TargetBindFacts& facts, NcQuantType qtype,
                               bool is_fp8, int64_t rows, int64_t cols,
                               const void* bf16, const void* raw,
                               const void* e8m0) noexcept {
    if (!facts.head_present) return false;
    if (!head_fp8_flag_ok(qtype, is_fp8)) return false;
    const Dflash2HeadKind kind = head_kind_of(qtype, is_fp8);
    if (kind == Dflash2HeadKind::Unknown || kind != facts.head_kind) return false;
    if (qtype != facts.head_qtype) return false;
    if (rows != facts.head_rows || cols != facts.head_cols) return false;
    if (head_storage_ok(kind, bf16, raw, e8m0) != facts.head_storage_present)
        return false;
    return head_storage_aligned(kind, bf16, raw) == facts.head_storage_aligned;
}

// CUDA-free stale-bind guard for the borrowed embedding table. The facts pin the
// table geometry the gather was admitted with, so a caller cannot serve actuals
// built from a different table without a rebind. An absent source matches an
// absent fact; a table that appeared or vanished, or whose vocabulary, hidden
// size, row stride or qtype changed, does not.
inline bool embedding_matches_facts(const Dflash2TargetBindFacts& facts,
                                    const Dflash2EmbeddingSource& src) noexcept {
    if (facts.embedding_source_present != (src.raw != nullptr)) return false;
    if (!facts.embedding_source_present) return true;
    return src.vocab_size == facts.embedding_vocab_size &&
           src.hidden_size == facts.embedding_hidden_size &&
           src.row_bytes == facts.embedding_row_bytes &&
           src.qtype == facts.embedding_qtype;
}

inline uint64_t weight_align_up(uint64_t value, uint64_t alignment) {
    const uint64_t rem = value % alignment;
    if (rem == 0) return value;
    return value + (alignment - rem);
}

} // namespace dflash2_detail

inline bool dflash2_weight_plan_build(const Dflash2Config& cfg, Dflash2WeightPlan& plan,
                                      std::string& err) {
    plan = Dflash2WeightPlan{};
    const int64_t h = cfg.hidden_size;
    const int64_t inter = cfg.intermediate_size;
    const int64_t qw = cfg.q_width();
    const int64_t kvw = cfg.kv_width();
    const int64_t layers = cfg.num_hidden_layers;
    const int64_t vocab = cfg.draft_vocab_size;
    const int64_t rank = cfg.selector_rank;
    const int64_t taps = cfg.num_taps();
    if (h <= 0 || inter <= 0 || qw <= 0 || kvw <= 0 || layers <= 0 || vocab <= 0 ||
        rank <= 0 || taps <= 0 || cfg.conv_group_size <= 0 || cfg.conv_kernel_size <= 0) {
        err = "DFlash2 weight plan: invalid config geometry";
        return false;
    }
    if (h % cfg.conv_group_size != 0) {
        err = "DFlash2 weight plan: conv_group_size does not divide hidden_size";
        return false;
    }
    if (cfg.conv_width() <= 0) {
        err = "DFlash2 weight plan: invalid conv width";
        return false;
    }

    const auto specs = dflash2_expected_tensors(cfg);
    if (specs.size() != (size_t)6 + (size_t)layers * (size_t)15) {
        err = "DFlash2 weight plan: unexpected manifest size " + std::to_string(specs.size());
        return false;
    }

    static constexpr Dflash2WeightRole kGlobalRoles[6] = {
        Dflash2WeightRole::Dense, Dflash2WeightRole::Dense,
        Dflash2WeightRole::Raw, Dflash2WeightRole::Raw,
        Dflash2WeightRole::Raw, Dflash2WeightRole::Raw,
    };
    static constexpr Dflash2WeightRole kLayerRoles[15] = {
        Dflash2WeightRole::Raw, Dflash2WeightRole::Raw,
        Dflash2WeightRole::QkvQ, Dflash2WeightRole::QkvK, Dflash2WeightRole::QkvV,
        Dflash2WeightRole::Dense, Dflash2WeightRole::Raw, Dflash2WeightRole::Raw,
        Dflash2WeightRole::Gate, Dflash2WeightRole::Up,
        Dflash2WeightRole::Dense, Dflash2WeightRole::Raw,
        Dflash2WeightRole::Dense, Dflash2WeightRole::Raw,
        Dflash2WeightRole::Dense,
    };

    const uint64_t alignment = plan.alignment_bytes;
    uint64_t cursor = 0;
    for (size_t i = 0; i < specs.size(); ++i) {
        Dflash2WeightEntry e;
        e.name = specs[i].name;
        e.shape = specs[i].shape;
        if (i < 6) {
            e.role = kGlobalRoles[i];
            e.layer = -1;
        } else {
            const size_t rel = i - 6;
            e.layer = (int)(rel / 15);
            e.role = kLayerRoles[rel % 15];
        }
        e.region_start = e.role != Dflash2WeightRole::QkvK &&
                         e.role != Dflash2WeightRole::QkvV &&
                         e.role != Dflash2WeightRole::Up;
        if (!dflash2_detail::shape_elements(e.shape, e.elements) || e.elements == 0) {
            err = "DFlash2 weight plan: invalid shape for " + e.name;
            return false;
        }
        if (e.elements > UINT64_MAX / nc_dflash2_weight_element_bytes) {
            err = "DFlash2 weight plan: byte size overflow for " + e.name;
            return false;
        }
        e.bytes = e.elements * nc_dflash2_weight_element_bytes;
        if (e.region_start) {
            const uint64_t aligned = dflash2_detail::weight_align_up(cursor, alignment);
            if (aligned < cursor || aligned % alignment != 0) {
                err = "DFlash2 weight plan: alignment overflow";
                return false;
            }
            e.padding_before_bytes = aligned - cursor;
            if (e.padding_before_bytes > UINT64_MAX - plan.padding_bytes) {
                err = "DFlash2 weight plan: padding overflow";
                return false;
            }
            plan.padding_bytes += e.padding_before_bytes;
            cursor = aligned;
        }
        if (cursor > UINT64_MAX - e.bytes) {
            err = "DFlash2 weight plan: slab size overflow";
            return false;
        }
        if (cursor % nc_dflash2_weight_element_bytes != 0) {
            err = "DFlash2 weight plan: unaligned BF16 element offset";
            return false;
        }
        e.byte_offset = cursor;
        e.element_offset = cursor / nc_dflash2_weight_element_bytes;
        cursor += e.bytes;
        if (e.bytes > UINT64_MAX - plan.source_bytes) {
            err = "DFlash2 weight plan: source size overflow";
            return false;
        }
        plan.source_bytes += e.bytes;
        plan.entries.push_back(std::move(e));
    }
    if (cursor % nc_dflash2_weight_element_bytes != 0) {
        err = "DFlash2 weight plan: total size is not BF16-aligned";
        return false;
    }
    plan.total_bytes = cursor;
    plan.total_elements = cursor / nc_dflash2_weight_element_bytes;

    if ((uint64_t)qw > UINT64_MAX / (uint64_t)h ||
        (uint64_t)kvw > UINT64_MAX / (uint64_t)h ||
        (uint64_t)inter > UINT64_MAX / (uint64_t)h) {
        err = "DFlash2 weight plan: fused geometry overflow";
        return false;
    }
    const uint64_t q_elems = (uint64_t)qw * (uint64_t)h;
    const uint64_t kv_elems = (uint64_t)kvw * (uint64_t)h;
    const uint64_t gu_elems = (uint64_t)inter * (uint64_t)h;
    if (q_elems > UINT64_MAX / nc_dflash2_weight_element_bytes ||
        kv_elems > UINT64_MAX / nc_dflash2_weight_element_bytes ||
        gu_elems > UINT64_MAX / nc_dflash2_weight_element_bytes) {
        err = "DFlash2 weight plan: fused byte size overflow";
        return false;
    }

    auto push_view = [&](const std::string& name, Dflash2FusedViewKind kind, int64_t layer,
                         uint64_t elem_off, int64_t rows, int64_t cols) -> bool {
        if (rows <= 0 || cols <= 0) {
            err = "DFlash2 weight plan: invalid fused view dimensions";
            return false;
        }
        const uint64_t r = (uint64_t)rows;
        const uint64_t c = (uint64_t)cols;
        if (r > UINT64_MAX / c) {
            err = "DFlash2 weight plan: fused view element overflow";
            return false;
        }
        const uint64_t elems = r * c;
        if (elems > UINT64_MAX / nc_dflash2_weight_element_bytes ||
            elem_off > UINT64_MAX / nc_dflash2_weight_element_bytes) {
            err = "DFlash2 weight plan: fused view byte overflow";
            return false;
        }
        Dflash2FusedView v;
        v.name = name;
        v.kind = kind;
        v.layer = (int)layer;
        v.rows = rows;
        v.cols = cols;
        v.elements = elems;
        v.bytes = elems * nc_dflash2_weight_element_bytes;
        v.element_offset = elem_off;
        v.byte_offset = elem_off * nc_dflash2_weight_element_bytes;
        if (v.byte_offset > plan.total_bytes ||
            v.bytes > plan.total_bytes - v.byte_offset) {
            err = "DFlash2 weight plan: fused view out of slab bounds";
            return false;
        }
        plan.fused_views.push_back(std::move(v));
        return true;
    };

    for (int64_t l = 0; l < layers; ++l) {
        const size_t base = (size_t)6 + (size_t)l * (size_t)15;
        const auto& q = plan.entries[base + 2];
        const auto& k = plan.entries[base + 3];
        const auto& v = plan.entries[base + 4];
        if (q.role != Dflash2WeightRole::QkvQ || k.role != Dflash2WeightRole::QkvK ||
            v.role != Dflash2WeightRole::QkvV) {
            err = "DFlash2 weight plan: unexpected qkv manifest roles";
            return false;
        }
        if (q.elements != q_elems || k.elements != kv_elems || v.elements != kv_elems) {
            err = "DFlash2 weight plan: q/k/v shapes disagree with config geometry";
            return false;
        }
        if (k.byte_offset != q.byte_offset + q.bytes ||
            v.byte_offset != k.byte_offset + k.bytes) {
            err = "DFlash2 weight plan: qkv_fused entries are not contiguous";
            return false;
        }
        const int64_t qkv_rows = qw + 2 * kvw;
        if (!push_view("layers." + std::to_string(l) + ".self_attn.qkv_fused",
                       Dflash2FusedViewKind::Qkv, l, q.element_offset, qkv_rows, h)) {
            return false;
        }
        if (plan.fused_views.back().bytes != q.bytes + k.bytes + v.bytes) {
            err = "DFlash2 weight plan: qkv_fused byte size mismatch";
            return false;
        }
        const uint64_t kv_off = q.element_offset + q_elems;
        if (kv_off != k.element_offset) {
            err = "DFlash2 weight plan: kv_fused offset disagrees with q_proj rows";
            return false;
        }
        if (!push_view("layers." + std::to_string(l) + ".self_attn.kv_fused",
                       Dflash2FusedViewKind::Kv, l, kv_off, 2 * kvw, h)) {
            return false;
        }
        if (plan.fused_views.back().bytes != k.bytes + v.bytes) {
            err = "DFlash2 weight plan: kv_fused byte size mismatch";
            return false;
        }

        const auto& gate = plan.entries[base + 8];
        const auto& up = plan.entries[base + 9];
        if (gate.role != Dflash2WeightRole::Gate || up.role != Dflash2WeightRole::Up) {
            err = "DFlash2 weight plan: unexpected gate/up manifest roles";
            return false;
        }
        if (gate.elements != gu_elems || up.elements != gu_elems) {
            err = "DFlash2 weight plan: gate/up shapes disagree with config geometry";
            return false;
        }
        if (up.byte_offset != gate.byte_offset + gate.bytes) {
            err = "DFlash2 weight plan: gate_up_fused entries are not contiguous";
            return false;
        }
        if (!push_view("layers." + std::to_string(l) + ".mlp.gate_up_fused",
                       Dflash2FusedViewKind::GateUp, l, gate.element_offset,
                       2 * inter, h)) {
            return false;
        }
        if (plan.fused_views.back().bytes != gate.bytes + up.bytes) {
            err = "DFlash2 weight plan: gate_up_fused byte size mismatch";
            return false;
        }
    }
    return true;
}

// One reusable host staging buffer holds each tensor in turn. The loader must
// reject any plan entry above this bound before allocating the device slab.
inline bool dflash2_plan_staging_bound_ok(const Dflash2WeightPlan& plan,
                                          std::string& err) {
    if (plan.entries.empty()) {
        err = "DFlash2 draft weights: weight plan has no tensor entries";
        return false;
    }
    for (const Dflash2WeightEntry& e : plan.entries) {
        if (e.bytes == 0 || e.bytes > nc_dflash2_draft_max_tensor_bytes) {
            err = "DFlash2 draft weights: tensor " + e.name +
                  " exceeds the 128 MiB staging bound (got " +
                  std::to_string(e.bytes) + " bytes)";
            return false;
        }
    }
    return true;
}

// Verifies a validated checkpoint report against the plan in manifest order:
// every entry is consumed exactly once and every source shape/byte count matches.
inline bool dflash2_weight_plan_verify_report(const Dflash2WeightPlan& plan,
                                              const Dflash2CheckpointReport& rep,
                                              std::string& err) {
    if (plan.entries.empty()) {
        err = "DFlash2 weight report: plan has no entries";
        return false;
    }
    if (rep.tensors.size() != plan.entries.size()) {
        err = "DFlash2 weight report: count mismatch got " + std::to_string(rep.tensors.size()) +
              " expected " + std::to_string(plan.entries.size());
        return false;
    }
    if (rep.total_bytes != plan.source_bytes) {
        err = "DFlash2 weight report: total bytes mismatch got " +
              std::to_string(rep.total_bytes) + " expected " +
              std::to_string(plan.source_bytes);
        return false;
    }
    uint64_t covered = 0;
    for (size_t i = 0; i < plan.entries.size(); ++i) {
        const Dflash2WeightEntry& e = plan.entries[i];
        const TensorLoc& loc = rep.tensors[i];
        if (loc.dtype != "BF16") {
            err = "DFlash2 weight report: dtype mismatch for " + e.name + ": " + loc.dtype;
            return false;
        }
        if (loc.shape != e.shape) {
            err = "DFlash2 weight report: shape mismatch for " + e.name;
            return false;
        }
        if (loc.nbytes != e.bytes) {
            err = "DFlash2 weight report: payload size mismatch for " + e.name +
                  ": got " + std::to_string(loc.nbytes) + " expected " +
                  std::to_string(e.bytes);
            return false;
        }
        if (loc.nbytes > UINT64_MAX - covered) {
            err = "DFlash2 weight report: payload total overflow";
            return false;
        }
        covered += loc.nbytes;
    }
    if (covered != plan.source_bytes) {
        err = "DFlash2 weight report: consumed payload bytes mismatch";
        return false;
    }
    return true;
}

// Target geometry needed before the target head, taps and scratch exist: the
// draft manifest is tied to the target block count, hidden size and vocabulary,
// so a mismatch can be rejected before any GPU allocation.
inline bool dflash2_draft_target_geometry_ok(const Dflash2Config& cfg, int target_blocks,
                                             int target_hidden, int target_vocab,
                                             std::string& err) {
    if (target_blocks != cfg.num_target_layers) {
        err = "DFlash2 draft weights: target blocks mismatch (got " +
              std::to_string(target_blocks) + ", draft expects " +
              std::to_string(cfg.num_target_layers) + ")";
        return false;
    }
    if (target_hidden != cfg.hidden_size) {
        err = "DFlash2 draft weights: target hidden size mismatch (got " +
              std::to_string(target_hidden) + ", draft expects " +
              std::to_string(cfg.hidden_size) + ")";
        return false;
    }
    if (target_vocab != cfg.vocab_size) {
        err = "DFlash2 draft weights: target vocabulary mismatch (got " +
              std::to_string(target_vocab) + ", draft expects " +
              std::to_string(cfg.vocab_size) + ")";
        return false;
    }
    return true;
}

// Every draft head projection must be chunked to 1 <= rows <= 6.
inline bool dflash2_head_projection_call_ok(int rows, std::string& err) {
    if (rows <= 0 || rows > nc_dflash2_draft_head_projection_chunk_rows) {
        err = "DFlash2 draft head projection requires chunked 1 <= M <= " +
              std::to_string(nc_dflash2_draft_head_projection_chunk_rows) +
              " rows (got " + std::to_string(rows) + ")";
        return false;
    }
    return true;
}

// CUDA-free head projection contract: the borrowed target head must be
// serviceable at M <= 6 without an unchecked scratch write. Head storage must be
// 16-byte aligned for the vectorized GEMV paths (engine cudaMalloc allocations
// satisfy this; external callers must guarantee it). K-quant heads preserve
// their qtype so each block size gets its real superblock alignment, and
// require a validated 16-byte-aligned activation scratch sized for six rows.
inline bool dflash2_head_projection_contract(const Dflash2Config& cfg,
                                             const Dflash2TargetBindFacts& facts,
                                             std::string& err) {
    if (!facts.head_present) {
        err = "DFlash2 draft weights require a target head";
        return false;
    }
    if (!facts.head_storage_present) {
        err = "DFlash2 draft weights require valid target head storage";
        return false;
    }
    if (!facts.head_storage_aligned) {
        err = "DFlash2 draft head projection: head storage base pointer is not "
              "16-byte aligned";
        return false;
    }
    if (facts.head_rows != (int64_t)cfg.vocab_size ||
        facts.head_cols != (int64_t)cfg.hidden_size) {
        err = "DFlash2 draft weights: target head dimensions mismatch";
        return false;
    }
    if (facts.head_cols <= 0 || facts.head_cols > INT32_MAX) {
        err = "DFlash2 draft head projection: invalid head K";
        return false;
    }
    const int K = (int)facts.head_cols;
    switch (facts.head_kind) {
        case Dflash2HeadKind::BF16:
            if ((K % 8) != 0) {
                err = "DFlash2 draft head projection: BF16 head requires K % 8 == 0 "
                      "for the M <= 6 GEMV path (K=" + std::to_string(K) + ")";
                return false;
            }
            break;
        case Dflash2HeadKind::FP8_B32:
            if ((K % 32) != 0) {
                err = "DFlash2 draft head projection: FP8 head requires K % 32 == 0 "
                      "for the block-32 scale stride and M <= 6 GEMV path (K=" +
                      std::to_string(K) + ")";
                return false;
            }
            break;
        case Dflash2HeadKind::KQuant: {
            if (!nc_qtype_is_kquant(facts.head_qtype)) {
                err = "DFlash2 draft head projection: K-quant head requires a K-quant "
                      "head_qtype (got " +
                      std::string(nc_qtype_name(facts.head_qtype)) + ")";
                return false;
            }
            const int block_elems = nc_qtype_block_elems(facts.head_qtype);
            if (block_elems <= 0 || (K % block_elems) != 0) {
                err = "DFlash2 draft head projection: " +
                      std::string(nc_qtype_name(facts.head_qtype)) +
                      " head requires K % " + std::to_string(block_elems) +
                      " == 0 for the M <= 6 GEMV path (K=" + std::to_string(K) + ")";
                return false;
            }
            const size_t need = nc_dflash2_draft_head_activation_scratch_bytes(K);
            if (need == 0 || !facts.head_act_scratch_present ||
                !facts.head_act_scratch_aligned || facts.head_act_scratch_bytes < need) {
                err = "DFlash2 draft head projection: K-quant head requires a validated "
                      "16-byte-aligned activation scratch of at least " +
                      std::to_string(need) + " bytes for M <= " +
                      std::to_string(nc_dflash2_draft_head_projection_chunk_rows) +
                      " (have " + std::to_string(facts.head_act_scratch_bytes) + ")";
                return false;
            }
            break;
        }
        case Dflash2HeadKind::F16:
            if ((K % 8) != 0) {
                err = "DFlash2 draft head projection: F16 head requires K % 8 == 0 "
                      "for the M <= 6 GEMV path (K=" + std::to_string(K) + ")";
                return false;
            }
            break;
        case Dflash2HeadKind::F32:
            if ((K % 4) != 0) {
                err = "DFlash2 draft head projection: F32 head requires K % 4 == 0 "
                      "for the M <= 6 GEMV path (K=" + std::to_string(K) + ")";
                return false;
            }
            break;
        default:
            err = "DFlash2 draft head projection: unsupported target head dtype";
            return false;
    }
    return true;
}

// CUDA-free target-bind predicate shared by the loader and host tests. It reuses
// the existing tap load gate for one GPU (two with the opt-in multi_gpu fact, in
// which case the ring, stream, head and selected device must all still name the same
// card), no peer device, 40-block/3072-wide geometry, then checks vocabulary, head
// view, embedding source, tap state and the chunked head projection contract.
inline bool dflash2_target_bind_ok(const Dflash2Config& cfg,
                                   const Dflash2TargetBindFacts& facts,
                                   std::string& err) {
    if (!facts.tap_capture_enabled) {
        err = "DFlash2 draft weights require target tap capture enabled";
        return false;
    }
    if (!nc_dflash2_tap_load_opts_ok(true, facts.gpu_count, facts.peer_device,
                                     facts.target_blocks, facts.hidden_size, err,
                                     facts.multi_gpu)) {
        return false;
    }
    if (facts.selected_device < 0) {
        err = "DFlash2 draft weights require a selected target device";
        return false;
    }
    if (!dflash2_draft_target_geometry_ok(cfg, facts.target_blocks, facts.hidden_size,
                                          facts.vocab_size, err)) {
        return false;
    }
    if (!facts.taps_present) {
        err = "DFlash2 draft weights require a non-null target tap ring";
        return false;
    }
    if (facts.taps_device != facts.selected_device) {
        err = "DFlash2 draft weights: tap ring device disagrees with selected target device";
        return false;
    }
    if (facts.stream_device != facts.selected_device) {
        err = "DFlash2 draft weights: compute stream device disagrees with selected target device";
        return false;
    }
    if (facts.head_device != facts.selected_device) {
        err = "DFlash2 draft weights: head device disagrees with selected target device";
        return false;
    }
    if (!dflash2_head_projection_contract(cfg, facts, err)) {
        return false;
    }
    if (!facts.embedding_source_present) {
        err = "DFlash2 draft weights require a target embedding source";
        return false;
    }
    if (facts.embedding_vocab_size != cfg.vocab_size ||
        facts.embedding_hidden_size != cfg.hidden_size) {
        err = "DFlash2 draft weights: target embedding dimensions mismatch";
        return false;
    }
    if (!dflash2_embedding_qtype_supported(facts.embedding_qtype)) {
        err = "DFlash2 draft weights: unsupported target embedding dtype " +
              std::string(nc_qtype_name(facts.embedding_qtype));
        return false;
    }
    const size_t expected_row =
        nc_qtype_row_bytes(facts.embedding_qtype, (int64_t)cfg.hidden_size);
    if (expected_row == 0 || facts.embedding_row_bytes != (uint64_t)expected_row) {
        err = "DFlash2 draft weights: target embedding row size mismatch (got " +
              std::to_string(facts.embedding_row_bytes) + ", expected " +
              std::to_string(expected_row) + ")";
        return false;
    }
    return true;
}

} // namespace strata::nemochonk
