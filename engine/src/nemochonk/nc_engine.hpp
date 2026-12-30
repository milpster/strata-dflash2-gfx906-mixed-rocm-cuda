// engine/src/nemochonk/nc_engine.hpp - Native Strata multi-GPU + hybrid CPU/GPU engine for Mistral 5 NemoChonk-Nano-95B-A7B.
#pragma once
#include <cmath>

#include "nc_config.hpp"
#include "nc_cpu_mxfp4.hpp"
#include "nc_kernels.cuh"
#include "nc_read_pipeline.hpp"
#include "nc_safetensors.hpp"
#include "nc_sampling.hpp"

#include "strata/nemochonk/nc_dflash2_draft_probe_wiring.hpp"
#include "strata/nemochonk/nc_dflash2_draft_step.hpp"
#include "strata/nemochonk/nc_prefill_chunk.hpp"
#include "strata/nemochonk/nc_verify_plan.hpp"

#include "nc_dflash2_session.hpp"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace strata::nemochonk {

struct Dflash2DraftWeights;

struct NcEngineOpts {
    std::string model_dir;
    std::vector<int> gpu_ids = {0};     // e.g. {0} for 1x3090, {0, 1} for 2x3090
    int peer_device = -1;               // >=0: asymmetric Peer Experts GPU (all dense/KV on gpu_ids[0], cold MoE tier on peer_device)
    int peer_direct_signal = -1;        // -1 = read STRATA_PEER_DIRECT_SIGNAL env (default 0), 0 = off, 1 = hardware mapped-flag handoff
    int split_block = -1;               // -1 = auto balanced split across gpu_ids
    int max_ctx = 8192;                 // max KV context length
    int max_chunk = 0;                  // max prefill chunk size (0 = auto: 256..4096 based on VRAM headroom)
    // --superchunk N (or NC_SUPERCHUNK): layer-major super-chunk prefill. 0 = off (default, byte-identical to the
    // chunk-major loop). N > 0 must be a multiple of the resolved chunk and at least it; N == chunk is the identity
    // arm. S fixes the width of the S-wide carrier allocated before the expert pool, so it is a load option.
    int superchunk_tokens = 0;
    // --nc-read-ring / --nc-read-threads / --nc-read-direct / --nc-read-repack: the cold-read pipeline. Ring 0 is
    // the default and allocates nothing, starts no thread and opens no fd; the ring depth is a load option because
    // its pinned payload is charged before the host arena cap is derived.
    NcReadOpts read;
    bool read_pipeline = true;          // --nc-read-pipeline 0|1: per-request switch, one value per forward
    double vram_reserve_gib = 0.375;    // safety VRAM headroom per GPU (384 MiB)
    double vram_experts_cap_gib = -1.0; // <0 = use all remaining VRAM after dense+KV+scratch
    double host_experts_cap_gib = -1.0; // --host-experts-gb: GiB cap on the summed host expert arena, <0 = no cap
    double host_total_cap_gib = -1.0;   // --host-total-gb: GiB cap on the engine's total planned host memory, <0 = no cap
    int cpu_threads = 0;                // 0 = auto
    int promote_thresh = 3;             // dynamic LRU promote threshold during decode (0 = off/static)
    std::string expert_profile = "auto"; // --expert-profile PATH|auto|off: hot-expert preloading profile
    bool shortcut_overlap = true;       // overlap CPU cold experts with GPU mixer + shared + hot experts
    bool load_mtp = false;              // load mtp_layers.0 + mtp_linear for speculative drafting
    std::string mtp_dir;                // optional Safetensors dir supplying MTP head for GGUF models
    int mtp_depth = 3;                  // 1..5 draft steps when load_mtp=true
    int cuda_graph = -1;                // --cuda-graph 0|1, -1 = read STRATA_NC_CUDA_GRAPH (default off): replay each GDP block's
                                        // decode / verify segment (T <= 6) as one CUDA graph instead of ~20 launches
    bool mtp_adaptive = true;           // --mtp-adaptive 0|1: dynamically adapt draft depth to acceptance EMA
    bool mtp_sample = true;             // also draft for temperature > 0 (exact speculative sampling, step_mtp_sample)
    int lookup_min_match = 0;           // --lookup N: suffix-lookup min match (0 = off, 3 = recommended)
    int lookup_max_t = 5;               // --lookup-max-t N: max suffix-lookup draft tokens (1..5)
    // --decode-verify N: ask for N verify drafts on a decode pass. 0 = off (default), today's window untouched.
    // 1..5 asks for that many; the result is still bounded by the resolved chunk and, in decode, by the decode
    // forward width. nc_resolve_verify_drafts turns the request into the width; the sites widen, never replace.
    int decode_verify = 0;
    // --decode-chunk N: separate the decode forward bound from the prefill chunk. 0 = the prefill chunk (today).
    // Raising the resolved chunk to cover N makes a wider decode pass actually run as rows instead of being split
    // into single-row forwards by forward_tokens' chunk loop.
    int decode_chunk = 0;
    bool elastic = false;               // --elastic: CUDA VMM dynamic KV <-> experts borrowing
    int kv_init_tokens = 4096;          // --kv-init: initial mapped KV tokens when elastic=true
    NcKvType kv_type = NcKvType::BF16;  // --kv: DSA K/V cache format (bf16 | q8_0 | q4_0)
    std::string mmproj_path;            // --mmproj PATH: optional GGUF Pixtral vision projector
    std::string dump_taps_dir;          // optional directory to dump FP32 layer taps for parity checks
    // Optional DFlash2 draft checkpoint directory. Non-empty implies capture_dflash2_taps,
    // loads the bounded native draft weight slab after the target head, taps and scratch exist,
    // and fails closed on config/checkpoint/plan/target mismatch before target allocation.
    // No draft execution is wired. On draft load failure after target allocation, load() attempts
    // to free the partial draft slab and calls unload() to roll back target GPU state. If slab
    // release fails, logical draft binding is cleared and ownership is retained for retry while
    // the engine object exists; load() refuses to proceed until the pending slab is released.
    std::string dflash2_dir;
    // In-memory DFlash2 block_readout tap capture (default off, zero alloc/copy when off).
    // Enabling requires peer_device < 0, the 40-block hidden=3072 target and either one GPU or
    // two with dflash2_multi_gpu (below); load fails closed otherwise. Only direct forward calls
    // with 1 <= T <= max_chunk() are supported: T <= 0 or T > max_chunk() fails closed before
    // state mutation while enabled (disabled T <= 0 keeps the existing no-op; caller chunks), and
    // step_mtp_* is rejected before side effects. On success, rows 0..T-1 on the head GPU
    // (gpu_ids.back()) hold the synced taps for absolute positions cur_pos()-T .. cur_pos()-1;
    // contents are stale on reset/reuse/failure or after another forward, so consume before the
    // next forward. There is no prompt retention and no per-chunk callback (layout/slot map:
    // strata/nemochonk/nc_dflash2_taps.hpp).
    bool capture_dflash2_taps = false;
    // Opt-in --dflash2-multi-gpu (default false; absent must stay byte-identical to today). With
    // capture on and two GPUs the ring is allocated once on the head GPU (gpu_ids.back()) and the
    // non-head captures are copied into it (peer D2D when the pair has peer access, host-staged
    // otherwise). peer_device stays refused; draft weights, session and ring sit on the head device.
    // The early VRAM estimate then treats the experts as host-resident and sums both cards, while the
    // loader still fills whatever expert slots fit (nc_dflash2_weights.hpp says what that costs).
    bool dflash2_multi_gpu = false;
    // Opt-in --dflash2-draft-probe N (default off, and absent must stay byte-identical to today).
    // present is "the flag was given at all", so an absent probe is never confused with N=0: the CLI
    // refuses a stated 0 before this struct is filled. When present, load() runs the count/conflict
    // guard and the resolved-chunk guard, and only then allocates the four 6-row GDP history
    // buffers (q_conv_hist, k_conv_hist, v_conv_hist, ssm_hist) that the legacy path allocates only
    // for MTP / suffix lookup. It does NOT set load_mtp, lookup_min_match or mtp.loaded: the probe
    // stays draft-only and captures verification history, it does not arm drafting.
    // No device execution reads these fields yet; the draft-step callback contract decides that.
    bool dflash2_draft_probe = false;
    int dflash2_draft_probe_count = 0;  // requested N, 1..15 (draft slots); clamp N_eff is runtime
    // Opt-in --dflash2-draft-probe-device-state (default off): plan the probe's seq and probs state
    // as device buffers and copy the results back into the probe's own host staging, so no
    // mapped-memory visibility property is assumed. Requires dflash2_draft_probe; refused at load
    // without it, and refused with --bench at the CLI. Absent keeps the mapped plan and the
    // host_mapped_alias refusal byte-identical.
    bool dflash2_probe_device_state = false;
    bool quiet = false;
};

struct NcStats {
    uint64_t total_expert_lookups = 0;
    uint64_t vram_expert_hits = 0;
    uint64_t peer_expert_hits = 0;
    uint64_t cpu_expert_misses = 0;
    uint64_t lru_promotions = 0;
    uint64_t mtp_drafted = 0;
    uint64_t mtp_accepted = 0;
    uint64_t mtp_steps = 0;
    uint64_t lookup_drafted = 0;
    uint64_t lookup_accepted = 0;
    uint64_t lookup_steps = 0;
    uint64_t elastic_borrows = 0;
    uint64_t elastic_returns = 0;
    // --host-experts-gb: one per expert blob read from the GGUF at request time (residents are memcpy only).
    // No existing print, bench column or stats line reads them, so disabling the flag changes no output.
    uint64_t host_file_streams = 0;
    uint64_t host_file_stream_bytes = 0;

    void reset() {
        total_expert_lookups = vram_expert_hits = peer_expert_hits = cpu_expert_misses = lru_promotions = 0;
        mtp_drafted = mtp_accepted = mtp_steps = 0;
        lookup_drafted = lookup_accepted = lookup_steps = 0;
        elastic_borrows = elastic_returns = 0;
        host_file_streams = host_file_stream_bytes = 0;
    }
};

struct NcPlacementSummary {
    int num_gpus = 1;
    std::vector<int> gpu_ids;
    std::vector<int> block_start;      // per GPU
    std::vector<int> block_end;        // per GPU (exclusive)
    std::vector<double> dense_gib;     // per GPU
    std::vector<double> kv_state_gib;  // per GPU
    std::vector<double> expert_vram_gib;
    std::vector<int> vram_slots_per_moe;
    double expert_ram_gib = 0.0;
    int total_vram_experts = 0;
    int total_moe_experts = 0;
    int peer_device = -1;
    double peer_expert_vram_gib = 0.0;
    int peer_slots_per_moe = 0;
    int total_peer_experts = 0;
    bool peer_direct_signal = false;
    bool mtp_loaded = false;
    bool eprof_loaded = false;
    // --host-experts-gb (all zero / false when the flag is unset): the cap, and both phases' residents and
    // totals summed over every MoE layer, plus what will be read from the GGUF on demand.
    bool host_budget_set = false;
    double host_budget_gib = 0.0;
    int host_host_only_experts = 0;
    int host_host_only_resident = 0;
    int host_vram_copy_experts = 0;
    int host_vram_copy_resident = 0;
    int host_streamed_experts = 0;
    double host_streamed_gib = 0.0;
};


// Tracks exact token IDs physically resident in trunk DSA KV caches and MTP KV cache so
// prefix checkpoints are provably invalidated whenever physical KV slots are overwritten.
struct NcPrefixKvTracker {
    std::vector<int> kv_tokens;
    std::vector<int> mtp_kv_tokens;

    void clear() {
        kv_tokens.clear();
        mtp_kv_tokens.clear();
    }

    template <typename CheckpointVec>
    void on_trunk_write(int write_pos, const int* token_ids, int T, CheckpointVec& checkpoints) {
        if (T <= 0 || write_pos < 0) return;
        const size_t w0 = (size_t)write_pos;
        const size_t w1 = w0 + (size_t)T;
        const size_t old_sz = kv_tokens.size();

        bool diverged = false;
        if (w0 > old_sz) {
            kv_tokens.resize(w0, -1);
            diverged = true;
        }
        const size_t overlap_end = std::min(w1, kv_tokens.size());
        for (size_t i = w0; i < overlap_end; ++i) {
            const int new_tok = token_ids ? token_ids[i - w0] : -1;
            if (new_tok < 0 || kv_tokens[i] != new_tok) {
                diverged = true;
                break;
            }
        }

        checkpoints.erase(
            std::remove_if(checkpoints.begin(), checkpoints.end(), [&](const auto& c) {
                if (c.pos <= write_pos) return false;
                if (diverged) return true;
                const size_t chk_end = std::min(w1, (size_t)c.pos);
                for (size_t i = w0; i < chk_end; ++i) {
                    const int new_tok = token_ids ? token_ids[i - w0] : -1;
                    if (new_tok < 0 || i >= c.tokens.size() || c.tokens[i] != new_tok) return true;
                }
                return false;
            }),
            checkpoints.end());

        if (diverged || kv_tokens.size() < w1) {
            kv_tokens.resize(w1, -1);
        }
        for (int j = 0; j < T; ++j) {
            kv_tokens[w0 + (size_t)j] = token_ids ? token_ids[j] : -1;
        }
    }

    template <typename CheckpointVec>
    void on_mtp_write(int mtp_write_pos, const int* tok_ids, int T, bool is_speculative_draft,
                      CheckpointVec& checkpoints) {
        if (T <= 0 || mtp_write_pos < 0) return;
        const size_t w0 = (size_t)mtp_write_pos;
        const size_t w1 = w0 + (size_t)T;
        const size_t old_sz = mtp_kv_tokens.size();

        auto encode_tag = [&](int raw_tok) -> int {
            if (raw_tok < 0) return -1;
            return is_speculative_draft ? -(raw_tok + 2) : raw_tok;
        };

        bool diverged = false;
        if (w0 > old_sz) {
            mtp_kv_tokens.resize(w0, -1);
            diverged = true;
        }
        const size_t overlap_end = std::min(w1, mtp_kv_tokens.size());
        for (size_t i = w0; i < overlap_end; ++i) {
            const int tag = encode_tag(tok_ids ? tok_ids[i - w0] : -1);
            if (tag == -1 || mtp_kv_tokens[i] != tag) {
                diverged = true;
                break;
            }
        }

        checkpoints.erase(
            std::remove_if(checkpoints.begin(), checkpoints.end(), [&](const auto& c) {
                if (c.mtp_pos <= mtp_write_pos) return false;
                if (diverged) return true;
                const size_t chk_end = std::min(w1, (size_t)c.mtp_pos);
                for (size_t i = w0; i < chk_end; ++i) {
                    const int tag = encode_tag(tok_ids ? tok_ids[i - w0] : -1);
                    if (tag == -1 || i >= c.mtp_tokens.size() || c.mtp_tokens[i] != tag) return true;
                }
                return false;
            }),
            checkpoints.end());

        if (diverged || mtp_kv_tokens.size() < w1) {
            mtp_kv_tokens.resize(w1, -1);
        }
        for (int j = 0; j < T; ++j) {
            mtp_kv_tokens[w0 + (size_t)j] = encode_tag(tok_ids ? tok_ids[j] : -1);
        }
    }

    template <typename Checkpoint>
    bool checkpoint_valid(const Checkpoint& cp, bool mtp_loaded) const {
        if (cp.pos <= 0 || (int)cp.tokens.size() != cp.pos) return false;
        if ((int)kv_tokens.size() < cp.pos) return false;
        for (int i = 0; i < cp.pos; ++i) {
            if (cp.tokens[(size_t)i] < 0 || kv_tokens[(size_t)i] != cp.tokens[(size_t)i]) return false;
        }
        if (mtp_loaded) {
            if (cp.mtp_pos < 0 || (int)cp.mtp_tokens.size() != cp.mtp_pos) return false;
            if ((int)mtp_kv_tokens.size() < cp.mtp_pos) return false;
            if (!std::equal(cp.mtp_tokens.begin(), cp.mtp_tokens.end(), mtp_kv_tokens.begin())) return false;
        }
        return true;
    }

    template <typename CheckpointVec>
    int find_best_checkpoint_idx(const int* token_ids, int max_match, bool mtp_loaded,
                                 const CheckpointVec& checkpoints) const {
        int best_idx = -1;
        int best_pos = 0;
        for (size_t idx = 0; idx < checkpoints.size(); ++idx) {
            const auto& cp = checkpoints[idx];
            if (cp.pos <= best_pos || cp.pos > max_match) continue;
            if (!checkpoint_valid(cp, mtp_loaded)) continue;
            bool match = true;
            for (int i = 0; i < cp.pos; ++i) {
                if (cp.tokens[(size_t)i] != token_ids[i]) { match = false; break; }
            }
            if (match) {
                best_idx = (int)idx;
                best_pos = cp.pos;
            }
        }
        return best_idx;
    }
};

// Host <-> GPU link of one CUDA device: a pinned 64 MiB H2D copy (median of 3) and a 4 KiB D2H round trip (median
// of 21, host clock, what a per-layer routing read pays). Used by --peer-auto (nc_main.cpp). Leaves `dev` current.
struct NcHostLink {
    bool ok = false;
    double h2d_gbs = 0.0;
    double d2h_small_us = 0.0;
    size_t total_mem = 0;
    int sm_version = 0;
};
NcHostLink nc_probe_host_link(int dev);

// --peer-auto: the peer's link is clearly better when its H2D bandwidth is >= 1.4x the primary's and its small-copy
// latency is at most 10% higher. Two links of a pair rarely differ by less than a PCIe generation or width.
inline bool nc_peer_link_better(const NcHostLink& primary, const NcHostLink& peer) {
    if (!primary.ok || !peer.ok) return false;
    if (!(primary.h2d_gbs > 0.0) || !(peer.h2d_gbs > 0.0) ||
        !(primary.d2h_small_us > 0.0) || !(peer.d2h_small_us > 0.0)) return false;   // also rejects NaN
    return peer.h2d_gbs >= 1.4 * primary.h2d_gbs && peer.d2h_small_us <= 1.1 * primary.d2h_small_us;
}

// --peer-auto swaps the two cards only when either could hold the primary's share: same SM and total VRAM within 5%.
inline bool nc_peer_swap_safe(const NcHostLink& primary, const NcHostLink& peer) {
    if (primary.sm_version != peer.sm_version || primary.total_mem == 0 || peer.total_mem == 0) return false;
    const double a = (double)primary.total_mem, b = (double)peer.total_mem;
    return std::fabs(a - b) <= 0.05 * std::max(a, b);
}

// Longest draft (MTP depth or --lookup proposal) one verify pass can check: the verify runs [last, drafts...] as ONE
// forward of `drafts + 1` tokens, and must stay one chunk, since each chunk would restart the GDP history at slot 0.
// History, logits and rollback slots are still 6-row buffers, so the shared plan (nc_verify_plan.hpp) keeps the live
// limit at 5; its nc_max_verify_rows ceiling is planning only and nothing allocates or executes 16 rows yet.

class NcEngine {
public:
    NcEngine();
    ~NcEngine();

    NcEngine(const NcEngine&) = delete;
    NcEngine& operator=(const NcEngine&) = delete;

    bool load(const NcEngineOpts& opts, std::string& err);
    void unload();

    // Reset sequence state (KV caches, indexer K caches, GDP conv+ssm states, pos=0)
    void reset_state();

    // Snapshot current KV+GDP state at cur_pos() into the prefix checkpoint ring (up to 4).
    bool save_prefix_checkpoint();

    // Reuse the longest matching KV+GDP prefix for `token_ids[0..prompt_len)` (always leaving >= 1
    // token to evaluate for logits). Restores GDP state from a checkpoint if needed, or resets to 0.
    // Returns the number of reused prefix tokens P in [0, max(0, prompt_len - 1)].
    int reuse_prefix(const int* token_ids, int prompt_len, std::string& err);

    // Process a batch of tokens (prefill chunk or single decode token).
    // Returns host pointer to FP32 logits for the LAST token in the batch (size vocab_size) if need_logits=true,
    // or runs fast GPU argmax and returns greedy token ID in out_greedy_id.
    bool forward_tokens(const int* token_ids, int T,
                        bool need_full_logits,
                        std::vector<float>* out_last_logits,
                        int* out_greedy_id,
                        std::string& err);

    // GPU-side sampling path (eliminates 1 MiB/token D2H logits copy when temp > 0).
    bool forward_and_sample(const int* token_ids, int T,
                            float temp, float top_p, float min_p, int top_k,
                            uint64_t rng_seed, int* out_id, std::string& err);

    // Process a batch of pre-projected BF16 embeddings (T * config().dim uint16_t elements, e.g. from
    // an external vision projector) without touching the token embedding table.
    bool forward_embeddings_bf16(const uint16_t* emb_bf16, int T,
                                 bool need_full_logits,
                                 std::vector<float>* out_last_logits,
                                 int* out_greedy_id,
                                 std::string& err);

    bool has_mmproj() const;
    bool encode_image_file(const std::string& path, std::vector<uint16_t>& out_bf16,
                           int& out_tokens, std::string& err) const;
    bool encode_image_url(const std::string& url, std::vector<uint16_t>& out_bf16,
                          int& out_tokens, std::string& err) const;

    // Optional MTP draft + target verification step (when load_mtp=true).
    // Given the last accepted token id and the trunk's final normalized hidden state (saved internally),
    // drafts up to `depth` tokens, verifies them in one trunk batch, rolls back state for rejected tokens,
    // and appends all accepted tokens (plus bonus token) to `out_tokens`.
    // Rejected before side effects when capture_dflash2_taps is enabled.
    bool step_mtp_greedy(int last_token, int depth, std::vector<int>& out_tokens, std::string& err);

    // Same draft + verify step for temperature > 0: each draft is accepted with its probability under the target
    // distribution `sp` and the first rejected one is resampled (nc_sampling.hpp), so out_tokens is distributed exactly
    // as plain sampling with the same parameters. Draws from `rng`.
    bool step_mtp_sample(int last_token, int depth, const NcSamplingParams& sp, std::mt19937_64& rng,
                         std::vector<int>& out_tokens, std::string& err);

    const NcConfig& config() const { return cfg_; }
    const NcPlacementSummary& placement() const { return placement_; }
    // True only after load() fully succeeded with capture_dflash2_taps (one GPU, or two with
    // dflash2_multi_gpu; peer_device < 0; pinned geometry) and the ring is allocated and usable.
    // False after unload() or a failed load.
    bool dflash2_taps_enabled() const;
    // Device pointer to the ring on the head GPU (gpu_ids.back()): [max_chunk][tap_count][hidden] bf16 bits,
    // layout in strata/nemochonk/nc_dflash2_taps.hpp. nullptr unless dflash2_taps_enabled().
    // Valid rows exist only immediately after a successful direct forward with 1 <= T <= max_chunk():
    // rows 0..T-1 hold the synced taps for absolute positions cur_pos()-T .. cur_pos()-1 (cur_pos()
    // read after return). Stale after reset_state(), reuse_prefix(), any failure, or another forward;
    // consume before the next forward. No prompt retention and no per-chunk callback (caller chunks).
    const uint16_t* dflash2_taps_device() const;
    // Non-owning view of the native DFlash2 draft weights loaded by load() when dflash2_dir
    // was non-empty, or nullptr after unload() or a failed load. Target head, embedding table
    // and tap ring inside the view are borrowed and valid only while the engine stays loaded.
    const Dflash2DraftWeights* dflash2_weights() const;
    const NcStats& stats() const { return stats_; }
    void reset_stats();
    int cur_pos() const { return cur_pos_; }
    int max_ctx() const { return opts_.max_ctx; }
    int max_chunk() const { return opts_.max_chunk; }

    // Why this request may or may not absorb its prefill into the draft ring, classified so a caller
    // can tell a capture-only run (no session at all, which is benign and silent) from a session that
    // is present but cannot absorb (which must be refused out loud, never treated as capture-only).
    // why is cleared for NoSession and Ready and otherwise receives one line naming the cause, the
    // ring facts when they are what failed, and the original forward error when that is the cause.
    Dflash2PromptAbsorbState dflash2_prompt_absorb_state(std::string& why) const;
    // Absorbs one prompt slice's taps into the draft ring, as the hook of nc_prefill_chunk.hpp.
    // Returns false and sets err on any failure, after poisoning the ring if the absorb may have
    // written part of it. Reports success only after the launch was issued and the session's
    // compute stream was synchronized.
    bool dflash2_absorb_prefill_slice(int start, int rows, int prompt_end, std::string& err);

    // Runs ONE opt-in draft block (--dflash2-draft-probe N) from the retained prefill, draft only.
    //
    // The block is the fixed 16 rows / 15 slots of nc_dflash2_draft_step.hpp: the staged embedding
    // rows, the composed five-layer forward, the full head, the hidden projection, the published
    // seq[0], the linear selector, one stream drain and the copy-back of the 16 u32 seq and 15 f32
    // probs. No target forward runs, no GDP history is recorded, no rollback descriptor is built and
    // no prefix checkpoint is saved: cur_pos_, active_tokens_ and the target KV/MTP state are left
    // exactly as they were.
    //
    // Result: out is written only on success, and it always carries verified=false,
    // accepted_drafts=-1 and committed_rows=-1 because a draft is not a verify. Success leaves the
    // ring DraftDirty with draft_complete=true, which means a second probe is refused until
    // reset_state() plus a full prefill. A failure poisons the ring; an uncertain drain parks the
    // session and the engine refuses further draft work in this process.
    //
    // Everything is checked before the first device call and nothing is changed on a refusal: the
    // flag itself, the session, the weights, a failed forward, a stopped prefill, N and max_chunk,
    // cur_pos against the ring end and the 16-row floor, the pending token, the mapped mode (only
    // device_local_copy_back is wired here) and every cross-stage buffer identity. host_mapped_alias
    // stays refused by name: HIP has no mapped-range flush/invalidate call, so a mapped alias has no
    // trustworthy read. A session loaded with dflash2_probe_device_state plans seq/probs
    // DraftDevice, which is the mode that is wired.
    bool dflash2_draft_probe_step(int pending_token, Dflash2DraftStepResult& out, std::string& err);

private:
    bool step_mtp_impl(int last_token, int depth, const NcSamplingParams* sp, std::mt19937_64* rng,
                       std::vector<int>& out_tokens, std::string& err);
    bool forward_input_impl(const int* token_ids, const uint16_t* emb_bf16, int T,
                            bool need_full_logits,
                            std::vector<float>* out_last_logits,
                            int* out_greedy_id,
                            std::string& err);
    // --superchunk: the layer-major pass over one super-chunk of S rows (S fixed at load). token_ids only: the
    // caller's gate refuses an embedding segment. Every early return after the KV rows are marked poisons at base.
    bool forward_superchunk(const int* token_ids, int T, bool need_full_logits,
                            std::vector<float>* out_last_logits, int* out_greedy_id, std::string& err);

    struct Impl;
    std::unique_ptr<Impl> impl_;
    NcConfig cfg_;
    NcEngineOpts opts_;
    NcPlacementSummary placement_;
    NcStats stats_;
    int cur_pos_ = 0;
    std::vector<int> active_tokens_;
};


// The hook every whole-request prefill passes to the chunking seam (nc_prefill_chunk.hpp).
//
// Two separate answers, and the difference between them matters:
//   - ready(err), asked once by the seam before the first forward. Only "no draft session at all" is
//     benign: that run is capture-only by configuration, exactly as it was before the draft existed,
//     and it proceeds with absorb false, changing nothing. A session that is installed but cannot
//     absorb this request - parked, awaiting a reset after a failed forward, weights not loaded,
//     taps off, or a ring whose committed end is not cur_pos() - refuses here, with one line naming
//     the cause. Treating that case as capture-only is what would let a request return a normal
//     answer while the draft state it was configured for was never produced.
//   - operator(), asked per slice, absorbs the slice's taps when absorb is true. A failure inside a
//     slice stops the prompt, because the seam treats a false answer as the end of the drive.
//
// The decision is made once, when the hook is built, and never re-made per slice: the ring advances
// as slices absorb, so only the first slice could be tested against a stale position.
//
// The call is type-erased because the callers that place it are templates over their engine: the HTTP
// image helper is exercised on the host with a fake engine that has no draft session at all, so the
// factory below has a no-op overload for every other engine type and this struct never has to name
// NcEngine's private draft state.
struct NcDflash2PrefillHook {
    void* engine = nullptr;
    bool (*absorb_slice)(void* engine, int start, int rows, int prompt_end, std::string& err) = nullptr;
    bool absorb = false;
    Dflash2PromptAbsorbState state = Dflash2PromptAbsorbState::NoSession;
    std::string why;

    // Refuses a present-but-unready session with the classified cause, and lets the two benign
    // answers through: no session at all, and a session ready to absorb right here.
    bool ready(std::string& err) const {
        if (dflash2_prompt_absorb_state_benign(state)) return true;
        err = why.empty() ? std::string("draft prompt absorb is unavailable: ") +
                                dflash2_prompt_absorb_state_name(state)
                          : why;
        return false;
    }

    bool operator()(const NcPrefillSlice& slice, std::string& err) const {
        if (!absorb) return true;
        if (absorb_slice == nullptr) {
            err = "prompt absorb: the hook has no absorb call";
            return false;
        }
        return absorb_slice(engine, slice.start, slice.rows, slice.prompt_end, err);
    }
};

inline bool nc_dflash2_prefill_absorb_call(void* engine, int start, int rows, int prompt_end,
                                           std::string& err) {
    return static_cast<NcEngine*>(engine)->dflash2_absorb_prefill_slice(start, rows, prompt_end, err);
}

inline NcDflash2PrefillHook nc_dflash2_prefill_hook(NcEngine& eng) {
    NcDflash2PrefillHook hook;
    hook.engine = &eng;
    hook.absorb_slice = &nc_dflash2_prefill_absorb_call;
    hook.state = eng.dflash2_prompt_absorb_state(hook.why);
    hook.absorb = hook.state == Dflash2PromptAbsorbState::Ready;
    return hook;
}

// Any engine without a draft session: capture-only, so the hook accepts every slice and the
// prefill seam behaves exactly as it does without a hook.
template <typename EngineT>
inline NcDflash2PrefillHook nc_dflash2_prefill_hook(EngineT&) {
    return NcDflash2PrefillHook{};
}

// Find the deepest turn boundary (EOS or [/INST]) strictly between `reused` and `prompt_len - 1`
// so multi-turn chats reuse the KV+GDP prefix when trailing tokens follow [/INST] (e.g. [THINK][/THINK]
// for reasoning_effort=none) or when history omits previous [THINK]...[/THINK] blocks.
inline int nc_prefix_split_pos(const int* ids, int prompt_len, int reused, int id_eos, int id_inst_end) {
    if (!ids || prompt_len < 3) return 0;
    for (int i = prompt_len - 2; i > reused; --i) {
        const int tok = ids[i];
        if (tok == id_inst_end || tok == id_eos) return i + 1;
    }
    return 0;
}

// Assign top VRAM + Peer VRAM expert slots from a priority-ordered expert list `ordered`.
// When `interleave_peer` is true (expert-profile hot-sorted order on 2-GPU Peer-Direct),
// alternate 1:1 between GPU 0 and Peer GPU 1 while both have free slots, then fill remaining
// slots on whichever GPU has more capacity. This balances parallel MoE prefill compute ~50/50
// across both GPUs while keeping hottest experts at low slot indices (coldest at tail for
// --elastic VMM shrinking).
inline void nc_assign_vram_peer_slots(const std::vector<int>& ordered,
                                      int vram_slots,
                                      int peer_vram_slots,
                                      bool interleave_peer,
                                      std::vector<int>& expert_to_slot,
                                      std::vector<int>& slot_to_expert,
                                      std::vector<uint64_t>& slot_last_use,
                                      std::vector<int>& peer_expert_to_slot,
                                      std::vector<int>& peer_slot_to_expert,
                                      std::vector<bool>& in_vram,
                                      std::vector<bool>& in_peer) {
    if (interleave_peer && vram_slots > 0 && peer_vram_slots > 0) {
        int gs = 0, ps = 0;
        const int tot = vram_slots + peer_vram_slots;
        for (int idx = 0; idx < tot; ++idx) {
            const int e = ordered[(size_t)idx];
            const bool to_gpu0 = (ps >= peer_vram_slots) || (gs < vram_slots && (idx & 1) == 0);
            if (to_gpu0) {
                in_vram[(size_t)e] = true;
                expert_to_slot[(size_t)e] = gs;
                slot_to_expert[(size_t)gs] = e;
                slot_last_use[(size_t)gs] = 1;
                gs++;
            } else {
                in_peer[(size_t)e] = true;
                peer_expert_to_slot[(size_t)e] = ps;
                peer_slot_to_expert[(size_t)ps] = e;
                ps++;
            }
        }
    } else {
        for (int s = 0; s < vram_slots; ++s) {
            const int e = ordered[(size_t)s];
            in_vram[(size_t)e] = true;
            expert_to_slot[(size_t)e] = s;
            slot_to_expert[(size_t)s] = e;
            slot_last_use[(size_t)s] = 1;
        }
        for (int s = 0; s < peer_vram_slots; ++s) {
            const int e = ordered[(size_t)(vram_slots + s)];
            in_peer[(size_t)e] = true;
            peer_expert_to_slot[(size_t)e] = s;
            peer_slot_to_expert[(size_t)s] = e;
        }
    }
}

// Decode a `--serve` `image=` path value (`%20` -> space, `%25` -> `%`, single-pass inverse of encode_path).
inline std::string nc_decode_serve_path(const std::string& in) {
    std::string out;
    out.reserve(in.size());
    for (size_t i = 0; i < in.size(); ++i) {
        if (in[i] == '%' && i + 2 < in.size()) {
            if (in[i + 1] == '2' && in[i + 2] == '0') {
                out.push_back(' ');
                i += 2;
                continue;
            }
            if (in[i + 1] == '2' && in[i + 2] == '5') {
                out.push_back('%');
                i += 2;
                continue;
            }
        }
        out.push_back(in[i]);
    }
    return out;
}

}  // namespace strata::nemochonk
