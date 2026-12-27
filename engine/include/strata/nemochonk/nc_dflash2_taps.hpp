// engine/include/strata/nemochonk/nc_dflash2_taps.hpp
//
// Host-only (CUDA-free) contract for the in-memory DFlash2 block_readout taps
// captured from the NemoChonk-Nano-95B-A7B target stack.
//
// A tap is the normalized read of a target layer's output. Matching the pinned
// TensorFold model (nemochonk_model.zig / nemochonk_dflash2_config.zig), the
// target layer ids are {0, 10, 19, 29, 39}:
//   target layer 0  <- block 1  attention normalized read (d_normed)
//   target layer 10 <- block 11 attention normalized read
//   target layer 19 <- block 20 attention normalized read
//   target layer 29 <- block 30 attention normalized read
//   target layer 39 <- final/head norm after block 39 (d_final_h)
// No tap is read from block 0.
//
// Capture contract (fail-closed):
//   - Capture is off by default. When off nothing is allocated or copied.
//   - Enabling it requires peer_device < 0, the 40-block, hidden=3072 target
//     stack, and either one GPU or (opt-in, --dflash2-multi-gpu) two: with two the
//     ring is allocated once on the head GPU (gpu_ids.back()) and the non-head card's
//     captures are copied into it. Load fails closed otherwise.
//   - Only direct forward calls (forward_tokens, forward_and_sample,
//     forward_embeddings_bf16) with 1 <= T <= max_chunk() are supported.
//     Calls with T <= 0 or T > max_chunk() fail closed before state mutation
//     while capture is enabled (disabled T <= 0 keeps the existing no-op); the
//     caller must split work into per-chunk calls (caller chunking only).
//     step_mtp_* is rejected before side effects. The engine has no per-chunk
//     callback and no prompt-level tap retention.
//   - On success of such a direct forward, rows 0..T-1 hold the taps for the
//     absolute token positions cur_pos()-T .. cur_pos()-1 (cur_pos() read after
//     the call returns) and the head GPU's (gpu_ids.back()) compute stream has been
//     synchronized. On one card the two are the same.
//   - Contents are stale after reset_state(), reuse_prefix(), any failure, or
//     another forward. Consume the rows immediately after the successful forward
//     and before the next forward call; rows beyond the last T may be stale.
//   - Scope of that rule for a verify pass: it is bounded by the next
//     forward, not by line-of-code adjacency. A GDP verify rollback may run between
//     the forward and the caller's use of the rows; it rewinds live conv/ssm state
//     and never touches this ring (see the ordering note below), so the rows are
//     still the ones the forward wrote. Nothing else may run in that gap.
//
// Ring capacity is max_chunk() rows: [max_chunk][tap_count][hidden] bf16,
// row-major. Slot s holds the tap for nc_dflash2_tap_targets[s]:
//   element offset of (row, slot, col) =
//       ((row * nc_dflash2_tap_count) + slot) * nc_dflash2_tap_hidden_size + col
//
// Committed tap prefix and failure invalidation: FORWARD-LOOKING CONTRACT, NOT
// IMPLEMENTED. Nothing in this header, and nothing in the engine today, tracks a
// committed TAP prefix, a rejected tail or a per-window tap generation. The rows below
// state what a future commit would have to make true; no code in this tree does it
// and no test can observe it yet.
//
// "Prefix" here means leading rows of ONE capture, and never a KV, DSA or MTP-cache
// prefix: reuse_prefix() reuses a saved KV+GDP checkpoint (nc_engine.cu:4413), these
// rows are a separate [max_chunk][tap_count][hidden] allocation, and no tap row can
// stand in for a cache entry or the other way round. The freshness list above names
// reuse_prefix() because it invalidates the rows, not because it consumes them.
//   - A committed prefix would be ring rows [0, committed_rows) of one successful
//     forward, at absolute positions [base_pos, base_pos + committed_rows). Row r is
//     the read of base_pos + r and predicts the token at base_pos + r + 1, so the
//     prefix would be the re-verified base row plus the accepted draft rows, never
//     the predicted next token.
//   - Rows >= committed_rows would be the rejected tail: not committed, and left
//     stale by the next forward.
//   - Order against the GDP rollback. The forward writes all Vlen rows of this ring
//     and all Vlen rows of the GDP *_hist arrays; the rollback that follows the
//     caller's compare rewinds only the live GDP conv/ssm state from the *_hist slot
//     at the accepted index (kernel k_rollback_copy, nc_kernels.cu:5104-5116, launched
//     by nc_rollback_copy at 5119-5124; it writes the live buffers, never this ring).
//     So a capture is complete before the rollback and unchanged by it, and the
//     agreement a future commit would have to assert is: the live state after the
//     rollback is the state at the last committed row, so rows
//     [0, committed_rows) describe the history the engine actually continued from and
//     the tail describes positions it discarded. Nothing re-reads the ring as state
//     either side of the rollback today.
//   - Any failure - a failed forward, a failed caller compare or a failed commit -
//     would invalidate the whole capture of that pass. A prefix would never be
//     committed from a pass that failed anywhere, and no partial prefix would
//     survive one.
//   - No TAP prefix tracker exists to clear, so this contract does not say
//     reset_state() clears one. A KV prefix tracker does exist and is a different
//     thing: impl_->prefix_kv (NcPrefixKvTracker, kv_tokens and mtp_kv_tokens,
//     nc_engine.hpp:124-131, used by reuse_prefix() at nc_engine.cu:4413) holds cache
//     token ids for prefix reuse. It never holds a tap row and this contract neither
//     reads nor extends it, so it is not the tracker this paragraph is missing.
//     reset_state() only makes the captured rows stale, as the freshness rule above
//     already states; treating this paragraph as a tracker that a reset sweeps would
//     invent state that does not exist.

// These constants are pinned here (not included from the drafter config loader,
// whose JSON parser does not compile under the HIP clang compatibility path).
// test_dflash2_taps.cpp asserts they equal the published config constants in
// strata/nemochonk/nc_dflash2_config.hpp.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace strata::nemochonk {

inline constexpr int nc_dflash2_tap_count = 5;
inline constexpr int nc_dflash2_tap_hidden_size = 3072;
inline constexpr int nc_dflash2_tap_target_layers = 40;
inline constexpr int nc_dflash2_tap_targets[nc_dflash2_tap_count] = {0, 10, 19, 29, 39};

inline constexpr int nc_dflash2_tap_row_elems() {
    return nc_dflash2_tap_count * nc_dflash2_tap_hidden_size;
}

inline constexpr size_t nc_dflash2_tap_row_bytes() {
    return (size_t)nc_dflash2_tap_row_elems() * sizeof(uint16_t);
}

inline constexpr size_t nc_dflash2_tap_offset(int row, int slot, int col) {
    return ((size_t)row * (size_t)nc_dflash2_tap_count + (size_t)slot) *
               (size_t)nc_dflash2_tap_hidden_size +
           (size_t)col;
}

// Slot whose value is the attention normalized read of "block", or -1.
// The final target layer is captured from the head norm, not from a block read.
inline constexpr int nc_dflash2_tap_slot_for_block(int block) {
    for (int s = 0; s < nc_dflash2_tap_count; ++s) {
        const int layer = nc_dflash2_tap_targets[s];
        if (layer < nc_dflash2_tap_target_layers - 1 && layer + 1 == block) return s;
    }
    return -1;
}

// Slot captured from the final head norm after the last block, or -1.
inline constexpr int nc_dflash2_tap_slot_for_final_norm(int last_block) {
    if (last_block != nc_dflash2_tap_target_layers - 1) return -1;
    for (int s = 0; s < nc_dflash2_tap_count; ++s) {
        if (nc_dflash2_tap_targets[s] == last_block) return s;
    }
    return -1;
}

// Fail-closed gate for enabling capture: the tap list pins a 40-block, 3072-wide
// target stack.
inline bool nc_dflash2_tap_geometry_ok(int num_blocks, int hidden, std::string& err) {
    if (hidden != nc_dflash2_tap_hidden_size) {
        err = "DFlash2 tap capture requires hidden=" + std::to_string(nc_dflash2_tap_hidden_size) +
              " (target has " + std::to_string(hidden) + ")";
        return false;
    }
    if (num_blocks != nc_dflash2_tap_target_layers) {
        err = "DFlash2 tap capture requires " + std::to_string(nc_dflash2_tap_target_layers) +
              " target blocks (target has " + std::to_string(num_blocks) + ")";
        return false;
    }
    return true;
}

// Load-time device fail-closed gate: one GPU, or two with allow_multi_gpu, never a peer expert
// device. Default false keeps the flag-off answers unchanged. The ring lives on gpu_ids.back(),
// which is what makes a second compute card acceptable.
inline bool nc_dflash2_tap_load_device_ok(bool capture_enabled, int n_gpus, int peer_device,
                                          std::string& err, bool allow_multi_gpu = false) {
    if (!capture_enabled) return true;
    if (n_gpus < 1 || (!allow_multi_gpu && n_gpus != 1) || (allow_multi_gpu && n_gpus > 2)) {
        err = allow_multi_gpu
                  ? "DFlash2 tap capture supports at most 2 GPUs (got " + std::to_string(n_gpus) + ")"
                  : "DFlash2 tap capture supports a single GPU (got " + std::to_string(n_gpus) + ")";
        return false;
    }
    if (peer_device >= 0) {
        err = "DFlash2 tap capture conflicts with peer_device=" + std::to_string(peer_device) +
              (allow_multi_gpu ? " (no peer expert device)" : " (single-GPU only)");
        return false;
    }
    return true;
}

// Load-time fail-closed gate: device choice plus pinned 40-block hidden=3072 geometry.
// Engine evaluates it after parsed config, host setup, cudaGetDeviceCount and validated gpu_ids;
// before GPU device setup (cudaSetDevice/props/streams/cublas) and device allocations.
inline bool nc_dflash2_tap_load_opts_ok(bool capture_enabled, int n_gpus, int peer_device,
                                        int num_blocks, int hidden, std::string& err,
                                        bool allow_multi_gpu = false) {
    if (!capture_enabled) return true;
    if (!nc_dflash2_tap_load_device_ok(capture_enabled, n_gpus, peer_device, err, allow_multi_gpu))
        return false;
    return nc_dflash2_tap_geometry_ok(num_blocks, hidden, err);
}

// Forward-time fail-closed gate: exactly one chunk per call (1 <= T <= max_chunk);
// disabled capture leaves existing T <= 0 no-op behavior intact. Caller does chunking.
inline bool nc_dflash2_tap_forward_request_ok(bool capture_enabled, int T, int max_chunk,
                                              std::string& err) {
    if (!capture_enabled) return true;
    if (max_chunk < 1) {
        err = "DFlash2 tap capture requires max_chunk >= 1";
        return false;
    }
    if (T <= 0) {
        err = "DFlash2 tap capture: forward T=" + std::to_string(T) +
              " requires 1 <= T <= max_chunk=" + std::to_string(max_chunk);
        return false;
    }
    if (T > max_chunk) {
        err = "DFlash2 tap capture: forward T=" + std::to_string(T) +
              " exceeds max_chunk=" + std::to_string(max_chunk) +
              "; split work into per-chunk forwards (caller chunking only)";
        return false;
    }
    return true;
}

// step_mtp_* runs internal forwards and can roll back cur_pos(), so it is rejected
// while capture is enabled.
inline bool nc_dflash2_tap_step_mtp_ok(bool capture_enabled, std::string& err) {
    if (!capture_enabled) return true;
    err = "DFlash2 tap capture is not supported through step_mtp_*; call forward_tokens/"
          "forward_and_sample/forward_embeddings_bf16 directly with T <= max_chunk";
    return false;
}

}  // namespace strata::nemochonk
