// engine/src/nemochonk/nc_dflash2_selector_device.cuh
//
// Bounded CUDA/HIP composition launcher for the standalone, full-vocabulary
// linear DFlash2 selector: Top-32 part -> Top-32 join -> greedy bilinear walk.
//
// The three kernels already live in nc_dflash2_draft_device.cu/.cuh
// (k_nc_dflash2_draft_topk32_part, ..._join, ..._walk behind the documented
// nc_dflash2_draft_topk32_part_bf16 / nc_dflash2_draft_topk32_join_f32 /
// nc_dflash2_draft_walk_bf16 launchers). This wrapper adds no kernel and repeats
// no arithmetic; it validates with dflash2_selector_launch_args()
// (nc_dflash2_selector_launch.hpp) and then requests exactly the three pinned
// dispatches on one stream, in the pinned order and with the pinned geometry:
//
//   part: logits BF16 [15, 262144] -> pvals F32 / pids u32 [15, 128, 32]
//         lut = nullptr, has_lut = false (full-vocabulary head only)
//   join: pvals/pids -> tvals F32 / tids u32 [15, 32]
//   walk: tvals/tids + hid BF16 [15, 256] + predecessor/successor codebooks
//         BF16 [262144, 256] -> seq u32 [16] (in place) and probs F32 [15]
//         with slots 15, rank 256, top_k 32, vocab 262144, softcap from
//         cfg.final_logit_softcapping and inv_t passed through.
//
// Validation before the first launch request covers published config geometry,
// the caller's full-vocabulary buffer plan entries (category, ownership, byte
// size, access alignment), the two codebooks' weight-plan shape and manifest
// placement inside the passed slab, presence/alignment/declared-capacity/overflow
// for every buffer, pairwise disjoint accessed ranges, seq in-place extents and
// the kernel grid limits. See nc_dflash2_selector_launch.hpp for the full list,
// for the caller-owned facts it cannot check (device visibility, allocator slack,
// other tensors in the same allocation/slab, the validity of the logits and hid
// producers) and for the mapped-memory/stream/poison contract.
//
// Shortlist and tree are explicitly unsupported here: no LUT is accepted
// (has_lut is always false) and buildDf2TreeWalk is not implemented anywhere in
// this engine. Only the pinned published single-GPU linear mode is composable.
//
// Launch contract (matches the engine's asynchronous launch style):
//   - A true return means validation passed and all three launch requests were
//     issued on the given stream, nothing more. The launcher does not
//     synchronize, poll, allocate, bind weights, or call
//     cudaGetLastError()/hipGetLastError(); it cannot report whether any launch
//     was accepted or later failed. The caller checks the stream error at its
//     stream boundary.
//   - A false return happens only before the first launch request; no buffer has
//     been touched and no dispatch was issued. A rejected call leaves the output
//     argument set untouched.
//   - Ordering between part, join and walk relies solely on the single stream.
//     A null stream means the default stream for all three, as in the other draft
//     launchers.
//
// Mapped-memory contract: seq and probs are the pinned host-mapped selector
// buffers. The caller stages seq[0] (the pending token) and flushes that mapped
// range before this call, waits for the stream before reading seq[1..15] or
// probs, then invalidates the mapped ranges. Pinned decode does exactly that
// (flushMapped(seq, 0, 4) before the block; waitIdle then
// invalidateMapped(seq, 0, 16*4) and invalidateMapped(probs, 0, 15*4) after it).
// Device-local seq/probs need a completed copy-back instead.
//
// Poisoning: after a stream error nothing may be trusted. part may have written
// only some chunks, join may have read partially written pvals/pids, walk may
// have written only some seq/probs elements; there is no rollback and no
// atomicity across the dispatches. Every selector output, and any target state
// derived from it, must be discarded and rebuilt.
//
// Numerical parity: none is claimed. Pinned OpExp/OpFMax/OpTanh live in the
// missing spv.zig, and these launches inherit nemochonk_core's fast-math/FTZ
// flags, so expf/tanhf/fmaxf and denormal flushing can differ from the pinned
// SPIR-V and from the host reference in nc_dflash2_draft.hpp. The host reference
// stays the validation oracle for a permitted GPU run.
#pragma once

#include "strata/nemochonk/nc_dflash2_selector_launch.hpp"

#include "nc_dflash2_draft_device.cuh"

#include <cuda_runtime.h>

#include <cstdint>
#include <string>

namespace strata::nemochonk {

bool nc_dflash2_selector_linear_bf16(
    const __nv_bfloat16* logits,
    uint64_t logits_bytes,
    float* pvals,
    uint64_t pvals_bytes,
    uint32_t* pids,
    uint64_t pids_bytes,
    float* tvals,
    uint64_t tvals_bytes,
    uint32_t* tids,
    uint64_t tids_bytes,
    const __nv_bfloat16* hid,
    uint64_t hid_bytes,
    const __nv_bfloat16* predecessor_codebook,
    const __nv_bfloat16* successor_codebook,
    const void* weight_slab,
    uint64_t weight_slab_bytes,
    uint32_t* seq,
    uint64_t seq_bytes,
    float* probs,
    uint64_t probs_bytes,
    const Dflash2Config& cfg,
    const Dflash2BufferPlan& plan,
    float inv_t,
    cudaStream_t stream,
    std::string* err = nullptr);

} // namespace strata::nemochonk
