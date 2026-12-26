// engine/src/nemochonk/nc_dflash2_selector_device.cu
// CUDA/HIP full-vocabulary linear selector composition (part -> join -> walk).
// Compiled into nemochonk_core; not called by the engine runtime, owning no
// allocation. It validates with the approved host adapter and then issues the
// three existing selector launchers. See nc_dflash2_selector_device.cuh.
#include "nc_dflash2_selector_device.cuh"

#include <cstddef>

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
    std::string* err) {
    Dflash2SelectorCodebookActuals codebooks;
    codebooks.slab = weight_slab;
    codebooks.slab_bytes = weight_slab_bytes;
    codebooks.predecessor = predecessor_codebook;
    codebooks.successor = successor_codebook;

    Dflash2SelectorBufferActuals buffers;
    buffers.logits = logits;
    buffers.logits_bytes = logits_bytes;
    buffers.pvals = pvals;
    buffers.pvals_bytes = pvals_bytes;
    buffers.pids = pids;
    buffers.pids_bytes = pids_bytes;
    buffers.tvals = tvals;
    buffers.tvals_bytes = tvals_bytes;
    buffers.tids = tids;
    buffers.tids_bytes = tids_bytes;
    buffers.hid = hid;
    buffers.hid_bytes = hid_bytes;
    buffers.seq = seq;
    buffers.seq_bytes = seq_bytes;
    buffers.probs = probs;
    buffers.probs_bytes = probs_bytes;

    Dflash2SelectorLaunchArgs args;
    std::string validation_err;
    if (!dflash2_selector_launch_args(cfg, plan, codebooks, buffers, inv_t, args,
                                      validation_err)) {
        if (err) *err = validation_err;
        return false;
    }

    // Every launch argument below comes from the validated set, never from the raw
    // inputs, so what runs is exactly what was checked. The three inner launchers
    // repeat their own geometry checks; those can no longer fail here because the
    // adapter's predicates are a superset of theirs, and a failure still surfaces before
    // the next dispatch is requested.
    const __nv_bfloat16* part_logits = reinterpret_cast<const __nv_bfloat16*>(args.logits);
    float* part_pvals = reinterpret_cast<float*>(args.pvals);
    uint32_t* part_pids = reinterpret_cast<uint32_t*>(args.pids);
    float* join_tvals = reinterpret_cast<float*>(args.tvals);
    uint32_t* join_tids = reinterpret_cast<uint32_t*>(args.tids);
    const __nv_bfloat16* walk_hid = reinterpret_cast<const __nv_bfloat16*>(args.hid);
    const __nv_bfloat16* pred = reinterpret_cast<const __nv_bfloat16*>(args.predecessor);
    const __nv_bfloat16* succ = reinterpret_cast<const __nv_bfloat16*>(args.successor);
    uint32_t* walk_seq = reinterpret_cast<uint32_t*>(args.seq);
    float* walk_probs = reinterpret_cast<float*>(args.probs);

    if (!nc_dflash2_draft_topk32_part_bf16(part_logits, nullptr, part_pvals, part_pids,
                                           args.slots, args.vocab, args.top_k, args.chunks,
                                           false, stream)) {
        if (err) *err = "selector launch: topk32_part rejected the validated arguments";
        return false;
    }
    if (!nc_dflash2_draft_topk32_join_f32(part_pvals, part_pids, join_tvals, join_tids,
                                          args.slots, args.top_k, args.chunks, stream)) {
        if (err) *err = "selector launch: topk32_join rejected the validated arguments";
        return false;
    }
    if (!nc_dflash2_draft_walk_bf16(join_tvals, join_tids, walk_hid, pred, succ, walk_seq,
                                    walk_probs, args.slots, args.rank, args.top_k, args.vocab,
                                    args.softcap, args.inv_t, stream)) {
        if (err) *err = "selector launch: walk rejected the validated arguments";
        return false;
    }
    return true;
}

} // namespace strata::nemochonk
