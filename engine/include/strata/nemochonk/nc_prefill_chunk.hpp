// engine/include/strata/nemochonk/nc_prefill_chunk.hpp - CUDA-free caller-side prefill chunking.
//
// Why this exists: with DFlash2 tap capture on, one forward must be exactly one chunk
// (nc_dflash2_tap_forward_request_ok rejects T <= 0 and T > max_chunk()), and the tap ring is
// overwritten by the next forward. A caller that wants the taps of a whole prompt therefore has to
// chunk the prompt itself and read the ring after every slice. This header is that one seam and it
// reproduces the engine's own chunk loop (NcEngine::forward_input_impl) call for call.
//
// One call drives one request segment. A request made of several segments (text around image
// embeddings, or text before and after them) drives one segment per call and passes the same
// caller-computed absolute prompt_end every time, so every hook knows where the whole request ends,
// not just the segment.
//
// prompt_end contract, in full:
//   - It is an absolute token position, exclusive, counted like cur_pos(). Its value is the end of
//     the whole request, so it may lie past this segment's own end (segments that follow it).
//   - Capture on (eng.dflash2_taps_enabled() true) and n > 0: prompt_end is validated before the
//     first forward and must satisfy cur_pos() + n <= prompt_end <= max_ctx(); the value is reported
//     unchanged to every hook. An invalid value fails closed before any state mutation.
//   - Capture off: prompt_end is ignored. No value is inspected, rejected or reported, and no hook
//     runs, so this parameter cannot change the non-capturing path.
//
// Behaviour:
//   - Capture off: exactly one engine call with T = n and the caller's logits/sample request. The
//     engine keeps its own T <= 0 no-op and its own context overflow text.
//   - Capture on, n > 0: prompt_end is validated as above, then max_ctx() is checked against this
//     segment (cur_pos() + n), so a segment that cannot fit fails with the engine's context overflow
//     text and no state mutation. max_chunk() < 1 or n <= max_chunk() then means exactly one engine
//     call, whose own fail-closed gate decides (max_chunk < 1 is refused there). n > max_chunk()
//     means min(n - off, max_chunk()) rows in order, exactly like the engine's internal loop.
//   - Capture on, n <= 0: the engine call happens unchanged so its own gate produces the error; no
//     prompt_end validation and no hook.
//   - Only the last slice asks for logits, for the greedy id or for sampling. The sampling seed is
//     passed to that one call. The result equals one forward_and_sample() over the whole n with the
//     same seed and the same temp/top_p/min_p/top_k: both runs end on the same final logits, and the
//     engine draws from the seed alone, so the number of forwards does not enter the draw. The draw
//     itself differs by path. With top_p >= 1 and top_k <= 0 the engine samples on the GPU from
//     seeded Gumbel noise (nc_sample_gumbel_f32); otherwise it filters candidates on the host and
//     draws with std::mt19937_64 rebuilt from the seed. Either path, same seed, same token. The
//     equivalence is specific to forward_and_sample: a caller that samples on the host from logits
//     (the CLI does) must keep its own sampler and feed it the last slice's logits exactly as it
//     does today.
//   - Embedding slices start at emb + off * dim, so dim must be the engine's config().dim.
//   - The optional hook runs after every successful forward while capture is enabled and before the
//     next forward, with the slice's absolute start (cur_pos() - rows, the positions its taps belong
//     to), its rows and the caller's prompt_end unchanged. It answers bool and may set err. false
//     stops the drive before the next slice, with the hook's own text or the seam's slice-naming
//     text (nc_prefill_hook_failed) when it named none. That is the point of the bool: a consumer
//     that could not record a slice's taps must end the prompt, because the next forward overwrites
//     the tap ring and the unrecorded slice could never be recovered.
//   - A failed forward stops the drive and returns false with the engine's err: no retry with another
//     chunk size, no partial prompt reported as success. Slices before the failure keep their state.
//   - A hook may also answer a readiness question, asked at each segment's entry while capture is
//     enabled and the segment has rows, before the first forward. A hook that has one and refuses
//     stops the drive with its own text and nothing is forwarded: a consumer that is present but
//     cannot record this run must not be driven as if it were absent, because the run would
//     silently produce no state at all. It is asked at the segment entry and never per slice: what
//     it reports is a property of the run's starting point, and the slices after the first move that
//     point on. A multi-segment request therefore asks once per segment, and a consumer whose answer
//     is computed once (as NcDflash2PrefillHook's is, from the engine, when the hook is built)
//     simply returns the same answer again - the repeat cannot disagree with itself, and a segment
//     starting over a state an earlier one changed is still refused.
//
// A caller routes a capture-enabled run through this seam and keeps its own chunk loop otherwise.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace strata::nemochonk {

// One forwarded slice, as handed to the optional hook. index counts slices within this call (each
// segment restarts at 0); start and rows are the absolute token positions the engine's tap ring rows
// 0..rows-1 belong to; prompt_end is the caller's absolute end of the whole request, which may lie
// past this segment.
struct NcPrefillSlice {
    int index = 0;
    int start = 0;
    int rows = 0;
    int prompt_end = 0;
};

// Sampling parameters for nc_prefill_sample_chunked. seed is drawn once by the caller and reaches
// exactly one forward_and_sample call, the last slice.
struct NcPrefillSample {
    float temp = 0.0f;
    float top_p = 1.0f;
    float min_p = 0.0f;
    int top_k = 0;
    uint64_t seed = 0;
};

// The default hook: accepts every slice, so a capture-only caller that only wants the chunking
// drives with this and err stays untouched.
struct NcPrefillNoHook {
    bool operator()(const NcPrefillSlice&, std::string&) const { return true; }
};

// Same wording as NcEngine::forward_input_impl, so a caller sees one text either way.
inline std::string nc_prefill_context_overflow(int pos, int n, int max_ctx) {
    return "context overflow: pos=" + std::to_string(pos) + " + T=" + std::to_string(n) +
           " > max_ctx=" + std::to_string(max_ctx);
}

inline std::string nc_prefill_prompt_end_before_segment(int prompt_end, int segment_end) {
    return "prefill chunking: prompt_end=" + std::to_string(prompt_end) +
           " is before the segment end=" + std::to_string(segment_end);
}

inline std::string nc_prefill_prompt_end_over_ctx(int prompt_end, int max_ctx) {
    return "prefill chunking: prompt_end=" + std::to_string(prompt_end) +
           " exceeds max_ctx=" + std::to_string(max_ctx);
}

// Reported when a hook refuses a slice without naming a reason; the text always says which slice,
// because that is the only fact the seam owns about the refusal.
inline std::string nc_prefill_hook_failed(const NcPrefillSlice& slice) {
    return "prefill chunking: the slice hook refused slice " + std::to_string(slice.index) +
           " (start=" + std::to_string(slice.start) + ", rows=" + std::to_string(slice.rows) +
           ") without a reason";
}

namespace nc_prefill_detail {

// Optional-hook readiness probe. A hook that offers ready(err) is asked whether the run may start;
// one that does not is a plain per-slice consumer and always may. Overload resolution picks the
// first form only when the member exists and takes one string.
template <typename Hook>
auto nc_prefill_ready_probe(Hook& hook, std::string& err, int)
    -> decltype(hook.ready(err), bool()) {
    return hook.ready(err);
}

template <typename Hook>
bool nc_prefill_ready_probe(Hook&, std::string&, long) {
    return true;
}

template <typename Hook>
bool nc_prefill_ready(Hook& hook, std::string& err) {
    return nc_prefill_ready_probe(hook, err, 0);
}

// Runs the hook for one slice. The hook writes into a local string, so a refusal that names no
// reason cannot inherit an err left over from an earlier call, and the text the caller sees is
// either the hook's own or the seam's slice-naming fallback.
template <typename Hook>
bool nc_prefill_run_hook(Hook& hook, const NcPrefillSlice& slice, std::string& err) {
    std::string hook_err;
    if (hook(slice, hook_err)) return true;
    err = hook_err.empty() ? nc_prefill_hook_failed(slice) : hook_err;
    return false;
}

// Shared drive behind the three entry points. fwd(off, rows, last) performs one engine call and
// returns its bool; the engine sets err on failure. The hook answers bool and may write err: false
// stops the drive before the next slice, and the text it wrote (or the seam's slice-naming text when
// it wrote none) is what the caller sees.
template <typename Engine, typename SliceFn, typename Hook>
bool nc_prefill_drive(Engine& eng, int n, int prompt_end, bool capture, SliceFn&& fwd, Hook& hook,
                      std::string& err) {
    const int entry_pos = eng.cur_pos();
    const int max_chunk = eng.max_chunk();
    if (capture && n > 0) {
        const int max_ctx = eng.max_ctx();
        const int64_t segment_end = (int64_t)entry_pos + (int64_t)n;
        if (segment_end > (int64_t)max_ctx) {
            err = nc_prefill_context_overflow(entry_pos, n, max_ctx);
            return false;
        }
        if ((int64_t)prompt_end < segment_end) {
            err = nc_prefill_prompt_end_before_segment(prompt_end, (int)segment_end);
            return false;
        }
        if ((int64_t)prompt_end > (int64_t)max_ctx) {
            err = nc_prefill_prompt_end_over_ctx(prompt_end, max_ctx);
            return false;
        }
        // Asked last, so a malformed request keeps naming the argument that is wrong. Nothing has
        // been forwarded yet: a refusal here leaves the engine exactly as the caller found it.
        if (!nc_prefill_ready(hook, err)) return false;
    }
    const bool chunked = capture && max_chunk >= 1 && n > max_chunk;
    if (!chunked) {
        if (!fwd(0, n, true)) return false;
        if (capture && n > 0) {
            const NcPrefillSlice slice{0, eng.cur_pos() - n, n, prompt_end};
            if (!nc_prefill_run_hook(hook, slice, err)) return false;
        }
        return true;
    }
    int off = 0;
    int index = 0;
    while (off < n) {
        const int rows = (n - off < max_chunk) ? n - off : max_chunk;
        if (!fwd(off, rows, off + rows == n)) return false;
        const NcPrefillSlice slice{index, eng.cur_pos() - rows, rows, prompt_end};
        if (!nc_prefill_run_hook(hook, slice, err)) return false;
        off += rows;
        ++index;
    }
    return true;
}

}  // namespace nc_prefill_detail

// Token segment. prompt_end is the caller's absolute end of the whole request.
template <typename Engine, typename Hook = NcPrefillNoHook>
bool nc_prefill_tokens_chunked(Engine& eng, const int* token_ids, int n, int prompt_end,
                               bool need_full_logits, std::vector<float>* out_last_logits,
                               int* out_greedy_id, std::string& err,
                               Hook hook = NcPrefillNoHook{}) {
    const bool capture = eng.dflash2_taps_enabled();
    return nc_prefill_detail::nc_prefill_drive(
        eng, n, prompt_end, capture,
        [&](int off, int rows, bool last) {
            return eng.forward_tokens(token_ids ? token_ids + off : nullptr, rows,
                                      last && need_full_logits,
                                      last ? out_last_logits : nullptr,
                                      last ? out_greedy_id : nullptr, err);
        },
        hook, err);
}

// Token segment that samples once, on the last slice, from the caller's seed.
template <typename Engine, typename Hook = NcPrefillNoHook>
bool nc_prefill_sample_chunked(Engine& eng, const int* token_ids, int n, int prompt_end,
                               const NcPrefillSample& sp, int* out_id, std::string& err,
                               Hook hook = NcPrefillNoHook{}) {
    const bool capture = eng.dflash2_taps_enabled();
    return nc_prefill_detail::nc_prefill_drive(
        eng, n, prompt_end, capture,
        [&](int off, int rows, bool last) {
            const int* slice = token_ids ? token_ids + off : nullptr;
            if (last)
                return eng.forward_and_sample(slice, rows, sp.temp, sp.top_p, sp.min_p, sp.top_k,
                                              sp.seed, out_id, err);
            return eng.forward_tokens(slice, rows, false, nullptr, nullptr, err);
        },
        hook, err);
}

// Pre-projected embedding segment. dim must be the engine's config().dim; a chunked run refuses a
// non-positive dim before the first forward, because the slice offsets would overlap.
template <typename Engine, typename Hook = NcPrefillNoHook>
bool nc_prefill_embeddings_chunked(Engine& eng, const uint16_t* emb_bf16, int n, int dim,
                                   int prompt_end, bool need_full_logits,
                                   std::vector<float>* out_last_logits, int* out_greedy_id,
                                   std::string& err, Hook hook = NcPrefillNoHook{}) {
    const bool capture = eng.dflash2_taps_enabled();
    if (capture && n > eng.max_chunk() && eng.max_chunk() >= 1 && dim < 1) {
        err = "prefill chunking: embedding dim=" + std::to_string(dim) + " must be positive";
        return false;
    }
    return nc_prefill_detail::nc_prefill_drive(
        eng, n, prompt_end, capture,
        [&](int off, int rows, bool last) {
            return eng.forward_embeddings_bf16(
                emb_bf16 ? emb_bf16 + (size_t)off * (size_t)dim : nullptr, rows,
                last && need_full_logits,
                last ? out_last_logits : nullptr,
                last ? out_greedy_id : nullptr, err);
        },
        hook, err);
}

}  // namespace strata::nemochonk