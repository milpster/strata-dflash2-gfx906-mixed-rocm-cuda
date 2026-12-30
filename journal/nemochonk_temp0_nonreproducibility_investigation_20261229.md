temperature 0 sha non-reproducibility on NemoChonk, root cause analysis, 2026-12-29
read-only investigation, no engine edit, no GPU run, no build

0. QUESTION AND VERDICT
Question: two byte-identical greedy requests (temperature 0, seed 1, cached_tokens 0 both) return different
text on the same engine process, on the new super-chunk binary (b2, S=0) and on the unmodified control
binary (b1x). Why.

Verdict: the sampling stage is not involved and cannot be, temperature 0 never enters it. The divergence is
upstream, in the compute that produces the logits, and it is genuine floating-point non-determinism driven
by run-to-run timing, with three concrete mechanisms, ranked in section 4. The strongest single measured
piece of evidence is in section 3.4: the two identical requests report different VRAM expert hit rates, so
the expert placement really did differ between them.

The super-chunk is not implicated: the control binary has the super-chunk compiled out of the path and fails
the same pair (window_summary.txt section 6).

1. MEASURED FACTS (all from
   out/nemochonk_window_20261229_nemochonk_superchunk_stream_stats_and_rocblas_table_w2)

1.1 Requests. prompt_tokens 16389, cached_tokens 0, max_tokens 512, temperature 0, seed 1,
    reasoning_effort none, thinking off, stream true. Request file sha256
    3a8b4a6371ec52f19631d01e4a4fb3d609159f55598deae6c86e04469f7a21db, identical for every leg.

1.2 b2 (super-chunk binary, S=0), boot b2_s0, engine requests #3 and #5, #4 a throwaway between them:
      g5_b2_a  sha 34f63954...  hit=84.7%  begins "The user wants me to identify the main topic"
      g5_b2_b  sha 03d1b457...  hit=83.4%  begins "The user wants me to extract the **name of the person**"
    first difference at char 21, i.e. token 5. Both fully prefilled from zero (chunk_tokens 16387 + 2 tail).

1.3 b1x (control binary 558f2c9b, super-chunk compiled out), boot b1x_control_determinism, requests #2, #4,
    #3 throwaway:
      g5_b1_a  sha 01ea7301...  hit=84.5%  begins "The user wants me to extract the **name"
      g5_b1_b  sha 8e841d93...  hit=88.1%  begins "Robert Boulter is an English film, telev"
    first difference at char 0, i.e. token 0.

1.4 Both boots: identical engine configuration. mtp=0 (depth=3), gpus=2 peer=-1, --host-experts-gb 22
    --chunk 8192, ctx 262144, vram_experts=4312/14336, kv=bf16, overlap=1, promote=3, NC_SUPERCHUNK=0 on b2,
    STRATA_NC_ROCBLAS_TUNING unset on both (preboot files). Host expert budget 16.15 GiB, host-only
    3549/10024 resident, streamed 6475 experts.

1.5 Kernel counter line on both boots: FP8=0 KQ_lin=393 KQ_exp=0 SK=0. The expert tensors are MXFP4, not
    K-quant, so the k_kquant_moe_* expert kernels are not the ones running; the dense linear path is f32
    through cublasGemmEx (fp32_prefill on gfx906).

2. RULED OUT, WITH REFERENCES

2.1 Temperature 0 does not sample. nc_engine.cu:6924 forward_and_sample branches
    `if (temp <= 0.0f) return forward_tokens(token_ids, T, false, nullptr, out_id, err);` and never reaches
    the filtering, gumbel or host-draw code below it. The greedy id is nc_argmax_f32 (nc_engine.cu:7378).

2.2 The seed is irrelevant on this path. nc_http_server.hpp:983 builds std::mt19937_64 rng(seed) per
    request, and 1263 gates the MTP branch on (pl.mtp_loaded || opts.lookup_min_match > 0). Both are 0 on
    these boots, so the only consumer left is 1280, which passes rng() into forward_and_sample as rng_seed
    and 6924 discards it at temp 0. The host draw at 6972-7000 and the host logits argmax at 7369-7375 are
    both unreachable. seed=1 therefore cannot matter; the same argument is stated as a contract in
    engine/include/strata/nemochonk/nc_prefill_chunk.hpp (the seed reaches exactly one forward_and_sample,
    and the draw is seed-only).

2.3 Argmax tie-breaking is deterministic and index-stable. k_argmax_f32_p1/p2 (nc_kernels.cu:4853, 4889)
    resolve every comparison with `ov > bv || (ov == bv && oi < bi)` (4871, 4883, 4898), so equal logits
    always pick the lower token id regardless of arrival order. A tie cannot flip the token.

2.4 Prompt cache and sequence state are not carried. cached_tokens 0 on all four legs, and the throwaway
    between each pair forces a from-zero prefill (1.2, 1.3). reset_state (nc_engine.cu:6691) zeroes
    cur_pos_, the GDP convolution/SSM buffers (6712-6715) and the KV mapping, so no request hands state to
    the next. Note what it does NOT touch: MoE residency (section 4, C2).

2.5 MTP and lookup drafting are inert. mtp=0.0% printed on every leg, and the draft branch is gated at
    nc_http_server.hpp:1263 / nc_main.cpp:794. The decode loop is a bare forward_and_sample(T=1).

2.6 The rocBLAS tuning table is off on both determinism boots (preboot files, STRATA_NC_ROCBLAS_TUNING
    unset). b2t_s0_table proved the table does fire on gfx906 through the KQ hook, so it stays a confound
    for a future S=0 baseline comparison, but it is not a cause here.

2.7 prefix reuse / checkpoint logic. reuse_prefix (nc_engine.cu:6805) returns 0 and resets when nothing
    matches; both legs report cached 0 and full chunk counts, so the input stream to the model is identical.

3. WHAT IS NOT IDENTICAL BETWEEN THE TWO RUNS

3.1 Inputs are identical, so the difference is produced during the run. Same request file, same prompt
    tokens, same config, from-zero prefill.

3.2 Both runs are warm (rule 55 precondition met). b2: #3 and #5 with three prior requests. b1x: #2 and #4
    with one prior request. No cold first-request effect in either pair.

3.3 The first token itself differs on the control binary (char 0). The prefill's last-row logits already
    disagree, so the divergence is in prefill/decode compute, not in a long-horizon accumulation.

3.4 Direct measurement of placement divergence. hit= is
    (vram_expert_hits + peer_expert_hits) / total_expert_lookups (nc_http_server.hpp:1311-1313, printed at
    1373). For an identical token stream the router picks the same experts in the same order, so the hit
    rate can only move if the residency map itself moved. It did, on both binaries:
      b2 : 84.7% vs 83.4%   b1x: 84.5% vs 88.1%
    This is the one piece of hard evidence in the whole investigation and it points at C2 below.

4. RANKED CAUSES

rank  cause                                            fits char-0 / char-21 how
C1    DSA sparse key selection order is run-dependent  yes, strongly
C2    expert residency polymorphism across runs         yes, measured (3.4)
C3    float add order in latent_accum (atomicAdd)      yes, last-bit
C4    CPU expert pool dynamic tile assignment           yes, last-bit
C5    hipBLAS/rocBLAS GEMM reduction order              unlikely, unproven

C1. DSA sparse attention selects its keys in atomic-ticket order (highest confidence for "why the numbers
    move at all, structurally").
    Context length is 16389 with dsa_topk=2048 (nc_config.hpp:57), so pos_start+T > dsa_topk is true and
    nc_engine.cu:2746-2764 takes the sparse branch for every layer.
    Three selectors write the selected positions in the order their threads happen to win an atomicAdd:
      k_dsa_radix_topk  nc_kernels.cu:2934-2946  (atomicAdd(&s_write_cnt,1u) then dst[pos] = j)
      k_dsa_emit11      nc_kernels.cu:3020-3026  (atomicAdd(&g_meta[2],1u) then topk_out[pos] = j)
      k_dsa_finish11    nc_kernels.cu:3083-3096  (atomicAdd(&s_wcnt,1u) then topk_out[pos] = j)
    The consumer walks the list in the order it was written. k_mqa_attn_mqa16 (nc_kernels.cu:3174) splits
    kv_len across n_splits (n_splits=32 at T<=8, 3602) and computes a separate online softmax per split,
    then k_mqa_attn_merge (3375) combines them in split order (3388-3398). Which keys land in which split
    therefore changes the grouping of the additions, so the result changes in the low bits even when the
    selected set is identical. When two keys tie at the threshold, the ticket order also changes WHICH key
    is emitted, and then the attention input itself differs, which is a large change, not a last-bit one.
    This mechanism is invisible in any single request and deterministic per (scores, scheduling) pair,
    which is exactly the observed behaviour: same binary, same input, different text.
    Fits char-0: a different selected key set at the last prefill row can move the top-1 logits. Fits
    char-21: the same mechanism on a later row can flip an early branch.
    Not yet confirmed by measurement: no dump of d_idx_topk between the two runs exists. This is the single
    item the minimal experiment must settle (section 5, arm 4).

C2. Expert residency is polymorphism, and residency decides which arithmetic computes an expert
    (measured in 3.4, mechanism read in code).
    Every token's expert output is produced by one of four different code paths depending on where that
    expert happens to live at that moment:
      VRAM, batched MXFP4     nc_kernels.cu:3954 k_mxfp4_w2_accum_batched
      VRAM, grouped MXFP4     nc_kernels.cu:4100 k_mxfp4_w2_accum_grouped
      cold, streamed over PCIe nc_engine.cu:3962-3989, same grouped kernel on a staged copy
      host RAM, CPU AVX2 pool nc_cpu_mxfp4.cpp:764-1010
    Those paths do not agree bit for bit: the CPU activation uses std::tanh + bf16_round_f32
    (nc_cpu_mxfp4.cpp:92-97) against the GPU tanghf/round variant (nc_kernels.cu:156-161), the CPU dots are
    AVX2 lane orders over a different blocking (nc_cpu_mxfp4.cpp:792-1010) than the GPU warp reduction
    (nc_kernels.cu:3940-3951, 4121-4181), and the cold path reads a staged copy of the same bytes but runs
    with a different group/token layout. So a residency change is not a rounding nuisance, it is a
    different computation.
    Residency moves between runs because promotion commits on a timing poll:
      nc_engine.cu:2914  commit_moe_promotions gates on cudaEventQuery(m.promo_ev) == cudaSuccess
      nc_engine.cu:4045  launch_moe_promotions starts a batch only when nothing is in flight
      nc_engine.cu:4055  the ring slot gate is another cudaEventQuery on g.promo_ring_ev[ri]
    Which layer boundary sees the completed copy depends on how long the compute stream took, so the same
    token sequence ends with a different slot map. The hit-rate split in 3.4 is the visible consequence.
    Second, independent residency input: nc_engine.cu:3167-3170 queues a promotion candidate as soon as
    expert_hits[e] >= promote_thresh, and 3246-3267 builds the hot list with std::partial_sort/std::sort on
    hit counts, which is order-unstable among equal counts, so even the candidate order can differ.
    Fits char-0: the very first generated token sits on a residency map that already diverged during the
    prefill of 16389 tokens (two chunks at 8192, with two earlier requests of history in the boot).
    Fits char-21: marginal logit flips later in the stream.

C3. atomicAdd accumulation order into the shared FP32 latent accumulator (last-bit, unavoidable as written).
    Every expert writes its weighted down-projection into one shared buffer with atomicAdd, so the K=10
    contributions per token are summed in hardware-arbitrated order:
      nc_kernels.cu:3983 (batched MXFP4), 4181 (grouped MXFP4 non-TC), 4575-4584 (grouped TC warp path),
      4667 (grouped TC WMMA store path)
      nc_kquant_kernels.cu:1182, 1369 (K-quant experts; not the running path on this model, see 1.5)
    Also cross-source: CPU pool result added by nc_add_f32 (nc_engine.cu:4030, 3825) and peer output at
    3999/4006. The buffer is zeroed per dispatch (2984/3000) so this is the only ordering.
    Fits: it perturbs logits by ~1 ULP relative, which through a bf16 rmsnorm and a 262144-wide argmax is
    enough to flip a near-tie. By itself it cannot explain a token-0 flip unless the top-2 gap is tiny,
    which for the control binary it apparently was.

C4. CPU pool assigns work by atomic counter, so per-thread partials differ run to run.
    nc_cpu_mxfp4.cpp:783 (phase 0 w1), :880 (phase 2 activation quant), :911 (phase 1 w2) all take work with
    next_work_.fetch_add, so which thread computes which tile is set by thread wake order. Each thread
    accumulates into its own tls_out_ slice (:902) and the final join adds the slices in fixed thread order
    (:1093-1101, and the parallel variant :886-897). The addend values are therefore not fixed, only their
    order is, so the sum differs in the last bits between runs.
    Fits: last-bit only, and it also feeds C2 (the CPU path is one of the polymorphic residency paths).

C5. hipBLAS / rocBLAS GEMM reduction order. Not shown. cublasSetMathMode(CUBLAS_DEFAULT_MATH) is set at
    nc_engine.cu:5306, and the fp32_prefill route on gfx906 goes through cublasGemmEx
    (nc_kernels.cu:75, 1396, 1494). rocBLAS is deterministic for a fixed shape and handle; algorithm choice
    varies with workspace size, which is fixed here, and no rocblas_set_workspace call appears in the build
    path outside the tuning header, which was off. Kept last because it is unproven and cheap to exclude
    (section 5, arm 3 keeps it in and it stays excluded if that arm still differs).

5. MINIMAL EXPERIMENT (one boot per arm, warm, port 8010, prod 8009 untouched)
Common shape for every arm: one warm boot, then the SAME request repeated twice with a short throwaway
between, so prefix reuse is defeated exactly as in the failing pair. Record the first 16 output tokens and
the full 512-token sha per repeat, plus hit= per leg. Cost per pair is about 8 minutes of wall time at the
measured 142-145 s prefill and ~100 s decode.

arm  what changes                                   reading
1    baseline as measured                           expect fail, confirms the harness reproduces the bug
2    add --promote 0                                if reproducible: C2 promotion timing is the seeded
                                                    cause. If still failing: C2 as a whole is not
                                                    sufficient and C1/C3 stay in play
3    add --promote 0 --cpu-threads 1                removes C4's dynamic assignment AND makes the CPU
                                                    path single-order. If reproducible now but not in 2,
                                                    C4 is the trigger
4    arm 3 with a ~1900-token prompt                below dsa_topk=2048, so nc_engine.cu:2746 takes the
                                                    DENSE attention branch. If reproducible here but not
                                                    in 3, C1 (sparse selection order) is the trigger
5    arm 3 with --dump-taps DIR, two requests       embed.bin must be byte-identical (proves tokenisation
                                                    and staging); final_norm.bin is FP32 and is the exact
                                                    comparator for chunk 0's math. nc_engine.cu:7107,7158,
                                                    7354 - the dump covers the FIRST chunk only, which is
                                                    enough to localise a prefill-side difference. Refused
                                                    under --superchunk (5545-5548), so run it with S=0.

A single extra diagnostic, no code edit: dump d_idx_topk (the selected sparse index list) after the first
DSA layer for both repeats and diff them. If the two lists differ in order or content, C1 is proven directly.

6. FIX DESIGN, cheapest first

F1  Deterministic sparse index order (fixes C1 outright).
    Make the emitted list order independent of thread scheduling. Two acceptable shapes:
      a) normalize after selection: one tiny kernel per row that writes the selected positions in ascending
         position order (a count+prefix-sum placement, which the radix code half does already at
         nc_kernels.cu:2919-2931), or
      b) keep ticket order for selection and add an explicit index-ascending compaction pass before
         k_mqa_attn_mqa16 consumes the list (nc_engine.cu:2756-2764).
    Also make the threshold tie explicit and index-lowest-wins, mirroring the argmax rule at 4871, so the
    selected SET is stable and not just its order. Cost: one pass over T*topk = 16389*2048 int32 per DSA
    layer, negligible against the measured 33-35 s of cold expert reads. Risk: none to numerics beyond
    making the sum order canonical; the dense-branch order becomes the reference, which is a quality
    improvement rather than a change.
    This is the fix I would land first, because it removes a mechanism that can change the attention INPUT,
    not only its rounding.

F2  Deterministic expert accumulation (fixes C3).
    Replace atomicAdd into d_latent_accum with a per-(token,expert-slot) staging buffer plus one reduction
    kernel that sums the K=10 slots in expert-id order. Cost: T*K*L floats (8192*10*768*4 = 252 MiB at a
    chunk) - or, cheaper, keep the atomics but add a per-slot epilogue only for the decode path (T=1, 10
    floats per token) and leave prefill as is. The decode path is the one the gate has to hold on.

F3  Deterministic CPU pool assignment (fixes C4).
    Replace next_work_.fetch_add in nc_cpu_mxfp4.cpp:783/880/911 with a static stride partition
    w = tid + n*num_threads. The join order is already fixed (:1093-1101), so static assignment makes the
    whole pool bit-reproducible at no measurable cost (the tiles are uniform: TILE 64 rows over I, TILE 32
    rows over H).

F4  Make residency a declared precondition of the gate, not a bug to hide (handles C2 honestly).
    C2 cannot be fixed cheaply: making the CPU AVX2 path bit-identical to the GPU MXFP4 path is a rewrite,
    and the host-budget streaming model exists precisely to trade bits for RAM. So the reproducibility gate
    should run with --promote 0 (fixed placement, no promotion, no eviction) and say so in its own name.
    That is a legitimate gate: it tests the compute graph, and it is the configuration where sha equality
    is meaningful. Under rule 72 this is the operator's call, and the recommended split is:
      tier A (bit gate): --promote 0, F1+F2(decode)+F3 landed, temp 0, warm, two repeats per boot, plus a
                         second boot. Equality here certifies the kernels.
      tier B (quality gate): default --promote 3, no sha claim, compare against a fixed reference answer
                         set and a logit-gap distribution. This is the path for normal measurement windows,
                         and it is what the existing b2/b1x evidence already supports.

7. WHAT THIS ANALYSIS DOES NOT ESTABLISH
- No dump of d_idx_topk exists, so C1 is a static reading, not a measurement. Arm 4 and the index dump in
  section 5 are what promote it to proven.
- C2's residency divergence is measured only indirectly (3.4 hit rates). The slot map itself was not
  captured. A per-request slot-map dump would close that.
- No claim is made about which cause flipped token 0 versus token 5; the ordering in section 4 is by
  mechanism strength and cost to exclude, not by which one fired first.
- The prior note bench/ab-v0210/notes/sha-reproducibility.md classified free-running greedy sha as not
  reproducible by construction, but its mechanism account is about draft accept/reject (MTP path). MTP is
  off on both boots here, so that note is not a citation for this finding; its tier-A/B/C gate policy is
  still the right frame and section 6 F4 matches it.
