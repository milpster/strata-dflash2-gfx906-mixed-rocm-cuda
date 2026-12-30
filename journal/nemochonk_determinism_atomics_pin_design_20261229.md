NemoChonk B1 design: atomics pin and a deterministic reduction order for the routed-expert accumulator
2026-12-29. Read-only design lane. Only file written: this one. No code edit, no build, no boot, no GPU, no
port 8010 or 8009 contact, no commit.
Repo /mnt/srcds/land-nemochonk/merge, branch nemochonk-merge, HEAD 066c703b8f (engine blob equals 8c93e80d98;
window_summary.txt section 4 records 8c93e80d98..HEAD empty for engine/).
Marks: MEASURED = read from a recorded log or artifact, file named. CODE = file:line at this HEAD.
DERIVED = arithmetic shown. STATIC = source reading, not run. EST = model with a band.

Designs B1 (W2 plan 3.2, "atomics pin and a deterministic reduction order, to restore a usable gate"). A design,
not a measurement: nothing here was run. It also corrects the W2 plan twice: the suspected site of the
determinism bug (3.7) and the assumption that a pin restores a sha gate by itself (3.6).
Reconciled with journal/nemochonk_temp0_nonreproducibility_investigation_20261229.md (landed by the sibling lane
while this was being written). Agreement and the one disagreement are in 3.8.

====================================================================
1. THE SIX QUESTIONS, ANSWERED BEFORE THE DETAIL
====================================================================

| question | answer | basis |
|---|---|---|
| 1. Where are atomics used in prefill | Three sites, not one. (A) the routed-expert latent accumulator: 6 atomicAdd sites, ONE live on this box. (B) rocBLAS internal split-K on the f32 dense GEMMs, allowed by backend default, never disabled by the tree. (C) the DSA sparse key selectors, whose ticket-ordered output list is consumed in order by an online softmax. Everything else that looks like an atomic is an integer histogram (commutative, order-free) or a work-allocator ticket that does not feed arithmetic | CODE 3.1, 3.2, 3.3 |
| 2. Atomics-mode call and cost | The call does not exist in this tree and the documented one-liner cannot compile here as written, because hip_compat has two branches and the live one maps to hipBLAS, whose atomics API exists only from 2.x. So: one shim function, two call sites. Cost -0.02 percent prefill is a MEASURED transfer from another model (history item 53), to be re-measured here | 3.2, 4.4 L3 |
| 3. Deterministic latent_accum reduction | Three prices. Option A: pin only, 0 MB. Option B: exact-store into a T*K-row partial table plus a host-indexed ascending gather, 240 MiB (251.7 MB) per card at chunk 8192, no atomics left, fully deterministic. Option C: per-launch slots, REJECTED - the group count makes it 1.97M slots per token. Recommend A first, B gated on the measurement | 3.4 |
| 4. CPU pool and GPU staging | The CPU pool is deterministic per thread count and is ALREADY a different association from the GPU. Staging converts CPU-ordered partials into GPU-ordered ones, so after A and B the tier split is the last order-dependence left, and it is the one the W2 evidence measures | 3.5 |
| 5. Does it fix the char-0 divergence | Not on its own, and probably not at all: the two "identical" control requests ran at different residency (hit 84.5 vs 88.1 percent, 65.1 vs 51.9 GB device read). Separately, temperature 0 is already argmax with a lowest-index tie rule, so the "unstable tie-break" suspicion in window_summary.txt:125-127 is unsupported by the source. B1 removes two of the four candidates and cannot touch the two that remain | 3.6, 3.7, 3.8 |
| 6. Gate plan | 6 legs. L1/L2 need no code and decide whether B1 is the right item at all. L3-L6 measure the pin, then the reduction | 4 |

Rule 55 and rule 72 do not point the same way here: 55 says find the root cause before waiving, 72 lets the
operator waive a sha gate for a minor-impact change. Section 5 puts both decisions to the operator.

====================================================================
2. WHAT W2 MEASURED, AND THE CONFOUND IN IT
====================================================================

2.1 The four determinism legs, MEASURED from *_summary.json in
out/nemochonk_window_20261229_nemochonk_superchunk_stream_stats_and_rocblas_table_w2/
| leg | boot | engine request # | pp tok/s | vram hit % | page-cache share | device read GB | reply head |
|---|---|---|---|---|---|---|---|
| g5_b1_a | b1x, control 558f2c9b | #2 | 107.1 | 84.5 | 2.1 percent | 65.1 | "The user wants me to extract the **name of the person**..." |
| g5_b1_b | b1x, control 558f2c9b | #4 | 113.0 | 88.1 | 4.7 percent | 51.9 | "Robert Boulter is an English film, television and theatre actor..." |
| g5_b2_a | b2, w2 sha, S=0 | #3 | 115.4 | 84.7 | 3.2 percent | 63.4 | "The user wants me to identify the main topic of the provided text..." |
| g5_b2_b | b2, w2 sha, S=0 | #5 | 113.2 | 83.4 | 1.5 percent | 70.7 | "The user wants me to extract the **name of the person**..." |
Page-cache share DERIVED as 1 - read_bytes/rchar_delta; device read is read_bytes_delta_b. Both from the same
four summary.json files, reply_head is the recorded field.

2.2 The published finding
window_summary.txt:105-127: g5_b1_a 01ea7301 vs g5_b1_b 8e841d93, DIFFERENT at char 0; g5_b2_a 34f63954 vs
g5_b2_b 03d1b457, DIFFERENT at char 21; conclusion "byte-identical greedy requests do not reproduce on the
UNMODIFIED control binary either".

2.3 The confound that finding does not cover (MEASURED plus CODE)
The four legs are not the same computation:
  a) The expert tier map moves DURING a prefill. Promotion is on at threshold 3 (engine log "promote=3"), the
     candidate list is rebuilt per MoE layer inside the chunk loop (CODE :3167-3171, :3246-3268) and executed
     asynchronously (:4042-4104), gated on timing polls (:2914, :4045, :4055). It is driven by m.expert_hits[e],
     which halves on small-T batches (:3077-3080) and is zeroed only at load (:1816, :2357).
  b) There is no barrier between layers in the chunk loop, so a layer late in a chunk runs against slots a layer
     early in the same chunk did not have.
  c) The measurements say so directly: the control pair differs by 3.6 points of hit rate and 13.2 GB of device
     read (65.1 vs 51.9 GB) with cached_tokens 0 on both; the w2 pair by 1.3 points and 7.3 GB. An identical
     token stream cannot read 25 percent more from device unless the tier assignment differs.
So char 0 and char 21 are confounded by the tier split, which no atomics pin can address. Testable in two legs
without touching code (4.2 L1/L2). This is correction 1 to the W2 plan.

2.4 Temperature 0 in this engine (CODE)
  nc_sampling.hpp:53        if (temp <= 0.0f) { set_greedy(); return; }
  nc_sampling.hpp:36-40     argmax, strict '>', so an exact tie keeps the lower index
  nc_sampling.hpp:98-99     greedy returns ids[0] without drawing from the rng
  nc_engine.cu:6924-6926    forward_and_sample with temp <= 0 delegates to forward_tokens, no sampler
  nc_engine.cu:7365-7378    served path: NC_CUDA_CHECK copy plus nc_argmax_f32; nc_kernels.cu:4871, :4883, :4898
                            break ties on 'ov == bv && oi < bi', i.e. deterministic
No rng, no unstable tie-break at temperature 0. Output can only move through the logits, i.e. arithmetic order.
That is correction 2 to the W2 plan.

====================================================================
3. THE DESIGN
====================================================================

3.1 Site A: the routed-expert latent accumulator. Six atomicAdd sites, one live
All six add one expert's weighted partial for one (token, latent row) into the layer's routed output; they differ
only in tiling.
| site | kernel | grid x block | partial | index | live here |
|---|---|---|---|---|---|
| nc_kernels.cu:3983 | k_mxfp4_w2_accum_batched | (L+3)/4 x n_tasks, 128 | row, warp_reduce_sum | (tok,row) | decode T<=6 only |
| nc_kernels.cu:4181 | k_mxfp4_w2_accum_grouped | (L+3)/4 x n_groups, 128 | row, warp_reduce_sum | (tok,row) | YES, the prefill path |
| nc_kernels.cu:4575-4584 | k_mxfp4_w2_tc_grouped | (L+31)/32, 64 | 2 rows, wmma | (tok,row) | no (HIP guard :4686-4688) |
| nc_kernels.cu:4667 | same, WMMA fallback | same | row, wmma | (tok,row0+c) | no (same guard) |
| nc_kquant_kernels.cu:1369 | k_kquant_moe_w2_grouped | (L+7)/8 x n_groups, 256 | row, kq_warp_sum | (tok,row) | no: KQ_exp=0 |
| nc_kquant_kernels.cu:1182 | k_kquant_moe_w2_batched | same family | row | (tok,row) | no: KQ_exp=0 |
Which runs is set by the model: MEASURED b2_s0_engine.log:4 "FP8=0 KQ_lin=393 KQ_exp=0 SK=0" with "AMD Radeon
VII, sm_90 FP32-SIMT". Expert quant comes from the tensor pair (:2329 mxfp4 / :2336 kquant); KQ_exp counts
kquant experts; nc_tc_ok is unconditionally false under strata_use_hip (CODE :43-49), so use_tc is always false
on gfx906 (:3906-3908 -> engine/include/strata/nemochonk/nc_grouped_tokens.hpp:28-33).
Why it is nondeterministic, and why the BLAS mode bit cannot touch it: the race is between CTAs of the SAME
launch. Two experts' CTAs write the same token row, so for every token routed to both, two CTAs race on one
address. That is kernel-side atomicAdd, not rocBLAS split-K.
Already deterministic: the k-order inside one thread (blk = lane, lane+32, ..., i.e. ascending k, :4121-4173) and
the 5-step warp butterfly (:4177). The atomic therefore buys nothing and costs reproducibility.

3.2 Site B: rocBLAS internal atomics, and what the pin costs to add
Backend default is ALLOWED: /opt/rocm-6.1.0/include/rocblas/internal/rocblas-auxiliary.h:83 "By default, this is
set to rocblas_atomics_allowed", and :77-80 states that atomics are why results are not identical between runs.
That is the mechanism class of history item 54.
Tree state: exactly one cublasCreate, nc_engine.cu:5305, then only cublasSetMathMode at :5306. Grep for
AtomicsMode / rocblas_set_atomics_mode / rocblas_atomics over engine/, src/, include/, metal/, sycl/ returns zero
hits.
Why it is not a one-liner: include/strata/hip_compat/cublas_v2.h branches on hipblasVersionMajor (:5).
  2.x branch (:43-62): cublasHandle_t is hipblasHandle_t (:58) and hipBLAS 2.1 does expose hipblasSetAtomicsMode
    (/opt/rocm-6.1.0/include/hipblas/hipblas.h:846-848, enum :586-590). This is the branch this box compiles,
    MEASURED hipblas-version.h:30 "hipblasVersionMajor 2".
  0.x branch (:19-24): cublasCreate is rocblas_create_handle and cublasHandle_t is rocblas_handle, so the symbol
    must be rocblas_set_atomics_mode. The file already carries this shape of shim: a hand-written
    cublasSetMathMode stub at :26-31, and the CMake note "hipBLAS 2.x has no workspace call;
    hip_compat/cublas_v2.h forwards cublasSetWorkspace to rocBLAS" (engine/src/nemochonk/CMakeLists.txt:58).
Four edits:
  1  cublas_v2.h, 0.x branch near :26-31: inline rocblas_status cublasSetAtomicsMode(rocblas_handle, int) that
     accepts 0 as not-allowed and returns rocblas_status_invalid_value otherwise, mirroring the math-mode stub.
     The values line up: HIPBLAS_ATOMICS_NOT_ALLOWED is 0 and rocblas_atomics_not_allowed is the strict choice.
  2  cublas_v2.h, 2.x branch near :58-62: #define cublasSetAtomicsMode hipblasSetAtomicsMode and
     #define CUBLAS_ATOMICS_NOT_ALLOWED HIPBLAS_ATOMICS_NOT_ALLOWED; 0.x branch maps the same name to 0.
  3  nc_engine.cu, one line after :5306: cublasSetAtomicsMode(g.cublas, CUBLAS_ATOMICS_NOT_ALLOWED); There is one
     engine handle (:5305); nc_mmproj.hpp:303 is the vision projector and is outside the prefill path.
  4  nc_rocblas_tuning.hpp:307 opens a SECOND rocBLAS handle, live only when STRATA_NC_ROCBLAS_TUNING is set, and
     bypasses the shim entirely (rocblas_gemm_ex with rocblas_gemm_algo_solution_index, :397-399). Pin it on the
     next line, or the table arm reintroduces the variable. With a tuned row the pin is moot; the pin covers the
     5 untuned rows and every non-table GEMM path.
Ship it as a boot option, default ON, --no-atomics-pin to disable, so L1-L3 run from one binary. That is the
pattern the engine already uses for stream stats and the rocBLAS table.
Cost: -0.02 percent prefill, MEASURED on another model with the same backend, 571.0 vs 571.1 tok/s at 144k inside
a +-2.1 percent band (journal/nemochonk_qwen38_history_mining_20261229.md item 53). Rule 32: a transfer, not this
model's number; L3 re-measures it.

3.3 Site C: the DSA sparse key list is ticket-ordered and its order feeds an online softmax
This site is not an accumulator atomic and it is not rocBLAS, which is why an "atomics pin" item misses it. It is
in B1's blast radius because B1's purpose is a usable gate, and this one can change the attention INPUT, not only
its rounding.
Selection: at 16389 tokens with dsa_topk 2048 (nc_config.hpp:57) the sparse branch is taken for every layer
(CODE :2746-2764). Three selectors emit positions in ticket order:
  nc_kernels.cu:2934-2946  k_dsa_radix_topk   atomicAdd(&s_write_cnt) then dst[pos] = j
  nc_kernels.cu:3020-3026  k_dsa_emit11       atomicAdd(&g_meta[2]) then topk_out[pos] = j
  nc_kernels.cu:3083-3096  k_dsa_finish11     atomicAdd(&s_wcnt) then topk_out[pos] = j
Consumption, and this is the part that makes it bite in PREFILL: k_mqa_attn_mqa16 walks the list in written order
with an online softmax (a = fmaf(a, alpha, p*vv), :3254-3270). For prefill n_splits is 1 (:3601-3606, all the
T<=16 branches are false at T=8192), so there is no merge kernel to normalise anything: the add order IS the list
order. For decode n_splits is 32 at T<=8, and k_mqa_attn_merge then combines splits in split order
(:3383-3398), so which keys land in which split also matters there.
Consequence: identical selected SET, different list order, different low bits in every attention output of every
DSA layer. When two keys tie at the radix threshold, the ticket order also decides WHICH key is emitted, and then
the input differs materially rather than in the last bit.
Deterministic form: keep ticket order for selection, then one normalisation pass per row that writes the selected
positions in ascending position order (a count plus prefix-sum placement, which the radix code already half does
at :2919-2931), and make the threshold tie explicitly index-lowest-wins to mirror the argmax rule at :4871.
Cost: one pass over T*topk int32 per DSA layer (16389*2048*4 = 134 MB of traffic per layer, against a chunk that
streams 1.20 TiB), so EST well under 0.5 percent of the chunk. It needs no VRAM.
This is the cheapest single change in this document and it is the one most likely to move the char-0 result.

3.4 The latent_accum reduction. Three options, prices, recommendation
OPTION C, per-launch slots: REJECTED, and the arithmetic is why
"One slot per group per token row" needs slots_per_group = L / ROWS_PER_SLOT_G = 768/4 = 192. The group count kills
it: max_gpu_g is 8 on this box (CODE :3271-3272, base_gpu_g 8 because L=768 <= 1024, TC branch dead on HIP), and
at chunk 8192 the routing is 8192*K=10 = 81,920 pairs over 512 experts, i.e. about 160 pairs per expert, i.e.
about 20 groups per expert, i.e. n_groups about 10,240 for one layer's launch (DERIVED from the shape; W2 counts
6,412-10,705 cold experts per chunk for the same reason). 192 * 10,240 = 1.97M slots per token, x 768 rows x 4 B
= 6.0 GB per card. Recorded so nobody rediscovers it.

OPTION B, exact store plus a host-indexed ascending gather: the deterministic form, 240 MiB per card
Every token has exactly K routed pairs, so the partial table is exactly T*K rows of L floats: one row per routed
pair, no fragmentation, no search.
  3.4.1 w2 kernel stores instead of accumulating. Same argument order, plus the task width:
        k_mxfp4_w2_accum_grouped(..., float* partials, const GpuExpertGroup* groups, const int32_t* group_tok_ids,
        const float* group_weights, int n_groups, int L, int I). Replace :4175-4183 with a plain store at row
        (grp.tok_offset + m):
          float s = warp_reduce_sum(acc[m]);
          if (lane == 0) partials[(int64_t)(grp.tok_offset + m) * L + row] = s * group_weights[grp.tok_offset + m];
        Two experts sharing a token land on different task rows, so no collision, no atomic, and the store is
        unconditional, so the buffer needs no prefill.
  3.4.2 Stage B, one gather-reduce kernel: out[tok][row] = sum over k = 0..K-1 of partials[task_idx(tok,k)][row]
        in ascending k. The host already owns task_idx: it builds buckets in ascending row order (:3215-3245) and
        emits the group table from them (:3311-3353), so the inverse map is a by-product, T*K int32 = 320 KB,
        uploaded with the tables it already uploads (:3421-3427). Ten adds per output element.
  3.4.3 Cold and CPU paths. Cold groups already carry absolute token ids (g.h_cold_tok, :3953-3955) and use the
        same kernels (:3984-3988), so no special case. The CPU pool keeps its own pinned ring and is added
        separately (:4026-4030), unchanged; see 3.5.
  Memory: T*K*L*4 B = 8192*10*768*4 = 251.7 MB = 240 MiB per card at chunk 8192, one buffer reused by every
    layer, so a load-time reserve against the 931 MiB headroom W2 measured. That is 26 percent of it and it
    competes directly with C3's 288 MiB pipeline carrier (W2 plan 2.1). This is B's real price and it belongs in
    any ranking, not hidden behind "0 VRAM".
  At S = 16384 it does NOT double: the super-chunk path already batches per chunk*K rows (:3647 row_cap, :3695
    toc_cap), so it stays at 240 MiB.
  Cost: one store replaces one atomicAdd (cheaper), plus a 240 MiB read and 25 MB write per layer. The chunk
    streams 1.20 TiB, so the extra traffic is +0.02 percent. EST negligible; measure it (4.4 L4 gate).
  Determinism: unconditional given the same routing. Every write goes to a row the task table owns, every read is
    an ascending loop.
  Caveat: streaming 240 MiB through L2 can cost expert-weight hits on a card that already streams 6.28 GiB of
    experts (engine log). EST small, must be measured.

OPTION A, pin only, 0 MB: the recommended first step
The MoE atomic order may be stable in practice here: one launch, 4 CTAs per SM (:4100 launch bounds), a fixed
grid, 192 CTAs per group over 60 CUs. That is an observation, not a guarantee, and it is exactly what L1/L4
measure. If a warm repeat with promotion off and only the BLAS pin comes back IDENTICAL, the MoE atomics produce
no OBSERVABLE divergence at temperature 0 and option B buys 240 MiB for nothing. Hence A first, B gated on
evidence (rule 62).

3.5 CPU pool, peer tier, GPU staging
The CPU pool is already deterministic in the shape that matters (CODE nc_cpu_mxfp4.cpp):
  the w2 phase writes into a per-thread buffer, my_out = tls_out_[tid] (:899-903), and the tiles a thread draws
    are disjoint (:910-1008);
  the merge is a fixed loop over threads in tid order, out_accum[i] += tls_out_[t] for t = 0..num_threads-1
    (:1094-1102; the parallel form at :886-897 sums the same terms in the same order per element).
Its order depends only on the thread count, and MEASURED that is 7 on every W2 leg (engine log "CPU=7 thr"). One
caveat the sibling lane found and this document accepts: WHICH thread draws which tile is set by
next_work_.fetch_add (:783, :880, :911), so the ADDENDS are not fixed between runs even though the merge order is.
That is a second, independent last-bit source inside the pool, and it has a free fix: a static stride partition
(w = tid + n*num_threads) instead of the ticket. The tiles are uniform (TILE 64 rows over I, TILE 32 over H), so
it costs nothing measurable.
The point that matters for B1: the CPU pool is deterministic per thread count AND is a different association from
the GPU (thread-major 32-row tiles versus one warp-butterfly partial per expert). After A and B, the CPU/GPU tier
split is the only order-dependence left, and it changes association exactly when an expert changes tier - which
2.3 measures happening within one prefill.
GPU staging (W2 plan 3.3 C1) is the same currency: it converts a CPU-ordered partial into a GPU-ordered one, so it
needs the same rule-72 sign-off as B, and it composes with B because staging builds ordinary groups on the cold
path (:3902-3991) and B only reads the task table.
Peer tier: the MoE+peer reduction runs A-B-A' (peer add at :3999 or :4006 between the GPU expert launch and the CPU
add at :4030), while a peer-free run is A-A'. When B is present and possibly empty, A-B-A' and A-A' can differ in
the last bit. It cannot fire here: MEASURED peer=0 (load line "peer=-1", summary.json engine_peer 0) and the add
is guarded by plan.n_peer_tasks > 0 (:3994). Recorded, not fixed.

3.6 Does B1 fix the char-0 divergence? Four candidates against the evidence
| # | mechanism | order-of-arithmetic? | pin A removes | B removes | evidence |
|---|---|---|---|---|---|
| 1 | expert tier split drifting within and between requests (promote=3, timing-polled commits, decayed hits) | yes, CPU vs GPU association, and a different computation per path | no | no | MEASURED 3.6 points hit and 25 percent device read on identical requests; CODE :2914, :3167-3171, :3246-3268, :3077-3080, :4042-4104 |
| 2 | DSA sparse list order feeding the prefill online softmax (3.3) | yes, and it can change the selected set | no | no | CODE :2934-2946, :3020-3026, :3083-3096, consumed at :3254-3270 with n_splits 1 at prefill (:3601-3606) |
| 3 | MoE+peer stage order A-B-A' versus A-A' | yes, last bit | no, our own add | no | CODE :3994-4010; excluded here, peer is inactive |
| 4 | rocBLAS split-K in the dense trunk | yes | YES | n/a | CODE :5305-5306 pins nothing; ROCm docs 3.2 |
The evidence points at 1 and 2, not at 4. Honest prediction, stated before measurement: B1 (pin plus reduction)
makes the arithmetic reproducible GIVEN a fixed tier assignment and a fixed sparse list order. It does not make a
warm served repeat reproducible while promotion moves experts and the selector emits in ticket order. A gate built
on B1 must therefore freeze the split (promotion off), normalise the list order, or count divergences instead of
demanding equality.

3.7 Rule 55 first: the root cause, and where the W2 plan guessed wrong
Rule 55 treats a failing temp-0 gate as a bug to be found, not a property to accept. This design agrees with the
rule and disagrees with the site W2 named.
  W2 window_summary.txt:125-127 blames "the sampling path (seed/rng use, or an unstable tie-break at temperature
    0)". 2.4 shows there is no rng and no unstable tie-break at temperature 0: the path is argmax with a
    lowest-index tie rule.
  The measurements point at the tier split (2.3) and the source points at the DSA list order (3.3).
  Both are engine bugs in rule 55's sense: an output that depends on promotion timing or on which thread won a
    ticket is not reproducible by construction, and no sha gate can rest on it.
Consequence for scope: the root-cause work is measurement, it needs no code, and it comes before B (4.2 L1/L2).

3.8 Reconciliation with the sibling investigation, and the one disagreement
journal/nemochonk_temp0_nonreproducibility_investigation_20261229.md landed while this was being written. On the
substance the two agree, which is worth stating because they were produced independently:
| point | sibling | this document |
|---|---|---|
| temperature 0 never samples, no tie-break instability | yes (2.1-2.3) | yes (2.4) |
| residency really moved between the compared runs | yes, its 3.4, its C2 | yes, 2.3 |
| atomicAdd into latent_accum is a last-bit source | yes, its C3 | yes, 3.1 |
| the 240 MiB partial table is the fix shape | yes, its F2 (252 MiB) | yes, 3.4 option B (240 MiB = 251.7 MB) |
| the tier split cannot be fixed cheaply, so the gate runs with promotion off | yes, its F4 | yes, 4.1 L1 |
The one disagreement is ranking. The sibling ranks the DSA sparse selection first (its C1) and residency second
(its C2). This document ranks residency first and the DSA order second, on one ground: residency is MEASURED
(hit rate and device read moved), while the DSA order is STATIC (no d_idx_topk dump exists between the two runs),
and rule 31 says measured before read. The ranking does not change what to do, because the sibling's arm 4 (a
sub-2048-token prompt, which takes the dense attention branch at :2746) and this document's L1/L2 are the same two
boots in a different order. Concretely: run L1/L2 and the sibling's arm 4 in one window, 3 pairs, and the ranking
resolves itself.
One scope point neither document can settle alone: B1 as W2 scoped it (pin plus latent_accum) covers sibling C3
and C5 and NOT C1 or C2. Either B1 absorbs the list normalisation of 3.3 (recommended: it is the cheapest change
here and it is in the same "restore a usable gate" purpose), or B1 must be declared partial and the gate stays
blocked on a separate item.

3.9 Rule 72: B1 changes association, so it is a sign-off arm
Option A changes rounding only where rocBLAS would otherwise pick a split-K solution. Option B changes the routed
accumulation from "arbitrary interleaving of expert partials" to "fixed ascending task order". The list
normalisation of 3.3 changes the attention add order. None of the three narrows an operand, so all three are the
"minor or nil quality impact" class rule 72 covers, and the pin is measurably free (item 53). What makes the
sign-off awkward is that the gate they are bought for cannot be absolute equality while 3.6 mechanisms 1 and 2
stand, so the replacement gate has to be named at sign-off time:
  reproducibility gate, promotion off and list normalised: identical argmax ids on a fixed prompt set, warm repeat;
  quality gate, defaults on: a divergence COUNT against a divergence count, plus KL / max|dlogit| on logits if
  --dump-taps can run (refused under --superchunk at :5545-5548 and gated to one forward at :7107, so a plain
  S=0 boot).

====================================================================
4. GATE AND TEST PLAN (operator regime, rules 45-46, unchanged)
====================================================================
Regime as recorded in W2 plan 3.7: one boot per leg through the existing window scripts, port 8010 only, prod 8009
never stopped, chunk 8192, ctx 262144, cached_tokens 0 asserted on every leg, STRATA_NC_STREAM_STATS=1, identical
leg order per pair, --host-experts-gb 22. Existing tools only (rule 30, rule 62): run_boot.sh, check_boot.sh,
run_leg.sh, run_stop.sh, compare_greedy.py are in the W2 evidence directory and are what the W2 legs used. No new
harness.

4.1 The control W2 did not have: a repeat pair with the tier split frozen
| id | binary | setting that matters | what it settles |
|---|---|---|---|
| L1 | control 558f2c9b, S=0 | --promote 0 | is the pipeline reproducible at all when the expert-to-slot map cannot move? Rule 55's actual question |
| L2 | same binary, S=0 | --promote 3 (default) | is 2.3 the whole confound? expect hit rate and device read to differ again |
--promote 0 is a boot argument, not a code change: CODE :3167, :3246 and :3077 all require promote_thresh > 0, so
0 disables candidates, the hot list and the decay. Procedure identical to the W2 legs: warm A, throwaway from 0,
warm B, cached 0 on all three. Report per leg: content sha, first-divergence char, hit percent, read_bytes and
rchar_delta, cpu_join_ms, gpu_sync_ms, cold_read_ms as the W2 legs already record.

4.2 Written down before it is run (rule 32, rule 59)
| L1 outcome | reading | consequence |
|---|---|---|
| IDENTICAL | the tier split was the whole confound | the gate is usable under --promote 0; B is not worth 240 MiB; L2 quantifies what promotion costs |
| DIFFERENT, hit rate and device read identical | the remaining cause is arithmetic or the list order | go to L3, then L4, and run the sibling's sub-2048-token arm to separate 3.3 from 3.4 |
| DIFFERENT, hit rate still drifted | the freeze did not take | stop and find out why before any arm is measured |

4.3 The B1 legs
| id | arm | pair | gate to continue |
|---|---|---|---|
| L3 | control + atomics pin, promotion off | L1 procedure | pin costs <= 0.5 percent of chunk wall; the log shows the same rocBLAS rows as before, no new fallbacks |
| L4 | L3 + option B reduction, promotion off | L3 procedure | L4 repeats IDENTICAL to itself; MoE stage time within 2 percent of L3; the 240 MiB reserve visible in the per-card VRAM peak and the post-load 512 MiB gate still passing |
| L4b | L4 + list normalisation (3.3) | L3 procedure | same, plus the DSA stage time within 1 percent |
| L5 | L4b + promotion 3 | L2 procedure | divergence COUNT reported, not pass/fail. This number is the arm's real product |
| L6 | L4b at 16k and 8k, one boot each, plus the model-level nc_unit_test MoE blocks | - | existing MoE assertions still pass, no new build warnings |
Six legs plus one, one window. L1 and L2 are the cheapest and decide whether L3/L4 should exist; running them first
is deliberate (rule 55, rule 31).

4.4 What this design does NOT claim
  - No speed claim. B1 is a gate: W2 plan 3.4 lists it with gain 0 and it should stay that way.
  - No claim that a served warm sha gate is restored while promotion moves experts and the selector emits in
    ticket order (3.6).
  - No claim about the peer path (peer=0 in all W2 evidence; mechanism 3 untested here).
  - No claim about the kquant MoE sites: KQ_exp=0 on this model, so nc_kquant_kernels.cu:1182 and :1369 are
    designed but unexercised; the same edit applies and needs a kquant model to validate.
  - No measurement. Every number is either read from a named artifact or shown as arithmetic.

====================================================================
5. THE TWO DECISIONS THAT BELONG TO THE OPERATOR
====================================================================
| # | question | recommendation, not decision |
|---|---|---|
| D1 | Should B1 run, and in which scope, given 3.6 says a pin plus reduction will not restore a warm served sha gate alone? | Run L1 and L2 first: two legs, no code, and they are the root-cause work rule 55 asks for. Then, if B1 proceeds, take the wide scope in 3.8 (pin + reduction + list normalisation), because the narrow one leaves the gate blocked |
| D2 | Rule 72 sign-off for B1's rounding changes, and what replaces the sha gate | Sign all three changes as "minor or nil quality impact, no operand narrowing"; replacement gate = identical argmax ids with promotion off and the list normalised, plus a divergence count under defaults |
Rule 20 and rule 16 apply: neither is answered here on the operator's behalf.

====================================================================
6. FILE AND LINE INDEX (at HEAD 066c703b8f)
====================================================================
| what | where |
|---|---|
| no atomics pin exists | grep engine/ src/ include/ metal/ sycl/: 0 hits for AtomicsMode, rocblas_set_atomics_mode |
| one BLAS handle, math mode only | nc_engine.cu:5305, :5306 |
| shim branches and handle mapping | include/strata/hip_compat/cublas_v2.h:5, :19-24, :26-31, :43-62 |
| hipBLAS 2.1 atomics API and version | /opt/rocm-6.1.0/include/hipblas/hipblas.h:586-590, :846-848; hipblas-version.h:30 |
| ROCm atomics default and its warning | /opt/rocm-6.1.0/include/rocblas/internal/rocblas-auxiliary.h:75-90 |
| second rocBLAS handle to pin | nc_rocblas_tuning.hpp:307, :397-399; CMakeLists.txt:58 |
| accumulator zeroed per layer | nc_engine.cu:2984, :3000, :3467 |
| accumulator reserve, per sub-chunk | nc_engine.cu:5630 (sT), :5688-5693 |
| six atomicAdd sites | nc_kernels.cu:3983, :4181, :4575-4584, :4667; nc_kquant_kernels.cu:1182, :1369 |
| HIP dead-kernel gate | nc_engine.cu:43-49; nc_kernels.cu:4686-4688; nc_grouped_tokens.hpp:28-33 |
| the store to replace | nc_kernels.cu:4175-4183 (warp reduce :4177, atomic :4181) |
| group width cap that sets n_groups | nc_engine.cu:3271-3272, :3311-3353, :3411-3414 |
| DSA selectors, ticket order | nc_kernels.cu:2934-2946, :3020-3026, :3083-3096; dense-branch gate :2746-2764 |
| DSA consumer order and split count | nc_kernels.cu:3254-3270, :3601-3606, merge :3383-3398 |
| tier split and its drift | nc_engine.cu:2914, :3077-3080, :3167-3171, :3246-3268, :4042-4104 |
| CPU pool determinism and the ticket | nc_cpu_mxfp4.cpp:783, :880, :899-903, :910-1008, :1094-1102, :886-897 |
| temperature 0 is argmax, no rng | nc_sampling.hpp:36-40, :53, :98-99; nc_engine.cu:6924-6926, :7365-7378; nc_kernels.cu:4871, :4883, :4898 |
| MoE + peer stage order | nc_engine.cu:3994-4010, :4012-4031 |
| cold path that must feed the same table | nc_engine.cu:3902-3991, :3943-3959 |
| host tables already uploaded per layer | nc_engine.cu:3421-3427 |
| boot flag names | nc_main.cpp:155 (--promote), :971 |
| W2 evidence | out/nemochonk_window_20261229_..._w2/window_summary.txt:105-142, *_summary.json |
| -0.02 percent and the no-setter finding | journal/nemochonk_qwen38_history_mining_20261229.md items 53, 54, section 2.7 |
| sibling investigation | journal/nemochonk_temp0_nonreproducibility_investigation_20261229.md sections 3.4, 4, 5, 6 |
