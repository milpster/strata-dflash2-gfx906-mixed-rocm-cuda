NemoChonk DSA indexer and sparse-attention gfx906 path design, 2026-12-29 (rev 1)
Read-only design lane. No code edit, no build, no boot, no prod 8009 contact. Repo /mnt/srcds/land-nemochonk/merge.
All file:line references are HEAD 8c93e80d98, which commits the layer-major super-chunk prefill (+865/-63 in
nc_engine.cu, formerly read from the working tree and marked WT). The WT markers are dropped: every line number below
now resolves in that commit. No number here was produced by a build or a run: gain figures are arithmetic EST, code facts are static analysis.

1. WHAT THE CODE RUNS TODAY ON THIS BOX

No tensor-core path exists here. nc_tc_ok() returns false unconditionally on HIP (nc_engine.cu:41-46), and the two
TC kernels are compiled out behind the preprocessor guard on STRATA_USE_HIP: indexer scorer nc_kernels.cu:2789-2878,
MQA k_mqa_attn_tiled_tc nc_kernels.cu:3428-3558. So every DSA layer runs the portable path only.

  sub-stage            kernel (HEAD lines)                        shape launched at T=8192
  indexer score        k_dsa_indexer_scores_vec :2724-2785        grid ((max_kv+7)/8, 32), 128 threads (:3117-3118)
  selection            k_dsa_radix_topk :2885-2947                grid (32), 256 threads, one block per query row (:3135)
  selection (decode)   hist11/find11/emit11/finish11 :2951-3098   only when T==1 and max_kv>8192 (:3123-3133), never in prefill
  sparse MQA           k_mqa_attn_mqa16 :3172-3293                grid (T*1, n_splits=1), 512 threads (:3600-3611)
  sparse MQA (other)   k_mqa_attn_split :3316-3373, merge :3375-3405   head_dim!=256 or n_heads%16!=0, not this model
  WY (GDP, 32 layers)  k_gdp_wy_prepare :1885, cublasSgemmStridedBatched :2265-2268, k_gdp_wy_factor :1977,
                       k_gdp_wy_seq2 :2153-2217

Call sites: run_dsa_mixer nc_engine.cu:2680-2768. The indexer is called in 32-row query tiles, IDX_TILE=32
(nc_engine.cu:573), so 8192/32 = 256 score+select calls per DSA layer per chunk, 2048 per chunk over 8 layers,
each with pos_start = base + t0 (:2747-2756). Attention is one call for the whole chunk with sparse_ptr = d_idx_topk
(:2763-2766). WY is entered from run_gdp_mixer (:2851-2857) at T>=wy_min_t, which is 512 here because HIP
reports gfx906 as sm_90 (:2846).

Model geometry, read from the pack this box serves (tools/gguf_reader.py on
NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf) and nc_config.hpp:54-60,465-468:
40 blocks, 8 DSA (head_count_kv==1 at blocks 3,7,12,17,22,27,32,37), 16 Q heads, head_dim 256, n_kv 1,
indexer 4 heads x 128 key_length, top_k 2048, layer_norm_epsilon 1e-6.

2. WHERE THE TIME GOES (arithmetic, per chunk of 8192 at 120005 total tokens)

Anchor: measured 106.6 tok/s at a prefill budget of 76.85 s/chunk (8192 tokens; 77.4 s is the whole-leg figure
including the decode tail, journal/nemochonk_prefill_compute_track_design_20261229.md:10, :31). Source
out/nemochonk_window_20261229_prefill_config_bundle_w1/
legs_table.csv l9a_120k; b9_120k_engine.log line 3 confirms chunk=8192, kv=bf16. Oracle ranking: indexer 5-8 s,
attention+WY 2-4 s (compute-track design :30-31).

ARITHMETIC BASIS, stated once because two depths are in play. All FLOP and byte figures below use the LATE-CHUNK mean of
115909 valid positions (a full 8192-row chunk ending at 120005), not the whole-prompt mean of 60003
(journal/nemochonk_gfx906_prefill_kernel_strategy_astra_20261229.md:110). Thus score work here is 7.78 TFLOP and
950-983M workgroups, where the astra table lists 4.027 TFLOP and 492M workgroups (astra:93, :327) for the 60003 basis.
Both sets are consistent; they answer different questions. Per-chunk stage times must use the late-chunk basis because
that is where the 5-8 s is spent.

  sub-stage   work per chunk                     compute floor   read floor   current EST   share
  score       7.78 TFLOP, 1.77 TiB key reads,    0.58 s          2.29 s       4.5-7.5 s     ~6-9%
              950-983M workgroups, 128 thr     @13.4 TF/s      @850 GB/s
  topk        28 GiB score writes + 170 GiB       -             0.23 s       0.2-0.3 s     under 0.4%
              reads (6 scans per row)
  MQA         2.20 TFLOP, 128 GiB KV reads       0.16 s          0.16 s       1.5-2.5 s     ~2-3%
  WY          2.11 TFLOP (main products),        0.16 s           -           0.8-1.5 s     ~1-2%
              2 cublas calls x batch 6144 = 12,288 GEMM problems per layer

Derivations:
  score FLOPs  2*T*8*4*128*mean_pos = 2*8192*8*4*128*115909 = 7.78 TFLOP
  score reads  per layer T*mean_pos*256 B = 8192*115909*256 = 226 GiB (one 256 B key row per row/key pair); x8
               layers = 1.77 TiB = 1.94 TB. mean_pos is the late-chunk 115909; on the whole-prompt 60003 basis the
               same expression gives 117 GiB per layer and 0.92 TiB total
  score blocks per call = 32*(max_kv+7)/8 ~ 463k at mean depth; x256 calls x8 layers = 950M/chunk (983M with per-call
               rounding at fixed 120k); each block is 8 keys x 1 row x 4 heads = 32 MAC per lane
  score intensity 7.78 TFLOP / 1.94 TB = 4.0 FLOP/B against a gfx906 FP32 ridge of 13.4 FLOP/B at 1 TB/s, so memory-bound by 3.4x
  topk traffic  rows*8*mean_pos*4 B*(1 write + 6 reads) = 198 GiB
  MQA FLOPs    4*T*8*16*256*2048 = 2.20 TFLOP; KV reads T*8*2048*1024 B = 128 GiB = 137.4 GB, because K and V are two
               separate 512 B rows (ROW_BYTES=512, nc_kernels.cu:3198 with the k and v loads at :3235-3237), so 1024 B
               per selected position; the 16 heads share each row through LDS (:3201-3247), not 16 separate reads
  WY FLOPs     per layer 6144*(128*96*128 + 96*192*96)*2 plus the sequential products = 66 GFLOP; x32 = 2.11 TFLOP

Conclusions that drive the design:
  1. The indexer's 5-8 s is the SCORE pass. Selection arithmetic puts k_dsa_radix_topk at 0.2-0.3 s/chunk, and the
     binding term is traffic, not per-call latency: 198 GiB of score traffic at 850 GB/s is 0.23 s, while a
     latency-only bound of about 20 us per call x 2048 calls is 0.04 s and does not bind. Per call: 32 blocks of 256
     threads, 6 full scans of avg 116k floats, about 2.7k iterations per thread, plus a 4x256-step serial bin search;
     only 32 blocks on 60 CUs. Both are static analysis; A1 has no per-stage timer for it (the compute-track A1
     field list has no indexer or attention column).
  2. The score pass sits at 31-51% of its own read ceiling and 8-13% of FP32 peak (both on the late-chunk basis of the
     ARITHMETIC BASIS note). Both terms are dispatch- and latency-shaped, not FLOP-shaped: 950-983M workgroups, each
     producing four 128-term dots with a 4-step XOR butterfly and 15 of 16 lanes idle at the accumulate (:2755-2778).
  3. MQA is latency-bound: 1.5-2.5 s against a 0.16 s read floor and a 0.16 s compute floor, with the 128 GiB read
     itself only 0.16 s. WY is compute/latency-bound: 0.8-1.5 s against a 0.16 s floor. So the headroom in both is
     instruction and dependency quality, not bandwidth; their combined floor (0.32 s) is not the target, the
     2.3-4.0 s of critical-path latency is.
  4. Nothing in this path can be made faster with int8 because both operands are BF16 activations and the result is a
     softmax weight or a top-k selection. See section 5.

3. LEVERS

| id | exact change | files:lines | expected gain (arithmetic basis) | quality | effort | deps |
|---|---|---|---|---|---|---|
| D1 | Tiled indexer score: replace the 8-key/1-row block with a 32-key x 4-row block. 256 threads, 4 groups of 64; each group loads a 32x128 BF16 key tile (8 KiB) once into LDS and walks 4 query rows x 4 heads out of it. Keep the logical 16-lane dot, the 8-element order, the XOR 8/4/2/1 reduce, fmaxf(0,dot) then fmaf(w,relu,total) and the head order unchanged | nc_kernels.cu:2724-2785 (kernel), :3117-3118 (grid); LDS budget check | Key reads /4 and workgroups /16: 1.94 TB to 486 GB, 950-983M to 59-61M blocks. Intensity 4.0 to 16.0 FLOP/B, above the 13.4 ridge, so the pass stops being read-bound. Target 1.6-2.6 s against 4.5-7.5 EST: saves 2-5 s per chunk | bit-exact on the score array if the reduction order is preserved, so the same selected set and the same index order (selection is a separate kernel and untouched) | 1.5-2 d | none |
| D2 | Deterministic multi-block-per-row top-K: give each query row 4 blocks (128 blocks per call instead of 32) and reuse the integer histogram reduction already in hist11 (k_dsa_hist11 :2951-2968 with k_dsa_find_bin11 :2970-3011) for T>1. Keep the strict-greater then equal two-phase emit of :3013-3028 and the existing 11-bit bound | nc_kernels.cu:2885-2947, :3123-3137 | Fills 60 CUs instead of 32: up to 2x on a 0.2-0.3 s stage, so 0.1-0.15 s saved, but only against the part that is
CU occupancy; the 0.23 s traffic floor is untouched by occupancy. Small absolute, but it lands with D1 and removes the per-call launch tail that 2048 calls per chunk pay | selected SET identical (same ordered-u32 keys, same strict > then == rule); the index ORDER inside the threshold tie is already non-deterministic today (atomicAdd position at :2931-2946), so D2 either preserves that or makes it deterministic, see Q3 | 1 d | D1 for the same call shape |
| D3 | MQA latency diet: double-buffer the 8-key K/V LDS tiles (s_k and s_v are single-buffered at :3205-3206 with two barriers per tile, :3242 and :3270), stage the sparse index row into LDS instead of __ldg inside the per-key loop (:3242-3243, :3246), and split the 16-head block into two 8-head blocks to double resident CTAs (KV reads x2 = 256 GiB per chunk = 0.27 s at 1 TB/s, still small against the 1.5-2.5 s EST) | nc_kernels.cu:3172-3293, :3600-3611 | The key loop is unroll-1 (:3241) with a serial dependency chain through m_max, alpha and l_sum (:3248-3270). Hiding the tile load and re-reading indices from LDS removes the per-tile stall: EST 1.1-1.8 s against 1.5-2.5 s, saves 0.4-0.7 s per chunk. Arithmetic ceiling stays 0.16 s | bit-exact: prefetch and LDS staging change no arithmetic; each head's reduction and the online-softmax order stay as they are | 1 d | none |
| D4 | Fuse score and histogram: compute the ordered-u32 key inside the score kernel and atomicAdd into 4 per-row coarse histograms in LDS, so the radix's 6 full-array scans collapse to one boundary pass. Needs the score array kept, or stored as u32 keys, for the emit pass | nc_kernels.cu:2724-2785 and :2885-2947 replaced by one kernel; LDS 4 rows x 2048 bins x 4 B = 32 KiB per block, which costs occupancy (see risk row) | Removes about 170 GiB of score re-reads (0.2 s) and 2048 launches; on top of D1 the remaining EST is 0.1-0.2 s, so best case 0.3-0.8 s per chunk. Worth building only after D1 measures | same set, same rule; fused histogram counts are order-independent integers | 2 d | D1, D2 |
| D5 | WY measurement first, then batching only: NCX_WY_PROF already splits prepare, gram, factor, wu and loop (nc_kernels.cu:2262-2266, :2320-2349) and must be validated for two-card event ownership before any timing is trusted (astra:337). Only if gram and wu dominate, change the strided-batched shape or fold the two SGEMMs into one prep product | nc_kernels.cu:2224-2316; nc_engine.cu:2846-2857 for the wy_min_t=512 gate | Unknown until profiled. 2.11 TFLOP at a 0.16 s floor against 0.8-1.5 s EST leaves room for 0.3-0.6 s per chunk, unanchored | a fused SGEMM changes the FP32 accumulation order, so NOT exact; only the cublas shape and stream work is exact | 0.5 d profile, 1-2 d change | profile first |
| D6 | Packed-dot in the score and MQA dots | nc_kernels.cu:2755-2778, :3247-3268 | 2x on MAC issue slots only: score worst case 0.58 to 0.29 s floor, MQA 0.16 to 0.08 s floor. Both stages are latency- and read-bound today, so the realistic wall gain is near zero until D1 and D3 land | NOT exact: FP32 association changes. BF16 to FP16 is value-exact in this model's range, but the sum tree is not, and selection can flip at the top-k boundary. Needs operator sign-off | 1 d | D1 or D3, plus sign-off |

Recommended order: D1, then D3, then D2, then measure; D4 and D5 only if their timers justify them; D6 parked
pending sign-off.

4. KERNEL SHAPES AT ctx 262144 / 120005-token prompt / chunk 8192 (all from the launches)

| item | value |
|---|---|
| indexer K cache | per DSA layer max_ctx*128 BF16 = 64 MiB (alloc nc_engine.cu:1314); 8 layers = 512 MiB |
| DSA K+V cache (bf16) | per layer 2*262144*256*2 = 256 MiB; 8 layers = 2.0 GiB (row layout nc_kernels.cuh:228-235) |
| score scratch | 32 rows x max_ctx x 4 B = 32 MiB per card (alloc :5654) |
| score call | T=32, max_kv = pos_start+32, grid (15001..32768, 32), 128 threads, 4 heads, 128 dims |
| score calls per chunk | 8 layers x 256 tiles = 2048 |
| topk call | 32 blocks x 256 threads, 4 histogram passes plus 2 emit passes over avg 116k floats |
| MQA call | T=8192, grid (8192, 1), 512 threads, n_splits=1, topk 2048; uint4 s_k[8][32] and s_v[8][32] are 4 KiB each, 8 KiB LDS total (nc_kernels.cu:3201-3202) |
| MQA workgroups per chunk | 8192 x 8 layers = 65,536, against 950-983M for the score pass: about 15,000x fewer blocks, 4x more work each |
| WY call | per layer two cublasSgemmStridedBatched calls, batch 6144 each (12,288 GEMM problems: (128,96,128) gram and (96,192,96) wu), then k_gdp_wy_seq2 grid (8,24) x 320 threads for the sequential part |
| WY workspace | nc_gdp_wy_workspace_bytes = chunks*24*sizeof(GdpWyBlock); the struct is 97,409 floats = 380.5 KiB by field sizes, aliased on d_fp8_deq or d_idx_scores (nc_engine.cu:5993-6006) |

5. dp4a AND INT8: VERDICT FOR THIS PATH

The gfx906 hardware dp4a branch exists and is Oracle-approved (engine/include/strata/hip_compat/intrinsics.hpp:32-37,
commit 478a4f1358, parity 0/16384). Toolchain check on this box: /opt/rocm-6.1.0/llvm/bin/llvm-mc encodes
v_dot4_i32_i8 and v_dot8_i32_i4 for -mcpu=gfx906, and rejects v_dot2_f32_bf16 with "instruction not supported on this
GPU". Note docs/AMD_HIP.md:745 still says gfx906 has no packed byte arithmetic; that line is stale with respect to
478a4f1358 and must not be used to argue against a design.

It cannot be used in the DSA path, and not for a performance reason:
  - indexer score and MQA both dot BF16 activations. Truncating either operand to int8 changes every score, so the
    top-2048 set changes, so the attention output changes. That is a quality change, not a rounding detail.
  - an exact int8 decomposition would need mantissa splitting plus per-block exponent alignment, and the block sum
    would still have to reproduce the existing per-element fmaf sequence. Same conclusion the strategy journal already
    reached (astra:288-305): integer exactness is not FP32 evaluation-order equivalence.
  - even if it were exact the payoff is capped: the score pass is read-bound at 4.0 FLOP/B and MQA is latency-bound,
    so int8 issue rate is not the limiter.
The only int8 dot already in the engine is the T<=6 Q8_0 GEMV decode path (astra:303); prefill on this box reports
KQ_exp=0 and SK=0 (b9_120k_engine.log:3), so it does not run in prefill either.

6. EXPECTED WALL EFFECT, AND WHY THIS IS NOT THE 400 PATH

Base: 120005 tokens = 14.649 equivalent 8192-token chunks x 76.85 s = 1125.75 s of prefill, against a measured TTFB
of 1126.42 s (astra:46-47). The 0.7 s gap is the whole-turn overhead outside the 14.649 factored chunks: the partial
tail window and the decode tokens, so no single term is claimed for it.
Deleting 1 s of chunk wall gives 106.6*76.85/(76.85-1) = 108.0 tok/s.
  D1 alone (2-5 s)                    76.85 to 71.9-74.9   109-114 tok/s
  D1+D2+D3 (2.5-5.9 s)                76.85 to 71.0-74.4   110-115 tok/s
  plus D4, D5 best case (2.5-6.9 s)   76.85 to 70.0-74.4   110-117 tok/s
400 tok/s needs 76.85 to 20.6 s, i.e. 56.3 s removed. This design's ceiling is about 7 s. Ranks 4 and 5 of the Oracle
ranking are 7-12 s of a 76.85 s chunk; deleting both entirely yields about 130 tok/s (astra:367 gives 111.3 for a 2x
indexer alone). State it plainly: the DSA design is a cheap low-risk 2-10% while ranks 1-3 are worked, not a path to the target.

7. MEASUREMENT PROTOCOL

Gate 0, instrumentation (blocks acceptance): A1 STRATA_NC_STREAM_STATS (commit 978ef768ae, nc_engine.cu:59 and
:2429-2448) has no per-stage GPU time. Add, under the same switch and only when it is set, four cudaEvent pairs per
DSA layer (idx_score, idx_topk, mqa, wy) accumulated into NcStreamStats and printed on the existing one-line-per-chunk
print. No behaviour change when unset. This lands first, because today's 5-8 s and 2-4 s are EST.

Every leg: STRATA_NC_STREAM_STATS=1, same boot, pinned --vram-experts-gb/--host-experts-gb, one card pair, warm engine.
  Phase 1  8k and 16k A/B pairs, current against change, 3 legs each. Gate: score-array bit-exactness (D1) or
           selected-set identity (D2), plus the same temp-0 reply sha on a warm engine (rule 55).
  Phase 2  120k pair at chunk 8192. Report idx_score_ms, idx_topk_ms, mqa_ms, wy_ms, chunk_wall_ms, pp tok/s and the
           card2/card3 busy shares from run_gpu_sampler.py, so a gain is not read as a scheduling artifact.
  Phase 3  KL and top-1 against the same 120k prompt for anything not bit-exact (D6, fused WY), with the operator's
           gate. Selection changes must be counted: compare the top-2048 set per row, not only logits.

Existing regression coverage to run on the gfx906 build before and after (nc_unit_test.cpp, compiled as HIP at
engine/src/nemochonk/CMakeLists.txt:137): test_dsa_radix_topk_and_mqa :202, test_mqa16_and_256k_dsa_topk :927,
test_dsa_indexer_tc_parity :1888 (its vec-against-tc comparator is the right harness for D1, with the reference
pointed at the old vec kernel), test_dsa_kv_quant_parity :2268. Syntax-only check without linking:
run/compile_check_nc_engine_gfx906.sh.

8. RISKS

| risk | why | guard |
|---|---|---|
| no baseline stage timer | every gain in section 3 is EST off a FLOP model and one 5-8 s / 2-4 s ranking; the 950-983M-workgroup figure is static analysis of the launch shape, not a measured dispatch cost | Gate 0 timers before any acceptance leg |
| tie order is already non-deterministic | k_dsa_radix_topk writes with atomicAdd on a position counter (:2931-2946), so the index order inside the threshold tie can vary run to run, which perturbs the online-softmax sum order. Unconfirmed static analysis, not reproduced by a run | decide with Oracle (Q3) whether D2 fixes the order, a small exact change that would also make prefill temp-0 sha reproducibility real, or preserves the current behaviour |
| LDS and VGPR budget | D4's 4 rows x 2048 bins is 32 KiB of the 64 KiB per CU, so at most 2 blocks/SM instead of 4; a 512-bin coarse histogram (8 KiB) avoids that at the cost of one extra boundary pass. D1's 8 KiB key tile plus 4 rows fits, but gfx906 launch_bounds(512,2) on MQA is already register-limited at 8 accumulators plus 8 kv plus 8 vv per lane | keep D1 at 256 threads, and check occupancy with --save-temps before quoting a gain |
| super-chunk interaction | super-chunk keeps sub = max_chunk (nc_engine.cu:7404) so these shapes are unchanged, but a layer-major visit runs 8 sub-chunk indexer calls back to back per DSA layer, which changes L2 residency and may change the score pass's effective bandwidth | measure D1 with and without super-chunk |
| packed-dot quality | BF16 to FP16 is value-exact in range, but the pairwise sum is a different association and the selection is discrete | D6 stays parked until sign-off; count selection flips |
| WY fused SGEMM | changing the FP32 accumulation order of the Gram and WU products changes the state recurrence | no fused WY without sign-off; the exact levers are cublas shape and stream only |

9. OPEN QUESTIONS FOR ORACLE

Q1 Is D1's 4-row x 32-key tile the right first step, or is a 32-row x 8-key tile better because it keeps the current
   grid.y semantics and only adds an LDS key tile (less code, one key read per 32 rows instead of per 4)?
Q2 May D1 change the score pass from 128 to 256 threads per block, or must the block shape stay identical for the
   bit-exactness argument to hold? The reduction per query is thread-local, so it should be free, but confirm.
Q3 Is the existing tie-order nondeterminism in k_dsa_radix_topk (:2931-2946) a defect to fix in D2, or the intended
   contract? Rule 55 treats a failing temp-0 reproducibility gate as a bug, and this looks like its mechanism.
Q4 Does the indexer need a per-call timer at 32 rows, or is one event pair per DSA layer per chunk enough to separate
   score from selection?
Q5 Should the score pass write ordered-u32 keys instead of floats so that a fused histogram (D4) needs no second pass
   over the scores? It changes the scratch dtype only, not any value.
Q6 For D5, may the two WY cublasSgemmStridedBatched calls be merged into one batched call with a shared descriptor, or
   does that reorder the sums enough to need sign-off?
Q7 Is the stale line in docs/AMD_HIP.md:745 (no packed byte arithmetic on gfx906) inside this lane's scope to correct,
   given commit 478a4f1358 and the llvm-mc encoding check above?
Q8 Does the acceptance gate for D1 need the KL and top-1 check as well as bit-exact scores, given that identical
   scores guarantee identical selection and therefore identical attention inputs?