NemoChonk dense Q8_0 trunk GEMM path on gfx906, design 2026-12-29
Read-only design lane. No code edit, no build, no boot, no GPU, no prod 8009 contact.
Repo /mnt/srcds/land-nemochonk/merge, HEAD 8c93e80d98 (layer-major super-chunk prefill with A1 stream stats,
S=0 default off), engine tree clean. Timers and measurements were read from the repo and from binary bytes I
scanned; nothing here was verified by build or run unless marked MEASURED. All nc_engine.cu line numbers below
are that commit.

Citation marks used below: CODE = file:line at that commit; EST = arithmetic, labelled; MEASURED = a recorded
sample or log. AS: = journal/nemochonk_gfx906_prefill_kernel_strategy_astra_20261229.md (the Astra roofline and
geometry source; AS:1.2 is its geometry-and-arithmetic section at :72-91, the table that totals the projection
at 3.38490 G params / 55.458 TFLOP). CT = journal/nemochonk_prefill_compute_track_design_20261229.md, revision 5.

Scope question this design answers: CT rev 5 (rank table lines 47-56, dense at rank 4 line 52) puts the dense
trunk GEMMs at 10-15 s/chunk EST (13-19% of the 76.85 s per-chunk prefill budget; the 77.4 s whole-leg figure
that other lanes use is defined at CT:10-11 as whole-leg incl. decode tail, and appears in the table row at :31)
and asks which of five routes to take.
Answer up front: the dense stage is compute-bound, not byte-bound; only changes to the arithmetic RATE move it.
Weights caching (a) cannot, rocBLAS solution tuning (b) can by single digits to ~20%, dp4a int8 (c) can by 5-11x
on the stage, f16 operands (d) by 1.3-1.6x at best. (c) and (d) are ROUNDING changes, both need operator sign-off
before they are even measured; (b) is exact-same-math and needs only the rule-55 sha gate.
Whichever lands, the wall gain is capped at 1.24x, so this track supports 400 tok/s but cannot carry it.

1. WHAT THE PATH ACTUALLY IS TODAY

1.1 Route selection (code fact)
  gfx906 is classified bf16_tc=false, fp32_prefill=true: the generic rule at nc_arch_policy.cuh:46 is overridden for
  Vega20 at :52-55 (nc_is_vega20_arch), reached through nc_device_has_bf16_tc / nc_use_fp32_prefill
  (nc_kernels.cu:70-75). The load line confirms: "AMD Radeon VII, sm_90 FP32-SIMT"
  (out/nemochonk_window_20261229_prefill_config_bundle_w1/b9_120k_engine.log:5-6). The BF16 dense prefill cache is
  therefore skipped by name (nc_engine.cu:6562 "if (!g.has_bf16_tc) continue;").

1.2 Per-linear work (code fact, HEAD nc_kquant_kernels.cu)
  nc_kquant_linear (nc_kquant_kernels.cu:1445) with a Q8_0 W and M > 6 lands in the fp32_pf branch:
    :1565  nc_dequant_to_f32(W.raw -> w_f32)      reads 1.0625 B/param, writes 4 B/param
    :1566  k_kq_bf16_to_f32(A -> a_f32)            reads 2 B/elem, writes 4 B/elem
    :1568  cublasGemmEx(N, M, K, f32, f32, f32, compute FP32, CUBLAS_GEMM_DEFAULT)
    :1572  k_kq_f32_to_bf16(c_f32 -> C)            reads 4, writes 2 B/elem
    scratch need at :1543-1546 = 2*(N*K + M*(K+N)) elements; on undersize the function prints
    "[nc] ERROR: nc_kquant_linear scratch undersized" to stderr and returns without touching C (:1547-1551). The
    log therefore shows it; the GEMM caller does not, and C keeps its previous contents. Any redesign of this
    arithmetic must keep the sizing check honest or a "faster" leg measures stale activations.
  Q8_0 dequant is exact per element: dst = (float)d_w * (float)q_w, d_w an fp16 scale, q_w an int8
  (k_dequant_q8_0, :999-1007). Both factors are exact in fp32, so today's weights in the GEMM are the model's
  Q8_0 values with no extra rounding. Activations are exact bf16 widened to f32. This is the "exact math" the
  operator's constraint protects.

1.3 How often (code fact, corrected in this revision)
  Per chunk, Pass A calls one nc_linear per trunk linear per sub-chunk. In the chunk-major loop and in the
  super-chunk Pass A (:7500-7560, dense calls at :7553 and :7558) the width is the sub-chunk cw, i.e. 8192 at the
  l9a config. Only GDP fuses on this GGUF. Its 6 items (attn_q, attn_k, attn_v, attn_gate, ssm_alpha, ssm_beta,
  :2191-2198) are all Q8_0, so mode 6 is taken and GDP costs 2 calls per layer: fused_in 18528x3072 and out
  3072x1536 (:2802, :2875). DSA does NOT fuse: indexer.proj.weight is F32 in all 8 DSA blocks, and
  gguf_try_upload_linear_stacked returns early with stacked=false on a qtype mismatch (:2141), so both attempts
  (:2263, :2273) fail and the loader lands in the mode-0 arm (:2277-2284, fused_in_mode = 0 at :2278). DSA is
  therefore 7 calls per layer: q 4096x3072, k 256x3072, v 256x3072, indexer.attn_k 128x3072, indexer.proj 4x3072
  (F32), indexer.attn_q_b 512x3072 (:2289), attn_output 3072x4096 (:2286).
    trunk nc_linear calls per chunk = 32*2 + 8*7 + 28*5 + 4*2 = 268
    of which 232 Q8_0 (dequant path) and 36 F32 (28 MoE ffn_gate_inp + 8 DSA indexer.proj, both F32 in the file)
  The F32 36 do not take the Q8_0 dequant branch; they take the F32 branch at nc_kquant_kernels.cu:1493-1515 and
  its own tuning site :1508. Call sites: GDP :2802-2875, DSA :2695-2774, MoE shared/latent :2953-3011 (shared_w1
  :3008, shared_w2 :3011), dense FFN :7225/:7228 (chunk-major) and :7553/:7558 (Pass A), routed up_proj :3834.
  The load line's KQ_lin=393 (counter :2118 and :2170, printed at :6633) reconciles exactly, no gap:
  32*7 + 8*6 + 28*4 + 4*2 + 1 = 393, where GDP 7 = the 6-item stack (counted as items.size() at :2170) + attn_output,
  DSA 6 = the five Q8_0 mode-0 uploads + attn_output (indexer.proj is F32 and is not counted), MoE 4 = the four Q8_0
  of five (ffn_gate_inp is F32), dense 2, head 1 (output.weight is Q8_0). 393 is a load-time count of Q8_0 tensors,
  never the per-chunk GEMM call count; use 268 for calls, 232 for dequant-path calls.

1.4 Shapes and FLOPs (EST from the shape table, code fact; agrees with AS:1.2, the projection total at :91)
  The producer's shape table (tools/hip/tune_rocblas.cpp:273-295, 23 shapes) is the model's own linear list. The
  trunk linears per chunk as loaded on this GGUF (7 per DSA layer, mode 0) are:
    GDP  (32) fused_in 18528x3072, out 3072x1536
    DSA  (8)  q 4096x3072, k 256x3072, v 256x3072, indexer.attn_k 128x3072, indexer.proj 4x3072 (F32),
              indexer.attn_q_b 512x3072, attn_output 3072x4096
    MoE  (28) ffn_gate_inp 512x3072 (F32), shared_w1 4096x3072, shared_w2 3072x4096, latent_down 768x3072,
              latent_up 3072x768
    Dense (4) w1 12288x3072, w2 3072x12288
  Note the DSA fused shape 4740x3072 in the producer table (:273) is never called on this GGUF: it is the mode-5
  stack that fails at :2141. The real DSA Q8_0 shapes are 4096x3072, 256x3072, 128x3072, 512x3072 and 3072x4096,
  and a tuning run must use those. Mode 0 costs more calls (7) but the same FLOPs as the fused form, because the
  fused weight is just the concatenation of the parts.
  Totals over the whole trunk, fused or not:
    params 3.3849 G (3.3408 G Q8_0 + 0.0441 G F32), FLOPs 55.46 TFLOP per 8192-token chunk (2*P*M)
    per-card share 27.73 TFLOP, since blocks are split 0..19 / 20..39 (b9 load line)
  Largest single term: GDP fused_in, 29.84 TFLOP/chunk = 54% of the stage.
  The mode-0 GDP shapes in the same table (gate 1536x3072, alpha 24x3072, beta 72x3072, attn_q/k/v) must NOT be
  added on top of GDP's 18528: gate/alpha/beta sit inside the mode-6 stack (nc_engine.cu:2191-2198; producer
  comment :281). They are the fallback arm taken only if that stack fails, and it does not fail here. Rev 1 of
  this design added them and reached 3.55 G / 58.1 TFLOP; this revision corrects it, ranking unchanged.
  This matches both CT rev 5 line 43 and AS:1.2 (:91, "Projection total 3.38490 / 55.458"): 3.385 G is the
  projection total, while 2.943 G was only the blocks' Q8_0 sum, i.e. an incomplete count and not a competing
  figure. No open question remains.

1.5 Per-chunk memory traffic, per card, at M=8192 (EST arithmetic)
  Bytes per linear = W(1.0625+4 read/write of the dequant, +4 read by the GEMM) + A(2+4+4) + C(4+4+2), with the
  F32 weights costing 4 B/param and no dequant (nc_kquant_kernels.cu:1493-1515). Over the 268 calls at the
  0..19 / 20..39 split:
    W   1.6704 G Q8_0 params/card * 9.0625 + 0.0221 G F32 * 4 = 15.2 GB
    A   3.21 G elem/card (sum of M*K over 268 calls) * 10     = 32.1 GB
    C   4.677 G elem/card (sum of M*N) * 10                   = 46.8 GB
    total 94.1 GB per chunk per card
  Activation traffic is the dominant term and it scales with the NUMBER of calls, which is why the DSA mode-0 split
  (7 calls) costs more than a successful fusion would have: the 268 calls read 3.21 G elem/card, against 2.81 G if
  DSA had stacked into 3 calls (236 total). That difference is 4 GB, 5 ms, still under 0.05% of the stage.
  At a conservative 800 GB/s of the Radeon VII's 1 TB/s HBM2 this is 118 ms per chunk. The stage is estimated at
  10,000-15,000 ms. Therefore backing-store and scratch traffic is about 1% of the stage, and the dequant itself,
  8.5 GB of that 94.1 GB (9%), costs 0.07-0.11% of the stage. This ratio decides options (a) and (e) below.

1.6 Arithmetic rate today (EST)
  55.46 TFLOP/chunk over 10-15 s = 3.7-5.5 TFLOPS for the pair = 1.85-2.77 TFLOPS per card against a 13.8 TFLOPS
  FP32 peak (3840 SP * 2 * 1.8 GHz) = 13-20% of peak. For reference, a well-tuned FP32 SGEMM on this silicon
  reaches roughly 5-6 TFLOPS per card, so the current number is plausible only as a stage estimate; it may be
  2x pessimistic. This is the reason option (D0) below is a measurement, not a change.

2. OPTION A: CACHED DEQUANTIZED FP32 WEIGHTS. RECOMMEND REJECT.

  Exact change: extend the existing leftover-VRAM dense cache (nc_engine.cu:6558-6611, per-stream name list at
  :6586-6600, skip on this arch at :6562) to build a float cache for
  Q8_0 linears on fp32_pf devices instead of skipping them, and have nc_kquant_linear use it when present
  (W.bf16-style field, i.e. a new NcLinearWeight::f32 pointer and a branch at nc_kquant_kernels.cu:1561).

  Quality: exact. Same values as :1565 produces today, only computed once.

  Expected gain, arithmetic: the cache removes the dequant read+write, 1.0625+4 = 5.06 B/param, over the 1.6704 G
  Q8_0 params per card: 8.5 GB, or 10.6 ms at 800 GB/s. Against a 10-15 s stage that is 0.07-0.11%. Nothing else
  changes: the GEMM still reads 4 B/param from HBM, so the 46.8 GB of C traffic and the GEMM itself are untouched.

  Memory cost per card:
    full FP32 cache      = 4x the card's Q8_0 dense parameters = 1.6704 G * 4 B = 6.22 GiB/card, 12.45 GiB on the
                           pair. Do NOT read this off the log's dense= field: the printed dense=3.12 / 3.97 GiB
                           (b9_120k_engine.log:5-6) is placement_.dense_gib, a cudaMemGetInfo delta over ALL of that
                           card's resident weights (nc_engine.cu:5923-5925, plus cached bytes at :6605), not the Q8_0
                           dense parameter bytes. The Q8_0 dense weights themselves are 1.65 GiB/card (1.6704 G *
                           1.0625 B), which is why the log's figure is roughly twice it per card while the FP32
                           cache is 3.8x it.
    headroom available   = 930 / 964 MiB (l9a_120k_summary.json hr2/hr3) = 14.6% and 15.1% of the 6.22 GiB cache.
                           A partial cache of that size removes 14.6% of the 10.6 ms, i.e. 1.5 ms, 0.01-0.015% of
                           the stage. Below noise.
    host-side cache      = 6.22 GiB per card over PCIe 3.0 x16. Measured link spec and the engine's own planning
                           number: 15.75 GB/s peak, ~12 GB/s achievable (journal/engine-optimisation-plan-2026-11-27.md:77-78).
                           6.22 GiB at 12 GB/s = 557 ms per chunk, 52x the 10.6 ms it saves. Strictly worse.

  Files/lines: nc_engine.cu:6558-6611 (cache loop), nc_kquant_kernels.cu:1493-1515 and :1561-1572 (branches),
  nc_kernels.cuh:124-135 (NcLinearWeight). Effort: half a day. Dependencies: none. Verdict: reject on arithmetic,
  not on effort. Record it so it is not re-proposed.

3. OPTION B: rocBLAS SOLUTION TABLE. RECOMMEND FIRST AND CHEAPEST, EXPECT SINGLE DIGITS TO ~20%.

  Already in place (committed): the hook is wired into the live gfx906 branch. nc_kquant_kernels.cu:1567 calls
  nc_tuning::launch(DType::f32, ...) in front of the cublasGemmEx at :1568, so a table reaches the live f32 path
  today with no engine change (commit ba6695123b). The producer takes NemoChonk keys:
  tools/hip/tune_rocblas.cpp:65 (its built-in token buckets are 256/1024/4096/8192), :273-295 (all 23 shapes),
  :332 usage, :598-604 --nc-list. STRATA_NC_ROCBLAS_TUNING keys on M exactly, so the bucket list is only the
  producer's default shape sweep; the M values to measure are chosen with --nc-tokens/--nc-shape (see Files/lines).
  Table format and refusal rules: nc_rocblas_tuning.hpp:1-33, :286-296 (per-device state and mutex),
  :354-368 (launch body, capture check first).

  Quantify the SGEMM share: 1.5 above puts whole-stage memory traffic at 118 ms of a 10-15 s stage, so the
  rocBLAS GEMM is ~99% of the dense stage and a solution-index change acts on essentially all of it. Within the
  chunk it is 99% of 13-19% of the budget, i.e. up to 13-19% of the wall is reachable in principle.

  Can tuning matter at all? Only if rocBLAS's default pick is materially worse than the best solution in the same
  library. Evidence that the library has candidates: the production xnack rocBLAS loads ONE TensileLibrary_gfx906.dat
  (TensileManifest.txt lists exactly that .dat/.co/.hsaco set), and a byte scan of it counts 7755 solution names,
  including type tokens SB 4407, DB 1297, HHS 707, HB 459, HSS 448, I8II 111, BBS 106 (I scanned the file; static
  fact, mapping of token to dtype taken from rocBLAS naming and flagged unconfirmed). So there is a large f32 (SB/DB)
  candidate set on gfx906 and a f16 set (HHS/HSS) as well; /opt/rocm-6.1.0 additionally ships
  TensileLibrary_Type_SS_*_gfx906.co/.dat (16 files) and Type_HH_*_gfx906 (28), but the production library per the
  machine pin is the xnack build, not /opt/rocm-6.1.0.

  Expected gain, arithmetic: with 13-20% of peak today and 35-45% plausible from a better tile, the stage goes
  10-15 s -> 5-7 s, saving 5-8 s of the 76.85 s budget = 6.5-10.4%, i.e. 106.6 -> 114-119 tok/s. It is a table
  file, so the downside is bounded at 0 if the default was already best; --nc-check gives per-key parity before
  any timing.

  Memory cost per card: 0 MiB. Tuned launches reuse rocBLAS's own workspace; the table for this design is 12 distinct
  (N,K) trunk shapes x the 4 M values measured x 1 dtype (f32) = 48 keys, because a key is only {dtype, m, n, k}
  (tools/hip/tune_rocblas.cpp:57) with no call-site field. All 12 shapes are therefore covered by the same 48 keys,
  whichever site issues them: indexer.proj 4x3072 is reached by an F32 weight through :1508 and 512x3072 by both a
  Q8_0 weight (:1567, idx_q_b) and an F32 one (:1508, ffn_gate_inp), and those keys already sit inside the 48. The
  producer's own built-in key list is a superset: all 23 shapes (:273-295) x its 4 default buckets (:65) x 5 dtypes
  = 460 keys (:598-604, commit ba6695123b), of which this model on gfx906 needs only the f32 rows.
  Quality: same math, same f32 operands, different split-K/tile order, so last-bit differences are possible. Gate with
  the rule-55 warm sha comparison, and note the baseline already carries an atomic re-association term, so a
  mismatch is not automatically attributable (W2 plan 5.4 C2).
  Files/lines: no engine edit. Run tools/hip/tune_rocblas.cpp with --nc-tokens 2048,4096,8192,16384 (or an explicit
  --nc-shape f32,M,N,K per shape) over the 12 trunk (N,K) shapes, which on this GGUF are the DSA mode-0 set
  (4096x3072, 256x3072, 128x3072, 512x3072, 3072x4096, 4x3072) and NOT the fused 4740x3072 / 4484x3072 rows.
  Also tune the F32 pair through the :1508 site (indexer.proj 4x3072, ffn_gate_inp 512x3072). 8192 and 16384 are
  not among the default buckets, and 2048 stands in for the default 1024 because the chunk prefills at M = 8192 and
  a 2x super-chunk at 16384. Then --nc-check, then boot with STRATA_NC_ROCBLAS_TUNING=<file>.
  Effort: 1-2 h producer time plus one boot. Dependencies: none; needs the xnack library in LD_LIBRARY_PATH, which
  the launchers already set.
  Risks: exact-key matching means the 120k tail chunk (120005 = 14*8192 + 5317) gets no row (:325-330 note in the
  producer); the tuned path serialises launches per device behind a mutex (nc_rocblas_tuning.hpp:236, :368), which is
  correct for one stream per device but makes any future multi-stream dense work wait.

4. OPTION C: FUSED DEQUANT + INT8 GEMM VIA DP4A. THE REAL LEVER, LARGEST EFFORT. ROUNDING CHANGE.

  Exact change: a prefill-width Q8_0 GEMM kernel that keeps W in Q8_0 (1.0625 B/param, never expanded to FP32),
  reads the activation Q8_1 image (nc_quant_bf16_to_act_img, nc_kquant_kernels.cu:98-125), and accumulates per
  32-element block: isum = sum(q_w*q_a) in int32 via dp4a, then acc += (float)isum * (d_w*d_a). This body already
  exists and already runs in production for decode: warp_dot_q8_0 (nc_kquant_kernels.cu:399-434), reached only from
  launch_kquant_gemv_t (:1378-1397) which caps M at 6 rows and NC at 2/4/6 accumulators. The work is to generalise
  NC to a tile (weight superblock loaded once, reused across 8-32 token rows through shared memory, mirroring
  k_kquant_moe_w1_grouped at :1205-1290) and write bf16 output directly, removing the f32 C round trip.

  Quality: NOT exact. Weight side is exact (W is already Q8_0). The new error is quantising the activation to 8 bits
  per 32-element block with its own f32 scale (the x + K + dsz image layout, nc_kernels.cuh:33-38), so the
  per-block relative error is about 2^-8 on activations that are bf16 (2^-8 mantissa) to begin with. Accumulation is
  integer-exact per block; the cross-block order is the same loop order the decode path already uses. This is
  therefore a rounding change of the same class as (d) and needs operator sign-off, with the mitigating fact that
  decode on this model already takes exactly this error, and the main engine's documented KL for an 8-bit activation
  prompt path is 0.00549 against 0.00621 for the old route (docs/AMD_HIP.md:593, RX 6700 XT, 16 prompts of 2K).

  Expected gain, arithmetic:
    rate: gfx906 has V_DOT4_I32_I8 (engine/include/strata/hip_compat/intrinsics.hpp:32-37, and STRATA_DP4A is already
    the macro in warp_dot_q8_0). One V_DOT4 is 4 int8 MACs per lane per instruction, so the MAC rate is
    3840*4*1.8e9 = 27.6 TMAC/s per card against 6.9 TMAC/s for FP32 FMA (3840*1.8e9 = 6.9 TMAC/s), i.e. 4x.
    55.46 TFLOP/chunk = 27.73 TMAC; at the pair's 55.2 TMAC/s that is 0.50 s, at a realistic 25-40% of dp4a peak
    1.3-2.0 s.
    traffic: W 1.9 GB (Q8_0 read only, nothing written) + F32 0.09 GB, A 14.0 GB (bf16 read 2 + Q8_1 image write
    1.1875 + image read 1.1875, instead of 10), C 9.4 GB (bf16 out, no f32 round trip, instead of 10) = 25.3 GB per
    chunk per card instead of 94.1, a 3.7x cut, 32 ms at 800 GB/s. Also removes about 470 kernel launches per chunk
    (roughly two per Q8_0 linear: the f32 converts).
    stage: 10-15 s -> 1.3-2.0 s, i.e. 5-11x from the same 4x rate ratio applied to a path that today runs at only
    13-20% of the FP32 peak. Saves 8-13 s of the 76.85 s budget = 10-17%, 106.6 -> 119-128 tok/s. This is the only
    option that can take the SGEMM off the rank list instead of shrinking it.
  Memory cost per card: negative. The f32 scratch sized at nc_engine.cu:6001-6005 (the fp32_prefill arm is
  2*(max_linear + Tmax*max_linear_io) bf16 units = 467.7M elements = 892 MiB per card at Tmax 8192 and the
  18528x3072 shape) is no longer needed for the weight side; only the activation image remains, and d_act_q8
  already exists. At roughly 44.6 MiB per expert slot
  (7.15 GiB / 164 slots, b9 load line) 892 MiB is about 20 expert slots per card, so the pair gains ~40 slots.
  Files/lines: nc_kquant_kernels.cu:399-434 (reuse), new kernel beside :730-780, dispatch at :1561-1572,
  nc_kernels.cuh:124-135 and :155-180 (struct, and the nc_kquant_linear declaration), out-format change at the dense
  FFN call sites nc_engine.cu:7553/:7558 (signature only).
  Effort: 2-3 days including parity tooling. Dependencies: none. Risks: wave64 register pressure at NC=16-32
  (warp_dot_q8_0 holds R*NC accumulators plus 4 packed weight words per R), the scratch guard at :1547-1551 (it
  does print to stderr, but returns without touching C) must be re-derived, and the C-output change (bf16 direct)
  touches every nc_linear caller, so the safest landing is a new entry point used only by the trunk, not a change
  of nc_kquant_linear's contract.

5. OPTION D: FP16 OPERANDS (f16-in / f32-out). CHEAPEST ROUNDING EXPERIMENT. PARKED FOR SIGN-OFF.

  Precedent, and why it does not transfer at face value: src/prefill/gemm.cu:589-610 prompt_f16() is
  STRATA_HIP_PROMPT_F16, opt-in, and docs/AMD_HIP.md:593 records +11-14% on an RX 6700 XT, IQ2_XS, 16 prompts of 2K,
  with KL 0.00549 against 0.00621, 8K not measured. That measurement is gfx103x, where rocBLAS ships tuned HH only
  and where there are matrix cores; gfx906 has neither advantage in the same form.
  What gfx906 does have: tuned f16 solution names in the production library (HHS 707, HSS 448 names measured in the
  xnack .dat) and packed f16 FMA at 2x FP32 rate. So an f16-operand SGEMM can be up to 2x the MAC rate, but only if
  the kernel keeps both operands in f16 and accumulates in f32 - which is exactly the HHS/HPA naming.

  Exact change, two variants:
    D-a (f16 in, f16 out): already coded. nc_kquant_kernels.cu:1573-1585 is the existing "sm75" branch: dequant to
    f16, A to f16, cublasGemmEx f16/f16 -> f16 with CUBLAS_GEMM_DEFAULT_TENSOR_OP, then f16->bf16. Reaching it on
    gfx906 needs a toggle around :1561 (fp32_pf) - tens of lines, no new kernel. This is the cheapest rounding
    experiment in the design, and the output rounding (10-bit) is its main precision loss.
    D-b (f16 in, f32 out): the f16_f32 rows already hooked at :1625 and :1713 for the F16-weight special cases; a
    new branch at :1561 that dequantises to f16 instead of f32 and calls with CUDA_R_32F out. Strictly better
    numerics than D-a (no f16 output rounding) and it is the variant the HHS solutions match.
  Quality: rounding change either way. D-b's error is confined to representing the already-quantised weight and the
  bf16 activation in f16: relative 2^-11 = 0.05% per element, well under the model's own 2^-7 Q8_0 weight
  quantisation, plus f16 range limits (65504; docs/AMD_HIP.md:593 names STRATA_F16_RANGE=1 and STRATA_DBG_NAN=1 as
  the checks). D-a adds a 2^-11 output rounding on top. Operator sign-off required before it is even measured,
  which is where the W1 plan already parked it (journal/nemochonk_prefill_bundled_window_plan_20261229.md, B6).

  Expected gain, arithmetic: under the same byte model as 1.5 with the dequant writing and the GEMM reading f16
  (2 B instead of 4), and with the F32 weights and their C convert unchanged:
    D-a (f16 out too, C written f16 then widened) 94.1 -> 55.9 GB (W 8.5, A 19.3, C 28.1), 70 ms at 800 GB/s
    D-b (f32 out kept)                            94.1 -> 74.6 GB (W 8.5, A 19.3, C 46.8), 93 ms at 800 GB/s
  Both are irrelevant amounts, since the stage is compute-bound. The gain is the packed f16 MAC rate: at best 2x,
  realistically 1.3-1.6x on the stage because tile and memory behaviour do not improve, i.e. 10-15 s -> 6.3-11.5 s,
  saving 1-4 s of the 76.85 s budget = 1-5%, 106.6 -> 107-112 tok/s. Worth knowing, not worth a target.
  Memory cost per card: -446 MiB. The scratch need halves (f16 instead of f32 operands at :1543-1546, 892 -> 446
  MiB per card), which returns about 10 expert slots per card.
  Files/lines: nc_kquant_kernels.cu:1561-1572 (new branch), :1573-1585 (existing D-a body), nc_kernels.cuh:124-135,
  nc_arch_policy.cuh:46-58 (do not change the classification; gate it as an engine option instead).
  Effort: half a day including the gate. Dependencies: operator sign-off to measure; rocBLAS table rows for f16/f16_f32
  if it ever becomes default (CT Q7).

6. OPTION E: READ-ONCE / LAYER-MAJOR SYNERGY WITH THE SUPER-CHUNK. RECOMMEND: NO-OP FOR DENSE.

  The super-chunk as implemented does not reduce dense work or dense bytes. Pass A runs the trunk per sub-chunk at
  today's width (nc_engine.cu:7500-7560, dense calls at :7553 and :7558 inside the c0 loop), so at S = 2*chunk each
  dense weight is dequantised twice and each dense GEMM runs twice at half M. Even if the dequant were hoisted to
  once per visit, the saving is the 10.6 ms of option (a) at S = chunk, halved to 5.3 ms at S = 2*chunk. The only
  real synergy would be weight-read amortisation, and the weight read is 1.9 GB/chunk (2.4 ms). Conclusion: the
  dense track and the super-chunk are orthogonal; do not couple them, and do not claim a super-chunk gain on the
  dense stage.
  What the super-chunk does help is MoE expert visits, which is why it stays ahead of this track in the order.

7. RECOMMENDED ORDER, WITH THE ARITHMETIC BEHIND IT

  Budget for every multiplier here: 76.85 s per chunk (CT:9 and :31).
  id  step                                     s/chunk saved     effort  risk      sign-off
  D0  stage timer: dense_ms, deq_ms, gemm_ms,  none (measure)    hours   none      no
      cvt_ms per chunk behind STRATA_NC_STREAM_STATS
  D1  (b) f32 rocBLAS table, M 2048/4096/8192/  5-8 -> 1.07-      1-2 h + 1 boot  low   no
      16384 (not the default buckets),         1.12x wall
      --nc-check first
  D2  (d) f16-in/f32-out arm behind an env      1-4 -> 1.01-     half day low      YES (rounding)
      toggle, parked until signed off           1.05x wall
  D3  (c) dp4a trunk GEMM, bf16 out directly    8-13 -> 1.12-    2-3 days medium   YES (rounding)
                                                1.20x wall
  A   (a) FP32 weight cache                     0.011 (0.014%)   -        -         reject, do not build
  E   layer-major dense synergy                 ~0.005 (0.007%)  -        -         reject, do not build

  D0 first is not bureaucratic: the 10-15 s comes from 55.46 TFLOP/chunk over 10-15 s, i.e. 1.85-2.77 TFLOPS/card
  (1.6), while a plain FP32 SGEMM on this silicon should reach 5-6 TFLOPS per card, which would put the stage at
  ~5.0 s. If D0 shows 5-6 s the whole dense track drops to 7% of the budget and only D1 is worth running.
  Sensitivity on 27.73 TFLOP/card:
    rate/card   3.0 TFLOPS   5.5 TFLOPS   2.0 TFLOPS
    stage       9.2 s        5.0 s        13.9 s
  D1 before D3 because it costs one boot and can only help; D3 because it is the only option that changes the
  arithmetic rate by more than 2x. D2 is cheap information and may be skipped entirely if the operator declines the
  rounding class.

  Ceiling statement, so nobody plans on it: removing the dense stage entirely takes the 76.85 s budget to
  61.9-66.9 s, i.e. 122-132 tok/s, 1.15-1.24x. 400 tok/s is 3.75x and must come from rank 1 (non-GPU wall 40.5%) and rank 2 (MoE
  15-20 s/chunk). The dense track is a supporting track that becomes worth building only after those, and only in the
  D1-then-D3 order above.

8. MEASUREMENT PROTOCOL (reuses the W1/W2 harness, nothing new built)

  Harness (rule 30): out/nemochonk_window_20261229_prefill_config_bundle_w1/{run_boot.sh, run_leg.sh, run_stop.sh,
  run_gate_monitor.sh, run_gpu_sampler.py, collect_table.py, analyze_leg.py, analyze_gpu.py, build_prompt_span.py,
  make_prompt_stamp.py}, with run_boot.sh's hardcoded BIN at line 6 replaced by NC_BIN as the W2 plan requires
  (journal/nemochonk_superchunk_window_w2_plan_20261229.md 6.1).
  Prompts: prompt_8192.json (8226 tokens), prompt_16384.json (16418), prompt_120000.json (120005), max_tokens 16,
  temperature 0, seed 1, >=50-character nonce per measured leg, assert cached_tokens == 0.
  Env every leg: STRATA_NC_STREAM_STATS=1, LD_LIBRARY_PATH=/home/srcds/rocm-gfx906-xnack/lib:/opt/rocm-6.1.0/lib,
  HSA_OVERRIDE_GFX_VERSION=9.0.6, pinned --vram-experts-gb/--host-experts-gb so residency cannot drift between the
  two legs of a pair.

  Sequence:
    D0  one boot, 8k leg only. Pass = the new [nc-stream] fields exist and dense_ms/deq_ms/gemm_ms/cvt_ms sum to
        within 5% of the chunk's GPU-busy span. No speed claim from this boot.
    D1  same binary, one boot, table off then on at 8k, mirrored pair (off, on, on, off) because W1's within-boot
        spread was 1.27x (l1a 52.4 against l1b 66.3); 16k confirmation only if the 8k median gain is >= 5%;
        120k only if 16k confirms. Parity first: --nc-check per tuned key, max relative L2 per key recorded.
    D2  needs sign-off; then 8k pair with STRATA_F16_RANGE=1 and STRATA_DBG_NAN=1 armed, plus the token+KL gate.
    D3  parity first on one fixed prompt through engine/src/nemochonk/hip/nc_tf_probe.cu (TF mode writes
        .tf.bin in the q4_exact layout, nc_tf_probe.cu:1-14), so KL and top-K agreement are comparable against the
        current binary; then the 8k/16k A/B pairs, then 120k.
  Gates: rule 55 warm sha reproducibility (a failure is a bug, not a norm; test warm boots only), tokens+KL for the
  rounding options, per-leg memory (max_rss, min available, swap, per-card VRAM, expert slots from the load line),
  engine VmSwap 0, cached_tokens 0, and one variable per boot.
  Attribution: card2/card3 busy shares from run_gpu_sampler.py plus the D0 stage fields; a dense improvement must show
  up as rising card3 busy and falling dense_ms, not as a wall drop with flat stage times.

9. RISKS

  1. Concurrent lane: the super-chunk work is now committed as 8c93e80d98, so D0's print and D3's call sites can be
     based on it. Other lanes are still active in nc_engine.cu (CT rev 5 lists a working-tree edit of that file at
     its own :80, and records the shipped file as clean at HEAD at :7), so re-read every nc_engine.cu line before
     editing and keep D0/D3 on nc_kquant_kernels.cu plus a short print where possible.
  2. Loud-but-unhandled failure: nc_kquant_linear prints "[nc] ERROR: ... scratch undersized" to stderr and returns
     without touching C (:1547-1551), so a stale C is visible in the log but silent to the caller. Any new f16/int8
     sizing must be re-derived and asserted, or a "faster" leg measures stale activations.
  3. EST without an anchor: the 10-15 s stage is derived from a rate, not measured. D0 exists for this.
  4. f16 range on gfx906: 65504 ceiling; the wide residual streams are f32 so the operands at risk are the GEMM's
     own activations. Use STRATA_F16_RANGE=1 and STRATA_DBG_NAN=1 rather than trusting the shape table.
  5. dp4a register pressure on wave64 with NC>=16 may spill and erase the theoretical 4x; the first D3 measurement
     must therefore report achieved TFLOPS-equivalent, not only tok/s.
  6. ROCm 7.x vs 6.1: every timing here presumes the gfx906 6.1.0 userspace and the xnack rocBLAS. A 7.x build has a
     different solution table and its numbers are not comparable (AGENTS.md machine facts).
  7. Tuning table portability: solution indices are per architecture, per library binary and per exact shape. A table
     produced on another box or against /opt/rocm-6.1.0/lib is refused or wrong; the header's library field exists for
     exactly this (nc_rocblas_tuning.hpp:20-26).

10. OPEN QUESTIONS FOR ORACLE

  Q1  D0's stage timer needs a print in nc_engine.cu, which other lanes also touch. Is one small print acceptable now
      that the super-chunk is committed, or must D0 stay inside nc_kquant_kernels.cu until the file is quiet?
  Q2  Do both rounding options (c) and (d) need the same sign-off, and is the bar "exact math only" absolute or can it
      be met by a token+KL gate? Both are labelled rounding in section 7; (c) is the class decode already takes, (d)
      touches every trunk GEMM.
  Q3  The 10-15 s stage estimate vs a 5-6 TFLOPS/card tuned-SGEMM expectation: should the dense track be re-ranked
      after D0, i.e. may its rank change down to below the DSA indexer if D0 measures ~5 s?
  Q4  Sections 1.3 and 1.4 now resolve the counts from the GGUF itself: 268 trunk calls/chunk (232 Q8_0 + 36 F32) and
      KQ_lin=393 reconciled exactly with DSA mode 0. Confirm that 268 / 232 is the number the other docs should use,
      and that the DSA fused 4740x3072 row should be dropped from the tuning arm list for this model.
  Q5  Should D3's new entry point replace nc_kquant_linear's contract for the trunk, or stay a separate function used
      only by Pass A? Separating it avoids touching every caller and avoids the super-chunk lane.
  Q6  Table shape coverage: is M=5317 (the 120k tail chunk) worth a row, or is the default pick acceptable there?
  Q7  Releasing the ~892 MiB f32 scratch per card (~40 expert slots on the pair) changes residency, a config-level
      change: does that need operator sign-off separate from the code change?
  Q8  If D1 shows no gain, is the committed table producer kept as inert tooling (default off, no table in repo) or
      removed from the W2 plan's arm list?
