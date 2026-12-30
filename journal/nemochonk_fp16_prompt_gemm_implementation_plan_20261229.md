NemoChonk FP16 prompt GEMM on gfx906: implementation plan
2026-12-29, revision 3, approved (fixes oracle defects D1-D13). Read-only design lane. Files written: this
journal and the census scripts plus their TSVs under run/. No engine edit, no build, no boot, no GPU, no 8009/8010
contact, no commit.

Repo /mnt/srcds/land-nemochonk/merge, branch nemochonk-merge, HEAD 066c703b8f (engine committed at 8c93e80d98,
nc_engine.cu unchanged since). Every line number is that tree.

Operator decision implemented: FP16 prompt GEMM is APPROVED as a signed-off rounding arm; dp4a dense is skipped.
Nothing here is timed. Every claim is CODE (file:line), MEASURED (recorded file or library, path given) or EST
(arithmetic, labelled). Where revision 1 of this plan was wrong, section 11 lists the correction.

Citation keys
  DP  journal/nemochonk_dense_prompt_gemm_gfx906_design_20261229.md
  QA  journal/nemochonk_qwen38_prefill_code_audit_20261229.md
  HM  journal/nemochonk_qwen38_history_mining_20261229.md
  PU  journal/nemochonk_prefill_bundled_window_plan_20261229.md

================================================================================================================
0. HEADLINE
================================================================================================================

Land one new branch in nc_kquant_linear, opt-in and default off, with two variants:

  D-a   f16 operands, f16 C, FP32 accumulate, bf16 out    the only variant that can carry dot2 tiles
  D-b2  f16 operands, F32 C, FP32 accumulate, bf16 out    numeric control; measured rate is 1.00 MAC per instruction

Expected effect on the prefill wall: 1.5-3.8%, i.e. 108-111 tok/s at 120k, and the point estimate is 2.4%
(109 tok/s). That is at or below this box's single-pair resolution, so the honest framing is "small, possibly
unresolvable"; see 3.2 for the arithmetic and 8 risk 3 for what that costs a leg.

The plan is cheap (about 40 lines of engine code, every kernel already exists, zero new VRAM) and it is worth running
as a measured arm because the mechanism is verified in the library itself. It is not worth running as a hoped-for
2x: the stage it touches is 6.5% of the chunk on the base used here (13% on DP's longer stage estimate; 3.2).

================================================================================================================
1. WHAT THE LIBRARY ACTUALLY CONTAINS
================================================================================================================

Sources: the production library the engine loads,
/home/srcds/rocm-gfx906-xnack/lib/rocblas/library/. TensileLibrary_gfx906.dat decoded with msgpack is authoritative
for dtypes and for the picker's own search tables; TensileLibrary_gfx906.co disassembled with
/opt/rocm-6.1.0/llvm/bin/llvm-objdump is authoritative for the instruction each kernel emits. Scripts and outputs:
run/nc_rocblas_dat_types.py, run/nc_rocblas_pick.py, run/nc_rocblas_shape_pick.py, run/nc_rocblas_f16_gain.py,
run/nc_rocblas_f16_contrast.py, run/nc_rocblas_f16_kernel_list.sh, run/nc_rocblas_f16_tile_dot2.py, and the files
run/nc_rocblas_f16_isa_census_gfx906.tsv, run/nc_f16_body_census.tsv, run/nc_f16_hhs_kernels.txt,
run/nc_f16_hss_kernels.txt, run/nc_f16_hb_kernels.txt, run/nc_f16_sb_kernels.txt.

1.1 dtypes, exact, from the .dat (7825 solutions, one library, predicate AMDGPU gfx906)

  family  a/b/c/d types             Alik_Bljk names   highPrecisionAccumulate   meaning
  HHS     Half/Half/Half/Half       187               true                      f16 in, f16 out, FP32 accum
  HSS     Half/Half/Float/Float     101               true                      f16 in, F32 out, FP32 accum
  HB      Half/Half/Half/Half       115               false                     f16 in, f16 out, f16 accum
  SB      Float/Float/Float/Float  1527               false                     f32 in, f32 out
  I8II    Int8/Int8/Int32/Int32      28               true                     int8 in, int32 out
  BSS     BFloat16/BFloat16/Float/Float  14           true
  BBS     BFloat16/BFloat16/BFloat16/BFloat16  28      true

  highPrecisionAccumulate is true in both f16 families with F32 output, so it never discriminated HHS from HSS: the
  cType/dType do. DP section 5 implied otherwise; see 9 C1.

1.2 the instruction actually emitted, per family, over Alik_Bljk only

  family  kernels   v_dot2_f32_f16   v_fma_mix_f32   v_fmac_f32   v_pk_fma_f16
  HHS     126       49744            174112          0            0
  HSS      27       0                26512           800          0
  HB       66       0                0               0            59356
  SB     1095       0                0               1246362      0

  Basis: Alik_Bljk only, because that is the contraction order these call sites hit (W row-major with a transposed
  product). Reproduce with run/nc_rocblas_f16_kernel_list.sh, which disassembles the library .co directly and filters
  by name; its default pattern covers every A/B order, so pass _Alik_Bljk_ to match this table.
  Do not confuse this table with the whole-library numbers, which are what the census TSVs hold and which are
  roughly 4x larger because they sum all A/B orders: run/nc_f16_body_census.tsv gives HHS 211936 dot2 + 429216
  v_fma_mix_f32 over 71 family/tile rows, HSS 0 dot2 + 121504 mix + 3392 v_fmac_f32 over 45, HB 215222 v_pk_fma_f16
  over 68, and run/nc_rocblas_f16_isa_census_gfx906.tsv gives the same totals as one row per family. Those TSVs are
  the right source for "what does the library contain"; this table is the right source for "what our call sites hit".

  HHS is a MIXED family and dot2 is NOT a property of the family or of tile width:
    - 126 HHS kernels, 27 of them carry v_dot2_f32_f16, 99 do not.
    - MT128x128x16: 10 kernels, 5 with dot2. MT128x128x32: 5 kernels, 5 with dot2.
    - MT128x64x16 SE: 7 kernels, 0 with dot2. MT64x64x16 SE: 14 kernels, 0 with dot2.
    - Several non-128-wide tiles DO carry dot2: MT32x128x32 SN 2/2, MT64x32x16 SN 3/5, MT32x32x32 SN 2/3,
      MT64x16x16 SN 1/1, MT64x32x32 SN 1/1, MT64x64x32 SN 1/1, MT64x64x8 SN 1/4, MT32x32x16 SN 2/6,
      MT64x64x16 SN 2/6, MT128x128x8 SN 1/1.
    Full per-tile split: run/nc_rocblas_f16_tile_dot2.py output. The suffix matters as much as the tile: every
    dot2 kernel found is SN or the SN-named subset of SE, and MT64x64x16 SE alone contributes 14 dot2-free kernels.

1.3 what the picker chooses for our shapes at M = 8192, and the unit trap in reading it

  Queried the .dat's own search tables. Those tables are keyed in rocBLAS's m,n order as rocBLAS receives them,
  i.e. m = N, n = M (nc_rocblas_tuning.hpp:48-51: op(W) is N x K, op(A) is K x M, "rocBLAS receives them swapped").
  That is NOT the same order as the engine's own tuning table, whose key is the caller's M,N (5.3): the .dat is
  queried m = N, n = M, the table file is written m = M, n = N. Mixing the two is defect D4.
  highPrecisionAccumulate = true because the call passes CUBLAS_COMPUTE_32F.

  shape            N x K        TFLOP   pick at M=8192       tiles in family   dot2-bearing tiles of that shape
  GDP fused_in     18528x3072   29.841  HHS MT128x128x32     5                 5
  GDP attn_output   3072x1536    2.474  HHS MT128x128x16     10                5
  DSA attn_q        4096x3072    1.649  HHS MT128x128x16     10                5
  DSA attn_k         256x3072    0.103  HHS MT128x128x16     10                5
  DSA attn_v         256x3072    0.103  HHS MT128x128x16     10                5
  DSA idx_attn_k     128x3072    0.052  HHS MT128x128x16     10                5
  DSA idx_attn_q_b   512x3072    0.206  HHS MT128x128x16     10                5
  DSA attn_output   3072x4096    1.649  HHS MT128x128x16     10                5
  MoE shared_w1     4096x3072    5.772  HHS MT128x128x16     10                5
  MoE shared_w2     3072x4096    5.772  HHS MT128x128x16     10                5
  MoE latent_down    768x3072    1.082  HHS MT128x128x16     10                5
  MoE latent_up     3072x768     1.082  HHS MT128x128x16     10                5
  Dense w1         12288x3072    2.474  HHS MT128x128x16     10                5
  Dense w2          3072x12288   2.474  HHS MT128x128x32     5                 5
  total Q8_0 switched           54.735

  Two different statements, and revision 1 conflated them:
   A. The picker at M=8192 names an MT128x128x32 or MT128x128x16 kernel for every one of the 14 shapes, with no
      tuning table. That is what the .dat search tables say, and it is solid.
   B. That the named kernel executes dot2 is NOT established for 12 of the 14 shapes. The tables are per tile, and
      MT128x128x16 is 5 dot2 kernels out of 10, so the pick resolves to a tile, not to an instruction. Only
      MT128x128x32 (5/5) is unambiguous, and it covers GDP fused_in (29.841 TFLOP, 55% of the switched work) plus
      Dense w2.
  So the verified case is 55% of the switched FLOPs on a dot2-certain tile. The other 45% sits on a tile family that
  is half dot2 and half v_fma_mix_f32, and G2 exists to measure which one runs.

  Also recorded, because it shapes the danger: a tuned f16 row can move a shape OFF these tiles onto a dot2-free HHS
  kernel and halve it (5.3), and D-b2 cannot reach dot2 at all: HSS has no dot2 in any of its 27 kernels, so its rate
  is 1.00 MAC per instruction by construction, not by tuning.

1.4 the rate this can reach, from measurements on this box
  HM item 30, card 2 alone, gfx906: scalar f32 3.9696e12 MAC/s, fdot2 (v_dot2_f32_f16) 9.5703e12 MAC/s = 2.41x on
  the same silicon with the same compiler. At 2 flop per MAC that is 7.94 vs 19.14 TFLOP/s. That is the ceiling for a
  dot2 kernel, not for the stage.
  The stage itself is much slower than that ceiling: DP section 1.6 measures the dense stage at 1.85-2.77 TFLOPS/card
  and flags 5-6 TFLOPS/card as what a plain FP32 SGEMM should reach. Section 3.2 uses the 5-6 figure, which is the
  one that matches the 10.08 s attribution revision 1 used.

================================================================================================================
2. WHAT IS LIVE TODAY, AND THE EXACT SHAPE OF THE CHANGE
================================================================================================================

2.1 the route that runs now
  nc_kquant_linear (nc_kquant_kernels.cu:1445), Q8_0 weight, M > 6 -> the fp32_pf arm at :1561-1572:
    :1565 nc_dequant_to_f32     :1566 k_kq_bf16_to_f32
    :1567 nc_tuning::launch(DType::f32, ...) in front of
    :1568 cublasGemmEx(CUDA_R_32F x3, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT)
    :1572 k_kq_f32_to_bf16
  fp32_pf comes from nc_use_fp32_prefill (nc_kernels.cu:74), forced true for Vega20 by nc_classify_device
  (nc_arch_policy.cuh:52-55). Do not change that classification: the same struct carries bf16_tc = false and
  nc_linear's W.bf16 branch (nc_kernels.cu:1373) would start taking a bf16 cache arm on gfx906.

2.2 the dead f16 body already in the tree
  :1573-1585 is a complete f16-in/f16-out body: nc_dequant_to_f16, k_kq_bf16_to_f16, nc_tuning::launch(DType::f16),
  cublasGemmEx with CUDA_R_16F and CUBLAS_GEMM_DEFAULT_TENSOR_OP, then k_kq_f16_to_bf16. On gfx906 it is unreachable
  only because fp32_pf is true. cublasGemmEx is hipblasGemmEx (engine/include/strata/hip_compat/cublas_v2.h:63) and
  CUBLAS_GEMM_DEFAULT_TENSOR_OP maps to HIPBLAS_GEMM_DEFAULT (same header :54), so the library's own pick runs.

2.3 sizing
  fp32_pf need at :1543-1546 = 2*(N*K + M*(K+N)), checked at :1547-1551 with a stderr print and a bare return that
  leaves C untouched. The engine allocates it at nc_engine.cu:6001-6010 as
  (max(max_linear_elems, max_deq_elems) + Tmax*max_linear_io) * 2, accumulated at load (:1570-1571, :1662-1663,
  :2079-2080, :2159-2160), and passes fp8_deq_elems at every call site. The 18528x3072 GDP fused_in dominates at
  56.92 M elements. At Tmax = 8192: (56.92e6 + 8192*21600) * 2 = 467.7 M elements = 892 MiB in bf16 units.
    D-a   N*K + M*K + M*N in f16 = 56.92 + 25.17 + 151.76 = 233.9 M elements = 446 MiB
    D-b2  N*K + M*K in f16 plus M*N in f32 = 56.92*2 + 25.17*2 + 151.76*4 = 771 MB = 735 MiB
  Both fit the existing 892 MiB, so the arm costs zero new VRAM and the 930/964 MiB headroom
  (out/nemochonk_window_20261229_prefill_config_bundle_w1/l9a_120k_summary.json hr2/hr3) is untouched.
  Corrected against DP: the arm does NOT return 446 MiB to the expert pool. d_fp8_deq is one shared buffer and
  g_d_gdp_wy borrows it when large enough (nc_engine.cu:6019-6022), so a smaller need frees nothing.
  Reuse across calls is already the design (one buffer per GpuCtx, nc_engine.cu:584, allocated :6010); do not add a
  second buffer and do not allocate per call. The 120k tail runs at M = 120005 - 14*8192 = 5317 and needs less.

2.4 the two variants, exactly, with every kernel and convert named
  One new branch in nc_kquant_linear, ahead of :1561, and DO NOT put it in nc_kquant_linear_f32. nc_kquant_linear_f32
  is reached only by 5 call sites (nc_engine.cu:2960 router logits, :7360, :7618, :7750, :7783 logits/head) and its
  job is F32 output; arming it would move the 36 F32 calls in section 3.1 into a rounding arm for no gain. Its
  floating-point F16-weight path at :1625 already spells the f16_f32 control shape, so nothing is lost by leaving it
  alone.

  D-a, f16 operands, f16 C, bf16 out
    __half* w_f16 = (__half*)deq_scratch
    __half* a_f16 = w_f16 + (int64_t)N*K
    __half* c_f16 = a_f16 + (int64_t)M*K
    nc_dequant_to_f16(W.qtype, W.raw, w_f16, (int64_t)N*K, stream);        // :1435
    k_kq_bf16_to_f16<<<...>>>(A, a_f16, (int64_t)M*K);                     // :1009
    nc_tuning::launch(DType::f16, w_f16, a_f16, c_f16, M, N, K, K, K, N, stream)   // table key is caller M,N (5.3)
      else cublasGemmEx(OP_T, OP_N, N, M, K, &alpha, w_f16, CUDA_R_16F, K, a_f16, CUDA_R_16F, K,
                        &beta, c_f16, CUDA_R_16F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP)
    k_kq_f16_to_bf16<<<...>>>(c_f16, C, (int64_t)M*N);                     // :1024

  D-b2, f16 operands, f32 C, bf16 out
    same two converts into w_f16 and a_f16
    float* c_f32 = (float*)(a_f16 + (int64_t)M*K)
    nc_tuning::launch(DType::f16_f32, w_f16, a_f16, c_f32, M, N, K, K, K, N, stream)
      else cublasGemmEx(OP_T, OP_N, N, M, K, &alpha, w_f16, CUDA_R_16F, K, a_f16, CUDA_R_16F, K,
                        &beta, c_f32, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP)
    k_kq_f32_to_bf16<<<...>>>(c_f32, C, (int64_t)M*N);                     // :1019

  Convert inventory, so no call is left implicit: the arm uses k_kq_bf16_to_f16 (:1009) for operands, then
  k_kq_f16_to_bf16 (:1024) for D-a or k_kq_f32_to_bf16 (:1019) for D-b2. k_kq_f16_to_f32 (:1029) is NOT used by
  either variant; it is only the F16-weight -> f32 path at :1624. Do not reach for it: a third convert would add a
  launch without changing a rounding.

  Watch scope: the F16-weight arm at :1451-1491 already uses the names w_f16/a_f16/c_f16, so keep the new branch
  inside the Q8_0 section from :1542 onward so nothing shadows. Neither variant touches A_act_img, the decode q8_1
  image, or the M <= 6 GEMV path (:1520-1540): decode is unchanged.

2.5 why C stays bf16
  All 268 per-chunk trunk calls (3.1) pass a bf16 C and their consumers are bf16 kernels (nc_clamped_relu2_inplace at
  nc_engine.cu:7227 and :7556, nc_wide_write, nc_wide_read_rmsnorm; declarations nc_kernels.cuh:41-52). Moving C to
  f16 would touch every caller and consumer for no measurable gain, so both variants keep bf16 C and pay the same
  narrowing convert the route already pays: launches per Q8_0 linear stay at 4 (dequant, A convert, GEMM, C convert).

================================================================================================================
3. WHICH SHAPES, AND WHAT THE GAIN IS WORTH
================================================================================================================

3.1 the arm's scope, verified
  Per 8192-token chunk the trunk issues 268 nc_linear calls: 232 on Q8_0 and 36 on F32/F16-special. The 14 Q8_0
  shapes total 54.735 TFLOP; the 36 F32 calls (28 MoE ffn_gate_inp 512x3072, 8 DSA indexer.proj 4x3072) total
  0.724 TFLOP, so the chunk is 55.458 TFLOP and the Q8_0 share is 98.7%. The 36 are excluded above in 2.4 and stay
  exact f32, because routing logits are the one place a rounding change is unreadable (HM item 54).

3.2 what lands on the wall
  Constants: 76.85 s per 8192-token chunk (DP section 7); 106.6 tok/s at 120k (l9a baseline pp_tps); the switched
  work is 54.735 TFLOP per chunk, i.e. 27.37 TFLOP per card.
  Two stage durations are in the record and they are not interchangeable, because the stage duration is exactly what
  the percentage is divided by:
    10.08 s  DP's stage estimate; 27.37 TFLOP / 10.08 s = 2.72 TFLOPS per card
     5.0 s   DP's own rate table at 5.5 TFLOPS per card (DP :311-312), which DP section 1.6 says is what a plain
             FP32 SGEMM should reach on this silicon
  Revision 1 divided the 10.08 s stage by 5.5 TFLOPS/card, which are two different rates for the same stage; that is
  D1. The base used below is 5.0 s: it is the duration implied by the rate DP says is achievable, and it is the
  smaller, safer base. If the stage really is 10.08 s, every percentage below roughly doubles and the arm is worth
  more, not less - which is why D0 in DP is a measurement rather than an assumption.

  gain on the Q8_0 share   stage after   saved      % of chunk budget   120k tok/s
  1.00                     5.00 s        0.00 s     0.0%                106.6
  1.30                     3.86 s        1.14 s     1.5%                108.2
  1.60                     3.14 s        1.86 s     2.4%                109.2
  1.96                     2.57 s        2.43 s     3.2%                110.1
  2.41                     2.09 s        2.91 s     3.8%                110.8

  So 1.5-3.8% of the wall, 108-111 tok/s at 120k, point estimate 2.4% at a 1.6x stage gain. Revision 1 of this plan
  printed 3-6% and 110-114 tok/s by pairing a 10.08 s stage with a 5.5 TFLOPS/card rate; that mixed two
  inconsistent units and overstated the effect by roughly 1.6x. Corrected as D1.
  Note what caps it, on the 5.0 s base used here: that stage is 6.5% of the 76.85 s chunk, so even an infinite
  speedup of the switched work cannot exceed 6.5%, and the measured 2.41x dot2 ceiling delivers 3.8%. On the 10.08 s
  stage the caps are 13% and about 7.6%, which is why the two bases must never be mixed (D1).

3.3 what must not be claimed
  - Not the Qwen3.8 multiplier (HM item 52, 439->744 tok/s on 2x RX 6900 XT). That library is tuned differently and
    RDNA2 has matrix cores gfx906 lacks. Precedent for the switch, never for the ratio.
  - Not 2x of the prefill wall: the ceiling is 2.41x of a stage that is 6.5-13% of it (both bases, 3.2).
  - Not any dp4a comparison. dp4a is skipped by operator decision; it remains faster per instruction (4 int8 MACs vs
    2 f16 MACs) and section 1.3 records that so nobody later reads f16 as the endpoint.
  - Not a per-family rate. Section 1.2 and 1.3B: the rate is a property of the individual kernel, and a table row or a
    library rebuild can move a shape to a dot2-free kernel.

================================================================================================================
4. WHERE THE ROUNDING ENTERS
================================================================================================================

Today the f32 route is exact in DP's sense: Q8_0 dequant is an f16 scale times an int8, both exact in f32
(k_dequant_q8_0, nc_kquant_kernels.cu:999-1007), and the activation is exact bf16 widened to f32.

  (1) weights       exact d_w*q_w rounded to f16 when written. Relative error <= 2^-11 = 4.9e-4, 16x under the
                    model's own Q8_0 quantisation (2^-7 = 7.8e-3). Not the concern.
  (2) activations   bf16 -> f16 is exact in the mantissa (8 explicit bits into 10) for every value in f16's normal
                    range, and inexact only where f16's exponent range is narrower: |x| < 2^-14 goes subnormal at
                    2^-24 granularity, |x| >= 65504 goes inf. Post-RMSNorm rows are unit scale, so the small-value
                    tail is the live case. Identical in both variants.
  (3) C narrowing   D-a rounds the f32 accumulator to f16 (2^-11, inf past 65504) and then to bf16, so 2^-11
                    dominates. D-b2 narrows f32 -> bf16 directly (2^-8), exactly what today's :1572 pays. D-b2 is
                    therefore about 3 bits better on C and D-a is the one that can carry dot2. That trade is the
                    whole decision and belongs in the sign-off, not in a footnote.

  Overflow: clamp_scale is 16.0 (nc_config.hpp:89) and d_clamped_relu2 squares after a tanh clamp
  (nc_kernels.cu:156-161), so operands sit orders of magnitude below 65504 and operand overflow is not the risk. The
  C side is the exposure for D-a, and Dense w2 (K = 12288) is the shape to watch. Do not clamp C: a clamp would hide
  the overflow the token gate is meant to see. Probe it instead, per 4.1.

4.1 range probe, built from mechanisms that already exist
  src/prefill/kernels.cu:56-73 keeps a device-global max and an over-65504 count with atomicMax/atomicAdd plus a NaN
  term; src/prefill/gemm.cu:1340-1350 counts non-finite f16 GEMM outputs. Neither variable exists in the nemochonk
  tree. Mirror the kernels.cu shape: two device globals and a getenv-armed flag in nc_kquant_kernels.cu, updated
  inside k_kq_f16_to_bf16 (:1024) when armed.
  Where to print it: NOT inside print_stream_stats (nc_engine.cu:2436-2452), and NOT inside the stream_stats gate
  either. Both chunk returns wrap their print in the same condition:
    :7387-7390  if (stream_stats_on) { ... impl_->print_stream_stats(T, ...); }
    :7645-7648  if (stream_stats_on) { ... impl_->print_stream_stats(T, ...); }
  So placing the probe "at :7389 / :7647" would inherit exactly the gate that makes [nc-stream] invisible to the W1/W2
  pipeline (out/.../bundle_w1/analyze_leg.py:4,42 parses <tag>_stream.txt for the server's pp/tg line and :44-47 reads
  <tag>_result.txt; neither reads [nc-stream]). Emit the probe line AFTER that block, on the chunk path, armed
  unconditionally when the probe env is set: one line per chunk immediately after :7390 and again after :7648, in the
  same stderr stream the harness already captures. Emit it as its own parseable key=value line and add its parser to
  analyze_leg.py in the same change, rather than assuming an existing parser will see it.

  What the arm does not do: no change to the F32 remainder (2.4); no change to decode (M <= 6 keeps the q8_1 GEMV
  path at :1520-1540); no change to attention, KV or the wide residual streams, which are f32 (nc_kernels.cuh:41-52).

================================================================================================================
5. THE SWITCH, THE TABLE, AND THE PRECONDITION
================================================================================================================

5.1 flag, opt-in, default off
  STRATA_NC_F16_PROMPT_GEMM   unset or 0 = today's route byte for byte; 1 = D-a; 2 = D-b2 (control only).
  Read once per process into a static, cached like the existing knobs (nc_engine.cu:59 boolean, :2848 numeric), never
  a per-call getenv on a path that runs 232 times per chunk. Emit one stderr line at first use naming the dtype taken,
  as STRATA_HIP_PROMPT_F16 does (src/prefill/gemm.cu:592-604), so a leg's log proves its own arm.
  Do not reuse STRATA_HIP_PROMPT_F16: that is the main engine's route with its own table (src/prefill/gemm.cu:589).
  No new CLI flag, because NcEngineOpts is touched by other lanes; mirror it there only if the arm is promoted.

5.2 no policy change
  Do not touch nc_arch_policy.cuh:44-58. The branch condition is (fp32_pf && f16_prompt_on), so the option can only
  add a route on an fp32_pf device and never move a bf16_tc device off its BF16 path.

5.3 the rocBLAS table: key order, and why it is a risk for this arm
  - The table key is {dtype, m, n, k, lda, ldb, ldc} with dtype in {f32, bf16, bf16_f32, f16, f16_f32}
    (nc_rocblas_tuning.hpp:45, :47-51; producer tools/hip/tune_rocblas.cpp:57). m and n in the key are the CALLER's
    M and N, i.e. the rows and columns of C, "exactly as the caller passes them"; nc_tuning::launch performs the swap
    for rocBLAS internally (:48-51). So the arm's rows are written m = M (tokens), n = N (output features), k = K,
    lda = ldb = K, ldc = N, and --nc-shape takes DTYPE,M,N,K in that same caller order (tune_rocblas.cpp:336).
    Revision 1 of this plan said the rows must be written m = N, n = M; that was wrong and would have produced 28
    rows that never match a call. Corrected as D4.
  - The producer already emits f16 and f16_f32 rows for all 23 NcShapes x token buckets x 5 dtypes
    (tune_rocblas.cpp:270-300, dtypes at :299), so no producer change is needed for D-a's rows to exist. Run with
    --nc-tokens 5317,8192: 8192 is the measured chunk and 5317 is the 120k tail, which the default buckets
    (:60: 256,512,768,1024,1536,2048,4096,8192) do not cover.
  - --nc-check (:502-548) is a numeric check only: it replays a table and reports max_abs and rel_l2 per row. It does
    not report rate. The rate measurement lives in nc_run_tuning (tune_rocblas.cpp:558-620). So a table row cannot be
    accepted on --nc-check alone; that is exactly the hole G2 closes.
  - The scope note is stale and must be corrected in the same commit: tune_rocblas.cpp:315-324 and the emitted header
    :578-580 both say the KQ f16 rows are inert on gfx906 because nc_kquant_linear never calls nc_tuning::launch.
    True today, false the moment this arm lands. Add the new fact too: f16/f32-out can only reorder HSS (no dot2 in
    27 kernels), and f16/f16-out can only reorder HHS, where only 27 of 126 kernels carry dot2.
  - Because section 1.3A shows the default pick already names an MT128x128x16/32 tile for all 14 shapes, treat a
    table as a REGRESSION risk for this arm: a tuned row may move a shape onto a dot2-free kernel. Recommendation:
    A/B the arm untuned first, and accept a row only if it also wins on rate, not just on rel_l2.

5.4 atomics pin: a precondition for the measurement, not part of the arm
  hipBLAS allows atomics by default and nothing in this tree sets it, so rocBLAS may pick a split-K solution and the
  routed expert set can move by +-1 between identical sends (HM items 53, 54). Without the pin no token or sha
  comparison around this arm is readable. The API exists:
  rocblas_set_atomics_mode with rocblas_atomics_not_allowed
  (/opt/rocm-6.1.0/include/rocblas/internal/rocblas-auxiliary.h:89), or hipblasSetAtomicsMode with
  HIPBLAS_ATOMICS_NOT_ALLOWED (/opt/rocm-6.1.0/include/hipblas/hipblas.h:588, :846-847), and the shim already
  maps both the handle type and the setter (hip_compat/cublas_v2.h:67 cublasHandle_t = hipblasHandle_t, :68
  cublasSetMathMode = hipblasSetMathMode), so hipblasSetAtomicsMode needs one more line of the same kind. Put it beside cublasCreate / cublasSetMathMode (nc_engine.cu:5305-5306)
  behind its own env (STRATA_NC_ROCM_ATOMICS, default leave-as-is), as its own commit ahead of the arm.
  Cost per HM item 53: -0.02%.

================================================================================================================
6. GATES THAT REPLACE THE RULE-55 SHA GATE (rule 72)
================================================================================================================

The arm is a rounding change, so a warm temperature-0 sha must differ by design and cannot be the gate. Under rule 72
the operator replaces it with a quality gate before and after measurement plus sign-off. In order:

  G0 STATIC (no GPU)   nc_arch_policy_test and nc_unit_test still pass (engine/src/nemochonk/CMakeLists.txt:226,
                       :242). nc_unit_test already runs one process and compares nc_linear / nc_linear_f32 against an
                       fp64 reference at M in {1,4,6,16} over 10 quant types, computing cosine similarity
                       (nc_unit_test.cpp:649-730, reference :701-709, cos :726-728). Add the arm as extra cases INSIDE
                       that same loop body at M = 16, K = 768, and call the branch explicitly for each variant instead
                       of relying on the env: a file-scope static cache would latch the first value in a single
                       process and silently test only one arm. Cheapest correct form: an internal entry point that
                       takes the variant as an argument (env only for production), with the test driving both. Seconds
                       to run, and it catches a wrong dtype, a wrong convert or a transposed operand before any boot.
                       Sizing, checked against HEAD, so the case cannot silently under-size. The test's facts are
                       N = 128, K = 768, M in {1,4,6,16} (nc_unit_test.cpp:660-661) and its scratch is
                       d_deq = ((size_t)N*K + 16*(K+N)) * 4 = (98,304 + 14,336) * 4 = 450,560 B (:683). Note 106,496 B
                       is not the buffer: it is the M-dependent part of that expression,
                       (16*768 + 16*896) * 4 = (12,288 + 14,336) * 4 = 26,624 elements at 4 B/elem, i.e. M*K plus
                       M*(K+N), which is not M*(K+N) alone. The pure M*(K+N) tail on its own is 16*896 = 14,336
                       elements, which is 28,672 B at 2 B/elem and 57,344 B at the test's 4 B/elem. So the buffer
                       holds 450,560 / 2 = 225,280 elements in the 2 B units the scratch check counts.
                       What each arm needs at N = 128, K = 768, M = 16, in the same element units the check uses
                       (nc_kquant_kernels.cu:1543-1546, where need is a count of bf16-sized elements, not bytes):
                         D-a   N*K + M*(K+N) in f16   = 98,304 + 14,336 = 112,640 elements = 225,280 B
                         D-b2  same operands, then C in f32 needs one more element per output than f16 does:
                               112,640 + M*N = 112,640 + 2,048 = 114,688 elements = 229,376 B
                       Both clear the 225,280-element / 450,560 B buffer: D-a with 2.00x headroom, D-b2 with 1.96x.
                       So the edit is the balance check plus the arm cases, not a buffer change.
  G1 ARMING (boot)     the arm's stderr line shows the dtype taken, the atomics line appears, and
                       "[nc] ERROR: ... scratch undersized" (nc_kquant_kernels.cu:1548; the _f32 twin at :1685 is
                       untouched by this arm) appears in NO chunk. That print is the only signal that C was left
                       stale; fail the leg on one occurrence.
  G2 RATE IDENTITY     per shape, establish that the running kernel actually carries dot2, and state the rate.
                       This is the gate that decides whether the arm did anything at all, because 1.2 and 1.3B say
                       the family and the tile do not settle it. Two halves:
                         (a) table rate: run tools/hip/tune_rocblas with --nc-shape f16,M,N,K and --nc-shape
                             f16_f32,M,N,K for the same shape and compare TFLOP/s from nc_run_tuning. If f16/f16-out
                             is not clearly above f16/f32-out on the SAME shape, the pick did not land on a dot2
                             kernel: that is a defect, not a result. --nc-check alone cannot answer this (5.3).
                         (b) engine rate: derive the switched-stage TFLOP/s from a leg and compare against the same
                             shape's f32 arm. Report it per shape, never aggregated, because 55% of the FLOPs
                             (GDP fused_in) and 45% (the MT128x128x16 shapes) are different bets.
  G3 RANGE (8k, 16k)   with the probe armed, max |C| per chunk and the count past 65504. Pass = count 0 on 8k and
                       16k. Gate 120k on this: D-a's exposure grows with M, and a silent inf at 120k wastes 19 min.
  G4 QUALITY           teacher-forced logits, KL and top-1, not a sha. nc_tf_probe writes <id>.tf.bin in the layout
                       engine/tests/qwen4/q4_exact.py reads. The gate definitions are in that script's header
                       (:26-33): GATE-TOP1 >= 99.8%, GATE-KL mean KL < 5e-4, GATE-GREEDY, GATE-NAN, GATE-LONG-*.
                       GATE-QUANTFLOOR is implemented in the --also comparison loop at :705-714: with a second
                       labelled reference, the engine's KL against it must satisfy ke <= 1.5*kf + 1e-4. That is the
                       gate to use: run the same prompts through the exact f32 route (arm off) and through the arm
                       from the SAME binary, label the exact route as the --also reference, and require the arm to
                       pass GATE-QUANTFLOOR. It asks "is the arm materially worse than exact", which is the right
                       question for a signed-off rounding swap. (Revision 1 cited :567-577, which is the tie-aware
                       top-1 computation, not the quantfloor gate. Corrected as D11.)
                       Caveats for the report: nc_tf_probe is not in the standalone CMake project, it builds only
                       from engine/src/nemochonk/hip/CMakeLists.txt:140-142 (recorded in
                       out/window_binaries_20261228/BUILD_NOTES.txt:30-40), so it is a second build; and the q4_exact
                       thresholds are Qwen4-era numbers, a starting bar, not calibrated for this model.
  G5 TEMPO/MEMORY      warm boots only, mirrored off/on/on/off per DP section 8 because of the 1.27x within-boot
                       spread; per leg record max_rss, min available, swap, per-card VRAM and the load line's expert
                       slots. The arm costs 0 new VRAM (2.3), so any slot-count change on either leg is a confound
                       and must be named.
  G6 SIGN-OFF RECORD   D-a's C narrowing (2^-11 into f16 before bf16) is a real extra rounding on top of the operand
                       rounding, while the sign-off in hand says "FP16 prompt GEMM". Name it, or the operator is in
                       fact choosing D-b2, which per 1.3 cannot reach dot2 at all.

================================================================================================================
7. IMPLEMENTATION ORDER
================================================================================================================

 Step 0  Atomics pin, own commit: nc_engine.cu:5305-5306 area, env-guarded (5.4). Validity condition for everything.
 Step 1  nc_kquant_kernels.cu: the new branch in nc_kquant_linear only (2.4), the option reader plus the
         variant-as-argument entry point G0 needs (5.1), and the need/undersize extension so the new route fails
         loudly too. Keep the existing checks at :1543-1551 exactly as they are and add the arm's own requirement
         beside them; never relax them.
 Step 2  The range probe of 4.1 and its print past the stream_stats gate, on the chunk path after
         nc_engine.cu:7390 and :7648 (not inside it).
 Step 3  nc_unit_test.cpp: the G0 cases inside the existing M loop (:649-730).
 Step 4  tools/hip/tune_rocblas.cpp: correct the scope note (:315-324) and the emitted header (:578-580) per 5.3.
 Step 5  Optional table, only after the untuned arm is graded (5.3), reported with per-row rel_l2 from --nc-check
         AND the rate comparison of G2(a). A row that only passes --nc-check is not accepted.
 Step 6  Docs (docs/DETAILS.md or docs/AMD_HIP.md): one paragraph on STRATA_NC_F16_PROMPT_GEMM with the measured
         band and the dot2/mixed-family caveat. Do not document before it is measured.

 Effort: step 1 is about 40 lines because every kernel already exists; steps 1-3 are half a day, step 4 two hours,
 steps 5-6 depend on legs.

================================================================================================================
8. RISKS, EACH WITH WHAT IT COSTS IF IT LANDS
================================================================================================================

 1. The rate arm lands off dot2. This is now the primary risk, not a footnote: 27 of 126 HHS kernels carry dot2,
    MT128x128x16 is 5/10, and 45% of the switched FLOPs sit on that ambiguous tile. A shape that lands on
    v_fma_mix_f32 measures 1.00 and reads as "f16 does not help" when the arm was never on the fast kernel.
    Cost: a whole campaign misread. G2 exists for exactly this, per shape, both halves.
 2. C overflow past 65504 on Dense w2 (D-a only). Cost: inf activations and a wasted long leg. G3 catches it before
    120k; the fallback is to move Dense w2 into the F32 remainder (4 calls, 2.474 TFLOP, 4.5% of the stage), not to
    clamp.
 3. The effect is small and possibly unresolvable. 1.5-3.8% against a 1.5-2% single-pair floor (HM 2.7) and a 1.27x
    within-boot spread. Cost: a leg that cannot decide. Mitigation: mirrored design (G5), per-shape reporting (G2b),
    and do not spend a 120k leg unless 8k and 16k agree and the point estimate clears 2%.
 4. Stale C if a sizing check is relaxed. Cost: a "faster" leg that measured untouched memory. G1 fails the leg; never
    widen the check to make a shape fit.
 5. Table/arm confounding. G4's reference must be the same binary with the arm off, never a dump from an older
    generation; a table's gain must never be attributed to the arm.
 6. nc_tf_probe is a second build. Budget it; the standalone build does not produce it.
 7. Concurrent lanes. nc_engine.cu is shared. Steps 1-3 touch nc_kquant_kernels.cu and nc_unit_test.cpp only; step 0
    and the probe print are two small env-guarded blocks. Re-read every line before editing.

================================================================================================================
9. CORRECTIONS TO THE EXISTING RECORD
================================================================================================================

 C1  DP section 5 maps the families backwards for the f32-out case: it says f16-in/f32-out matches HHS. Decoded from
     the .dat, HHS is Half/Half/Half/Half and HSS is Half/Half/Float/Float, and the picker sends f16/f32-out to HSS,
     which has no dot2 in any of its 27 kernels (1.1, 1.2). So DP's reach-D-b-first ordering buys nothing, and D-a is
     the only variant that can carry dot2. HPA, which DP used to reason about this, is true in both f16 families.
 C2  DP section 5's name counts (HHS 707, HSS 448) count occurrences across ALL contraction orders. The counts here
     (187 HHS, 101 HSS, 115 HB over Alik_Bljk) come from the .dat solution records, and Alik_Bljk is the order these
     call sites hit. Neither count says anything about instruction rate (1.2).
 C3  DP section 5's "-446 MiB, about 10 expert slots per card" is not delivered: the buffer is shared and the WY route
     borrows it (nc_engine.cu:6019-6022), so the arm needs less but returns nothing. Zero VRAM change either way.
 C4  DP section 7's D2 row stands as an effort estimate, with the band restated as 1.5-3.8% of the 76.85 s chunk
     (108-111 tok/s at 120k, point estimate 2.4%), and the sign-off now covering D-a's extra C narrowing.
 C5  The table's scope note (tune_rocblas.cpp:315-324, :578-580) becomes false the moment this arm lands; correct it
     in the same commit (5.3).
 C6  DP's "a 64-wide macro tile under-fills the card" objection does not bind the pick, which names MT128x128x16 or
     MT128x128x32 for all 14 shapes at M=8192 (1.3A). It does bind D-b2, whose HSS picks are MT64x64/64x128/128x96.
 C7  HM item 52's multiplier does not transfer. gfx1030 is not evidence either way: its HH/HPA code object is
     present in /opt/rocm-6.1.0/lib/rocblas/library (TensileLibrary_Type_HH_HPA_..._Alik_Bljk_Cijk_Dijk_gfx1030.co,
     12.7 MB) and contains 34,864 v_fma_mix_f32, with a 488,928-byte Kernels.so-000-gfx1030.hsaco beside it.
     Revision 1 of this plan claimed that card had no f16 GEMM kernels; that was wrong, and the claim is withdrawn.
     What remains true and relevant: that card's f16 route and this card's are different libraries, so its ratio is
     still not ours. Corrected as D2.

================================================================================================================
10. OPEN QUESTIONS FOR ORACLE
================================================================================================================

 Q1  Does the sign-off cover D-a, i.e. an f16 C region with its 2^-11 extra narrowing? Section 1.3 shows D-b2 cannot
     reach dot2 at all, so the choice is "the rounding arm" or "nothing".
 Q2  Dense w2 (K = 12288) is the only real C-overflow candidate. Exclude pre-emptively, or include and gate on G3?
     Recommendation: include, gate on G3, fall back per shape only if G3 fails.
 Q3  Keep D-b2 at all? Recommendation: yes, as the G2(a) witness only (shape-for-shape rate against D-a), never as a
     shipped route: it is the control that proves whether D-a is on a dot2 kernel.
 Q4  Land the atomics pin ahead of the arm as its own commit? Recommendation: yes, it is a validity condition for
     every future A/B on this engine.
 Q5  Does G4 accept a KL from the separately built nc_tf_probe, or must the engine expose the same dump? The W1/W2
     harness has been running the probe route, so I assume yes; confirm.
 Q6  Given 1.3B, is G2 a hard gate (refuse to report a timing for a shape that is not proven on a dot2 kernel) or a
     diagnostic? Recommendation: hard gate for the rate claim, diagnostic for the arm merely running.
 Q7  The 45% of switched FLOPs on MT128x128x16 is the single biggest unknown. Is a 10-minute static-plus-microbench
     step (enumerate that tile's 10 kernels by solution index, then time the pick) worth doing before any engine leg,
     so the arm is only booted once the tile question is settled? Recommendation: yes.

================================================================================================================
11. WHAT EARLIER REVISIONS GOT WRONG (oracle D1-D13)
================================================================================================================

 D1  Attributed 10.08 s to 5.5 TFLOPS/card and printed a 3-6% band. Re-based on 5-6 TFLOPS (the reading that makes
     10.08 s consistent): 1.5-3.8%, 108-111 tok/s. Section 3.2, C4.
 D2  Claimed gfx1030 has no f16 GEMM kernels. False: 12.7 MB HH/HPA .co with 34,864 v_fma_mix_f32, and a 488,928 B
     fallback hsaco. Withdrawn; the non-transfer argument now rests on "different library", not "no kernels". C7.
 D3  Claimed the pick lands on dot2 per shape, and that 128-wide tiles carry dot2 while MT64x64x16 SE does not.
     Half right and overgeneralised: MT128x128x16 is 5/10, several non-128-wide tiles do carry dot2, MT64x64x16 SE is
     0/14, and only MT128x128x32 is 5/5. Sections 1.2, 1.3, risk 1, G2.
 D4  Specified table rows as m = N, n = M. Wrong: the key is caller M,N and launch swaps internally. Fixed in 5.3,
     and G2's --nc-shape spelling now uses the same caller order.
 D5  Placed the branch in nc_kquant_linear_f32 ahead of :1698, which would have pulled the 36 F32 calls into the arm.
     Removed; the arm is in nc_kquant_linear only, with the reason stated (2.4).
 D6  Proposed forcing each arm via the env inside one unit-test process. A file-scope static cache would latch the
     first read. G0 now requires a variant-as-argument entry point and drives both arms inside the existing M loop.
 D7  Put the probe print inside print_stream_stats, which is gated on the stream-stats accumulator and is not parsed
     by the W1/W2 pipeline (analyze_leg.py:4,42,44-47). Moved to the chunk path AFTER the gate closes, at
     nc_engine.cu:7390 and :7648 - not to the :7389 / :7647 calls, which sit inside that same gate. 4.1.
 D8  D-b2's spec omitted its C convert and the _f32 converts. Full convert inventory now named: :1009 operands, then
     :1024 (D-a) or :1019 (D-b2); :1029 explicitly not used. 2.4.
 D9  run/nc_rocblas_shape_pick.py queried the .dat with (M,N,K) while nc_rocblas_f16_gain.py and
     nc_rocblas_f16_contrast.py query (N,M,K), and revision 1 quoted the second without saying so. Fixed at the
     source: shape_pick.py now queries (N,M,K) too, and rerunning it reproduces table 1.3 row for row, including the
     MT128x128x16 vs MT128x128x32 split. The tile ambiguity of 1.3B remains either way. 1.3.
 D10 The census TSVs are whole-library over all A/B orders and do not equal the Alik_Bljk table in 1.2; 1.2 now
     states its basis, states which pattern reproduces it, and lists the whole-library totals it must not be confused
     with. run/nc_rocblas_f16_kernel_list.sh defaulted to run/nc_f16_co_disasm.tmp, a scratch dump this lane deletes;
     it now defaults to the library .co and runs llvm-objdump itself, so it reproduces without any pre-existing dump.
     Rerunning it against the library reproduces table 1.2 exactly (HHS 126 kernels / 49744 dot2 / 174112 mix, HSS 27
     / 0 / 26512 / 800, HB 66 / 59356 pk, SB 1095 / 1246362 fmac).
 D11 Cited q4_exact.py:567-577 for GATE-QUANTFLOOR. That range is the tie-aware top-1. The quantfloor gate is at
     :705-714 and the bar list is :26-33. G4 corrected.
 D12 (second review) G0's scratch arithmetic quoted 106,496 B for nc_unit_test.cpp:683. That is only the M*(K+N) tail
     of the expression; the buffer is ((128*768) + 16*896) * 4 = 450,560 B, i.e. 225,280 bf16 elements. The same
     block also under-counted D-a by 2x, printing 112,640 as bytes when it is the element count (225,280 B). Both
     restated from the real need expression (nc_kquant_kernels.cu:1543-1546): D-a 112,640 elements / 225,280 B,
     D-b2 114,688 elements / 229,376 B, against the 450,560 B buffer - D-a 2.00x, D-b2 1.96x headroom. The
     conclusion (no buffer change) is unchanged. G0 corrected.
 D13 (third review, wording) D12 then called 106,496 B "the M*(K+N) tail". Wrong label: (16*768 + 16*896) * 4 is
     M*K plus M*(K+N), and the pure M*(K+N) tail alone is 16*896 = 14,336 elements, i.e. 28,672 B at 2 B/elem or
     57,344 B at the test's 4 B/elem. The 106,496 figure is right, its name was not. G0 restated as "the M-dependent
     part of that expression ... which is not M*(K+N) alone", with both tail figures given. No number changed.

Files written by this lane: this journal; run/nc_rocblas_dat_types.py, run/nc_rocblas_pick.py,
run/nc_rocblas_shape_pick.py, run/nc_rocblas_f16_gain.py, run/nc_rocblas_f16_contrast.py,
run/nc_rocblas_f16_kernel_list.sh, run/nc_rocblas_f16_tile_dot2.py, run/nc_rocblas_f16_body_census.sh,
run/nc_rocblas_f16_isa_census.sh, and their outputs run/nc_rocblas_f16_isa_census_gfx906.tsv,
run/nc_f16_body_census.tsv, run/nc_f16_hhs_kernels.txt, run/nc_f16_hss_kernels.txt, run/nc_f16_hb_kernels.txt,
run/nc_f16_sb_kernels.txt, run/nc_f16_tile_dot2.txt, run/nc_f16_all_bodies.txt. No engine file modified, nothing
built, no GPU touched, nothing committed. Revision 2 also fixed the two scripts D9 and D10 name, and no other file.