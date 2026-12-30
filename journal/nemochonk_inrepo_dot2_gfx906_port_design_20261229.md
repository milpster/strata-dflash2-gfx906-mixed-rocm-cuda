NemoChonk in-repo dot2 GEMM port to gfx906: design and lever ranking, 2026-12-29
Read-only design lane. No engine edit, no build, no boot, no GPU, no port 8009/8010 contact, no commit.
The only file written is this one. Repo /mnt/srcds/land-nemochonk/merge, branch nemochonk-merge, HEAD 84d8e9b0f7
(engine 8c93e80d98; git diff 8c93e80d98 HEAD -- engine/ is empty, so every engine line number below is live).

Answers the rank-2 recommendation of journal/nemochonk_alternative_rocblas_libraries_investigation_20261229.md:244-248
("port the in-repo gemm_f16_dot2 to gfx906 behind a default-off switch"), and compares it with
(a) tools/hip/nc_dense_gfx906.hip (OpenAI kernel, compile-only) and (b) rocBLAS f16 HHS LocalDotLayout-2 selection.
The parallel lane's journal/nemochonk_rocblas_f16_hhs_dot2_call_path_design_20261229.md does not exist on disk at
the time of writing (checked), so (b) is answered here from the library census files only.

Labels: CODE = file:line at that commit; MEASURED = a recorded number from a named file; DERIVED = arithmetic on
measured numbers, shown; EST = a model, labelled.

Citation keys
  ALT  journal/nemochonk_alternative_rocblas_libraries_investigation_20261229.md
  DP   journal/nemochonk_dense_prompt_gemm_gfx906_design_20261229.md
  FP   journal/nemochonk_fp16_prompt_gemm_implementation_plan_20261229.md
  KER  journal/nemochonk_gfx906_custom_dense_gemm_kernel_20261229.md
  W3   journal/nemochonk_w3_window_plan_draft_20261229.md
  G    journal/nemochonk_quality_gate_design_20261229.md
  P    run/nc_alt_pr_gfx906_gemm.hip.h (local copy of Strata PR #11999 engine/src/prefill/gfx906_gemm.hip.h, 517 lines)
  O    tools/hip/nc_dense_gfx906.hip (260 lines) and its build gate tools/hip/build_nc_dense_gfx906.sh
  N    engine/src/nemochonk/ncx/ncx_hip_gemm.cuh (807 lines)
  W2   out/nemochonk_window_20261229_nemochonk_superchunk_stream_stats_and_rocblas_table_w2/

================================================================================================================
0. HEADLINE, BEFORE THE DESIGN
================================================================================================================

1. The premise this design was commissioned on is 3.6x too pessimistic in the wrong direction. The dense trunk
   GEMM stage is DERIVED at 2.81 s per card per chunk (3.66 percent of the 76.85 s chunk), not the 10-15 s
   (13-19 percent) that DP:13-20 and CT rev 5 carry. The per-shape rocBLAS f32 times that give this are MEASURED,
   on this box, on this library, at M=8192, and are already on disk in the W2 evidence directory. Section 1.
2. Consequence: every dense-GEMM lever on the table, including the port, is worth 1.0-1.7 percent of the prefill
   wall (section 8's table; the hard ceiling with all dense GEMMs free is 3.7 percent). That is at or under this box's own measurement floor (FP:3.2, HM 2.7: one pair cannot resolve under
   1.5-2 percent).
3. PR #11999's gemm_f16_dot2 is NOT materially different from the OpenAI kernel: same LDS layout, same wave64
   thread mapping, same accumulator geometry, same double buffering. It is the same design, parameterized, plus
   int8 machinery the dense f16 path does not need. Porting both would be straight duplication (rule 62).
   Section 4.
4. Neither of them is materially better than the dot2 GEMM rocBLAS ALREADY SHIPS for gfx906: 27 kernels, all
   LocalDotLayout 2, macro tiles up to MT128x128x32, and the picker lands on a dot2 tile for all 14 real shapes
   at 1.94-1.97 MAC per instruction per shape, 1.96 flop-weighted (FP:1.3, MEASURED from the library's own
   selection tables; the 1.96-1.97 in ALT:139 is the flop-weighted pair). A hand-written
   128x64 tile is 2.00 MAC/instruction, i.e. 1.5-3 percent better on the static instruction mix and worse on
   tiling. Section 3.
5. Recommendation: the best next dense lever for W3 is NOT a port. It is (i) the 0-code three-way tool
   measurement, and (ii) Route A / FP arm B6 (f16-in/f16-out call layout), which is a TEN-LINE CONDITION CHANGE on
   an already-written, already-compiling dead branch (nc_kquant_kernels.cu:1573-1585), not a kernel. The port stays
   parked with an explicit trigger condition. Section 8 and 9.

================================================================================================================
1. THE STAGE THE PORT WOULD BE OPTIMISING (corrected denominator)
================================================================================================================

1.1 What is measured
  W2/rocblas_table/tune_stdout.txt and the emitted table nemochonk-rocblas-gfx906-m8192.txt carry, for 12 trunk
  (N,K) shapes at M=8192, dtype f32, the rocBLAS default-pick time on one Radeon VII, from an engine-free tuner
  linked against the production library (/home/srcds/rocm-gfx906-xnack/lib/librocblas.so.4.1, version
  4.1.0.cefa4a9b-dirty). These are the shapes the engine actually calls, at the width the engine actually uses.

1.2 The stage, per card per chunk (DERIVED = MEASURED ms/call x calls/card)
  Call counts per chunk are DP:1.3 (32 GDP x 2 calls, 8 DSA x 7, 28 MoE x 5, 4 Dense x 2 = 268), halved per card
  by the 0..19 / 20..39 block split (MEASURED, b9 load line).

  shape N x K     calls/card   ms/call   s/card   TFLOP/s
  18528 x 3072        16        89.14    1.4263    10.46     GDP fused_in
  3072 x 1536         16         7.02    0.1123    11.01     GDP attn_output
  4096 x 3072         18        21.03    0.3785     9.80     DSA attn_q + MoE shared_w1
  3072 x 4096         18        23.27    0.4189     8.86     DSA attn_output + MoE shared_w2
  512 x 3072          18         4.35    0.0783     5.92     DSA idx_q_b + MoE ffn_gate_inp (F32)
  768 x 3072          14         6.50    0.0910     5.95     MoE latent_down
  3072 x 768          14         3.44    0.0482    11.24     MoE latent_up
  256 x 3072           8         2.23    0.0178     5.78     DSA attn_k, attn_v
  128 x 3072           4         1.10    0.0044     5.85     DSA indexer.attn_k
  12288 x 3072         2        59.40    0.1188    10.42     Dense w1
  3072 x 12288         2        58.62    0.1172    10.55     Dense w2
  4 x 3072             4         0.357   0.0014     0.56     DSA indexer.proj (F32)
  total                                   2.8131 s  9.86 avg

  FLOP cross-check: the same table sums to 27.73 TFLOP per card per chunk, which is EXACTLY DP's independent
  27.73 figure. The call counts, shapes and FLOPs of DP:1.3-1.4 are therefore confirmed; only its RATE assumption
  was wrong.

1.3 Why DP's 10-15 s is not usable
  DP:1.6 derives the 10-15 s from 55.46 TFLOP/chunk over an assumed 3.7-5.5 TFLOP/s for the PAIR, i.e.
  1.85-2.77 TFLOP/s per card, "13-20 percent of peak". The measured rate is 9.86 TFLOP/s per card FLOP-weighted
  and 10.46 on the largest shape = 71-76 percent of the card's 13.83 TFLOP/s FP32 nominal (3840 lanes x 2 x
  1.801 GHz). The small-N shapes (512, 768, 256, 128 wide) run at 5.8-5.9 TFLOP/s, which is where the "low
  efficiency" impression comes from, but they are 6 percent of the FLOPs.
  Do not use 1.85-2.77 TFLOP/s/card again without measuring it. DP:1.6 already asked for exactly this
  measurement (its D0); this section supplies the arithmetic from data that has since landed, and D0 in W3
  should confirm it in-loop.

1.4 What the denominator does to every dense claim
  budget per chunk (DP:7, W3:9-31)                76.85 s
  dense GEMM stage, per card                      2.813 s  = 3.66 percent
  of which Q8_0 weights, i.e. what Route A reaches 2.733 s = 3.56 percent
  of which F32 weights (512x3072 0.0783 + 4x3072 0.0014)  0.0797 s = 2.83 percent of the stage
  single largest term, GDP fused_in               1.426 s  = 50.7 percent of the stage
  dequant + convert traffic around the GEMMs      ~0.12 s  (DP:1.5, DERIVED) = 4 percent of the stage
  Stage ceiling if the GEMMs became free          76.85 -> 74.04 s, 106.6 -> 110.7 tok/s, 1.038x

  So the WHOLE dense track, not just this port, is a 1.038x wall lever. ALT:246-247's "+26-29 percent prompt
  throughput" analogue (P's PR claim, not reproduced) belongs to a different engine, a different model and a
  different dense share; it does not transfer and must not be used to size this.

================================================================================================================
2. WHAT GFX906 ACTUALLY PROVIDES (the numbers a port must beat)
================================================================================================================

2.1 Silicon (MEASURED, ALT:157-167, docs/bench-results/2026-12-25-gfx906-glimmer-step0-dot-throughput)
  v_dot2_f32_f16 (fdot2)   9.5703e12 MAC/s = 19.14 TFLOP/s = 69.2 percent of the dot2 peak (27.66 TFLOP/s)
  scalar f32 FMA           3.9696e12 MAC/s =  7.94 TFLOP/s = 57.5 percent of the FP32 peak
  v_dot4_i32_i8 (sdot4)    2.0162e13 MAC/s = 2.11x fdot2, 5.08x scalar
  These are kernel rates from a microbenchmark, not library rates and not GEMM rates.

2.2 The library already runs at 71-76 percent of FP32 peak on the real shapes (section 1.2).
  That is the number that matters: a dot2 kernel cannot claim the 2.0x instruction ratio as a gain, it can only
  claim whatever fraction of the 27.66 TFLOP/s dot2 peak it reaches, divided by the 9.86 TFLOP/s that rocBLAS
  already delivers. At the microbenchmark's own 69.2 percent of dot2 peak that ceiling is 19.14/9.86 = 1.94x;
  at a realistic GEMM efficiency of 55-65 percent of dot2 peak it is 1.2-1.5x.

2.3 Hardware budget for any port (gfx906 / Vega20, the constraints that bind)
  LDS                    64 KiB per CU, up to 64 KiB per workgroup
  VGPR file              65,536 dwords per CU (256 per lane maximum)
  wavefront              64 lanes; 4 SIMD per CU, 16 lanes per SIMD, so one wave occupies a SIMD for 4 cycles
  waves per CU           up to 40 (10 per SIMD); 4 waves per SIMD is the latency-hiding target
  VALU peak              64 lanes/cycle/CU = 128 MAC/cycle with dot2, 1 issue per lane per cycle
  LDS bandwidth          ~128 B/cycle/CU, i.e. 1.0 B/MAC at the dot2 VALU limit is the break-even point
  no MFMA, no WMMA, no bf16 unit (ALT:114-120)
  Blocks/CU for a 256-thread (4-wave) block: min(65536 / (256 x VGPR), 65536 / LDS_bytes).
  VGPR 64 -> 4 blocks (16 waves/CU, 4/SIMD); VGPR 96-128 -> 2 blocks (8 waves); LDS 12.8 KiB -> 5 blocks;
  LDS 24 KiB -> 2 blocks; LDS 32 KiB -> 2 blocks.

================================================================================================================
3. THE THREE CANDIDATES, SIDE BY SIDE
================================================================================================================

  property           N k_gemm_fdot2_64_r2        P gemm_f16_dot2<8,4>        O nc_dense_dot2_gfx906     rocBLAS HHS MT128x128x32
  file                N:594-712                   P:93-198                    O:67-101                   library, ISA906 asm
  tile               64x64, K step 32             128x64, K step 32           128x64, K step 16          128x128, K step 32
  threads / waves    256 / 4                     256 / 4                     256 / 4                    256 / 4 (TT8_8, WG8_8)
  accs per lane      4x4 = 16                    8x4 = 32                    8x4 = 32                   8x8 = 64
  LDS per buffer     4,352 B (A) + 4,352 B (W)    8,192 B (X) + 4,096 B (W)   6,400 B (A+W in one Panel) not published, est 16-32 KiB
  LDS total          sa[2][16][68] + sw[2][16][68]  sx[2][2048] + sw[2][1024]   tile[2] = 2 x 6,400 B      unknown
  both operands,      = 17,408 B = 17.0 KiB         = 24,576 B = 24 KiB          = 12,800 B = 12.5 KiB
  2 buffers          (N:592 prints 17.4 KiB for it) (P:28-31: LDS_X=2048, LDS_W=1024 dw)
  blocks/CU (LDS)    3                            2                           5                          n/a
  blocks/CU (VGPR)   4 at <=64 VGPR                4 at 64 VGPR                4 (MEASURED 64 VGPR)       n/a
                     (N:595 asks 256,2 explicitly) (P:93 asks waves_per_eu 2, no VGPR cap stated)
  -> blocks/CU       3  (12 waves, 3/SIMD)        2  (8 waves, 2/SIMD)        4  (16 waves, 4/SIMD)       library pick
  LDS bytes per MAC  1.00                         0.75                        0.75                       ~0.50
  VALU vs LDS        marginal (1.0 = break-even)  25 percent LDS headroom     25 percent LDS headroom    widest tile, most headroom
  MAC per dot2       2.00                         2.00                        2.00                       1.94-1.97 per shape,
                                                                                                            1.96 flop-weighted (FP:1.3)
  static dot2        256 per 32-K step            16*TM*TN per 32-K step      288 total (MEASURED count) 4160 per kernel
  arch gate           RDNA2 only, N:21-23          __gfx906__ already in the   __gfx906__ hard error      already chosen by the
                      FDOT2 excludes gfx906        guard at P:16-21             guard at O:7-9             picker for all 14 shapes
  host gate           hip_arch_gen()==10, N:720-730,  launch<TM,TN> at P:200-206  nc_dense_gfx906() at O:103  none needed
                      launch only for gen==10/11/12                              (M%128==0 required)
  partial M           yes (t>=M guards)            yes (t>=T guards)            NO, M%128 enforced, rejects      yes
  tail chunk M=5317   yes                          yes                          5317 (41x128+69)                 yes
  Q8_0 dequant fused  yes (load_w_unpack N:632-660) no                           no                            no
  fp32 C out          yes (templated OutT)         yes (float* Y)               yes (float4 stores)           no, HHS is f16 out
  ADD (beta=1)        no                           yes (P:89, 193-198)          no                            n/a
  L2 swizzle (SW)     no                           yes (tile_of<SW>, P:66-78)   no                            yes (WGM8)
  split-K             no                           yes for int8 only            no                            yes (some solutions)
  compiled for         never for gfx906, no gates   never compiled anywhere      gfx906, PASS, static gates    production binary
  gfx906 on this box
  build evidence      none                         none                         MEASURED O, KER:28-46          MEASURED census

  3.1 O's measured build evidence (KER:26-46, re-read today from its artifacts)
    tools/hip/build-nc-dense-gfx906/nc_dense_gfx906.notes: group_segment_fixed_size 12800,
    private_segment_fixed_size 0, sgpr 20, sgpr_spill 0, vgpr 64, vgpr_spill 0, wavefront_size 64.
    .isa: 288 v_dot2_f32_f16, 0 other MAC instructions, 27 ds_read_b128, 2 s_barrier, 8 global_store_dwordx4.
    Build gate (O:40-66) fails the build on any of: vgpr > 64, wave != 64, lds != 12800, dot2 != 288, any
    other_mac, ds_read_b128 != 27, barrier != 2, stores != 8, or any of its 9 groups of 32 dot2 not holding
    exactly 8 distinct accumulator rows x 4 distinct columns (which is what catches the operand-aliasing
    miscompile KER:36-45 records).
    This is the only artifact in the family where the kernel shape is machine-checked rather than claimed.

  3.2 The library column is the one that matters, and it is not a fallback
    run/nc_f16_hhs_kernels.txt: 126 kernels, 27 carry dot2 (2,112 or 4,160 dot2 each plus 128 mix), all 27 are
    the LocalDotLayout 2 (LDL2) asm kernels; the tiles are MT128x128x{8,16,32}, MT64x64x{8,16,32}, MT32x128x32,
    MT32x32x{16,32}, MT64x16x{16,32}, MT64x32x{16,32}.
    run/nc_f16_hss_kernels.txt: 27 kernels, 26,512 v_fma_mix_f32, 800 v_fmac_f32, ZERO dot2, ZERO LDL2.
    So: (b) in the task ("rocBLAS f16 HHS LocalDotLayout-2 solution selection") is the HHS family and is the same
    lever as FP arm D-a / B6. The f16/f32-out (HSS) family has no dot2 code at all in this library, which means
    FP's D-b2 control arm is rate-neutral BY CENSUS, not by measurement, and any f16_f32 tuning row can only
    reorder one-MAC kernels.

================================================================================================================
4. IS PR #11999 MATERIALLY DIFFERENT FROM THE OPENAI KERNEL? NO.
================================================================================================================

Same design, line for line, in the parts that matter:
  LDS layout            both store [k-pair][row] dwords, so one ds_read_b128 yields 4 rows of one k-pair
                        (P:6, P:79-86 vs O:48-53). Same transposition, same padded pitch trick.
  thread map            both 256 threads = 16x16, 4 accumulator rows 64 apart and 4 consecutive columns:
                        P:196 "t = t0 + si*64 + ty*4 + i" vs O:95 "m = m0 + row + (i&3) + (i>>2)*64".
  wave64 use            both are wave64-correct; P:33-48 spells it out (lane = tid & 63, half a wave writes 32
                        consecutive rows of one k-pair, 32 distinct banks), O achieves the same by construction.
  double buffering      both alternate two LDS panels with one barrier per K step and issue the next step's
                        global loads into registers before the current step's math (P:113-133 vs O:79-92).
  epilogue              both write 4-wide output vectors with partial-tile guards (P:160-196 vs O:94-101).
Real differences, all parametrization:
  tile size and K step  P templated TM/TN with KP=16 k-pairs fixed (P:28-31); O fixed 128x64 with 8 k-pairs.
                        At TM=8,TN=4 the tile is identical to O but the K step is 32 instead of 16, which DOUBLES
                        the LDS footprint (24 KiB vs 12.8 KiB) and halves occupancy on gfx906 (2 blocks/CU vs 4).
                        P's Cfg would need a code change, not an instantiation, to match O on this card.
  scheduling controls   P exposes PF (one or two fragment register sets), ILV (sched_barrier placement) and SW
                        (L2 walk order), P:90-158; O has one hard-coded choice plus a sched_barrier.
  epilogue options      P supports beta=1 (ADD) and per-row int8 scales; O supports neither and does not need them.
  int8 machinery        P:210-517 is a complete W8A8 gemm_i8_dot4 with block/row scales, split-K, quantize_i8.
                        None of it is used by a dense f16 path. O has no int8 at all.
So P is O generalized, with a bigger default K step and 300 lines of int8. Neither changes the arithmetic, the
instruction mix (both 2.00 MAC/dot2) or the LDS/register shape. Porting both would be duplicate work (rule 62).
If exactly one is used, use P as the source (templated, ADD, SW, and a wave64-aware loader already written) and
keep O as the MEASUREMENT tool (it is the only one with a build gate that fails loudly).

================================================================================================================
5. THE PORT ITSELF: WHAT IT NEEDS
================================================================================================================

5.1 Target configuration for gfx906
  tile                  128 x 64 (TM=8, TN=4), 4 waves per block, 32 accumulators per lane
  K step                16 (KP=8 k-pairs) -- NOT P's KP=16, see 4 above; this is the one code change from P
  LDS double buffered   2 x (8x132 + 8x68) dwords = 12,800 B, padded pitch 132 / 68 to keep ds_read_b128
                        bank-conflict free at 32 rows per half wave
  registers             <= 64 VGPR per lane, 0 spills, private 0 (the budget O already meets)
  occupancy             4 blocks/CU = 16 waves/CU = 4 waves/SIMD (VGPR-bound, LDS has one spare block)
  LDS traffic           0.75 B per MAC, so 96 B/cycle at the dot2 VALU limit against ~128 B/cycle available
                        -> VALU-bound with ~25 percent LDS headroom. A 64x64 tile is exactly at break-even
                        (1.00 B/MAC) and should not be the default. A 128x128 tile halves LDS traffic (0.50
                        B/MAC) but needs 64 accs -> 96-128 VGPR -> 2 blocks/CU = 8 waves/CU, which is the
                        register cliff ALT:186-188 warns about. Offer it as an option, never as the default,
                        and check it with --save-temps for spills before quoting anything.
  partial tiles         M clamped per 128-row group (tail chunk M=5317 = 41x128+69); N clamped per 64 or 32;
                        K must be a multiple of 32 (all 12 shape K values are: 3072, 1536, 768, 4096, 12288)
  output                template the store on bf16 and float, so the dense trunk can keep its bf16 C (all 268
                        call sites pass bf16 C, DP:2.5) and skip the f32 round trip

5.2 Work list, in dependency order
  1  move the source out of run/ (untracked) into engine/src/prefill/ as a header, keeping the namespace; P is
     517 lines of device code with no engine dependency
  2  make KP a template parameter (or set it to 8) and instantiate <8,4> for gfx906; add the
     __launch_bounds__(256, 4) form, because P:93 uses amdgpu_waves_per_eu(1 or 2), which is an RDNA-style
     occupancy hint and must not be assumed to do the same thing on gfx906
  3  arch gate: P:16-21 already lists __gfx906__ in the dot2 guard; N:21-23 does NOT, and N's host side
     (hip_arch_gen N:720-730, dispatch N:773-786) has no gfx906 case at all. A port through N needs a new
     generation value (9) in both places, plus a Vega20 entry in ncx_arch.hpp, which today has NO Vega20 or
     gfx9 arch class at all (only RDNA2/3/3.5/4 and the NVIDIA classes). A port can bypass all of that by
     living in nc_kquant_kernels.cu instead, which is the smaller change.
  4  host launcher: grid (ceil(N/64), ceil(M/128)); refuse and return false on M<=0, N<32, K%32, or non-16-byte
     aligned pointers, so the caller falls back to rocBLAS instead of running something wrong
  5  operand production: reuse the existing kernels -- nc_dequant_to_f16 for the Q8_0 weights
     (nc_kquant_kernels.cu:1435) and k_kq_bf16_to_f16 for the activation (:1009). Both are already the D-a
     prologue. Fusing the Q8_0 dequant into the W load (as N:632-660 does) removes, per card per chunk, the
     f16 write plus the f16 read of the Q8_0 weights: 2 x 1.6704 G params x 2 B = 6.68 GB (3.34 GB written +
     3.34 GB read; the 1.9 GB figure in DP:1.5 is the compressed Q8_0 read, which the fused path still pays).
     At 800 GB/s that is 8.35 ms = 0.011 percent of the 76.85 s wall: NOT worth the extra path.
  6  scratch: reuse the existing per-GpuCtx buffer (nc_engine.cu:6001-6010, 892 MiB at Tmax 8192 per FP:2.3).
     f16 W 56.92 M elem + f16 A 25.17 M elem + bf16 C 151.76 M elem, x 2 B =
     108.6 + 48.0 + 289.5 MiB = 446.1 MiB for the largest shape (18528x3072 at M=8192), inside the existing
     892 MiB sizing. No new allocation, no expert slots lost. This matches FP:2.3's D-a figure of 446 MiB exactly,
     which is the same W-f16 + A-f16 + C-f16 arithmetic with C at 2 B per element.
  7  dispatch site: in nc_kquant_linear, ahead of the fp32_pf arm at nc_kquant_kernels.cu:1561, behind a new
     env (STRATA_NC_DENSE_DOT2, default off), condition (fp32_pf && gfx906 && Q8_0 && M>6 && shape guards).
     Do not touch nc_arch_policy.cuh:42-55 (FP:5.2): the flag adds a route, it must not move any classification.
  8  failure policy: any launch error, shape refusal or scratch shortfall must fall through to the existing
     rocBLAS f32 call and print once. The existing scratch guard (:1547-1551) prints and returns WITHOUT
     touching C, so stale activations are silent to the caller (DP:9 item 2); the new path must not add a
     second way for that to happen.
  9  build gates, copied from O:40-66 rather than reinvented: vgpr <= 64, spill counts 0, wave 64, LDS == 12800,
     every MAC instruction is a dot2, ds_read_b128 count, barrier count, and the 32-distinct-pair check that
     catches the operand-aliasing miscompile KER:36-45 records.
  10 parity tool: the compare harness already exists in O (O:136-232: seeded inputs, poison guard, rel_l2 <= 1e-4,
     max_abs <= 1e-3 x max(max_abs_ref, 1e-3), FP64 spot checks). Reuse it; do not write a second one.

5.3 Effort and what it is bought with
  steps 1,2,4,9,10 are 4-6 hours of compile-only work in a W3 slot, and produce: a gfx906 dot2 GEMM with
  machine-checked occupancy and a correctness harness. That is real and it is cheap.
  steps 3,5,6,7,8 are the engine wiring: 1.5-2 days including the build and a dispatch-count check.
  Neither step measures a rate; step 10 measures parity only.

5.4 The dot2 VALU rate question, answered rather than assumed
  v_dot2_f32_f16 is one instruction per lane per cycle on gfx906, giving 2 MAC where v_fmac_f32 gives 1. Under
  the 128x64 tile's 0.75 B/MAC LDS budget the kernel is VALU-bound, so the port's absolute ceiling is the dot2
  peak, 27.66 TFLOP/s per card, and its realistic band is 55-70 percent of that (15-19 TFLOP/s) against the
  9.86 TFLOP/s rocBLAS already delivers -> 1.5-1.9x on the stage, 1.2-1.4x for a first cut that has not been
  tuned against Tensile's macro-tile and L2 swizzle.

================================================================================================================
6. WHAT THE PORT CANNOT DO
================================================================================================================

  dense stage under each arm, per card per chunk (DERIVED from section 1.2, rocBLAS f32 = 9.86 TFLOP/s stage)
  arm                                   stage s   stage TFLOP/s   saved s   percent of 76.85   tok/s at 120k
  today: rocBLAS f32 (live path)         2.81       9.86           0.00      0.0                 106.6
  Route A / D-a HHS at 1.4x              2.01      13.8            0.80      1.0                 107.7
  Route A / D-a HHS at 1.9x              1.48      18.7            1.33      1.7                 108.5
  in-repo dot2 port at 1.4x              2.01      13.8            0.80      1.0                 107.7
  in-repo dot2 port at 1.9x              1.48      18.7            1.33      1.7                 108.5
  every dense GEMM free                  0.00       inf             2.81      3.66                110.7
  Note the last row: even a perfect dense kernel buys 1.038x of wall. W3 already records that one pair cannot
  resolve 1.5-2 percent (FP:3.2, W3:1), so rows 2-5 are not measurable with the current harness at 8k, and a
  leg that lands at 1 percent must be reported as at the floor, not as a win.

  Therefore the honest statement of what the port is for: it is not a speed lever, it is a RATE LEVER WITH A
  NUMERICS ARGUMENT (section 7). It exists to get D-a's two-MAC rate without D-a's f16 C rounding. If D-a's
  quality signature is accepted, the port has no reason to exist at all.

================================================================================================================
7. QUALITY IMPLICATIONS, ARM BY ARM
================================================================================================================

  arm                        W and A rounding                 C rounding                     gate
  today (f32 exact)          none (Q8_0 dequant is exact:     f32 -> bf16, 2^-8               none, it is the baseline
                             f16 scale x int8, both exact)
  Route A / D-a (HHS)        f16: relative 2^-11 = 4.9e-4,    f32 acc -> f16 (2^-11, inf       rule 72 quality gate,
                             16x under the model's own Q8_0   past 65504) -> bf16, so 2^-11   already planned as QS2/B6
                             2^-7; subnormal below 2^-14      dominates (FP:4 (1)-(3))        (W3:7.1, G:4)
  D-b2 / HSS                 same f16                         f32 -> bf16 directly, 2^-8      same gate, rate-neutral by
                                                                                              census (section 3.2)
  in-repo port, f32 C        same f16                         2^-8, identical to today        same gate, but the only
                                                                                              rounding is on the operands
  in-repo port, bf16 C       same f16, and bf16 -> f16 is       2^-8                            same gate
                             exact in the mantissa for the
                             normal range
  All of them change summation order (dot2 adds two products per instruction, in pairs), so the rule-55 warm sha
  comparison fails by design and the quality gate replaces it (G:1-30, rule 72). The gate's C0 floor calibration
  is mandatory first and has not been run on this box yet (W3 Q7).
  Exposure to watch, from FP:4: it is the C side, not the operand side. clamp_scale is 16.0 (nc_config.hpp:89)
  and d_clamped_relu2 squares after a tanh clamp, so operands sit far below 65504; a long K=12288 dot product
  can still exceed f16's 65504 on output. That is D-a's risk and the port avoids it entirely by keeping f32 C.

================================================================================================================
8. RANKED TABLE, DENSE GEMM LEVERS ONLY
================================================================================================================

  rank lever                                       W3 effort      new build  risk     stage gain   wall gain   quality
  1    0-code three-way measurement:               ~30 min GPU,   no         none     0 (it is the 0           none
       tune_rocblas --nc-shape f16 (HHS) and       0 code                    decider)
       f16_f32 (HSS) at the 12 shapes x M=8192,
       plus nc_dense_gfx906 --compare for the six
       big shapes, plus the W2 f32 column
  2    Route A / FP arm B6, f16-in/f16-out (HHS):  10-60 lines,    yes (1     low      up to 1.9x  1.0-1.7%    rule 72 gate
       flip the condition on the dead branch at    one build)                          (1.4x typ)              (C f16 rounding)
       nc_kquant_kernels.cu:1573-1585
  3    in-repo dot2 port, 128x64, f32 or bf16 C:   step 1-2,4,9:   yes         medium   same as 2   1.0-1.7%    rule 72 gate
       compile-only artifact with the static gates  4-6 h; wiring                           minus Tensile  (operands only)
       (section 5.2)                                1.5-2 d                                 tiling loss
  4    OpenAI kernel as an ENGINE path             as 3 plus      yes         medium   same as 3   1.0-1.7%    rule 72 gate
       (O): keep as the tool, not as the route     partial-M and
                                                   f32-C work
  5    rocBLAS f16_f32 (HSS) tuning rows           table only     no          none     0 by census 0           none
  6    custom Tensile build                        days           yes         high     same asm    0           none
  Rejected outright: any second dot2 port (rule 62; section 4), any f16_f32 rate claim (section 3.2), and any
  wall claim above 2 percent for any dense lever (section 6).

  Two entries the operator may find surprising, stated plainly:
  - Rank 1 is a measurement, not a change. It costs one GPU slot and no code, and it answers the only question
    that can kill ranks 2-4 (does the HHS picker's 1.94-1.97 per-shape MAC/insn, 1.96 weighted, become a real 1.4-1.9x rate on this
    silicon, and does a hand-written 128x64 dot2 tile beat it). W3's own Q4 asks half of this already (W3:66-68);
    the other half (HHS, and the f32 third column) is one extra --nc-shape per line.
  - Rank 2 is not a kernel and was never counted as one. The f16/f16-out body already exists, compiles, and is
    unreachable only because fp32_pf is forced true for Vega20 (nc_arch_policy.cuh:52-55, reachable test at
    nc_kquant_kernels.cu:1561). Route A is the cheapest rounding experiment in the tree (FP:0, FP:2.4) and it
    already carries an approved arm number in the W3 plan (B6).

================================================================================================================
9. RECOMMENDATION FOR THE W3 WINDOW
================================================================================================================

  1  Take the dense slot as the 0-code measurement (rank 1). Pass bands, fixed before the run:
       HHS default pick >= 1.5x the f32 stage -> land B6 and drop the port entirely;
       1.2-1.5x                              -> land B6 (it is 10 lines) and still drop the port;
       < 1.2x                                -> the dot2 argument fails on this library; port stays parked and
                                                the dense track drops off the W3 arm list.
  2  Do NOT port in W3. The port's own trigger condition is narrow and must be written down (see 3).
  3  Port trigger (any one): (a) the quality gate rejects D-a's f16 C rounding under rule 72 and the operator
     wants the rate anyway; (b) the HHS picker is proven off its dot2 tile for one of the 14 shapes after
     tuning, so the library cannot deliver the rate; (c) a later wave needs a fused Q8_0-in-kernel or bf16
     output dense GEMM for a reason that is not speed (the dequant fusion is worth 0.006 percent of wall, so
     this one is weak).
  4  If a compile-only artifact is wanted in W3 regardless: compile P at <8,4> with KP=8, under the O:40-66
     static gates, and publish the VGPR/LDS/spill/LDS-break-even numbers. That is 4-6 hours, no GPU, and it
     converts "should compile for gfx906" into a fact. It must not be wired into the engine in the same wave.
  5  Correct the record before anything else is built on it: DP:1.6's 1.85-2.77 TFLOP/s/card and its 10-15 s
     stage, which CT rev 5 and the W3 plan both quote, are contradicted by the measured 9.86 TFLOP/s/card stage
     rate in section 1.2, which reproduces DP's own 27.73 TFLOP-per-card figure exactly. The dense stage is
     2.81 s of 76.85 s (3.66 percent), so the dense track's whole ceiling is 1.038x of wall, not 1.24x
     (DP:7 "ceiling statement"). Every downstream plan that sizes the dense track from 13-19 percent should be
     re-read against this.
  6  W3's own Q4 wording should change from "does the custom kernel beat rocBLAS f16_f32" to "does it beat
     rocBLAS f32 and f16/f16-out", because the live path is f32 and the rate arm is HHS; f16_f32 is a
     rate-neutral control (section 3.2), and a win over it would certify nothing (W3:6.1 says this already in
     the caution paragraph; the arm list should match).

================================================================================================================
10. WHAT WOULD FALSIFY THIS
================================================================================================================

  a  If the in-loop dense GEMM rate is materially below the tuner's 9.86 TFLOP/s stage average -- for example
     because the engine's per-call A is padded, or the calls contend with the read pipeline stream -- then the
     stage is bigger than 2.81 s and every wall number above scales up with it. W3's D0 timer (dense_ms, gemm_ms)
     is the measurement that settles it, and it must run before any dense code lands.
  b  If the HHS picker's 1.94-1.97 per-shape MAC/insn (1.96 flop-weighted) does not become a rate on this silicon (the f32 (SB) half of the
     library reaching 71-76 percent of FP32 peak is no guarantee for the HHS half), rank 2 collapses into rank 3, and the
     port becomes the only way to get two MACs per instruction -- which is exactly the port trigger in 9.3(a).
  c  If Tensile's MT128x128x32 LDL2 HHS kernel is found to spill or to fall below 8 waves/CU on gfx906 once
     measured, the library arm is weaker than assumed and a hand-written 128x64 tile with a proven 4 blocks/CU
     becomes competitive. Nothing on the box has measured this yet; it is the single largest unknown in the
     table and it is cheap to close (rank 1).

EVIDENCE CONSULTED (all read-only, nothing written except this file)
  engine/src/nemochonk/ncx/ncx_hip_gemm.cuh:21-23, 590-712, 716-788
  engine/src/nemochonk/ncx/ncx_arch.hpp:28-44, 95, 335-347 (no Vega20 class)
  engine/src/nemochonk/ncx/ncx_kernels.cu:828 (the only includer of N), ncx_kernels.hpp:58
  engine/src/nemochonk/nc_kquant_kernels.cu:1435-1442, 1445-1590, 1543-1551, 1561, 1573-1585, 1609-1630, 1682-1720
  engine/src/nemochonk/nc_kernels.cu:1367-1384, 1465-1482 (dispatch: f16/F32 take nc_kquant_linear)
  engine/src/nemochonk/nc_arch_policy.cuh:19-26, 44-58   engine/src/nemochonk/nc_engine.cu:6001-6022, 7225-7228, 7553-7558
  engine/src/nemochonk/CMakeLists.txt:100-127, 268-282 (ncx target and NEMOCHONK_HIP gating)
  run/nc_alt_pr_gfx906_gemm.hip.h:1-31, 33-48, 79-98, 113-158, 160-206, 210-517
  tools/hip/nc_dense_gfx906.hip:7-20, 28-62, 67-101, 103-110, 136-232
  tools/hip/build_nc_dense_gfx906.sh:1-66 and its artifacts (build-nc-dense-gfx906/*.notes, *.isa)
  run/nc_f16_hhs_kernels.txt (126), run/nc_f16_hss_kernels.txt (27), run/nc_rocblas_f16_isa_census_gfx906.tsv
  W2/rocblas_table/tune_stdout.txt, nemochonk-rocblas-gfx906-m8192.txt, nc_check.txt, TABLE_COMMANDS.txt
  W2/window_summary.txt sections 1, 5, 6
  journal/nemochonk_alternative_rocblas_libraries_investigation_20261229.md
  journal/nemochonk_dense_prompt_gemm_gfx906_design_20261229.md
  journal/nemochonk_gfx906_custom_dense_gemm_kernel_20261229.md
  journal/nemochonk_fp16_prompt_gemm_implementation_plan_20261229.md
  journal/nemochonk_w3_window_plan_draft_20261229.md
  journal/nemochonk_quality_gate_design_20261229.md
  journal/nemochonk_rocblas_f16_hhs_dot2_call_path_design_20261229.md: ABSENT at time of writing (checked)
