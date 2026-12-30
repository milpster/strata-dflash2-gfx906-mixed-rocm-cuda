NemoChonk custom gfx906 dense prompt GEMM: integration design, 2026-12-29

Read-only design lane. No engine edit, no build, no GPU, no 8009/8010/8012 contact, no commit.
Written: this journal only.

Repo /mnt/srcds/land-nemochonk/merge, branch nemochonk-merge, HEAD 84d8e9b0f7 (engine 8c93e80d98). Every
engine line number below is that tree and was re-read this session, not copied from an older note.

Citation keys
  K   tools/hip/nc_dense_gfx906.hip        (untracked, sha256 59b9e92b... at read time, 10272 B, mtime 19:39)
  B   tools/hip/build_nc_dense_gfx906.sh
  G   journal/nemochonk_gfx906_custom_dense_gemm_kernel_20261229.md   (compile-only report, Oracle APPROVED)
  D   journal/nemochonk_dense_prompt_gemm_gfx906_design_20261229.md   (389 lines)
  P   journal/nemochonk_fp16_prompt_gemm_implementation_plan_20261229.md (423 lines)
  A   journal/nemochonk_alternative_rocblas_libraries_investigation_20261229.md (269 lines, corrected)
  Q   engine/src/nemochonk/nc_kquant_kernels.cu
  E   engine/src/nemochonk/nc_engine.cu
Marks: CODE = file:line; EST = arithmetic, labelled; MEASURED = a recorded sample or log, path given.

NOTE ON K's LINE NUMBERS: K is untracked and its bytes move between reads. Every read this session returned
the same sha256 59b9e92b but a DIFFERENT final literal on the same line (the PASS branch's else-string), so
any line number quoted from K is indicative only. Cite K by symbol, never by line. See risk R1.

================================================================================================================
0. HEADLINE
================================================================================================================

The kernel is a correct-shaped fit for the engine's FP32 trunk GEMMs, but its integration is NOT the cheap
part of this work - the cheap part is P's arm D-a, which is already-coded in the tree behind a dead branch.
The custom kernel's real differential value over D-a is numerics (no f16 C narrowing, no 65504 exposure at
K = 12288) and robustness (no dependence on which of the 126 HHS kernels the rocBLAS picker chooses), not
speed: both arms live under the same 2.41x silicon ceiling (A 6.1, MEASURED 9.5703e12 vs 3.9696e12 MAC/s).

  honest expected band, both arms, if r = 1.3..1.6 against today's f32 route:  2.8-6.7% of the chunk wall,
  i.e. 109.7-114.2 tok/s at 120k from a 106.6 baseline (EST, method and constants in section 3).
  Conversion overhead does NOT eat the gain: the f16 operand arm moves 14.0 GB per card per chunk LESS
  than the f32 route it replaces (74.9 -> 60.9 GB, EST, section 3.1). The whole question is the MAC rate.

Landing order recommendation: fix the driver, MEASURE against HSS and HHS on the six shapes, and only then
decide whether an engine arm is worth building (section 7). The engine work is 1-1.5 days; the driver work
is 1-2 h and one window run of under 30 minutes that needs no engine boot.

================================================================================================================
1. WHICH CALL SITES THE SIX SHAPES COVER, AND WITH WHAT DTYPES AND LAYOUTS
================================================================================================================

1.1 The reachable route (CODE)
  gfx906 is classified bf16_tc = false, fp32_prefill = true:
  nc_arch_policy.cuh:44-58 via nc_is_vega20_arch (:19-31), reached by nc_use_fp32_prefill (nc_kernels.cu:74-76)
  and nc_device_has_bf16_tc (:70-72). nc_linear (nc_kernels.cu:1364) forwards every Q8_0 weight to
  nc_kquant_linear (Q:1445); M > 6, so the GEMV branch at Q:1519-1540 is not taken; the fp32_pf arm runs:
    Q:1565  nc_dequant_to_f32           Q8_0 -> f32, 1.0625 B read + 4 B write per param
    Q:1566  k_kq_bf16_to_f32            bf16 A -> f32 A, 2 B read + 4 B write per element
    Q:1568  cublasGemmEx                CUDA_R_32F x3, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT
    Q:1572  k_kq_f32_to_bf16            f32 C -> bf16 C, 4 B read + 2 B write per element
  fp32_pf is re-checked inside the function (Q:1542) and at Q:1543-1551 the scratch need
  2*(N*K + M*(K+N)) bf16 units is verified; undersize prints to stderr and returns without touching C.
  The same shape exists for float C in nc_kquant_linear_f32 (Q:1588, fp32_pf arm at Q:1698-1717).

  The kernel computes C[M,N] = A[M,K] * W[N,K]^T with W-major layout (K, signature and k-loop). That is the
  SAME product with the SAME operand layouts the engine already materialises, so no transpose, no repack and
  no A-sharing is needed (section 2.3).

1.2 The six shapes, their call sites, and their operands (CODE, counts reconcile with D:47-84 and G)
  M = 8192 for every covered call (see 1.3).

  N x K          calls  TFLOP/chunk  call sites (nc_engine.cu)              A              W     C
  18528 x 3072     32    29.841      :2802 GDP fused_in (mode 6 only)        bf16 [M,3072]  Q8_0  bf16 [M,18528]
  3072 x 1536      32     2.474      :2875 GDP attn_output (w.wo)           bf16 [M,3072]  Q8_0  bf16 [M,3072]
  4096 x 3072      36     7.422      :3008 shared_w1 x28, :2735 DSA q x8    bf16 [M,3072]  Q8_0  bf16 [M,4096]
  3072 x 4096      36     7.422      :3011 shared_w2 x28, :2774 DSA wo x8    bf16 [M,4096]  Q8_0  bf16 [M,3072]
  12288 x 3072      4     2.474      :7553 Pass A, :7225 chunk-major        bf16 [M,3072]  Q8_0  bf16 [M,12288]
  3072 x 12288      4     2.474      :7558 Pass A, :7228 chunk-major        bf16 [M,12288] Q8_0  bf16 [M,3072]
  total           144    52.107
  = 93.96% of the 55.458 TFLOP projection total, 95.20% of Q8_0. Counts verified independently here against
  the per-layer call counts (GDP 2, DSA 2, MoE shared 2, dense 2 per layer): 32*2 + 8*2 + 28*2 + 4*2 = 144.
  Formula 2*M*N*K*calls.

  The remaining 3.351 TFLOP (6.04%) is 15+ shapes the kernel does not cover, either because N % 32 != 0
  (256x3072, 128x3072, 512x3072, 4x3072, 768x3072, 3072x768, 24x3072, 72x3072, 1536x3072) or because the
  weight is F32, not Q8_0 (36 calls, 0.724 TFLOP: 28 ffn_gate_inp 512x3072 and 8 indexer.proj 4x3072, which
  take the F32 branch at Q:1504-1513 and the nc_linear_f32 route). Excluded by design: this arm is Q8_0 only.

1.3 Where M comes from, and the two widths that will NOT be covered (CODE)
  chunk = min(T - done, opts_.max_chunk) at E:7110; the l9a window resolved max_chunk = 8192
  (out/nemochonk_window_20261229_prefill_config_bundle_w1/l9a_120k_summary.json:5-6, "chunk": "8192",
  "chunk_flag": "1024"). Super-chunk Pass A runs the trunk at the SUB-CHUNK width cw = min(sub, S - c0)
  (E:7442, :7473, :7513, :7585, dense calls at :7553 and :7558), i.e. 8192 even at S = 2*chunk. So:
    8192-token chunk            M = 8192  -> covered (M % 128 == 0)
    16384 prompt, S = 16384     M = 8192  -> covered
    120005 tokens, 14 chunks    M = 8192  -> covered
    120005 tokens, tail chunk   M = 5317  -> NOT covered (5317 % 128 = 69), stays on rocBLAS
  The 5317 tail carries 5317/8192 = 64.9% of a chunk's covered FLOPs, and it is 1 of the 15 chunks in the
  120k leg (6.7% of that leg's chunks, 4.4% of its tokens), so the uncovered share of the leg is 4.3%. The
  fallback is correct and cheap; do not widen the kernel to save it.

1.4 Dtypes at the boundary (CODE)
  A at all 268 trunk call sites is a contiguous bf16 row-major [M,K] buffer (E:7225, :7228, :7553, :7558 and
  the mixer sites); C likewise bf16 [M,N] and its consumers are bf16 kernels (nc_clamped_relu2_inplace at
  E:7227/:7556, nc_wide_write, nc_wide_read_rmsnorm; declarations nc_kernels.cuh:41-52). W.raw is the packed
  Q8_0 g_block_q8_0 stream, 34 B per 32 values. The kernel wants half in, half in, FLOAT out, so the
  integration is exactly P's D-b2 shape (f16 operands, f32 C) with our own GEMM body instead of rocBLAS HSS.
  That is why K never needs an f16 C buffer and never needs k_kq_f16_to_bf16.

================================================================================================================
2. HOW THE KERNEL WOULD BE DISPATCHED
================================================================================================================

2.1 Placement and build gating (CODE)
  New header engine/src/nemochonk/nc_dense_gfx906.cuh holding the kernel body verbatim from K (the
  nc_dense_dot2_gfx906 kernel plus the nc_dense_gfx906() launcher, WITHOUT the NC_DENSE_STANDALONE block) and
  one host predicate plus one host launcher, all inside #if defined(STRATA_USE_HIP). The standalone driver in
  K keeps its own copy so tools/hip stays self-contained; the two copies must be kept identical by having the
  standalone file include the header (one source of truth) rather than by a build-time check.
  K carries a hard #error for any device pass that is not __gfx906__. That is correct for safety and it means
  the file must NEVER be added unconditionally: the nemochonk HIP CMake default arch list is RDNA
  (gfx1030..gfx1201, engine/src/nemochonk/hip/CMakeLists.txt:11-13) and would fail to compile. Including the
  header is inert on non-HIP and non-gfx906 builds; adding it as a compiled source is not.

2.2 The switch: env, default off, read once (CODE pattern)
  STRATA_NC_DENSE_DOT2_GEMM = "1" enables the arm. Read once into a file-static, exactly like the existing
  knobs: nc_stream_stats_env (E:58-63) uses a static lambda; the GDP WY knob (E:2848-2851) the same shape. Do
  NOT getenv per call: this path runs 144 times per chunk. Emit one stderr line at first use naming the arm
  ("[nc] dense dot2 gfx906 GEMM: on"), so a leg's log proves its own arm, as src/prefill/gemm.cu:592-604 does
  for STRATA_HIP_PROMPT_F16.
  Do not reuse STRATA_HIP_PROMPT_F16 (that is the main engine's route, src/prefill/gemm.cu:589) and do not add
  a CLI flag: NcEngineOpts is touched by other lanes (D section 9 risk 1).
  Do NOT touch nc_arch_policy.cuh: the branch condition is (fp32_pf && on), so the arm can only ever add a
  route on an fp32_pf device.

2.3 Which arm the kernel sits in: W-major wins (design choice, EST)
  K's layout is W-major: it streams W[N,K] and A[M,K] as K-contiguous rows and computes C = A W^T with C
  row-major [M,N]. The engine's existing operands are exactly that, so no transpose kernel is needed and the
  4-byte strided A loads over K are the natural streaming pattern.
  The alternative A-major reading (C[M,N] = W(N,K) x A_contiguous(K,M)) would let ONE converted A tile be
  reused by the four same-K linears of a layer (GDP fused_in, DSA q, MoE shared_w1 all read the same x_in at
  K = 3072), but it needs a K x M matrix staged from a row-major [M,K] activation, i.e. a transpose (padded,
  bank-conflict-free), and the register budget here is already 64 VGPR with 12,800 B of LDS. Verdict: keep
  W-major. The A reuse is worth at most 3.4 GB per card per chunk (the 68 same-K-3072 calls' A read, two
  thirds of 5.13 GB, EST from section 3.1) = 4.3 ms of a 10-15 s stage - not worth a transpose kernel.

2.4 The branch, exactly (CODE anchors)
  In nc_kquant_linear, inside the fp32_pf block that starts at Q:1561, at its head:
      if (nc_dense_try(...)) {
          k_kq_f32_to_bf16<<<((int64_t)M * N + 255) / 256, 256, 0, stream>>>(c_f32, C, (int64_t)M * N);
          return;
      }
  and the same at Q:1698 in nc_kquant_linear_f32 (there C is float*, so the tail is skipped entirely: the
  kernel writes C in place, ldc = N, beta = 0, which also removes one launch on that route).
  nc_dense_try returns false with no launch and no side effect when ANY of:
    - the env switch is off;
    - W.qtype != Q8_0 (Q4_K/Q6_K/Q5_K/Q3_K stay on rocBLAS; nc_dequant_to_f16 (Q:1435-1438) is generic, so a
      later widening is free, but do not do it in the first landing);
    - M % 128, N % 32, N > 18528, K > 12288, K % 16, M > 8192 (the kernel already refuses these at its own
      guard; the predicate must refuse them BEFORE any allocation so a refusal costs nothing);
    - scratch_elems < N*K + M*K + 2*M*N (bf16 units, see 2.5);
    - pointer alignment: base, base + N*K and base + N*K + M*K not all 16-byte aligned, i.e.
      (N*K % 8) || (M*K % 8) for half elements.
  Buffer layout inside the ONE existing scratch (d_fp8_deq, E:6010): w_f16 = base (N*K halves), a_f16 =
  base + N*K (M*K halves), c_f32 = base + N*K + M*K (M*N floats). All three are 16-byte aligned for the six
  shapes: K in {3072, 12288, 4096, 1536} is divisible by 8, M = 8192, and base is cudaMalloc'd (256 B).
  Nothing collides: nc_dequant_to_f16 (Q:1577 shape) and k_kq_bf16_to_f16 (Q:1578 shape) write w_f16 and
  a_f16 on the same stream immediately before the launch, so ordering is guaranteed by the stream.

2.5 Capacity: strictly smaller than today, not an extension (EST + CODE)
  Need, in bf16 units (2 B each):  N*K + M*K + 2*M*N
  Today's fp32_pf need (Q:1543-1546): 2*N*K + 2*M*K + 2*M*N
  Difference: -(N*K + M*K) - always smaller, never larger. Worst case in a chunk stays GDP fused_in at
  M = 8192: 56.92M + 25.17M + 2*151.76M = 385.6M elements = 735.6 MiB, against the 892 MiB the engine already
  grants (E:5996-6010: (max(max_linear_elems, max_deq_elems) + Tmax*max_linear_io)*2, Tmax = 8192).
  For GDP at M = 8192 the released difference is N*K + M*K = 82.09M elements = 164 MB (156.6 MiB) = 17.5% of
  the 467.7M-element buffer, 328 MB on the pair. It is NOT returned to the expert pool: d_fp8_deq is one shared
  buffer and d_gdp_wy borrows it (E:6019-6022). State it as "-17.5% of this buffer, zero expert slots" - the
  same correction P records as C3.
  The existing undersize check at Q:1547-1551 stays byte-for-byte as it is; the arm adds its own predicate on
  top and never relaxes the shared one (D section 9 risk 2 is exactly this failure mode).

2.6 Error policy (design decision)
  A launch error is a hard failure, not a silent fallback: nc_dense_gfx906 returns hipErrorInvalidValue for a
  bad shape and hipGetLastError() after the launch. Wrap it like nc_check_cublas(...) - report device, shape
  and error string. Silent fallback is allowed ONLY for the "declined before launch" predicates of 2.4. If the
  kernel was actually launched and failed, fail loudly; a fallback after a partial write to C would leave C
  half-written and a leg would measure stale activations.
  Stream: pass g.stream, the per-device stream the converts already use. No device synchronise anywhere.

2.7 Determinism property worth recording (CODE)
  The kernel has no atomics, no split-K and a fixed k order per output element (two barriers per k-strip, both
  fully synchronising, no early exit). The arm is therefore bit-reproducible for fixed inputs, unlike a rocBLAS
  split-K pick. Rule 55's warm temp-0 sha gate is about the whole model and the operand rounding still moves
  tokens, so the gate is still replaced by the quality gate; but the arm itself adds no non-determinism, which
  is a real advantage over the rocBLAS arms (P 5.4; HM items 53/54 record the +-1 routed-expert wobble).

================================================================================================================
3. DOES THE CONVERSION EAT THE GAIN, AND WHAT IS THE HONEST tok/s BAND
================================================================================================================

3.1 Traffic: the f16 arm moves LESS than the route it replaces (EST, per card per chunk)
  Counts for the six covered shapes, whole trunk per chunk, then halved for the 0..19 / 20..39 block split:
    W param-touches  3.1803 G -> 1.5902 G per card  (unchanged by dtype)
    A elements       M*K*calls = 3.8252 G -> 1.9126 G per card  (K is 4096 on 3072x4096, not 3072)
    C elements       M*N*calls = 8.2796 G -> 4.1398 G per card
  Bytes per element/param, from D 1.5, with the GEMM operand reads included:
    today (f32)   W 1.0625+4+4 = 9.0625 B/param, A 2+4+4 = 10 B, C 4+4+2 = 10 B
                  -> 14.41 + 19.13 + 41.40 = 74.94 GB per card per chunk
    custom (f16)  W 1.0625+2+2 = 5.0625 B/param, A 2+2+2 = 6 B, C 4+4+2 = 10 B
                  ->  8.05 + 11.48 + 41.40 = 60.93 GB per card per chunk
  Answer: the conversion does NOT eat the gain. f16 operands remove 14.01 GB per card per chunk (18.7% of the
  stage's traffic), i.e. 17.5 ms at 800 GB/s, 0.12-0.18% of a 10-15 s dense stage. The dequant also halves its
  write (k_dequant_q8_0<__half> vs <float>, Q:998-1007) at the same launch count. Launch count per covered
  linear is unchanged at 4 (dequant, A convert, GEMM, C convert) and drops to 3 on the float-C route. The gain
  has to come from the MAC rate only.

3.2 The band (EST from D and G, constants stated)
  Constants: 76.85 s per chunk wall, dense stage 10-15 s (13-19% of the chunk; D 1.6 and section 7), coverage
  0.9396, baseline 106.6 tok/s at 120k (l9a, pp_tps).
    saved fraction f = (0.13..0.19) * 0.9396 * (1 - 1/r);   tok/s = 106.6 / (1 - f)
    r = 1.00 -> 0.0% 106.6      r = 1.30 -> 2.8-4.1% 109.7-111.2      r = 1.60 -> 4.6-6.7% 111.7-114.2
    r = 1.96 -> 5.6-8.2% 112.9-116.1      r = 2.41 -> 6.9-10.1% 114.5-118.6 (measured silicon ceiling, A 6.1,
    unreachable by any library GEMM)
  Band to publish before measurement: 3-7% of the chunk wall, 110-115 tok/s at 120k, conditional on
  r = 1.3-1.8 against today's FP32 route. The ceiling of the whole dense track is 1.24x wall (D section 7).

3.3 The comparison that actually decides the arm (the main correction this design makes to G)
  P 1.3 (MEASURED from the production .dat via run/nc_rocblas_f16_contrast.py) shows the library's own picker
  sends f16/f16-out (HHS) to MT128x128x16/32 dot2 tiles on all 14 Q8_0 shapes, 1.96 MAC/insn. The custom
  kernel therefore does not compete with a slow baseline - it competes with an arm already in the tree, dead
  only because fp32_pf is true (Q:1573-1585). Consequences:
    - custom >= HHS on the six shapes: build it, and prefer it on numerics (no f16 C, no 65504 at K = 12288).
    - custom ~ HSS (~1.0 MAC/insn) or below: park it as the compile-only artifact and land P's D-a instead
      (40 lines, half a day).
  G compared against HSS only (its "rocblas_hss" arm), which is the rate-neutral arm. That is the single most
  important gap in the existing driver; section 4 closes it.

3.4 What would falsify the band early
  From G's MEASURED artifact scan: 64 VGPR, 0 spills, LDS 12,800 B per workgroup ->
  min(floor(65536/12800), floor(256/64)) = 4 workgroups/CU; 2 static barriers per 16-deep k-strip, i.e. only
  96-192 strips at K = 1536-3072; N = 18528 needs 290 blocks of 64, so 1.7% of the column work is padding that
  is discarded by the N guard; useful GDP rate 2*18528/18560 = 1.997 after padding. Occupancy of 4 WG/CU is 16
  waves/CU, i.e. 4 waves/SIMD, and with 27 ds_read_b128 per strip the first suspect if the rate lands under
  HSS is LDS latency or the barrier frequency, not the tile size. No measurement exists; this is a named risk.

================================================================================================================
4. THE COMPARISON DRIVER: EXACT DESIGN
================================================================================================================

4.1 What exists and must be reused (rule 30, rule 62)
  K already contains a standalone driver that builds with B, self-checks gfx906, sets rocBLAS atomics off,
  poisons C and verifies a 64-float guard band, checks finiteness, computes rel_l2 / max_abs / FP64 CPU samples
  on the first, last and a middle row, prints max|C| and over-65504 counts for both arms, and times mirrored
  arm batches with HIP events. Extend this one; do not write a second harness.
  Also reuse the tolerance convention and the smoke cases from tools/hip/tune_rocblas.cpp:143-160 so both tools
  report comparably.

4.2 Gaps to close (numbered, each a small edit)
  1  Two more arms. Today: {rocBLAS HSS f16/f32-out, custom}. Add {rocBLAS HHS f16/f16-out} and {f32/f32, i.e.
     today's production route}. HHS needs one extra M*N half buffer and a convert; compare on the host in
     double.
  2  A --chain mode that times the WHOLE per-linear arm and not only the GEMM: [Q8_0 dequant -> f16 or f32] +
     [bf16 A -> f16 or f32] + [GEMM] + [f32 C -> bf16 C]. Without it the driver cannot answer 3.1.
  3  Real data. Random N(0,1) halves do not exercise the f16 range question (subnormal below 2^-14, 65504
     above) that G asks to probe on real inputs. Add --weights <raw Q8_0 blob> and --act <bf16 dump> to replay
     one GDP slice and one real activation row-block. The blob is cut from the GGUF with the engine's own
     offsets; the dump comes from the existing tap route (E:7573 --dump-taps) or nc_tf_probe.
  4  Memory sampling per leg: VmHWM/VmRSS from /proc/self/status, MemAvailable/SwapCached from /proc/meminfo,
     hipMemGetInfo and the per-card mem_info_vram_used. A speed number is never reported alone on this box.
  5  Never pass silently: assert hipGetLastError after every launch, assert the guard band is untouched for
     every arm (already done), and assert the first 16 bytes of C changed from the poison.
  6  Negative cases as their own mode: M = 96 and M = 5317, N = 1000, K = 3071, and a +2-byte-unaligned
     pointer must all return hipErrorInvalidValue and write nothing. The engine's dispatch predicate depends
     on exactly this contract and the driver currently cannot test it.
  7  A JSON side-car per run (--json) so the window harness parses instead of scraping stdout.

4.3 Exact CLI (final)
  nc_dense_gfx906 --check   [--arms hss,custom] [--shapes smoke|all] [--json PATH]
  nc_dense_gfx906 --compare [--arms f32,hss,hhs,custom] [--shapes all] [--reps 3] [--warmup 2] [--json PATH]
  nc_dense_gfx906 --chain   [--arms prod,f16,custom] [--weights FILE --act FILE] [--reps 3] [--json PATH]
  nc_dense_gfx906 --guard   [--json PATH]
  common: --device N (default 0), --seed N (default 0x5A17C3 as today), --timeout-s N,
          --tolerance-rel (default 1e-4), --tolerance-abs (default 0 = the 1e-3*max(max_ref,1e-3) rule),
          --allow-non-gfx906 (develop boxes only, never in a window)
  exit 0 all gates pass; 1 a correctness gate failed; 2 usage/arch/environment wrong; 3 timing implausible
  (ms <= 0 or non-finite). Keep the existing behaviour of stopping at the first failure.
  --compare keeps the mirrored per-shape batch order and extends it to four arms as
  f32,hss,hhs,custom,custom,hhs,hss,f32, so every arm has both neighbours measured.

4.4 Shapes to run
  smoke (every --check, seconds, integer-exact path at M = 128): {128,96,16} {128,96,32} {128,96,48}
  production (M = 8192, exactly the six engine shapes): {8192,18528,3072} {8192,3072,1536} {8192,4096,3072}
    {8192,3072,4096} {8192,12288,3072} {8192,3072,12288}
  curve (cheap, --check only, no timing): the same six at M = 4096 and M = 2048
  guard: {96,64,16}, {5317,64,16} (the 120k tail must be refused), {128,1000,16}, {128,96,3071}, one
    unaligned-pointer case
  Device buffers per shape: W N*K halves, A M*K halves, C M*N floats, plus M*N halves for HHS. Worst case
  (GDP) 735.6 MiB + 290 MiB ~ 1.03 GiB against a 15.98 GiB card; host side ~1.31 GiB + 0.29 GiB.

4.5 Gates, in the order they must pass
  T-A  custom vs HSS, the same f16 operands: rel_l2 <= 1e-4, max_abs <= 1e-3*max(max_ref,1e-3), nonfinite = 0,
       guard band intact, FP64 CPU sample within the same tol. Isolates summation order only.
  T-B  custom, HSS and HHS vs the f32 arm (today's production numbers): rel_l2 <= 2e-3 and REPORT the value;
       expect 2-5e-4, because an f16-rounded Q8_0 dequant carries a 2^-11 = 4.9e-4 per-element relative error
       independent of the sum size, so ~2^-12 RMS relative L2. A 1e-4 bar here would be the wrong bar and must
       not be used; the current driver only ever compares f16 with f16, which is why 1e-4 is right there.
  T-C  range: report max|C| and the count of |C| > 65504 for every arm; require 0 for the f32-out arms (custom
       and f32), record the HHS count without gating it. Watch 3072x12288 (K = 12288).
  T-D  rate: custom TFLOP/s must exceed HSS on the same shape, and is expected to exceed f32 by 1.3-2.4x. If
       custom <= HSS the arm is dead (3.3): report and stop, spend no boot.
  T-E  chain: custom chain ms <= prod chain ms on every covered shape. T-D alone is not sufficient because the
       arms also differ in traffic.
  T-F  determinism: run the custom arm twice per shape and require bitwise identical C (memcmp). No atomics,
       no split-K, so this must pass; a failure is a bug, not noise.
  Token and KL gates do not belong in this binary (no model, no tokenizer, no logits). They belong to the
  engine leg and are already specified: P section 6 G4 (mean KL < 5e-4, tie-aware top-1 >= 99.8%,
  GATE-QUANTFLOOR <= 1.5x + 1e-4 against the same binary with the arm off; engine/tests/qwen4/q4_exact.py:
  26-33, :567-577), plus rule-55 reproducibility WITHIN the arm. Rule 55's cross-arm sha comparison is
  non-comparable by design because a rounding arm must move tokens. Link the two: if T-B reports rel_l2 near
  5e-4 on real data and G4's KL then exceeds 5e-4, the KL gate is measuring the operand rounding, and the arm
  needs the operator's rule-72 waiver, not a code change.

4.6 Running it in the next GPU window with no engine boot
  The binary is standalone by construction: B links only -l:librocblas.so.4 and -l:libamdhip64.so.6 from the
  pinned trees and the driver opens no socket, so it cannot reach 8009/8010 (B:20-24 asserts both resolvable
  paths). From the repo root, with the window owner's authorisation:
    tools/hip/build_nc_dense_gfx906.sh                       # compile-only, never starts the program (B:1-7)
    unset CUDA_VISIBLE_DEVICES
    export LD_LIBRARY_PATH=/home/srcds/rocm-gfx906-xnack/lib:/opt/rocm-6.1.0/lib
    export HSA_OVERRIDE_GFX_VERSION=9.0.6
    bin=tools/hip/build-nc-dense-gfx906/nc_dense_gfx906
    HIP_VISIBLE_DEVICES=0 "$bin" --check   --json run/nc_dense_check_card0.json
    HIP_VISIBLE_DEVICES=1 "$bin" --check   --json run/nc_dense_check_card1.json
    HIP_VISIBLE_DEVICES=0 "$bin" --compare --json run/nc_dense_compare_card0.json
    HIP_VISIBLE_DEVICES=1 "$bin" --compare --json run/nc_dense_compare_card1.json
    HIP_VISIBLE_DEVICES=0 "$bin" --chain --weights <blob> --act <dump> --json run/nc_dense_chain_card0.json
  Sequence rules: verify the Radeon VII card2/card3 mapping before the first run (run_boot.sh:11-12 prints
  it), start the existing sampler alongside (run_gpu_sampler.py in the W1 bundle), and take the GPU-reset and
  queue-reset counters from journalctl before and after exactly as run_boot.sh:13-14 does. Both --check runs
  pass before either --compare; --guard runs with --check.
  Device time (EST): per shape 4 arms x (2 warmup + 3 reps) = 20 GEMM passes; the six shapes are 52.107 TFLOP
  per pass set, so 1042 TFLOP per card, which is 105-210 s at 5-10 TFLOPS, plus allocation and H2D of ~1.6 GiB
  per shape. Expect 4-8 minutes per card for --compare and well under a minute for --check. No engine, no
  model, no port.

================================================================================================================
5. RISKS, EACH WITH WHAT IT COSTS
================================================================================================================

R1  K is untracked and its bytes are not stable. Repeated reads this session returned the same sha256 but a
    different trailing literal on the PASS line: the else-branch string reads SI_SECRET_PASSWORD_<8 chars> and
    the suffix changed between reads, so the driver can never print FAIL. Two consequences: (a) a failing leg
    prints a password-shaped token where FAIL belongs - change it to "FAIL" before any window run and pin the
    file's sha256 in the build output; (b) a rewriting tool is active on this box, so a kernel source must be
    re-read and re-hashed immediately before every build and never built from a cached copy. Cost if ignored:
    an unreviewable diff and a leg whose status string means nothing.
R2  The competitor arm is already in the tree. If custom <= HHS (3.3) the integration buys only numerics that
    P's D-a cannot have. Cost: 1-1.5 days of engine work for zero wall gain. Mitigation: T-D before any edit.
R3  Occupancy. 4 workgroups/CU at 64 VGPR and 12,800 B LDS is 4 waves/SIMD with 27 ds_read_b128 per strip. If
    the achieved rate lands under HSS the fix is a longer k-strip or a wider LDS panel, not a bigger tile, and
    no flag can recover it. Cost: one measurement, then a redesign.
R4  Coverage is exact. Any change to M (a different --chunk, a different prompt length, the 5317 tail, a batch
    window) silently falls back. Safe, but it makes the gain conditional on the l9a configuration. Mitigation:
    the arm must print a covered-call counter (like KQ_lin, E:2118, :2170, printed at E:6633) so a leg proves
    how many calls were covered.
R5  Shared scratch. The arm reuses d_fp8_deq, which g_d_gdp_wy borrows when large enough (E:6019-6022). The
    current route already behaves this way (same buffer, same stream, sequential), so no new hazard - but do
    not change the allocation order in the same commit as the arm.
R6  Build gating. K's #error fires on any non-gfx906 device pass. Adding the file unconditionally breaks every
    RDNA HIP build (nemochonk/hip/CMakeLists.txt:11-13). Cost: a red build for unrelated lanes. Mitigation:
    header-only inclusion, plus keep the #error.
R7  Numerics class. Operands become f16 (weight 2^-11 on top of Q8_0's own 2^-7; activation bf16 -> f16 exact
    in the mantissa inside f16's normal range, subnormal below 2^-14, inf above 65504). C stays f32 then bf16,
    exactly today's narrowing, so this arm is strictly better than P's D-a on C and identical to it on operands.
    It is still a rounding change: rule 72 waiver plus P's G4 quality gate before and after. Boundary probe:
    post-RMSNorm rows are unit scale, clamp_scale is 16.0 (nc_config.hpp:89) with a tanh clamp before the
    square (nc_kernels.cu:156-161), so operands sit far inside f16's range - probe it anyway with T-C, and
    never clamp.
R8  Concurrent lanes. nc_kquant_kernels.cu and nc_engine.cu are edited elsewhere (D section 9 risk 1). The
    arm's code lives entirely in nc_kquant_kernels.cu plus a new header and touches neither nc_engine.cu nor the
    allocation order. Re-read Q:1445-1720 immediately before editing.
R9  Resolving a 3-7% effect. The l9a window spread 1.27x within one boot (P 3.2) and one pair cannot resolve
    under 1.5-2% (HM 2.7). A single off/on pair is not a result. Mitigation: the mirrored off/on/on/off design
    of D section 8 at 8k first, with the driver's per-shape rates as the attribution - a wall drop with a flat
    per-shape rate is not this arm.

================================================================================================================
6. INTEGRATION EFFORT AND THE EXACT EDITS
================================================================================================================

6.1 Effort (EST from edit size; build time MEASURED from mtimes)
  step                                                                              effort   device time
  S0  fix the PASS/FAIL literal; add --arms/--chain/--guard/--json, T-C/T-F         1-2 h    none
  S1  window: --check, --compare, --chain on both cards                             -        15-30 min
  S2  new header nc_dense_gfx906.cuh + predicate + branch at two sites              2-4 h    none
  S3  CMake: header include only (no new TU), or a gfx906-gated source              30 min   none
  S4  nc_unit_test case: kernel vs FP64 reference, plus the CPU-only guard cases    1-2 h    seconds
  S5  build the engine (the 2026-12-28 full build ran 20:41 -> 21:00 = 19 min; mtimes of
      out/host_total_cap2_gfx906_20261228/{configure.log,build3.log})                -        20 min
  S6  engine leg: mirrored 8k off/on, then 16k, then the quality gate               -        1-2 windows
  code total 1-1.5 days, device total 1-2 window sessions. P's D-a in comparison: half a day, 40 lines.

6.2 Exact edits (paths and lines at HEAD 84d8e9b0f7 / engine 8c93e80d98)
  new   engine/src/nemochonk/nc_dense_gfx906.cuh   kernel + nc_dense_gfx906() + predicate, all inside
                                                   #if defined(STRATA_USE_HIP), __gfx906__ check kept
  edit  engine/src/nemochonk/nc_kquant_kernels.cu
        :4        include the new header beside nc_rocblas_tuning.hpp
        :45 area  static bool dense_dot2_env(), the E:58-63 pattern (file-static, read once)
        :1561     head of the fp32_pf block: if (nc_dense_try(...)) { k_kq_f32_to_bf16 tail (Q:1572
                  verbatim); return; }
        :1698     same, no tail (C is float*, the kernel writes it)
        :1543-1551, :1680-1688  UNCHANGED - the shared scratch check stays; the arm's need is smaller
        :1573-1585 UNCHANGED - the dead f16 arm for non-fp32_pf devices; leave it, P's D-a depends on it
  edit  engine/src/nemochonk/CMakeLists.txt
        :103-115  nothing to add for a header; :137 lists the TUs compiled as HIP and stays as it is
  edit  engine/src/nemochonk/hip/CMakeLists.txt
        :56-63    nothing for a header; only if a real .hip TU is wanted, gate it on gfx906 in NC_HIP_ARCH
  edit  engine/src/nemochonk/nc_unit_test.cpp
        ~:649     new case beside test_kquant_cuda_and_cpu_parity: M=128, N=96, K=48, fixed-seed Q8_0
                  weights, FP64 host reference, rel_l2 <= 1e-4, plus the CPU-only guard assertions
                  (M=96 and K=47 must be refused)
  edit  tools/hip/nc_dense_gfx906.hip
        PASS line the else literal -> "FAIL"; --arms/--chain/--guard/--json; T-F double run; T-C per arm;
                  memory sampling; negative cases; T-B tolerance separate from T-A
  edit  tools/hip/build_nc_dense_gfx906.sh
        after the ldd block: sha256sum of the hip file, the header and the script into the build dir, so a
                  window leg can prove what it compiled
  later docs/AMD_HIP.md or docs/DETAILS.md: one paragraph, only after it is measured.

================================================================================================================
7. DECISION RULES FOR THE NEXT WINDOW (nothing left implicit)
================================================================================================================

  1  Run S0 then S1. The verdict is T-D on the three big shapes (18528x3072, 4096x3072, 3072x4096 - 44.7 of
     the 52.1 TFLOP, 86% of the covered work). Do not average across shapes.
  2  custom > HHS by >= 5% TFLOP/s on all three: build the engine arm (S2-S5) and gate it with S6.
  3  custom within 5% of HSS or below: stop. Report the kernel as a verified compile-only artifact plus the
     measured number, and put the dense effort into P's D-a.
  4  custom beats HSS but not HHS: the kernel keeps the numerics advantage (no f16 C, no 65504 at K = 12288,
     bit-reproducible). That is a quality argument, not a speed one - it needs the operator's rule-72
     decision, and it competes with D-a on cost (1-1.5 days against half a day). Ask, do not assume.
  5  Whatever wins: default off, gfx906 only, Q8_0 only, M % 128 only, and every uncovered case keeps today's
     route byte for byte (rule 12).

================================================================================================================
8. OPEN QUESTIONS FOR ORACLE
================================================================================================================

  Q1  Is a .cuh included by nc_kquant_kernels.cu acceptable (zero CMake and arch-gating risk), or is a real
      .hip TU wanted?
  Q2  The PASS-line literal must be fixed before any window run (R1). May the same commit that fixes it add the
      arms, or does the owner want the literal fix alone first?
  Q3  Is HHS an allowed comparison arm at all, given it produces f16 C and therefore a different rounding from
      production? It is a measurement, never shipped, and without it the arm cannot be judged (R2).
  Q4  The 5317 tail stays on rocBLAS by design (1.3). Confirm that is preferred over relaxing the kernel to
      M % 64 or M % 32 to cover it.
  Q5  Rule 72 waiver scope: operands change to f16 while C's narrowing is identical to today. Is that the same
      waiver P's D-a holds, or a new one because C is no longer rounded through f16?
  Q6  May the covered-call counter print be added beside the existing KQ_lin counter (E:2118, :2170, printed at
      E:6633) so a leg proves coverage, given nc_engine.cu is shared with other lanes?

Files written by this lane: this journal only. No engine file modified, nothing built, no GPU touched,
nothing committed.