# NemoChonk dense prompt GEMM: f16-in/f16-out rocBLAS call path with a pinned dot2 solution

Read-only design. No engine edit, no build, no GPU contact, no commit. Base tree
/mnt/srcds/land-nemochonk/merge, branch nemochonk-merge, HEAD 84d8e9b0f7 (engine 8c93e80d98).
Everything below is either quoted from a file:line in this tree, quoted from the ROCm 6.1.0
headers/library on this box, or arithmetic on those. Where a number would need a GPU it is marked
NOT MEASURED. Predecessors: journal/nemochonk_alternative_rocblas_libraries_investigation_20261229.md
(rank-1 recommendation), journal/nemochonk_fp16_prompt_gemm_implementation_plan_20261229.md (arms
D-a/D-b2, buffers, gates).

================================================================================================
0. THREE CORRECTIONS THAT CHANGE THE PREVIOUS JOURNALS
================================================================================================
These were found while pinning this design down and must be read before acting on the older notes.

C1 KEY ORDER. The nemoChonk HHS table in the eager .dat carries
   properties = [FreeSizeA, FreeSizeB, BoundSize], distance = Euclidean
   (decoded from TensileLibrary_gfx906.dat; 3434 rows, first key [1,1,1], last [33712,10240,1024]).
   Tensile's GEMM_Strides sets free[0]=A synchronous to m and free[1]=B synchronous to n
   (Tensile rocm-6.1.0 ContractionProblem.cpp:95 is GEMM_Strides - :97 is its DataType aType
   parameter; :123-155 sets free[0]/free[1] and the a/b descriptors: a = {k,m} with free[0].i=1 when
   transA, else {m,k} with free[0].i=0; free[1] mirrors that for b against n). So the .dat key is
   (m_tensile, n_tensile, k) and matching is nearest row by SQUARED Euclidean distance
   (PropertyMatching.hpp findBestKeyMatch_BinSearch, Distance=Euclidean).
   Because the engine calls rocBLAS with m = N_ours, n = M_ours, k = K, the pick key is
   (N_ours, M_ours, K). The older picker run/nc_rocblas_shape_pick.py passes (M, N, K) and is WRONG
   for this path; conclusion of the older journals that "the default pick is dot2 for all 14 shapes
   at M=8192" survives, because the shapes are large enough that the nearest row is a 128-wide tile
   either way, but the picker must be fixed before any index is pinned.

C2 INDEX SPACE. A solution index written into a STRATA_NC_ROCBLAS_TUNING_V1 table is the .dat
   index PLUS ONE.
   VERIFIED FROM SOURCE ON THIS BOX: Tensile's Serialization/SolutionLibrary.hpp mapping does
   lib.solutions[s->index] = s, i.e. the solution map is keyed by the .dat "index" field verbatim,
   and MasterSolutionLibrary::getSolutionByIndex(int) looks up that key directly.
   UNVERIFIED FROM SOURCE: rocBLAS's tensile_host.cpp is NOT on this box (no rocBLAS sources under
   /opt/rocm-6.1.0), so the two rocBLAS-side statements below are quoted from the upstream
   release/rocm-rel-6.1 tree and not from any file in this checkout:
     - runContractionProblem: library->getSolutionByIndex(solution_index - 1).
     - getAllSolutions: list_array[i] = it->get()->index + 1.
   The +1 therefore rests on that upstream read plus two on-box corroborations that do not depend on
   it: (i) both get_solutions symbols are exported by the production librocblas.so.4.1, so the API is
   present to test; (ii) the f32 table row 605553566 selects a different tile than .dat 605553566,
   which is only consistent with the two spaces being offset by one. Treat the value as corroborated,
   not as source-verified on this box, and confirm it with the no-launch flags = 0x8 check of 2.3
   before relying on any pin.
   On that reading, get_solutions, TENSILE_SOLUTION_INDEX ("Set TENSILE_SOLUTION_INDEX to a negative
   number...") and rocblas_gemm_ex's solution_index all speak the PUBLIC space = .dat + 1, and
   tools/hip/tune_rocblas.cpp writes the public id straight to the table (:485-494, :584-587). The
   existing f32 table row 605553566 then selects .dat 605553565 (MT128x128x16 TT8_8 WGM8), NOT .dat
   605553566 (MT64x128x16 TT4_8 WGM1) - both are f32/SB kernels for that shape class, which is why the
   earlier spot check appeared to agree.
   Risk if the offset is taken the wrong way: an HHS pin lands on the neighbouring kernel, which in
   the dot2 block is a different tile and possibly a different LocalDotLayout, i.e. exactly the silent
   halving R1/R4 warn about. This is the one item in this journal whose value is corroborated rather
   than source-verified here; the flags = 0x8 call of 2.3 settles it per shape in one launch-free
   round trip and must be run before any index is committed.

C3 "HSS HAS 0 dot2" is true but does not make D-b2 dot2-free in another sense: see section 6. The
   control is rate-neutral only because of the .dat split (HSS 1481 rows, 0 LDL2), confirmed again
   here from the .dat rather than from a kernel census.

================================================================================================
1. THE EXACT CALL (verified against the shipped header and library)
================================================================================================
1.1 Signature, /opt/rocm-6.1.0/include/rocblas/internal/rocblas-functions.h:16866
    rocblas_status rocblas_gemm_ex(rocblas_handle handle, rocblas_operation trans_a,
        rocblas_operation trans_b, rocblas_int m, rocblas_int n, rocblas_int k,
        const void* alpha, const void* a, rocblas_datatype a_type, rocblas_int lda,
        const void* b, rocblas_datatype b_type, rocblas_int ldb,
        const void* beta, const void* c, rocblas_datatype c_type, rocblas_int ldc,
        void* d, rocblas_datatype d_type, rocblas_int ldd,
        rocblas_datatype compute_type, rocblas_gemm_algo algo, int32_t solution_index,
        uint32_t flags);
    solution_index is documented at :16856-16859 as used only when algo is
    rocblas_gemm_algo_solution_index (= 0x1, rocblas-types.h:276).

1.2 The call that must be emitted, matching what the engine already does at
    nc_kquant_kernels.cu:1486-1488 (operands) and :397-399 of nc_rocblas_tuning.hpp (the tuned form):

    rocblas_gemm_ex(handle,
        rocblas_operation_transpose, rocblas_operation_none,   /* A is the [N,K] weight, row-major */
        /*m=*/N, /*n=*/M, /*k=*/K,
        &alpha,                       /* 1.0f */
        w_f16, rocblas_datatype_f16_r, /*lda=*/K,
        a_f16, rocblas_datatype_f16_r, /*ldb=*/K,
        &beta,                        /* 0.0f */
        c_f16, rocblas_datatype_f16_r, /*ldc=*/N,
        c_f16, rocblas_datatype_f16_r, /*ldd=*/N,
        rocblas_datatype_f32_r,                       /* compute: FP32 accumulate, HPA */
        rocblas_gemm_algo_solution_index,
        solution /* public index, .dat+1 */, /*flags=*/0);

    The C and D arguments are the SAME buffer (in-place, beta = 0), exactly as the cublasGemmEx call
    it replaces does (c_f16 as both c and d at :1486-1488).

1.3 HHS vs HSS, proven from the .dat and not from the name
    Every distinct (aType,bType,cType,dType,HPA) tuple in TensileLibrary_gfx906.dat with its name token:
      Half, Half, Half,  Half,  HPA=true  -> HHS   707 solutions
      Half, Half, Float, Float, HPA=true  -> HSS   448
      Half, Half, Half,  Half,  HPA=false -> HB    459
      Float x4, HPA=false                 -> SB   4419
      BFloat16 x4 HPA=true                -> BBS   106
      BFloat16,BFloat16,Float,Float,true  -> BSS    66
      Int8,Int8,Int32,Int32,true          -> I8II  111
    Hence: f16 in, f16 out, compute_type = f32  =>  the HHS family. That is the family carrying dot2.
    f16 in, f32 out, compute_type = f32 (today's control and the F16-weight path at :1625) => HSS.
    The .dat decides this, not the abbreviation: c/d = f16 and compute f32 is HHS with
    highPrecisionAccumulate = true in its problemType.

1.4 The dot2 census stands
    Three counts that must not be conflated (all re-checked on this box):
      - 170 distinct HHS Alik_Bljk solution NAMES in TensileLibrary_gfx906.dat (187 rows incl. repeats).
      - 131 of those 187 rows are ISA906 asm and 56 are KLS source; the 131 asm names are the ones
        that materialise as kernels in the eager .co.
      - 126 distinct ISA906 kernels appear in the .co census run/nc_f16_hhs_kernels.txt (126 lines;
        every one of its names is in the 187-row .dat set).
    Of those 126, 27 carry LocalDotLayout 2 and every LDL2 kernel is asm ISA906; the 27 are exactly
    the kernels whose census first column (v_dot2_f32_f16) is nonzero - nonzero on 27 of 126 lines,
    the LDL2 set and the dot2 set coincide with an empty symmetric difference. The remaining 99 are
    v_fma_mix_f32 at 1 MAC/insn. The 27/126 ratio is therefore a ratio of the 126 asm kernels that
    ship, not of the 170 names in the .dat.

================================================================================================
2. CAN A SOLUTION BE CHOSEN AND VERIFIED? YES, THREE WAYS, IN THIS ORDER
================================================================================================
2.1 The step this tree already has (no new plumbing)
    nc_rocblas_tuning.hpp:354 launch(dtype, W, A, C, M, N, K, lda, ldb, ldc, stream) already:
      - takes the per-device handle it created at :307, warms it at :265-281 (mandatory: a
        solution-index call before the library has opened returns rocblas_status_internal_error),
      - builds Key{dtype, M, N, K, lda, ldb, ldc} (:372, struct at :79-84, :223),
      - calls rocblas_gemm_ex with rocblas_gemm_algo_solution_index (:396-399),
      - tolerates a refusal (writes nothing, caller's cublasGemmEx still runs, three refusals drop
        the row for that shape, :404-417),
      - refuses inside any stream capture (:361-362), so graphs keep today's node.
    operand_type_of(:243)/output_type_of(:253) already map DType::f16 -> f16_r/f16_r and
    DType::f16_f32 -> f16_r/f32_r, so D-a and D-b2 are both expressible today.

2.2 Enumerating and verifying what a shape can actually run
    rocblas_gemm_ex_get_solutions (deprecated beta API; needs #define ROCBLAS_BETA_FEATURES_API;
    /opt/rocm-6.1.0/include/rocblas/internal/rocblas-beta.h:146, _by_type at :216) returns the PUBLIC
    indices. Both symbols are exported by the production library:
      nm -D /home/srcds/rocm-gfx906-xnack/lib/librocblas.so.4.1 -> rocblas_gemm_ex_get_solutions
      present at 0x45a5b80.
    The count query is called with list_array = nullptr, then the array is filled (tensile_host.cpp
    getAllSolutions). This is exactly what tools/hip/tune_rocblas.cpp does at :452-458 and :460-471.

2.3 Verifying a pin WITHOUT launching a kernel
    rocblas_gemm_flags_check_solution_index = 0x8 (rocblas-types.h:303). In runContractionProblem that
    flag skips launchKernels and returns rocblas_status_success when solution->canSolve(...) holds.
    So one call with flags = 0x8 answers "is this public index valid and does it solve this exact
    problem" with no kernel run. This is the cheapest possible pin validator and it belongs in the
    probe below, ahead of any timing.

2.4 Resolving an index to a kernel name, offline
    There is no supported API in 6.1.0 that returns a solution's name by index. The three ways:
      (a) TENSILE_SOLUTION_SELECTION_TRACE=1 and TENSILE_SOLUTION_INDEX=<public idx> make Tensile print
          "Tensile will use solution index: N", "Solution index selected: ..." and
          "Library logic solution index of winning solution: ..." - all four strings are present in the
          production .so. Note the trace shows the LIBRARY LOGIC index, not the .dat index.
      (b) Offline decode of the .dat with python3 msgpack (the recipe is already in
          run/nc_rocblas_shape_pick.py: walk Hardware/ProblemMap/Problem/Matching, then
          {s['index']: s for s in d['solutions']}): index -> name -> MT tile, _LDL<n>_, _GSU, depthU,
          HPA, and hence dot2 yes/no. That script's own query is the one that has the wrong key
          order (C1); reuse its decode, not its pick.
      (c) Reading the .dat table rows to see which index Tensile itself would pick for a key.
    Recommended: (c) for the pick, (b) for the description, (a) only as a cross-check on one shape.

================================================================================================
3. WHAT THE LIBRARY PICKS TODAY, WITH THE CORRECTED KEY (N_ours, M_ours, K)
================================================================================================
Source: offline decode of TensileLibrary_gfx906.dat (HHS table, 3434 rows), nearest row by squared
Euclidean distance on (N_ours, M_ours, K). Reproduce with the decode recipe in
run/nc_rocblas_shape_pick.py, corrected to query (N, M, K).

tokens M = 8192 (the measured forward chunk), flop_T = 2*M*N*K*calls/1e12

  shape             N      K  calls  flop_T   public idx   tile            LDL  dot2
  GDP_fused_in   18528   3072    32   29.841   605556504   MT128x128x32     2   yes
  GDP_attn_out    3072   1536    32    2.474   605556577   MT128x128x16     2   yes
  DSA_attn_q      4096   3072     8    1.649   605556577   MT128x128x16     2   yes
  DSA_attn_k       256   3072     8    0.103   605556579   MT128x128x16     2   yes
  DSA_attn_v       256   3072     8    0.103   605556579   MT128x128x16     2   yes
  DSA_idx_attn_k   128   3072     8    0.052   605556579   MT128x128x16     2   yes
  DSA_idx_attn_q   512   3072     8    0.206   605556579   MT128x128x16     2   yes
  DSA_attn_out    3072   4096     8    1.649   605556577   MT128x128x16     2   yes
  MoE_shared_w1   4096   3072    28    5.772   605556577   MT128x128x16     2   yes
  MoE_shared_w2   3072   4096    28    5.772   605556577   MT128x128x16     2   yes
  MoE_latent_dn    768   3072    28    1.082   605556579   MT128x128x16     2   yes
  MoE_latent_up   3072    768    28    1.082   605556577   MT128x128x16     2   yes
  Dense_w1       12288   3072     4    2.474   605556576   MT128x128x16     2   yes
  Dense_w2        3072  12288     4    2.474   605556504   MT128x128x32     2   yes
                                                        total 54.7 TFLOP, 100% on a dot2 tile

tokens M = 5317 (the 120k tail: 120005 - 14*8192)

  GDP_fused_in   605556504 MT128x128x32 LDL2 yes ; Dense_w1 605556576 and Dense_w2 605556504 both LDL2 yes
  the other 11 shapes -> 605556450 MT64x64x16 LDL1 (DSA_idx_attn_k -> 605556436 MT64x32x16 LDL1), no dot2
  total 35.5 TFLOP, 63.6% on a dot2 tile

Consequences, stated plainly:
  - At the measured 8192 chunk the library's own default already lands on dot2 for all 14 shapes.
    A table is therefore a REGRESSION RISK for this arm, not the source of the win.
  - At the 120k tail, 11 of 14 shapes default to a non-dot2 HHS kernel. The tail is where a pin
    (or a shape-specific choice) actually buys something, and it is also where D-a's f16 C range
    exposure is worst (section 5).
  - HSS control (same key, HSS table, 1481 rows): GDP_fused_in -> public 605555060, MT64x64x16,
    LDL1, no dot2. That is the rate-neutral control arm, confirmed from the .dat.

================================================================================================
4. CONVERSIONS AND BUFFERS (all kernels already exist)
================================================================================================
4.1 Operand production
    W (Q8_0/Q4_K/Q6_K/... packed) -> f16:  nc_dequant_to_f16 (nc_kquant_kernels.cu:1435) ->
      launch_dequant_t<__half> (:1400-1408) -> k_dequant_q8_0<__half> (:997-1007) writing through
      cvt_f32_dst<__half> (:875-880). For f16 the dtype-specific path is __float2half(v) directly -
      there is NO intermediate bf16 rounding on this path. Q8_0 values are exact here: d*(int8) has at
      most 8 significand bits, well inside f16's 11.
    A (activations, bf16) -> f16:  k_kq_bf16_to_f16 (:1009-1012), one pass, __float2half(bf16->f32).

4.2 Output back to the engine's bf16 C
    D-a:  k_kq_f16_to_bf16 (:1024-1027), C is bf16. Engine-facing dtype unchanged.
    D-b2: no conversion needed, C is float* written in place (:1708-1717 shape).
    The engine's consumers of C are bf16 kernels (nc_clamped_relu2_inplace at nc_engine.cu:7227 and
    :7556), which is why C must stay bf16 on the D-a path.

4.3 Buffer plan on the existing scratch, zero new VRAM
    Existing allocation: nc_engine.cu:6001-6010, need = (max(max_linear_elems, max_deq_elems) +
    Tmax*max_linear_io) * 2, and for the fp32_pf device (gfx906) the branch at :6002-6003 gives
    (max(...) + Tmax*max_linear_io) * 2. At Tmax = 8192 the dominant term is the 18528x3072 GDP
    fused_in: 56.92e6 + 8192*21600 = 233.9e6 elements, x2 = 467.7e6 elements = 892 MiB in bf16 units.
    D-a  needs N*K + M*K + M*N f16 = 56.92 + 25.17 + 151.76 = 233.9e6 elements = 446 MiB
    D-b2 needs N*K + M*K f16 + M*N f32 = 771e6 bytes = 735 MiB
    Both fit inside the 892 MiB already allocated, so the arm costs ZERO new VRAM. The f16 arm does
    NOT return 446 MiB to the pool: d_fp8_deq is one shared buffer and d_gdp_wy borrows it when large
    enough (nc_engine.cu:6019-6022). Do not add a second buffer and do not allocate per call.
    Offsets inside deq_scratch, as bytes:
      D-a   w_f16 = deq_scratch                 (N*K*2)
            a_f16 = w_f16 + N*K               (M*K*2)
            c_f16 = a_f16 + M*K               (M*N*2)
      D-b2  w_f16, a_f16 as above, C = the caller's float* (no third region)
    The sizing guard must be extended, not relaxed: today's fp32_pf need at :1543-1546 is
    2*(N*K + M*(K+N)) which is exactly D-b2's requirement and is LARGER than D-a's. So D-b2 needs no
    change; D-a also passes the existing check. Leave the check as it is and leave its stderr print
    (:1548, :1685) as the only signal that C was left stale - fail a leg on one occurrence.

================================================================================================
5. EXACTNESS AND QUALITY
================================================================================================
5.1 Where the new rounding enters, in order of size
    (1) W narrowing   Q8_0 -> f16 is lossless (8 significand bits vs 11). Q4_K/Q6_K dequant values are
        also well inside f16. No material loss.
    (2) A narrowing    bf16 (8-bit significand) -> f16 (11-bit): lossless in precision, only the
        EXPONENT range narrows (f16 max 65504, min normal 6.1e-5). Activations after the residual
        stream are O(1..100), so this is not where the arm breaks. A value outside f16 range in A
        becomes inf, which is the one hard failure mode to probe (G3).
    (3) C narrowing   D-a rounds the f32 accumulator to f16 (2^-11 relative, inf past 65504). Today's
        route narrows f32 -> bf16 (2^-8). So D-a is ~3 bits BETTER on precision but has a finite
        range of 65504 instead of bf16's ~3.4e38. D-b2 skips this step (f32 C, then bf16).
    So D-a is numerically better on precision and strictly worse on range; the range is the exposure,
    and it grows with M because C entries grow with K and with the row's activation magnitude.

5.2 The shape that matters for range
    Dense_w2 is N=3072, K=12288 - the longest reduction in the set (4 layers, 2.474 TFLOP each). A
    row sum of 12288 products of O(1) inputs is O(1e2..1e3) but a bad outlier row can approach 1e4.
    65504 is reachable in principle. GDP_fused_in (K=3072, 32 layers) is the other large one.
    The probe in section 7 must report, per shape, max|D| and the count of finite inputs that landed
    outside f16 range, before any tok/s leg is run.

5.3 The gate set (rule 72 replaces the rule-55 warm temp-0 sha gate)
    The arm is a rounding change, so a warm temperature-0 sha must differ by design and cannot be the
    gate. Per operator rule 72 the sha gate is replaced by a quality gate plus sign-off:
      G0 STATIC   nc_arch_policy_test and nc_unit_test still pass. nc_unit_test already compares
                  nc_linear / nc_linear_f32 against an fp64 reference over 10 quant types and
                  M in {1,4,6,16} with cosine similarity (nc_unit_test.cpp:649-730, ref :701-709,
                  cos :726-728). Add one case at M=16, K=768 that forces each arm on and asserts a
                  stated cosine bound. Catches a wrong dtype or a transposed operand in seconds.
      G1 ARMING   the arm's stderr line names the dtype actually taken; the atomics line appears;
                  "[nc] ERROR: ... scratch undersized" appears in NO chunk.
      G2 RATE     per shape, prove the pick landed on dot2 - section 7's probe, not a log guess,
                  because an HHS shape on a non-dot2 kernel measures 1.00 MAC/insn and would read as
                  "f16 does not help" when the real fault is the pick.
      G3 RANGE    max|C| per chunk and the count past 65504 at 8k and 16k. Pass = 0. Gate 120k on it.
      G4 QUALITY  teacher-forced logits: KL and top-1, not a sha.
      G5 MIRRORED off/on pairs so a 3-6% effect can be told from the ~1.5-2% floor of one pair.
    Note the honest resolution limit: the l9a window spread 1.27x within a boot on 8k legs, and a
    single pair cannot resolve under ~1.5-2%. A 2% leg must be reported at the noise floor.

5.4 Atomics precondition (separate commit, not part of the arm)
    rocBLAS may pick a split-K solution unless atomics are pinned, which moves the routed expert set
    by +-1 between identical sends and makes any token or sha comparison unreadable. The API is
    deprecated-but-present: rocblas_set_atomics_mode(handle, rocblas_atomics_not_allowed)
    (rocblas-auxiliary.h:89) or hipblasSetAtomicsMode with HIPBLAS_ATOMICS_NOT_ALLOWED
    (hipblas.h:588, :847).
    CORRECTION - it is NOT a one-liner through the shim: engine/include/strata/hip_compat/cublas_v2.h
    defines no atomics symbol at all (grep for Atomics/atomics in that file: zero hits), so calling
    cublasSetAtomicsMode through it does not compile. The shim branches on hipblasVersionMajor, and:
      - the 0.x branch (cublasHandle_t = rocblas_handle) requires two new macros or an inline stub,
        E17/E18, mirroring the existing hand-written cublasSetMathMode stub;
      - the 2.x branch, which is the one this box compiles (hipblas-version.h:30 "hipblasVersionMajor
        2"), can forward to hipblasSetAtomicsMode, which hipBLAS 2.1 does expose (hipblas.h:846-848).
        A direct hipblas call works ONLY on that 2.x branch and would break the 0.x path.
    This is the same work item the determinism journal already scoped as its F4 (its 3.2, edits 1-3);
    reuse that text rather than re-deriving it. Insertion point stays nc_engine.cu:5305-5306, and note
    the second handle at nc_rocblas_tuning.hpp:307 bypasses the shim entirely and needs the pin on its
    own line (determinism journal 3.2 edit 4). Default leave-as-is.

================================================================================================
6. THE TWO VARIANTS AND WHY ONE OF THEM CANNOT WIN
================================================================================================
  D-a   f16 operands, f16 C, compute f32  -> HHS -> dot2 available. THIS IS THE RATE ARM.
  D-b2  f16 operands, f32 C, compute f32  -> HSS -> 0 dot2. Numeric control only.
        Its value is that it isolates the C-narrowing term: if D-b2 and D-a differ in tok/s, the
        difference is entirely the kernel family (dot2 vs v_fma_mix), because both sides pay the same
        operand converts.
  Both are rate-attributable and neither touches A_act_img, the decode q8_1 image, or the M <= 6 GEMV
  path (:1517-1537), so DECODE IS UNCHANGED. That is the point of putting the arm here.

================================================================================================
7. THE PROBE (compile-only spec; there is already a producer - do not build a second one)
================================================================================================
tools/hip/tune_rocblas.cpp ALREADY does everything this arm needs and needs no change to produce
f16/f16-out rows: dtypes at :299 include "f16" and "f16_f32"; nc_operand_type(:100) maps f16 -> f16_r,
nc_output_type(:105) maps f16 -> f16_r (D-a) and f16_f32 -> f32_r (D-b2); the gemm lambda (:438-442)
is the exact call of section 1.2; get_solutions is wired at :452-458; --nc-check replays a table and
reports max_abs/rel_l2 per row (:502-548); CMAKE builds it at CMakeLists.txt:1382.
So: run the existing producer, do not write a new harness (rules 30 and 62).

Probe run, in order, all on a trial socket, never on the production port:
  1. enumerate, no launch:  per shape, rocblas_gemm_ex_get_solutions count, then one call with
     flags = 0x8 (rocblas_gemm_flags_check_solution_index) per candidate to prove canSolve, then
     resolve each public index to a tile/LDL/GSU offline (the decode recipe of section 2.4b) and
     print the dot2 verdict next to it.
  2. rate identity: for each shape time (a) f16/f16-out default, (b) f16/f32-out default, (c) the
     pinned dot2 public index. Requirement: (a) and (c) must both be clearly above (b) on the SAME
     shape. If (a) is not above (b), the HHS default did not land on dot2 and that is a defect to
     report, not a result.
  3. range: max|D| and the count of entries whose exact value would exceed 65504. Dense_w2 (K=12288)
     and GDP_fused_in (32 layers) first.
  4. table:  run with --nc-tokens 5317,8192 (8192 is the measured chunk; 5317 is the 120k tail, which
     the default buckets 256..8192 do not cover) and --nc-check the result before any tok/s leg.
     Every tuned f16 row must be checked for MAC rate, not just rel_l2, or it can halve a shape.
  Env knobs available for cross-checks, all present in the production .so:
     TENSILE_SOLUTION_INDEX=<public idx>   pins one index ("negative restores the default behavior")
     TENSILE_SOLUTION_SELECTION_TRACE=1    prints the selection path
     TENSILE_NAIVE_SEARCH / TENSILE_METRIC  alternative match/tie-break
     ROCBLAS_INTERNAL_FP16_ALT_IMPL(_RNZ)   f16 alternative implementation switches

================================================================================================
8. EXACT EDITS (file:line at HEAD 84d8e9b0f7)
================================================================================================
E1  engine/src/nemochonk/nc_kquant_kernels.cu
    In nc_kquant_linear, insert ONE branch immediately AFTER the scratch guard (:1547-1551) and
    BEFORE the has_bf16_tc / fp32_pf chain at :1554, guarded by
    (fp32_pf && f16_prompt_gemm() != 0), where f16_prompt_gemm() is the env reader of E3.
      E1a  D-a path: w_f16/a_f16/c_f16 as in 4.3; nc_dequant_to_f16(:1435);
           k_kq_bf16_to_f16(:1009) for A; then
             if (!nc_tuning::launch(nc_tuning::DType::f16, w_f16, a_f16, c_f16, M, N, K, K, K, N, stream))
                 <rocblas_gemm_ex of section 1.2 with algo solution_index and the pinned index, or
                  the default algo when no row is tuned>;
           then k_kq_f16_to_bf16(:1024) to the caller's bf16 C; return.
           Note the dead body at :1573-1585 is exactly this shape but is unreachable on gfx906: it is
           the final "else" of a chain whose fp32_pf arm always wins (:1561). Reusing its code is the
           smallest diff; it must move AHEAD of the fp32_pf arm, not stay behind it.
      E1b  D-b2 path: same two converts, C stays the caller's float*; call with
           DType::f16_f32 and a float C (this is the shape already at :1625/:1713).
    Also add the arming stderr line (G1) naming the dtype taken, once per process.
E2  engine/src/nemochonk/nc_kquant_kernels.cu, nc_kquant_linear_f32
    The same single branch, inserted after the guard at :1684-1688 and before the chain at :1691,
    so the f32-output path (logits/head use) can take the arm or not independently.
E3  env reader: static bool/int cached on first use, read once per process, never a per-call getenv on
    a path that runs 232 times per chunk. Mirror the existing pattern at nc_engine.cu:59-64.
    STRATA_NC_F16_PROMPT_GEMM: unset or 0 = today's route byte for byte; 1 = D-a; 2 = D-b2.
    Do NOT reuse STRATA_HIP_PROMPT_F16 - that is the main engine's route with its own table.
E4  do NOT touch engine/src/nemochonk/nc_arch_policy.cuh:44-58. The arm's condition is
    (fp32_pf && flag), so it can only add a route on an fp32_pf device and can never move a bf16_tc
    device off its BF16 path.
E5  do NOT relax the sizing guards (:1547-1551, :1684-1688). D-b2 is exactly today's requirement and
    D-a is smaller (4.3).
E6  tools/hip/tune_rocblas.cpp:315-330 nc_scope_note and the emitted header at :577-580 are now STALE
    and must be corrected in the same commit: they state that the KQ f16 rows are inert because
    nc_kquant_linear never calls nc_tuning::launch. That is true today and false the moment E1 lands.
    The note also hard-codes line numbers from an older HEAD (7c720a12aa).
E7  fix run/nc_rocblas_shape_pick.py - it passes (M, N, K) where the .dat key is (N_ours, M_ours, K)
    (C1). Anything it has already concluded about which kernel a shape gets must be re-derived.
E8  optional, separate commit: the atomics pin of 5.4 beside nc_engine.cu:5305-5306.

The pinned index, if a table is used at all, must be written as public = .dat + 1 (C2). For the
default picks of section 3, at 8192, that is 605556504 (GDP_fused_in, Dense_w2) and 605556577 /
605556579 (the 128-wide shapes) - NOT 605556503/576/578.

================================================================================================
9. EXPECTED GAIN, AND ITS CEILING
================================================================================================
Static ceiling: dot2 delivers 1.96-1.97 MAC per issued instruction where v_fma_mix_f32 delivers 1.00
(arithmetic on the ISA and the per-shape picks; NOT a measurement). Measured silicon bound: fdot2
9.57030e12 MAC/s vs the scalar dp4a 3.96955e12 MAC/s = 2.41x on the same card and harness
(docs/bench-results/2026-12-25-gfx906-glimmer-step0-dot-throughput/JOURNAL.txt, quoted in the
investigation journal).

Against the prefill wall, the dense stage is only ~13% of the chunk, so:
   speedup on the dense stage   1.00   1.30   1.60   1.96   2.41
   dense-stage time             10.08s 7.75s  6.30s  5.14s  4.18s
   share of the prefill wall    0.0%   3.0%   4.9%   6.4%   7.6%
   implied tok/s at 120k        106.6  109.9  112.1  113.9  115.4
   The 10.08 s / 7.75 s ... row is the DENSE-STAGE time, not the prefill wall: the untouched
   remainder of the 120k chunk is rest = 66.77 s, so the wall is 66.77 + stage/1.00..2.41
   (76.85 / 74.52 / 73.07 / 71.91 / 70.95 s), which is where the 3.0-7.6% shares and the tok/s
   column come from. Read the row that way or the 10.08 s looks like a wall that shrinks.
Honest band to report as expected: 3-6% of the prefill wall, 110-114 tok/s at 120k.

Must NOT be claimed: Qwen3.8's 1.7-2.0x (different library, RDNA2 matrix cores gfx906 does not have);
2x of the prefill wall (the ceiling is 2.41x of a 13% stage); any dp4a comparison.

================================================================================================
10. RISKS, RANKED
================================================================================================
R1  THE PICK IS THE WHOLE RESULT. 27 of 126 HHS kernels carry dot2. At 8192 the default already
    lands on dot2 for all 14 shapes, so the arm's upside is the 120k tail and any shape where the
    default is not dot2; but a tuned table that names a non-dot2 HHS index silently HALVES that
    shape's MAC rate and the end-to-end number looks like "f16 does not help". Mitigation: G2 probe
    with a pinned index replayed through --nc-check before any leg (section 7).
R2  THE 120K TAIL DEFAULTS OFF dot2 for 11 of 14 shapes (section 3). If the arm is judged on the
    120k wall without a pin, most of its shapes run a 1-MAC/insn kernel and the measured gain will be
    smaller than the band. State which of the two was measured.
R3  F16 C RANGE at 65504, worst on Dense_w2 (K=12288) and GDP_fused_in. Silent inf in one row is a
    quality defect that survives to the logits. Mitigation: G3 at 8k and 16k before a 120k leg.
R4  OFF-BY-ONE ON THE PIN (C2). Writing the .dat index instead of .dat+1 selects a neighbouring
    kernel - for the dot2 block a different tile and possibly LDL1. Mitigation: flags = 0x8 validation
    plus the offline name resolution of section 2.4, on every row.
R5  ORDERING DEPENDENCE INSIDE rocBLAS. A solution-index call before the library has opened fails
    with rocblas_status_internal_error; warm_up (:265-281) exists for exactly this and must run first.
    The tuning hook already does this, which is another reason to go through it rather than adding a
    raw rocblas_gemm_ex call.
R6  DECODE MUST NOT MOVE. The arm sits after the M <= 6 return (:1517-1537). Any edit that changes
    that guard or the decode q8_1 image turns a prefill-only arm into a whole-model regression.
R7  The producer's scope note and this arm disagree (E6). Land the note fix with the arm or the next
    reader will trust a false statement.

================================================================================================
11. WHAT THIS DESIGN DOES NOT COVER
================================================================================================
  - No measurement of any kind was taken: no GPU was touched, port 8009/8010 were not contacted, and
    nothing was built. Every rate in section 9 is arithmetic on the ISA or a quoted measurement from
    another journal, labelled as such.
  - The 44 Alik_Bjlk / 133 Ailk_Bjlk / 193 Ailk_Bljk transpose variants were not mapped to shapes;
    only the Alik_Bljk orientation the engine's call produces is analysed.
  - No claim about the xnack rocBLAS build versus stock 6.1.0 beyond what the investigation journal
    already recorded (same 126 kernels, same dot2 counts, different prologue).
  - The atomics pin (5.4) is a precondition of the measurement, not part of it, and is not designed
    here beyond naming the API and the insertion point.
