FP16 prompt GEMM arm: implementation record
2026-12-29. Repo /mnt/srcds/land-nemochonk/merge, branch nemochonk-merge, HEAD 84d8e9b0f7.
Operator sign-off (rule 72): D-a (f16 in, f32 accumulate, f16 C, bf16 out) is the signed-off rounding arm; D-b2
(f16 in, f32 C) is the numeric control. Implemented per journal/nemochonk_fp16_prompt_gemm_implementation_plan_20261229.md
rev 3 (approved) and journal/nemochonk_rocblas_f16_hhs_dot2_call_path_design_20261229.md, with the rev-3 corrections
(D1-D13) taking precedence where the two journals disagree. No build, no boot, no GPU, no port contact, nothing committed.

1. WHAT LANDED
   One opt-in branch in nc_kquant_linear, ahead of the fp32_prefill arm, selected by an env read once per process:
     STRATA_NC_F16_PROMPT_GEMM  unset/0 = today's route unchanged, 1 = D-a, 2 = D-b2.
   Default off means the existing code path is untouched: the new branch is guarded by (fp32_prefill && arm != 0), the
   arm is entered only for M > 6 and only for the quantised-weight section of nc_kquant_linear (Q4_K/Q5_K/Q6_K/Q3_K/Q8_0
   and the q4_0/q5_0/q4_1/q5_1/q2_k families), so decode (M <= 6 GEMV), the F16/F32 weight sections, attention, KV and
   the wide residual streams are all unchanged.

   D-a: nc_dequant_f16(W) -> k_kq_bf16_to_f16(A) -> nc_tuning::launch(f16) or cublasGemmEx(f16 x3, accumulate f32)
        -> k_kq_f16_to_bf16(C)
   D-b2: same two operand converts -> nc_tuning::launch(f16_f32) or cublasGemmEx(f16 operands, f32 C) -> k_kq_f32_to_bf16(C)
   Launches per linear: 4 in each arm (dequant, A convert, GEMM, C convert), the same count the f32 route pays.

   Scratch: the three regions are cut from the caller's existing d_fp8_deq, byte offsets
     W f16 [N*K*2] | A f16 [M*K*2] | C f16 [M*N*2] (D-a) or C f32 [M*N*4] (D-b2), the C region 4-byte aligned.
   The arm's own guard computes its exact requirement in the bf16-element unit the file's guards use and refuses loudly
   (one stderr line, arm skipped, caller's route runs). The existing guards at :1633 and :1684 are unchanged, not relaxed.
   Checked against the allocation at nc_engine.cu:6437 ((max_linear_elems + Tmax*max_linear_io)*2): D-a 233.9e6 and
   D-b2 385.6e6 elements against 467.7e6 at Tmax 8192, so zero new VRAM.

   Solution pick: nc_tuning::launch(DType::f16) / (DType::f16_f32) already existed and already maps f16 -> f16_r and
   f16_f32 -> f32_r, so the table can name a column-major solution for either arm. No pinned index was written anywhere:
   the instruction and the design journal both say the .dat+1 public-index mapping is not source-verified on this box.

2. THE flags = 0x8 CHECK (no pinned index, verification only)
   nc_rocblas_tuning.hpp gained one function, nc_tuning::solution_solves(dtype, W, A, C, M, N, K, lda, ldb, ldc,
   solution, stream), which issues rocblas_gemm_ex with rocblas_gemm_flags_check_solution_index (0x8,
   rocblas-types.h:303) on its own probe handle: no kernel launched, one answer per (dtype, shape, index, device), cached.
   nc_tuning::launch now runs that check exactly once per tuned shape before the first real launch and drops the row on a
   refusal, printing which shape it dropped. So a tuned f16 row can never be trusted merely because it parsed, and the
   neighbouring-kernel risk of an off-by-one index becomes a measurable refusal instead of a silent halving.
   The probe handle is separate from the table handle because the table handle exists only when STRATA_NC_ROCBLAS_TUNING
   is set, and the check must work without a table. It is not atomics-pinned: it launches nothing, so it cannot accumulate.
   The W/A/C pointers passed in are the arm's real operands, so the answer describes this exact problem.

3. FILES CHANGED (all inside engine/src/nemochonk/)
   file                                  +   -   what
   nc_kquant_kernels.cu                101   0   env reader, scratch sizer, both arms, branch in nc_kquant_linear,
                                                 <cstdlib> include for getenv/strtol
   nc_rocblas_tuning.hpp                89   3   probe handle, solution_solves, the per-shape check in launch, Pick.verified,
                                                 kMaxDevices moved above the probe (declaration order only)
   nc_kernels.cuh                       15   2   declaration of the arm entry point (see section 6 on the 2 removed lines)
   nc_unit_test.cpp                     28   2   G0 cases inside the existing M loop, arm_cos in the PASS line
   diff stat: 4 files changed, 233 insertions(+), 7 deletions(-)

   Not touched: nc_engine.cu, nc_engine.hpp, nc_main.cpp, CMakeLists.txt, nc_kernels.cu, nc_cpu_mxfp4.cpp,
   nc_read_pipeline.*, tools/hip/tune_rocblas.cpp, anything outside engine/src/nemochonk/.

   Note on the 2 removed lines in nc_kernels.cuh: they are not mine. The working tree already carried another lane's
   edit to that header (MoePartials declarations, nc_moe_gather_partials, two extra defaulted parameters). My change
   only appends the arm declaration. The "-2" in the stat is that lane's in-flight work co-reported by git diff.

4. G0 UNIT TEST (the static gate the plan asks for)
   Inside test_kquant_cuda_and_cpu_parity's existing M loop, for M > 6 (M = 16) and every quant type that loop already
   covers, both arms are driven through nc_kquant_linear_f16_prompt_arm(..., variant, ...) - the variant is an argument,
   not the env, so one process exercises D-a and D-b2 and no file-scope cache can latch the first value. The case asserts
   (a) the arm ran and (b) cosine similarity against the existing fp64 reference >= 0.999, and accumulates min into a new
   arm_cos column of the existing PASS/CHECK line. Scratch passed is the real test buffer in element units,
   2*((N*K) + 16*(K+N)) = 225,280, against D-a's 112,640+1 and D-b2's 114,688+1 requirement - 2.00x and 1.96x headroom,
   matching the plan's corrected arithmetic (D12/D13). No buffer in the test changed.

5. COMPILE VALIDATION
   Command (per file, no link, no run, gcc-15 pin and ROCm 6.1.0 userspace as the script requires):
     OUT=run/obj-f16arm ./run/compile_check_nc_engine_gfx906.sh <file>
   Baselines were captured BEFORE any edit with the same script and the same flags.

   file                                    errors  warnings before  after   warning signature set
   nc_kquant_kernels.cu                    0       42               42      identical
   nc_unit_test.cpp                        0       1688             1688    identical
   nc_kernels.cu (consumer smoke test)     0       37               37      unchanged by me
   nc_engine.cu (consumer smoke test)      0       243              243     unchanged by me
   exit code 0 on all four; the compile driver reports -- done for each batch.
   Every warning present after the edit was present before it: the -Wsign-compare block at k_kquant_moe_w1_batched_q8,
   the five unused dsz parameters, the -Wunused-result cudaMalloc block, the unit test's nodiscard block and its
   unused sample_fn, and the two rocblas_set_atomics_mode deprecation notices that another lane's atomics pin introduced.
   No new warning, no new error. Line numbers inside the warning text shift because the file grew; the per-file warning
   counts and the per-kind signature sets are what were compared (run/nc_f16arm_sig_base.txt vs run/nc_f16arm_sig_final.txt,
   run/nc_f16arm_sig_unit_base.txt vs run/nc_f16arm_sig_unit_final.txt - both diffs empty).

   Evidence files under run/: nc_f16arm_baseline_compile_20261229.txt, nc_f16arm_kq_final5_20261229.txt,
   nc_f16arm_baseline_unit_test_compile_20261229.txt, nc_f16arm_unit_test_final_20261229.txt,
   nc_f16arm_final_all_20261229.txt, plus the two signature diffs above.

6. DEVIATIONS, EACH NAMED
   a. No branch in nc_kquant_linear_f32. The task text says "ahead of :1691, NOT in nc_kquant_linear_f32", and :1691 is
      inside nc_kquant_linear_f32; the two journals also disagree (plan rev 3 D5 forbids it, design journal E2 asks for
      it). Plan rev 3 is the later, approved document and D5 is explicit: that function serves the 36 F32 call sites per
      chunk (router logits, head), where a rounding change is unreadable and there is no gain. Left untouched.
   b. No pinned solution index anywhere, and no table row written. The check above exists so a future row can be
      validated at runtime instead of trusted from an offline decode.
   c. Range probe (plan step 2) not implemented. Its print belongs after nc_engine.cu:7390 and :7648, which is outside my
      file scope and in the file three other lanes are editing. Not started, not half-done.
   d. Atomics pin (plan step 0) not implemented by me: the tree already carries it from the determinism lane in
      cublas_v2.h and nc_rocblas_tuning.hpp, and I preserved it (including its two deprecation warnings).
   e. tune_rocblas.cpp scope note (plan step 4) not corrected: tools/hip is outside engine/src/nemochonk/. It is now
      false in the sense the plan predicts, because nc_kquant_linear does call nc_tuning::launch for f16/f16_f32.
   f. Docs (plan step 6) not written: nothing is measured, and the plan says not to document before measuring.
   g. nc_kquant_kernels.cuh does not exist in this tree; the K-quant declarations live in nc_kernels.cuh, which is where
      the arm's declaration went.

7. OPEN ISSUES FOR THE OPERATOR / NEXT LANE
   1. G1 arming line wording: the stderr line says what was REQUESTED, because the device decides reachability
      (fp32_prefill). On gfx906 that is always taken; on a bf16_tc card the line can appear while the arm does not run.
      If a leg must prove its own arm, the honest add is one line at first entry inside the fp32_prefill branch.
   2. G2 rate identity is unmeasured here by design. Whether the default pick for a shape is a dot2 kernel is a
      property of the running kernel, not of the family; the design journal's own numbers say the 8192 chunk defaults to
      dot2 for all 14 shapes and the 5317 tail does not for 11 of them. Report per shape, never aggregated.
   3. D-a's f16 C range at 65504 is the real exposure (worst on Dense w2, K = 12288) and nothing in this change probes it.
      Implement the plan's range probe before any 120k leg; the fallback is moving Dense w2 back to f32, never a clamp.
   4. The arm's scratch guard fires per call, not per process: a leg must fail on a single occurrence of
      "f16 prompt GEMM arm (variant N) scratch undersized", exactly as it fails on the existing one.
   5. unit test cos bound 0.999 is the file's existing bar, not a calibrated bar for this arm; it is a wiring gate
      (wrong dtype, transposed operand), not a quality gate. Quality is G4.
   6. Inherited limitation, unchanged by this arm: launch_dequant_t (nc_kquant_kernels.cu:1399) fills destinations for
      Q8_0 and for Q4_K/Q6_K/Q5_K/Q3_K only; Q2_K, Q4_0, Q4_1, Q5_0 and Q5_1 have no M > 6 dequant here, which is why
      the unit test skips those types above M = 6. The arm reaches the same call the f32 route reaches, so it adds no new
      gap and closes none: a future M > 6 route for those five types needs its own dequant first.
   7. Overlap report: nc_kernels.cuh and nc_rocblas_tuning.hpp both already carried other lanes' uncommitted edits
      (MoePartials declarations; atomics pin). I appended only, touched none of their lines, and reformatted nothing.
      nc_kquant_kernels.cu and nc_unit_test.cpp had no uncommitted edits when I started (verified with git diff first).
