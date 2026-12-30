NemoChonk W3 window plan, REV 2: bundled prefill measurement wave, 20261230
2026-12-30, repository /mnt/srcds/land-nemochonk/merge, branch nemochonk-merge, HEAD 84d8e9b0f7.
Engine line cites are the WORKING TREE as it stands 2026-12-30 01:35, not the HEAD blob: the wave's implementations
are uncommitted and HEAD's nc_engine.cu is 7983 lines against 9154 in the tree at 01:35 (nc_main.cpp 1597,
nc_kernels.cu 5847, nc_kquant_kernels.cu 1967), so a cite read from HEAD misses by up to 1171 lines. Every cite is
written "file:line (tree)" and a cite that names HEAD says so. The tree is still moving under other lanes, so 2.2
G2.3 requires a rebuild against the final tree and every cite is re-read at lock time.
Status: REV 2, ready for Oracle re-review. Operator window go granted 2026-12-30, recorded in 2.5. This file is a plan
and nothing in it is a boot authorization: read-only lane, no engine edit, no build, no boot, no GPU, no port 8010 or
8009 contact, no commit. The only file written is this one.

Why this plan exists. W2 closed the super-chunk as a measured negative and left the read term, the MoE expert
stage and the dense trunk as the three places where time is actually spent. Rev 2's status of the implementations,
all read from the tree rather than from the plans (2.1): the read ring LANDED; the phase timer LANDED as levels
0..3; the FP16 prompt GEMM LANDED as an operator-signed arm; the atomics pin, the ordered DSA selection and the CPU
static tiles LANDED and are default ON; the deterministic MoE partials LANDED as an opt-in; the dense gfx906 kernel
is a tool-level binary that has never been run; wider MXFP4 landed only as its unflagged step 1, because its width
switch is absent; and the GPU staging arm and the decode timer did NOT land. The quality gate LANDED as code, so it
is no longer a proposal. The operator's efficiency rule is that these share ONE window instead of one window each,
and that is why the three that did not land are recorded NOT MEASURED here instead of being given windows of their
own. This plan is the boot matrix, the gates, the order, the wall and the decision list for that window.

Revision note. Rev 1 was the first draft. Rev 2 (2026-12-30) does two things. It folds in what landed while the
draft was written (the rounding quality gate as four runnable files with the corpus pinned, and FP16 prompt GEMM as an
operator-approved arm with an atomics precondition). And it resolves the fifteen Oracle defects W1-W15, each one by
measurement or by a cited tree read, and each one recorded in section 2.6 with what changed. The largest of them are
that the engine NOW CONTAINS the read ring, the timer levels, the FP16 arm, the atomics pin and three default-ON
determinism fixes (W1, W3), that the ring and FP16 switches are load-time so two of the boot blocks become two boots
(W6), and that two gates the draft asked for cannot be read from this binary and are replaced by named substitutes
(W5, W8).

Operator decisions in force for this window, all of 2026-12-29/30 and all recorded in brainfile 22.11 plus 2.5 below:
F1 (deterministic DSA selector order), F4 (atomics pin) and the CPU static tiles are DEFAULT ON in this build, not one
boot behind an env var, and the DET boot is their opt-out control; F3 (deterministic MoE partials) is OPT-IN and its
0/1/reserve values must all be exercised; F2 (promotion stream-wait) is parked; the FP16 prompt GEMM D-a arm is signed
off under rule 72 with WikiText PPL and KLD as the replacement gate and D-b2 kept as the numeric control; DSA Q13 stays
open; and the window go is granted.

Labels used throughout, as in the W2 read-out:
  MEASURED  a number from W2 output under
            out/nemochonk_window_20261229_nemochonk_superchunk_stream_stats_and_rocblas_table_w2/ (W2),
            W1 output under out/nemochonk_window_20261229_prefill_config_bundle_w1/ (W1), or a file named.
  DERIVED   arithmetic on measured numbers, shown.
  STATIC    read from engine source or a tools/ file, not run.
  EST       a model with no measurement behind it; the band is given wherever possible.

Source documents this plan is built on
  W2 window and result   journal/nemochonk_superchunk_window_w2_plan_20261229.md sections 1-8
  W2 read-out and wave   journal/nemochonk_w2_analysis_and_next_wave_plan_20261229.md sections 1-3
  A1 read ring           journal/nemochonk_read_pipeline_implementation_plan_20261229.md (913 lines)
  wider MXFP4            journal/nemochonk_wider_mxfp4_implementation_plan_20261229.md (1132 lines)
  phase timer            journal/nemochonk_prefill_phase_timer_instrumentation_design_20261229.md (651 lines)
  GPU staging            journal/nemochonk_gpu_staging_host_miss_experts_implementation_plan_20261229.md (514 lines)
  quality gate           journal/nemochonk_quality_gate_design_20261229.md (461 lines)
  dense gfx906 kernel    journal/nemochonk_gfx906_custom_dense_gemm_kernel_20261229.md (compile-only prototype)
  decode step 0          journal/nemochonk_decode_tg_30tps_implementation_plan_20261229.md (435 lines, wc -l)
  FP16 prompt GEMM       journal/nemochonk_fp16_prompt_gemm_implementation_plan_20261229.md (560 lines, approved)
  atomics pin            journal/nemochonk_determinism_atomics_pin_design_20261229.md
  quality instrument     tools/nemochonk_rounding_quality_gate.py, its metrics module, its test file and
                         its head bench (four files, landed 2026-12-29, untracked), work dir out/qgate_w3/
  quality head cost      journal/nemochonk_quality_gate_implementation_20261229.md (measured 46.5 s pass)
  regime                 tools/nemochonk_benchmark_regime.py, out/window_binaries_20261227/nemochonk_regime_chunks.json
  harness                out/nemochonk_window_20261229_nemochonk_superchunk_stream_stats_and_rocblas_table_w2/
  lock, RAM budget       journal/gpu_window_host_ram_budget_and_device_local_probe_20261228.md sections 1.4-1.6
  launcher, stop         journal/start_dflash2_probe_window_20261227.sh sha ffd75534c1fd3d86
                         journal/stop_dflash2_probe_window_20261227.sh sha a3050d53bd237628
  RUNBOOK LANE, rev 2    out/nemochonk_window_20261230_w3_prefill_measured_wave/W3_RUN_ORDER.txt (550 lines), the
                         reconciled operative order: two-boot B2, two-boot B6 with B0 as control, F3 two live
                         boots (it loads), DET opt-out, DEC step A at reserve 1.0, three preboot files, measured
                         costs.
                         Its W3_PREBOOT_TEMPLATE.txt, check_leg.sh, run_leg_arm.sh, slice_leg_stats_w3.py,
                         run_engine_free_slot.sh, run_lock_w3.sh and build_measured_wave_requests_w3.py are the
                         harness this plan now names.
  BUILD LANE             out/nemochonk_window_20261230_w3_prefill_measured_wave/RUN_ORDER_W3.txt (202 lines),
                         PREBOOT_TEMPLATE_W3.txt (40), W3_BUILD_NOTES.txt (266 lines, rewritten for build 4),
                         w3_env.sh and the fifteen scripts listed in W3_BUILD_NOTES.txt section 8.
  binary under test      out/window_binaries_20261230_wave3/standalone_gfx906_build/strata-nemochonk, sha
                         9f76a5a2ef479f87d5d4717fd0f902feeae5ad63dc58fd9ffa6cd82e15085ba4, build 4 of 4, FINAL,
                         built 2026-12-30 01:51 from the working tree at engine digest 4534d9fe... (verified against
                         the file on disk at 02:05: mtime 01:51:21, sha recomputed and identical). The three
                         earlier builds cba9f9b4... / dd5d8f65... / f25b1e3d... are SUPERSEDED history and are
                         not operative anywhere in this plan (W3_BUILD_NOTES.txt lists all four). G2.3 still
                         requires a rebuild if the tree moves after 01:31: see 2.2 G2.1 and W15.

===============================================================
1. WHAT THIS WINDOW DECIDES, AND WHAT IT CANNOT
===============================================================

Eight questions, in the order they must be answered. Each one is either answered by a boot in section 5 or is
recorded NOT MEASURED with the reason.

  Q1  Does the cold read term respond at all, and by how much, at the same host budget and the same residency
      split? (A1 read ring, LOAD-TIME switch, A/B across TWO class-22 boots; W6.) This is the wave's headline: the
      only speed item that is EXACT by construction and whose ceiling is a measured drive headroom rather than a
      model of two arithmetic rates. The price of the second boot is a page-cache and box-state confound, which is
      why each boot opens with a warm-up leg and the gate reads read_bytes and streamed_experts per chunk rather
      than wall alone.
  Q2  What is the MoE expert stage's share of the chunk in seconds, per layer, at a known group width?
      (phase timer level 2 and 3.) Every wider-MXFP4 multiplier rests on this denominator and it does not
      exist yet: the ISA-implied stage is 8.33 s/chunk and the design's earlier model was 15-20 s.
  Q3  Is the fixed-trip token loop plus store mask worth what the compiled ISA says (1.91x on the per-token
      stream at unchanged width), and does G=16 add anything on top at no occupancy cost? (wider MXFP4,
      build-level for step 1 and load-level for the width.) STATUS AT REV 2: step 1 is in the tree and in the W3
      binary; the width half is NOT MEASURABLE, because STRATA_NC_MXFP4_GROUP_TOKENS returns zero hits anywhere
      under engine/src/nemochonk (STATIC, this lane, 2026-12-30 01:00). The B3 boot is therefore dropped and Q3 is
      answered as "step 1 is in the baseline, no separate timing exists for it, width NOT MEASURED". G=32 falls
      with it.
  Q4  Does the custom gfx906 dense GEMM beat rocBLAS f16_f32 on the six real shapes at M=8192, and by how much
      against the FP32 path the engine runs today? (engine-free two-arm compare, tool-level, no engine change.)
      Rev 2 caveat, from brainfile 22.4: the dense trunk stage is 2.81 s per card per chunk, 3.66 percent of the
      76.85 s chunk, so every dense GEMM lever is worth 1.0-1.7 percent of wall, at or under this box's 1.5-2
      percent noise floor. Q4 is still measured (it is engine-free and cheap) but it is a tool-level answer and
      the wave's rule is DO NOT PORT the dense GEMM on its strength.
  Q5  What is the achieved FP32 efficiency of the grouped MXFP4 expert kernels on a known FLOP count? This is
      the variable that decides whether GPU staging of host-resident misses is worth a window at all
      (staging plan 8.3c: 5 percent park, 29 percent run). STATUS AT REV 2: NOT MEASURED. The only home for the
      probe is nc_unit_test (6.2), and that suite aborts on the pre-existing rocBLAS handle bug before its
      host-budget block (G2.7). So Q5 is recorded NOT MEASURED and the staging arm stays parked.
  Q6  What does a decode step cost, per token, in misses, promotion volume and read time? (decode step-0 timer.)
      No decode phase split has ever been produced on this path. STATUS AT REV 2: the decode timer does not exist.
      STRATA_NC_STREAM_STATS_DECODE returns zero hits under engine/src/nemochonk, and the [nc-stream] and
      [nc-trunk]/[nc-moe] lines are explicitly silent for a T == 1 decode call (nc_engine.cu:8167-8179, tree). So
      Q6 is answered as decode tok/s and read volume per token at two depths ONLY, and misses per token,
      promotion volume per token and the per-call phase split are NOT MEASURED. The decode boot itself survives,
      because it still produces the first decode tok/s at 80k depth on this binary.
  Q7  What is this box's own quality noise floor (C0), so that the rounding arms of later waves have a gate
      that survives the open rule-55 finding? (quality slot QS1.) The instrument now exists and the corpus is
      already pinned, so this is the cheapest question in the window and the one every later rounding arm needs.
  Q8  Does the FP16 prompt GEMM route, operator-approved on 2026-12-29, actually reach its own band on this
      library, and does it stay inside the quality tier? (load-time env, TWO boots: D-a and its D-b2 control,
      B0 as the arm's off side, plus its own quality arm.) It is also the one arm in the window that changes
      NUMBERS rather than only the order they are added in, so it carries the full QS2 treatment and not a spot
      check, graded as a1_rate for D-a and a1 for D-b2 (W4).

Cannot be decided here, stated up front so no reader expects it:
  - No token-equality (sha) claim of any kind. The W2 control binary failed its own temperature-0 pair twice
    (W2 summary section 6; MEASURED g5_b1_a 01ea7301 vs g5_b1_b 8e841d93, first difference at char 0). Every
    arm actually in this window is either EXACT by construction (read ring, timer levels, dense kernel
    correctness) or print-only (no numeric effect) or carries the quality gate (the FP16 route). Nothing is
    accepted on a sha, and rule 72 waives the sha gate for exactly that reason (2.5).
  - No answer on the rule-55 bug itself. The investigation lane (journal/nemochonk_temp0_nonreproducibility_
    investigation_20261229.md) ranks three mechanisms and measures one (expert residency moved between the two
    "identical" runs: hit 84.7 vs 83.4 percent on b2, 84.5 vs 88.1 on b1x). Fixing it is not this window's work.
  - No super-chunk arm of any kind. W2 measured it slower at S=8192 and S=16384 at both prompt sizes and it
    costs expert residency (MEASURED 4312 -> 4004 at S=16384). NC_SUPERCHUNK=0 and --superchunk absent on every
    boot here.
  - No 300 MiB reserve rung, no cross-card pipeline, no promotion-policy change, no MTP.

===============================================================
2. PRECONDITIONS: WHAT MUST BE TRUE BEFORE THE LOCK IS TAKEN
===============================================================

2.1 Implementations, and what happens when one is missing
  THIS SECTION IS REWRITTEN AT REV 2 (defect W1). Rev 1 said no switch existed, and it said so by pointing at
  HEAD: a grep over engine/src/nemochonk returned nothing for STRATA_NC_READ_RING, STRATA_NC_MXFP4_GROUP_TOKENS,
  STRATA_NC_MOE_PROBE, STRATA_NC_STAGE_HOST_MISS, and STRATA_NC_STREAM_STATS was "still a bool at
  nc_engine.cu:59". That was wrong twice over. The wave's implementations are UNCOMMITTED, so HEAD is the wrong
  place to look, and the working tree has since gained most of the switch set. The table below is the tree as it
  stands 2026-12-30 01:00, every row confirmed by reading the getenv site, so it is STATIC and current. The rule
  it keeps from rev 1 is the important one: an arm whose load line cannot appear is NOT MEASURED with the reason,
  and no boot is attempted for it.

  arm / switch                          where it lives in the tree (2026-12-30 01:00)        absent or inert today
  --------------------------------------------------------------------------------------------------------------
  STRATA_NC_STREAM_STATS 0..3           int level, nc_engine.cu:60-93 (tree); L1 [nc-stream],  nothing
                                        L2 +[nc-trunk]/[nc-moe], L3 + the sampled DSA split
  STRATA_NC_MOE_PROBE                   nc_engine.cu:86-90; needs level >= 2 or prints one
                                        warning and stays off
  STRATA_NC_DSA_PROBE                   nc_engine.cu:97-107 and :2768-2789; prints [nc-probe]
                                        kind=TILECALL, one block, own prefix
  --nc-read-ring N / STRATA_NC_READ_RING  nc_main.cpp:1158-1195; 0 off, 4..16 clamped, else exit 2
  --nc-read-threads / _DIRECT / _REPACK  nc_main.cpp:1161-1184; readers 1..8 default 4
  --nc-read-pipeline / STRATA_NC_READ_PIPELINE  nc_main.cpp:1185, READ ONCE AT LOAD (W6)
  STRATA_NC_F16_PROMPT_GEMM 0|1|2       nc_kquant_kernels.cu:1451-1472; 1 = D-a f16/f16,
                                        2 = D-b2 f16/f32, both print an arming line
  STRATA_NC_ATOMICS_PIN                 hip_compat/cublas_v2.h:16-21, DEFAULT ON, a literal 0
                                        is the only opt-out; call sites nc_engine.cu:6088
                                        and nc_rocblas_tuning.hpp:343
  STRATA_NC_DSA_ORDERED_TOPK            nc_kernels.cu:3338-3343, DEFAULT ON, literal 0 opt-out
  STRATA_NC_CPU_STATIC_TILES            nc_cpu_mxfp4.cpp:608-618, DEFAULT ON, literal 0 opt-out
  STRATA_NC_DSA_TILE=1                  nc_kernels.cu:2893-2902, default OFF by design
  STRATA_NC_MOE_PARTIALS 0|1|reserve    nc_engine.cu:109-124, per-card table and its
                                        allocation guard at :6538-6561 (refuse test
                                        :6550-6556), residency report at :7531-7545;
                                        refusals at :6100-6127 (peer tier, K-quant
                                        experts) and :6403-6407 (super-chunk)
  STRATA_NC_COLD_STAGE_DEPTH 2..8       nc_engine.cu:126-146, default 2, out of range
                                        prints one line and keeps 2; a ring boot sets the
                                        depth itself at :7086 instead of reading it
  --decode-verify 0..5, --decode-chunk  nc_main.cpp:239-243, :1042-1061; engine use at
                                        nc_engine.cu:6316-6317 and :8185
  STRATA_NC_MXFP4_GROUP_TOKENS          NOT IN THE TREE, zero hits under engine/src/nemochonk   Q3 width half NOT
                                                                                               MEASURED, B3 and B3b
                                                                                               dropped
  --stage-host-miss / _STAGE_HOST_MISS  NOT IN THE TREE, zero hits                               Q5 and the staging
                                                                                               arm NOT MEASURED; Q5
                                                                                               also loses its probe
                                                                                               home to the nc_unit_test
                                                                                               abort (G2.7)
  STRATA_NC_STREAM_STATS_DECODE         NOT IN THE TREE, zero hits                               Q6 partial only; the
                                                                                               [nc-decode] row does not
                                                                                               exist and a T == 1 call
                                                                                               is silent by construction
                                                                                               (nc_engine.cu:8167-8179)
  [nc-cpu] and [nc-layer] prefixes      NOT IN THE TREE; only [nc-stream], [nc-trunk],         the cpu_phase_us and
                                        [nc-moe], [nc-probe] exist                               layer-histogram rows of
                                                                                               rev 1's 5.5 are NOT
                                                                                               MEASURED (W7)
  custom dense kernel, tool level       tools/hip/build-nc-dense-gfx906/nc_dense_gfx906,        request-level arm needs
                                        130.3 KB, source 1359 lines, 7 kernels, 288            integration and a
                                        v_dot2_f32_f16, 64 VGPR, 0 spills (W9)                  separate sign-off
  quality gate                          tools/nemochonk_rounding_quality_gate.py 1937 lines  nothing: --selftest
                                        plus metrics 385, test 366, head bench 107 (W10)       15/15 passes today

  What this changes for the matrix, boot by boot: B2 keeps its TWO boots and is now an A/B on a switch that
  really exists (W6); B6 keeps its two boots and B0 is the control; B1 and B1b are level 2 and level 3 of a real
  timer; F3 has real code behind it and loads on this two-card shape, on the determinism lane's written answer
  (W14, R3-1); DET
  is the opt-out control for three defaults that ARE on; DEC runs and answers tok/s only; B3, B3b, B4 and B5 are
  gone, and B4's decode content is folded into DEC.

  New since this plan's inputs were read (2026-12-29, 19:00-20:25). Two arms and one instrument landed as
  documents and, in one case, as code. Facts, all STATIC/MEASURED by reading the tree and the four tool files:
    - tools/nemochonk_rounding_quality_gate.py exists, 1937 lines by wc -l (rev 1 said 1839, which was the
      line count before the D1-D4 review fixes; defect W10), untracked, with
      tools/nemochonk_quality_gate_metrics.py (385 lines, its head and statistics),
      tools/test_nemochonk_rounding_quality_gate.py (366 lines, rev 1 said 281) and
      tools/bench_nemochonk_quality_gate_head.py (107 lines, the head's measured cost). Modes: --corpus --dump
      --score --kld --precheck --compare --functional --selftest. Already run green offline: --selftest 15/15
      (measured by running it in this lane on 2026-12-30 00:41 and again at 01:00; rev 1 said 14/14 and the tool has since gained a
      check), the test file 26/26 plus 1 pytest, --corpus run for real. The design's section 2 cost model is now a
      measured tool, and 7.2 uses its numbers.
    - out/qgate_w3/manifest.json exists, created 2026-12-29T20:17:03+0100 at git 84d8e9b0f7: 6 windows of 4096
      tokens over wiki.test.raw sha bbf94c53a05abe9ee670d3b6343608095822c85e26de37c70b24fc571964574a (pinned:
      true), 292773 tokens of corpus, 6 ids files with their own shas. So the QS1 corpus step is already done
      and the window does not spend time on it.
    - journal/nemochonk_fp16_prompt_gemm_implementation_plan_20261229.md (560 lines) is an OPERATOR-APPROVED
      rounding arm (rule 72), D-a rate / D-b2 control, env STRATA_NC_F16_PROMPT_GEMM. It says 3-6 percent of the
      prefill wall (110-114 tok/s at 120k) but that arithmetic rests on a 10.08 s dense stage, and brainfile 22.4
      re-measured that stage at 2.81 s per card per chunk; so the band above is the arm's own EST and this plan
      does not repeat it as an expectation. The arm also states the atomics pin is a PRECONDITION of its
      measurement (5.4), and that pin is now default ON in the tree, so the precondition is satisfied by the
      binary rather than by a boot.
    - journal/nemochonk_determinism_atomics_pin_design_20261229.md designed that pin. IT HAS SINCE LANDED, and as
      a default: hip_compat/cublas_v2.h:16-21 carries nc_atomics_pin_enabled() (STRATA_NC_ATOMICS_PIN, default
      ON, a literal 0 the only opt-out) with two call sites, nc_engine.cu:6088 and nc_rocblas_tuning.hpp:343.
      REV 1 NAMED THIS SWITCH STRATA_NC_ROCM_ATOMICS, which does not exist (defect W2); the real name is
      STRATA_NC_ATOMICS_PIN. Its cost is -0.02 percent transferred from another model and still has to be
      re-measured here, which DET does.
  What the ENGINE still does not contain, from the same grep, is exactly three names: STRATA_NC_MXFP4_GROUP_TOKENS,
  STRATA_NC_STAGE_HOST_MISS and STRATA_NC_STREAM_STATS_DECODE, plus every [nc-cpu] and [nc-layer] print. Those
  three arms and those two prints are the ones this plan records NOT MEASURED.

2.2 Binary and source gate, before any boot
  G2.1  CHANGED AT REV 2 (W15, and the W3 build lane's own deviation). Rev 1 asked for HEAD plus a clean
        "git status --porcelain --untracked-files=no". That gate CANNOT hold for this wave: the arms being measured
        are uncommitted, so the tracked tree is dirty by construction (16 engine/ entries at rev 2, and the
        tracked-dirty count includes journals). The gate that replaces it is the one the build lane already
        implemented in run_build_gates.sh, and it is STRONGER for this purpose because it hashes the bytes that
        were compiled:
          G2.1_head=<git rev-parse HEAD>                          expected 84d8e9b0f7531bdf529bbf56ff4fd1b922c52be9
          G2.1_engine_tree_entries_changed_or_added               16
          G2.1_engine_tree_digest=<sha256 over "sha256sum of every engine/ path in git status --porcelain">
                                                                  the FINAL binary's build-time value is 4534d9fe...
          A digest that is not the binary's build-time digest means the binary is STALE and the boot does not
          happen. SUPERSEDED HISTORY, kept only so the rebuild is explainable: at rev 2 on 2026-12-30 01:00 the
          command returned 83fca2c0cf7365e0... (16 entries) against a binary built at 03d3d325..., and that mismatch
          is what forced build 4 above. Neither value is operative. The operative value is 4534d9fe..., measured
          identical before, during and after build 4 and through the unit-test build. The gate is unchanged: re-run it before the boot, and rebuild if it has moved past 4534d9fe...
          (W15, 2.2 G2.3).
        The window owner still decides whether to commit the engine files before the window opens. Committing would
        let a HEAD-plus-clean gate pass and would NOT change the binary (same sources, same build directory, and
        the build-directory path is what is embedded, G2.4). This plan does not decide it, and does not commit.
  G2.2  The engine blob of that commit is recorded, and "git diff <engine-commit> HEAD -- engine/" is empty or
        every difference is named in W3_BUILD_NOTES.txt, with the digest of G2.1 beside it.
  G2.3  New build directory out/window_binaries_20261230_wave3/standalone_gfx906_build. A build into an
        existing tree is a no-op and proves nothing (W2 2.3). Configure line, exact, with the gcc-15 pin and
        the -isystem, plus -DNEMOCHONK_HIP=ON -DSTRATA_HIP_GFX906=ON -DCMAKE_HIP_ARCHITECTURES=gfx906
        -DCMAKE_HIP_COMPILER=/opt/rocm-6.1.0/llvm/bin/clang++ -DCMAKE_PREFIX_PATH=/opt/rocm-6.1.0
        -DCMAKE_HIP_FLAGS="--gcc-install-dir=/usr/lib/gcc/x86_64-linux-gnu/15 -isystem /opt/rocm-6.1.0/include"
        -DSTRATA_ENABLE_DFLASH2=ON -DSTRATA_HAVE_DFLASH2=OFF, from out/window_binaries_20261229_superchunk/.
        Configure must log "strata-nemochonk: HIP 6.1.40091 targets = gfx906"; no such line, stop.
        Measured build cost on these bytes: WALL_S=39 cold and 26 incremental at -j 6 for the strata-nemochonk
        target (W3_BUILD_NOTES.txt section 3, three builds on 2026-12-29/30), 6-8 s for nc_unit_test; allow 5 min
        cold, backgrounded at nice 10.
        BUILT, FOUR TIMES, LAST ONE FINAL (W15). Builds 1-3 (cba9f9b4..., dd5d8f65..., f25b1e3d...) were
        overtaken while other lanes kept editing engine/; build 4, sha
        9f76a5a2ef479f87d5d4717fd0f902feeae5ad63dc58fd9ffa6cd82e15085ba4 at 01:51, was built from tree digest
        4534d9fe... after the sources last moved at 01:31, and is the binary this plan names. The sequence still
        stands for the window: if any lane edits engine/ after 01:31, settle it, rebuild into this same build
        directory, then re-run run_build_gates.sh and compare G2.1_engine_tree_digest against the new build-time
        value. A boot from a binary whose digest does not match the tree at boot time measures sources nobody
        wrote down.
  G2.4  sha256sum the binary and keep one proof copy. DONE by the build lane, in the evidence directory rather
        than a separate out/sha_proof_20261230_wave3/ tree: out/nemochonk_window_20261230_w3_prefill_measured_wave/
        sha_proof/strata-nemochonk-20261230-w3, which sha256sums to 9f76a5a2ef479f87d5d4717fd0f902feeae5ad63
        dc58fd9ffa6cd82e15085ba4, identical to the booted path (checked 02:10). Note, and this matters for the
        two-binary comparison in 4.2: the build-directory path is embedded in the binary, so the same commit
        built into a different -B directory yields a different sha. Cross-build equality is never assumed.
  G2.5  strings -a <bin> | grep -c, one line per arm: one for each new flag and env name this window intends to
        use. A zero for an intended arm means that arm is NOT MEASURED, not "probably fine". The build lane ran this
        pass on the FINAL binary (build 4, 9f76a5a2..., 01:51) and its answer is the ARM_LIVE / ARM_ABSENT split of
        2.1: live are STRATA_NC_STREAM_STATS, MOE_PROBE, DSA_PROBE, READ_RING, READ_PIPELINE, READ_THREADS,
        READ_DIRECT, READ_REPACK, F16_PROMPT_GEMM, ATOMICS_PIN, DSA_ORDERED_TOPK, CPU_STATIC_TILES, MOE_PARTIALS,
        COLD_STAGE_DEPTH, DSA_TILE and the --decode-verify/--decode-chunk flags; absent are exactly the three of
        2.1. The counts are a property of the bytes, so re-run the pass on the booted file: if G2.3 forced a rebuild
        after 01:51, the strings must be re-read from that new binary.
  G2.6  ldd under LD_LIBRARY_PATH=/home/srcds/rocm-gfx906-xnack/lib:/opt/rocm-6.1.0/lib: libamdhip64.so.6 and
        libhipblas.so.2 from /opt/rocm-6.1.0/lib, librocblas.so.4 from /home/srcds/rocm-gfx906-xnack/lib,
        nothing "not found". Anything else: the binary is not booted.
  G2.7  nc_unit_test built and run in the same directory, result recorded verbatim. W2 recorded it as BUILT and
        RAN then ABORTED on the pre-existing rocBLAS "Handle object destroyed while device memory still in use"
        abort, so it certifies nothing until that is fixed. The W3 build lane built it and did NOT run it,
        correctly, because that lane may not execute on the GPU. FINAL unit-test binary: sha
        06b81a7abe7ea63a4afbad1b0b60d62268a9c87676e7cc8ca54cb310d6884ef6 (build 4, W3_BUILD_NOTES.txt). The
        7781d177... value from builds 1-3 is SUPERSEDED: nc_unit_test.cpp was rewritten at 01:19, which is why build
        4 differs.
        The window opener runs it and repeats the same honesty: a suite that aborts before its host-budget block is
        not a green suite, and that abort is also why Q5 (6.2) is NOT MEASURED in this window.
  G2.8  Per-arm load-line greps, each written into check_boot.sh so a missing line refuses the boot. The W3 copy
        of check_boot.sh already implements the first three and the timer line; the last two rows are corrected
        here because the width line does not exist and the level-1 identity claim does not hold (W1, W5):
          "[nc] super-chunk:"                 must NOT appear (NC_SUPERCHUNK=0)
          "read pipeline: ring R="            appears exactly once, values match the preboot file, and must not say
                                              "not armed" on a ring boot
          "Host expert budget:"               total 20.00 or 22.00 GiB, matching the boot class in 10
          the F16 arming row on a B6 boot, naming the dtype taken; no such row = arm not measured
          the MOE_PARTIALS per-card residency report on an F3 boot (nc_engine.cu:7537-7544, tree), naming
                                              the slots per MoE layer it costs; if the boot printed the allocation
                                              guard's message instead, that text is the record (W14, R3-1)
          no "[nc] STRATA_NC_MXFP4_GROUP_TOKENS" line is requested at all: the switch is not in the tree (2.1)
          the timer is judged by content, not by absence: at level 1 there must be NO [nc-trunk] and NO [nc-moe]
                                              line, and the [nc-stream] line is compared field by field against
                                              W2's, with the known new fields allowed (W5)

2.3 Box state, before the first boot
  - Cards idle: /sys/class/drm/card2 and card3 mem_info_vram_used about 10 MiB each. Anything above 1 GiB is a
    leaked holder: stop, do not boot (2026-12-28 precedent: 12.7 GiB held with no /dev/kfd holder, only a
    reboot cleared it).
  - No /dev/kfd holder other than this lane.
  - card2 is 0000:04:00.0, card3 0000:09:00.0. card2 is the card that resets; seven ejections and ring page0
    timeouts are on record for it. The kernel-line counter below is keyed to 0000:04:00.0 for that reason.
  - Game closed, and named as closed in the window summary. The game runs on the iGPU and costs 3-5 GiB of
    system RAM, which is a named boot-state confound (AGENTS.md box specifics; measurement discipline).
  - MemAvailable about 28-31 GiB before a boot (MEASURED W2 preboot files: 31129, 28188 MiB). The launcher's
    refuse-before-boot gate is NC_MEMAVAIL_MIN_MIB=16384 for a 22 GiB scope; the in-leg abort floor is
    NC_ABORT_FLOOR_MIB=2048. They are different numbers and both stay (5.1, 3.6).
  - Swap: whatever the box carries is informational; the gate is the engine's VmSwap and the scope cgroup's
    memory.swap.current (3.6, 5.5), because box-wide swap moves for reasons this window cannot control.

2.4 Prod 8009, and the local turn gate
  Prod 8009 is Qwen4/swift and this lane never stops or restarts it (AGENTS.md serving lane rules; W1 and W2
  both ran this way). Before the first boot and after the last stop: health 200 AND one real completion, not
  health alone (W2 recorded health 200 and a 200 completion in 32.4 s with reply "ready"). Health-only is not a
  gate, it is a hope.
  No local Swift turn may be mid-flight across a boot window: a local turn dies with ConnectionRefused when the
  engine it runs on goes down. Verify idle before the lock, and announce window_id and window_end to the Qwen4
  lane ses_d52ddaec5ffeyPsu0SzOGtveuy (that id; the ...Psz0... variant in older notes is wrong). Until that
  lane answers, the window is not open. No answer in 10 minutes: report and wait.

2.5 Operator decisions this window runs under (brainfile 22.11 plus the 2026-12-30 go)
  WINDOW GO      Explicit operator go granted 2026-12-30 for this W3 window. It authorizes the window, not the
                 boots: the lock protocol of 3.4, the prod preflight of 2.4 and the gates of 2.2 all still run, and
                 the go does not survive a stale binary (W15) or an unrebuilt tree.
  F1             Deterministic DSA selector order. DEFAULT ON in this build; opt-out is the literal
                 STRATA_NC_DSA_ORDERED_TOPK=0 (nc_kernels.cu:3338-3343).
  F4             Atomics pin. DEFAULT ON; opt-out is the literal STRATA_NC_ATOMICS_PIN=0
                 (hip_compat/cublas_v2.h:16-21). This is also the FP16 arm's stated precondition, so B6 needs no
                 extra boot for it.
  CPU tiles      CPU static tiles. DEFAULT ON; opt-out is the literal STRATA_NC_CPU_STATIC_TILES=0
                 (nc_cpu_mxfp4.cpp:608-618).
  F1+F4+tiles    These three are not measured as arms. They are in EVERY leg, which is what "the W3 baseline" now
                 means, and the DET boot (the DET block of 5.4) is their joint opt-out control:
                 the only boot in the window that turns any of them off.
  F3             Deterministic MoE partials, OPT-IN and default off. All three values must be exercised:
                 0 (implicit, every other boot), 1, and reserve. Its two boots are the F3 block of 5.4.
  F2             Promotion stream-wait: PARKED by the operator. No work, no boot, not mentioned again.
  D-a            FP16 prompt GEMM D-a (f16 in, f32 accumulate, f16 out, HHS dot2) SIGNED OFF under rule 72,
                 2026-12-29, including the extra 2^-11 narrowing of C. The replacement gate is WikiText PPL and KLD
                 before and after, which is QS1 plus QS2 a1_rate; D-b2 stays the numeric control and is not a
                 second quality gate. See 7.4 and the QS2 block of 5.4.
  DSA Q13        Still OPEN (two boots per arm, or a runtime control). Nothing in this plan depends on the answer,
                 because the only DSA switch it touches is the default-ON ordered selection, which is not an arm.
  rule 72        The temp-0 sha gate stays waived, and its replacements are the baseline-versus-baseline spread
                 control inside each boot plus the WikiText instrument. No sha is a gate anywhere in this plan.
  still open     Rule-72 substitutions for the remaining W3 arms beyond D-a are not yet answered. That touches
                 nothing in this matrix: read ring, timer, decode and the dense tool are EXACT or print-only, and
                 the only rounding arm in the window is D-a.

2.6 The fifteen Oracle defects W1-W15, and what this revision does with each
  W1   "the plan says no switch exists". CORRECTED, and that was the biggest error in rev 1. Section 2.1 is
       rewritten against the working tree: the read ring, the timer levels, MOE_PROBE, DSA_PROBE,
       F16_PROMPT_GEMM, ATOMICS_PIN, DSA_ORDERED_TOPK, CPU_STATIC_TILES, MOE_PARTIALS, COLD_STAGE_DEPTH, DSA_TILE
       and --decode-verify/--decode-chunk all exist. Exactly three arms remain absent and are named NOT MEASURED.
  W2   "wrong env name". CORRECTED wherever it appeared (rev-1 lines 134, 513, 1291 and the 2.1 row): the switch
       is STRATA_NC_ATOMICS_PIN, default ON, and STRATA_NC_ROCM_ATOMICS is not a name in this tree.
  W3   "operator decisions not applied". APPLIED as a new section 2.5 and onto the matrix: the F3 arm is the F3
       block of 5.4, the F1/F4/CPU-tile default-ON statement plus the DET opt-out is the DET block of 5.4, the
       rule-72 D-a sign-off is 7.4 plus the QS2 block of 5.4, and the window go is the first line of 2.5. Rev 1
       also still asked the operator whether the pin was signed off (old O2); that question is withdrawn.
  W4   "QS2 grades D-b2 while B6 measures D-a". CORRECTED. The tool has both arms: a1 is STRATA_NC_F16_PROMPT_GEMM=2
       (D-b2, the numeric CONTROL) and a1_rate is =1 (D-a, the arm B6 times). QS2 now grades D-a as a1_rate and
       D-b2 as a1, in one sentence, and the QS2 block of 5.4 says which number came from which boot.
  W5   "level-1 byte identity is impossible". CORRECTED and the gate is dropped, not fudged. The [nc-stream] line
       in this tree has read-pipe fields appended ("read_pipe_on=%d ring_depth=%d ring_readers=%d ring_direct=%d
       ring_repack=%d read_wait_ms=%.3f reader_read_ms=%.3f reader_repack_ms=%.3f read_inflight_max=%d
       short_reads=%llu pread_fallbacks=%llu", nc_engine.cu:2741-2758 tree), so no level-1 line can equal W2's
       field list. The replacement gate is a field-by-field comparison with those eleven fields allowed as additions,
       plus the two content gates that DO bind: no [nc-trunk] and no [nc-moe] at level 1, and the arithmetic
       sanity check at level 2.
  W6   "B2 one-boot request-time A/B is impossible". CORRECTED. --nc-read-pipeline / STRATA_NC_READ_PIPELINE is
       read once at load (nc_main.cpp:1185, tree) and assigned to the engine member at
       nc_engine.cu:8153-8154; nothing in the HTTP layer carries it, so alternating it inside one boot yields two
       identical legs. B2 becomes two class-22 boots, exactly as W3_RUN_ORDER.txt has it, with read_bytes and
       streamed_experts within 0.1 percent as the cross-boot identity check.
       NOTE, measured at rev 2 and worth knowing before the window: nc_engine.hpp:50 declares
       "bool read_pipeline = true" and nc_engine.cu:8153-8154 copies opts_.read_pipeline into the engine member at
       each request boundary, so the switch is a load-time flag on a request-boundary latch. It is still one value
       per process, which is why the two-boot design stands, and the reason rev 1 believed otherwise is now
       identified: the flag's own help text at nc_main.cpp:161-162 says "so one boot can compare both read paths".
       That sentence is wrong for this tree. Nothing in nc_http_server.hpp reads the field, so no request can move
       it, and two legs from one boot differ only by noise. The plan's own test of this is cheap and worth keeping:
       if a future build DOES carry it per request, the two boots collapse into one and the cross-boot byte gate
       becomes a within-boot one.
  W7   "B1 measures [nc-cpu]/[nc-layer]/level-3 split that do not exist". CORRECTED. Only [nc-stream], [nc-trunk],
       [nc-moe] and [nc-probe] exist. [nc-moe] prints kernel_ms=-1 and host_gap_ms=-1 by construction
       (nc_engine.cu:2879-2885), and there is no level-3 per-launch ring and no cpu_phase_us. B1's own text now
       says this and the two rows are listed NOT MEASURED. B1b keeps its own boot, because level 2 and level 3 do
       differ: level 3 adds the sampled [nc-probe] kind=TILECALL split on one pinned DSA block
       (nc_engine.cu:2768-2789), and that block is named by STRATA_NC_DSA_PROBE, not STRATA_NC_MOE_PROBE.
  W8   "B6's range probe count-above-65504 == 0 does not exist". CORRECTED. There is no 65504 print in
       nc_kquant_kernels.cu; the arming row and the scratch-undersized error are the only prints there. The gate is
       REPLACED, not waived, by: the arming row naming the dtype taken; an empty scratch-undersized scan; the
       finiteness scan the quality instrument runs over both final_norm dumps; and the QS2 verdict against the C0
       floor. The record must say this is weaker than a per-shape max|D|.
  W9   "dense binary figure stale". CORRECTED to the measured values: nc_dense_gfx906 is 130.3 KB (rev 1 said
       41.3 KB), built from tools/hip/nc_dense_gfx906.hip, 1359 source lines, 7 kernels in .notes, 288
       v_dot2_f32_f16 instructions, 64 VGPR, 0 spills, 12,800 B LDS, and still never executed. Measured with ls,
       wc -l and grep on the .notes/.isa files at rev 2.
  W10  "quality tool line counts stale". CORRECTED: 1937 / 385 / 366 / 107 lines by wc -l, --selftest 15/15 by
       running it, 26/26 offline checks plus 1 pytest in the test file. Rev 1's 1839 / 281 / 14-of-14 were the
       pre-review-fix numbers.
  W11  "B4 decode timer absent". CORRECTED. STRATA_NC_STREAM_STATS_DECODE is not in the tree, and a T == 1 call is
       silent by construction (nc_engine.cu:8167-8179), so B4 as written cannot measure anything. It is replaced by
       DEC (the DEC block of 5.4), which answers tok/s and read volume only and records the rest NOT
       MEASURED.
  W12  "status/date stale". CORRECTED here and at the top: REV 2, 2026-12-30, window go granted, no "DRAFT",
       no in-flight wording, and the rev-1 claim that this is the only file in the tree that changes is restated
       correctly: it is the only file THIS LANE writes.
  W13  "line cites anchored to HEAD while the tree is dirty". CORRECTED. HEAD 84d8e9b0f7 carries nc_engine.cu at
       7983 lines and the tree has 9154 at 01:35 (nc_main.cpp 1597, nc_kernels.cu 5847, nc_engine.hpp 657; the count
       moves with every other lane's edit). Every cite in
       this plan is now a working-tree line and marked "(tree)". Rev 1 cited nc_engine.cu:59, :57-64, :7098 and
       :5545-5547; the same facts live at :60-90, :109-146, :8167-8179 and :6368-6369 in the tree.
  W14  "reconcile with W3_RUN_ORDER.txt; F3's expected refusal; build_legs_table_w3.py still W2 names".
       RECONCILED, and CLOSED at rev 2 + R3-2. This plan defers to W3_RUN_ORDER.txt on the order, the costs, the
       drop order and the three preboot files, and section 9 records the differences that survive.
       F3 is now settled as a LOAD, on the determinism lane's written answer, not on this plan's reading: the >1-GPU
       refusal rev 1 relied on came from an older tree, multi-GPU is supported, and the refusal list is --superchunk,
       --peer-device/--peer-auto and K-quant routed experts (journal/nemochonk_determinism_implementation_20261229.md,
       section "F3 ON THIS BOX: TWO RADEON VII" and its OPEN ISSUES). The tree agrees: the shape gate at
       nc_engine.cu:6100-6127 refuses exactly those three, the table is allocated and charged PER CARD
       (:6538-6561), and the residency report prints per card (:7531-7545). So F3's legs are LIVE arms in the F3
       block of 5.4, with a refusal path kept only as a recorded-result branch.
       WHAT THE RECORD CARRIES (R3-1, Oracle's final shape of F3-3): at chunk 8192 with reserve 1.0 the boot loads
       safely, and the post-load headroom above the reserve stays about 932 MiB (card2) and 967 MiB (card3)
       whatever the table does, because the expert pool is greedy and leaves under one 44.625 MiB slot-set of
       budget on every chunk, so headroom tracks the reserve and not the table (MEASURED, W2
       b1x_control_determinism_boot_console.txt:2; slot-set 14 x 3.1875 MiB, confirmed by 7.15 GiB / 164 slots).
       The table's real cost is EXPERT RESIDENCY: 240.3 MiB per card = 5.38 slot-sets = 75.4 expert instances =
       5.38 slots per MoE layer at 14 MoE layers, which reads as about 159 slots/MoE on GPU0 and about 139 on GPU1
       against the 164 and 144 anchor. The slots-per-layer figure of the residency report (nc_engine.cu:7537-7544),
       the slots/MoE figure of the load line and the host-only resident count are the numbers written down, never
       headroom.
       THE "REFUSES A TOO-LARGE CHUNK" CLAIM IS WITHDRAWN, permanently. There is NO 512 MiB post-load gate in the
       tree, and none could discriminate chunks: the greedy pool always leaves under one 44.6 MiB slot-set per card,
       so no MiB threshold separates chunk 8192 from 16384. What exists is an ALLOCATION GUARD before the table is
       allocated (nc_engine.cu:6545-6557, tree: cudaMemGetInfo at :6549, refuse at :6550-6556 when table, map and
       reserve do not fit the card's free VRAM), which catches an allocation failure only. This plan and
       W3_RUN_ORDER.txt therefore quote no refusal for any chunk, and this window runs chunk 8192 only.
       build_legs_table_w3.py is UPDATED by R3-2 of this pass: its LEGS, CHUNK, SVAL, CFG and KIND tables now carry
       the W3 leg tags of W3_RUN_ORDER.txt section 5 instead of W2's lw2a_8k / lw2b_16k / lw2t_16k rows. Checked:
       all 33 leg tags and all 13 boot tags are named in the runbook, every one of the 33 has its leg_<tag>.json
       request file in the directory (50 request files exist, the other 17 belong to arms this order drops), the
       header keeps W2's 46 columns byte-identical and appends five, and it still gates nothing.
  W15  "W3 binary is stale". CORRECTED, and as of build 4 it is NO LONGER STALE: the build lane rebuilt after the
       sources settled, so the binary this plan names is 9f76a5a2... (build 4, 01:51) from tree digest 4534d9fe...,
       with the digest measured identical before, during and after the build and through the unit-test build
       (W3_BUILD_NOTES.txt). Builds 1-3 (cba9f9b4..., dd5d8f65..., f25b1e3d...) were overtaken by other lanes and
       are SUPERSEDED history. The correction still binds as a gate, because the tree can move again: re-run
       run_build_gates.sh before every boot and compare G2.1_engine_tree_digest against the binary's build-time
       value; if a lane has edited engine/ since 01:31, the binary is stale again and G2.3's rebuild applies. A
       boot from a binary whose digest does not match the tree measures sources nobody wrote down.

===============================================================
3. FIXED CONSTRAINTS. THESE DO NOT MOVE WITHOUT OPERATOR SIGN-OFF
===============================================================

3.1 The regime (rules 45, 46). Unchanged, and not this window's to change.
  Tool            tools/nemochonk_benchmark_regime.py (sha recorded at window open)
  Shape           ONE boot, no context reset, 3 cycles, each cycle one infill turn of 120000 tokens followed by
                  one generation of 2000 tokens. Every turn's prompt is the previous turn's messages plus the
                  new block, so the engine must serve the earlier prefix from its cache. A cycle whose prefix
                  does not come back is a reset failure and the leg is INVALID, not merely slow.
  Sampling        temperature 0, seed 1, reasoning_effort none (and chat_template_kwargs enable_thinking false,
                  reasoning_effort none, which the tool writes together with it), stream true.
  Blocks          out/window_binaries_20261227/nemochonk_regime_chunks.json, 3 blocks of exactly 120000 tokens,
                  3 distinct blocks, no repeats (the tool's own gates: blocks_distinct, prefix reuse, prompt_fits,
                  tokenizer_agreement).
  Record          per cycle: response usage and timings, content sha, cached_tokens, and MEMORY per leg
                  (VmHWM, min MemAvailable, swap in use, per-card VRAM), which the tool samples itself.
  This window does not shorten it, does not change --infill-tokens, --max-tokens or --cycles, and does not
  quote a shortened run as the regime.

  CONTEXT REQUIREMENT, FOUND BY READING THE TOOL (this is a correction to the W1/W2 habit, not to the regime):
  the regime is cumulative, so cycle 3's prompt is about 3 x 120000 + 2 x 2000 = 364000 tokens plus template.
  At the W1/W2 ctx of 262144 that prompt does not fit and the tool's own prompt_fits gate fails. The tool's
  docstring launches with --ctx 393216 and out/window_binaries_20261227/validate_chunks.py evaluates its gates
  with max_ctx=393216 for exactly this reason. Therefore the regime boot runs at NC_CTX=393216, in its own
  boot, and is NOT comparable to the 262144 timing legs; its prefix reuse gate is what makes the per-cycle
  prefill cost 120k tokens rather than 364k.

3.2 The probes (a probe is not a regime change, and this is the basis)
  Every iteration leg in section 5 is a labelled speed probe, under the four conditions the prefill plan already
  wrote down (journal/nemochonk_prefill_bundled_window_plan_20261229.md section 8.1): it is a different request
  from the regime, clearly labelled; it is never quoted as a regime number; the regime's gates and the window
  gates stay live on it; and shortening the regime itself would need sign-off, which is not requested here.
  Probe prompts are cut from block 0 of the pinned chunk file, which holds 120005 tokens, so 8k, 16k and 120k
  all fit inside one block. Cut by exact_span_end (tools/nemochonk_benchmark_regime.py:244). Counted with the
  engine's own Tekken rule. Every probe leg carries a >= 50-character nonce (W2 build_requests.py stamped()) so
  cached_tokens is 0; a leg whose cached_tokens is not 0 is discarded, never analysed.

3.3 Port, cards, CPU
  Port 8010 only. The launcher refuses to share 8009 (start_dflash2_probe_window_20261227.sh:82). The box rule
  "the engine always serves on 8009" belongs to the Strata prod lane; a NemoChonk probe cannot take it while
  swift runs there, so 8010 plus a verified 8009 is the standing convention (W1, W2).
  Cards card2 and card3, NC_RADEON_CARDS default. CPU set 0-2,4-7 (NC_CPUSET default), core 3 left to card2's
  irq, 7 CPU threads. Do not export a different LD_LIBRARY_PATH or HSA_OVERRIDE_GFX_VERSION in front of the
  launcher: it sets /home/srcds/rocm-gfx906-xnack/lib:/opt/rocm-6.1.0/lib and 9.0.6 itself at :206-208.

3.4 Lock protocol
  lock file /mnt/srcds/Strata/run/gfx906-window-owner.lock. At open: copy it to <evidence>/lock_before.txt and
  it must say owner=none; write owner, window_id, created, window_end, purpose, binary sha(s), port, and a
  not_doing line; copy to lock_at_open.txt. At close: copy to lock_at_close.txt and write owner=none with a
  release line carrying the numbers (W2's release line is the model: it carried every headline figure).
  No boot before the lock says this window owns the cards. Checking the lock is not optional: the 2026-12-27
  incident was a hand-started boot that nothing refused while another lane held the cards.

3.5 Stop path, the only one permitted
  journal/stop_dflash2_probe_window_20261227.sh sha a3050d53bd237628, through a wrapper that first copies
  run/nemochonk-probe-8010.log to <boot>_engine.log, because the launcher truncates that log on the next boot.
  Never pkill -f, never pgrep -f: the pattern is in the command's own cmdline and it kills itself (four
  incidents on 2026-11-12). Stop and boot are separate invocations. A stop whose 8009 completion times out while
  health stays ok has a W1 precedent (boot b7): record it, retry the completion at most three times, never
  restart 8009.

3.6 Gates that live for the whole window
  MemAvailable abort floor        2048 MiB (NC_ABORT_FLOOR_MIB), checked once per 10 s by the monitor
  VRAM post-load headroom         512 MiB per card, enforced by the launcher itself
                                  (start_dflash2_probe_window_20261227.sh:262-286, NC_VRAM_HEADROOM_MIN_MIB default
                                  512). It is a per-CARD gate on the whole window, and because headroom tracks the
                                  VRAM RESERVE, it is the reason every boot runs reserve 1.0 and the DEC boot too
                                  (R3-1: reserve 0.375/0.4 sits at 316-352 MiB and fails this gate; W2's b5b was
                                  killed by it, a figure recorded in the VRAM-packing journal section 1.4 from
                                  b5b_reserve04_gate_failure.txt, which is not in this tree). This is the LAUNCHER's
                                  gate, not an engine fit test: because a greedy pool leaves under one 44.6 MiB
                                  slot-set, it tracks the reserve and not the chunk, so it passes on every chunk at
                                  reserve 1.0 and cannot be used to argue a chunk refusal (F3, R3-1). W2's worst passing
                                  sample was 900 MiB (b2t, card2) and W1's 924/930
  card2 kernel lines              baseline taken from each boot's preboot file; W2 measured 105 at open and 105
                                  at every sample. A change is a stop, not a note
  GPU resets / queue resets       0 / 0, and zero "ring page0 timeout" / "device lost from bus" / soft lockup.
                                  Any of those: stop the window, keep the evidence; a device lost is a REBOOT,
                                  not a retry
  engine swap                     VmSwap 0 kB from /proc/<pid>/status AND scope memory.swap.current 0, with
                                  memory.peak recorded beside them. Box-wide swap is informational only
  oom_kill                        0 in the scope's memory.events
  boot refusals                   a refusal is a result, not an error: record the MiB and wait. W2's first b3
                                  attempt was refused at 17:36:05 with "card2 holds 7041 MiB used (limit 1024
                                  MiB)" because VRAM release lags the previous stop; 20 s later it booted clean
  cached_tokens                   0 on every measured leg, asserted from usage, and the expected prefix on
                                  regime cycles 2 and 3
  prod 8009                       healthy and answering a real completion before the first boot and after the
                                  last stop. Never stopped or restarted by this lane
  game                            closed at open, stated in the summary
  Every speed number is reported with its memory numbers: VmHWM, min MemAvailable, swap peak, per-card VRAM
  peak and the leg's max_rss. Operator directive 2026-11-12, repeated in AGENTS.md.

3.7 The FP16 prompt GEMM arm's own non-negotiables (its plan sections 4-6, not renegotiable here)
  - default off, opt-in only, unset or 0 = today's route byte for byte. It never becomes a default in this window.
  - nc_arch_policy.cuh:44-58 is NOT touched: the branch condition is (fp32_pf && f16_prompt_on), so the option
    can only add a route on an fp32_pf device (Vega20 is one, nc_arch_policy.cuh:52-55) and can never move a
    bf16_tc device off its BF16 path.
  - the rocBLAS tuning table stays UNSET for every B6 leg. Its plan calls the table a regression risk for this
    arm, not a win (5.3), and the wave plan already dropped further table work. A/B the arm untuned first.
  - the range gate is REPLACED, not waived (W8): this binary has no 65504 print, so the substitutes are the
    arming row naming the dtype taken (nc_kquant_kernels.cu:1463-1467, tree), an empty scratch-undersized scan
    (:1495), the instrument's finiteness scan over both final_norm dumps, and the QS2 verdict against the C0
    floor. Dense w2 (K=12288) is still the shape to watch, and the honest statement in the record is that a
    per-shape max|C| does not exist here.
  - decode is untouched by construction (M <= 6 keeps the q8_1 GEMV path), so a B6 leg must NOT show a decode
    change; if it does, the arm reached further than designed and the leg is a bug report, not a result.
  - the atomics pin is default ON in this binary (2.5, F4), so B6 runs with its stated precondition already met
    and needs no extra boot for it.

===============================================================
4. BINARIES, AND WHAT A TWO-BINARY COMPARISON MAY CLAIM
===============================================================

4.1 The binary this window runs
  One W3 sha carrying every switch the tree has landed: timer levels, read ring, MOE_PARTIALS, the three
  default-ON determinism fixes, the FP16 prompt GEMM arm, and the decode flags. Built and gated per 2.2, and
  REBUILT after the lanes settle (W15). The binary that carries them is
  sha 9f76a5a2ef479f87d5d4717fd0f902feeae5ad63dc58fd9ffa6cd82e15085ba4, build 4 of 4 (01:51), the FINAL build, and
  it is the only sha this plan boots or quotes. cba9f9b4..., dd5d8f65... and f25b1e3d... are SUPERSEDED history
  (W3_BUILD_NOTES.txt); an earlier issue of this plan quoted f25b1e3d, and that is what made it read stale. G2.3
  still applies: re-run run_build_gates.sh before the boot, and rebuild if the tree digest has moved past
  4534d9fe...
  Every arm in this window is LOAD-TIME, and rev 1 was wrong about the read ring (W6):
    one boot per value (load-time)   read ring AND its pipeline/repack sub-switches, timer level, FP16 variant,
                                     MOE_PARTIALS, and the three default-ON determinism switches' opt-out
    not an arm at all                MXFP4 width (switch absent, W1), staging (absent), decode timer (absent),
                                     CPU phase and layer prints (absent)
  The only thing a second request inside one boot can change is the request itself, so every A/B in this plan is
  a pair of boots or a mirrored pair of legs inside one boot, and never a toggle mid-boot.
  A8 note, kept for the width arm that is no longer run: the MXFP4 width was to be read once at load and cached
  on Impl beside sc_tokens (wider plan 7.1), so G=8 and G=16 could not have shared a boot either. With the
  switch absent from the tree the point is moot: B0 carries whatever the unflagged step-1 rewrite does, and that
  is the only width this window measures.

4.2 The control
  W2's binary out/window_binaries_20261229_superchunk/standalone_gfx906_build/strata-nemochonk sha 9156b120...
  (built from 8c93e80d98) stays on disk as the same-day reference and as the rollback. It is NOT a byte-level
  control for the new sha: it predates the wave's commits and it carries no new switch. Two rules for its use:
    - a W2 leg is quoted as HISTORICAL reference only, never as the other arm of an A/B;
    - the 8k and 16k S=0 pairs of W2 (lw2a_8k 87.87, lw2b_16k 103.94 tok/s) are the numbers a new boot's class-20
      legs are sanity-checked against, with the within-boot spread stated (W1 measured 1.27x; W2's own control
      pair moved 2.4 percent on pp, 101.50 vs 103.94).

4.3 What each arm is allowed to claim about exactness
  arm                        exactness                    what may be written if it wins
  phase timer                EXACT (print only, off by    speed only from level-1 legs; level-2/3 legs are
                             default, one drain at        stage attribution and are never a tok/s claim
                             level >= 2)
  A1 read ring               EXACT by construction (same   a wall and tok/s claim, plus reader_read_ms and
                             bytes, same offsets, same    read_wait_ms, plus a byte-identity check on
                             conversion)                  read_bytes/streamed_experts within 0.1 percent,
                                                          ACROSS the two class-22 boots (W6)
  MXFP4 step 1 (mask)        bit-identical per-expert      NOT AN ARM AT REV 2: step 1 is unflagged and is in
                             (no arithmetic change)        the baseline, so B0 carries it and there is nothing to
                                                           gate. No per-expert partial-equality claim is made
  MXFP4 step 3 (width)       OUT OF SCOPE (W1)             no claim of any kind: the width switch is not in the
                                                           tree, so this row exists only to say it is not run
  dense gfx906 kernel        ROUNDING (f16 operands,       tool-level speed claim only; a request-level claim
                             FP32 accumulate)              needs an integration flag and a quality tier
  GPU staging                NOT IN THIS WINDOW (W1)      no claim: the switch is absent, so Q5 is NOT
                                                           MEASURED and the staging arm keeps its own window
  FP16 prompt GEMM (D-a)     ROUNDING (f16 operands, a      a wall claim plus a quality verdict. No "exact"
                             narrowed C, bf16 out)          wording anywhere, and no sha: a warm temp-0 pair
                                                           differs BY DESIGN on this arm
  FP16 prompt GEMM (D-b2)    ROUNDING (f16 operands, f32 C) the numeric control only. Its plan expects it to be
                             -> bf16 out                    rate NEUTRAL on this library, so a leg that shows it
                                                           faster means the pick landed on the wrong tile
  atomics pin (F4)           ROUNDING (association only)    default ON in every leg, so it is a baseline property,
                                                           not an arm. Its own speed effect is expected at -0.02 percent
                                                           and is re-measured by DET's opt-out, never quoted as this
                                                           box's number
  DSA ordered topk (F1)      bit-order determinism (no       default ON in every leg; DET is their joint opt-out
  and CPU static tiles       arithmetic change)              and the only leg where they are off. No sha claim
                                                           either way: rule 55 is open (11.3)
  decode step-0 timer        NOT IN THIS BINARY (W11)        nothing. STRATA_NC_STREAM_STATS_DECODE is absent and a
                                                           T == 1 call is silent by construction, so DEC answers
                                                           decode tok/s and read volume only and claims no phase
                                                           split

===============================================================
5. BOOT MATRIX. THE CORE OF THIS PLAN
===============================================================

5.1 Common environment, class 20 (the W1/W2 class, kept byte-identical to W2's w2_env.sh)
  The values below are exactly what out/nemochonk_window_20261230_w3_prefill_measured_wave/w3_env.sh exports, so
  the plan and the harness cannot drift apart. w3_env.sh additionally exports NC_EV, W3, W3_COMMIT, W2 and
  W2_COMMIT; those are harness bookkeeping and not boot state.
  NC_PROBE=0
  NC_CTX=262144
  NC_PROMOTE=3
  NC_VRAM_RESERVE_GB=1.0
  NC_HOST_TOTAL_GB=20
  NC_MEMORY_MAX_GB=22 NC_MEMORY_MIN_GB=22 NC_MEMORY_SWAP_MAX_GB=0
  NC_MEMAVAIL_MIN_MIB=16384
  NC_EXTRA_ARGS='--host-experts-gb 22 --chunk 8192'
  NC_SUPERCHUNK=0
  NC_ABORT_FLOOR_MIB=2048
  STRATA_NC_STREAM_STATS=1 on every boot that produces a [nc-stream] line; the timer boots override it to 2 or 3
  STRATA_NC_ROCBLAS_TUNING unset, STRATA_NC_ROCBLAS_VERBOSE unset (W2's table is not part of this window; its
  request-level worth is unmeasured and the wave plan dropped further table work)
  unset CUDA_VISIBLE_DEVICES
  STRATA_NC_ATOMICS_PIN, STRATA_NC_DSA_ORDERED_TOPK and STRATA_NC_CPU_STATIC_TILES are ALSO unset here, and that is
  not the same as off: each of the three defaults to ON and only a literal 0 turns it off (2.5). So the class-20
  env is "the defaults", and every leg written from it carries F1, F4 and the CPU static tiles already on. The
  preboot file records all three as "unset" and the reader must not read that as "arm absent"; the DET boot is the
  only place any of them is written to 0.
  STRATA_NC_COLD_STAGE_DEPTH is unset on every class-20 and class-22 boot: default 2 is the shipped depth, and
  under the ring the engine sets the depth itself (nc_engine.cu:7086, tree), so setting it on a ring boot would be
  a second variable in the A/B. It is named here only so the record shows it was considered and deliberately left
  alone; the staging-depth arm is not in this window.
  LD_LIBRARY_PATH and HSA_OVERRIDE_GFX_VERSION come from the launcher, never exported in front of it.
  MEASURED anchor for this class (W2 b2_s0_engine.log): "Host expert budget: 16.15 GiB | host-only 3549/10024
  resident (11.05 GiB) | vram copies 1640/4312 (5.10 GiB) | arena 16.15 GiB | streamed 6475 experts (20.16 GiB)
  | total 20.00 / 20.00 GiB", vram_experts 4312/14336.

5.2 Class 22 (read-ring boots)
  Same as 5.1 except NC_HOST_TOTAL_GB=22 and the ring in NC_EXTRA_ARGS or its env mirror:
    NC_EXTRA_ARGS='--host-experts-gb 22 --chunk 8192 --nc-read-ring 6'
    STRATA_NC_READ_THREADS=7, STRATA_NC_READ_DIRECT=1, STRATA_NC_READ_REPACK=1 on BOTH boots, and
    STRATA_NC_READ_PIPELINE=0 on the off boot, =1 on the on boot. The flag form --nc-read-pipeline 0|1 is
    equivalent and the preboot file records whichever form was used.
  Why 22 and not 20: the host budget is exactly full at 20.00/20.00 (MEASURED, W2 boot line), so a new pinned
  ring cannot be charged without raising the cap, and shrinking the arena instead would move residency and
  destroy the comparison (wave plan 2.8 item 3; ring plan 3.3). R=6 costs +63.75 MiB pinned over today and buys
  2048 MiB of cap, so the arena cap rises by about 1984 MiB, which is about +622 host-only experts at 3.1875 MiB
  each (DERIVED, ring plan 3.3). The ring is EXACT and adds 0 VRAM; the device ping-pong stays at 2.
  Gate on the load line, all three parts: total reads 22.00 / 22.00 GiB; arena reads about 18.09 GiB (16.15 +
  about 1.94); host-only resident is ABOVE 3549 and streamed is BELOW 6475. If any of the three moved differently
  from that direction the boot is discarded, because residency changed in a way the plan did not intend
  (staging plan 5.2 makes the same gate for its 21 GiB arm).
  R depth is a pre-window decision (12.1): R=6 taken, R=4 the zero-ledger alternative if the operator wants it.
  R=8 and above cost pinned memory for nothing measurable (ring plan 3.3), and the flag clamps anything above 16
  (nc_main.cpp:1190-1197, tree), so no deeper ring can be armed by accident.
  IMPORTANT, CORRECTED AT REV 2 (W6): the two arms of the A/B are TWO BOOTS at the SAME 22 GiB ledger, and only
  STRATA_NC_READ_PIPELINE differs between them. Rev 1 claimed request-time switching and one boot; that claim is
  false in this tree, because the variable is read once during argument parsing (nc_main.cpp:1185) and latched
  onto the engine at nc_engine.cu:8153-8154. A 22-class leg is therefore NOT comparable to a class-20 leg, and it is
  comparable to a leg of the other 22-class boot only; the cross-boot identity check is read_bytes and
  streamed_experts per chunk within 0.1 percent, not wall alone.
  Readers: W3_RUN_ORDER.txt uses --nc-read-threads 7 on both boots and records that the A1 design chose 4 ("4 is
  where the measured drive rate goes flat") and that 7 readers compete with the 7-thread CPU expert pool inside
  the same 7-CPU mask. Rev 1's 5.2 said readers 4. Either is defensible; the runbook's 7 is the one the boots are
  built for, so this plan follows it and records the contention caveat. If seven readers lose to four, contention
  is the first hypothesis, not a defect, and that comparison needs a third class-22 boot (the optional norepack
  boot can be repurposed or another added) - it is not in the core matrix.

5.3 Class R (the regime boot)
  NC_CTX=393216 (section 3.1), chunk 8192, promote 3, reserve 1.0, host total 20, ring off, S=0. The ring exists
  in this build now, but the regime boot still leaves it OFF: a regime run at a different ledger is not comparable
  to the probe legs, and a ring ON would be a second variable beside the ctx raise. If a ring-on regime is ever
  wanted it is its own boot at class 22 and its own record.
  Driven by tools/nemochonk_benchmark_regime.py, not by run_leg.sh: --cycles 3 --infill-tokens 120000
  --max-tokens 2000 --chunk-file out/window_binaries_20261227/nemochonk_regime_chunks.json --stream, with the
  pinned sampling settings, its memory sampler on, and its gates required (--require-gates stops at the first
  failing cycle instead of collecting the rest).

5.4 The boots

Order matters, and the order is in 9.1: quality floor first (it is the only gate a rounding arm can pass),
then the engine-free probes, then the reference, then the attribution boot, then the arms, then the arm quality,
then the regime. Every correctness or attribution gate precedes every tok/s number.

Each boot as a block, because eleven columns do not fit a page and a wrapped table cannot be read. Cost is the
same unit throughout and it is now the runbook's measured unit, not the draft's estimate: boot, load, gate and
scope snapshots 95 s; a warm 8k probe leg 100 s; a 16k probe leg 162 s; stop and verify 60 s (all MEASURED, W2 and
W3_RUN_ORDER.txt section 5). The blocks are grouped by kind and NOT in execution order: section 9.1 is the order,
and it puts QS1 first even though its block is written near the end. Blocks that rev 2 DROPPED (B3, B3b, B4, B5)
are kept as short notes with the reason, because a reader who came for them must find out why they are gone.

P0  engine-free drive and repack re-measurement, no engine process
    env      none
    legs     out/nemochonk_io_investigation_20261229/idle_disk_read_scaling.py at 1, 2, 4, 8 threads with
             POSIX_FADV_DONTNEED between legs; then mxfp4_repack_bench (20.3 KB, already built, no rebuild)
    measures the 1,326 / 2,098 MiB/s drive pair (PROVISIONAL today, its stdout was never persisted) and the
             2,596 MiB/s single-core repack rate, same-day
    EST s    360
    gate     stdout saved into the window directory; if the pair differs from 1,326/2,098 the A1 band is
             corrected BEFORE any ring leg is judged

D0  engine-free custom dense kernel, no engine process
    env      LD_LIBRARY_PATH=/home/srcds/rocm-gfx906-xnack/lib:/opt/rocm-6.1.0/lib, HSA_OVERRIDE_GFX_VERSION=9.0.6
    binary   tools/hip/build-nc-dense-gfx906/nc_dense_gfx906, 130.3 KB (rev 1 said 41.3 KB; W9), built from
             tools/hip/nc_dense_gfx906.hip, 1359 source lines, 7 kernels in .notes; ldd resolves the xnack rocBLAS
             and the 6.1.0 amdhip64; 288 static v_dot2_f32_f16, 64 VGPR, 20 SGPR, 0 spills, 12,800 B LDS, never
             executed
    legs     HIP_VISIBLE_DEVICES=0 --check; HIP_VISIBLE_DEVICES=1 --check; then --compare on 0; then on 1
    measures six real shapes at M=8192: custom vs rocBLAS HSS (f16 in / f32 out) vs rocBLAS FP32 (the live path)
    EST s    300
    gate     --check PASS on BOTH devices before any --compare. A FAIL records the shape and drops the arm; no
             timing number is written for a shape that failed validation

B0  reference boot, the W3 build's own baseline
    class    core, 20 GiB
    env      per 5.1 exactly (which includes STRATA_NC_STREAM_STATS=1): this is the reference boot, so it
             carries no override at all
    legs     lw3_ref_8k_a (warm-up, NOT a baseline), lw3_ref_16k_a, lw3_ref_8k_b
    measures this build's 8k and 16k reference and its within-boot spread
    EST s    95 + 100 + 162 + 100 + 60 = 517 s = 8.6 min (W3_RUN_ORDER.txt section 5: boot and gates 95 s, 8k
             leg 100 s, 16k leg 162 s, second 8k leg 100 s, stop and verify 60 s). Rev 1's 426 s omitted the stop.
    gate     both 8k legs and the 16k leg land inside the history band (8k 87-104 tok/s, 16k 101-115, W1/W2), or
             the deviation is recorded and quoted with every later number. The two 8k legs are the
             baseline-versus-baseline spread control that replaces the temp-0 sha gate (rule 72).

B1  timer boot, attribution only, never a tok/s claim. TWO boots at rev 2 (level 2, then level 3); the
    second is written B1b in the order of 9.2 and in section 10, and it is the same binary with one variable
    moved, the level.
    class    core, 20 GiB
    env      boot 1: STRATA_NC_STREAM_STATS=2. boot 2: STRATA_NC_STREAM_STATS=3, and the level-3 split is
             STRATA_NC_DSA_PROBE=<block index>, not MOE_PROBE. The level is read once into a function-local static
             (nc_engine.cu:60-93), so one boot per level.
    legs     lw3_t_8k_L2, lw3_t_16k_L2 on boot 1; lw3_t_8k_L3 on boot 2
    measures [nc-trunk] kind=TRUNK with trunk_ms per card, blocks and top5; [nc-moe] kind=MOE with stage_ms per MoE
             layer plus groups, rows, max_g, cold, peer, cpu_groups; and at level 3 the [nc-probe] kind=TILECALL
             line on one named DSA block (calls, mean_ms, max_ms, read_ms)
    NOT measured, and listed so no reader expects them (W7): cpu_phase_us and the spin/work split ([nc-cpu] does
             not exist), the per-layer group histogram ([nc-layer] does not exist), and kernel_ms/host_gap_ms
             ([nc-moe] prints -1 for both by construction, nc_engine.cu:2879-2885, because the level-3 per-launch
             ring was never added). A stage_ms is never a kernel time.
    EST s    95 + 100 + 162 + 60 + 56 of drain = 473 s = 7.9 min for boot 1 (level 2 drains the stream once per
             card per chunk and prints drain_ms) and 283 s = 4.7 min for boot 2, so 12.6 min the pair, from measured
             units (W3_RUN_ORDER.txt section 5)
    gate     arithmetic sanity check, printed with the data: the sum of [nc-moe] stage_ms for one card plus the sum
             of [nc-trunk] trunk_ms for the same card must not exceed that chunk's chunk_wall_ms. If it does, the
             instrumentation is wrong, not the engine.
             THE LEVEL-1 BYTE IDENTITY GATE IS DROPPED (W5). It cannot pass: the [nc-stream] line in this tree has
             eleven read-pipe fields appended (nc_engine.cu:2741-2758), so no level-1 line can equal W2's field list.
             What replaces it: a field-by-field comparison against W2's lw4b_8k_stream_stats.txt with those eleven
             fields allowed as additions, plus the requirement that NO [nc-trunk] and NO [nc-moe] row appears at
             level 1. A field that DISAPPEARS or changes meaning is still a bug.

B2  read ring A/B, TWO boots, load-time switch (W6). The wave's headline.
    class    core, 22 GiB both boots, ring R=6, readers 7, O_DIRECT on, repack in the readers
    off boot env  NC_HOST_TOTAL_GB=22, NC_EXTRA_ARGS='--host-experts-gb 22 --chunk 8192 --nc-read-ring 6',
             STRATA_NC_READ_THREADS=7 STRATA_NC_READ_DIRECT=1 STRATA_NC_READ_REPACK=1
             STRATA_NC_READ_PIPELINE=0, STRATA_NC_STREAM_STATS=1
    on boot  env  identical except STRATA_NC_READ_PIPELINE=1
    legs     off boot: lw3_r_off_8k_warm (warm-up, not measured), lw3_r_off_16k_a, lw3_r_off_16k_b, lw3_r_off_8k
             on boot:  lw3_r_on_8k_warm  (warm-up, not measured), lw3_r_on_16k_a,  lw3_r_on_16k_b,  lw3_r_on_8k
             Both boots read the same request files modulo the tag nonce, so the arms differ by the switch only.
    measures Q1: chunk wall per arm, the on-arm term (reader_read_ms + read_wait_ms), byte identity (read_bytes and
             streamed_experts within 0.1 percent across the two boots), and the size of the repack move
    EST s    per boot 95 + 100 + 162 + 162 + 100 + 60 = 679 s = 11.3 min, two boots 22.6 min (measured units,
             W3_RUN_ORDER.txt section 5)
    gates    the load line, all three parts: total 22.00 / 22.00 GiB; arena about 18.09 GiB; host-only resident
             ABOVE 3549 and streamed BELOW 6475. The ring row must read R=6 readers=7 direct=1 repack=1
             slot=31.88 MiB ring=191.25 MiB and must NOT say "not armed". Any of the three moving the other way
             discards the boot.
             gate to continue: the on arm is at least 5 s lower on chunk_wall_ms AND the byte-identity check
             passes. A byte mismatch invalidates the leg regardless of its wall (ring plan t3). The cross-boot
             design means page cache and box state are confounds, which is why both boots open with a warm-up leg
             and why the gate reads bytes, not wall alone.
             cold_read_ms collapsing on the on arm is the DESIGN working, not a faster drive: quote
             reader_read_ms plus read_wait_ms and never read_share_pct or active_MiBps, both of which invert.
    optional third boot, dropped first: lw3_r_norepack_16k needs --nc-read-repack 0, load-time, so its own
             class-22 boot. Absent it, the repack share is NOT MEASURED and Q1 does not need it.

B3  DROPPED AT REV 2. The width arm cannot be measured: STRATA_NC_MXFP4_GROUP_TOKENS is not in the tree (2.1), so
    there is no G=16 to boot and no per-expert partial-equality claim to make. Q3 is answered as "step 1 is in the
    baseline and cannot be separated from it, width NOT MEASURED". B3b (G=32) falls with it, and so does the vgpr
    readback of 12.2 as a gate on anything in this window.

B4  DROPPED AT REV 2, replaced by DEC (the DEC block of 5.4) and by QS1. STRATA_NC_STREAM_STATS_DECODE is not in
    the tree, there is no [nc-decode] row, and a T == 1 call prints no [nc-stream] line at all by construction
    (nc_engine.cu:8167-8179), so the misses-per-token, promotion-volume and per-call-split rows this block asked
    for cannot exist. Running it would produce a boot with no gate that can pass. What survives is the decode
    tok/s and read-volume measurement, which DEC does at two depths, and the decode warning that the B6 arm must
    not show a decode change, which is still checked in B6.

B5  NO BLOCK AT REV 2. It was the GPU staging boot (class 21, 21 GiB) and it was never schedulable: the switch is
    absent from the tree (2.1), so Q5 has no home and the arm keeps its own window. Section 10 keeps the class-21
    row only so no reader expects a 21 GiB boot in this matrix.

B6  FP16 prompt GEMM, operator-approved rounding arm under rule 72 (D-a signed off 2026-12-29). TWO boots.
    class    core, 20 GiB
    env      boot D-a: STRATA_NC_F16_PROMPT_GEMM=1; boot D-b2: =2 (the numeric control). Both at
             STRATA_NC_STREAM_STATS=1, STRATA_NC_ROCBLAS_TUNING unset. The atomics pin is default ON and the arm's
             own 5.4 calls it a precondition, so B6's precondition is met by the binary, with no extra boot. Rev 1
             wrote STRATA_NC_ROCM_ATOMICS here; that name does not exist (W2).
    legs     per boot, mirrored inside the boot, 16k only:
               w3_throw_da / w3_throw_db2   300 tokens, stamped, discarded: it pays the cold first read
               lw3_f16_da_16k_1, lw3_f16_da_16k_2    the D-a boot's own mirrored pair
               lw3_f16_db2_16k_1, lw3_f16_db2_16k_2  likewise on the D-b2 boot
             No 8k leg: the arm's effect grows with M, the 16k pair is where it must show, and each 8k leg costs
             100 s the clock needs elsewhere. B0's 8k pair is the class-20 8k reference.
    measures Q8's wall half: the D-a boot against B0 (the same binary with the arm unset, same class), and D-b2
             against B0 as the numeric control
    EST s    per boot 95 + 100 + 162 + 162 + 60 = 579 s = 9.7 min; two boots 19.3 min. The 100 s is the
             throwaway, costed the runbook's way at an 8k leg's unit because it is the leg that pays the cold first
             read; if it comes in cheaper the boot only gains clock
    gates    before any number: the arming row names the dtype actually taken (D-a "f16 operands, f16 C", D-b2
             "f16 operands, f32 C"), and NO "[nc] ERROR: f16 prompt GEMM arm ... scratch undersized" row in any
             chunk, because that print is the only signal C was left stale and one occurrence fails the leg.
             The range gate is REPLACED per W8 (see below), not waived.
             A decode change in either boot means the arm reached further than designed (M <= 6 must keep the
             q8_1 GEMV path) and the leg is a bug report, not a result.
    note     this arm changes NUMBERS, not only addition order, so it cannot be EXACT by any construction. It
             carries QS2 as a full member, not a spot check (7.4), graded as a1_rate for D-a and a1 for D-b2 (W4).
    the replaced range gate, stated in full: this binary has no 65504 print anywhere in nc_kquant_kernels.cu, so
             "count above 65504 == 0" is unreadable. The substitutes are (a) the arming row's dtype, (b) an empty
             scratch-undersized scan, (c) the finiteness scan the quality instrument performs over both final_norm
             dumps, and (d) the QS2 verdict against the C0 floor. Weaker than a per-shape max|D|, and the window
             summary must say so in that sentence.

F3  deterministic MoE partials, class 20. TWO boots, and they LOAD: chunk 8192 with reserve 1.0 is a shape the
    switch supports, and the lane that owns it has said so in writing (W14, R3-1).
    boot 1   STRATA_NC_MOE_PARTIALS=1        run_boot_checked.sh f3_partials_on
    boot 2   STRATA_NC_MOE_PARTIALS=reserve  run_boot_checked.sh f3_partials_reserve
    env      class 20 per 5.1, STRATA_NC_STREAM_STATS=1, and the value. The 0 arm is the implicit one: every other
             boot in the window runs with the switch unset, so B0 is F3's off side.
    why live and not refused (W14, R3-1): rev 1 and W3_RUN_ORDER.txt both expected the refusal
             "STRATA_NC_MOE_PARTIALS cannot run with more than one GPU loaded". That string is NOT in the tree at
             rev 2. The shape gate (nc_engine.cu:6100-6127, tree) refuses only a peer expert tier (:6108), K-quant
             routed experts (:6122) and, at :6403-6407, a super-chunk, and the table is allocated and charged PER
             CARD (:6538-6561), with the residency report printing per card (:7531-7545). This two-card shape is
             therefore supported, so F3's legs are written as live arms. THE DETERMINISM LANE HAS ANSWERED IN WRITING
             (journal/nemochonk_determinism_implementation_20261229.md, section "F3 ON THIS BOX: TWO RADEON VII",
             and its OPEN ISSUES): multi-GPU is supported, the earlier >1-GPU refusal was wrong for this box, and
             the refusal list is --superchunk, --peer-device/--peer-auto and K-quant routed experts. None of those
             three is set on an F3 boot here.
             WHAT THE TABLE COSTS, AND WHY HEADROOM IS NOT THE NUMBER TO RECORD (R3-1, Oracle's final shape of F3-3):
             at chunk 8192 with reserve 1.0 the boot LOADS SAFELY. The table is 240.3 MiB per card (8192 x 10 x 768
             x 4 B) plus a 0.3 MiB task map, and the post-load headroom above the reserve stays about 932 MiB on
             card2 and 967 MiB on card3 (MEASURED, W2 b1x_control_determinism_boot_console.txt:2) whatever the table
             does. The reason is structural: the expert pool is greedy and leaves less than one slot-set of budget
             over, and a slot-set is 44.625 MiB (MEASURED: 14 x 3.1875 MiB, and the load line's own 7.15 GiB / 164
             slots = 44.64), so headroom tracks the RESERVE and not the table, on every chunk. So the quantity this
             arm moves is EXPERT RESIDENCY, and that is what the record must carry.
             The residency arithmetic, per card, at 14 MoE layers and 3.188 MiB per expert instance (MEASURED: 20.16
             GiB over 6475 streamed experts, W2 b2_s0_engine.log):
               chunk 8192   240.3 MiB table = 5.38 slot-sets = 75.4 expert instances = 5.38 slots per MoE layer
               chunk 16384  480.6 MiB table = 10.77 slot-sets = 150.8 expert instances = 10.77 slots per MoE layer
             Against the class-20 anchor of 164/512 slots/MoE on GPU0 and 144/512 on GPU1 with host-only 3549/10024
             (W2 b2_s0_engine.log), the chunk-8192 table is therefore expected to read about 159 slots/MoE on GPU0
             and about 139 on GPU1, i.e. about 5 slots per MoE layer fewer on each card. Those two figures plus the
             host-only resident count are the numbers written down. A headroom move is NOT the cost and must not be
             read as one.
             THE "REFUSES A TOO-LARGE CHUNK" CLAIM IS WITHDRAWN, permanently, not just until a fix lands. Oracle's
             final shape of F3-3: there is NO 512 MiB post-load gate IN THE ENGINE, and an engine-side MiB gate could
             not discriminate chunks anyway, because the greedy pool always leaves less than one 44.6 MiB slot-set per
             card. (The launcher's 512 MiB per-card gate of 3.6 is a different thing and stays: it measures the card
             after the load, and since headroom tracks the reserve it passes at every chunk this window could run.) What the switch actually has is an ALLOCATION GUARD, before the table is allocated
             (nc_engine.cu:6545-6557, tree): it reads free VRAM (NC_CUDA_CHECK at :6549) and refuses only when the
             table, its map and the reserve do not fit at all (refuse test at :6550-6556, message names the chunk
             and says "drop --chunk or leave the switch off"). That guard catches an allocation failure, nothing
             more. This window runs chunk 8192 with reserve 1.0, where it is not close to firing, and it quotes no
             refusal for any other chunk.
             Refusal path, kept as a recorded-result branch: if either F3 boot prints the guard's message instead
             of the residency line, that is recorded verbatim, F3 is NOT MEASURED on the two-GPU shape, and the
             one-card measurement is explicitly out of scope (it would move residency and the layer split, so it is
             comparable to nothing else here).
    legs if it loads  f3_on_8k_warm (warm-up), f3_on_16k_a, f3_on_16k_b on boot 1; f3_res_8k_warm,
             f3_res_16k_a, f3_res_16k_b on boot 2
    legs if it refuses  none. No leg is written on such a boot, and its result line carries the refusal text
             verbatim. This is the recorded-result branch only: the expected outcome is a load.
    EST s    95 + 100 + 162 + 162 + 60 = 679 s = 11.3 min per boot if it loads (the runbook rounds this to
             "about 10 min"; the unit arithmetic above is the figure this plan uses), about 90 s each if it
             refuses, which is before any expert is read
    gates    the boot must print the per-card residency report, once for each card that owns a MoE layer, in the
             tree's own wording (nc_engine.cu:7537-7544): "[nc] STRATA_NC_MOE_PARTIALS=1: <T> MiB partial table plus
             <M> MiB task map on card <N> costs <d> of <s> expert slots per MoE layer (<p> planned, <s> without the
             table); <b> MiB of expert budget left over". The reserve boot prints the same line with =reserve,
             because the report is gated on the table being resident (g.d_moe_partials != nullptr, :7531), not on
             the accumulate flag. Absent that line, the boot refused or never armed: record the log verbatim, mark
             NOT MEASURED, and do not retry a different shape inside this window.
             THREE NUMBERS ARE RECORDED FROM THIS BOOT, and headroom is not one of them (R3-1): the slots-cost
             figure of that report line (d of s, and the plan's 5.38 slots per MoE layer at chunk 8192 is what it
             should read), the slots/MoE figure of the "GPU N (...): ... experts=<g> GiB (<s>/512 slots/MoE = <p>%)"
             load line, and the host-only resident count of the "Host expert budget:" line. Against the class-20
             anchor (164/512 GPU0, 144/512 GPU1, host-only 3549/10024, W2 b2_s0_engine.log) expect about 159 and
             139 slots/MoE; a movement in the other direction, or none at all, is a finding and is written as one.
             The headroom columns stay about 932 and 967 MiB, as the anchor shows, because the pool absorbs the
             table.
             if it loads, the partial-equality gate is the same-binary comparison against the reserve boot with max
             abs diff 0 on the gathered layer output, and the atomicAdd order caveat is stated in the same
             paragraph. The reserve boot is the control and never the default, because the table's 240.3 MiB per
             card moves expert residency, which is the largest known mechanism of the very rule-55
             non-determinism this arm removes.
    decides  the determinism arm's own cost and validity. It is never a speed claim: F1, F4 and the CPU static
             tiles are already ON in every other leg, so this boot isolates F3 alone.

DET  determinism opt-out control, class 20. What the default-ON triple costs.
    env      STRATA_NC_DSA_ORDERED_TOPK=0 STRATA_NC_ATOMICS_PIN=0 STRATA_NC_CPU_STATIC_TILES=0
             run_boot_checked.sh det_optout
    why it exists (W3): F1, F4 and the CPU static tiles are operator-mandated DEFAULT ON in this build, so the
             window has to measure what they cost. This is the only boot in the matrix where any of them is off,
             and the literal 0 is the only way to turn each off (2.5).
    legs     lw3_det_8k_warm (warm-up), lw3_det_16k, lw3_det_8k
    EST s    95 + 100 + 162 + 100 + 60 = 517 s = 8.6 min
    gates    the boot must print no arming or refusal row for any of the three. Content shas are NOT the gate: the
             rule-55 bug is open, so a differing sha is not attributable to this arm. Judge on wall and memory, and
             write the comparison against B0's pair with both spreads stated. A delta inside the spread is a
             measured null and is written as one.
    decides  whether the three operator-mandated defaults cost measurable prefill time, and it supplies the only
             same-box re-measurement of the atomics pin's -0.02 percent (11.2).

DEC  decode step A, class 20k: --lookup 3 --lookup-max-t 5 at 8k and 80k, chunk 1024. Replaces the dropped B4.
    env      NC_EXTRA_ARGS='--host-experts-gb 22 --chunk 1024 --lookup 3 --lookup-max-t 5'
             NC_VRAM_RESERVE_GB=1.0 NC_CTX=262144, STRATA_NC_STREAM_STATS=1
    reserve  CORRECTED AT R3-1 (Oracle): this boot runs reserve 1.0, NOT the decode plan's 0.375. Reserve 0.375 is
             BELOW this window's own live VRAM gate. The gate is 512 MiB post-load headroom per card (3.6), the
             launcher enforces it (start_dflash2_probe_window_20261227.sh:262-286, NC_VRAM_HEADROOM_MIN_MIB default
             512), and the reserve is exactly the quantity the headroom tracks: at reserve 1.0 W2 measured 932/967
             MiB (W2 b1x_control_determinism_boot_console.txt:2) and the 20261228 decode boot at chunk 1024 measured
             953/952 MiB at reserve 1.0 (out/nemochonk_window_20261228_80k_infill_1024_decode/w80k_boot.log:2).
             At reserved 0.4 W2's b5b boot was measured at 316/352 MiB and was KILLED by that gate. That figure is
             attributed to journal/nemochonk_vram_packing_300mb_and_256k_ctx_plan_20261229.md section 1.4, which
             records it from b5b_reserve04_gate_failure.txt:3 and b5b_reserve04_boot.log:1-2; those two raw files are
             NOT in this tree, so the number stands on that journal, not on a re-read log. 0.375 is lower still, so a
             0.375 DEC boot is either refused by the launcher or runs under the
             gate, and this plan does neither silently: it raises DEC to 1.0, which keeps it on the same reserve as
             every class-20 boot and so removes one confound rather than adding one. Cost of the change, stated:
             less VRAM for the expert pool, so vram_experts and the host arena move, and the DEC legs are therefore
             compared ONLY to each other and to a same-day DEC re-run, not to the 20261228 anchor (which was chunk
             1024 at reserve 1.0 anyway, so the anchor is now the closer match, not a stranger). If the operator
             wants the 0.375 decode shape on record, that is a separate boot with NC_VRAM_HEADROOM_MIN_MIB lowered
             by explicit sign-off, and it is not this window's.
    legs     lw3_dec_8k_1024   8k prompt, max_tokens 1024, temperature 0, seed 1, stream
             lw3_dec_80k_512    80k prompt, max_tokens 512, same sampling
             Both request files are built by build_measured_wave_requests_w3.py. The 80k prompt is cut from block 0
             at exact_span_end (tools/nemochonk_benchmark_regime.py:244) with the engine's own Tekken rule, the same
             recipe as the 20261228 window's prompt_80k.json (80005 tokens).
    measures Q6 partially, and only what can exist: decode tok/s at two depths, and read_bytes per token plus the
             vram hit percent from the [nc-stream] and [nc-http] rows. NOT MEASURED (W11): misses per token,
             promotion volume per token, union_experts over passes, cold_wait_ms and the per-call phase split,
             because there is no decode timer and a T == 1 call is silent (nc_engine.cu:8167-8179).
    EST s    95 + (110 prefill + 205 decode) + (1070 prefill + 100 decode) + 60 = 1640 s = 27.3 min. Prefill
             74.8 tok/s and decode 8.66 tok/s at 80k are MEASURED (20261228 window at chunk 1024); 5-8.7 tok/s at
             8k is the W2 range.
    gates    cached_tokens 0 on both. A --lookup draft that never fires is a result, not a failure: the suffix
             lookup rarely fires on prose, and these two depths are what show it.
    note     --decode-verify 0..5 and --decode-chunk 0..8192 exist in this binary and are NOT used here. They
             change decode behaviour, which would make this boot incomparable to the 20261228 anchor. Named so the
             reader knows they were considered.

QS1  quality slot, C0 floor (not a leg: 12 separate processes, no serving engine)
    env      the same binary, --dump per window: --ids <csv> --gen 1 --dump-taps <dir>, S=0, chunk 8192, ctx 4096,
             --host-total-gb 20
    runs     arm "base" over 6 windows, then arm "base_b" over the same 6 (the tool's own naming: base_b is the
             C0 floor run), then --compare takes the floor N0 from that base-versus-base pair. Corpus and ids need
             no work: out/qgate_w3/manifest.json holds them, corpus sha bbf94c53...
    measures Q7: the box's own floor N0 for dPPL, KLD both ways, top-1, max|dlogit|, plus each dump's own
             final_norm sha, which is the direct measure of the rule-55 bug on THIS instrument
    EST s    26-30 min: 12 cold dumps of 85-98 s (17-20 min) plus 12 head passes at the measured 46.5 s per
             window (9.3 min), 7.2. The design's 12 min assumed 2 runs rather than 12; the plan budgets 30
    gate     --selftest PASS first. MEASURED at rev 2 by running it: 15/15 checks pass (rev 1 said 14/14;
             the tool gained the floor-widening check). Then the design's section 6 bars (its "floor" row applies
             to base vs base_b), then its 0 NaN/Inf and dump-row checks. The four tool files are committed or their
             shas recorded in W3_BUILD_NOTES.txt before the slot (7.2), and --bin is passed explicitly: the tool's
             default is the 20261228 binary, not this window's. The four files are 1937 / 385 / 366 / 107 lines by
             wc -l (W10).
    note     this slot warms the page cache, so every later timing boot measures a settled cache. That is one of
             the three reasons 9.1 puts it first
    trap     if the clock forces a reduction, --windows 2 is the documented lever; record it as a REDUCED slot

QS2  quality slot for rounding arms, after the last timing boot
    runs     P1 (--dump + --kld per window) for each rounding arm that landed, then P2 confirmation, then P3
             (--functional: needle, 40 short QA, 8 reasoning, 16 greedy) against a live 8010.
             The tool already knows both arms by name, so no arms file is needed, and REV 2 CORRECTS WHICH IS WHICH
             (W4). In tools/nemochonk_rounding_quality_gate.py at rev 2:
               "a1"       env STRATA_NC_F16_PROMPT_GEMM=2  -> D-b2, the NUMERIC CONTROL, not the arm B6 times
               "a1_rate"  env STRATA_NC_F16_PROMPT_GEMM=1  -> D-a, the arm B6 actually times and the one signed off
                                                              under rule 72
               "a2"       env STRATA_NC_STAGE_HOST_MISS=1  -> GPU staging, ABSENT from this binary, so vacuous here
             So the slot is run twice: run_quality_slot.sh qs2 a1_rate grades D-a (the wave's claim), and
             run_quality_slot.sh qs2 a1 grades D-b2 (the control). Rev 1 named only the mismatched pair and would
             have graded the control while quoting the rate arm's wall, which is exactly the defect.
             Bars: a1 dPPL 0.50 percent, KLD mean 5.0e-3, p99 5.0e-2, top-1 99.00; the floor and a2 dPPL 0.02,
             KLD mean 1.0e-5, p99 1.0e-3, top-1 99.90; all provisional and all substituted by max(bar, 3 N0) once
             QS1 has run (7.3). D-b2 is a control, not a second quality gate: its verdict is reported beside D-a's
             and never in place of it.
    measures a verdict per arm, with the bar used and whether it was the provisional bar or a C0 substitution
    EST s    per arm 13-15 min for P1 (6 cold dumps of 85-98 s plus 6 head passes of 46.5 s), then P2 and P3 on
             top. TWO arms here (D-a and D-b2), so budget 30 min, and D-b2's P1 is the one to cut if the clock
             binds: D-a's verdict is the wave's answer and D-b2's is a control that the wall comparison already
             partly supplies.
    gate     each arm ALSO needs its arm-live evidence or the gate is vacuous, and the tool enforces this itself:
             binary_mentions_env must find the arm's env name in the binary, and the arm's "evidence" regexes must
             match the stderr (for both FP16 variants: the dtype line the arm prints at load). A leg whose arm left
             no trace is NOT MEASURED, never PASS.

REG the operator's regime, own boot, its own class
    class    regime, ctx 393216
    env      NC_CTX=393216, chunk 8192, promote 3, reserve 1.0, host total 20, ring off, S=0
    driver   tools/nemochonk_benchmark_regime.py --cycles 3 --infill-tokens 120000 --max-tokens 2000
             --chunk-file out/window_binaries_20261227/nemochonk_regime_chunks.json --stream --require-gates
    measures the regime number, three cycles, prefix reuse proven per cycle, memory sampled per cycle
    EST s    85 min, the runbook's measured unit for the whole boot (boot + 4071-4614 s of cycles + teardown;
             arithmetic in 8.2: 3 x (1126 s of prefill at 106.6 tok/s + 231-412 s of decode))
    gate     cycles 2 and 3 must show cached prefix reuse; a cycle whose prefix does not come back is a reset
             failure and the leg is INVALID, not merely slow

EST s column basis, every unit measured on this box rather than assumed. B6's unit is the same 16k probe leg as
every other arm, and the two quality slots are costed from the TOOL rather than from the design (7.2). The
per-boot figures below are the ones W3_RUN_ORDER.txt uses, so the two documents agree to the second:
  boot + load + check + snapshot   95 s (52-57 s boot wall, W2 six boots; load line 40.5-43.4 s; plus about 20 s
                                   of gate and scope snapshots)
  stop + verify                    60 s (W2 stop output: TERM, port free, cards 10 MiB, 8009 completion)
  8k probe leg (8229 ptok, 16 tg)  93.7-109.2 s (W2 lw2a 100.9, lw3a 109.2, lw4b 89.5, warm 8k about 96)
  16k probe leg (16421 ptok)       158.0-190.0 s (W2 lw2b 162.0 wall with 158.0 s of prefill, lw3b 185.3,
                                   lw4a 183.7, lw2t 190.0 first-request)
  512-token greedies at 16k        234.8-250.2 s (W2 g5_b2_a/b: 142.0 and 144.7 s of prefill plus 92.9 and
                                   105.6 s of decode at 5.51 and 4.85 tok/s). This is the unit the caller's
                                   "142-145 s prefill + 93 s decode per 16k leg" refers to
  120k probe leg (120005 ptok)     1134.8 s at W1's 106.6 tok/s. It is NOT in the core matrix: 19 min of a
                                   bundled window buys one number this wave cannot act on, and section 9
                                   makes it conditional
  512 decode tokens at 16k depth   93-106 s at the measured 4.85-5.51 tok/s
  engine-free P0                   4 legs of 1/2/4/8 threads over the same shuffled range set plus a page-cache
                                   drop per leg: 3-6 min, EST
  engine-free D0                   about 5 min for --check on both devices plus the compare batches; the GDP
                                   shape alone is 89.14 ms per default rocBLAS call and 87.86 best tuned
                                   (MEASURED W2 table), so the GPU time is seconds and the EST is dominated by
                                   validation and the FP64 edge samples
  quality slot                     MEASURED, not derived: 85-98 s per cold engine process per window per arm
                                   (40.5-43.4 s load + a 4096-token forward at 88-104 tok/s + 5-10 s start and
                                   dump write), plus 46.5 s of scoring per window at 8 BLAS threads
                                   (tools/bench_nemochonk_quality_gate_head.py). So QS1 is 26-30 min for 12
                                   processes and 12 scores, and one QS2 arm 13-15 min (7.2). The design's 110 s per
                                   window figure that rev 1 used here undercounted the process start and the
                                   scoring pass
  regime run                       3 x (120000 / 106.6 + 2000 / rate). Decode at 120k depth has NEVER been
                                   measured; the two candidate rates are 8.66 tok/s (the only decode anchor, at
                                   80k depth, 20261228 window) and 4.85-5.51 tok/s (W2 at 16k depth). So
                                   231-412 s of decode per cycle, 1357-1538 s per cycle, 4071-4614 s = 68-77 min

5.5 What a leg records (unchanged from W2 5.5, plus the new fields)
  tok/s and wall   "[nc-http] #N SSE pp=<n> (<tok/s>) tg=<n> (<tok/s>) hit=<pct> mtp=<pct> finish=<r>"
                   (nc_http_server.hpp:1373) plus usage.cached_tokens and usage.timings.*
  bytes per token  /proc/<pid>/io rchar and read_bytes deltas, both, plus MB/token for each. rchar == read_bytes
                   on every W2 leg, so page-cache hits are nil; keep both to prove that is still true
  read rate        read_bytes delta / leg seconds (MiB/s, never tok/s alone) — the A1 proof
  A1 rows          print_stream_stats runs once per forward call, not once per chunk: with probe off a request
                   makes two calls, so TWO [nc-stream] lines per request, chunk_tokens = the prefill segment and
                   chunk_tokens = 2 for the template tail. Expect 2, never "one per 8192" (W2 verified this; a
                   120k prompt is ONE line with chunk_tokens=120003). The leg's stats file accumulates from the
                   boot log, so select by req_tokens (13.3, found 2026-12-29)
  new timer rows   [nc-trunk] kind=TRUNK and kind=DRAIN_FAIL, [nc-moe] kind=MOE, [nc-probe] kind=TILECALL, all
                   key=value, with -1 for a field that was never sampled. THERE IS NO [nc-cpu], NO [nc-layer] AND
                   NO [nc-decode] IN THIS BINARY (W7, W11): rev 1 listed all three, and a recorder that greps for
                   them will find nothing. [nc-moe] kernel_ms and host_gap_ms are always -1 by construction
                   (nc_engine.cu:2879-2885)
  A1 arm fields    read_pipe_on, ring_depth, ring_readers, ring_direct, ring_repack, read_wait_ms,
                   reader_read_ms, reader_repack_ms, read_inflight_max, short_reads, pread_fallbacks
  residency        vram_experts from "[nc-http] model=... vram_experts=%d/%d" and the hello payload. Every boot
                   that changes the host ledger must show the direction change 5.2 requires. For the F3 boots this
                   means, specifically, the slots/MoE figure of each card's "GPU N ..." load line, the host-only
                   resident count of the "Host expert budget:" line, and the "costs <d> of <s> expert slots per MoE
                   layer" figure of the per-card STRATA_NC_MOE_PARTIALS report (nc_engine.cu:7537-7544): the table's
                   cost is RESIDENCY, never headroom (R3-1)
  gates            the monitor, one sample per 10 s (its own loop sleeps 10 s)
  memory           the 0.5 s GPU sampler CSV, the leg's max_rss, min avail, and the scope's memory.peak after
                   each boot. A speed number never appears without its memory cost

===============================================================
6. ROUND-0b PROBES, AND THE ONE THAT IS A CODE DELIVERABLE
===============================================================

6.1 D0, the dense kernel two-arm compare (engine-free, no code change)
  Binary already on disk: tools/hip/build-nc-dense-gfx906/nc_dense_gfx906, 133,440 B = 130.3 KiB (rev 1 said
  41.3 KB and was reading a stale ls; W9), sha256 f0f5a7cc98c44f89aff38c982359b42887b6d8abdcc6a62fa76cc502fd2380f1
  (W3_BUILD_NOTES.txt section 11, compile-only rebuild at 01:52), built by tools/hip/build_nc_dense_gfx906.sh with
  ROCm 6.1.0 clang++, -O3, gfx906, GCC
  15 pin, from tools/hip/nc_dense_gfx906.hip (1359 source lines). Its ldd resolves librocblas.so.4 from
  /home/srcds/rocm-gfx906-xnack/lib and libamdhip64.so.6 from /opt/rocm-6.1.0/lib, which is the production pair.
  Its .notes carries 7 kernels; the compute kernel is nc_dense_dot2_gfx906 with 64 VGPR, 20 SGPR, zero spills and
  12,800 B LDS, and its .isa carries 288 static v_dot2_f32_f16. It has NEVER been run: the journal is a
  compile-only prototype, and running it is D0's whole point.
  Sequence, and each step is a hard gate for the next:
    1  HIP_VISIBLE_DEVICES=0 nc_dense_gfx906 --check      both devices must PASS. On failure the arm is dropped
    2  HIP_VISIBLE_DEVICES=1 nc_dense_gfx906 --check      and nothing is reported as a timing result
    3  HIP_VISIBLE_DEVICES=0 nc_dense_gfx906 --compare
    4  HIP_VISIBLE_DEVICES=1 nc_dense_gfx906 --compare
  What --compare measures, exactly: two warmups per arm, then mirrored batches of three (HSS, custom, custom,
  HSS) via HIP events per full shape, both directions, weighted by calls. HSS is rocBLAS f16 in / f32 out,
  FP32 accumulate, one MAC per instruction; the custom kernel is 2 MAC per dot instruction. That is a
  comparison of TWO F16 arms, and it does not by itself speak to the engine, because the engine runs an FP32
  rocBLAS path today (fp32_prefill is forced true for Vega20: nc_kernels.cu:74, nc_arch_policy.cuh:52-55).
  So the record must carry three numbers per shape, not two: custom, rocBLAS f16_f32 (HSS), and rocBLAS f32
  (the live path, which the tool already uses as its validation reference). A custom-vs-HSS win is a
  kernel-level result. A request-level claim needs the third column plus the FLOP share of the six shapes
  (journal: 52.107 of 55.458 TFLOP per chunk = 93.96 percent of the projection FLOPs, EST) and the dense wall
  estimate 13-19 percent (EST, dense design 13-20).
  Memory gate for this slot: max explicit buffers 735.6 MiB device and 1314.6 MiB host on GDP, excluding
  runtime and workspace. Check MemAvailable >= 8192 MiB and both cards under 1 GiB before starting, record
  per-card VRAM peak during, and log the boot confounds (the kernel journal asks for exactly this). Do not use
  the engine's pid as this process's memory sample: it is a different process.
  If it wins: r (custom vs the live f32 path) is what feeds the wall estimate f = (p x 0.9396 x (1 - 1/r)),
  rate = 106.6 / (1 - f), where p is the dense wall share. REV 2 SUPERSEDES p = 13-19 percent: brainfile 22.4
  re-measured the dense trunk stage at 2.81 s per card per chunk, 3.66 percent of 76.85 s, against the 10-15 s the
  dense design assumed. At p = 0.0366 the same arithmetic gives, for r = 1.30, 0.66 percent, 107.3 tok/s; for
  r = 1.60, 1.09 percent, 107.8 tok/s; for the best conceivable r = 2.41 (the measured silicon dot2 ceiling of
  brainfile 22.6) 1.62 percent, 108.4 tok/s. All EST, all below this box's 1.5-2 percent noise floor, and that is
  why the wave's rule is DO NOT PORT the dense GEMM: Q4's answer is a kernel-level measurement that closes a
  question, not a lever. A microbench win versus HSS alone does not establish r, and an r win does not move wall.

6.2 The MoE grouped-kernel efficiency probe (needs a small code deliverable: ~40 lines)
  This is the staging plan's round 0b and it is the variable that decides that whole arm (staging 8.3c). It
  times nc_mxfp4_experts_gpu_grouped on a known FLOP count and prints the achieved GFLOP/s: 32 staged experts x
  24 groups of 8 rows against 8.48 TFLOP of work (190 rows per resident expert, DERIVED from the measured 63.9
  percent hit rate and 3549 host-only experts; staging 3.2-3.4).
  Where it lives, decided here so the wave does not build two timers: as a case in the existing
  nc_unit_test.cpp (which the W3 build already produces, G2.7). It is NOT a separate harness (rules 30, 62).
  REV 2 VERDICT: Q5 IS NOT MEASURED IN THIS WINDOW. nc_unit_test builds and then ABORTS on the pre-existing rocBLAS
  "Handle object destroyed while device memory still in use" error, after the FP8 block and before the host-budget
  block (G2.7, W3_BUILD_NOTES.txt section 7), so a case added there would not run either. The staging arm stays
  parked, which is the correct outcome: the plan says park at 5 percent and run at 29, and nothing in this window
  can produce the number that decides it. Adding the timed case is still the right home for it when the abort is
  fixed, and it belongs to whichever window does the staging work.
  Pass bands, fixed before the run: below 5 percent of the 13.4 TFLOP/s FP32 nominal, park; 10 percent, a coin
  flip; 29 percent, worth a window. The band 5-29 percent is the honest reading of two independent designs
  (cross-card design :432-434, CPU expert design :432-434).

6.3 P0, the two provisional numbers this window must replace
  - The drive: 1,326 MiB/s at one thread and 2,098 MiB/s at four is the pair the whole A1 band rests on and its
    stdout was never persisted (ring plan section 1, marked PROVISIONAL). Re-run
    out/nemochonk_io_investigation_20261229/idle_disk_read_scaling.py at 1, 2, 4 and 8 threads, with
    POSIX_FADV_DONTNEED between legs, and write stdout into the window directory. If one thread already does
    2,098 the drive term halves and the band moves up; if it does less than 1,326 the band's low end is at risk.
  - The repack: 2,596 MiB/s single core, 1.23 ms per expert (MEASURED with the existing
    mxfp4_repack_bench, which is 20.3 KB and needs no rebuild). Re-run it in the same slot so the two terms of
    cold_read_ms are same-day.

===============================================================
7. QUALITY SLOTS (rule 72 route, and they are slots, not legs)
===============================================================

7.1 Why quality is in this window at all, given only one arm here is a rounding change
  Because the C0 floor is the missing reference for every later arm, and because this window measures one
  rounding arm itself (FP16 prompt GEMM). C0 is the SAME binary run twice on the same windows and it is what
  turns "PASS" into "PASS inside this box's own floor" (quality design section 4). The section heading says
  "only one" rather than "none" because the FP16 prompt GEMM is a true rounding change, and it is core in this
  window rather than conditional (9.2). Rev 1 wrote "except two" for a dense request-level arm that this plan now
  recommends against on measured grounds.
  Arms that need the quality tier in W3, in the order they are expected to need it:
    1  FP16 prompt GEMM (B6), operator-approved 2026-12-29. This one is not conditional on anything and it is a
       true rounding change (weights and activations into f16, and D-a also narrows C twice), so it is the
       window's first real client of the tier. Expect it to be in QS2.
    2  GPU staging (only if it lands): accumulation order changes across the CPU/GPU divide.
    3  the dense kernel at request level, which this plan recommends AGAINST (11.2, 22.4): 0.66-1.62 percent
       against a 1.5-2 percent noise floor.
  Arms that do not need it: read ring, timer levels, dense kernel at tool level, the three default-ON determinism
  switches (they reorder bits, they do not round). So QS2 holds one arm, B6's D-a, and it is never empty in this
  window because B6 is core (9.2).

7.2 The two slots
  QS1, before the first timing boot: base run 1 and base run 2, same windows, same boot-state class.
  QS2, after the last timing boot is closed: P1 for each rounding arm, then P2 (top-32/256) confirmation, then P3
  (needle, short QA, reasoning, greedy agreement vs measured self-agreement).
  Never interleave a quality process with a timing leg inside a boot: they load the model and take both cards
  (quality design section 9).

  COST, ANCHORED ON THE TOOL'S OWN MEASUREMENTS (journal/nemochonk_quality_gate_implementation_20261229.md
  sections 3 and 5, taken on this box 2026-12-29), because the design's 12 min for QS1 does not hold:
    the tool runs ONE COLD ENGINE PROCESS PER WINDOW PER ARM (mode_dump, walking manifest["windows"]). Six windows
    is not two runs; QS1 is 2 arms x 6 windows = 12 processes and QS2 is 6 per arm.
    per process, MEASURED parts: engine start plus load 40.5-43.4 s (W2 load lines) + forward of 4096 tokens at
    88-104 tok/s = 39-47 s (W2 pp rates) + process start and dump write 5-10 s = 85-98 s.
    dump cost  QS1 12 x 85-98 s = 17-20 min; one QS2 arm 6 x 85-98 s = 8.5-10 min.
    scoring cost, MEASURED: 46.5 s per 4095-row window at 8 BLAS threads with f64 accumulation
    (tools/bench_nemochonk_quality_gate_head.py). The work is 4095 rows x V 262144 x H 3072 x 2 = 6.60 TFLOP per
    window, and H is 3072, not the 4096 the design assumed (MEASURED "H=3072" in the W2 boot line). The same
    bench measured 266 s for the same work with every core, a 5x spread driven by the other lanes on this box,
    so 46.5 s is a clean-box floor and never a promise.
    QS1 total 26-30 min (17-20 of dump + 9.3 of scoring). QS2 total per arm 13-15 min plus its P2/P3.
  Consequences for the plan, all of them real:
    - QS1 is 26-30 min, not 12, and the plan budgets 30. It is still the cheapest way to get a usable gate for
      every later wave, and it is still first, because it warms the page cache for the timing legs.
    - QS2 with one arm (FP16 prompt GEMM, the expected case) is 13-15 min for P1 plus P2/P3, not 25 for two.
    - the head, not the dump, is the soft number: pin its thread count at 8 for every pass of the window and
      record the setting, or a 5x contention spread enters the floor itself.
    - the design's own escape hatch is the right lever if the clock is short: --windows 2 (or --row-tokens) halves
      everything, and it must be recorded as a REDUCED slot with its window count, never quoted as the full C0.
    - disk: final_norm.bin is 4096 x 3072 x 4 B = 48.0 MiB per window per arm, so QS1 writes 12 x 48 = 576 MiB
      and each QS2 arm 288 MiB. (block_NN_streams.bin is what makes the design's 1.41 GB per window figure; W3
      needs only final_norm, and the tool keeps the rest only if a layer is suspected.)
  Instrument facts that make QS1 possible with no engine change: --dump-taps writes final_norm.bin for every row
  of the LAST chunk, and the engine's head above it is one linear map, so a host f32 head gives full-vocabulary
  logits. --dump-taps is refused under a super-chunk (nc_engine.cu:6368-6369, tree; rev 1 cited :5545-5547 from HEAD)
  and refused beside
  --tensorfold-weights; W3 runs S=0, which is why the W2 "not collectable" verdict does not bind here. The dump
  is ONE forward per process (taps_dumped latches), so one window per process, windows <= chunk (4096 at
  chunk 8192 is what the design uses).
  Prerequisite, as it stands at rev 2 (2026-12-30, counts by wc -l and a live run; rev 1's 1839 / 281 / 14-of-14
  were the pre-review-fix numbers, W10): the tool EXISTS and is CHECKED OFFLINE, not merely written.
  journal/nemochonk_quality_gate_implementation_20261229.md records four files, all untracked:
  tools/nemochonk_rounding_quality_gate.py (1937 lines, 8 modes), tools/nemochonk_quality_gate_metrics.py
  (385 lines, the head and the statistics), tools/test_nemochonk_rounding_quality_gate.py (366 lines, 26 offline
  checks plus a pytest case) and tools/bench_nemochonk_quality_gate_head.py (107 lines, the head's cost and
  determinism). Measured green: --selftest 15/15 by running it in this lane on 2026-12-30, the test file 26/26 and
  pytest 1 passed, --corpus run for real (out/qgate_w3/manifest.json, 6 windows, 24570 scored rows, corpus sha
  bbf94c53...). So --corpus is done and the slot starts at --dump. Three gates remain, and all are cheap:
    - the tool must pass its own --selftest before the slot (offline, no GPU): identical arms must give dPPL 0,
      KL 0, top-1 100 percent. A gate that fails its own identity is not a gate.
    - the four files must be COMMITTED (or their shas recorded in the window's BUILD_NOTES) before the slot runs,
      because an untracked instrument that changes mid-window cannot be cited. The plan does not commit; the
      window owner does, on the lane's own branch (rule 11).
    - the A2 top-1 bar needs all six windows, not a trimmed run: the implementation's own finding (its 4e) is
      that on 2048 rows even a perfect count gives a 99.25 percent Wilson lower bound, which cannot clear the
      99.90 bar. So a --windows 2 reduction is legitimate for the C0 floor and NOT for an a2 verdict.
  If any fails, QS1 and QS2 read NOT MEASURED and no quality claim is made anywhere in the window.
  One default to override, and it must be overridden in the invocation rather than by editing the tool: the tool's
  --bin defaults to out/window_binaries_20261228/standalone_gfx906_build/strata-nemochonk, which is NOT this
  window's binary. Pass --bin explicitly with the W3 sha's path (4.1), and record it, because a C0 floor taken on
  the wrong binary is a floor for the wrong engine. The same applies to --host-total-gb (default 20, which is
  right for QS1 and for B6's class) and --chunk (default 8192, also right, and the dump requires window <= chunk).

7.3 The bars, and the substitution rule that keeps them honest
  The bars are PROVISIONAL until C0 has run on this box, and the report must print, next to every verdict, which
  bar it was judged against. If C0 shows byte identity, N0 = 0 and the design's bars stand as written. If C0
  shows a floor (the likely case while the rule-55 bug is open), every bar T becomes T' = max(T, 3 x N0) and the
  substitution is recorded. A bar the floor cannot meet is reported INCONCLUSIVE, never PASS and never an arm
  failure (quality design section 4).

7.4 What the FP16 prompt GEMM arm is graded on, since it is the one arm that is not merely reordering
  Its plan's own G4 is the gate: the same binary with the arm OFF and the arm ON, over the same windows, on
  teacher-forced logits, with KL and top-1 rather than a sha, and with the arm required to pass a quant-floor
  test against the exact f32 route rather than against a published number. That is exactly what the tool's
  --kld does, and QS1's base arm is the "off" side of it, which is why QS1 must precede QS2.
  WHICH VARIANT IS GRADED, CORRECTED AT REV 2 (W4). The tool carries both arms, and they are not
  interchangeable: "a1_rate" is STRATA_NC_F16_PROMPT_GEMM=1, which is D-a, the arm B6 times and the arm the
  operator signed off under rule 72; "a1" is STRATA_NC_F16_PROMPT_GEMM=2, which is D-b2, the NUMERIC CONTROL.
  Rev 1 graded only "a1" and called the mismatch a known oddity, which meant the window would have quoted D-a's
  wall beside D-b2's quality verdict. The corrected rule: QS2 runs BOTH, D-a as a1_rate and D-b2 as a1, and the
  report names which variant produced which number in one sentence.
  Three things to carry into the report, none optional:
    - D-b2's dPPL and KL are a LOWER BOUND on what D-a costs, because D-a adds the f16 C narrowing on top of
      the f16 operands both variants share. A D-b2 PASS does not license D-a's rounding, and a D-a PASS is the
      verdict the wave is allowed to claim.
    - the D-a C narrowing is inside the rule-72 sign-off, given 2026-12-29 (brainfile 22.11: "the 2^-11 extra
      narrowing in the C region is accepted under that waiver"), with WikiText PPL and KLD before and after as
      the replacement gate. Rev 1's G6 requirement is therefore SATISFIED, not outstanding, and the verdict line
      must cite the sign-off rather than asking for it again.
    - the q4_exact thresholds its plan cites are Qwen4-era numbers and are a starting bar, not a calibrated one
      here. That is another reason the floor-first substitution (7.3) matters: N0 is this box's own number.

===============================================================
8. THE REGIME RUN, AND WHY IT IS ITS OWN BOOT
===============================================================

8.1 It is own boot because of the context requirement, and that is a finding
  Cycle 3's prompt is about 364000 tokens (3 x 120000 + 2 x 2000 plus template). NC_CTX=262144 cannot hold it
  and the tool's prompt_fits gate fails. The tool's own docstring and out/window_binaries_20261227/
  validate_chunks.py both use max_ctx 393216. So the regime boot is NC_CTX=393216, which grows the KV/scratch
  reservation and moves expert residency, which is exactly why it must not share a boot with the 262144 timing
  legs and why its numbers are not comparable to them.
  The W3 window therefore treats the regime as: (a) the operator's record number, run once, in one boot, at the
  end; and (b) not the iteration tool. Iteration is sections 5 and 6, at 8k and 16k, with the probes.

8.2 Cost, with the arithmetic shown
  per cycle = 120000 / prefill_rate + 2000 / decode_rate
    prefill_rate  106.6 tok/s (W1 l9a_120k, MEASURED)      -> 1126 s
    decode_rate   8.66 tok/s (the only decode anchor, 80k depth, 20261228 window) -> 231 s
                  or 4.85-5.51 tok/s (W2, 16k depth, 512-token legs)               -> 363-412 s
    cycle         1357-1538 s. Three cycles 4071-4614 s = 68-77 min
  plus boot 52 s, load 40 s at ctx 262144 and more at 393216, the tool's own per-turn memory sampling, and the
  teardown. Budget 80-90 min including slack, and note that it FALLS as prefill improves (at 150 tok/s the
  prefill is 800 s per cycle).

8.3 What the regime leg proves that a probe cannot
  Prefix reuse across turns (each cycle must come back with cached_tokens = the previous prompt's token count),
  three distinct blocks (blocks_distinct), the prompt-fits gate at depth, and the memory ceiling over 90 minutes
  instead of 3. It also produces free decode samples at 120k depth once per cycle, which is the only decode data
  at that depth that will exist.

===============================================================
9. ORDER, WALL, AND THE DROP ORDER
===============================================================

9.1 The order, and the one structural choice in it
  QS1 RUNS FIRST, before any timing boot. Rev 1 of this plan had it as a late conditional and that contradicted
  its own section 7.2, which puts QS1 before the first timing boot. The contradiction is resolved in favour of
  QS1 first, for three reasons that are about the measurement and not about tidiness:
    - C0 is the gate. Without N0 no rounding arm in this window or any later one can be judged PASS rather than
      "inside a floor nobody measured" (quality design 4; rule 72).
    - 12 cold dumps warm the page cache thoroughly. Every timing leg after them measures a settled cache, which
      is the same state W1 and W2's warm legs were in.
    - its tool is offline for --corpus and --selftest, so a broken instrument is discovered in the first five
      minutes of the window instead of at minute 200.
  The price is that the headline prefill number arrives about 30 min later than it would otherwise. That is the
  trade, stated so the operator can overrule it (section 17, O8).

  THE ORDER IS NOW W3_RUN_ORDER.TXT'S ORDER (W14). Rev 1's list was built on a within-boot ring A/B and on
  arms that do not exist; the runbook (out/nemochonk_window_20261230_w3_prefill_measured_wave/W3_RUN_ORDER.txt,
  section 5) is the reconciled operative order with measured costs, and this plan defers to it. The one
  structural choice is unchanged and still QS1 first, for the three reasons above.

9.2 The wall, in the runbook's measured units

  1  QS1 quality C0 floor: 2 arms x 6 windows, --selftest first                      30.0
  2  P0 + D0 + HHS pick (engine-free, one slot script)                                12.0
  3  B0  reference boot, spread control, B6's control arm                              8.6
  4  B1  timer level 2                                                                 7.9
  5  B1b timer level 3                                                                 4.7
  6  B2  ring OFF boot, class 22                                                      11.3
  7  B2  ring ON boot, class 22                                                       11.3
  8  B6  D-a boot                                                                     11.3
  9  B6  D-b2 boot                                                                    11.3
 10  F3  two boots at 11.3 min each, the expected case (it loads)                    22.6
         (3.0 the pair only if a boot refuses at load, which is no longer expected)
 11  DET opt-out boot                                                                  8.6
 12  DEC decode step A, class 20k                                                     27.3
     core total                                                                      166.9 min with F3 loading
                                                                                     147.3 min if F3 refused
     plus lock, notify, snapshots, one boot retry and the write-up                     25 min
     opening plus core                                                    191.9 / 172.3 min = 3 h 12 / 2 h 52

 13  QS2 a1_rate plus a1 (D-a and its D-b2 control)                                   30.0
 14  REG the regime                                                                   85.0
     with both conditionals                                               287.3 / 306.9 min = 4 h 47 / 5 h 07

  One arithmetic note so the two documents are read correctly: W3_RUN_ORDER.txt printed 148.3 / 173.3 / 288.3 in
  its first issue, which carried F3 at the refusal pair (3.0) and rounded each line. Adding the loading case above
  gives 166.9 / 191.9 / 306.9; the plan uses F3 loading because that is now the expected outcome (W14, R3-1). The
  two documents print the same unit costs and the R3-2 pass of this wave aligns the runbook's F3 line to the loading
  case, so the 1 min rounding difference is the only arithmetic gap and the 5 h declaration is unchanged.

  Differences from rev 1's list, each a consequence of a defect above: B3 and B3b are gone (W1, no width switch),
  B4 is gone and DEC replaces it (W11), B2 is two boots rather than one (W6), B1 is two boots rather than one
  (the level is load-time), F3 and DET are added (W3), and every cost is the runbook's measured unit rather than
  the draft's estimate. The runbook's own d1-d9 in its section 9 record the same changes from its side.

  B6 is core and not conditional, deliberately: FP16 prompt GEMM is operator-approved and signed off, and it is
  the only arm in the wave that changes numbers rather than addition order, so a window that skips it skips the
  wave's only rounding measurement.
  QS2 stays BEFORE the regime: QS2 gives a verdict for an arm already timed, the regime gives a number nothing in
  this window acts on. If the clock holds only one, the verdict is the more useful of the two (O3).

9.3 The declaration
  Declare window_end = created + 5 h. The core is 166.9 min because both F3 boots load, which is the expected case
  (W14, R3-1); 147.3 min is the refusing case and is no longer expected. Plus the 25 min of lock, notify,
  snapshots, one boot retry and the write-up: 3 h 12 (2 h 52 if F3 refused). QS2 adds 30 and REG adds 85, so core
  plus both conditionals is 5 h 07 in the expected case (the runbook prints 5 h 08 on its own rounding, see the
  note in 9.2), against the declared 5 h. The 7-8 min gap is inside the one boot retry already costed in the 25 min,
  and DEC (27.3 min) is the item the drop order removes first if the clock needs it. Stating it here keeps it out of
  the clock.
  Rev 1 declared 4 h 11, which assumed a within-boot ring A/B and had no F3, DET or DEC boot at all.

  The drop order, adopted from the runbook as it stands and fixed before the window so it cannot be re-aimed
  afterwards. It is the same list in both documents:
    - DEC drops first (27.3 min, answers a partial Q6 and needs its own class). It is also the item that buys back
      the 7-8 min by which the expected case (5 h 07 here, 5 h 08 in the runbook) sits over the declared 5 h.
    - the optional class-22 norepack boot drops second (Q1 does not need it).
    - DET drops third (a cost measurement of defaults nobody proposes to change).
    - F3 drops fourth. In the expected case it is 22.6 min of live arms, so a short clock costs real measurement
      here; it drops only after DET, and only when DEC and the norepack boot are already gone.
    - QS1 is not droppable once started; cut it to --windows 2 and record REDUCED with the count (7.2).
    - QS2 goes before REG, and if the clock holds only one of them the verdict is the more useful (O3).
    - do not start REG with less than 110 min left; do not start a boot within 10 min of window_end.
  Two bounds that the list above implies but does not spell out, because both are about a run that cannot be
  resumed rather than about an item that can be dropped:
    - REG is the one item whose three cycles cannot be resumed, so its 110 min is a hard floor and not a
      preference; a regime started at 70 min of headroom is a lost run, recorded NOT RUN with the clock.
    - QS2 needs 45 min after REG is done or dropped. Without them its verdict is written NOT RUN rather than
      half-run, because a P1 without its P2/P3 confirmation is not the verdict of 7.4.
  Why the regime is late and not first: it is the longest single item and the one whose result changes least
  during the climb; the probes are what decide whether a lever works. If the operator wants the regime number
  first, that is a plan inversion they can call for (O3).

9.4 The 120k probe leg (the caller's item), and why it is conditional
  A 120k probe costs 1135 s (19 min) at W1's 106.6 tok/s, and its value in THIS wave is confirmation, not
  discovery: the read ring's gain is a per-chunk term, so a 16k A/B pair already answers direction, and the
  wave plan's own rule is "120k only if the 16k pair clears 120 tok/s" (wave plan 3.7 step 4). Keep that rule:
  run one 120k probe on the best arm ONLY if B2's on-arm 16k leg is at or above 120 tok/s, in the same boot as
  its 16k pair if the boot's clock allows, and otherwise as its own short boot. Do not spend 19 min to confirm a
  lever that did not move at 16k.
  It is NOT in the 9.2 wall, and that is deliberate (W3_RUN_ORDER.txt d7 records the same): it is the one item
  that can only be judged AFTER B2 ran, so pricing it beforehand would either overstate the declaration or invite
  a re-plan inside the clock. If B2 clears 120 tok/s the probe costs about 19 min of legs plus 95 s of boot, and
  it comes out of the slack and then out of DEC, in that order.

===============================================================
10. HOST BUDGET PER BOOT, AND THE ONE RULE THAT KEEPS BOOTS COMPARABLE
===============================================================

  class                        cap      experts   ring / stage   why
  ---------------------------  -------  --------  -------------  ----------------------------------------
  core, class 20 (B0, B1, B1b, 20 GiB   22 GiB    none           byte-identical to the W1/W2 class, so its
  B6 x2, F3 x2, DET)                                             legs read against W2's 87.87 / 103.94 with
                                                                 the spread stated; B6 is here because the FP16
                                                                 arm costs 0 new VRAM and 0 new host bytes;
                                                                 F3's table is 240 MiB PER CARD of VRAM and no
                                                                 host bytes, which is the one residency move this
                                                                 class carries on its two boots
  core, class 22 (B2 x2)       22 GiB   22 GiB    ring R=6       +2048 MiB of cap, -63.75 MiB of extra
                                                                 stage, so the arena rises about 1984 MiB and
                                                                 about +622 host-only experts appear (DERIVED,
                                                                 ring plan 3.3); the A/B is two boots, not one
  decode, class 20k (DEC)      20 GiB   22 GiB    none, chunk    chunk 1024 at reserve 1.0, which is the decode
                                                1024, reserve   plan's SHAPE without its reserve: 0.375 sits below
                                                1.0             this window's 512 MiB live gate (3.6; W2's b5b at
                                                                0.4 measured 316/352 MiB and was killed by it), so
                                                                DEC runs at 1.0. Anchor is the 20261228 window,
                                                                also chunk 1024 at reserve 1.0 (vram_experts
                                                                6216/14336, arena 18.30 GiB, headroom 953/952 MiB)
  regime, class R (REG)        20 GiB   22 GiB    none           ctx 393216 moves KV and therefore residency
                                                                 anyway; a ring ON would be a second
                                                                 variable, so it stays off
  staging, class 21             NOT RUN        -               -   the staging switch is absent (2.1); listed only
                                                                 so no reader expects a 21 GiB boot

  The rule: a leg may only be compared to a leg of the same boot class. Residency, arena cap and the expert split
  all change with the class, and a first-request leg is not a baseline (W2 1.4: the 8k first request of a boot
  paid 3.5 GiB more read per chunk and 8.3 s of wall, which reads as 89 vs 98 tok/s for the same token count).
  That is why every boot in section 5 opens with its recorded warm-up leg, and why the ring A/B is two boots of
  the same class with a warm-up leg each rather than one boot with an alternation (W6).

===============================================================
11. WHAT IS MEASURED IN THIS WINDOW, AND WHAT STAYS ESTIMATED
===============================================================

11.1 Measured by this window (new data, no extrapolation)
  what is measured                                                                  where
  --------------------------------------------------------------------------------  -----
  the drive at 1/2/4/8 threads and the repack rate, same-day                        P0
  custom gfx906 dense kernel vs rocBLAS f16_f32 and vs rocBLAS f32, six shapes      D0
  this build's 8k and 16k reference and their within-boot spread                    B0
  trunk_ms per card with blocks and top5, and stage_ms per MoE layer with            B1, B1b
  groups/rows/max_g/cold/peer/cpu_groups
  the sampled DSA tile-call split on one named block (calls, mean, max)             B1b
  the read ring's wall delta, reader_read_ms, read_wait_ms, and the cross-boot      B2
  byte identity
  the FP16 prompt GEMM wall delta against B0, mirrored, at 16k, plus its arming row B6
  the three default-ON determinism switches' joint cost on this box                 DET
  F3's own residency cost and partial-equality verdict, if it loads                 F3
  decode tok/s and read_bytes per token at 8k and 80k depth                         DEC
  the C0 quality floor: dPPL, KLD both ways, top-1, max|dlogit|, and one            QS1
  final_norm sha per dump (the rule-55 bug, measured on this instrument)
  a quality verdict per rounding arm, with the bar it was judged on, D-a as         QS2
  a1_rate and D-b2 as a1
  the regime number at 393216, three cycles, with memory per cycle                  REG

  NOT MEASURED IN THIS WINDOW, with the reason, so nobody reads their absence as an omission:
    MXFP4 G=16/G=32 width            switch absent from the tree (2.1, W1)
    [nc-cpu] cpu phase, [nc-layer]   those print prefixes do not exist (2.1, W7)
    group histogram
    [nc-moe] kernel_ms/host_gap_ms   always -1 by construction, no level-3 ring (W7)
    grouped-kernel FP32 efficiency   Q5: its only home, nc_unit_test, aborts before that block (6.2, G2.7)
    GPU staging net wall             switch absent (2.1)
    decode misses/token, promotion   no decode timer, and a T == 1 call is silent (2.1, W11)
    volume, union_experts, phase split
    a per-shape max|C| against 65504 the binary has no such print (3.7, W8); replaced, not waived
    any token sha or determinism     rule 55 is open and rule 72 waives the sha gate (11.3)
    proof
11.2 Stays EST, and must be labelled so in every sentence
  A1 read ring wall saving, -8 to -14 s of a 78.3 s chunk, 115-127 tok/s with a 135.7 ceiling. DERIVED on
    measured components: 18.54 s of cold_read = 11.97 s of read + 6.57 s of repack, drive 1,326 -> 2,098 MiB/s
    with four readers, repack moved into the readers (ring plan section 7). Confirmed at 16k in this window or
    not confirmed at all.
  The repack-in-readers share of that, 6.57 s per chunk: a MEASURED rate (2,596 MiB/s single core) times a
    DERIVED expert count (5,342 per 8k chunk).
  MXFP4 step 1 (fixed-trip token loop plus store mask), 1.91x on the per-token stream: the compiled object's own
    instruction count (60.5 -> about 28 per token), and an UPPER bound because the kernel is LDG-latency bound
    (wider plan 2.3, 2.4).
  MXFP4 step 3 at G=16, 1.06x, worth 0.47 s of an 8.33 s stage. Step 1 + G=32, 2.28x, 4.68 s. Step 1 + G=32 + A3
    (f32 activation), 4.28x, 6.38 s. All three are ISA arithmetic (wider plan 2.4) and ALL THREE ARE OUT OF SCOPE
    FOR W3, because the width switch is not in the tree (2.1, W1). They stay listed as EST for a later wave and
    must never be quoted as a W3 result.
  The A1 and MXFP4 rows above in tok/s, 107.3 to 133.2: that conversion depends entirely on whether the MoE
    stage is 8.33 s per chunk (ISA-implied) or 15-20 s (the design's model). B1 decides which, and until it does,
    no tok/s figure in that row may be quoted as an expectation. The width rows are no longer part of it: they are
    out of scope (2.1, W1), so the rebuilt band is the A1 row alone.
  The MoE stage's absolute size, 8.33 s against 15-20 s per chunk: the single largest unknown in the wave, and
    the one thing B1 exists to replace.
  Grouped-kernel achieved FP32 efficiency, 5 to 29 percent: the band of two independent designs. NOT MEASURED in
    W3 (6.2); the staging arm stays parked on the design's own rule.
  GPU staging net wall, -14 to -30 s, 1.00x to 1.44x, median 1.16x: a matrix over two unknowns (removable wall
    13.9/20.5/31.4 s by GPU efficiency 5/10/29 percent). Only a staging window turns it into a number.
  Custom dense kernel at request level. Rev 1 said 2.8-6.7 percent, 109.7-114.2 tok/s, on a 13-19 percent dense
    wall. That premise is superseded: the dense trunk stage is 2.81 s per card per chunk, 3.66 percent of 76.85 s
    (brainfile 22.4, MEASURED). On 3.66 percent the same arithmetic gives 0.66-1.62 percent, 107.3-108.4 tok/s,
    all inside the 1.5-2 percent noise floor. The wave's rule is therefore DO NOT PORT the dense GEMM: D0 answers
    a kernel question and no request-level arm is scheduled (6.1, 12.4).
  The regime run's decode rate at 120k depth, 231-412 s per cycle: no 120k-depth decode number exists on this
    box, and the two anchors disagree by 1.8x (8.66 tok/s at 80k depth, 4.85-5.51 at 16k).
  Decode after this window, 3.46x to 30 tok/s: the decode plan's chain D1 x D2 x D5 = 3.85, and every multiplier
    in it is still unmeasured. W3 does not attempt it; DEC supplies read volume per token and tok/s, which is not
    the D2 denominator, because the union_experts count that denominator needs does not exist in this binary
    (W11). Saying "DEC supplies the denominator" would be wrong, so the record says what it does supply.
  FP16 prompt GEMM, the arm's own 3-6 percent band, 110-114 tok/s at 120k: its plan's arithmetic on a 76.85 s
    chunk with a 10.08 s dense stage, a Q8_0 share of 98.7 percent and a per-shape ceiling of 1.96 to 2.41
    MAC/insn. B6 converts it or does not, and the band is NOT restated as an expectation here: two of its premises
    are unverified on this box, the 10.08 s dense stage (DP's 5.5 TFLOPS/card assumption) and therefore the 13
    percent share, and the one measurement that exists on this box puts the whole dense stage at 2.81 s per card
    (brainfile 22.4). Its own resolution warning still applies in the other direction: a small effect against a
    1.27x within-boot spread is only readable across mirrored pairs, so a leg inside the spread is a measured
    null and not a result.
  The atomics pin, -0.02 percent: MEASURED on another model with the same backend, and re-measured here by DET's
    opt-out (STRATA_NC_ATOMICS_PIN=0). It is not quoted as this box's number anywhere in the window record.

11.3 Rules for reading the numbers
  - Never quote a tok/s without its memory. Never quote a level-2 or level-3 timer leg for tok/s at all, because
    level 2 adds a per-card stream drain and level 3 adds a sampled four-event read (timer design 2.2, 7).
  - The level-1 "byte identity" gate of timer design 6.4 DOES NOT APPLY and is replaced (W5). The [nc-stream]
    line in this tree gained eleven read-pipe fields (read_pipe_on, ring_depth, ring_readers, ring_direct,
    ring_repack, read_wait_ms, reader_read_ms, reader_repack_ms, read_inflight_max, short_reads,
    pread_fallbacks) at nc_engine.cu:2741-2758, so no level-1 line can equal W2's. What is checked instead: no
    [nc-trunk] and no [nc-moe] row at level 1, and every W2 field still present with the same meaning. A field
    that disappears or changes meaning is still a bug.
  - Arithmetic sanity, printed with the data: the sum of [nc-moe] stage_ms for one card plus the sum of
    [nc-trunk] trunk_ms for the same card must not exceed chunk_wall_ms. If it does, the instrumentation is
    wrong, not the engine (timer design 6.4 gate 3).
  - "No gain" is a result. W2's super-chunk, the rocBLAS table's request-level worth, and any arm here that
    lands inside the spread are reported as measured nulls with their number, not as pending work.

===============================================================
12. WHAT CAN BE DECIDED BEFORE THE WINDOW OPENS
===============================================================

Thirteen decisions, each one cheap now and expensive inside the clock. None of them needs the GPU, and none of
them is a benchmark: they are configuration, prerequisites and names, all of which are cheaper before the lock.
REV 2 STATUS: 12.1, 12.2, 12.4, 12.5, 12.6, 12.7, 12.8, 12.11 and 12.13 are ANSWERED, each by the runbook, by
an operator decision, by a measured basis or by the absence of the code, and what follows each one is the answer
rather than the question. Still open for the window owner: 12.3 (answered on the GPU in D0's first minutes), 12.9
(the monitor fallback value), 12.10 (whether to trim the level-2 print) and 12.12 (the open-state announcement).

  12.1 Ring depth R. ANSWERED: R=6, as W3_RUN_ORDER.txt has it on both class-22 boots (206.25 MiB pinned, +63.75
       over today, +2048 MiB of cap). R=4 (142.5 MiB, exactly today's charge, zero ledger movement) remains the
       zero-risk alternative if the operator wants the first read-path window to prove the pipeline without moving
       the memory plan; it would change the boot class and the two boots' load lines would read arena 16.15 GiB
       instead of about 18.09, with host-only resident at 3549 and streamed at 6475 rather than above/below them.
       R=16 costs +382.5 MiB and buys nothing. The ring flag accepts 0 or 4..16 and clamps above 16
       (nc_main.cpp:1190-1197), so a typo cannot arm a shallower ring.
  12.2 G=16 or G=32. ANSWERED BY ABSENCE, not by choice: STRATA_NC_MXFP4_GROUP_TOKENS is not in the tree, so
       neither width exists to decide (2.1, W1). The readback recipe (llvm-objcopy --dump-section .hip_fatbin,
       then llvm-readelf -n and llvm-objdump) stays on file for the wave that lands the width switch. This removes
       the last open question about the width arm: there is nothing to read back, because there is nothing built.
  12.3 Does the dense kernel pass --check at all. STILL OPEN and it can only be answered on the GPU: the tool
       has never been executed. If --check fails on either device, D0 is recorded as a correctness FAIL, no
       --compare is run, and no timing number is written anywhere. This is a question the window answers in its
       first 12 minutes, not one that can be closed before the lock.
  12.4 Is the dense kernel integrated? ANSWERED, NO, on measured grounds: the dense trunk stage is 3.66 percent
       of a chunk (brainfile 22.4), so a request-level arm is worth 0.66-1.62 percent of wall, inside the noise
       floor (11.2). Nothing is integrated for W3 and D0 stays a tool-level kernel compare (6.1).
  12.5 Which rounding arms are in scope. ANSWERED: exactly one, the FP16 prompt GEMM, and it is in the core
       (12.13). The dense f16 route at request level is out (12.4) and GPU staging did not land (2.1, W1). So QS2
       holds one arm and QS1 still runs first, because C0 is the reference every later wave needs rather than a
       courtesy to this one. The A/B's breadth is as its plan's G4 asks: same binary, arm unset in B0 (and in
       QS1's base arm) and set in B6 (and in QS2's a1_rate).
  12.6 The rule-55 waiver question. ANSWERED: the operator waived the temp-0 sha gate under rule 72 (2.5), in
       favour of the quality tier, which is why this plan's shape is the template every later rounding arm should
       copy. So the window's record needs no sha column and no sha gate: its replacements are the
       baseline-versus-baseline spread control inside each boot (B0's two 8k legs, DET's pair) plus the WikiText
       instrument. The rule-55 bug itself stays open and this window does not investigate it.
  12.7 The atomics pin. SETTLED, and rev 1 asked it as an open question that is now answered twice over. The
       operator made it DEFAULT ON (2.5, F4), and the code landed: nc_atomics_pin_enabled() in
       hip_compat/cublas_v2.h:16-21 reads STRATA_NC_ATOMICS_PIN, default ON, a literal 0 the only opt-out, with
       call sites at nc_engine.cu:6088 and nc_rocblas_tuning.hpp:343. So the FP16 arm's stated precondition (its
       plan's 5.4) is met by the binary and there is no extra boot to buy.
       What remains is its COST, and that is DET's job: the one boot in the window that sets
       STRATA_NC_ATOMICS_PIN=0, at 8k and 16k against B0. The -0.02 percent figure is a transfer from another
       model and must be re-measured here, not quoted (rule 31).
       Rev 1 also named the switch STRATA_NC_ROCM_ATOMICS, which does not exist anywhere in the tree (W2).
  12.8 The prompt files. DONE BY THE RUNBOOK LANE: build_measured_wave_requests_w3.py has already written all 25
       request files into the evidence directory, stamped and sha-pinned, including the 80k decode prompt cut at
       exact_span_end and the 120k probe prompt. So the pre-window task is a check that the nonce stamps are
       present and distinct, not a build. Nothing is generated inside the clock (W2 lost 12 s to a wrong relative
       path; see 13.3).
  12.9 The monitor baselines. card2_kernel_lines_before and the reset counts come from each boot's PREBOOT file,
       never a hardcoded 104 or 105 (W2's monitor already does this via pb_val with a 104 fallback; W2 measured
       105). Decide now that the W3 default fallback is 105 and that a mismatch between the fallback and the
       preboot value is itself recorded.
  12.10 The level-2 print volume. Corrected volume for this tree (W7): about 1 [nc-trunk] row and up to 28
       [nc-moe] rows per card per chunk, and NO [nc-layer] rows at all, because that prefix does not exist. At 16k
       that is 2 chunks per request, which is fine. Recommendation unchanged: keep every per-layer [nc-moe] row
       whole, for one boot only, because this is the wave's only chance at per-layer attribution.
  12.11 The window id and its evidence directory name. SETTLED BY THE LANES: the evidence directory already
       exists and everything the runbook and the build lane wrote is in it:
       out/nemochonk_window_20261230_w3_prefill_measured_wave/. Use that name and the matching window id
       w3_prefill_measured_wave rather than rev 1's prefill_wave3_bundled_arms, because a second directory would
       split the harness from its own records. The lock's window_id field carries the same string.
  12.12 The 8009 and game state at open, and the Qwen4 announcement text, including the not_doing line: no 8009
       stop or restore, no 8101 benchmark, no other exclusive-card work inside window_end.
  12.13 Whether B6 is in the core at all. ANSWERED: yes. The operator signed D-a off under rule 72 on 2026-12-29
       (2.5), so B6's 19.3 min over two boots is core and the 5 h declaration stands. The atomics pin is no longer
       a boot of its own: it is default ON and DET measures its cost, so the 8.2 min rev 1 budgeted for it is
       already inside DET's 8.6 min and is not added again.
       One thing still to decide before the lock: whether the engine files are COMMITTED, which would let a
       HEAD-plus-clean source gate pass (G2.1). It does not change the binary, and this plan takes no position.

===============================================================
13. HARNESS: WHAT IS REUSED AND THE EDITS IT NEEDED
===============================================================

13.1 Reuse, do not rebuild (rules 30, 62). STATUS AT REV 2: THE COPY IS DONE. The W3 evidence directory already
  holds the harness: the build lane's sixteen scripts (W3_BUILD_NOTES.txt section 8) and the runbook lane's nine
  additions (W3_RUN_ORDER.txt, its companion list), including slice_leg_stats_w3.py with the log_off0 fix, check_leg.sh,
  run_leg_arm.sh, run_engine_free_slot.sh, run_lock_w3.sh, run_build_gates.sh and 50 prebuilt leg request files
  plus the two throwaway requests. So this
  section is now a description of what EXISTS and what one file still needs, not a build order.
  The W3 evidence directory was copied from the W2 window directory and every script keeps its contract:
  run_boot.sh (already reads NC_BIN and records bin_sha256 and bin_commit, which was W2's required edit),
  run_boot_checked.sh, check_boot.sh, run_leg.sh, run_stop.sh, run_gate_monitor.sh, run_scope_snapshot.sh,
  run_state_snapshot.sh, run_gpu_sampler.py, analyze_leg.py, analyze_gpu.py, build_requests.py,
  make_prompt_stamp.py, collect_table.py, compare_greedy.py, and the two that W3 replaces rather than copies:
  slice_stream_stats.py becomes slice_leg_stats_w3.py (the log_off0 fix, 13.3) and build_legs_table_w2.py becomes
  build_legs_table_w3.py (e4, done at R3-2).
  Cadence stays as it is: monitor every 10 s (its own sleep 10), GPU sampler every 0.5 s. Do not "correct"
  either; the record states both.
  DEC RESERVE, added at R3-1 and landed in the harness: check_leg.sh's pre-leg gate now expects reserve 1.0 for
  EVERY boot tag, DEC included. The 0.375 expectation was removed from check_leg.sh, from
  build_legs_table_w3.py's CFG table and from W3_PREBOOT_TEMPLATE.txt, and validate_w3_scripts.sh carries a
  NEGATIVE case: a 0.375 DEC preboot must FAIL the pre-leg gate. That positive/negative pair is the guarantee that
  a boot cannot run below the 512 MiB headroom gate without the window noticing. All of it was re-checked after the
  edit: bash -n on every edited script, py_compile on the table script, and validate_w3_scripts.sh ending in
  selfcheck_result=PASS with all 18 pre-gate expectations met (12 cases that must pass, 6 that must fail, the
  0.375 DEC preboot among the latter).

13.2 The five edits, each one small and each one named here so it is not improvised in the clock. STATUS AT REV
  2: e2, e3 and e5 have landed in the W3 evidence directory (W3_BUILD_NOTES.txt section 8, W3_RUN_ORDER.txt
  companion list); e4 landed at R3-2 (see below) and e1 is the only edit still open.
  e1  run_boot.sh: print the new env in the preboot file, so every boot carries the arms it actually ran: the
      read ring block (ring depth, readers, direct, repack, pipeline), the stats level, the FP16 prompt GEMM
      value, the atomics pin, MOE_PARTIALS, COLD_STAGE_DEPTH and DSA_TILE. NOT the MXFP4 width, the decode stats
      or the staging flag: those are not in the tree (2.1, W1, W11), and a preboot row for a switch that cannot
      be set is a record that lies. W3_PREBOOT_TEMPLATE.txt is the true field inventory.
  e2  check_boot.sh: add the per-arm load-line greps of G2.8 and keep NC_EXPECT_S=0 so the super-chunk gate is
      skipped (its expect_s=0 branch already does exactly that, and W3 never arms a super-chunk).
  e3  slice_leg_stats_w3.py (the successor to slice_stream_stats.py): two parts, both in this one file.
      (a) extract the per-leg log span properly: scrape log_off0 out of the client_start line with a regex
          instead of res.get('log_off0'), which has never worked (13.3, found 2026-12-29). Until this is fixed
          every leg's kind= records are cumulative from boot start. LANDED.
      (b) add ONE extra select-and-write pass for the [nc-trunk], [nc-moe] and [nc-probe] prefixes, writing
          them verbatim into <leg>_stream_stats.txt beside the existing kind= records. No existing branch may
          change, because the legs table's a1_of reader depends on the current shape (timer design 1.3). If (a)
          changes a W2 leg's record count when re-run on the W2 evidence, that is (a) working and it is recorded,
          not hidden. CORRECTED AT REV 2 (W5, W7): the [nc-cpu], [nc-layer] and [nc-decode] prefixes do not exist
          in this binary and must not be requested; a recorder that greps for them finds nothing and may wrongly
          read that as a silent instrument.
  e4  build_legs_table_w3.py: DONE at R3-2. The leg, boot, chunk, S and CFG tables now carry the W3 tags of
      W3_RUN_ORDER.txt section 5 instead of W2's lw2a_8k / lw2b_16k / lw2t_16k rows, and the new columns are appended
      AFTER all 46 of W2's, in this order: slots_moe_gpu0, slots_moe_gpu1, host_only_resident,
      partials_slots_per_layer (the F3 residency figure of R3-1) and leg_kind, so the header goes 46 -> 51 and a W2
      CSV still parses through the same reader. Verified by AST that the first 46 columns are byte-identical to
      build_legs_table_w2.py's. py_compile passes, a dry run emits 33 W3 leg rows and no W2 tag, and the script
      still gates nothing.
  e5  a new on-disk slot script (project path, no heredoc, no comments beyond one line of purpose):
      run_engine_free_slot.sh, which runs P0 and D0 in a fixed order, timestamps each, and writes stdout into the
      window directory. Two engine-free probes do not justify two scripts, and the prebuilt binaries are already
      on disk. LANDED.

13.3 Harness traps this window inherits, each one already recorded
  - run_leg.sh resolves the request path from the REPO ROOT, not the window directory (W2 error c: curl exit 26).
    Always pass an absolute path.
  - A first-request leg is not a baseline (W2 1.4). Every boot opens with its warm-up leg.
  - The prefix-reuse trap: a second identical request does not re-prefill, it forwards the 2-token template tail
    (W2 5.3). Any leg pair meant to be two prefills needs a nonce stamp on both, or a throwaway between them.
  - The template tail behaves as W2 described: with reasoning_effort none the chat template appends the THINK
    pair, so every request is two forward calls and TWO [nc-stream] lines. Matching on "the prompt has 2 tokens,"
    is a super-chunk gate and does not apply here (no super-chunk), but the two-line expectation does.
  - VRAM release lags a stop by seconds. A boot refused on residual VRAM is the gate working: wait 20 s, record
    the MiB, reboot. Do not lower the limit.
  - FOUND TODAY, a real harness bug that W3 must not inherit: slice_stream_stats.py never reads a leg's
    log_off0. result_kv() is line-keyed and log_off0 is not the first "=" on its line (it shares the
    client_start line with rchar0/read_bytes0), so res.get('log_off0') is always empty and start is always 0.
    MEASURED: every W2 <leg>_stream_stats.txt header reads log_off0=0, and lw3b_16k_stream_stats.txt carries
    four kind= records whose first PREFILL is lw3a's 8227-token chunk. So each leg's slice starts at boot start
    and the files ACCUMULATE earlier legs.
    Why the W2 numbers still came out right, and where they would not: log_off1 IS keyed correctly (it sits
    alone on its line), so a slice ends at the leg's own end, and the legs table's a1_of keeps the LAST
    PREFILL of the slice, which is the leg's own. That breaks the moment anyone counts records, sums cold_read
    across a file, or reads the FIRST TAIL (a1_of's tail rule takes the first TAIL in the slice, which belongs
    to the boot's first leg; harmless today only because the value is always 2). Fix in e3(a): parse log_off0
    out of the client_start line by regex, and re-derive nothing historical: W2 files stay as they are, the
    reader is told the span is cumulative.
    STATUS AT REV 2: FIXED. slice_leg_stats_w3.py in the W3 evidence directory is the leg-scoped extractor with
    log_off0 parsed, and check_leg.sh gates each leg on it. The trap is recorded because a reader who reaches for
    W2's slice_stream_stats.py still hits it.
  - CLOSED AT R3-2 (W14): build_legs_table_w3.py carried W2's LEGS and CFG tables (lw2a_8k, lw2b_16k,
    lw2t_16k) and emitted W2 rows. It now carries W3_RUN_ORDER.txt's leg tags for all 33 legs, keeps the original 46
    columns and appends the R3-1 residency columns, so the CSV a W2 reader parses still parses. A dry run emits 33
    rows with no W2 tag left. It still writes only a report table and gates nothing.

===============================================================
14. FAILURE MODES AND FALLBACKS
===============================================================

  mode, with the cause where it matters effect                      handling
  ----------------------------------------------------------------------------------------------------------
  an arm's switch is not in the binary  no boot for that arm        record NOT MEASURED with the reason;
                                                                    the rest of the matrix runs unchanged
  build from a tree the binary does     the binary does not match   G2.1 is the ENGINE-TREE DIGEST, not
  not match (the expected state on a    its sources                 tracked-cleanliness (W15): re-run
  later engine edit)                                               run_build_gates.sh before every boot and
                                                                   compare G2.1_engine_tree_digest with the
                                                                   binary's build-time value. The binary the
                                                                   plan names (9f76a5a2..., built 01:51 from
                                                                   4534d9fe...) MATCHES today; if the digest
                                                                   has moved since, REBUILD first
  the F3 allocation guard fires on the  F3 is NOT MEASURED on this  record the guard's message verbatim (the F3
  two-card shape (not expected: the     shape, not a failure       block of 5.4, W14), do not retry another
  lane answered that it loads, and                                shape inside the window, and F3 goes to a
  chunk 8192 reserve 1.0 is far from                              one-card window as a SEPARATE plan: the
  the guard's threshold)                                          one-card shape moves residency and the layer
                                                                   split, so it is comparable to nothing here
  the F3 residency report reads 0 of   the arm is inert on this    write both boots' numbers as they read
  N slots per MoE layer, or the load    box and the reserve arm    (report line, slots/MoE, host-only) and
  line's slots/MoE do not move          cannot control anything    say so plainly; the reserve boot stays the
                                                                   control either way. Compare against the
                                                                   plan's 5.38 slots per MoE layer
  a boot runs reserve 0.375 or 0.4      it runs under the 512 MiB  not permitted: check_leg.sh expects 1.0 for
                                        headroom gate              every tag and the DEC negative case in
                                                                   validate_w3_scripts.sh proves a 0.375
                                                                   preboot FAILS the pre-leg gate (R3-1)
  --check fails on one device           the dense kernel is broken  D0 records the FAIL; no --compare, no
                                        on that device              timing number, and no request-level arm
  the FP16 arm lands off dot2, because  the leg reads 1.00 and is   B6's own G2: compare the achieved rate
  HHS is mixed and only the 128-wide    taken for "f16 does not     against the HSS row of the same shape;
  tiles carry dot2                      help"                       a leg with no dtype line is NOT
                                                                    MEASURED, never a null
  D-a overflows f16 on Dense w2, K =    inf activations, a wasted   THERE IS NO RANGE PROBE IN THIS
  12288                                 long leg                    BINARY (W8), so the substitutes of 3.7
                                                                    are the gate: the QS2 finiteness scan
                                                                    and the C0 verdict. If finiteness fails,
                                                                    the arm is a FAIL and the fallback is to
                                                                    move Dense w2 into the F32 remainder,
                                                                    never to clamp C
  the quality tool is untracked and     nothing in the window can   7.2: --selftest first, and the four
  changes mid-run                       be cited afterwards         file shas recorded in BUILD_NOTES
                                                                    before QS1
  QS1 costed from the design's 12 min   the window overruns by 18   7.2: 12 cold engine processes plus 12
  instead of from the tool as built     min and drops a real item   head passes, so 26-30 min. The tool runs
                                                                    one process per window per arm, not one
                                                                    per arm
  the tool's --bin left at its default  the C0 floor belongs to     7.2: pass --bin explicitly and record
                                        another binary              it; a floor on the wrong engine is not
                                                                    a floor
  ring on-arm wall improves but bytes   the ring changed which      ring plan t3: the leg is INVALID
  differ by over 0.1 percent            experts were read           regardless of its wall; the check
                                                                    catches the epoch bug, a wrong slot map
                                                                    and a double-counted batch at once
  cold_read_ms collapses on the on arm  that is the DESIGN working, ring plan t1: compare chunk_wall_ms and
                                        not a faster drive          quote reader_read_ms + read_wait_ms;
                                                                    read_share_pct and active_MiBps both
                                                                    invert and must not be quoted
  a level-2 or level-3 leg is quoted    a wrong tok/s, from the     only level-1 legs produce tok/s numbers
  for speed                             drain                       (11.3)
  (G=32 spills, G=16 partial-equality   OUT OF SCOPE AT REV 2      no handling needed: the width arm has no
  FAIL rows of rev 1)                                              switch in this tree (W1). Both stay
                                                                   listed in the wider plan for the wave
                                                                   that lands G=16
  F3's partial equality fails (max abs  the deterministic table    stop the arm, record the max abs diff,
  diff != 0) against the reserve boot    is wrong                  and claim no determinism result. This is
                                                                    F3's own gate, not a speed number
  the dense tool's --check is not run   no evidence the kernel     run --check on BOTH devices before any
  first                                 works                       --compare; a --compare without both
                                                                    PASSes is not a result
  C0 shows a floor higher than a bar    the bar cannot be met       the substitution rule of 7.3, T' =
                                                                    max(T, 3 N0), with the verdict
                                                                    INCONCLUSIVE, never PASS
  a quality process overlaps a timing   every leg in that boot is   separate slots (7.2); the boot is
  boot                                  perturbed                   discarded, not analysed
  a boot refused on residual VRAM       one lost boot, 20 s         wait, record the MiB, reboot (W2 8.1)
  any gate breach: resets, card2 kernel the window stops            stop path 3.5, evidence kept, lock
  lines, VmSwap, oom_kill, device lost                              released with the numbers; a device
                                                                    lost is a REBOOT, not a retry
  the whole window                      fallback                    W2's 9156b120 and the control 558f2c9b
                                                                    stay on disk; nothing here changes a
                                                                    default, so rollback is "boot the old
                                                                    binary"
  the regime run does not fit the clock one item NOT RUN            recorded with the remaining clock and
                                                                    scheduled as its own window

===============================================================
15. RISKS SPECIFIC TO A BUNDLED WINDOW
===============================================================

  risk                                  why it is real here           mitigation
  ----------------------------------------------------------------------------------------------------------
  arms contaminate each other across    residency, arena cap and page one class per comparison; EVERY A/B here
  boots                                 cache all move with a boot    is two boots of the same class (W6), so
                                                                      each arm boot opens with its own warm-up
                                                                      leg and the gate reads bytes, not wall
  too many variables in one boot        a bundled window invites it   one arm per boot. No boot in this
                                                                      matrix carries two arms, because no
                                                                      switch here is request-time
  the tree keeps moving under the       other lanes were editing     2.2 G2.3 and W15: rebuild only after
  binary                                engine/ during the build      every lane settles, then re-run
                                                                      run_build_gates.sh and compare the engine
                                                                      digest before the first boot
  the clock runs out before the regime  the operator's headline       the 110 min cutoff of 9.3, fixed in
                                        number is missing             advance
  a half-finished implementation lands  the boot measures an inert    2.1: no switch in strings, no boot; a
  and is booted anyway                  arm                           missing load line refuses the boot
  quality work eats the timing window   30 min of QS1 plus 20 min of  QS1 is first and non-negotiable, QS2
                                        per arm in a 300 min window   is optional; never between legs
                                                                      (quality design 9)
  an 8k or 16k leg read as a size       8k and 16k differ by          11.3 and W2 1.4: never read 8k
  effect                                residency, not by size        against 16k as a prompt-size effect
  prod 8009 disturbed                   every agent lane dies with it lock, announce, a real completion
                                                                      before and after, never restart it
                                                                      from here
  the box's own spread dominates the    W1 measured 1.27x within one  every boot carries two sizes and one
  effect                                boot, and the FP16 arm's band repeat; a delta inside the spread is
                                        is 3-6 percent                a measured null, written as one
  B6's wall and QS2's verdict come      a PASS on the control read as 7.4 and the QS2 block of 5.4: D-a is timed AND
  from different variants               a PASS on the arm             graded (a1_rate); D-b2 is the control
                                                                      (a1). Name which variant produced each
                                                                      number, in the same sentence
  F3 refuses after all, against the     one wasted boot, about       a refusal is recorded verbatim as NOT
  determinism lane's written answer     90 s                         MEASURED and the window moves on; no
                                                                     other shape is retried here (W14)
  someone re-adds a chunk-refusal     a claim the code does not    nothing in this window depends on such a
  claim from an older reading of the    support                     claim: there is no 512 MiB post-load gate
  determinism journal                                               in the tree and a MiB gate cannot separate
                                                                     the chunks (the greedy pool always leaves
                                                                     under one 44.6 MiB slot-set). The
                                                                     allocation guard at nc_engine.cu:6545-6557
                                                                     is the only refusal and it guards the
                                                                     allocation (R3-1)

===============================================================
16. EVIDENCE FILES
===============================================================

  per boot    <boot>_preboot.txt (every env var in full, bin sha, bin commit, MemAvailable, both cards' VRAM,
              card2 kernel lines, reset counts), _boot.log, _boot.status, _check_boot.txt (the G2.8 greps),
              _vram_experts.txt, _monitor.txt, _scope.txt (memory.max/min/swap.max/peak/swap.current, oom_kill,
              VmHWM), _engine.log, _stop_output.txt
  per leg     <leg>_request.json, _result.txt, _stream.txt, _gpu.csv, _sampler_stdout.txt, _curl_err.txt,
              _stream_stats.txt (written leg-scoped by slice_leg_stats_w3.py: the [nc-stream] rows plus
              [nc-trunk] and [nc-moe] verbatim), _engine_slice.log, _summary.json, _leg_gate.txt,
              _content_sha.txt where compare_greedy ran
  engine-free _disk_scaling_stdout.txt, _repack_stdout.txt, _dense_check_dev0.txt, _dense_check_dev1.txt,
              _dense_compare_dev0.txt, _dense_compare_dev1.txt, _dense_guard_dev0.txt, _dense_chain_dev0.txt
  f16 arm     the arming line naming the dtype actually taken, the "scratch undersized" scan (must be empty on
              every chunk), and the QS2 finiteness scan. THERE IS NO range-probe line in this binary (W8): rev 1
              asked for "max |C| and the count past 65504" and no such print exists, so the evidence file must
              not be described as carrying one
  preboot     the three files of W3_PREBOOT_TEMPLATE.txt, and they are the boot's identity: <boot>_preboot.txt
              (run_boot.sh), <boot>_launcher_preflight.txt and <boot>_boot_state.txt (preboot_extra_w3.sh). A boot
              whose three disagree about the binary sha or the host total is not booted into a leg
  quality     the tool's own work directory, default out/qgate_w3: manifest.json with the corpus sha and the 6
              per-window ids shas, one record JSON per (arm, window), one final_norm.bin per (arm, window) at
              4096 x 3072 x 4 B = 48.0 MiB, the --compare verdict file, and the C0 floor N0. Its gate table keeps
              PASS / FAIL / INCONCLUSIVE / NOT MEASURED in separate columns, and every verdict names the bar it
              was judged on and whether that bar was substituted by max(bar, 3 N0) (7.3)
  window      window_summary.txt, legs_table.csv (W2's 46 columns unchanged, plus five appended after them:
              slots_moe_gpu0, slots_moe_gpu1, host_only_resident, partials_slots_per_layer (R3-1) and leg_kind, 51
              in all), lock_before.txt,
              lock_at_open.txt, lock_at_close.txt, preflight.txt, post_stop.txt, BUILD_NOTES.txt (G2.1-G2.8 with
              their logs, plus the quality tool's file shas), sha_proof/ (the 9f76a5a2 proof copy), regime/ (the tool's own
              JSON per cycle)

===============================================================
17. OPEN QUESTIONS FOR THE OPERATOR AND THE ORACLE
===============================================================

  O1  Ring depth R for the window: 6 (the runbook's choice and this plan's, +63.75 MiB pinned) or 4 (zero ledger
      movement)? R=4 is the right answer if the operator wants the first read-path window to prove the pipeline
      without touching the memory plan, at the cost of a different class-22 load line (12.1). STILL OPEN.
  O2  WITHDRAWN AT REV 2. The atomics pin is no longer a question: the operator made it default ON (2.5, F4) and
      the code landed in hip_compat. DET measures its cost, so no extra boot is bought for it.
  O3  Does the regime run belong in this window at all, given it needs ctx 393216 and 85 min, or is it its own
      short window with the bundle's result as its configuration? The plan puts it last among the conditionals
      with a cutoff; the operator may prefer it first, or absent.
  O4  WITHDRAWN AT REV 2 (W1): there is no width switch in the tree, so neither G=16 nor G=32 can be wanted
      here. The question moves to the wave that lands STRATA_NC_MXFP4_GROUP_TOKENS.
  O5  For the dense kernel, is a tool-level result enough for this wave, or is request-level integration wanted
      now? Request level needs an operator sign-off under rule 72 because f16 operands round. THIS PLAN'S ANSWER
      IS TOOL LEVEL ONLY, on a measured basis: the dense trunk stage is 3.66 percent of the chunk (brainfile 22.4),
      so a request-level arm is worth 0.66-1.62 percent of wall, inside the noise floor, and brainfile 22.4's own
      rule is "do not port the dense GEMM". STILL OPEN only as an operator preference, and the plan recommends
      against it.
  O6  Should the level-2 per-layer print be trimmed to worst-five-plus-total for the second and later chunks,
      or kept whole for the one timer boot? Recommendation: whole, once, because this is the wave's only chance
      at per-layer attribution. Unchanged, and now cheaper than rev 1 thought: there are no [nc-layer] rows to
      print at all (W7).
  O7  If GPU staging lands in time, does it get its own window (its plan asks for 5-6 days including a window and
      a quality gate) or does it take a slot here and push the regime out? ANSWERED BY ABSENCE: the switch is not
      in the tree, so nothing lands in this window and Q5 is NOT MEASURED. Its own window, as rev 1 said.
  O8  Is QS1 really first (9.1), at the price of the headline prefill number arriving 30 min later? The plan
      says yes because C0 is the only gate a rounding arm can pass, and because the 12 cold dumps leave every
      timing leg on a settled page cache. STILL OPEN as an operator preference; the runbook adopts QS1 first too.
  O9  ANSWERED AT REV 2. Both of FP16 prompt GEMM's prerequisites were decided by the operator on 2026-12-29
      (brainfile 22.11): the sign-off COVERS D-a, including the extra 2^-11 narrowing of C, under rule 72 with
      WikiText PPL and KLD as the replacement gate; and Dense w2 (K = 12288) is INCLUDED rather than excluded,
      with the range gate it wanted replaced by the substitutes of W8 because no 65504 print exists. B6 may boot.
  O10 The pin, restated as a fact rather than a choice: it is default ON in this binary and the arm's stated
      precondition is therefore met with no caveat to attach. What rev 1 called "the consequence of skipping the
      pin" no longer applies, because the window does not skip it: only DET turns it off, and only to measure its
      cost. B6's numbers still carry the W1 1.27x within-boot spread beside them, as every number in this window
      does.

===============================================================
18. WHAT THIS PLAN DOES NOT DO
===============================================================

  - It does not open a window, take the lock, build, boot or touch the GPU. Nothing here was run by this lane.
    The window go of 2.5 authorizes the window; it does not perform any of these, and the gates still gate.
  - It does not change the regime, the sampling settings, the chunk file, the context goal, the port, or any
    engine default. Every arm it measures is opt-in and default-off in the tree, WITH ONE STATED EXCEPTION THAT
    IS THE OPERATOR'S, NOT THIS PLAN'S: F1 (STRATA_NC_DSA_ORDERED_TOPK), F4 (STRATA_NC_ATOMICS_PIN) and the CPU
    static tiles are default ON in this build by operator decision (2.5), so the "baseline" every leg compares
    against already carries them, and DET is the boot that measures what they cost.
  - It does not reopen the super-chunk, the rocBLAS table's request-level worth, the 300 MiB reserve rung, the
    cross-card pipeline, promotion policy, MTP or the decode levers D1-D5. Those are other waves.
  - It does not claim any speed number. Every figure in section 11 is labelled MEASURED-anchor, DERIVED, ISA or
    EST with its source, and the EST rows say which measurement would convert them.
  - It does not accept any arm on a token sha, and it makes no sha-quality claim anywhere. The C0 floor is a
    quality floor, not a determinism proof.
  - It does not switch any arm ON by default and it does not switch any default OFF. The FP16 prompt GEMM route
    and the read ring are opt-in and default-off, and the record is the same binary with each one toggled. The
    three default-ON determinism switches stay ON in every leg except DET, which is their measured opt-out. The
    MXFP4 width and the staging flag do not exist to switch (2.1).
  - It does not promote anything. Every engine default and the prod configuration are left untouched; the
    operator decides every promotion (AGENTS.md: the agent promotes nothing).

===============================================================
19. LINE-AND-FILE CHECK LIST FOR THE WINDOW OWNER, BEFORE THE LOCK
===============================================================

  [ ] the quality tool passes --selftest offline, and its four files are committed or their shas recorded (7.2)
  [ ] out/qgate_w3/manifest.json is present and its corpus sha is still bbf94c53... (already true 2026-12-29 20:17)
  [ ] the arm switches exist and strings shows every flag and env name, on the REBUILT binary (G2.5): the live
      set of 2.1, and NOT STRATA_NC_ROCM_ATOMICS, which is not a name in this tree (W2); the real one is
      STRATA_NC_ATOMICS_PIN and it is default ON
  [ ] HEAD recorded and the ENGINE-TREE DIGEST recorded and equal to the binary's build-time value (G2.1, G2.2,
      W15). The tracked tree is EXPECTED to be dirty; that is not the gate
  [ ] the tree has stopped moving and the binary was REBUILT after the last engine edit (2.2 G2.3, W15); the
      binary now on disk is 9f76a5a2... (build 4, 01:51, from tree digest 4534d9fe...), which is FINAL for the
      sources as they stood at 01:31. Re-check the digest before the boot: a later edit makes it stale again
  [ ] configure line with the gcc-15 pin and -isystem, HIP line in the log (2.2)
  [ ] sha proof copy present at <evidence>/sha_proof/strata-nemochonk-20261230-w3 and equal to the booted path,
      ldd under the production library path (G2.4, G2.6). Both were true at 02:10
  [ ] nc_unit_test built and run, result verbatim including an abort (G2.7)
  [ ] the determinism lane's written answer is on file (it says the two-card shape LOADS), and the F3 legs are
      the live arms of the F3 block of 5.4. Its F3-3 final shape is what the plan quotes: allocation guard before
      the table (nc_engine.cu:6545-6557) and residency reported per card (:7531-7545), no post-load MiB gate and no
      chunk-refusal claim (W14, R3-1). Re-read the journal at lock time in case it has moved again
  [ ] build_legs_table_w3.py carries the W3 leg names and not W2's (DONE at R3-2; re-check with a dry run:
      NC_LEGS_TABLE_OUT=<scratch csv> python3 build_legs_table_w3.py, then confirm 33 rows and no lw2a_8k /
      lw2b_16k / lw2t_16k)
  [ ] no boot runs reserve 0.375: check_leg.sh expects 1.0 for every tag, DEC included, and validate_w3_scripts.sh's
      negative case proves a 0.375 DEC preboot FAILS the gate (R3-1)
  [ ] nc_dense_gfx906 exists, is 130.3 KB, and its ldd still resolves the xnack rocBLAS and 6.1.0 amdhip64 (6.1)
  [ ] demand-zero: both cards at 10 MiB, no /dev/kfd holder, 8010 free, 8009 with a real completion (2.3, 2.4)
  [ ] game closed and recorded; no local Swift turn in flight (2.3, 2.4)
  [ ] Qwen4 lane answered with window_id and window_end; lock written with owner, sha(s), port, not_doing
  [ ] prompts regenerated, stamped and sha-pinned (12.8); the runbook lane already wrote all 50 leg requests
      with build_measured_wave_requests_w3.py, so this is a check, not a build
  [ ] the harness edits are in (13.2): already landed as the build lane's sixteen scripts and the runbook lane's
      nine; slice_leg_stats_w3.py carries the log_off0 fix
  [ ] run_quality_slot.sh passes --selftest 15/15 and its --bin points at the REBUILT W3 binary, not the tool's
      20261228 default (7.2)
  [ ] window_end = created + 5 h, and the cutoffs of 9.3 copied into the lock's purpose line

===============================================================
20. WHAT REV 2 CHANGED, IN ONE PLACE
===============================================================

  For a reader who has rev 1: the five things that move a boot, followed by the record-keeping ones.
    1  The engine now HAS the arms (W1). The read ring, the timer levels, MOE_PROBE, DSA_PROBE, the FP16 prompt
       GEMM, the atomics pin, the ordered DSA selection, the CPU static tiles, MOE_PARTIALS, COLD_STAGE_DEPTH,
       DSA_TILE and the decode flags all exist in the working tree. Only three arms are absent, and each is
       recorded NOT MEASURED with its reason: MXFP4 width, GPU staging, the decode timer.
    2  Two switches are load-time and their blocks become two boots each (W6, and B1 for the same reason). B2 is
       two class-22 boots; B6 is two class-20 boots with B0 as the control.
    3  Two gates the draft asked for cannot be read and are REPLACED, not waived: level-1 byte identity (W5) and
       the FP16 65504 range probe (W8). Two measurement sets the draft asked for do not exist and are dropped:
       the width boot (W1) and the decode-phase boot (W11), the latter replaced by DEC.
    4  The operator's decisions are in the matrix (W3): F1, F4 and the CPU tiles default ON with DET as their
       opt-out; F3 opt-in with all three values; D-a signed off under rule 72 with D-b2 as the numeric control;
       F2 parked; the window go granted.
    5  The window is 5 h with the runbook's measured costs: core 2 h 52, core plus QS2 and REG 4 h 47, and
       3 h 12 / 5 h 07 if both F3 boots load instead of refusing (9.3).
  Closed by this pass, R3-1 and R3-2: the determinism lane's written answer is in (the two-card shape LOADS, see
  the F3 block of 5.4 and W14), the headroom-versus-residency correction is written into the plan with the
  slots-per-MoE-layer arithmetic, the chunk-16384 refusal claim is WITHDRAWN PERMANENTLY on Oracle's final shape
  of F3-3 (no post-load MiB gate; allocation guard only at nc_engine.cu:6545-6557), the DEC boot runs reserve 1.0
  instead of the below-gate 0.375, and build_legs_table_w3.py carries the W3 leg tags instead of W2's.
  Record keeping: the quality tool's counts are current (W10), the dense binary figures are current (W9), every
  engine cite is a working-tree line (W13), the status line says REV 2 with the go (W12), QS2 grades D-a as
  a1_rate and D-b2 as a1 (W4), and the source gate is the engine-tree digest because the engine files are
  uncommitted (W15). The build identity is current as of 02:10: binary 9f76a5a2... (build 4, 01:51), tree digest
  4534d9fe... matching it, unit test 06b81a7a..., dense driver f0f5a7cc...; nothing in this plan quotes a
  superseded sha as operative.

  Still open for the window owner, all named where they are decided: O1 (ring depth 6 or 4), O3 (regime in this
  window or its own), O5 (dense request level: recommend against), O8 (QS1 first), the commit-or-not decision on
  the engine files (G2.1). The F3 fit-test question is CLOSED, not open: Oracle's final shape of F3-3 says there is
  no post-load MiB gate and no chunk-refusal claim to make, so the plan claims none (R3-1).
