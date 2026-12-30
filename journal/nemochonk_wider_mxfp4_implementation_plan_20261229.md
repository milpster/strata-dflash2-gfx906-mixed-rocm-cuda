NemoChonk wider MXFP4 expert groups: implementation plan
Revision 1 written 2026-12-29, revision 4 (this) 2026-12-30. Repository /mnt/srcds/land-nemochonk/merge,
branch nemochonk-merge, HEAD 84d8e9b0f7
(engine at 34dfc82cf1 for nc_engine.cu, ff3d55a9a6 for nc_kernels.cu). Revision 1 of this file cited
066c703b8f and 8c93e80d98, which are not ancestors of this HEAD; 84d8e9b0f7 and 34dfc82cf1 carry the same
engine content (same subject, same timestamp), so every cite below holds. Revision 2, after Oracle review of
revision 1: the Oracle's seven rulings are in section 13 and each one is marked where it landed.
Revision 3 applies a second review's five defects R1-R5 in place; 0.5 is their index. Revision 4 (this one)
applies the Oracle's verdict on revision 3: step 1 APPROVED, with one defect N3 in this file - 5.2.1 claimed a
SAME-BOOT A/B pair through STRATA_NC_MXFP4_FIXED_TRIP when nothing in the binary sets the environment between
requests, so the pair is two boots and is now written that way (5.2.1). The Oracle also supplied the landed
shape, which is recorded in 5.2 rather than argued with: the reader is nc_mxfp4_fixed_trip_from_env(), literal
'1' only, resolved once per forward in nc_engine.cu's forward path onto an Impl member, passed to four call
sites; the fixed kernels carry a SINGLE masked body with '#pragma unroll 2' (w1 45 vgpr / 0 spill, w2 45 / 0,
against the defaults' 50 and 52 / 0, and 1302 / 1258 instructions unchanged for the defaults). R2 is therefore
satisfied by the code, and what that leaves as owed is a test, not a kernel: nc_unit_test.cpp:1374 still calls
nc_mxfp4_w1_act_grouped with nine arguments, so the defaulted tenth keeps fixed_trip false and no test
exercises the new body at all (8.4). Lane ses_d3c007834ffeI0bDsyMEyhOgN5 owns that code. Nothing of this plan,
and nothing of that lane, is in HEAD.
Source design: journal/nemochonk_wider_mxfp4_expert_groups_design_20261229.md rev 4 (Oracle APPROVED).
Read-only lane: no engine edit, no build, no boot, no GPU, no prod call. This file is the only write.

Every line number below is at HEAD 84d8e9b0f7 unless it says otherwise. Section 0 is new and must be read
before any cite is used: the working tree carries another lane's uncommitted kernel work, so every number in
the kernel files moves at application time. The facts this plan turns on are the compiled VGPR counts of the
two grouped kernels (measured, stable across two rebuilds) and the instruction mix of their token loop (counted,
but the count is not reducible to one per-token number, see 2.3). Section 2 is the correction; section 3 is the
revised order of work.

0. PROVENANCE OF EVERY CITE, AND WHY THEY WILL MOVE

0.1 The object measured. out/window_binaries_20261229_superchunk/standalone_gfx906_build was configured with
  CMAKE_HOME_DIRECTORY and strata_nemochonk_SOURCE_DIR both under this repository, so its object is a build of
  this tree's sources, not of another checkout. Timestamps, all 2026-12-29: nc_engine.cu.o 14:21:38, the
  executable 14:21:39, build.log 14:21:39 (BUILD_EXIT=0, WALL_S=62), so the server half of that build is a
  HEAD build of 34dfc82cf1. nc_kernels.cu.o does NOT share those timestamps: it was 23:10:36 when this review
  started and the other lane rebuilt it to 23:35:34 while the review ran, each time from a source file older
  than the object (22:48, then 23:35). Both rebuilds report the same three kernels at the same vgpr counts, so
  the numbers in 0.3 (d) are stable, but the object is a HEAD kernel plus that lane's edits, never "unchanged
  source".
  Revision 1 of this file said "built 18:17, source mtime 02:16". Neither holds: nothing in that directory
  carries an 18:17 stamp, and the source mtime has never been 02:16. 2.1's recipe is right, its provenance
  sentence was not.

0.2 The working tree is not clean. At the revision-3 snapshot (2026-12-30 00:20, HEAD 84d8e9b0f7)
  engine/src/nemochonk/nc_kernels.cu carries +271/-20 uncommitted lines, nc_engine.cu +1093/-74 and
  nc_kernels.cuh +19/-3 (git diff --numstat), from the parallel determinism and partials lane plus the phase
  timer, the decode D2 edits and the cold stage depth. Revision 2 quoted +134/-16 and +867/-44, which were true
  when it was written and are not true now; re-read numstat, never carry a count over. The work:
  a new float* partials argument on k_mxfp4_w2_accum_grouped and on nc_mxfp4_experts_gpu_batched,
  nc_moe_gather_partials, the DSA ordered-topk path, and moe_partials_on throughout the plan builder. Not one
  of that is in HEAD. Consequences the implementer must respect:
  (a) every kernel-file cite below moves by +88 lines inside k_mxfp4_w1_act_grouped and
      k_mxfp4_w2_accum_grouped (they gained the trailing parameter and the epilogue branch), and by +91 at
      nc_mxfp4_experts_gpu_grouped; in nc_engine.cu the plan builder moves by +354, the cold executor by
      +217..+438 and the load path by +651. Section 0.3 holds the table.
  (b) k_mxfp4_w2_accum_grouped's epilogue at HEAD ends in atomicAdd(:4181); in the working tree it ends in a
      partials store or an atomicAdd (revision 2 cited :4270-4272, which never held it; the store is the
      'if (partials) partials[' line, and grep finds it in five kernels now).
      5's w2 tail clamp must be written against whichever one is
      there at application time, and the partials form is the one that makes 8.2's gate directly observable
      (0.3 (d)).
  (c) The other lane owns those edits. Do not rebase this plan onto HEAD numbers and do not touch that file
      without agreeing the order with its owner (rule 4).

0.3 HEAD cite -> working-tree cite. This is a DATED SNAPSHOT, not a table to trust later. Rerun
  out/nemochonk_wide_plan_check_20261229/cite_drift.py (a hunk replay of diff -U0) before using any row, and
  re-read git diff --numstat. Revision 2's table was wrong in every row (100 -> 161/200 when the truth was
  196/235; 3984 -> 4508 when it was already 4719), so the rule is that this table is a timestamp, not a fact.
  The rate is the point: between 00:16 and 00:25 the other lane added 97 lines to nc_engine.cu and moved every
  row below by up to 56; by 00:49 the kernel column had moved by as much as +222 (4678 -> 5124) and the engine
  column by up to +19 on the ones this plan cites.

  Snapshot: 2026-12-30 00:49, HEAD 84d8e9b0f7, numstat nc_engine.cu +1210/-75, nc_kernels.cu +511/-25. The
  table below is that run of cite_drift.py, row for row, and it is the THIRD reading of the same table in
  under an hour: at 00:25 it was +1190/-74 and +271/-20, at 00:36 +1208/-75 and +430/-28, at 00:41 the kernels
  were +511/-25 again while the engine stayed put. Two lanes are writing both files continuously, so this
  column is a reading, never a reference; the grep anchors at the end of this subsection are what to use, and
  the numbers are here only so a reader can see how fast they move.

  | HEAD (nc_kernels.cu) | at 00:49 | HEAD (nc_engine.cu) | at 00:49 |
  |---|---|---|---|
  | 4008 k_mxfp4_w1_act_grouped | 4229 | 42 nc_tc_ok | 42 |
  | 4019-4021 clamp, 4023 s_toks, 4024 fill | 4240-4242, 4244, 4245 | 57 env helper | 57 |
  | 4032 acc[8] | 4253 | 100 NcStreamStats, 118 begin() | 196, 235 |
  | 4073-4083 token loop | 4294-4302 | 2427 sc_tokens | 2719 |
  | 4086-4097 epilogue | 4307-4315 | 2449-2460 [nc-stream] | 2741-2752 |
  | 4100 k_mxfp4_w2_accum_grouped | 4321 | 3269-3273 max_gpu_g | 3838-3845 |
  | 4112-4113 w2 clamp | 4334-4335 | 3278 gcap | 3850 |
  | 4120 acc[8] | 4342 | 3307-3312 use_pcie_cold | 3879-3885 |
  | 4160-4171 w2 token loop | 4382-4391 | 3315-3329 emitter split | 3888-3902 |
  | 4174-4183 w2 epilogue | 4396-4403 | 3358-3360 cold_pcie fill | 3939-3941 |
  | 4678 nc_mxfp4_experts_gpu_grouped | 5124 | 3435 hard guard | 4026 |
  | 4686 HIP use_tc=false | 5132 | 3537 peer launch | 4190 |
  | 4701-4709 both launches | 5148-5160 | 3628-3629 super-chunk route | 4281-4282 |
  | 4925-4931 the grouped pair now | 5148-5167 | 3685-3690 cold plan (sc) | 4338-4343 |
  | | | 3891 chunk-major | 4550 |
  | | | 3902-3909 cold executor | 4561-4568 |
  | | | 3984 cold launch | 4723 |
  | | | 6058 / 6116-6128 stage gates | 7004 / 7062-7074 |

0.3.1 The rows this revision turns on and their status:
  - 42 nc_tc_ok and 57 the env reader sit ABOVE every hunk, so those two numbers have not moved all day.
  - engine/include/strata/nemochonk/nc_grouped_tokens.hpp is unmodified in the working tree (verified), so
    7.1's 17-18 / 28-32 hold exactly.
  - the level-2 MoE stage timer R4 reuses is measured, not quoted, at 00:36: NcMoeStageRecord :184,
    NcStreamStats :196 with begin() :235, and the rest in the regions the grep below finds.
  - the two cold_grp sites R5 named are at :4338 (super-chunk) and :4567 (chunk-major executor) at 00:49, not
    at 4150-4152 / 4379-4381 as revision 2 had them, and the cold launch is at :4723, not :4508. All three moved
    again between 00:36 and 00:49; grep 'cold_grp' and 'nc_mxfp4_experts_gpu_grouped' instead of citing them.
  - the step-1 lane's gate is nc_mxfp4_fixed_trip (nc_kernels.cu, grep STRATA_NC_MXFP4_FIXED_TRIP) with its
    two launch sites, and its two fixed kernels are k_mxfp4_w1_act_grouped_fixed and
    k_mxfp4_w2_accum_grouped_fixed. It is not in HEAD, and nothing of this plan is.
  Because every one of those moved within the hour, section 4 and section 5 cite them by grep anchor as well as
  by number.
  The citation forms that survive the drift are:
    grep -n 'moe_stage_begin()\|moe_stage_end(moe_slot)\|\[nc-moe\] kind=' engine/src/nemochonk/nc_engine.cu
    grep -n 'STRATA_NC_STREAM_STATS\|nc_stream_stats_level' engine/src/nemochonk/nc_engine.cu
    grep -n 'cold_grp\|nc_plan_mxfp4_grouped(' engine/src/nemochonk/nc_engine.cu
    grep -n 'STRATA_NC_MXFP4_FIXED_TRIP\|k_mxfp4_w._act_grouped\|k_mxfp4_w2_accum_grouped' engine/src/nemochonk/nc_kernels.cu

  (d) Two facts about the object, measured with llvm-readelf on its .hip_fatbin, that decide later claims:
      k_mxfp4_w1_act_grouped has vgpr_count 50, vgpr_spill 0, LDS 32 B; k_mxfp4_w2_accum_grouped 52, 0, 0 B;
      k_mxfp4_w1_act_batched 39, 0, 0 B. The object contains exactly one instantiation of each grouped kernel
      and no k_moe_gather_partials, so it is not a build of the working tree either: it is HEAD's kernel plus
      the lane's earlier edits. That mismatch is harmless for 2.2 (the two numbers agree with revision 1's
      reading of the same object) and for 2.3, which counts the HEAD token loop, but it must not be described
      as "unchanged source".

0.4 Where each Oracle defect was fixed (revision 2 index, for review only):

  | defect | was | now |
  |---|---|---|
  | D1 parity test unreachable on HIP | 8.3 claimed the cloned 8-vs-64 template "already runs the non-TC path" | 8.3: :1713-1716 returns before the body on any HIP build, and :1717-1721 fires a second time on gfx906 (bf16_tc is cleared for gfx9xx in nc_arch_policy.cuh:52-54). Clone must drop both guards or be a new non-TC-only test |
  | D2 tail init race and barrier deadlock | 5 told the implementer to write s_toks[m] = s_toks[0] before the barrier | 5: never initialise the tail; clamp the id INDEX with a select in the masked body, no second barrier, and s_toks can be dropped from w1 entirely |
  | D3 cold paths called dead on this box | 7.2 said :3685-3690 and :3906-3909 cannot run and are dead code here | 7.2 rewritten: use_pcie_cold is false on HIP, but host_budget_stage (:6116-6128) forces the stage, plan.cold_pcie fills :3358-3360, and the executor launches at :3984. Measured live: cold_read_ms 23.2 s of a 92.3 s chunk |
  | D3b flag has no effect at two call sites | 7.1 changed only :3271-3273 | 7.1: :3906-3908 and :3685-3687 call nc_plan_mxfp4_grouped directly and keep the default 8; add the call site in the same commit and test it |
  | D4 G=64 tested but not reachable | 2.2 table row, wide_f_16k_g64 leg, and a §9 row assumed 64 | 2.2 (b) and 7.1: flag {8,16,32}, GMAX 32, 64 out of scope (P4). wide_f_16k_g64 replaced by wide_c_8k_g16 then wide_c2_8k_g32 |
  | D5a 33-token gate case impossible | 8.2 (c) asked for grp.count 33 with GMAX 32 | 8.2 (c): kernel set is {9,16,17,31,32}; the 33 case moves to the EMITTER (32 + 1 split at :3315-3329) where "every token appears" is actually decidable |
  | D5b s*wt not observable | 8.2 (a) promised max abs diff 0 on s*wt | 8.2 (a1): at HEAD s*wt goes straight into atomicAdd (:4181); use one group per expert on a zeroed buffer with the working tree's partials pointer (:4270-4272), which the other lane is adding anyway |
  | cites stale | header 066c703b8f / 8c93e80d98, 2.1 "18:17, 02:16" | header 84d8e9b0f7 / 34dfc82cf1 / ff3d55a9a6; 0.1 gives the real timestamps; 0.2-0.3 give the working-tree drift table |
  | "needs no new parameter" | 4 said it needs none, then added one | 4 states it needs exactly one defaulted parameter, and that the other lane is adding one to the same function |
  | "62 per 8-weight unit" / 1.9x | 2.3 asserted both | 2.3 withdraws both (no derivation; the region was never defined); 2.4 rebuilds the table from a decode D that the object supports, and 1.91x -> 2.07x total, 1.9x -> 2.16x per token, with A3 at 2.00x separate from the 4.31x bundle |

0.5 Where each revision-3 defect R1-R5 was fixed, and where the Oracle's N3 and the landed shape of step 1
  are recorded. R5 is the only one about this file's own citations; R1-R3 change what gets written to the
  kernel or measured, so an implementer must read them before touching code or firing a leg.

  | defect | was (revision 2) | now (revision 3) |
  |---|---|---|
  | R1 the legs need toggles that did not exist | 3 and 11 asked for same-boot A/B pairs, while 5 said "at G=8, no flag needed" and step 2 had no switch either | 5.2 records the gate the step-1 lane wrote (STRATA_NC_MXFP4_FIXED_TRIP, opt-in, literal '1' only); 6.1 adds the step-2 gate (STRATA_NC_MXFP4_F32_ACT); 3's flag table lists all three with their polarities. WHAT R1 THEN GOT WRONG, corrected in revision 4: a toggle existing is not a pair being possible (N3, next row) |
  | N3 the same-boot pair was not reachable at all (Oracle, revision 3) | 5.2.1 claimed a per-forward read of the env was enough for two legs in one boot to take different kernels | 5.2.1 REWRITTEN: nothing on the serving path rewrites the environment between requests (no setenv outside a GPU policy helper and two tests, no request-level key), so every pair is TWO BOOTS. 5.2.2 generalises it to all three flags; 11.1 gives the three-boot control/treatment/control shape and the exports that go before run_boot.sh; 11's leg table is one boot per row; 10 carries the risk |
  | R2 the fast/slow split was unreachable and left partial groups on the slow path | 5 branched on 'grp.count == GMAX' and kept today's loop verbatim as the slow body, which would have run the predicate chain for every partial group | 5: ONE fixed-trip body, taken by EVERY group, because cnt is uniform per CTA and the store mask is what handles the tail; no dispatch, no slow body. 1.1 and the cost table's 2.07x premise follow from that, and R3 explains why the fast body is entered at 8 for step 1. THE LANE SHIPPED THE SAME MISTAKE ONCE (an 'if (cnt == 8)' wrapper) AND THEN REMOVED IT: the tree now has a single '#pragma unroll 2' masked body in both fixed kernels, no dispatch anywhere, and 5.2 withdraws revision 3's claim to the contrary. What is owed instead is a test that invokes the body at all (8.4) |
  | R3 step 1 was written at GMAX=32 | 5 said acc[GMAX], s_toks[GMAX] and a clamp to nc_mxfp4_grouped_tokens_non_tc_max(32) in step 1, while 3, 7.1 and 12 kept step 1 at G=8 | 5 REWRITTEN: step 1 changes control flow only and stays at width 8 (acc[8], no s_toks, no new max constant). The width, the arrays and the max constant move in step 3 alone, behind the flag, and 12's effort rows say so |
  | R4 step 0 added a second MoE timer and contradicted its own file list | 4 added ev_moe_a/ev_moe_b, an NcMoeExpertTimer* parameter on nc_mxfp4_experts_gpu_grouped, new fields on the level-1 [nc-stream] line, and claimed "nc_engine.cu only" while editing nc_kernels.cu | 4 rewritten to REUSE the existing level-2 timer: [nc-moe] stage_ms already exists in the working tree (not in HEAD, see 4.1), opened and closed around the whole MoE hand-over (grep 'moe_stage_begin()' in nc_engine.cu for the two call sites and their close pair, and the '[nc-moe] kind=MOE' fprintf for the print, also at level >= 2; every one of those lines moves between readings), so no new event, no new kernel parameter, no [nc-stream] change. The one gap that is real is named instead: the per-group width histogram, and where it can live without a second timer |
  | R5 the 0.3 drift table was stale | NcStreamStats at 161/200 (true: 196/235), cold_grp at 4150-4152/4379-4381 (true: 4338 and 4567 at 00:49), numstat +867/-44 (true: +1210/-75) | 0.2 and 0.3 rerun and DATED (00:49), marked a snapshot with the rerun command and its measured drift rate, with grep anchors for the rows that are cited by number elsewhere |

1. WHAT CHANGES AGAINST THE APPROVED DESIGN (read this first)

  | id | approved design said | measured at this HEAD | consequence |
  |---|---|---|---|
  | M1 | per-token cost c = 21..27 ops (read from source) | predication dominates the compiled w1 token loop: 27 v_cndmask_b32_e64 + 16 s_cmp_eq_u32 + 16 s_cselect_b64 against 16 v_fmac_f32_e32 in one u-pass of 203 instructions, and it exists only because the token loop bound 'cnt' is dynamic | width cannot pay (it shrinks only the small decode term: 1.02-1.03x by the corrected model, at most 1.11x), removing the predication can, and it must land first. The exact per-token multiplier is a model figure, not a measurement; see 2.3 |
  | M2 | acc[8] is "already at the edge" at 32 vgpr/lane; G=16 = half occupancy, G=32 = a quarter | w1 uses 50 VGPR, w2 uses 52, 0 spills; the (128,4) bound allows 128 vgpr/lane | G=16 costs NO occupancy (8 CTAs/CU either way); G=32 halves waves/SIMD 4 -> 2, i.e. 8 -> 4 CTAs/CU, not 2 |
  | M3 | the acceptance gate needs a baseline warm-sha check first (rule 55) | that check has ALREADY RUN and FAILED on the unmodified control binary, twice, in two separate arms | a token sha can never be the gate. Per-expert partial equality is the gate; see section 8, ruling P3 |

  M1 and M3 are corrections to the approved note, M2 removes its largest stated risk. All three are
  source-attributed in sections 2 and 8; nothing here is a hardware measurement.

1.1 What the fixed-trip body is actually entered by (R2), because the cost model depends on it.
  'grp.count == GMAX' is NOT a usable dispatch condition and revision 2's fast/slow pair would have been
  wrong twice over. Three facts from the emitter and the kernel:
  (a) cnt is uniform. cnt = grp.count clamped, grp is groups[blockIdx.y] (HEAD :4013; the clamp is
      'grp.count < 8 ? grp.count : 8' at HEAD :4021), so every thread of a CTA sees the same cnt. There is no
      divergence to dispatch on; what there is, is a uniform branch, which is exactly why a dispatch would
      work syntactically and be useless.
  (b) The emitter's counts are min(max_g, remaining) (HEAD :3315-3316, tree :3888-3902), so a group
      is full only when an expert's remaining tokens are >= max_g. All groups but the LAST one per expert are
      full; the last is short. A dispatch on 'count == GMAX' therefore sends exactly the short groups down the
      slow body, and that is every expert's tail, i.e. one CTA-set per expert per layer, not a rare corner.
      A dispatch on 'count == 8' is not better. At step 1's width 8 and t = 160 tokens per expert per layer
      (2.4) twenty of twenty groups happen to be full, so the dispatch would look harmless in exactly the case
      the model was built on - and would still take the slow body for every expert whose t is not a multiple of
      8, which is the normal case in a real batch, and for the last group of every expert. The number that
      decides it is not "how many groups are full at the modelled t" but "is the measured kernel one body or
      two": a mixture cannot be described by one instruction count (2.4), cannot be checked by one SASS read
      (2.1), and its bit-identity argument has to be made twice (5.3).
  (c) The pair would leave the WIDE case on the slow path too. Any width below GMAX (which is ALL of step 1
      while it runs at 8, R3) makes 'count == GMAX' false for every group except a 32-token one, so the
      entire kernel would have executed revision 2's "slow body: today's loop verbatim" and step 1 would
      have measured 1.00x while its own text claimed 2.07x. That is the defect R2 names, and it is why the
      dispatch is dropped rather than re-tuned.
  Consequence, and the number that replaces 2.4's premise: the fixed-trip body with a store mask is entered
  for EVERY group at every width, and the tail is handled ONLY by the store predicate. Two such predicates
  exist and both are per-m, not per-token-load: the epilogue's 'if (m >= cnt) continue' (the store) and, in
  the masked body, the folded index select 'ti = (m < cnt) ? tok_offset + m : tok_offset' (the load). The
  load cannot be skipped entirely because the unrolled body has no break; what it can do is read a
  guaranteed-in-range address, which is why the select exists (5, ruling D2).
  So 2.4's c = 28 per token is the cost of the body at G=8 with GMAX=8 in the unroll (8 bodies, not 32), and
  its 2.07x is the ratio between that and today's predicated body. R3 makes the 8-in-the-unroll part of that
  sentence load-bearing: an unroll of 32 at width 8 would multiply the decode work by four and change the
  ratio the table claims.
  One case remains on the old path and it is not a width case: a CTA that returns early on
  'row >= inter_dim || cnt <= 0'. Those CTAs execute no body at all in either form, so they do not affect the
  ratio and step 1 must keep them returning AFTER the single existing barrier (5's tail rule).

2. THE MEASURED KERNEL, AND WHY THE COST MODEL IS OFF

2.1 Provenance. The object is a gfx906 build of this tree (0.1 for what it does and does not match):
  out/window_binaries_20261229_superchunk/standalone_gfx906_build/CMakeFiles/nemochonk_core.dir/nc_kernels.cu.o,
  -O3, --offload-arch=gfx906, and its disassembly carries 1301 instructions for k_mxfp4_w1_act_grouped and
  1251 for k_mxfp4_w2_accum_grouped, which is the pair 2.3 counts. Metadata read with llvm-readelf -n on the
  .hip_fatbin section; disassembly with llvm-objdump --arch-name=amdgcn --mcpu=gfx906, both from
  /opt/rocm-6.1.0/llvm/bin. Recipe for the implementer (W = a scratch directory under out/), so this is
  repeatable after every edit:

    LLVM=/opt/rocm-6.1.0/llvm/bin
    OBJ=out/window_binaries_20261229_superchunk/standalone_gfx906_build/CMakeFiles/nemochonk_core.dir/nc_kernels.cu.o
    $LLVM/llvm-objcopy --dump-section .hip_fatbin=$W/fat.bin $OBJ
    python3 -c "d=open('$W/fat.bin','rb').read(); i=d.find(b'\\x7fELF'); open('$W/g.elf','wb').write(d[i:])"
    $LLVM/llvm-readelf -n $W/g.elf | grep -E '\\.name|vgpr_count|vgpr_spill_count|group_segment_fixed_size'
    $LLVM/llvm-objdump -d --arch-name=amdgcn --mcpu=gfx906 $W/g.elf > $W/g.dis

  Measured while writing this revision: the bare names do not work. 'llvm-objcopy' as found on PATH produced
  no usable .hip_fatbin and 'llvm-readelf' then rejected the file as "not a recognized object", while the
  same two commands with the full /opt/rocm-6.1.0/llvm/bin path return the metadata in 2.2. Use $LLVM as above.
  Also verify the extraction: the dumped .hip_fatbin is a container of entries and the python step above takes
  the FIRST ELF header in it. If the grep finds no 'k_mxfp4_w1_act_grouped' line, the first entry is the wrong
  arch and the python step has to walk the entry table instead of taking the first match.

2.2 Resource use, measured (rule-32 source: the object above).

  | kernel | vgpr | vgpr spills | sgpr | sgpr spills | LDS (group_segment) | bound |
  |---|---|---|---|---|---|---|
  | k_mxfp4_w1_act_grouped | 50 | 0 | 54 | 0 | 32 B (s_toks[8]) | (128,4) |
  | k_mxfp4_w2_accum_grouped | 52 | 0 | 59 | 0 | 0 B | (128,4) |
  | k_mxfp4_w1_act_batched (reference) | 39 | 0 | 28 | 0 | 0 B | (128,4) |

  gfx906: 256 VGPR per lane, 4 SIMDs per CU, one wave64 fills a SIMD, and a 128-thread CTA is 2 waves. So
  waves/SIMD = floor(256 / vgpr) and CTAs/CU = 4 x floor(waves/SIMD / 2). The declared (128,4) means the compiler
  is told to allow 4 CTAs/CU = 1 CTA/SIMD = 2 waves/SIMD, i.e. a 128 VGPR per-lane budget, not 32.

  | width | vgpr | source | waves/SIMD | CTAs/SIMD | CTAs/CU | LDS |
  |---|---|---|---|---|---|---|
  | G=8 today (w1) | 50 | measured | 4 (floor(256/50)=5, but CTAs are 2 whole waves) | 2 | 8 | 32 B (s_toks[8]) |
  | G=8 today (w2) | 52 | measured | 4 | 2 | 8 | 0 B |
  | G=8 step 1 (w1) | 50 or less | EST, read back | 4 | 2 | 8 | 32 B, or 0 B if s_toks is dropped (5.4) |
  | G=16 | ~58-62 | EST (acc[16] adds 8) | 4 | 2 | 8 | 64 B |
  | G=32 | ~74-80 | EST (acc[32] adds 24) | 2 (floor(256/76)=3, one whole CTA) | 1 | 4 | 128 B |
  | G=64 (out of scope) | ~100-110 | EST (acc[64] adds 56) | 2 | 1 | 4 | 256 B |

  The step-1 row exists because of R3: step 1 runs at width 8 and must therefore cost nothing in registers or
  LDS, and the s_toks column is the one place that can be read as a change when it is not one. The 32 -> 128 B
  LDS growth this table used to attribute to step 1 belongs to step 3 alone.

  Two corrections fall out, and both are good news:
  (a) G=16 costs NO occupancy. At ~62 VGPR the register limit is still 4 waves/SIMD = 8 CTAs/CU, exactly today's.
      The design note's "G=16 at half the occupancy" is wrong because it assumed acc[8] sat at 32 vgpr/lane.
  (b) G=32 HALVES wave occupancy, from 4 waves/SIMD to 2, i.e. 8 -> 4 CTAs/CU. The design's "one quarter" is
      wrong in the same direction.
  G=64 is NOT free, and revision 1 of this file was wrong to keep the design's claim. The G=64 row above is the
  one row that cannot stand: it says 2 waves/SIMD and 4 CTAs/CU, i.e. identical occupancy to G=32 at +24 more
  VGPR, and that only holds while the estimate stays under 64 VGPR (4 waves/SIMD) or 128 (the 2-wave floor the
  bound guarantees). ~100-110 is 42..46 VGPR above G=32's ~74-80 for 32 more floats of accumulator, which is
  plausible only if nothing else grows; one more live range per unrolled m pushes it past 128 and the (128,4)
  bound turns into a spill, not a wave cut. So G=64 is an unproven estimate with a cliff under it, and the
  plan does not need it: the ruling is P4, G=16 first at zero cost, G=32 only after the wave count is read
  back, and no G=64 leg until both are on record (11). The flag therefore accepts {8,16,32} and GMAX holds 32
  (7.1), which is what revision 1's own numbers and §12 already said while §2.2 and the measurement plan
  still assumed 64. That inconsistency is closed here: 64 appears nowhere below as a planned width. Note that
  GMAX is a step-3 constant: step 1 runs at 8 and does not mention it (5.1, R3), so a reader looking for GMAX
  in step 1 will not find it and should not add one.
  Every estimate above stays under 128, so (128,4) remains a legal and non-binding bound at every width: the
  occupancy loss at G=32 is the register file's doing, not the bound's, and tightening the bound cannot recover
  it. That is why 7.4 overrides the design's "(128,1) for G=32".

2.3 The token loop, counted. The m-loop body in w1 ('for (int m = 0; m < 8; ++m) { if (m >= cnt) break; ... }',
  nc_kernels.cu:4073-4083) is not compiled as a loop at all. In the object above, one u-pass of that body
  (0x3FEE4..0x4032C) is 203 instructions, and here is the whole mix, not a hand-picked subset:

    27 v_cndmask_b32_e64   16 s_cmp_eq_u32   16 s_cselect_b64   16 v_fmac_f32_e32
    18 v_lshlrev_b32_e32   16 v_and_b32_e32   9 v_mul_f32_e32   8 v_bfe_u32
     8 v_cvt_f32_ubyte0    8 v_and_or_b32     7 v_lshrrev_b32   6 s_waitcnt
     4 v_lshlrev_b64       4 v_cndmask_b32_e32 3 s_andn2_b64    3 global_load_dwordx4
     3 v_add_co_u32_e64    3 v_addc_co_u32_e64 3 other branches 2 v_mov_b32_e32
    + the remaining ~20 one-off address, compare and move instructions (203 total)

  The 'break' in a #pragma-unrolled loop over a runtime 'cnt' is NOT a branch: the compiler predicated the
  whole body, keeps a select chain for the read source (16 x cmp/cselect/cndmask) and another for the
  write-back (27 cndmask) and a third for the reduction, and re-does all of it for every k-word. FMA density
  in that pass is 16/203 = 7.9 %, against the design's assumed 34.8 %.
  Control: the batched sibling k_mxfp4_w1_act_batched does the same math with no runtime token bound and has
  7 cndmask in a 502-instruction body; the grouped pair has 194 cndmask in 1301 (w1) and 193 in 1251 (w2).
  The k-block loop is unrolled four times (regions of 244, 245, 245 and 257 instructions at 0x4032C..0x41800,
  against 310 for the prologue at 0x3FD00), so the 203 above is one of four near-identical passes and no single
  region can be called "the" token loop without saying which region is meant.

  Two numbers in revision 1 are withdrawn here rather than defended: the "62 per 8-weight unit" decode figure,
  and the exact "60.5 instructions per token" that revision 1 built on it. Neither was derived, and the second
  cannot be, because it depends on a region definition revision 1 never gave; dividing the 203-instruction pass
  by the two tokens its 128-bit activation loads address gives ~101 per token, and any other region choice
  gives another number. What the count does support is the decision and only the decision: predication
  outnumbers FMA in the body by more than three to one, so removing the runtime 'cnt' bound is the only lever
  in this kernel that touches the majority of its instruction count, and width is not such a lever because it
  shrinks only the decode term. Width alone is therefore bounded by 1.11x no matter what the true c is, and
  the step-1 and A3 multipliers (2.07x/2.16x and 4.31x) are MODEL figures on the withdrawn counts.
  2.4's table, 3's order table, 5's "expected", 9's tok/s table and 10's risk rows all inherit that status;
  the ruling is P2, keep the ISA figure as an upper bound, and the [nc-moe] stage timer of 4 is what turns any
  of it into a measurement. Nothing in this section changes the order of work if every number in it is wrong by
  a factor of two, which is exactly why the order of work is what the Oracle was asked to rule on.

2.4 What that does to the design's numbers. Work per (row, k-word-unit) at t = 160 tokens per expert per
  layer (T*K/E = 8192*10/512, E = 512 at nc_config.hpp:80, chunk 8192 as measured on the 120k leg):

    | case | decode | per-token | total | vs today |
    |---|---|---|---|---|
    | G=8 today (dynamic break), c = 60.5 (withdrawn, 2.3), D = 20 | 400 | 9,680 | 10,080 | 1.00x |
    | G=16 today's loop | 200 | 9,680 | 9,880 | 1.02x |
    | G=32 today's loop | 100 | 9,680 | 9,780 | 1.03x |
    | G=8 fixed-trip + store mask, c = 28 | 400 | 4,480 | 4,880 | 2.07x |
    | G=32 fixed-trip + store mask | 100 | 4,480 | 4,580 | 2.20x |
    | G=32 fixed-trip + mask + A3, c = 14 | 100 | 2,240 | 2,340 | 4.31x (A3 alone, on top of step 1: 2.00x) |

  Read the decode column carefully. It is 20 x D where 20 is the number of k-word units the per-token term
  already uses (revision 1's constant, unverified like the rest of this table) and D is the decode cost of one
  of them. Revision 1 carried D = 62 from the design and never showed where 62 came from; the same object's
  w1 body spends 58 instructions on the whole 8-weight decode block (8 v_lshlrev, 8 v_and, 8 v_bfe, 8
  v_cvt_f32_ubyte0, 8 v_and_or, 8 v_mul_f32, 7 v_lshrrev, plus one v_lshlrev_b64, one v_mov and one add for
  the address, at 0x3FF54..0x40080), and one 16-byte weight load feeds 4 k-word units, so a defensible D is
  nearer 15-20 than 62. The table above uses D = 20,
  which at 20 x 20 = 400 is roughly a third of revision 1's 1,240 for the same term. That shrinks the decode
  term to noise: width alone drops from 1.06-1.11x to 1.02-1.03x, and the step-1 and A3 multipliers are
  unchanged because they do not touch decode. If D were really 62 the width column would be 1.11x, and even
  then the ordering in section 3 does not change; that is the point of stating both.
  c = 28 for the masked loop is 8 FMA + 1 LDG.128 + 16 widen ops + ~3 address; c = 14 for A3 is 8 FMA +
  2 LDG.128 (8 floats are 32 B, and gfx906's widest load is 128 bit, so A3 is two loads, as the design
  already corrected) + ~4 address. These are ALU-issue counts, so every row is an UPPER bound: the kernel
  is LDG-latency bound and A3 doubles the activation bytes.
  What the table's masked rows assume, and why R2 had to be fixed for them to mean anything: the fixed-trip
  body is entered for EVERY group at the width the row names (1.1). At G=8 the unroll is 8 deep, so the 2.07x
  row is 8 bodies per (row, u) with a store predicate; at G=32 it is 32 deep and the 2.20x row is 32 bodies
  with the same predicate. Both rows were unreachable under revision 2's 'grp.count == GMAX' dispatch, which
  would have routed every group but a 32-token one into "today's loop verbatim" and left the G=8 row at 1.00x.
  The rows also do not include the two things the fixed-trip form must still pay: the folded index select on
  the load ('ti = (m < cnt) ? ... : tok_offset') and the epilogue's per-m predicate. At width 8 both are
  uniform-branch-and-select work the compiler can hoist or fold; at width 32 the select cannot be folded away
  for the tail and the 32-wide unroll is where the code-size risk (10) lives.
  Headline correction: width alone is 1.02-1.03x by this model and at most 1.11x by any reading of it, far
  below the approved 1.24-1.36x, and the largest single win is the store-mask rewrite at the CURRENT width.
  That is the whole argument for the order in section 3 and it survives every uncertainty in this section.

2.5 Side effect that makes reading [nc-moe] worth doing first. Design sec 15 could not explain a 4.4-5.9x gap
  between the instruction mix and the 15-20 s/chunk estimate. With FMA density 12.8 % instead of 31.6 %, the
  pair's ALU-implied stage time is 28.8 TFLOP / (26.8 x 0.129 TFLOPS) = 8.33 s/chunk, so the unexplained gap
  falls to 1.8-2.4x. Both the density and the 8.33 s are MODEL figures on the same unverified counts 2.3
  withdrew; the 28.8 TFLOP and the
  0.129 TFLOPS per CU are not, and they are what makes the ALU-issue reading of the stage worth testing at all.

3. ORDER OF WORK (differs from the design's step order)

  | step | what | why this order | size |
  |---|---|---|---|
  | 0 | nothing new: the MoE stage denominator ALREADY EXISTS as [nc-moe] stage_ms at level >= 2, in the working tree (4.1: not in HEAD) | every multiplier in this plan rests on an unmeasured denominator, and the measurement already exists. What step 0 is now: read it, and add the one counter it does not have (the group-width histogram) | ~15 lines, nc_engine.cu |
  | 1 | fixed-trip token loop + store mask, at the CURRENT width 8, behind STRATA_NC_MXFP4_FIXED_TRIP (opt-in, literal '1' only). DONE in the working tree and read back: 45 vgpr / 0 spill against 50 and 52, 1011 and 968 instructions against 1302 and 1258 (5.2, 5.5). Remaining: a test for the fixed body (8.4) and the two-boot leg shape (11.1) | the largest lever the instruction mix offers (model: 2.07x total, 2.16x per token), provably identical numbers, FEWER registers at G=8 measured, and the gate is what lets the arms be compared at all (R1) | ~10 lines of test; no kernel edit left |
  | 2 | A3: read the existing d_latent_in_f32, behind STRATA_NC_MXFP4_F32_ACT (plan writes opt-out, literal 0 = off; its lane may invert, 6.1) | 2.00x on the per-token stream by the same model (28 -> 14 ops, 2.4), composes with step 1, and needs the gate for the same comparison reason | ~50 lines, 3 files + peer decision (P5) + ~10 for the gate |
  | 3 | G=16 first, then G=32, behind STRATA_NC_MXFP4_GROUP_TOKENS, default 8. This is the ONLY step that widens acc[] or the clamp | 1.02-1.03x alone by the corrected model, at most 1.11x; G=16 for free, G=32 only after the wave count is read back (P4) | ~90 lines, 4 files, 3 tests |
  | 4 | variant B (LDS activation, R-row tile) | after steps 1-3 and in its own note (P7) | large |

  Three flags, three different jobs, and they must not be confused:
  | flag | introduced by | values | default | what it switches |
  |---|---|---|---|---|
  | STRATA_NC_MXFP4_FIXED_TRIP | step 1 | the literal string '1' = on; unset, empty or anything else = off (5.2) | OFF | the fixed-trip body with the store mask vs today's 'if (m >= cnt) break' body, at width 8 both ways |
  | STRATA_NC_MXFP4_F32_ACT | step 2 | literal 0 = off, anything else = on | ON | reading d_latent_in_f32 vs widening bf16 in the kernel |
  | STRATA_NC_MXFP4_GROUP_TOKENS | step 3 | {8, 16, 32} | 8 | the group width, and with it acc[], the clamp and the max constant |
  On defaults and lifetime, stated because three flags with two polarities invite exactly one mistake:
  - step 1 is opt-in as written (STRATA_NC_MXFP4_FIXED_TRIP with the literal value 1). That is what the
    step-1 lane shipped and it satisfies the repo AGENTS.md "default path byte-identical" rule literally, so
    this plan adopts it rather than asking for a polarity change. The consequences: the boot that exports the
    variable is the TREATMENT and the unset boot is both the control and the released path, and a malformed
    value ('true', '01', 'yes') falls back to the released path rather than to the experiment.
  - step 2 has no gate in the tree yet. Whatever polarity its lane picks must be stated in the commit and in 6.1,
    and 11's arms must follow it. 6.1 proposes opt-out (0 = off) on the argument that A3 is bit-identical,
    which would make the default arm the treatment; if the lane prefers step 1's opt-in instead, invert 6.1
    and 11.1 together and change nothing else.
  - step 3 changes the emitted grouping and the occupancy, so it stays at 8 by default and the shipped path
    stays byte-identical until the operator promotes a width (rule 12).
  - the two kernel flags are read ONCE PER FORWARD and the width is a LOAD-time read, because it changes an
    allocation (5.2.2). That lifetime matters for where the read sits, not for what a leg can compare: after
    the Oracle's N3 no env var can be changed between two requests of one process, so every pair in 11 is two
    boots whatever the lifetime is (5.2.1). Do not read the old shape of this paragraph as a promise of
    same-boot pairs; it is not one.

  Step 1 before step 3 is the substantive change and the Oracle accepted it (P1). The design put A3 first and
  width second; width without step 1 buys 1.03x by the corrected model and cannot pay for its occupancy risk,
  while step 1 removes the predication that is the majority of the kernel's instructions. Step 1 also makes
  step 3 additive instead of marginal, because it removes the per-token predication that width does not touch.
  The ordering is a ruling, not a preference: P1 yes, step 1 before step 3.

4. STEP 0: THE STAGE TIMER, WHICH NEEDS NO NEW CODE (R4)

  Revision 2 told the implementer to add a timer, two events, a trailing parameter on a kernel function and two
  fields on the level-1 [nc-stream] line. That work exists already, in a different place and a different shape,
  and doing it again would duplicate it and move a line the phase-timer journal promised not to move. What
  follows is what exists, where to find it, and the one thing that is genuinely missing.

4.1 What already exists, and where. Read at 00:38, and the first thing to state plainly is that the whole
  of it is IN THE WORKING TREE ONLY: none of the level-2 stage timer is in HEAD 84d8e9b0f7. HEAD still has the
  boolean 'nc_stream_stats_env()' (nc_engine.cu:57-62) and no [nc-moe] line at all, so "it is already landed"
  means landed by the uncommitted phase-timer lane, not by a commit. That matters for two reasons: a clean
  checkout does not have the timer, and the git-anchored numbers below are the tree's, not HEAD's.
  All of it is STRATA_NC_STREAM_STATS level >= 2 (the tree's reader is nc_stream_stats_level at :60, which
  replaces that boolean; level 1 alone adds nothing):
  - GpuCtx::MOE_PAIRS = 32 stage pairs, cudaEvent_t ev_moe[MOE_PAIRS * 2], moe_pair_n / moe_slot_next
    (:877, :879), opened by moe_stage_begin() (:930-935, returns -1 when the frame is off or the 32 slots are
    spent) and closed by moe_stage_end(slot) (:937-939). The events are created at :6631-6632 (only at
    level >= 2) and destroyed at :1086-1087.
  - The pair is opened before sync_and_dispatch_moe and closed after finish_moe_routed, i.e. it brackets the
    WHOLE MoE hand-over including the cold streamed experts, the peer join and the CPU pool: two call sites,
    the chunk-major one and the super-chunk one, each a 'moe_stage_begin()' guarded by 'stage_on'. Both moved
    three times while this document was written, so grep 'moe_stage_begin()' rather than trusting a line
    number. That is exactly the stage this plan wants to speed up, and it is why no per-launch timer is
    needed.
  - The result is printed as [nc-moe] kind=MOE card=... layer=... stage_ms=... groups=... rows=... max_g=...
    cold=... peer=... cpu_groups=... (print_stage_stats; the fprintf read :2886 at 01:23 and :2882 at
    00:49, so grep 'nc-moe] kind=' and take the number from there). The elapsed time is read a few lines above
    it, from the pair's two events;
    groups, rows and max_g come from the plan's own counters, not from the timer.
  - The read-out costs one drain per card per chunk and that cost is itself printed, so the perturbation is
    visible rather than assumed.

  What step 0 therefore is, and is not:
  | revision 2 said to add | what is true now | what to do |
  |---|---|---|
  | ev_moe_a / ev_moe_b in GpuCtx, created and destroyed beside ev_h2d_groups | ev_moe[MOE_PAIRS*2] with begin/end already exists in the tree and already brackets the hand-over | add nothing |
  | NcMoeExpertTimer* trailing parameter on nc_mxfp4_experts_gpu_grouped (HEAD nc_kernels.cu:4678, tree :5124) | the function already gained the other lane's 'float* partials' in its signature, and the timer does not need a kernel-side hook at all | add nothing; do not touch that signature, it is two lanes' edit surface |
  | moe_expert_ms / moe_expert_pairs fields on the level-1 [nc-stream] line (the print is at nc_engine.cu:2742 now, HEAD :2450; grep '"[nc-stream] chunk_tokens') | level 1 must stay byte-identical (journal/nemochonk_prefill_phase_timer_implementation_20261229.md:23: "no field appended"), and the stage number already prints on its own level-2 line | add nothing; read [nc-moe] stage_ms |
  | "nc_engine.cu only" | true again, now: the only work left is one counter array in nc_engine.cu | see 4.2 |

4.2 The one thing that is genuinely missing: the group-width histogram, and where it can live without a second
  timer. [nc-moe] prints max_g per layer, which is the widest group in that layer; 8.2 (c) needs the
  DISTRIBUTION, because the buckets {8, 9..15, 16, 17..31, 32, 33+} are what decide which kernel cases matter
  and the 33+ bucket is the one that proves an emitter never overshoots the width. Add six counters, not six
  prints:
  - six uint64_t fields on NcStreamStats (nc_engine.cu:196-235 at 00:49; HEAD :100-128), reset in begin()
    (:235, HEAD :118) beside cold_experts, so they ride the chunk reset that already exists;
  - fill them in the two places that already walk the group array at level 2 and already compute max_g: the
    loop over moe_plan.n_gpu_groups that produces rec.max_g (:8347-8351 chunk-major, :8692-8694 super-chunk at
    00:38). Same pass, same condition, one switch on the count;
  - one caveat that decides where the count comes from: that loop is skipped when moe_plan.use_group_pkt is
    true, because h_groups is then stale and the groups live in the packet ring instead. The packet form is
    capped at GpuGroupPacket::MAX_TASKS = 64 (nc_engine.cu:687-690), so the histogram's source has to be the
    same array the dispatch would read: hgp->groups[i].count for the packet path, g.h_groups[i].count
    otherwise. Counting g.h_groups under the packet path would report the previous layer's groups and nothing
    in the print would say so, which is the one way this counter can lie;
  - print them on the [nc-moe] line that already exists, as one extra key gb=8:...|9_15:...|16:...|17_31:
    ...|32:...|33p:..., so no [nc-stream] field moves and level 1 is untouched.
  This is ~15 lines in one file, all inside the level-2 path, and it is the only addition step 0 needs.
  Do NOT put the histogram inside nc_mxfp4_experts_gpu_grouped: at 33+ counts the kernel is the wrong witness
  (it clamps), and 8.2 (c) says the overshoot property belongs to the emitter.
  The .cpu_groups / .cold / .peer counters already there close the rest of 8.2 (e)'s "every path" requirement
  for free, which revision 2 charged 6 counters for.

4.3 What to do if a per-launch kernel-only split is ever wanted. Do not add a timer. MOE_PAIRS is shared with
  the layer-level pair, and the set is sized for the 28-MoE-layer split with headroom; a per-launch pair would
  need its own slot range. If that is ever justified, the place is inside the existing level-2 path and the
  level-2 path only: a second slot array beside ev_moe in the same GpuCtx, opened from nc_engine.cu around the
  two nc_mxfp4_experts_gpu_grouped calls, drained by the same print_stage_stats, gated by the same level >= 2.
  It still must not become a new [nc-stream] field, and it still is not a step-0 requirement.

4.4 Perturbation, restated for the timer that exists. The drain synchronises once per card per chunk. Legs
  with STRATA_NC_STREAM_STATS >= 2 therefore pay that and must not be used for tok/s claims; keep the tok/s
  A/B legs at level 1 (which adds no sync) and use the level-2 legs only for the stage ratio. The regime in 11
  keeps STRATA_NC_STREAM_STATS=1 on every leg for that reason, and the stage legs opt up to 2 explicitly.

5. STEP 1: FIXED-TRIP TOKEN LOOP WITH A STORE MASK, AT THE CURRENT WIDTH 8 (KERNEL SIDE DONE AND MEASURED)

  This is the change the measured ISA asks for and the design does not contain. Revision 3 changes three
  things about it: the loop is ONE body taken by EVERY group (R2, 1.1), the width is NOT touched (R3, below),
  and it has to be switchable so the two arms can be compared at all (R1). Revision 4 records what the lane
  actually shipped and what the Oracle's N3 corrects about the third of those: two of the three are now closed
  in code, and the one still open is a gap in the MEASUREMENT PLAN (5.2.1, 11.1), not in the kernel.
  Status: the file changed under this section five times while it was written (+271/-20 at 00:25, +511/-25 at
  00:41, +715/-28 at 00:53, +719/-27 at 01:16, +731/-28 at 01:23, all 2026-12-30), so every anchor below is a
  SYMBOL with a line number only as a convenience. Grep for the symbol. nc_engine.cu drifted in the same
  window (:8162 -> :8126 for the gate read, :2882 -> :2886 for the [nc-moe] print), so its cites are
  symbol-anchored too.
  The shape now: the two original kernels k_mxfp4_w1_act_grouped and k_mxfp4_w2_accum_grouped are kept
  unchanged on purpose, the step-1 pair is k_mxfp4_w1_act_grouped_fixed and k_mxfp4_w2_accum_grouped_fixed,
  the reader is nc_mxfp4_fixed_trip_from_env() taking the literal '1' only, it is resolved once per forward in
  nc_engine.cu into Impl, and the choice is made at the launch sites.
  Of the three requirements: R3 is honoured (clamp still 8, acc[8], no GMAX anywhere); R2 is honoured - the
  fixed kernels carry a single '#pragma unroll 2' body with no 'if (cnt == 8)' wrapper, and revision 3's
  claim that it was not is withdrawn (5.2); R1 is honoured in the kernel (no function-static) and NOT in the
  measurement plan, because no environment change can be made between two requests of one engine process, so
  the pair is two boots (5.2.1). What is still owed on the kernel side is not an edit but a TEST: nothing in
  the suite runs the fixed body yet (8.4).

5.1 Width: step 1 runs at 8, and this is a correction. Revision 2's edits wrote acc[GMAX], s_toks[GMAX] and a
  clamp to nc_mxfp4_grouped_tokens_non_tc_max(32) HERE, in step 1, while 3, 7.1 and 12 said step 1 runs at G=8
  with no flag. Both cannot be true, and step 1's own definition wins: it is a control-flow change and nothing
  else.
  At width 8 it is 'for m in [0,8)' with no break, and every array it touches is exactly the array that exists
  today: acc[8], the clamp 'grp.count < 8 ? grp.count : 8', and no s_toks change at all. The consequence for
  the cost model is in 1.1: 2.4's c = 28 is the cost of EIGHT bodies, so an unroll of 32 with the width still
  at 8 would have quadrupled the decode work and made step 1 a slowdown. The width, the arrays, the clamp and
  nc_mxfp4_grouped_tokens_non_tc_max all move in step 3 only, behind STRATA_NC_MXFP4_GROUP_TOKENS (7.1), and
  the two steps do not share an edit.

5.2 The switch: STRATA_NC_MXFP4_FIXED_TRIP, and it is in the working tree, so this subsection is written
  against real code rather than a proposal. The Oracle supplied the landed shape and it is recorded here as
  fact; where this plan and the code could differ, the code wins and the plan says what the code does:
  - the reader is nc_mxfp4_fixed_trip_from_env() (nc_kernels.cu, grep it), literal '1' ONLY:
    'e != nullptr && e[0] == '1' && e[1] == '\0''. Unset, empty, or anything else including 'true' and '01'
    runs today's body, so the released path stays byte-identical, which is the repo AGENTS.md rule and the
    stricter of the two polarities. A typo therefore fails CLOSED (off), which is the safe direction for a
    measurement flag: a misspelled export cannot silently turn the experiment on.
  - it is resolved ONCE PER FORWARD in nc_engine.cu, at 'impl_->mxfp4_fixed_trip =
    nc_mxfp4_fixed_trip_from_env();' (grep that line: it read :8126 at 01:23 and :8162 an hour earlier),
    immediately beside the read_pipeline_wanted assignment, stored on an Impl member (grep 'mxfp4_fixed_trip =
    false'), and passed as the trailing bool to FOUR call sites (grep 'mxfp4_fixed_trip);'). So it is not a
    function-static any more: the revision-3 defect on that point is
    fixed in the tree. What it still cannot do is give a same-boot pair, and that is 5.2.1.
  - the two arms are SEPARATE kernels: k_mxfp4_w1_act_grouped and k_mxfp4_w2_accum_grouped are unchanged
    (defaults), and the step-1 pair is k_mxfp4_w1_act_grouped_fixed and k_mxfp4_w2_accum_grouped_fixed,
    selected at the launch sites inside nc_mxfp4_w1_act_grouped and nc_mxfp4_experts_gpu_grouped, NOT inside
    the token loop. That is the right placement: a predicate read inside the loop would add back the per-m
    select chain this step removes. Twin kernels mean a later fix lands twice; 12 counts both copies.
  - the width is still clamped at 8 in all four kernels and acc is still acc[8]. R3 is honoured.
  - R2 IS NOW HONOURED, and revision 3's claim that it was not is withdrawn. The fixed kernels carry a SINGLE
    masked body: '#pragma unroll 2' over m in [0,8), the folded index select (w1 via
    'smv = (m < cnt) ? m : 0', w2 via 'ti = (m < cnt) ? tok_offset + m : tok_offset'), and no 'if (cnt == 8)'
    dispatch anywhere. The unroll depth is 2 rather than 8 for a measured reason the lane recorded in the
    code: a full unroll needs more than this machine's 64 VGPR and spills 296 B, unroll 2 needs 45 and spills
    nothing. That is a correction to 5.5's "unroll m only" line, which was written before the measurement. The
    full ladder the lane measured at -O3 on w1 fixed (its note journal/nemochonk_wider_mxfp4_step1_implementation_20261229.md
    records all four): unroll 1 is 41 vgpr / 795 instructions, unroll 2 is 45 / 1011, unroll 4 is 61 / 1507, and
    full unroll is 64 / 2079 with 296 B spilled. Unroll 2 is the deepest of the zero-spill ones, which is why it
    shipped.
  - the resource numbers, read from the object, and they are the plan's 2.1 read-back done once already:
      kernel                        vgpr  vspill  instr
      k_mxfp4_w1_act_grouped (default)   50     0     1302
      k_mxfp4_w2_accum_grouped (default) 52     0     1258
      k_mxfp4_w1_act_grouped_fixed       45     0     1011
      k_mxfp4_w2_accum_grouped_fixed     45     0      968
    Two things follow, and both must be said in any report: the fixed pair is SMALLER than the default pair
    (1011 and 968 instructions against 1302 and 1258), because the predicated chain is gone; and it uses FEWER
    registers (45 against 50 and 52) with zero spills, so step 1 at width 8 changes occupancy the right way.
    5.5 predicted a small drop in registers and that is what happened.
  - the lane's own record of this work is journal/nemochonk_wider_mxfp4_step1_implementation_20261229.md, and
    read against this plan it agrees on all four points: R3 honoured, R1 honoured (was not), R2 honoured (was
    not), zero spills, default path byte-identical. Where the two differ, the implementation note is the
    measurement and this plan is the specification; the numbers in 5.2 and 5.5 above are its numbers.
  - what is owed is no longer a kernel change: it is a TEST. nc_unit_test.cpp:1374 calls
    nc_mxfp4_w1_act_grouped with nine arguments, so the defaulted tenth ('bool fixed_trip = false') keeps it on
    the default arm and NO test anywhere exercises fixed_trip=true. The new body is therefore unverified on
    hardware and the parity gate of 8.2 cannot pass for it as things stand. 8.4 states the case.

5.2.1 The A/B mechanism, corrected by the Oracle's N3, and this section was wrong in revision 3.
  Revision 3 claimed that reading the gate once per forward makes a same-boot A/B pair reachable. It does not,
  and the reason is not the read: it is that NOTHING IN THE PROCESS EVER CHANGES THE ENVIRONMENT BETWEEN
  REQUESTS. There is no setenv or putenv on the serving path, and this was checked rather than assumed:
  'grep -rn setenv serve/' returns nothing; inside engine/ the only writers are a GPU policy helper
  (engine/src/nemochonk/pack/nemochonk_hw_policy.cpp:94, for GPU_MAX_HW_QUEUES at :592), a SYCL Level-Zero
  setup that sets two driver variables only if they are unset
  (engine/src/nemochonk/pack/sycl/nemochonk_sy_core.cpp:19-29), and two test files. None of them touches any
  STRATA_NC_* variable, and no request-level key or header reaches this gate. A per-forward read of an env var that the
  server never rewrites returns the same value for every request of a process, so all legs of one boot run the
  same kernel no matter what the shell exports between them. The per-forward placement is still right for the
  reason it was asked for (it keeps the read off the launch path and out of a function-static); it just cannot
  buy a pair on its own.
  What is reachable, and what this plan now specifies: THE A/B IS TWO BOOTS. One boot with
  STRATA_NC_MXFP4_FIXED_TRIP=1, one boot with it unset, same binary, same config, same leg shape, and the
  two compared with the boot-to-boot spread in front of them, exactly as 11.1 already requires for the width
  legs. That is the recommendation the Oracle made and it is what 11 and 11.1 now say. Nothing in a serving
  process can switch this flag at request time, so no leg table may show a step-1 pair as same-boot.
  The one thing that would change this, stated so a later lane does not have to rediscover it: a real
  request-level switch (an API field or header, threaded to Impl like opts_.read_pipeline already is) would
  restore the same-boot pair. That is a serving-API change, not a kernel change, it is out of scope for step 1,
  and the plan does not ask for it. If one ever lands, 11's two-boot rows become one boot's legs and
  nothing else in this file changes.
  Consequences that must be written into the leg evidence, because they are the price of a two-boot pair:
  - the rule-45/46 regime's same-boot preference cannot be honoured for step 1. Say so in the run note instead
    of implying a pair that does not exist; the alternative would be a serving-API change, which the operator
    has not asked for.
  - the boot-to-boot spread must be measured, not assumed. 11 already keeps wide_a / wide_a2 (two control legs,
    same boot) as the noise floor; with two boots the comparable number is a control boot and a treatment boot
    run back to back, and the spread between them is the error bar on the 2.07x claim.
  - a boot is also a page-cache and swap state, so the two boots are alternated (control, treatment, control)
    as separate processes rather than one long session, and 0.2's boot-state confounds are named in the report
    as usual.

5.2.2 The same reasoning applies to the step-2 gate (6.1) and to the width flag (7.1), and after N3 the
  conclusion is the same for all three: EVERY leg of every step in this plan is a TWO-BOOT leg. There is no
  same-boot arm for a kernel selection either, because the environment is not rewritten between requests
  (5.2.1), and there is none for the width because STRATA_NC_MXFP4_GROUP_TOKENS changes the emitted groups and
  the staging and is read at load. What differs between the steps is only why: the two kernel flags are read per
  forward and could in principle be flipped by a serving-API switch that does not exist, the width could not be
  flipped at all without rebuilding the batch.
  This is the section that changed most from revision 3, and the change is a simplification: the plan no longer
  has to reason about a per-forward switch, only about how a two-boot comparison stays honest (11.1's
  alternation, 11's control repeat legs, 0.2's boot-state confounds).

5.3 Bit-identity argument, which is what makes the two arms comparable at all once the pair is two boots
  (5.2.1). The fixed body and the default body are the two arms' inner loops, and nothing in either changes
  any arithmetic:
  - same 8 chained fmaf in the same order into acc[m]: HEAD nc_kernels.cu:4081-4082 (w1), :4169-4170 (w2);
    the same two lines in the tree's four grouped kernels (grep 'acc[m] = fmaf(w0, x0.x').
  - same k-block order and stride: w1 stride 8 at HEAD :4033, w2 stride 32 at HEAD :4121.
  - same xor-tree reduce at HEAD :4090-4092 (w1) and :4177 (w2); same output address at HEAD :4094 and
    :4179-4181 (grep 'shfl_xor_sync' and 'inter_out[(int64_t)(grp.tok_offset').
  Only the control flow changes, and only for tokens that are not in the group, so per-expert partials stay
  bit-identical and the change is not a rounding change. That is what makes a two-boot pair interpretable:
  since the arms cannot differ numerically, every difference between the boots is time, and the pair needs no
  tolerance, only the boot-to-boot spread (5.2.1). It also means the parity gate of 8.2 is an assertion about
  the fixed body against the default body on identical inputs, not a tolerance anyone has to negotiate.
  One thing this argument does NOT cover, and it is worth saying because it is easy to assume otherwise: the
  two bodies' identical numbers do not make them equally fast, and WHICH body actually ran cannot be inferred
  from a correct result. That is exactly why 8.4's missing test matters - today the fixed body is bit-identical
  and never invoked, so a green suite proves the default path, not the step.

5.4 The edits, and what the tree now does with each. Revision 3 wrote this as the checklist for two edits the
  lane still owed and named them as outstanding; both are now in the tree, and the third item is the part the
  lane got right for a reason it measured and this plan did not predict. Read the list as a REVIEW checklist:
  each line is what must be true, then what the tree does.
  w1 kernel (k_mxfp4_w1_act_grouped, HEAD :4008-4098, with its step-1 twin k_mxfp4_w1_act_grouped_fixed;
  both move by hundreds of lines between readings, so re-anchor by symbol name and take the numbers below as
  the shape of the change, not as locators):
  - the clamp: LEAVE IT. 'grp.count < 8 ? grp.count : 8' stays byte-identical in step 1 (R3). No new max
    constant, no GMAX.
  - s_toks: delete it from w1 (preferred) or leave it exactly as it is. Its fill is 'if (threadIdx.x < cnt)
    s_toks[threadIdx.x] = ...' and today the array is only ever read for m < cnt, so it is already safe at
    width 8, and the tree's fixed kernel still carries it. Deleting it is safe because the ids can
    come straight from the global table at an offset the block already has, which is the form the masked body
    needs anyway:
      const int ti = (m < cnt) ? (grp.tok_offset + m) : grp.tok_offset;
      ... __ldg(latent_in + (int64_t)group_tok_ids[ti] * latent_dim) ...
    Everything about the TAIL INIT that revision 2 warned of still holds and is restated because it is the
    trap that kills the step: do NOT write s_toks[m] = s_toks[0] for m in [cnt, 8); that reads LDS threads
    cnt..7 never wrote in this block, so the value is whatever the previous CTA on the CU left there, which is
    an out-of-range token id and can differ per launch (which also makes 8.2 (a)'s "max abs diff == 0"
    unreproducible as well as wrong). Do NOT add a barrier after the fill either: the blocks with
    'row >= inter_dim || cnt <= 0' have already returned, so a second barrier deadlocks the survivors. Keep the
    ONE existing barrier (the __syncthreads right after the s_toks fill) and put nothing after it. And do not
    read past cnt through the id array as a shortcut: d_task_tok is sT*K wide, so group_tok_ids[tok_offset + m]
    for m in [cnt, 8) is in bounds memory and out of range as a TOKEN ID, the same fault one indirection later.
    The folded select above is the whole fix: grp.tok_offset and cnt are uniform, so the duplicated read of
    token 0 is in range, its acc[m] is discarded by the store mask, and there is no uninitialised LDS read and
    no dependence on a previous CTA.
  - the token loop (HEAD :4073-4083): ONE unrolled body over m in [0,8) with NO break, for EVERY group.
    There is NO dispatch and there is NO slow body (R2), because 1.1 shows a dispatch leaves every partial group
    on the old path. The tail is handled by the store mask and the folded index select, and nothing else.
    WHAT THE TREE DOES: this is satisfied. The fixed kernels contain no 'if (cnt == 8)' at all; the wrapper
    revision 3 asked to delete is gone. w1 masks the LDS index instead of the token id
    ('smv = (m < cnt) ? m : 0', then s_toks[smv]) and w2 masks the task row
    ('ti = (m < cnt) ? (grp.tok_offset + m) : grp.tok_offset'). Both are the same trick at a different level
    and both are legal: w1 keeps s_toks and re-reads slot 0, w2 re-reads row tok_offset, and in both cases the
    duplicated acc[m] is dropped by the epilogue's 'if (m >= cnt) break' - which the tree also still has and
    which is correct, because it is a store predicate now rather than a k-word-chain control, as the next line
    says.
  - the epilogue (HEAD :4086-4097): for m in [0,8), a store predicate evaluated once per m, not the
    per-k-word chain the compiler builds today. The tree keeps 'if (m >= cnt) break' at the head of the
    epilogue loop, in both the original and the fixed kernels, and that is correct as it stands: it sits
    outside the k-block loop, it is evaluated once per m, and 'continue' vs 'break' makes no difference because
    cnt is uniform and m ascends. This is worth no modelled gain and not worth racing the owning lane for.
  Same edits in w2 (k_mxfp4_w2_accum_grouped, HEAD :4100-4184, with its twin
  k_mxfp4_w2_accum_grouped_fixed): clamp unchanged at HEAD :4112-4113, loop :4160-4171, epilogue :4174-4183.
  w2 has no s_toks: it reads
  group_tok_ids[grp.tok_offset + m] and group_weights[grp.tok_offset + m], so it uses the same
  'ti = (m < cnt) ? tok_offset + m : tok_offset' select, for BOTH the id and the weight - which the tree's
  fixed arm already does.
  Application-time note, and it is a real collision rather than a formality: the parallel lane's epilogue
  already computes 'v = s * group_weights[...]' and either stores it to a partials row or atomicAdds it, and
  that store now appears in the batched kernel and in all four grouped kernels (grep 'if (partials) partials['),
  so any change here touches the same two loads that lane owns.
  The store form is the same in both arms and in both kernels ('if (m >= cnt) break' plus the folded select),
  which is the shape 5.4 asks for; the difference between the arms is confined to the k-word body and that is
  what makes their bit-identity argument (5.3) hold. What must NOT happen is a third variant appearing:
  whichever form survives, the select and the store mask have to be in the same function, in the same commit,
  by the lane that owns the file (rule 4).
  - Do NOT unroll the u-loop (HEAD :4037) together with m. At width 8 that is 8 x 4 = 32 bodies rather than
    128. And the m-unroll is NOT 8 either: WHAT THE TREE DOES is '#pragma unroll 2' over m, and the lane
    recorded why in the code - a full unroll of 8 needs more than this machine's 64 VGPR and spills 296 B,
    while unroll 2 lands at 45 VGPR with no spill. That is a measured correction to this line, not a
    preference, and 5.5's expected-figure section below inherits it: the 2.07x model was counted per body over
    8 tokens and does not assume the bodies are issued in one unbroken straight line, but the number a leg can
    reach is bounded by whatever the scheduler actually does with an unroll of 2.

5.5 Expected. A MODEL figure, not a measurement, and stated for the width step 1 actually runs at. One part of
  it is now read from the object rather than modelled, and that part is stated first because it is the part
  that cannot be argued with:
  a per-token cost of ~28 instructions against today's predicated body (2.3 withdrew revision 1's 60.5 as an
  exact figure but keeps the >3:1 predication-to-FMA ratio as the reason), i.e. 2.07x on the (row, u) total
  (10,080 -> 4,880, table 2.4). Because the body was counted at width 8 (5.1, 1.1), that ratio is the one the
  measurement can reach; revision 2's arithmetic, applied to a 32-wide unroll at an 8-wide group, would not
  have. The step's own success bar is not this number: 11 fixes it at >= 1.8x on the [nc-moe] stage timer.
  MEASURED, from the object the lane built (out/nemochonk_wider_step1_20261230/, read with its own
  kernel_resources.py): the fixed pair uses FEWER registers than the default pair, 45 against 50 and 52, with
  zero spills in all four, and it is SMALLER in instructions, 1011 and 968 against 1302 and 1258. So the
  predicted "small DROP" happened and the register risk in 10 does not apply at width 8. Two cautions on
  reading those numbers: they are one build on one compiler, and they are the numbers for the SINGLE masked
  body - the full-unroll variant measured 296 B of spills and 2079 instructions, which is the trap the unroll
  depth avoids (5.4).
  What remains a model is the 2.07x itself, and it is now conditional on something narrower than R2: R2 is
  satisfied, so the measured gain no longer sits between today's number and 2.07x for that reason. It can still
  fall short if the real body is latency-bound behind the LDG rather than issue-bound, which is 10's first row
  and the reason the [nc-moe] stage timer is the arbiter (4).

6. STEP 2: A3, READ THE EXISTING f32 IMAGE

  The image already exists and is already exact: nc_engine.cu:5688 allocates d_latent_in_f32 (sT x L floats),
  :2967 fills it with nc_bf16_to_f32(d_latent_in_row, d_latf, T*L). On gfx906 both the widen in the kernel
  (nc_kernels.cu:117-128: (pair & 0xFFFF) << 16, pair & 0xFFFF0000) and k_bf16_to_f32 (:677-698, via
  nc_bf16_to_f32_dev :93-101) are the same shift of the upper 16 bits, so f32[i] == widen(bf16[i]) for every
  element. A3 therefore cannot change a single bit.
  Design sec 13 lists "the f32 image is not filled on some path" as a high, silent-wrong-result risk. That is
  now answerable from source: :2967 runs before the 'if (superchunk_defer) return;' at :2969, so the deferred
  super-chunk path fills it too; the only path that does NOT use d_latent_in_f32 is the decode packet, which
  redirects d_latf into d_router_d2h at :2951 and only exists at T <= 6 (:2945, SINGLE_D2H_MAX_T at :569).
  The grouped kernels are only reached when T > 1 or in a super-chunk visit (plan.use_grouped_gpu at :3058),
  and at T <= 6 the packet branch is live, so the two must be kept disjoint: state in the code and the test
  that the f32 pointer is only passed when '!(single_d2h)'.
  There are TWO single_d2h definitions and they are not the same expression: :2945 (where d_latf is chosen)
  requires superchunk_row == 0 && !superchunk_defer, and :3065 (where the dispatch chooses) requires
  sc_rows <= 0. For the grouped path they agree, because a super-chunk row visit has sc_rows > 0 and is also
  deferred or non-zero-row, so both say false; that is why the disjointness above holds today. The rule for
  the implementer is therefore: do not re-derive either condition at a launch site. Pass the node's own
  'd_latf == g.d_latent_in_f32' fact down, or pass g.d_latent_in_f32 only from the same branch that set
  d_latf, so a later change to either condition cannot silently hand a peer/packet buffer to an f32 kernel.

6.1 The switch: STRATA_NC_MXFP4_F32_ACT. No gate is landed for A3 yet, so this subsection fixes the name and
  the two properties that matter; its lane may pick the polarity.
  - NAME: STRATA_NC_MXFP4_F32_ACT. Do not fold it into STRATA_NC_MXFP4_FIXED_TRIP: the two steps are measured
    separately (11), so one flag cannot carry both.
  - LIFETIME: read ONE PER FORWARD, beside the step-1 gate and the same way (5.2). Not a function-static,
    not a load-time constant. A3 selects a kernel instantiation (a template or a twin kernel; step 1's lane
    chose the twin) and changes no allocation, so a per-forward read is free. Note what this does NOT buy,
    because revision 3 claimed it did and the Oracle's N3 corrected it: a per-forward read of an env var that
    nothing rewrites between requests yields the same value in every request, so A3's pair is TWO BOOTS as
    well (5.2.1, 11.1). The lifetime is still required - it keeps the read off the launch path and out of a
    static - it just is not what makes a comparison possible.
  - POLARITY: this plan writes the opt-out form for A3, a literal STRATA_NC_MXFP4_F32_ACT=0 meaning off, on
    the argument that 6's bit-identity makes the two arms numerically identical and only a test needs to turn
    it off. That differs from step 1's opt-in, deliberately and harmlessly: what must match between the
    two is the lifetime, not the default. If A3's lane prefers step 1's opt-in convention, invert this
    paragraph, 3's flag table and 11.1's legs together; nothing else depends on it.
  - It does NOT replace the '!(single_d2h)' disjointness rule below: the gate can turn A3 off, it can never
    turn it on where the f32 image is not the buffer being used.
  Because A3's body is already selected by a compile-time flag 'bool F32' in the design, the gate chooses the
  instantiation, so the OFF arm costs no second source of truth. Follow step 1's shape (a twin kernel
  per arm) or a template; either way both arms' vgpr counts must be readable in one object (2.1), which is
  what 2.1's recipe is for.

  Edits:
  - nc_kernels.cuh:310-315 (w1) and :317-327 (the grouped pair, verified in the tree at 00:28): they gain a
    trailing 'const float* latent_in_f32 = nullptr'. Defaulted, so the four existing test call sites
    (nc_unit_test.cpp:435, :1347, :1777-1778, :1830-1835) compile unchanged. The grouped pair already carries
    the other lane's trailing 'float* partials = nullptr' (:327), so the f32 pointer goes AFTER it; agree that
    order with that lane, as 0.2 (c) requires.
  - nc_kernels.cu:4008-4013 (w1) and :4100-4106 (w2 signatures are separate): template the kernel on
    'bool F32' and pass both pointers; instantiate twice and select at :4690-4710 (tree :4925-4931, moving).
    Two instantiations, one source of truth for the math, and the instantiation is what
    STRATA_NC_MXFP4_F32_ACT chooses.
  - nc_kernels.cu:4076 and :4164: two float4 loads instead of one uint4; delete the four
    nc_bf162_to_f32x2_dev calls at :4077-4080 and :4165-4168.
  - Launch sites, all four: :3537 peer (PASS NULLPTR, ruling P5), :3628-3629 super-chunk route (inside
    launch_superchunk_experts), :3891 chunk-major grouped, :3984-3987 cold staged. The cold staged one carries
    a 'cold_grp.use_tc' argument today, so the new f32 pointer goes after it; that is also the site whose
    group cap 7.1 has to fix, so do both in one edit. On this box the cold staged site is not a courtesy
    fix-up: 7.2 shows it is the 25.1 %-of-wall path (cold_read_ms 23.2 s in a 92.3 s chunk).
  - The super-chunk route rebases by row: launch_superchunk_experts does not have the row offset, but
    d_latent_in_f32 is S-wide and indexed by S-local token ids exactly like d_latent_in (:3585 comment), so
    the same pointer works with no offset arithmetic. Confirm this in the test, do not assume it.
  - Peer device: RULING P5, decided: peer A3 is OFF, pass nullptr. PeerCtx has only d_latent_in bf16 (:846) and
    its input arrives as h_latent_in_ring filled by nc_f32_to_bf16_cpu(h_latf, dst_bf16, n_lat) at :3465, i.e.
    from the f32 host copy, then one H2D of bf16. Skipping A3 leaves the existing bf16 widen in place, which is
    bit-identical by the argument above, costs the peer nothing and needs no new allocation. The rejected
    alternative (a p.d_latent_in_f32 allocation at :6309 and H2D of T*L*4 instead of T*L*2) doubles that ring
    copy for no exactness gain. Do not implement the alternative "for symmetry"; it is ruled out.
    Note the peer is also the one site where 'T >= 32 && nc_tc_ok(peer.sm_version)' (:3541) can differ from the
    main GPU's, so keep its argument list identical to the main path's to avoid a second divergence.
  - Cost that must be measured, not assumed: the activation slice per group goes 12 KB bf16 -> 24 KB f32 at
    G=8 (48 KB -> 96 KB at G=32), so L1 residence is lost in both formats at G=32 and the redundant reads
    across a group's CTAs become L2 traffic. A3 trades 16 integer ops per token for one extra 128-bit load and
    one more level of cache pressure. If A3 measures flat, the answer is that it is bandwidth-bound, not ALU.

7. STEP 3: WIDTH, BEHIND A FLAG, DEFAULT 8

7.1 The cap and the flag.
  - engine/include/strata/nemochonk/nc_grouped_tokens.hpp:17-18 (verified, and unmodified in the working tree,
    so these numbers do not drift): keep nc_mxfp4_grouped_tokens_non_tc = 8 as the default, add
    nc_mxfp4_grouped_tokens_non_tc_max = 32 (what the arrays hold). Do NOT change the default in this step, so
    the shipped path stays exactly as it is (repo AGENTS.md: a new feature is opt-in and the default path stays
    byte-identical; rule 12).
    The max constant is introduced HERE and only here. Step 1 (5.1) does not touch this header and does not
    name the constant: it runs at 8 with the clamp and the arrays it already has. If step 1's commit adds
    nc_mxfp4_grouped_tokens_non_tc_max or widens acc[]/s_toks, step 1 has been implemented as step 3 and the
    2.07x it is supposed to measure is measuring a different kernel.
  - :28-32 nc_plan_mxfp4_grouped gains a third parameter with a default:
    nc_plan_mxfp4_grouped(bool tc_shape, bool tc_ok, int non_tc_tokens = nc_mxfp4_grouped_tokens_non_tc),
    clamped to nc_mxfp4_grouped_tokens_non_tc_max. Every existing call site keeps compiling and keeps 8.
  - The width the flag accepts is {8,16,32} and GMAX is 32. That is now consistent everywhere in this file
    (2.2, 5, 7.1, 11) after the P4 ruling. Revision 1 was internally inconsistent here: this section and §12
    said 32, while 2.2's table and the measurement plan still carried a G=64 row and a wide_f_16k_g64 leg.
    64 is not reachable: nc_mxfp4_grouped_tokens_non_tc_max is what both grouped kernels size acc[] by, the
    estimate for it (~100-110 VGPR) sits against the 128 that (128,4) allows with nothing left for unrolling,
    and per P4 no width above 32 is worth a leg until the wave count for 16 and 32 is on record. If a later
    lane does want 64, it needs its own max constant, its own vgpr read-back and its own note; do not get
    there by widening the {8,16,32} parse.
  - nc_engine.cu: read the value once, in the shape of the existing env helper nc_stream_stats_env (:57-62):
    static, cached, STRATA_NC_MXFP4_GROUP_TOKENS in {8,16,32}, anything else falls back to 8 and logs once.
    Read at load and stored on Impl beside sc_tokens (:2427), not at every dispatch.
  - nc_engine.cu:3271-3273: base_gpu_g stays the K-quant 4/8 rule; max_gpu_g and max_peer_g become
    mxfp4 ? group_tokens : base_gpu_g, still ANDed with the TC 64 rule for TC shapes. :3278's gcap clamp stays
    as it is, and 40 B per group record is unchanged, so nothing in the staging changes.
  - EDITING :3271-3273 IS NOT ENOUGH, and this is the single most likely way to ship a flag with no effect.
    Only the CHUNK-MAJOR path builds its groups from max_gpu_g. The second cold path (the chunk-major staged
    executor) and the super-chunk path both take their cap from nc_plan_mxfp4_grouped directly, at
    :3906-3908 (cold_grp in the chunk-major executor, max_cg = cold_grp.max_tokens at :3909) and at
    :3685-3687 (:3690). They pass no width, so they keep the default 8 whatever the environment says. Add the
    call site explicitly in the same commit: either give both a
    'nc_plan_mxfp4_grouped(mxfp4_tc_shape, nc_tc_ok(g.sm_version), group_tokens)' or route them through the
    same max_gpu_g value the planner already computed, and add a test that the emitted
    'grp.count' at those two sites is not 8 when the flag is 16. Without that, 7.2's "what moves at each call
    site" is true only for :3891.

7.2 What actually moves at each call site.
  - :3537 peer, :3891 chunk-major grouped, :3984 cold staged: plan.n_gpu_groups (and n_peer_groups) is built
    from max_gpu_g at :3315-3329, so a wider cap emits fewer groups with larger counts, and grid.y drops from
    T*K/G. At chunk 8192 that is 10,240 -> 2,560 groups per layer at G=32. No launch-count change: chunk-major
    issues one pair per layer regardless, so the design's "120 launches saved" does NOT apply to the leg that
    was actually measured (the 120k leg is chunk 8192 with S=0).
  - :3628 super-chunk route, and :3685-3690 / :3906-3909 cold plan: these are the only places where the
    design's batch arithmetic holds, because grp_cap = min(SC_GROUP_BATCH=256, row_cap) at :3648 splits the
    visit into batches. There it is 80 -> 20 batches per layer at S=16384, 60 fewer pairs of launches and
    180 fewer memcpys (:3605-3608 copies groups, tok, wt). State plainly in the commit that this is a
    super-chunk-only effect and that the super-chunk itself measured 9.8-12.6 % SLOWER with a 154-experts-per-
    card residency loss (out/nemochonk_window_20261229_nemochonk_superchunk_stream_stats_and_rocblas_table_w2/
    window_summary.txt sec 1 and 7). It is not a reason to do this work and must not be sold as one.
  - The cold paths are LIVE ON THIS BOX, and revision 1's "they cannot run at all, they are dead code here"
    was false. Corrected, from source plus the W2 logs:
    (a) use_pcie_cold itself is false on HIP, because it requires nc_tc_ok at :3308-3312 and nc_tc_ok is
        false on HIP (:42-48). That part of revision 1 was right.
    (b) The stage does not depend on it. :6116 sets host_budget_stage when --host-experts-gb > 0,
        :6118-6128 forces enable_cold_stage = true with cold_min_t = 32 whenever the budget flag is set and
        the perf path did not already enable it, and :6173 stores it. There is no nc_tc_ok in that branch, and
        :6121-6124 makes STRATA_PCIE_COLD_PREFILL=0 a hard load failure when the flag is set, which is the
        opposite of dead code.
    (c) plan.cold_pcie is filled at :3358-3360 for every expert that is not host-resident, independent of
        use_pcie_cold, so a streamed expert always lands there.
    (d) The executor runs it: :3902 'if (sc_rows <= 0 && !plan.cold_pcie.empty())' and :3984-3987 the launch
        with cold_grp.use_tc, which on HIP is false, i.e. the non-TC grouped kernels this plan rewrites.
    (e) It ran, measured: the W2 boot used '--host-experts-gb 22 --chunk 8192'
        (out/nemochonk_window_20261229_..._w2/w2_env.sh:5 and RUN_ORDER.txt:47 both set it) and
        b2_s0_engine.log:12 reports cold_experts=6412 cold_read_ms=23216.104 inside
        chunk_wall_ms=92310.004, then :15 reports cold_experts=10705 cold_read_ms=37154.317 inside
        chunk_wall_ms=156940.170 on the 16k leg. That is 6412 expert reads over 23.2 s inside one 92.3 s
        chunk, i.e. 25.1 % of that chunk's wall; the sibling counter active_read_ms=23739.982 with
        read_share_pct=25.72 (active_read_ms/wall, not cold_read/wall) bills the same reads, and it is the
        single largest billed item in the prefill. This path is where that cost is.
    What follows for this plan: the cold staged executor is not a CUDA-only consistency chore, it is the hot
    path on the box being measured, so 7.1's missing call site (above) is a correctness requirement of the
    flag, 8.2 (e) has to include it on HIP, and 11's legs are already running with the budget flag that
    enables it. Raising the non-TC constant also changes CUDA behaviour for odd-shaped MXFP4 models that miss
    the TC path at nc_kernels.cu:4687, which is a second, independent reason the default stays 8.

7.3 Leave alone, explicitly (ruling P6): the K-quant branches NcMxfp4GroupedPlan{(L > 1024) ? 4 : 8, false} at
  :3686 and :3907 (they feed nc_kquant_kernels.cu, whose token loops are fixed at 8 at :1229-1230 and :1323-1324);
  the CPU pool's 8-token split at :3391-3392 and nc_cpu_mxfp4.hpp:40-41 (count 1..8, token_idx[8]); the TC
  kernels (nc_kernels.cu:4249-4700, s_toks[64] at :4265/:4379/:4477/:4595). The design's step 2 says the same; it
  is restated because the flag name invites widening them, and because 7.1's new requirement (the cold and
  super-chunk call sites must learn the flag) makes it easy to sweep the K-quant branches along with them.
  Those two branches are chosen by 'm.is_kquant' before nc_plan_mxfp4_grouped is called at all, so they cannot
  be widened by the flag by accident; keep it that way.

7.4 Launch bounds. Leave __launch_bounds__(128, 4) at :4008 and :4100 UNCHANGED at every width. 2.2 shows the
  bound allows 128 vgpr/lane and the worst estimate the plan now plans for (G=32, ~74-80) is well under it, so
  the bound is not binding and it is not what costs the occupancy at G=32: the register file is. Tightening it
  to (128,2) or (128,1), as the design's table proposes, can only lower the vgpr budget and is exactly the
  wrong move for a kernel this LDG-latency bound. Keep the bound, read vgpr_count back, and if G=32 does spill,
  drop the width rather than the bound. (Revision 1 wrote "the worst estimate is ~110" here, which was the
  G=64 row; with 64 out of scope the headroom is ~48 VGPR and this section is no longer near a cliff, but the
  read-back rule is unchanged.)

8. CORRECTNESS GATE

8.1 The sha gate is dead, and this is a rule-55 finding already on record, not a new one.
  out/nemochonk_window_20261229_nemochonk_superchunk_stream_stats_and_rocblas_table_w2/window_summary.txt
  section 6: two same-boot warm greedy runs of the UNMODIFIED control binary (sha 558f2c9b) gave different
  outputs, g5_b1_a and g5_b1_b, first difference at character 0, cached_tokens 0 on all three runs. The same
  happened on the new binary (g5_b2_a/b). The window records it as baseline non-reproducibility, suspicion
  pointed at the sampling path rather than the GEMMs, and stops making any sha claim anywhere.
  So the task's "baseline warm-sha check first" is answered: it ran, it failed, and it is a baseline bug.
  Ruling P3 fixes the split of work: the non-reproducibility is a SEPARATE rule-55 lane with its own
  investigation (journal/nemochonk_temp0_nonreproducibility_investigation_20261229.md) and it has no sha gate
  in this lane at all. Neither this plan nor its tests may wait for that lane, and neither may they claim a
  sha. The consequence for this plan is that the gate is 8.2 (a) below, and the end-to-end comparison must be
  cos/KL/tokens like the TC path, never a sha, until that bug is fixed on its own lane.

8.2 The gate that is both provable and testable.
  (a) Per-expert partial equality, G=8 vs G=16 and G=8 vs G=32 on identical inputs: max abs diff == 0 on
      inter_out, and max abs diff == 0 on the w2 store, per 8.2 (a1) below. Proof of the inter_out half, each
      step from source: tokens are partitioned into groups, never duplicated (:3315-3329, count = min(max_g,
      remaining) at :3315-3316); a token touches only its own acc[m] (:4073-4083, :4160-4171); acc[m] sees the
      same k-block sequence in the same order at any width (:4033 stride 8, :4121 stride 32, identical 8-fmaf
      chain at :4081-4082); the epilogue writes the ABSOLUTE token row: inter_out at grp.tok_offset + m
      (:4094), and the w2 store at group_tok_ids[grp.tok_offset + m] (:4179-4181); so the address does not
      depend on grouping; and the atomicAdd count per (token, row) is K at any width, one per expert that
      routed the token, because a wider group never merges two partials for the same address.
  (a1) How the w2 store is observed, which revision 1 left unanswered. At HEAD, s * wt exists nowhere:
      k_mxfp4_w2_accum_grouped computes 's = warp_reduce_sum(acc[m])' and passes 's * wt' straight into
      atomicAdd(&latent_accum[...]) at :4179-4181, so no buffer ever holds it and "max abs diff == 0 on s * wt"
      cannot be measured from the existing harness. The working tree fixes exactly this, by accident of the
      other lane's design: its epilogue is 'const float v = s * group_weights[...]; if (partials) partials[(tok_offset + m) * latent_dim + row] = v; else atomicAdd(...)'.
      There are three copies of that store now (the original at :4404, the fixed twin at :4610, and the batched
      kernel at :4203), and all three move, so re-anchor by the 'if (partials) partials[' line rather than by
      number. So the harness for this gate is:
        one group per expert (a single group whose count is the whole token list), one expert at a time, the
        partials pointer non-null, latent_accum zeroed and unused.
      Then partials is a plain per-(task row, latent row) buffer with no atomics and no K-way sum, and the 8-vs-32
      comparison is a bitwise compare of two such buffers. If step 3 is implemented before that lane lands,
      the same buffer has to be added to the HEAD version first (a one-line optional output parameter, not a
      gate change) or the w2 half of the gate is simply not testable and must be said so, not promised.
  (b) What is NOT invariant, state it in the commit: the interleaving ORDER of the K experts' float atomicAdds
      into latent_accum. A wider group shrinks grid.y (:4701 and :4707 launch with n_groups in y), so block
      scheduling changes and two experts' partials for one address can arrive in a different order. Float
      add is not associative, so the sum can differ in the last bits. This nondeterminism already exists at
      G=8, which is exactly what 8.1 measured. Gate per-expert partials, not the merged sum.
  (c) Tail coverage, and the case set has to be legal for the width it runs at. Revision 1 asked for
      grp.count in {9, 16, 17, 32, 33}, but 33 cannot exist once GMAX is 32: the kernel clamps
      'cnt = min(grp.count, GMAX)' at HEAD :4021 (w1) and :4113 (w2), so a 33-token group is silently a
      32-token group plus one dropped token, and "every token appears in the output" then fails by construction,
      no matter how correct the code is. The emitter never makes one either: HEAD :3315-3316 emits
      count = min(max_g, remaining), so every count is <= max_g. So:
      - the kernel case set is grp.count in {9, 16, 17, 31, 32}: every value the kernel can actually be handed
        at GMAX=32, including both sides of each interesting boundary, plus the pre-existing {4, 8} from
        :1272-1365 and :383-452;
      - a group wider than GMAX is NOT a kernel case, it is an EMITTER case, and the test belongs on the
        emitter: assert that a 33-token expert bucket at G=32 is split by :3315-3329 into 32 + 1, that the
        split is emitted in order, and that the second group's tok_offset is 32. That is where the "every
        token appears" property lives.
      The property to assert stays "every token appears exactly once"; the case that proves it moves from the
      kernel to the emitter. Today the kernel silently drops tokens past 8 (HEAD :4021, :4113, the clamps), and
      after step 1 the masked tail is the new risk (5.4's tail rule).
  (d) A3: same harness, f32 buffer filled by nc_bf16_to_f32, expect diff == 0 on inter_out and on the w2 store.
      The peer is excluded by ruling P5 (pass nullptr, keep the bf16 widen there) and 6 gives the bit-identity
      argument; assert on the peer that the f32 argument is null, not that the numbers match.
  (e) Every path, not on paper: chunk-major, super-chunk (S > chunk, two sub-chunks), cold staged (which per
      7.2 runs on HIP here, so it is NOT CUDA-only: it is the 25.1 %-of-wall path in the W2 logs), and peer
      (expect A3 off there, P5).

8.3 Test files and the exact cases to clone.
  - engine/src/nemochonk/nc_unit_test.cpp:1712-1855 at HEAD is the 8-vs-64 template (grep
    'test_mxfp4_tc_grouped_parity' to find it in the tree, which moves it - :1739 at 01:25): reference groups
    built in 8-token slices at HEAD :1767, a cos gate at the end (HEAD :1854). Revision 1 called the skip at :1713 a "CUDA-only skip" and then claimed the template
    "already runs the non-TC path and needs no new scaffolding". On this box that is FALSE, and it is the one
    place revision 1 would have wasted the whole step:
      the guard is '#if defined(STRATA_USE_HIP) ... printf("skipped on HIP"); return true; #endif' at
      HEAD :1713-1716, i.e. a PREPROCESSOR early return that precedes the body (in the tree it is the two
      lines right after the function opens, e.g. :1740-1743 at 01:25), including the use_tc = false reference
      arm at HEAD :1777-1778 and the saturated 64-group arm at HEAD :1830-1835. On a HIP build the whole test
      is compiled to "pass" without touching a kernel, so cloning it as 8-vs-32 and tightening the bar would
      produce a test that reports green on gfx906 having run nothing. That is worse than no test.
    Two legal ways out, pick one and say which in the commit:
      (i) clone and DROP the HIP skip: the non-TC grouped kernels, their 8-token reference slices and the
          use_tc = false arm are exactly what runs on gfx906, and only the TC half (use_tc = true, the
          nvcuda::wmma kernels) is CUDA-only. Keep a skip around the TC arm only, and the new test then runs
          its non-TC halves on HIP, which is the point;
      (ii) preferable if the TC arm is wanted untouched: a NEW test with no HIP guard at all, non-TC only
          (use_tc = false both arms, G=8 vs G=16 and G=8 vs G=32), so its existence does not depend on how the
          TC test is guarded and the two cannot drift.
    Do not do the third thing revision 1 implied, which is to leave :1713 as it is and trust that its
    reference arm "already runs".
    There is also a SECOND skip in the clone's way, HEAD :1717-1721 (a few lines below the first in the tree,
    grep 'nc_device_has_bf16_tc' inside that function), and on this box it fires too: dropping only the
    preprocessor guard is still not enough. nc_device_has_bf16_tc reads NcDeviceCaps::bf16_tc, which
    nc_classify_device sets from 'sm >= 80' and then clears for any gfx900/902/904/906 name
    (nc_arch_policy.cuh:45, :52-54), so on gfx906 it is false and the clone would skip at :1717 with
    "skipped on sm_90". Both skips are about the TC kernels; neither has anything to do with the non-TC
    grouped pair. So option (i) means removing this guard for the non-TC arms as well, and option (ii),
    a separate non-TC-only test with no guard of either kind, is the cheaper and the safer of the two.
    State in the test's opening comment that it is expected to RUN on gfx906 and that a "skipped" line from it
    on this box is a failure, so a future re-guard cannot pass silently.
  - HEAD :1272-1365 is the w1 non-multiple-of-16 tail (tree :1299-1391 at 01:25; the call that exercises it is
    nc_mxfp4_w1_act_grouped at HEAD :1347), the only existing cover for the partial CTA; it must keep passing
    with the new GMAX. All three functions above are registered in the runner table, so a renamed or re-guarded
    test shows up there even if its body stops running.
  - :383-452 is the 5-token GPU-vs-CPU MXFP4 gate (cos > 0.999999 at :451), unchanged on purpose: if it moves,
    the decode changed and the change is wrong.
  - HEAD :1367-1382 is the plan-constant test (registered in the runner at HEAD :3150-3151, tree :3176-3177) and
    engine/tests/nemochonk/test_host_expert_budget.cpp:449-468 has the CHECK(8) at :451 and the constant check
    at :466; both must be extended to assert the default is 8 AND the max is 32.
  - nc_unit_test currently aborts before its host-budget block on a pre-existing rocBLAS "Handle object
    destroyed while device memory still in use" abort (window_summary.txt sec 6, C6). Fix or work around that
    before trusting a green run, or the new cases will not be reached.

8.4 OWED: a test for the fixed body, because none exists. This is the one item step 1 still owes, and it is a
  test rather than a kernel change.
  The evidence: engine/src/nemochonk/nc_unit_test.cpp:1374 calls nc_mxfp4_w1_act_grouped with NINE arguments
  ('nc_mxfp4_w1_act_grouped(d_x, d_grp, 1, d_toks, d_inter, L, I, clamp_scale, nullptr);'), while the
  declaration in nc_kernels.cuh declares a tenth, 'bool fixed_trip = false'. The default is used, so that call -
  and every other call in the suite - runs the DEFAULT body. Grep 'fixed_trip' in nc_unit_test.cpp returns
  nothing. So the fixed-trip kernels are in the object, are bit-identical by 5.3, and are exercised by zero
  tests; the 45/0 vgpr read in 5.2 is a compiler fact, not proof that the body is correct on gfx906.
  What the test has to do, and it is small because 8.2 (a) already defines the comparison:
  - call the same inputs twice through nc_mxfp4_w1_act_grouped, once with fixed_trip left defaulted and once
    with 'true', and assert max abs diff == 0 on inter_out. That is the whole gate, and it is the same
    assertion 8.2 (a) already makes for a width change, applied to a body change instead.
  - do the same through nc_mxfp4_w2_accum_grouped's launcher, asserting max abs diff == 0 on the w2 store
    (8.2 (a1)'s partials form, one group per expert on a zeroed buffer).
  - run it at a count that is NOT a multiple of 8, because the whole point of the masked body is the tail. Use
    the existing tail cases at HEAD :1272-1365 (tree :1299-1391 at 01:25, moving) rather than inventing new
    ones: a count of 9
    and of 5 exercises the duplicated slot and the store mask on the same inputs the default arm already
    covers. A count of 8 as well, so a full group is not the only case.
  - registration: the runner table is where a new function must appear or it will silently not run, which is
    exactly the failure mode this subsection exists to prevent. Find the row by name: grep the function's own
    name in nc_unit_test.cpp and the pair of hits at the bottom of the file is the registration (they read
    :3461-3462 and :3469 at 01:25).
  Do not attach this to the TC parity test (8.3): that test is skipped on this box by two guards, and the fixed
  body is non-TC, so borrowing its scaffolding would reproduce the "green having run nothing" outcome 8.3
  describes. Either extend the existing non-TC w1 tail test with a second call, or add a small unguarded
  function beside it.
  Until this lands, every claim this plan makes about step 1's SPEED is about an object read, and every claim
  about its CORRECTNESS is an argument from source (5.3). That is sufficient to keep working; it is not
  sufficient to promote, and the report that accompanies a promotion must say the fixed body was untested.

9. EXPECTED GAIN, AND WHAT IT IS WORTH IN tok/s

  Per chunk at the measured operating point (chunk 8192, ctx 262144, the l9a_120k leg:
  out/nemochonk_window_20261229_prefill_config_bundle_w1/legs_table.csv, 106.6 tok/s, 1134.8 s for 14.65
  chunks), converting a stage speedup s into tok/s as the design does:
  new = 106.6 x 76.85 / (76.85 - stage x (1 - 1/s)), with stage = MoE seconds per chunk.

  | step | ALU-bound speedup | saved s/chunk at stage 8.33 | tok/s (stage 8.33) | tok/s (stage 15) | tok/s (stage 20) |
  |---|---|---|---|---|---|
  | width alone G=16 | 1.02 | 0.16 | 106.8 | 107.1 | 107.4 |
  | width alone G=32 | 1.03 | 0.24 | 106.9 | 107.3 | 107.6 |
  | step 1 (mask) at G=8 | 2.07 | 4.31 | 112.8 | 118.4 | 123.1 |
  | step 1 + G=32 | 2.20 | 4.51 | 113.0 | 119.0 | 124.0 |
  | step 1 + G=32 + A3 | 4.31 | 6.41 | 116.3 | 125.5 | 133.4 |

  These are computed from 2.4's corrected totals with the same formula and the same 8.33/15/20 s stage columns,
  and they are MODEL numbers on 2.3's unverified per-token counts; the ruling is P2, keep the ISA figure as an
  UPPER bound and let the [nc-moe] stage timer replace it (4). What they say that does not depend on the exact
  counts: width alone is now worth a tenth of a tok/s at a modelled 8.33 s stage, i.e. unmeasurable, and every
  point of the plan's value sits in steps 1 and 2.

  Read it as: width alone lands far inside the noise of the 120k leg, exactly as the design's own r9 warns
  (within-boot spread was 1.27x on this box); steps 1 and 2 are where the number is. The 8.33 s column is the
  ISA-implied stage and is the one to trust only after [nc-moe] stage_ms measures the real denominator (4); if
  the true stage is 15-20 s the same changes are worth two to three times more tok/s, and if it is 8 s the top
  of the range is 116 tok/s, not 132. 400 tok/s is not reachable from any of this and the report must say so.
  Memory: zero VRAM. d_moe_inter is Tmax*K*I and independent of G (:5692); the group table is sized sT*K and
  unchanged (:5701); the footprint change is step 3's s_toks 32 -> 128 B of LDS per CTA (NOT step 1's: 5.1
  holds step 1 at width 8, so step 1 leaves LDS at today's 32 B or takes it to 0 B if s_toks is dropped), and
  even step 3's growth disappears if 5.4's direct-index form is taken (no s_toks at all), and the table SHRINKS
  in traffic (600 KiB per layer at S=16384) not in size. The cost is registers: ~+24 VGPR at G=32 is the plan's
  own estimate (2.2), taking occupancy from 8 CTAs/CU to 4 and waves/SIMD from 4 to 2, and it is the one number
  in this section that a build reads back in seconds (2.1).

10. RISKS, UPDATED

  | risk | severity | why, and what to do |
  |---|---|---|
  | M1 correction is wrong and width really is 1.24x | medium | the ISA counts are real but 2.3 withdrew the per-token figure they were turned into, and the body may be latency-hidden behind the LDG in the real run. Reading [nc-moe] stage_ms at level 2 settles it before step 3 is written (P2, 4) |
  | the step-1 multiplier is a model, not a measurement | high | 2.07x / 2.16x come from 60.5 -> 28, and 60.5 does not survive a recount (2.3). Revision 1's own pair was 1.91x total / 2.16x per token on a decode term this plan has since cut (2.4); treat 2.07x as the ceiling, take the >= 1.8x bar in 11 as the claim, and let the [nc-moe] stage timer produce the real number |
  | step 1 is implemented as a width change | high | R3: revision 2's step-1 edits wrote acc[GMAX], s_toks[GMAX] and a clamp to the 32 max, which is step 3's work. 5.1 and 7.1 hold step 1 at 8; if its commit touches nc_grouped_tokens.hpp or sizes an array by a max constant, it is the wrong step and its 2.07x measures another kernel |
  | the fixed-trip body is gated behind a dispatch again | high | R2 and 1.1: 'grp.count == GMAX' is false for every partial group and false for every group at width 8, so a fast/slow dispatch leaves the whole measurement on the old body. One body, no dispatch; the store mask and the folded index select are the only tail handling |
  | a same-boot pair is claimed for ANY leg | high, silent | 5.2.1 and 11.1, the Oracle's N3: no env var can be changed between two requests of one engine process (there is no setenv on the serving path and no request-level key), so a per-forward read of a fixed env returns the same value all boot. EVERY pair in this plan is two boots - step 1, A3 and the width alike - and any leg table showing a same-boot step-1 or A3 pair is wrong by construction |
  | a step-1 gate defect is reintroduced as a function-static | medium, silent | 5.2: the tree's reader nc_mxfp4_fixed_trip_from_env() takes no cache and is called once per forward in nc_engine.cu, so the revision-3 defect is fixed. It must stay uncached: a 'static const bool on' would pin the value for the process lifetime. The two-boot leg shape survives this either way (the previous row), which is why the risk dropped from high |
  | the fixed body is in the binary but no test runs it | high | 8.4: nc_unit_test.cpp:1374 passes nine arguments, so the defaulted tenth keeps fixed_trip false and NO test exercises the new body. Write the equality test before promoting, and say in the report that step 1's correctness rests on 5.3's source argument until then |
  | masked tail reads an out-of-range token id | high, silent or faulting | 5.4's tail rule: never initialise the tail, clamp the id INDEX with a select in the masked body, keep the one barrier before the fill's __syncthreads and add none after; the {9,16,17,31,32} kernel case at 8.2c is a step-3 case, and at step 1's width 8 the tail case is the pre-existing {4, 8} pair |
  | step 0 adds a second MoE timer beside the one that exists | medium | R4 and 4: [nc-moe] stage_ms already brackets the whole hand-over at level >= 2 (grep 'moe_stage_begin()' and 'nc-moe] kind=' in nc_engine.cu; the print line moves, it read :2886 at 01:23). Adding ev_moe_a/ev_moe_b, a timer parameter on the grouped launcher or a [nc-stream] field duplicates it, collides with the other lane's partials parameter, and breaks the level-1 byte-identity the phase-timer journal recorded |
  | the widened GMAX never reaches the cold or super-chunk call sites | high | 7.1: :3906-3908 and :3685-3687 take max_tokens from nc_plan_mxfp4_grouped, not from max_gpu_g, so the flag silently does nothing there. Add the call site and a test that asserts a non-8 count is emitted |
  | the new parity test passes on gfx906 without running | high | 8.3: :1713-1716 and :1717-1721 are both skips that fire on this box, and both return true. A clone under either guard proves nothing; the clone must be unguarded or a separate non-TC test |
  | code size from the second (fixed-trip) body | low | answered by reading the object: the fixed w1 is 1011 instructions against the default's 1302, and w2 968 against 1258 (5.5), so the second body made the pair SMALLER rather than larger. The trap is the opposite direction - a full m-unroll costs 2079 instructions and 296 B of spill (5.4) - so keep unroll 2 and keep the u-loop rolled |
  | registers at G=32 spill | high | +24 VGPR is an estimate; read vgpr_count and vgpr_spill_count back with 2.1 after every edit and abandon the width if there is one spill. At width 8 step 1 already improved on this: 45/0 against 50/0 and 52/0 (5.5). The spill trap is real and measured: a full unroll of the m-loop spilled 296 B and needed 64 VGPR, which is why the fixed kernels use '#pragma unroll 2' (5.4) |
  | the stage denominator is wrong | medium | read [nc-moe] stage_ms at level 2 before any of this is scored (4); 2.5's gap is a model on the same counts, so it narrows nothing until that number is in hand |
  | a sha is demanded for acceptance anyway | low | 8.1 and P3: the baseline is not sha-stable, that is a separate rule-55 lane, and this lane uses cos/KL/tokens |
  | someone widens the K-quant or CPU paths with the same flag | low | 7.3 lists them as excluded and P6 rules they stay at 8; say so in the commit message |
  | the 0.3 drift table is read as current | medium | 0.3 is a DATED SNAPSHOT: every row moved by up to 56 lines within nine minutes of the read, so rerun cite_drift.py first. Durably stable and safe to cite as-is: the 42 nc_tc_ok and 57 env-reader rows (above every hunk) and nc_grouped_tokens.hpp (unmodified) |
  | A3 loses more to L1/L2 than it gains in ALU | medium | measure A3 alone (wide_b_a3 against wide_b_ctl in section 11) before bundling; if flat, it is bandwidth-bound and step 2 is dropped |
  | the cold staged path is treated as CUDA-only | high | 7.2: on this box it runs every chunk, and its reads are ~25.1 % of the wall (cold_read_ms=23216.104 of chunk_wall_ms=92310.004; active_read_ms=23739.982, read_share_pct=25.72, in b2_s0_engine.log:12). It is the path this work most needs to help and the one 8.2 (e) must cover on HIP |

11. MEASUREMENT PLAN

  Regime unchanged (rule 45/46, operator-set): 8k/16k A/B pairs, 120k only if the 16k leg clears its bar,
  STRATA_NC_STREAM_STATS=1 on every leg, promote 3, scope 22G, chunk 8192, ctx 262144, memory columns reported
  every leg. ONE THING THIS REVISION CHANGES, and it needs the operator's word because the regime is his: the
  operator-set shape says pairs INSIDE ONE BOOT, and for this plan that is not reachable - no env var can be
  changed between two requests of one process (5.2.1, the Oracle's N3). The pairs below are therefore
  TWO-BOOT pairs: back-to-back boots, alternated control/treatment/control, with the boot-to-boot spread
  measured and reported beside every claim. Nothing else about the regime moves. If the operator prefers to
  hold the one-boot rule instead, the correct answer is not to weaken it silently: it is to make step 1 and
  A3 request-level switches on the serving API, which is out of this plan's scope (5.2.1) and would have to be
  agreed first. Reuse the W2 harness as it stands, do not build a new one
  (rule 30/62): out/nemochonk_window_20261229_nemochonk_superchunk_stream_stats_and_rocblas_table_w2/ has
  run_boot.sh, run_boot_checked.sh, run_leg.sh, run_stop.sh, run_gpu_sampler.py, slice_stream_stats.py,
  build_legs_table_w2.py, analyze_gpu.py, check_boot.sh and compare_greedy.py.

11.1 No leg pair in this plan is same-boot, and the reason is not a bug in the code. A boot is one engine
  process per run_boot.sh. The three switches have two lifetimes - two are read once per forward and the width
  is a load-time read (5.2.2) - but the lifetime does not matter to the legs, and this is the Oracle's N3:
  NOTHING ON THE SERVING PATH CHANGES THE ENVIRONMENT BETWEEN REQUESTS. There is no setenv or putenv in
  engine/ or serve/ outside a GPU policy helper and two test files, and no API field or header carries a
  request-level switch (5.2.1). So an export made between two run_leg.sh calls does not reach the running
  engine, and two legs against one pid run the same kernel regardless of the shell. Revision 3's same-boot
  legs would each have been the same leg, three times.
  What that means, leg by leg:
  - a step-1 pair is TWO BOOTS: one with STRATA_NC_MXFP4_FIXED_TRIP=1, one with it unset, same binary, same
    config. The TREATMENT is the exporting boot and the control is the unset one, because step 1's gate is
    opt-in (5.2, 3's flag table);
  - an A3 pair is TWO BOOTS for the same reason, whichever polarity its lane picks (6.1);
  - a step-3 width pair is TWO BOOTS, and for a second, independent reason: STRATA_NC_MXFP4_GROUP_TOKENS
    changes the emitted grouping and the staging, so it cannot change under a running engine at all (7.1);
  - a timer leg is never paired with a tok/s leg: STRATA_NC_STREAM_STATS=2 adds the per-card drain, so the
    stage number comes from a level-2 leg and the tok/s number from a level-1 leg, and the two are never one
    column.
  The honesty rules a two-boot comparison needs, and they are the whole cost of this correction:
  - ALTERNATE, do not batch. Run control, treatment, control as three separate boots, in that order, in one
    sitting. Batching all controls and then all treatments confounds the flag with the drift 0.2 records.
  - MEASURE the spread, do not assume it. The boot-to-boot spread is the error bar on every claim, and it is
    known to be bad on this box (11's own note: within-boot spread reached 1.27x once). A step-1 result inside
    that spread is not a result.
  - RECORD the arm in the leg evidence, one line per leg (wide_m_ft fixed_trip=1 f32_act=unset). This is the
    only thing that distinguishes the legs now that the flag is not in the process, and without it a
    mis-exported boot is indistinguishable from its opposite.
  - NAME the confound in the report: page cache, swap residue and any game running differ between boots in a
    way they did not within one. 0.2 lists the boot-state confounds as the standard set.
  The exact exports, per BOOT, so nobody has to infer them. Step 1 is opt-in, so the TREATMENT is the boot
  that exports the variable:
    common:  export STRATA_NC_STREAM_STATS=1
             export NC_EV=... NC_PROBE=0 NC_CTX=262144 NC_PROMOTE=3 NC_MEMORY_MAX_GB=22
             export NC_EXTRA_ARGS='--host-experts-gb 22 --chunk 8192'
             unset STRATA_NC_MXFP4_FIXED_TRIP STRATA_NC_MXFP4_F32_ACT STRATA_NC_MXFP4_GROUP_TOKENS
    boot wide_m_ctl:  all three unset, then run_boot.sh, then the control legs
    boot wide_m_ft:   export STRATA_NC_MXFP4_FIXED_TRIP=1 BEFORE run_boot.sh, then the same legs
    boot wide_m_ctl2: all three unset again, third boot, same legs - the alternation that catches drift
    A3 pair:          the same three-boot shape with the step-2 gate (6.1), inverted if that lane ships
                      opt-in rather than opt-out
    Note the difference from revision 3, which exported between run_leg.sh calls inside one boot: that
    cannot work, and run_boot.sh must be restarted per arm so the export reaches the process.
    stage legs: the same boot with STRATA_NC_STREAM_STATS=2, so the [nc-moe] stage_ms the arms are scored on is
             read from the same code that produced them. Level 2 costs the drain, so its tok/s is recorded and
             NOT compared.
  What the harness needs, and it is the one place a script is involved: run_boot.sh reads the environment at
  process start and run_leg.sh cannot change it afterwards. So an arm is a BOOT, not a leg, and the export
  goes before run_boot.sh. The W2 scripts already do that - run_boot.sh spawns the engine, run_leg.sh drives
  it - so the discipline is not a new mechanism: stop the engine, export, boot, run the legs, stop, and record
  the arm in the leg evidence (one line, wide_m_ft fixed_trip=1 f32_act=unset) so a mis-exported boot cannot
  be read as its opposite later. Do not add a new script for this; if a wrapper is wanted, it is a shell loop
  around the existing run_boot.sh / run_leg.sh / run_stop.sh trio.

  | boot | config | paired with (TWO boots, 11.1) | purpose |
  |---|---|---|---|
  | wide_a_8k_control | STRATA_NC_STREAM_STATS=1, all three flags unset (released path), G=8 | wide_a2 | baseline |
  | wide_a2_8k_control_repeat | same, second boot | wide_a | the rule-55 spread, already known bad; the noise floor for every pair below |
  | wide_t_8k_timer | STRATA_NC_STREAM_STATS=2, all three flags unset | none (level-2, not a pair) | the stage denominator from [nc-moe], once |
  | wide_m_ctl_8k_mask | FIXED_TRIP unset, G=8, level 2 | wide_m_ft (separate boot) | step 1's control, at unchanged width |
  | wide_m_ft_8k_mask | STRATA_NC_MXFP4_FIXED_TRIP=1 exported BEFORE boot, G=8, level 2 | wide_m_ctl (separate boot) | step 1 alone: THE TREATMENT (opt-in gate) |
  | wide_m_ctl2_8k_mask | FIXED_TRIP unset again, THIRD boot | wide_m_ft | the alternation that catches drift: control, treatment, control as three processes |
  | wide_b_ctl_8k_f32 | step-2 gate OFF, FIXED_TRIP unset, own boot | wide_b_a3 (separate boot) | A3's control |
  | wide_b_a3_8k_f32 | step-2 gate ON, FIXED_TRIP unset, own boot | wide_b_ctl | A3 alone (6.1 gives the polarity) |
  | wide_c_8k_g16 | STRATA_NC_MXFP4_GROUP_TOKENS=16 exported before boot, both step-1/2 gates unset | wide_a (its control is the released path) | width at zero modelled occupancy cost (P4, first) |
  | wide_c2_8k_g32 | STRATA_NC_MXFP4_GROUP_TOKENS=32, own boot, both gates unset | wide_c_8k_g16 as a trend, not a pair | the occupancy question, only after g16 is on record |
  | wide_d_8k_g32_bundle | tokens=32, FIXED_TRIP=1, step-2 gate ON, one boot | wide_d_ctl (separate boot) | the bundle |
  | wide_d_ctl_8k_g32_only | tokens=32, both gates unset, own boot | wide_d | the bundle's control, which is width-at-32 alone |
  | wide_e_16k_g32_bundle | as wide_d at 16k, own boot | wide_e_ctl | the usual 16k confirmation |
  | wide_g_120k | best of the above at level 1, own boot | none | the number against 106.6 tok/s |
  Every row is a boot. That is 12-14 boots for the full plan, against revision 3's implicit "a few legs in one
  session" - it is more machine time and it is the honest cost of 5.2.1. Narrow the work if that is too much:
  the step-1 trio (wide_m_ctl, wide_m_ft, wide_m_ctl2) plus wide_g_120k answers the only question step 1 was
  written to answer, and A3 and width can wait for their own windows.

  Gone: wide_f_16k_g64. G=64 is out of scope (2.2, P4): the flag accepts {8,16,32} and GMAX is 32, so that leg
  would measure a configuration the plan does not permit. If a later lane wants it, it needs its own max
  constant, its own vgpr read-back and its own note, not a row in this table.
  Two naming notes, because revision 2's leg names were readable two ways. First, "steps 1-2 off" and "the
  control arm" are the same boot now: step 1's gate is opt-in, so the unset boot is both the control and the
  released path, which is why the table names them *_ctl rather than *_off. Second, no leg name carries a flag
  value; the value is in the config column and in the evidence line, so a mis-export cannot be hidden behind a
  leg name that promises an arm the run did not take. In a two-boot table that is not a style rule but the
  only record of what was measured.
  Success, fixed in advance: step 1 alone >= 1.8x on the stage timer; A3 alone >= 1.7x on the same timer
  (2.4's model gives A3 2.00x on the per-token stream, so a bar of 1.7x leaves headroom for its extra load);
  width alone at 16 and at 32 recorded honestly against the corrected 1.02-1.03x prediction (with the
  >= 1.8x bar unchanged, a width leg that lands at 1.02x is the expected result and is written as such); the
  bundle >= 112 tok/s at 120k. Order matters: wide_c_8k_g16 then wide_c2_8k_g32, so the 32 leg is only spent
  after the wave count for 16 is in hand.
  A width result below 1.15x is a CONFIRMATION of 2.3, not a failure, and must be written that way.

12. EFFORT

  | step | files | lines | gate |
  |---|---|---|---|
  | 0 histogram | nc_engine.cu only | ~15 | none, measurement only; the timer itself needs no new code (4) |
  | 1 mask | DONE: nc_kernels.cu (twin fixed kernels plus the reader) and nc_engine.cu (one per-forward read). REMAINING: nc_unit_test.cpp only | done; ~10 left for the test | partial equality of the fixed body against the default, at a non-multiple-of-8 count (8.4). The R2 dispatch is already gone |
  | 2 A3 | nc_kernels.cu, nc_kernels.cuh, nc_engine.cu (four launch sites, one gate) | ~50 + ~10 | partial equality, all paths |
  | 3 width | nc_grouped_tokens.hpp, nc_kernels.cu, nc_engine.cu, 2 tests | ~90 | partial equality, 8k/16k, then 120k |

  The three file lists are no longer the same and that is deliberate: step 1 and step 2 each add one env gate
  read in nc_engine.cu, so neither is a nc_kernels.cu-only change any more, while step 0 is nc_engine.cu only
  (R4: the timer needs no new code and only the histogram is missing). Revision 2 had step 0 listed as
  "nc_engine.cu only" while telling the implementer to edit nc_kernels.cu, which contradicted itself in one
  table. Note what the step-1 row now says, because revision 3 had it backwards: the kernel half AND the
  lifetime are both in the tree, so the remaining edit is the test in nc_unit_test.cpp (8.4). No nc_kernels.cu
  or nc_engine.cu change is owed for step 1.
  No VRAM change, no context change, no I/O change, no CPU-pool change in 0-3. Build-time basis: the
  reference object at out/window_binaries_20261229_superchunk is the same file this plan measured (0.1), so the
  implementer can re-run the 2.1 recipe per edit without a GPU. Two additions to that basis, both from 0.2:
  the object must be rebuilt from the merged tree first, because it currently contains neither the parallel
  lane's partials argument nor this plan's changes, and the working directory
  out/nemochonk_wide_plan_check_20261229/ holds the review's own extract plus cite_drift.py, so a fresh
  read-back starts from a known state.
  One more basis item the gates force: step 1 ships as two kernels per site chosen at launch (5.2) and step 2
  must do the same or use a template (6.1), so the object built once contains BOTH arms of each and a single
  rebuild yields the ON and OFF vgpr counts. Read four numbers per kernel, not two, and record which is which.
  That read has now been done once for step 1 and it is in 5.2/5.5: 45/0 and 45/0 for the fixed pair against
  50/0 and 52/0 for the defaults, and 1011/968 instructions against 1302/1258. The lane's own working directory
  is out/nemochonk_wider_step1_20261230/, which holds kernel_resources.py and the objects the numbers came
  from, so a re-read after any further edit starts from a known state rather than from a rebuild.
  One caution about that read, because the objects in that directory are not all the same source: variants at
  o3_r6/o3_r7/o3_r8 show 64 vgpr with 296 B of spill and 2079 instructions, and those are the FULL-UNROLL
  builds 5.4 rejects. Quote the single-masked-body build (o3_fin) and not the directory's newest file.

13. OPEN POINTS FOR THE ORACLE

  All seven were put to the Oracle against revision 1 and are ANSWERED. The ruling is in the middle column and
  each one is already applied where it belongs; nothing below is still waiting on a decision.
  13.1 is the second round: five defects R1-R5 found in revision 2 by a later review, all applied in revision 3
  without a new ruling being needed, because each one restores what a ruling already said (R1 restores the
  operator-set same-boot regime and R3 restores 3/7.1's "step 1 at 8"; R2 restores the 2.07x P1 accepted; R4
  restores the level-1 byte identity, rule 12, and the phase-timer journal's own promise; R5 restores 0.3's
  purpose).
  13.2 is the third round, and it is different in kind: the Oracle APPROVED the step-1 implementation and found
  one defect in this file (N3) that invalidates part of R1's fix, plus one owed item. N3 is the only place in
  this document where an operator decision is genuinely open, and it is stated as such.

  | id | ruling | where it landed |
  |---|---|---|
  | P1 | YES: step 1 (mask) before step 3 (width) | 3's order table and its closing paragraph; the reason is that width alone is 1.02-1.03x after 2.4's correction while step 1 is the whole lever |
  | P2 | AGREED, on one condition: M1's premise stays an upper bound until step 0's timer runs, and step 0 must land before step 3 is written | 2.3 withdrew the 60.5 and the 62 rather than defending them; 2.4, 2.5, 5, 9, 10 and 11's success bars all now carry the "model, not measurement" label and the timer is the arbiter. Step 0 turned out to need no new timer (4): [nc-moe] stage_ms at level >= 2 already exists in the working tree, so P2's condition is met by reading it once that lane's file is committed, and step 3 needs only the histogram |
  | P3 | the baseline non-reproducibility is a SEPARATE rule-55 lane; there is NO sha gate in this lane | 8.1 rewrites the consequence and names journal/nemochonk_temp0_nonreproducibility_investigation_20261229.md; 10's sha row drops from medium to low |
  | P4 | G=16 FIRST at zero occupancy cost; G=32 only after the wave count for 16 is read back | 2.2 (b) rewrites the G=64 claim, 7.1 removes 64 from every reachable width, 11 replaces wide_f_16k_g64 with wide_c_8k_g16 then wide_c2_8k_g32 |
  | P5 | peer A3 OFF, pass nullptr: bit-identical and cheaper | 6's peer paragraph is now the ruling rather than a recommendation, and 8.2 (e) says so in the gate |
  | P6 | the K-quant and CPU paths stay at 8 | 7.3 is unchanged in substance and is now referenced from 10's flag row |
  | P7 | variant B after steps 1-3, in its own note | 3's step 4 |

13.1 The second review's five defects, all applied. None of them needed a new ruling; the column says which
  existing decision each one was violating, which is why they were fixed in place rather than put back to the
  Oracle.

  | id | defect | violates | fixed in |
  |---|---|---|---|
  | R1 | 3 and 11 asked for same-boot A/B pairs while 5 said "at G=8, no flag needed" and 6 had no switch, so steps 1 and 2 could only have been measured across boots | the operator-set regime itself (rule 45/46: pairs inside one boot) and 11's own first sentence | 5.2 records the STRATA_NC_MXFP4_FIXED_TRIP the lane wrote; 6.1 adds STRATA_NC_MXFP4_F32_ACT; 3's flag table lists all three with their polarities. The pairs themselves are corrected in revision 4 (N3, 13.2): they exist, they are two boots, and the operator has to accept that or ask for a request-level switch |
  | R2 | 5 dispatched on 'grp.count == GMAX' and kept today's loop as the slow body, which sends every partial group, and every group at width 8, down the predicated path | P1 and 2.4's 2.07x, i.e. the entire reason step 1 comes first | 1.1 replaces the dispatch with one body for every group and shows why; 5.4 has no dispatch and no slow body; 2.4 states the assumption its masked rows rest on |
  | R3 | 5 wrote acc[GMAX], s_toks[GMAX] and a clamp to nc_mxfp4_grouped_tokens_non_tc_max(32) as step 1, while 3, 7.1 and 12 kept step 1 at G=8 with no flag | 3's step table, 7.1's "default stays 8", and rule 12 (step 1 must not change occupancy) | 5.1 holds step 1 at width 8 and leaves the arrays and the clamp alone; 7.1 says the max constant is introduced in step 3 only; 2.2 gains a step-1 row so the LDS growth is not attributed to it |
  | R4 | 4 added ev_moe_a/ev_moe_b, a timer parameter on nc_mxfp4_experts_gpu_grouped, fields on the level-1 [nc-stream] line, and called itself "nc_engine.cu only" | the existing level-2 [nc-moe] stage timer, the phase-timer journal's level-1 byte identity, and its own file list | 4 rewritten to reuse [nc-moe]: 4.1 lists what exists, where, and that none of it is in HEAD, 4.2 makes the group-width histogram the only missing piece, 4.3 says where a per-launch split would go if ever needed, 12 fixes the file lists |
  | R5 | 0.3's drift table was stale (NcStreamStats at 161/200 when it was 196/235, cold_grp at 4150-4152/4379-4381 when they were 4338 and 4567, numstat +867/-44 when it was +1210/-75) and undated | 0.3's own "rerun it after the other lane commits" | 0.2 and 0.3 rerun three times and dated (00:25, 00:36, 00:49), marked a snapshot with the rerun command and the measured drift rate, grep anchors beside every number cited elsewhere; 10 gains a row for the table being read as current |

  Two decisions this revision makes rather than deferring, so both can be argued with.
  First, the polarities are NOT the same across the three flags, and earlier revisions of this file said they
  were. Step 1 is opt-in (unset = released path, literal '1' the only accepted on-value), because that is what
  its lane wrote and it satisfies the "default path byte-identical" rule (AGENTS.md, rule 12) literally, and
  because it fails closed on a typo. Step 2 is written opt-out (0 = off) on the argument that A3 is
  bit-identical by 6, but its lane may invert it; if it does, 6.1, 3's flag table and 11's boots invert
  together and nothing else changes. Step 3 stays at 8.
  Second, the one thing that is not arguable: NO leg in this plan can be a same-boot pair, because nothing in
  the process changes its environment between requests (N3, 5.2.1). That is why 11's table has one boot per row
  and why the leg names carry no flag value - only the evidence line does, so a mis-exported boot cannot
  masquerade as its opposite.
  What this revision did NOT do, and says so rather than hiding it: it did not change the operator's regime
  (rule 45/46). 11 states the conflict plainly - the regime asks for pairs inside one boot and this plan cannot
  produce one - and leaves the choice to the operator: accept two-boot pairs with the spread reported, or
  authorise a request-level switch in the serving API, which is a separate change this plan does not contain.

13.2 The third round (revision 4): the Oracle's verdict on revision 3, applied in place.

  | id | verdict | what it changed here |
  |---|---|---|
  | step 1 | APPROVED | 5 opens by saying so; 12's step-1 row drops from "~60 + ~10 lines of kernel" to "done, ~10 left for the test"; 3's order row says the same |
  | N3 | DEFECT IN THIS FILE: 5.2.1 claimed a same-boot A/B pair through STRATA_NC_MXFP4_FIXED_TRIP, but the env is read only by getenv and nothing in the binary sets env between requests (no setenv in engine/ or serve/, no request-level key), so a same-boot pair is not reachable and the only viable pair is two boots | 5.2.1 REWRITTEN as the two-boot specification, with the no-setenv evidence and the one thing that would change it (a request-level switch, out of scope); 5.2.2 generalised to all three flags; 6.1's lifetime paragraph stops claiming a pair; 3's lifetime bullet corrected; 10 replaces the function-static risk with the same-boot-claim risk; 11 opens with the conflict against the operator regime; 11.1 rewritten and 11's leg table is one boot per row |
  | landed gate shape | recorded as fact, not argued with: nc_mxfp4_fixed_trip_from_env() resolved once per forward in nc_engine.cu (grep the assignment), stored on an Impl member, passed to four call sites, literal '1' only | 5.2 rewritten around the real names and line numbers; 3's flag table says "the literal string '1'"; 10's function-static row dropped to medium and reworded, because the tree no longer has the static |
  | landed kernel shape | the fixed kernels now have a SINGLE masked body with '#pragma unroll 2'; w1 45 vgpr / 0 spill, w2 45 / 0, default 50 and 52 with 1302 and 1258 instructions unchanged | 5's status paragraph now says R2 is honoured and withdraws revision 3's claim that it was not; 5.4 rewrites the m-unroll line to unroll 2 with the reason; 5.5 replaces the modelled register expectation with the measured read; 10's code-size and register rows updated |
  | owed test | nc_unit_test.cpp:1374 still calls nc_mxfp4_w1_act_grouped with nine arguments, so the defaulted tenth keeps fixed_trip false and no test exercises the fixed body | NEW 8.4 states the evidence, the exact assertions to add (max abs diff 0 on inter_out and on the w2 store), the tail counts to use, the runner registration, and why the TC test must not be borrowed as scaffolding. 5.2 and 5.5 point at it, 10 gains a high row, 12 makes the test the only remaining step-1 work |
  | what the Oracle did NOT ask to change | the clamp at 8, the twin-kernel shape, the bit-identity argument, and the 2.07x being a model | all four stand; 5.3 now states bit-identity as what makes a two-boot pair interpretable rather than what makes a same-boot pair legal |

  The one open item that is the operator's, not this plan's: the two-boot pair versus the rule-45/46 one-boot
  regime (11's first paragraph). Everything else in 13.2 is applied.
