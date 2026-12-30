NemoChonk wider MXFP4 step 1: fixed-trip token loop plus store mask
Written 2026-12-30. Repository /mnt/srcds/land-nemochonk/merge, branch nemochonk-merge, HEAD 84d8e9b0f7.
Plan: journal/nemochonk_wider_mxfp4_implementation_plan_20261229.md rev 2 (63710 B, stable since 00:04).
Scope executed: plan section 5 (step 1) only. No step 0, no step 2 (A3), no step 3 (width), no k-quant or CPU
path change, no peer change. Default path unchanged; the new code is behind a default-off env gate.

FILES CHANGED
  engine/src/nemochonk/nc_kernels.cu   only file touched.
  engine/src/nemochonk/nc_kernels.cuh  not touched; no declaration was needed (see DEVIATIONS 3).
  engine/src/nemochonk/nc_engine.cu    not touched by this lane (other lanes hold it; it compiles, see CHECKS).

DIFF STAT (combined with the other lane's uncommitted work in the same file, so read the split below)
  git diff --numstat: 511 insertions, 25 deletions.
  This lane's contribution: +206 lines, one contiguous block at :4410-4615 (two new kernels and the gate), plus
  15 changed lines at the two launch sites (:4634-4641 nc_mxfp4_w1_act_grouped, :5147-5168
  nc_mxfp4_experts_gpu_grouped). Every other line in that diff belongs to the determinism/partials lane.

WHAT WAS BUILT
  k_mxfp4_w1_act_grouped_fixed  (:4414)  same decode, same 8-fmaf chain and order, same store address.
  k_mxfp4_w2_accum_grouped_fixed (:4517) same, including the present partials/atomicAdd epilogue.
  Both run the token loop with a fixed trip count of 8 and no bound test:
    cnt == 8 (a full group): body has no token predicate at all, and no store mask is needed.
    cnt < 8 (only the last group per expert): body is today's loop verbatim, epilogue masks the store.
  nc_mxfp4_fixed_trip() (:4618) reads STRATA_NC_MXFP4_FIXED_TRIP once, cached in a function-local static in the
  shape of the file's existing env reads; only "1" enables it. Unset or any other value keeps the shipped
  kernels.
  Both launch sites consult it: nc_mxfp4_w1_act_grouped (:4634) and nc_mxfp4_experts_gpu_grouped (:5147).

BIT-IDENTITY ARGUMENT (why the numbers cannot move)
  Nothing arithmetic changed. The k-block order (stride 8 in w1, stride 32 in w2), the 8 fmaf per weight word in
  the same order, the xor-tree/warp reduce and the output addresses are copied unchanged. Only control flow
  differs, and only for slots that are not in the group. Full groups take the branch with no predicate at all.

COMPILE (run/compile_check_nc_engine_gfx906.sh, as assigned)
  nc_kernels.cu alone, baseline before any edit of mine:  EXIT=0, 0 errors, 68 warnings.
  nc_kernels.cu alone, after:                             EXIT=0, 0 errors, 80 warnings.
  nc_kernels.cu + nc_engine.cu together, after:           EXIT=0, 0 errors, 570 warnings total
                                                          (80 + 490).
  Warning delta is mine and is expected, not suppression-able: "loop not unrolled" 6 -> 16 (+10) and
  "comparison of integers of different signs" 2 -> 4 (+2). Both are in the two new kernels (-Wpass-failed on the
  masked epilogue loop and the pre-existing threadIdx/cnt sign compare, now duplicated per kernel). No new
  warning KIND appears.
  nc_engine.cu's 490 warnings are not mine: it is at 490 with and without my change (measured both ways), and
  that file is held by another lane.

ISA READ-BACK (plan 2.1 recipe, -O3, --offload-arch=gfx906, llvm-readelf -n + llvm-objdump)
  Baseline (whole file at -O3 before my edit) reproduces plan 2.2 exactly, which is the provenance check:
    k_mxfp4_w1_act_grouped   vgpr 50  spill 0  sgpr 54  lds 32 B  instr 1302
    k_mxfp4_w2_accum_grouped vgpr 52  spill 0  sgpr 61  lds 0 B   instr 1258
  After:
    kernel                          vgpr  vspill  sgpr  lds_B  instr  cmpsel-ish
    k_mxfp4_w1_act_grouped (default)  50      0    54     32    1302     411   identical to baseline
    k_mxfp4_w2_accum_grouped(default) 52      0    61      0    1258     413   identical to baseline
    k_mxfp4_w1_act_grouped_fixed      60      0    67     32    1683     162
    k_mxfp4_w2_accum_grouped_fixed    56      0    71      0    1617     164
    k_mxfp4_w1_act_batched            39      0    28      0     503       8   unchanged
    k_mxfp4_w2_accum_batched          39      0    28      0     461       9   unchanged
  ZERO SPILLS at both widths, on every kernel, default and fixed. Occupancy at G=8 is unchanged: 60 and 56 vgpr
  are both under the 128-vgpr/lane budget that (128,4) allows, so still 4 waves/SIMD and 8 CTAs/CU (plan 2.2).
  The selection/branch count in the fixed kernels drops from 411 to 162 (w1) and 413 to 164 (w2); the
  instruction total rises because the unrolled body is emitted twice (fast and slow). Instruction totals are
  the static count of the whole kernel; the per-group dynamic cost is what matters and is measured by the
  step-0 timer, not here.

DEVIATIONS FROM THE PLAN TEXT (each one deliberate; the plan's intent is met)
  1. The plan's step-1 row says "no flag needed" and its bit-identity proof is correct, so a gate is not needed
     for correctness. It is here because repo AGENTS.md requires the default path to stay byte-identical to the
     released build and the only legitimate speed claim (plan 11) is a >= 1.8x stage A/B against a control leg.
     Without a switch that A/B cannot be run from one binary. Default-off, so the shipped path is unchanged;
     this is additive only and does not weaken the plan's argument.
  2. The plan preferred DELETING s_toks from w1 (keeps LDS at 0 B). Implemented instead as the plan's documented
     alternative: s_toks kept, filled for threadIdx.x < cnt, read only for m < cnt. Reason is measured, not
     stylistic. Reading token ids straight from the global table inside the unrolled body was implemented first
     and measured at 1981 instructions with 272 B of vgpr spills: each m adds an int64 multiply for the row
     offset and a dependent 64-bit address chain, which is exactly what the plan's own risk row "registers at
     G=32 spill" warns about, arriving already at G=8. The s_toks form is 1683 instructions with 0 spills. LDS
     therefore stays at 32 B for one CTA per group, which is the plan's accepted fallback.
  3. The plan described editing the existing kernels in place. Done instead as two new kernels beside them,
     with the old ones untouched. Reason is measured: a template<bool> over the same function body changed the
     DEFAULT instantiation's code by 30 instructions at -O3 (different predication synthesis, 1302 -> 1272
     instructions, cselect chains restructured), which breaks the byte-identical-default requirement for a
     feature that is supposed to be opt-in. Two separate kernels leave the default object bit-for-bit as it was
     and cost only code size in the .hip_fatbin.
  4. Plan 5's slow path ("today's loop verbatim") is implemented verbatim. My first version used the plan's
     index-select for the partial group as well and spilled 36-53 B, so the plan's own fallback (verbatim slow
     body plus a masked epilogue) is what shipped. The tail rule is respected either way: the tail is never
     initialised, the barrier stays where it was, and nothing is added after it.

OPEN ISSUES / NOT DONE (honest list)
  1. NO RUNTIME VALIDATION OF ANY KIND. No boot, no GPU, no prod 8009/8010 contact (lane rules). So this is a
     compile-plus-ISA result only. The arithmetic identity is argued from source, not measured. Plan 8.2 is the
     gate that must run before any promotion: per-expert partial equality at G=8, and the tail cases
     {9,16,17,31,32} remain step 3 work, not this step.
  2. The instructions saved are a STATIC count (superseded below by the rev-3 re-measurement).
     counts that plan 2.3 itself withdrew; nothing here measures them. Plan 11's bar (>= 1.8x on the step-0
     stage timer) still needs step 0 and a same-boot A/B with STRATA_NC_MXFP4_FIXED_TRIP toggled.
  3. Code size grows: the two fixed kernels add 21.3 KB to the .o (726,712 -> 748,496 B at -O3, measured) and the
     unrolled fast body is emitted twice per kernel. Plan 10's "code size from the second body" risk is real and
     now on record; it is I-cache pressure at run time, unmeasured.
  4. The gate is read once per process. Toggling the env var needs a restart; that is intended for an A/B built
     as two boots, but it means one binary cannot interleave both arms within a boot.
  5. The file is shared with the determinism/partials lane. My two kernels copy the CURRENT epilogue, including
     their partials pointer. If that lane changes the epilogue further, the copy has to follow, or the fixed
     kernel silently keeps the old form. This is the one maintenance hazard this shape introduces.
  6. nc_kernels.cuh was not touched, so nothing outside this file can call the fixed kernels directly; they are
     reachable only through the two existing entry points, which is the intended surface.

EVIDENCE PATHS
  Build/compile logs and the ISA script: out/nemochonk_wider_step1_20261230/
    base2_nc_kernels.log (baseline), verify.log (final, both files), kernel_resources.py (the read-back),
    o3_base_e.0.elf / o3_v2_e.0.elf (the two fatbin extracts) and their .dis dumps.

REVISION 2026-12-30 (after plan rev 3, sections 5.2, 5.2.1, 5.4): two defects fixed
  Plan rev 3 named two defects in what this lane landed and Oracle asked for both. Both are fixed, and a third
  (spills) was exposed by fixing the second and is fixed too.

  D1 (plan 5.2.1) the gate was a function-static, so a same-boot pair measured 1.00x.
    Was: 'static const bool on = [] {...}()' inside nc_mxfp4_fixed_trip().
    Now: nc_mxfp4_fixed_trip_from_env() is a plain reader, and nc_engine.cu resolves it ONCE PER FORWARD beside
    read_pipeline_wanted (:8162, 'impl_->mxfp4_fixed_trip = nc_mxfp4_fixed_trip_from_env();'), stores it on Impl
    (:2711, member 'mxfp4_fixed_trip'), and passes it to every launcher. Four call sites pass it: :4205 peer,
    :4294 super-chunk route, :4566 chunk-major grouped, :4740 cold staged. Nothing reads the env per launch.
    Matching is now literal: 'e[0] == '1' && e[1] == '\0'', so '1x' and '01' are NOT accepted (std::atoi took
    both); the journal claim and the code now agree.
  D2 (plan 5.4 / R2) the 'if (cnt == 8) {fast} else {today's predicated loop}' dispatch left every partial
    group on the old path. Deleted in both fixed kernels. There is now ONE body per kernel, entered by every
    group, with the folded index select and the store mask. w1 selects s_toks[sm], w2 selects task row ti; both
    keep the single existing barrier and initialise no tail, per 5.4's tail rule.
  D3 (found while fixing D2) the single fixed-trip body spilled 296 B (w1) and 272 B (w2).
    Cause, measured, not guessed: gfx906 allows 64 VGPR per lane for this CTA shape and LLVM reported
    '.vgpr_count: 64', '.vgpr_spill_count: 296', '.private_segment_fixed_size: 1188'. A full '#pragma unroll'
    of the 8-body loop hoists all eight 128-bit loads and their addresses, which exceeds the file and spills.
    Two intermediate attempts changed nothing (two passes of four: identical; hoisting the index select into
    'int sm[8]': identical), which is what identified the unroll as the cause rather than the select.
    Fix: '#pragma unroll 2' on the fixed-trip m loop in both kernels - two loads in flight, not eight.
    Measured alternatives at -O3, w1 fixed: unroll 1 41 vgpr / 795 instr, unroll 2 45 / 1011, unroll 4 61 / 1507,
    full 64 + 296 B spill. Unroll 2 is the fastest of the zero-spill ones and leaves headroom under the 128-vgpr
    (128,4) budget, so it is what shipped. This does not change any arithmetic or the trip count: still 8.

  CHECKLIST NOW
    R3 width untouched at 8, acc[8], no GMAX                              honoured
    R1 per-forward resolution, no function-static, literal '1'           honoured (was NOT)
    R2 one masked body for every group, no dispatch, no slow arm         honoured (was NOT)
    zero spills, default path byte-identical                             honoured

  RE-MEASURED, -O3, plan 2.1 recipe
    kernel                          vgpr  vspill  sgpr  lds_B  instr   private_seg
    k_mxfp4_w1_act_grouped (default)  50      0    54     32    1302      0     identical to baseline
    k_mxfp4_w2_accum_grouped(default) 52      0    61      0    1258      0     identical to baseline
    k_mxfp4_w1_act_grouped_fixed      45      0    42     32    1011      0
    k_mxfp4_w2_accum_grouped_fixed    45      0    46      0     968      0
    k_mxfp4_w1_act_batched            39      0    28      0     503      0     unchanged
    k_mxfp4_w2_accum_batched          39      0    28      0     461      0     unchanged
    The fixed pair is now 45 VGPR, BELOW the 50/52 of the kernels it replaces, so this is not even the plan's
    conditional "small DROP"; occupancy at G=8 is unchanged either way (both under 128).

  COMPILE, re-run after both fixes
    run/compile_check_nc_engine_gfx906.sh on nc_kernels.cu + nc_engine.cu: EXIT=0, 0 errors.
    Warnings: nc_kernels.cu 72 (baseline 68; +10 loop-not-unrolled, +2 sign-compare, no new kind),
    nc_engine.cu 490 (unchanged from baseline; that file is the other lane's).

  FILES TOUCHED BY THIS REVISION
    engine/src/nemochonk/nc_kernels.cu   the two fixed kernels, the gate reader, both launchers.
    engine/src/nemochonk/nc_kernels.cuh  the two signatures gain 'bool fixed_trip = false' plus the gate decl.
    engine/src/nemochonk/nc_engine.cu    SIX lines of mine in total: one Impl member, one per-forward resolve,
                                         four call-site arguments. Its other 1244 added lines are the
                                         determinism/partials lane's and were not touched (rule 4).

  STILL OPEN, unchanged from the first revision: no runtime validation of any kind (no boot, no GPU, no prod), so
  the arithmetic identity is argued from source; the instruction counts are static; plan 8.2's partial-equality
  gate and plan 11's >= 1.8x stage bar both still need to run. New caveat from D3: the fixed kernels' advantage
  now depends on unroll-2 scheduling at run time, which only plan 11's timer can settle.
