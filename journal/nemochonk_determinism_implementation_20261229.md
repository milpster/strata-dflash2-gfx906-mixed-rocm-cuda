NemoChonk determinism fixes - implementation record 2026-12-29

Plan: journal/nemochonk_determinism_fixes_implementation_plan_20261229.md (rev2, APPROVED).
Branch nemochonk-merge, HEAD 84d8e9b0f7, engine 8c93e80d98. Everything below is uncommitted working-tree state.

SCOPE DELIVERED

  F1  deterministic DSA sparse top-k (set AND ascending order)   landed, DEFAULT ON, env opt-out
  F4  atomics pin on every cuBLAS/rocBLAS handle                 landed, DEFAULT ON, env opt-out
  rule-55 CPU pool static tiles                                  landed, DEFAULT ON, env opt-out
  F3  latent_accum partial table + ascending gather              landed, opt-in, default off
  F2  promotion determinism                                      DEFERRED, see DEFERRED below

Flag defaults per operator decision 22.11: F1, F4 and the CPU static tiles are DEFAULT ON with an env opt-out
(set the variable to a literal 0 to get the old path back); F3 stays opt-in, default off. The old code paths are
still compiled and reachable behind the opt-out, so a leg can be run either way from one binary.

FILES CHANGED

  engine/src/nemochonk/nc_kernels.cu          +148   F1 selectors and placement, F3 accum store + gather
  engine/src/nemochonk/nc_kernels.cuh          +17   partials defaults, nc_moe_gather_partials declaration
  engine/src/nemochonk/nc_cpu_mxfp4.cpp        +31   rule-55 static tiles
  engine/src/nemochonk/nc_rocblas_tuning.hpp   +92   F4 second-handle pin (9 of these lines are mine, see OVERLAP)
  engine/include/strata/hip_compat/cublas_v2.h +26   F4 shim, both branches, plus the switch
  engine/src/nemochonk/nc_engine.cu           +867   F4 pin call, F3 host wiring, refusals (shared file, see OVERLAP)

  git diff --stat for the five files that are mine alone: 284 insertions, 30 deletions.

FLAGS AND DEFAULTS

  Operator decision 22.11: the first three are DEFAULT ON. The parse is "only a literal 0 disables", so unset,
  empty, "1" and any other value all leave the fix enabled.

  STRATA_NC_DSA_ORDERED_TOPK   DEFAULT ON. Ascending DSA list (F1).  =0 -> ticket emitters.  nc_kernels.cu:3203
                               return !(e != nullptr && e[0] == '0' && e[1] == '\0');
  STRATA_NC_ATOMICS_PIN        DEFAULT ON. rocBLAS atomics disallowed on every handle (F4).  =0 -> backend default.
                               cublas_v2.h:15, same expression shape as above.
  STRATA_NC_CPU_STATIC_TILES   DEFAULT ON. Fixed per-thread tile stride in the CPU expert pool.  =0 -> ticket.
                               nc_cpu_mxfp4.cpp:611, same expression shape as above.
  STRATA_NC_MOE_PARTIALS       DEFAULT OFF, unchanged by 22.11. 0 or unset = atomicAdd (unchanged path);
                               1 = partial table + gather; reserve = allocate the table, keep the atomics (the
                               memory-matched control leg).  nc_engine.cu:102.

WHAT LANDED

F1  nc_kernels.cu
    d_block_excl_scan and d_dsa_place_ordered helpers added next to the selectors. Both selectors now take a uniform
    bool ordered and, when set, write the whole list in ascending position order by counting and prefix placement
    instead of by atomic ticket: k_dsa_radix_topk (prefill) and k_dsa_finish11 (the 11-bit chain, which a prefill
    whose last tile is one row also takes). The tie rule is identical to the existing argmax rule: lowest index wins.
    The legacy early return in k_dsa_finish11 is gated on !ordered, and d_dsa_place_ordered pre-fills its range with
    -1 so a row it cannot fill degrades to "absent" markers instead of stale values.
    Correctness check: a JS model of both selectors over 1600 random tie-heavy cases each; the ordered output is
    ascending, complete, and set-equal to the legacy output in every case. That is the evidence for the plan's S1/B3
    assertion, not a substitute for the unit test.

F4  cublas_v2.h, nc_rocblas_tuning.hpp, nc_engine.cu
    nc_atomics_pin_enabled() and the CUBLAS_ATOMICS_NOT_ALLOWED / cublasSetAtomicsMode shim live in the HIP header so
    one definition serves the engine and the solution table. The 0.x and 2.x cuBLAS branches are both covered.
    The solution table's second rocBLAS handle is pinned at nc_rocblas_tuning.hpp:343, and the engine's own handle is
    pinned per card immediately after cublasSetMathMode (nc_engine.cu, inside the existing per-GPU loop).
    All of it is HIP-only by construction; the nc_engine.cu call is wrapped in #if defined(STRATA_USE_HIP), so the
    CUDA tree keeps the backend it had.

rule-55  nc_cpu_mxfp4.cpp
    One helper, then all three ticket loops (phase 0 TILE 64, phase 2 quantize, phase 1 TILE 32) take
    w = tid, tid + num_threads_, ... when the flag is set, instead of w = next_work_.fetch_add(...). The ticket path
    is untouched when the flag is off. Determinism is per thread count only, which is what the gate pins.

F3  nc_kernels.cu, nc_kernels.cuh, nc_engine.cu
    k_mxfp4_w2_accum_batched and k_mxfp4_w2_accum_grouped take a nullable float* partials. When it is non-null the
    w2 result is stored unconditionally at the batch-local task row (tok_offset + m, or task_i), so no atomic runs
    and no prefill of the buffer is needed; when it is null the old atomicAdd is executed unchanged.
    k_moe_gather_partials sums each token's K task rows in ascending k, skipping -1, so the routed order is a defined
    order: GPU ascending k, then peer, then CPU.
    Host side: h_task_of_pair (Tmax*K int32) is refilled with -1 for every layer, filled at task-row emission for
    resident and staged groups alike, and uploaded with the existing tables. Per-card device buffers are allocated
    from the same resolved Tmax as the surrounding arrays, after one guard: free VRAM must hold table + map + the
    reserve, so the allocation cannot fail late. The table is charged before the expert pool, so what it costs is
    expert slots, which the loader reports per card. See the guard section; a MiB headroom gate is not possible here.
    Size: Tmax*K*L*4 = 240 MiB per card at chunk 8192 (8192 x 10 x 768 x 4). 120 MiB at the 4096 auto ceiling,
    480 MiB at chunk 16384.
    Refusals, by name and at load: with --superchunk (a layer-major visit rebases its task rows per batch), with
    --peer-device/--peer-auto (the peer expert tier accumulates on the main card outside the main card's map), and
    for a model whose routed experts are K-quant rather than MXFP4 (those kernels accumulate with their own atomicAdd).
    MULTI-GPU IS SUPPORTED, see the next section: the earlier >1-GPU refusal was wrong for this box.
    Group width: with F3 on, both the resident and the staged emission run the non-TC grouped kernels, which hold 8
    token ids, so the plan caps the group at 8 there. This was a real defect fixed in review: the default 64-token cap
    would have dropped the tail of a group.

COMPILE CHECKS

  Tool: run/compile_check_nc_engine_gfx906.sh, ROCm 6.1.0 userspace, gcc-15 pin, gfx906, syntax and object only.
  No boot, no GPU, no prod port touched.

  file set                                         exit   errors   log
  nc_kernels.cu + nc_engine.cu                       0       0      run/obj-determinism-f1f4/f3_review2.log
  all four touched sources                           0       0      run/obj-determinism-f1f4/final_v3.log
  all four touched sources, after the 22.11 flip    0       0      run/obj-determinism-f1f4/final_default_on.log
  all four touched sources, after 2-card F3 wiring  0       0      run/obj-determinism-f1f4/multigpu_final.log
  all four touched sources, after the 3 Oracle fixes 0      0      run/obj-determinism-f1f4/oracle_fix_final.log
  all four touched sources, F3-3 post-pool attempt   0      0      run/obj-determinism-f1f4/f33_final.log (superseded)
  all four touched sources, F3-3 guard+report final  0      0      run/obj-determinism-f1f4/f33_residency_final.log

  The last run is the one that counts for this record: default-ON F1, F4 and tiles, the per-card F3 wiring, and the
  F3-1/F3-2/F3-3 fixes. 0 errors; nc_engine.cu is back to 490 unused-result, the pre-change baseline, because the one
  warning my own new code produced (an unchecked cudaMemGetInfo in the allocation guard) was given the
  NC_CUDA_CHECK the file uses elsewhere. No warning on any line I added. The extra sign-compare and pass-failed
  warnings in nc_kernels.cu sit in another lane's new k_mxfp4_w1_act_grouped / ..._grouped_fixed code (line 4229
  onward), not in the DSA placement, the partial stores or the gather. That lane's fixed_trip variant keeps the
  partials store, so F3 holds on both of its paths.

  Warnings per file, final run, against the HEAD baselines captured earlier:
  nc_kernels.cu       deprecated-declarations 2, unused-result 54, sign-compare 6, unused-function 2,
                      pass-failed=transform-warning 8   (classes as HEAD; the 2 extra sign-compare and 2 extra
                      pass-failed are another lane's k_mxfp4_w1_act_grouped / ..._grouped_fixed code)
  nc_kquant_kernels.cu deprecated-declarations 2, unused-parameter 10, sign-compare 22, unused-result 8
                      (not my file; these come from another lane's edits in the working tree)
  nc_engine.cu        unused-result 490                (HEAD baseline 480; the delta is other lanes' lines)

  The 2 extra deprecated-declarations in nc_kernels.cu are rocblas_set_atomics_mode itself, which the new pin calls.
  They appear only because the standalone check passes -Wall; CMake passes -w for HIP translation units
  (engine/src/nemochonk/CMakeLists.txt:171), so the real build does not see them. Do not add
  -Wno-deprecated-declarations for them.

  One check aborted mid-run with "clang frontend command failed due to signal": clang-17 crashed inside
  TextDiagnostic::emitSnippetAndCaret with std::length_error while rendering a -Wunused-result warning on a very long
  line in another lane's region. It is a toolchain bug, not a source error: the same file compiles clean with caret
  rendering off, and the abort did not recur once that region moved. Recorded so that a future abort is not
  misdiagnosed as a code failure.

DEFERRED

  F2, promotion determinism. Plan section 3.2 makes the promotion commit and launch timing a function of the routing
  history under defaults, which changes behaviour with no flag to hide behind. The calling instruction is that the
  default path stays byte-identical, so F2 is separable and is not in this landing. Nothing here depends on it: F1, F4
  and the CPU tiles are independent, and F3 is an alternative backstop that does not need F2 to be correct.

OVERLAP WITH OTHER LANES

  nc_engine.cu, nc_engine.hpp, nc_main.cpp, nc_gguf.hpp, CMakeLists.txt, nc_kquant_kernels.cu and the new
  nc_read_pipeline.{cpp,hpp} carry other lanes' work as well. My own edits are the F4 pin call and the F3 host wiring
  and refusals; no other lane's line was reverted or reformatted.
  nc_rocblas_tuning.hpp is shared with the rocBLAS-solution lane, which added probe_handle, solution_solves and the
  verified flag in the same file. My three lines there are the shim include and the pin in state(). Both sets of edits
  are present and independent.
  During one earlier check, another lane's in-flight line in NcEngine::load did not compile (an undeclared
  stream_stats member); that was theirs and is now fixed in their code, and the final runs above are on the real file
  with no isolation.

F3 ON THIS BOX: TWO RADEON VII, PEER=-1 (the W2 regime) - what changed and why

  WHY THE >1-GPU REFUSAL WAS THERE, AND WHY IT WAS WRONG HERE
  The table is per CARD, not per run ("one buffer per card, reused by every layer", plan E14). So the objection was
  never memory: a 2-card run needs 240 MiB on card 0 and 240 MiB on card 1, not 480 MiB on one card, and the two
  cards do not share the budget. The refusal was there because the FIRST implementation had one host map and one
  device map for the whole run (Impl-level h_task_of_pair and d_task_of_pair). With two cards, whichever card
  dispatched last owned the map, so a gather on the other card would read a foreign map and sum the wrong token's
  rows. That is a real defect, but it was a defect of the WIRING, not of the sizing, so the fix is to make the
  wiring per card rather than to refuse the shape.

  WHAT CHANGED (all of it in this pass)
  - d_task_of_pair and h_task_of_pair moved from Impl to GpuCtx, so each card owns its own map and its own host
    mirror. Every use in sync_and_dispatch_moe, finish_moe_routed and finish_moe_routed_superchunk already had a
    GpuCtx& g in scope, so all of them now read g.h_task_of_pair / g.d_task_of_pair.
  - moe_partials_on moved from Impl to GpuCtx: it now means "this card holds a usable table", which is false on a
    card whose blocks are all dense and false for every card when the switch is off or on "reserve".
  - Allocation is gated on the card owning at least one MoE layer, decided from the same placement_.block_start/
    block_end the loader uses to place blocks. A card with no MoE block gets no table and its pointer stays null,
    which leaves every kernel on its atomic path there.
  - The MTP head is its own MoE layer set and always runs on the head card, so the head card is given a table even
    when its block span is all dense.
  - The allocation is guarded per card: that card's free VRAM must hold table + map + the same vram_reserve_gib the
    expert pool measures against. This is an allocation guard, not a headroom gate; the pool is sized after the
    table and simply plans fewer slots, which is the real cost and is reported instead.
  - The report line is per card and names that card's expert-slot cost, so a two-card boot shows two lines.

  NUMBERS FOR THIS BOX (2 x Radeon VII, 16368 MiB each, chunk 8192, K=10, L=768)
    partial table  8192 x 10 x 768 x 4 = 240.0 MiB  per card that owns a MoE layer
    task map       8192 x 10 x 4       =   0.3 MiB  per such card
    both cards, chunk 8192             = 480.6 MiB  total, 240.3 MiB on each card
    chunk 4096 (the auto ceiling)      = 120.0 MiB  per card
    chunk 16384                        = 480.0 MiB  per card (150.8 expert instances instead of 75.4)
  The cost is per card, never a sum of two: 240.3 MiB on each card, which is 75.4 expert instances on each card, not
  150.8 on one. That is what makes chunk 8192 affordable here.

  WHERE THE GUARD IS, AND WHY NO MiB GATE CAN WORK ON THIS BOX
  There are two different questions and only one of them has a knowable answer at load.
  (i) CAN THE ALLOCATION SUCCEED. Guarded immediately before it: free VRAM must hold table + map + the reserve. This
      is the only check that prevents a late cudaMalloc, and it is the one the code performs.
  (ii) DOES THE CARD STILL HAVE THE 512 MiB POST-LOAD HEADROOM THE PLAN'S ARMS RAN UNDER. Not knowable from a MiB
      reading, and the reason is structural, not an oversight:
      - the table is charged at :6546, before the expert pool sizes itself;
      - the pool is greedy: slots = (free - reserve) / sum_eb, so it never fails, it just plans fewer slots;
      - therefore post-load free VRAM is whatever the pool and the BF16 dense cache leave, which is about the reserve
        regardless of the table size. Confirmed by the W2 boot itself: reserve 1024 MiB, measured post-load headroom
        932 MiB on card2 and 967 on card3, i.e. BELOW the reserve, with chunk 8192 and no F3 table at all.
      So a post-load MiB gate passes for chunk 8192 and chunk 16384 alike and cannot discriminate. Three earlier
      revisions of this check tried exactly that and are recorded so they are not repeated: the free bytes before the
      card's scratch and weights; the free bytes just before the pool was sized (still holding the whole pool budget);
      and the free bytes after the pool (pinned near the reserve). None could refuse anything.
  What the loader therefore does: guards (i), then REPORTS (ii) as the quantity that actually changes - the expert
  slots per MoE layer the table costs. The report line prints the planned slots, the counterfactual without the table
  and the difference, and it prints for the reserve arm too, because reserve allocates the same table and pays the
  same residency.

  WHAT THE TABLE COSTS IN EXPERT RESIDENCY (this is why the reserve arm exists)
  One expert's bytes, from ExpertBytes at L=768, I=4096: w1_packed 1572864 + w1_scale 98304 + w2_packed 1572864 +
  w2_scale 98304 = 3342336 B = 3.188 MiB. The plan's own figure is the same MEASURED value (20.16 GiB over 6475
  streamed experts, 3.188 MiB). So the chunk-8192 table, 240.3 MiB per card, displaces 240.3 / 3.188 = 75.3 expert
  slots per card. Stated per card rather than per run: the boot reports vram_experts 4312 over both cards against
  14336 total experts (512 x 28 MoE layers), so each card holds about half the layers and its pool budget is judged
  against its own layer set. At chunk 8192 the 240.3 MiB table is 75.4 expert instances; spread over the 14 MoE layers
  a card is likely to own that is about 5.4 slots per layer, and at chunk 16384 it is 150.8 instances, about 10.8 per
  layer. NOTE a discrepancy in review: the Oracle note quoted about 20.7 MiB per expert and a 75/66 GPU0/GPU1 split.
  20.7 MiB does not match the measured 3.188 MiB (240.3/20.7 = 11.6 instances, not 75), and the code's ExpertBytes
  arithmetic at L=768, I=4096 gives the 3.188 MiB figure the plan itself states as MEASURED. The code's numbers are
  the ones used here.

  WHAT THE LOADER CAN AND CANNOT DECIDE
  It CAN refuse an allocation that would not fit at all (table + map + reserve against free VRAM at that point).
  It CANNOT refuse chunk 16384 while accepting 8192 on a headroom argument, for the structural reason above. The
  earlier claim in this record that 16384 would be refused at load is withdrawn: it was based on subtracting the
  table from the plan's 932/967 MiB post-load headroom, and that headroom is the pool's leftover, already net of the
  table, so subtracting it again double counts. Corrected figures, from the W2 boot's own numbers (reserve 1024 MiB,
  measured free 932 MiB card2 / 967 MiB card3, no F3 table present):
    the measured post-load free is 932 and 967 MiB, i.e. 92 and 35 MiB BELOW the 1024 MiB reserve. The pool runs
    slightly into the reserve on this box already, so there is no spare MiB anywhere for a gate to protect.
  What the table really costs is residency, and that is what the loader now prints. At chunk 8192 the table is
  240.3 MiB per card = 240.3 / 3.188 = 75.4 expert instances, i.e. 5.4 slots per MoE layer if 14 MoE layers sit on
  the card, or 10.8 slots per layer at chunk 16384 (150.8 instances). That is the cost the "reserve" arm exists to
  separate, and it is the number to read in the boot log, not a MiB headroom.

  STILL REFUSED WITH F3: --superchunk, --peer-device/--peer-auto, K-quant routed experts. None of them is the W2
  configuration, so the gate regime runs.

  THREE DEFECTS FOUND IN ORACLE REVIEW OF THIS RELAXATION, AND HOW EACH IS FIXED
  F3-1 the map was not uploaded on the group-packet path. For T 2..6 with T*K <= 64 the emission stages into a group
       packet, and the upload of d_task_of_pair sat in the other branch, so the device map kept a previous layer's
       rows and the gather summed them. Fixed: the upload now sits outside both table forms, after the packet/table
       copy, and runs whenever the switch is on. This affected small-T prefill and decode-verify, not the big chunk.
  F3-2 a launch with zero GPU task rows left the device map stale. All three uploads were gated on gcnt > 0 or
       grp_cnt > 0, while the gather runs whenever the switch is on, so a layer whose pairs all ran on the CPU pool,
       the peer or the staged path would gather the previous layer's rows. Fixed: the map is uploaded unconditionally
       when the switch is on, so such a launch publishes an all--1 map; the gather then writes 0 for each row and the
       peer and CPU adds accumulate onto it, which is the correct result and the same 0 the accumulator had.
  F3-3 the fit test never tested what it claimed, three times over, and the third review settled it. Version 1 compared
       the free bytes captured before this card's scratch and weights. Version 2 compared them just before the pool
       was sized, so the figure still held the whole pool budget (7.15 / 6.28 GiB). Version 3 compared them after the
       pool, where a greedy pool has already pinned free VRAM near the reserve. None of the three could refuse a chunk
       that really does not fit, and the third one could not discriminate 8192 from 16384 either. Fixed in the way the
       structure allows: the allocation is guarded where a guard is meaningful (free VRAM against table + map +
       reserve, immediately before the allocation), the false post-load gate is deleted rather than restated, and the
       table's real cost - expert slots per MoE layer - is printed at the pool for both the "1" and the "reserve" arm.
       The journal's earlier "16384 is refused" claim is withdrawn. See the guard section.

  NOT VERIFIED ON HARDWARE: this pass is compile-only. The two-card path has not been booted or measured, and the
  residency figures above are arithmetic from ExpertBytes and the W2 boot's own numbers, not a measurement of an F3
  run. The first real checks are the two per-card lines the loader prints:
    [nc] STRATA_NC_MOE_PARTIALS=1: 240 MiB partial table plus 0 MiB task map on card <N> costs <C> of <S> expert
         slots per MoE layer (<P> planned, <S> without the table); <L> MiB of expert budget left over
  and, on the next line, the pool's own slots_per_layer. The first line is a report, not a gate: it will print the
  same value whether the run is accepted or not, so a value that looks wrong is a finding about the arithmetic, not
  a refusal.

BEHAVIOUR CHANGE TO STATE PLAINLY

  Three things are no longer the previous release's behaviour by default, on the operator's decision 22.11:
  the DSA sparse list is now ascending instead of ticket-ordered, rocBLAS atomics are off on every handle, and the
  CPU expert pool hands out fixed tile strides instead of tickets. Results can differ in the last bits from a build
  before this change, which is the point of it, but a sha comparison against an older binary is not a regression
  signal. Each one is individually reverted with the matching env var set to 0, from the same binary.

OPEN ISSUES

  - The F3 table is 240 MiB per card, which by itself moves expert residency, the largest known mechanism of the very
    nondeterminism it is meant to remove. This is why the reserve arm exists (STRATA_NC_MOE_PARTIALS=reserve): an F3
    comparison must be run against that arm of the same binary, never against the default.
  - No unit test was added or run. The plan's B3 blocks (ordered-vs-legacy set equality, ascending order, tie rule, a
    stale-row block for the task map, and a gather-versus-atomic equivalence block) are still to be written, and the
    JS model above covers only the first two of them, for the selectors.
  - Nothing was measured. Every number in this record is either a byte count from the allocation arithmetic or a
    compile result. In particular the two-card F3 path has never been booted, so its first real evidence will be the
    loader's per-card table line and then a run.
