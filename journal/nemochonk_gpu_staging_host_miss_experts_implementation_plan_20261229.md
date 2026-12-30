NEMOCHONK GPU STAGING OF HOST-MISS EXPERTS: implementation plan (opt-in, signed-off rounding arm)
2026-12-29. Repository /mnt/srcds/land-nemochonk/merge, branch nemochonk-merge, HEAD 066c703b8f.
Engine tree is 8c93e80d98 "[Engine] layer-major super-chunk prefill with A1 stream stats (S=0 default off)";
git diff --stat 8c93e80d98 HEAD -- engine/ is empty, so every engine line number below is valid at HEAD.

Read-only lane. No engine edit, no build, no boot, no GPU, no port 8010/8009, no stage, no commit.
The only file this lane writes is this one.

Labels: MEASURED (source named), CODE FACT (file:line at 8c93e80d98), EST (arithmetic shown),
UNVERIFIED (read, not run).

FILE:LINE SHORTHAND
  X:   engine/src/nemochonk/nc_engine.cu          B:   engine/src/nemochonk/nc_cpu_mxfp4_avx2.cpp
  K:   engine/src/nemochonk/nc_kernels.cu         A:   engine/src/nemochonk/nc_cpu_mxfp4.cpp
  GRP: engine/include/strata/nemochonk/nc_grouped_tokens.hpp
  W2:  out/nemochonk_window_20261229_nemochonk_superchunk_stream_stats_and_rocblas_table_w2/
  CPU: journal/nemochonk_cpu_expert_path_design_20261229.md
  XC:  journal/nemochonk_cross_card_pipeline_design_20261229.md
  WIDE: journal/nemochonk_wider_mxfp4_expert_groups_design_20261229.md

============================================================================
0. THE PLAN IN ONE PARAGRAPH
============================================================================
Route the experts that are RESIDENT in host RAM but are computed by the CPU AVX2 pool through the cold-staging
machinery that already exists, so the GPU computes them instead. Keep the existing pinned ping-pong stage, keep
use_tc=false (never enable tensor cores on gfx906 to buy this), keep the CPU pool as the fallback, and put the
whole change behind one opt-in flag whose default leaves the path byte identical. The rounding is NOT neutral: the
GPU sums a dot product in a different order and applies the block scale in a different place, so this is a
signed-off rounding arm under rule 72, gated by the standing PPL/KL bars instead of by a token sha (a sha gate is
unavailable: the unmodified control binary failed its own temp-0 pair twice in W2).

The exchange rate is close and not obviously positive, and the plan says so before the measurement instead of
after. The pool is asked for 8.48 TFLOP per 8k chunk from 3549 resident experts at about 190 token rows each,
which is 207 GFLOP/s of real arithmetic (it is not spin, section 2.1). Moving it to the GPU costs 2.18 to 12.66 s
of card time depending on the achieved efficiency, and saves a third to all of the 41.0 s pool wait. The nine
combinations are tabulated in 8.2: 1.00x at the worst corner, 1.43x at the best, median about 1.16x. Round 0b in
section 12 measures the one variable that decides which end it lands on, in minutes, before a window is spent.

============================================================================
1. THE LEVER IS ALREADY IN THE CODE AND IS DEAD ON gfx906 BY CONSTRUCTION
============================================================================
  1.1 The cold path stages a blob into a pinned host buffer, copies it H2D on a second stream, runs the grouped
      MXFP4 kernels and adds the result into d_latent_accum. Chunk-major executor: X:3902-3989 (the super-chunk
      copy at X:3683-3795 is the same code and is not used here). Stage declarations: X:605-617. Allocation:
      X:6130-6174. Two ping-pong buffers (X:606-608), each cslots experts wide, with
      cslots = min(max(32 MiB / expert blob, K), 32) at X:6133-6134, which is 10 slots at this model's 3.1875 MiB
      blob (MEASURED blob size: 20.16 GiB / 6475 streamed experts = 3.1882 MiB, boot line W2/b2_s0_engine.log:8;
      the exact w1+w2 blob is 4096 x 768 x 0.53125 x 2 = 3,342,336 B = 3.1875 MiB, and 32 MiB / 3.1875 MiB =
      10.04 floors to 10 either way).
  1.2 The cold path already accepts a host-resident expert unchanged. read_expert_blob takes the resident branch
      and memcpys out of the arena instead of preading the GGUF (X:2490-2495, the host_resident branch at
      X:2492-2494), and the executor's own comment at X:3929-3931 says so. The machinery this plan wants is the
      machinery that exists.
  1.3 What keeps host-resident experts on the CPU is ONE gate, X:3307-3310:
        use_pcie_cold = (T >= cold_stage_min_t) && cold_stage_slots > 0 && nc_tc_ok(g.sm_version) &&
                        !m.pinned_mxfp4_no_host && !m.slices.empty() && (fmt is MXFP4 or KQUANT)
      and nc_tc_ok returns false unconditionally under STRATA_USE_HIP (X:43-48). On gfx906 the gate is false, so
      every host-resident miss is handed to the CPU pool (X:3345-3355). Only a genuinely non-resident expert
      reaches plan.cold_pcie, because it has nowhere else to run (X:3357-3360).
  1.4 The executor half of that gate is separate and already supports the non-TC kernels:
      cold_grp = nc_plan_mxfp4_grouped(tc_shape, nc_tc_ok(...)) at X:3903-3907, which on HIP is
      {8 tokens, use_tc=false} (GRP:12-33), and the dispatcher forces use_tc=false under STRATA_USE_HIP
      (K:4686-4687).
  Consequence: the only thing to build is the second decision CPU:455-460 names. Separate "should this expert be
  staged on the GPU" from "are tensor cores available". nc_tc_ok must not be touched.

============================================================================
2. THE MEASURED PRIZE, AND WHY 41 PERCENT IS NOT THE PRIZE
============================================================================
A1 counters, MEASURED, W2 per-leg _stream_stats.txt, prefill chunk only (the tail chunk of 2 tokens is excluded):

  leg        wall ms   cpu_join        gpu_sync        cold_read       router          cpu_join % of wall
  lw2a_8k     92310    41032  44.5%    22439  24.3%    23216  25.2%     4746   5.1%    41.0%
  lw2b_16k   156940    64252  40.9%    46126  29.4%    37154  23.7%     8503   5.4%    40.9%
  lw3a_8k     99813    43879  44.0%     5925   5.9%    22116  22.2%    10968  11.0%    44.0%
  lw3b_16k   179771    71595  39.8%     4092   2.3%    41685  23.2%    20081  11.2%    39.8%
  lw4a_16k   173714    91064  52.4%     2601   1.5%    24461  14.1%    20105  11.6%    52.4%
  lw4b_8k     83954    32876  39.2%    23082  27.5%    22847  27.2%     4528   5.4%    39.2%
  router_sync, cold_read, gpu_sync, cpu_join, h2d_copy and promo summed over the six legs give 76.8 to 99.8
  percent of wall, so these waits overlap each other and are NOT a partition of the wall.
  The chunk-major legs (lw2a, lw2b, lw4b) are the ones this plan is measured against, because it is an S=0 arm.

  2.1 cpu_join_ms is the largest single term in five of six legs, but two facts must be stated before it is used
      as a target.
      (a) Its semantics. It is recorded on the host clock around the wait, at X:4014-4018 for the chunk-major
          path and X:3814-3820 for the super-chunk path, so it is the host's wait for the pool AFTER it submitted
          the GPU work and started the pool asynchronously (start_groups_async at X:3573-3577, wait at
          X:4016-4018). It is not pure CPU cost and it is not on the GPU's clock (XC:96-98 says the same).
      (b) The work behind it is real. The pool reaches 160 to 275 GFLOP/s of arithmetic (CPU:410-419), 17 to 29
          percent of seven Zen3 cores' peak. This plan's own derivation in 3.2 anchors the bottom of that band
          (147 rows per resident expert implies 6.56 TFLOP, i.e. 160 GFLOP/s over the measured 41.03 s) and the
          working figure of 190 rows gives 207 GFLOP/s, both from the routing mix and the measured cpu_join alone.
      Together: 41 percent is an UPPER bound on the removable wall, and the number that matters is the part of it
      that is genuinely serial.

  2.2 A useful negative from the same table: cpu_join + gpu_sync + cold_read reaches 99.7 and 99.8 percent of
      wall on lw2a and lw2b, but only 76.8 to 83.6 on the super-chunk legs. The difference is the super-chunk's
      SYNCHRONOUS pool call (X:3810-3823, whose gap the code's own comment at X:3799-3801 records). That is one
      more reason to leave the super-chunk out of this arm entirely.

============================================================================
3. WHICH EXPERTS GO TO THE GPU, AND HOW MUCH WORK THAT IS
============================================================================
  3.1 The decision site. Chunk-major bucketing exists twice. The packet path (T <= 6) is X:3139-3167 and
      increments stats.cpu_expert_misses at X:3148; the main path is X:3226-3262 and increments it at X:3237.
      Both test host_resident() before choosing the pool (X:3149) or the cold stage (X:3355).
      The change, in the per-expert branch:
        keep the VRAM-slot test first (X:3107-3110 and X:3226-3229: the slot is looked up BEFORE anything else,
        so a VRAM-resident expert never reaches this decision);
        then, when the flag is set and fmt is MXFP4 or KQUANT and T >= cold_stage_min_t, push the expert into
        plan.cold_pcie exactly as X:3165 / X:3358-3360 already do for a non-resident one;
        otherwise build the CpuExpertGroup exactly as today.
      No merge step is needed: the bucket that holds cold work is keyed by expert id (X:3321-3345) and both push
      sites append to it, so a resident expert appears once per layer in plan.cold_pcie, exactly like a streamed
      one.

  3.2 How many rows a host-resident expert carries per chunk, and the bounds on that number. Every input is
      MEASURED: hit 63.9 percent at 8k (W2/lw2a_8k_engine_slice.log:14), chunk 8227 tokens, K = 10, 28 MoE
      layers, 3549 host-resident layer-experts and 6475 streamed (boot line W2/b2_s0_engine.log:8), and 6412
      streamed expert visits and 3549 resident ones per chunk (the streamed count is MEASURED as cold_experts on
      lw2a; the resident count is every resident expert, since all 3549 are visited once per chunk under the same
      reasoning that gives 6412 of 6475 streamed).
        total expert routes per chunk     = 28 x 8227 x 10            = 2,303,560
        routes answered by VRAM slots     = 0.639 x 2,303,560         = 1,471,975
        routes left to non-VRAM experts                                = 831,585
        uniform split over all 9961 non-VRAM visits = 83 rows each.
      Two independent anchors then bound the RESIDENT set above the uniform figure:
        (i)  UPPER: if the streamed set served nothing, all 831,585 routes are resident, 831,585/3549 = 234 rows.
        (ii) LOWER, from the CPU's own arithmetic: CPU:419 measures the pool at 160 to 275 GFLOP/s. At 12.583
             MFLOP per (expert, token) pair (CPU:416-417), 160 GFLOP/s over 41.03 s of measured cpu_join implies
             6.56 TFLOP, i.e. 147 rows per resident visit. So the resident set carries at least 147 rows.
      Working figure: 190 rows (147 to 234 is the band), which is 8.48 TFLOP and 207 GFLOP/s - inside the measured
      band, and above the uniform 83, which is the expected direction because an expert is resident precisely
      because it is hot. The GPU term in section 4 scales LINEARLY with this number, so the lower anchor 147 cuts
      it by 23 percent and the upper anchor 234 raises it by the same amount.
      This is derived, not counted: no counter prints the pool's expert or row count today, which is why section 11
      makes cpu_pool_experts the first deliverable and R1 the first risk.
  3.3 What follows for the streamed set, and why the two sets must be costed separately. Streamed experts are
      6412 of 9961 non-VRAM visits and, by the same subtraction, carry the residual 0 to 148 rows each (uniform
      gives 83). Their per-visit cost is MEASURED at 14.66 ms of wall and 3.47 ms of disk per visit on lw2b
      (156,940 ms of wall over 10,705 reads, and 37,154 ms of cold_read over the same), so the streaming path is
      already paying for exactly the same "stage once, run many groups" shape this plan reuses. That is the
      strongest argument that staging a resident expert at 190 rows is affordable: 24 groups per expert is what
      the executor already does 6412 times per chunk. What the streamed figure does NOT show is the GPU cost of
      those groups, because its 14.66 ms per visit is mostly waiting on a 3.47 ms disk read and a 4.31 ms
      gpu_sync; section 4.4 therefore costs the resident set from FLOPs instead.
      It also corrects a figure inherited from CPU:490-501, which costed a staged expert at 160 rows: 160 is the
      LAYER-EXPERT AVERAGE under uniform routing (CPU:405-419), and the per-visit figure here is 83 uniform,
      147 to 234 resident. The estimate below uses 190 and states the band.

  3.4 Which expert does NOT go to the GPU. Never stage a host-resident expert when
      - it also holds a VRAM slot (unreachable here, tested first at X:3226-3229 and X:3107-3110);
      - its format is neither MXFP4 nor KQUANT (the staging reader refuses them, X:2500-2506);
      - T < cold_stage_min_t (declared 512 at X:607, but the host-budget path that this arm needs forces it to 32
        at X:6127-6128, so the live gate on this box is T >= 32, not 512);
      - m.pinned_mxfp4_no_host is set, which means there is no host copy to copy out of (X:430, X:3310);
      - it is a promotion candidate this chunk (see 5.4).

============================================================================
4. BATCH COMPOSITION: THE PART THAT DECIDES THE COST
============================================================================
  4.1 A staged expert carries about 190 rows (3.2) and the GPU grouped kernels cap a group at 8 token ids and
      DROP the rest: s_toks[8] at K:4023-4025, both non-TC kernels stop at m < 8 (K:4075, K:4163), stated in
      GRP:12-17. So one staged expert becomes ceil(190/8) = 24 groups, and 30 at the upper anchor of 234
      (ceil(234/8) = 30, not 28: 28 x 8 = 224 < 234).
      The executor already emits ceil(rows/8) groups for a streamed expert the same way (X:3926-3957), so this is
      existing behaviour at a different scale, not a new code path.
  4.2 One stage per expert per chunk, many groups against it. The executor already does exactly this: it copies
      the expert once (X:3926-3957 builds every group against one d_stage_base + off) and emits all of its groups
      in the batch (X:3941-3957), then batches the launches so one kernel call covers up to cslots experts
      (X:3911-3914 and X:3976-3987). The comment at X:3697-3699 states the rule for the super-chunk path: "Each
      distinct streamed expert is staged once and every one of its <=max_cg-row groups is emitted against that
      one staged blob". Therefore:
        memcpy out of the arena + H2D: once per expert per chunk = 3549 copies.
        kernel launches: 3549 x 24 = 85,176 groups at 190 rows (106,470 at the 234-row anchor, 3549 x 30),
        emitted in batches, not one launch each.
      This is the answer to the "avoid re-reading host experts" requirement, and it needs no new code.
  4.3 Padding every staged expert to a fixed-width group was considered and is REJECTED, for a reason specific to
      this model: at 190 rows per expert there is nothing to pad. The 190 rows fill 23 groups of 8 plus one of 6,
      so the fill waste is 2 of 192 rows, 1.0 percent. The argument still matters for another model or a smaller
      chunk, where a visited expert may carry one or two rows, and there the answer is the opposite: do not stage
      it at all. The per-expert copy is 0.87 ms (0.33 ms of memcpy out of the arena at 10 GB/s plus 0.53 ms of H2D
      at 6.3 GB/s), using the box's MEASURED link rate of 6.2 to 6.7 GB/s (journal/
      nemochonk_qwen38_decode_and_serving_transfer_20261229.md:39 and :171), NOT the 12 GB/s the planner assumes for
      H2D (XC:122-124) and the box does not measure. Against 0.0609 ms per row of replaced CPU wall (MEASURED:
      cpu_join 41,031.957 ms / 3549 visits / 190 rows), a 1-row expert costs 14.2 times its own CPU time to stage,
      a 10-row expert 1.42 times (142 percent), and a 190-row expert 7.5 percent. Hence cold_stage_min_rows = 41:
      the copy may be at most 35 percent of the replaced CPU time, so that time must reach 0.87 / 0.35 = 2.47 ms,
      which is 2.47 / 0.0609 = 40.6 rows, rounded up to 41 (the old 28 was the same rule at the old 0.59 ms copy:
      0.59 / 0.35 / 0.0609 = 27.7). The gate never binds at this model's geometry and exists to stop a future model
      from staging singles.
  4.4 The GPU cost of the work being moved, EST, in FLOPs rather than instruction counts, because the two units
      are easy to confuse and one of them (an op count per thread from WIDE section 3) gives an answer 10x off.
      The work is fixed: 190 rows x 3549 experts x 12.583 MFLOP per (expert, token) pair = 8.48 TFLOP per 8k chunk
      (147 rows gives 6.56, and 234 gives 10.45; 3.2).
      One Radeon VII is 13.4 TFLOP/s FP32 nominal, so the band is entirely a question of achieved efficiency:
        at 100 percent (0.63 s), at 29 percent = 2.18 s, at 10 percent = 6.33 s, at 5 percent = 12.66 s.
      Which end to believe: XC:432-434 derives a FEW percent for the GPU expert stream today, from the observation
      that a 40 percent-busy card doing 21.7 TFLOP per 120k slice is nowhere near its rate, and CPU:432-434 draws
      the same conclusion. So the honest working band is 5 to 29 percent, i.e. 2.18 to 12.66 s per 8k chunk, and
      the matrix in 8.2 carries both ends rather than picking one.
      What makes the arm feasible at all: the GPU is 34 percent busy in stage A's 8k equivalent of 47.3 s, so there
      are 62.4 s of GPU idle per 8k chunk across both cards over stage A (2 x 47.3 x 0.66 = 2 x 31.2) and 31.2 s on
      card2 alone (47.3 x 0.66); the earlier 60.9 s was 92.31 x 0.66, i.e. one card idle over the whole chunk,
      which is not what stage A is. Even the worst case, 12.66 s, fits inside card2's 31.2 s of idle. The binding
      constraint on this arm is therefore NOT GPU capacity; it is that the GPU must be doing this work INSTEAD of
      waiting rather than in addition to waiting, which is to say whether the CPU wait is on the critical path
      (8.2).
  4.5 The copy cost, EST and fully overlappable. 3549 experts x 3.1875 MiB = 11.05 GiB = 11.86 GB per 8k chunk:
      1.19 s of memcpy out of the arena at 10 GB/s and 1.88 s of H2D at the box's MEASURED 6.3 GB/s (3.07 s of copy
      in total), both on g.copy_stream (X:3960-3971). The planner's own 12 GB/s H2D figure (XC:122-124) would give
      0.99 s and a 2.17 s total, but the box does not measure that link rate; 6.3 GB/s is the number to plan with.
      3.1 s per chunk against 92.31 s of wall, and the two buffers are fenced so the copy of batch n+1 runs while
      batch n computes (4.6). Launch overhead is negligible and worth stating: 3549 experts x 24 groups = 85,176
      groups, taken in batches of 32 experts (768 groups) by one nc_mxfp4_experts_gpu_grouped call (X:3984-3987),
      so 111 batches and 222 kernel launches per chunk.
  4.6 The overlap that makes this work, already present and not to be re-timed:
      fill the pinned buffer, submit the H2D on copy_stream, record ev_cold_copy (X:3960-3971);
      the compute stream waits only that event (X:3974);
      the next batch that reuses the buffer first waits ev_cold_compute[buf] (X:3914-3920).
      Filling buffer B therefore overlaps computing buffer A, which is what a two-buffer ring is for. No new
      stream, no new event, and no fence added to the default path.

============================================================================
5. THE DESIGN, PIECE BY PIECE
============================================================================
  5.1 One option, one gate, no kernel change.
      Add to NcOptions a bool stage_host_miss (CLI --stage-host-miss 0|1, documented beside --host-experts-gb at
      nc_main.cpp:146-150), and to GpuCtx an int holding the resolved flag and an int holding the resolved stage
      depth, both beside cold_stage_min_t (X:607). The gate:
        stage_host_miss = opts.stage_host_miss && g.cold_stage_slots > 0 && !m.pinned_mxfp4_no_host &&
                          T >= g.cold_stage_min_t && (fmt is MXFP4 or KQUANT)
      nc_tc_ok appears in it nowhere and the kernels are untouched: the non-TC grouped dispatch already runs with
      use_tc=false on HIP (K:4686-4687, GRP:29-33).

  5.2 Pinned buffers: reuse, deepen from 10 to 32 slots. The stage is already pinned, already charged to the host
      budget and already owned by one copy stream (X:608-617, X:6140-6166). With the flag on, cslots becomes 32,
      the same cap the code already uses at X:6134:
        pinned host: 2 x 32 x 3.1875 MiB = 204.0 MiB   (today 2 x 10 x 3.1875 = 63.75 MiB)
        VRAM:        2 x 32 x 3.1875 MiB = 204.0 MiB   (today 63.75 MiB)
        delta:       +140.25 MiB per card (32 x 3.1875)
      Why 32 and not 10: a batch of 32 experts is 32 x 24 = 768 groups, which the kernel takes in one call
      (n_groups is a kernel argument, K:4678-4684). One batch's copy is 32 x 3.1875 = 102 MiB = 107 MB, which is
      17.0 ms of H2D at the box's MEASURED 6.3 GB/s (8.9 ms at the planner's unmeasured 12 GB/s), against 19.6 ms
      to 114 ms of compute for the same batch (2.18 to 12.66 s over 111 batches). The tight case is the FAST
      kernel, 19.6 ms of compute per batch: 17.0 ms of copy against it fits, with a 2.6 ms margin, and the margin
      is gone on a link slower than about 5.5 GB/s. The planner's unmeasured 12 GB/s would have shown 8.9 ms and
      hidden that. A deeper stage buys nothing further because the fill is a memcpy out of RAM, not a disk read,
      so there is no I/O latency to hide.
      Token/group/weight tables need no resize: max_tk = Tmax x K = 81,920 entries per buffer already
      (X:6135-6136), and a batch of 32 experts x 190 rows = 6,080 rows fits it (7,488 at the 234-row anchor).
      HOST BUDGET BLOCKER, handle explicitly: the charge at X:6140-6146 lands on a budget that is exactly full
      (MEASURED, boot line W2/b2_s0_engine.log:8 "total 20.00 / 20.00 GiB"). The arm must raise --host-total-gb
      from 20 to 21 in BOTH arms and verify afterwards that the boot line still reports arena 16.15 GiB,
      host-only 3549/10024 and streamed 6475. If any of those three moved, residency changed and the A/B is
      confounded: stop and re-boot.

  5.3 Which experts per chunk. All host-resident misses that pass 3.4, once each. There is no row-count filter:
      4.3 shows the copy is amortised over 24 groups. The cut-off cold_stage_min_rows = 41 exists anyway, because a
      different model may visit an expert once or twice, and the first measurement run records the row histogram
      (section 11) so the value is checked rather than assumed.

  5.4 Interplay with VRAM expert slots and with promotion.
      - The staged blob lives in the cold stage, NOT in the expert pool: m.expert_to_slot, vram_slots and
        expert_hits are untouched, so vram_experts must read 4312/14336 in BOTH arms. That is the decisive
        advantage over the rejected super-chunk carrier, which cost 308 experts of residency at S=16384
        (MEASURED, W2/window_summary.txt section 7).
      - Promotion keeps working, and must. The candidate test at X:3246-3257 (main path) and X:3167-3171 (packet
        path) runs in the bucketing loops, BEFORE the pool-or-stage choice, so a staged expert remains a
        candidate exactly as a pool expert does. Leave it there: moving it below the staging decision would stop
        a hot staged expert from ever being promoted, and residency would drift (CPU:440-443 makes the same
        point about any change that routes experts differently).
      - Do not stage and promote the same expert in one layer. MAX_PROMO_BATCH is 6 per layer (X:451, X:3247) and
        the promotion copy is a host round trip, not D2D: read_expert_blob into the pinned h_promo_ring (X:4082)
        and then cudaMemcpyAsync HostToDevice (X:4086-4088), so paying for both twice in one layer is
        pure waste. One integer compare at the decision point is enough: leave to promotion any expert with
        expert_hits > promote_thresh + 1, stage the rest.

  5.5 Refusals with the flag on, each with a named message, never a silent fallback: --elastic 1, --peer-device
      >= 0, --superchunk > 0 (measured slower at every S, W2/window_summary.txt section 1, and its pool call is
      synchronous), cold_stage_slots == 0, and a host-resident miss whose format is neither MXFP4 nor KQUANT.
      Each of these re-plans residency or the pool for the same VRAM, and an unmeasured interaction is not worth a
      silent behaviour change.

  5.6 One pass per chunk, stated as a rule. plan.cold_pcie is cleared per layer (X:3042-3043) and keyed by expert
      id, so a resident expert appears at most once per layer, and the executor stages each entry once (4.2). The
      only way to re-read a resident expert within a chunk would be to re-add it for a later row block; the
      bucketing is a single pass over the chunk's routing set, so that cannot happen. For the measured
      configuration T == chunk == Tmax (X:5451-5452; the A1 lines confirm chunk_tokens 8227 and 16419), so one
      forward call is one chunk; a longer prompt is split into chunk-sized forward calls by the caller and each
      call stages its own experts once.

============================================================================
6. VRAM AND RAM BUDGET
============================================================================
  MEASURED floors (W2/legs_table.csv, post-load): card2 929 to 936 MiB, card3 964 MiB of VRAM headroom against
  the standing 512 MiB post-load gate; MemAvailable floor 8091 MiB; engine VmWSwap 0.

  item                           today, per card   flag on, per card   delta
  d_cold_stage (VRAM)            2 x 10 x 3.1875    2 x 32 x 3.1875     +140.25 MiB
                                 = 63.75 MiB        = 204.0 MiB
  pinned host stage              63.75 MiB          204.0 MiB           +140.25 MiB RAM per card
  group/token/weight tables      3.8 MiB            3.8 MiB             0
  expert VRAM pool               4312 slots         4312 slots          0
  worst-case headroom after load 929 MiB (card2)    791 MiB             140 MiB, still above the 512 gate

  VRAM cost 280.5 MiB across both cards (2 x 140.25), 15 percent of card2's 929 MiB margin, and NO residency
  change. RAM cost 280.5 MiB, charged to a host budget that must be raised by 1 GiB first (5.2).

============================================================================
7. WHAT CHANGES IN THE ROUNDING, AND WHY IT IS NOT EXACT
============================================================================
  7.1 CPU W1 per row (B:104-113, B:138-142, B:19-25):
        per 32-weight block: acc = mul(q0,x0), fma(q1,x1), fma(q2,x2), fma(q3,x3)
        then total = fma(blk_acc, 0.5f * e8m0, total)                     the scale is applied LAST
        row sum: hsum256 = add(lo,hi) then two _mm_hadd_ps                  tree ((s0+s4)+(s1+s5)) + ((s2+s6)+(s3+s7))
  7.2 GPU W1 per row (K:4033-4035, K:4063-4070, K:4081-4082, K:4090-4092):
        scale folded into every weight first: w_i = dequant(nibble) * (0.5f * e8m0)
        then 8 chained fmaf into acc[m]
        row sum: __shfl_xor_sync with offsets 4, 2, 1                       an 8-lane butterfly
  7.3 Five independent differences, not one:
        (i)   the 0.5 x e8m0 factor is applied per weight BEFORE the products on the GPU and once per block AFTER
              them on the CPU: different float bits even with identical integer products;
        (ii)  a different reduction tree (add + two hadd versus xor butterfly 4/2/1);
        (iii) different values per accumulator lane: each CPU lane holds positions j, j+8, j+16, j+24 of a block
              and walks blocks ascending, each GPU sub-lane takes every eighth block and, inside a block, four
              chunks of 8 weights (K:4028-4082);
        (iv)  W2 combines with atomicAdd into latent_accum (K:4177-4183) with no fixed order across groups, while
              the pool reduces private thread buffers in a fixed thread order (A:1100-1103);
        (v)   the one an earlier note did not name: the pool accumulates into h_latent_cpu_ring from zero and then
              nc_add_f32 adds that to d_latent_accum (X:4016-4029), whereas a GPU expert accumulates directly
              into d_latent_accum and the final bf16 conversion happens after (X:4033-4037). Moving an expert
              therefore changes WHICH sum its contribution joins, not only the order inside its own dot product.
  7.4 Verdict, agreeing with CPU:481-486: the CPU order IS emulatable, but only by a new kernel whose sole purpose
      is to reproduce another kernel's rounding, and it would be slower than the kernel it imitates. Take the
      sign-off route (rule 72), not the emulation route.

============================================================================
8. EXPECTED WALL SAVING
============================================================================
  8.1 The wall model, EST, anchored on MEASURED stages. XC:81-84 measures the 120k slice as stage A = 39.68 s
      (card2's 14 MoE layers, the CPU-heavy half) and stage B = 36.43 s (card3's half, GPU-heavy), summing to
      76.1 s against a 77.5 s slice. Scaling that split to the 8k leg's 92.31 s prefill wall gives
      A(8k) = 47.3 s and B(8k) = 43.4 s, and the measured cpu_join of 41.0 s sits entirely inside A, because the
      pool only ever serves card2's layers (X:3307-3310 with the placement in 3.2: card2 holds the host-only
      experts, card3's are streamed).
      Therefore: wall(8k) = 92.31 - x + gpu + copy, where x is the genuinely removable part of the 41.0 s pool
      wait, gpu is 8.48 TFLOP at the achieved efficiency (4.4: 2.18 s at 29 percent, 6.33 at 10, 12.66 at 5), and
      copy is 3.1 s (4.5, at the box's measured 6.3 GB/s link) of which about half is exposed in a bubble.
  8.2 The arm is a two-variable problem and both variables are unknown, so report the matrix, not a point.
        removable x \ GPU eff    5% (12.66)  10% (6.33)   29% (2.18)
        13.9 s (34% of cpu_join)  1.00x        1.07x        1.12x
        20.5 s (half of cpu_join) 1.07x        1.16x        1.22x
        31.4 s (34% of wall)      1.23x        1.34x        1.43x
        baseline MEASURED 89.1 tok/s at 8227 tokens; a cell is 92.31 / (92.31 - x + gpu_effect, with 1.5 s of
        exposed copy, i.e. about half of 8.1's 3.1 s) and the tok/s is 8227 divided by that wall.
        The row at 31.4 s is the optimistic reading (the whole measured CPU-attributable idle), 20.5 s is half the
        pool wait, and 13.9 s is a third of it; the columns are the achieved FP32 efficiency of the grouped kernel.

  8.3 Read the matrix honestly, three things follow, and the third is the actionable one.
      (a) The arm is NOT a free win. At the pessimistic corner (5 percent GPU efficiency, only a third of the pool
          wait exposed) it is exactly break-even, 1.00x, and anything less removable than a third makes it a
          regression. A plan that quoted 1.43x would be quoting the top corner as if it were the answer. The
          break-even requirement, stated once: the removable wall must exceed the added card time plus the exposed
          copy, i.e. x > 14.2 s at 5 percent efficiency, x > 7.9 s at 10 percent, x > 3.7 s at 29 percent
          (12.66 + 1.5, 6.33 + 1.5, 2.18 + 1.5).
      (b) The median of the matrix is about 1.16x (the nine cells are 1.00, 1.07, 1.07, 1.12, 1.16, 1.22, 1.23,
          1.34, 1.43), which is the number to carry into a decision, with the band 1.00x to 1.43x stated beside it.
      (c) The GPU efficiency column is measurable in MINUTES, before any boot, and it is the variable that
          decides whether the arm is worth a measurement window at all. Round 0b in section 12 does exactly that:
          time nc_mxfp4_experts_gpu_grouped on 32 staged experts x 24 groups against a known 8.48 TFLOP of work.
          If it comes back at 5 percent, park the arm until the kernel work has landed; at 29 percent, run it.
  8.4 State the ceiling and the floor together, because they are far apart and the A/B settles it: the naive
      serial reading wall - cpu_join + gpu + copy, with gpu at its best case of 2.18 s, is
      92.31 - 41.0 + 2.18 + 1.5 = 55.0 s -> 149.5 tok/s (1.68x), and that is a WRONG upper bound for the reason in
      2.1(a) plus its assumption that every second of the pool wait is exposed. Report the matrix of 8.2, never a
      single factor.
  8.5 What the arm must not be credited with: no second-order gain. After staging, the pool has no work, and its
      seven host threads cannot help the read path, which is single-threaded per expert. XC:307-309 makes the same
      point for pipelines: overlap does not create CPU capacity, and here none is redeployed.
  8.6 One small EXACT side benefit: on a layer whose pool bucket is empty, the per-layer 24 MiB H2D of the pool
      output disappears (cudaMemcpyAsync at X:4026-4027) along with the memset at X:3571. With every host-resident
      expert staged, that is 14 layers x 24 MiB = 336 MiB per 8k chunk, about 56 ms at the box's measured
      6.3 GB/s (29 ms at the planner's unmeasured 12 GB/s). Tiny, exact, and
      worth printing because it is a saving with no rounding attached to it.
  8.7 Scaling. The arm touches only the CPU term, which does not grow with context the way the read term does
      (2.57 MiB/token at 8k against 2.08 at 120k, CPU:513-516), so the percent gain is expected to SHRINK at 120k.
      Do not extrapolate the 8k number upward.

============================================================================
9. OPT-IN SWITCH AND THE PATH THAT MUST NOT MOVE
============================================================================
  Flag:      --stage-host-miss 0|1, default 0. Env mirror STRATA_NC_STAGE_HOST_MISS, for parity with
             STRATA_NC_STREAM_STATS (X:57-64) and STRATA_PCIE_COLD_PREFILL (X:6054-6055).
  Refusals:  5.5.
  Default path provably unchanged in three checkable ways, because a binary hash cannot prove it (the code
             changed): nc_tc_ok untouched (X:43-48); plan.cold_pcie gets no resident entry when the flag is off,
             so the executor's cold block sees exactly today's list; cslots stays 10 (X:6134), so the pinned and
             VRAM allocations are byte for byte today's. Verify by diffing the boot load lines and one warm run's
             A1 counters between the old binary and the new one at flag 0.
  Boot line to add beside the cold-stage report at X:6104: one line stating the flag state, the stage depth, and
  the words "accumulation order differs from the CPU pool; signed-off rounding arm", so a reader of the log
  cannot mistake an arm run for a default run.

============================================================================
10. QUALITY GATE (rule 72)
============================================================================
  10.1 A temp-0 sha gate cannot serve here, and that is MEASURED rather than assumed: in W2 the UNMODIFIED
       control binary failed its own temp-0 pair twice (g5_b1_a 01ea7301 vs g5_b1_b 8e841d93, first difference at
       char 0) and the S=0 engine under test failed its own pair too (g5_b2_a 34f63954 vs g5_b2_b 03d1b457, first
       difference at char 21), with cached_tokens 0 and byte-identical requests
       (W2/window_summary.txt section 6). A gate the baseline cannot pass cannot certify a change.
  10.2 The gate to use instead, in this order:
       (a) SINGLE-EXPERT KERNEL EQUIVALENCE, offline and noise-free: add one case to engine/src/nemochonk/
           nc_unit_test.cpp that runs one synthetic MXFP4 expert through the CPU pool and through
           nc_mxfp4_experts_gpu_grouped on identical input, and prints max|diff|, mean|diff| and the fraction of
           differing float bits. This isolates the five rounding differences in 7.3 from routing, promotion and
           batching, and it is the only measurement that tells an operator whether the arm is a few ulps or
           visible. It needs the GPU, so it runs in the arm's build validation.
       (b) THE STANDING BARS, tools/nemochonk_quality_gate.py --run / --compare: signed delta PPL <= +0.5 percent,
           mean KL <= 0.02, p99 KL <= 1.0, teacher-forced top-1 >= 99 percent (the file's own G4 set,
           tools/nemochonk_quality_gate.py:35-42), both arms against the same pinned manifest.
       (c) max|dlogit| between the arms on three fixed chunks through nc_tf_probe, with NO pass bar until it has
           been measured once; the bar is set afterwards with the operator.
  10.3 The decision is the operator's, in writing, before the arm is measured. What this plan supplies is the
       measurement; what it must not do is call the arm safe because the change is only an order.

============================================================================
11. INSTRUMENTATION TO ADD (additive, behind the existing stats flag)
============================================================================
  A1 already prints per-request counters from NcStreamStats (X:100-127, X:2436-2460, called at X:7389 and
  X:7647). Add five fields, because without them this arm cannot be told apart from the streaming it shares a
  code path with:
    cpu_pool_experts    experts handed to the CPU pool. THE most important addition: it is the counter that
                        confirms or refutes the 3.2 derivation (190 rows per resident expert), and nothing prints it.
    stage_host_experts  plan.cold_pcie entries that were host-resident. Without it, cold_experts would appear to
                        grow while read_bytes did not.
    stage_rows          token rows actually staged. Together with stage_host_experts it gives the rows-per-expert
                        figure that 190 was derived from, from data instead of arithmetic.
    cold_wait_ms        time inside cudaEventSynchronize(ev_cold_compute[buf]) at X:3917, currently folded into
                        gpu_sync_ms (X:3914-3920). Split out so ping-pong exposure is visible.
    stage_h2d_bytes     bytes actually copied to the stage, so the PCIe claim can be checked against read_bytes
                        rather than inferred.

============================================================================
12. MEASUREMENT PLAN
============================================================================
  Round 0, offline, no GPU, minutes: unit-test cases for the routing rule, the stage-depth derivation and the
  refusal messages; build gates exactly as W2 used them (build_gates.sh, the ldd gate to /opt/rocm-6.1.0 per
  AGENTS.md, sha recorded).
  Round 0b, the decider, GPU, minutes, one short boot or the existing nc_unit_test harness: time
  nc_mxfp4_experts_gpu_grouped on a synthetic batch of 32 experts x 24 groups of 8 rows against a known
  8.48 TFLOP of work and print the achieved GFLOP/s. THIS IS THE VARIABLE THAT DECIDES THE ARM (8.3c): at 5 percent
  park the plan until the grouped-kernel work lands, at 10 percent run round 2 as a coin flip, at 29 percent it is
  worth the window. Do it first, because everything in section 8 is a function of it.
  Round 1, one boot, flag 1, no request: verify the boot line, the stage at 204.0 MiB per card, the host budget
  inside its raised cap, and post-load VRAM headroom of about 791 MiB on card2. Refuse to continue if
  --host-total-gb was not raised and the boot refuses, or if arena / host-only / streamed moved at all.
  Round 2, the A/B wall measurement, the only round that can produce a speed claim:
    boot A: --stage-host-miss 0    boot B: --stage-host-miss 1
    identical otherwise: --chunk 8192, --host-experts-gb 22, --host-total-gb 21 (raised in BOTH), promote 3,
    ctx 262144, STRATA_NC_STREAM_STATS=1.
    per boot: one warm throwaway request, then 8227, 16419, 8227 again (the repeat gives a within-boot spread,
    which W1 measured at 1.27x and W2 warns about).
    two boots per arm, alternated A B A B, because W2's own control pair moved 2.4 percent on pp.
    report per leg: pp tok/s, wall, cpu_join, cpu_pool_experts, stage_host_experts, stage_rows, cold_wait_ms,
    gpu_sync, cold_read, h2d, read GiB, MemAvailable min, card2/card3 headroom, vram_experts, engine VmSwap.
  Round 3, quality: 10.2(a) in the build validation, then (b) and (c) on the two boots' binaries.
  Round 4, only if round 2 clears its bar: one 120k leg per arm with one repeat, to test 8.7.
  Cutoffs, fixed before the run so the arm cannot be re-aimed afterwards:
    speed bar: >= 4 percent at 8227 AND >= 5 percent at 16419 (i.e. clear of the 2.4 percent control spread W2
               measured), cpu_join at least halved in B, and cpu_pool_experts down by at least 60 percent.
    memory bar: post-load VRAM headroom >= 512 MiB on both cards, engine VmSwap 0, oom_kill 0, MemAvailable
               never below 2048 MiB.
    quality bar: 10.2(b) all four lines pass, and 10.2(a) reports max|diff| no worse than that test's own
               CPU-versus-CPU noise floor.
    kill: any bar fails, or stage_host_experts comes in under 500 per chunk (which would mean the resident set
          carries far fewer rows than 3.2 derives, and the arm has little to do).
  Confidence rule: a speed claim is made only from round-2 legs that are (a) same boot pair, (b) warm, and
  (c) within 5 percent on read volume. Otherwise the arm is reported as "not established".

============================================================================
13. RISKS
============================================================================
  R1  The 3.2 derivation has no counter behind it yet. cpu_pool_experts (section 11) is the first deliverable and
      nothing in round 2 should be trusted until it agrees with 190 rows per resident expert within a factor of 1.5.
  R2  The host budget is exactly full (20.00/20.00 GiB). The arm needs a raised cap; shrinking the arena instead
      would move residency and destroy the comparison.
  R3  PCIe contention. The link already carries 20.16 GiB per chunk of streamed blobs (streamed count x blob,
      boot line) and this arm adds 11.05 GiB, +55 percent, on the SAME copy stream (X:3960-3971). If cold_wait_ms
      grows in B, the arm is stealing from the streaming it must coexist with, and the fix is a separate copy
      stream for staging rather than a deeper buffer.
  R4  Group width. At 190 rows the later groups are full, so the wide-group work in WIDE (1.15-1.43x)
      helps the STREAMED path more than this one; measure this arm on top of it, not instead of it.
  R5  The band in 8.2 is 1.00x to 1.43x and the median 1.16x. If round 2 lands below 1.16x, report where it
      landed and say which of the two variables (removable wall, GPU efficiency) explains it; do not round the
      estimate upward, and do not present the median as the expectation.
  R6  Rule 55. No leg of this arm may be reported as a sha result, and if a future lane reintroduces a temp-0 sha
      gate for the default path, this arm must stay explicitly outside it.

============================================================================
14. WHAT THIS PLAN DOES NOT ESTABLISH
============================================================================
  - No code was written, compiled or run. Every engine claim is a CODE FACT at 8c93e80d98 or an EST whose
    arithmetic is shown.
  - The GPU band 2.18 to 12.66 s per chunk is a fixed FLOP count at an assumed 5 to 29 percent efficiency; it
    is not a measurement of these launches on gfx906.
  - The 34 percent CPU-attributable-idle factor, which is 26.0 s of a 77.5 s slice at 120k (CPU:436-438,
    XC:85-87), is measured on the W1 window and not on the 8k and 16k legs this arm is measured at. The three
    rows of the 8.2 matrix are the two ways of applying it plus a middle reading, because they differ by 2.3x.
  - The 190 rows per resident expert is derived from the measured 63.9 percent hit rate and the measured streamed
    visit count, not counted. It is the largest single uncertainty in the plan and R1 is how it is closed.
  - Nothing here addresses the read term (23 to 29 percent of wall) or gpu_sync (up to 29 percent). Those belong to
    other lanes; this arm only shares the copy stream with them (R3).
