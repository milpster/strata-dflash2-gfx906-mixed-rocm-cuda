nemochonk W4 Q2 timer window, 2026-12-30. Build 6 defect, build 7 fix, Q2, per-layer imbalance.
Window 20261231-nemochonk_w4_decode_timer_and_regime_wave, two short runs, port 8010 only, prod 8009 untouched.
Sources (all in out/nemochonk_window_20261231_w4_decode_timer_and_regime_wave/):
  W4_Q2_WINDOW_REPORT_2.txt (build 7, commit d56e64fc7f), W4_WINDOW_REPORT.txt (build 6),
  lw4_t_8k_L2_engine_slice.log, lw4_t_16k_L2_engine_slice.log, lw4_t_8k_L3_engine_slice.log,
  journal/nemochonk_level2_moe_stage_slot_reset_20261230.md, journal/nemochonk_wider_mxfp4_implementation_plan_20261229.md,
  journal/nemochonk_decode_tg_30tps_implementation_plan_20261229.md, journal/nemochonk_w4_window_plan_draft_20261230.md.

================================================================================================
1. THE TWO RUNS
================================================================================================
  run 1, build 6, 12:42-13:08. Level-2 attribution was DEFECTIVE: 64 of 84 [nc-moe] rows on the warm-up,
   0 of 84 on each measured leg, four gate REJECTs. Cause pinned to nc_engine.cu moe_stage_begin (slot = moe_slot_next,
   refuses at MOE_PAIRS = 32) with moe_slot_next reset only in gpu_free: the 32 event pairs per card were a one-shot
   budget for the whole boot. Q2 NOT ANSWERED. Window closed clean, no retry (deterministic in rows already timed).
  run 2, build 7, 13:29-13:41. Fix = +3 lines, g.moe_slot_next = 0 in print_stage_stats (d56e64fc7f). Row counts
    then met the placement rule exactly on all three boots: 14 MoE blocks per card per chunk, so 84 rows at 8k
   (2 chunks x 14 + tail 14 per card) and 112 at 16k (3 x 14 + 14). Every arithmetic gate PASS.
  Cost: boot 55 s and 53 s (plan allowed 95 s); two boots plus legs inside 12 min, against the plan's 16.5 min
  for b1+b1b. Three measured legs, two warm-ups.

================================================================================================
2. Q2, MoE EXPERT STAGE SHARE OF THE PREFILL CHUNK WALL
================================================================================================
  Q2 = per card, sum of that card's [nc-moe] stage_ms / that call's chunk_wall_ms. Stage only. trunk_ms is
  reported beside it, never added. The two cards' percentages are NOT summed: they overlap in time.

  leg / card        chunk_wall_ms  moe rows  stage_ms    Q2      trunk_ms  trunk share
  8k  L2 card 0       70,787.8       28     25,054.1   35.39 %   4,508.3    6.37 %
  8k  L2 card 1       70,787.8       28     34,925.7   49.34 %   5,779.1    8.16 %
  16k L2 card 0      142,604.5       42     54,543.3   38.25 %   9,158.2    6.42 %
  16k L2 card 1      142,604.5       42     66,155.1   46.39 %  11,740.5    8.23 %
  8k  L3 card 0       70,352.6       28     25,151.6   35.75 %   4,497.0    6.39 %
  8k  L3 card 1       70,352.6       28     34,409.8   48.91 %   5,769.5    8.20 %

  Level 2 vs level 3, same request shape (8k), deltas in percentage points of the wall:
   card 0 stage +0.36 pp, card 1 stage -0.43 pp, card 0 trunk +0.02 pp, card 1 trunk +0.04 pp.
   The 0.36 / 0.43 pp is smaller than the boot-internal spread, which is measured, not assumed. Two warmed 8k legs
   per level, each recomputed from its own slice and its own [nc-stream] wall:
     L2  warm-up  34.44 / 51.78 %  (wall 71,118.966, stage 24,496.1 / 36,826.5)  vs measured 35.39 / 49.34
         delta      0.95 /  2.44 pp
     L3  warm-up  34.83 / 51.18 %  (wall 71,094.217, stage 24,765.0 / 36,386.9)  vs measured 35.75 / 48.91
         delta      0.92 /  2.27 pp
   So the same level reproduces itself no better than 0.92-2.44 pp, while the two LEVELS differ by 0.36-0.43 pp:
   the level difference is 2-6x SMALLER than the repeat spread on the same level. The conclusion is therefore
   stronger than "the levels agree", it is that these legs cannot resolve a level difference at all, warm-up
   versus measured being a bigger uncontrolled variable than the level itself. Level 3 therefore adds no
   information here: the level-3 sampled trunk split was never implemented (plan deviation 3), and its slice
   census is identical to level 2 (24 [nc-dsa], 84 [nc-moe], 6 [nc-trunk], 32 [nc-wy], 2 [nc-stream]).

  2-token TAIL call, reported beside the prefill and never merged:
   card 0 982.5 ms wall, 14 rows, 135.7 ms stage = 13.81 %; card 1 982.5 ms, 14 rows, 818.7 ms = 83.33 %.
   Card 1's high share is a 1 s wall against a stage span that still pays a cold hand-over; the absolute cost is
   small and the percentage is not comparable to the prefill percentages.

  Read path on the same two legs ([nc-stream] PREFILL row):
   8k  streamed 5,460 / cold 5,353 / cold_read_ms 19,865 / cpu_join_ms 20,419 / gpu_sync_ms 24,824 / read 18.25 GB
   16k streamed 10,326 / cold 10,214 / cold_read_ms 37,112 / cpu_join_ms 46,782 / gpu_sync_ms 48,937 / read 34.51 GB
   cold_read_ms and cpu_join_ms overlap INSIDE stage_ms. They are quoted, never added.
  Memory beside the numbers: VmHWM 21.08 GB, VmRSS 20.64 GB, VmSwap 0, cgroup swap 0, oom_kill 0 on both boots.

================================================================================================
3. PER-LAYER, 8k L2, AND WHERE CARD 1's 39.4 PERCENT COMES FROM
================================================================================================
  card 0 = MoE blocks 3,4,5,7,8,9,10,12,13,14,15,17,18,19 (blocks 6,11,16 are dense), card 1 = 20,22,23,24,25,
  27,28,29,30,32,33,34,36,37. Fixed by placement, identical on every 8k leg.

  block  stage_ms  cpu_groups/groups  cold/call   | block  stage_ms  cpu_groups/groups  cold/call
  c0   3   2542          80 %              0       | c1  20   2466            0 %           311
  c0   4   2869          90 %              0       | c1  22   1954            0 %           208
  c0   5   2459          79 %              0       | c1  23   2478            0 %           307
  c0   7   1925          55 %              0       | c1  24   2233            0 %           266
  c0   8   2296          70 %              0       | c1  25   2460            0 %           304
  c0   9   1820          50 %              0       | c1  27   2623            0 %           340
  c0  10   1106          22 %              0       | c1  28   2622            0 %           337
  c0  12    939          24 %              0       | c1  29   2240            0 %           262
  c0  13   1950          42 %              0       | c1  30   2583            0 %           325
  c0  14    731          12 %              0       | c1  32   2526            0 %           318
  c0  15   1484           4 %            206       | c1  33   2564            0 %           323
  c0  17   1598           0 %            248       | c1  34   2694            0 %           344
  c0  18   1623           0 %            265       | c1  36   2679            0 %           338
  c0  19   1712           0 %            288       | c1  37   2803            0 %           363
  mean 1789.6 ms (spread 730.8-2869.0)             | mean 2494.7 ms (spread 1954.1-2802.7) = +39.4 % on the mean.
  16k repeats the shape, but the per-block scaling differs per card: card 1 is 1.894x its 8k figure
  (2,494.7 -> 4,725.4 ms mean) and card 0 is 2.177x (1,789.6 -> 3,896.0 ms mean), against a token scaling of only
  1.5x (3 chunks of 8,229 at 16k versus 2 at 8k) - so both cards cost more than linearly in chunk count, card 0
  the more. Card 0 therefore closes part of the gap as tokens grow and the card 1 / card 0 per-block ratio falls
  from 1.394x at 8k to 1.213x at 16k. The stage shares barely move (38.25 / 46.39 %), because both cards see the
  same chunk count.

  THE DECOMPOSITION, from three counters that agree to within 2 percent:
   a) cold reads per call: card 0 1,007, card 1 4,346 (4.3x). At 3.1875 MiB per expert blob (eb.total()
      3,342,336 B) that is 3.135 GiB and 13.528 GiB, 16.663 GiB in total, i.e. 98.0 percent of the 16.996 GiB
      (18,249,154,560 B) the [nc-stream] row bills; the 0.333 GiB / 2.0 percent remainder is read the pair counter
      does not name (the same class of unnamed remainder the read-once design recorded at 2.4 percent on its own
      leg, journal/nemochonk_read_once_memo_design_20261229.md:2.1). Cross-check that the counters are complete:
      the per-row cold summed over all 14 blocks is 1,007 + 4,346 = 5,353, which is exactly the cold_experts 5,353
      the [nc-stream] row prints (16k: 1,937 + 8,277 = 10,214, likewise exact). So the pair counter and the
      per-layer rows agree; only the byte total has the 2.0 percent excess. Splitting cold_read_ms 19,865.489 ms
      by count gives 3,737.1 ms for card 0 and 16,128.4 ms for card 1, summing to the printed 19,865.5 ms by
      construction (3,711 ms per read); the split is an apportionment, not an independent measurement.
   b) card 1's stage excess over card 0 is 34,925.7 - 25,054.1 = 9,871.6 ms; its extra read bill is ~12.0 s.
      Reads and GPU work partly overlap, so the stage excess is the EXPOSED part of that extra read. Nothing else
      on the card is big enough: peer groups are 0 on both cards, GPU rows differ by only 12.6 percent
      (965,878 vs 857,914), and GPU groups by 11.7 percent.
   c) per-row stage cost on card 0 tracks the CPU-pool share, not the cold count, in MICROSECONDS per GPU row
      (stage_ms / rows, x1000): 21.4-23.7 us on the three blocks with 0 percent cpu_groups (L17 21.4, L18 22.6,
      L19 23.7), 52.8-66.0 us on the three with 79-90 percent (L5 52.8, L3 55.0, L4 66.0). Slope ~0.47 us per row
      per percentage point of cpu share on a 14.3 us intercept (least squares over the 14 blocks). Card 1, at
      0 percent cpu_groups, sits at 25.0-43.2 us per row (L22 25.0, L37 43.2), i.e. above that intercept by its
      read exposure.

  WHY THE RESIDENCY IS WHERE IT IS. Measured: host arena residency decays to zero across card 0's blocks in load
  order (80 -> 0 percent) and is zero on the whole of card 1; the boot line says host-only 3,549 of 10,024
  resident. Read from source, HYPOTHESIS not proof: the arena is one global ledger (NcHostBudget, nc_engine.cu
  :2739-2784) consumed per card in load order (nc_engine.cu:7676-7770) by nc_plan_host_arena's greedy
  spend(HostOnly)/spend(VramCopy) (engine/include/strata/nemochonk/nc_host_expert_budget.hpp:104-132), so the
  layers loaded last get the remainder. Card 1 is also given 20 fewer VRAM slots per MoE layer at load
  (GPU0 164/512, GPU1 144/512), which raises its miss count even at equal host residency.
  NOT a hardware difference: both cards are PCIe 3.0 x16 (current_link_width 16, 8.0 GT/s on card2 and card3),
  both Radeon VII, and the [nc-wy] WY stage is 19.3 ms on card 0 against 18.8 ms on card 1, i.e. card 1 is if
  anything marginally faster on that kernel.

  ANSWER: structural, and fixable in principle, but rebalancing the arena does NOT reduce the read volume -
  5,353 cold reads per 8k chunk are fixed by the 20 GiB host ledger, and a fair share only moves them between
  layers. What fixes the cost is hiding the read (below) or removing the experts from the read set (a larger
  host arena, which this box does not have). Partly EXPECTED: card 1 is the second card in load order and has
  fewer VRAM slots, so a miss surplus on card 1 is a placement outcome, not a hardware fault.

  OPEN, unexplained, small: the DSA indexer [nc-dsa] idx_ms is 17.4 ms per prefill line on card 0 and 57.8 ms
  on card 1 at 8k (41.6 vs 87.0 at 16k, same shape at L3). Prefill-call sums: 139.2 vs 462.7 ms at 8k, 499.8 vs
  1,043.9 ms at 16k, so the card-1 penalty is 3.32x at 8k but only 2.09x at 16k - it grows in absolute terms
  (162 vs 181 ms per chunk) while it shrinks as a ratio, because card 0's own idx cost triples with depth. The
  repeatable excess is 162-181 ms per chunk (0.16-0.18 s), quoted against a 70.8 / 142.6 s chunk: 0.13 percent.
  The trunk block span is +29.1 percent on card 1 (218.9 vs 282.6 ms per block, the same 20 blocks both cards)
  and is NOT explained by the indexer.

================================================================================================
4. PER-LAYER GROUP SHAPE, THE STEP-0 COUNTER THE WIDER PLAN ASKED FOR
================================================================================================
  From the two L2 slices, prefill call only (tail excluded):
   leg / card  blocks x chunks  GPU groups  GPU rows  mean width  max_g per row        cold   peer  cpu_groups
   8k  card 0     14 x 2          109,146    857,914     7.858    8, and 7 on 2 of 28   1,007    0    34,830 (31.9 %)
   8k  card 1     14 x 2          122,260    965,878     7.900    8 on all 28          4,346    0         0
   16k card 0     14 x 3          202,256  1,595,206     7.887    8, 6 on 2, 5 on 1    1,937    0    78,285 (38.7 %)
   16k card 1     14 x 3          228,962  1,812,000     7.911    8 on all 42          8,277    0         0

  Reading it:
   - mean group width is 7.86-7.91 of a cap of 8: the emitter is SATURATED at width 8, so there is no
     ragged-group loss of the kind a wider group would recover. max_g is NOT uniformly 8 on the prefill rows;
     counted per row:
       8k  card 0  26 rows max_g 8, 2 rows max_g 7 (blocks 3 and 4)   | 8k  card 1  28 rows, all max_g 8
       16k card 0  39 rows max_g 8, 2 rows max_g 6 (blocks 3, 4), 1 row max_g 5 (block 5)
       16k card 1  42 rows, all max_g 8
     So the sub-8 maxima are 2 of 28 rows on card 0 at 8k (7.1 %) and 3 of 42 rows on card 0 at 16k (7.1 %),
     i.e. 2 of 56 and 3 of 84 ROWS-BOTH-CARDS (3.6 % each) - the ratio was right, the 16k denominator was the 8k
     one. All of them are on card 0's first three blocks, i.e. the same blocks that carry 79-90 percent
     cpu_groups. Why that is: LAYER-SPAN, a per-layer figure the instrument does not print - the only residency
     line is the aggregate "host-only 3,549/10,024 resident" (b1_timer_l2_engine.log:5), and no per-layer
     resident count exists anywhere in this evidence. The plausible reading, stated as a HYPOTHESIS beside the
     arena chain of section 3 and not as a measurement, is that those layers hold few residents, so some expert
     misses fewer than 8 tokens and its group closes short of the cap. Card 1 is 8 everywhere.
     The 8k max_g 7 repeats identically on the L2, L3 and warm-up slices, so it is deterministic, not noise.
     max_g 0 appears only on the 2-token TAIL records (all 14 rows per card, every leg), where the whole call has
     fewer rows than one group.
   - no group wider than 8 exists, which is a property of the cap, not evidence about the kernel: the emitter
     cannot overshoot a limit it enforces. The plan's 8.2 (c) 33+ bucket therefore cannot be answered from this
     data and no overflow was observed for the reason that none can be.
   - peer is 0 on every row: the RTX 3080 expert helper was not in this boot, so peer_buckets never fill. The
     peer column is not evidence that the peer path is idle in general.
   - cpu_groups is 0 on the whole of card 1 and on card 0's last four blocks, and 80-90 percent on card 0's first
     three: the residency gradient of section 3, visible directly in one counter.

================================================================================================
5. DOES Q2 MEET THE WIDER-MXFP4 STEP-2 GATE, AND IS ITS BAR REACHABLE
================================================================================================
  What the wider plan gates on (journal/nemochonk_wider_mxfp4_implementation_plan_20261229.md:11 and 6):
   step 1, fixed-trip token loop at width 8: bar >= 1.8x on the [nc-moe] stage timer, model 2.07x.
   step 2, A3 f32 activation image: bar >= 1.7x on the same stage timer, model 2.00x.
   Both plans were written while the denominator was UNMEASURED (:362 "every multiplier in this plan rests on an
   unmeasured denominator"). Q2 is that denominator. It is 35.4-38.3 percent of the wall on card 0 and
   46.4-49.3 percent on card 1.

  Headroom if either bar were met in full, at the step-2 bar of 1.7x (1 - 1/1.7 = 0.4118):
   card 0  0.3539 x 0.4118 = 14.57 percent of the wall
   card 1  0.4934 x 0.4118 = 20.32 percent of the wall
  so the band is -14.6 to -20.3 percent of the chunk wall, i.e. 114.4 -> 134.0-143.6 tok/s at 16k
  (card 0's 16k share 0.3825 gives 15.75 percent, so the two shapes bracket the same band). At the step-1 bar of
  1.8x (0.4444) the same arithmetic gives 15.73 to 21.93 percent, i.e. 135.8-146.6 tok/s. That is the SIZE of the
  prize, not a forecast.

  What the per-layer rows say about reachability: the [nc-moe] stage is a whole-handover bracket (moe_stage_begin
  before sync_and_dispatch_moe, moe_stage_end after finish_moe_routed, nc_engine.cu:8547/8566 chunk-major and
  :8905/8913 super-chunk), and on this
  box its three sub-terms are, per 8k chunk, cold read 19.9 s (28.1 percent of the wall), CPU-pool join 20.4 s,
  and the GPU MXFP4 grouped kernels, which are the only part steps 1 and 2 rewrite. A3 changes the f32/bf16 widen
  inside nc_mxfp4_experts_gpu_grouped and nothing else: it does not shorten a cold read, does not touch the CPU
  pool, and does not change the number of groups. Against that, the measured per-row cost rises with the CPU-pool
  share and with the cold count (section 3c), so most of the stage that steps 1 and 2 address is behind two terms
  they cannot shorten.
  VERDICT, stated as a re-scoping rather than a failure: the Q2 data does not meet or refute the 1.7x / 1.8x bars,
  because those bars were written for a KERNEL timer and the only timer in the tree is a hand-over bracket.
  kernel_ms and host_gap_ms are -1 on every row for exactly this reason (print_stage_stats, nc_engine.cu:2994-3023;
  the level-3 per-launch ring was never implemented). Until that sub-timer exists, a step-1 or step-2 leg can
  only be scored end to end, and an end-to-end 1.7x on this stage is arithmetically impossible for a kernel-only
  change whose addressable part is a minority of the bracket. Recommendation to the wider lane: either restate
  the two bars as end-to-end wall/tok-s bars with the Q2 column beside them, or implement the level-3 per-launch
  ring first (plan 4.3 already names where) and score the kernel body there.
  One thing Q2 does settle, in the plan's favour: the denominator exists, it is 35-49 percent, and a real
  improvement of the grouped kernel is therefore worth measuring - it is just worth a fraction of what the bars
  assume, not 1.7x of the wall.

================================================================================================
6. WHAT IS PROVEN AND WHAT IS NOT
================================================================================================
  PROVEN on build 7
   - level-2 and level-3 stage attribution is complete and arithmetically sound: 14 rows per card per chunk,
     4 per card on the 2-token tail, every per-(call, card) gate PASS on all three measured legs.
   - Q2 at 8k and 16k, per card, stage only: 35.39 / 49.34 and 38.25 / 46.39 percent, trunk 6.37 / 8.16 and
     6.42 / 8.23 percent. Level 2 and level 3 agree to under half a percentage point (0.36-0.43 pp), but that is
     a difference SMALLER than this box's 0.92-2.44 pp repeat spread on one level, so it is agreement in the weak
     sense: the legs cannot resolve a level effect, they do not prove the levels are equal.
   - card 1's per-block MoE stage is 39.4 percent above card 0's, uniformly across its 14 blocks. MEASURED
     co-factors: 4.3x card 0's cold reads (4,346 vs 1,007 per call, 13.528 vs 3.135 GiB) and 20 fewer VRAM slots
     per MoE layer at load (GPU1 144/512 against GPU0 164/512). The causal chain that puts the residency there
     (one global host-arena ledger, consumed per card in load order) is the HYPOTHESIS of section 3, not a proven
     step, so the attribution is "consistent with", not "accounted for by".
   - the group emitter is saturated at width 8 (mean 7.86-7.91), with sub-8 maxima only on card 0's first
     three blocks: max_g 7 on 2 of 28 rows at 8k, and 6/6/5 on 3 of 42 rows at 16k; card 1 is 8 on every row.
  NOT PROVEN
   - no tok/s claim from a level-2 leg. A level-2 leg is stage attribution only; the tok/s column is recorded
     and never quoted.
   - the arena-residency mechanism is a source-level hypothesis. No per-layer residency print exists, so the
     causal step from "one global ledger, card order" to the measured gradient is unconfirmed.
   - no kernel-vs-handover split exists, so no per-kernel multiplier can be scored from these legs.
   - nothing here covers decode: the level-2 timer is a prefill instrument (stage_on = perf && T > 1).
   - boots 4-11 were not run in these two runs.

================================================================================================
7. REMAINING W4 BOOTS, AND WHAT FITS IN WHICH GAP
================================================================================================
  Cost units are the W4 plan's own MEASURED units (journal/nemochonk_w4_window_plan_draft_20261230.md:2.2,
  from W3_RUN_ORDER 4): boot+load+gates+snapshots 95 s, 8k leg 100 s, 16k leg 162 s, stop+verify 60 s,
  level-2/3 drain 56 s per boot. Opening 15 min and closing 10 min are paid ONCE per window, not per boot.

  boot           legs                                   cost    note
  p120k_w4       120k probe (884.6 s wall)              17.3 m  class 22, ring ON, bar 132.6 tok/s
  dec0_v6        warm, 8k/1024tg, 80k/512tg             24.2 m  the 80k leg alone is 17.1 m of it
  dec2_v2        warm, 8k/1024tg V=2                     7.1 m
  dec4_v4        warm, 8k/1024tg V=4                     7.1 m
  wm_ctl         warm, 8k, level 2                       6.9 m
  wm_ft          warm, 8k, level 2, FIXED_TRIP=1         6.9 m
  wm_ctl2        warm, 8k, level 2                       6.9 m
  reg_w4         3 regime cycles, one boot, no reset    90.0 m  cutoff: must START by window_end - 110 min

  Group sizes and the minimum window each needs (legs + 25 min opening/closing):
  group                                    legs     minimum window   verdict
  wm trio (ctl, ft, ctl2)                  20.7 m    45.7 m          short gap, 60 min
  dec2_v2 + dec4_v4                        14.2 m    39.2 m          short gap, 60 min
  dec trio (dec0, dec2, dec4)              38.4 m    63.4 m          60-75 min gap, tight
  wm trio + dec2 + dec4                    34.9 m    59.9 m          60-75 min gap, comfortable
  wm trio + dec2 + dec4 + p120k            52.2 m    77.2 m          80-90 min gap
  dec trio + wm trio                       59.1 m    84.1 m          90 min gap
  dec trio + wm trio + p120k               76.4 m   101.4 m          3-5 h window
  reg_w4 alone                             90.0 m   115.0 m + headroom = 3-5 h window, its own

  Correcting the shorthand in the task: "dec trio + wm trio + p120k in one ~70 min gap" is 76.4 min of legs,
  i.e. a 101.4 min window, not 70. What does fit 70 min is wm trio + dec2_v2 + dec4_v4 (59.9 min window), or
  wm trio + p120k (63.0 min).

  RECOMMENDED NEXT WINDOW CONTENT, in this order:
   window A, 80-90 min gap: wm_ctl, wm_ft, wm_ctl2 (step-1 verdict, the only boot group with an A/B verdict
     already fixed at >= 1.8x), then dec2_v2 and dec4_v4 (two rungs of the D2 ladder), then p120k_w4 if the gap
     reaches 90 min. 77.2 min window. Nothing here is on the critical path of anything else, so a lost boot costs
     one boot, not the window.
   window B, 50 min gap or folded into any longer window: dec0_v6 alone. It is the D0 baseline and the only 80k
     depth leg, and its 17.1 min 80k wall makes it the expensive one; run it where the clock has slack.
   window C, 3-5 h, its own: reg_w4. 90 min of run inside a 115 min floor plus the 110 min cutoff means the
     window must be declared at 150 min or more to be safe, and the three cycles cannot be resumed.
   For the 400 tok/s prefill goal specifically, only p120k_w4 in this list is a prefill boot. The Q2 data says
   the prefill levers are I/O overlap and CPU-pool hiding, not the MoE ALU stream (section 8), so the highest
   value prefill work is not in the remaining W4 list at all: it is a ring-ON/OFF pair on the level-2 timer boots
   (new boot tags, ~2 x 10 min), which would measure Q2 with the ring on and price lever 8a directly. Adding
   boots changes the operator-set regime (rules 45, 46), so this is a recommendation for the operator, not a
   change I make.

================================================================================================
8. THE SINGLE BIGGEST ACTIONABLE LEVER NOW VISIBLE FOR PREFILL
================================================================================================
  THE COLD-EXPERT READ, AND THE FIX IS ALREADY IN THE TREE AND WAS OFF IN THESE BOOTS.
   numbers, from the two measured L2 legs of this window:
    - cold_read_ms 19,865 of a 70,788 ms chunk wall at 8k = 28.1 percent; 37,112 of 142,604 at 16k = 26.0 percent.
    - read_wait_ms 0.000 and read_pipe_on=0 on both legs: the A1 read ring existed and was not armed, so the
      engine thread paid every one of those reads inline.
    - the same ring, measured on this box in W3 (out/nemochonk_window_20261230_w3_prefill_measured_wave/
      RESULT_b2_read_ring_q1.txt): 16k wall 135.372 -> 121.359 s, -14.013 s = -10.35 percent, on BYTE-IDENTICAL
      read volume (31.699 GB both arms, 9,484 experts both arms), with cold_read_ms 34.578 s -> 0.000 s and
      read_wait_ms 1,661 ms. 8k: -8.407 s = -12.09 percent.
    - applying that -10.35 percent shape to this window's 16k leg gives ~127.7 tok/s, on the same read volume and
      the same memory (W3: memory.peak 26.0 GiB both arms, VmSwap 0, oom_kill 0, headroom 925/966 MiB). BASIS
      CAVEAT, which the W3 file itself warns about: -10.35 percent is a CHUNK-basis ratio ([nc-stream] PREFILL
      tokens over chunk_wall_ms), while 114.444 is the SUMMARY-basis rate of this leg (16,423 ptok over a 143,503 ms
      request wall). The two bases differ by 0.6-1.6 percent on this box (W3 RESULT_b2_read_ring_q1.txt
      opening basis note), so multiplying a summary-basis rate by a chunk-basis ratio puts 0.6-1.6 percent of
      extra uncertainty on 127.7 on top of the boot-to-boot spread. State it as "about 128 tok/s, plus or minus
      the 0.6-1.6 percent basis gap and the boot spread", never as 127.7.
   Why this lever and not the MoE kernel: the read volume is fixed by the 20 GiB host ledger (5,353 cold experts
   per 8k chunk, 16.996 GiB billed, 16.663 GiB of named blobs), so no placement change can remove it and only
   overlap can hide it. Careful with the rate: the instrument's own figures on that leg are cold_read_ms 19.87 s
   and active_read_ms 20.04 s, NOT 16.663 GiB / 868 MiB/s = 19.65 s; the two differ by 2.0 percent, the same
   unnamed byte remainder, and the instrument's figure is the one quoted. It is also the one lever whose gain
   is already measured on this box rather than modelled, and it is concentrated where the damage is: card 1
   carries 81 percent of the cold reads.
   Preconditions before it is called a prefill win: run it at level 2 so the Q2 column and the stage rows move
   with it, and quote reader_read_ms + read_wait_ms, never read_share_pct or active_MiBps (both invert on the
   ring arm, W3 same file).
  Second lever, same class and half the size: the CPU-pool join. cpu_join_ms 20,419 of 70,788 = 28.8 percent at
  8k (46,782 of 142,604 = 32.8 percent at 16k), and the per-row stage cost of card 0 tracks the cpu_groups share
  at ~0.47 us per row per percentage point. Filling that wait rather than paying it is the same move as the ring
  and it is the only other term big enough to matter. No implementation exists for it today.

================================================================================================
9. FILES READ, NOTHING MODIFIED
================================================================================================
  This journal is the only file this lane wrote. No source edit, no build, no boot, no GPU, no port or lock
  contact, no /tmp use, no commit.
