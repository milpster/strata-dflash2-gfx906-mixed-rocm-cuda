NemoChonk gpu_sync 23.01 s and router_sync 4.24 s: what they actually are, and the reduction design
2026-12-29. Read-only design lane. Only file written: this one. No engine edit, no build, no boot, no GPU,
no staging, no commit. Prod 8009 and probe 8010 not touched, no other lane contacted.
Repo /mnt/srcds/land-nemochonk/merge, branch nemochonk-merge, HEAD 84d8e9b0f7, engine 8c93e80d98
(git diff of engine/src/nemochonk/nc_engine.cu since 8c93e80d98 is empty, so every line number here is valid).
Labels as in the W2 read-out: MEASURED (source named), DERIVED (arithmetic shown), STATIC (read in source), EST.

SCOPE. Reduce gpu_sync 23.01 s/chunk (29.4%) and router_sync 4.24 s/chunk (5.4%) at 16k S=0
(78.3 s chunk wall), independently of the cross-card pipeline. The result is not the design the brief
expected, so section 0 states the verdict before the working.

REVISION 2 (after Oracle review of rev 1). Rev 1 was rejected on three blocking defects and two minor
groups; all are fixed in place here and each was re-verified against source before editing.
  D1 blocking  the S1 edit list ignored the TEN fixed-size [COLD_STAGE_BUFS] arrays at :608-617, so
               looping to a depth of 4 would index out of bounds. Section 3.3 is now a storage change
               first (COLD_STAGE_BUFS_MAX), and names all ten arrays.
  D2 blocking  moving the ids/wts D2H (:2974-2975) with the last four statements leaves the plan build at
               :3034 reading stale h_topk_ids. Section 4.2 now moves exactly three statements (:2963,
               :2967, :2976), records the plan-boundary event after :2975, and says which two stay put.
  D3 blocking  the latent D2H on copy_stream was missing its producer event after the cvt at :2967, and
               placed the host wait at :3573 when the FIRST consumer is the peer path at :3464-3465.
               Section 4.4 now lists four ordering requirements: producer event on g.stream, waitEvent on
               copy_stream, completion event, and one host wait ahead of BOTH consumers. Also corrected:
               copy_stream is created at :5304, not :770 (:770 is free_all's sync of it).
  D4 major     the expert cost was priced as 14 experts/card for 71.25 MiB. It is 1.596 slot-sets, so the
               allocator charges 2 slot-sets = 28 experts/card (23 needed). Sections 0, 3.3 and R1 fixed,
               and depth 3 is now carried as the one-slot-set variant.
  D5 minors    MemAvailable floor (8,091 MiB measured, not the 16,384 gate), +142.5 not +139.5 MiB pinned,
               12.0/48.0/24.0/96.0 MiB parenthesised alongside the exact binary figures, 56 live calls not
               140, K=10 D2H sizes, 25.17 MiB latent-only against 25.82 MiB all three copies, 5,341.1 cold
               experts, the S2a hazard shown to be decode-only (so prefill needs no second activation
               image), and S4 widened from seven accumulators to all nine stamp sites.
What did NOT change, because the review did not contest it and it re-checked clean: the section 0 verdict
(both terms are real device work), the :3917-only attribution of the 23.01 s, the peer sites being dead
under peer=-1, and the -4 to -12 s/chunk band for S1.

====================================================================
0. VERDICT
====================================================================
The two terms are 27.25 s of a 78.3 s chunk = 34.8%. On the evidence below they are NOT sync overhead.
They are 12.55 TFLOP of DEVICE work measured while the host thread had nothing else to do, running at an
implied 461 GFLOP/s, i.e. 3.3% of one card's 13.8 TFLOPS FP32 peak and 1.7% of the pair's.

| term | what it is | real device work | removable by sync surgery? |
|---|---|---|---|
| gpu_sync 23.01 s | ONE site, nc_engine.cu:3917, wait for the cold staging buffer 2 batches deep | 10.736 TFLOP of MXFP4 grouped cold-expert kernels at an implied 466.6 GFLOP/s (measured band 250-470) | no. The wait is a genuine WAR dependency on a 2-deep resource. It can be pushed later (depth), not deleted. |
| router_sync 4.24 s | ONE site, nc_engine.cu:3031, gate GEMM + topk + down_proj + latent cvt + 3 D2H, one per MoE layer | 1.81 TFLOP of f32 router-phase dense GEMM at an implied 427 GFLOP/s | no. The host cannot build the dispatch plan without the ids, and the ids sit behind those GEMMs. |

Five of the seven S=0 chunk-path sites carry zero measured time, and four of the nine total sites cannot
fire at all in the W2 configuration (peer=-1). Removing them is exact and costs nothing and buys nothing.

Therefore the deliverable is:
  S1  cold staging depth 2 -> 4 (exact arithmetic; +71.25 MiB/card device and pinned host, -2 slot-sets =
      -28 experts/card; depth 3 is the -14 experts/card variant and Stage 1 measures both).
      The only change that touches the 23.01 s. EST -4 to -12 s/chunk.
  S2  router event split (rev 5's d1/d2, plus the latent D2H on copy_stream). EST -0.12 to -0.6 s/chunk
      once the ordering is done properly, not the -3.7 s a naive reading gives. Section 4 says why.
  S3  the sync removals that are exact but worth zero (five chunk-path sites; the peer ones are dead code).
      EST -0.0 s/chunk. Documented so no window is spent on them.
  S4  a 9-accumulator per-site split of gpu_sync behind an env (all nine stamp sites, both paths), so the
      attribution below stops being arithmetic and becomes a measurement. One boot, 20 lines.
The band is wide because of one measurable unknown: whether a host thread that stops blocking gives its
CPU to the 7-thread expert pool or not. Section 3.4 makes that the decisive field and section 6 gives
the one boot that settles it. No claim above 12 s/chunk is made and none should be assumed.

====================================================================
1. THE TWO NUMBERS, RE-READ
====================================================================
MEASURED, out/nemochonk_window_20261229_nemochonk_superchunk_stream_stats_and_rocblas_table_w2/
lw2b_16k_stream_stats.txt, kind=PREFILL line, 16,419 tokens, 3 forward calls, chunk 8192, S=0, A1 on.
Boot b2_s0, binary 9156b1205de9bca80753881ba910275325826396f730f7bc2557dca4bbb9be7b.

| counter | 16k forward ms | per 8192 chunk s | share of 78.30 s |
|---|---|---|---|
| gpu_sync_ms | 46,126.188 | 23.01 | 29.39% |
| router_sync_ms | 8,502.669 | 4.24 | 5.42% |
| batches | 1,097 | 548.5 | |
| MoE layers | 28 per chunk | 28 | 14 per card |
| chunk wall | 156,940.170 | 78.30 | 100% |

DERIVED, the two means that carry section 0:
  23.01 s / 548.5 batches = 41.95 ms per cold batch.
  4.24 s / 28 layers = 151.4 ms per MoE layer.
The first number matches the per-batch GPU wait of 42.0 ms that
journal/nemochonk_w2_analysis_and_next_wave_plan_20261229.md:98 obtains by a different route (dividing the
per-layer term by the 19.6 cold batches a layer runs). The two agree to within the rounding of the 19.6
(41.95 against 42.0), and no better: a 2-deep staging buffer makes the wait at :3917 the only place the
host can absorb a whole batch of device time, so every other site's contribution is squeezed into whatever
that agreement leaves - under 0.5 s of the 23.01 s across all 140 other calls. That is the attribution this
note rests on, and it is arithmetic, not a measurement, which is why S4 exists.

====================================================================
2. THE SEVEN S=0 CHUNK-PATH WAITS, ONE BY ONE
====================================================================
Path facts first, because they decide which sites can fire at all.
STATIC. The W2 boots ran WITHOUT --peer-device: b2_s0_engine.log:6 prints "peer=0" and :8 prints
"peer=-1". PeerCtx::active() is "dev_id >= 0" (nc_engine.cu:894) and dev_id is only assigned under
"opts.peer_device >= 0" (:6287-6299). So the whole peer half of the dispatch is dead code in the measured
configuration and sites :3205, :3453, :3460, :4003 cannot contribute anything to the 16k S=0 figures.
That is a code fact, not an estimate, and it removes four of the seven from the budget outright.

| # | site | guards | what it waits for | dependency it enforces |
|---|---|---|---|---|
| 1 | :3197 cudaEventSynchronize(g.ev_h2d_groups) | g.h2d_groups_pending, set :3426 | the H2D of the PREVIOUS layer's group table out of pinned g.h_groups | WAR on a single pinned host buffer (sT*K entries) |
| 2 | :3204 peer.ev_h2d_groups | peer.active() && peer.h2d_groups_pending | same, peer pin | WAR, inactive in W2 |
| 3 | :3453 peer.main_read_ev[oslot] | peer.out_ring_busy[oslot] | card0 having read the peer output slot 4 layers ago | WAR on a RING=4 peer output ring, inactive in W2 |
| 4 | :3460 peer.in_h2d_ev[islot] | peer.in_ring_busy[islot] | the peer latent H2D 4 layers ago | WAR on a RING=4 peer input ring, inactive in W2 |
| 5 | :3565 g.cpu_ring_ev[cslot] | g.cpu_ring_busy[cslot] | the GPU having read h_latent_cpu_ring[cslot] 4 layers ago | WAR on CPU_OUT_RING=4, :572 |
| 6 | :3917 g.ev_cold_compute[buf] | unconditional, inside the cold batch loop | the cold grouped kernels of the SAME staging buffer 2 batches ago | WAR on a COLD_STAGE_BUFS=2 staging buffer, :604 |
| 7 | :4003 peer.done_ev | peer.n_peer_tasks>0 && !peer_direct_signal | the peer's latent D2H | true RAW: the host needs the peer latent, inactive in W2 |

2.1 What each one can become
  #1 removable, exact: double-buffer g.h_groups. Its size is sT*K GpuExpertGroup entries; GpuExpertGroup is
     4 pointers plus two ints = 40 B (engine/src/nemochonk/nc_kernels.cuh:291-298), so at K=10 it is
     8192*10*40 = 3.1 MiB, 6.2 MiB for two, on top of the 3.1 MiB already pinned at :5743. Two events
     instead of one. Measured gain: not separable from zero (see 2.2). Hygiene only.
  #2 dead in W2. Same edit as #1 applied to PeerCtx::h_groups (:875, allocated at :6338).
  #3 and #4 dead in W2. Codewise they are ring-depth waits, and the ring is already 4 layers deep, so a
     deeper ring would only be bought with pinned memory for no measured return: one slot is
     T*L*2 B = 8192*768*2 = 12.58 MiB (12.0 MiB), so RING 4 -> 8 costs +50.3 MiB (48.0 MiB) pinned per ring.
  #5 dead in practice: 4 layers of lead is about 11 s of chunk time, so this event has always completed.
     Its ring is 4 x T*L*4 B = 4 x 25.17 MiB = 100.7 MiB (96.0 MiB) of pinned host (:5735). Deepening it
     to 8 costs +100.7 MiB for a wait that already returns in microseconds.
  #6 the real one. Section 3.
  #7 dead in W2, and when peer is on it is already replaceable today without a code change:
     --peer-direct 1 / STRATA_PEER_DIRECT_SIGNAL=1 (:5211-5215) replaces the D2H+event with an in-stream
     flag wait (:3996-4000, nc_wait_flag_ge). Exact transport change, already implemented and covered by
     nc_unit_test.cpp:1040. No design work needed; it is a launch flag.

2.2 Why five of them are worth zero, stated so no window is spent there
  All five are WAR waits on resources with at least 4 units of lead or on a resource whose writer is the
  host itself. The host is the bottleneck of this chunk (70.03% of the wall is host service, rev 5
  section 1), so the stream is nearly empty when the host arrives at any of them and the event has already
  fired. The measured evidence is the arithmetic in section 1: the per-batch mean of 41.95 ms accounts for
  the whole 23.01 s, leaving under 0.5 s for 28 layers x 2 LIVE sites (#1 and #5) = 56 calls, i.e. under
  8.9 ms each. Counting all five as live would be wrong: three of them (:3204, :3453, :3460) are behind
  peer.active() and never execute in the W2 configuration (section 2 preamble).
  Conclusion: they are not a lever. Removing them would be a correctness risk for no gain, and rule 12
  says not to touch working behaviour without a reason. S3 keeps them as documented no-ops.

====================================================================
3. gpu_sync 23.01 s: THE ONE SITE, AND WHAT DEPTH BUYS
====================================================================
3.1 The mechanism, exactly
STATIC. finish_moe_routed, chunk path, nc_engine.cu:3911-3990:
  3911  for (base = 0; base < n_total; base += g.cold_stage_slots)
  3912    buf = g.cold_stage_cur;  g.cold_stage_cur ^= 1;          // 2 buffers, ping-pong
  3915-3919  cudaEventSynchronize(g.ev_cold_compute[buf]);        // <-- 41.95 ms, the whole 23.01 s
  3932-3938  read_expert_blob x n_exp                            // <-- 35.8 ms, host, cold_read_ms
  3960-3971  4 x cudaMemcpyAsync on g.copy_stream, record ev_cold_copy[buf]
  3974      cudaStreamWaitEvent(g.stream, g.ev_cold_copy[buf])
  3984-3988 nc_mxfp4_experts_gpu_grouped on g.stream               // <-- the 10.736 TFLOP
  3989      cudaEventRecord(g.ev_cold_compute[buf], g.stream)
So the loop is a two-stage pipeline of depth 2: the host may fill buffer B while the GPU chews buffer A.
The wait at 3917 is the WAR fence that stops the host overwriting A before the GPU has finished it.

3.2 What the device work actually is, and why it is not overhead
Model shape, STATIC and cross-checked: 512 experts per MoE, top-10 per token, latent L=768, inter I=4096,
28 MoE layers (boot line "164/512 slots/MoE"; journal/nemochonk_gfx906_prefill_kernel_strategy_astra_20261229.md:74,
the same file's :134 for the 3.1875 MiB blob; b2_s0_engine.log:4 for K=10 through the shipped shape).
Use the per-expert unit a sibling note already validated rather than re-deriving it: 2.01 GFLOP per
expert instance (rev 5 section 5.2, "3549 host-only experts x 2.01 GFLOP"). Check it: 2.01 GFLOP at
2 x (L*I + I*L) = 12.58 MFLOP per routed row is 160 rows, and 8192 tokens x 10 / 512 experts = 160.
So the unit and the shape agree, and it holds without assuming anything about K beyond 10.
DERIVED: 5,341.1 cold experts per chunk MEASURED (10,705 per 16k forward / 2.0043, no rounding up) x
2.01 GFLOP = 10.736 TFLOP of cold-expert arithmetic per chunk, over 23.01 s = 466.6 GFLOP/s.
466.6 GFLOP/s is at the top of the measured 250-470 GFLOP/s band for this exact kernel family
(journal/nemochonk_prefill_compute_track_design_20261229.md:47; the wider-groups design predicted the
register-bound ceiling from the same shape, journal/nemochonk_wider_mxfp4_expert_groups_design_20261229.md:43-45).
And it is an UPPER bound on the achieved rate, not a lower one: promotion puts hot experts in VRAM, so the
cold experts receive FEWER than the average 160 rows each. Every row they do not receive makes the implied
rate smaller, i.e. the time more exposed. Skew can only strengthen the conclusion below.
Conclusion: the 42 ms per batch is the kernel's real throughput, not a stall. The GPU does 42 ms of work
per batch and the host takes 36 ms to prepare the next one; depth 2 exposes the difference on every batch.
Consequence for the forecast, and it is the honest core of this document: a deeper ring does not delete
42 ms per batch. It removes the EXPOSURE of it, which only converts into wall time if the host has
something useful to run in that window.

3.3 S1, the edit, exactly
STATIC, all in nc_engine.cu, default off so the default path stays byte-identical:
  :604-617  THE ARRAY PROBLEM, and it is the one that would fault. The staging state is TEN fixed-size C
         arrays, every one of them dimensioned [COLD_STAGE_BUFS] (:608-617): h_cold_stage, d_cold_stage,
         h_cold_groups, d_cold_groups, h_cold_tok, d_cold_tok, h_cold_wt, d_cold_wt, ev_cold_copy,
         ev_cold_compute. Changing only the loop bound at :3911 or the alloc loop at :6144 writes out of
         bounds at index 2 and above, silently and on a device allocation - a fault or corruption, not a
         slowdown. So the depth change is a storage change first:
           static constexpr int COLD_STAGE_BUFS_MAX = 8;                  // compile-time capacity
           static constexpr int COLD_STAGE_BUFS = 2;                      // default depth, keep the name
           int cold_stage_depth = COLD_STAGE_BUFS;                        // resolved at load
         and every one of the ten arrays at :608-617 resized to [COLD_STAGE_BUFS_MAX]. That is 8 x 8 B of
         pointers plus 8 x 8 B of events on the struct itself, i.e. nothing, and no heap change. The ten
         arrays are then indexed by cold_stage_depth and never by the constant. Alternatives - std::vector or
         a heap triple-pointer - are worse because this struct is copied/zeroed in the load path and would
         start owning memory it does not free today.
         A one-off env read beside nc_stream_stats_env() at :57-64 keeps the style.
  :3912-3913  const int buf = g.cold_stage_cur; g.cold_stage_cur ^= 1;
         -> const int buf = g.cold_stage_cur; g.cold_stage_cur = (buf + 1) % g.cold_stage_depth;
  :6133-6135  cslots formula unchanged; the charge at :6137-6143 already multiplies by COLD_STAGE_BUFS -
         change that multiplier to the depth, and the host ledger stays self-consistent by construction.
  :6144-6155  the allocation loop "for (bi = 0; bi < GpuCtx::COLD_STAGE_BUFS; ++bi)" -> cold_stage_depth.
         It already records ev_cold_compute for every buffer at load (:6167-6168), which is what makes a
         fresh buffer's first wait return immediately. That pre-record is the load-bearing detail; without
         it the deeper ring would wait on an event that was never recorded. Buffers at or above the depth
         stay null and are never indexed.
  :776-786   free loop -> cold_stage_depth (null guards are already there per element).
Cost, DERIVED. One buffer at cslots=10, K=10: payload 10 x 3.1875 = 31.875 MiB, tables max_tk = 8192*10 =
81920 entries x (40 B group + 4 B id + 4 B weight) = 3.75 MiB, total 35.625 MiB per buffer, per card, on the
device AND in pinned host each. Depth 2 = 71.25 MiB, depth 4 = 142.5 MiB, delta +71.25 MiB each side.
  Cross-check, and it is a good one: 71.25 MiB per side is exactly the figure
  journal/nemochonk_vram_packing_300mb_and_256k_ctx_plan_20261229.md:107-108 derives independently for the
  cold stage, including its note that the 7.5 MiB of tables are pinned host and not VRAM. Two derivations,
  same number, so the depth-4 cost is +71.25 MiB and not a range.
  Headroom 931 / 967 MiB MEASURED (legs_table.csv lw2a/lw2b rows) -> 859.75 / 895.75 MiB. The 512 MiB
  post-load gate passes with 347.75 / 383.75 MiB of margin (window_summary.txt:65).
  Expert price, and this is a rounding trap that an earlier draft of this note fell into. The unit is
  44.625 MiB = one slot-set = one expert position in each of the 14 MoE layers of a card, i.e. 14
  experts/card. So 71.25 / 44.625 = 1.596 slot-sets, which does NOT fit in one slot-set: 1.596 x 14 = 22.3,
  i.e. 23 experts/card. The allocator works in whole slot-sets (delta_experts/card =
  14 * floor(delta_MiB / 44.625), rev 5 :234), so the real charge is 2 slot-sets = 28 experts/card,
  56 experts of the 4,312 pool = 1.30%. State the two effects separately, because they move different
  numbers:
    device headroom falls by the ALLOCATION: 931 / 967 -> 859.75 / 895.75 MiB (-71.25 each).
    the expert pool loses whole SLOT-SETS: 2 per MoE per card = 28 experts/card = 89.25 MiB of evicted
    expert capacity, of which 18.0 MiB is granularity over-charge against a 71.25 MiB need.
  Charged before the pool is sized (:6137 vs :6475), so the arena absorbs the 2 slot-sets exactly as the
  vram-packing note's ledger describes. Any arm that also needs the 1.596 remainder is a second slot-set
  whether it uses it or not.
  Pinned host: +142.5 MiB across both cards (2 x 71.25). The correct floor figure is the sampler's
  MEASURED worst sample of 8,091 MiB (window_summary.txt, "MemAvailable floor 2048 MiB PASS, worst sample
  8091 MiB (b1)"), against 31,129 MiB before the boot. The 16,384 in b2_s0_preboot.txt's
  nc_memavail_min_mib is the run script's GATE, not a measurement, and must not be quoted as one. So the
  real remaining margin is 6,043 MiB and +142.5 MiB is 2.4% of it - affordable, but it is 2.4% of a floor
  that is already the binding memory constraint on this box, so it is worth re-measuring rather than assumed.

3.4 Why the gain is a band and not 23 s
Two things stop the 23.01 s from converting one-for-one.
  (a) The rates are close. Host 36 ms/batch, device 42 ms/batch. A pipeline of depth d makes the batch
      period max(36, 42) = 42 ms once d >= 3 by Little's law, i.e. 19.6 x 42 = 0.82 s per layer instead of
      19.6 x 78 = 1.53 s. That is 0.71 s/layer = 19.9 s/chunk, and it is the ceiling, not the forecast.
  (b) The CPU pool owns the CPU the blocked host thread releases. MEASURED: 82.5% of the GPU-idle samples
      have the engine process at >=40% of 16 CPUs, mean 38.1% (lw2b_16k_gpu.csv, counted in the W2
      read-out 1.2), and the pool is 7 threads on a 7-CPU cpuset (taskset 0-2,4-7; boot line "CPU=7 thr";
      journal/start_dflash2_probe_window_20261227.sh:37, :215). cpu_join is 32.06 s/chunk = 40.9%, and
      per layer it is 1.14 s of residual after the pool has had the whole 1.53 s cold loop to run, which
      means pool service is at least 2.7 s of a 2.80 s layer. The pool is saturated. A host thread that
      stops blocking takes CPU back from it. Part of the 23.01 s is therefore the pool's time, borrowed,
      and removing the wait can move the cost from gpu_sync into cpu_join.
  EST S1: -4 to -12 s/chunk, 66 to 74 s, 111 to 124 tok/s, centred near 117. The band is the honest
  expression of (a) and (b) fighting. Decisive field: whether cpu_join_ms rises by more than half of what
  gpu_sync_ms falls. If it does, S1 is contention-neutral and the pool, not the schedule, is the term to
  attack (that is the GPU-staging design, rev 5 section 5, a different lane).

3.5 What S1 does not change
Batch order is unchanged (still ascending expert id, still 10 experts per batch, still the same
per-expert atomicAdd into latent_accum at nc_kernels.cu:4181). No add is reordered, no group width
changes, no kernel changes. S1 is exact in the strict sense: identical kernels, identical operands,
identical sequence of adds, only fewer stalls. It is not a "no sign-off needed because it is only speed"
claim - see 5.4 on why exactness here still has to be gated, because the baseline itself is not
reproducible.

====================================================================
4. router_sync 4.24 s: ONE SITE, AND WHY THE OBVIOUS FIX DOES NOT PAY
====================================================================
4.1 The mechanism
STATIC. queue_moe_router, nc_engine.cu:2960-2984, queues on g.stream, in order:
  2960  nc_linear_f32  gate 3072->512       2*8192*3072*512 = 25.8 GFLOP
  2961  nc_moe_router_topk                  negligible (32768 comparisons)
  2963  nc_linear     down_proj 3072->768   2*8192*3072*768 = 38.65 GFLOP
  2967  nc_bf16_to_f32 latent               25.2 MB read, 25.2 MB write, device
  2974-2976  3 x cudaMemcpyAsync D2H        ids+wts 8192*10*(4+4) = 655 KB, latent 8192*768*4 = 25.17 MiB,
                                            so 25.82 MiB to pinned host in total
  2980  cudaEventRecord(g.ev_router)
and sync_and_dispatch_moe waits it at :3031, stamped into router_sync_ms at :3032.
DERIVED: 64.45 GFLOP per layer over 151.4 ms = 426 GFLOP/s, the same rate class as the cold kernels and
inside the pair's measured 0.44 TFLOP/s (journal/nemochonk_cross_card_pipeline_rev5_without_superchunk_20261229.md
section 5.2, quoting 21.7 TFLOP / 49.5 s union-busy). So router_sync is also real device work, and the
dominant part of it is the 38.65 GFLOP down_proj, not the 25.82 MiB D2H.
A cross-check that rules out the other explanation: if the D2H were the whole story, the copy would be
running at 25.82 MiB / 151 ms = 179 MiB/s, roughly one sixtieth of PCIe 3.0 x16. That is not credible for pinned
host memory (:5735-5743), so the copy is not the term.

4.2 The best exact edit in the router path, and why it still does not buy 3.7 s
First, the structural fact that makes the edit possible. STATIC, the comment :3014 already says it:
pre_dispatch (:7194-7240) queues the router phase FIRST (:7201) and the mixer (:7208-7214) and shared FFN
after it, deliberately, so that ev_router at :2980 does not cover the mixer. Therefore router_sync_ms is
exactly gate + topk + down_proj + latent cvt + 3 D2H, and nothing else. (The 3 D2H are the single-packet
form; at prefill T=8192 this is the three-copy branch :2974-2976, not the packet.)
The strongest exact edit follows from one observation: of those five, only the gate and the topk feed the
ids the host needs at :3031. The down_proj (:2963, 38.65 GFLOP, the largest single item), the latent cvt
(:2967) and the latent D2H (:2976) do not; they read g.d_shortcut, which nothing else in the block writes.
So the candidate edit is exactly THREE statements moved to after the mixer and wide_write in pre_dispatch
(:7218): :2963, :2967, :2976. Two statements must stay where they are, and this is the detail that gets it
wrong: the ids D2H (:2974) and the weights D2H (:2975) feed h_topk_ids and h_topk_wts, which the plan build
reads at :3034 onward (h_tids at :3082, the bucket loop at :3112). Deferring them would leave the plan
building from stale top-k from the previous layer. So the boundary event is recorded after :2975 and not
after the topk:
  gate :2960, topk :2961, ids D2H :2974, wts D2H :2975, RECORD plan-boundary event,
  [mixer :7208-7214, wide_write :7216-7218], down_proj :2963, latent cvt :2967, latent D2H :2976,
  latency event for the latent.
and :3031 waits on the plan-boundary event instead of g.ev_router. What moves off the host's wait is
therefore the down_proj plus the cvt plus the latent D2H, and the D2H of ids and weights stays on it.
HAZARD, and it sizes the work: the shortcut activation quantization goes into g.d_act_q8 via the rmsnorm
at :7198-7200 (sc_q8), and the mixer's own rmsnorm at :7205-7207 writes attn_q8, the SAME g.d_act_q8
buffer. But look at how sc_q8 is formed: sc_q8 is non-null only when dec_q8 is set (:7192, chunk <= 6 and
gguf), i.e. DECODE. At prefill T=8192 dec_q8 is false, so sc_q8 and attn_q8 are both null, the quantized
shortcut image is never written, and the S1/S2a prefill path needs NO second activation image at all. The
hazard is real only for a decode-sized chunk, where S2a would be pointless anyway because a single-token
chunk has no 90 ms of down_proj to hide. So: implement the reorder for the prefill case, and gate it on
!dec_q8 (or simply on chunk > 6) with the current order kept for the decode branch. That restriction is the
whole cost, and it turns a memory-and-ownership change into a branch.
What it would buy at :3031, with that buffer in place: 151.4 - 60.5 = 90.9 ms per layer (gate 25.8 GFLOP,
topk ~0; the 90.9 ms is the down_proj at the 426 GFLOP/s measured above), i.e. 2.5 s per chunk if the host
had work to fill it. The ids/wts D2H stays inside the wait, but it is small: at :2974-2975 it is 8192 x 10 x
(4 + 4) B = 655 KB, EST 0.1-0.2 ms of the pinned D2H path, so keeping it on the critical path costs nothing
worth measuring and keeping it correct costs nothing at all.
Second, why it does not, and this is the part that has to be said plainly:
  the host only ever uses h_latf at :3573-3575 (start_groups_async), and between :3031 and :3573 it does
  exactly one thing that does not depend on the latent: the plan build at :3034-3426. That is 65,536 bucket
  iterations at T=8192, K=10, i.e. a few milliseconds. So the host would spend the 151 ms it saved on the
  plan build and then block on the latent event anyway. The saving is the difference, not the term.
  EST for S2a (the reorder at 4.2, with its second activation image): -0.0 to -0.4 s/chunk on its own. The
  2.5 s at the top of the arithmetic is only reachable together with S2b below, which fills the window.
To reach the top of that range the host would have to run the layer's COLD READS in the window, because
those 662 ms per layer (MEASURED, W2 read-out 1.5) are the only host work that depends on the plan and not
on the latent. Note the shape that makes this attractive: the cold reads are 662 ms and the router window
is only 151 ms, so this is not a window that fills with the cold loop - it is the first 151 ms of a cold
loop that already had to happen. It is a real design and it reorders the layer (cold reads before the pool
start), which moves the pool's nc_add_f32 (:4030) relative to the cold kernels' atomicAdd
(nc_kernels.cu:4181) and changes last bits (5.4). Not a free exact win, and NOT part of S2. Record it as
S2b, sign-off required, EST -2 to -3 s/chunk: the ceiling is the 2.5 s the reorder exposes, and the plan
build the host must still do comes out of it. It also entangles with the read-pipeline plan, which already
wants to move the reads off this thread (journal/nemochonk_read_pipeline_implementation_plan_20261229.md
3.5), so S2b should not be built before that plan is decided.

4.3 Can top-k be batched across layers or computed elsewhere
  Batched across layers: no. Layer L's plan must exist before layer L's dispatch, and layer L+1's router
  needs layer L's wide write to have landed. The only way to have two layers' top-k in flight is a
  two-layer lookahead, which is a restructure of the block loop - the same restructure the cross-card
  pipeline performs, which the brief puts out of scope. Rejected here on that ground, not on merit.
  Computed on host: no. The gate GEMM is 25.8 GFLOP/layer = 0.72 TFLOP/chunk on the 7-thread AVX2 pool,
  which would add 0.72/(the pool's measured few hundred GFLOP/s) seconds to a term that is already 40.9% of
  the wall. Strictly worse.
  Computed async with a device-side dispatch: this is the interesting one, and it is already the design of
  the grouped path. plan.use_grouped_gpu is true for every prefill (T > 1, :3058), so the device already
  reads its groups from d_groups and does not need per-task host pointers. What still forces the host wait
  is only the BUCKETING - deciding which bucket each (token, expert) pair goes to, i.e. which of the four
  destinations (vram / peer / cpu / cold) serves expert e. That is a residency lookup the host owns because
  residency lives in host vectors (:1472-1474, m.expert_to_slot). Moving it to the device needs the
  residency table on the device, which is a bigger change than this term is worth (4.24 s, and the ids
  still have to be on the host to build the cold read list, which is a host pread). Not proposed.

4.4 The router-adjacent exact win, with the four pieces of ordering it actually needs
  The latent D2H at :2976 is 3,072 B per row x 8192 rows = 25.17 MiB per layer = 705.6 MB per chunk, and it
  is issued on g.stream so it serialises behind the down_proj. Moving it to g.copy_stream takes it out of
  what the host waits for and lets it run alongside g.stream's later work. Exact, same bytes, same
  destination, no arithmetic touched. copy_stream is created at :5304 with cudaStreamNonBlocking (:770 is
  free_all's sync of that same stream, not its allocation), so there is nothing to allocate and one event
  to add. Four things the move must carry, and the first one is the defect to avoid:
    a. A PRODUCER event on g.stream after the cvt at :2967. copy_stream is non-blocking, so nothing orders
       it after g.stream's own writes by default. Without a cudaEventRecord(ev_lat_done, g.stream) after
       :2967 and a cudaStreamWaitEvent(g.copy_stream, ev_lat_done) before :2976, the D2H can read
       d_latent_in_f32 while the cvt is still writing it. That is a silent wrong-numbers race, not a crash.
    b. Its own completion event, recorded on copy_stream after the copy.
    c. A host wait on (b) that covers EVERY host reader of h_latent_in, not just the pool start. There are
       two: the pool start's h_latf at :3573-3575, and the peer path's nc_f32_to_bf16_cpu(h_latf, ...) at
       :3464-3465, which runs earlier and only when peer.active(). A wait placed only at :3573 therefore
       leaves the peer consumer unguarded - and it is the one that matters, because it runs first. Put the
       single wait immediately before :3458 (the top of the peer block) and let :3573 be covered by the
       same event having already been waited on: one wait, ahead of both consumers.
    d. Keep it out of the g.ev_router dependency: the plan-boundary event of 4.2 no longer covers the D2H,
       which is the entire point.
  EST: 25.17 MiB at a realistic pinned D2H rate of 3-6 GB/s is 4.2-8.4 ms per layer = 0.12-0.24 s/chunk.
  Small, and it is the cheapest part of S2 to verify, so ship it with S2 rather than as its own arm.
  Note what it does NOT buy: it does not remove the cvt or the down_proj from the path, only the copy, and
  only for the host wait. The device still does the same work.

====================================================================
5. DENSE-PATH HOST<->DEVICE SYNCS, AND WHAT IS ALREADY ASYNC
====================================================================
5.1 The answer to "can the dense path keep its data on device"
It already does. STATIC, full grep of nc_engine.cu for the blocking cudaMemcpy form on the forward path:
there is no blocking copy anywhere in the block loop (:7194-7244 chunk path). Every dense GEMM - the dense
FFN pair at :7225 and :7228, the mixer at :7208-7214, the MoE shared FFN queued at :7237 - is nc_linear on
g.stream, every norm and wide op (:7222-7224, :7229-7231, :7234-7236) is a kernel on g.stream, and the only
host touches in the whole block are the three router D2H (:2974-2976) and the small plan tables. The "move
the data to the device and stop syncing" lever is not available because it has already been taken; what is
left on the dense path is kernel throughput, which is the compute track's lane, not this one.
The only remaining full-stream drain inside a forward is the wide-stream handoff at :7166-7178:
cudaStreamSynchronize(gprev.stream) then cudaMemcpyPeerAsync (P2P=1, boot line). That is once per chunk,
not per layer, and it is a cross-card concern, out of scope here - but it is worth recording that it drains
card0's whole queue, so it also serialises card0's tail. The cross-card rev 5 owns it.
The end-of-forward syncs at :7381 / :7384 are once per request, not per chunk, and are required by the API.

5.2 Launch batching that reduces sync count and changes NO arithmetic (exact, no sign-off on arithmetic)
| change | syncs removed | cost | measured or EST gain |
|---|---|---|---|
| S1 cold depth 2->4 | the :3917 wait, per batch: 548.5/chunk | +71.25 MiB/card device + pinned | EST -4 to -12 s/chunk. The only real one. |
| double-buffer g.h_groups (:5743, :3422, :3193) | :3198 (:3205 for peer) | +3.1 MiB pinned/card | 0, measured-invisible. Hygiene. |
| S2a router reorder (4.2) | moves 90.9 ms/layer off :3031 | +1 activation image, T x H bytes | EST -0.0 to -0.4 s/chunk alone |
| latent D2H to copy_stream (4.4) | 25.17 MiB/layer off g.stream | 0, copy_stream exists (:5304) | EST -0.12 to -0.24 s/chunk |
| --peer-direct 1 | :4003 -> in-stream flag wait | 0 | 0 in W2 (peer off); needed only if peer is used |
| CPU_OUT_RING 4->8 (:572) | :3565 | +100.7 MiB pinned | 0 |
| peer RING 4->8 (:834) | :3453, :3460 | +50.3 MiB pinned per ring | 0 |
Only the first row is worth a window.

5.3 Batching that WOULD change reduction order (needs sign-off, not proposed)
  - Reordering the CPU-pool join before the cold loop (S2b): moves nc_add_f32 (:4030) relative to the cold
    kernels' atomicAdd (:4181). Different add order, different last bits.
  - bf16 latent D2H to halve the 25.17 MiB copy: the pool multiplies f32 latents, so this changes the
    arithmetic of every CPU expert, not just its order.
  - any cold path that uses the TC kernels (nc_engine.cu:4687 forces use_tc=false under STRATA_USE_HIP):
    different numerics by construction.
  - raising the staging cap, cold_stage_slots 32 MiB -> 64 MiB (:6133), which halves the batch count. It is
    often assumed to be a free batching win. It is not order-preserving: it changes WHICH experts share a
    batch, and a token served by two experts in different batches has its two atomicAdds reordered. Free
    speed if the determinism work has landed, not before.
  - changing experts-per-launch. This one is worth a note because it is often assumed exact: it is NOT
    order-preserving in the strict sense either, because each expert's contribution is a separate
    atomicAdd (nc_kernels.cu:4181) and atomicAdd order across groups is already non-deterministic today.
    It does not create a NEW class of nondeterminism, but it cannot be called bit-exact. Use the
    determinism design's fix (journal/nemochonk_determinism_atomics_pin_design_20261229.md) before
    claiming anything about it.

5.4 The correctness gate, and why "exact" is still gated
MEASURED, W2 section 6: the unmodified control binary 558f2c9b is not bit-reproducible at temp 0; two
identical greedy requests differ at character 0. Four causes ranked in
journal/nemochonk_temp0_nonreproducibility_investigation_20261229.md section 4, and the CPU pool is only
the fourth. So rule 55's gate cannot be a cross-boot sha. For S1, which changes no arithmetic, the gate is:
  g1 (strongest, free): the A1 line must show identical cold_experts, batches and read_bytes, and the same
     active_read_MiBps within noise. The read sequence is unchanged by construction, so a differing
     cold_experts means the depth edit changed the batch structure and the arm is void.
  g2: same-boot A/B logits comparison on a prompt below dsa_topk = 2048 so the dense attention branch is
     taken and cause C1 cannot fire (:2746).
  g3: the existing quality gate document, journal/nemochonk_quality_gate_design_20261229.md, unchanged.
  A cpu_join_ms that rises by more than half of the gpu_sync_ms fall is not a correctness failure; it is
  the contention result of 3.4(b) and it means the arm is neutral, not that it is wrong.

====================================================================
6. MEASUREMENT PLAN (regime unchanged - rules 45/46)
====================================================================
Regime is the standing W2 one: ctx 262144, BF16 KV, chunk 8192, promote 3, reserve 1.0, scope 22G,
--host-experts-gb 22, cpu-threads 7, S=0, the W1 prompt set, run stamp to force cached=0, same-boot pairs,
residency pinned with --vram-experts-gb / --host-experts-gb. Add --peer-device NOT set (as W2), so the
numbers stay comparable.

Stage 0, S4, no engine behaviour change, one boot: add the per-site split.
  NC_SYNC_SITES=1 appends key=value pairs to the existing [nc-stream] line (append, never reorder, and only
  when the env is set, so a level-1 line stays byte-identical). NINE accumulators in NcStreamStats
  (:100-127), one per gpu_sync stamp site, all nine of them and not just the chunk path's seven, because a
  counter that covers a subset invites the same misattribution this note exists to correct:
    chunk path  gpu_sync_h2d_ms :3198, gpu_sync_peer_h2d_ms :3205, gpu_sync_peer_out_ms :3454,
                gpu_sync_peer_in_ms :3461, gpu_sync_cpu_ring_ms :3566, gpu_sync_cold_ms :3918,
                gpu_sync_peer_done_ms :4003
    super-chunk gpu_sync_cold_ms_sc :3719, gpu_sync_cpu_ring_ms_sc :3812
  The two super-chunk sites exist only when --superchunk > 0, which W2 rejected, so they read 0 on an S=0
  leg by construction - which is itself the check that the split is wired right. Ship all nine anyway: the
  cost is two more accumulators and the next lane that re-tries S will need them.
  Sum of the nine must equal gpu_sync_ms exactly (they are the same stamps, re-pointed); make that a debug
  assertion under the env, not a silent hope. Plus the 16k and the 120k leg.
  Pass condition: gpu_sync_cold_ms >= 96% of gpu_sync_ms.
  If it is not, section 3 is wrong and must be re-derived before any code.
  It must also settle 4.1: add router_gate_ms and router_latent_ms by stamping around the topk and around
  the D2H. That is what decides whether S2 is worth its 0.25 s or its 0.4 s.

Stage 1, S1 at depth 3 and depth 4 in one boot each, plus the depth-2 control in the same boot. Depth 3 is
  measured as an arm in its own right, not as a fallback: it costs ONE slot-set (14 experts/card, +35.625
  MiB) where depth 4 costs two (28 experts/card, +71.25 MiB), so the correct question is how much of the
  gain depth 4 has over depth 3, priced against 14 more experts/card.
  Decisive fields, in order: gpu_sync_ms, cpu_join_ms, chunk wall, and the g1 identity fields, plus the
  boot-line vram_experts (must read 4,284 at depth 3 and 4,256 at depth 4 against 4,312 today - if it does
  not, the pricing in R1 is wrong and the slot model needs re-deriving).
  Pass: gpu_sync_ms falls by >= 4 s/chunk AND cpu_join_ms rises by less than half of that.
  Fail-but-interesting: gpu_sync falls and cpu_join rises by the same amount. That is the contention
  answer, it is a real result, and it redirects the effort to the pool (rev 5 section 5) rather than
  closing the lane.

Stage 2, S2 (latent D2H on copy_stream + the S2a reorder) in one boot, same boot as the control.
  Decisive field: router_sync_ms, and the new router_gate_ms / router_latent_ms pair from Stage 0.
  Pass: router_sync falls >= 0.2 s/chunk with identical output on g2, and router_gate_ms is unchanged
  (if the gate itself grew, the reorder moved work onto the critical path and the arm is a loss).

Stage 3, the contention probe, one boot, diagnostic only and never a candidate:
  --cpu-threads 6. If gpu_sync_ms falls when the pool loses a thread, the wait is contention, not device
  work, and 3.4(b) is confirmed. This changes C4 (pool tile assignment) so it is not an exactness arm and
  its output must not be compared to the control's tokens.
Every leg records: pp tok/s, chunk wall, all A1 fields, per-card busy and union-busy at THR-50, VRAM
headroom per card, vram_experts, MemAvailable min, engine VmHWM, swap, card2 kernel lines, GPU resets,
reply sha. No arm is accepted on tok/s alone.

====================================================================
7. RISKS
====================================================================
R1 Depth costs experts, and it costs TWO slot-sets, not one. +71.25 MiB/card is 1.596 slot-sets at the
   validated 44.625 MiB unit (rev 5 4.2), and the allocator charges whole sets, so depth 4 costs 2 slot-sets
   = 28 experts/card (56 of 4,312 = 1.30%), even though the need is only 23 experts/card. That is 18.0 MiB
   of granularity over-charge and it is unavoidable at this depth. Depth 3 (+35.625 MiB = 0.798 slot-sets)
   would fit in ONE slot-set and costs 14 experts/card - which is why Stage 1 measures both depths and not
   just depth 4. Any deeper arm must be re-priced with the same unit and re-booted, because experts moving
   out of VRAM reshuffle the whole 20.00 GiB arena (rev 5 4.3).
R2 Pinned host growth. +142.5 MiB pinned for both cards. The MEASURED MemAvailable worst sample was
   8,091 MiB (window_summary.txt, b1) against 31,129 at start; the 16,384 in the preboot files is the
   script's gate, not a measurement (section 3.3). That is a tighter floor than the preboot file suggests:
   142.5 MiB is 2.4% of the 6,043 MiB actually left, so re-measure the floor rather than assume it.
R3 The gain may be entirely contention. Section 3.4(b). The decisive field exists for this reason.
R4 S1's ceiling claim (19.9 s/chunk) is Little's law on two measured rates (36 and 42 ms per batch), not a
   measurement. Do not quote it as a forecast; the EST band is -4 to -12.
R5 "Exact" is weaker than it sounds. Only S1 and the 3.1 MiB h_groups double buffer reorder nothing at all.
   Anything that moves an add needs the determinism fixes or the tolerance gate (5.4).
R6 A deeper ring makes a poisoned read more expensive to abort: read_expert_blob can fail in the middle of
   a batch (:3935-3938 returns false, finish_moe_routed returns false, :7273-7280 poisons the forward).
   With depth 4 there are up to 3 more filled buffers holding bytes for a request that is about to be
   poisoned. No correctness change (poison is process-wide and terminal for the request) but the failure
   path must be re-read, not assumed, before the depth change lands.
R7 Do not duplicate the read pipeline. journal/nemochonk_read_pipeline_implementation_plan_20261229.md
   section 3.4 already replaces the producer half of this same loop with a host ring, and COLD_STAGE_BUFS=4
   is NOT part of it: that plan keeps the device ping-pong at 2 and deepens only the host side.
   The two are compatible and both should be measured, but they are one lever (hide the read) plus one
   lever (hide the compute), and the operator should choose the order, not get both by accident. Note the
   correction this lane contributes: that plan's own note says depth 3 "removes the host query entirely,
   at +31.9 MiB"; on the 36 ms host / 42 ms device rates that leaves a residue of about 4 ms per batch,
   so depth 3 is a partial fix and depth 4 is the first depth that clears it.

====================================================================
8. WHAT THIS LANE DID NOT DO, AND WHAT IS STILL UNKNOWN
====================================================================
Nothing built, booted, profiled or measured. Every number is MEASURED (source named), DERIVED (arithmetic
shown), STATIC (file:line) or EST (band, reason given). Prod 8009 and 8010 untouched, no other lane
contacted, no commit.
Unknown, in the order it should be settled: (1) the per-site split (Stage 0) - the whole 23.01 s
attribution rests on one arithmetic coincidence that matches a second source to three digits but is still
not a measurement of the individual sites; (2) whether the pool or the schedule owns the exposed device
time (Stage 1 and 3); (3) whether the 42 ms of cold kernel time per batch is where the wider-groups design
can help - that is its lane, not this one, and this note's implied 466.6 GFLOP/s ceiling is the number it
should be judged against.

Sources. MEASURED: out/nemochonk_window_20261229_nemochonk_superchunk_stream_stats_and_rocblas_table_w2/
lw2b_16k_stream_stats.txt, lw2a_8k_stream_stats.txt, b2_s0_engine.log:4-8, b2_s0_preboot.txt,
legs_table.csv, lw2b_16k_gpu.csv, window_summary.txt:65. Prior notes: journal/
nemochonk_w2_analysis_and_next_wave_plan_20261229.md:13-14, :27, :98 (the :3198 :3566 attribution this note
corrects, and the 42.0 ms per-batch GPU wait it confirms); nemochonk_cross_card_pipeline_rev5_without_
superchunk_20261229.md sections 1, 5.2, 7, 8 (the 0.44 TFLOP/s rate, the d1/d2 item, the 44.625 MiB unit,
the S=0-only partition); nemochonk_read_pipeline_implementation_plan_20261229.md section 3.4 and c3/c5
(the host ring and its COLD_STAGE_BUFS note this note corrects); nemochonk_prefill_phase_timer
_instrumentation_design_20261229.md sections 1.2, 4.2-4.4 (the counter semantics and the "do not duplicate
gpu_sync" rule); nemochonk_gfx906_prefill_kernel_strategy_astra_20261229.md:134 (the 3.1875 MiB blob);
nemochonk_wider_mxfp4_expert_groups_design_20261229.md:43-45 and nemochonk_prefill_compute_track_design
_20261229.md:47 (the 250-470 GFLOP/s band); nemochonk_temp0_nonreproducibility_investigation_20261229.md
section 4 (C1-C4, the gate); nemochonk_quality_gate_design_20261229.md; nemochonk_vram_packing_300mb
_and_256k_ctx_plan_20261229.md:51-66 and :107-108 (the 71.25 MiB per-side cold stage, which section 3.3 checks against).
STATIC: nc_engine.cu:57-64, :100-127, :572, :604-617, :770, :776-786, :834,
:894, :1472-1474, :2960-2984, :3031-3032, :3034-3426, :3058, :3193-3206, :3422-3426, :3453-3461, :3565-3576,
:3911-3990, :4003, :5211-5215, :5304, :5735, :5743, :6133-6155, :6167-6168, :6287-6299, :6338, :6475-6490,
:7158-7300, :7169-7178, :7381-7384; nc_kernels.cu:4181, :4678-4710, :4687; nc_engine.hpp:37;
nc_unit_test.cpp:1040.
