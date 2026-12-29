NemoChonk cross-card pipeline and non-GPU wall design, rev 4, 2026-12-29
Read-only design lane. No build, no boot, no GPU action, prod 8009 not touched, no staging. The only file this lane
writes is this one.
Repo /mnt/srcds/land-nemochonk/merge, branch nemochonk-merge.
Engine tree pinned to 8c93e80d98 "[Engine] layer-major super-chunk prefill with A1 stream stats (S=0 default off)".
Repo HEAD is now 5d267d616c, a docs-only commit on top of it, and engine/src/nemochonk/nc_engine.cu is unchanged
between the two (git diff --stat 8c93e80d98 HEAD -- engine/src/nemochonk/nc_engine.cu is empty), so every code line
number below is valid at both. Rev 4 corrects three arithmetic defects found in Oracle review of rev 3; rev 3's
per-card conclusions are unaffected.
Earlier history, kept so the record is not lost: 8c93e80d98 landed WHILE rev 2 of this note was being written, and
before that the super-chunk code was uncommitted and this note cited 88f0c03a30 with "WT-" markers. Those markers are
gone because the code is committed.
Every number is MEASURED (source named), a CODE FACT (file:line at 8c93e80d98 / 5d267d616c), or arithmetic labelled EST.

0. SCOPE

Raises prefill at 120k from the measured 106.6 tok/s toward 400+, exact math only, no context reduction. This note
covers the two levers the compute-track note (CT = journal/nemochonk_prefill_compute_track_design_20261229.md) ranks
1 and 7: the non-GPU wall and the card2/card3 imbalance. It designs
  (a) slice-level layer-split pipelining of the two cards,
  (b) intra-layer expert split across the cards,
  (c) layer and expert-slot rebalance,
  (d) router-sync and CPU/GPU overlap.
Section 12 states exactly what the now-committed super-chunk allows and what a v2 cross-card extension would be.

1. BASELINE, RE-DERIVED FROM THE MEASURED CSV

Anchor, MEASURED (out/nemochonk_window_20261229_prefill_config_bundle_w1/legs_table.csv row l9a_120k):
pp 106.6 tok/s, wall 1134.8 s, 120005 tokens, read 243.6 GiB, rchar 213.5 GiB, 2.08 MiB/token, ctx 262144, chunk
8192, promote 3, scope 22G. 120005 / 8192 = 14.649 slices of 8192 tokens, so 77.5 s per slice. Because the resolved
chunk is 8192, one slice is one chunk; "per slice" and "per chunk" are the same unit throughout this note.

Per-slice busy, MEASURED (l9a_120k_gpu.csv, 2272 samples at 0.5 s, threshold 50%, summed here):

| quantity | total s | per slice s | share of wall |
|---|---|---|---|
| card2 >50% | 205.5 | 14.0 | 18.1% |
| card3 >50% | 485.0 | 33.1 | 42.7% |
| both >50% | 14.5 | 1.0 | 1.3% |
| neither >50% | 460.0 | 31.4 | 40.5% |
| union (either) | 676.0 | 46.1 | 59.5% |
| serial sum (card2+card3) | 690.5 | 47.1 | 60.8% |
| sampler span | 1136.0 | 77.5 | 100% |

Run structure, same CSV: card2 has 180 busy runs (mean 1.14 s, median 1.0 s, max 7.0 s); card3 has 98 runs (mean
4.95 s, median 3.5 s, max 19.0 s). Serial sum 47.1 s minus union 46.1 s = 1.0 s, so nearly every card2 busy second
sits inside a gap of card3's. The two cards interleave many times within a slice; they are not two monolithic
20-block phases as seen from outside.

Order in the code, CODE FACT (nc_engine.cu:7163-7181 chunk path, :7465-7498 super-chunk path): per slice, embed on
GPU0 (:7144), then for gi in {0,1}: on gi>0 a blocking cudaStreamSynchronize on the PREVIOUS card's stream (:7172)
followed by either cudaMemcpyPeerAsync (:7174, P2P) or a host-bridged D2H+H2D (:7177-7180), then that card's blocks
b0..b1 (:7184-7186). After both cards: final norm (:7296), MTP, logits. GPU1 cannot start until GPU0's stream is
drained. Inside every MoE block the host blocks on one cudaEventSynchronize(ev_router) (:3031): 28 per slice (one
per MoE block), and a 120k turn is 15 forward calls (14 full slices plus a 5317-token tail), so 420 router waits.

Why card2 is the less busy card, three mechanisms with their sizes:
  1. The layer split is 20/20 (:5352 auto_split = 20 for a GGUF without MTP; boot line b9_120k_engine.log:5-6
     "blocks 0..19" / "blocks 20..39") and the GGUF is byte-symmetric across the halves: per-block non-expert bytes
     read today with tools/gguf_reader.py are 139.2 MiB for blocks 0,1,38,39 (Dense FFN), 99.0 for MoE, 65.5 for
     DSA, 62.7 for no-FFN; totals 1.740 GiB non-expert and 22.312 GiB expert per half, with 14 MoE and 4 DSA blocks
     per half (DSA at 3,7,12,17,22,27,32,36). Placement is balanced in bytes and is NOT the cause.
  2. Expert residency is not symmetric: card2 164/512 slots per MoE, card3 144/512 (boot log:5-6). Cause, CODE FACT:
     one global host budget is spent in card-then-layer order by the loader (:2559 host_budget.remaining(), :2560
     nc_plan_host_arena, :2592 host_budget.absorb), so card0's 14 MoE layers take 10 full layers of host-only experts
     plus 69 of the 11th, and card1's layers are almost all streamed. Re-derived against the MEASURED boot line
     "streamed 6475": card0 streamed = 14*(512-164) - 3549 = 1,323; card1 streamed = 14*(512-144) = 5,152; sum
     6,475, matching boot log:8 exactly.
  3. Consequence: card0's MoE layers run most of their experts in the CPU AVX2 pool (GPU idle, CPU busy), card1's
     stream them from NVMe and run them on the GPU (GPU busy). 14.0 s vs 33.1 s of GPU busy is that difference, not a
     scheduling accident. The CPU evidence agrees: in the 859 samples where BOTH gpu_busy_percent counters read 0,
     engine user CPU averages 39.3% of 16 CPUs = 6.3 CPUs, i.e. the 7-thread pool saturated. All-sample mean user CPU
     21.6%, max 45%, thread count constant 9.

2. THREE DESCRIPTIONS OF THE SAME WALL, AND WHY THEY DIFFER

  (i) Neither-busy, 31.4 s/slice (CT:57 states 31.3; reproduced here as 31.4). A sample counts as wall whenever the
      two cards are not BOTH above 50%, so this includes card2-only and card3-only time. It is (77.5 - 46.1) s, and
      the 46.1 s union is where one of the two cards is working.
  (ii) The strategy note's stage model (journal/nemochonk_gfx906_prefill_kernel_strategy_astra_20261229.md section
      3.2 at :379-397; A/B figures at :390): each slice is cut at the boundary between the high-CPU/no-read phase and
      the card3-active phase, giving A = 39.68 s before and B = 36.43 s after, summing to 76.1 s against a 77.5 s
      slice. That split charges card0's CPU-heavy stage (39.7 s, of which 14.0 s is GPU busy) against card1's
      GPU-heavy stage (36.4 s, of which 33.1 s is GPU busy).
  (iii) CT's rank-1 line attributes 26.0 s/slice of the neither-busy wall to CPU-attributable GPU idle (CT:49, from
      761 of 919 classifiable neither-busy intervals with zero read growth and engine user CPU >= 40%, strategy
      note:10). That is a sub-split of (i), not a rival figure.
All three describe the same 77.5 s. (ii) is the operative one for a pipeline because the two stages it names are the
two things a pipeline would overlap. (i) is a floor: 46.1 s/slice is all the GPU busy time there is. (iii) is the term
that limits what (a) can deliver, because those 26.0 s are CPU service and a pipeline cannot create CPUs.
The CT note reaches the same conclusion independently: "Card stages are closer in elapsed service than busy %
suggests: 39.68 s before the card3 boundary, 36.43 s after" (CT:59-60), and it cites the same replay cap of about
180 tok/s for deleting the whole nominal idle wall (CT:58).
Frozen gate before any arm: how much of the 39.7 s stage is router stall, CPU pool, reads or handoff is UNMEASURED.
A1 (committed) prints router_sync_ms, cpu_join_ms, gpu_sync_ms, cold_read_ms, h2d_copy_ms and promo_ms per forward
call (nc_engine.cu:2436 print_stream_stats, counters at :3032, :4017, :3820), gated on STRATA_NC_STREAM_STATS. Per the
strategy note (:417-423) those are per-forward cumulative, h2d_copy_ms times host submission rather than DMA
completion, and cpu_join_ms is "remaining wait after concurrent work", not total CPU cost. No arm below may be chosen
before one A1 run at chunk 8192 exists.

3. OPTION (a): SLICE-LEVEL LAYER-SPLIT PIPELINE

Exact change. Keep the 20/20 split. Replace the blocking per-card loop (:7163-7181) with two stage owners, one per
card, each with its own stream, its own d_streams carrier and an explicit handoff. Card0 computes blocks 0..19 of
slice i; on completion it records an event on its stream and, if the ring has room, begins slice i+1 at once. Card1
waits that event and computes blocks 20..39 of slice i. The per-slice serial sum becomes max(A, B) in steady state
instead of A + B.

Arithmetic, two models:
  Stage model (ii), the operative one: A = 39.7 s, B = 36.4 s MEASURED. Steady state is max(A,B) = 39.7 s/slice plus
  one handoff. With 14.649 slices the first two are not overlapped, so
  2*76.1 + 12.649*39.7 + 12.649*0.025 = 152.2 + 502.1 + 0.3 = 654.6 s -> 183 tok/s (EST). The strategy note's own
  producer/consumer replay (:392-397) prints 192 tok/s at zero service reduction (:12).
  GPU-owned model (i), a floor: the GPU busy union is 46.1 s/slice, so even a perfect overlap of the two cards' GPU
  work leaves 46.1 s plus the non-GPU terms. Deleting nothing else gives at most 77.5/46.1 = 1.68x = 179 tok/s.
  The two models bracket 179-192 tok/s (EST). Neither reaches 400: 400 tok/s at 120005 tokens is a 300.0 s wall,
  i.e. 20.5 s/slice.
  Both are ceilings, not forecasts: the 39.7 s stage contains the CPU pool and the expert reads, which a pipeline
  cannot shorten, only hide behind card1's work.

Handoff cost, arithmetic on MEASURED link facts. current_link_width 16 and current_link_speed 8.0 GT/s on both cards
(read today from /sys/class/drm/card2|card3/device/{current_link_width,current_link_speed}) = PCIe 3.0 x16, 15.75 GB/s
peak, 80-90% achievable, and the engine's own planner assumes h2d_gbps = 12.0
(journal/engine-optimisation-plan-2026-11-27.md:77-80). P2P = 1 (boot log:4), so the handoff is one
cudaMemcpyPeerAsync (:7174), not a host round trip.
  Carrier: chunk*R*H*4 = 8192*3*3072*4 = 301,989,888 B = 288.0 MiB per slice.
  At 12.0 GB/s: 25.2 ms. At 15.75 GB/s: 19.2 ms. Over 14.649 slices: 0.37 s / 0.28 s of the 1134.8 s turn.
  Independent cross-check: the strategy note computes the same 288 MiB at about 19 ms nominal x16 and already
  concludes the transfer "cannot explain tens of seconds" (:166). This lane agrees and adds the reason: what costs is
  the cudaStreamSynchronize that precedes the copy (:7172), which serialises card1 behind ALL of card0.
  A pipelined slice overlaps the transfer with compute, so its exposed cost is at most one handoff in steady state:
  0.03% of the turn. The transfer is not the constraint; the ordering is.

VRAM arithmetic. MEASURED headroom after load at b9: card2 930 MiB, card3 964 MiB (legs_table.csv hr2/hr3), and the
512 MiB post-load gate must stay live (window_summary.txt:79).
  Today: d_streams is Tmax*R*H floats = 8192*3*3072*4 = 288.0 MiB on each card (:5631).
  Option a-1, ring of 2 carriers per card: +288.0 MiB/card -> 642 / 676 MiB headroom. Fits the gate, but consumes 31%
  of card2's and 30% of card3's margin, and forbids the super-chunk carrier (section 12).
  Option a-2, one carrier plus a copy-completion fence: +0 MiB. Card1 must finish reading slice i's rows before card0
  overwrites them with slice i+1, so card1's read of row 0 gates card0's write of row 0 of the next slice. Overlap is
  preserved for all rows except the first few of each slice.
  Oracle question Q1: a-1 (+288 MiB/card, full overlap) or a-2 (+0 MiB, partial overlap)?

State safety, CODE FACT, and this is the part that decides feasibility, not PCIe:
  GDP is a recurrence over positions: the state lives in gdp_states, is cleared in reset_state, and advances with
  cur_pos_ += chunk (:7291). DSA KV append is ordered by pos_start (nc_kv_cache_append, :2741), and
  prefix_kv.on_trunk_write (:7118) marks a slice's rows before any KV is written.
  With a 20/20 split, card0's GDP layers (16 GDP, 4 DSA in blocks 0..19) are all upstream of card1's (16 GDP, 4 DSA
  in 20..39), so slice i's card1 work touches no state that slice i+1's card0 work touches. Cross-slice independence
  holds for a layer split.
  It does NOT hold for a token split (both cards on the same layers, different token ranges), because the GDP
  recurrence couples positions. Record: the layer split is the only legal pipeline axis on this model.

What a pipeline must own per stage, CODE FACT, all Impl-level singletons today:
  impl_->cpu_pool is one pool shared by both cards' layers (:6613).
  impl_->h_emb_stage (:5617) and impl_->h_streams_bridge (:5618) are single pinned buffers.
  impl_->stream_stats is one accumulator (:2436); gpu_buckets/peer_buckets/cpu_buckets are Impl members.
  The strategy note names the same list (:351): "Do not share the existing mutable CPU pool, host staging, stats,
  dequant scratch or promotion descriptors between concurrent owners without an ownership protocol."
  Already safe per card: GpuCtx g (stream, copy_stream, cublas handle, all d_* scratch, :5305 cublasCreate), and the
  per-layer promotion ring and events (:4045-4047), which are per MoeLayerWeights and never shared by a 20/20 split.

Effort: large. Two stage contexts, two carriers, handoff events, per-stage pool/staging/stats, poison handling across
two in-flight slices, and the checkpoint ordering. Estimated 400-600 changed lines in nc_engine.cu plus a load-time
allocation and a CLI flag, with no kernel change. That is an EST on scope, not a time.
Dependencies, in build order: (1) stage 0 of section 9 proving the serialisation, not the CPU pool, is the bound;
(2) the Q1 VRAM decision, because a second carrier and the super-chunk carrier compete; (3) whether a cross-card
pipeline is built as the super-chunk v2 extension (section 12) rather than beside it; (4) d1/d2 landed first, since
they shorten the stage that becomes the bound.
Exactness: same kernels, same per-token arithmetic, same order inside a layer; only the inter-card ordering of
different layers changes, and those layers touch disjoint state. Expected bit-identical to the serial path, testable
by running the pipeline with card1's stage idle (all 40 blocks on card0) and comparing logits against the serial arm
of the same boot.
  Determinism caveat to state up front: the CPU pool's reduction is a TLS partial-sum merge. Workers take work with
  an atomic counter (next_work_.fetch_add, engine/src/nemochonk/nc_cpu_mxfp4.cpp:783, :880, :911) and the merge adds
  per-thread partials in fixed thread order (:889-897), so the merge ORDER is fixed but WHICH groups landed in which
  thread partial is not. The CPU path is therefore not bit-reproducible across runs even before any pipeline change,
  so a byte-for-byte logits comparison is only meaningful against a same-boot serial arm; the rule 55 warm-sha gate
  is the acceptance test. The strategy note lists the same three concerns plus the DSA emit order as already
  non-deterministic (strategy note:478, :519; nemochonk_dsa_indexer_attention_gfx906_design_20261229.md:169), so a
  pipeline must not be blamed for a sha mismatch the baseline itself produces.
Protocol: stage 3 of section 9 (8k/16k A/B pair first, then 120k), with the one-card identity test as the gate and
current_link_width read under load in the same window (R3).
Risks: R1-R4, R7, R8 below. Expected gain: 1.68-1.80x, 179-192 tok/s (EST); the upper end needs the CPU term in
stage A to be hidden, which section 7 shows is the open question.

4. OPTION (b): SPLIT ONE LAYER'S EXPERTS ACROSS BOTH CARDS

Exact change as written: for a MoE block on card0, send a subset of its routed expert rows to card1 and add the
returned 768-wide latent sum on card0. The mechanism exists as the peer expert tier (PeerCtx with d_latent_in,
d_latent_accum and a latent ring; submit :3441-3548 with the result signalled by nc_peer_copy_and_signal at :3546,
join :4002). It is refused together with --gpus 2 (:6289, "Asymmetric --peer-device requires --gpus 1 and
peer_device != primary gpu_id") and refused with super-chunk (:5523).

Arithmetic, and why it is not an exact arm:
  An expert runs on card1 only if its weights are on card1. One expert blob is 3.1875 MiB (1632.0 MiB / 512 per MoE
  block from the GGUF headers; cross-checked against the boot line "experts=7.15 GiB (164/512 slots/MoE)":
  164 * 14 layers * 3.1875 MiB = 7.146 GiB). VRAM headroom is 930 / 964 MiB = 291 / 302 more expert blobs, i.e.
  +20.8 / +21.6 slots per MoE layer on top of 164 / 144, or 4.1% / 4.2% of the 512 experts.
  Intra-layer splitting does not create slots; it re-partitions existing ones, and both partitions must be able to
  see the expert when it is routed. With 164 and 144 of 512 resident and the rest streamed, the only experts that
  could be split are resident ones, whose work already runs on the owning card.
  The only real use of (b) is moving CPU-pool experts onto the other card's idle ALUs, and that is not exact: the CPU
  path accumulates channel positions modulo eight with its own horizontal sum and its own tanh, while the GPU path
  uses a different tree and tanhf (strategy note:236-238, :289-291). Under exact-math-only, (b) is out.
Dependencies: operator sign-off on a rounding change, plus a peer tier that coexists with --gpus 2 (refused,
:6289) and with super-chunk (refused, :5523).
Quality: rounding change, not exact (CPU pool vs GPU kernel reduction order).
Protocol: would be a stage-3-class arm (measurement protocol, section 9), gated on Q2. Risks: R6, R1.
Effort: medium. Verdict: no exact gain. Re-open only inside a signed-off CPU->GPU move, which is a separate lever.

5. OPTION (c): REBALANCE LAYERS AND EXPERT SLOTS

Three ways, in increasing exactness risk:
  c1. --split B exists today (nc_main.cpp:135 usage, :915 parse; auto value :5352). B = 18 gives card0 12 MoE blocks
      and card1 16, so TWO MoE layers leave card0 and two join card1 (14 -> 12 and 14 -> 16). Zero code.
      Arithmetic: two MoE layers of expert slots change hands, 2 * 164 * 3.1875 MiB = 1045.5 MiB EST, which is 112% of
      card2's 930 MiB margin, i.e. more than the entire post-load margin; the per-card pool is then re-derived from
      free VRAM after dense (:6489 slots_per_layer = avail_b / sum_eb), so neither the resulting residency nor the
      resulting headroom is predictable from the flag alone and the arm must be booted to know either.
      Because the serial loop makes the WALL the sum, moving layers between 20/20 and 18/22 changes the sum only if
      per-layer cost differs by card, which it does (CPU pool vs streamed). EST 5-9 s/slice, 1.07-1.14x, unmeasured.
  c2. --vram-experts-gb (nc_main.cpp:145 usage, :931 parse) caps avail_b per card (:6477-6479). Raising it on card3
      only takes slots away from card2's pool, which is the wrong direction on this data.
  c3. Make the host arena plan per card instead of card-then-layer greedy. That is a change at :2559-2592: call
      nc_plan_host_arena with a per-card budget. Small code, and it attacks the measured mechanism directly (3,549
      host-only and 1,640 VRAM copies front-loaded on card0; 5,152 streamed on card1).
      Exactness: moved experts change execution site (CPU pool <-> GPU staged), which is a rounding change (section 4).
      The exact sub-variant is to rebalance only WHICH experts are VRAM-promoted, which promote already does
      adaptively (:4045-4047) and needs no change. So c3 as a real rebalance needs operator sign-off; c3 as
      "rebalance the promotion set" is already in place and can only be tuned, not designed.

Expected gain for the whole of (c): equalising 14.0 and 33.1 s of card busy is worth at most 19.1 s/slice of busy
time, but the wall is the serial sum, so the gain is bounded by how much of card0's stage is CPU work that would move
into card1's GPU-bound stage. At the stage-model numbers, moving ~10 s from A to B makes A = 29.7 and B = 46.4, and
the serial sum is unchanged at 76.1 s. (c) alone therefore does not help the wall; it helps only in combination with
(a), where it balances the two pipeline stages. (c) is a companion to (a), not a stand-alone lever.
Quality: c1 is an operating-point change only (same kernels); c3 moves an expert's execution site and is therefore a
rounding change unless the moved set keeps its site.
Protocol: c1 is stage 1 of the measurement protocol (boot-only A/B, section 9); c3 would need a stage-1-style boot pair
after Q2. Risks: R6 (c3), R2, R5, R8.
Effort: c1 none (boot flag), c3 small (one loop in the loader).
Dependencies: c1 needs only a boot flag and a measured boot; c3 needs a loader change and the same sign-off as (b).

6. OPTION (d): OVERLAP HOST WORK WITH GPU

 d1. Split the router wait into two events. CODE FACT at 8c93e80d98: queue_moe_router issues on one stream the gate
     GEMM (:2960), the topk kernel (:2961), the latent down GEMM (:2963), the bf16->f32 latent (:2967), then three
     D2H copies and, in the chunk-major path, one ev_router (:2980) and one memset (:2984); the host blocks at :3031.
     The D2H set is ids (8192*10*4 = 320 KiB), wts (320 KiB) and the whole latent (8192*768*4 = 24 MiB): the latent
     is 24 MiB of 24.63 MiB = 97.5% of the copied bytes, and over 28 layers per slice that is 689.6 MiB of which
     672 MiB is latent (the strategy note's 672 MiB, confirmed).
     The super-chunk path already batches this once per super-chunk instead of once per sub-chunk
     (commit_moe_router_superchunk, :2989-3000, called at :7574), but it still copies ids, wts and the latent as one
     block behind one event. Its bucketing is also already deferred: the CPU buckets are filled from the S-wide
     routing set at :3354-3389 only after that one copy has landed.
     Change: record ev_route_ready after the topk, submit ids+wts, let the host bucket the work and start reads,
     record ev_latent_ready for the latent, and await the latter only where a CPU or peer group exists. Exact: the
     same bits move; only their timing changes. Gain: card1's 14 MoE layers have no CPU groups at all (their experts
     are streamed and run on GPU, :3307-3310 use_pcie_cold), so 14 * 24 MiB = 336 MiB of D2H per slice disappears,
     and card0's wait shortens by its own latent copy on layers whose CPU bucket is empty.
     Arithmetic: 24 MiB at 12 GB/s = 2.0 ms per layer; 14 layers = 28 ms/slice EST. The measurable value is the
     earlier start of bucketing and reads, not the bytes.
 d2. Do not block card1's dispatch on card0's router at all: card1's MoE dispatch needs only ids+wts, and its experts
     are staged from NVMe (same CODE FACT), so a per-card ev_route_ready lets card1's cold staging begin while card0's
     host still has not seen the latent. Exact.
 d3. Keep the CPU pool asynchronous. In the chunk-major path the pool is started asynchronously (:3573
     start_groups_async) before the GPU experts are joined (:4016 wait_groups_async), so CPU and GPU already overlap
     per layer. The COMMITTED super-chunk gives that up: it runs the pool synchronously once per sub-chunk window
     (:3799-3806, with the code's own comment at :3799-3801 stating the gap, and
     journal/nemochonk_superchunk_implementation_20261229.md:111-113 recording it as a known deviation). That is a
     super-chunk regression to watch and to reverse in any v2, not a property of the engine.
 d4. CUDA graphs are not a prefill lever: :7242 gates the segment graph to chunk <= 6, and a prefill graph would need
     fixed addresses across dynamic file reads and dispatch (strategy note:355). Even 4096 launches at 10 us is
     40.96 ms/slice, which is 0.053% of a 76.85 s slice. Rev 3 said 41 ms and 0.6%; the share was off by 11x and the
     ms figure was a rounding, not a measurement. Negligible either way. Deprioritise; measure queue gaps first.
 d5. Honest negative on the 28 ev_router waits: pre_dispatch (:7194-7237) queues the router (:7201), the mixer
     (:7208-7214), the attention wide write (:7216) and the shared FFN (:7237) all BEFORE the host waits at :3031, so
     the GPU is working during the wait. The stall is only what the GPU still owes beyond that work, and arithmetic
     cannot bound it. The strategy note warns the same (:421):
     "router_sync_ms includes GPU work preceding ev_router, not necessarily GPU idle".

Dependencies: none external. d1/d2 are inside nc_engine.cu only. d3 is now a property of committed code and must be
settled before super-chunk is relied on for a CPU-bound arm.
Expected gain of (d): EST 1-3 s/slice, 1.01-1.04x. Small, exact, cheap, and it should land before (a), because it
shortens the card0 stage that (a) makes the bound.
Quality: d1, d2 and d3 are all exact (same kernels, same bits, different timing). d4 none.
Protocol: d1+d2 are stage 2 of the measurement protocol (one boot, identity test on logits and greedy tokens);
d3 is a stage-0/d3 arm inside super-chunk at S=8192. Risks: R1 (shared stats and pool), R8.

7. EXPECTED GAINS AGAINST THE NAMED GAPS

| option | mechanism | MEASURED basis | EST result at 120k | exact? | effort |
|---|---|---|---|---|---|
| a ring-2 | slice-level pipeline, 2 carriers/card | A 39.7 / B 36.4 s stage model; 46.1 s GPU union | 179-192 tok/s, 1.68-1.80x | yes | large |
| a fence | same, one carrier, fenced | same, overlap minus the first rows | ~same | yes | large |
| b | intra-layer expert split | 930/964 MiB = +291/+302 blobs = +20.8/+21.6 slots per MoE layer | none exact | no (needs CPU->GPU move) | medium |
| c1 | --split 18/22 boot | 20/20 today, 1045.5 MiB EST shift (2 MoE layers), 112% of card2's margin | alone ~1.00x on the wall; as (a)'s balance 1.05-1.15x | yes (operating point) | none |
| c3 | per-card host arena plan | 3,549 + 1,640 vs 5,152 streamed decomposition | only with (a) | no for site moves | small code |
| d1+d2 | split router events, drop card1's latent D2H | 24 MiB/layer, 97.5% of the copy | 1.01-1.04x | yes | small |
| d3 | restore CPU async in super-chunk | :3573/:4016 vs :3799-3806 | avoids a committed regression | yes | small |

Against the 19 s/slice card2 gap named in the brief: card2's entire GPU busy time is 14.0 s/slice, so "19 s" cannot be
recovered as card2 work. It is an artefact of comparing two percentages, (42.7 - 18.1)% x 77.5 s. The recoverable
quantity is the serialisation of card0's 39.7 s stage against card1's 36.4 s stage, worth at most 36.4 s/slice, i.e.
the whole of stage B.
Against the 31.4 s/slice neither-busy: at most 31.4 s if every GPU-idle second were filled with useful work, but 6.3
of the 7 available CPUs are already busy in the samples where neither card works, so most of it is CPU service, not
slack. A pipeline does not create CPU capacity; it only stops CPU work from being serialised behind card1's GPU work.
Third unmovable term, stated so it is not double-counted: the read is 243.6 GiB over 14.649 slices = 16.6 GiB/slice,
which at the measured 2,098 MiB/s drive rate is 8.1 s/slice, 10.5% of the wall
(journal/nemochonk_parallel_expert_io_prefetch_design_20261229.md:233, :240). A pipeline can hide those 8.1 s behind
card1's GPU work but cannot shrink them; only the read track can.

Ceiling statement: 400 tok/s needs 20.5 s/slice from 77.5 s, a 3.75x. Options (a)+(c)+(d) are worth 1.7-2.0x
combined at best, i.e. 180-210 tok/s. The remainder must come from the compute track (MoE grouped kernels, dense
GEMMs, indexer). This matches the strategy note (:12, :409: a two-stage pipeline is plausible for 150, needs 25-35%
stage service reduction plus overlap for 250, and a halving of both stages plus overlap for 400) and it qualifies the
CT ranking, which places a scheduling lever at rank 1 on measured idle share alone: the idle share is large, but most
of it is CPU service, which a pipeline cannot remove.

8. VRAM AND HOST BUDGET, ALL OPTIONS

MEASURED floors: card2 15,438 / 16,368 MiB -> 930 MiB free; card3 15,404 -> 964 MiB (legs_table vram2/vram3,
hr2/hr3). Host: 20.00 GiB cap, arena 16.15 GiB, host-only 3,549 resident (11.05 GiB), VRAM copies 1,640 (5.10 GiB),
streamed 6,475 (20.16 GiB), total 20.00/20.00 GiB (boot log:8). MemAvailable min 12,269 MiB, engine VmHWM 20.77 GiB,
engine swap 0 (legs_table).

| option | VRAM delta per card | host delta | inside the 512 MiB gate |
|---|---|---|---|
| a ring-2 | +288.0 MiB | 0 | yes, 642/676 MiB left |
| a fence | 0 | 0 | yes |
| b | needs a second expert pool | 0 | no (+291 blobs = +20.8 slots/MoE, 4.1% of 512) |
| c1 --split 18 | 1045.5 MiB EST of slots change hands (2 MoE layers) | 0 | NO on the raw figure: 1045.5 MiB exceeds the 930/964 MiB margin, so the booted pool must re-derive smaller; must be measured |
| c3 | 0 | arena split changes, total constant | yes |
| d1/d2 | 0 | 0 | yes |

Hard dependency: (a) and the super-chunk carrier cannot both be held at ctx 262144 on 16 GiB cards unless the carrier
is shared (a-2) or residency is cut. A super-chunk carrier at S=8192 is 498.9 MiB/card (8192 * 63,856 B/token;
nc_engine.cu:68-83, :5630-5631, printed at :5786-5789), and one pipelined carrier is the existing d_streams width,
288.0 MiB/card (:5631), so super-chunk plus one pipelined carrier is 786.9 MiB/card against 930/964 MiB of headroom.
That leaves 143.1 / 177.1 MiB, i.e. 15% / 18% of the two margins, far under the 512 MiB post-load gate, so the mutual
exclusion stands on its own arithmetic. (Rev 3 printed 997.8 MiB by double-counting the super-chunk carrier, since
997.8 = 2 x 498.9; the sum is wrong but the conclusion it supported is unchanged.)
Record this as a build-order constraint, not a detail.

9. MEASUREMENT PROTOCOL

The regime is the standing one and is not changed here (rules 45/46): ctx 262144, BF16 KV, chunk 8192, promote 3,
reserve 1.0, scope 22G, --host-experts-gb 22, cpu-threads 7, the fixed prompt set of the W1 window (8192 / 16384 /
32768 / 120005 tokens, run stamp to force cached=0). Same-boot pairs, residency pinned with --vram-experts-gb and
--host-experts-gb, rule 55 warm sha first.

Stage 0, the frozen gate: one A1 boot (STRATA_NC_STREAM_STATS=1) at chunk 8192 on 8k and 120k, plus the existing
sampler out/nemochonk_window_20261229_nemochonk_prefill_profile/run_gpu_sampler.py. If engine user CPU again sits near
6.3 of 7 CPUs in the both-cards-zero samples, (a) is a CPU-capacity question and must be paired with a CPU arm; if the
CPU is slack in those samples, (a) is a scheduling question and stands alone.
Stage 1: c1 boot-only A/B, --split 20 (control) vs 18, at 8k and 16k, then 120k on the winner. One boot per arm.
Stage 2: d1+d2 as an A/B in one boot. They are kernel-free, and the acceptance test is identical logits and greedy
tokens against the control in the same boot.
Stage 3: (a) only if stage 0 shows the serialisation is the bound and stages 1-2 delivered. Identity test first: the
pipeline with card1's stage idle (all 40 blocks on card0) must match the serial arm; then the ring or fence arm at
8k, 16k and 120k.

The one field that decides each arm, so a run does not become a fishing trip:

| arm | decisive field | pass condition |
|---|---|---|
| stage 0 gate | router_sync_ms + cpu_join_ms + gpu_sync_ms per forward against a 77.5 s slice; user CPU% in both-zero samples | the sum must be a material fraction of 77.5 s, or the arms below aim at the wrong term |
| c1 --split 18 | card2 and card3 busy seconds per slice, and the slice wall | the wall must fall while both cards' busy SUM stays near today's 47.1 s |
| d1+d2 | identical logits and greedy tokens; h2d_copy_ms | byte-identical output and a lower h2d_copy_ms |
| a identity | logits of the one-card pipeline against the serial control | byte-identical, same boot |
| a ring/fence | per-slice wall and card overlap (both>50% should rise well above 1.3%) | slice wall near max(A,B) = 39.7 s, not the 76.1 s sum |

Every leg records pp tok/s, slice wall (1134.8 / 14.649 = 77.5 s today), per-card busy shares and union-busy from the
sampler, both->50%, VRAM headroom per card, MemAvailable min, engine VmHWM, swap, card2 kernel lines 104, 0 resets,
and the reply sha for rule 55. No arm is accepted on tok/s alone.

10. RISKS

R1 Two stages on one Impl share singletons: cpu_pool (:6613), h_emb_stage (:5617), h_streams_bridge (:5618),
   stream_stats (:2436) and the bucket vectors. A pipeline without per-stage ownership races or corrupts stats; this
   is the largest single piece of work in (a).
R2 The CPU pool is 7 threads on a 16-CPU box shared with the engine, the HTTP server and the runtime (cpuset
   0-2,4-7, per the launcher's own default, journal/start_dflash2_probe_window_20261227.sh:37). Two overlapping stages
   do not add CPU capacity. The strategy note's ceiling (~270 CPU-seconds per slice charged today, 143.36 available at
   400 tok/s, :223) applies to (a) unchanged.
R3 P2P is PCIe 3.0 x16 with a documented downtrain history: journal/serving-tg-reeval-split-retest-2026-11-11.md:3536
   records 8.0 GT/s x4 and x1 at idle, with retraining under load an open question there. A pipeline doubles the
   handoffs; at x4 the 25 ms handoff becomes ~100 ms and at x1 ~400 ms. Read current_link_width under load in the same
   window, never at idle.
R4 Poison and checkpoints: a failure leaves KV rows written. The chunk path poisons with one position
   (forward_poisoned / forward_poison_pos, :7270-7271). A pipeline must poison at the earliest base position of any
   in-flight slice on either card. active_tokens_ (:7349) and prefix_kv.on_trunk_write (:7118) are slice-ordered, and
   slice i+1's rows must not be marked before slice i commits.
R5 Promote/LRU order is per layer (:4045-4047), so a 20/20 split never shares one; keep that invariant if the split
   value moves.
R6 Any residency change (b, c3) changes an expert's execution site and therefore rounding; without operator sign-off
   those arms are out.
R7 (a) and the super-chunk carrier are mutually exclusive on VRAM at ctx 262144 (section 8).
R8 The busy shares are means over 2272 samples on a 77.5 s slice with a 0.5 s sampler, and gpu_busy_percent is
   effectively on/off here, so it is a busy indicator, not a utilisation integral. A claim needs a re-measure, not a
   mean. The 1.14 s mean card2 run is at the sampler's own resolution.

11. OPEN QUESTIONS FOR ORACLE

Q1 For (a): ring-of-2 carriers (+288 MiB/card, full overlap) or one carrier with a copy-completion fence (+0 MiB,
   partial overlap)? The gate cannot have both this and the super-chunk carrier.
Q2 Is a CPU expert allowed to move to a GPU stage at all (a rounding change), or is the CPU pool a fixed execution
   site? This decides whether (b) and c3 are dead or merely deferred.
Q3 May the 7-thread cpu_pool be split into per-stage pools (e.g. 4+3), or must it stay one object? The strategy note
   describes it as six workers plus an async coordinator, with the coordinator executing worker 0 during run_groups
   (strategy note:246, sources CPU:611-623, 687-760, 1063-1101; strategy note:503 repeats CPU:618-622).
Q4 Is --split 18 an acceptable first experiment, given it changes which experts are VRAM-resident and therefore
   possible rounding? If not, (c) reduces to tuning the promote threshold, which is exact.
Q5 Priority: overlap is worth 1.7-2.0x at best while the kernel levers carry 2-4x. Keep (a) behind the compute track,
   or run it in parallel because it is the only lever that touches the CPU-serialisation term?
Q6 Super-chunk already committed: does its CPU-pool regression (:3799-3806) get fixed inside super-chunk (d3), or is
   the pipeline expected to bring back the async overlap in v2?

12. SUPER-CHUNK AS COMMITTED: WHAT IT ALLOWS, AND WHAT A V2 CROSS-CARD EXTENSION WOULD BE

The relevant commit is 8c93e80d98 "[Engine] layer-major super-chunk prefill with A1 stream stats (S=0 default off)".
Two facts about scope: S = 0 is off, so the flag changes nothing unless asked; and the W1 binary that produced the
106.6 tok/s anchor (b9) predates both this commit and A1 (it prints no super-chunk line and no stream-stats line, and
the strategy note records A1 as "committed, not present in the W1 binary" at :413). So the W1 numbers are the plain
chunk path, and every super-chunk statement below is a statement about code that has not yet been measured at 120k
in the W1 window at all.
Restrictions in the shipped code, CODE FACT:
  --peer-device / --peer-auto refused (:5523): the asymmetric peer expert tier "has no layer-major form".
  --elastic (:5518), --mtp (:5528), --lookup (:5532), --dflash2-draft-probe (:5537), tap capture (:5541) and
  --dump-taps (:5546) refused.
  K-quant MoE with S > chunk refused (:5554-5566), because the K-quant latent images stay chunk*K wide.
  S must be a whole multiple of the resolved chunk (:5511-5515), and S <= chunk*K (:5568-5572).
  The CPU pool stays Tmax-sized and runs synchronously once per sub-chunk window (:3799-3806), which loses the
  chunk path's async CPU/GPU overlap (:3573 vs :4016).
  The S-wide carrier is 63,856 B/token per card (:68-83), i.e. 498.9 MiB at S=8192, printed at boot (:5786-5789).
The design's own statement of the limit, quoted: "the idle card: the two cards still run 0..19 then 20..39
sequentially (:6462). Cross-card pipelining of super-chunk i+1 on card 0 against card i on card 1 is the natural next
step - Qwen does it on a layer split (src/prefill/prefill.cpp:8883-8908) - and Oracle has deferred it out of v1"
(journal/nemochonk_layer_major_superchunk_prefill_design_20261229.md:660-666, section 9).
Confirmed in the shipped code: the super-chunk forward has the same serial per-card loop (:7465-7498), the same
blocking sync-then-copy handoff (:7476-7481), and only reaches the final norm after both cards (:7594-7599).

The Qwen precedent, CODE FACT: src/prefill/prefill.cpp:8883-8908 (LayerBuf write :3545, read :3582, handoff
:8891-8908) runs the next stage on a std::async thread after draining its own stream AND copy stream, handing the
residual rows over through a host-side ring (lb.R_host, cudaMemcpyAsync D2H at :8873) that the next stage reads from a
thread. That is a two-stage layer-split pipeline with its carrier in pinned host memory, i.e. an IPC ring, not P2P.
  Carrier sizes, arithmetic: Qwen D = N*HC = 2560*4 = 10,240 f32/token = 40,960 B/token
  (src/prefill/prefill.cpp:223). This model R*H = 3*3072 = 9,216 f32/token = 36,864 B/token, i.e. 0.90x of Qwen's, so
  the two carriers are the same order. The difference is the route, not the width: Qwen's host ring pays D2H + H2D
  through the host, while this model can pay one cudaMemcpyPeerAsync (:7174, P2P=1). Mechanism to copy from Qwen: the
  std::async stage thread and the wait on both streams before handing off. Mechanism to change: the ring moves from
  host to device, so the 288 MiB/slice never enters pinned host memory and never touches the 20 GiB host budget.

What the super-chunk v2 extension would be, concretely:
  (i)  keep the S-wide carrier per card and give each card a stage owner. The super-chunk is the natural pipeline unit:
       a visit is one contiguous pass over all layers of that card and its expert reads are front-loaded, one
       read_expert_blob per expert per visit (:3733).
  (ii) hand off S rows per stage instead of a slice. Carrier bytes are tokens * R * H * 4: 288.0 MiB at S=8192
       (25.2 ms at 12 GB/s), 576.0 MiB at S=16384 (50.3 ms). Doubling S halves the handoff COUNT but not the bytes, and
       the exposed cost per handoff stays tens of ms against a 77.5 s slice.
  (iii) the CPU pool must return to asynchronous per-window execution, or the pipeline inherits the committed
       regression (:3799-3806) and gains nothing on the CPU side.
  (iv) S-wide host staging (h_emb_stage :5617, h_streams_bridge :5618) is Tmax-sized. One per stage is pinned host
       memory charged to the 20 GiB budget. The S-wide routing set is 3,952 B/token
       (SC:445-456, :728-731): 30.9 MiB at S=8192, i.e. no delta over a Tmax=8192 allocation, and 61.8 MiB at
       S=16384. Charging it twice adds 30.9 MiB of the 20 GiB host budget, which is affordable. The host bridge is the
       expensive one: :5618 already allocates Tmax*R*H*4 = 288.0 MiB of pinned host, and a per-stage copy is a second
       288.0 MiB unless the handoff stays on P2P.
  (v)  the peer tier must stay refused while both cards are stage owners: a peer expert tier and a layer-split
       pipeline both want card1's VRAM.

13. CITATIONS CHECKED

All at 8c93e80d98, engine/src/nemochonk/nc_engine.cu unless stated (unchanged at repo HEAD 5d267d616c).
Carrier and refusals: :65-83 nc_superchunk_row_bytes / nc_superchunk_bytes, :5511-5515 multiple-of-chunk,
:5518 elastic, :5523 peer, :5528 mtp, :5532 lookup, :5537 draft probe, :5541 tap capture, :5546 dump-taps,
:5554-5566 K-quant, :5568-5572 S <= chunk*K, :5630-5631 sT and d_streams allocation, :5786-5789 boot print.
Router: :2960 gate GEMM, :2961 topk, :2963 latent down GEMM, :2967 bf16->f32, :2970-2977 three D2H copies,
:2980 ev_router record, :2984 memset, :2989-3000 commit_moe_router_superchunk, :3031 ev_router wait,
:3032 router_sync_ms.
Experts and residency: :2559 host_budget.remaining(), :2560 nc_plan_host_arena, :2592 host_budget.absorb,
:3307-3310 use_pcie_cold, :3733 read_expert_blob (super-chunk visit), :4045-4047 promote candidates,
:6289 peer requires one GPU, :6421 nc_host_cpu_pool_bytes, :6489 slots_per_layer, :6613 cpu_pool.
Card loop and handoff: :7118 on_trunk_write, :7144 embed_to_wide, :7163-7181 chunk per-card loop, sync at :7172 and
:7177, peer copy :7174, blocks :7184-7186, :7194-7237 pre_dispatch (router :7201, mixer :7208-7214, shared FFN
:7237), :7242 graph gate, :7266-7269 dispatch/finish, :7270-7271 poison, :7277 routed write, :7291 cur_pos_,
:7296 final norm, :7349 active_tokens_.
Super-chunk forward: :7401 entry, :7447 embed per sub-chunk, :7465-7498 per-card loop and sub-chunk handoff,
:7500-7502 blocks, :7568 queue_moe_shared, :7574 commit_moe_router_superchunk, :7578-7583 dispatch/finish,
:7594-7599 final norm on the last sub-chunk.
CPU pool: :3573 start_groups_async, :3799-3806 synchronous super-chunk windows, :3811 cpu_ring_ev sync,
:3818-3820 run_groups and cpu_join_ms, :4016 wait_groups_async, :4023 run_groups.
Other files: nc_main.cpp:135 --split usage, :138 --superchunk usage, :915 --split parse, :918-929 --superchunk parse,
:931 --vram-experts-gb parse. nc_cpu_mxfp4.cpp:783, :880, :911 next_work_ atomic, :889-897 TLS merge order.
GGUF metadata and per-block byte sums read today with tools/gguf_reader.py from
/mnt/srcds/ai/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL (block_count 40, expert_count 512, expert_used_count 10,
moe_latent_size 768, expert_ffn 4096, DSA at 3,7,12,17,22,27,32,36).
Link facts read today: /sys/class/drm/card2|card3/device/current_link_width = 16, current_link_speed = 8.0 GT/s;
/sys/class/kfd/kfd/topology nodes 1 and 2 simd_count 240 each.
MEASURED sources: legs_table.csv row l9a_120k (pp, wall, read, rchar, vram2/vram3, hr2/hr3, hwm, swap),
l9a_120k_gpu.csv (every per-card figure and run statistic in section 1 is computed here from that file),
b9_120k_engine.log:4-8, window_summary.txt:55-56 and :79,
out/nemochonk_window_20261229_nemochonk_prefill_profile/window_summary.txt.
Prior notes used: journal/nemochonk_prefill_compute_track_design_20261229.md (CT),
journal/nemochonk_layer_major_superchunk_prefill_design_20261229.md rev 4 (SC),
journal/nemochonk_gfx906_prefill_kernel_strategy_astra_20261229.md (strategy note),
journal/nemochonk_superchunk_implementation_20261229.md (SI),
journal/nemochonk_stream_stats_instrumentation_20261229.md (A1),
journal/nemochonk_parallel_expert_io_prefetch_design_20261229.md (read share),
journal/engine-optimisation-plan-2026-11-27.md:77-80 (PCIe 3.0 x16, h2d_gbps 12.0).

14. NOT DONE

Nothing built, booted, profiled or measured by this lane. No engine edit, no staging, no commit, no GPU contact, prod
8009 untouched, no other lane contacted. The per-card shares and run statistics in section 1 are arithmetic on an
existing CSV (measured data, new grouping). The GGUF per-block sums are header arithmetic. The A/B stage split in
section 2(ii) is quoted from the strategy note, not re-derived here. Every gain in sections 3-7 is EST until a window
runs it.
Provenance for the pin, so nothing above is read against the wrong tree: 8c93e80d98 committed the super-chunk work
while rev 2 of this note was being written, and repo HEAD then advanced to 5d267d616c, which is docs-only and touches
no engine file. All code line numbers are re-verified at 8c93e80d98 and remain valid at 5d267d616c. Any earlier
reading of this note that said "uncommitted", and any rev 3 figure of 522.8 MiB, 0.6% or 997.8 MiB, is superseded.
