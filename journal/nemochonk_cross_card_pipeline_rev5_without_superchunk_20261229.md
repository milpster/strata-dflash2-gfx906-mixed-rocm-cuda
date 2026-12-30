NemoChonk cross-card pipeline, rev 5: re-derived WITHOUT the super-chunk, against the W2 measurements
2026-12-29. Read-only design lane. No engine edit, no build, no boot, no GPU, no staging, no commit, prod 8009 and
8010 not touched, no other lane contacted. The only file this lane writes is this one.
Repo /mnt/srcds/land-nemochonk/merge, branch nemochonk-merge, HEAD 066c703b8ff5016e17008549e9c0a3aede3acf12.
Engine pinned at 8c93e80d98; git diff 066c703b8f -- engine/src/nemochonk/nc_engine.cu is EMPTY, so every
nc_engine.cu line number below is valid at both.
Supersedes rev 4 (journal/nemochonk_cross_card_pipeline_design_20261229.md, 524 lines) sections 3, 7, 8, 9, 10, 11.
Stands unchanged from rev 4: section 1 (baseline), 2 (three descriptions of the wall), 4 (option b, intra-layer
expert split - still out on exactness), 5 (option c, rebalance - still a companion only), 6 (option d, host overlap).
Every number is MEASURED (source named), CODE FACT (file:line), or arithmetic labelled EST.

0. WHY THIS REVISION EXISTS, AND WHAT IT CHANGES

Two things happened after rev 4.
W2 REJECTED THE SUPER-CHUNK. MEASURED (out/nemochonk_window_20261229_nemochonk_superchunk_stream_stats_and_rocblas_table_w2/
window_summary.txt section 1, legs_table.csv): S=0 is the fastest config at every prompt size measured. 16k prompt:
S=0 103.94 tok/s, S=8192 90.79, S=16384 93.72. 8k prompt: S=0 87.87, S=8192 81.35. No S value wins, and S=16384
additionally costs 308 expert slots (4004/14336 vs 4312/14336). So every super-chunk construct in rev 4 is gone:
no S-wide carrier, no layer-major visit as the pipeline unit, no refusal-list interplay, and the "super-chunk v2
extension" of rev 4 section 12 is dead. The pipeline, if built, is a chunk-path change.
W2 PRODUCED THE DECOMPOSITION REV 4 SAID WAS MISSING. Rev 4 section 2 froze the gate: "how much of the 39.7 s stage
is router stall, CPU pool, reads or handoff is UNMEASURED... No arm below may be chosen before one A1 run at chunk
8192 exists." That run now exists, at 8k and 16k, S=0, on the post-super-chunk binary.

The consequence is that rev 4's headline number is WITHDRAWN. Rev 4 forecast 1.68-1.80x (179-192 tok/s) from
max(A,B) of a 39.7 / 36.4 s two-stage model. The measured decomposition shows 70.0 percent of the wall is host
service that no amount of GPU overlap can remove, which caps ANY non-reducing overlap scheme at 1.42-1.44x, and a
realistic estimate at 1.14-1.28x. Rev 4's number was not an arithmetic error; it was the right arithmetic on a
stage model whose two stages are not independent (section 3).

1. THE MEASURED DECOMPOSITION THAT REPLACES THE STAGE MODEL

Source, MEASURED: lw2b_16k_stream_stats.txt, kind=PREFILL line (one request, 16419 prefill tokens, 3 forward calls,
A1 on, chunk 8192, S=0). Second source: lw2a_8k_stream_stats.txt, same shape, 8227 tokens. Both are the SAME boot
b2_s0 the legs_table row lw2b_16k reports 103.94 pp tok/s for.

The A1 counters are a near-exact PARTITION of the wall, not six overlapping samples. The host thread does one thing
at a time, so each counter is a disjoint host-blocking interval:
  exclusive set = router_sync_ms + cold_read_ms + h2d_copy_ms + gpu_sync_ms + cpu_join_ms + promo_ms
  (active_read_ms is NOT in the set: it is cold_read_ms + promo_read_ms, and promo_read_ms is the read part inside
  promo_ms. Counting both double-charges the promotion reads. Arithmetically, nc_engine.cu:2443.)
Coverage: 16k 156,597.7 ms of 156,940.2 ms = 99.78 percent. 8k 92,033.3 ms of 92,310.0 ms = 99.70 percent.
That is the finding that makes the rest of this note computable: the 77.5 s slice that rev 4 could only describe with
busy shares now has a closed budget, and nothing material is hidden.

| term | 16k ms | 16k share | 8k ms | 8k share |
|---|---|---|---|---|
| cpu_join_ms (CPU pool service) | 64,252.5 | 40.94% | 41,032.0 | 44.44% |
| gpu_sync_ms (waiting on device work) | 46,126.2 | 29.39% | 22,438.7 | 24.31% |
| cold_read_ms (NVMe pread, host) | 37,154.3 | 23.67% | 23,216.1 | 25.15% |
| router_sync_ms (D2H dependency) | 8,502.7 | 5.42% | 4,745.9 | 5.14% |
| promo_ms (promotion, incl. its read) | 459.8 | 0.29% | 535.9 | 0.58% |
| h2d_copy_ms (host submission) | 102.2 | 0.07% | 64.8 | 0.07% |
| exclusive sum | 156,597.7 | 99.78% | 92,033.3 | 99.70% |
| wall_ms (A1) | 156,940.2 | 100% | 92,310.0 | 100% |
| active_read_ms (= cold + promo_read) | 37,602.9 | 23.96% | 23,740.0 | 25.72% |

Collapse it to the three classes that matter here:
  H = host service = cpu_join + cold_read + router_sync. This is work done ON THE HOST. Overlap cannot remove it.
      16k 109,909.5 ms = 70.03 percent of the wall. 8k 68,993.9 ms = 74.74 percent.
  W = device wait = gpu_sync. The only term any overlap scheme can convert into something else. 16k 29.39 percent.
  T = transfer/handoff = h2d + promo. 0.36 percent. Negligible, as rev 4 already concluded.
The floor FALLS with depth (74.7 percent at 8k, 70.0 percent at 16k) because per-request overhead is fixed. The
pipeline's prize therefore grows with prompt length, which is the opposite of what a startup-cost argument suggests
and is good for the 120k target.

CODE FACT, what each counter is, so the classes are not just names:
  cpu_join_ms is stamped around wait_groups_async (:4016-4017, the chunk path's async pool) and around the
  synchronous run_groups of a super-chunk window (:3820). In the chunk path the pool is already asynchronous:
  start_groups_async at :3573, wait at :4016. So cpu_join is pure pool service time showing through, not a missed
  overlap opportunity on the GPU side.
  gpu_sync_ms is stamped at NINE sites in total: :3198, :3205, :3454, :3461, :3566, :3719, :3812, :3918, :4003.
  They split by path, and getting this right matters because the counters below are S=0 numbers (chunk path):
    chunk path (:3911-3936, inside finish_moe_routed :3846): :3918 the cold-buffer fence,
      :4003 the peer done_ev wait.
    super-chunk path (:3703-3773, inside finish_moe_routed_superchunk :3635): :3719 the cold-buffer fence,
      :3812 the CPU-ring fence.
    shared, either path: :3198 and :3205 the pending group H2D fences, :3454 and :3461 the peer ring fences,
      :3566 the CPU-ring fence on the pre-dispatch side.
  The dominant site for the MEASURED S=0 chunk-path numbers is therefore :3918,
  cudaEventSynchronize(g.ev_cold_compute[buf]), awaited at the top of one staging batch before the SAME buffer is
  rewritten by the next read_expert_blob at :3935-3936. Rev 5's first draft cited the super-chunk twin (:3719/:3733-3734);
  the mechanism is identical but those lines are NOT the ones that produced these figures. It is a staging-buffer
  dependency, not a scheduling accident.
  cold_read_ms is stamped at two sites, one per path: :3936 in the chunk path and :3734 in the super-chunk path. The
  S=0 figures come from :3936: a pread from the GGUF into the pinned staging block.
  router_sync_ms is the single cudaEventSynchronize(g.ev_router) at :3031, which covers ids+wts+latent D2H issued at
  :2970-2980. The host cannot build the dispatch plan without it; this is a true data dependency.
  active_read_MiBps 928.4 on the 16k leg is the engine's own effective read rate while it is reading. Arithmetic
  against the read track's 2,098 MiB/s whole-drive figure (journal/nemochonk_parallel_expert_io_prefetch_design_20261229.md:231-240,
  where the same 120k leg is worked out as 16.63 GiB per chunk at 8.1 s): this leg moves 36,605,263,872 B = 34.09 GiB
  in 37.60 s of active read, i.e. 928 MiB/s effective. At 2,098 MiB/s the same bytes take 16.6 s. So EST 21.0 s of the
  16k request's read time (13.4 percent of the wall) is not drive-rate-bound but queue- and latency-bound - the drive
  has headroom the engine is not using. That is a third lever (more read concurrency) and it also means the pipeline's
  cold_read term is partly hideable AND partly shrinkable, so this note treats cold_read as an upper bound on what
  must be hidden, not a floor. Access patterns differ between the two measurements, so the 21.0 s is EST.

Card busy from the same leg's sampler, MEASURED (lw2b_16k_gpu.csv, 326 samples at 0.5 s, THR-50 base: a card counts
as busy when gpu_busy_percent reads above 50, so "neither" means neither card above 50, not both at exactly zero;
counted here): card2 17.2 percent, card3 44.2 percent, both 0.9 percent, neither 39.6 percent, union 60.4 percent.
BASIS NOTE, because two idle definitions exist and they are not interchangeable: this note uses THR-50 throughout for
busy shares, and the 120k user-CPU figure in section 12 is quoted on BOTH bases (37.19 percent on THR-50, 37.19's
stricter sibling 39.28 percent on the strict c2_busy == 0 AND c3_busy == 0 base). An earlier draft mixed them.
Rev 4 section 1 counted the 120k leg the same way (card2 18.1, card3 42.7, union 59.5); the two agree, so the leg is
representative. Consistency check between the two views, and it holds: 39.6 percent neither-busy is smaller than the
70.03 percent host class, i.e. roughly 30 points of host service happen while a card is also busy, which is the
existing per-layer async overlap doing its job.

2. QUESTION 1: IS THE CROSS-CARD OVERLAP STILL WORTH 1.68-1.80x?

No. The ceiling with the super-chunk removed and the CPU term measured is 1.42-1.44x, and the realistic estimate is
1.14-1.28x.

2.1 The general ceiling, independent of which overlap scheme is chosen
Any scheme that reorders work without reducing it obeys wall >= H, because H is time the host must spend and there is
one host. Measured H is 70.03 percent (16k) and 74.74 percent (8k).
  16k request level: 16421 tokens / 109.91 s = 149.4 tok/s = 1.44x over the measured 103.94.
  16k prefill segment: 16419 / 109.91 s = 149.4 tok/s (same; the gap is the 2-token tail).
  120k, if the 16k shares hold: 0.7003 * 1134.8 s = 794.7 s -> 151.0 tok/s = 1.42x over the measured 106.6.
  Cross-check by the other route: removing gpu_sync alone gives 16421 / (156.94 - 46.13) = 148.2 tok/s, which
  agrees with 149.4 to 1 percent because H and W partition the wall.
  So: ceiling 149-151 tok/s, i.e. 1.42-1.44x. This is not specific to a cross-card pipeline; it is the bound on the
  whole "remove the idle wall by reordering" family, and it is why 400 tok/s was never reachable from here (rev 4
  already said so; the ceiling is now measured rather than argued).
The sanity check that the 16k shares transfer to 120k: per-slice wall at 16k is 156.94 / 2.0043 slices = 78.29 s,
against the measured 120k slice wall of 1134.8 / 14.649 = 77.47 s. They agree to 1.1 percent, so the decomposition
should carry. It must still be measured at 120k (section 10, stage 0).

2.2 What a two-stage pipeline can actually reach
Steady state, one dispatch thread, two stage owners, layer split 20/20 unchanged:
  host service per slice is unchanged: H_slice = 109,909.5 ms / 2.0043 slices = 54.84 s (16k)
  device work per slice: card2 13.5 s, card3 34.6 s from the sampler above (17.2 and 44.2 percent of 78.29 s);
  overlapped they collapse toward 34.6 s, which is 20.2 s below H_slice, so the GPU term stops being binding.
  wall_slice -> H_slice + epsilon, where epsilon is the residual device dependency that cannot be hidden.
epsilon is the one number this note cannot measure. Its size is bounded by the staging protocol, CODE FACT: there are
TWO cold staging buffers per card (GpuCtx::COLD_STAGE_BUFS = 2 at nc_engine.cu:604; cslots =
min(max(32 MiB / max_eb_total, K), 32) = 10 at :6133-6135; allocation :6144-6155). Each side is 71.25 MiB, NOT
63.75 MiB: 2 x 10 x 3.1875 = 63.75 MiB of expert blobs plus 2 x (max_tk*40 B + 2*max_tk*4 B) = 7.5 MiB of
group/token/weight tables at Tmax 8192, so 71.25 MiB of DEVICE and 71.25 MiB of PINNED HOST, the host side charged to
the 20 GiB budget at :6137-6143 (arithmetic at journal/nemochonk_vram_packing_300mb_and_256k_ctx_plan_20261229.md:107-108,
which also notes the tables in the same call are pinned host, not VRAM). The 7.5 MiB matters here because it is the
part that scales with routing width, i.e. exactly the part a pipeline would want to enlarge. With two buffers exactly one batch of compute
can be hidden behind the next batch's read (the fence at :3719 is what serialises them today); the rest of a batch's
compute is exposed, and the last batch of a layer is exposed by construction because the layer's output is needed.
EST epsilon = 4-12 s per 8k slice; the range is the uncertainty, and section 10 makes one A1 field pin it. Note the
staging arm (section 5) wants MORE buffers, which comes out of the same 931 / 967 MiB.
  EST at 120k: 14.649 slices, the first un-overlapped, so total = 14.649*(H_slice + eps) + (78.29 - (H_slice + eps));
  startup cost is 78.29 - 54.84 = 23.45 s.
    eps  4 s: 14.649 * 58.84 + 19.45 = 881.6 s -> 136.1 tok/s (1.28x)
    eps  8 s: 14.649 * 62.84 + 15.45 = 935.9 s -> 128.2 tok/s (1.20x)
    eps 12 s: 14.649 * 66.84 + 11.45 = 990.7 s -> 121.1 tok/s (1.14x)
  EST band: 121-136 tok/s, 1.14-1.28x. Ceiling 149-151 tok/s.
For contrast, rev 4's 179-192 tok/s would require wall_slice near 39.7-46.1 s, i.e. BELOW the measured host service
floor of 54.84 s. It was arithmetically impossible on this decomposition.

2.3 The block's own framing, restated because it is the crux
The brief asks whether overlap is still worth it "with cpu_join dominating". cpu_join dominating is exactly why it is
not worth what rev 4 said. cpu_join is 40.94 percent of the wall and it is the 7-thread AVX2 pool working. A pipeline
does not create CPUs (rev 4 R2 said this; it is now quantified). Worse, the pool is already oversubscribed against
its own affinity: the probe launcher's default cpuset is taskset -c 0-2,4-7 = SEVEN CPUs
(journal/start_dflash2_probe_window_20261227.sh:37 CPUSET=${NC_CPUSET:-0-2,4-7}, applied by
taskset at :215; NC_CPUSET was not set in any W2 preboot file, so the default is what ran), and the pool runs 7 threads (boot line "CPU=7 thr", b2_s0_engine.log:4). The engine thread
and the pool's async coordinator therefore share those seven CPUs with seven spinners. There is no spare CPU for a
second dispatch thread (section 5.3, risk R10).

3. WHY REV 4'S 1.68-1.80x WAS TOO HIGH: THREE DEFECTS

D1 The stages are not independent, so max(A,B) was never available. Rev 4's stage model charged card0's stage A
(39.68 s) as "CPU-heavy, 14.0 s GPU busy" and card1's stage B (36.43 s) as "GPU-heavy, 33.1 s GPU busy", then took
max. But card1's GPU seconds are fed by host preads: card3 holds 144 of 512 slots per MoE, i.e. 5,152 of its 7,168
expert blobs stream (rev 4 section 1.2, re-derived there against the boot line "streamed 6475"). So every card3 GPU
second needs a preceding host cold_read second on the SAME host thread that is also spinning the CPU pool. Overlapping
A and B does not give max(A,B); it gives max(host_serial(A+B), device(A or B)), and host_serial(A+B) is the 54.84 s
floor. Rev 4 wrote the pipeline as "the per-slice serial sum becomes max(A, B) in steady state instead of A + B" -
true for two independent stages, false for two stages that share one host and one drive.

D2 The GPU-owned floor of 46.1 s was read as a pipeline floor, not as a device-occupancy figure. Rev 4 took the
46.1 s busy union as the best case and derived 179 tok/s from it. A busy union is a lower bound on DEVICE time; it
says nothing about host time, and the host time (70.03 percent) is the larger of the two. Corrected floor: the maximum
of the two, i.e. 54.84 s/slice, not 46.1 s/slice.

D3 The CPU term was treated as something a pipeline could hide. Rev 4 hedged this correctly in prose ("a pipeline
cannot create CPUs", "the 39.7 s stage contains the CPU pool and the expert reads, which a pipeline cannot shorten,
only hide behind card1's work") but then kept a forecast whose upper end required that hiding. It is not available:
at 8k the host class is 74.74 percent and at 16k it is 70.03 percent, and cpu_join alone is 41-44 percent. Hiding a
host term behind a device term requires host capacity that is idle at that moment, and section 2.3 shows there is
none.

One thing rev 4 got right and this note keeps: the handoff is not the constraint. 288.0 MiB per slice per card
(chunk*R*H*4 = 8192*3*3072*4) is 25.2 ms at 12.0 GB/s and 19.2 ms at 15.75 GB/s; over 14.649 slices that is 0.37 s
and 0.28 s of a 1134.8 s turn, i.e. 0.03 percent (rev 4 :122-127). Read precisely: those two totals are the same
14.649-slice count priced at two LINK RATES (12.0 GB/s the engine's planner assumption, 15.75 GB/s the PCIe 3.0 x16
peak) - they are NOT S=16384 versus S=8192, and an earlier draft of this sentence implied they were.
How the count changes with the super-chunk removed: rev 4's own pipeline arithmetic already used 14.649 slices and
12.649 overlapped handoffs of 0.025 s each (:112), i.e. the chunk-width pipeline was ALREADY the unit being priced,
so removing the super-chunk does not change this note's handoff count at all. The S-wide pipeline of rev 4 section 12
would have moved 576.0 MiB per handoff at S=16384 in half as many handoffs - the same bytes, half the count - and
that variant is gone. Confirmed, not re-argued.

4. QUESTION 2: CARRIER VRAM VERSUS HEADROOM AND EXPERT LOSS

4.1 The measured starting point, with one correction to the brief
MEASURED, S=0 (legs_table.csv rows lw2a_8k / lw2b_16k, and b2_s0_boot.log): headroom after load card2 931 MiB,
card3 967 MiB (boot log prints 932 / 968 from /sys mem_info_vram_used; legs_table computes 931 / 967; the 1 MiB gap
is rounding). vram_experts 4312/14336 in the same boot; per card 164 and 144 slots of 512 per MoE
(b2_s0_engine.log:4 is the Loaded line and :5-6 the two per-GPU lines).
CORRECTION to the figure in the brief: the S=0 card3 headroom is 967 MiB, not 936. The 936 is the S=16384 boot's
CARD2 headroom, not card3's: legs_table row lw4a_16k has headroom_card2_mib=936 and headroom_card3_mib=970, and
b4_s16384_boot.log prints card2 headroom 937 MiB, card3 972 MiB. (Rev 5's first draft said "936 is the S=16384 boot's
card3 headroom"; that was wrong on both the card and the value.) Using S=0's measurements throughout: 931 / 967 MiB,
with the same 1 MiB legs_table-versus-boot rounding gap.

4.2 What the carrier actually costs, and a resolution of the W2 anomaly
The W2 window summary (section 7) records an unexplained result: "S=8192's 498.9 MiB carrier measured NO residency
loss at 16k in this boot, which contradicts the expected ~157/card; recorded as measured, not explained." It is
explainable, and the explanation changes how the pipeline's cost must be computed.
CODE FACT: the boot line's carrier figure is not an increment, it is the TOTAL row-width footprint at that S. It is
printed as sT * nc_superchunk_row_bytes(cfg) (:5784-5788), where sT = sc_tokens > 0 ? sc_tokens : Tmax (:5630).
At S = Tmax = 8192 the S-wide buffers are the same width as the Tmax-wide buffers that the S=0 boot also allocates
(d_streams 288.0 MiB at :5631, d_shortcut / d_shared_out / d_routed_out at :5640-5646, the router tables and the
latent images). So the S=8192 footprint equals the S=0 footprint and the printed 498.9 MiB is paid by BOTH boots,
unprinted at S=0. Only S = 16384 doubles it, and the increment is 997.8 - 498.9 = 498.9 MiB per card.
Check against the slot arithmetic, and it lands exactly. One slot-set (one expert position in each of the 14 MoE
layers of a card) is 14 x 3.1875 = 44.625 MiB
(journal/nemochonk_vram_packing_300mb_and_256k_ctx_plan_20261229.md:51-66, model stated there and validated here).
  498.9 / 44.625 = 11.18 -> 11 slots lost per MoE layer per card = 154 experts per card.
  MEASURED, b4 vs b2: card2 164 -> 153, card3 144 -> 133, i.e. 154 per card, 308 total, vram_experts 4312 -> 4004.
  The model predicts the measured loss to the slot. That is the strongest validation of the 44.625 MiB unit available.
INDEPENDENT CONFIRMATION of the increment, from a third field in the same boot lines: "kv+scratch" reads 3.48 GiB on
both cards in b2_s0 and again 3.48 GiB in b3_s8192, then 3.97 GiB in b4_s16384. The 3.48 -> 3.97 step is 0.49 GiB,
i.e. the 498.9 MiB carrier increment, and the S=0 and S=8192 values being IDENTICAL is the direct evidence that the
S=8192 carrier costs nothing beyond what S=0 already allocates. Two independent fields (slot loss and kv+scratch)
agree with the same 498.9 MiB increment, so section 4.2 does not rest on the total-footprint argument alone.
So the correct way to price any new per-card allocation is: delta_experts/card = 14 * floor(delta_MiB / 44.625).

4.3 The two pipeline variants, priced
The pipeline's carrier is the EXISTING d_streams width: 8192*3*3072*4 = 288.0 MiB per card (:5631), already inside the
498.9 MiB baseline above. Two ways to overlap it:
  a-fence (rev 4 option a-2): one carrier plus a copy-completion fence. Delta 0 MiB. Expert loss 0. Headroom stays
    931 / 967 MiB. Gate (512 MiB post-load, window_summary.txt:65 "VRAM post-load headroom gate 512 MiB PASS", and the boot's own
    "min 512 MiB per card" line in b2_s0_boot.log)
    passes with 419 / 455 MiB of margin.
  a-ring2 (rev 4 option a-1): a second carrier per card. Delta +288.0 MiB -> 288 / 44.625 = 6.45 -> 6 slots/MoE/card
    = 84 experts per card, 168 total. Headroom 643 / 679 MiB. Passes the gate with 131 / 167 MiB of margin.
    The brief's headroom arithmetic (931 - 288 = 643 MiB) is right; the expert price is 84/card, not zero, and the
    288 MiB is an INCREMENT here (a second carrier on top of the existing one), which is why it is priced at 288 and
    not at 498.9.
Both fit now that the super-chunk is gone, which retires rev 4's hard dependency and risk R7. Note what that does NOT
mean: the carrier must still be booted to confirm, for two reasons. (i) The 44.625 MiB model carries an unexplained
~36 MiB boot-to-boot drift in post-pool device cost (vram packing note 1.2: 35.3 MiB card2, 35.9 MiB card3), so a
predicted slot count can be off by one set. (ii) The pool has SECOND-ORDER effects: 84 experts moving out of VRAM
change the host arena split at :2559-2592 (the loader spends one global host budget in card-then-layer order), which
moves which experts are VRAM-copies versus host-only versus streamed. W2 measured that for the S=16384 arm:
host-only 3549 -> 3640, vram copies 1640 -> 1530, streamed 6475 -> 6692, arena 16.15 -> 16.09 GiB. So an 84-slot loss
is not a clean 84-slot loss; it reshuffles the whole 20.00 GiB host budget. Boot it.

4.4 Recommendation on the variant
Prefer a-fence unless a measurement shows the fence costs more than 84 experts per card are worth. Reasons: (i) the
handoff is 0.03 percent of the turn, so a second carrier buys almost nothing measurable; (ii) 84 experts per card is
84 x 3.1875 = 267.8 MiB of expert weight that would otherwise be staged from VRAM, on a model whose tree already
reports streamed 6475 experts and a 928 MiB/s drive; (iii) the fence's overlap loss is confined to the first rows of
each slice, and the row-0 dependency is one memcpy's length, not a stage. Oracle question Q1 stays open, but the
default changes from "ring-2 for full overlap" to "fence", because the ring's 84 experts are a measured cost against
an unmeasured benefit.

5. QUESTION 3: HOW OVERLAP INTERACTS WITH THE GUARDED GPU STAGING LEVER

5.1 What staging does to the decomposition
The guarded lever (journal/nemochonk_cpu_expert_path_design_20261229.md section 4; its Wave 2 is labelled "guarded,
needs operator sign-off" at :638 and its Q1 answer at :659 is that both staging and the arena re-spread change
rounding and "both require operator sign-off. Neither may be justified on speed alone". The W2 analysis lists it as
"NO, sign-off" at :314). It is NOT approved; this note treats it as a proposal awaiting the operator. routes host-resident CPU buckets
into plan.cold_pcie with use_tc=false instead of the CPU pool. In this note's classes it moves work from H to W+T:
  cpu_join (40.94 percent, H) -> gpu_sync plus h2d (W + T) plus GPU FLOPs.
  The host floor falls from 70.03 percent toward cold_read + router_sync = 23.67 + 5.42 = 29.09 percent.
  The GPU term rises by whatever the staged experts cost.
CODE FACT for why this is available at all: the cold path already supports use_tc=false, and the decision is separable
from nc_tc_ok - use_pcie_cold at :3307-3310 is ANDed with nc_tc_ok(g.sm_version), which returns false unconditionally
under STRATA_USE_HIP (:43-48), so on gfx906 no host-resident expert is ever staged today. The bucket cut that would
feed it is at :3354-3360, where a host-resident expert with a cpu_bucket goes to the pool unless use_pcie_cold fires.

5.2 The interaction, stated as the thing that matters for build order
Staging LOWERS the pipeline's floor and RAISES the pipeline's value, while the pipeline RAISES staging's value by
letting the added GPU work overlap the reads. They are complements, and the order between them is decided by one
question: after staging, is the binding term the host or the device?
  Today: host binds. H 70.03 percent, device union 60.4 percent, and the two cards do NOT overlap (both-busy 0.9
  percent), so device time is roughly additive across the cards.
  After staging: device binds, because staged experts add GPU work to a serial card chain. The CPU-path note has
  WITHDRAWN the "8.8x to 15x cheaper per expert" ratio that an earlier revision of this section used
  (journal/nemochonk_cpu_expert_path_design_20261229.md:505-512, "The honest per-expert statement is 0.83 ms +
  GPU_COMPUTE versus 7.3-12.6 ms, and the gain is set by the ratio of GPU to CPU arithmetic rate, not by the link.
  There is no 8.8x to 15x per expert, and this document withdraws it"), and the W2 analysis repeats the withdrawal
  ("the design's 8.8-15x ratio is a transport ratio", journal/nemochonk_w2_analysis_and_next_wave_plan_20261229.md:125).
  The current figures, quoted from that note (:505-528, :640-651) and from w2_analysis:314:
    added GPU work 7.14 TFLOP (3549 host-only experts x 2.01 GFLOP), which is +29 to +33 percent of the pair's
    existing 21.7-24.7 TFLOP of chunk arithmetic; added link 11.05 GiB = 1.9 s at 6.3 GB/s.
    charged at the rate the pair already runs at, 21.7 TFLOP / 49.5 s union-busy = 0.44 TFLOP/s, the 7.14 TFLOP
    costs 16.3 s of chunk time.
    net -14 to -28.8 s per chunk, i.e. 128-165 tok/s, 1.22-1.58x (w2_analysis:314).
  Rev 5's first draft printed "4.3-7.3 s of GPU time replacing 64.3 s of pool time" by dividing cpu_join by the
  withdrawn ratio. That is 2-4x optimistic against the note's own 16.3 s charge, and it is withdrawn here: the
  staging lever's honest band is -14 to -28.8 s/chunk, not the near-total removal the withdrawn ratio implied.
  What the note insists on, and this note keeps: "the gain must therefore be measured as end-to-end wall, not summed
  from this ratio" (:507-509), and the added work lands on "a card that is already read-bound" (:441-444, where the
  GPU is described as read-bound at a few percent of its own FP32 peak, and the 4-7 TFLOP figure there is the CPU's
  work, not the added GPU work).
  Consequence: staging alone is bounded by the serial card chain; overlap alone is bounded by the host floor. Neither
  alone reaches 200 tok/s. Together the ceiling becomes the read term plus whatever device time cannot overlap.
5.3 The cost neither lever pays attention to
Any design that gives the two cards independent stage owners needs host-side concurrency. One dispatch thread
interleaving two cards is possible (issue card1's layer L, then wait card0's ev_router for L+1) and costs no CPU; it
is bounded by H, i.e. by the ceiling in 2.1. Two dispatch threads would break the H bound but must take their CPU from
the same seven-CPU cpuset the 7-thread pool already fills (section 2.3).
Priced per slice, and the answer is MARGINAL rather than clearly bad - stated as the arithmetic, not a verdict:
  marginal PRIZE of the second thread is epsilon only (4-12 s/slice), because the first thread already hides gpu_sync
  down to the un-hideable residual. Per slice: cpu_per_slice = 64.25 / 2.0043 = 32.06 s, gpu_sync_per_slice =
  23.01 s.
  marginal COST is the pool losing one of its 7 threads: 32.06 * 7/6 = 37.40 s, i.e. +5.34 s per slice of cpu_join.
  net = epsilon - 5.34 = -1.34 to +6.66 s per slice. Positive at the high end of epsilon, negative at the low end.
So a second dispatch thread is not justified by this note's numbers and is not refuted by them either; it is the one
place where the pipeline could improve on the 1.14-1.28x band, and it should be tried only as a separate arm AFTER
staging has shrunk cpu_join, when the pool is small enough that a stolen thread costs little. That is a statement in
favour of staging first, but a weaker one than "net loss". Record it honestly: EST, unmeasured, and the sign of the
result depends on epsilon, which section 10's stage 0 does not measure either.

5.4 What changes in the pipeline design because of staging
Two things, both favourable. (i) The pool ownership problem (rev 4 R1, "the largest single piece of work in (a)")
shrinks to nothing if staging removes the CPU buckets: no per-stage pool, no 4+3 split, no ownership protocol. (ii) The
staging buffer count (2 per card) becomes the thing that sets epsilon in section 2.2, so the same two buffers must be
sized for staged host-resident experts, not only for streamed ones. That is a design constraint on the staging arm
itself: cold_stage_slots is min(max(32 MiB/eb, K), 32) = 10 today (nc_engine.cu:6133-6135; the 71.25 MiB per side
at vram packing note:107-108); a pipeline wants more
buffers, and more buffers is more device memory out of the same 931 / 967 MiB.

6. WHAT THE PIPELINE IS NOW, WITHOUT THE SUPER-CHUNK

Unit: one resolved chunk (8192 tokens, one slice). Section 12 of rev 4 is withdrawn in full; there is no layer-major
form, no S-wide host staging, no refusal-list interaction, and the super-chunk's synchronous-pool regression
(:3799-3806) is not inherited because the chunk path keeps its async pool (:3573 start, :4016 wait).
Change: replace the blocking per-card loop (:7163-7181) - which does cudaStreamSynchronize on the PREVIOUS card's
stream at :7172 and then cudaMemcpyPeerAsync at :7174 - with two stage owners over the two streams, an event per
stage, and a per-slice handoff that does not drain the whole card. P2P is 1 (boot line), so the handoff stays one
device-to-device copy and the host bridge h_streams_bridge (:5618) is never touched. That bridge is already allocated
at Tmax width, 8192*3*3072*4 = 288.0 MiB of pinned host (:5618), and the pipeline does not add to it: its cost is
paid today by the chunk path too.
Effort: EST 250-400 changed lines in nc_engine.cu, plus a CLI flag; no kernel change. Lower than rev 4's 400-600
because the super-chunk form is gone and because the interleaved-issue variant needs only ONE dispatch thread, which
keeps most singletons single-owner. The genuine work left, in order: (i) the per-card mutable state that two in-flight
layers would race on - gpu_buckets / peer_buckets / cpu_buckets (:1472-1474) and Impl::MoeDispatchPlan, which should
move into GpuCtx per card; (ii) stream_stats as an accumulator (:2436) must tolerate two owners or be per-card;
(iii) h_emb_stage (:5617) is used once per forward call at :4114-4118, so it is safe if stages are offset by at least
the embed; (iv) the checkpoint and poison ordering, unchanged from rev 4 R4 but now with only one slice in flight.
Exactness: unchanged from rev 4. Same kernels, same per-token arithmetic, same intra-layer order; only the inter-card
ordering of different layers changes, and a 20/20 split keeps card0's GDP and DSA state upstream of card1's, so the
two slices touch disjoint state. caveat, MEASURED and new: W2 proved the BASELINE is not bit-reproducible at temp 0
(window_summary.txt section 6: identical greedy requests differ on the unmodified control binary 558f2c9b, first
differing character at position 0). So the identity test cannot be a cross-boot sha comparison; it must be a same-boot serial arm.
  But --cpu-threads 1 is NOT sufficient to make the baseline reproducible, and the earlier draft's claim that it is
  "the exactness arm" is withdrawn. MEASURED and mechanism, from
  journal/nemochonk_temp0_nonreproducibility_investigation_20261229.md section 4: four causes are ranked, and the CPU
  pool is only the fourth, last-bit one - C1 DSA sparse key selection order (atomic-ticket order in k_dsa_radix_topk,
  k_dsa_emit11, k_dsa_finish11, nc_kernels.cu:2934-2946, :3020-3026, :3083-3096) is ranked FIRST and fits the observed
  char-0 divergence strongly; C2 expert residency polymorphism is ranked second and is MEASURED; C3 atomicAdd order
  into latent_accum is last-bit; only C4 is the CPU pool's dynamic tile assignment. --cpu-threads 1 removes C4 alone,
  which that note's own arm ladder expects to leave C1 and C3 in play (:188-196: the arm-3 result "reproducible now
  but not in 2" is what would indict C4; otherwise C1 is the trigger). The exactness arm therefore has to be the
  determinism FIXES (F1 deterministic sparse index order, F3 deterministic pool assignment) or, until they land, a
  metric that is not a sha: logits or first-token probabilities compared with a tolerance, or the single-request
  comparison on a prompt below dsa_topk = 2048 so the DENSE attention branch is taken (:2746) and C1 cannot fire.

7. QUESTION 4a: UPDATED EXPECTED tok/s

| scheme | basis | if nothing else changes | with staging first |
|---|---|---|---|
| ceiling, any reordering-only scheme | host floor H = 70.03% (16k) / 74.74% (8k) | 149-151 tok/s, 1.42-1.44x | floor drops toward 29%; new ceiling is device-bound, unquantified |
| a-fence pipeline, 1 dispatch thread | H_slice 54.84 s + eps 4-12 s | 121-136 tok/s, 1.14-1.28x | EST higher, must be measured after staging |
| a-ring2 pipeline | same, -84 experts/card | 121-136 tok/s minus the residency cost, i.e. not better | same |
| d1+d2 (router event split) | 24 MiB/layer latent D2H, 14 layers | 1.01-1.04x (rev 4, unchanged); what it really buys is router_sync (5.42%, H class), which every later arm inherits | unchanged |
| GPU staging alone (GUARDED, not approved) | cpu_join 40.94% -> GPU work | EST 1.2-1.6x, bound by the serial card chain; UNMEASURED | n/a |
| super-chunk (for the record) | MEASURED | 0.87-0.90x, i.e. a regression | n/a |
Rev 4's 179-192 tok/s is withdrawn. Every entry above is EST except the super-chunk row and the measured anchors.
How the staging row's band was obtained, so it is not a bare assertion - and NOT from the withdrawn 8.8-15x ratio
(section 5.2). The band is quoted from the CPU-path note's own current arithmetic (:505-528) and the W2 analysis
(:314), which state -14 to -28.8 s per chunk and 128-165 tok/s (1.22-1.58x) directly. Carried to 120k on this
note's own per-chunk form (the 16k-to-request scaling is not valid here, so it is not attempted): -28.8 s of a 78.29 s
chunk leaves 49.5 s, which is the measured GPU union-busy floor; -14 s leaves 64.3 s.
  At 120k (14.649 chunks) that is 14.649 * 64.3 = 941.9 s -> 127.4 tok/s (1.20x) at the -14 end, and
  14.649 * 49.5 = 725.1 s -> 165.5 tok/s (1.55x) at the -28.8 end. So the 1.2-1.6x row above brackets 1.20-1.55x on
  this note's own 120k scaling, and both ends come from the source note, not from a ratio this note derived.
  The band must still be measured end-to-end as its own note insists, not summed.

8. QUESTION 4b: THIS, THE CPU PATH, OR GPU STAGING FIRST?

Order: d1/d2, then the GUARDED GPU staging arm with its quality gate and its operator sign-off, then the pipeline.
Not this first.
| rank | item | why this position | cost |
|---|---|---|---|
| 1 | d1+d2 (split the router event, drop card1's latent D2H) | exact, kernel-free, in nc_engine.cu only, ~1.04x, and it shortens router_sync (5.42%, H class) which every later arm inherits; no VRAM | small |
| 2 | GPU staging (GUARDED: needs operator sign-off, not approved) | attacks the largest term (cpu_join 40.94%) and is the only lever that LOWERS the pipeline's floor; its own payoff is bounded by the serial card chain, which the pipeline then fixes | medium, Wave 2 guarded |
| 3 | cross-card pipeline | ceiling 1.42-1.44x today; its design must be sized against the POST-staging decomposition, because staging moves the term the pipeline targets and empties the pool the pipeline cannot share | large, 250-400 lines |
| 4 | c1 (--split 18/22 boot) | a companion to (a) only, and its 1045.5 MiB slot shift exceeds card2's margin (rev 4 section 5, unchanged) | none |
| 5 | options b / c3 | still out on exactness without sign-off | - |
Reasons for the order, plainly: the pipeline is the cheapest lever to build second and the most expensive to build
first, because staging changes the workload it is designed around. Building the pipeline now would mean designing the
pool ownership protocol for a CPU pool that staging is meant to empty, then rewriting it. The one input that would
change this order: if staging were rejected by the operator, the pipeline becomes the only overlap lever left, and
then it is worth building at 1.14-1.28x for a 250-400 line change - but still after d1/d2.
Sub-item that is worth doing inside item 1 because it is free: read current_link_width under load in the same window
(risk R3, rev 4) and record the W2-style A1 lines at 120k, which the pipeline's sizing needs and which do not yet
exist (section 10).

9. RISKS, UPDATED

R1 (was: two stages share singletons). Persists in reduced form: buckets (:1472-1474) and the dispatch plan must move
into GpuCtx; stream_stats (:2436) must tolerate two owners; the CPU pool only becomes an issue if staging leaves CPU
buckets behind. Still the largest single piece of work, but it is now a per-card relocation, not a pool protocol.
R2 (no new CPUs). Confirmed and sharpened: the pool is 7 threads on a 7-CPU cpuset (taskset 0-2,4-7, from CPUSET=${NC_CPUSET:-0-2,4-7} at
journal/start_dflash2_probe_window_20261227.sh:37, applied by taskset at :215; NC_CPUSET was not set in any W2 preboot
file, so the default is what ran) with the engine thread and the async coordinator sharing it. A
second dispatch thread costs EST +5.34 s/slice of pool service (+16.7 percent of cpu_join) against a marginal prize
of epsilon 4-12 s/slice, i.e. net -1.34 to +6.66 s/slice: marginal, not a clear loss (section 5.3). Only staging
shrinks that cost.
R3 (PCIe downtrain). Unchanged. P2P=1, current_link_width 16 / 8.0 GT/s read at idle in rev 4; read it under load.
R4 (poison and checkpoint ordering). Unchanged, and simpler with one slice in flight.
R5 (promote/LRU is per layer). Unchanged; a 20/20 split never shares one.
R6 (residency change = rounding change). Unchanged for b and c3.
R7 (was: pipeline and super-chunk carriers are mutually exclusive on VRAM). RETIRED. The super-chunk is rejected;
a-fence costs 0 MiB and a-ring2 costs +288 MiB/card and 84 experts/card, both inside the 512 MiB gate.
R8 (busy shares are means over a coarse sampler). Unchanged.
R9 NEW: the A1 partition is only closed at S=0. MEASURED coverage: 99.78 percent of the wall at 16k S=0 and 99.70
percent at 8k S=0, but only 76.83 percent at S=8192 and 79.88 percent at S=16384 (lw3b_16k: router 20,081.4 +
cold_read 41,685.5 + h2d 114.0 + gpu_sync 4,092.5 + cpu_join 71,595.3 + promo 543.5 = 138,112.2 ms of 179,770.9;
lw4a_16k: 20,104.7 + 24,461.0 + 67.9 + 2,601.2 + 91,064.3 + 470.4 = 138,769.5 of 173,714.2). Under a super-chunk,
23 and 20 percent of the wall is outside every counter. So A1 shares must never be compared across S. This note uses
S=0 numbers only, which is the config W2 selected.
R10 NEW: the CPU pool is oversubscribed against its own cpuset (7 threads, 7 CPUs, plus engine thread and
coordinator). Any arm that adds host threads or copy threads must be measured against that, not assumed free.
R11 NEW: the printed carrier MiB is a total footprint at that S, not an increment (section 4.2). Price allocations
from increments over the S=0 footprint of 498.9 MiB, and price residency at 44.625 MiB per slot-set.
R12 NEW: the baseline is not bit-reproducible at temp 0 (W2 section 6, control binary 558f2c9b). The pipeline's
identity test must be a same-boot serial arm, and --cpu-threads 1 is NOT enough to make it exact: the DSA sparse
selection order (C1) and atomicAdd order (C3) survive it, so use the determinism fixes or a sub-2048-token dense-branch
comparison (section 6). A cross-boot sha comparison proves nothing here and rule 55's gate must be read that way.

10. MEASUREMENT PLAN, UPDATED

The regime is the standing one and is not changed here (rules 45/46): ctx 262144, BF16 KV, chunk 8192, promote 3,
reserve 1.0, scope 22G, --host-experts-gb 22, cpu-threads 7, the W1 prompt set (8192 / 16384 / 32768 / 120005), run
stamp to force cached=0, same-boot pairs, residency pinned with --vram-experts-gb and --host-experts-gb.
Stage 0, the missing measurement, and it comes before any code. One S=0 A1 boot and one 120k leg (27 min by the
window plan's own leg budget). Every 120k figure in this note is scaled from 16k; the scaling is validated to 1.1
percent on slice wall but NOT measured on the counters. This leg is what makes section 2.2 real. Decisive fields:
cpu_join_ms, gpu_sync_ms, cold_read_ms and router_sync_ms as a fraction of the 1134.8 s turn, against the 16k shares
of 40.94 / 29.39 / 23.67 / 5.42 percent.
Stage 1: d1+d2 in one boot, exact, acceptance = identical logits and greedy tokens against the control in the SAME
boot, plus a lower h2d_copy_ms. Decisive field: router_sync_ms.
Stage 2: the staging arm per the CPU-path note (arm B, then arm C with the quality gate). Its decisive field is
end-to-end wall against cpu_join_ms, because its own note says the ratio must not be summed.
Stage 3: the pipeline. Identity first (card1's stage idle, all 40 blocks on card0, same boot against the serial arm);
then a-fence at 8k, 16k, 120k; a-ring2 only if the fence leaves measurable overlap on the table.
Decisive fields per arm:
| arm | decisive field | pass condition |
|---|---|---|
| stage 0 | the four A1 shares at 120k | they must match the 16k shares within a few points, or section 2 must be re-derived |
| d1+d2 | identical output, router_sync_ms, h2d_copy_ms | byte-identical in the same boot, both counters down |
| staging | end-to-end wall, card2/card3 busy, cpu_join_ms | wall down while output passes the gate; cpu_join must fall materially |
| a identity | logits against the same-boot serial arm, on a prompt below dsa_topk=2048 (dense branch, C1 cannot fire) or with the F1/F3 determinism fixes | a sha equality is NOT available before F1/F3; compare logits/first-token probabilities, and at 7 threads a diff is a signal, not a defect (R12) |
| a-fence | per-slice wall versus 54.84 s + eps; both->50% above today's 0.9% | slice wall must approach the host floor, not 39.7 s |
| a-ring2 | boot-line slots and headroom, then the same | 84 experts/card lost, 643/679 MiB left, and the wall gain over a-fence must exceed what those 84 experts cost - otherwise a-fence is the answer |
Every leg records pp tok/s, per-slice wall, per-card busy and union-busy, both->50%, VRAM headroom per card,
vram_experts, MemAvailable min, engine VmHWM, swap (engine and scope), card2 kernel lines, GPU resets, and the reply
sha. No arm is accepted on tok/s alone. Boot the carrier arms before measuring them (R11, section 4.3).

11. OPEN QUESTIONS FOR ORACLE

Q1 (rev 4's Q1, now with measurements) a-fence (+0 MiB, 0 experts) or a-ring2 (+288 MiB/card, -84 experts/card, and
   a reshuffled 20.00 GiB host budget)? This note's default is a-fence, because the handoff is 0.03 percent of the
   turn and 84 experts/card is 267.8 MiB of weight the ring would push into the streamed set, on a drive already
   serving 928 MiB/s for 6,475 streamed experts.
Q2 (rev 4's Q5, now answerable) Rev 4 asked whether the pipeline should sit behind the compute track. Measured
   answer: behind GPU staging, not behind the compute track - staging changes the pipeline's floor and needs only the
   operator's sign-off, not a design change; the compute track is orthogonal. Confirm the order in section 8.
Q3 (rev 4's Q3, changed) Does the pool still need to be split into per-stage pools? If staging removes the CPU
   buckets the question is void. If staging is rejected, one pool shared by two stages is a race (async_groups_ is a
   single transaction, nc_cpu_mxfp4.cpp:687-709) and the answer matters.
Q4 NEW: is the 120k A1 leg (stage 0) worth 27 min of a window before any pipeline code is written? This note's
   position is yes: it is the only measured input the sizing still lacks.
Q5 NEW, RESTATED: with the W2 baseline non-reproducibility (R12) on record and four ranked causes of which the CPU
   pool is only the last (temp0 note section 4), does the operator (a) fund the F1/F3 determinism fixes before any
   pipeline identity test can be a sha comparison, or (b) accept a logits/tolerance gate on the dense branch as the
   pipeline's identity test? --cpu-threads 1 alone is rejected by this note as insufficient.

12. CITATIONS CHECKED

All nc_engine.cu line numbers at 8c93e80d98, unchanged at 066c703b8f (git diff of that path is empty).
Counters and their stamps: :100-127 (NcStreamStats), :2443 (active_read = cold + promo_read), :2451-2460 (print),
:3031-3032 (ev_router wait, router_sync_ms), :3573 (start_groups_async), :4016 (wait_groups_async), :3799-3806
(super-chunk synchronous CPU windows, quoted as the regression the chunk path does not have).
gpu_sync_ms, all NINE stamp sites: :3198, :3205 (pending group H2D fences), :3454, :3461 (peer ring fences), :3566
(CPU-ring fence, pre-dispatch side), :3719 (cold-buffer fence, SUPER-CHUNK path), :3812 (CPU-ring fence,
SUPER-CHUNK path), :3918 (cold-buffer fence, CHUNK path - the S=0 figures in section 1 come from here), :4003 (peer
done_ev, CHUNK path). Path split: chunk path (:3846 finish_moe_routed) has :3918 and :4003; super-chunk path (:3635
finish_moe_routed_superchunk) has :3719 and :3812.
cpu_join_ms: :3820 (super-chunk synchronous window), :4016-4017 (chunk path async join).
cold_read_ms, both sites: :3936 (chunk path, the one behind the S=0 numbers) and :3734 (super-chunk path);
read_expert_blob is called at :3935 and :3733.
Carrier and allocation order: :68-83 (nc_superchunk_row_bytes / nc_superchunk_bytes), :5473 (estimate), :5630-5631
(sT and d_streams), :5640-5646 (S-wide shortcut/shared/routed), :5745-5770 (S-wide group batch, kv_state_gib),
:5770-5789 (carrier refusal and print), :6562-6568 (dense cache, inert). Pool sizing: :6475-6490 (reserve, avail_b,
slots_per_layer). Host arena: :2559-2592. Staging buffers: :604 (COLD_STAGE_BUFS = 2), :6133-6135 (cslots), :6137-6143 (host budget charge),
:6144-6155 (allocation). use_pcie_cold: :3307-3310,
:3354-3360. nc_tc_ok: :43-48.
Card loop and handoff: :7163-7181 (chunk per-card loop), :7172 and :7177 (cudaStreamSynchronize on the previous
card), :7174 (cudaMemcpyPeerAsync), :7184-7186 (blocks), :7118 (on_trunk_write), :7291 (cur_pos_), :7349
(active_tokens_), :7477 and :7490 (super-chunk's equivalent syncs), :7514-7531 and :7594-7604 (super-chunk passes and
final norm).
Singletons to relocate: :1472-1474 (buckets), :2436 (stream_stats), :5617-5618 (h_emb_stage, h_streams_bridge),
:4114-4118 (embed use), :6613 (cpu_pool).
Other files: nc_cpu_mxfp4.cpp:687-709 (start/wait_groups_async, one transaction), :1075-1082 (join spin),
:595-600 (nc_auto_cpu_threads = affinity count - 3, i.e. 4 on this box's 7-CPU mask); nc_main.cpp:135 (--split),
:138 (--superchunk). journal/start_dflash2_probe_window_20261227.sh:37 (CPUSET 0-2,4-7 = 7 CPUs), :215 (taskset).
MEASURED sources: out/nemochonk_window_20261229_nemochonk_superchunk_stream_stats_and_rocblas_table_w2/
lw2b_16k_stream_stats.txt and lw2a_8k_stream_stats.txt (every counter in section 1), legs_table.csv (pp_tps, wall,
headroom, vram_experts, all legs), b2_s0 / b3_s8192 / b4_s16384 _engine.log and _boot.log (slots, carrier prints,
host budget lines), window_summary.txt sections 1, 4, 6, 7 (the rejection, the gates, the non-reproducibility finding,
the residency anomaly resolved in 4.2), lw2b_16k_gpu.csv (busy shares counted in section 1),
out/nemochonk_window_20261229_prefill_config_bundle_w1/legs_table.csv row l9a_120k (the 106.6 tok/s / 1134.8 s
120k anchor) and l9a_120k_gpu.csv (the user-CPU-in-idle-samples figure, recomputed here - TWO BASES, which must not
be mixed: on the STRICT-zero base (c2_busy == 0 AND c3_busy == 0) there are 860 such samples, 859 with a
non-negative eng_user_pct, averaging 39.28 percent; on the THR-50 base (neither card above 50 percent, the base the
busy shares in section 1 use) there are 920 samples, 919 non-negative, averaging 37.19 percent. Section 1 reports the
busy shares on the THR-50 base, so 37.19 is the number consistent with them; 39.28 is the stricter base and the one an
earlier draft quoted in both places without saying so.)
Prior notes used: journal/nemochonk_cross_card_pipeline_design_20261229.md rev 4 (this note is its rev 5),
journal/nemochonk_cpu_expert_path_design_20261229.md (GPU staging, waves, Q1 answer),
journal/nemochonk_cpu_expert_path_design_20261229.md:441-444, :505-528, :638-651 (the WITHDRAWN 8.8-15x ratio,
the current 7.14 TFLOP / 16.3 s / -14 to -28.8 s per chunk arithmetic, the guarded-wave status and the Q1 answer),
journal/nemochonk_w2_analysis_and_next_wave_plan_20261229.md:53, :98, :125, :314 (cpu_join 32.06 s measured against
the 25.97 s model, the staging band 128-165 tok/s / 1.22-1.58x, "NO, sign-off"),
journal/nemochonk_temp0_nonreproducibility_investigation_20261229.md sections 4 and 5, arms 2-4 (the four ranked causes
C1-C4 and the arm ladder that decides between them; this is why --cpu-threads 1 alone is not an exactness arm),
journal/nemochonk_vram_packing_300mb_and_256k_ctx_plan_20261229.md:51-66, :107-108 (the 44.625 MiB slot-set model, the
36 MiB boot drift, and the 71.25 MiB per-side cold staging cost including the 7.5 MiB tables),
journal/nemochonk_gfx906_prefill_kernel_strategy_astra_20261229.md (stage model, quoted not re-derived),
journal/nemochonk_prefill_compute_track_design_20261229.md, journal/engine-optimisation-plan-2026-11-27.md:77-80
(PCIe 3.0 x16, h2d_gbps 12.0).
Sources for the corrected figures in the W2 window: legs_table.csv headroom_card2_mib / headroom_card3_mib columns
(lw4a_16k 936 / 970), b4_s16384_boot.log (card2 937 MiB, card3 972 MiB), b2_s0_engine.log:4 (Loaded line, CPU=7 thr).

13. NOT DONE

Nothing built, booted, profiled or measured by this lane. No engine edit, no staging, no commit, no GPU contact,
prod 8009 and the probe port 8010 untouched, no other lane contacted. Every per-cent figure in section 1 is arithmetic
on existing A1 text and one existing sampler CSV; the busy shares in section 1 are a new counting of
lw2b_16k_gpu.csv, not a new run. The 120k shares in section 2.2 are a scaling from 16k, flagged as EST and given a
stage-0 measurement in section 10. epsilon (4-12 s/slice) is an EST and is the single number that decides between
1.14x and 1.28x. The 44.625 MiB model in 4.2 is validated by one paired measurement (S=16384 against S=0) and remains
subject to the documented ~36 MiB boot drift, and by a second field (kv+scratch 3.48 -> 3.97 GiB) that agrees with
the same 498.9 MiB increment. No super-chunk claim is made or needed: W2 rejected it and this note
only uses its measurements as evidence.

14. REV 5 CORRECTIONS AFTER ORACLE REVIEW (10 defects, all answered in place)

D1 section 1 counter sites. The dominant gpu_sync site behind the S=0 numbers is :3918 (chunk path), not :3719
   (super-chunk path); all NINE stamp sites are now listed with their path split, and cold_read_ms's two sites
   (:3936 chunk, :3734 super-chunk) are distinguished. The first draft's "seven distinct waits" was wrong.
D2 section 4.1. 936 MiB is the S=16384 boot's CARD2 headroom (lw4a hr2=936, hr3=970; boot prints card2 937, card3
   972), not card3's 936. S=0 remains 931 / 967.
D3 sections 5.2, 7. The CPU-path note's 8.8-15x ratio is WITHDRAWN by that note (:505-512, :646) and by the W2
   analysis (:125). Replaced with its current arithmetic: 7.14 TFLOP added GPU work, 11.05 GiB / 1.9 s of link,
   16.3 s charged at 0.44 TFLOP/s, net -14 to -28.8 s/chunk = 128-165 tok/s (1.22-1.58x). The draft's 4.3-7.3 s was
   2-4x optimistic and is explicitly retracted.
D4 section 5.2 misquote. "4-7 TFLOP of GPU work is added to a card that is already read-bound" is not in the note:
   the note's 4-7 TFLOP is the CPU's work, and the added GPU work is 7.14 TFLOP. Requoted correctly from :441-444.
D5 sections 5, 8, 11 status. GPU staging is GUARDED and needs operator sign-off (CPU note :638, :659; w2 :314). The
   word "approved" is removed everywhere it described staging.
D6 section 3 handoff. 0.37 s and 0.28 s are the same 14.649-slice count at two LINK RATES (12.0 and 15.75 GB/s), not
   S=16384 versus S=8192; and rev 4 already priced 12.649 overlapped handoffs of 0.025 s, so removing the super-chunk
   does not change the handoff count. Sentence rewritten.
D7 sections 2.2, 5.4. The cold-stage cost is 71.25 MiB per side, not 63.75: 63.75 of expert blobs plus 7.5 MiB of
   group/token/weight tables (vram packing note:107-108, code :6137-6143). Citation moved from :97 to :107-108.
D8 section 2.3. "CPU=7 thr" is b2_s0_engine.log:4 (not :5); the cpuset variable is NC_CPUSET, not
   STRATA_NC_CPUSET, and it was unset in every W2 preboot file, so the launcher default ran.
D9 sections 6, 9, 11. --cpu-threads 1 is NOT a sufficient exactness arm. The temp0 investigation ranks the CPU pool
   fourth (C4); C1 DSA sparse ticket order and C2 residency come first. Replaced with the determinism fixes (F1/F3)
   or a sub-dsa_topk=2048 dense-branch comparison, and Q5 was restated around that choice.
D10 sections 1, 12. The idle-sample user-CPU figure is given on BOTH bases: THR-50 (920 samples, 919 non-negative,
   37.19 percent) which is the base the busy shares use, and strict both-zero (860 samples, 859 non-negative,
   39.28 percent). The draft quoted one number on two bases.
Still EST and unmeasured: epsilon 4-12 s/slice, the 120k A1 shares, and the staging band end-to-end.
