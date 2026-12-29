NemoChonk decode TG 30 tok/s design, Qwen4 coexisting, 2x Radeon VII gfx906
2026-12-29. Read-only design lane. Nothing built, booted, staged or committed. Prod 8009 untouched.

0. WHAT THIS DOCUMENT IS

A design for raising NemoChonk single-stream decode from the measured 8.66 tok/s (80k depth)
to 30 tok/s at the same context, with exact arithmetic and no quality loss. Every number is a
code fact (file:line), a measured number with its source, or arithmetic labelled as such.

Line numbers are against HEAD 8c93e80d98 ("[Engine] layer-major super-chunk prefill with A1
stream stats (S=0 default off)"), working tree clean for engine sources, and every citation below
was read from that commit. A later commit that touches nc_engine.cu will move them; re-locate
before implementing.

Operator constraints carried in, unchanged: exact math only, any rounding change needs sign-off;
no quality loss; no context reduction; target after infill is TG >= 30 tok/s.

1. BASELINE, MEASURED

| source | context | chunk | hit | tg tok/s | ms/token |
|---|---|---|---|---|---|
| out/nemochonk_window_20261228_80k_infill_1024_decode/window_summary.txt | 80,005 prompt, 592 generated | 1024 | 90.26% | 8.66 | 115.5 |
| legs_table.csv l9a_120k | 120,005 prompt | 8192 | 59.4% | 1.81 | 552.5 |
| legs_table.csv l1b (16 tokens only) | 8,226 | 1024 | 88.7% | 8.15 | 122.7 |
| legs_table.csv l8a (16 tokens only) | 8,226, scope 24 GiB | 1024 | 86.4% | 5.93 | 168.6 |

The 80k leg is the anchor: 592 tokens, natural stop, one boot, fully uncached prompt
(window_summary.txt). The 16-token legs are not a decode benchmark: l1a and l1b differ 2.6x
(3.15 vs 8.15 tok/s) on the same boot with nearby hit rates, so their spread is cold-start noise.

Engine shape for that leg: 40 blocks (32 GDP, 8 DSA, 28 MoE, 4 dense), H=3072, 512 experts/MoE,
top-10, latent 768, hidden 4096, vocab 262144 (boot line, elog_w80k_measured.log; shape defaults
at nc_config.hpp:44-47 and :80-84). 28 MoE layers x 10 routed = 280 expert lookups per token.

Expert bytes, parsed from the GGUF tensor headers (not estimated): ffn_up_exps and ffn_down_exps
are 768x4096 and 4096x768 at Q4.25 (4.25 bpw). One expert range is 1,671,168 B = 1.594 MiB
(1.671 MB in decimal), and one expert blob for both ranges is 3,342,336 B = 3.188 MiB
(3.342 MB). Per tensor per layer that is 512 x 1,671,168 B = 816 MiB. This matches
journal/nemochonk_parallel_expert_io_prefetch_design_20261229.md:100-102.

Unit rule for this document: MiB where 1 MiB = 1,048,576 B, as that journal and the cross-card
document use. Every expert-volume figure below is in MiB; a decimal MB figure is said so.

2. WHAT THE WALL IS MADE OF

2.1 Misses per token, and the per-miss cost

The reported hit is decode-only, verified: eng.reset_stats() runs immediately before the decode
loop at nc_http_server.hpp:1081, and hit_pct is computed from eng.stats() after it at
nc_http_server.hpp:1311-1313. Prefill's counters are wiped by that reset, so 90.26% is the share
of decode lookups served from VRAM, not a prefill-weighted request average. Every hit figure in
legs_table.csv inherits the same property and is therefore usable here.

misses/token = 280 x (1 - hit). At 80k: 280 x 0.0974 = 27.3 misses per token carrying
27.3 x 3.188 = 87.0 MiB of expert reads, in 115.5 ms. That is 753 MiB/s of wall-equivalent
expert read. The 120k leg: 113.7 misses = 362 MiB per token in 552.5 ms = 656 MiB/s.

Straight fit over the six clean chunk-1024 legs (l1a, l1b, l1c, l1d, l8a, l8b), ms/token against
misses/token: slope 6.03 ms/miss, intercept -60.9 ms. Adding the 80k leg: slope 5.85,
intercept -51.2. The negative intercept is not physical: it says the fixed cost of a decode step
cannot be separated from this data, and the residual spread is 7-27 ms per leg. So the honest
statement is:

  marginal cost of one missed expert at decode: 4.2 to 6.0 ms (4.23 from the 592-token 80k
  leg directly, 5.9-6.0 from the 16-token legs), and the non-expert part of a decode step is
  below the resolution of every measurement on hand.

2.2 Everything else in a decode step is small by comparison

28 MoE layers x 4.2-6.0 ms = 118-168 ms against a measured 115.5 ms total. Within the error of
the fit, the whole decode wall at 80k is the per-layer expert work. That is also why kernel and
launch tuning has little to win today: the 28 per-layer cudaEventSynchronize(g.ev_router) calls
(nc_engine.cu:3031), the per-card cudaStreamSynchronize handoff at nc_engine.cu:7172-7179 (which
applies at chunk 1 too, because the loop runs for every gi > 0 before the block loop), and the
final stream sync at nc_engine.cu:7368 all sit inside the same 115.5 ms that the expert work
already fills.

It is worth being precise about what "expert work" means here, because it is not only disk. A miss
resolves to one of three things: a copy from the host arena, a run on the CPU pool, or a
read_expert_blob stream from the GGUF: the resident-vs-overflow split is made at
nc_engine.cu:3157-3166 (CPU group) and :3360-3361 (cold list), and the read itself runs at :3935.
Which one dominates is exactly what D0 measures; the 4.2-6.0 ms is the price of the whole chain,
whatever its mix.

2.3 Why the wall is a serial chain, not a bandwidth number

Routing is sequential: layer b+1's expert set is unknown until layer b's output exists, so no
read can be issued ahead of the router. In sync_and_dispatch_moe the plan is built after
cudaEventSynchronize(g.ev_router) (nc_engine.cu:3031), the cold list is filled at
nc_engine.cu:3360-3361, and the reads run serially inside the batch loop at
nc_engine.cu:3911-3989 (read_expert_blob at :3935, the H2D copies at :3962-3969, the
cudaStreamWaitEvent at :3974, the compute event at :3989).
The batch holds up to cold_stage_slots experts, but at 80k there is about one miss per layer
(27.3 misses over 28 layers), so there is nothing inside a layer to parallelise. The read is
one 3.188 MiB pread per layer, fully exposed.

Answer to "does batch decode read all streamed experts per token": yes, and it reads each one
once per pass, not once per token. The cold list is keyed by expert and carries the token list
(nc_engine.cu:3360-3361 pushes {e, toks}), and read_expert_blob is called once per expert per
batch (nc_engine.cu:3935; the same call serves promotions at :4082, whose H2D is :4086-4088).
This is the mechanism the whole speculation lever rests on: a verify pass of V tokens pays the
reads of the union of V token sets, not V times one set.

2.4 The slot ceiling, and why plain packing cannot reach the target

| boot | ctx | chunk | VRAM experts | of 14,336 | hit |
|---|---|---|---|---|---|
| b1_control (80k leg) | 393216 | 1024 | 6216 | 43.4% | 90.3% |
| b8_scope24 | 262144 | 1024 | 6636 | 46.3% | 86.4% |
| b2_chunk2048 | 393216 | 2048 | 5894 | 41.1% | 78.3% |
| b3_chunk4096 | 393216 | 4096 | 5222 | 36.4% | 71.4% |
| b4_chunk8192 | 393216 | 8192 | 3906 | 27.2% | 54.0% |
| b5a_ctx262144 | 262144 | 8192 | 4312 | 30.1% | 63.4% |
| b6_promote0_1024 | 262144 | 1024 | 6636 | 46.3% | 46.0% |
| b7_promote0_8192 | 262144 | 8192 | 4312 | 30.1% | 28.8% |

Read the promote 0 rows against the promote 3 rows and the mechanism behind the 90.3% is visible.
With no promotion, hit collapses to roughly the instance fraction (b6: 46.3% of instances, 46.0%
of lookups; b7: 30.1%, 28.8%). With promotion, the same slot counts reach 86.4% and 63.4%
(b8, b5a). So the high hit rate at the 80k anchor is bought by dynamic LRU promotion, not by the
packing, and the cost of that promotion is a read volume nobody has counted yet (3.3a).

The ceiling is what the slot count plus that concentration supports, and 90.3% is close to it:
a perfect hot-expert ordering at 6216 slots cannot reach 98%, and 98% is what 30 tok/s needs on
miss count alone (30 tok/s = 33.3 ms; at 4.2-6.0 ms per miss that is 5.6-7.9 misses = 97.2-98%
hit). Conclusion, arithmetic: no residency or packing change reaches 30 tok/s. The target needs
fewer misses per emitted token, not fewer misses per token.

Two supporting readings from the same table:
- promote=0 collapses hit, compared only within slot-matched pairs so no packing difference is
  smuggled into the reading:
  b8 vs b6, both 6636 instances, chunk 1024, ctx 262144, 8.2k prompt: hit 86.4 -> 46.0,
  tok/s 5.93 -> 3.29 (l8a vs l6a);
  b5a vs b7, both 4312 instances, chunk 8192, ctx 262144, 8.2k prompt: hit 63.4 -> 28.8,
  tok/s 2.09 -> 1.42 (l5a vs l7a).
  Promotion mode changes the hit rate by 34.6 points at 4312 slots (63.4 -> 28.8) and 40.4 points at
  6636 slots (86.4 -> 46.0), with the slot count held fixed, so the loss is the promotion mechanism
  itself, not a packing shortfall. 3.3a uses the same two slot-matched pairs, so no other comparison
  in this document rests on a mixed-context pair.
  The mechanism is skip_host_for_vram (nc_engine.cu:1853-1855, and the GGUF loader's copy at
  :2537-2539): it drops both the duplicate host copies and the LRU promotion source, so slots are
  handed out in load order with no heat (nc_assign_vram_peer_slots, nc_engine.hpp:574-618, uses
  hot_counts only when an eprof table is present). Note what that flag does and does not move: it
  frees host RAM, not VRAM. VRAM slots come from the free VRAM left after dense, KV and scratch,
  less the reserve (nc_engine.cu:6475-6490), so no amount of saved host RAM can buy a slot.
  Answer to the brief's promote-0 question: it is a RAM lever (host arena 18.30 -> 18.36 GiB with
  2,541 fewer duplicate copies, streamed 4,781 -> 1,803), and it is a decode regression of 1.5-1.8x
  at the slot-matched pairs: 1.80x at 6636 slots (5.93 -> 3.29 tok/s) and 1.47x at 4312 slots
  (2.09 -> 1.42 tok/s).
  It is not a decode lever and must not be adopted for TG.
- The 512 MiB post-load headroom gate is live and a reserve of 0.4 GiB failed it at 316/352 MiB
  (b5b_reserve04_gate_failure.txt). The default is 0.375 GiB = 384 MiB (nc_engine.hpp:45), so the
  headroom the brief's target would free depends on which MB is meant:
  300 MiB -> 84 MiB per card -> 26.3 more expert instances (84 / 3.188);
  300 MB decimal = 286.1 MiB -> 97.9 MiB per card -> 30.7 instances.
  Either way that is 0.18-0.21 points of instance coverage out of 14,336. At the b6 calibration one
  instance point is about one hit point, so 0.18-0.21 points is 0.5-0.6 of a miss out of 27.3, i.e.
  1.8-2.1% of the misses, i.e. about 1.9% faster at best (8.66 -> 8.8 tok/s). Not nothing, but two
  orders of magnitude short of the target, and it is blocked at chunk 8192 by a live gate while it
  spends the whole safety margin.
  Recommendation: reject it as a TG lever; keep the 512 gate.

3. LEVERS, RANKED, WITH ARITHMETIC

3.1 D0, first and blocking: a decode leg with the stats line that already exists

STRATA_NC_STREAM_STATS is read at nc_engine.cu:59 and the line is printed by print_stream_stats
(nc_engine.cu:2436-2462). It already separates cold_read_ms, h2d_copy_ms, gpu_sync_ms,
router_sync_ms, cpu_join_ms, promo_ms, promo_read_ms, read share and MiB/token. It prints one
line per forward call, so a decode request produces one line per token. The request-end line
reports lru_promotions and cpu_expert_misses among the NcStats counters (nc_http_server.hpp:1312-1328).

Nobody has run it on a decode-heavy leg. Until that is done, three things stay unknown and each
carries a lever:
- the split of the 4.2-6.0 ms per miss into disk read, PCIe H2D and compute -> decides D5 (3.4)
- how much of the read volume is promotion rather than cold miss -> decides D3 (3.3a)
- the union growth of a multi-token pass -> decides D2's gain (3.2), but needs one added stat (4.1)

This is free: no code change, no build. Cost: one boot and one 2048-token generation.
Value: it decides which of the three levers is worth building, which is the whole question.

3.2 D2 (main lever): more tokens per read set

Mechanism, already in the code: a verify pass of V tokens reads the union of the V routing sets
once per expert (2.3). For a pass of V tokens with acceptance k (tokens actually emitted) and
union growth g (missed experts in the union / missed experts of one token).

With per-token misses m, per-miss cost p ms, V tokens per pass and k emitted tokens per pass:

  ms per pass = m x g x p        (the union's misses, read once each)
  ms per emitted token = m x g x p / k
  gain over plain decode = (m x p) / (m x g x p / k) = k / g

So the gain is exactly k / g, independent of m and p. This is the only lever on this hardware
whose arithmetic can exceed 2x, because it divides a read the engine already pays once. It is
also the only one where the denominator depends on the drafter rather than on the wall.

The pass is capped at 6 rows, so V = 1 + drafts <= 6 and k <= 6 (established below). Table
(m = 27.3 at 80k, p = 4.23 ms, arithmetic; p cancels in k/g and is shown only to give tok/s):

| g (union growth) | V | k (emitted/pass) | k/g | ms/token at p=4.23 | tok/s |
|---|---|---|---|---|---|
| 1.0 | 1 | 1.0 (today) | 1.00 | 115.5 | 8.66 |
| 1.7 | 4 | 2.0 | 1.18 | 98 | 10.2 |
| 1.7 | 4 | 3.0 | 1.76 | 65.6 | 15.2 |
| 1.7 | 6 | 3.0 | 1.76 | 65.6 | 15.2 |
| 1.7 | 6 | 4.0 | 2.35 | 49.1 | 20.4 |
| 1.7 | 6 | 5.0 | 2.94 | 39.3 | 25.4 |
| 1.7 | 6 | 6.0 | 3.53 | 32.7 | 30.6 |
| 1.5 | 6 | 4.0 | 2.67 | 43.3 | 23.1 |
| 1.5 | 6 | 5.0 | 3.33 | 34.6 | 28.9 |

Naming, to avoid a counting error: V rows = 1 last token + V-1 drafts, so V=6 means 5 drafts, and
k=6 means all 5 drafts accepted plus the free last token; k=5 means 4 of 5 accepted.
Reading: at the 6-row cap, 30 tok/s from D2 alone needs all 5 drafts accepted (k=6) at g=1.7, or
4 of 5 (k=5) at g=1.5, which the table puts at 28.9 tok/s, just short. Both are optimistic for
free text, which is why D1 and D5 stay in the chain (3.8) rather than being dropped.

g is the number to measure, and it is measurable with one added stat (4.1). g=1.7 over 6 tokens
is an assumption for the table, not a fact; top-10 of 512 with power-law routing makes g well
below V, but how far below is unknown. This is the largest single unknown in the document.
One floor is certain: g >= 1, so k/g <= k and no acceptance rate can make D2 beat 6x, and g > 1
for any drafter whose tokens route differently from the last one.

Quality: exact and rounding-free for every drafter, because both verify paths are exact:
- greedy verify compares the draft against the target's own argmax and emits the target token on
  reject (nc_engine.cu:7760-7790), so the emitted sequence is the target's greedy sequence, byte
  for byte, whatever the drafter proposes.
- temperature > 0 uses nc_spec_verify_drafts (nc_sampling.hpp:151-152), exact by the argument in
  its header comment (:147-150), so the sampled distribution is the target's.
A bad drafter therefore costs time and cannot cost quality. That is the property the operator's
no-quality-loss constraint needs, and it holds for the suffix lookup, MTP and DFlash2 alike.

Draft sources, in order of availability:
(a) suffix lookup, --lookup N (nc_engine.hpp:60-61, nc_engine.cu:6614-6620, propose at :7715,
    accept bookkeeping at :7829). Host only, 0 B VRAM, already wired end to end. Fires on
    repeated material (JSON, tables, diffs, code) and rarely on fresh prose, so its k is
    workload-dependent and must be measured on the target workload before it is claimed.
(b) MTP head: blocked, see 3.5.
(c) DFlash2 drafter: present, second phase, see 3.6.

The two gates that block (a) today, both host-side and both cheap to move:
1. nc_max_verify_drafts returns min(requested, max_chunk - 1, live_cap = 5, rows - 1)
   (nc_verify_plan.hpp:97-100, live cap at :54, rows 16 at :23). --chunk is also the prefill chunk
   (nc_engine.hpp:40, nc_main.cpp:917), so drafts require --chunk >= 2, and raising --chunk to 2048
   or 8192 costs 10.4-12.0 points of hit going to 2048 and 34.7-36.3 going to 8192. Same-prompt 8k
   figures, which are the correct comparison: l1b 88.7 -> l2a 78.3 at 2048, l1b 88.7 -> l4a 54.0 at
   8192 (table 2.4). The b1 80k anchor's 90.3 at chunk 1024 would give 12.0/36.3, but that is a
   deeper prompt and is quoted only as the upper end, never as the 8k number. Decouple the verify
   width from the prefill chunk.
2. The 6-row hard bound does NOT move in this design. The pass runs last + drafts as one chunk and
   must fit the 6-row buffers: d_logits is 6 x vocab (nc_engine.cu:5945), d_argmax_id is 64 slots
   (:5946), and the T <= 6 conditions in run_dsa_mixer, run_gdp_mixer, queue_moe_router,
   queue_moe_shared and finish_moe_routed all assume 6 (nc_verify_plan.hpp:43-53), with the
   kernel-side Q8 fusion gates testing "T <= 6" independently (:50-52) and a static_assert that
   refuses a live cap above 5 (:56-58). So V <= 6 and at most 5 drafts.

Design: exact change is one option, NcEngineOpts::decode_verify (0 = off, default 0, byte-identical
when 0), used in place of opts_.max_chunk at all three call sites: the have_lookup test at
nc_engine.cu:7676, the depth clamp at :7677, and the lookup draft width at :7713. This uses the
width the 6-row buffers already allow without touching prefill chunk. Files: nc_engine.hpp
(option + default), nc_engine.cu (three sites), nc_main.cpp (flag + help). nc_verify_plan.hpp needs
no change and its static_asserts stay satisfied because the live cap stays 5.

Effort: small, no new kernels, no new math, no allocation change. Dependency: D0 to know what k and
g look like, nothing else. Widening past 6 rows is a separate, larger change (16-row logits and GDP
history allocations, wider Q8 image scratch, a larger lookup buffer, sliced lm_head) and is not
proposed here; it is the only path to V > 6 and must be its own design if 30 is not reached at V=6.

3.3 D1: residency at decode (small but exact and cheap)

Actionable, no code: boot chunk 1024 with a generated eprof hot table (--expert-profile auto is
already the default, nc_engine.hpp:51, resolved at nc_engine.cu:1193-1205, read at :6395 and
consumed at :6535), so the 6216 VRAM slots hold the hottest experts instead of load order. The
mechanism exists; the question is whether the 80k boot had a table (boot line says eprof=0).

Arithmetic bound, stated honestly: 6,216 VRAM instances is 43.4% of 14,336, yet the observed hit is
90.26%, so routing concentration already recovers most of what packing lost. What an ideal ordering
would add is the share of lookups whose expert is in the top-6,216 model-wide by heat, and that
number is not measured anywhere on this box. Its upper bound is the gap to 100%, i.e. 9.74 points,
which would be 27.3 -> 0 misses: not credible. As a planning figure: one point of hit is 2.8
misses, so a 1.75-point gain gives 27.3 - 1.75 x 2.8 = 22.4 misses -> 95.0 ms -> 10.5 tok/s
(+21%, multiplier 1.22); a 2-point gain gives 21.7 misses -> 91.6 ms -> 10.9 tok/s (+26%,
multiplier 1.26). Section 3.8 uses 1.26, the optimistic end, and says so. Either way this is a
planning assumption, not an arithmetic result, and must be replaced by the R1 measurement before
it is used in any claim. Exact, no quality impact.

One gap that must be closed before D1 is designed: the 8.66 tok/s anchor ran at max_ctx = 393216
(elog_w80k_measured.log), the W1 bundle at 262144. The chunk-1024 boots do not agree on instances:
b1 (ctx 393216, promote 3) 6216 against b8 (ctx 262144, promote 3, scope 24 GiB) 6636 and b6
(ctx 262144, promote 0) 6636. Promotion mode is not the cause and can be excluded, because the
promote=0 and promote=3 boots at the same context land on identical counts (b6 = b8 = 6636 at
chunk 1024; b7 = b5a = 4312 at chunk 8192). The cause is the boot's state before the expert pool is
sized: b1 reserves dense 3.75 + 4.56 GiB and kv+scratch 0.49 GiB against b6/b8's 3.12 + 3.93 and
0.47, and b4 reserves 3.75 + 4.60 and 3.50 against b7/b5a's 3.12 + 3.97 and 3.48. Slots are what
is left of free VRAM after that and the reserve (nc_engine.cu:6475-6490), so the 420 extra
instances at chunk 1024 (+2.9 points of instance coverage) trace to the smaller context and the
smaller dense reservation of the 262144 boots. Whether a promote=3 decode boot at 262144 therefore
carries 6636 slots is what R1 settles; the number is not a lever on its own and is not counted as
one here.

Secondary, same family: per-card slot balance. The loader gives each card what its free VRAM
allows (231 vs 213 slots/MoE in b1), and --vram-experts-gb is a single global value
(nc_engine.hpp:46), so the card with the short count cannot be topped up. Whether the 18-slot
difference costs hit depends on which card hosts which MoE layers, which this lane did not
determine. Mark unknown; measure from the per-card lines if D1 is pursued.

3.3a D3: promotion churn, a second read volume nobody has counted

Mechanism: a VRAM miss is either served from the host arena, served by the CPU pool, streamed
from the GGUF, or *promoted into VRAM by evicting another expert*. At decode T=1 the promotion
batch is clamped to one expert per layer per token (max_b = 1 at T < 32, nc_engine.cu:4047),
and each promotion is a full expert read (:4082) plus a 3.188 MiB H2D into the victim slot
(:4086-4088), from a ring of 8 pinned buffers at PROMO_RING. The trigger is
expert_hits[e] >= promote_thresh (nc_engine.cu:3167-3171, default 3 at nc_engine.hpp:50) with the
heat counters halved every 128 routed rows (nc_engine.cu:3077-3082).

Arithmetic, upper bound: 28 MoE layers x 1 promotion x 3.188 MiB = 89.3 MiB of extra reads per
token, against 87.0 MiB of cold misses at 80k (2.1). So promotion can double the decode read
volume, and it buys hit rate with it. Whether it does is measured, not argued: NcStats already
counts lru_promotions and NcStreamStats already separates promo_ms and promo_read_ms
(nc_engine.hpp:117, nc_engine.cu:2436-2462), and none of that has been reported for a decode leg.

Why this is worth a lever rather than a footnote:
- placement never changes arithmetic. The same MXFP4 bytes are read from VRAM, from the host
  arena, or through read_expert_blob with the same MXFP4-to-OCP conversion (nc_engine.cu:2464-2476)
  and the same kernels. Which copy runs is a performance decision only, so a policy change here is
  exact by construction and needs no rounding sign-off.
- the current policy evicts the least-recently-used slot below a clock cap without comparing the
  candidate's heat to the victim's (nc_engine.cu:4059-4074), and resets the candidate's counter to
  zero after promotion (:4093). A policy that promoted only when the candidate is hotter than the
  victim would keep the same residency with less churn.
- the measured promote=0 pairs set the brackets, slot-matched so only promotion mode differs: no
  promotion at all costs 34.6 points of hit at 4312 slots (b5a 63.4 -> b7 28.8) and 40.4 points at
  6636 slots (b8 86.4 -> b6 46.0), with decode falling to 1.42 and 3.29 tok/s. Full promotion as it
  is today is 5.93-8.66 tok/s. The room between them is promotion volume, and it is unmeasured.

Cost: read the two counters from D0 first. If lru_promotions per token is small (say under 5), the
whole volume is under 16 MiB/token and this lever is minor. If it is 15-28, it is the largest
single unexamined cost in the decode path and outranks D5.

Exact change, if the counters say so: compare candidate heat against victim last-use/heat in
launch_moe_promotions (nc_engine.cu:4043-4110), and stop resetting the counter to zero. Files:
nc_engine.cu only. Effort: small. Dependency: D0.

3.4 D5: the cost inside one miss (conditional on D0)

Per-miss p is 4.23-6.03 ms for 3.188 MiB. The drive itself does 1,326 MiB/s at one thread and
2,098 MiB/s at four in the expert-read pattern
(journal/nemochonk_parallel_expert_io_prefetch_design_20261229.md:197-198), i.e. 2.40 and 1.52 ms
for one expert blob. If D0 shows cold_read_ms close to the whole p, the read is at 49-57% of what
one thread can do and there is room. If D0 shows h2d_copy_ms or gpu_sync_ms holding part of it, this
lever is smaller and the PCIe/sync side is the one to fix.

Exact change, if it is the read: reuse the C1 read pool already designed in
journal/nemochonk_parallel_expert_io_prefetch_design_20261229.md section 4 (W workers, one
condition variable, no spinning) rather than writing a second one. For decode its shape changes:
at about one miss per layer there is no intra-layer parallelism, so the pool must be given the
next layer's likely misses (from the eprof/profile_hits history) or nothing. Prefetch of the true
next-layer set is impossible (2.3). Effort: medium. Dependency: D0, and honest expectations.

Do not expect the prefill design's 150-485 MiB/s -> drive-rate factor here: decode already runs
at 656-753 MiB/s wall-equivalent (2.1), which is 49-57% of the single-thread ceiling. The
remaining factor is at most 1.76x at the 80k anchor (1,326 / 753) and 2.02x at 120k, and only on
the read part; not the 4-14x the prefill design had room for.

3.5 MTP: blocked, and worth stating exactly why

- The shipped GGUF contains no MTP or NextN tensors. Parsed both shard headers: 40 blocks, and
  nemochonk.nextn_predict_layers is absent, so cfg.gguf_mtp_block stays -1 and cfg.has_mtp is
  false (nc_config.hpp:426 sets it false for GGUF; only the :586-588 test can set it true).
  Every boot line prints MTP=0 (elog_w80k_measured.log, b1..b9 engine logs).
- The default is off: NcEngineOpts::load_mtp = false (nc_engine.hpp:53).
- The only MTP weights on this box are Qwen3.8's 2560-dim block in /mnt/srcds/ai/mtp/, which does
  not match H=3072.
- Worse, even with weights, MTP self-disables in exactly this regime: mtp_eff_depth is forced to 0
  whenever stats_.cpu_expert_misses > 0 (nc_engine.cu:7847), and every streamed expert increments
  that counter (nc_engine.cu:3148, :3237). Depth 0 then means no drafts at all; the adaptive path
  retries one draft token only every 16 steps (nc_engine.cu:7680-7688).

So MTP is not a configuration change; it is new weights (operator-supplied) plus a change to the
miss gate at nc_engine.cu:7847. The precedent figures in the brief (d=2 about 1.1 GiB, 1.5-1.9x)
are for other models and must not be quoted as this model's gain. Design position: closed until
weights exist; when they do, the gate at :7847 must be replaced by something that measures the
drafter's own cost, not the general miss counter.

Quality note for the record: accept/reject in both paths is exact (nc_engine.cu:7760-7790 greedy,
nc_sampling.hpp speculative sampling), so a drafter that never accepts costs time and no quality.

3.6 DFlash2 drafter: second phase, after D2 proves k/g

The weights for this exact model are on this box (/mnt/srcds/ai/NemoChonk-Nano-95B-A7B-DFlash2/,
tap layers [0,10,19,29,39], block 16; the 15 draft slots are a property of the selector head,
journal/dflash2-selector-composition-2026-12-23.md:4, not of the model config), the device kernels
are compiled
(nc_engine.cu:6-16 include list, nc_dflash2_compose_device.cuh header comment says it is
build-wired but "not called by any engine runtime path yet"), and the seam is
--dflash2-draft-probe, which the CLI refuses with --bench (the refusal check is
nc_main.cpp:1054-1056; the help text at :220 states it) and requires N drafts for. Through
nc_max_verify_drafts, --chunk 1 yields 0 drafts
(nc_engine.cu:7677), so it needs the same decoupling as D2.

Position: do not start here. D2 with the suffix drafter answers the only question that matters
(k/g on the real workload) at a fraction of the effort, and if k/g is poor, no drafter will
save 30 tok/s.

3.7 Rejected with numbers

| item | why rejected |
|---|---|
| 300 MB VRAM free/card | 84 MiB/card (300 MiB) to 98 MiB/card (300 MB decimal) = 26-31 instances = 0.18-0.21 points of coverage = 1.8-2.1% of misses = about 1.9% faster at best, against a 3.5x gap; blocked at chunk 8192 (b5b: 316/352 MiB vs 512 gate); spends the safety margin |
| promote=0 for decode | slot-matched pairs only: hit 86.4 -> 46.0 at 6636 slots (5.93 -> 3.29 tok/s, l8a vs l6a) and 63.4 -> 28.8 at 4312 slots (2.09 -> 1.42 tok/s, l5a vs l7a) |
| kernel fusion / fewer launches as the main lever | the wall is filled by per-layer expert work at 80k (2.2); no launch-count evidence exists because no decode leg has been run with the stats line |
| CPU-pool threading or AVX2 tuning as a main lever | the pool only sees experts with no VRAM slot and no host copy, and at promote 3 the 80k boot had 4,781 streamed of which the cold list is what remains (2.4); its share of the 4.2-6.0 ms is unmeasured, so it cannot be ranked above D0 |
| --cuda-graph for decode on this box | refused by the engine: HIP without cudaEventRecordExternal disables it (nc_engine.cu:5118-5122), and ROCm 6.1.0's headers on this box do not define hipEventRecordExternal (strata/hip_compat/cuda_runtime.h:48-52 gates it at HIP >= 6.2) |
| quantising the expert read | MXFP4 at 4.25 bpw is already the packed format; a smaller format is a rounding change and needs operator sign-off |

3.8 Path to 30, arithmetic

How the multipliers compose: D1 and D3 move the miss and read volume (the denominator), D2
divides reads per emitted token (k/g), D5 moves the cost of each read. They are near-independent,
so the product is the estimate; the order of stacking does not matter.

| stack | product | tok/s | basis | established? |
|---|---|---|---|---|
| D1 + D2 (k/g 2.35) + D5 (1.30) | 1.26 x 2.35 x 1.30 | 33.3 | 3.3, 3.2, 3.4 | no: D1 assumed, D2 g assumed, D5 unmeasured |
| same, with D1 at +1.75 points (1.22) | 1.22 x 2.35 x 1.30 | 32.3 | 3.3 | the conservative D1 |
| D1 + D2 (k/g 2.94) + D5 (1.30) | 1.26 x 2.94 x 1.30 | 41.7 | same | no |
| D1 + D2 (k/g 2.35) + D3 (1.15) + D5 (1.30) | 1.26 x 2.35 x 1.15 x 1.30 | 38.3 | 3.3a | no |
| D2 alone at prose acceptance (k/g 1.18) | 1.18 | 10.2 | 3.2 | the case that fails |

Reading, plainly: no single lever on this list reaches 30, and D2 plus one other does not either.
The chain needs D2 at 4 of 5 drafts (k/g 2.35), D1's hit gain at 1.75-2 points, and most of D5's
read headroom, or D3 in place of part of D5. Everything in that sentence
is a measurement that has not been taken, which is the honest state of this design: the map is
arithmetic, the multipliers are not yet facts. Saying "30 is reachable" today would be a guess,
and this document does not make it.

4. MEASUREMENT PROTOCOL

4.1 Instrumentation additions, decode specific

The existing line (nc_engine.cu:2436-2462) is per forward call and already covers the request
level. Four things are missing and are needed before D2 can be judged:
1. unions per pass: unique missed experts per layer pass, and the token count in that pass. Without
   it, g in 3.2 is unmeasured and the whole lever is unquantified. Add to NcStreamStats and to
   print_stream_stats.
2. per-miss split already exists (cold_read_ms, h2d_copy_ms) but is only meaningful if emitted per
   call with T=1; confirm it is not aggregated across the whole request.
3. identification per miss: expert id, layer, host-resident vs past-the-budget. One line per
   batch, gated by the same env var, so a 2k-token run stays readable.
4. gpu idle inside a layer: time between ev_router ready and the cold batch launch, i.e. how much
   of p is host-side work rather than device or disk.

No implementation in this lane. These are asks, and (1) is a precondition for D2 being judgeable.

4.2 Test plan (project paths, no temp folders)

Every leg: 2048-token generation minimum (16-token legs are noise, section 1), STRATA_NC_STREAM_STATS=1,
one boot per arm, out/ directory per window with the boot log, the engine log, the scope sampler
and the legs table. Chunk 1024, ctx 262144, promote 3, reserve 0.375 unless the arm says otherwise.

| round | arms | prompt | purpose |
|---|---|---|---|
| R0 | baseline boot, stats on | 8k | the missing split, the promotion volume, and the counters behind D3 and D5. No code change |
| R1 | D1 eprof on / off, and ctx 262144 vs 393216 | 8k | the exact hit gain from hot ordering; the cause of the 6216 vs 6636 instance gap (3.3) |
| R2 | D2 decode_verify 0 / 4 / 6 with --lookup 3 | 8k | measures k and g, on the real workload |
| R2b | D3 promotion policy as measured in R0 demands | 8k | churn volume against hit rate; only if R0 shows a large lru_promotions count |
| R3 | winner of R2 vs R1+R2 | 16k | scaling with depth |
| R4 | winner of R3 vs R3+D5 | 8k, 16k | the read lever, only if R0 showed room |
| R5 | final candidate | 120k | the honest depth test; hit there was 59.4% and must be reported with it |

Gates unchanged and live: 2048 MiB minimum available, 512 MiB post-load VRAM headroom per card,
cgroup 22 GiB, Qwen4 prod on 8009 up and probed healthy before and after, game/borg accounting
named per window. Temp-0 sha reproducibility is checked on a warm engine only (rule 55).

5. RISKS

| risk | why it matters | mitigation |
|---|---|---|
| g is close to V | then D2's multiplier falls towards k/V, under 1 for prose acceptance, and the lever dies | measure g in R2 before building anything |
| per-miss time is mostly host work, not disk | D5's at most 1.76-2.0x evaporates and the ceiling moves to sync/fusion | R0 decides; do not build the read pool first |
| promotion churn is large | then a policy change must not cost hit rate, or it trades one wall for another | R2b measures both the churn and the hit together, never the churn alone |
| suffix lookup rarely fires on prose | k stays low; only structured output benefits | report k per workload; do not quote a prose number as general |
| verify pass raises VRAM pressure | a 6-token verify needs verify buffers and 6 positions of KV; at 262144 ctx the KV step is already large | allocate verify buffers from the decoupling option, not from --chunk; confirm headroom gate per arm |
| a later commit to nc_engine.cu | every line number here is against HEAD 8c93e80d98 and can move | re-verify every citation before implementing |
| prod 8009 lane conflicts | the box has one shared engine | one subagent at a time on prod; benchmarks only in agreed windows |

6. OPEN QUESTIONS FOR ORACLE

1. Is D2 (verify-width decoupling) authorised as the first build, given it needs no new weights
   and no rounding change, or must D0's stats run come first with no code change at all?
2. Is a new option (--decode-verify) acceptable, or does the Oracle prefer reusing --chunk with a
   documented cost, which would trade 10-12 points of hit at 2048 or 35-36 at 8192 for drafts?
3. For the union-growth stat (4.1): acceptable to add a per-batch line behind the existing env var,
   i.e. no new flag and no change to default output?
4. Is the suffix-lookup drafter's workload dependence acceptable as a claim, or must the R2 report
   include a prose-only and a structured-only leg separately before any number is quoted?
5. Does the Oracle agree that packing (300 MB/card, promote=0) is closed for TG on the measured
   numbers in 2.4 and 3.7, so that no further window time goes to it? If 300 MB means 286.1 MiB,
   the freed headroom is 98 MiB per card, still about 2% of speed, so the answer does not change.
6. MTP: confirm it stays closed until operator-supplied H=3072 weights exist, and that the
   miss-based gate at nc_engine.cu:7847 is in scope for change at that point.
7. D3 (promotion policy): is a placement-only policy change, which cannot alter a single output
   token, admissible without measurement of quality, or does the Oracle want the token-identity
   check run anyway as a guard against a latent indexing defect in the promotion path?
8. Order: does the Oracle want D0 to include the one union-growth stat (4.1 item 1), so a single
   boot answers every lever, at the cost of one small code change to a stats-only path?

7. STATUS AND NEXT ACTION

Nothing built, nothing booted, nothing committed.

The next action is R0: one boot, chunk 1024, ctx 262144, STRATA_NC_STREAM_STATS=1, an 8k prompt,
a 2048-token generation, one request. It needs no code, and it answers three of the four
open levers at once: the per-miss split (D5), the promotion volume (D3), and the miss and hit
counts that D1 and D2 are calibrated against. Only D2's union growth needs the one added stat.

The one thing this document does not and cannot say is that 30 tok/s is reachable. It says which
measurements decide it, in what order, and what each lever is worth in arithmetic once its input
is known.
