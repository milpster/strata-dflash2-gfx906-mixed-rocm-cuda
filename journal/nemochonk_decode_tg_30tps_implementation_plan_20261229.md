NemoChonk single-stream decode: implementation plan to 30 tok/s at 80k depth
date 2026-12-30, HEAD 84d8e9b0f7, branch nemochonk-merge. Every engine line number below is the WORKING TREE,
not HEAD: uncommitted work landed after 84d8e9b0f7 (--decode-verify, --decode-chunk, the
STRATA_NC_STREAM_STATS level rework, the --nc-read-ring pipeline), so nc_engine.cu reads 7,983 lines at HEAD
and 9,154 here. The numbers were re-read against that tree on this date and they move whenever it is edited;
re-anchor by the named symbol, never by counting lines.
status PLAN ONLY, read-only lane. No engine edit by this lane, no build, no GPU, nothing committed.
source journal/nemochonk_decode_tg_30tps_design_20261229.md (Oracle-approved design), this file is the
implementation form of it. Rule references are to the 73 operator rules.

TARGET, STATED AS ARITHMETIC
  30 tok/s = 33.33 ms per token. The 80k anchor is 8.66 tok/s = 115.5 ms per token, 27.3 expert misses per
  token, 87.0 MiB read per token, marginal 4.2-6.0 ms per missed expert (3.188 MiB blob).
  Required multiplier 115.5 / 33.33 = 3.47x. No single lever on the list reaches it: the only >2x mechanism is
  D2 (k/g), and D2 at realistic prose acceptance is k/g 1.18 = 10.2 tok/s (design 3.2, 3.8). The chain is
  D1 x D2 x D5 = 1.26 x 2.35 x 1.30 = 3.85 (33.3 tok/s), with D3 (1.15) as the substitute for part of D5.
  Every multiplier in that product is still a measurement that has not been taken. This plan builds the
  measurements and the levers in the order that lets each one be judged or thrown away cheaply.

1. STEP 0, THE DECODE TIMER (do this first, no accelerator work)

1.1 Why step 0 is a code change and not a flag
  STRATA_NC_STREAM_STATS already exists, as a level rather than a switch (nc_stream_stats_level,
  nc_engine.cu:57-93: 0 off, 1 the [nc-stream] line, 2 adds [nc-trunk] and [nc-moe], 3 the sampled trunk
  split), and the print exists (print_stream_stats, nc_engine.cu:2732-2897). Decode is silently excluded by
  two lines:
    8178  const bool stream_stats_on = impl_->stream_stats.enabled && T > 1;
    8186-8188  else if (impl_->stream_stats.enabled && impl_->stream_stats.active && T == 1)
                   impl_->stream_stats.active = false;
  So a decode call (T == 1) never reaches the print at 8518-8521. That is the whole reason no decode leg has
  ever reported a phase split. The same gate is repeated for the layer-major pass at :8539-8540, which has no
  unguard clause of its own, so a super-chunk boot needs its own line there or its decode legs stay silent.

1.2 Second defect, per-call deltas
  print_stream_stats computes its volumes from s.bytes_start / s.rchar_start / s.t_start_ms, all set once in
  NcStreamStats::begin (nc_engine.cu:235-253) and used at :2734-2738. With the gate lifted, one line per token
  would print request-cumulative numbers, not per-token numbers. The timer therefore needs a call-side mark.

1.3 Exact edits
  a) nc_engine.cu:196-254, NcStreamStats: add
       double   call_mark_ms;
       uint64_t call_mark_bytes, call_mark_rchar;
       uint64_t misses_call;        // cpu_expert_misses delta this call
       uint64_t promo_call;         // lru_promotions delta this call
       uint64_t union_experts;      // unique missed experts summed over layer passes this call
       uint64_t union_passes;       // layer passes in this call
       uint64_t miss_tokens;        // T summed over those passes
       uint64_t cold_experts_call;  // cold_experts delta this call (per-token, not request-cumulative)
       double   cold_wait_ms;       // cold read start minus the ev_router wait inside the same layer
     and set them in begin() beside the accumulator reset at :244.
  b) nc_engine.cu:8178, the gate. Keep the old behaviour byte-identical when the new variable is unset:
       static const bool st_dec = getenv STRATA_NC_STREAM_STATS_DECODE non-null and not '0';
       const bool stream_stats_on = impl_->stream_stats.enabled && (T > 1 || st_dec);
     and guard 8186-8188 with !st_dec so the request window is no longer force-closed under the decode arm.
     :8539 in forward_superchunk takes the same "|| st_dec", for the same reason.
  c) nc_engine.cu:8183-8188, after begin(): record call_mark_ms / call_mark_bytes / call_mark_rchar and the
     NcStats deltas (existing members cpu_expert_misses nc_engine.hpp:130, lru_promotions :131,
     host_file_stream_bytes :143), so the per-call line is a delta and not a cumulative total.
  d) nc_engine.cu:2732-2897, print_stream_stats. It takes const NcStats& st at :2732 and reads it for the
     request counters, and it already reaches stream_stats through s = stream_stats (:2733), so the new
     per-call counters are fields on NcStreamStats from a), NOT new NcStats members: NcStats keeps only the
     cumulative cpu_expert_misses / lru_promotions / host_file_stream_bytes that the delta is taken from.
     When st_dec, print a second line prefixed "[nc-decode]" with
     call_wall_ms, misses_call, promo_call, cold_experts_call, union_experts/union_passes, g = union_experts /
     (misses per pass at T=1), volume MiB per token, and the existing seven phase accumulators rebased to the
     call mark. Keep the existing "[nc-stream]" line exactly as it is.
  e) TWO count sites, because T=1 and T>1 do not share a branch. plan.use_grouped_gpu is (T > 1 || sc_rows > 0)
     (:3613), so a decode call takes the packet branch at :3639-3753 and never reaches the bucket build:
       T == 1, nc_engine.cu:3709-3737 (the else of the slot / peer-slot test, whose miss is
       stats.cpu_expert_misses++ at :3710): between the end of the k-loop at :3736 and plan.n_gpu_tasks = gcnt
       at :3737, count plan.cpu_groups.size() + plan.cold_pcie.size() into union_experts, union_passes += 1,
       miss_tokens += T. Both lists are filled there, host-resident at :3723 and past-budget at :3727, and
       cpu_buckets is not touched on this branch (the grouped branch clears and fills it at :3785-3812).
       T > 1, nc_engine.cu:3811-3842 (end of the bucket build, before promote candidates are taken): count the
       non-empty cpu_buckets entries into union_experts, union_passes += 1, miss_tokens += T. Every miss of the
       pass is in cpu_buckets by then (:3811-3812) and plan.cold_pcie is still empty there (cleared at :3591,
       filled only later by the emission loop at :3941-3952), so the bucket count is the whole union of the
       pass. Adding plan.cold_pcie.size() at this site is a no-op; do not double count.
     Keep one counting helper called from both sites so the two can never drift. These two are the only points
     where the union of one pass is complete and cheap to count; no later site sees the finished list without
     re-walking it.
  f) cold_wait_ms, two brackets, both inside the per-expert pread of the batch:
       nc_engine.cu:4592-4604, the per-batch head: the cudaEventSynchronize(g.ev_cold_compute[buf]) at :4602 is
       the batch wait, already booked into gpu_sync_ms at :4603. :4654 is only the for (int si) header, not a
       timed site.
       nc_engine.cu:4665-4671, the per-expert mark: t is taken at :4667, read_expert_blob runs at :4668 and the
       delta is booked as cold_read_ms at :4669. The whole bracket sits under `if (!piped)` (:4665): with
       --nc-read-ring armed the readers do the read and cold_read_ms stays 0 for that batch, so the D5 decode
       leg must run the ring off (--nc-read-pipeline 0 on an allocated ring, nc_main.cpp:983). cold_wait_ms is
       the host gap from the router wait in sync_and_dispatch_moe (:3580, booked router_sync_ms at :3581) to
       the t at :4667, and it must exclude the read itself and the H2D block at :4705-4723, which is already
       h2d_copy_ms (:4722).
     Do not add the :4705-4723 H2D block to cold_wait_ms; it is a second, already-counted phase.
  Files: nc_engine.cu only. Flags: one new env var, default off. Effort: small. Exactness: none touched, the
  print is stderr only and runs under a gate that is off by default, so the default path stays byte-identical.

1.4 What the timer must answer, and which lever each answer decides
  question                                                    decides
  lru_promotions per token and promo_read_ms share            D3 (design 3.3a) - under 5 per token, D3 is minor
  cold_read_ms against wall per token                         D5 (design 3.4) - is the read at 49-57 percent of
                                                              the 1,326 MiB/s single-thread ceiling
  cpu_join_ms against cold_read_ms                            D5 shape at T=1: host-resident misses are
                                                              emitted into plan.cpu_groups at nc_engine.cu:3711-3723
                                                              (packet branch) and for T>1 at :3982-3998 (grouped
                                                              branch), joined in the pool with cpu_join_ms booked
                                                              at :4485 and :4790; past-budget misses are pread
                                                              (:4654-4700). Only the pread is D5
  union_experts / misses per pass                             D2's denominator g, unmeasured today
  cold_wait_ms                                                whether part of p is host work, not disk or device

  Reading g needs a multi-token pass, which is what --decode-verify produces. So step 0 as run today reports
  misses, promotion volume and the phase split (D3, D5, and the D0 baseline); g comes from the same line once
  the D2 arm is booted, with no second timer.

2. D2, decode verify width (the main lever, build second, after the timer)

2.1 Mechanism, already in the code
  A verify pass of V rows reads the union of the V token routing sets once per expert, because the cold list is
  keyed by expert with a token list (nc_engine.cu:3727 in the decode branch, :3941-3952 in the grouped
  branch, and the read at :4668 with the per-token list emitted at :4676-4699).
  Per-token cost is m x g x p / k, so the gain is exactly k / g and p cancels. V <= 6, k <= 6.

2.2 The gate that blocked it, and what landed instead
  The landings are in the working tree, not at HEAD, so this section describes shipped code.
  nc_max_verify_drafts(requested, max_chunk, live_cap) returns min(requested, max_chunk - 1, 5, rows - 1)
  (nc_verify_plan.hpp:97-100; live cap 5 at :54; rows 16 at :23; static_assert at :58-59 pins the live cap at
  5 while the 6-row buffers are what actually bound a pass). The bucket path never runs at T == 1, so today
  the only call that reaches it is step_mtp_impl, and opts_.max_chunk there is the resolved chunk, not the
  flag's value (load overwrites it with Tmax at nc_engine.cu:6325, and --decode-chunk can raise Tmax first at
  :6323-6324). Drafting on the prefill chunk alone therefore needs --chunk >= 2, and raising --chunk costs
  10.4-12.0 points of hit at 2048 and 34.7-36.3 at 8192 (same-prompt 8k pairs l1b 88.7 -> l2a 78.3 and l1b
  88.7 -> l4a 54.0, table 2.4 of the design).

  Three pieces landed to decouple it. Do not re-add them; use them.
  a) opts_.decode_verify (nc_engine.hpp:68-71) and opts_.decode_chunk (nc_engine.hpp:72-75), both default 0.
     0 on --decode-verify means off: no draft is requested and the stage expression is exactly today's.
     0 on --decode-chunk means the prefill chunk, i.e. today's forward bound.
  b) --decode-verify N and --decode-chunk N, help at nc_main.cpp:239-243, parsers at :1042-1061. The shipped
     ranges are 0..5 for --decode-verify (refused above the live cap with exit 2, :1044-1049) and 0..8192 for
     --decode-chunk (:1054-1059). 5 is the live draft cap, so the flag never asks for more than the buffers
     hold; there is no 6 to accept. Do not widen it here.
  c) nc_resolve_verify_drafts (nc_verify_plan.hpp:105-108) and nc_decode_verify_width (:114-116), with cases
     7a/7b/7c already covering both (test_verify_plan.cpp:228-334).

2.3 How the width resolves, as shipped
  One width is resolved in step_mtp_impl and read by all three caps:
    vchunk = nc_decode_verify_width(opts_.decode_chunk, opts_.max_chunk);                       // :8842
    geom   = min(nc_max_verify_drafts_live, max(0, opts_.max_ctx - cur_pos_ - 1));              // :8843
    depth  = min(depth, geom);                                                                 // :8844
    dec_w  = (opts_.decode_verify > 0) ? nc_resolve_verify_drafts(opts_.decode_verify, vchunk) : 0;  // :8845
    look_d = max(nc_max_verify_drafts(opts_.lookup_max_t, vchunk), dec_w);                      // :8846
    have_lookup = (impl_->suffix_drafter && opts_.lookup_min_match > 0 && look_d >= 1);         // :8847
    depth  = max(nc_max_verify_drafts(depth, vchunk), min(dec_w, geom));                        // :8848
  and the lookup proposal is capped at the live cap at :8884 (std::clamp(look_d, 1,
  nc_max_verify_drafts_live)). forward_tokens runs the same width as its loop bound inside a verify window:
  fwd = (T <= nc_verify_legacy_rows) ? nc_decode_verify_width(opts_.decode_chunk, opts_.max_chunk)
  : opts_.max_chunk (:8194-8195), used at :8198.

  THE INVARIANT IS NOT "vw <= max_chunk", and the width is NOT bounded by the prefill chunk either.
  nc_decode_verify_width returns max(decode_chunk, max_chunk) when --decode-chunk is set, so the width can
  and does exceed the prefill chunk. What holds is that the loop bound and the cap width are the same
  number: vchunk == fwd for every T inside a verify window, because both are one call to
  nc_decode_verify_width on the same two opts. A pass is never split, with one condition on the chunk:
  forward_tokens would need T > fwd to split it, and a verify window is at most 6 rows, so the one-chunk
  rule needs fwd >= 6, which holds only when the resolved chunk is at least 6. Load caps the raise from
  --decode-chunk at the 6-row window (Tmax >= min(decode_chunk, 6) at :6323-6324), but --chunk itself sets
  the floor: --chunk 1..5 leaves fwd 1..5 and a 6-row window is then split. The arms in section 7 boot a
  chunk of 1024, so fwd is 1024 and the rule holds with slack.
  The one-chunk rule is nc_verify_plan.hpp:89-96: a pass split across two chunks restarts the GDP history
  at slot 0, so a width above the loop bound would corrupt the pass. Equality of the two numbers is what
  enforces it, at the one function both sites call.
  Files: already landed. No further edit is needed for D2's width. Effort: none; this section is the record of
  what the arms in section 7 exercise.

2.4 What the existing 6-row path already guarantees, so nothing else is needed
  d_logits is 6 x vocab (nc_engine.cu:6888), d_argmax_id and d_argmax_val are 64 slots (:6889-6890), the Q8
  activation image is 6 columns (:6573-6574), the head GEMM takes the fused Q8 only when chunk <= 6 (:8419)
  and the verify head the same when Vlen <= 6 (:8953). The verify pass itself is forward_tokens over
  [last, draft...] at :8945 with the final sync deferred (:8944), rollback after :9023.

2.5 Exactness
  Exact, no rounding, no rule-72 sign-off. Greedy verify compares each draft against the target argmax and
  emits the target token on reject (nc_engine.cu:8966-8991); temperature > 0 goes through
  nc_spec_verify_drafts (nc_engine.cu:8992, nc_sampling.hpp:152-170), exact by its own header argument. A bad
  drafter therefore costs time and cannot cost quality. That is the property the no-quality-loss constraint
  needs and it holds for the suffix lookup, MTP and DFlash2 alike.


2.6 Gain per token, and the one number it depends on
  gain = k / g, table from design 3.2 at m 27.3 and p 4.23 ms:
    g 1.0, V1, k1    1.00   115.5 ms   8.66 tok/s   (today)
    g 1.7, V4, k2    1.18    98.0 ms  10.2  tok/s
    g 1.7, V6, k4    2.35    49.1 ms  20.4  tok/s
    g 1.7, V6, k5    2.94    39.3 ms  25.4  tok/s
    g 1.5, V6, k5    3.33    34.6 ms  28.9  tok/s
  30 tok/s from D2 alone needs all 5 drafts accepted at g 1.7, or 4 of 5 at g 1.5, which lands at 28.9 and
  falls short. V6 in that table is the 6-row window (5 drafts plus the base row), which is what a
  --lookup-max-t 5 or --decode-verify 5 boot reaches; there is no wider arm. g is the largest unknown in the
  whole plan and the timer in section 1 reports it.

2.7 Memory, VRAM, host
  Zero delta. The verify pass reuses d_logits (6 rows already allocated), the 64-slot argmax buffers, the
  6-column Q8 image and the existing GDP history ring (sized for the same 6 rows). --decode-chunk can raise the
  resolved chunk at load (nc_engine.cu:6323-6325), and that raise is capped at the 6-row verify window, so the
  extra rows are the block's Tmax-sized buffers only and never a new 6-row allocation. Host: none.

2.8 Draft source for the first arm
  Suffix lookup, --lookup 3 (nc_engine.hpp:66-67, built at nc_engine.cu:7669-7675, in step_mtp_impl proposed
  at nc_engine.cu:8883-8893 and accepted at nc_engine.cu:8961-8965). Host only, 0 B VRAM, already wired end
  end, and it needs no MTP weights.
  With no MTP loaded and no lookup hit the step degenerates to one token (nc_engine.cu:8859-8868), so k is
  1 + accepted and the arm is always valid.

2.9 Dependencies and stay-out-of-the-way
  Depends on nothing but the boot. Must not collide with the elastic/superchunk option refusals
  (nc_engine.cu:6339-6375) - decode_verify is not in that list and does not touch them. MTP stays closed: no
  NextN tensors in the pack, cfg.has_mtp false, and mtp_eff_depth is forced to 0 when cpu_expert_misses > 0
  (nc_engine.cu:9018). DFlash2 needs the same width decoupling (nc_engine.cu:8842) and is phase two.

3. D1, hot-expert residency at decode (build third, mostly a boot)

3.1 Mechanism, all present
  The loader already orders VRAM slots by a hot table when one is present: resolve_eprof_path
  auto, nc_engine.hpp:57), read at nc_engine.cu:7427 into eprof_counts, and the per-layer pointer handed to
  the placed loader at nc_engine.cu:7588-7595. profile_hits is accumulated live at nc_engine.cu:3661 and
  :3798 and merged back into the file at request end with 7/8 decay (nc_engine.cu:4993-5010).
  --expert-profile is parsed at nc_main.cpp:1011 (help nc_main.cpp:167).

3.2 The one open fact
  The 8.66 tok/s anchor booted with no table (boot line eprof=0, out/nemochonk_window_20261228_80k_infill_
  1024_decode/window_summary.txt), so its 6,216 VRAM instances are in load order. What hot ordering would add
  is the share of lookups whose expert is in the top-6,216 by heat; that is not measured anywhere on this box.

3.3 Steps, no code change
  a) Run one decode leg with prefix checkpointing so the process writes the eprof on unload (:4993-5010).
     Confirm the file exists and its header is NCEPROF1 (:1502-1507).
  b) Reboot with the same chunk, ctx, promote and reserve, and the table now present. Read the eprof flag on
     the boot line and the per-card instance counts.
  c) Legs: with table and without, same prompt, same seed, 2048 tokens.
  Caution, from the design: the anchor boot used max_ctx 393216 while the W1 bundle used 262144, and the
  instance count differs (6,216 vs 6,636) because slots are what is left of free VRAM after the dense and KV
  reservation and the 0.375 GiB reserve (nc_engine.cu:7507-7522). Promotion mode is excluded as the cause
  context, same count at promote 0 and 3). Fix ctx and reserve across the pair or the comparison is void.

3.4 Gain per token, and its honesty
  One point of hit is 2.8 misses (27.3 misses at 90.26 percent of 280 lookups per token). A 1.75-point gain is
  22.4 misses = 94.8 ms = 10.55 tok/s (1.22x); 2 points is 21.7 misses = 91.8 ms = 10.9 tok/s (1.26x). The
  upper bound is the 9.74-point gap to 100 percent, which is not credible. Treat 1.22-1.26 as a planning
  assumption until the pair is run.

3.5 Exactness, memory
  Exact: ordering changes which copy of the same MXFP4 bytes the kernels read, never the arithmetic (the same
  conversion at nc_engine.cu:2917-2919 and the same kernels run for VRAM, host arena and streamed). Zero
  quality risk, no rule-72 sign-off. VRAM: not a delta, the same slot count holds a different expert set. Host:
  none; the eprof file is num_moe_layers x num_experts x 8 B plus a 16 B header (write_eprof_file
  :1496-1513, the table sized at :4994, num_moe_layers x num_experts, not the host-resident count). For 28
  MoE layers x 512 experts that is 28 x 512 x 8 + 16 = 114,704 B = 112.0 KiB.

4. D3, promotion policy (build fourth, only if the timer says the volume is large)

4.1 Mechanism and the two defects
  At T < 32 the batch is clamped to one expert per layer per token (nc_engine.cu:4820), so a decode token can
  promote up to one expert in each of 28 MoE layers: 28 x 3.188 = 89.3 MiB of reads per token against the
  87.0 MiB of cold misses at 80k, i.e. promotion can double the decode read volume. The victim is the least
  recently used slot below a clock cap, with no comparison against the candidate's own heat
  (nc_engine.cu:4831-4845), and the candidate's counter is then reset to zero (:4866), which loses the evidence
  that it is hot.

4.2 Exact edits, nc_engine.cu only
  a) 4831-4845: keep the empty-slot first pass, then for the LRU pass compute the victim's heat
     (m.expert_hits[m.slot_to_expert[victim_slot]]) and take it as an additional bound on best_ts.
  b) 4846: if the best candidate's heat does not exceed the victim's heat, skip this promotion for this token
     (break) instead of evicting. Cheapest form that keeps residency identical and cuts churn.
  c) 4866: replace the reset-to-zero with a decrement of promote_thresh, or with keeping the counter, so a
     promoted expert is not immediately re-eligible.
  No kernel change, no allocation change.

4.3 Gain, exactness, memory
  Gain band from the slot-matched promote=0 pairs: no promotion at all costs 34.6 points of hit at 4,312 slots
  (63.4 -> 28.8) and 40.4 points at 6,636 (86.4 -> 46.0), taking decode to 1.42 and 3.29 tok/s, while today's
  full promotion gives 5.93-8.66. The room between those two is promotion volume, and a partial-churn policy
  should recover a fraction of it; the design carries 1.15 as a planning figure only.
  Exact by construction: placement never changes arithmetic, so no rounding sign-off. VRAM unchanged; the
  saving is reads, not bytes held.

5. D5, the cost inside one miss (build fifth, conditional on the timer AND on the design's A1 gate)

5.1 What the timer must show first
  If cold_read_ms is close to the whole p, the read is at 49-57 percent of the 1,326 MiB/s single-thread
  ceiling and there is room. Two cautions on that ceiling:
   - The 1,326 MiB/s (1 thread) and 2,098 MiB/s (4 threads) figures are at design :197-198, but the design's
     own note at :200-207 says the measuring script's stdout was never persisted, so both are unlogged lane
     measurements. Re-run out/nemochonk_io_investigation_20261229/idle_disk_read_scaling.py inside the window,
     log its output, and use that result; until then treat both ceilings as provisional.
   - The design's gain figure for D5 (:312-337, 4.4) is computed from those two numbers, so a re-run changes
     the gain band too, not only the share quoted above.
  No D5 work and no D5 claim before that re-run. If h2d_copy_ms or cold_wait_ms holds the time, fix that
  instead and drop D5.

5.2 Exact edits, reuse the designed pool, do not write a second one
  a) nc_engine.cu:4654-4700, the cold batch loop, is serial per expert and already writes each expert to its
     own slice of the pinned stage (off = si * m.eb.total(), :4661) and its own slice of the device mirror
     (d_stage_base + off, :4672). Disjoint destinations mean W workers can pread concurrently into the same
     buffers with no extra staging memory. Parallelise this loop with the C1 pool (W workers, one condition
     variable, no spinning, default W 4, clamped 1..8, journal/nemochonk_parallel_expert_io_prefetch_design_
     20261229.md:407). That pool is NOT approved work: the design carries it as conditional priority 3
     (:19, :43, :375-379, "build this only if A1 shows s >= 0.3 or the read on the critical path"), and its
     only home in the design is that conditional section, not a section 4 heading. So D5's entry condition is
     A1 (this plan's step 0) measured first, and the read share s it produces must clear that gate; the design's
     gain figure depends on it.
  b) nc_engine.cu:4855, the promotion read: same treatment, one pinned buffer per PROMO_RING entry (8 entries,
     allocated at :7000-7006; PROMO_RING is a size at :694, not a line), but only after the timer shows the
     promotion volume is worth it. Same A1 gate as a).
  c) Guard at :4036 stays: a streamed expert with no cold stage still fails before any asynchronous work.
  Note the T=1 shape: host-resident misses are emitted into plan.cpu_groups (:3711-3723 in the packet branch a
  decode call really takes; :3982-3998 is the grouped branch for T>1) and run in the AVX2 pool, with
  cpu_join_ms booked at :4485 (super-chunk windows) and :4790 (chunk-major join); past-budget ones are pread
  (:4654-4700). Only the pread is D5. plan.n_gpu_tasks is set at :3996-4003 in the grouped branch only. Do not
  mix the two in one claim.

5.3 Gain, exactness, memory
  Ceiling at the 80k anchor is 1,326 / 753 = 1.76x and at 120k 2.02x, on the read part only; the design carries
  1.30. Both numbers ride on the unlogged 1,326/2,098 MiB/s figures (5.1), so re-derive them from the in-window
  re-run before the band is judged. Exact, bytes identical, no sign-off. Memory: no new buffers; W worker
  threads and the existing pool.

6. ORDER, DEPENDENCIES, AND WHAT EACH STEP BUYS

  step  what                                   needs                      buys
  0     decode timer, section 1                 nothing                    the phase split, promotion volume,
                                                                           the D0 baseline, and g once D2 exists
  1     D2 width, section 2                     a boot only, the flag      k/g 1.18-2.35 measured on the workload
  2     D1 table, section 3                     step 0 or 1 to write it    +1.22-1.26x, exact
  3     D3 policy, section 4                    step 0 says volume is big  + up to 1.15x, exact
  4     D5 read pool, section 5                 step 0 says the read is it + up to 1.30-1.76x on the read part,
                                                AND the design's A1 gate clears (s >= 0.3), AND the disk
                                                rates are re-measured and logged in this window (5.1)

  Rationale for the order: D2 is the only lever with >2x arithmetic and the only one whose denominator is a
  measurement rather than a wall; D1 is nearly free and exact; D3 and D5 are both conditional on one number
  each that step 0 produces. Building D3 or D5 before step 0 risks spending a medium effort on the smaller of
  two costs.

7. ONE MEASUREMENT WINDOW, DECODE BUNDLED WITH PREFILL

  Window name decode_tg_levers_step0_and_d2. Conventions that hold for every leg (project paths, rule 8):
  port 8010, lock /mnt/srcds/Strata/run/gfx906-window-owner.lock, evidence under
  out/nemochonk_window_20261229_decode_tg_levers/, one boot per arm, cached_tokens 0 asserted per leg.
  Reuse the existing harness rather than writing new ones (rule 30, 62): out/nemochonk_window_20261229_
  nemochonk_superchunk_stream_stats_and_rocblas_table_w2/ run_boot.sh, check_boot.sh, run_leg.sh,
  run_gate_monitor.sh, run_scope_snapshot.sh, run_state_snapshot.sh. run_leg.sh already records rchar,
  read_bytes, MemAvailable, ttfb and wall per leg (:7-40), which is what the read accounting needs.

  leg  arm                                          prompt   gen   purpose
  a0   control boot, STRATA_NC_STREAM_STATS_DECODE 8.0k     2048  D0 phase split, promotion volume, hit, tok/s
  a1   a0 boot, --lookup 3 --lookup-max-t 1       8.0k     2048  V=2, narrowest drafting arm against a0
  a2   a0 boot, --lookup 3 --lookup-max-t 3       8.0k     2048  V=4, k and g
  a3   a0 boot, --lookup 3 --lookup-max-t 5       8.0k     2048  V=6, k and g; the D2 answer here
  a4   eprof boot (table written by a3 unload)     8.0k     2048  D1 with and without, ctx and reserve pinned
  p1   same boot as a3, long prompt                80k      512   depth check, expected 8.66 -> k/g at 80k

  Why the width is set by --lookup-max-t and not by --decode-verify: look_d takes the MAX of the lookup bound
  and dec_w (nc_engine.cu:8846), and opts_.lookup_max_t defaults to 5 (nc_engine.hpp:67), so a boot with
  --lookup 3 and no --lookup-max-t gets look_d = 5 whatever --decode-verify says. The lookup then proposes up
  to max_l = clamp(look_d, 1, 5) drafts (nc_engine.cu:8884) and the pass is Vlen = 1 + drafts (nc_engine.cu:
  8939-8941), so all three arms would run V up to 6 and the width ladder would be lost. --decode-verify only
  raises dec_w (nc_engine.cu:8845), so it cannot narrow a lookup pass either. --lookup-max-t 0 is not the way
  out: nc_max_verify_drafts returns 0 at requested 0 (nc_verify_plan.hpp:97-100), which turns have_lookup off
  (nc_engine.cu:8847) and leaves the leg measuring no drafting at all. The parser range-checks nothing
  (nc_main.cpp:1041, atoi), so the live cap of 5 (nc_verify_plan.hpp:54) is what bounds these arms, not the
  help text (nc_main.cpp:238). Boot chunk is 1024, so vchunk is 1024 and the lookup bound is the binding one.

  Cost per leg, from measured data: 8.0k prefill at the measured 74.8 tok/s is about 107 s; 2048 decode at
  8.66 tok/s is about 236 s and falls with k/g, so 3-6 min per decode leg plus the boot. p1 reuses the 80k
  prompt from out/nemochonk_window_20261228_80k_infill_1024_decode/prompt_80k.json (80,005 tokens, verified
  with the project tokenizer) and costs about 18 min of prefill, so it is one leg, not an arm.
  A prefill leg on the same boot is free evidence and goes in the same window: record pp tok/s from the same
  request line (nc_http_server.hpp:1306-1310) so prefill is not measured in a second window under different
  box state.

  One non-model step belongs in the same window, before any D5 judgement: run
  out/nemochonk_io_investigation_20261229/idle_disk_read_scaling.py on the idle drive at 1, 2, 4 and 8 threads,
  save its stdout under out/nemochonk_window_20261229_decode_tg_levers/, and use those rates. The 1,326 and
  2,098 MiB/s figures the design's D5 gain rests on were never logged (design :200-207). This is a disk-only
  step, so it runs before the first boot and again after the last stop, while the cards are idle.

  Gates live through the whole window, checked by run_gate_monitor.sh: 2048 MiB minimum available, 512 MiB
  post-load VRAM headroom per card, cgroup cap 22 GiB with swap.max 0, engine VmSwap 0, prod Qwen4 on :8009
  up and probed healthy before the first boot and after the last stop, game and neighbouring-lane processes
  named in the window summary. Boot shape: chunk 1024, ctx 262144, promote 3, reserve 0.375 (0.375 GiB,
  nc_engine.hpp:51), --host-experts-gb 22, --host-total-gb set to the planned total. The decode arms need no
  --decode-chunk: chunk 1024 already exceeds every verify window, so vchunk == 1024 and the one-chunk rule
  (2.3) is satisfied with slack. Run the decode arms with the read ring off (--nc-read-pipeline 0 after an
  allocated ring, nc_main.cpp:983) or a1-a3 measure the readers instead of the engine thread (1.3 f).

8. QUALITY GATE FOR THE WINDOW (rule 72, replaces the temp-0 sha gate)

  The temp-0 greedy sha gate is not usable here: the unmodified control binary failed its own pair (divergence
  at char 0 and char 21, cached_tokens 0, full prefill proven), so under rule 55 it is a live bug and under
  rule 72 the gate is replaced. Replacement, from journal/nemochonk_quality_gate_design_20261229.md, no engine
  change needed for the primary tier:
  tier  bar                                     cost
  P1    full-vocab PPL and both-way KLD against  90-135 s per window and arm (4096-token forward plus the
        the control arm, plus top-1 agreement    offline head); 6 windows x 3 arms (base, base repeat, arm)
                                                 = 18 runs, about 30-40 min plus 3 loads. 4,095 rows per
                                                 window, 24,570 scored positions per arm. Corpus: wikitext-
                                                 2-raw-v1 test, 71 windows fit, 6 used; pinned sha256
                                                 bbf94c53..., engine Tekken tokenizer, --dump-taps
                                                 final_norm.bin plus the offline f32 lm_head
  P2    independent full-vocabulary PPL/KLD     about 200-330 s, nc_tf_probe teacher forced
  P3    needle, short QA, greedy agreement       about 5 min, cold boots, no prefix reuse
  Rule-72 sign-off list for this plan: EMPTY. D1, D2, D3 and D5 are all exact by construction - ordering and
  placement changes, and width changes whose accept/reject is exact on both verify paths - so none of them
  needs a quality waiver. A waiver request would only arise from a rounding change, and none is proposed here.
  The P1/P2/P3 rows are still run for every arm, because they measure the noise floor of this box rather than
  the arm's quality, and because a later rounding arm (fp16 prompt GEMM, GPU staging of host misses) will need
  them as its reference.

9. RISKS

  risk                                             why it matters                          mitigation
  g is well above 1.7                              D2 collapses to 1.18 and the chain      the timer reports g in a2/a3 before
                                                   misses 30                                anything else is built
  suffix lookup rarely fires on prose              k stays 1 and D2 buys nothing           a1 vs a0 measures it in one leg for
                                                                                           free; DFlash2 is the phase-two source
  decode_verify raised past 5                      refused at parse, no buffer reached       exit 2 on 0..5 range check
                                                                                            (nc_main.cpp:1044-1049)
  width and loop bound disagree                    the pass splits across two chunks and     closed by construction: fwd and
                                                   GDP history restarts at slot 0           vchunk are the same call to
                                                   (nc_verify_plan.hpp:89-96)               nc_decode_verify_width, so they
                                                                                            cannot drift (2.3); cases 7c
                                                                                            cover it (test_verify_plan.cpp:261-334)
  D5 built before A1 has been measured             work spent on the wrong cost, on two     step 0 first; D5 entry needs the A1 gate
                                                   disk rates that were never logged        and the in-window disk re-run (5.1, 7)
  boot shape drift between the i/y pair            the b1 vs b8 420-instance gap repeats   fix chunk, ctx, promote, reserve and
                                                                                           host budget across the pair, print them
  promotion churn turns out small                  D3 is not a lever                       step 0 decides before any D3 work
  read is not the cost inside p                    D5 is not a lever                       cold_wait_ms and h2d_copy_ms from step 0
  prod on :8009 disturbed                          every agent lane dies with it           window owner lock, prod probed healthy
                                                                                           before and after, no prod restart here
  a second writer to the model directory           the eprof merge rewrites the file at    one engine per boot; back the file up
                                                   unload (nc_engine.cu:4993-5010)          beside it before the arm that writes
  GPU exclusivity with another lane                a co-tenant invalidates every leg       owner lock, and the window summary names
                                                                                           any other process on the cards

10. NOT IN THIS PLAN, WITH THE REASON

  item                          reason
  verify width above 5 drafts   needs 16-row logits and GDP history allocations, a wider Q8 image, a larger
                                lookup buffer and a sliced lm_head; its own design if V=6 misses 30
  MTP head                      no NextN tensors in the pack, and the depth gate at nc_engine.cu:9018 forces 0
                                whenever a miss is counted; needs new weights first
  DFlash2 drafter               phase two, after k/g is proven; needs the same section 2 decoupling
  promote=0 for decode          RAM lever, 1.47-1.80x decode regression on slot-matched pairs (design 3.7)
  300 MiB per-card VRAM packing about 1.9 percent best case and blocked by the 512 MiB gate (design 3.7)
  --cuda-graph for decode       refused on this box: HIP without cudaEventRecordExternal
                                (nc_engine.cu:5900-5906, hip_compat gate)
  CPU-pool or AVX2 tuning       the pool only sees host-resident misses; its share of p is what step 0 measures
  quantising the expert read    MXFP4 at 4.25 bpw is already packed; a smaller format is a rounding change
