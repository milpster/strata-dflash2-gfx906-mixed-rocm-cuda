NemoChonk rank-1 item A1: cold read pipeline - concrete implementation plan
2026-12-29. Read-only design. No build, no boot, no GPU, no 8010, no prod 8009 contact, no engine edit,
no commit. Only file written: this one.
Repo /mnt/srcds/land-nemochonk/merge, branch nemochonk-merge, HEAD 0131576af5. Engine last touched at
8c93e80d98 ("[Engine] layer-major super-chunk prefill with A1 stream stats"); "git diff 8c93e80d98 HEAD --
engine/" is empty, so nc_engine.cu, nc_engine.hpp, nc_gguf.hpp and nc_main.cpp are unchanged since that
commit and every line citation below was re-verified against the current tree on 2026-12-29.
Revision 2, same day, after Oracle review. Seven defects were fixed in place, and one of them was created by
this document's own first revision rather than inherited from the wave text:
  d1 reader scratch 51 MiB -> 12.81 MiB (2 ranges x (1,671,168 + 8,192) B x 4 readers). Section 3.3.
  d2 repack count 5,342 -> 5,476 streamed experts, 6.57 -> 6.74 s, and the whole section 1 split and section 7
     table recomputed from it (row 4 122.4 -> 122.1 tok/s, row 5 135.7 unchanged). Sections 1, 7, c2, w4.
  d3 the host-slot credit. The first revision's PRE-RECORDED ev_host_free[R] was vacuous: an event recorded
     at load is already complete, so every first wait returned immediately. Replaced with a slot_done[]
     generation counter published AFTER the copy is enqueued, plus a per-slot event whose record that counter
     identifies. Sections 3.3, 3.5b, c3b, 5, 9. A second, self-inflicted version of the same race (publishing
     BEFORE the memcpys, which lets a woken stager sync a stale record of the same slot) was caught in review
     of the fix and is documented as rejected.
  d4 resident experts. plan.cold_pcie carries resident ones too (:3358), so skipping the read at :3932-3938
     under `if (!piped)` would have left them never copied. The reader job is now defined as "materialise one
     expert" - arena memcpy or pread+convert - and the reject path keeps :2500's message. Section 3.4.
  d5 the edit site at :6146-6149. Only the payload allocation is shared; the three table buffers stay per
     card. The charge at :6137-6142 is split so the ring is charged once, outside the per-card loop. Sections
     2, 3.3, a3.
  d6 shutdown ordering. Was a single shutdown() at :4174, which freed the ring before free_all's
     copy_stream sync (:770-771) - a use-after-free of pinned memory still being read by a queued copy. Now
     stop() at :4174 and free_ring() only after that sync. O_DIRECT fds are borrowed, never owned, so no
     double close. Sections 2, 3.2, 5, 9.
  d7 the CPU facts. The reference leg ran under `taskset -c 0-2,4-7` with --cpu-threads 7, not 13 threads on 16
     CPUs; the sampler normalises cpu time against all 16 CPUs, so 36.1 percent is 5.8 CPUs, which is 82.5
     percent of the 7-CPU mask. Sections 1, 2, 7, q5.

Sources, labelled as in the W2 read-out:
  MEASURED  from W2 output under out/nemochonk_window_20261229_..._w2/, or produced by this lane today
  DERIVED   arithmetic on measured numbers, shown
  STATIC    read from engine source, not run
  EST       a model with no measurement behind it
Prerequisite reading: journal/nemochonk_w2_analysis_and_next_wave_plan_20261229.md sections 1, 3.1, 3.5,
3.7; journal/nemochonk_parallel_expert_io_prefetch_design_20261229.md v2.3 (Oracle APPROVED, section 4 is
the read-pool design this plan generalises); journal/nemochonk_qwen38_prefill_code_audit_20261229.md
P1 items 6.1-6.3.

====================================================================
0. VERDICT
====================================================================
A1 is buildable as described in the wave plan, with seven corrections that change the work, not the rank:
  c1. The gain is not "prefetch a layer ahead". The cold list is only known at dispatch, so nothing can be
      read for layer b+1 before layer b's dispatch (plan built at :3019, guard at :3435). A1 is one
      LAYER-WIDE pipelined read inside the layer's own compute window, plus a ring reused across batches.
      It still removes the term; it does not remove the router gap between layers (that is A2 territory).
  c2. cold_read_ms is not pure drive time. Of the 18.54 s/chunk, about 6.74 s is the MXFP4 repack running on
      the engine thread (MEASURED today: mxfp4_repack_bench, 2,596 MiB/s single core, 1.23 ms per expert,
      5,476 streamed experts). A pool that only parallelises pread leaves that 6.74 s on the host thread and
      caps the saving at 11.20 s. Moving the repack into the readers takes the saving to 17.94 s (section 7):
      it is worth 13 tok/s and it is the difference between the top of the band and above it. It is NOT
      what decides whether the arm pays - row 4 of section 7 already pays - and it is not in the wave text.
  c3. The 204 MiB figure is payload only, and one slot is 31.875 MiB, not 3.19 MiB, because a slot holds a
      whole batch. Only the payload needs a ring (the tables are rewritten per batch by the consumer and stay
      per card), and the stage is charged PER CARD today, so the box now holds 4 payload slots (2 per card)
      and A1 at R=6 holds 6 shared ones: 142.5 MiB goes to 206.25 MiB, +63.75 MiB for +2 batches of depth.
      R=4 is exactly today's charge and R=16 costs 525 MiB for nothing. Recommended default R=6. The DEVICE
      stage must stay at two buffers: deepening it would cost VRAM per card and the wave's "VRAM: 0" would
      be false. The consequence is that R is host lookahead, not device lookahead, and a host slot needs its
      own credit event (c3b).
  c3b. A host slot's credit cannot be an event wait alone, and a pre-recorded event is worse than none. Two
      failures, both real: (i) reusing ev_cold_copy[2] is wrong because at the time batch b + R is written the
      newest record of ev_cold_copy[(b+R)%2] may be from batch b + R - 2, so the wait returns early over
      bytes the copy never read; (ii) R per-slot events PRE-RECORDED at load are vacuous, because an event
      recorded at load is already complete, so the stager's first wait on every slot returns immediately and
      a completed event cannot be told from one that was never used. The stager is also meant to run AHEAD of
      the consumer: when it wants the slot for batch b + R, the consumer may not have reached batch b, so the
      newest record on that slot's event is still from b and already complete. The credit must therefore be
      host-side: a per-slot generation counter (slot_done[]) plus a condition variable, published by the
      consumer AFTER it enqueues the copy - never before, or a woken stager can sync an event still holding an
      earlier record of the same slot. The per-slot event's only job is then to wait for completion of a copy
      that the counter has already proved exists and identified (section 3.3).
  c4. The wave floor case is miscomputed: "-7 s = 111 tok/s" does not follow from 8192/78.3 = 104.6.
      -7 s is 71.3 s = 114.9 tok/s. The band 115-127 tok/s stands; the floor is 115, not 111.
  c5. "a ring of 8-16 batches instead of 2" is half right: the ring that grows is the HOST one, the device
      ping-pong stays at 2 (VRAM 0), and the host ring needs R host-only "slot free" events, because the
      shared two-element copy event cannot prove which copy has completed. Depth above 4 is jitter
      absorption, not bandwidth: the drive is flat from 4 readers on.
  c6. "16-64 io_submit in flight" would not help and is dropped. Every drive measurement this lane has is a
      thread count (idle_disk_read_scaling.py opens one buffered fd per thread), and a reader blocked in
      pread already holds one request per thread. With 2 ranges per expert and 4 readers that is 8 in flight,
      above the 4 where the drive goes flat. io_submit would add a completions path and an O_DIRECT-only
      constraint on every buffer for no depth the drive can use (section 3.1).
Everything else in the wave text holds, including the rank, the exactness argument, the --host-total-gb 22
requirement and the 3-day effort.

====================================================================
1. THE TERM, RE-MEASURED
====================================================================
MEASURED, W2 lw2b_16k_stream_stats.txt, per 8192-token chunk at S=0 (the reference arm):

| quantity | value | note |
|---|---|---|
| cold_read_ms | 37.15 s per 16,419-token forward | 18.54 s per 8192-chunk |
| cold_experts | 10,705 | 5,352 per 8192-chunk (all cold-path experts, resident and streamed) |
| streamed_experts | 10,952 | 5,476 per 8192-chunk (file reads only: this is the repack count) |
| read_bytes | 36.61 GB | 17.0 GiB per 8192-chunk |
| active_MiBps | 928 | read_bytes / cold_read_ms |
| rchar_delta | equal to read_bytes | page-cache hits nil |
| batches | 1,097 per 16k forward | 548.5 per 8k chunk and 19.6 per MoE layer, 9.76 experts per batch. A batch costs 33.9 ms of cold work (21.5 read + 12.3 repack) inside a 142.8 ms step |
| model shape | 40 blocks: 32 GDP, 8 DSA, 28 MoE, 4 Dense | only the 28 MoE blocks read experts |
| chunk_wall_ms | 156.9 s per forward | 78.3 s per 8192-chunk |

MEASURED today, this lane, out/nemochonk_io_investigation_20261229/mxfp4_repack_bench (existing binary in
the tree, re-run, not rebuilt):
  repack of one expert (w1 1.59 MiB + w2 1.59 MiB): 1.23 ms -> 2,596 MiB/s single core.
DERIVED split of the 18.54 s, per 8192-chunk:
  repack      5,476 streamed x 1.23 ms     =  6.74 s
  device read 17,454 MiB / 1,326 MiB/s     = 13.16 s   (one-thread drive rate, prefetch design :198)
  sum 19.90 s against 18.54 s measured      = 7.3 percent high
The count is the STREAMED experts, not cold_experts: a resident overflow expert takes the memcpy branch at
:2492 and is never unconverted, so only the 5,476 file reads above pay the 1.23 ms. Using cold_experts
(5,352) would undercount the repack; using streamed_experts is also self-checking, because
read_bytes / eb.total() = 36,605,263,872 / 3,342,336 = 10,952 exactly, i.e. every streamed read is one whole
expert with no partial blob.
The two components do NOT add up: they sum 7.3 percent ABOVE the measured term. The code says why not to
read that as overlap - gguf_read_one_expert (:2472-2480) preads both ranges, then converts, inside one call,
so within an expert the order is strictly read then convert and there is no async in flight. Across experts
the pattern repeats, and the only thing the kernel can hide behind is its own readahead, which is 128 KiB
against 1.59 MiB ranges. So the honest reading is that one of the two inputs is a little pessimistic in situ,
not that the current path already pipelines. Which one matters for the design's floor:
  - if the in-situ drive is faster than 1,326 MiB/s, the band only moves UP, and 1,326 is a floor;
  - if the 1.23 ms repack is slower in situ (the bench is a warm loop on one core, the engine adds two
    per-expert std::vector allocations at :2472), the repack is bigger than 6.74 s and row 4 is worse.
P0 settles the first by re-measuring the drive, and leg A2b settles the second by running the no-c2 control,
so neither is decided by argument here. Every figure below uses the remainder rather than the estimate,
because the remainder is the time the engine thread actually spends and therefore the time an arm can remove:
FITTED split used by every figure in section 7 (repack measured, read taken as the remainder):
  read 11.80 s = 21.5 ms per batch, repack 6.74 s = 12.3 ms per batch, total 18.54 s = 33.9 ms per batch.
The bench repack on its own would be 6.74 s, so the fitted split charges the whole 7.3 percent fit error to
the read; that is the conservative direction for row 4, which keeps the repack.
This closes a question the wave left open. The 928 MiB/s is NOT a slow drive and NOT only a shallow queue:
it is one pread at a time (1,326 MiB/s ceiling) plus a serial repack. Three levers move it:
  L1 concurrency   1 thread 1,326 -> 4 threads 2,098 MiB/s, 13.16 s -> 8.32 s   (prefetch design :198)
  L2 overlap       the remaining drive time hides behind the layer's own compute
  L3 repack        6.74 s off the host thread into the reader threads, ~1.69 s wall at 4 readers
                   (DERIVED 6.74/4, the single-core repack itself is MEASURED)
L1 concurrency alone takes the read from 11.80 s to 11.80/1.58 = 7.47 s (1,326 to 2,098 MiB/s), and L2 hides
that behind the layer's compute. L1+L2 cannot go below 6.74 s, the repack, which then becomes the whole term.
L3 removes that. What L1+L2 leaves is not zero either: the first batch of each layer has nothing to hide behind,
which is the 0.60 s warm-up row 4 of section 7 carries. Section 7 turns all of this into chunk wall and tok/s.
PROVISIONAL, must be re-measured before any arm is judged: the 1,326 / 2,098 MiB/s pair is a lane number whose
stdout was never persisted (prefetch design :193-207). Re-run out/nemochonk_io_investigation_20261229/
idle_disk_read_scaling.py inside the window, log its output into the window directory, and only then decide
whether the 4-thread ceiling the band rests on is real. If the drive does 2,098 MiB/s at one thread too, the
drive term halves and the whole band moves up; if it does less than 1,326, the band's low end is at risk.
The band stays 8-14 s and not the full 18.54 s for a stated reason, and the reason is tighter than a first
reading suggests: the reference leg ran on a 7-CPU `taskset` mask with a 7-thread pool (run_boot.sh:36-37),
and that pool is 5.8 CPUs busy in the both-idle samples (eng_user_pct 36.1 percent of 16). So the mask has no
idle CPU, and four readers that also repack are four more runnable threads competing with the term that would
otherwise absorb the slack. The drive is also shared with the promotion reads (promo_read 0.45 s).
The mask is a launch choice, not a hardware limit: this box has 16 CPUs and the leg used 7. A window that
widens the mask gains headroom for the readers without any engine change, which is why section 8 makes that
an explicit pre-step rather than an assumption.

====================================================================
2. CODE FACTS AND EXACT EDIT SITES
====================================================================
STATIC, current tree. S = site to change, R = read-only context.
R  nc_engine.cu:604-617   COLD_STAGE_BUFS = 2, cold_stage_slots, cold_stage_cur, h/d_cold_stage[2],
                          h/d_cold_groups, h/d_cold_tok, h/d_cold_wt, ev_cold_copy[2], ev_cold_compute[2]
R  nc_engine.cu:776-786   free_all() frees those two buffers and their events (inert path only once the
                          ring owns the host bytes; the pipeline frees its own in free_ring())
R  nc_engine.cu:100-128   NcStreamStats: the six additive counters and the rchar start
S  nc_engine.cu:100-128   add read-pipeline accumulators (section 6)
R  nc_engine.cu:2373-2417 NcHostBudget::charge / absorb - the ledger the ring must be charged against
S  nc_engine.cu:2436-2462 print_stream_stats: append the new key=value pairs to the same line
R  nc_engine.cu:2464-2483 gguf_read_one_expert: MXFP4 branch allocates 2 vectors (:2472), does 2 read_slice
                          (:2473-2474) and 2 convert_mxfp4_blk_to_ocp (:2475-2480); the K-quant branch
                          (:2467-2470) reads straight into dst and repacks nothing, so a K-quant reader job is
                          a plain aligned read with no conversion
S  nc_engine.cu:2464      extract gguf_read_expert_raw(m, e, raw_w1, raw_w2, err) and keep
                          gguf_read_one_expert as raw + convert (no behaviour change)
R  nc_engine.cu:2490-2515 read_expert_blob: resident memcpy (:2492-2495), format guard (:2496-2502),
                          bad_alloc text (:2505-2509), stats (:2510-2513). This is the function the pool job
                          must call, so a resident expert still takes the memcpy branch and the format
                          refusal and the OOM text stay in one place
S  nc_engine.cu:2504      add expert_blob_from_raw(m, e, cfg, raw_w1, raw_w2, dst) and make the
                          streamed branch of read_expert_blob call it, so the readers and the synchronous
                          path share one conversion site and u5 can compare them
R  nc_engine.cu:2878-2903 MoeDispatchPlan - the object both functions already receive
S  nc_engine.cu:2900-2903 add three fields to the plan: int cold_pre_base (absolute index of this layer's
                          first batch), int cold_pre_count, bool cold_pre_on (false = this layer reads inline).
                          The pipeline object itself hangs off Impl; the plan carries no pointer to it, so the
                          plan stays copyable and the per-layer decision is plain data
R  nc_engine.cu:3019-3580 sync_and_dispatch_moe; plan.cold_pcie complete at the guard :3435
S  nc_engine.cu:3439      after the guard and before the peer launch: submit this layer's batches
R  nc_engine.cu:3902-3991 finish_moe_routed cold loop, chunk-major: the consumer loop
S  nc_engine.cu:3911-3958 per-batch body: device buffer batch & 1, host slot batch % R, wait_ready
                          instead of the inline read_expert_blob, and slot_copied (event record plus the
                          slot_done publish) strictly AFTER the 4 memcpys - that position is the safety
                          argument of 3.3 and must not be moved earlier
R  nc_engine.cu:3960-3989 the 4 memcpys, the event, the wait, the kernel, the compute event - UNCHANGED
R  nc_engine.cu:3635-3838 finish_moe_routed_superchunk - the second consumer, a separate function. Its cold
                          loop (:3699-3837) packs a batch by ROW count and by rows_acc against toc_cap
                          (:3695-3706), not by a fixed cslots, so its batch shape differs from :3911's and
                          it cannot share the ring's slot mapping without a second job shape
S  nc_engine.cu:3635      pipeline inert here; print the fall-through reason once at load (W2 measured the
                          super-chunk slower at every S, so this is not a loss, and a second consumer would
                          double the surface of every failure mode in section 5)
R  nc_engine.cu:4173-4270 unload()
S  nc_engine.cu:4174+     shutdown() is TWO calls, in two different places, and the split is the fix for
                          a real ordering hazard:
                            - read_pipeline->stop() as the FIRST statement after `if (!impl_) return;`
                              (:4174): stop flag, notify, join the stager and the readers. Nothing is
                              freed yet. This is what must precede every teardown below, because the
                              readers hold ring pointers, arena pointers and borrow the GGUF fds.
                            - the per-card `cudaStreamSynchronize(g.copy_stream)` that free_all already
                              does at :770-771 is what drains the last H2D copies out of the ring. The
                              ring must NOT be freed before it. So read_pipeline->free_ring() goes AFTER
                              that sync, either at the end of unload or at the top of free_all after the
                              sync - NOT at :4174. Freeing the pinned ring first would unmap host memory
                              a queued cudaMemcpyAsync is still reading, which is a use-after-free the
                              driver will not necessarily catch.
                          Sequence that is safe, in unload() order: stop (:4174) -> dflash2 (:4182) ->
                          tap staging (:4239) -> copy_stream sync (:4241, already there) -> free_all
                          (:4256, which syncs again at :770-771) -> free_ring + destroy events ->
                          gguf.close (:4268). gguf.close() may come before or after free_ring, because the
                          fds are borrowed, not owned (3.2)
R  nc_engine.cu:5996-6130 the per-card loop this block sits INSIDE (`for (int gi = 0; gi < n_gpus; ++gi)`),
                          which is why everything here runs once per card
R  nc_engine.cu:6130-6175 the cold stage allocation: cslots (:6134), the charge (:6137-6142), the 8 allocs
                          (:6146-6153), the two events (:6167-6169)
S  nc_engine.cu:6137-6142 the charge is PER CARD today and must stop being so for the shareable part. Split
                          it into two: the TABLES part (max_tk x (40 + 4 + 4) B x COLD_STAGE_BUFS) stays
                          inside the loop and is charged once per card exactly as now, because each card keeps
                          its own h_cold_groups/tok/wt (:6147-6149) and its consumer rewrites them (:3964-3968);
                          the PAYLOAD part -- the shared ring -- is charged ONCE, outside the loop, by the
                          pipeline. Charging the ring inside the loop would charge it twice and the ledger
                          would over-report by exactly one ring, which is the defect this split removes
S  nc_engine.cu:6146-6149 SKIP ONLY the payload cudaMallocHost (h_cold_stage[bi], the first of the four).
                          Keep the three table allocations (h_cold_groups, h_cold_tok, h_cold_wt) per card:
                          they are per-card working buffers the consumer rewrites, not ring storage. The
                          earlier draft said "skip the two h_cold_stage / table calls", which was wrong - it
                          would have removed buffers the consumer still writes
S  nc_engine.cu:6150-6153 d_cold_stage[2] stays allocated (device ping-pong; VRAM unchanged, the wave's
                          "VRAM: 0" holds), d_cold_groups/tok/wt[2] stay, the two events stay
S  nc_engine.cu:6134-6175 with the flag on, h_cold_stage[bi] is left null for the pipelined path and the
                          consumer takes its payload pointer from slot_payload(); h_cold_stage stays a valid
                          [2] array for the inert path. With the flag off the block runs exactly as today
S  nc_engine.cu:604-617   h_cold_stage[COLD_STAGE_BUFS] keeps its size 2 and is used only by the inert
                          path; the ring and its R host-free events live in the pipeline object (section 3.2)
R  nc_engine.cu:6417-6443 load-time non-arena charges and the derived arena cap. The ring is charged
                          before this point, so the arena shrinks by exactly the ring size
S  nc_engine.hpp:48       NcEngineOpts: add the load option (struct, section 3.2)
S  nc_main.cpp:150        help text beside --host-total-gb
S  nc_main.cpp:954        parse beside --host-total-gb
S  nc_main.cpp:1080-1096  value validation beside the host-cap checks
S  nc_gguf.hpp:502-521    NcGgufDir::close(): also close the O_DIRECT fds (they live in a second vector next
                          to fds_, closed in the same loop)
S  nc_gguf.hpp:610-626    open_one(): after the buffered fd, try ::open(O_RDONLY|O_DIRECT|O_CLOEXEC) for the
                          same shard into odirect_fds_. A failure is not an error: the entry stays -1 and the
                          pipeline falls back to the buffered fd (f2), which is why the default-off build and
                          a filesystem without O_DIRECT still loads
S  nc_gguf.hpp:717-739    read_raw(): one line picking fds_ or odirect_fds_ by a new
                          read_raw_direct(shard, off, dst, n); the bounds checks and the error texts stay as
                          they are, shared by both
S  nc_gguf.hpp:630-639    add int odirect_fd(int shard) const; uint64_t shard_size(int) const
                          (tensor offsets need no accessor: GgufTensorInfo at :493-500 is public via find())
S  engine/src/nemochonk/CMakeLists.txt:100-113  add nc_read_pipeline.cpp to _nc_core_srcs
S  nc_unit_test.cpp       the unit cases in section 9
S  out/<w3 window>/slice_stream_stats.py, analyze_leg.py   parse the new fields
New files: engine/src/nemochonk/nc_read_pipeline.hpp, engine/src/nemochonk/nc_read_pipeline.cpp

Drive and kernel facts the design depends on (MEASURED/STATIC today):
| fact | value | source |
|---|---|---|
| raw range per expert matrix | 1,671,168 B = 408 x 4096 | STATIC eb.raw_w1, :361-363 |
| OCP blob per expert | 3,342,336 B = 816 x 4096 | STATIC eb.total() = 2 x 1,671,168 |
| read_slice thread safety | pread on one shared fd, documented thread-safe at nc_gguf.hpp:641 | STATIC |
| slot stride alignment | every ring slot base is 4096-aligned if the ring base is | DERIVED |
| tensor file offsets | NOT 4096-aligned: 2,272 / 512 / 2,016 / 3,840 / 3,296 / 1,536 / 3,040 / 768 mod 4096 | MEASURED this lane with terminal/tools/gguf_reader.py on shard 1, tensors blk.3/4/5/7 up_exps and down_exps |
| therefore one raw read needs | align_down(off) to align_up(off+len), then memcpy the wanted range out | DERIVED |
| read amplification from that | at most 8,192 B per 1.59 MiB range = 0.49 percent | DERIVED |
| so a 4096-aligned window can run past EOF | only for the last tensor of a shard; clamp align_up to the shard size and shorten the copy accordingly (u1, f13) | DERIVED |
| slot stride stays aligned | 31.875 MiB = 33,423,360 B = 8,160 x 4096, so every slot base keeps the ring base's 4096 alignment | DERIVED |
| aio-max-nr / aio-nr | 65,536 / 0 | MEASURED /proc/sys/fs/aio-* (informational only: this design uses no io_submit, see 3.1) |
| drive queue | nr_requests 1,023, read_ahead_kb 128, scheduler [none] mq-deadline | MEASURED /sys/block/nvme0n1/queue |
| GGUF filesystem | ext4, /dev/nvme0n1p2, rw,noatime,nodiratime (O_DIRECT supported) | MEASURED mount, df -hT |
| host budget today | total 20.00 / 20.00 GiB, arena 16.15 GiB | MEASURED W2 b2_s0_engine.log:8 |
| routed experts per token (K) | 10, expert_count 512, block_count 40 | MEASURED GGUF metadata walk, shard 1 |
| MoE layers | 28 of the 40 blocks | MEASURED W2 b2_s0_engine.log:3 |
| CPUs | 16 physical, but the reference leg ran under `taskset -c 0-2,4-7` = 7 CPUs with --cpu-threads 7, 5.8 CPUs busy in the both-idle samples (82.5 percent of the mask) | MEASURED run_boot.sh:36-37,:215; W2 b2_s0_boot.log:6 "CPU=7 thr"; eng_user_pct mean 36.1 percent of 16 = 5.8 in lw2b_16k_gpu.csv |
| why not nc_auto_cpu_threads() | that returns affinity-3 = 4, not 7; the 7 comes from the explicit --cpu-threads flag, so the mask and the pool are both operator-chosen | STATIC nc_cpu_mxfp4.cpp:595-605; STATIC nc_engine.cu:6095 |

====================================================================
3. DESIGN
====================================================================
3.1 Shape
Producer/consumer with a ring of R HOST batch slots and a strictly ordered queue, one layer's worth of
batches at a time. The producer is one stager thread that hands whole experts to W reader threads; each reader
materialises one expert into its slot, which is the same two-case decision read_expert_blob makes today:
a resident expert is a memcpy from the host arena, and a streamed expert is an aligned O_DIRECT pread of both
raw ranges into a 4096-aligned scratch followed by the existing convert_mxfp4_blk_to_ocp. The consumer is the
existing engine thread; the read moves out, the launch stays byte-for-byte (section 3.4).

NO kernel AIO (io_submit/io_getevents) in this design, deliberately, and the wave's "16-64 io_submit in
flight" is dropped, on this reasoning: the drive's concurrency in every measurement this lane has comes from
THREADS - out/nemochonk_io_investigation_20261229/idle_disk_read_scaling.py opens one buffered fd per thread
and preads, and the 1,326 / 2,098 MiB/s pair it produced is a thread-count result (quoted in section 7's P0
note). A reader blocked in pread already holds one request in the driver queue, so W threads are W deep with
no event loop. io_submit on top would add a completions path, an O_DIRECT-only constraint on every buffer and
a second failure mode, while raising the depth from W to io_depth on a drive measured flat from 4 - and each
reader issues 2 preads per expert, so W=4 is 8 requests in flight, already above that knee. If P0 shows the
drive still climbing at 8 threads, deepen with --nc-read-threads, not with a different API.
expert_source.cpp's io_submit path (:3545-3700) stays untouched; it is not the pattern this arm needs.

The DEVICE side does not deepen: d_cold_stage, ev_cold_copy[2], ev_cold_compute[2] and the ping-pong stay
exactly as they are, so A1 adds no VRAM and the wave's "VRAM: 0" stands. The two rings are coupled by one
rule: batch b uses host slot b % R and device buffer b % 2. Both are functions of one absolute batch index
that runs across the chunk, so nothing is inferred from a toggle and every mapping is reproducible (u2b).

The credit that protects a host slot is the one place this design races, and the fix is an ordering rule
plus a counter, not an event alone. A slot may be rewritten only once the copy that the consumer enqueued
from it has COMPLETED on the device. Three facts constrain the mechanism:
  - an event recorded at load is already complete, so the earlier draft's pre-recorded ev_host_free[R] proved
    nothing and its wait returned immediately (c3b, defect d3);
  - an event alone cannot say WHICH copy it refers to, so a stale complete event is indistinguishable from
    the one being waited for;
  - publish must happen AFTER the memcpys are enqueued, never before. An intermediate version of this very
    section got that wrong: releasing the slot before enqueueing let a woken stager synchronize an event still
    holding the record from an earlier round of the same slot, which is exactly the race being fixed.
The ledger per slot s, host memory only:
  - int slot_done[s]: the batch index whose copy has been ENQUEUED from slot s, or -1 if never. This is the
    counter that makes the event meaningful.
  - cudaEvent_t ev_slot_done[s]: created with cudaEventDisableTiming, NOT pre-recorded, recorded by the
    consumer on g.copy_stream immediately after its 4 memcpys.
  - one std::mutex + std::condition_variable guarding slot_done[].
Consumer, for batch b on slot s = b % R, after wait_ready and after building the tables:
  1. the 4 cudaMemcpyAsync on g.copy_stream (unchanged, :3960-3972), then record ev_cold_copy[b % 2]
  2. slot_copied(s, g.copy_stream): record ev_slot_done[s] on g.copy_stream, then under the lock set
     slot_done[s] = b and notify. Recording before publishing is what guarantees the event is on the stream
     before any stager can observe the counter.
Stager, for its next batch n on slot s = n % R:
  1. lock; wait until slot_done[s] == n - R, or n < R (first use, nothing to wait for); unlock.
  2. cudaEventSynchronize(ev_slot_done[s]) WITHOUT the lock, because it is a device wait that must not block
     the consumer. Only reached when n >= R.
  3. read into the slot.
Why this is airtight, and why equality is the right predicate: slot s is used by batches s, s+R, s+2R, ... and
strictly in that order, because batch n + R cannot be copied until the stager has materialised it, which
requires the claim above. So when slot_done[s] == n - R the newest record on ev_slot_done[s] can only be the
copy of batch n - R; no later batch has touched the slot yet. slot_done[s] therefore never jumps past n - R,
and waiting on equality is not a spin on a lost wakeup. For n < R the slot has never been used, the event has
never been recorded, and NO wait of any kind is issued - which is exactly what u2c asserts, and the inverse of
the vacuous pre-record the first draft proposed.
The consumer never touches the payload after enqueueing, and the only writer is the stager, so with step 1-3
there is no window in which a read overlaps a copy. This is why R needs no parity rule and any R in 4..16 is
valid, and why u2b is written against slot_done[] rather than against an event: an event-only design passes
no test, because it cannot distinguish "consumed once" from "never used".

  engine thread                        stager thread           W reader threads
  sync_and_dispatch_moe(b)
    plan.cold_pcie complete
    submit: NcColdBatch x nb  ------->  pop in order
                                        claim slot s = n % R:
                                          lock, wait slot_done[s] == n - R
                                          (n < R: no wait, never used)
                                          unlock
                                          sync ev_slot_done[s]  (only when n >= R)
                                        hand experts to readers  -->  pread x2 (aligned)
                                                                       convert x2 into the slot
                                        batch READY  <-----------------  done
    (up to R batches ahead inside this layer; never across a layer boundary, see below)
  finish_moe_routed(b)
    for each batch, in the same order:
      wait ev_cold_compute[batch % 2]   (unchanged, :3915-3919)
      wait_ready(batch)                 (0 when the stager is ahead)
      build tables from plan.cold_pcie  (unchanged content)
      4 cudaMemcpyAsync host slot -> d_cold_stage[batch % 2]  (unchanged, :3960-3972)
      record ev_cold_copy[batch % 2]        (unchanged; still the ev_cold_compute gate of 2 batches on)
      read_pipeline->slot_copied(gslot, g.copy_stream);   (NEW: record ev_slot_done[gslot] on copy_stream,
                                                           then publish slot_done[gslot] = batch + notify)
      waitEvent, kernel, record ev_cold_compute[batch % 2]  (unchanged)
The position of slot_copied() is the whole safety argument and must not be moved earlier: it publishes AFTER
the memcpys are enqueued, so a stager that observes slot_done[s] == n - R is guaranteed that the event it
then synchronizes refers to the copy of batch n - R and not to an older record of the same slot. Publishing
before the memcpys - an intermediate version of this section - reintroduced exactly the race it was meant
to fix.
There is no release_slot() call: one publish point, after the copy, is enough, and two would create a window
where the counter is visible but the event is not yet on the stream.

What the ring depth is actually for, stated honestly, because the wave text over-attributes to it:
  - BANDWIDTH needs 4 readers, not a deep ring. The drive is flat from 4 threads on (prefetch design :198:
    1,326 MiB/s at one, 2,098 at four, nothing more at eight). The ring never feeds the drive.
  - LOOKAHEAD within one layer is what removes the stall, and it is bounded by the device ping-pong: the
    consumer waits ev_cold_compute[batch % 2] before copying, so the GPU is at most 2 batches behind and a
    read of batch b+R overlaps the compute of batches b+1 and b+2. One batch of lookahead already covers
    it: a batch costs 21.8 ms of read inside a 142.8 ms step (1,097 batches in 156.9 s, MEASURED; the
    per-batch read comes from the 11.80 s read term DERIVED above).
  - So R's job is JITTER ABSORPTION: one slow pread, one promotion read on the shared drive, one scheduler
    hiccup must not expose. R=6 gives 4 batches of slack over that minimum, at +63.75 MiB pinned over today.
    R=16 buys nothing measurable and costs +382.5 MiB.
  - Lookahead does NOT cross a layer boundary: sync_and_dispatch_moe(b+1) synchronizes ev_router (:3031),
    which waits for the router event on g.stream. It does NOT by itself force the cold-copy path to finish,
    so what actually bounds cross-layer run-ahead is the ring: submit() refuses to start a batch whose host
    slot is not yet free and, at the head of a new layer, waits out the previous layer's queue before pushing.
    That second part is a deliberate choice, not a hardware limit: it keeps the device ping-pong at 2 and
    keeps every batch's device buffer a function of its position in the chunk. Crossing layers is A2's
    territory, not this arm's.

3.2 Data structures (new file nc_read_pipeline.hpp)

  static constexpr int NC_RING_MAX_SLOTS   = 16;   // ring depth ceiling
  static constexpr int NC_RING_MAX_EXPERTS = 32;   // one batch's expert ceiling, matches the cslots cap

  struct NcReadOpts {                 // NcEngineOpts::read, load time
      int  slots     = 0;             // --nc-read-ring N: batches in the ring. 0 = off (default)
      int  readers   = 4;             // --nc-read-threads N: reader threads, clamp 1..8
      bool odirect   = true;          // --nc-read-direct 0|1: O_DIRECT with a buffered fallback
      bool repack    = true;          // --nc-read-repack 0|1: readers convert (c2); 0 = the no-c2 control
  };

  struct NcColdBatch {                // one slot's job; POD, copied, never referenced
      int    layer = -1;              // block index, for the log line only
      int    n     = 0;               // experts in this batch
      int    e[NC_RING_MAX_EXPERTS] = {};
      size_t total_bytes = 0;         // sum of m.eb.total(), for the fallback accounting
  };

  class NcReadPipeline {
   public:
      bool init(const NcReadOpts&, size_t max_eb_total, int cslots, NcGgufDir* gguf,
                std::string& err);   // ring, O_DIRECT fds, per-card event tables, threads
      void stop();                                    // stop flag, notify, join threads. Frees no memory.
      void free_ring();                               // ring + events + scratch, ONLY after the
                                                      // copy_stream sync at :770-771 (f6). Idempotent.
      // producer, engine thread, from :3439; also the ONLY writer of plan.cold_pre_* (section 3.5)
      bool submit_cold(const MoeLayerWeights& m, MoeDispatchPlan& plan, GpuCtx& g, int layer,
                       int sc_rows, std::string& err);
      bool wait_ready(int batch, std::string& err);    // consumer; false = a read failed, message set
      uint8_t* slot_payload(int host_slot);            // ring + host_slot * slot_payload_bytes
                                                       // the group/token/weight tables are NOT ringed: the
                                                       // consumer rewrites g.h_cold_groups[batch & 1] and its
                                                       // two halves before each copy, exactly as today
      void cancel_epoch();                             // poison path: drop the queue, bump epoch
      void slot_copied(int host_slot, int batch, cudaStream_t copy_stream);  // consumer, AFTER the memcpys:
                                                      // record ev_slot_done, then publish slot_done + notify
      bool armed() const;                              // ring exists AND this request did not switch it off
      int depth() const; bool odirect() const; bool repack() const; int readers() const;
   private:
      cudaEvent_t ev_slot_done[NC_SERV][NC_RING_MAX_SLOTS];  // per card, NOT pre-recorded; meaningful only
                                                       // once slot_done[s] names the batch that recorded it
      int  slot_done[NC_RING_MAX_SLOTS];               // batch index whose copy was ENQUEUED from this slot,
                                                       // -1 = never used (guard with mtx_)
      std::mutex mtx_; std::condition_variable slot_cv_;
      int  host_slot_dev[NC_RING_MAX_SLOTS];           // card that last owned each host slot
      struct ReaderScratch;                           // one per thread: 4096-aligned raw x2 + counters
  };

  ReaderScratch, one per thread, pageable and deliberately small. The O_DIRECT open is copied from
  engine/src/core/expert_source.cpp:927 (O_RDONLY | O_DIRECT | O_CLOEXEC) and :2911 open_direct, which open
  this repo's O_DIRECT fds already; the io_submit half of that file is NOT copied (section 3.1).
      uint8_t* raw1; uint8_t* raw2;      // posix_memalign(4096), raw_w1 + 8192 and raw_w2 + 8192 B
      NcReadCounters c;                  // experts, logical bytes, short reads, repack ns (section 3.6)
  No fd in the scratch: pread is thread-safe on a shared descriptor and nc_gguf.hpp:641 already documents
  read_slice that way, so the pipeline opens ONE O_DIRECT fd per shard at init and every reader preads it.
  That keeps the descriptor count at the current count + the shard count, and keeps the O_DIRECT/normal fd
  pair for the same file in one place (f2 falls back from one to the other).
  OWNERSHIP, stated because the alternative closes fds twice: NcGgufDir owns the O_DIRECT fds (odirect_fds_,.
  closed in its close() beside fds_), and the pipeline only BORROWS them through a const accessor. The
  pipeline therefore never closes them, and free_ring() may run before or after gguf.close() without a
  double close. The pipeline owns only its own ring, events, threads and scratch. This is defect d6 of the
  review; the earlier text left it ambiguous, which is how a double close reaches review.

3.3 Ring memory and the host ledger
ONLY THE PAYLOAD NEEDS A RING. The group, token and weight tables are written by the consumer immediately
before each copy (:3962-3969 order), so they hold one batch at a time and stay exactly as they are: two
copies, one per device buffer. That is the whole reason the ring is cheap.

TWO ACCOUNTING FACTS THE FIRST DRAFT OF THIS PLAN GOT WRONG, both STATIC and both checked at :5996-6176:
  a1. the cold stage is allocated and charged INSIDE the per-card loop (5996 opens it, 6176 closes it), so
      today's stage is charged once per card: 142.5 MiB on this two-card box, not 71.2.
  a2. the ring is a host object with one owner (the pipeline in Impl), so its payload is paid ONCE, while the
      tables stay per card because each card's consumer walks its own batches. The ring therefore REPLACES
      two per-card payload copies with one shared copy, which is why R=4 is free.
  a3. consequence of a1 for the edit: the charge call at :6137-6142 must be SPLIT, not merely resized. Its
      payload term is per card today and the ring is not, so the payload part moves out of the loop (charged
      once, by the pipeline) and the tables part stays inside it (charged per card). Doing it any other way - 
      e.g. dividing the ring by n_gpus inside the loop - would make the ledger depend on the card count and
      would silently double the ring on a one-card boot. This is defect d5 of the review, and it is the
      reason the per-card table allocation at :6147-6149 must survive.

Per payload slot, chunk 8192, cslots 10, max_eb_total 3,342,336 = 3.1875 MiB:
  slot = 10 x 3.1875 = 31.875 MiB
Tables per card, unchanged and not multiplied by R, at this model's real K:
  MEASURED from the GGUF metadata (gguf key walk on shard 1): block_count 40, expert_count 512,
  expert_used_count 10. max_tk = 8192 x 10 = 81,920; per buffer 81,920 x (40 + 4 + 4) B
  = 3.125 + 0.3125 + 0.3125 = 3.75 MiB; 2 buffers = 7.5 MiB per card; 15.0 MiB for two cards.
  (GpuExpertGroup 40 B per nc_kernels.cuh:291-298; the sizes are sizeof, so a 64-bit build is what this
  counts. This matches the engine's own allocation at :6147-6149.)

| R | host slots | payload MiB (shared) | tables MiB (2 cards) | total pinned MiB | delta vs today |
|---|---|---|---|---|---|
| today | 2 per card = 4 | 127.5 | 15.0 | 142.5 | 0 |
| 4 | 4 | 127.5 | 15.0 | 142.5 | 0 |
| 6 (recommended) | 6 | 191.25 | 15.0 | 206.25 | +63.75 |
| 8 | 8 | 255.0 | 15.0 | 270.0 | +127.5 |
| 16 | 16 | 510.0 | 15.0 | 525.0 | +382.5 |

The R=4 row and the today row are the same number for a real reason: today's two buffers per card already
hold four batches of payload. A1 at R=4 holds the same four batches in one shared ring, so the ledger does
not move at all and the only difference is who reads them. That is the zero-risk configuration if the
operator wants the first window to prove the pipeline without touching the memory plan.

Plus the reader scratch: pageable posix_memalign, NOT charged to the ledger. One reader is 2 aligned ranges
= 2 x (1,671,168 + 8,192) B = 3.203 MiB, so 4 readers are 12.81 MiB of RSS (DERIVED; one range is
1,671,168 B = 408 x 4096, which is the 1.59 MiB stated above).
Pinned and charged: payload and tables. The charge is the existing call at :6137-6142 with the shared ring
plus the per-card tables instead of 2 slots per card, and it happens BEFORE the derived arena cap at :6438
(charge at load, cap derivation later), so the arena shrinks by exactly the delta and the ledger closes.
Net effect of --host-total-gb 22 at R=6: +2,048 MiB of total cap bought, -63.75 MiB of extra stage, so the
arena cap rises by 1,984 MiB = about +622 host-only experts at 3.1875 MiB each, and the streaming volume
falls slightly. At R=4 the charge is byte-for-byte today's, so the first window can take R=4 and leave the
memory plan untouched if the operator prefers one variable per window.
Both A/B arms run at 22 with the ring allocated, so the residency split is identical and only the read path
switches.

3.4 The consumer loop, exactly (replaces nc_engine.cu:3911-3958)
  const bool piped = plan.cold_pre_on;                  // decided once, per layer, in submit_cold()
  int batch = plan.cold_pre_base;                       // absolute across the chunk, set by submit_cold()
  for (int base = 0; base < n_total; base += g.cold_stage_slots, ++batch) {
      const int slot  = batch & 1;                      // the DEVICE buffer, ping-pong unchanged
      const int gslot = batch % read_pipeline->depth(); // the HOST slot, unrelated to the device buffer
      { // unchanged
          double t = st ? nc_mono_ms() : 0.0;
          cudaEventSynchronize(g.ev_cold_compute[slot]);
          if (st) stream_stats.gpu_sync_ms += nc_mono_ms() - t;
      }
      if (st) stream_stats.batches++;
      if (piped) { // the only behavioural change in this loop
          double t = st ? nc_mono_ms() : 0.0;
          if (!read_pipeline->wait_ready(batch, err)) return false;   // err poisons at :7270
          if (st) stream_stats.read_wait_ms += nc_mono_ms() - t;
      }
      uint8_t* h_stage_base = piped ? read_pipeline->slot_payload(gslot) : g.h_cold_stage[slot];
      uint8_t* d_stage_base = g.d_cold_stage[slot];
      // tables: the same loop as today, with the read inside it either skipped (piped) or run inline
      for (int si = 0; si < n_exp; ++si) { ...:3922-3958, with the read at :3932-3938 under `if (!piped)`... }
      // :3960-3989 unchanged; the only edit is d_cold_stage[slot] / ev_cold_copy[slot] / ev_cold_compute[slot]
  }
Why skipping the read at :3932-3938 does not lose resident experts, which is the subtle part. plan.cold_pcie
is NOT "streamed experts": it is every expert the cold path must stage, and it is pushed at :3358 for TWO
cases - a non-resident expert under the cold gate, AND a resident one that took the GPU-prefill path. So a
batch can mix both, and a design where the readers only pread would leave the resident ones never copied.
The fix is that the reader job is not "pread an expert" but "materialise one expert into the slot", i.e. the
same decision read_expert_blob already makes at :2492:
  - resident (m.host_resident(e), :461-463): std::memcpy from m.host_w1_p(e). No file, no repack, and the
    arena pointer is fixed at load (host_arena is only assigned at :1900 and :2585; nothing resizes it at
    request time, and the loader's own threads are done before the first request), so a reader thread may
    read it safely and concurrently with the engine thread.
  - non-resident: the aligned O_DIRECT pread plus the convert of section 3.1.
Both land at the same in-slot offset si * eb.total(), so the consumer's group building at :3939-3958 is
unchanged and does not know or care which case an expert was. The reject path is also preserved verbatim: a
non-resident expert whose fmt is neither MXFP4 nor KQUANT must fail the batch with :2500's exact message, not
fall through to a read that cannot be staged.
Counters: the reader calls the same helper with its own count_stats=false equivalent and accumulates into
ReaderScratch; the stager folds one increment per expert and m.eb.total() bytes per expert, resident or not,
exactly as :2510-2513 does today (section 3.6). That keeps host_file_streams meaning "experts staged" rather
than "experts read from disk", which is what it means now, so streamed_experts stays comparable across arms
and A1's 0.1 percent gate still tests the right thing.
The INERT path keeps `cold_stage_cur ^= 1` verbatim, including the read at :3932-3938, and is untouched: with
!piped every statement is the one compiled today, and slot comes from cur exactly as today. The PIPELINED
path derives its device buffer from the absolute batch index (batch & 1) instead of cur, because cur is a
process-wide toggle that is not reset per layer, so the buffer a batch lands in becomes a pure function of
its position in the chunk - which is what makes the mapping checkable (u2b) and repeatable across runs.
The two paths therefore do not agree on which device buffer a given batch uses, and they do not have to:
within one request only one path runs, and the switch is fixed per request (section 6).
The batch list is already ascending by expert id (STATIC: cold_pcie is pushed from the single expert walk
at :3311 through the push site :3360), so slot assignment is
deterministic and a repeated run reads the same experts in the same order.

3.5 The producer, exactly (inserted at nc_engine.cu:3439, after the guard, before the peer launch)
  if (read_pipeline) {                        // one call, always, so the counter cannot drift
      if (!read_pipeline->submit_cold(m, plan, g, b, sc_rows, err)) return false;
  }
submit_cold() is the ONLY writer of plan.cold_pre_base, plan.cold_pre_count and plan.cold_pre_on, and it
decides all three cases in one place, per layer:
  - pipeline off, or ring 0, or sc_rows > 0, or cold_pcie empty: cold_pre_on = false, cold_pre_count = 0,
    and the counter does not move (an empty list contributes no batches; the super-chunk path is a different
    consumer that never calls wait_ready).
  - pipeline on: cold_pre_on = true, cold_pre_base = the layer's first absolute batch index,
    cold_pre_count = ceil(n / cslots), and the batches are pushed; the counter advances by that count.
Resident experts need no file read: they are staged by the consumer's existing memcpy branch in
read_expert_blob (:2492), which the pipeline keeps (correctness rule, prefetch design 4.0). Because the
on/off decision lives in one function and is reported through cold_pre_on, the consumer has exactly one
branch: if (!plan.cold_pre_on) run the read inline exactly as today.

Ownership of the batch counter: the pipeline owns it, as a member, not the plan. It is absolute across the
chunk (0 for the first batch of the first MoE layer) and it is the only input to both mappings, so host slot
and device buffer cannot drift apart, and a layer that takes the inert path is accounted for in the same
place it is decided.

3.5b Two cards: one pipeline, one ring, one credit table
Donor fact, STATIC: the forward is `for gi { for b in placement_.block_end[gi-1]..block_end[gi] }`
(:7185-7186), so every layer belongs to exactly one card and the cards' layers are contiguous blocks of the
visit order. The cold stage is per card (g.cold_stage_slots, :6134) and cslots is computed from the GLOBAL
impl_->max_eb_total and cfg_, so both cards get the same cslots and the same slot size.
Consequences, all of them deliberate:
  - ONE pipeline in Impl, one host ring, one stager, W readers. Two pipelines would mean 2 x (1 + W) threads
    on a 16-CPU box that already runs the CPU pool (section 7), and a per-card stager would have to arbitrate
    the shared ring for no benefit.
  - the batch counter spans the whole chunk in visit order, so it keeps increasing across a card switch. A
    card's own batches are a CONTIGUOUS run of that counter, and any contiguous run of b & 1 alternates, so
    each card still sees its two device buffers alternate even when its first batch has an odd index. That is
    the only property the ping-pong needs, and it survives card boundaries. It would NOT survive a random or
    interleaved batch-to-card assignment, which is why the per-card stage only ever sees contiguous runs
    (:7185-7186) and why the plan must not reorder batches by expert id across a boundary.
  - the credit EVENT must live on the card whose copy_stream will record it, because a cudaEvent is bound to
    a device. That is why the event table is per card (ev_slot_done[SERV][NC_RING_MAX_SLOTS], SERV = cards
    with a cold stage) while the COUNTER table is one shared host array (slot_done[R], guarded by one mutex).
    Only the event needs the device: the stager keeps host_slot_dev[slot] = the card that last owned it, sets
    that device, and synchronizes that card's event. cudaSetDevice costs about 1 us and happens at most once
    per batch. Crucially there is NO pre-record here either; a fresh slot has no event to wait on in either
    card's column, and the epoch is what tells the stager whether there is anything to wait for (c3b).
  - nothing in the ring is device memory, so the ring's charge is unchanged by the card count, and the A/B
    ledger is the same on one card and on two.

3.6 Counters, and the one data race this design must not have
====================================================================
req_stats (nc_engine.cu:2423) is a plain NcStats* and read_expert_blob does a bare
`req_stats->host_file_stream_bytes += m.eb.total()` at :2510-2513. Called from W reader threads that is an
unsynchronised read-modify-write, so the figure the A/B is judged on would lose updates. Two rules:
  - readers never touch req_stats. Each reader accumulates into its own ReaderScratch counters
    (experts, logical bytes, short reads, repack ns) and the stager sums them once per batch.
  - the consumer folds a finished batch's counters into req_stats at the same place it calls wait_ready, on
    the engine thread, so host_file_streams and host_file_stream_bytes keep exactly their present meaning:
    one increment per expert, m.eb.total() bytes each, no padding bytes counted.
That also gives f5 for free: read_bytes in the stats line is derived from host_file_stream_bytes (:2438,
:2451), so the O_DIRECT padding never enters it and the A/B needs no special accounting.
stream_stats (nc_engine.cu:100-128) is likewise engine-thread only: read_wait_ms is added in the consumer, and
the stager's read/repack times arrive through the same per-batch fold, never by a reader writing the struct.

====================================================================
4. EXACTNESS
====================================================================
EXACT by construction. Every read is the same file bytes at the same tensor offset with the same length,
written into the same destination offset of a slot that becomes the same host buffer the H2D already
consumes; the conversion is the same function with the same arguments; no cross-expert reduction exists in
the cold path, so the order of reads cannot change any result. Two mechanisms could break it and neither is
used:
  - O_DIRECT changes where the bytes come from (the device, not the page cache), not which bytes. The
    aligned window adds padding at the front only, which is copied past.
  - the repack is per-expert and pure (nc_gguf.hpp:436-458).
No operator sign-off under rule 72 and no quality gate are required. If the operator wants a gate anyway,
the strong one that bypasses the W2 sampling bug is a --dump-taps comparison of block_xx_streams.bin
between the two arms on the same prompt in the same boot (written at nc_engine.cu:7282-7286, dump_f32_device
of g.d_streams, blocks b <= 5 and the last block; embed.bin at :7158-7160 if a second point is wanted): identical
bytes prove the read path and do not depend on the temperature-0 sha defect (window_summary.txt section 6).
Recommended over a token sha.

====================================================================
5. FAILURE MODES AND THEIR HANDLING
====================================================================
| # | mode | handling | user-visible |
|---|---|---|---|
| f1 | short read, e.res below requested | retry that expert once synchronously through read_expert_blob; a second failure fails the batch | same error text as today, forward poisoned at :7270 |
| f2 | O_DIRECT open fails (fs, seccomp, fuse) | one warning, odirect=false for the process, plain pread on the buffered fd | "read pipeline: O_DIRECT unavailable: errno, using buffered pread" |
| f3 | a reader thread dies (bad_alloc in the scratch, a pread that returns 0 twice) | the failure is captured into that batch's err, wait_ready returns false, forward poisons as today; the thread itself is not replaced, because a dead reader on an idle pipeline is the same failure one batch later | same error text as today |
| f4 | alignment | only the reader scratch is an O_DIRECT target and it is posix_memalign(4096); the pinned ring is never one, so cudaMallocHost alignment does not matter | none |
| f5 | readahead / page cache | O_DIRECT removes readahead for this fd only; the GGUF buffered fds (nc_gguf.hpp:617) stay for the loader. read_bytes rises at most 0.5 percent from padding, so an A/B must compare host_file_stream_bytes, the logical figure | none |
| f6 | thread shutdown / join | stop() at :4174 as the first statement of unload(): set stop, notify, join the stager and readers, free no memory. free_ring() only AFTER the copy_stream sync that free_all does at :770-771, so no queued H2D copy can still be reading the ring when it is unmapped. The O_DIRECT fds are borrowed from NcGgufDir, so nothing here closes them (double close). Both are idempotent and safe on a partially initialised pipeline, because a load failure returns through unload() too | unload stays silent |
| f7 | poisoned forward mid-layer | cancel_epoch(): queued batches dropped, in-flight reads complete into slots nobody consumes, epoch bump so the next request re-submits from zero | error path unchanged |
| f8 | host memory gate | charge() before allocating; on refusal the existing planned-host-memory error names the ring and points at --host-total-gb | load refusal, no silent fallback |
| f9 | batch count differs between submit and consume | impossible by construction: submit copies the list and returns the count, and the consumer walks plan.cold_pcie with the same stride | none |
| f10 | 2 cards | one pipeline, one ring and one epoch table in Impl (3.5b), credit events per card because an event is device-bound, stager sets the owning device per batch before the wait (about 1 us) | none |
| f11 | Windows / non-Linux | O_DIRECT and threads are portable; the O_DIRECT open is #if !defined(_WIN32) with the read_raw buffered fallback (nc_gguf.hpp:727-745), so the flag is refused at load only where the fallback cannot reach the same bytes, and the default off keeps every build usable | refusal only when asked for |
| f12 | elastic / peer / MTP / super-chunk paths | armed only when sc_rows <= 0 and the ring exists; every other call keeps the synchronous read and prints the fall-through reason once | none |
| f13 | an aligned window crosses EOF (last tensor of a shard) | align_up is clamped to the shard size from shard_size(), and the pread is shortened to that; the wanted range is always inside the tensor, so the shortened read still covers it. nc_gguf.hpp's bounds check (:723) keeps its own meaning | none |

Thread and event discipline to state in the code, learned from the existing ping-pong:
  - the two DEVICE-path events keep today's treatment: ev_cold_compute is pre-recorded at :6169 and
    ev_cold_copy is not, which is a latent defect the prefetch design flagged at 4.2 gate 1. Pre-record both
    in the same place. The pipeline does not fix that gate for its own credit; it fixes it for the device
    path, and the two are separate concerns.
  - the HOST slot credit is NOT an event. It is the slot_done[] counter plus the mutex of section 3.3, with
    a per-slot completion event whose only job is to wait for a copy the counter already proved was enqueued.
    No pre-record, because an event recorded at load is already complete and cannot distinguish "consumed"
    from "never used" (c3b). u2c asserts the opposite of the earlier draft: that no wait is ever issued on a
    slot that has never been used, and that the counter is only published after the event is on the stream.
  - the shared ev_cold_copy[2] keeps exactly its current job (gating ev_cold_compute 2 batches on) and is
    never used as the host credit.
  - cudaEventSynchronize from a foreign thread is legal; the stager must cudaSetDevice first (f10), and it
    must not hold mtx_ while it synchronizes, or the consumer could block behind a device wait.

====================================================================
6. FLAGS, DEFAULTS, AND THE INERT PATH
====================================================================
| flag | env | default | effect |
|---|---|---|---|
| --nc-read-ring N | STRATA_NC_READ_RING | 0 = off | HOST batches in the ring, clamp 0 or 4..16; 0 allocates nothing, starts no thread, opens no fd |
| --nc-read-threads N | STRATA_NC_READ_THREADS | 4 | reader threads, clamp 1..8; 4 is where the measured drive rate goes flat |
| --nc-read-direct 0 or 1 | STRATA_NC_READ_DIRECT | 1 | O_DIRECT on the pipeline fds with the f2 fallback |
| --nc-read-repack 0 or 1 | STRATA_NC_READ_REPACK | 1 | 1: readers convert raw to OCP straight into the ring slot (c2). 0: the slot holds the raw ranges and the consumer converts into one extra 31.9 MiB host buffer before the copy. That is the no-c2 control leg (q5) |
| --nc-read-pipeline 0 or 1 | STRATA_NC_READ_PIPELINE | 1 when the ring exists | per-request switch, and the reason a same-boot A/B is possible: allocation is load-time, the path is request-time |

On the slot layout, so the control leg is honest: raw_w1 + raw_w2 = 3,342,336 B and eb.total() = 3,342,336 B
for this model's MXFP4 experts, so a slot is the same size in both modes and the ring does not grow when
repack=0. What changes is what the slot holds: OCP (repack=1) or the two raw ranges (repack=0). repack=0 adds
one pageable 31.9 MiB convert scratch, not a second ring. A K-quant expert has no conversion in either mode
(gguf_read_one_expert's K-quant branch, :2467-2470, reads straight into dst), so repack changes nothing there.

The switch is read once at the top of a forward and never mid-request, because the two paths number the device
buffers differently (cur toggle versus batch & 1). A request boundary is safe: the head's logits copy and the
sampling read drain g.stream before the forward returns, so the next request starts from an idle stream on both
buffers. Stated as a comment at the switch's read point and checked by u4b.

Inert guarantee for the default: --nc-read-ring 0 means the two cold stage buffers stay exactly as
allocated at :6146-6149, no event beyond the existing four is created, no thread exists, no fd is opened, no
byte is charged, and every loop body is the one compiled today. Gated in section 9, item g4.
New stats fields, appended to the same [nc-stream] line at :2447-2460:
  read_pipe_on, ring_depth, ring_readers, ring_direct, ring_repack, read_wait_ms, reader_read_ms,
  reader_repack_ms, read_inflight_max, short_reads, pread_fallbacks

====================================================================
7. EXPECTED GAIN
====================================================================
Reference: 78.3 s/chunk, 104.6 tok/s (MEASURED W2 16k S=0), 8192 tokens per chunk.

Each row is "the term that stays on the host thread after this arm", and the saved time is subtracted from
78.3 s. Repack time and overlap are stated per row because they are the two things that decide the result.

| case | exposed term after | saved | chunk wall | pp tok/s | source |
|---|---|---|---|---|---|
| today | 18.54 (read 11.80 + repack 6.74, both serial on the engine thread) | - | 78.3 | 104.6 | MEASURED |
| the wave's own floor case, taken as stated (-7 s) | 11.5 | 7.0 | 71.3 | 114.9 | DERIVED, corrects the wave's 111 |
| the wave's own band case, taken as stated (-8 to -14 s) | 10.5 to 4.5 | 8.0 to 14.0 | 70.3 to 64.3 | 116.5 to 127.4 | DERIVED, the wave band |
| reads parallel, repack on the host, drive fully overlapped | 6.74 repack + 0.60 warm-up | 11.20 | 67.1 | 122.1 | DERIVED, best case without c2 |
| all three levers, drive fully overlapped (1 batch of warm-up x 28 MoE layers x 21.5 ms) | 0.60 | 17.94 | 60.36 | 135.7 | DERIVED, ceiling |

Reading the table: rows 2 and 3 restate the wave's own two cases and only fix its arithmetic (c4). Rows 4
and 5 are the decomposition this lane can defend, because they are built from the two components measured
today rather than from a single overlap assumption. Row 4 is what a pread-only pool reaches when the drive
is fully hidden and the repack is not: 6.74 s of the chunk plus 0.60 s of warm-up, 122.1 tok/s, inside the
band, with the repack still serial. c2 then adds the repack again (17.94 against 11.20 saved) and moves the
result from 122.1 to 135.7 tok/s, past the band. So c2 pays, but it is the second half of the win, not the
thing that decides whether the arm pays. Both rows are DERIVED from the same two measured components, so the
difference between them is the repack and nothing else - which is also why leg A2b is worth one extra leg.
Row 4 also carries the warm-up term, which the wave's own band does not model: the first batch of each of the
28 MoE layers has no earlier compute of its own layer to hide behind, so 28 x 21.5 ms = 0.60 s stays exposed
even with a perfect ring. It is small next to the repack, but it is the reason the ceiling row cannot go to a
full 18.54 s of saving.
The contention risk is real and named, and the numbers are worth getting right because they decide the low
end of the band: the box has 16 CPUs, but the W2 reference leg ran under `taskset -c 0-2,4-7` with
--cpu-threads 7 (run_boot.sh:36-37, :215), so its pool was 7 threads and it was pinned to a 7-CPU mask with
CPU 3 left free for the card2 IRQ. The sampler normalises cpu time against ALL of /proc/stat, so its
eng_user_pct is a fraction of 16 CPUs: a mean of 36.1 percent in the both-idle samples is 5.8 CPUs, which is
82.5 percent of that 7-CPU mask. So the pool is not "13 threads on 16 CPUs, 6.1 busy"; it is 7 threads on a
7-CPU mask, 5.8 busy. Four readers that also repack are therefore four extra runnable threads against a mask
that has no idle CPU in it, which is a sharper contention story than the one the earlier draft told, and the
reason the low end stays at -8 s. The first thing the window should do is give the readers room: either
widen the mask to include CPUs 8-15, or run --nc-read-threads 1 as a one-leg probe. Both are named in
section 8, and leg A2b (repack off) measures the contention directly.

====================================================================
8. A/B MEASUREMENT PLAN, ONE BOOT
====================================================================
Regime unchanged (rules 45, 46): the operator standing regime, port 8010 only, prod 8009 never stopped,
STRATA_NC_STREAM_STATS=1, cached_tokens 0 asserted on every leg, chunk 8192, ctx 262144, promote 3,
--host-experts-gb 22, --host-total-gb 22, S=0.

One boot:
  --chunk 8192 --ctx 262144 --promote 3 --host-experts-gb 22 --host-total-gb 22 --nc-read-ring 6
  STRATA_NC_STREAM_STATS=1
Both arms of that boot run at the same host ledger and the same residency split; only
STRATA_NC_READ_PIPELINE differs. The ring is allocated in both, so the arena is identical and the residency
split is identical - that is the whole reason the switch is request-time rather than load-time. Both arms
therefore also inherit the same +622 host-only experts that the 22 GiB budget buys over today's 20 GiB boot,
so neither arm carries a first-request cold-start penalty the other does not (W2 1.4).
Record nc_read_ring=6 and nc_memory=22/22/0 in the preboot. The off arm is then not comparable to W2's
lw2b_16k (different budget, different residency); it is comparable to the on arm, which is what the A/B
needs. Quote W2 only as the historical reference.

| step | legs | prompt | gate to continue |
|---|---|---|---|
| PB | widen the boot to a 16-CPU mask and record it in the preboot (cpuset plus --cpu-threads), or keep 0-2,4-7 and say so | no model | the mask and pool size are recorded, because every CPU-contention number in section 7 is relative to them. The reference leg used 7 CPUs of 16, so a boot on 7 CPUs leaves the readers no room and predisposes the result against c2 |
| P0 | idle_disk_read_scaling.py, 1/2/4/8 threads, POSIX_FADV_DONTNEED | no model | stdout saved in the window dir; the 1,326 / 2,098 MiB/s pair confirmed or corrected before any leg is judged |
| A0 | one warm throwaway 8k | stamped nonce | engine healthy, a [nc-stream] line appears |
| A1 pair 16k | ra_off1, ra_on1, ra_off2, ra_on2 | stamped nonce per leg | chunk_wall_ms down at least 5 s, AND on the on arm (reader_read_ms + read_wait_ms) at most 0.6x the off arm cold_read_ms, AND streamed_experts and read_bytes within 0.1 percent of the off arm |
| A2 pair 8k | rb_off1, rb_on1 | stamped nonce | same direction; 8k is the higher read-share case |
| A2b repack control | rd_norepack_on1 (repack=0, pipeline on) | stamped nonce | compares against ra_on1: the measured size of c2, answers q5 from data instead of argument |
| A3 exactness | taps dump, on then off, same prompt | one prompt, --dump-taps once per arm | block_xx_streams.bin sha identical |
| A4 120k | rc_on1 | stamped 120k prompt | pp tok/s against W1 106.6 and against this boot 16k pair |
Alternate the arm order (off, on, off, on) so promotion warm-up cannot be read as an effect; a first-request
leg is not a baseline (W2 1.4). Report every number with its memory: VmHWM, min_avail, swap peak, per-card
VRAM peak, from the existing scope snapshot.

Three metric traps in this A/B, all caused by the design itself:
  t1. cold_read_ms goes to about 0 on the on arm, because the engine thread no longer reads. Comparing
      cold_read_ms across arms is therefore not a gain measurement but an on/off indicator. The gain is
      chunk_wall_ms; the term is (reader_read_ms + read_wait_ms) on the on arm, which is what read_wait_ms was
      added for. This is why A1's gate is written the way it is above.
  t2. read_share_pct and active_MiBps are both derived from cold_read_ms (:2443-2448), so they invert on the
      on arm (share collapses, active_MiBps explodes) without anything having changed on the drive. Do not
      quote them as evidence of a faster drive; quote reader_read_ms and the wall.
  t3. streamed_experts and read_bytes must MATCH across arms within 0.1 percent. If they do not, the ring
      changed which experts the arm reads (a resident expert taken from the file, or a batch split
      differently) and the leg is invalid regardless of its wall. That check is cheap and catches the f7
      epoch bug, a wrong slot mapping and a double-counted batch at once.
Scripts to reuse, not rebuild (rule 30): copy the whole w2 window directory and add the new fields -
run_boot.sh, check_boot.sh, run_leg.sh, run_gpu_sampler.py, slice_stream_stats.py, analyze_leg.py,
build_requests.py (already stamps nonces), run_scope_snapshot.sh, run_gate_monitor.sh. slice_stream_stats.py
parses key=value by regex, so appending fields keeps every existing column working.

====================================================================
9. BUILD, TESTS, GATES, EFFORT
====================================================================
Unit cases in nc_unit_test.cpp, no GPU and no window:
  u1 alignment: for the measured tensor offsets, align_down and align_up produce in-range windows, the
     wanted range lands at a fixed in-window offset, amplification at most 0.5 percent
  u2 batch split: n experts by cslots gives ceil(n/cslots) batches, the last one short, expert order kept
  u2b slot credit, the one that fails on an event-only design: model slot_done[], the mutex and the
     publish-after-enqueue order of 3.3 over 200 batches for R = 4, 6, 8, 16, with the stager deliberately
     allowed to run up to R batches ahead and the consumer deliberately stalled. Assert (a) the stager may
     write slot s for batch n only after slot_done[s] == n - R, (b) no read is issued on a slot whose
     slot_done still names an older batch, (c) no wait is issued on an event that was never recorded, and
     (d) no shared event (ev_cold_copy) is consulted. A version of this test that
     only checks "the event was recorded" passes for the vacuous design and must be rejected
  u2d counter: submit_cold() advances the absolute counter by ceil(n/cslots) for a piped layer, by 0 for an
     empty list, and by 0 for a super-chunk layer; a 28-layer sweep at two batch counts never repeats or skips
     a device buffer against an independent replay of the same sequence
  u2c no vacuous wait: every slot starts with slot_done = -1 and NO recorded event, and the stager's first
     claim on a fresh slot issues no cudaEventSynchronize at all; assert the call count is zero over the first
     R claims. Also assert the publish is strictly after the event record in program order, since a publish
     before it is the race this section exists to prevent. This is the inverse of the earlier draft's
     "pre-record all R", which was the defect: an event recorded at load is already complete, so
     pre-recording makes the gate pass while proving nothing
  u3 ring accounting: R=4..16 charge exactly R x cslots x eb.total() for the shared ring, charged ONCE
     regardless of n_gpus, plus the tables charged ONCE PER CARD (the block at :6147-6149 stays inside the
     per-card loop, d5). Assert the total is n_gpus-independent for the ring and n_gpus-proportional for the
     tables, and that the derived arena cap drops by the total (reuses nc_host_total_arena_cap at
     nc_unit_test.cpp:2205). A test that charges the ring per card passes today's code and is the d5 defect
  u4 inert: ring 0 allocates the same bytes as today, creates no extra event, starts no thread, opens no fd
     and reports no charge delta
  u4b switch: the request-time flag is sampled once per forward; a request that runs off then on (or on then
     off) yields the same device buffer for every batch position as a run of either arm alone, given the
     stream drain at the request boundary
  u5 repack path exactness: raw through gguf_read_expert_raw plus expert_blob_from_raw is byte-identical
     to gguf_read_one_expert on one real expert
Backends (AGENTS.md and CONTRIBUTING.md): nc_engine.cu, nc_engine.hpp, nc_gguf.hpp and nc_main.cpp are
shared, so both CUDA and HIP build; nc_read_pipeline.cpp is plain C++ with the O_DIRECT open under
#if defined(__linux__). The SYCL tree has its own nc_engine and is untouched. gfx906 link rules from
AGENTS.md apply to the HIP build; use the documented configure line, not a new one.

Load gates before any leg, reusing run_build_gates.sh and check_boot.sh:
  g1 sha of the booted binary and its commit recorded
  g2 "Host expert budget:" shows total 22.00 / 22.00 GiB and about +622 more host-only resident experts, so
     the arena did not silently drop (the W2 gate; the ring charge shows as a smaller arena than a 22 GiB
     boot without the ring)
  g3 "read pipeline: ring R= readers= direct= repack= slot= MiB" appears exactly once
  g4 with --nc-read-ring 0 the same binary prints no such line and the budget line matches today byte for
     byte (the inert gate)
  g5 VRAM post-load at least 512 MiB per card with no carrier present (A1 adds 0 VRAM; regression only)

Effort, 3 days, matching the wave:
  day 1  nc_read_pipeline.hpp/.cpp with plain pread and W threads; ring owned by Impl, device stage untouched;
         consumer rewire at :3911-3958; the resident memcpy branch inside the reader job (3.4); the epoch
         credit table (3.3, the largest single piece); submit at :3439; u1-u5
  day 2  O_DIRECT fds in NcGgufDir, aligned scratch, f1/f2 fallbacks, the stop/free_ring split at :4174 and
         the copy-stream sync (f6), epoch on the poison path, Windows refusal, new stats fields, inert
         byte-identity check
  day 3  two full builds (CUDA and HIP), gates g1-g5, one 8010 window: P0 drive re-measurement first, then the
         four A legs, then the taps exactness pair, then the report

====================================================================
10. WHAT THIS PLAN DOES NOT DO, AND THE TEXT IT CORRECTS
====================================================================
| # | item | why |
|---|---|---|
| n1 | no cross-layer read-ahead | the list does not exist before dispatch; that is A2 (read-once memo) or a loop restructure, not this arm |
| n2 | no super-chunk consumer | finish_moe_routed_superchunk keeps its synchronous read and prints the reason; W2 measured S above 8192 slower at both sizes |
| n3 | no read-once memo | 512 MiB host, separate arm, to be argued against the ring on the same ledger |
| n4 | no posix_fadvise RANDOM sub-arm | a second variable on a shared buffered fd; keep it out of the A/B |
| n5 | no GPU staging of host-resident experts | that is C1, 5-6 days, and it reuses this ring; A1 is its prerequisite |
Corrections to the wave text, for the next owner:
  w1 "the read issued a layer ahead of dispatch" becomes: issue the whole layer at dispatch; cross-layer
     run-ahead is unavailable without restructuring (c1).
  w2 "204 MiB for 64 slots" becomes: a slot is 31.875 MiB of payload (one whole batch, not one expert), and
     the stage is charged per card today, so the box holds 4 payload slots now. A shared ring at R=6 is
     206.25 MiB pinned (+63.75), R=4 is 142.5 MiB (exactly today) and R=16 is 525.0 MiB, which buys nothing
     (c3).
  w3 "floor -7 s = 111 tok/s" becomes 114.9 tok/s (c4).
  w4 cold_read is read AND repack; 6.74 s of the 18.54 s is the single-core repack, measured today at
     2,596 MiB/s. A pool that parallelises only pread caps near -12 s (c2).
  w5 "a ring of 8-16 batches instead of 2" becomes a ring of 6-8 HOST batches with the device ping-pong
     unchanged; the depth that matters is 4+ reader threads and one batch of lookahead, and the ring absorbs
     jitter on top of that (c3, c5).
  w6 "16-64 io_submit in flight" becomes 4 reader threads with 2 preads each in flight: no io_submit at all,
     because the drive's measured scaling is a thread-count result and a blocked pread already queues one
     request per thread (section 3.1).

====================================================================
11. OPEN QUESTIONS FOR THE OPERATOR
====================================================================
| # | question | default if unanswered |
|---|---|---|
| q1 | ring depth for the window: R=6 (206.25 MiB pinned, +63.75 over today, recommended), R=4 (142.5 MiB, exactly today's charge, zero ledger movement) or R=8 (270.0 MiB)? | R=6 |
| q2 | is an exactness gate wanted at all, given EXACT by construction and the temp-0 sha defect? If yes, is the --dump-taps block_xx_streams.bin sha acceptable? | taps sha, one pair |
| q3 | may the window take 8010 for one boot, no prod 8009 contact, standard window ownership? | ask before scheduling |
| q4 | the band tops out at 127 tok/s; if A lands above it (ceiling about 136), is the 8k pair enough to accept, or is the 120k confirmation required first? | 8k pair, then 120k |
| q5 | reader threads also do the repack, which competes with the CPU pool. The pool is 7 threads pinned to a 7-CPU mask in the reference leg, so there is no spare CPU in that mask. With repack in the readers the model says 135.7 tok/s (row 5); with it on the host thread 122.1 (row 4). Accept the contention, widen the mask, or hold the repack on the host thread? | readers do the repack (c2) with the mask widened to include CPUs 8-15. The pipe is same-boot switchable, so leg A2b (--nc-read-repack 0) answers the contention question from measurement instead of argument |

Source attribution: every MEASURED figure is from
out/nemochonk_window_20261229_nemochonk_superchunk_stream_stats_and_rocblas_table_w2/ (lw2b_16k_*,
b2_s0_engine.log, b2_s0_preboot.txt), from a script in out/nemochonk_io_investigation_20261229/ run by this
lane today (mxfp4_repack_bench), or from a direct read of the GGUF metadata and /proc, /sys and mount on
this box (K = 10, expert_count 512, block_count 40, aio-max-nr, nr_requests, ext4 noatime). The 1,326 /
2,098 MiB/s drive pair is the one number carried from an unpersisted run and is marked PROVISIONAL in
section 1 with a P0 step that re-measures it before any leg is judged. No measurement in this document was
produced by a boot, a GPU or the engine under load, and no file outside this journal was modified.
