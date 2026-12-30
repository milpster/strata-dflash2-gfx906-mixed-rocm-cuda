Read pipeline (A1 cold-read ring) implementation, 2026-12-29

Scope and result
Implemented the A1 producer/consumer cold-read pipeline exactly as planned in
journal/nemochonk_read_pipeline_implementation_plan_20261229.md (rev2). It is off by default: ring 0
allocates nothing, starts no thread, creates no event and opens no fd, so --nc-read-ring 0 keeps the
default path. Compile check on gfx906 passes with 0 errors. Not committed.

Files changed
  new  engine/src/nemochonk/nc_read_pipeline.hpp       197 lines
  new  engine/src/nemochonk/nc_read_pipeline.cpp       533 lines
  mod  engine/src/nemochonk/nc_engine.cu                +433 / -20 (my hunks only, see note below)
  mod  engine/src/nemochonk/nc_engine.hpp               +6 / -0
  mod  engine/src/nemochonk/nc_gguf.hpp                 +37 / -0
  mod  engine/src/nemochonk/nc_main.cpp                 +75 / -0
  mod  engine/src/nemochonk/CMakeLists.txt              +1 / -0
  new  journal/nemochonk_read_pipeline_implementation_20261229.md  (this file)

What each edit does
  nc_read_pipeline.hpp   NcReadOpts (slots, readers, odirect, repack), NcReadGeom (per-layer expert
                         geometry, so a reader converts without an engine type), NcColdJob (resident
                         arena pointer, or the two file ranges), NcColdBatch (POD), NcReadBatchStats,
                         NcColdSubmit, NcReadPipeline. Ceilings: NC_RING_MAX_SLOTS 16,
                         NC_RING_MAX_EXPERTS 32, NC_RING_MAX_SERV 8, NC_RING_ALIGN 4096.
  nc_read_pipeline.cpp   Pinned ring via cudaMallocHost, one stager plus W reader threads, per-batch
                         remaining counter, one global mutex over queue/jobs/credits/publication,
                         per-card non-pre-recorded slot events, O_DIRECT read_range with buffered
                         fallback, materialise (arena memcpy or pread + MXFP4 convert), wait_ready,
                         slot_copied (record event, then publish), reset_epoch, stop, free_ring.
  nc_engine.cu           Read-option plumbing; NcStreamStats read-pipeline accumulators and the new
                         key=value fields on the [nc-stream] line; gguf_read_expert_raw +
                         expert_blob_from_raw split out of gguf_read_one_expert; read_job_for_expert;
                         MoeDispatchPlan cold_pre_base/cold_pre_count/cold_pre_on; plane_serv_index;
                         submit_cold call in sync_and_dispatch_moe; consumer rewire in the cold loop
                         of finish_moe_routed (wait_ready, slot_payload, slot_copied after the four
                         memcpys, inline read only when not piped, no-repack convert arm); load-time
                         charge split (per-card tables here, one shared ring once) and the per-card
                         payload buffer skipped when the ring is on; pipeline creation after the per-card
                         loop and before the arena cap; reset_epoch at a prefill request start and on the
                         poison path; unload stop() first and free_ring() after the copy_stream drain.
  nc_engine.hpp          NcEngineOpts::read (NcReadOpts) and NcEngineOpts::read_pipeline.
  nc_gguf.hpp            O_DIRECT fd per shard (optional, errno kept), odirect_fd/buffered_fd/
                         odirect_errno/odirect_any/shard_size accessors, close() closes both fd vectors.
  nc_main.cpp            --nc-read-ring, --nc-read-threads, --nc-read-direct, --nc-read-repack,
                         --nc-read-pipeline; matching STRATA_NC_READ_* environment fallbacks; validation
                         (ring 0 or 4..16, readers 1..8) and help text.
  CMakeLists.txt         nc_read_pipeline.cpp added to _nc_core_srcs.

Compile check
Command (exactly as run, from /mnt/srcds/land-nemochonk/merge):
  sh run/compile_check_nc_engine_gfx906.sh engine/src/nemochonk/nc_read_pipeline.cpp \
     engine/src/nemochonk/nc_engine.cu engine/src/nemochonk/nc_main.cpp
Result: exit code 0, 0 errors, 488 warnings.
The script is a per-file -c object check, ROCm 6.1.0 userspace, --offload-arch=gfx906, gcc-15 pin
(--gcc-install-dir=/usr/lib/gcc/x86_64-linux-gnu/15). It never links, never boots and never touches a
GPU or the serving ports.

Warning count versus the HEAD baseline
Baseline measured the same way from a git archive of HEAD 84d8e9b0f7 in run/nc_readpipe_head:
  HEAD  nc_engine.cu + nc_main.cpp : 482 warnings
  after nc_engine.cu + nc_main.cpp : 486 warnings
  new   nc_read_pipeline.cpp       : 0 warnings
Warnings added by my change set: 0. nc_read_pipeline.cpp and nc_main.cpp contribute none, and no warning
line falls inside a hunk of mine. The +4 comes from another lane's uncommitted work in the same working
tree (six new cudaMemcpyAsync(g.d_task_of_pair, ...) nodiscard warnings, minus two that my one-line change
of the cold-stage memcpy source removed). Attribution method: the diff hunk list was walked, my hunks
identified by their markers, and warning sources compared kind-by-kind between the HEAD build and the
working-tree build (run/nc_readpipe_kind_delta3.sh).

Important caveat about the working tree
engine/src/nemochonk/nc_engine.cu was being edited by another lane throughout this task. The file grew
from 464 KB to 488 KB between my own edits, and there were minutes where it did not compile because of
their in-progress hunks (STRATA_NC_MOE_PARTIALS, level-2 stage timers with ev_trunk/ev_moe,
d_task_of_pair). My hunks are 22 of 61 in that file (433 of 722 added lines). The final compile above was
taken on a settled tree; all errors it reports are zero. Nothing outside engine/src/nemochonk/ (plus the
one CMakeLists.txt entry) and this journal was touched by me.

Deviations from the plan, with reason
 1. NC_READ_PIPELINE_SERV is named NC_RING_MAX_SERV. The plan's NC_SERV constant does not exist in the
    tree. All new constants use the NC_RING_ prefix (NC_RING_MAX_SLOTS, NC_RING_MAX_EXPERTS,
    NC_RING_MAX_SERV, NC_RING_ALIGN) to stay clear of the existing COLD_STAGE_BUFS naming.
 2. The pipeline does not own typed MoeLayerWeights. The plan's submit_cold(m, plan, g, ...) became
    submit_cold(const NcColdBatch*, int, int sc_rows): the engine builds POD batch/job/geometry values and
    the pipeline reads file offsets itself through the GGUF descriptors it is handed. Reason: keeps
    nc_read_pipeline.* free of engine translation-unit types and keeps the dispatch plan copyable.
 3. reset_epoch() is the single mechanism for both the request start and the poison path, instead of the
    plan's separate cancel_epoch(). It drops the queued batches, waits out stager and readers, synchronises
    the outstanding slot events and resets the counters; a request start then simply resubmits from zero.
 4. The ring is not created when a super-chunk visit is armed, when --elastic is set, or when the MTP head
    reads its experts from another GGUF file; each keeps the synchronous read and prints the reason once
    (plan f12 allows the fall-through). The MTP case is a load-time decision rather than a per-layer one
    because the inline read must never touch a ring slot: with the ring armed, the request-time off arm
    (--nc-read-pipeline 0) and every single-token call stage into a per-card pinned "inline" batch
    (g.h_cold_inline) instead, so no path reads into a slot a queued copy may still own.
 5. The --nc-read-repack 0 control leg was completed in the engine thread: the slot then holds the two raw
    ranges and the consumer converts them into the pipeline's one pinned convert buffer before the H2D
    copy. Its cost is folded into reader_repack_ms so the two arms stay comparable in one counter.
 6. short_reads and pread_fallbacks are printed as request deltas against a load-time base, because the
    pipeline's counters are load-lifetime while [nc-stream] reports one request.
 7. The ring's host-budget charge is one batch's payload (cslots * max_eb_total) and the per-card charge keeps
    that card's cold tables plus, when the ring is armed, the one pinned inline batch. The plan charged only
    the ring; the inline batch is the price of never reading into a ring slot from the engine thread.
 8. Three defects found while reviewing the finished code, all fixed before this journal closed: the
    in-flight expert counter was decremented but never incremented (an epoch reset could return while a
    reader still wrote a slot); the ring decision was read from a field assigned only AFTER the per-card loop,
    so every card still charged and allocated its payload beside the ring; and with the ring armed, an
    inline-staging layer shared slot 0 with queued piped batches.

Open issues (none of them a compile problem)
 1. No run-time validation was done and none was asked for: no boot, no forward, no A/B measurement. The
    pipeline's correctness under load (slot credit ordering, O_DIRECT fallback, super-chunk fall-through)
    is argued from the code, not measured.
 2. The plan's u5 byte-identity claim for the repack arm (a u5 comparison against the synchronous read on
    the same experts) is still open; the two conversion sites were collapsed into one
    expert_blob_from_raw, which is what that comparison needs, but the comparison itself was not run.
 3. On gfx906 nc_tc_ok() is always false, so the tensor-core cold kernels are never selected here and the
    piped path was only exercised at the level of the compiler.
 4. The working tree is shared with another lane editing nc_engine.cu; a future commit of this change set
    has to stage only my hunks, or wait until their work lands.
