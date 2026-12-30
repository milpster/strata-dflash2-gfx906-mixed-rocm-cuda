NemoChonk gpu_sync / router_sync design: what was implemented, what was skipped and why
2026-12-30. Fixer lane. No boot, no GPU, no staging, no commit, prod 8009 and probe 8010 untouched.
Repo /mnt/srcds/land-nemochonk/merge, branch nemochonk-merge, HEAD 84d8e9b0f7.
Source design: journal/nemochonk_gpu_sync_and_router_sync_reduction_design_20261229.md (APPROVED rev2).
Working tree is dirty from other lanes (decode D2 implementation, read pipeline, phase timers); my own
edits are isolated in run/nc_s3s1_my_hunks.diff and nothing else was touched.

====================================================================
0. RULING FIRST: ONE OF THREE PIECES LANDED
====================================================================
| piece | design gate | ruling | why |
|---|---|---|---|
| S1 cold staging depth | default-off env, default path byte-identical | LANDED | design 3.3 states the default-off gate explicitly |
| S3 five no-op sync removals | none; design says exact but worth zero | SKIPPED | not default-off gated, and 3.3/2.1 require per-site buffer/event additions |
| S2a router reorder | gated on !dec_q8, NOT on a default-off env | SKIPPED | gate is a runtime branch, not a default-off switch; also needs a new event and a new prefill activation image |
No default behaviour changed. The engine with STRATA_NC_COLD_STAGE_DEPTH unset allocates, charges, indexes
and frees exactly what it did before (proved by construction in section 3).

====================================================================
1. S1: WHAT LANDED
====================================================================
File changed: engine/src/nemochonk/nc_engine.cu. No change to nc_engine.hpp or nc_main.cpp: the depth is an
env read inside the engine, so neither the public options struct nor the CLI needed a field.
Diff of my edits alone: 10 hunks, +56 / -13 (run/nc_s3s1_my_hunks.diff, 138 lines including context).

  1. before nc_superchunk_row_bytes(): NC_COLD_STAGE_DEPTH_MAX = 8 and nc_cold_stage_depth(), a one-shot env
     reader beside the existing nc_moe_partials_mode() style. Unset, empty, non-numeric or outside 2..8 prints
     one line and keeps 2.
  2. GpuCtx: COLD_STAGE_BUFS stays 2 (the shipped depth, same name), COLD_STAGE_BUFS_MAX = 8 is added, and all
     ten arrays now size to COLD_STAGE_BUFS_MAX. cold_stage_depth is a new int field defaulting to 2.
  3. free_all(): the per-buffer destroy/free loop runs to cold_stage_depth, and the depth is reset to 2 beside
     cold_stage_slots = 0 so a reload cannot inherit a stale depth.
  4. super-chunk staged loop: cold_stage_cur ^= 1 becomes (buf + 1) % cold_stage_depth.
  5. chunk-major staged loop: same change on the non-piped branch only; the piped branch keeps its (batch & 1)
     device mapping untouched.
  6. load: the pinned-host charge and the allocation loop use cold_stage_depth instead of COLD_STAGE_BUFS, so
     the ledger and the allocation move together and cannot disagree.

Design 3.3's list is followed point for point, including the load-bearing detail it names: the pre-record of
ev_cold_compute for every buffer (unchanged line) is what makes a fresh buffer's first wait at the top of a
batch return immediately. Buffers at or above the depth stay null and are never indexed.

====================================================================
2. S3 SKIPPED: THE DESIGN DOES NOT GATE IT DEFAULT-OFF
====================================================================
Design 0 and 2.1 call S3 "the sync removals that are exact but worth zero" and 2.2 says "S3 keeps them as
documented no-ops". Read strictly, that is a documentation decision, not an implementation gate, and 2.1
shows why it is not a pure deletion either:
  #1 needs g.h_groups double-buffered: a second pinned 3.1 MiB buffer and a second event.
  #2 needs the same on PeerCtx::h_groups.
  #3, #4, #5 are ring waits the design explicitly says to leave alone (2.1: "a deeper ring would only be bought
     with pinned memory for no measured return").
  #7 is a launch flag, --peer-direct 1, not a code edit.
The brief's premise that a redundant sync removal cannot alter results holds only where the sync is genuinely
redundant, and the design does not say #1 is redundant: it says it is a WAR fence on a single pinned buffer
that a double buffer would relax. Removing the wait without adding the second buffer would be a silent
host-write race into a buffer the GPU is reading. That is a correctness change with no measurement to justify
it, so per rule 12 it is not touched. The design's own conclusion, "not a lever", is honoured by leaving the
code alone. This is reported as skipped, not as done.

====================================================================
3. S2a SKIPPED: GATE IS A RUNTIME BRANCH, NOT A DEFAULT-OFF SWITCH
====================================================================
Design 4.2 ends the S2a edit with: "gate it on !dec_q8 (or simply on chunk > 6) with the current order kept for
the decode branch." That is an always-on behaviour change for prefill, not an env-gated default-off arm, and
the brief authorises only pieces the design marks default-off with a byte-identical default. Three further
reasons from the design text itself:
  a. It needs a second activation image for the decode case (4.2 hazard) and a new plan-boundary event
     recorded after :2975 with :3031 waiting on that instead of g.ev_router. Neither exists today; :3031
     currently synchronises g.ev_router and stamps router_sync_ms there.
  b. It is inseparable from S2's latent-D2H move in practice: 4.4 requires four ordering pieces (producer
     event on g.stream, waitEvent on copy_stream, its own completion event, and ONE host wait ahead of BOTH
     the peer consumer at :3464-3465 and the pool consumer at :3573-3575). Splitting S2a from S2 would leave
     the latent D2H on g.stream inside the window the reorder is trying to shorten.
  c. Design 4.2 sizes S2a alone at -0.0 to -0.4 s/chunk, and section 6 puts it in Stage 2 with S2, measured
     in one boot. Implementing half of a two-part measured arm would make the Stage 2 result unattributable.
S2a is therefore left for the Stage 2 lane as one arm, per the design's own measurement plan.

====================================================================
4. DEFAULT-PATH EQUIVALENCE, BY CONSTRUCTION
====================================================================
With the env unset:
  cold_stage_depth is 2 everywhere. (buf + 1) % 2 is bit-identical to buf ^ 1 for the only values it can take
  (0 and 1), so both advance sites produce the same index sequence.
  The charge and the allocation loop iterate 2 times, as before, over the same two slots.
  free_all() iterates 2 times, as before.
  The ten arrays are larger by capacity only: 6 unused pointer slots per array on the struct, no heap change.
  Under --nc-read-ring the depth is forced to 2, and that arm already used only slots 0 and 1 via (batch & 1),
  so it is untouched even when the env is set.
No arithmetic, no kernel, no batch order and no read sequence changes at any depth. S1 remains exact in the
sense of design 3.5: identical kernels, identical operands, identical sequence of adds, fewer stalls.

====================================================================
5. COMPILE CHECK
====================================================================
Command, on the touched file, gfx906 HIP userspace, no link, no run:
  sh run/compile_check_nc_engine_gfx906.sh engine/src/nemochonk/nc_engine.cu
Result: exit 0, 0 errors, 486 warnings. Log: run/nc_s3s1_cold_depth_compile_20261229.txt
Baseline for comparison, same harness on the same tree with only my hunks reversed
(run/nc_s3s1_pre_fixer_nc_engine.cu): exit 0, 0 errors, 486 warnings.
Log: run/nc_s3s1_cold_depth_compile_baseline_20261229.txt
The warning message multiset is identical between the two: my edits add no diagnostic. All 486 are the
pre-existing -Wunused-result class from the cuda_runtime.h hip_compat macros and the run_segment template,
none on a line I touched. No new warning, no suppression added.
nc_engine.hpp and nc_main.cpp were not edited and were not re-checked; their dirty state belongs to the other
lanes.

====================================================================
6. OVERLAPS WITH CONCURRENT LANES
====================================================================
| lane | file | overlap with my hunks | action |
|---|---|---|---|
| decode D2 implementation | nc_engine.cu, nc_main.cpp | none in my 10 hunks | left untouched |
| read pipeline / --nc-read-ring | nc_engine.cu | adjacent: my depth resolve sits two lines above the ring charge, and I read ring_wanted to force depth 2 in that arm | only added lines, no ring line altered |
| W3 build lane | read-only | none | none |
The tree was dirty on entry (15 tracked files, ~150 untracked). I did not revert, reformat or reorder a single
foreign line. My hunks were isolated by reversing them into run/nc_s3s1_pre_fixer_nc_engine.cu and diffing,
which is the file used for the baseline compile above.

====================================================================
7. DEVIATIONS FROM THE DESIGN TEXT
====================================================================
| item | design | implemented | reason |
|---|---|---|---|
| env name | unnamed; "a one-off env read beside nc_stream_stats_env()" | STRATA_NC_COLD_STAGE_DEPTH | brief names it COLD_STAGE_DEPTH; STRATA_NC_ prefix matches the neighbours |
| capacity constant | COLD_STAGE_BUFS_MAX = 8 inline | NC_COLD_STAGE_DEPTH_MAX = 8, COLD_STAGE_BUFS_MAX = it | one literal for both the clamp and the array bound |
| free_all reset | not mentioned | cold_stage_depth reset to 2 | a reload after free_all must not inherit a raised depth |
| read ring | not mentioned | depth forced to 2 when the ring owns the payload | the ring's device mapping is (batch & 1); allocating 4 slots there would be dead pinned memory |
| nc_stream_stats_env() | the named anchor | anchored before nc_superchunk_row_bytes() | no symbol of that name exists in the tree; placed with the other env readers |
Everything else in 3.3 is implemented as written: the ten-array storage change first, the modulo advance, the
charge multiplier, the allocation loop, the free loop, and the pre-recorded compute events.

====================================================================
8. OPEN ISSUES FOR THE OPERATOR OR THE NEXT LANE
====================================================================
o. Nothing is measured. Design section 6 Stage 1 wants depth 3 AND depth 4 in one boot each plus a depth-2
   control in the same boot, with gpu_sync_ms, cpu_join_ms, chunk wall, the g1 identity fields and the boot-line
   vram_experts (4,284 at depth 3, 4,256 at depth 4 against 4,312 today). No boot was run by this lane.
o. Design R6 is not discharged. read_expert_blob can fail mid-batch and poison the forward; at depth 4 up to 3
   more buffers hold bytes for a request that is being poisoned. The failure path was not re-read here beyond
   confirming it returns false and leaves the buffers owned by the ctx. It must be re-read before a depth-4 leg
   runs, as R6 itself says.
o. Design 3.3 pricing is not enforced in code. Depth 4 costs 2 slot-sets = 28 experts a card. The load charges
   pinned host and device headroom but does not refuse a depth whose slot-set price the arena cannot pay; the
   existing host_budget.charge and the 512 MiB post-load gate are the only guards. A depth arm should confirm
   vram_experts matches the pricing before its tok/s is read.
o. Depth 3 is the one-slot-set variant (-14 experts/card, +35.625 MiB). It is fully supported by this edit
   (any depth 2..8), and it is the arm the design asks for alongside depth 4.
o. S3 and S2a remain unbuilt by design decision, not by omission. If the operator wants S2a before Stage 2, it
   should land with its four 4.4 ordering pieces and its second activation image in one change, not alone.
