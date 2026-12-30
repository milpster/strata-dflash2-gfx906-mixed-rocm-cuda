NemoChonk prefill phase-timer instrumentation - implementation - 2026-12-29

Lane: fixer. Implements steps 1 and 2 of journal/nemochonk_prefill_phase_timer_instrumentation_design_20261229.md
(rev 2, APPROVED). Step 1 = per-layer MoE stage pair, step 2 = per-block trunk span pair, which the design names as
the minimum set (6.3). Nothing was measured on hardware by this lane: no boot, no GPU, no prod 8009/8010 contact.
Nothing committed. Repo /mnt/srcds/land-nemochonk/merge, branch nemochonk-merge, HEAD 84d8e9b0f7.

1. WHAT WAS BUILT

  1.1 Level parser (design 1.3), nc_engine.cu:57-102
    nc_stream_stats_env() -> nc_stream_stats_level(). Read once into a function-local static, trim surrounding
    whitespace, empty/unset = 0, numeric value parsed base-10 and CLAMPED to 0..3, the literal ">=3" also 3, and
    anything else 0 plus one warning line on stderr. Verified against the same source text in a standalone host
    build (section 4): 1->1, 2->2, 3->3, 7->3, 10->3, " 2 "->2, ">=3"->3, and 'abc'/'yes'/'3x'/'1.5'/'-1' -> 0 with
    the warning where the string is not a number.
    One deliberate behaviour change against today, as the design states: the old boolean turned "abc" ON, the new
    parser turns it OFF with a warning. Off is the safe direction.
    STRATA_NC_MOE_PROBE named below level 2 prints one warning in the same reader and is left off (design 4.3).

  1.2 NcStreamStats, nc_engine.cu:149-219 (NcMoeStageRecord at 149)
    enabled = (level >= 1) kept, so all four existing read sites are untouched. Added perf = (level >= 2).
    Added trunk_ms, trunk_blocks, block_span_ms, block_id and a new NcMoeStageRecord list, all zeroed in begin().
    The existing [nc-stream] fprintf was NOT changed: no field appended, so level 1 stays byte-identical (rule 12).

  1.3 Event storage and lifetime
    32 span pairs (64 events) plus 32 stage pairs (64 events) = 128 timing events per card, as sized in design 2.2.
    Created with cudaEventCreate (timing enabled) only when level >= 2, so a level 0/1 load allocates nothing and
    keeps its exact schedule. Destroyed in GpuCtx::free_all().

  1.4 Trunk spans, chunk-major (design 2.2)
    Open at the top of the block body, after the cross-card bridge copy (which the design deliberately excludes);
    close at the block's own last trunk point BEFORE the MoE hand-over, so a dense block records its span too.
    That placement detail is the one the design says must not move.

  1.5 Trunk spans, super-chunk Pass A
    Open after the bridge copies, close on the blank line after the Pass A c0 loop and before "if (!moe) continue"
    (design D3), not inside the MoE branch.

  1.6 MoE stage pairs, both paths
    One pair per MoE layer per card, opening immediately before sync_and_dispatch_moe and closing immediately
    after finish_moe_routed returns. The record carries the plan's own counters (groups, rows, max_g, cold, peer,
    cpu_groups); no timer of its own, as the design requires.

  1.7 Read-out, print_stage_stats(), nc_engine.cu:2631-2704
    One cudaSetDevice + cudaStreamSynchronize per card, its duration measured and printed as drain_ms, then the
    [nc-trunk] and [nc-moe] lines in the design's key order (6.2). top5= uses the "block:ms;block:ms" form.
    kernel_ms and host_gap_ms print -1 because the level-3 per-launch ring is not part of steps 1-2, so a reader
    can never mistake a stage_ms for a kernel time (4.4). Counters are reset after each read-out.

2. FILES CHANGED

  file                                  my lines        note
  engine/src/nemochonk/nc_engine.cu     +306 / -11      15 hunks, all of this change
  engine/src/nemochonk/nc_engine.hpp    none            byte-identical to the pre-edit snapshot
  engine/src/nemochonk/nc_main.cpp      none            byte-identical to the pre-edit snapshot
  journal/nemochonk_prefill_phase_timer_implementation_20261229.md   this file

  Diff stat for my hunks only: 15 hunks, 306 added lines, 11 removed lines (the 11 are the two reader functions and
  their call sites replaced by the level reader, plus the two forward-path gates). The full nc_engine.cu diff in the
  tree is much larger because the read-pipeline lane is editing the same file at the same time (section 5).

3. COMPILE GATE

  Command, exactly as run, and it never boots, links or touches a GPU:

    OUT=run/obj-phase-timer sh run/compile_check_nc_engine_gfx906.sh engine/src/nemochonk/nc_engine.cu

  Toolchain inside that script: /opt/rocm-6.1.0/llvm/bin/clang++ -O1 -std=c++20 --offload-arch=gfx906
  -Wall -Wextra -Werror=return-type, with --gcc-install-dir=/usr/lib/gcc/x86_64-linux-gnu/15 and
  -isystem /opt/rocm-6.1.0/include (the mandatory gcc-15 pin).

  result: exit 0, 0 errors, 243 warnings on the gfx906 pass and 243 on the host pass. Final run after the last
  refinement is run/phase_timer_final2.log.

  Warning delta against the HEAD baseline: HEAD (84d8e9b0f7, nc_engine.cu from git show) compiles with 240 and
  240. The current tree therefore carries +3 per pass, and NONE of it is mine:
    - every warning line number in my 13 hunks was checked; the only warnings inside my hunk regions are the
      pre-existing ones at nc_engine.cu:957, 958, 960, 973, 974 (cudaEventDestroy/cudaStreamDestroy calls that
      were already there and only fell inside a widened hunk range).
    - the only new-warning source text in the tree that HEAD does not have is
      cudaMemcpyAsync(g.d_task_of_pair, h_task_of_pair.data(), ...) x6, which belongs to the determinism lane's
      STRATA_NC_MOE_PARTIALS change.
    - my own event calls return values that are consumed, so they add no nodiscard warning; the first draft added
      6 and they were fixed rather than left.

  Side checks, both exit 0 with 0 errors: nc_main.cpp compiles clean through the same script.

4. VALIDATION RUN FOR THE PARSER

  run/phase_timer_level_test.sh builds nc_stream_stats_level() out of the engine source into a host-only test
  binary (g++, no ROCm, no device) and runs it over 14 values. Observed: ""->0, 0->0, 1->1, 2->2, 3->3, 7->3, 10->3,
  " 2 "->2, ">=3"->3, abc/yes/3x/1.5 -> 0 with one warning, -1->0. STRATA_NC_MOE_PROBE=12 at level 1 prints the
  needs-level-2 warning and stays off; at level 2 it prints nothing.

5. OVERLAP WITH THE READ-PIPELINE / DETERMINISM LANE, AND HOW IT WAS WORKED AROUND

  That lane edits nc_engine.cu, nc_engine.hpp, nc_main.cpp and CMakeLists.txt concurrently. Four collisions
  happened and are reported rather than silently absorbed:

    a. Line drift. Their edits moved every anchor the design quotes by roughly +400/+550 lines. All my edits were
       anchored on code text, never on line numbers.
    b. Two mid-flight compile failures that were theirs, not mine: undeclared Tmax/K at their new
       h_task_of_pair block, then undeclared cold_batch_base/K_/Tmax/T inside their STRATA_NC_MOE_PARTIALS block in
       finish_moe_routed. I did not touch either block. I waited for their fix and re-ran the gate; their code now
       compiles.
    c. One transient segfault of the HIP device compiler ("<built-in>: source file is not valid UTF-8") while the
       box was at load average 13.7 with other lanes compiling. Re-ran, compiled clean; not a source error.
    d. No line of theirs was reverted, reformatted or edited, and none of my hunks overlaps theirs. The proof is
       mechanical: my 15 hunks reverse-apply cleanly onto the current tree, and doing so leaves ZERO references to
       any of my symbols, so the remainder is exactly their work.

6. DEVIATIONS FROM THE DESIGN, EACH WITH ITS REASON

  1. Level 2 is gated on T > 1, the same gate the existing [nc-stream] line uses. Without it a decode step would
     record and drain per token and distort the decode path it is not meant to measure. Consequence to state: on a
     level-2 leg the stage timers cover prefill only.

  2. Read-out is per chunk, not once per request. The design puts the drain in print_stream_stats at chunk end, but
     the per-card pair sets are 32 and one chunk's blocks plus MoE layers already fill about 20 + 14, so two chunks
     in one forward would overrun them and the later chunk's numbers would be dropped. print_stage_stats() is
     therefore called once per chunk in the chunk-major loop and once per super-chunk visit. That is still "once
     per card per chunk" for one-chunk legs; on a multi-chunk leg drain_ms is paid per chunk and is printed, so its
     cost stays visible. This is the one place where a level-2 leg's wall differs from what 2.2 assumed.

  3. No probe ring, no [nc-cpu] and [nc-layer] lines, no level-3 trunk split. Deliberate: the design's 6.3 names
     steps 1 and 2 as the minimum set and this task is that set. Steps 3-6 remain open.

  4. STRATA_NC_MOE_PROBE is parsed (warning, off below level 2) but no ring is allocated, because the ring is step
     level 3/4.3, not in scope. A reader who sets it sees the design's configuration warning and no ring, which is
     the behaviour 4.3 specifies for the misconfigured case.

  5. max_g is not reported when the plan took the group-packet path, and not reported for a super-chunk visit whose
     groups are rebased per batch, because the host table at that moment is not the width the launch used. It is
     printed as 0 there rather than invented. Every other field is a real plan counter.

7. OPEN ISSUES

  - Not run on hardware by this lane: no leg, no drain_ms figure, no [nc-trunk]/[nc-moe] line observed. The gate
    (design 6.4) is the next step and needs an approved window: level 1 byte identity against
    lw4b_8k_stream_stats.txt, level 0 vs level 1 wall, and the arithmetic sanity check that the per-card sum of
    [nc-moe] stage_ms plus [nc-trunk] trunk_ms does not exceed chunk_wall_ms.
  - The harness change the design names (one added select-and-write pass in slice_stream_stats.py for
    [nc-trunk]/[nc-moe]) is not done: it lives outside engine/src/nemochonk/ and this task forbids that.
  - The design's D5 consequence for the DSA plan (its rev-4 rule 5 says "3" and "10" fall to level 0; under the
    clamp they are 3) is implemented as the design says, but that plan document still needs its correction.
  - The other lane's STRATA_NC_MOE_PARTIALS and read-pipeline work is uncommitted in the same file. Whatever commit
    this lands in must be split so the two features are reviewed separately.
