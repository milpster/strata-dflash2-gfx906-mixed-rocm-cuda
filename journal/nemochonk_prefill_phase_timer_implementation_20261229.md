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

8. REVISION: LEVEL-2 LOAD SEGFAULT FIX (2026-12-30, found in the W3 GPU window)

  WHAT WAS WRONG
    A boot with STRATA_NC_STREAM_STATS=2 segfaulted in NcEngine::load, twice, 11 s after the load line and before
    the host expert budget line. Evidence: out/nemochonk_window_20261230_w3_prefill_measured_wave/
    FAILURE_timer_level2_load_segfault.txt.
      kernel: strata-nemochon[2749767]: segfault at 10 ip 000000000044a6d6 error 4
      gdb: NcEngine::load + 26534 ; disassembly movzbl -0x31a8(%r11),%rbp with %r11 = 0x31b8, so 0x31b8 - 0x31a8
      = 0x10, exactly the fault address.

  CAUSE
    The level-2 DSA/WY pair sizing ran inside the per-GPU allocation loop (nc_engine.cu:6645-6670) and read
      const auto& spec = impl_->blocks[(size_t)b].spec;
    impl_->blocks is emptied in free_all (:5042) and only resized at :6747, i.e. AFTER that loop. So blocks was
    empty, blocks[b] indexed a null vector start, and .spec was read out of address 0. The 0x718 bytes per block
    entry match the offset arithmetic in the faulting instruction exactly. The STRATA_NC_DSA_PROBE ownership test at
    :6677 read the same empty vector and would have faulted on its own as soon as a block was named.

  FIX (engine/src/nemochonk/nc_engine.cu only, three reads changed, no line moved)
    The block only needs each block's mixer kind, and cfg_.blocks already carries it: BlockSpec is fully loaded
    before load() runs, the placement spans are indices into it, and impl_->blocks[b].spec is only a copy of it made
    at :6762. The pass therefore reads cfg_.blocks instead of impl_->blocks[b].spec at :6648, :6660 and :6677. This
    keeps the pair sizing where the per-card event creation already is, so nothing about the load order, the
    allocation order or the card's device context changes. Verified per card: cfg_.blocks[b].mixer is the same bit
    the copy carries, so the pair count, the slot assignment (layer, role) and dsawy_n are identical to what the
    original code meant to compute.

    One guard added at the same place, same defect class: the fill loop now runs only when need > 0. After the
    over-pool refusal need is cleared to 0, but the old code still walked the span and wrote g.dsawy[slot] with slot
    past DSAWY_SLOTS_MAX (64) - a stack overrun into dsawy_n and ev_probe. Unreachable on this model (a span of at
    most 40 blocks needs at most 80 pairs, and the refusal needs a span that is all DSA and GDP), which is why it was
    never seen, but it is one word of guard on the same code path. Behaviour on any span that fits is unchanged.

  WHAT WAS CHECKED AND LEFT ALONE
    - Default path, level 0 and level 1: the whole block is inside if (impl_->stream_stats.perf), which is
      nc_stream_stats_level() >= 2, so a level 0/1 load allocates no event and executes none of this. Byte identity
      of level 1 holds by construction; nothing outside that branch was touched.
    - Level 3: level 3 is the same perf flag (perf = level >= 2), so a level-3 boot enters this block; it is now as
      safe as level 2. The level-3 trunk split itself is still not implemented (see deviation 3).
    - T > 1 gating: unchanged and correct. The event creation is a load-time thing; the runtime records are gated at
      :3244 (time_dsa), :3378 (time_wy) and :8181 / :8540 (stage_on = perf && T > 1), so a decode step records
      nothing and prints nothing.
    - Super-chunk path: the level-2 trunk and MoE pairs are per card and sized from fixed constants (TRUNK_PAIRS 32,
      MOE_PAIRS 32), not from blocks, so the super-chunk loop needs no block-derived sizing. Its per-block trunk
      record (:8642) closes at :8710; its MoE record (:8717) closes at :8725. Both read only the DSA/WY pairs this
      fix now fills correctly, and run on the same card placement. No further change needed there.
    - The DSA/WY pair lookup is dsawy_find(layer, role) over the filled table, and the runtime layer index is the
      global block index b in both the chunk-major (:8300-:8304) and super-chunk (:8672-:8676) paths, which is what
      the table stores. Consistent before and after the fix.

  COMPILE
    run/compile_check_nc_engine_gfx906.sh with OUT=run/obj-timerfix, ROCm 6.1.0 userspace, gcc-15 pin:
      ./run/compile_check_nc_engine_gfx906.sh engine/src/nemochonk/nc_engine.cu   ->  exit 0, "== done"
      0 errors. 490 warnings before and after, the same set: all of them -Wunused-result on the HIP compat
      cudaGetLastError macro (245 host warnings reported twice into the log). Diff of the warning text against the
      pre-edit baseline (run/compile_out_timerfix_baseline.txt vs run/compile_out_timerfix.txt): no difference, so
      no new warning class was introduced.

  NOT VERIFIED ON HARDWARE BY THIS LANE
    A GPU window was running on :8010 while this was edited; the engine was not booted, so the fix is compile- and
    static-analysis-verified only. The tree digest changed with this edit, which is expected: the next rebuild picks
    it up as a post-lock source edit against binary sha 9f76a5a2 / tree digest 4534d9fe. The first level-2 boot
    after the rebuild is the hardware proof, and the [nc-dsa]/[nc-wy] lines of that boot are the expected evidence.
    The original lane never booted, which is why it never saw this.
