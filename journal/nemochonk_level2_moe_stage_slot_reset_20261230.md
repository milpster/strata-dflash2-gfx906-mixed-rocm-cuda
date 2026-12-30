# NemoChonk level-2 MoE stage slot reset, 2026-12-30

Branch nemochonk-merge, HEAD 621559eb40. CPU-only lane: no boot, no GPU, no build of the full binary, no commit.
Source of the defect: out/nemochonk_window_20261231_w4_decode_timer_and_regime_wave/W4_WINDOW_REPORT.txt section 4
and FAILURE_level2_moe_stage_slot_budget.txt (build 6, boot b1_timer_l2, 2026-12-30 13:00-13:08).

## The defect

engine/src/nemochonk/nc_engine.cu:1014-1020 moe_stage_begin() (:1014) hands out slot = moe_slot_next and refuses once
moe_slot_next >= MOE_PAIRS (constant at :961, value 32). moe_slot_next was reset in exactly one place, gpu_free()
(:1187), which runs at teardown. print_stage_stats() reset moe_pair_n (:3027) but not moe_slot_next, and it is the
only per-chunk reset in the tree (grep: declaration :968, use :1015/:1016/:1018, gpu_free :1187, this fix :3030).
So the 32 event pairs of a card were a one-shot budget for the whole boot, while the comment at :1012 says the pools
are reusable and the DSA/WY pairs beside them are reopened every chunk.

Effect on a boot, from the warm-up leg of build 6 (lw4_t_8k_warm_engine_slice.log, 64 [nc-moe] rows). One
[nc-moe] row per MoE block visit, one visit per block per chunk, so the row count is the slot count. Counted per
card from the log, the order is block order:

  call 1 (8229 tok), chunk 1  card 0 14 rows layers 3..19    slots 0-13
                              card 1 14 rows layers 20..37    slots 0-13
  call 1 (8229 tok), chunk 2  card 0 14 rows layers 3..19    slots 14-27
                              card 1 14 rows layers 20..37    slots 14-27
  call 2, the 2-token TAIL    card 0 4 rows layers 3,4,5,7    slots 28-31, the pool is now empty, so the
                              card 1 4 rows layers 20,22,23,24
                              the other 10 layers per card print nothing
  measured legs on the same boot  0 rows per card: 32 of 32 slots were spent by the warm-up already

Per card this warm-up needed 3 visits x 14 = 42 pairs and got 32, so 10 rows of each card (20 of 84 row slots in
the whole leg) are missing with no marker: an un-opened pair pushes no record at all.
Row census of the same boot: warm-up trunk 6 / moe 64 / stream 2; lw4_t_8k_L2 trunk 6 / moe 0;
lw4_t_16k_L2 trunk 8 / moe 0.

Correction to the W4 report and to FAILURE_level2_moe_stage_slot_budget.txt, both of which count "16 MoE layers per
card per chunk" and "22 of 64 row slots dropped": the rows themselves and blocks=20 per card say 14 per card
(14 + 14 = 28, the model's MoE count), and the leg has 2 calls, not 3 chunks plus a tail. The counts above are
read off the log rows, so use them; the defect and the cause the report names are unchanged.

## The fix

One statement, in the existing per-chunk reset of print_stage_stats, after both cards are drained, after every
[nc-moe] row is printed and after s.moe_stages.clear() is scheduled:

    git diff
    @@ -3025,6 +3025,9 @@ struct NcEngine::Impl {
             for (auto& g : gpus) {
                 g.trunk_pair_n = 0;
                 g.moe_pair_n = 0;
    +            // The MoE slot cursor is the pool's own position, not a count: every drain above reads this chunk's pairs
    +            // first, so the next chunk hands out slot 0 again instead of spending a boot-wide budget of MOE_PAIRS.
    +            g.moe_slot_next = 0;
             }
             s.moe_stages.clear();
             std::fflush(stderr);
         }

New line :3030. Nothing else in the file changed (git diff --stat: engine/src/nemochonk/nc_engine.cu, 1 file,
+3 -0). No other call site, no other counter, no signature, no allocation, no event creation or destruction touched.

## Why reusing the events is safe

print_stage_stats is the only reader of ev_moe (grep: :1017, :1023 records; :3015 the single read;
:1171 destroys at teardown). Its read happens after cudaStreamSynchronize(g.stream) for every card in its own loop
(:2934), and the [nc-moe] rows are printed after both drains, starting at :3010. The reset is at :3030, i.e. strictly after
the synchronisation and after the reads, so no event is re-recorded while a read of it is outstanding. The records
themselves are drained too: s.moe_stages.clear() is the next statement, and every record is pushed in the same
chunk that opened its pair (:8547-8566 chunk-major, :8905-8913 super-chunk), so no record outlives its chunk.

## Why the pool is sufficient

Placement on this model, from the boot lines of b1_timer_l2_engine.log:3-6: 40 blocks, 32 GDP, 8 DSA, 28 MoE,
4 Dense, H=3072, card 0 = blocks 0..19, card 1 = blocks 20..39. The block specs come from
nc_config.hpp:573-585, which sets ffn = MOE from each block's own expert lengths.

Per-card MoE maximum, counted two independent ways:
- from the log rows, per card per visit: card 0 layers 3,4,5,7,8,9,10,12,13,14,15,17,18,19 = 14;
  card 1 layers 20,22,23,24,25,27,28,29,30,32,33,34,36,37 = 14. 14 + 14 = 28, the model's whole MoE count.
- from the [nc-trunk] blocks= field of the same chunk: card 0 blocks=20, card 1 blocks=20, of which 14 each are MoE.

One chunk visit opens one pair per MoE block on that card, so the per-card need is 14 against MOE_PAIRS 32, a
factor of 2.3 headroom. The pool also survives the worst split this model can produce: all 28 MoE blocks on one
card is 28 < 32. The constant does not need to grow for 40 blocks.

Per visit, not per request: the reset makes the budget per chunk (and per super-chunk visit), which is what the
reuse contract in the comment at :1012 already claimed.

## Super-chunk and tail path

- Chunk-major: one print_stage_stats per chunk, inside the while loop at :8702. A 3-chunk prefill therefore gets 3
  fresh pools, not 1.
- The 2-token TAIL call is an ordinary chunk-major forward with T=2, so stage_on = perf && T > 1 is true, it opens 4
  pairs per card and drains at its own :8702. It shares the same reset and needs 4 slots, well inside the pool; on
  build 6 it was the call that had no slots left at all.
- Super-chunk: one print_stage_stats per super-chunk visit at :8995 (with a second, empty one at :9000 when the
  stream-stats window is also on; that double drain exists before this change and prints no records either way).
  Its MoE pairs are opened once per block per visit at :8905, 14 per card at most, and the same reset applies. No
  super-chunk specific change was needed.
- Level 0/1: print_stage_stats returns at :2904 when stream_stats.perf is false, and that flag is
  nc_stream_stats_level() >= 2 (:209/:282). A level 0 or level 1 boot never reaches the edited loop, and the events
  themselves are only created inside the same perf branch at :6808-6812. Level 0/1 behaviour is unchanged by
  construction, not just by inspection of the edited lines.

## Compile check

    OUT=run/obj-superchunk sh run/compile_check_nc_engine_gfx906.sh engine/src/nemochonk/nc_engine.cu \
      > run/compile_out_moe_slot_reset_20261230.txt 2>&1
    exit 0, "== done"
    490 "warning:" lines, 0 "error:" lines
    245 warnings generated when compiling for host; the device pass reports the other 245

Baseline is 490 warnings (journal/nemochonk_decode_tg_30tps_implementation_20261229.md:77 and
journal/nemochonk_prefill_phase_timer_implementation_20261229.md:202), and all 490 lines are the same class:
"ignoring return value of function declared with 'nodiscard' attribute [-Wunused-result]" from the HIP compat
cudaGetLastError path. No new warning, no new warning class. No GPU boot.

## What this does not establish

- Not proven on hardware: no level-2 boot was made by this lane. The first proof is a level-2 boot on the rebuilt
  binary, where every chunk and the tail must print 14 [nc-moe] rows per card (4 for the 2-token call) and no row
  may carry stage_ms=-1.000.
- Not fixed, and not touched: [nc-moe] rows printed with stage_ms=-1.000 when a record lands outside
  r.slot < moe_pair_n; kernel_ms/host_gap_ms stay -1 (level 3 is not implemented); the pre-existing double
  print_stage_stats in the super-chunk path when the stream-stats window is on.
- The numbers quoted above are the build-6 tree's own logs, not a new measurement. The binary, its sha and the tree
  digest of build 6 are unchanged by this lane; the edit makes the next rebuild a new build with a new sha.

## Next step

Rebuild as build 7 (engine source changed, so a new sha and a new tree digest), then rerun the level-2 timer boots:
b1_timer_l2 followed by b1b_timer_l3 if the level-2 rows are complete, with the same arithmetic gate. Expected
evidence in the engine slice: 14 [nc-moe] rows per card per chunk, 4 per card on the 2-token tail, gate PASS, and
then Q2 becomes computable as sum(stage_ms) / chunk_wall_ms per card.
