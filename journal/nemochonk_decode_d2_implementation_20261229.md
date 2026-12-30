NemoChonk D2 decode verify - implementation record 2026-12-30

Plan: journal/nemochonk_decode_d2_decode_verify_implementation_plan_20261229.md (Oracle APPROVED rev2).
Branch nemochonk-merge, HEAD 84d8e9b0f7. Everything below is uncommitted working-tree state.
No boot, no GPU, no port 8009/8010 contact.

SCOPE DELIVERED

  step A  no code, as the plan states. Not run: it needs a boot, which this lane is not allowed.
  step C  --decode-verify 0..5, default off, plus the host unit test.   landed
  step B  --decode-chunk N, separate decode forward bound.              landed, one deviation (1 below)

DEFAULT OFF IS BYTE-IDENTICAL. decode_verify == 0 gives dec_w == 0, look_d is exactly today's lookup term, and
all three sites evaluate to today's value: depth = max(nc_max_verify_drafts(depth, chunk), min(0, geom)) is
nc_max_verify_drafts(depth, chunk), have_lookup is today's lookup test, max_l is today's clamp. decode_chunk == 0
leaves Tmax untouched and the loop bound at opts_.max_chunk.

FILES CHANGED

  engine/include/strata/nemochonk/nc_verify_plan.hpp  +16   nc_resolve_verify_drafts, nc_decode_verify_width
  engine/src/nemochonk/nc_engine.hpp                  +14   decode_verify, decode_chunk (other lane's +6 also here)
  engine/src/nemochonk/nc_main.cpp                    +25   two flags, two help blocks; the file's +99 is mostly
                                                            the read-pipeline lane's (file is shared, see OVERLAP 2)
  engine/src/nemochonk/nc_engine.cu                   +68/-23  my hunks only (file is shared, see OVERLAP 2)
  engine/tests/nemochonk/test_verify_plan.cpp         +127/-8   cases a, b, c, plus the header note

  Shared-file totals move with the other lanes; the counts above are my hunks only, taken from a pre-edit snapshot.

THE FOUR ENGINE SITES

  nc_verify_plan.hpp   nc_resolve_verify_drafts(requested, max_chunk):
                         requested <= 0 -> 0. This is the plan's own corrected defect: the first draft returned
                         live_cap at requested 0, which is 1..4 for chunk 2..5 and widened a flag-off decode.
                         requested >  0 -> nc_max_verify_drafts(requested, max_chunk).

                       nc_decode_verify_width(decode_chunk, max_chunk) = decode_chunk > 0 ? max of the two : max_chunk.
                         One expression for the forward loop bound and the three caps, so the window can never be
                         wider than the width the loop actually runs at.

  nc_engine.cu load    after the VRAM estimate, before opts_.max_chunk = Tmax:
                         if (opts.decode_chunk > 0)
                             Tmax = std::max(Tmax, std::min(opts.decode_chunk, nc_verify_legacy_rows));
                       The order is the point: dflash2_load_vram_estimate keeps seeing the prefill Tmax it was
                       computed from, and the pinned h_emb_stage / h_streams_bridge allocations below are charged
                       and sized at the raised Tmax, so a 6-row decode pass does not overflow 1-row staging.

  nc_engine.cu loop    inside one verify window (T <= nc_verify_legacy_rows) the bound is nc_decode_verify_width,
                       otherwise opts_.max_chunk. Prefill is unchanged.

  nc_engine.cu caps    geom = min(nc_max_verify_drafts_live, max(0, max_ctx - cur_pos_ - 1)), named from the old
                       inline expression; depth = min(depth, geom);
                       dec_w = decode_verify > 0 ? nc_resolve_verify_drafts(decode_verify, vchunk) : 0;
                       look_d = max(nc_max_verify_drafts(lookup_max_t, vchunk), dec_w);
                       have_lookup = ... && look_d >= 1;
                       depth = max(nc_max_verify_drafts(depth, vchunk), min(dec_w, geom));
                       max_l = clamp(look_d, 1, nc_max_verify_drafts_live).
                       The raise uses dec_w, not look_d: look_d carries lookup_max_t, so raising with it would
                       change the window with the flag off. The min with geom keeps a 5-draft request from
                       planning past the 6-position history near the end of the context.

FLAGS

  --decode-verify N   0..5 (0 = off, default). Refused above 5 or below 0 with exit 2, so the accepted value is
                      the value used. The range is one number, strata::nemochonk::nc_max_verify_drafts_live, in
                      the parser, its message, the help text and the test.
  --decode-chunk N    0..8192 (0 = the prefill chunk, default). Refused outside with exit 2.

  Help lines sit after --lookup-max-t and are worded with the plan's text. Both ranges read 0..N so the help, the
  refusal message and the guard agree; the plan's help line said "1..8192" for --decode-chunk while its parser
  accepts 0, which is the same "flag says one number, does another" defect the plan corrected for --decode-verify.

DEVIATION 1 - the Step B loop bound is a max, not a substitution

  Plan 1.3c: fwd = (T <= nc_verify_legacy_rows && decode_chunk > 0) ? decode_chunk : max_chunk.
  Shipped:   fwd = (T <= nc_verify_legacy_rows) ? nc_decode_verify_width(decode_chunk, max_chunk) : max_chunk.

  Why: with --chunk 1024 --decode-chunk 3 the plan's expression splits a 6-row verify window into 3 + 3. The GDP
  conv1d history is written at [t] with t the row inside the chunk (nc_kernels.cu:1629), so the second chunk
  restarts it at row 0. The verify rollback then restores state at (accepted) from that history
  (nc_kernels.cu k_rollback_copy), i.e. from a state the sequence never had, and the emitted tokens are produced
  by a different state machine than a single 6-row pass. Capping the loop at 3 and letting the caps plan 5
  drafts would make that arm silently wrong rather than slow, which is not a trade worth a flag.

  With the max, every step-B arm is honest: --chunk 1 --decode-chunk 6 raises the chunk to 6, the window is 6
  rows, and the loop runs it as one pass. The plan's own step-B aim (a small chunk plus a wider decode) is kept
  and nothing else changes. Flag off is still exactly opts_.max_chunk.

  Consequence worth stating: --decode-chunk above the resolved chunk cannot widen the window on its own. Once the
  chunk is raised only to 6, the caps read min(N, 5, chunk - 1) = 5 at most, which is already today's cap. The
  flag therefore acts at a small --chunk, which is the plan's own precondition for step B.

OVERLAP 2 - engine/src/nemochonk/nc_engine.cu is written by another lane

  The gpu_sync_s3_s1 lane (journal/nemochonk_gpu_sync_s3_s1_implementation_20261229.md, STRATA_NC_COLD_STAGE_DEPTH,
  cold staging depth 2..8) wrote nc_engine.cu at 00:04:07 while this session was mid-edit. The plan's line numbers
  had already moved (+321 from the read-pipeline lane; the file is 8822 lines against 7983 at HEAD).

  Handling: I edited by exact-text anchors, never by line number, my four hunks landed once each, and the other
  lane's nc_cold_stage_depth / COLD_STAGE_BUFS_MAX hunks are all present and untouched. Verified after their write:
  my anchors appear once, their symbols appear, the file compiles with 0 errors. Nothing of theirs was reverted or
  reformatted, and I did not touch nc_kernels.cu (also theirs).

  The read-pipeline lane is read-only now, as briefed; gpu_sync_s3_s1 was not in the brief. Report, do not block.

  Second overlap, same file, 00:09-00:10: a third lane's partial DSA-indexer edit (dsa_sparse, dsawy_x2, ev_dsa)
  was in nc_engine.cu while its declarations were missing from GpuCtx, so a compile at 00:09:52 failed with 20
  "undeclared identifier / no member named" errors at lines 1038-1044 and 2731-2744, none of them in my hunks.
  Waited for the file to stop changing (60 s), re-read: the partial edit had been withdrawn, dsa_sparse appears
  nowhere in the file. Recompiled: exit 0, 486 warnings, one class, -Wunused-result, the same count as the
  pre-edit snapshot. Nothing of mine was reverted; my anchors are still present once each.

  Lesson for the next lane on this file: a red compile here is not yours until you check whether the failing
  lines are inside your hunks, and a green one is only current as of the file's mtime.

VALIDATION (G1, G2 pass; G3-G9 are GPU legs or operator decisions, not run)

  G1 build, gfx906, gcc-15 pin, run/compile_check_nc_engine_gfx906.sh
     nc_engine.cu    exit 0, 486 warnings. Pre-edit snapshot of my own hunks reverted: 486 warnings, and the
                     warning classes and counts are identical file to file (diff empty), so no warning is mine.
                     The 480-warning baseline-copy run differs only by its own line set; same single class,
                     -Wunused-result on hip_compat runtime calls, all pre-existing.
     nc_main.cpp     exit 0, 2 warnings, identical before and after.
     nc_unit_test.cpp exit 0, 1688 warnings, identical before and after.
     Logs kept: run/d2verify_compile_mine.txt, run/d2verify_compile_mine_engine.txt, run/d2verify_main_mine.txt,
           run/d2verify_main_pre.txt (HEAD copy of nc_main.cpp), run/d2verify_unit_compile.txt,
           run/d2test_verify_plan.txt, run/d2test_commit_plan.txt, run/d2test_target_verify.txt.
     The pre-edit snapshots of nc_engine.cu and nc_unit_test.cpp were scratch inputs to the warning diff and are
     deleted (run/d2pre_*.cu, run/d2pre_unit.cpp); the pre-edit nc_engine.cu is reproducible as
     "working tree with the four D2 hunks reverted", and HEAD's copy is "git show HEAD:...".

  G2 test_verify_plan, host g++ -O1 -std=c++20 -Wall -Wextra, no CUDA
     PASS. New sections: 7a flag off over requested {0,-1,INT_MIN} x chunk {-8..20,256,1024,4096,8192,INT_MAX}
     is 0; 7b a set value equals nc_max_verify_drafts and never passes min(requested, 5, chunk-1); 7c the three
     sites widen and never replace, for chunk 1..8192 x lookup_max_t 0..5 x depth 0..5, including the
     "flag off cannot move any of the three sites" direction and "the raise never passes the geometry clamp";
     plus the width rule on its own. Header note records the chunk/forward-width split and points the GPU half at
     a leg.
     Negative control: the plan's rejected first draft of the resolver substituted into a shadow header makes 48
     checks fail, first of them "nc_resolve_verify_drafts(0, 2) = 1, want 0". The test catches the defect.

  Neighbours re-run because they include the same header: test_verify_commit_plan PASS,
  test_target_verify_host PASS (18/19; the one non-PASS line is that file's own labelled case, not a failure).

  Commands, verbatim:
     OUT=$PWD/run/obj-d2verify sh run/compile_check_nc_engine_gfx906.sh \
         engine/src/nemochonk/nc_engine.cu engine/src/nemochonk/nc_main.cpp        -> exit 0
     OUT=$PWD/run/obj-d2ut   sh run/compile_check_nc_engine_gfx906.sh \
         engine/src/nemochonk/nc_unit_test.cpp                                    -> exit 0
     g++ -O1 -std=c++20 -Wall -Wextra -I engine/include -I engine -I engine/src/nemochonk \
         engine/tests/nemochonk/test_verify_plan.cpp -o run/obj-d2test/test_verify_plan  -> exit 0
     ./run/obj-d2test/test_verify_plan                                            -> exit 0, PASS

  Not run, by design: any boot, any leg, G3 default identity on a boot line, G4 refusal on a real binary, G5-G9.
  G4 is covered at the parse level only by reading the code; the test covers the resolver, not argv.

OPEN ISSUES

  1  Step A is still the first thing to run: --chunk 1024 --lookup 3 --lookup-max-t 5, and read k and g. Until
     that leg exists, --decode-verify has no measured reason to be set at chunk >= 6 (the window is already 5).
  2  Step B's host-staging widening is unmeasured: about 0.8 MiB at 6 rows, computed from the allocation
     expressions, not measured, and it comes out of the expert pool. G8 and G9 are the checks.
  3  --decode-chunk with --superchunk: the raise happens before the "S is a whole number of chunks" check, which
     validates S against the resolved chunk (nc_engine.cu, the S block right after opts_.max_chunk = Tmax). So
     --chunk 4 --decode-chunk 6 --superchunk 8 raises the chunk to 6 and is then refused at load with exit 1,
     because 8 % 6 != 0. A refusal, not a wrong result, and the auto-chunk VRAM estimate is unaffected because
     nc_superchunk_bytes takes S, cfg and the card count, not the chunk; but the message names a chunk the
     operator did not ask for. UNCONFIRMED STATIC ANALYSIS (read, not run): no boot in this lane, so the exit
     code is from the source, not from an execution. A fix belongs to the super-chunk lane, not to this plan.
  4  The plan's line citations are all HEAD and are now wrong in the working tree. The names to grep are
     nc_decode_verify_width, nc_resolve_verify_drafts, opts_.decode_chunk, opts_.decode_verify.
