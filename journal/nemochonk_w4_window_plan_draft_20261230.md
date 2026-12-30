NEMOCHONK W4 WINDOW PLAN (draft, for Oracle review then a window owner)
2026-12-30. Branch nemochonk-merge, HEAD 3cb0a03ea4. CPU-only planning lane: no boot, no GPU, no port 8010 or 8009
contact, no lock write, no commit. This file is the only write. Window this plan describes has not run.

Basis records, all in this repo:
  brainfile.txt 22 and 23 (W3 design state, W3 window result, NOT MEASURED list, next moves)
  journal/nemochonk_w3_window_plan_draft_20261229.md rev 3 (the proven protocol: sections 3, 5, 9, 13)
  out/nemochonk_window_20261230_w3_prefill_measured_wave/: FINAL_REPORT (239 lines), legs_table.csv (33 rows x 51
    cols), W3_RUN_ORDER.txt (550 lines), W3_BUILD_NOTES.txt (build 4 sections 1-11, build 5 sections A-I)
  journal/nemochonk_decode_tg_30tps_implementation_plan_20261229.md rev 4, section 1 and section 7
  journal/nemochonk_decode_tg_30tps_implementation_20261229.md (step 0 flags and [nc-decode] line set)
  journal/nemochonk_wider_mxfp4_implementation_plan_20261229.md rev 4, sections 3, 4, 11
  journal/nemochonk_prefill_phase_timer_implementation_20261229.md section 8 (segfault, fix, what was left alone)
Every duration and rate below is a W3 measured unit with the file it came from; a number derived by arithmetic on
those units is labelled DERIVED. Nothing here is a new measurement.

REVISION 3 (2026-12-30, after Oracle review of revision 2: not approved, 2 defects plus 2 low items and notes).
Rev 3 changes, in one place:
  A HIGH  the position rule was off by 2. ptok is the SUMMARY prompt_tokens (8231/80038/120037) and the prefill row
          carries ptok - 2, the TAIL carries ptok, because req_tokens is cumulative (:2830, :8701-8703). Rev 2's
          "req_tokens == ptok" for PREFILL and "ptok + 2" for TAIL matched no row at all and would have REJECTed
          every decode leg. Fixed at 2.3 #5, 6.2 (b) and slice_leg_stats_w3.py, with W3's check values.
  B MED   the arithmetic gate lost per-card scope and had no guard against failed reads. It is now per call AND per
          card (card= is on every row), design :582-584 and W3 plan :818-820, and a DRAIN_FAIL row or any stage_ms
          < 0 or a missing trunk_ms REJECTs before any sum. Fixed at 2.3 #2 and 6.2 (c2).
  C LOW   class 20k is THREE changes, not four: the ring off is the inherited class-20 default (2.1).
  D LOW   class-22 arena is 18.03 GiB MEASURED (predicted 18.09): 2.1 and 2.3 #4, with the three boots it came from.
  Notes   drain ordering wording corrected (the [nc-stream] row is per call, after the chunk loop, :8701-8703, and
          the grouping rule still holds for multi-chunk calls) at 2.3 #2; the garbled "only the [nc-stream] fraction
          of that call" sentence rewritten at 2.3 #5; run_lock_w4.sh now names who sets NC_TREE_DIGEST at open and
          what its value is on a clean committed tree (6.2). Q2 timer order unchanged: timer boots stay second, so
          Q2 is readable at about minute 35.

REVISION 4 (2026-12-30, after Oracle review of revision 3: not approved, 1 low defect).
  LOW  a (call, card) bucket holds ONE [nc-trunk] ROW PER CHUNK, not one row. print_stage_stats runs inside the
       chunk loop (nc_engine.cu:8695-8699, "one read-out per chunk"), so at chunk 8192 a 2-chunk 8k prefill and a
       3-chunk 16k prefill give 2 and 3 trunk rows per card. Rev 3's "require trunk_ms present ... stage_sum +
       trunk_ms" read it as a single value and would have dropped 1-2 chunks of trunk time, making the gate looser
       than the design's per-card sum. Fixed at 2.3 #2 and 6.2 (c2): trunk_sum is the SUM over the bucket's
       [nc-trunk] rows, every one of them must carry trunk_ms, and stage_sum + trunk_sum <= the call's
       chunk_wall_ms. The multi-chunk case is now stated as the normal case with W3's own token counts (8227 at 8k,
       16419 at 16k).

REVISION 2 (2026-12-30, after Oracle review of revision 1: not approved, 8 defects plus notes). Every defect is
fixed in place, not appended as a caveat. Where each one landed:
  1 decode row classification and the 1:1 [nc-decode] pairing   2.1 (class 20k level), 2.3 #5 (position rule,
    the pairing gate, the pass sanity range), 2.3 #6-7 (row shape per width), 6.2 (b) (c) and slice_leg_stats_w3.py
  2 decode boots at level 2 instead of level 1                  2.1 class 20k, 2.3 #5 level note, 2.2 cost note,
    6.2 WANT_LEVEL, 3.1 blast radius
  3 baseline spread control built from a warm-up leg            2.2 (i) and (ii) (a third 8k leg), 2.3 #1, 3.1
  4 wider-MXFP4 science bar misstated                           2.3 #8-10 (bar is >= 1.8x; 1.15x belongs to step 3)
  5 check_leg want tables not re-keyed, no decode-flag gate     6.2 check_leg.sh (all 11 tags, six keys, the dec_
    chunk key, the decode-flag preboot gate)
  6 REG invocation and gate text                                2.3 #11 (exact command, required arguments, the two
    cache gates as the tool computes them)
  7 budget rows omitting the drain                              resolved by defect 2 (level 1), stated at 2.2
  8 miscounted figure at the old line 48                        1.2 (26.8 min, with its three parts shown)
Oracle notes folded in: validate_w3_scripts.sh labelled a W3 regression check (6.1, 6.2); STRATA_NC_DSA_PROBE
recording field (6.2); build gate text consequences and what build_gates_result=PASS does not gate (1.3); b0w4_ref
is a level-1 prefill check, not an instrument-off claim (2.3 #1); class 20k's change list, at first counted as five
then as four and in rev 3 as three, now stands at three with the ring-off inherited (2.1); class R
anchor named with its file and line (2.1); per-token fields divide by call_tokens (2.3 #5 offline k and g); line refs
for [nc-decode] and the DSA probe. Build 6 is now BUILT AND GATED and the document says so in 1.2, 1.3 and 6.4.

WINDOW ID  20261231-nemochonk_w4_decode_timer_and_regime_wave
EVIDENCE   out/nemochonk_window_20261231_w4_decode_timer_and_regime_wave/ (a copy of the W3 directory; the W3
           directory stays frozen as the W3 record)
DECLARED   window_end = created + 5 h, owner gfx906-w4, port 8010 only, CPUs 0-2,4-7

1. OBJECTIVE, AND WHICH BINARY

1.1 What W4 has to answer, in three questions, and nothing else
  T1  Does the level-2/level-3 phase timer load and run? It segfaulted in W3 at NcEngine::load, twice. The fix is
      committed (32d3da2ef8) and in build 5, and build 5 has never been booted (brainfile 23.7, 23.10). Until a boot
      proves it, the whole stage-attribution track of this campaign is unmeasured, and Q2 (the MoE expert stage
      share) has no denominator.
  T2  What does decode cost per token, per pass, and per phase? The decode timer STRATA_NC_STREAM_STATS_DECODE was
      implemented and committed as 3cb0a03ea4, which is HEAD. It is compiled into build 6 (1.3, gate PASS) and has
      never been booted. It is the only instrument that can decide D3 (promotion policy) and D5 (read pool), and it
      produces D2's denominator g.
  T3  What is the operator's regime number on this binary? REG was lost in W3 by its own cutoff (05:31:58) and has
      never been run since it was defined (brainfile 23.10).

1.2 THE BINARY: build 6 is required, and build 5 cannot serve
  build 4  9f76a5a2..., commit 84d8e9b0f7. The W3 window binary. No timer fix, no decode timer.
  build 5  8395e04ea16186eb717262baac4cfbdd6d6d7a08382ef32ab7573591e1005a71, commit 32d3da2ef8, 4,739,792 B.
           Carries the level-2 load fix. Verified: `strings` on that path finds STRATA_NC_STREAM_STATS_DECODE 0
           times, and the source at that commit has no such string. Build 5 runs T1 legs only.
  build 6  1a5aad723d1e47661963db20a5d33399bb5b812d9e7089d8dd27288171c24fa4, 4,744,096 B, commit 3cb0a03ea4,
           built and gated (W4_BUILD_NOTES sections 1 and 5). engine/src/nemochonk/nc_engine.cu carries the decode
           timer (git show --numstat HEAD: 184 added, 8 removed in that one file; the commit as a whole is 325/8 over
           two files, the other being the implementation journal). This is the one binary W4 boots, and the commit is
           pinned: no later commit may be substituted without re-issuing this plan.
  Decision: W4 uses ONE binary for every leg, build 6. A window that booted build 5 for the timer legs and build 6
  for the decode legs would compare two binaries inside one window, which no W3 gate supports and which the W3
  window explicitly avoided ("Every leg in this window ran the unchanged binary above", FINAL_REPORT section 1).
  Build 6 exists and is gated, so the "no fallback" clause below is a guard, not a live risk: if its gate is later
  invalidated (a rebuild, a re-pin, a damaged file) the window does not open. It does not fall back to build 5 with
  the decode legs dropped, because the window's highest-value question is then unanswered: the two timer boots plus
  the reference boot are only 26.8 min (= b0w4_ref 10.3 + b1_timer_l2 9.6 + b1b_timer_l3 6.9; the two timer boots
  alone are 16.5 min) of a 5 h slot. The revision-1 figure of 21.6 min for "timer legs alone" was wrong and is
  replaced by these two labelled sums (defect 8).

1.3 Build 6, and the identity gate the window boots behind
  STATUS    BUILT AND GATED 2026-12-30 11:15. build_gates.txt says build_gates_result=PASS, 124 lines. Record:
            out/nemochonk_window_20261231_w4_decode_timer_and_regime_wave/W4_BUILD_NOTES.txt (sections 1-10).
  path      out/window_binaries_20261231_wave4_build6/standalone_gfx906_build/strata-nemochonk
  sha256    1a5aad723d1e47661963db20a5d33399bb5b812d9e7089d8dd27288171c24fa4, 4,744,096 B, HEAD 3cb0a03ea4
  proof     out/nemochonk_window_20261231_w4_decode_timer_and_regime_wave/sha_proof/strata-nemochonk_build6,
            same sha256, cmp byte-identical, same size
  scripts   out/window_binaries_20261231_wave4_build6/{configure.sh,build.sh,build_unit_test.sh}: the three build 5
            scripts with the directory string replaced and nothing else (normalising the name back reproduces each
            build 5 file sha exactly, W4_BUILD_NOTES section 2)
  configure MACHINE FACTS line from AGENTS.md unchanged; STRATA_ENABLE_DFLASH2=ON, STRATA_HAVE_DFLASH2=OFF
  gate      out/window_binaries_20261231_wave4_build6/run_build_gates_build6.sh, the CLEAN-TREE form: build 5's
            gate script with the directory replaced, EXPECT_HEAD pinned to 3cb0a03ea4, and
            STRATA_NC_STREAM_STATS_DECODE moved to the expected-PRESENT list. That move has two consequences a
            reader must not miss, and both are already in the gate output:
              (i)  G2.4 summary now reads "16 switches required present, 2 required absent" (build 5 read 15 and 3);
              (ii) G2.4_absent_note no longer lists STRATA_NC_STREAM_STATS_DECODE, so the absent set is exactly
                   STRATA_NC_MXFP4_GROUP_TOKENS and STRATA_NC_STAGE_HOST_MISS, and it must be read that way in W4.
            The W3 gate script cannot be used: it REJECTs a clean tree by design (G2.1, "REJECT nothing in engine/
            differs from HEAD") because the W3 wave was uncommitted. build_gates_result=PASS is what the gate run
            reports; it is NOT one of the open gates (see the note under the five B items).
  the window records, and refuses to boot without, all five:
    B1  sha256 of the exact path, and a proof copy sha256-equal in the evidence directory's sha_proof/
    B2  commit: git rev-parse HEAD equals the commit named in the lock file
    B3  tree state: git status --porcelain -- engine/ is EMPTY and is recorded as "clean at the pinned commit".
        A non-empty engine/ list is a refusal: it means someone edited after the build.
    B4  strings: STRATA_NC_STREAM_STATS_DECODE present (this is the only line that separates build 6 from build 5);
        the same 15 W3 strings build 5 carries (READ_PIPELINE, STREAM_STATS, F16_PROMPT_GEMM, ATOMICS_PIN,
        DSA_ORDERED_TOPK, CPU_STATIC_TILES, MOE_PARTIALS, COLD_STAGE_DEPTH, DSA_TILE, MXFP4_FIXED_TRIP, DSA_MQA_DB,
        DSA_MQA_IDX_LDS, --decode-verify, --decode-chunk, --nc-read-ring; each count recorded, all present in
        build 5 today); STRATA_NC_MXFP4_GROUP_TOKENS, STRATA_NC_STAGE_HOST_MISS and STRATA_NC_MXFP4_F32_ACT
        ABSENT, all three verified 0 in engine/ at HEAD and 0 in build 6's strings (and 0 in build 5's). Absence is
        recorded so that no reader reads a missing arm as a silent instrument. Note the split, so the two lists are
        not confused: the GATE requires the first two absent and reports "2 required absent"; F32_ACT is the plan's
        own extra absence check (step 2's flag, wider plan 6.1) and is a strings check at open, not a gate line.
    B5  ldd on the production library path: libamdhip64.so.6 and libhipblas.so.2 from /opt/rocm-6.1.0/lib,
        librocblas.so.4 from /home/srcds/rocm-gfx906-xnack/lib, no "not found".
  B1-B5 as they stand at OPEN, precisely: B1 is the sha256 and the proof copy, both already produced and recorded
  above; B2 (HEAD equals the locked commit) and the lock fields are the window owner's preflight, and the build
  lane's gate already reported the same HEAD, engine/ clean (B3, tracked and untracked) and ldd clean on the
  production library path (B5, G2.6=pass). What the owner re-runs at open is B1-B5 against the locked file, not a
  build and not a gate change. Three things a reader must not overstate:
    - build_gates_result=PASS is NOT an open gate for the window and B1-B5 do not require it. It is evidence that
      the build lane's own gate ran; the window boots behind B1-B5 only.
    - B3 covers engine/ only. Other dirty paths in the repo (journals, out/, run/) are outside the gate by design
      and are not refusals.
    - nc_unit_test's sha is unchanged from build 4 and build 5 (06b81a7a...) and that is expected, not a stale
      build: it links no NcEngine code, so it can exercise neither the level-2 fix nor the decode timer
      (W4_BUILD_NOTES section 4, W3_BUILD_NOTES section H).
  No patch inside the window. W3's single post-lock source edit (the timer fix) moved the tree digest from
  4534d9fe to b9574750 and every later comparison had to name a tree. W4 has one hard rule: an engine defect found
  mid-window means the window stops, the fix is committed and a new build is made, not edited in place. The harness
  refuses a leg whose preboot sha differs from the pinned sha (check_leg.sh already does this).

1.4 Controls available
  build 4 (9f76a5a2) stays on disk as the W3 reference and is quoted as history only, never as the other arm of a
  pair: it predates the level-2 fix, so a build-4 leg at level 2 cannot exist.
  W3's measured legs are the reference band for build 6 at the same classes: 16k prefill 118.637, 8k 115.410 and
  115.517 tok/s (legs_table.csv, b0_ref), 120k depth 136.682 (lw3_probe_120k), decode 8k 17.8374 and 80k 8.86942
  tok/s (dec_stepA). Which of the two 8k numbers a build-6 leg is compared to is fixed in 2.3 #1, not left open:
  lw3_ref_8k_a (115.410) was W3 boot b0_ref's FIRST request and lw3_ref_8k_b (115.517) its warmed repeat, and W4
  compares each build-6 leg to the W3 leg in the same position.

================================================================================================
2. LEGS, ORDER AND COST

2.1 Boot classes, named, so no leg is compared to a leg of another class
  class 20   the W3 class-20 boot, byte-identical to w3_env.sh: NC_PROBE=0 NC_CTX=262144 NC_PROMOTE=3
             NC_VRAM_RESERVE_GB=1.0 NC_HOST_TOTAL_GB=20 NC_MEMORY_MAX_GB=22 NC_MEMORY_MIN_GB=22
             NC_MEMORY_SWAP_MAX_GB=0 NC_MEMAVAIL_MIN_MIB=16384 NC_EXTRA_ARGS='--host-experts-gb 22 --chunk 8192'
             NC_SUPERCHUNK=0 NC_ABORT_FLOOR_MIB=2048, CUDA_VISIBLE_DEVICES unset, STRATA_NC_ROCBLAS_TUNING and
             STRATA_NC_ROCBLAS_VERBOSE unset, LD_LIBRARY_PATH and HSA_OVERRIDE_GFX_VERSION from the launcher only.
             Measured anchor (W2 b2_s0_engine.log via W3 plan 5.1): arena 16.15 GiB, host-only 3549/10024,
             vram_experts 4312/14336, total 20.00/20.00 GiB.
  class 22   class 20 except NC_HOST_TOTAL_GB=22, NC_EXTRA_ARGS='--host-experts-gb 22 --chunk 8192 --nc-read-ring 6',
             STRATA_NC_READ_THREADS=7 STRATA_NC_READ_DIRECT=1 STRATA_NC_READ_REPACK=1 STRATA_NC_READ_PIPELINE=1,
             NC_MEMORY_MAX_GB=26. The 22G cap OOM-killed the first ring boot in W3 at 21.94 GiB anon; 26G is the
             watchdog W3 then used on both class-22 boots and on the DEC boot, and it changed no residency
             (FINAL_REPORT incident 2; the load line of the killed attempt is identical).
  class 20k  class 20 with THREE changes: NC_EXTRA_ARGS='--host-experts-gb 22 --chunk 1024 --lookup 3
             --lookup-max-t N' where N is 1, 3 or 5 per boot; NC_MEMORY_MAX_GB=26; and
             STRATA_NC_STREAM_STATS_DECODE=1. The read ring stays OFF, as it already is in class 20 (w3_env.sh
             sets no ring, so there is no --nc-read-ring and STRATA_NC_READ_PIPELINE stays unset): it is not a
             fourth change, it is the class it inherits. STRATA_NC_STREAM_STATS stays 1, as W3's dec_stepA ran it
             and as the decode plan's step 0 requires: the decode timer reads a level-1 accumulator
             (st = stream_stats.enabled, nc_engine.cu:3715 and :4681; its print gate at :2847-2896), and level 2
             would add the per-pass stage drain and make the boot incomparable to every W3 decode anchor (2.3 #5,
             defect 2). The ring stays off so cold_read_ms is booked on the engine thread (decode plan 1.3 f).
             Measured anchor: W3 dec_stepA class-20k load line "arena 18.26 GiB | host-only 3182/7770 | vram copies
             2684/6566 | streamed 4588 | total 20.00/20.00 GiB", MemoryMax 26G, reserve 1.0, chunk 1024,
             strata_nc_stream_stats=1 (dec_stepA_preboot.txt) and strata_nc_stream_stats_decode=unset.
  class R    class 20 except NC_CTX=393216, NC_MEMORY_MAX_GB=26. Cycle 3's prompt is about 364000 tokens and the
             tool's prompt_fits gate fails at 262144 (W3 plan 3.1; tools/nemochonk_benchmark_regime.py docstring and
             out/window_binaries_20261227/validate_chunks.py both use max_ctx 393216). Ring off: a ring would be a
             second variable beside the ctx raise.
             CLASS R ANCHOR, named so a class-R boot is not judged against a class-20 or class-22 leg: the 20261228
             quick window, host total 20 with --host-experts-gb 22 (so host-experts 22), loaded at arena 18.30 GiB,
             host-only 3339/8120 resident, vram copies 2541/6216, streamed 4781, total 20.00 / 20.00 GiB
             (out/nemochonk_window_20261228_quick_speed_number/elog_quick2_measured.log:8; the same line is in that
             window's window_summary.txt:45). It is the only recorded boot in this campaign that ran a 393216-token
             context, so it is the residency reference for reg_w4; a class-R leg is never compared to a class-20
             prefill number and its tok/s is not compared to any W3 leg at all.
  ON THE ORCHESTRATOR'S "--host-total-gb 21": 21 is the staging class of the W3 plan (section 10, class 21, never
  run because STRATA_NC_STAGE_HOST_MISS does not exist), and no boot in this campaign has ever run at 21. This plan
  keeps 20 for classes 20/20k/R and 22 for class 22 because every gate is written against those totals: check_boot.sh
  asserts the boot's own total verbatim (20.00 / 20.00 GiB at class 20, 22.00 / 22.00 GiB at class 22), and the
  class-22 load-line gate (arena 18.03 GiB measured, all three W3 class-22 boots; 18.09 GiB was the plan's
  prediction, and RESULT_b2_read_ring_q1.txt:5 says so explicitly: host-only above 3549, streamed below 6475) is
  directional on the 22 GiB ledger. A 21 GiB boot would be its own class with no reference leg. Recorded as a
  deviation from the dispatch text, with the reason; the operator can overrule and it then costs a re-derived gate
  and the loss of comparability to every W3 leg.

2.2 The leg matrix, in execution order
  Every boot opens with a warm-up leg: a first request after load is not a baseline (W2 1.4, measured at 3.5 GiB
  more read per chunk). Warm-up legs are recorded and never quoted as a number.
  The one exception is boot 1 and it is bounded, not a general licence: lw4_ref_8k_a is the boot's FIRST request
  and is quoted, because W3's own b0_ref did exactly that (lw3_ref_8k_a was that boot's first request and its
  115.410 stands in the W3 record), so a build-6 reference taken only from a warmed engine would not be comparable
  to it. Everything else in boot 1 is a warmed, measured leg.
  TWO CONSEQUENCES, both fixed here so the report cannot drift into a mean of unlike legs (defect 3):
    (i)  comparisons are POSITION-PAIRED, one leg to one leg: lw4_ref_8k_a against 115.410 (W3's first request),
         lw4_ref_8k_b against 115.517 (W3's warmed repeat). The W3 8k mean 115.463 is NOT used as a bar, because
         115.463 is the mean of a first request and a warmed repeat, a pair no single W4 leg reproduces.
    (ii) the boot-internal spread is measured on the two WARMED 8k legs, lw4_ref_8k_b and lw4_ref_8k_c. Boot 1
         therefore carries three 8k legs, not two, and costs 100 s more than it would otherwise. That is the price
         of having a spread control that is not half a warm-up; the alternative (quoting 8k_a as one half of the
         spread) would present a first request beside a measurement, which W3's own report explicitly refused to
         do for its ring-ON boot.
  Cost units, all MEASURED (W3_RUN_ORDER section 4): boot+load+gates+snapshots 95 s; 8k probe leg 93.7-109.2 s
  (call it 100); 16k probe leg 158.0-190.0 s (call it 162); stop+verify 60 s; level-2 drain 56 s per boot.
  The 56 s drain is charged ONLY to a boot that runs at level 2 or 3 (b1_timer_l2, b1b_timer_l3, the wm trio; and
  b1b only for the level-3 drain). No DEC boot pays it: class 20k now runs at STRATA_NC_STREAM_STATS=1 (2.1,
  2.3 #5), where stage_on = perf && T > 1 (nc_engine.cu:8363) is false, so a verify pass pays no per-pass drain
  and prints no [nc-trunk]/[nc-moe] row. That also keeps each narrow arm's 8k wall at the measured 170 s rather
  than a slower drawn-out number, which is what makes dec2_v2 and dec4_v4 comparable to W3's 17.8374 tok/s at all
  (defect 7, resolved by this level choice rather than by adding 56 s a boot).

  #  boot tag        class   legs (in order)                                   cost   source
  1  b0w4_ref        20      lw4_ref_8k_a (first request, quoted),             10.3m  W3 unit: 95+100+162+100+100+60
                             lw4_ref_16k_a, lw4_ref_8k_b, lw4_ref_8k_c
  2  b1_timer_l2     20      lw4_t_8k_warm (warm-up), lw4_t_8k_L2,             9.6m   95+100+100+162+56+60
                             lw4_t_16k_L2
  3  b1b_timer_l3    20      lw4_t_8k_L3_warm (warm-up), lw4_t_8k_L3            6.9m   95+100+100+56+60
  4  p120k_w4        22      lw4_probe_120k                                   17.3m  W3 lw3_probe_120k wall 884.6 s
                                                                                   + 95 + 60
  5  dec0_v6         20k     lw4_dec_warm (warm-up), lw4_dec_8k_1024,          24.2m  95+100+ W3 dec walls 170.3 s
                             lw4_dec_80k_512                                        and 1023.6 s + 60, no drain
  6  dec2_v2         20k     lw4_dec2_warm (warm-up), lw4_dec2_8k_1024         7.1m   95+100+170+60, no drain
  7  dec4_v4         20k     lw4_dec4_warm (warm-up), lw4_dec4_8k_1024         7.1m   95+100+170+60, no drain
  8  wm_ctl          20      lw4_wm_ctl_warm (warm-up), lw4_wm_ctl_8k         6.9m   95+100+100+56+60
  9  wm_ft           20      lw4_wm_ft_warm (warm-up), lw4_wm_ft_8k           6.9m   same
 10  wm_ctl2         20      lw4_wm_ctl2_warm (warm-up), lw4_wm_ctl2_8k       6.9m   same
 11  reg_w4          R       cycle 1, cycle 2, cycle 3 (one boot, no reset)   90m    W3 plan 8.2 arithmetic on
                                                                                   measured rates, 80-90 + slack
     legs and boots total                                                    193.2m
  Every figure above is the measured seconds converted to minutes and rounded to 0.1; the total is the sum of those
  rows, 193.2 min. Opening (preflight prod probe, lock open, snapshots) 15 min and closing (postflight, lock close,
  table, report) 10 min: 218.2 min against a declared 300 min, 81.8 min of slack. The build gate is not charged
  here any more: build 6 was built and gated before this window (1.3) and the owner re-runs B1-B5, which is a
  sha256, a git status, a strings check and an ldd, minutes not tens of minutes.

2.3 Each leg: flags, what it records, pass and fail

1  b0w4_ref, build 6's own reference. Purpose: the same-binary control every later number leans on, and the check
   that the decode-timer commit did not move the default prefill path (its claim: "no new clock read on the default
   path", implementation journal, review fix 3).
   WHAT THIS BOOT DOES NOT PROVE, stated because the draft claimed more (Oracle note): it runs at level 1 with
   STRATA_NC_STREAM_STATS_DECODE unset, so it exercises the LEVEL-1 PREFILL PATH, and it is the evidence that a
   normal prefilling request is unchanged. It is NOT a survey of the instrument as a whole: level 2/3 is proven by
   boots 2 and 3, and the decode timer by boots 5-7. A reader who wants "the commit changed nothing" must take the
   three together; one boot at one level cannot carry that claim.
   env: class 20 exactly, STRATA_NC_STREAM_STATS=1, every arm variable unset.
   records: ptok, pp tok/s, tg tok/s, read bytes, [nc-stream] PREFILL and TAIL rows, memory per leg.
   pass: all four legs valid (cached_tokens 0, one PREFILL and one TAIL row, VmSwap 0, no gate=REJECT) and the
   position-paired numbers inside plus or minus 2 percent of their W3 build-4 counterparts:
     lw4_ref_16k_a against 118.637  -> DERIVED band 116.3-121.0
     lw4_ref_8k_a  against 115.410  -> DERIVED band 113.1-117.7  (W3's first request)
     lw4_ref_8k_b  against 115.517  -> DERIVED band 113.2-117.8  (W3's warmed repeat)
   lw4_ref_8k_c has no W3 counterpart by design: it exists to give the spread control a second WARMED leg, and its
   spread against lw4_ref_8k_b is quoted as the boot-internal error bar on every later 8k number. The 2 percent is
   a chosen tolerance, not a measured spread; the largest same-boot spread W3 measured is 1.61 percent on a wall
   pair. Outside a band is NOT a leg failure: the deviation is recorded and quoted with every later number, and it
   is the first thing the report says. The 8k mean 115.463 is quoted only when the W3 record itself is being
   restated, never as the bar a single W4 leg is measured against.

2  b1_timer_l2, T1. env: class 20, STRATA_NC_STREAM_STATS=2, every other arm variable unset. One boot, because the
   level is read once into a function-local static (nc_engine.cu:60-92), so it cannot be changed without a restart.
   The warm-up leg carries the same arithmetic gate, so a broken timer is caught on the cheap leg.
   records per leg: [nc-trunk] (trunk_ms per card, blocks, top5), [nc-moe] rows (one per MoE layer per card:
   stage_ms, groups, rows, max_g, cold, peer, cpu_groups), drain_ms, and the [nc-stream] PREFILL row unchanged.
   pass: (a) both legs reach health and produce [nc-moe] and [nc-trunk] rows on both cards, enough of them to cover
   every MoE layer; (b) the arithmetic gate passes, SCOPED PER CALL AND PER CARD (see the scoping rule below):
   inside one call, for EACH card, that card's [nc-moe] stage_ms sum plus that card's [nc-trunk] trunk_ms must not
   exceed the call's chunk_wall_ms. If it does, the instrumentation is wrong, not the engine, and the window stops
   on this boot and reports it.
   THE SCOPING RULE, because a level-2 leg has more than one call AND two cards, and check_leg.sh's current form
   knows neither (Oracle defects of rev 1 and rev 2, applied to every level-2/3 boot, not only to the decode ones):
   check_leg.sh sums trunk=/moe= rows over the WHOLE leg and both cards, then compares them to the LAST PREFILL
   row's chunk_wall_ms (check_leg.sh:184-201). That is wrong twice over.
     (i)  ONE CALL. A level-2 leg has at least two calls -- the prefill chunk and the 2-token template tail -- and
          the tail's T=2 passes stage_on (perf && T > 1, nc_engine.cu:8363), so the tail contributes its own
          [nc-trunk]/[nc-moe] rows and pays its own drain. Summing them against the prefill's wall charges the
          tail's work to the prefill.
     (ii) ONE CARD. The design fixes the gate per card (instrumentation design :582-584; W3 plan :818-820): one
          card's stage spans plus that same card's trunk span are what must fit inside the wall. The two cards
          overlap in time, so a leg-lumped sum adds two spans that were never serial and can exceed the wall on a
          perfectly correct run. card= is printed on every [nc-trunk] and [nc-moe] line, so the split is free.
   Attribution to the CALL is unambiguous in the log: the drain runs per card at the END OF EACH CHUNK ITERATION
   and prints its [nc-trunk]/[nc-moe] rows there (print_stage_stats inside the chunk loop, nc_engine.cu:8695-8699,
   its comment saying "one read-out per chunk"), while the call's single [nc-stream] row is printed AFTER the loop
   (:8701-8703, one line per call, not per chunk). So every [nc-trunk]/[nc-moe] line belongs to the [nc-stream] row
   that FOLLOWS it, up to the next [nc-stream] row -- and a bucket is NOT one chunk: a (call, card) bucket holds one
   [nc-trunk] row PER CHUNK plus that chunk's [nc-moe] rows. The timer boots' prefill calls are multi-chunk at chunk
   8192, so this is the normal case and not an edge: W3's 8k prefill is 8227 tokens (2 chunks: 8192 + 35) and its
   16k prefill is 16419 tokens (3 chunks), from the PREFILL rows of lw3_ref_8k_a_stream_stats.txt and
   lw3_ref_16k_a_stream_stats.txt. A bucket therefore carries 2-3 trunk rows on an 8k/16k boot.
   THE GATE, exactly: bucket rows by (call, card); inside a bucket, trunk_sum is the SUM of the bucket's [nc-trunk]
   trunk_ms values, one per chunk, and stage_sum is the sum of its [nc-moe] stage_ms; then require
   stage_sum + trunk_sum <= that call's chunk_wall_ms; pass if every bucket is under. Reading trunk_ms as a SINGLE
   value would silently drop 1-2 chunks' trunk time from every multi-chunk call and make the gate looser than the
   design's per-card sum, which is the whole point of the gate.
   TWO GUARDS come before the sum, because a failed read must not pass vacuously: EVERY [nc-trunk] row in the bucket
   must carry a trunk_ms value, and any row with kind=DRAIN_FAIL (nc_engine.cu:2937) REJECTs the leg as a drain
   failure; any stage_ms < 0 (the -1 an event-read failure prints, nc_engine.cu:3015-3018) REJECTs it as a failed
   read. Without those guards a leg whose events all failed to read sums to -1 per row and passes. The tail's
   buckets are reported beside the prefill's, never merged into them.
   fail: a segfault at load (the W3 signature: "segfault at 10 ip ... in NcEngine::load", 11 s after the load line)
   means the fix did not reach build 6; the window stops, the binary is re-gated, and no other leg is attempted.
   NOT a tok/s claim. A level-2 leg is stage attribution only (W3 plan 4.3).

3  b1b_timer_l3, T1 second level. env: class 20, STRATA_NC_STREAM_STATS=3, and STRATA_NC_DSA_PROBE left UNSET and
   recorded as unset. The level-3 sampled trunk split is NOT implemented (timer implementation, deviation 3), so what
   this boot proves is that the level-3 load path is as safe as level 2 (it enters the same perf branch the segfault
   was in) and that its rows are the same shape. DSA_PROBE is deliberately not set: it is a block INDEX, not a
   switch, so DSA_PROBE=0 would turn on a tile-call probe for block 0 and add a second new variable to a boot whose
   only job is the level (nc_engine.cu:60-92, :106-118).
   pass: boot loads, health OK, one [nc-moe] row per MoE layer per card, arithmetic gate passes. If a [nc-probe]
   TILECALL line appears it is recorded and NOT gated: its ring is step 3-4 of the timer work and was never written.

4  p120k_w4, prefill confirmation at depth on build 6. env: class 22, ring ON, level 1, --nc-read-ring 6.
   Same class as W3's lw3_probe_120k so the two numbers are comparable; a class-20 120k leg would not be.
   records: ptok (expect 120037), pp tok/s on both bases (summary and chunk), read bytes, streamed_experts, the ring
   load row ("ring R=6 readers=7 direct=1 repack=1 slot=31.88 MiB ring=191.25 MiB"), and read_wait_ms.
   pass: leg valid (cached_tokens 0, one PREFILL row at req_tokens == ptok - 2, one TAIL row at req_tokens == ptok)
   AND the class-22 load-line gate: total 22.00 / 22.00 GiB, arena 18.03 GiB as MEASURED on all three W3 class-22
   boots (b2_probe_120k_load_lines.txt:1, b2_ring_off_engine.log:9, b2_ring_on_engine.log:9; the plan's old
   prediction was about 18.09 GiB and RESULT_b2_read_ring_q1.txt:5 records the difference as measured 18.03 vs
   predicted 18.09), host-only resident ABOVE 3549, streamed BELOW 6475; any part moving the other way discards the
   boot because residency changed in a way the plan did not intend.
   science bar: 132.6 tok/s or higher, DERIVED as W3's 136.682 minus 3 percent. The 3 percent is a chosen
   tolerance, not a measured spread: the closest measured same-boot pair in W3 is the 16k ring-ON pair, 134.441 and
   134.588 tok/s (0.11 percent), and the largest spread W3 quotes for any same-shape pair is 1.61 percent on an
   FP16 wall pair. 3 percent leaves room for a boot-to-boot difference while still catching a real regression.
   Below the bar the number is recorded unchanged and stated as "not confirmed on build 6",
   with the read-ring result on build 6 marked unconfirmed. This is confirmation, not discovery: W3 already answered
   Q1 (RESULT_b2_read_ring_q1.txt).

5  dec0_v6, T2 baseline, and the wide end of the D2 ladder. env: class 20k, --lookup 3 --lookup-max-t 5,
   STRATA_NC_STREAM_STATS=1 (NOT 2: see the level note below), STRATA_NC_STREAM_STATS_DECODE=1, ring off.
   LEVEL 1 IS MANDATORY HERE, and it is the correction of the draft's level 2 (defect 2). Three reasons, all
   mechanical: (i) the decode timer needs nothing higher. It reads st = stream_stats.enabled (nc_engine.cu:3715,
   :4681) and gates its print on nc_stream_stats_decode() at :2851, so level 1 already carries every field it
   prints; (ii) level 2 changes the arithmetic of the leg. At level 2 stage_on = perf && T > 1 (:8363), so every
   verify pass (T = 2..6) pays a per-pass stage drain and prints [nc-trunk]/[nc-moe] (:8699), which is work a level-1
   decode leg does not do. A level-2 decode leg's tok/s is therefore recorded and NOT compared to anything, and the
   level-2 arithmetic gate sums every trunk=/moe= row in the whole leg against one PREFILL row's chunk_wall_ms,
   which REJECTs on any multi-call leg as a matter of arithmetic; (iii) comparability. W3's dec_stepA ran at level 1
   (strata_nc_stream_stats=1 in dec_stepA_preboot.txt), so a level-2 W4 leg could not be put beside 17.8374 /
   8.86942 tok/s at all, and the decode plan's step 0 already fixes level 1 for decode legs.
   CONSEQUENCE, recorded so nobody re-adds it: class 20k is a LEVEL-1 class in W4 (2.1), WANT_LEVEL=1 in the harness,
   and boot 5/6/7 do not run the level-2 gate (check_leg.sh:184-201 skips it at level 1 by construction). Stage
   attribution for decode is not attempted in this window and not needed by any question W4 asks; Q2's denominator
   comes from the wm trio and the timer boots, which stay at level 2 for exactly that reading.
   DECISION, recorded because it differs from the plan's leg list: the decode plan's a3 leg (8k at V=6) is the same
   shape as W3's dec legs, and W3's 17.8374 / 8.86942 tok/s anchors are on exactly that shape. So V=6 is run once as
   dec0_v6 with the timer on, and it serves as the D0 baseline, the ladder's wide end and the 80k depth leg at once.
   The plan's separate a3 boot is therefore not repeated: an 8k-only V=6 boot is 7.1 min by the measured unit
   (95+100+170+60 s). Its a0 boot is not run as a no-draft control either: k is recoverable offline from the logged
   instrument, so an undrafted boot would buy nothing. HOW it is recovered, corrected: with the decode flag on,
   EVERY decode call prints a line. stream_stats_on = enabled && (T > 1 || st_dec) (nc_engine.cu:8360) and the print
   sits at :8701-8703, so a T=1 call is no longer silent: the request window stays open across the decode steps
   instead of being closed at the first T=1 call, and the [nc-stream] row is emitted for that call too. That is why
   an 80k leg shows chunk_tokens=1 rows at all. So k is taken from the count of decode passes, each of which now
   logs its own call_tokens, and V is the largest call_tokens seen on a decode pass (6 at V=6, 2 at V=2, 4 at V=4,
   from --lookup-max-t + 1). The per-emitted-token figures need that pass count, not a count of silent calls.
   The old sentence ("the count of single-token steps that print no row, which W3 showed at 80k") describes W3's
   BUILD-4 behaviour without the flag and is FALSE for W4; it is replaced, not carried.
   legs: lw4_dec_warm (8k/16tg throwaway), lw4_dec_8k_1024 (8231 ptok, 1024 tg), lw4_dec_80k_512 (80038 ptok,
   512 tg), reusing the prompts of the W3 DEC legs: the 8k prompt from a fresh build_requests_w3.py request with a
   new >=50 character nonce, the 80k prompt from out/nemochonk_window_20261228_80k_infill_1024_decode/prompt_80k.json.
   Tone counts and the 1024/512 shapes are kept identical to W3 for comparability.
   records, per decode call (the [nc-decode] line, printed at nc_engine.cu:2847-2896; implement journal 2864-2900):
   call_tokens, call_wall_ms, misses, misses_per_token, promotions, cold_experts, volume_MiB, volume_MiB_per_token,
   rchar_delta, union_experts, union_passes, miss_tokens, union_per_pass, misses_per_pass_token, g, the seven phase
   accumulators rebased to the call mark (router_sync, cold_read, h2d_copy, gpu_sync, cpu_join, promo, promo_read),
   cold_wait_ms, read_wait_ms, batches. Plus one [nc-stream] row per call, because the flag keeps the window open.

   ROW CLASSIFICATION, FIXED HERE AND USED BY THE HARNESS (defect 1 of rev 1, corrected in rev 3). A decode leg
   under the flag is NOT classifiable by chunk_tokens, and any plan or script that tries is wrong. Classify by the
   request's own position, which every row carries as req_tokens -- and mind the OFFSET, which rev 2 got wrong:
     ptok is the SUMMARY prompt_tokens (8231 at 8k, 80038 at 80k, 120037 at 120k), which is what check_leg.sh
     derives from the summary (check_leg.sh:160-166) and what the matrix rows carry.
     req_tokens is NOT that number on the first row. It is the request's cumulative token count so far
     (nc_engine.cu:2830, printed with the call's tokens already added at :8701-8703), so the prefill row carries
     the prompt WITHOUT the 2-token template tail: ptok - 2. The TAIL row then carries exactly ptok.
     PREFILL  the FIRST row of the leg, T > 6, req_tokens == ptok - 2.
     TAIL     the row with chunk_tokens == 2 AND req_tokens == ptok.
     DECODE   every LATER row, whatever its chunk_tokens.
   W3's own rows, so the gate can be checked against a file rather than against this sentence:
     8k    PREFILL chunk_tokens=8229 req_tokens=8229, TAIL chunk_tokens=2 req_tokens=8231  (ptok 8231, ptok-2 8229)
     80k   PREFILL chunk_tokens=80036 req_tokens=80036, TAIL chunk_tokens=2 req_tokens=80038 (ptok 80038)
     120k  PREFILL chunk_tokens=120035 req_tokens=120035, TAIL req_tokens=120037            (ptok 120037)
   Rev 2 wrote req_tokens == ptok for the PREFILL and ptok + 2 for the TAIL. Implemented literally that matches
   NOTHING -- no row carries ptok on a first row -- so it would have REJECTed every decode leg it was meant to
   rescue. The two offsets above are the ones in the log.
   Why chunk_tokens cannot work:
     - dec0_v6 at 80k prints chunk_tokens=1 rows. W3 saw that shape without any instrument: 72 six-token rows
       (432 tokens) against 512 returned tokens left 80 single-token steps unlogged. With the flag on those 80 rows
       become visible [nc-stream] rows with chunk_tokens=1.
     - dec2_v2 (--lookup-max-t 1, so V = 1 + ln <= 2) prints ONLY chunk_tokens 1 and 2. A chunk_tokens 3..6 rule
       labels that whole leg non-decode.
     - dec4_v4 (--lookup-max-t 3, V <= 4) prints chunk_tokens 2..4 plus 1s where the draft fails.
     - a chunk_tokens==2 row is ambiguous by construction: the TAIL is also a 2-token call. Only req_tokens
       separates them, and req_tokens is on the row (nc_engine.cu:2830).
   What that does to the old gate: check_leg.sh's post clause demands exactly one PREFILL and one TAIL row
   (check_leg.sh:175-183). Under chunk_tokens classification dec2_v2 reads prefill_rows=200-ish and tail_rows=200-ish
   and dec0_v6's 80k leg reads tail_rows=81, so the clause REJECTs both legs on correct substance. W4 replaces that
   clause for dec* boots with the position rule above (6.2 b).

   [nc-decode] IS 1:1 WITH [nc-stream] AND CARRIES ONE EXTRA LINE THAT IS NOT A DECODE STEP. The print condition is
   chunk_tokens == 1 || chunk_tokens <= nc_verify_legacy_rows with the flag on (:2851), so a 1-6 token call prints a
   line. The TAIL call is T=2 and therefore prints one: the [nc-decode] set holds the TAIL line plus one line per
   decode call. The pairing gate is exact, not approximate:
     count([nc-stream] rows) == count([nc-decode] lines) + 1   (the PREFILL row is T > 6 and prints no decode line)
     exactly one [nc-decode] line pairs with the TAIL row, and it is excluded from every decode figure
     every remaining [nc-decode] line has call_tokens == the paired [nc-stream] chunk_tokens
   This replaces the draft's "a 2-6 token prefill call also prints a line" note, which was true and mis-scoped: the
   extra line is the TAIL, the prefill chunk does not print one, and a script that simply counted lines would
   over-count by exactly one and mislabel it a decode step.

   pass: (a) both measured legs valid: cached_tokens 0, exactly one PREFILL row and one TAIL row by the position rule,
   at least one DECODE row, VmSwap 0, no gate=REJECT; (b) the 1:1 pairing gate above holds, and at least one decode
   [nc-decode] line carries g=, union_per_pass=, misses_per_pass_token= and cold_wait_ms=; (c) the pass count is
   sane against the tokens returned: the decode passes' call_tokens must sum to at least completion_tokens (a pass
   verifies at least what it emits), and the pass count must sit between completion_tokens/V and completion_tokens
   (one pass per V tokens at best, one per token at worst). W3's build-4 8k leg is the sanity reference: 204
   six-token passes covering 1024 completion tokens, a ratio of about 0.2; (d) engine VmSwap 0.
   NOT gated: the level-2 arithmetic gate. Class 20k is level 1 (see the level note above), so stage_on is false,
   no [nc-trunk]/[nc-moe] row exists on these legs and the gate has nothing to sum. Its absence is expected and is
   not a leg failure.
   tok/s IS comparable here, and to W3's level-1 anchors, precisely because the leg is level 1: 17.8374 at 8k and
   8.86942 at 80k (dec_stepA). At level 2 it would not be comparable to anything and the number would be recorded
   and not compared.
   fail: a decode call that prints a [nc-stream] row and no [nc-decode] line, or a [nc-decode] line with no paired
   row, means the gate in build 6 is not the gate in the journal; the window stops and reports, because every later
   decode decision would rest on a silent or a misaligned instrument. A T=1 call that prints no row AT ALL is the
   same finding, since the flag is required to be 1 on these boots (6.2 d, preboot gate).

   OFFLINE k AND g, so the arithmetic is not left to the report writer. k = 1 + accepted drafts = tokens EMITTED per
   pass, taken as (completion tokens) / (number of decode calls, i.e. the count of paired decode [nc-decode] lines)
   and cross-checked against the individual call_tokens. A pass where the draft missed is a T=1 pass with k = 1,
   which is exactly why an 80k leg shows chunk_tokens=1 rows and why k must be an average, never a mode. V = Vlen =
   tokens VERIFIED per pass = the largest call_tokens seen (6 at V=6, 2 at V=2, 4 at V=4). The instrument's own
   misses_per_token and volume_MiB_per_token divide by call_tokens, which is Vlen (the tokens the pass VERIFIED),
   and NOT the tokens the pass EMITTED: those differ by the rejected drafts. A per-emitted-token figure is therefore
   passes/k times the per-call figure, which is the same as saying: divide the per-pass figure by k, or sum the call
   volumes and divide by completion_tokens. Both readings are recorded, labelled, and never mixed:
     per verified token = the instrument's own field, quoted as such
     per emitted token  = call volume / k, DERIVED in the report from the two logged numbers
   W3's RESULT_dec_decode_step_a.txt already separates per-logged-row from per-completion-token for the same reason;
   W4 continues that convention instead of inventing a third.

6, 7  dec2_v2 and dec4_v4, the D2 width ladder at 8k. env: class 20k as dec0_v6 (level 1, decode flag on, ring
   off) with --lookup-max-t 1 (V=2) and --lookup-max-t 3 (V=4). The width is set by --lookup-max-t and not by
   --decode-verify, because look_d takes the MAX of the lookup bound and dec_w and --lookup-max-t defaults to 5
   (decode plan section 7, nc_engine.cu:9031, nc_verify_plan.hpp:97-104): --decode-verify cannot narrow a lookup
   pass, and --lookup-max-t 0 turns drafting off entirely (have_lookup false at :9032).
   ROW SHAPE, which is where these two boots differ from dec0_v6 and why the position rule in 2.3 #5 is not optional:
   dec2_v2 prints chunk_tokens 1 and 2 only, dec4_v4 prints 1..4. A classifier keyed on chunk_tokens 3..6 would
   find zero decode rows on either leg and would call every row a PREFILL or a TAIL. Position, not width, is the key.
   records and pass: same as dec0_v6, 8k leg only, same pairing gate and same offline k/g, with V read per arm (2 and
   4). The 80k depth leg is not repeated at the narrow widths: depth costs 1023.6 s a boot and the plan's own reading
   is that the draft helps far less at 80k (RESULT_dec_decode_step_a.txt), so the depth question is answered once, on
   the wide arm, against W3's anchor.
   science output, computed offline in the report, not gated: k per arm, g per arm, and each arm's 8k tok/s against
   W3's level-1 17.8374. Because every arm is level 1, that comparison is legitimate; at level 2 it would not be.

8, 9, 10  wm_ctl / wm_ft / wm_ctl2, the wider-MXFP4 step-1 A/B, three boots in the wider plan's own shape and
   order. env: class 20, STRATA_NC_STREAM_STATS=2; wm_ft exports STRATA_NC_MXFP4_FIXED_TRIP=1 BEFORE the boot;
   wm_ctl and wm_ctl2 leave it unset. Step 1's gate is opt-in, so the exporting boot is the TREATMENT and the unset
   boot is both the control and the released path (wider plan section 3 flag table, section 11.1). All three at
   level 2, because the metric is [nc-moe] stage_ms and a stage number is never taken from a level-1 leg.
   records per leg: the [nc-moe] rows of the 8k leg (stage_ms per MoE layer per card, groups, rows, max_g), plus one
   evidence line per leg recording the fixed_trip state and g, so a mis-exported boot cannot be read as its
   opposite (wider plan 11.1 requires this line).
   pass: three valid legs with stage rows and the arithmetic gate green on each. The step-1 verdict is computed
   offline: sum(stage_ms of the grouped expert work) for wm_ft against the same sum for wm_ctl and wm_ctl2, with
   the spread between the two controls as the error bar. THE BAR, stated exactly as the wider plan fixes it
   (defect 4): step 1 alone must reach >= 1.8x on the [nc-moe] stage timer, against a 2.07x MODEL (wider plan 11,
   whose risk table says "take the >= 1.8x bar in 11 as the claim", because 2.07x comes from a 60.5 -> 28 count that
   does not survive a recount). A result below 1.8x is BELOW THE BAR and is written as such; it is
   not softened, and it does not get re-labelled a confirmation. The 1.15x figure in the draft does not belong on
   this leg: in the wider plan it is the WIDTH result (step 3) that is a confirmation of the corrected 1.02-1.03x
   prediction when it lands below 1.15x (wider plan 11, 1183-1189), and no width leg of step 3 runs in W4 because
   STRATA_NC_MXFP4_GROUP_TOKENS does not exist at HEAD. So W4 has exactly one science bar here and it is 1.8x.
   NOT run and stated so: STRATA_NC_MXFP4_GROUP_TOKENS (step 3) and STRATA_NC_STAGE_HOST_MISS (staging, arm a2).
   Both are absent from HEAD and from build 5 (verified: 0 occurrences in engine/, 0 in build 5 strings), so no
   boot can carry them and no gate exists for either. Q2's denominator is delivered by boot 2 and 3 instead, which
   is the wider plan's own step 0.

11  reg_w4, the operator's regime. Driven by tools/nemochonk_benchmark_regime.py, not by run_leg.sh. The exact
   invocation, with every argument the tool requires or needs, in one block so it is not assembled from memory
   inside the clock (defect 6):
     PID=$(tr -dc 0-9 < run/nemochonk-probe-8010.pid | head -c 12)
     python3 tools/nemochonk_benchmark_regime.py
       --url http://127.0.0.1:8010 --engine-pid "$PID"
       --chunk-file out/window_binaries_20261227/nemochonk_regime_chunks.json
       --gguf /archive/Downloads/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf
       --cycles 3 --infill-tokens 120000 --max-tokens 2000
       --temperature 0 --seed 1 --reasoning-effort none --stream
       --max-ctx 393216 --require-gates
       --elog run/nemochonk-probe-8010.log
       --out-dir out/nemochonk_window_20261231_w4_decode_timer_and_regime_wave/regime
   Why each of the four less obvious arguments is there, with the line that makes it necessary:
     --engine-pid      REQUIRED by the parser (tool:982-983). Without it there is no memory sampling, and the
                       memory_sampled gate fails; the value comes from the window's own pidfile, the same file the
                       stop path uses.
     --gguf            supplies the tokenizer. With neither --gguf nor --tokenizer-dir, tokenizer_agreement passes
                       VACUOUSLY with a "no tokenizer was given, so it is not checked" detail (tool:673-675), and the
                       prompt_fits gate has no offline prompt estimate either. The file named above is exactly the
                       one the 20261227 chunk file records as the source it was cut with
                       ("tokenizer": {"source": "gguf:/archive/Downloads/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-
                       00001-of-00002.gguf", "pre": "tekken-num3"}), 49,524,185,280 B, present on disk. The
                       --tokenizer-dir route would also work and is not used, because the chunk file was cut with
                       this GGUF's own tokenizer and a second source would be a second variable.
     --max-ctx 393216  feeds prompt_fits. The tool reads max_ctx from /health only if that field is present
                       (tool:840-841), and this window may not assume it is; class R is declared at ctx 393216 (2.1).
     --elog            records the [nc-http] lines per cycle; without it the engine side of each cycle is unrecorded.
   Pinned sampling settings the tool writes into every request: temperature 0, seed 1, reasoning_effort none,
   enable_thinking false, stream true. env: class R. One boot, no reset, three cycles, each cycle one 120k infill
   turn then one 2000-token generation.
   records: per cycle the usage block, prefill and decode rates, content sha, cached_tokens, and memory the tool
   samples itself (VmHWM, min MemAvailable, swap, per-card VRAM).
   pass: the tool's own gates, computed by evaluate_gates in that same file, every one of which must pass.
   Per cycle: http_ok, tokenizer_agreement (engine prompt_tokens against the offline estimate, 1 percent),
   usage_matches_timings, prompt_fits (prompt plus max_tokens against max_ctx), generation_cap, answer_present,
   memory_sampled, block_size. Cycle 1 adds cold_first_prompt. Cycles 2 and 3 add no_cold_reset,
   prefix_continuity, prompt_growth and new_tail_read (prompt_n within 1 percent of the 120000-token block). Once
   for the run: blocks_distinct.
   THE TWO CACHE GATES, stated as the tool actually computes them (tool:686-700), because the draft described one
   of them wrongly:
     prefix_continuity   cache_n >= the PREVIOUS cycle's prompt_tokens.
     no_cold_reset       cache_n != 0.
   Both are inequalities against the previous cycle's PROMPT, not equalities against what the cache holds after that
   turn. Cycle k's prompt re-sends the whole conversation, and the previous turn's assistant reply is part of it
   (tool:505-521, messages_for_cycle), so cache_n at cycle k legitimately EXCEEDS the previous prompt_tokens by that
   reply's token count. A gate written as "cache_n equals the previous prompt token count" would REJECT a perfectly
   correct run; the tool does not write it that way and neither may the report. Expect cache_n(cycle k) =
   prompt_tokens(k-1) + (k-1)'s completion tokens + the new tail, minus whatever the engine did not re-read; the
   exact decomposition is reported, not gated, beyond the two inequalities above.
   A cycle with no cached prefix (cache_n 0 on cycle 2 or 3) is a reset failure and the leg is INVALID, not merely
   slow. --require-gates stops at the first failing cycle, so a broken run does not eat 90 minutes.
   This window does not shorten it and does not change --infill-tokens, --max-tokens or --cycles (rules 45, 46).

2.4 Optional items, decided NOT IN SCOPE, each with the reason
  QS2 P0 precheck / P1-versus-P2 confirmation tier / P3 functional: the quality wrapper does not run P0 or the
  confirmation tier at all (RESULT_qs2_fp16_quality.txt: "the wrapper does not run and this window did not run"),
  and P3 needs a live 8010 plus cold boots. There is no concrete gate to pass, so these are not scheduled. The
  quality gate's own fix was committed in 99e36ccf78 and is already verified (33/33 tests, selftest 18/18).
  F3 layer tap: no layer-output tap exists in the binary, so the partial-equality max-abs-diff gate cannot be
  substituted (W3 FINAL_REPORT section 4). F3 itself is measured: it loads with residency exactly as predicted
  (6 and 5 slots per MoE, 158/139 slots) and costs -17.34 percent. Nothing in W4 changes that verdict, and the
  flag stays opt-in and off.
  QS1 C0 floor re-run: already measured in W3 (12 dumps, 24570 rows, the floor N0 of 0.989 percent top-1
  disagreement). Re-running it in W4 would buy a new page-cache warm-up and nothing else.
  B2 norepack boot, R=4 vs R=7 readers: both were dropped in W3 against the clock and neither is needed by a
  decision W4 makes.

================================================================================================
3. TIME BUDGET, ORDER AND CUTOFFS

3.1 The order and why this one
  1 b0w4_ref 10.3, 2 b1_timer_l2 9.6, 3 b1b_timer_l3 6.9, 4 p120k_w4 17.3, 5 dec0_v6 24.2, 6 dec2_v2 7.1,
  7 dec4_v4 7.1, 8-10 wm trio 20.7 (three 6.9 boots), 11 reg_w4 90. That is 193.2 min of legs and boots; with 15 min
  of opening and 10 min of closing it is 218.2 min against 300 min declared, leaving 81.8 min of slack that pays for
  one lost boot.
  b0w4_ref is 10.3 min rather than the draft's 8.6 because it now carries a third 8k leg (2.2 (ii)): the spread
  control must be two WARMED legs, and a spread whose halves are a first request and a warmed repeat is not a
  spread W3's own report would have quoted.
  The reference boot b0w4_ref goes first because it is the coldest reference the window can get: after it, every
  boot is warm against it. Its two WARMED 8k legs (lw4_ref_8k_b and lw4_ref_8k_c) are the same-shape repeat pair
  that supplies the boot-internal spread (rule 72 replaces the temp-0 sha gate with a quality gate plus a stated
  spread), so the spread is measured before it is used as an error bar.
  The timer boot runs second because it is the cheapest close of the W3 failure and the highest-risk boot: if build 6
  cannot load at level 2, the window has lost 9.6 min and not 90, and the wm trio, which is the only other level-2
  track, is void anyway; the boot also proves the general load path build 6 will run, so a defect there is found on
  the second boot instead of the sixth. The DEC boots do NOT belong to that blast radius any more: class 20k runs at
  level 1 (2.1, 2.3 #5), so a level-2 load fault does not void them and they keep their own independent risk.
  ORDER IS DELIBERATE AND UNCHANGED (Oracle, rev 3): the timer boots stay second. Q2's stage share is therefore
  readable at about minute 35 of the window (15 opening + 10.3 reference + 9.6 timer = 34.9), which is the earliest
  point in the campaign at which the wider-MXFP4 denominator exists at all, and it is read while the decode track is
  still ahead of the clock rather than after it.
  The decode boots come before the wm trio because T2 is the objective and step 1 is a secondary track that is
  already implemented and can wait for its own window.
  REG is last and is not droppable: it is the operator's number and no leg depends on it.

3.2 Cutoffs, fixed before the window so they cannot be re-aimed inside it
  REG must START no later than window_end minus 110 min. Its three cycles cannot be resumed, so a regime started
  with less headroom is a lost run, recorded NOT RUN with the clock, exactly as W3 recorded it (its cutoff 05:31:58
  was passed by QS2 running to 05:38).
  No boot starts within 10 min of window_end.
  Planned REG start is minute 118 of the window (15 + 10.3 + 9.6 + 6.9 + 17.3 + 24.2 + 7.1 + 7.1 + 20.7 = 118.2),
  which is 71.8 min before its cutoff at minute 190 (window_end 300 minus the 110-minute headroom REG needs). If the
  clock reaches minute 190 without REG started, REG is NOT RUN and the remaining time goes to the report; the drop
  list is not used to "make room" for it.

3.3 The drop order, fixed in advance
  1  wm trio (20.7 min, three 6.9 boots). It is a secondary track with its own window available, and it is the
     single largest droppable item.
  2  dec4_v4 (7.1 min). V=4 sits between two measured arms and interpolates; g and k survive as a bracket.
  3  p120k_w4 (17.3 min). Confirmation only; W3's 136.682 stands as the build-4 number and the report says so.
  Never dropped: b0w4_ref, b1_timer_l2, b1b_timer_l3, dec0_v6, dec2_v2, reg_w4.
  A boot lost to an engine crash or a transient 503 is retried once at boot level, into a fresh boot tag, and the
  lost attempt is recorded with its cause; two losses of the same arm park it and it is reported, never re-aimed.
  A GPU device lost, a GPU reset, a queue reset or a ring page0 timeout is not a retry: the window stops and the
  evidence stays.

================================================================================================
4. GATES AND SAFETY, LIVE FOR THE WHOLE WINDOW

  memory floors        MemAvailable abort floor 2048 MiB (NC_ABORT_FLOOR_MIB), sampled every 10 s by
                       run_gate_monitor.sh; NC_MEMAVAIL_MIN_MIB 16384 required before any boot.
                       VRAM post-load headroom 512 MiB per card, enforced by the launcher itself; because headroom
                       tracks the VRAM reserve this is why reserve is 1.0 on EVERY boot including DEC and REG
                       (W2's 0.375/0.4 measured 316/352 MiB and was killed by this gate).
  cgroup               MemoryMax 26G on class 22, class 20k and class R; 22G on class 20 (arena 16.15 GiB fits).
                       memory.swap.current 0 and engine VmSwap 0 kB from /proc/PID/status; oom_kill 0 in the
                       scope's memory.events.
  cards                card2 kernel lines 105 at open and 105 at every sample. A change is a stop, not a note.
                       0 GPU resets, 0 queue resets, 0 ring page0 timeouts, no "device lost from bus". Any of those:
                       stop, keep evidence; a device lost is a reboot, not a retry.
  port and CPU         engine port 8010 only (the launcher refuses to share 8009); CPU set 0-2,4-7, the launcher
                       default NC_CPUSET, leaving CPU 3 to card2's irq. Never export LD_LIBRARY_PATH or
                       HSA_OVERRIDE_GFX_VERSION in front of the launcher.
  prod 8009            untouched all window: health plus one real completion before the first boot and after the
                       last stop (run_lock_w4.sh preflight and postflight, unchanged). That probe judges on curl exit
                       codes and records the reply text at max_tokens 16; if the reply comes back empty at
                       finish=length it is re-run at 32 and the resizing is recorded, per the Qwen4 finding below.
                       Never stopped, never restarted, never rebooted by this lane.
  local turn gate      no local Swift turn mid-flight when the window opens or closes (AGENTS.md serving-lane rule);
                       the window owner confirms it with the parent before the first boot.
  Qwen4 coordination   the window is announced on 8009 before the first boot and its end after the last stop, with
                       the notice sized at max_tokens 32 or more: W3 measured two notices that spent 8 and 16 tokens
                       on reasoning and returned empty content at finish=length, and the stop script's own probe hit
                       the same wall.
  lock file            /mnt/srcds/Strata/run/gfx906-window-owner.lock. At open: copy to lock_before.txt, which must
                       say owner=none; then write owner=gfx906-w4, owner_session, owner_agent, window_id, created,
                       window_end, purpose, binary_sha256, binary_path, binary_commit, engine_tree_digest, port=8010
                       and a not_doing line; copy to lock_at_open.txt. No boot before the lock says this window owns
                       the cards. The 2026-12-27 incident was a hand-started boot nothing refused while another lane
                       held them. At close: copy to lock_at_close.txt and write owner=none with a release line
                       carrying the window's headline numbers.
  stop path            the only permitted one: journal/stop_dflash2_probe_window_20261227.sh invoked by run_stop.sh,
                       which first copies run/nemochonk-probe-8010.log to the boot's _engine.log because the launcher
                       truncates that log on the next boot. The engine is identified by its pidfile
                       run/nemochonk-probe-8010.pid. Never pkill -f, never pgrep -f: the pattern is in the command's
                       own cmdline and kills itself (four incidents on 2026-11-12). Stop and boot are separate
                       invocations, and stop-all.sh is never used while the window owns the cards.
  logs                 engine elogs contain null bytes: always tr -d '\0' before reading or grepping them.
  game                 closed at open and stated in the summary; if it is running, the window does not open.
  evidence rule        every speed number appears with its memory numbers (VmHWM, min MemAvailable, swap peak,
                       per-card VRAM peak, max_rss) or it does not appear. cold_read_ms, read_wait_ms,
                       misses_per_token and g are quoted from the instrument only; read_share_pct and active_MiBps
                       are never quoted (both invert, W3 23.3).

================================================================================================
5. WHAT EACH LEG UNLOCKS

  leg / group                unlocks                                                       if it fails
  -------------------------  ------------------------------------------------------------  -----------------------
  b1_timer_l2, b1b_timer_l3  the level-2/3 timer proven in the field. Q2, the MoE expert    the timer track stops;
                             stage share = sum([nc-moe] stage_ms) / chunk_wall_ms, per       report the fault, no
                             card; the denominator every wider-MXFP4 multiplier needs       boot after it carries
                             (wider plan step 0, section 4). It does NOT deliver the        level 2, so the wm
                             prefill part of a decode phase split: the DEC boots are now    trio is void too; the
                             level 1, so no decode leg carries a stage timer at all.         DEC boots are NOT
                             Q2's prefill denominator comes from these boots alone.          void, they are level 1
  dec0_v6                    D0 baseline: tok/s, per-pass volume, misses/promotions per     the decode track
                             token, g, cold_wait_ms and the seven phases at 8k and 80k.     stops; no D2/D3/D5
                             Decides D3 (is the promotion volume large?) and D5 (is the     decision is taken,
                             read on the critical path? its A1 gate needs s >= 0.3), and    and the 30 tok/s
                             supplies the D0 column of the 30 tok/s arithmetic              chain has no D0
  dec2_v2, dec4_v4           D2's answer: k (accept rate) and g per width, hence k/g,      D2 is answered only
                             the only >2x lever in the 30 tok/s chain (1.26 x 2.35 x 1.30   at V=6; recorded as
                             = 3.85 = 33.3 tok/s, decode plan target). A width that does    a bracket, not a
                             not move k/g rules D2 out and moves the work to D1/D5          ladder
  p120k_w4                   build 6's 120k prefill number against 136.682: it is what      no prefill claim on
                             any later wider-MXFP4 width bundle is judged against (that      build 6 at depth
                             bundle's bar is 112 tok/s at 120k, wider plan 11.1)
  wm trio                    wider-MXFP4 step 1 verdict against its fixed bar:        step 1 waits for its
                             >= 1.8x on the stage timer (2.07x is a MODEL, not a         own window; steps 2/3
                             promise). Below 1.8x is below the bar and is written        are not started
                             that way; the 1.15x figure belongs to a step-3 width
                             leg, which W4 does not run (2.3, 8-10)
  reg_w4                     the operator's regime number: 3 cycles of 120k infill plus     REG is NOT RUN with
                             2000 tg on one accumulative context (about 364000 tokens),     the clock, as in W3
                             prefix reuse proven, memory ceiling over 90 minutes. This is
                             the only number in the window the operator acts on directly

================================================================================================
6. HARNESS: WHAT IS REUSED, WHAT IS EDITED, WHAT IS NEW, WHAT IS BUILT

6.1 Reused, unchanged (rules 30, 62)
  The W4 evidence directory is a copy of out/nemochonk_window_20261230_w3_prefill_measured_wave/, the way W3 was a
  copy of W2. The W3 directory stays frozen as the W3 record. Reused with no edit:
    run_boot_checked.sh, check_boot.sh, run_leg.sh, run_leg_arm.sh, run_stop.sh, run_gate_monitor.sh,
    run_scope_snapshot.sh, run_state_snapshot.sh, run_gpu_sampler.py, analyze_leg_w3.py, analyze_gpu_w3.py,
    preboot_kv_w3.py, preboot_extra_w3.sh, build_requests_w3.py, build_prompt_span.py, compare_greedy.py,
    window_state_w3.sh, iso_l2_segfault.sh (kept for the segfault signature),
    run_engine_free_slot.sh and run_quality_slot.sh (not scheduled this window, kept),
    journal/start_dflash2_probe_window_20261227.sh and journal/stop_dflash2_probe_window_20261227.sh (the launcher
    and the only permitted stop),
    tools/nemochonk_benchmark_regime.py (the regime driver, with out/window_binaries_20261227/nemochonk_regime_chunks.json).
  NOT in this list: validate_w3_scripts.sh. It hardcodes W3's tags, request files, binary path and commit, so it is
  reused only in the narrow sense described at the end of 6.2, as a regression check on the frozen W3 directory.
  run_boot.sh records bin_sha256, bin_commit, MemAvailable, both cards' VRAM, card2 kernel lines, reset counts and
  every arm variable the W3 arms used, including strata_nc_stream_stats_decode (run_boot.sh:26). It has no line for
  STRATA_NC_MXFP4_FIXED_TRIP and none for STRATA_NC_DSA_PROBE, so it needs two added fields (6.2).
  check_leg.sh is reused in structure only: its boot-to-class tables must be re-keyed for W4's 11 boot tags (6.2),
  which is the one edit in this list that changes gate behaviour rather than recording.

6.2 Small additive edits, named here so they are not improvised inside the clock
  w4_env.sh            copy of w3_env.sh with W4 and W4_COMMIT pointing at build 6 and the new evidence directory.
                       Nothing else changes.
  run_boot.sh          TWO added lines in the preboot heredoc, both recording fields, no other line changes:
                         strata_nc_mxfp4_fixed_trip   its value or unset. Without it the wider-MXFP4 pair has no
                                                      record of which boot was the treatment, which is the one
                                                      thing wider plan 11.1 says a two-boot pair cannot afford
                                                      to lose.
                         strata_nc_dsa_probe          its value or unset. run_boot.sh today records
                                                      strata_nc_moe_probe (run_boot.sh:25) and has no field for
                                                      DSA_PROBE, so without this line boot 3's "DSA_PROBE left
                                                      unset and recorded as unset" claim (2.3 #3) has no record
                                                      behind it. Nothing gates on it; boot 3 records unset.
                       Also already present and relied on: strata_nc_stream_stats_decode (run_boot.sh:26), which
                       check_leg.sh will now gate on (d) below.
  check_leg.sh         THE PREBOOT WANT TABLES ARE RE-KEYED, and this is the change that most easily fails W4 if it
                       is skipped (defect 5). check_leg.sh's want() keys on W3 boot names (check_leg.sh:23-34:
                       hosttotal, ring, pipe, f16, partials, det), and applied to W4's 11 boot tags as they stand the
                       gate would REJECT correct boots: p120k_w4 would expect hosttotal 20 where the class-22 boot
                       really has 22, and ring 0 where it really arms --nc-read-ring 6, and pipe unset where it
                       really has 1. The wm trio happens to inherit correct class-20 keys by luck, which is worse:
                       luck is not a gate. The re-keying is explicit, all 11 tags, all six keys:
                         boot tag      hosttotal  ring      pipe      f16    partials  det
                         b0w4_ref      20         0         unset     unset  unset     unset
                         b1_timer_l2   20         0         unset     unset  unset     unset
                         b1b_timer_l3  20         0         unset     unset  unset     unset
                         p120k_w4      22         6         1         unset  unset     unset
                         dec0_v6       20         0         unset     unset  unset     unset
                         dec2_v2       20         0         unset     unset  unset     unset
                         dec4_v4       20         0         unset     unset  unset     unset
                         wm_ctl        20         0         unset     unset  unset     unset
                         wm_ft         20         0         unset     unset  unset     unset
                         wm_ctl2       20         0         unset     unset  unset     unset
                         reg_w4        20         0         unset     unset  unset     unset
                       ONE MORE KEY THAT FAILS SILENTLY: check_leg.sh's chunk key is dec_* (with an underscore),
                       and the W4 tags are dec0_v6, dec2_v2, dec4_v4, which do NOT match it. Left alone, all three
                       would be gated as chunk 8192 and REJECTed on the first gate line. The key becomes
                       dec0_*|dec2_*|dec4_*, and the boot-membership case that today reads lw3_dec_* moves with it.
                       TWO PRECISIONS on how the existing keys actually behave, so the edit is the right size:
                         - the level key is keyed on the LEG TAG today (check_leg.sh:24, "case $TAG"), with a default
                           of 1. Applied to W4 that default is WRONG on five boots, silently: a warm-up leg runs
                           at the level its boot runs, so lw4_t_8k_warm, lw4_t_8k_L3_warm and the three wm warm-ups
                           would be gated as level 1 while the engine ran at 2 or 3, and the gate would REJECT
                           correct legs. The key becomes BOOT-keyed ("case $BOOT"), because that is the level's real
                           lifetime (read once into a function-local static, nc_engine.cu:60-92) and it cannot
                           disagree with itself inside one boot:
                             level 2  b1_timer_l2, wm_ctl, wm_ft, wm_ctl2
                             level 3  b1b_timer_l3
                             level 1  b0w4_ref, p120k_w4, dec0_v6, dec2_v2, dec4_v4, reg_w4
                           The key's default becomes EMPTY, not 1: an unlisted boot then REJECTs with "no level
                           expected for boot X" instead of passing as level 1, which is how a typo in a boot tag
                           would otherwise turn a level-2 boot into a passing level-1 boot. The six rows above are
                           the complete set.
                         - pipe is consulted only inside the ring=6 branch (check_leg.sh:95-102), so on a ring-off
                           boot the key is inert. It is still listed for p120k_w4 because that is the one boot where
                           it binds, and it is left as unset elsewhere so that arming a ring on a non-ring boot
                           fails on the RING_ARGS=0 check rather than passing quietly.
                       ctx 393216 for reg_w4, chunk 1024 for the three dec* boots, chunk 8192 everywhere else,
                       reserve 1.0 on all 11.
                       (a) tag-to-boot and tag-to-level tables for the 15 measured leg tags, the 8 warm-up tags and
                       the 11 boot tags, with the wrong-boot clauses of the W3 table kept in shape;
                       (b) the dec* row clause, REPLACED not patched (defect 1): drop "exactly one PREFILL and one
                       TAIL" for dec* boots and apply the position rule of 2.3 #5 to the [nc-stream] rows --
                       PREFILL = first row with req_tokens == ptok - 2, TAIL = the row with chunk_tokens == 2 and
                       req_tokens == ptok, DECODE = every later row, however many tokens it carries. Pass on dec*:
                       exactly one PREFILL, exactly one TAIL, one or more DECODE rows. The old clause failed W3's DEC
                       legs on correct substance (205 PREFILL + 1 TAIL at 8k, 73 + 1 at 80k, and under the flag each
                       leg also gains the decode rows); W4 must not repeat it. Non-dec boots keep the clause
                       unchanged;
                       (c) a [nc-decode] gate on dec* legs, three parts: at least one line; each line carries g=,
                       union_per_pass=, misses_per_pass_token=, cold_wait_ms=; and the 1:1 pairing of 2.3 #5 holds
                       (stream rows == decode lines + 1, exactly one line pairs with the TAIL row, and every other
                       line's call_tokens equals its paired chunk_tokens);
                       (c2) the arithmetic gate is SCOPED PER CALL AND PER CARD on every level-2/3 boot (2.3 #2,
                       the scoping rule): rows are bucketed by the [nc-stream] row that follows them and by card=,
                       trunk_sum is the SUM of the bucket's trunk_ms over its [nc-trunk] rows (one per chunk, and a
                       chunk-8192 prefill call has 2-3 of them), stage_sum is the sum of its [nc-moe] stage_ms,
                       stage_sum + trunk_sum is compared to that call's chunk_wall_ms, and the pass condition is
                       every bucket under. Before any sum, every [nc-trunk] row in the bucket must carry trunk_ms,
                       and a kind=DRAIN_FAIL row or a stage_ms < 0 REJECTs the leg as a failed read, so -1 rows
                       cannot pass vacuously and no chunk's trunk time can be dropped. Today's leg-total
                       form (check_leg.sh:184-201) charges the tail call's stage work to the prefill's wall AND adds
                       the two overlapping cards together; it is replaced, not kept as a second reading. It has
                       never run in the field (the W3 timer boot segfaulted at load, so no level-2 leg gate exists
                       in W3's record), which is why both defects were invisible until they were read;
                       (d) a preboot arm gate (not the row clause): strata_nc_stream_stats_decode must read 1 on
                       dec0_v6, dec2_v2 and dec4_v4 and unset on the other eight boots. run_boot.sh already records
                       the field (run_boot.sh:26) but check_leg.sh gates nothing on it, so today a boot with the
                       decode flag missing would run, produce no [nc-decode] line and be explained away. With this
                       gate it is a preboot REJECT, which is the cheap place to find it;
                       (e) on wm_ft the preboot must read strata_nc_mxfp4_fixed_trip=1, and on wm_ctl/wm_ctl2 it
                       must read unset (unchanged from W3's intent).
                       The reserve 1.0 expectation and its negative 0.375 case stay exactly as they are.
  slice_leg_stats_w3.py (a) a DECODE kind by POSITION, not by width (defect 1): the first row is PREFILL
                       (req_tokens == ptok - 2), the row with req_tokens == ptok and chunk_tokens 2 is TAIL, and
                       every later row is DECODE whatever its chunk_tokens. The draft's "chunk_tokens in 3..6" rule
                       is withdrawn: it would find zero decode rows on dec2_v2 (which prints only 1 and 2), would
                       still call an 80k leg's chunk_tokens=1 rows PREFILL, and cannot separate a 2-token decode pass
                       from the 2-token TAIL. Today the file labels every row that is not 2 tokens as PREFILL, which
                       is why W3's decode legs read 205 PREFILL + 1 TAIL;
                       (b) one extra verbatim pass writing [nc-decode] lines into the leg's _stream_stats.txt,
                       beside the [nc-stream], [nc-trunk], [nc-moe] and [nc-probe] passes, plus the pairing gate (c)
                       needs: each [nc-decode] line stored with its paired [nc-stream] row, and the TAIL's own line
                       flagged so that no downstream reader counts it as a decode step. Nothing is re-derived;
                       W3 CSVs keep their 51 columns and their old labels.
  build_legs_table_w3.py  copy for w4: the LEGS table becomes the 15 measured legs of this window, the 8 warm-up
                       rows marked as such, plus the regime run's 3 cycles from its own JSON. Eight columns are
                       APPENDED after all 51 of W3's, in this order: nc_decode_rows, g, union_per_pass,
                       misses_pass_token, cold_wait_ms, decode_volume_mib_token, promos_per_token,
                       nc_moe_stage_share_pct. The first 51 columns stay byte-identical so a W3 CSV still parses
                       through the same reader. The script still gates nothing.
  run_lock_w4.sh       copy of run_lock_w3.sh: binary_commit and engine_tree_digest read from NC_BIN_COMMIT and
                       NC_TREE_DIGEST instead of being hardcoded to the W3 values, window id default changed, prod
                       probe and lock modes untouched. This is the script section 4 calls run_lock_w4.sh, the same
                       file under its W4 name.
                       WHO SETS THE DIGEST, because the W3 scripts do not: run_boot_checked.sh passes only
                       NC_BIN_COMMIT to run_boot.sh (run_boot_checked.sh:11, "NC_BIN=... NC_BIN_COMMIT=...") and
                       nothing in the W3 harness ever sets NC_TREE_DIGEST, so a copied script that reads it would
                       write an empty field. Two facts fix that for W4: (1) build 6 was built on a CLEAN COMMITTED
                       tree, so its engine_tree_digest is not a 16-entry digest at all but the literal string
                       "clean at the pinned commit" (1.3 B3, W4_BUILD_NOTES section 1); (2) whichever form is used,
                       the WINDOW OWNER exports it in the open command, in the same shell as the lock write, and
                       the value is cross-checked against the same two sources the build gate already used
                       (git rev-parse HEAD, git status --porcelain -- engine/). The rule: at open,
                       NC_BIN_COMMIT=3cb0a03ea4 NC_TREE_DIGEST='clean at the pinned commit' on the run_lock_w4.sh
                       line, both recorded in lock_at_open.txt. If the tree is not clean at open, the digest is
                       re-derived then and the lock records the new one with the reason; a leg preboot sha that no
                       longer matches still REJECTs as it does today.
  run_build_gates.sh   DONE for build 6: out/window_binaries_20261231_wave4_build6/run_build_gates_build6.sh,
                       build 5's script with the directory replaced, EXPECT_HEAD 3cb0a03ea4, and
                       STRATA_NC_STREAM_STATS_DECODE moved to the expected-PRESENT list (1.3). Its three textual
                       consequences are part of the edit and are checked in build_gates.txt: G2.4_summary now reads
                       "16 switches required present, 2 required absent"; G2.4_absent_note names only
                       STRATA_NC_MXFP4_GROUP_TOKENS and STRATA_NC_STAGE_HOST_MISS; and the new-in-build-6 line says
                       STRATA_NC_STREAM_STATS_DECODE is the one switch that separates build 6 from build 5. Nothing
                       in the gate remains to be edited at open.
  validate_w3_scripts.sh  ADAPTED, not reused unchanged (Oracle note). As it stands the script hardcodes the 11 W3
                       boot tags and 33 W3 request files, the build-4 binary path and the commit 84d8e9b0f7
                       (validate_w3_scripts.sh:22-32, :84-100), so against W4's tags and build 6 it would report
                       MISSING for every leg and FAIL for every case. Two acceptable forms, and this plan takes the
                       second: either re-key it to the 15 W4 leg tags, 8 warm-up tags and 11 W4 boot tags with
                       bin_commit 3cb0a03ea4 and the build 6 path, or keep it byte-identical and rename it in the
                       record as the W3 REGRESSION CHECK, run against the frozen W3 directory only. W4 keeps it
                       byte-identical and runs it against the W3 directory: it is a regression check on the frozen
                       record, its PASS/FAIL lines describe W3 and never W4, and no W4 leg is judged by it. The W4
                       equivalent of its cheap pre-window structural check is the check_leg.sh pre mode over the 11
                       re-keyed boot tags (6.2), which is the same check on the right names.

6.3 New harness
  None beyond the copies above. Specifically: no new boot, leg, stop, monitor, snapshot or sampler script, no new
  regime script, no new request builder (build_requests_w3.py already stamps the nonce), no new decode driver (the
  legs are ordinary chat completions with --lookup and the two generation caps).

6.4 What must be built before the window
  DONE. Build 6 was built and gated on 2026-12-30 11:15, before this window, on the build lane's contract: serial,
  HIP only, targets strata-nemochonk and nc_unit_test, no GPU, no boot, no lock, no port contact. What exists:
    binary       out/window_binaries_20261231_wave4_build6/standalone_gfx906_build/strata-nemochonk
                 1a5aad723d1e47661963db20a5d33399bb5b812d9e7089d8dd27288171c24fa4, 4,744,096 B, HEAD 3cb0a03ea4
                 (gfx906, ROCm 6.1.0 userspace, STRATA_ENABLE_DFLASH2=ON, STRATA_HAVE_DFLASH2=OFF)
    proof copy   out/nemochonk_window_20261231_w4_decode_timer_and_regime_wave/sha_proof/strata-nemochonk_build6
    gates        build_gates.txt, 124 lines, build_gates_result=PASS: 16 switches expected present (including
                 STRATA_NC_STREAM_STATS_DECODE), 2 expected absent, [nc-decode] present once, [nc-cpu] and [nc-layer]
                 absent as expected, ldd clean on the production library path
    records      W4_BUILD_NOTES.txt (10 sections: identity, byte-for-byte derivation from build 5, configure, build,
                 gate run, ldd, proof the new code is in the binary, build 4/5 untouched, what the lane did not do,
                 what the window still needs)
    untouched    build 4 9f76a5a2... and build 5 8395e04e... byte-identical and mtime-unchanged, verified twice
                 (G2.3, G2.8). nc_unit_test 06b81a7a... unchanged in all three builds, which is expected and is not
                 a stale build.
  Nothing else needs building for this window except the harness edits in 6.2. nc_unit_test cannot test either of
  this window's two new features and the record says so once (W4_BUILD_NOTES section 4): the level-2 fix is not
  reachable from it (the object holds zero undefined references to NcEngine, W3_BUILD_NOTES section H), and the
  decode timer's print path has no unit test. Both are proven only by a boot, which is what this window is.

================================================================================================
7. THE ONE ITEM THAT NEEDS AN OPERATOR DECISION

  REG costs 90 of a 300-minute window and it is the only leg the operator acts on directly, but it has now been
  lost twice (W2 never scheduled it; W3 lost it to its own cutoff) and it competes with the decode track that the
  30 tok/s goal depends on.
  Recommendation, and the plan above assumes it: keep REG in W4, last, with the 110-minute cutoff, because the
  window has 81.8 minutes of slack beyond its own 218.2-minute plan and a regime that is never scheduled is never
  measured. The alternative the operator may prefer is a dedicated regime-only window of about 2 h, which would buy
  the decode ladder its V=4 and V=6 repeat legs in the freed time. Either answer is consistent with section 3.3;
  nothing else in this plan changes.

  No other decision is open. Every other question the dispatch raised is answered above and marked where the answer
  departs from the dispatch text: the binary (build 6 required, 1.2), the host total (20/22, not 21, with the
  reason, 2.1), the decode ladder's arm list (V=6/4/2, with the V=6 boot doubling as the decode plan's a3 and
  the a0 no-draft control dropped for the reason in 2.3), the wider-MXFP4 arms (only step 1, because steps 2 and 3
  have no code, 2.3 and 2.4), and the optional quality and F3 items (NOT IN SCOPE, no concrete gate, 2.4).

  END OF PLAN. Estimated against measured W3 units, no boot, no GPU, no port, no lock and no commit by this lane.
