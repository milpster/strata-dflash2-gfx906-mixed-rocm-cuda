TARGET VERIFY HOST SEAM (S3a + S3b), 2026-12-24
host-only, Oracle ses_d658a9e83ffeqRDEEMS1vexOgN approved under strict limits
revision 2: independent audit finding B1 repaired (opt-in stood in for capability).
revision 3: recheck finding B2 repaired (signed integer overflow on an unchecked draft count).
revision 4: two documentation-only corrections after Oracle approved B1/B2 (no code changed).

DOCUMENTATION CORRECTIONS (revision 4, Oracle-approved, comment and evidence text only)
  C1 The evidence file's D3 entry still described the B1-era rule: cap from nc_verify_rows_for(opt_in)
     - 1, and stage 3 reported as capture-on refusing 6 drafts by naming target_verify_opt_in=false.
     It now states the shipped rule, cap = min(actual rows, planned rows, live bound) - 1 with the
     live bound at 5, and what stage 3 really asserts: opt_in=true with the tree's real 6-row buffers
     refuses 15 drafts, naming "needs 16 rows but the buffers carry 6".
  C2 The comment above nc_target_verify_greedy_compare claimed the bonus entry of target_ids is "read
     only when every draft matched". Wrong emphasis: the function copies all vlen target ids on a
     match or a mismatch alike, and what is conditional is the acceptance, since the accept loop only
     reads target_ids[0, draft_count). The comment now says that, and why a caller must not append the
     bonus token unconditionally.
  Proof it is comment-only: the same test translation unit compiled against the pre-edit and post-edit
  header gives byte-identical object files (sha256 532d895e84f68c9c...), and comment-stripped text is
  identical. Header hash moved 0e7ba7e4 -> c5be670e with the code untouched, so the revision-3 hash
  stays the historical tested record and all its results still apply. The test file is untouched.

RECHECK B2 (REQUIRED, repaired in this revision)
  The builder added 1 to requested_drafts before upper-bounding it, so requested_drafts == INT_MAX
  evaluated INT_MAX + 1 in int. Reproduced under clang -fsanitize=undefined,integer with no recovery:
  "nc_target_verify_host.hpp:285:52: runtime error: signed integer overflow: 2147483647 + 1 cannot be
  represented in type 'int'". It still failed closed at every optimization level, so there was never
  an admission bypass; it was UB in new code, and the planner next door already does it the other way
  round (bound the count, then widen).
  Repair: the count is now bounded above by nc_target_verify_draft_slots (15) before any arithmetic
  touches it, so an out-of-range count is refused by value and never added to; the wanted-row sum is
  computed in int64_t like the planner's own row sum, so a later ceiling change cannot put the
  arithmetic back in int. Adjacent arithmetic was reviewed: greedy_compare bounds its own count first
  (:437), cap = rows_for_cap - 1 cannot underflow because every operand is >= 1 there, and the
  slots == 64 case avoids 1ull << 64.
  Preserved and measured: cap still 5 with both static_asserts, all rejection semantics and order
  unchanged for valid counts, 1..5 still build at cap 5, 6/15/16 still refused, B1 wall intact.
  Regression: probes/nc_target_verify_host_20261224/b2_overflow_regression.cpp, green on gcc -O2 and
  on clang integer with no recovery. INT_MAX, INT_MAX-1, 4096, 17, 16, INT_MIN, 0 and -7 are all
  refused with the request untouched; 1..5 admitted at cap 5; 6, 15 and INT_MAX over-cap refused.
  Stage 17 in the host test covers the same values and asserts the untouched request and window.
  Doc: the evidence file's revision-1 stage counts (15 stages, six "passes=15" lines) were stale and
  now read 18; the journal had no stale count.

AUDIT B1 (REQUIRED, repaired in this revision)
  The builder derived the draft cap from target_verify_opt_in alone, so intent stood in for
  capability: opt_in=true + drafts=15 admitted with cap 15, measured identical to the direct planner
  path. Nothing in the fact set recorded the rows that actually exist, and no gate checked that the
  history write path was widened past T <= 6 or that lm_head was sliced.
  Repair: a new NcTargetVerifyCapacity (history_rows, logits_rows, act_rows, plus the two write-path
  assertions) is now a required fact, and the cap is min(actual rows, planned rows, live bound) - 1.
  Intent is not read for the cap. nc_target_verify_max_drafts = nc_max_verify_drafts_live (5), with a
  static_assert making it equal to the live cap and strictly below the 15-draft ceiling, so this seam
  cannot supply 15 while the device half is absent - not even when the caller claims 16 rows and both
  write-path facts.
  Widening needs all three together, and this is documented in the header: real 16-row allocations
  for history, logits and d_q8; the host AND kernel history-recording gates widened past T <= 6; and
  a sliced lm_head at parity. nc_verify_plan.hpp is untouched, so nc_verify_rows_for() stays a
  planning helper that nothing spends on a cap.
  The 16-row capability is not lost: it stays covered as a planner capability with an explicit
  hand-built fixture (stage 16 admits 15 drafts, refuses 16, compares and commits 16 rows), and the
  same request through the builder is refused, which keeps the two halves visibly different.
  Regression: probes/nc_target_verify_host_20261224/b1_regression.cpp asserts the opt-in-alone
  refusal, the everything-claimed refusal, planner-direct 15 admitted and 5 admitted. Before the
  repair the auditor's unsupported_label.cpp printed opt_in_15_admitted=1 and identical_outcome=1;
  after it, opt_in_15_admitted=0 and identical_outcome=0.
  Audit O1 folded in: the header now says plainly that an opt-in is not evidence of an allocation.
  Audit O2 folded into coverage: stage 15 covers a fabricated over-capacity claim; stage 16 covers a
  hand-built 15-draft planner request, clamps a fabricated cap of 16 down to 15 and refuses INT_MAX
  naming the cap in force. The planner's own suite holds the same path independently.

VALIDATION (revision 3: 18 stages, 6 configurations, 0 runtime errors; 11 runs with b1/b2)

WHAT WAS ADDED
  S3a: nc_verify_plan.hpp gains nc_verify_rows_for(bool target_verify_opt_in) -> 16 or 6, with
       comments saying the sizing keys on that explicit opt-in and NOT on capture or dflash2_dir,
       plus static_asserts tying legacy=6, rows=16, tensorfold drafts=15 and live drafts=5.
       Everything else in the header is unchanged: live cap 5, its <= 5 guard, nc_max_verify_drafts,
       the 16-row ceiling and the legacy 6.
  S3b: nc_target_verify_host.hpp (new) is the host glue between engine facts and the existing
       planner: NcTargetVerifyResult (vlen, accepted, committed_rows, drafts[15], target_ids[16]),
       NcTargetVerifyFacts, NcTargetVerifyCapacity (revision 2, the measured capacity facts),
       nc_target_verify_build_admission, nc_target_verify_admit,
       nc_target_verify_greedy_compare, nc_target_verify_commit. Plain POD, no allocation, no
       engine call, no CUDA include.
  Test: test_target_verify_host.cpp, 18 stages (0..17), registered in both suites. Labels read
  /18 throughout; stage 14 prints after 16 because it kept its number when extended (cosmetic). Stage 17
  (revision 3) covers extreme draft counts, INT_MAX included, before any arithmetic.

WHY THE ROW HELPER IS NOT KEYED ON CAPTURE
  NcEngine::load sets capture_taps = opts.capture_dflash2_taps || !opts.dflash2_dir.empty(), so a
  capture-only load (any --dflash2-dir) would silently widen six allocations if sizing followed
  capture. Sizing follows an explicit target-verify opt-in for PLANNING, while the draft cap this
  seam supplies follows the caller's measured capacity and the live bound. Capture stays a readout.

VALIDATION
  6 configurations green at 18/18 and 0 runtime errors: gcc 15.2.0 -O2 and -std=c++17, gcc ASan+UBSan
  with assertions, clang 21.1.8 -O2, clang -fsanitize=undefined,integer with no recovery, clang
  ASan+UBSan with assertions. b1_regression and b2_overflow_regression green on gcc and on clang
  integer. Double-include clean, and the plan and commit suites still pass.
  ctest: engine/build/cpu-check (pack off) #287 passing, 4/4 with its neighbours; the pack-on tree
  out/prefill_chunk_pack_registration #332 passing, 5/5 with its neighbours. No full-suite rebuild.
  Hashes at revision 3: header a24fa07c -> 0e7ba7e4, test 96cf478b -> 2b4f5ece. At revision 4 the
  header is c5be670e (comments only, identical object code); the plan header,
  the commit planner and both CMake files are unchanged.

CMake
  Two pure insertions, zero deletions, concurrent edits preserved:
  engine/CMakeLists.txt a guarded host-only block after test_verify_commit_plan (NOT TARGET + EXISTS,
  cxx_std_20, strata_warnings, MSVC defines, add_test); pack/CMakeLists.txt one
  nemochonk_add_test(test_target_verify_host) line. Hashes: plan header 606b95eb -> 8422a8c8,
  engine/CMakeLists.txt c5083cbc -> dddf36aa, pack/CMakeLists.txt 4c8f95d2 -> a8ce893c.

DECISIONS WORTH REVIEWING
  The builder sets greedy_target_compare = true, because the exact greedy compare is what this seam
  is and it has no field for a sampled caller to ask through. The planner still checks the field, so
  the rule stays in one place. A first version left it false and made end-to-end admission
  impossible; stage 8 caught that, and the fix is a stated fact rather than a dropped check.
  The builder has no MTP/lookup/suffix fields and leaves those three false: a window with another
  generator active is not a window this seam describes. The planner's refusals remain reachable for a
  caller that fills NcVerifyAdmission directly, and stage 9 proves it with a hand-set mtp_active.
  The draft cap is now min(actual rows, planned rows, live bound) - 1 and never above
  nc_target_verify_max_drafts (5). Intent, capture and a claimed 16 rows can none of them raise it;
  stages 3, 8 and 15 prove that, and stage 16 keeps the planner's own 15-draft path covered.

LIMITS
  Nothing calls these helpers and no load allocates 16 rows, so this is the host half only; the
  device half (six allocations, host and kernel T <= 6 gates, sliced lm_head) is not made. Whether a
  buffer is still allocated, mapped, and holding this model's history stays caller work. The capacity
  facts added for B1 are the caller's own assertions about its allocations and gates; they are
  required, recorded and cannot be verified on the host.
  Evidence: probes/nc_target_verify_host_20261224/verification_status.txt, run_checks.sh, checks.log.
