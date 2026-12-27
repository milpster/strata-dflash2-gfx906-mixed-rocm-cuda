host-only target-verification Stage 0 (16-row TensorFold verify window), 2026-12-24
revision 4: Oracle doc discrepancies D1-D4 corrected; no behaviour or test logic changed.

SCOPE
  Six host files: engine/include/strata/nemochonk/nc_verify_plan.hpp,
  engine/include/strata/nemochonk/nc_verify_commit_plan.hpp,
  engine/include/strata/nemochonk/nc_dflash2_ring_state.hpp,
  engine/tests/nemochonk/test_verify_plan.cpp, engine/tests/nemochonk/test_verify_commit_plan.cpp,
  engine/tests/nemochonk/test_dflash2_ring_state.cpp.
  The ring header changed only in comments, one parameter name and two error strings.
  No engine, nc_main, seam, CMake, brainfile, allocator/owner, staging, GPU, prod or network edit. No commit.
  All six are untracked in this merge worktree, so no baseline blob exists to diff against; the hashes
  below are the delivered bytes.

WHAT CHANGED
  Plan header: kept nc_max_verify_rows = 16 and nc_max_verify_drafts_live = 5. Added
  nc_verify_legacy_rows = 6 and nc_max_verify_drafts_tensorfold = nc_max_verify_rows - 1 = 15 (row 0
  pending/base, rows 1..15 drafts). Four static asserts hold rows == 16, drafts == 15, drafts == rows - 1
  and legacy == 6. The buffer description names symbols instead of line numbers: GdpState's four *_hist
  arrays allocated as 6 rows in NcEngine::load's two per-block drafting branches, GpuCtx::d_logits at
  6 * vocab_size, and GpuCtx::d_act_q8 at act_q8_bytes = 6 * column bytes. Only d_act_q8 is a 6-row
  activation image; d_moe_lat_q8, d_moe_glat_q8 and d_moe_inter_q8 are Tmax * column bytes. The T <= 6
  gates are named by function: run_dsa_mixer, run_gdp_mixer (including record_gdp_hist),
  queue_moe_router, queue_moe_shared, finish_moe_routed.
  Admission header: NcVerifyAdmission gained one appended last field, draft_cap_for_allocated_rows
  (was draft_live_cap). Its comment says it is what the caller's allocations can carry, not a preference,
  and that 15 may be passed only by an engine that already allocated 16 rows, widened the T <= 6 write
  path and sliced lm_head. No engine wiring added. nc_verify_admit still fails closed at cap < 1, clamps
  cap > 15 down to 15, forwards the effective cap to nc_max_verify_drafts and names the effective cap in
  the one-chunk refusal. The layout is pinned three ways: offset order, tail extent
  (sizeof - offsetof == sizeof(int), which fails when anything is appended after the cap) and an arity
  probe in the test (19 initializers accepted, 20 refused, so a field inserted anywhere fails).
  Every nc_engine.cu line citation in this header was replaced with the owning symbol; the alias-check
  premise is qualified as an observation of the current loading path (per layer, per pass, read from the
  code), not an invariant the header can see.
  Ring header: record_target_taps' second parameter is committed_rows, not accepted_rows. Comment and
  both error strings say so; n accepted drafts commit n + 1 rows. Behaviour is byte-identical.
  Tests: test_verify_commit_plan stage 13 covers the default cap refusing 6, cap 15 admitting 1..15 and
  refusing 16, caps 64 and INT_MAX clamping and refusing 16 with "live cap=15", 0/-4/INT_MIN failing,
  the cap not widening the one-chunk bound, and a 16-row window admitted at base 0 and max_ctx - 16 and
  refused one row past the end without mutating the window. test_verify_plan keeps the arithmetic ties:
  drafts_tensorfold == nc_dflash2_block_size - 1, nc_dflash2_draft_embed_rows == block size, ssm history
  row = 24*64*128*4 = 786432 bytes on NcConfig defaults, logits rows 1048576 B x {6, 16}.
  test_dflash2_ring_state stage 12 sweeps six bases x Vlen 1..16 x committed span 1..Vlen, asserting
  absorb_rows == the committed span and != the accepted count, end advances by the span, tap_start ==
  base and tap_rows == Vlen; plus the accepted-only under-advance (end one row short) and a failed
  target stream that poisons and leaves the last published end untouched.

VALIDATION (host only)
  out/verify_stage0_20261224/run_checks.sh, 12 configurations: gcc 15.2.0 c++20 -O2 and -O1
  ASan+UBSan, clang 21.1.8 c++20 -O2 UBSan+integer and -O1 ASan+UBSan; every line build=0 run=0
  stderr_bytes=0 (checks.log), passes 1/14/13 per configuration.
  test_verify_commit_plan also builds and passes at -std=c++17, so the arity probe did not raise the
  file's language requirement.
  Registered ctest after rebuilding the targets:
    engine/build/cpu-check             3/3 (#273, #280, #286)
    engine/build/nc_dflash2_compose_check 3/3 (#295, #302, #308)
    out/prefill_chunk_pack_registration 4/4 (#303 fixture, #315, #319, #331)
  Mutants: 9 of 9 caught, each rebuilt in its own header tree with build and run logs retained
  (mutants.txt, mut/status.txt). M1 (field appended after the cap), M2 (cap moved above
  greedy_target_compare), M5 (tensorfold = rows), M6 (literal assert relaxed to 16), M8
  (peer_device/num_blocks swap) and M9 (layers_needed/history_valid swap) fail the build; M3 (clamp
  removed) 3 FAIL lines; M4 (cap refusal removed) 4 FAIL lines; M7 (absorb span - 1) 1453 FAIL lines.

RE-AUDIT RESIDUALS (N1, N2, N3)
  N1 test_verify_plan is no longer described as a staged test. It prints one aggregate PASS line and
  has no stage numbering, unlike test_verify_commit_plan (13 stages, its run log has 14 PASS lines
  counting the summary line) and test_dflash2_ring_state (12 stages, 13 PASS lines).
  verification_status.txt now says that in place of the old "stage 13" label.
  N2 The T <= 6 gate list in nc_verify_plan.hpp is labelled as host-side nc_engine.cu functions:
  run_dsa_mixer, run_gdp_mixer (including its record_gdp_hist gate), queue_moe_router, queue_moe_shared,
  finish_moe_routed. The separate kernel-side set is named as not being in that list: nc_kernels.cu's
  own "out_act_q8 != nullptr && T <= 6" fusion gates and its "M <= 6" DP4A paths. Widening the host gates
  alone would leave those kernels at 6 rows, so the comment says both sets and the allocations must move
  together.
  N3 NcVerifyAdmission now pins every member offset, not only the cap's. The ordering checks could not
  see a swap of two same-type members; concrete offsets can, and that is the case the re-audit named
  (peer_device/num_blocks, both int, and gdp_layers_needed/gdp_history_valid, both uint64_t). Literal
  offsets are used only for bool/int/int64_t members so no target-dependent width is assumed; the tail
  after the const pointer is pinned as offsetof(gdp_history) + sizeof(void*), which holds on a 32-bit
  pointer build. The test restates the same offsets. Mutants M8 and M9 prove both swaps fail the build
  at their named assertion.

ORACLE DOC DISCREPANCIES (D1-D4, revision 4 - wording only, no code or test logic)
  D1 stage counts in this journal and in verification_status.txt now say 13 stages / 14 PASS lines for
  test_verify_commit_plan and 12 stages / 13 PASS lines for test_dflash2_ring_state. The earlier text
  repeated the PASS-line counts as stage counts.
  D2 nc_verify_plan.hpp now says nc_max_verify_drafts_live is "below", not "above": the constant it is
  compared against (nc_max_verify_drafts_tensorfold) is defined after the comment, while
  nc_max_verify_drafts_live is 12 lines below it.
  D3 The admission summary in nc_verify_commit_plan.hpp no longer states an absolute 5. It says the
  limit is the caller's draft cap, itself clamped to at most nc_max_verify_drafts_tensorfold (15) and
  bounded by the one-chunk limit, with 5 only as the field's default.
  D4 The stage 13 comment now says the full window is refused one row past the UPPER end only, and
  points at stage 2 (negative position) for the lower end, which is where that case actually lives.

LIMITS
  No GPU, allocation, kernel launch or engine wiring; the ring test drives the state machine only and the
  absorb is not completed against a real launch. No Windows/MSVC, CUDA or HIP build. nc_unit_test and the
  whole engine suite were not run. The 16-row window is planned only: the live cap is still 5 and nothing
  allocates 16 rows. The member-count probe pins 19; a deliberate field addition must bump it.

HASHES (2026-12-24, revision 4)
  nc_verify_plan.hpp          606b95eb42b20ab55de469aed0f7611339e8e0c70e3c8c334761b9ce3bdd9d5f  75 lines
  nc_verify_commit_plan.hpp   6660ce558b8d871c2f562e4e9dc9a5621b8b174c0c26b99e206be0d83cd0a26b 719 lines
  nc_dflash2_ring_state.hpp   38c8ba570a3c188fa5265ba0d53a20593b16651ac87af29e278152ac7662d5b4 436 lines
  test_verify_plan.cpp        eb38337d92da4e6a857c6d32dccffa59f41c9a5b27c1f91a2bf9135787e8d46c 221 lines
  test_verify_commit_plan.cpp f66b710c5b565e9560f0d0dcdd184cbd443d7510231107f3e40e0bf8a8484517 1260 lines
  test_dflash2_ring_state.cpp 04db0661317ace302f196617455fecc44d0abfd5c09cd78fdf21acaeb8845270 827 lines
