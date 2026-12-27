host-only DFlash2 prompt-tap absorption driver (S2), 2026-12-24
revision 2: audit findings R1 (stale finding note) and R2 (ctest registration) applied.

SCOPE
  Two new host files, nothing else:
    engine/include/strata/nemochonk/nc_dflash2_prompt_absorb.hpp   281 lines  d6a2208bb037a68c
    engine/tests/nemochonk/test_dflash2_prompt_absorb.cpp          843 lines  77014d800e886485
  No edit to engine/nc_engine.*, nc_prefill_chunk.hpp, nc_main.cpp, nc_http_server.hpp, any CMake,
  brainfile, staging, GPU/prod/network, or any existing test or header. No CUDA/HIP include, so the
  header is CUDA-free in fact as well as intent. Nothing committed.

WHAT THE DRIVER IS
  One prefill slice in, one absorbed chunk out. It is the per-slice seam a hook would use; the
  prefill chunking seam and its hook signature are untouched. Shape as designed: a device callback
  seam {ctx, sync, launch, taps, target_device} and a driver aggregate over the loaded session's
  config, buffer plan, ring, buffer owner, span plan and seam. The driver owns no session, weights,
  handle, workspace or allocation.

ORDER PER SLICE
  Pure checks (rows>=1, start and prompt_end non-negative, start+rows<=prompt_end, both u32, rows<=
  plan.max_tap_rows, ring not poisoned, both callbacks present) -> plan decision -> pre-record sync
  -> borrow -> record_prompt_taps -> begin_absorb -> options {start, total_rows=rows,
  tap_offset_rows=0, captured_rows=rows, max_tap_rows=plan capacity, three flags false} -> launch
  -> post-launch sync -> complete_absorb(published or poisoned) -> end_forward.
  A planned skip returns true having made no call and changed nothing. A borrow guard with a
  noexcept destructor drops the borrow and poisons a ring still waiting for an absorb, so an early
  return or a throwing callback cannot leave either hanging. Completion is never reported without a
  successful launch callback.

VALIDATION (rerun 2026-12-24 after the buffer-owner repair; 6 configurations, all green)
  gcc 15.2.0 -O2; gcc -std=c++17 -O2 (language floor); gcc -O1 ASan+UBSan with
  _GLIBCXX_ASSERTIONS; clang 21.1.8 -O2; clang -fsanitize=undefined,integer; clang -O1 ASan+UBSan
  with _GLIBCXX_ASSERTIONS. Every one: build=0 run=0 stderr empty 16/16 passes, and 0
  "runtime error" lines across all six run logs. Double-include builds clean on gcc and clang; nvcc
  and hipcc parse it clean (syntax only). Driver script, logs and the evidence file are in
  /mnt/srcds/land-nemochonk/probes/nc_dflash2_prompt_absorb_20261224/.

FORMER PRE-EXISTING FINDING, NOW REPAIRED (audit R1)
  This note used to record one unsigned-integer overflow at nc_dflash2_buffer_owner.hpp:867, the
  reverse loop "for (size_t i = o.slots.size(); i-- > 0;)". The owner header has since been repaired
  to "for (size_t i = o.slots.size(); i > 0;) { --i;" (hash 062b5b0587d6 -> e79a62dd2163), so the
  note is stale and is corrected here. Nothing in this lane's two files changed for it:
  nc_dflash2_prompt_absorb.hpp is still d6a2208b and the test still 77014d80. clang
  -fsanitize=undefined,integer now passes with no exclusions, so the previous
  -fno-sanitize=unsigned-integer-overflow variant is gone.

DESIGN AMBIGUITIES (decisions, for the auditor)
  1 cfg is carried but unused: options need nothing from it, the future workspace/weight validation
     does. Kept so the seam does not change when that lands; validate() still checks plan vs config.
  2 The one-chunk bound is rows <= plan.max_tap_rows, the one number the plan, the owner facts and
     dflash2_absorb_validate() all agree on. No second copy of max_chunk() is held.
  3 captured_rows=slice.rows, max_tap_rows=plan capacity: claiming more captured rows would
     overstate what was read, and shrinking the capacity would break the wrapper's equality check.
  4 Capture-only runs use the no-op hook in nc_prefill_chunk.hpp. No fake session, no empty-owner
     mode: a driver needs a real ring and owner.
  5 A failed pre-record sync poisons (StreamFailure) instead of returning a retryable error, matching
     the ring state's own rule that a stream failure is never masked by later validation.
  6 The guard poisons on PendingTermination when a slice returns with the ring still awaiting an
     absorb; a clean absorb leaves it Committed, so the guard is inert on success.

CTEST REGISTRATION (audit R2)
  Registered in both suites, pure insertions only, test source and behaviour unchanged:
    engine/CMakeLists.txt, a guarded host-only block copying the S1 test_dflash2_session pattern
    (NOT TARGET + EXISTS, cxx_std_20, strata_warnings, MSVC defines, add_test); hash
    69920446a238 -> c5083cbc82fc.
    engine/src/nemochonk/pack/CMakeLists.txt, one nemochonk_add_test line after the session one; hash
    9e2befe92141 -> 4c8f95d27bfe.
  Zero deletions in either diff, so the other lanes' pending CMake edits are intact. Verified in two
  existing build trees (no new scratch tree): pack OFF engine/build/cpu-check registers exactly one
  test (#291) and passes; pack ON out/prefill_chunk_pack_registration registers exactly one (#336)
  and passes; the S1 session test still builds and passes in both. No full-suite rebuild.

LIMITS
  No engine wiring and no caller. No device
  execution, no GPU, no prod, no network. No mutation campaign for this header.
