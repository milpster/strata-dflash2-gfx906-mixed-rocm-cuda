# F1/F2 post-window follow-ups fix brief (2026-12-07; parent-verified on-disk; serialized behind the P2a fixer + the conv-copy guard lane on helper-ipc-diet)

## Origin (the oracle's own filed follow-ups, 2026-12-06 round-3 + round-4 reviews)
Two follow-ups were deferred to protect the then-measured pin e4c71500: (1) the seam-based
unit tests for the helper-ipc-diet lane's two NEW fatal branches "incl. the kErrTimeout
path (remote_experts.cpp:686)"; (2) the F2 error-text wording fix (a source string change
that would rebuild the binary and invalidate the pin). THAT DEFERRAL REASON IS NOW STALE:
the measured pins have since moved (the champion engine 6e2b48f4; the worktree's fresh
build-906 f2d6d2369b from 0e9eef7152) - the wording fix now costs a rebuild + a new sha,
same as any engine edit, with no window to protect.

## The branches to test (parent-verified in the current tree)
- F1 (the fatal-for-unusable): e0d961f16b "[Engine] helper-ipc-diet: a prompt-capable
  helper that is not usable, or has no pool, fails the run" - prefill.cpp's
  set_prompt_helper area: the refuse strings at :2681-2688 are the NOTICE arm; the FATAL
  arms live in the init paths (e0d961f16b's strings: "the helper advertised prompt rows
  but its channel is not usable" / "this run has no CPU expert pool"). Also
  f124fc78b1: "a prompt-capable helper whose pinned buffer cannot be mapped is fatal, not
  a local fallback".
- F2 (the no-pool refuse): e0d961f16b's third string: "prefill helper: the helper
  advertised prompt rows but this run has no CPU expert pool ..." - THE ERROR TEXT THIS
  LANE'S SECOND ITEM REWORDS.
- The helper-mandatory lane's socket-keyed fatals (1597f5929b..c35a247af3, landed):
  generate.cpp's "prefill helper: a helper was given (--expert-helper-socket) and the
  prompt tier was ..." fatal pair + the "prefill helper:" prefix-matched leak guard
  (c35a247af3) + the pinned CPU test (8aeee47040).
- THE kErrTimeout PATH (citation CORRECTED): the journal's "remote_experts.cpp:686" is
  STALE - kErrTimeout is the enum value expert_helper_protocol.hpp:557 ("a bounded poll
  deadline expired"), handled at expert_helper_socket.cpp :725, :1066, :1204, :1479,
  :1593. The seam test covers a timeout-exhausted helper interaction reaching the F1/F2
  fatal arms, NOT a remote_experts line.

## Item 1 - the seam-based unit tests
The oracle's round-3 ruling: "no unit test required pre-window (a test needs a
GPU-linking seam)". The precedent set exists: tests/core/expert_helper_socket_test.cpp
(the socket harness - the seam to drive), expert_helper_ownership_test.cpp,
dflash_refusal_test.cpp (the refusal-test shape), expert_helper_f32_window_test.cpp.
The tests: (a) F1's fatal arm - a prompt-capable-but-unusable helper => the run fails
(the refuse fires, the process exits, NOT a silent CPU fallback); (b) F2's no-pool refuse
arm - prompt-capable x no CPU expert pool => the refuse; (c) the kErrTimeout-driven
variant - the helper's poll deadline exhausts (kErrTimeout at the five handler sites)
into the fatal arm; (d) the helper-mandatory socket-keyed fatal (already CPU-covered by
8aeee47040 - extend only if the oracle finds a gap). Each drives the seam the branch
lives on; NO GPU required (the branches are pre-device decision points).

## Item 2 - the F2 error-text wording fix
The deferral is void (see Origin). The fix: reword F2's refuse string (and any sibling
the oracle flags) for operator-facing clarity, source + rebuild + the NEW sha recorded;
the measured pins that mattered are already superseded. NOT a default change, NOT a
behavior change - text only; the byte-identity gate does not apply (the string is the
change), but the ctest suite must pass identically.

## Validation (CPU-side, the lane's own scope)
- ctest: the new seam tests pass + the existing suite (the socket/ownership/refusal
  precedents) unregressed.
- The F2 text change: the rebuilt binary's new sha recorded; the engine tests pass.
- NO GPU, no boots, nothing on :8009.

## Constraints
- SERIALIZED behind the P2a fixer + the conv-copy guard lane on helper-ipc-diet (same
  write scope); [Engine] prefix; incremental commits; the parent pushes; one problem per
  PR (the seam tests are one commit, the text fix another).

## ROUND 1 RULING (oracle, 10:4x - CHANGES; all load-bearing claims parent-verified IN THE WORKTREE; THIS SECTION GOVERNS THE FIXER SPEC - WORK FROM BRANCH LINE NUMBERS, NOT THE MAIN CHECKOUT'S)

### Q1 - the deferral is void, BUT f2d6d2369b is load-bearing for FOUR artifacts
- e4c71500 was a STAGED candidate only, never a live window (run/round3-pin-20261205/PIN-SHA.txt); prod runs 6e2b48f4. The original deferral reason is VOID. BUT the worktree's fresh build f2d6d2369b is a hard precondition named by FOUR armed artifacts: p2a-gpu-confirm-window-runbook-20261207.md:9, p2a-harness-env-fix-brief-20261207.md:118, conv-copy-cpu-guard-fix-brief-20261207.md (:45/:73/:103), verify-p2a-fixer-lane-20261207.sh gate 2. prefill.cpp links the engine (strata_prefill -> the engine target), so ANY edit there - text-only included - moves build-906/strata's sha and trips all four.
- M3 is NOT affected (sha-agnostic: "a fresh build >= 0e9eef7152 ... record the sha + grep count", provided grep 'disk-best' >= 1 survives).
- RULE: land the fix, rebuild ONCE, then update the four references IN THE SAME PUSH. Do not leave them naming a stale sha - the gate would STOP the P2a window (working as designed, but a wasted stop-prod window).

### Q2 - the kErrTimeout chain is TWO HOPS; hop one is ALREADY TESTED
- The enum (expert_helper_protocol.hpp:557) and the five handlers verify - on the BRANCH they sit at :490/:956/:1068/:1278/:1392 (the brief's main-checkout numbers were a stale base). NO handler calls a fatal: each does ++timeouts_; fprintf; s.release(); close(); return rc. The fatal is one hop later: poll deadline -> close() -> healthy_ = false (remote_experts.cpp:904-913) -> prompt_usable() false -> EITHER the walk gate (prefill.cpp:5570, "stopped answering") OR set_prompt_helper's !prompt_usable() fatal (:2822).
- EXISTING COVERAGE (verified): timeout -> kErrTimeout -> channel closed -> kErrUnhealthy is ALREADY GREEN (expert_helper_socket_test.cpp:1800-1810, "a stalled prompt tier costs the named timeout"); latch -> prompt_usable() false -> re-arm is covered (expert_helper_ownership_test.cpp:451-483). THE GAP is only: latch -> set_prompt_helper's fatal.
- The direct Prefill-level test CANNOT link on CPU (prefill.cpp:102 and remote_experts.hpp:8 pull <cuda_runtime.h>) - the original "needs a GPU-linking seam" constraint HOLDS. The escape is EXTRACTION, not a new harness.

### Q3 - the test set: a VERDICT TABLE, not a Prefill-level test
- (a) F1 unusable -> fatal: KEEP, as a verdict-table row. (b) F2 no-pool -> refuse: KEEP, same table. (c) the kErrTimeout variant: DROP AS SPECCED (not achievable in one CPU test; both hops already covered) - restate as ONE table row (prompt_usable == false) plus a comment citing socket test :1800-1810 as the producer of that state, DOCUMENTED not executed. (d) the helper-mandatory extension: SKIP (8aeee47040 pins the gate predicate; a caller-text check is low value). (e) ADD the buffer-map fatal (f124fc78b1's arm) - same function, same seam, one extra row, zero new files; omitting it leaves the THIRD fatal untested while testing the other two.
- FILE: extend include/strata/core/helper_prompt_gate.hpp (the 8aeee47040 precedent; the target is already registered at CMakeLists.txt:521-523 - ZERO new CMake lines = zero conflict with the P2a and conv-copy lanes) + tests/core/helper_prompt_gate_test.cpp. set_prompt_helper then CALLS the verdict function, so the test pins the code the engine runs.
- enum PromptArm { kArm, kNoticeDecodeOnly, kFatalUnusable, kFatalNoPool, kFatalBufferMap };
  PromptArm prompt_arm(bool capable, bool usable, bool has_pool, int buffer_rc);

### Q4 - the two rewords (verbatim; both verified safe - no guard matches either string)
- F2 (branch prefill.cpp:2847-2850): "prefill helper: the helper advertised prompt rows but --no-pool leaves no CPU expert pool to claim through; the helper is integral, so this run cannot continue.  Drop --no-pool to use the helper's prompt tier" (40 words; mirrors F1's consequence clause; keeps the prefix).
- The pinned-buffer fatal (:2859-2860): append "; the helper is integral, so this run cannot continue" (it currently has no consequence clause, inconsistent with its two neighbours).
- DO NOT TOUCH: the :2811 decode-only notice (a VERBATIM test tuple in tests/terminal/test_performance_window.py:1015-1019, added by c35a247af3) and the :2822 F1 fatal (the FATALPAT grep anchor in bench/ab-v0210/rpcprof/run-s1s3-failinject.sh:70). The brief's prefix-only warning was INCOMPLETE - the guards also match verbatim strings.

### Q5 - the commit shape: TWO [Engine] commits, zero CMake footprint
- Commit 1: extract the verdict fn into helper_prompt_gate.hpp; extend helper_prompt_gate_test.cpp with the 5 rows (arm / notice / unusable / no-pool / buffer-map) - header + test ONLY, no CMake.
- Commit 2: reword F2 + the buffer-map strings; set_prompt_helper calls the verdict fn - prefill.cpp only.
- CPU ctest is SUFFICIENT (the reworded strings print only on refusals no scored arm can hit - the prod config carries no --no-pool). The rebuild is the real cost, and its consequence is the four pin references (Q1).
- Serialization: behind the P2a fixer + the conv-copy lane; zero CMake footprint means it commits the moment the branch frees without touching either lane's build state.

### THE FIXER SPEC (dispatch when the branch frees; no GPU, no boots, nothing on :8009; BRANCH line numbers)
- Files: include/strata/core/helper_prompt_gate.hpp (the enum + prompt_arm); tests/core/helper_prompt_gate_test.cpp (the 5-row table + the decode-only notice row + the documented-not-executed comment naming socket test :1800-1810); src/prefill/prefill.cpp (set_prompt_helper :2801 calls prompt_arm; reword :2847 and :2859; do NOT touch :2811/:2822/:5570).
- Validation: cmake --build build-906 --target helper_prompt_gate_test expert_helper_socket_test expert_helper_ownership_test dflash_refusal_test; ctest -R 'helper_prompt_gate_test|expert_helper_socket_test|expert_helper_ownership_test' --output-on-failure; ninja strata (the rebuild - record the NEW sha256); grep -c 'disk-best' build-906/strata (must be >= 1 - M3's precondition).
- THEN update f2d6d2369b -> the new sha in the FOUR artifacts: p2a-gpu-confirm-window-runbook-20261207.md:9, p2a-harness-env-fix-brief-20261207.md:118, conv-copy-cpu-guard-fix-brief-20261207.md, verify-p2a-fixer-lane-20261207.sh. (The parent does the doc updates if the fixer cannot - the fixer reports the new sha either way.)
- Commit messages: "[Engine] helper-ipc-diet: the prompt-tier refusal decision, pinned in a CPU test" / "[Engine] helper-ipc-diet: the F2 and buffer-map refusals say what happens and why".

## Round 2 corrections (2026-12-07 15:8x; oracle verdict CHANGES REQUIRED - substance approved; every finding parent-verified on disk)
The ruling's own Q2 carried a WRONG citation: the socket test's kErrTimeout evidence is :1779 ("a stalled prompt tier costs the named timeout", block :1764-1786), NOT :1800-1810 (that is the buffer-ownership block). The error propagated to prefill.cpp:2836, the gate test :84, and the c2 commit body - ALL THREE FIXED by amending the pair (the subjects preserved for the subject-match gates; the hashes are now eea1f9d48e + 8fad71fea6; the rebuild is BIT-IDENTICAL, the engine pin stays 7acf5f248ea92819; verify-f12 re-run 8/8 PASS). The conv-copy brief :45/:103 stale pins fixed (the oracle ruled them OPERATIVE gates - the "four references updated" claim was partial). RECORD CORRECTIONS: (1) the gpu_test_loader_env_guard fixture is required by the KERNEL-LAUNCHING tests in the set (socket/ownership link strata_engine), not "all tests"; (2) header :25's notice line ref corrected to :2825-2826; (3) prefill.cpp:2841's :5566 pool-gate ref is PRE-EXISTING drift (actual ~:5590; off-by-10 at base) - journaled, not touched; (4) c573a4d1f7's (now eea1f9d48e's) subject names a test that commit does not contain - kept for the subject-match gates, journaled; (5) arm_is_fatal is TEST-ONLY (no engine caller) - a header helper naming the refusals, not engine logic. FLAKE RULING AGREED: the ownership test's intermittent failures are PRE-EXISTING timing sensitivity (the 400x4ms poll loops) under box load, outside the lane's 3-file diff - filed as its own follow-up. With F1 + F2 fixed and pushed, the lane is APPROVED per the oracle's conditional.
