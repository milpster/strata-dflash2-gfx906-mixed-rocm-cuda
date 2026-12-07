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
