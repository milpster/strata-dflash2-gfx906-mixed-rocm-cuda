# P2a GPU confirm window runbook (2026-12-07; fires after the P2a fixer lands + oracle approves)

The last piece of the P2a lane: prove the mixed-runtime-stack root cause live, then re-run
the deferred P2a legs. A GPU window: stop-prod -> arms -> legs -> restore-prod.

## Preconditions
- The P2a fixer landed + parent-verified + oracle-approved (the ENVIRONMENT_MODIFICATION
  registration + the F4 fixture); no subagent mid-turn anywhere (the standing rule).
- Engine binary pinned: build-906/strata sha256 f2d6d2369b8fb983... (must still match; if the
  fixer's rebuild changed it, STOP and re-verify before anything else).
- stop-prod.sh first (the only legal kill path; TERM the supervisor via its state file).

## The G4 discipline (mandatory on EVERY arm - the oracle's round-1 gate)
Before an arm's result counts, record: (a) the shell type that launched it (interactive vs
non-interactive: run from a login shell vs `env -i`-style scrub), (b) the RESOLVED
libhsa-runtime64.so.1 path + sha256 (`ldd` under the arm's own env), (c) the resolved
libamdhip64 path. An arm whose recorded resolution does not match its intended stack is
VOID - rerun with the explicit env. (.bashrc:160 prepends /opt/rocm/lib in INTERACTIVE
shells only - a non-interactive "bare" arm silently resolves the coherent 6.4.4 stack and
false-negative passes: that is the trap G4 exists to catch.)

## The arms (each runs one kernel-launching test binary, e.g. build-906/mmvq_multi_parity)
- Arm 1 - THE FAIL ARM (reproduce the defect): the interactive-shell resolution,
  LD_LIBRARY_PATH=/opt/rocm/lib:<the rest .bashrc:160 leaves> - resolves hsa 1.21.0
  (sha 9b7286c03391f0be...) under the 6.1/6.4 HIP stack. EXPECT: the first-launch failure
  ('Cannot find CO in the bundle for ISA gfx906:sramecc+:xnack-' / 'invalid device
  function'). AMD_LOG_LEVEL=1 on this arm only - it should print the CO line.
- Arm 2 - THE PASS ARM (the canonical env): LD_LIBRARY_PATH=/home/srcds/rocm-gfx906-xnack/lib:/opt/rocm-6.1.0/lib
  (+ HSA_OVERRIDE already in .profile). EXPECT: PASS.
- Arm 3 - THE DISCRIMINATOR ARM (canonical minus LD_LIBRARY_PATH): only HSA_OVERRIDE. A
  non-interactive launch resolves the coherent 6.4.4 stack (byte-identical to 6.1.0's).
  EXPECT: PASS - which, together with arm 1's fail, isolates /opt/rocm/lib's hsa 1.21.0 as
  the sole cause (the 6.4.4 libs themselves are exonerated by the sha identity).
- Verdict: the root cause is CONFIRMED live iff arm 1 fails AND arms 2-3 pass, with every
  arm's G4 record attached. Any other pattern: STOP, journal the pattern, escalate to the
  oracle before touching the registration again.

## The legs (the original P2a goal, after the confirm passes) [reconciled 12:5x with what LANDED]
- The F4 fixture runs FIRST AND AUTOMATICALLY: it landed as gpu_test_loader_env_guard
  (ctest test #305) and all 166 registered tests declare FIXTURES_REQUIRED gpu_loader_env,
  so any ctest invocation of a registered kernel-launching test runs the guard first and
  FAILS FAST if the resolution drifted. It also writes the G4 provenance record itself:
  <build>/gpu_test_loader_env_provenance.json (shell provenance, effective
  LD_LIBRARY_PATH, hsa path+sha256) - attach that file to the window journal.
- ctest mmvq_multi_parity (+ the other kernel-launching tests under the new registration;
  305 tests total in build-906 now).
- KNOWN EXCEPTIONS (do not misread as failures): fusions_parity + route_resident_parity
  link a stray distro libamdhip64.so.7 alongside the correct .so.6 - PRE-EXISTING
  (2026-12-06), documented as loud known_exceptions by the guard, NOT this defect, not in
  the confirm set. The link-flag cure is an operator decision (journal them, move on).
- iq_multi_parity --bench (the IL family's free baseline numbers - the P2b gate).
- All under the same window; record every exit status.

## Teardown
- restore-prod via the anchored launcher (setsid; health 200; engine sha via
  /proc/<pid>/exe; anchor env live; one real completion probe).
- Journal: per arm - shell provenance, the resolved shas, exit status; per leg - the
  command + status; the P2b-gating numbers; push.

## P3 pre-check legs (added 09:2x - the oracle round-1 gate; ride THIS window, no extra down-period)
The P3 fused-router lane does not open until these are recorded (router_chain_bench's
mode bits: 1 mmvf, 2 route, 3 mmvf+route, 8 the empty-node floor - all GPU-side, minutes):
- leg P3-A: router_chain_bench mode 1, mode 2, mode 3, mode 8 (one invocation, all four
  numbers, us/layer recorded).
- leg P3-B: the bracket = (mode3 - mode1 - mode2) vs the mode-8 floor. If the bracket is
  AT the floor, P3 is REFUTED (the +1.0% gate is arithmetically unreachable: the ceiling
  is +0.25-0.5% at the 39.8 ms token time) - journal the refutation and close the item.
- leg P3-C (only if the bracket is above the floor): record the memory trail with the
  numbers (a speed claim is never reported apart from its memory cost).
Both legs run BEFORE restore-prod, after the P2a legs. The pre-check needs no boot of its
own - the build-906 bench binary runs against the already-confirmed env.
