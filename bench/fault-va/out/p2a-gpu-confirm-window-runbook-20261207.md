# P2a GPU confirm window runbook (2026-12-07; fires after the P2a fixer lands + oracle approves)

The last piece of the P2a lane: prove the mixed-runtime-stack root cause live, then re-run
the deferred P2a legs. A GPU window: stop-prod -> arms -> legs -> restore-prod.

## Preconditions
- The P2a fixer landed + parent-verified + oracle-approved (the ENVIRONMENT_MODIFICATION
  registration + the F4 fixture); no subagent mid-turn anywhere (the standing rule).
- Engine binary pinned: build-906/strata sha256 37963ec2d8584560... (moved 2026-12-07 by the F1/F2 reword lane; was f2d6d2369b8fb983); must still match; if the
  - Pin provenance (2026-12-07): now 37963ec2d8584560 - moved by the P8 wave64 lane (commits 8ed6dc50b9/9ce2ed4d66/23a8f82968); chain f2d6d2369b8fb983 -> 7acf5f248ea92819 -> 37963ec2d8584560.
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
  LD_LIBRARY_PATH, hsa path+sha256) - attach it for the LEGS' env only; it can NEVER
  document arm 1 (the guard runs under ctest WITH the property applied - the oracle's
  round-2 H2: citing it as fail-arm evidence is a category error).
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
- THE LAUNCHER IS NAMED (incident 2026-12-07 17:5x: this runbook's unnamed "anchored
  launcher" got mis-fired as the STALE swift15 launcher, whose config pins v0219,
  which crash-loops at weight-load): launch-prod-ud-iq3xxs-dflash-w4-q4_0-mixed-anchor-armed.sh
  (engine 6e2b48f4 at run/candidate-pin-20261201-upstream-ports). Verify the fired launcher
  against the champion log's LAST 'engine started' boot line AND the pin sha BEFORE
  detaching; NEVER launch-prod-swift15-f16kv-dflash-w4-q4_0-mixed.sh (its own header says
  STALE 2026-11-21). Re-check the pin path sha after the window (the 07:57 intruder incident).
- Journal: per arm - shell provenance, the resolved shas, exit status; per leg - the
  command + status; the P2b-gating numbers; push.

## P3 pre-check legs (added 09:2x - the oracle round-1 gate; ride THIS window, no extra down-period)
The P3 fused-router lane does not open until these are recorded (router_chain_bench's
mode bits: 1 mmvf, 2 route, 3 mmvf+route, 0 the empty-node floor - all GPU-side, minutes).
INTERFACE CORRECTION (2026-12-07, from the source): the bench takes POSITIONAL args
[T] [reps] (defaults 2 and 20) - NOT --mode flags - and the mode loop is INTERNAL: one
invocation prints a us/layer row for EVERY mode 0..7 (mode 0 = the empty-node floor,
the gpu_stamp row named "empty node"; the loop is mode < 8, so a mode-8 row NEVER
prints - do not wait for one):
- leg P3-A: ./build-906/router_chain_bench 2 20 (one invocation) - record the rows for
  mode 1 (mmvf), mode 2 (route), mode 3 (mmvf+route) and mode 0 (the empty-node floor).
- leg P3-B: the bracket = (mode3 - mode1 - mode2) vs the mode-8 floor. If the bracket is
  AT the floor, P3 is REFUTED (the +1.0% gate is arithmetically unreachable: the ceiling
  is +0.25-0.5% at the 39.8 ms token time) - journal the refutation and close the item.
- leg P3-C (only if the bracket is above the floor): record the memory trail with the
  numbers (a speed claim is never reported apart from its memory cost).
Both legs run BEFORE restore-prod, after the P2a legs. The pre-check needs no boot of its
own - the build-906 bench binary runs against the already-confirmed env.

## ORACLE ROUND 2 - APPROVED, WINDOW DISCIPLINE (12:6x; the implementation verdict; every point measured on disk, none blocking)
The implementation is APPROVED - the ruling met on every load-bearing point (ENVIRONMENT_MODIFICATION
additive at :3968-3969, 26 ENVIRONMENT carriers with 25 both - the 26th q2_bitplane_parity has zero ROCm
DT_NEEDED and is correctly absent; configure-derived :3710-3727, no hardcoded machine paths; NO HSA_OVERRIDE
anywhere; the pin f2d6d2369b held; commit hygiene clean - exactly CMakeLists.txt + the guard tool).
THE WINDOW DISCIPLINE (the oracle's 7-point checklist - MANDATORY):
1. stop-prod.sh first (the only legal kill path); re-assert build-906/strata = 37963ec2d8584560 (moved 2026-12-07 by the F1/F2 reword lane; was f2d6d2369b8fb983).
2. THE THREE ARMS RUN AS DIRECT BINARY INVOCATIONS, NEVER THROUGH CTEST (H2+H3: the property
   defeats the fail arm - prepend + .bashrc:160 path resolves hsa 6.1.0; the guard's ctest-time
   provenance can never document arm 1). Per arm record: the launching command, the effective
   LD_LIBRARY_PATH, the hsa path+SHA, the amdhip64 path. ARM 1 IS VALID ONLY IF IT SHOWS
   hsa 1.21.0 sha 9b7286c03391f0be... (measured-true); arm 3's coherent premise is byte-confirmed
   (hsa 240cb706... + amdhip64 b1b098b5... identical at 6.4.4 and 6.1.0).
3. NEVER cite interactive_shell from the provenance (H4: os.isatty(0) under ctest is unreliable);
   THE SHA IS THE GATE.
4. Run the guard AS ITS OWN LEG before ctest (H5: FIXTURES_REQUIRED fires only under ctest):
   python3 tools/check_gpu_test_loader_env.py build-906 --prefix /opt/rocm-6.1.0/lib
5. NEW MEASURED LEG: ctest -R '^gdn_chunk_parity$' - journal pass/fail (H1: the ONLY way the
   rocblas shadowing can regress a green test).
6. JOURNAL H1 EXPLICITLY: the 3 libhipblas-linked tests (gdn_chunk_parity, gfx906_gdn_rec_head,
   prefill_mmq_v31_test) resolve librocblas.so.4 from stock /opt/rocm-6.1.0/lib under the
   property, NOT prod's xnack build - ctest is NOT prod-equivalent for those three. NOT a
   confirm-set problem (mmvq_multi_parity + iq_multi_parity link ZERO rocblas - measured).
   Stock 6.1.0 ships 71 gfx906-xnack-*.hsaco so it will likely work - UNMEASURED. If the
   gdn_chunk_parity leg FAILS: the property needs a rocblas exemption - STOP and escalate.
7. MEASURED (2026-12-07, parent legs, journaled 6c9dc606a4): gdn_chunk_parity SKIP-BENIGN (its
   own hardware gate: the shared-memory opt-in 65536 B is below the kkt stage's 66048 B
   need, exit 0); prefill_mmq_v31_test PASS under ctest (53.9 s, its first ctest green);
   gfx906_gdn_rec_head's ctest failure is NOT rocblas and NOT the registration - all kernels
   launched under the registration, all 24 parity lines PASS, true exit 2 from the line-1
   "malloc: out of memory" = the KNOWN host-RAM malloc class (2026-11-11 journal :2437, with
   dequant_wide_parity + kv_stream_parity). WINDOW LEG: re-run gdn_rec_head once with prod
   down (RAM free) as the benign-confirm. The stock-vs-xnack rocblas differential PASSED
   under both on this test (the ctest non-equivalence does not affect its parity).
7. IN WRITING: fusions_parity + route_resident_parity NEVER enter a confirm set. THE .so.7
   DEFECT SCOPE CORRECTED (the guard's own record): FOUR outside libs per binary (libamdhip64.so.7,
   libcomgr.so.3, librocm_sysdeps_z.so.1, librocm_sysdeps_zstd.so.1 - all under /opt/rocm/lib); a
   binary loading BOTH libamdhip64.so.6 and .so.7 is UNDEFINED BEHAVIOR, not cosmetic. FILE AS ITS
   OWN DEFECT LANE (operator-gated, like the link-flag cure it belongs to).
POST-WINDOW P2 FOLLOW-UPS (not blockers): file the dual-libamdhip64 defect; narrow the guard's
KNOWN_OUTSIDE to the measured (lib, dir) pairs (a name-keyed entry swallows any NEW outside lib
in those two tests); stop skipping tests whose binary is missing (:205-208); commit a fixture
test for the guard itself (the two-direction demo is not repo-reproducible). The worktree's
untracked junk (a--.d, Testing/, run/*, adapter_fixture_20261120.bin) stays OUT of every push.

## The P2b pre-port control boot (added 14:2x per the P2b Round 1 Ruling section 4; PARENT-OWNED)
Runs INSIDE this window - no separate prod-down window: one boot of the fresh pre-port engine (the P2b port has not landed; the gate is absent/off), the 20-prompt set (RESOLVED: data/quant_quality/v1's 5 segments - code, docs, english, multilingual, agent - x PROMPT_LENS 256/512/768/1000 = 20, the same committed corpus the qgate harness runs via tools/quant_quality.py; do not hunt for a separate "P2b plan" artifact - none exists), STRATA_SPEC_COST=1 STRATA_VERIFY_PROFILE=1 as env-only additions; record the n1/n4/n8 round cost + the dense-projection stage row (the "before" for the IL family's per-stage attribution; without it a <5% round result cannot be attributed and P2 risks closing for the wrong reason). Fire AFTER the P2a legs, BEFORE restore-prod. Full spec: the P2b brief's Round 1 ruling.
