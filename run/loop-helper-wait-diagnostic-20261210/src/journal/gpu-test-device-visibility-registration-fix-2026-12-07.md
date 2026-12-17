gpu-test-device-visibility-registration-fix-2026-12-07

Scope
Fixer lane. B1 + B2 from the oracle review of commit d8c4832ef8, plus two follow-ups.
Code + configure + guard only. No GPU test run, no boot, no :8009 touch, nothing pushed.

Commits (branch helper-ipc-diet, worktree /mnt/srcds/Strata-wt-helper-ipc)
85bd29d399  CMakeLists.txt +38 -15  never override a test's own device visibility; filter opt-in (B1+B2+comment)
03a3ae8409  tools/check_gpu_test_loader_env.py +58 -2  refuse own visibility AND modification

B1 (split_lend_complement_test lost its CPU-only guard rail)
It registers ENVIRONMENT "CUDA_VISIBLE_DEVICES=-1" (CMakeLists.txt:1240) and sits in
_strata_kernel_launching_tests (:3965). CMake applies ENVIRONMENT_MODIFICATION after
ENVIRONMENT, so the set: op replaced the -1 with 0,1. Confirmed in the pre-fix
build-906/CTestTestfile.cmake L138: both the -1 and "CUDA_VISIBLE_DEVICES=set:0,1".
Fix: the visibility ops are applied per test to a filtered target list;
get_property(TEST <t> PROPERTY ENVIRONMENT) is scanned for
^(HIP_VISIBLE_DEVICES|CUDA_VISIBLE_DEVICES)= and matching tests are skipped with a
configure message. The test keeps its -1, keeps FIXTURES_REQUIRED gpu_loader_env and
stays in the build. HIP and CUDA ops still go together to the non-conflicting tests
(the measured P1 shape).

B2 (this box's topology baked into the default path)
STRATA_GPU_TEST_VISIBLE_DEVICES defaulted to "0,1". Now defaults to "" (no restriction
= byte-identical default path, per CONTRIBUTING.md "a new feature is opt-in").
build-906 gets its value at configure: -DSTRATA_GPU_TEST_VISIBLE_DEVICES=0,1.

Comment (CMakeLists.txt registration block)
The old text claimed the renoir iGPU is the first-enumerated device; KFD topology says
node 0 CPU, 1/2 vega20, 3 renoir last. Rewritten to the observed differential only:
no filter -> first kernel launch fails "invalid device function"; HIP_VISIBLE_DEVICES=0,1
-> all kernel-launching tests pass (probed live P3/P4, 2026-12-07). The agent-selection
mechanism is marked unconfirmed.

Guard hardening
New assertion (c): a test may not set HIP_VISIBLE_DEVICES/CUDA_VISIBLE_DEVICES in its own
ENVIRONMENT and also be given that variable through ENVIRONMENT_MODIFICATION. Deliberately
evaluated over EVERY test ctest knows, not only binaries detected as kernel-launching:
split_lend_complement_test links no libamdhip64 (its device calls are link-wrapped), so it
would never appear in that set - exactly the shape that lost its guard rail unnoticed.
Recorded as "visibility_conflicts" in the provenance JSON and folded into "passed".
Output shape, exit codes and the existing checks are otherwise unchanged.

Configure (metadata only, existing build-906 dir, no build)
PATH=/opt/rocm-6.1.0/bin:$PATH cmake -S . -B build-906 -DSTRATA_GPU_TEST_VISIBLE_DEVICES=0,1
exit 0, "Configuring done (1.6s)". Log:
  Strata: split_lend_complement_test sets its own device visibility in ENVIRONMENT - its
          value stands, no visibility modification added
  Strata: 167 kernel-launching tests prepend /opt/rocm-6.1.0/lib to LD_LIBRARY_PATH;
          166 of them also set HIP/CUDA_VISIBLE_DEVICES to '0,1' (empty = no restriction)

Validation (CPU only, no test binary run)
python3 tools/check_gpu_test_loader_env.py build-906 -> exit 0
  PASS: 166 kernel-launching tests, all registered, every ROCm library resolves inside
        /opt/rocm-6.1.0/lib/   (visibility conflicts: none)
  unchanged pre-existing KNOWN_OUTSIDE exceptions: fusions_parity, route_resident_parity
Negative proof run/check_guard_conflict_negative.py (re-injects the pre-fix shape into the
real ctest view): {'split_lend_complement_test': {'CUDA_VISIBLE_DEVICES': ('-1', 'set')}}
-> the assertion would have caught B1.

CTestTestfile.cmake (regenerated)
split_lend_complement_test L138: ENVIRONMENT "CUDA_VISIBLE_DEVICES=-1",
  ENVIRONMENT_MODIFICATION "LD_LIBRARY_PATH=path_list_prepend:/opt/rocm-6.1.0/lib" only.
mmvq_multi_parity L162: prepend + HIP_VISIBLE_DEVICES=set:0,1 + CUDA_VISIBLE_DEVICES=set:0,1.
Count: 166 occurrences of HIP_VISIBLE_DEVICES=set:0,1; none on split_lend_complement_test.

Pin binaries (sha256 before/after identical, run/pin_sha256_before.txt and _after.txt)
37963ec2d85845600d77d81aad207d489d95ad0d61d449fd19057fb8a09ba968
  run/candidate-pin-20261207-p8ab/rpcw-hip/strata   (= build-906/strata)
6e2b48f45d26fa2095c61909dd7d6f574d058fe7cab9b3a9a7a5f951a9bca70c
  run/candidate-pin-20261201-upstream-ports/rpcw-hip/strata

Correction to the task brief
37963ec2 is NOT the candidate-pin-20261201-upstream-ports binary (that one is 6e2b48f4, built
from build-ports). 37963ec2 is the 2026-12-07-p8ab pin, built from build-906. All three files
were measured before and after; none moved.

Skips
serena initial_instructions never returned (8 calls, one 15-minute wait); activate_project then
rejected the call for a missing session id. Work was done with direct file reads and shell.
Not run: any ctest test binary, any GPU work, any build.
