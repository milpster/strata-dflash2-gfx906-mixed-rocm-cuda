# P2a harness-env fix brief (2026-12-07; explorer verdict parent-verified)

## The defect (one sentence)
The gfx906 GPU test binaries are fine (their code objects are byte-identical to the
engine's, which serves under the canonical env) - they fail because ctest registers them
WITHOUT an ENVIRONMENT property, so they inherit the shell and load a MIXED runtime stack
(HIP 6.1's libamdhip64 under ROCm 7.15's libhsa-runtime64 1.21), and that stack rejects
the bare-gfx906 code objects at first kernel launch ("invalid device function" /
"Cannot find CO in the bundle for ISA gfx906:sramecc+:xnack-"). This box's own
docs/work/MIXED_P2_REFERENCE.md:216 root-caused this exact symptom: the canonical env
fixes it.

## Evidence (all parent-verified 2026-12-07)
- ldd, bare shell: libamdhip64.so.6 -> /opt/rocm-6.4.4/lib; libhsa-runtime64.so.1 ->
  /opt/rocm/lib/libhsa-runtime64.so.1.21.0 (ROCm 7.15.0).
- ldd, canonical (LD_LIBRARY_PATH=/home/srcds/rocm-gfx906-xnack/lib:/opt/rocm-6.1.0/lib):
  both -> /opt/rocm-6.1.0/lib (hsa 1.13.60100).
- The 6.4.4 libamdhip bytes are identical to 6.1.0's (the explorer: byte-verified) - the
  discriminating library is the hsa-runtime.
- CTestTestfile.cmake: mmvq_multi_parity and dequant_wide_parity have NO ENVIRONMENT
  property (only _BACKTRACE_TRIPLES); the others carry only feature knobs
  (STRATA_MMVQ_WAVE=0, STRATA_KQ_SPLIT=1) - never the loader env.
- The window boots (2026-12-07 03:06-03:40) ran the build-906 engine bytes (pin copy,
  sha 31b40ec36e) through the launcher's canonical env: 3 boots + serving legs + exact-sha
  outputs - the device path is proven under the canonical env.
- The only historical green harness record (2026-10-19) was a different machine's CUDA
  build - the gfx906 HIP harness path has never been green on this box.

## Fix candidates (choose with the oracle)
F1. set_tests_properties(... ENVIRONMENT ...) on the kernel-launching GPU tests, with the
    paths derived at CONFIGURE time from the build's own variables (CMAKE_PREFIX_PATH /
    the HIP runtime dir the build linked against) - NOT hardcoded machine paths in the
    repo: the tests should run against the ROCm they were configured against. The env
    must carry: LD_LIBRARY_PATH (the build's ROCm lib dir; the gfx906 xnack tree is
    machine-specific and enters via the existing configure args, not the repo),
    HSA_OVERRIDE_GFX_VERSION=9.0.6 (only when the build targets gfx906 - gate on the
    existing STRATA_HIP_GFX906 variable), HIP_FORCE_P2P=1 (the reference doc's canonical
    tuple), and HIP_VISIBLE_DEVICES left unset is acceptable if enumeration is correct.
F2. BUILD_RPATH on the test targets instead of LD_LIBRARY_PATH in ENVIRONMENT (resolves
    the loader difference even for bare runs) + ENVIRONMENT for the HSA override vars
    (an RPATH cannot set them). RPATH on TEST TARGETS ONLY - the engine target, its fatbin
    and the prod env block stay byte-identical.
F3. A tools/ ctest wrapper exporting the canonical env and exec'ing the binary (no CMake
    test-registration change; adds an indirection layer).
F4. (guard, any candidate) a fail-fast ctest fixture that runs ldd on each kernel-
    launching test and refuses when any ROCm library resolves outside the build's prefix.
NOT a fix (measured or proven ineffective): a rebuild, an in-main ISA guard, any fatbin
or compiler-flag change.

## Validation (the fix lane's window, parent-owned; NOT before prod is free)
- The 3-arm confirm: bare -> FAIL expected; canonical -> PASS expected; then drop
  LD_LIBRARY_PATH, then drop HSA_OVERRIDE - whichever flips isolates the cause. Then the
  deferred P2a legs (iq_multi_parity --bench; ctest mmvq_multi_parity) in the same window,
  which were the original goal.
- CPU-side validation in the fixer lane: ldd-under-the-new-registration resolves inside
  the build's prefix; the fixture test fails fast on a doctored resolution.

## Constraints (hard)
- The fixer lane is SERIALIZED behind the anchor fixer on helper-ipc-diet (same write
  scope). Engine target bytes, the prod env block and the launcher stay untouched; only
  test registration / test-target properties change. The default path stays
  byte-identical (a test-only change; the engine build products must not change).
- Commit prefix [Engine] (or [Other] for harness files), incremental commits, parent
  pushes to fork, never the fixer. No boots, no GPU work in the fixer lane - the GPU
  window legs are parent-owned.
- Machine facts (this box, gfx906): builds link+run against the ROCm 6.1.0 userspace at
  /opt/rocm-6.1.0, never /opt/rocm (7.15); the xnack tree
  /home/srcds/rocm-gfx906-xnack/lib is machine-specific (a custom rocblas build) and
  enters via configure/env, not repo paths.

## Open note (not the cause, track separately)
59 native_gu_amd_kernel<TG=16,17> stubs have no matching code object (1143/1202 match).
