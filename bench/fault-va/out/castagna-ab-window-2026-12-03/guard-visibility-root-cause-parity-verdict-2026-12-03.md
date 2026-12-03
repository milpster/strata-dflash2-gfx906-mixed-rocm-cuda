guard visibility root cause and parity verdict - 2026-12-03
=====================================================================

THE BLOCK 1 ROOT CAUSE (measured, on-GPU, this box)
---------------------------------------------------
The parity guards' 'invalid device function' failure is an ENV-VISIBILITY
trap, not a code defect. With CUDA_VISIBLE_DEVICES unset the process sees
3 HSA agents: 2x Radeon VII (gfx906:sramecc+:xnack-) and the Ryzen 9 5900HX
iGPU (true gfx900, re-labeled gfx906 by HSA_OVERRIDE_GFX_VERSION=9.0.6).
At fatbin registration the HIP runtime demands the feature-qualified ISA
'amdgcn-amd-amdhsa--gfx906:sramecc+:xnack-' (hip_fatbin.cpp:254 'Cannot find
CO in the bundle', :109 'Missing CO for these ISAs', hip_platform.cpp:703
'hipErrorNoBinaryForGpu'), refuses to bind the module, and every later
hipLaunchKernel returns hipErrorInvalidDeviceFunction. The exes' fatbin
bundles carry the bare 'amdgcn-amd-amdhsa--gfx906' target (strings on all
three binaries: guard, dequant, engine - identical shape, 68x in the engine).

The engine never hits it: prod/A0 env pins CUDA_VISIBLE_DEVICES=0,1, so the
engine process sees only the two Radeon VIIs and binds all 68 fatbins
(measured: TEST-AMDLOG boot, AMD_LOG_LEVEL=1, ZERO 'Cannot find CO' lines,
served 11 tokens at 44.3 tok/s, decode timing + expert cache live).

THE FIX: run parity guards with the engine's exact visibility
(CUDA_VISIBLE_DEVICES=0,1). Applied to run_parity_guard_gfx906.sh
(the committed 'unset both visibility vars' version was wrong).

Discriminators measured (prod down window, 2026-12-03 15:4x-16:0x)
-------------------------------------------------------------------
- guard + visibility unset + 6.1.0 libs: FAIL 'Cannot find CO' (guard-amd-log-level3.log)
- guard + visibility unset + default libs (ldconfig /opt/rocm-6.4.4/lib,
  soname 6.1.60100): FAIL identically (guard-default-lib.log) -> NOT a lib-version issue
- guard + HSA_OVERRIDE unset: FAIL identically (guard-no-override.log) -> NOT the override
- regprobe (hipModuleLoadData on the extracted CO): loads + resolves, no error
  (regprobe-guard.log) -> the code object itself is good
- dequant_s2_parity + visibility unset: SAME registration failure, and its
  hipLaunchKernel RETURNED hipErrorInvalidDeviceFunction with 10735816/12800000
  mismatched elements (dequant-amd-log-level3.log) -> the round-1 'TU-scoped:
  dequant launches' claim is FALSIFIED; no parity exe ever launched a kernel
  in the unset-visibility env. The 12-02 console PASS is consistent with a
  console that had visibility set (unconfirmed).
- guard + CUDA_VISIBLE_DEVICES=0,1: exit 0, PASS, zero 'Cannot find CO'
  (guard-vis01.log) -> THE discriminator

THE PARITY VERDICT (canonical, the corrected runner)
----------------------------------------------------
native_moe_decode_parity_canonical: exit 0, 71/71 arm-geometry lines
'bitwise', the binary's own line 'PASS (every delta bitwise the release)'.
The new LDS decode kernel is bitwise-clean on gfx906. The design contract
(iq_kernels.cu STRATA_NATIVE_MOE_EXP comment) HOLDS on gfx906, as it does on
CUDA sm_86 (parity-guard-cuda-sm86.log, 71/71).

Consequences
------------
1. The guard never showed a kernel defect. The window record's INVALID
   amendment premised a native_moe defect report; that premise is falsified.
2. The arms' temp-0 sha divergence (7/10 conformed lanes, 2026-12-03 window)
   is real and unexplained, but the KERNEL is exonerated. The cause lives
   elsewhere: expert sourcing / harness / arms env. New investigation needed.
   A1-A5 speed numbers stay untrusted until that reproducibility bug is found
   and fixed (operator rule 2026-12-03).
3. Round-3 fixer finding stands as a reporting defect only: every failing
   guard reports through cudaGetLastError (sticky) while the only guard that
   seemed to launch (dequant) checks return values - but its launches were
   silently failing anyway. Fixer commits 18a2755 + 05c7817 (reporting fix,
   in-run fatbin probe, drain hygiene). Root-cause commits d9fd3c900b +
   14b9b45db0 (round-1 ISA repair) are moot: the ISA story is falsified;
   the 77-skip/ISA-print hygiene may still be useful.
4. Operator actions: .profile:32 HSA_OVERRIDE is 9.0.6 since 2026-12-03
   15:12 (applied by someone - verify it was you); login shells can carry
   CUDA_VISIBLE_DEVICES='' (empty string, .bashrc:157 in some shells) which
   hides every device - a trap for any GPU probe; parity/guard runs must
   use the engine's exact visibility (CUDA_VISIBLE_DEVICES=0,1), never unset.

Confounds named: boot-state clean (stop-all verified 20s quiet before the
window); no game running; AMD_LOG_LEVEL itself does not change behavior
(level-1 and level-3 runs agree); the engine legs of the original window ran
with CUDA_VISIBLE_DEVICES=0,1 from A0.json env (so the arms' A/B legs were
never exposed to this trap - it only ever blocked the parity guard).
