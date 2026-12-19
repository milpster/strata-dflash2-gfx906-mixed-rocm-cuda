guard visibility root cause and parity verdict - 2026-12-03
(corrected per the oracle review, oracle-review-guard-visibility-root-cause-2026-12-03.md)
=====================================================================

THE BLOCK 1 ROOT CAUSE (measured, on-GPU, this box; oracle-ACCEPTED)
--------------------------------------------------------------------
The parity guards' 'invalid device function' failure is an ENV-VISIBILITY
trap, not a code defect. With CUDA_VISIBLE_DEVICES unset the runtime
enumerates 3 GPU agents: 2x Radeon VII (HIP devices 0,1) plus the Ryzen
9 5900HX iGPU (true gfx900, re-labeled gfx906 by HSA_OVERRIDE_GFX_VERSION,
HIP device 2). With the third agent present, fatbin registration is
poisoned: hip_fatbin.cpp:254 'Cannot find CO in the bundle ... for ISA:
amdgcn-amd-amdhsa--gfx906:sramecc+:xnack-', :109/:112 'Missing CO for
these ISAs', hip_platform.cpp:703 'init: Returned hipErrorNoBinaryForGpu' -
the module never binds and every later hipLaunchKernel returns
hipErrorInvalidDeviceFunction.

THE PROVEN FACT is the correlation: third agent present -> registration
poisoned; CUDA_VISIBLE_DEVICES=0,1 (the engine's exact visibility, A0.json)
-> clean binding + PASS. WHY the third agent breaks the bare-'gfx906'
bundle match is UNPROVEN (the single missing-ISA entry equals dev 0's own
feature string, and dev 0 matches the same bare bundle) - the exact
ISA-matching mechanism stays open; see the oracle review section 1b.
The engine never hit it: prod's env pins CUDA_VISIBLE_DEVICES=0,1.

THE FIX: run parity guards with the engine's exact visibility
(CUDA_VISIBLE_DEVICES=0,1). Applied to run_parity_guard_gfx906.sh
(the committed 'unset both visibility vars' version was wrong).

Discriminators measured (prod down window, 2026-12-03 15:4x-16:0x)
-------------------------------------------------------------------
- guard + visibility unset + 6.1.0 libs: FAIL 'Cannot find CO' (guard-amd-log-level3.log)
- guard + visibility unset + default libs (ldconfig /opt/rocm-6.4.4/lib,
  soname 6.1.60100): FAIL identically (guard-default-lib.log) -> NOT a lib-version issue
- guard + HSA_OVERRIDE unset: FAIL identically (guard-no-override.log) -> NOT the override alone
- regprobe (hipModuleLoadData on the extracted CO): loads + resolves, no error
  (regprobe-guard.log) -> the code object itself is good
- dequant_s2_parity + visibility unset: the SAME registration failure, and
  its hipLaunchKernel RETURNED hipErrorInvalidDeviceFunction (the return was
  IGNORED by the code - dequant does NOT check it; the round-3 'dequant
  checks return values' claim is FALSE) with 10735816/12800000 mismatched
  elements (dequant-amd-log-level3.log). The round-1 'TU-scoped: dequant
  launches' claim is FALSIFIED: no parity exe ever launched a kernel in
  the unset-visibility env. The 12-02 console PASS is consistent with a
  console that had visibility set (unconfirmed hypothesis, not resurrected).
- guard + CUDA_VISIBLE_DEVICES=0,1: exit 0, PASS, zero 'Cannot find CO'
  (guard-vis01.log) -> THE discriminator
- the working engine under AMD_LOG_LEVEL=1 (the TEST-AMDLOG boot, the
  arms pin 28c31860, the A0 env incl. visibility 0,1): ZERO 'Cannot find CO',
  served 11 tokens at 44.3 tok/s, decode timing live.

THE PARITY VERDICT (canonical, the corrected runner) - ONE RUN
--------------------------------------------------------------
native_moe_decode_parity_canonical: exit 0, 70/70 arm-geometry lines
'bitwise' (the 71st grep hit of 'grep -ac bitwise' is the PASS line itself
- the earlier '71/71' was that grep artifact), the binary's own line
'PASS (every delta bitwise the release)', guard binary sha256
4c448747405a0d9e49204b1d50c959d55f9fd471456d0ad6351061182f7bf65b.
The design contract (iq_kernels.cu STRATA_NATIVE_MOE_EXP comment) HOLDS
in this one run, over the guard's synthetic geometries, as it does on
CUDA sm_86 (parity-guard-cuda-sm86.log, 70 arm lines bitwise + PASS).

SCOPE (per the oracle): a single PASS run over 7 synthetic geometries
does NOT clear nondeterminism. The window's own leg artifacts show the
arms' sha divergence is a GENERATED-TOKEN-COUNT divergence on the SAME
config (see the record section 4 legs table): all 14 legs ran the same
binary (28c31860), args, cache (4190 slots) and helper eligibility
(13873/10703); A0 is byte-stable across both boots (dfbc, 799 tokens);
the knob arms flip output boot-to-boot, and the 3/10 sha matches are
exactly the legs that generated A0's 799 tokens. Same config, different
output, only on the knob path -> nondeterminism in the new-kernel path
is NOT excluded. THE DEFECT REPORT AGAINST native_moe ON gfx906 STAYS
OPEN; repeated guard runs are required (the runner is ready).

Consequences
------------
1. The guard's BLOCK-1 failure was an env-visibility trap, scoped to the
   runs with visibility unset. No code defect was ever shown by the guard.
2. The parity PASS does NOT exonerate the kernel for the arms' divergence.
   The INVALID verdict on A1-A5 speed data STANDS, and the record's
   defect-report premise STANDS (an earlier draft's 'premise falsified' /
   'kernel exonerated' is withdrawn, per the oracle). Repeated-run evidence
   is the next step; the divergence is a generated-token-count divergence.
3. Round-3 fixer finding: the failing guards report through
   cudaGetLastError (sticky) - real, but secondary: dequant, which seemed
   to launch, IGNORES the launch return; its failures were silent. The
   reporting fix (drain hygiene, in-run fatbin probe, commits 18a2755 +
   05c7817) is good instrumentation; the root-1 ISA-repair commits
   (d9fd3c900b + 14b9b45db0) are moot.
4. Operator actions: .profile:32 HSA_OVERRIDE is 9.0.6 since 2026-12-03
   15:12 (applied by someone - verify it was you); login shells can carry
   CUDA_VISIBLE_DEVICES='' (empty string, .bashrc:157 in some shells)
   which hides every device - a trap for any GPU probe; parity/guard runs
   must use the engine's exact visibility (CUDA_VISIBLE_DEVICES=0,1),
   never unset.

Confounds named: boot-state clean (stop-all verified 20s quiet before the
window); no game running; AMD_LOG_LEVEL itself does not change behavior
(level-1 and level-3 runs agree); the engine legs of the original window ran
with CUDA_VISIBLE_DEVICES=0,1 from A0.json env (so the arms' A/B legs were
never exposed to this trap - it only ever blocked the parity guard).
MEASURED (the repeat window, 2026-12-03 evening, parity-guard-agents2-proof.log):
AMD_LOG_LEVEL=3 under visibility 0,1 prints 'Enumerated GPU agents = 2'
(rocdevice.cpp:528) — the 2-agent count is no longer inferred. The same
window ran 5 more canonical guard runs: ALL PASS (70/70 each; 6 clean runs
total counting the proof run) — the race was NOT caught on the synthetic
geometries; the arms' token-count divergence stays the open defect report.
