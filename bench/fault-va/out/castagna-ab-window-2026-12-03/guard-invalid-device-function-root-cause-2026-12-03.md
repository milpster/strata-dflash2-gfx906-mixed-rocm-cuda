# gfx906 "invalid device function" — fixer round 2: what the statics still prove, and the one asymmetry that fits

Companion to guard-invalid-device-function-round2-2026-12-03.md (the registration/container audit, 15:38).
That file carries the registration proof; this one carries what it does not: the reporting asymmetry that
separates the working guard from the failing ones, the guard's exact failure point, the one resource outlier,
and the instrumentation now in the binary.

## 0. round 1 is WITHDRAWN (falsified on GPU, measured)

Claimed: .profile HSA_OVERRIDE_GFX_VERSION=9.0.0 -> runtime advertises gfx900 -> no function registered ->
hipErrorInvalidDeviceFunction.
Measured (native_moe_decode_parity_fixed.log): "dev 0 ISA gfx906:sramecc+:xnack-, code objects gfx906" and the
first launch still fails. The 02:07/02:12 runs also carried an explicit 9.0.6. Not this blocker.

WITHDRAWN TOO (2026-12-03 evening, measured): the 'dequant LAUNCHES' row in section 1 below - dequant's
launch silently FAILED (the same 'Cannot find CO' registration failure; hipLaunchKernel returned
hipErrorInvalidDeviceFunction and the return is IGNORED by the code; 10,735,816/12,800,000 mismatched
elements). No parity exe ever launched a kernel in the unset-visibility env; round 1's TU-scoping is
void. The real cause: the visibility trap (guard-visibility-root-cause-parity-verdict-2026-12-03.md,
oracle-reviewed ACCEPTED): unset CUDA_VISIBLE_DEVICES enumerates the iGPU as a third GPU agent and
poisons fatbin registration. The fix: CUDA_VISIBLE_DEVICES=0,1 (the engine's exact visibility).

KEPT as a separate operator-level hazard: a HIP binary started from a login shell that exports 9.0.0 for a
gfx906 card does fail this way (this box's own record, docs/work/MIXED_P2_REFERENCE.md:210-217). .profile:32
reads 9.0.6 since 15:12:21. The guard's ISA print and 77-skip stay as hygiene, not as a fix.

## 1. the one asymmetry that does separate the sets (new, exact, static)

hipGetLastError call sites per parity binary (objdump -d | grep hipGetLastError@plt):

| binary | hipGetLastError sites | outcome on gfx906 |
|---|---|---|
| dequant_s2_parity | 0 | FALSIFIED (see the section-0 banner): the launch silently failed - the return ignored, 10.7M/12.8M mismatched |
| native_grouped_parity | 20 | dies at its first kernel |
| gr_parity | 120 | dies at its first kernel |
| native_multi_parity | 13 | dies at its first kernel |
| native_moe_decode_parity (guard) | 26 | dies at its first kernel |

The only guard that launches is the only one that never reads HIP's sticky last-error slot: it calls
check(hipError_t, const char*) on the RETURN of each call
(_ZN12_GLOBAL__N_1L5checkE10hipError_tPKc). Every failing guard reports through check(const char*)
(iq_kernels.cu:40), which reads cudaGetLastError() - the thread's sticky slot, not this launch's status - and
the kernels' registration runs in a static initializer before main(). Such a guard cannot tell "this launch
failed" from "something earlier in this process left an error behind".

That is a structural reason the two sets behave differently, and it is now instrumented rather than argued.

## 2. the guard's exact failure point

The printed label is "native_expert_grouped/gu" = the TRAILING check at iq_kernels.cu:6750, not the per-branch
checks at 6664 (".../gu fused") or 6706 (".../gu native-moe"). So the error was read after the whole gate/up
path completed, from the sticky slot; the launch that filled it is not identified by the label. Any statement
of the form "the release native_gu_lds_kernel<22,1,true> launch failed" is therefore an inference, not a
reading - the log does not say which launch, or that any launch failed.

## 3. one resource outlier in 514 kernels — recorded, NOT a cause

Every amdhsa metadata block of the guard's gfx906 image against gfx906 limits (kd_limits.py, this dir):

| field | max over 514 kernels | gfx906 limit | verdict |
|---|---|---|---|
| group_segment_fixed_size (LDS) | 19712 (expdec_gu_kernel<22,2,4>) | 65536 | ok |
| kernarg_segment_size | 408 | 16384 | ok |
| private_segment_fixed_size | 416 | - | ok |
| vgpr_count | 231 | 256 | ok |
| wavefront_size | 64 | 64 | ok |
| sgpr_count | 106 | 102 with XNACK on, 106 with it off | 2 kernels at 106 |

The two at 106 are native_gu_swiglu_kernel<22,true> and <22,false>; every other kernel is at or below 102.
gfx9 frees the XNACK mask registers s104/s105 when XNACK is off, which is why a compiler may allocate 106 for
an xnack-off target - and this agent reports xnack-. So these two are legal here and are NOT the cause.

Recorded for two reasons: they are the only kernels in the image that would be unlaunchable on an xnack+ agent
(the oracle's gfx_arch_is note: the 77-skip compares base names and would not catch that), and a reader who
greps the metadata will find them and wonder.

## 4. the 12-02 PASS

Not explained. Every cause this round can exclude (device code, names, container, descriptors, handles, arch,
e_flags, link shape, ctor reachability) was identical on 12-02, so none of them can explain a PASS then and a
FAIL now; the ISA explanation that used to cover it is falsified. The record stays as window-record §2 has it:
a console PASS that is NOT reproducible and cannot be re-examined. Do not let it carry weight either way.

## 5. what the guard now does (commits 18a2755, 05c7817 — guard only, no serving path)

- fatbin probe before the arms: launches quantize_q8_1_rows (same TU, same fatbin, no LDS, no template, and
  the exact kernel native_grouped_parity dies on) and prints either
    "PROBE quantize_q8_1_rows (same TU, same fatbin) launched"
  or
    "PROBE ... FAILED: <err>  -> the fatbin is not bound in this process: no arm result below is a kernel result."
- sticky-error drain before the arms and before every launch: a pending error is printed and cleared, so an
  arm verdict can only be about that arm's launch.
- empty device-visibility variables reported by name (CUDA_VISIBLE_DEVICES="" hides every device).
- correction to round 1, folded into the source: the ISA repair is before main()'s first HIP call but NOT
  before the process's first one - .init_array runs __hip_module_ctor, i.e. __hipRegisterFatBinary, before
  main(), and that already reaches the runtime's platform object. The environment is the reliable way to set
  the variable; the in-binary repair is a safety net for the log.

## 6. the GPU run (one command, then stop or continue)

Env, for every leg (CORRECTED 2026-12-03 evening, oracle-reviewed - the prescription below this line in
the original text prescribed UNSET visibility, which POISONS fatbin registration via the third agent):
CUDA_VISIBLE_DEVICES=0,1 (the engine's exact visibility, never unset; see the visibility root-cause report),
HIP_VISIBLE_DEVICES/ROCR_VISIBLE_DEVICES unset, LD_LIBRARY_PATH=/home/srcds/rocm-gfx906-xnack/lib:/opt/rocm-6.1.0/lib,
HSA_OVERRIDE_GFX_VERSION=9.0.6.

    bash bench/fault-va/out/castagna-ab-window-2026-12-03/run_parity_guard_gfx906.sh \
      /mnt/srcds/Strata-wt-helper-ipc/build-native-906-ab3 native_moe_decode_parity_probe

Read it as:
  "PROBE ... launched" + no NOTE + PASS   -> bound and correct; BLOCK 1 closes.
  "PROBE ... launched" + PASS still absent -> the module binds; the remaining failure is per-kernel, and the
                                            arm that fails names it.
  "PROBE ... FAILED"                      -> the whole fatbin is unbound in this process; no arm verdict is a
                                            kernel result, and the next step is AMD_LOG_LEVEL=3 on this same
                                            command (loader's own "Loading code object ... for agent gfx906").
  "NOTE - ... was pending"                -> the error was not from the launch; section 1 applies and the arms
                                            that follow are the real measurement.
  exit 77                                 -> SKIP, never a pass.

PASS criterion: exit 0 AND the binary's own "PASS (every delta bitwise the release)". Not a bitwise-line count
(the 71 figure belongs to the CUDA sm_86 log).

## 7. provenance

The guard at build-native-906-ab3/ is being rebuilt by others while this work runs; four distinct sha256
appeared today for the same source (12e98187, 57b07996, f2fc24bd, 4236afea, 4c448747). Two consecutive clean
relinks from my object are identical (4c448747 twice), so the link is deterministic for a given object - the
differences are different builds. sha256 the file actually run; round 1 certified a sha that no longer existed.

Also: build-native-906-ab3/strata is dfbd9f11... (mtime 15:20:38), not the window record's 28c31860... That
relink was not produced by this lane (my builds requested only native_moe_decode_parity). Re-sha the engine
before any A/B leg that cites it.

Commits, helper-ipc-diet, not pushed: d9fd3c900b, 14b9b45db0, 18a2755, 05c7817.
