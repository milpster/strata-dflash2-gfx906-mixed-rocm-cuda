> SUPERSEDED 2026-12-03: this file's causal claim (profile override 9.0.0 -> gfx900 -> this error) is withdrawn;
> see guard-invalid-device-function-round2-2026-12-03.md for the corrected findings. Kept for the audit trail.
> Of this text, only §1 (instantiation audit), the §2 profile finding as a box hazard, and §3 guard hygiene survive.

guard 'invalid device function' on gfx906 — root cause and fix (2026-12-03, fixer lane, no GPU run)

VERDICT: not a kernel defect and not a missing instantiation. The guard was launched with a
wrong HSA ISA override inherited from the login profile, so the HIP runtime advertised gfx900
while every code object in the binary is gfx906; the loader registers no function for the agent
and the first kernel launch returns hipErrorInvalidDeviceFunction. The kernels are all present
and the bitwise contract is untouched.

1. THE BRIEF'S HYPOTHESIS IS FALSIFIED (proof, static)

   The gfx906 device image of the FAILING binary (build-cast-native-906-ab, sha256 9dd0109e...,
   the exact file the window ran) carries every template the guard launches:

     native_moe_gu_lds_kernel<T,LPR,RG>   T 18/21/22/23 x LPR 1/2 x RG 4/8   16/16 present
     native_moe_down_lds_kernel<T,LPR,RG> T 20/42      x LPR 1/2 x RG 4/8    8/8 present
     native_gu_lds_kernel<TG,1,true>      T 18/21/22/23                       4/4 present
     native_down_lds_kernel<TD>           T 20/42                            2/2 present

   Audit: bench/fault-va/out/castagna-ab-window-2026-12-03/audit_guard_instantiations.py run on
   the unbundled gfx906 image. Each has a FUNC symbol and a .kd descriptor. No kernel is compiled
   out by a define on the gfx906 path either: the guard's compile line carries STRATA_HIP_GFX906=1
   and STRATA_NATIVE_MOE_EXP=1, and the instantiation lists STRATA_NME_GU / STRATA_NME_D are the
   same in every build.

   The error is also NOT an arch-mismatch of the code objects: that reads differently on this box
   - 'no kernel image is available for execution on the device' (parity-guard-cuda-sm89.log).

2. THE CAUSE (environment, statically proven)

   /home/srcds/.profile:32   export HSA_OVERRIDE_GFX_VERSION=9.0.0     <- gfx900, not gfx906
   /home/srcds/.bashrc:154   #export HSA_OVERRIDE_GFX_VERSION=9.0.6    <- the correct value, commented out

   Every login shell - and so the opencode agent host and every shell a subagent or the parent
   spawns from it - inherits 9.0.0. Verified through /proc: the bash, the pty host and the bun
   process all carry HSA_OVERRIDE_GFX_VERSION=9.0.0. The Radeon VII's ISA is gfx906 = 9.0.6
   (machine facts). With 9.0.0 the runtime reports the agent as gfx900; hipModuleLoadData finds no
   gfx900 image in the fatbin, no DeviceFunc is registered, and the first launch fails with
   hipErrorInvalidDeviceFunction.

   Why the evidence looked contradictory, and is not:
   - the same binary sha 9dd0109e PASSED on 12-02 (journal/stage4-window-and-castagna-close-
     2026-12-02.md:9) and failed on 12-03 02:07 and 02:12: the binary did not change, the env did.
   - "env-independent": varying LD_LIBRARY_PATH does not change an inherited HSA override.
   - a from-scratch rebuild never helps (the same finding on this box: docs/work/
     MIXED_P2_REFERENCE.md:210-217, "Without the override every first kernel launch fails with
     invalid device function ... a from-scratch rebuild did not change it").
   - the log still prints "AMD Radeon VII": HSA_OVERRIDE_GFX_VERSION fakes the ISA, not the
     marketing name, so the log looked healthy.
   - the CUDA guard passes: no HIP, no override.
   - the serving arms were unaffected: every boot config's env block sets
     HSA_OVERRIDE_GFX_VERSION=9.0.6, and config env overwrites inherited env.

3. THE FIX (guard-only; no serving-path change; commits d9fd3c900b + 14b9b45db0 on helper-ipc-diet)

   native_moe_decode_parity now, before its first HIP call (hsa_init reads the variable there):
     - repairs HSA_OVERRIDE_GFX_VERSION to the arch the binary was built for and says so on stderr;
     - prints the runtime's gcnArchName next to the arch it carries;
     - exits 77 (ctest SKIP_RETURN_CODE) with both names if they still disagree, so an environment
       result can never again be read as a kernel result.
   CMake passes STRATA_GUARD_ARCH / STRATA_GUARD_ISA from CMAKE_HIP_ARCHITECTURES (gfx906 -> 9.0.6).

4. STATIC VALIDATION OF THE BUILT GUARD

   build-native-906-ab3/native_moe_decode_parity
     sha256 12e981872da0740f15cafb1eaa419ef8e9a3718fac2ccd19b5e167da0192b7a9  (sha16 12e981872da0740f)
   - configure: the ab3 line verbatim (-isystem /opt/rocm-6.1.0/include kept), guard target only
   - .hip_fatbin 0x5709f0, one bundle, hipv4-amdgcn-amd-amdhsa--gfx906
   - every launched template present (audit above, VERDICT "every launched template is in the
     gfx906 image")
   - compile line carries -DSTRATA_GUARD_ARCH="gfx906" -DSTRATA_GUARD_ISA="9.0.6"
   - ldd with the machine-facts env: libamdhip64.so.6 and libhsa-runtime64.so.1 both from
     /opt/rocm-6.1.0/lib, 0 not-found. (No hipblas symbol in the guard: it links strata_kernels
     only, so the ab3 hipblasGemmEx_v2 gate is not applicable here - it holds for the engine,
     sha256 28c31860... unchanged by this work.)
   - NOT RUN ON A GPU (fixer lane). Nothing touched :8009.

5. THE GPU RUN THE PARENT SHOULD DO

   bash bench/fault-va/out/castagna-ab-window-2026-12-03/run_parity_guard_gfx906.sh \
     /mnt/srcds/Strata-wt-helper-ipc/build-native-906-ab3 native_moe_decode_parity_fixed

   PASS = the 71 arm lines 'bitwise' + 'native_moe_decode_parity: PASS (every delta bitwise the
   release)' + exit 0. New lines in the log: 'dev 0 ISA gfx906, code objects gfx906'.

   Negative control that proves this diagnosis (deliberately run with the profile's bad value):

   HSA_OVERRIDE_GFX_VERSION=9.0.0 \
   LD_LIBRARY_PATH=/home/srcds/rocm-gfx906-xnack/lib:/opt/rocm-6.1.0/lib \
     /mnt/srcds/Strata-wt-helper-ipc/build-native-906-ab3/native_moe_decode_parity

   Expected: 'HSA_OVERRIDE_GFX_VERSION=9.0.0 is not this binary's ISA (9.0.6): setting it' on
   stderr, then 'dev 0 ISA gfx906', then the same PASS. The old binary in the same shell dies
   with 'native_expert_grouped/gu: invalid device function'.

6. OPERATOR ACTION (outside this lane)

   /home/srcds/.profile:32 sets HSA_OVERRIDE_GFX_VERSION=9.0.0 for every login shell on this box,
   which is wrong for a gfx906 card and will silently break any other HIP binary started from a
   login shell. Set it to 9.0.6 or remove the line (.bashrc:154 already carries the right value,
   commented out). Not changed here: it is the operator's file and affects the whole box.
