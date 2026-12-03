# gfx906 "invalid device function" — round 2: the exe's registration wiring is CLEAN (2026-12-03)

Supersedes guard-invalid-device-function-root-cause-2026-12-03.md (kept for the audit trail, banner added).
Fixer lane, static only, no GPU, nothing touched on :8009, no push.

## 0. verdict

The round-1 causal claim (profile override 9.0.0 -> runtime advertises gfx900 -> no image -> this error) is
WITHDRAWN. It was falsified on GPU by the parent's own run and it contradicts window-record §2.

The round-2 narrowing ("the fatbin is present and correct but never gets bound to the device: the root cause
lives in REGISTRATION/CONTAINER wiring") is **not supported by the statics**. Every registration-level check
that can be made from the file passes in the FAILING guard, and the device code object it carries is
**byte-identical** to the one the working engine serves in prod. What is left is the runtime binding step, and
that needs the GPU probes in §5 — no static probe can split it further.

What this round does establish, with evidence:

1. registration, container and descriptor wiring in the guard are clean and identical in kind to the working
   dequant_s2_parity (§2, §3);
2. the guard's gfx906 code object is byte-identical (sha256 b5f61aa074ee277c...) to engine blob[41] (§3);
3. the guard's env repair in main() is provably NOT "before the first HIP call" — the first HIP call is the
   registration ctor in .init_array, which is before main() (§4). Round 1 §3's placement claim was wrong.

## 1. scope of the static claims — pin the binary, it moved three times

The guard binary was rebuilt by someone else while this round ran. Claims below refer to the sha named.

| path | sha256 | size | mtime |
|---|---|---|---|
| build-native-906-ab3/native_moe_decode_parity | 418714e7c0f2e471... | 6315008 | 15:29:35 |
| same path, earlier this round | 57b0799613c39df0... | 6314720 | 15:20:39 |
| build-cast-native-906-ab/native_moe_decode_parity | bbb9ae6a8288768b... | 6314248 | 15:13 |
| build-native-906-ab2/native_moe_decode_parity | 560bd63d4c44b4d1... | 6314248 | 14:53 |
| run/castagna-ab-pin-20261203-fix1/rpcw-hip/strata (prod pin) | 28c318602f3461a5... | 50661056 | window pin |
| build-906/dequant_s2_parity | 3f1c73543c1bf334... | 29312 | 15:20:28 |
| build-906/gr_parity | 8039a7a4851ea427... | 15459392 | 15:20:28 |

- 12e98187 (round 1 §4) matches nothing on disk now: superseded. Dropped as the validated artifact.
- 57b07996 was seen twice, at 15:13:13 (oracle's reading) and at 15:20:39 (mine), same sha: that source state
  links reproducibly, so the 12e98187 -> 57b07996 difference is not explainable as link nondeterminism alone.
- 57b07996 -> 418714e7 is NOT link nondeterminism either: it is +288 bytes and the worktree carries 29
  uncommitted lines in src/kernels/native_moe_decode_parity.cpp (sticky-error drain, empty-visibility warning).
  Someone else is editing that file and rebuilding. The parent must pin the sha at run time; a report cannot.
- I did not touch that file and did not rebuild anything.

## 2. the three probes the oracle asked for, run

Script: bench/fault-va/out/castagna-ab-window-2026-12-03/audit_guard_registration.py
(keeps audit_guard_instantiations.py intact; full output in regprobe/audit-all-4.log).

It reads the names out of the disassembly of the registration regions, not out of a whole-file strings dump,
so .symtab/.dynstr cannot contaminate the set; it handles both ABIs (PIE lea and non-PIE mov imm32) and both
shapes clang emits (a separate __hip_register_globals, or the same code inlined into __hip_module_ctor).

| binary | fatbins | registration calls | image FUNC names | REG-ONLY | IMG-ONLY | handle==object | .kd violations | ctors in .init_array |
|---|---|---|---|---|---|---|---|---|
| guard 418714e7 | 1 | 514 | 514 | 0 | 0 | 514/514 | 0 of 1028 | 1/1 |
| dequant_s2_parity (works) | 1 | 1 | 1 | 0 | 0 | 1/1 | 0 of 2 | 1/1 |
| gr_parity (fails) | 8 | 1623 | 1624 | 0 | 1 | 1623/1623 | 0 of 3248 | 8/8 |
| engine 28c31860 (works) | 68 | 3365 | 3387 | 0 | 22 | 3365/3365 | 0 of 6774 | 68/68 |

(a) NAME STRINGS. Zero REG-ONLY everywhere: every name handed to __hipRegisterFunction exists as a FUNC in the
    code object. Zero IMG-ONLY in the guard: all 514 kernels in the image are registered. The first-launch
    symbol _ZN6strata7kernels20native_gu_lds_kernelILi22ELi1ELb1EEE... is registered AND in the image.
    The IMG-ONLY counts elsewhere (gr_parity 1, engine 22) are device code whose host stub that exe does not
    compile (CUDA-only tc kernels, static helpers). Nothing in those exes launches them; not a blocker, and it
    is why the script exits 1 on those two binaries.

(b) CONTAINER. Guard: .hip_fatbin at vaddr 0x212000, 5,704,176 B, one .hipFatBinSegment wrapper at 0x7df1e8
    with magic 0x48495046 (HIPF), version 1, data pointer 0x212000 == .hip_fatbin, and the blob's own bundle
    extent (4096 + 5,700,080) equals the section size exactly: no stale range, no truncation, no concatenation.
    The single registration ctor is _GLOBAL__sub_I_iq_kernels.cu (host statics only) followed by
    __hip_module_ctor at 0x7d49a0 -> __hipRegisterFatBinary(&__hip_fatbin_wrapper) -> __hip_register_globals
    -> 514 x __hipRegisterFunction, all unconditional, no early exit. 515 call sites in .text = 514 calls + the
    PLT label; there is no second, stray registration path (verified: only __hip_module_ctor calls
    __hipRegisterFatBinary, only __hip_register_globals calls __hipRegisterFunction).

(c) DESCRIPTORS. Every .kd in every image checked against gfx906 limits. Guard's native_gu_lds_kernel<22,1,true>:
    group_segment_fixed_size (LDS) 8192, private 0, kernarg 144, VGPR 116, entry byte offset 3201920.
    Maxima over the guard's 514 kernels: LDS 19712, kernarg 408, VGPR 232. Zero violations; nothing near 64 KiB.

(d) THE HANDLE THE RUNTIME KEYS ON. The registration passes rsi = &kernel_object and the kernel's own launch
    stub passes the same address to hipLaunchKernel (stub at 0x7d79c0 does
    lea 0x63e0(%rip),%rdi # 7dde58 <...native_gu_lds_kernelILi22ELi1ELb1...>). 514/514 registrations match the
    kernel object address in the guard; 1623/1623 in gr_parity; 3365/3365 in the engine. A registered/launched
    handle mismatch is excluded.

## 3. the strongest single fact: the code object is the one prod runs

Unbundled the gfx906 payload of every blob in every binary and hashed it.

| | blob | payload bytes | sha256 (16) |
|---|---|---|---|
| guard 418714e7 | the only one | 5,700,080 | b5f61aa074ee277c |
| engine 28c31860 | blob[41] | 5,700,080 | b5f61aa074ee277c |

Byte-identical, 514 kernels, same e_flags 0x52f, same .kd descriptors, same single-clFatbin shape (the engine
registers this same object as one of its 68). The engine's iq_kernels.cu registration function registers the
same 514 names (engine __hip_register_globals @0x2984140: 514). So the guard's device code, name set and
container are indistinguishable from a binary that serves on :8009.

Consequence: "what is compiled", "which names", "which container", "which descriptor" and "which handle" are
all excluded. If the guard still cannot launch, the difference is in the runtime's load/bind step in that
process, which is not visible in the file.

## 4. correction to round 1: the repair is NOT before the first HIP call

Round 1 §3 said the setenv at native_moe_decode_parity.cpp:284-296 precedes the first HIP call because
cudaGetDevice is at :299. That is true within main() and false for the process:

- .init_array = [__do_init, _GLOBAL__sub_I_iq_kernels.cu, __hip_module_ctor]. __hip_module_ctor is the only
  pre-main code that references the HIP runtime (verified by attribution of the two PLT calls), and it runs
  before main();
- in libamdhip64.so.6.1.60100, __hipRegisterFatBinary (0x2c60b0) is a trampoline: it calls a lazy singleton
  accessor (guard byte + __cxa_guard_acquire + pthread_once) and tail-jumps through a vtable slot at +0x18.
  So the runtime's platform object is constructed before main().

Therefore main()'s setenv cannot be relied on to precede hsa_init. Whether the singleton itself calls hsa_init
or only builds an empty state is inside the stripped library and I did not resolve it, so this is not a claimed
root cause — but the "repair before hsa_init" property round 1 asserted is unproven and must not be relied on.
If the ISA must be forced from inside the binary, it has to be a pre-main constructor with higher priority than
the registration ctor (or, simpler, the environment).

This also answers the oracle's §3 open item: the pre-main HIP entry point is shown, not asserted.

## 5. the GPU probes to hand the parent

Run procedure (the runner script already carries it as of its 15:23:20 mtime, so use it as is):

    bash bench/fault-va/out/castagna-ab-window-2026-12-03/run_parity_guard_gfx906.sh \
      /mnt/srcds/Strata-wt-helper-ipc/build-native-906-ab3 <log-name>

- SUPERSEDED (2026-12-03 evening, measured + oracle-reviewed): do NOT clear CUDA_VISIBLE_DEVICES - the
guard needs the engine's exact visibility CUDA_VISIBLE_DEVICES=0,1. Unset visibility enumerates the iGPU
as a third GPU agent and poisons fatbin registration ('Cannot find CO' -> 'invalid device function').
HIP_VISIBLE_DEVICES/ROCR_VISIBLE_DEVICES stay unset (mirror the engine; one source of truth).
The corrected run_parity_guard_gfx906.sh carries it.
- PASS = exit 0 AND the binary's own line "native_moe_decode_parity: PASS (every delta bitwise the release)".
  Not a bitwise-line count (the 71 figure belongs to the CUDA sm_86 log).
- exit 77 = SKIP, never pass.
- Record the sha of the binary actually run. .profile:32 is 9.0.6 now, so the repair line will be absent; its
  absence is not a failure signal and its presence proves nothing.

Cheapest first, in this order:

1. AMD_LOG_LEVEL=3 (env only, no code change) on the guard. Look for "Loading code object ... for agent
   gfx906". No load line for the blob = the module was never loaded; a load line plus a failed lookup = loaded
   but not bound. This alone splits §3's two remaining cases.
2. regprobe/hip_module_probe.cpp (new, standalone, no strata headers). Build recipe verified on this box
   today (links, NEEDED libamdhip64.so.6 from /opt/rocm-6.1.0/lib, nothing not-found):
       /opt/rocm-6.1.0/bin/hipcc --gcc-install-dir=/usr/lib/gcc/x86_64-linux-gnu/15 \
         --offload-arch=gfx906 -O2 -L/opt/rocm-6.1.0/lib -Wl,-rpath,/opt/rocm-6.1.0/lib \
         -o hip_module_probe hip_module_probe.cpp
   --gcc-install-dir is required because the default gcc-16 libstdc++ does not compile with clang 17's HIP
   wrapper; -L/opt/rocm-6.1.0/lib is required because the link otherwise takes /opt/rocm's libamdhip64.so.7.
   Run it on the guard's extracted .o and on dequant_s2_parity's extracted .o in the same shell. It does hipModuleLoadData + hipModuleGetFunction(<mangled name>) +
   hipFuncGetAttributes and prints each hipError_t. Success on both = the loader accepts the object and the
   defect is the exe's bind step; failure on the guard's only = the loader rejects the object.
3. hipFuncGetAttributes on the guard's own stub address, 3 lines inside main() after the pending-error drain:
       hipFuncAttributes a{}; hipError_t e = hipFuncGetAttributes(&a, (const void*) &k::native_gu_lds_kernel<22,1,true>);
       std::printf("attr: %s\n", hipGetErrorString(e));
   hipSuccess = the runtime bound the stub; hipErrorInvalidDeviceFunction = it never did. This is the cleanest
   split of "registered but not bound" from "bound and unusable" and needs no fatbin parsing.
4. Link-level experiment (last, most expensive): rebuild the guard with -fgpu-rdc / --hip-link. If the failure
   moves, the diagnosis is the merged single-.hip_fatbin registration and the fix belongs in the link.

## 6. corrections folded in (per the oracle)

| item | correction |
|---|---|
| .profile:32 | reads export HSA_OVERRIDE_GFX_VERSION=9.0.6 since mtime 15:12:21. Someone applied the operator action; I did not. Round 1's 9.0.0 citation is stale. Kept as a box hazard note, decoupled from the blocker. |
| guard sha | 12e98187 is gone from the box and is not the validated artifact. The audited guard is 418714e7 (15:29:35), built from a tree with 29 uncommitted lines; the window's falsification run used 57b07996. |
| "12-02 PASS was real, env differed" | DROPPED. It contradicts window-record §2 ("the 12-02 console-only PASS is NOT reproducible") and its mechanism is dead. What survives is only the message distinction: sm_89 "no kernel image is available for execution on the device" vs gfx906 "invalid device function" — two different failures. |
| "env-independent" rationalisation | DROPPED (round 1 §2). |
| §5 negative control as designed | DROPPED: it used the OLD binary under 9.0.0, which has no repair, so it proves nothing. |
| guard hygiene | KEPT: ISA print, 77 skip, SKIP_RETURN_CODE. Caveat: gfx_arch_is (include/strata/kernels/gfx_arch.hpp:16-20) compares the base name and ignores :xnack-/:sramecc+, so the skip does NOT catch a feature mismatch. |
| TU-scoped contrast | REPLACED. The failing set is not uniform (guard 1 fatbin/514 kernels, gr_parity 8/1623) and neither is the working set (dequant 1/1, engine 68/3365). Defensible statement: kernels whose device code comes from iq_kernels.cu fail to launch in the parity executables while the same byte-identical object launches in the engine, and a self-contained trivial kernel launches in a parity exe. |
| audit_guard_instantiations.py | KEPT with its limit stated: it greps readelf for hand-built mangled names, so it proves presence in the file, not registration with the runtime. It cannot falsify a registration-level defect. Note also that its "1028 FUNC" is 514 names counted twice (.dynsym + .symtab). |

## 7. what I could not settle statically

- Whether hip::PlatformState's constructor calls hsa_init (stripped library). So the guard's repair window is
  unknown, and the round-1 placement claim is withdrawn rather than inverted.
- Why the loader would reject a code object that loads in the engine. If probes 1-3 come back "loads and
  resolves", the answer is a process-state difference and the next step is a diff of AMD_LOG_LEVEL=3 between
  the guard and a working parity exe, not another file-level audit.
