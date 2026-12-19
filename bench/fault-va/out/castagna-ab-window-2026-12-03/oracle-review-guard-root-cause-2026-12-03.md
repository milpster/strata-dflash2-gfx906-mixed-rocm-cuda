# Oracle review — the gfx906 "invalid device function" root cause (2026-12-03)

Review of bench/fault-va/out/castagna-ab-window-2026-12-03/guard-invalid-device-function-root-cause-2026-12-03.md
against commits d9fd3c900b + 14b9b45db0 (helper-ipc-diet, /mnt/srcds/Strata-wt-helper-ipc), static only, no GPU,
nothing touched on :8009.

VERDICT: **REJECTED-with-salvage-list**. The causal claim is falsified on-GPU by the parent's own run. The
instantiation audit, the profile finding (as a box hazard) and the guard hygiene survive; the story built on them
does not.

## 1. What the GPU run settles (the report's thesis is dead)

| observation | source | consequence |
|---|---|---|
| fixed guard prints "dev 0 ISA gfx906:sramecc+:xnack-, code objects gfx906" and the FIRST launch still returns "native_expert_grouped/gu: invalid device function" | parity-window dir native_moe_decode_parity_fixed.log (15:13:17, 260 B) | runtime and code objects AGREE on gfx906; the override theory is refuted |
| the repair line is ABSENT from that log | same file | consistent: the env was already 9.0.6, the repair was a no-op |
| the report's §5 negative control expects the NEW binary under 9.0.0 to print the repair line and PASS; what was actually run was the OLD binary under 9.0.0 | report:87-92 vs parity-guard-negative-control.log | the control as designed proves nothing: the old binary has no repair, so it fails under any env |

The report's sentence "the first launch fails ... because hipModuleLoadData finds no gfx900 image" (report:6-11) is
contradicted by the guard's own new line: the runtime reports gfx906 and the launch still fails.

## 2. (a) The profile claim — factually right when written, not the cause

- /home/srcds/.profile:32 read `export HSA_OVERRIDE_GFX_VERSION=9.0.0` at my first read this session. It now reads
  `export HSA_OVERRIDE_GFX_VERSION=9.0.6`; .profile mtime 15:12:21, i.e. changed AFTER the report was written
  (15:11:14) and before the falsification run (15:13:17). The report's §6 operator action was applied; its citation
  is now stale.
- /home/srcds/.bashrc:154 is `#export HSA_OVERRIDE_GFX_VERSION=9.0.6`, commented out — as the report says.
- "every login shell inherits it": .profile is read by login shells, so the *mechanism* is plausible for interactive
  login shells. The report's /proc evidence is not archived and cannot be re-checked; the opencode host's shells
  are not login shells, so the inheritance chain the report asserts (report:33-36) is unproven.
- Decisive: the 02:07/02:12 runs are attested by the parent as having used explicit 9.0.6, and the fixed guard with a
  verified gfx906 agent still fails. Whether the 02:07 env was 9.0.0 is moot — see §1.
- Note: run_parity_guard_gfx906.sh cannot corroborate the 02:07 env; its mtime is 14:54:53, twelve hours after those
  runs.

## 3. (b) The repair mechanism — sound, but it is hygiene, not a fix

- Placement is correct. The setenv sits at src/kernels/native_moe_decode_parity.cpp:284-296; the first HIP call is
  `cudaGetDevice` at :299, and nothing between main() (:281) and the setenv touches HIP. So the repair precedes
  hsa_init as intended.
- Residual risk, unproven: 16 hip relocations live in the binary's init path. The fatbin registration ctors do not read
  HSA_OVERRIDE_GFX_VERSION, but "no static initializer reaches the runtime before main" is asserted, not shown. A
  one-line probe (print the agent in a ctor) would settle it. Not a blocker.
- exit 77 + SKIP_RETURN_CODE preserves skip-vs-pass correctly: CMakeLists.txt:2008 sets SKIP_RETURN_CODE 77 only
  under STRATA_NATIVE_MOE_EXP, and ctest maps 77 to Skipped, not Passed. Two caveats:
  (i) the guard is normally run by run_parity_guard_gfx906.sh, which reads `exit=$RC` and does not know 77 — the
  parent must treat 77 as SKIP, never as pass;
  (ii) the arch check uses gfx_arch_is (include/strata/kernels/gfx_arch.hpp:16-20), which compares the base name and
  ignores features. A genuine xnack/sramecc mismatch is NOT caught by the skip; it proceeds and fails as before.
- Nothing in the diff addresses the actual blocker. The guard now fails later and louder, not less.

## 4. (c) The falsification audit — SURVIVES, reproduced independently

I re-ran audit_guard_instantiations.py (window dir, 15:11:14) on both binaries, unbundled with
clang-offload-bundler from /opt/rocm-6.1.0/llvm/bin:

| probe | old ab (9dd0109e) | new ab3 (guard) |
|---|---|---|
| .hip_fatbin | 5,704,176 B, ONE bundle, one target hipv4-...-gfx906 | identical fatbin sha eb2002d3 (device code unchanged by the fix) |
| audit verdict | 40/40 launched templates present | 40/40 |
| FUNC / unique kernels | 1028 / 514 | 1028 / 514 |
| e_flags | 0x52f: gfx906, xnack any, sramecc any | identical |
| host stubs vs device names | 40 host-defined stubs, 40 device kernels, prefix-normalised match | same |

So "every launched instantiation is in the gfx906 image" holds, and it is still worth keeping.
Its LIMIT must be stated in the report: the script greps `readelf -sW` for hand-built mangled names. It proves
**presence in the file**, not registration with the runtime. It cannot falsify a registration-level defect, and the
report used it as if it could.

Two further static exclusions I can add:
- name mismatch is excluded: the first-launch symbol
  native_gu_lds_kernel<22,1,true> is in the image AND its __device_stub__ is defined in the exe;
- "registered for the wrong variant" is excluded at code-object level: e_flags and the amdhsa target string are
  byte-identical between the failing guard/gr_parity and the working dequant_s2_parity.

## 5. (d) The "12-02 PASS was real" claim — FALLS, and contradicts the record

- journal/stage4-window-and-castagna-close-2026-12-02.md:9 does say "gfx906 PASS, bitwise, exit 0", and in the same
  breath "the parent console holds the output — no on-disk artifact". A PASS was seen; it cannot be re-examined.
- window-record-2026-12-03.md §2 says: "the 12-02 console-only PASS is NOT reproducible (record material, still
  open)". The report (report:38-40) reverses that to "the PASS was real, the env differed" with no new evidence, and
  the env mechanism it names is now dead (§1). That is a direct contradiction with the window record and must not
  stand.
- The logical error is worth naming: "a bad override also produces this message" does not imply "the bad override was
  present". The report treated a sufficient condition as the actual one.
- The surviving part of that argument is the message distinction, and it is real: parity-guard-cuda-sm89.log says
  "no kernel image is available for execution on the device", parity-guard-gfx906*.log says "invalid device function".
  Two different failures; keep that observation, drop the conclusion drawn from it.

## 6. (e) Scope — CLEAN, with one provenance defect

- `git diff --stat d9fd3c900b~1..14b9b45db0` = CMakeLists.txt + src/kernels/native_moe_decode_parity.cpp, 70+/1-.
  Worktree clean for both paths. No serving-path change.
- Engine build-native-906-ab3/strata sha256 28c318602f3461a583a5aeaa1acbd01aa78d230742720743ff0dc842ef079db4 = the
  window record's engine sha. Untouched.
- PROVENANCE DEFECT: the report's guard sha 12e981872da0740f... (report:65) matches no binary on the box. On disk now:
  build-native-906-ab3/native_moe_decode_parity = 57b0799613c39df0... (15:13:13) and build-cast-native-906-ab/
  native_moe_decode_parity = bbb9ae6a8288768b... (15:13:30). The falsification run used 57b07996. Same source, so the
  difference is link nondeterminism — but a report that certifies a sha must certify the sha that ran.

## 7. The new TU-scoped evidence chain — directionally useful, NOT sound as stated

Confirmed statics (build-native-906-ab3 and build-906):

| binary | fatbins registered | registerFunction calls | kernels in the image | outcome |
|---|---|---|---|---|
| native_moe_decode_parity (guard) | 1 | 514 | 514 unique | fails at first launch |
| gr_parity | 8 | 1623 | 10 | fails |
| dequant_s2_parity | 1 | 1 | 1 | works |
| strata (engine) | 68 | 3365 | 4 in the first bundle | works in prod |

Why the stated contrast does not hold as "TU-scoped":
- the failing set is not uniform (guard 1 fatbin, gr 8) and the working set is not uniform either (dequant 1,
  engine 68). Container shape alone does not separate them;
- "the engine uses the same libstrata_kernels.a" is true but not like-for-like: the engine registers 68 separate
  clFatbins, and its first bundle carries only 4 kernels, while the guard registers one clFatbin holding all 514;
- dequant_s2_parity proves the runtime/agent/ISA path is healthy — that is its real value. It does not prove
  LDS-heavy kernels work: it is a 2-FUNC, 8520-byte trivial image.
- The honest statement the parent can defend: kernels whose device code comes from iq_kernels.cu fail to launch in
  the parity executables, while the same code object launches in the engine and a self-contained trivial kernel
  launches in a parity exe. That is a registration/container asymmetry, not "TU-scoped" in general.

## 8. The exact static probe to run next (discriminating registration from variant)

1. Registered-name vs image-name diff, done properly: pull the mangled strings passed to __hipRegisterFunction from
   .rodata (not whole-file `strings`, which also picks up .symtab), and diff them against the code object's FUNC
   names. A registered name with no device counterpart is the "present but never registered" signature.
2. Disassemble the _GLOBAL__sub_I_* ctor that calls __hipRegisterFatBinary and check the pointer/size it passes equals
   the .hip_fatbin section range (readelf -SW vs the lea immediate). A stale/wrong range is the classic
   concatenated-fatbin bug and would make later bundles invisible.
3. Descriptor check on the first failing kernel: read the 64-byte .kd descriptor at the symbol's st_value
   (native_gu_lds_kernel<22,1,true>): group_segment_fixed_size (LDS) against gfx906's 64 KiB, kernarg_segment_size,
   and diff against the same kernel's descriptor in a binary that works.
4. `roc-obj-ls` on the guard vs the engine: 1 clFatbin/514 kernels vs 68 clFatbins — confirm the toolchain's own view
   matches the section layout.

## 9. GPU discriminators for round 2 (cheapest first)

1. `hipFuncGetAttributes(&attr, (const void*)&native_gu_lds_kernel<22,1,true>)` in the failing exe. hipSuccess = the
   stub is bound; hipErrorInvalidDeviceFunction = the runtime never bound it. This is the single cleanest split of
   "fatbin present but never registered" from "code object unusable".
2. `AMD_LOG_LEVEL=3` (HSA) on the same run: "Loading code object ... for agent gfx906" per object. No load line = never
   registered; load line + lookup failure = registered but not bound.
3. `hipModuleLoad(<extracted gfx906 .o>) + hipModuleGetFunction(<exact mangled name>)`: success proves the code object
   and name are good, so the defect is in the exe's registration path, not the fatbin content.
4. Run 1-3 on dequant_s2_parity as the control, same shell, same env.
5. Link-level experiment: build the guard with a device link (--hip-link / -fgpu-rdc) and see whether the failure moves.
   If it does, the diagnosis is the merged .hip_fatbin registration, and the fix belongs in the link, not the guard.

## 10. Corrections the parent must make to the GPU validation procedure

- `env -u CUDA_VISIBLE_DEVICES` (and -u HIP_VISIBLE_DEVICES). /home/srcds/.bashrc:157 is
  `export CUDA_VISIBLE_DEVICES=""`; run_parity_guard_gfx906.sh (14:54:53) does not clear it. The empty value is a
  device-visibility trap, not the cause of this message, but it must not be in the run.
- .profile:32 is now 9.0.6, so the guard's repair line will be absent from a correct run. Do not use "the repair line
  is missing" as a failure signal, and do not use its presence as proof of anything either.
- Drop the "71 bitwise lines" PASS criterion copied from the CUDA log (parity-guard-cuda-sm86.log has 71). Require
  exit 0 + "native_moe_decode_parity: PASS (every delta bitwise the release)" + a bitwise count equal to the arm count
  this binary prints. Treat 77 as SKIP.
- Record the sha of the binary actually run (12e98187 is stale).

## Salvage list

KEEP
1. audit_guard_instantiations.py and its finding (40/40 present) — reproduced; state its presence-not-registration limit.
2. The .profile 9.0.0 finding as a box-level hazard — real, and already remediated at 15:12:21. Keep as an operator note,
   decoupled from BLOCK 1.
3. The guard hygiene: ISA print, 77 skip, SKIP_RETURN_CODE. Harmless, keeps environment results out of kernel results.
4. The sm_89 vs registration message distinction — verified against both logs.

DROP
1. The causal claim (profile override -> no gfx900 image -> this failure).
2. "The 12-02 PASS was real because the env differed" — contradicts window-record §2 and has no mechanism left.
3. The "env-independent" rationalisation (report:41-42): it explains away a counter-observation instead of testing it.
4. The §5 negative control as designed.
5. The guard sha 12e98187 as the validated artifact.
