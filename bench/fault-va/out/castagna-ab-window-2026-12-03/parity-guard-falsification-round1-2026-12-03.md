round-1 falsification probe notes
# round-1 falsification (measured by the parent, 2026-12-03 ~16:00, GPU free, prod down)
the fixer's round-1 root cause (.profile:32 HSA_OVERRIDE_GFX_VERSION=9.0.0) is FALSIFIED:
- the FIXED guard (build-native-906-ab3, sha 12e98187) with the CORRECT env (9.0.6, xnack+6.1.0 LD_LIBRARY_PATH,
  CUDA_VISIBLE_DEVICES unset) prints 'dev 0 ISA gfx906:sramecc+:xnack-, code objects gfx906' - both names agree -
  and the FIRST launch STILL fails: 'native_expert_grouped/gu: invalid device function' (native_moe_decode_parity_fixed.log).
- negative control: the OLD ab2 binary under the profile-bad 9.0.0 fails identically (parity-guard-negative-control.log).
- the original 02:07 failing runs already used explicit 9.0.6 on the command line (castagna-ab-preflight-checklist BLOCK 1),
  so the profile override never entered them.
- the failure is TU-SCOPED, not guard-scoped: gr_parity ('gr_read launch: invalid device function'),
  native_multi_parity (std::runtime_error 'invalid device function', exit 134), native_grouped_parity
  ('quantize_q8_1_rows: invalid device function') all die at their FIRST kernel; dequant_s2_parity's kernel
  LAUNCHES (ran to a content mismatch = a fixture issue, not a launch failure); the ENGINE (same
  libstrata_kernels.a, same build dir, sha 28c31860) launches these exact kernels in production (14 window legs).
- fatbin fingerprint: engine 68 __hip_fatbin sections / 136 gfx906 bundle strings; the guards 1 / 2.
- ENV TRAP (fold into the guard startup checks): this login shell carries CUDA_VISIBLE_DEVICES='' (EMPTY STRING,
  not unset) - it hides every device ('no ROCm-capable device is detected'); all runs above had it unset explicitly.
the .profile 9.0.0 stays a REAL operator-level defect (any login-shell HIP binary breaks under it) - just not THIS blocker.
salvage from round 1: the instantiation audit (all 24+6 templates in the image) stands; the ISA-repair/77-skip guard
hygiene stands; the 12-02-PASS-was-real claim FALLS (its env story is gone).
