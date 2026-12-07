# P2b fix brief - the HIP port of the MMVQ-IL family (2026-12-07; evidence pack parent-verified; GATED on P2a's numbers)

## The item (the operator's ORDER-2 P2b)
Un-guard the MMVQ-IL (interleaved) family for HIP so gfx906 can run it, behind a STRATA
gate default OFF. CUDA + HIP build obligation. GATE: fires ONLY if P2a's window numbers
justify it (see "The dependency chain").

## The verified surface (parent-checked on-disk; path correction: the file is
src/kernels/cuda/native_mmvq.cu - the pack's src/prefill/ prefix is citation drift, the
line numbers verify against the real path)
- THREE guards, not one (journal :3155's framing was incomplete): :656 the PF helper
  family; :1632 the device kernels + traits; :3666 the host API + tables. Un-guarding
  :3666 alone yields declarations with NO kernels.
- kIlArch (:3887): 9 entries (60/61/75/70/80/86/89/90? NO - no 90), declared INSIDE the
  guard -> adding {90,...} is dead text (the journal's mechanism, verified twice).
- The decision seam: native_mmvq_il_supported (:4043) - NOT the :4075-4088 stub block
  (that is the HIP stubs, incl. the "native_quantize_q8_1_il is CUDA only" throw at
  :4077).
- EXACTLY ONE real port hazard: the ld.global.nc PTX family (:676-682 - ldg_nc_u16/s8/
  u8/s32/b2, no HIP shim). Everything else is already shimmed: __dp4a (strata_hip.h:274),
  __vsubss4 (:301), __shfl_*_sync (:227), the cc-attrs (:95). Zero __shared__, zero
  texture - NOT an LDS or texture port. Wave32 assumptions are real but logical 32-lane
  sub-warps served by the shim's width-32 default (strata_hip.h:232) - plausible on
  gfx906's wave64, UNPROVEN.
- THE TOP RISK: flipping the qil gate without porting native_quantize_q8_1_il = a
  runtime throw on EVERY 2-4 column request (:4077, reached via verify.cpp:1660-1664;
  safe today only because device_is_sm75() is hard-false on HIP, verify.cpp:420-421).
  The port MUST land the quantizer with the kernels or not land at all.
- The clean total fallback already exists (verify.cpp:1671-1679).

## The gate shape
- Knob: mirrors STRATA_B6_MMVQ_ROWS (native_mmvq.cu:1234 - getenv + cached static,
  default 0). The IL gate reads at the :4043 seam; =0 = today's compiled-out behavior,
  byte-identical.

## The harness split (do not conflate - the pack's correction C2)
- iq_multi_parity --bench times iq_mmvq (types 16/17/18/21/22/29, iq_multi_parity.cpp
  :311-330) = the NATIVE baseline the port must beat. The IL harness is mmvq_il_parity,
  CUDA-only by construction (CMakeLists.txt:1861-1863 region). P2a's window runs the
  NATIVE baseline leg; the IL parity needs a HIP arm IF the port fires.

## The dependency chain (the gate on the whole lane)
- DECIDING NUMBERS: P2a's iq_multi_parity --bench baseline (the P2a GPU window leg) +
  the >=5% n4/n8 threshold ON THE S0 SPINE (plan :120, falsifier F5 :334): keep iff the
  n4/n8 per-round cost falls >= 5% AND TG does not regress. NO engineering-cost
  threshold exists (the pack states it; none invented).
- The numbers are NOT YET MEASURED (the P2a window legs are unrun - the runbook waits on
  the P2a fixer). This brief is PREP: when the numbers land, the go/no-go is a comparison
  against the plan's threshold.

## Validation plan (existing regimes only - the operator defines regimes)
- CPU-side (if the port fires): the =0 control (byte-identical), the HIP arm of the IL
  parity vs the CUDA reference where reachable, the qil-throw regression test (flipping
  the gate without the quantizer must fail loudly in a test, not at runtime).
- GPU window (parent-owned): the existing pp/dec leg shapes + the n4/n8 S0-spine legs,
  same-day A/B, the sha-guarded ledger, the memory trail on every leg; default OFF.

## Constraints
- SERIALIZED behind the P2a fixer + the conv-copy guard lane on helper-ipc-diet;
  [Engine] prefix; incremental commits; the parent pushes; CUDA + HIP builds; no
  default flip without a measured win (the >=5% spine threshold).
