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

## Round 1 ruling (2026-12-07 14:2x; oracle ses_db12a07cf consolidated; EVERY claim parent-verified on disk)

VERDICT: CHANGES REQUIRED. The brief's shape is right (gate-first, default OFF, quantizer-with-kernels, existing regimes only) and the gating logic is correct; the port scope is real. The lane stays GATED on P2a's unrun window numbers - this is the PREP ruling; apply it and the go decision reduces to a single comparison when the numbers land.

### The findings (B1-B8, all parent-verified)
- B1 BLOCKER: FOUR guard sites, not three - :36-38 also wraps #include "q8_1_il.cuh". Un-guarding :1632 alone leaves Q81Il undeclared; the file does not compile.
- B2 BLOCKER: a SECOND raw-PTX hazard - madw emits asm("mad.wide.u32 ...") (:686-690, the asm at :688), invalid AMDGCN asm, used 12x inside the IL region (:1703/:1770/:1858/:2013/:2110/:2147 pairs). Without a replacement the IL kernels cannot compile under HIP at all.
- B3 BLOCKER: kIlArch has 8 entries (60/61/75/70/80/86/89/1201), not 9 - and the conclusion is INVERTED: il_rows() falls back to kIlRowsShared for any unmatched cc (:3966-3972), so a cc-90 gfx906 ALREADY resolves to the shared sm_86-measured table. The gate is mandatory, not cosmetic; a {90,...} entry would be dead text for a DIFFERENT reason. gfx906's reported cc is UNCONFIRMED static analysis (no on-disk device dump; the codebase only establishes HIP reports real cc on AMD - fused_gr.cu:475, :2649).
- B4 BLOCKER (chain): iq_multi_parity --bench times {16,17,18,21,22,29} (:314) - NONE of the IL family's six types {8,11,12,13,14,23} (:4046); type 23 is a parity case only (:440). It is a TECHNIQUE-CLASS SCREEN over the i-quant MoE types, not the port's baseline; a >=5% result on it is not a result on the port's own shapes.
- B5 BLOCKER (spec): the HIP arm of mmvq_il_parity DOES NOT EXIST - the harness is excluded on this exact config (CMakeLists.txt:1756, NOT STRATA_HIP_GFX906). The brief names the arm but never the CMake edit that creates it.
- B6 MAJOR: the >=5% threshold is WHOLE-ROUND but the IL family reaches only dense projections + head (verify.cpp:1671/:1713/:1956/:2643; dflash2.cpp:525) - never the IQ3-XXS MoE experts that dominate decode. A perfect port can legitimately land under 5%; F5 can fire spuriously.
- B7 MAJOR (pre-existing defect): the STRATA_QIL block guards on STRATA_USE_HIP, which this build does NOT define (CMakeLists :318 defines only STRATA_HIP_GFX906; :882-884 scopes STRATA_USE_HIP to dflash2.cpp alone) - so STRATA_QIL=1 on a gfx906 build with 2-4 columns reaches the stub throw TODAY (verify.cpp:1658 -> native_mmvq.cu:4077) and is swallowed as a verify-layer failure (verify.cpp:2202). Item 6 fixes the pairing.
- B8 NOTE: "=0 byte-identical" is true for OUTPUTS, not the binary: un-guarding :3666 swaps native_q8_1_il_bytes from the stub (:4076 = native_q8_1_bytes*2) to nb*cp*68, SHRINKING the consumer's allocation at every ncols (288nb -> 272nb at ncols=4; consumer verify.cpp:1083). Benign (the buffer is untouched at =0) but must be stated, not claimed away.
- Q5 TRANSFER CONFIRMED: the P8 wave32 ruling TRANSFERS - every IL reduction goes through warp_sum/warp_max (:142-156) with WARP=32 explicit -> STRATA_SHFL_W_GIVEN(32) (strata_hip.h:229-232); the only other shuffle :2374-2375, also width-32; the same primitives already ship in the non-IL kernels (:291/:357/:445/:538/:635); CMakeLists :1747-1749 states "the wave64 one is exact at every T". The brief body's "UNPROVEN" note is superseded by these citations.

### The fixer spec (items 1-8)
1. :36-38 - drop #if !defined(__HIPCC__) around the q8_1_il.cuh include (the FOURTH guard).
2. :686-690 - madw: a portable pointer form with an explicit uint32_t product; keep the CUDA asm under #if !defined(__HIPCC__). LAND FIRST, ALONE - it is the compile blocker.
3. :676-682 - ldg_nc_*: plain typed loads under __HIPCC__, mirroring the :2573-2576 __builtin_nontemporal_load precedent; .nc/volatile semantics are CUDA-only (perf-only hazard).
4. :656, :1632, :3666 - un-guard; :3666's native_q8_1_il_bytes replaces the stub at :4076 (the allocation shrinks - note it, B8).
5. :4043-4047 - the gate FIRST LINE: if (!il_env_on("STRATA_MMVQ_IL_HIP")) return false; under __HIPCC__; default OFF; leave the :4083 stub false for the non-ported path.
6. native_mmvq.hpp + verify.cpp:1658 - one compile-time constant pairing the gate with the quantizer; fix the STRATA_USE_HIP-only guard to also exclude STRATA_HIP_GFX906.
7. CMakeLists.txt:1756 - add the HIP build of mmvq_il_parity BEHIND THE SAME GATE, or the HIP arm does not exist.
8. :3672-3688 - the quantizer lands in the SAME COMMIT as the kernels - hard stop otherwise.

### Commit shape (incremental, [Engine], helper-ipc-diet, the parent pushes)
1. "[Engine] mmvq: madw without the PTX asm" - hazard 1 alone; CUDA build unchanged; HIP compiles.
2. "[Engine] mmvq: ld.global.nc loads under HIP" - hazard 2 alone.
3. "[Engine] mmvq: un-guard the interleaved family for HIP behind STRATA_MMVQ_IL_HIP" - kernels + quantizer + gate + the paired constant, ONE commit.
4. "[Engine] tests: the IL parity on the gfx906 build + the gate/quantizer pairing guard" - the CMake edit + the two tests.

Tests: mmvq_multi_parity + mmvq_multi_parity_cuda_layout must stay green; mmvq_il_parity on the HIP arm (bitwise vs the CUDA reference); the gate-pairing ctest; a madw wrap check (k*stride >= 2^32); iq_multi_parity unchanged. On this box the fixer COMPILES the CUDA target and MUST NOT RUN it (the 3080 is the helper's fill+reserve lane); the CUDA bitwise reference comes from the parent's window or existing records. mmvq_il_parity's --persist/--ab are compiled out on gfx906 (:507) - the HIP arm must not rely on them. If the harness is ever extended to type 8, block_values gives 32-element blocks (iq_multi_parity.cpp:72) - n_in=2560 must not be reused blindly. The canonical ldd shape governs every built binary (libhipblas.so.2 + libamdhip64.so.6 -> /opt/rocm-6.1.0/lib; librocblas.so.4 -> the xnack tree; bare-shell ldd is INVALID - .bashrc:160).

Hard stops: any default flip; a boot, GPU run, or anything touching :8009; kernels committed without the quantizer; a kIlArch entry for gfx906 (the shared fallback already resolves cc 90 - that is WHY the gate exists); any prod-config promotion.

### The Q6 remedy (the measurement discipline, 4 amendments)
1. The baseline REWORDED (B4): iq_multi_parity --bench is a technique-class screen over 16/17/18/21/22/29; it times none of the six IL types; it justifies the technique on gfx906; it is NOT the IL baseline.
2. The REAL per-shape baseline: mmvq_il_parity --bench over {8,11,12,13,14,23} - never run on gfx906, not built there (B5); item 7 is the prerequisite.
3. The per-stage readout becomes a REQUIRED leg: STRATA_VERIFY_PROFILE "GPU stages per window width (ms)" (plan :215) recorded alongside the round cost, so a <5% round result is attributable to the dense-projection stage rather than closing P2 for the wrong reason.
4. The TG-no-regress leg named concretely: the specific dec legs of the S0 spine, same-day, the sha-guarded ledger + the memory trail (max_rss_mib, min_avail_mib, max_swap_used_mib, per-card max_vram_mib) on every leg; the =0 control stays with the B8 caveat stated.

THE PRE-PORT CONTROL BOOT (the "before" for amendment 3): folded into P2a's OWN window, not a new one (the plan's pattern, :302). One boot, pre-port engine, gate absent/off, the same 20-prompt set, STRATA_SPEC_COST=1 STRATA_VERIFY_PROFILE=1 as env-only additions; record the n1/n4/n8 round cost + the dense-projection stage row. Same-day, same-pin by construction; no extra prod-down window; PARENT-OWNED GPU work, never the fixer.

### The corrections to the brief body (this section SUPERSEDES the listed lines)
- "THREE guards" -> FOUR (add :36-38).
- "EXACTLY ONE real port hazard" -> TWO (add madw :686-690); madw = correctness/blocking, ld.global.nc = perf-only.
- "kIlArch: 9 entries ... dead text" -> 8 entries incl. 1201; the shared-table fallback :3966-3972 ALREADY serves cc 90; the gate is the control, not the table.
- "the NATIVE baseline the port must beat" -> the technique-class screen; the IL baseline is mmvq_il_parity over {8,11,12,13,14,23}, unbuilt on this config.
- "safe today only because device_is_sm75() is hard-false on HIP (:420-421)" -> WRONG on this build: :420's #if defined(STRATA_USE_HIP) is FALSE here, the block compiles, STRATA_QIL=1 reaches the throw - a pre-existing defect (B7).
- "byte-identical at =0" -> outputs byte-identical; the il_bytes allocation SHRINKS (B8).
- The "UNPROVEN" wave32 note -> superseded by the Q5 transfer citations above.
