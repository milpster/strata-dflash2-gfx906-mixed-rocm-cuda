arms sha divergence evidence map - 2026-12-03
(the divergence lane's phase-1 deliverable; data from the explorer lane's attribution tool
attrib_leg_requests.py, materialized + fixed + run by the parent after the local-model child
could not persist files; every fact below is measured from the window's own artifacts)

1. THE DIVERGENCE FACTS (verified)
----------------------------------
All 14 legs: prompt_sha256 c773f0e412ebdc8b, prompt_bytes 663838 (the frozen template
1367e0c0..., temperature 0, identical settings); same binary (28c31860), same args
(512/818, mmap), same cache (4190 slots), same helper eligibility (13873/10703); each leg
is its own boot; the arm envs are SINGLE-KNOB deltas on A0 (configs/A*.json env diff):
A1 +STRATA_NATIVE_MOE_LPR=1; A2 +RG=4; A3 +GRID_STRIDE=1; A4 +GS=1+GY=8;
A5 +GS=1+GY=8+LPR=1+RG=4; A6 +HIP_SWIGLU_FUSED=1 (diverges BY DESIGN - excluded).
The knob env is IDENTICAL between the same arm's two legs (A1 knob.txt: lpr=1 rg=8
grid_stride=0 gy=0 in both r1 and r2) - same config, two boots.

2. THE LEG STRUCTURE + THE PERFECT CORRELATION (the new fact)
-------------------------------------------------------------
Each leg runs TWO requests (attribution by elog_start/elog_end byte windows):
  req0: the cold request - prompt 119919 read in full (reused=0), wall ~250s (PP-heavy),
        the TG measurement; clean legs generate 526 tokens, sha 0ea5d1a684a4
  req1: the warm request - the SAME prompt, 119914 of 119919 reused from req0, wall ~25s,
        the scored completion; clean legs generate 799 tokens, sha dfbc3bf43f65
The legs table (req0 sha / req1 sha, gen counts):
  A0-r1/r2:  0ea5(526) / dfbc(799)  BOTH legs  - byte-stable across boots (the release path)
  A1-r1:     0ea5(526) / dfbc(799)  CLEAN      | A1-r2: 02be(564) / 2b26(512+344 cont.)
  A2-r1:     ae02(724) / 7a1e(512+259 cont.)  | A2-r2: 1f43(548) / 1f33(759)
  A3-r1:     4ed0(583) / a45f(710)            | A3-r2: 6376(765) / 1c40(690)
  A4-r1:     8825(591) / b7db(512+350 cont.)  | A4-r2: 0ea5(526) / dfbc(799)  CLEAN
  A5-r1:     563d(512+302) / b58e(442)        | A5-r2: 0ea5(526) / dfbc(799)  CLEAN
  A6-r1/r2:  diverge by design (SWIGLU fusion changes math order) - excluded
THE CORRELATION: req0's sha matches A0's EXACTLY (0ea5) IF AND ONLY IF req1's does (dfbc),
14/14 legs, zero exceptions. The 3/10 knob-leg matches are exactly the three legs whose
req0 is byte-identical to A0's req0. The divergence starts in the FIRST generation after
boot (req0) and the whole boot is clean or dirty together.
Also measured: in clean legs the internals are IDENTICAL to A0's (req0 hit-rate 97.0%,
292287/301295 hits, 33745 pcie rows, drafts 346/518; req1: 97.8%, 463716/473925, 54075,
drafts 499/800). In dirty legs the hit rates stay 96.2-98.5% - NO cache-miss anomaly; the
numbers differ only because the gen counts differ. Dirty legs' scored request stops early
and the driver sends a continuation (prompt grows to 120449 = template + generated text).
And: a clean knob leg is byte-identical to A0 END-TO-END - the knob path CAN produce the
release path's exact output.

3. HARNESS STATE PERSISTENCE INVENTORY (what carries, leg by leg)
-----------------------------------------------------------------
- fresh boot per leg; the pool is refilled at boot (helper fill); nothing carries across legs
- WITHIN a leg: req1 inherits req0's prompt KV (119914/119919 reused) - if req0's prefill KV
  were corrupted, req1 would inherit it
- the expert cache pool + slot layout are boot-state: which expert row sits at which
  address/slot depends on the boot's fill sequence
- the driver persists ONLY sha256s (content_from = 'content', in-memory): the completion
  TEXTS are not on disk - the first-divergent-token position is NOT computable from the
  window's artifacts (the samples/A*-r*.jsonl are hardware metrics: PCIe, hwmon, gpu busy)
- temperature 0 through the frozen template (template settings identical across arms)

4. CANDIDATE MECHANISMS (each with the evidence for/against)
------------------------------------------------------------
C1 (leading): an intermittent, boot-layout-dependent numeric defect in the new-kernel decode
  path (native_moe_gu/down LDS kernels) - manifests only for certain boot-time pool layouts
  (expert slot placement/alignment in the 4190-slot pool), which the guard's fresh-hipMalloc
  synthetic buffers never reproduce.
  FOR: the perfect boot-level correlation (14/14 whole-clean or whole-dirty); clean legs
  byte-identical to A0 end-to-end (the kernel CAN be exactly right); identical env/binary/
  config/knob.txt between the same arm's clean and dirty legs; the guard PASSes 6/6 on
  synthetic layouts; the hit-rate data shows no cache anomaly (points inside the GEMM math).
  AGAINST: not yet caught in the act - no direct measurement of the wrong value.
C2: a boot-session persistent corruption (e.g. a fill/first-use race that leaves an expert
  row wrong for the whole boot - every generation touching it diverges).
  Same observable profile as C1 (boot-correlated); split from C1 by re-requesting within a
  dirty boot (see the experiment).
C3 (the AMPLIFIER, not the root): temp-0 argmax + draft-verify cascade - ONE flipped logit
  at one position changes the emitted token, the draft acceptance, the stop point and the
  continuation, so the whole tail diverges and the token count changes (344/259/350/442...).
  Explains the SHA + gen-count signature given any single upstream numeric divergence.
C4: prefill/prompt-cache nondeterminism (req0's PREFILL diverging, req1 inheriting dirty KV).
  The knobs gate the DECODE expert GEMMs (iq_kernels.cu launch_gu; prefill MMQ is a separate
  path), so prefill should be knob-independent (INFERENCE, unconfirmed) - and req0's own
  GENERATION divergence is directly measured (gen counts differ), so the defect shows in
  decode regardless of where it originates.
EXCLUDED (measured): env/harness/lib differences (same everything - and A0 is byte-stable
  through the same harness: the harness is deterministic on the release path); the visibility
  trap (the arms ran with CUDA_VISIBLE_DEVICES=0,1 from the A0 env - never exposed); expert
  cache behavior (hit rates normal in dirty legs).

5. THE MOST-LIKELY CANDIDATE + THE CHEAPEST DISCRIMINATING EXPERIMENT
---------------------------------------------------------------------
Most likely: the C1/C2 family - an intermittent boot-dependent numeric divergence in the
knob-path decode GEMMs, amplified by C3 into the token-count divergence. The defect report
against native_moe on gfx906 stays OPEN on this basis.
Cheapest discriminating experiment (one GPU window, ~40 min, n=6 boots):
  1. boot ONE single-knob arm config (A1's env: LPR=1) via the corrected diag_boot path,
     send the same two requests (the frozen template), persist the completion TEXT this
     time (a one-line driver change the fixer should make first: save the response content
     beside the sha - the current runner keeps only sha256, which is why the token diff is
     not on disk), record both shas;
  2. repeat for N=6 boots. EXPECTATION under C1/C2: a mix of clean (0ea5/dfbc) and dirty
     outcomes at the boot level (window measured 3/10 clean);
  3. on the first dirty boot, IMMEDIATELY re-issue the same req1 (warm, same pool state):
     - the dirty sha reproduces deterministically -> boot-persistent corruption (C2-side:
       the pool/layout state is wrong for the whole boot);
     - the re-request comes back clean -> a transient per-generation race (C1-side).
     This one extra request (seconds) splits the family in two and sizes the retry policy;
  4. the persisted completion texts give the FIRST-DIVERGENT-TOKEN position (diff vs the
     clean completion) -> the decode step, and its correlation with the engine log lines
     around that step (expert reads, draft-verify boundaries) names the suspect mechanism.
