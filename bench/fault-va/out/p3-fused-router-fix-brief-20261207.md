# P3 fix brief - the fused router + top-k single kernel (2026-12-07; evidence pack parent-verified)

## The item (the adoption plan's P3 row, premise-corrected)
A NEW kernel fusing the router matvec INTO the top-k selection: one launch and one
n_exp-float round trip saved per layer per token (~30 layers a card on the 2-card split).
Env gate STRATA_ROUTER_FUSED, default 0. PREMISE NOTE (settled): the plan-adjacent GEMV
split is ALREADY the default (layer.cpp:417 split=true since e5d588c8cc 2026-09-24; the
0.2711 ms comment at :409-416 is the BEFORE record) - P3 is only the fused top-k item.

## THE BLOCKER THE ORACLE MUST RULE ON FIRST: no castagna source on this box
The plan's acceptance criterion reads "ids and weights bitwise identical ... the weight
normalisation ORDER must match" castagna's router1_topk_bf16. Parent-verified: NO castagna
checkout exists here (no dir under /mnt/srcds; router1_topk_bf16 / router1_dpp /
GGML_CUDA_ROUTER1 = 0 repo hits; the journal's own recon line: "NO castagna checkout exists
on this box - the plan briefs are the only spec"). The plan's P3 row is a SUMMARY, not a
transcription - pinning a bitwise contract against a paraphrase is unsound. Two paths:
- PATH A: obtain the castagna source (an external fetch - the OPERATOR's decision; also a
  provenance/licensing question the agent cannot settle).
- PATH B (self-contained): re-derive the guard from OUR OWN two-launch behavior - the fused
  kernel must reproduce OUR exact accumulation and normalisation order (bf16_gemv_split's
  logits + router_top10's stable descending argsort with ties by index + renormalisation),
  verified fused-vs-two-launch BITWISE on ids and weights. Castagna becomes inspiration
  (the DPP-permute idea for gfx906), not spec. The engine's output contract is ours anyway.

## The verified call surface (citation-corrected)
- layer.cpp:417-423: project_bf16 (split path) produces b.logits -> router_top10 /
  native_router_top10 dispatch; the doorbell block :426-433 has NO structural conflict
  (same buffers, stream, capture).
- native_router.cu: route (:45), route_multi (:100), route_topk (:156),
  native_router_topk (:237; the 512x10 AND 256x8 forms - route_topk<256,8> instantiated at
  :247), native_route_resident (:321).
- The ds4 entry: route() is DEFINED at ds4_kernels.cu:2377 (the plan's ":100-106" cites
  E2M1 rounding code; the declaration is ds4_kernels.cuh:106); called with materialised
  logits at ds4_model.cu:14265 and per image row at :11670.
- mtp.cpp:1268/:1274: the T>1 multi-token path needs a MULTI-ROW fused form (T=2/3/6 MTP
  verify) - or the gate covers T=1 only initially.
- THE REAL CONFLICT (not the doorbell): native_route_resident (native_router.cu:321, called
  at mtp.cpp:1279) re-derives weights from logits (:299-303) - a fused kernel consumes the
  matvec internally, so the resident path cannot ride the fused form unchanged.
- The batched bypass: moe_route_window (layer.cpp:443-466) skips project_bf16 via
  bf16_gemv_fp32_mmvf_cols - a fused gate at :417 does not touch multi-token windows.

## Constraints (from the pack, parent-verified)
- SIGMOID must be OFF (our router is softmax-over-all-experts - castagna's sigmoid gating
  diverges by construction; bitwise impossible if set). F16W must be OFF (w_router is BF16).
- The existing router_top10_parity.cpp:92-95 is rel-tol 1e-5 single-kernel-vs-host, NOT a
  bitwise fused-vs-two-launch guard - a NEW parity test is required (bf16_gemv_parity is the
  closest bitwise model to mirror).
- CUDA+HIP build obligation (both backends).
- The isolated-cost instrument: router_chain_bench.cpp already brackets the two-launch cost
  with an empty-node floor (mode bit 8); a new mode bit covers the fused form.

## Falsifier (the plan's, unchanged)
Keep iff TG >= +1.0% at n>=3 AND the greedy sha is identical; revert otherwise. If bitwise
equality cannot be held, the item is ABANDONED, not approximated - relaxing to 1e-5 the way
the existing harness does is NOT an option here (a routing change silently moves acceptance).
Section 6.4 of the pack flags the delivery risk honestly: with no source for the reference
order, the first attempt is unlikely to hold bitwise equality, and abandonment is a correct
plan outcome.

## Validation plan
- CPU-side: the new bitwise parity test (fused vs two-launch: ids exact, weights bitwise).
- GPU window (parent-owned, existing regimes only): router_chain_bench's new mode bit for
  the isolated cost; the TG legs at n>=3 + the greedy-sha gate; default 0 everywhere.

## ROUND 1 RULING (oracle, 09:2x - CHANGES; all load-bearing claims parent-verified on-disk; THIS SECTION GOVERNS THE FIXER SPEC)

### Finding 1 (BLOCKER) - the bitwise baseline is the kernel project_bf16 ACTUALLY selects
- prod takes --native, which sets native_bf16 = native_bf16_extra = true AND native_router
  = true (generate.cpp:4961-4963); project_bf16's three branches (layer.cpp:103-109):
  :106 native_bf16_projections -> bf16_gemv_fp32_mmvf (PROD TAKES THIS); :107 split ->
  bf16_gemv_split(x_bf16, ..., TPR); :108 naive. The two kernels are DIFFERENT arithmetic
  contracts: the split warp kernel rounds the activation (f32_from_bf16(x[i]),
  bf16_gemv.cu:41); the mmvf kernel reads RAW f32 (bf16_f32_mmvf_kernel's float2 loads,
  native_bf16.cu:61-66). => The fused kernel must consume const float* x, NOT b.x_bf16 -
  under --native, layer.cpp:407 skips f32_to_bf16_bulk, so x_bf16 is NEVER WRITTEN on prod
  (a kernel signed on x_bf16 reads stale arena bytes - silently wrong).
- The guard needs TWO activation arms: f32-activation (native/prod) and bf16-activation
  (the split fallback). The asymmetry: mtp.cpp:1269 and verify.cpp:2238 always use the
  f32 multi form; moe_route is the ONLY site that can take the split path.

### Finding 3 (HIGH) - the omitted call site is where the falsifier MEASURES
- verify.cpp:2230-2239: dec_batch && n > 1 && native_router_enabled() && NE == 512 &&
  K == 10 -> bf16_gemv_fp32_mmvf_multi (+ the _aux arm when w_sgi != nullptr, the LFUSE
  shared-expert gate) -> native_router_top10_multi. Prod runs --spec 5 => the dominant
  decode path is the VERIFY WINDOW, n = 2..6 => a T=1-only fused kernel is NOT exercised
  on prod. The fused path must ALSO gate on w_sgi == nullptr (a LFUSE user would
  silently lose the shared-expert gate fusion - a behavior regression).
- The opt-in post-passes that must fall back: route_prior_top10 (verify.cpp:2261-2263,
  g_route_prior() > 0) and native_route_resident (verify.cpp:2266-2267, margin > 0;
  re-derives weights at native_router.cu:304-309).

### Finding 2 (HIGH) - the +1.0% gate is probably UNREACHABLE: the pre-check decides first
- The item saves one launch + one 2 KB round trip per layer per token. Bound: ~48 layers
  a card x 2-4 us launch overhead = ~0.10-0.20 ms per token = +0.25-0.5% at the 39.8 ms
  token time (layer.cpp:429) - BELOW the +1.0% gate (plan :131) by 2-30x, before any
  implementation risk. router_chain_bench already measures every term (mode bits at
  router_chain_bench.cpp:143-145: 1 mmvf, 2 route, 3 mmvf+route, 8 the empty-node floor).
- RULE: the fixer lane does NOT open until the pre-check is recorded: mode3 - mode1 -
  mode2 vs the mode-8 floor. If the bracket is at the floor, P3 is REFUTED for minutes of
  bench instead of a fixer lane + a GPU window. The pre-check rides the P2a GPU confirm
  window (the same down-period; see the runbook). The pack's 3.387 ms figure
  (router_top10.cu:33) is the PRE-FIX number - never use it as a forecast.

### Q1 - PATH B PRIMARY (verified sound, not a fallback)
- The normalisation order IS written down in our own kernel: native_router.cu:89-91
  ("Deliberately accumulate by WINNING EXPERT lane, not output rank" - selected_sum +=
  best inside if ((expert & 31) == lane)), then warp_sum + max(6.103515625e-5f) + 1.0f/
  (:94-96); ties by ascending index at :85/:137/:194; NaN -> -FLT_MAX at :78-79. Only
  "did we match castagna" is un-testable - never an engine contract. DPP deprioritised
  (it optimises the matvec; the cost is not there).

### Q2 - scope: T=1 AND multi-row in ONE lane; 512x10 ONLY
- T in {1,2,3,6} (layer.cpp:417-423; mtp.cpp:1268-1270; verify.cpp:2230-2239 - the
  measured path). 256x8 EXPLICITLY OUT: f32 weights via f32mm -> k_gemv_f32/k_sgemm_nt
  (src/qwen35/q36_engine.cu:1543-1560) AND a variable expert count n_expert+1 when ext
  (q36_engine.cu:2023-2024) - defeats the template<int NE,int K> form. route_topk<256,8>
  stays as-is (native_router.cu:247).

### Q3 - resident + prior: FALL BACK, no logits output in v1
- The fused path falls back to the two-launch form when any of: w_sgi != nullptr;
  route_prior > 0 (verify.cpp:2261); resident margin > 0 (verify.cpp:2266); shape !=
  512x10/k10; n_expert != 512; native_bf16_projections == false && split == false.
  No extra logits output buffer in v1 (it would need to be bitwise the unfused logits
  anyway - route_resident_k re-derives at :304-309 - a second contract for zero gain).

### Q4 - the guard: NEW FILE router_fused_parity.cpp
- src/kernels/router_fused_parity.cpp, registered beside CMakeLists.txt:2093. The
  existing router_top10_parity is NON-COVERAGE (one kernel vs a host reference, rel-tol
  1e-5 at :90/:129-146; no fusion, no T>1) - name it so in the test header. Mirror
  native_multi_parity.cpp:60-92 (bitwise memcmp on ids AND weights) and
  route_window_parity.cpp (the real-matrix shape). Case matrix: 512x10; T {1,2,3,6};
  BOTH activation arms (f32 native + bf16 split); all-equal + 12-way exact tie +
  dominant expert; one NaN expert per row (native_router.cu:78-79); memcmp raw bits,
  zero tolerance.

### Q5 - the falsifier (completed)
- Keep iff TG >= +1.0% at n>=3 AND the temp-0 greedy sha identical, SPEC-ON legs
  (--spec 5 - the measured path is the verify window), >= 1000 generated tokens
  (TG_CLAIM_MIN_GENERATED, port_ab_contract.py:206/:236). Memory trail on every leg
  (max_rss_mib, min_avail_mib, max_swap_used_mib, per-card max_vram_mib). A sha
  mismatch is a BUG to root-cause, never a pass. Abandon-not-approximate stands: if
  bitwise cannot be held, P3 is abandoned - never relaxed to 1e-5.

### Q6 - sequencing
- The doorbell does NOT block (it reads b.ids/b.weights by name, same stream/capture;
  pack section 4 stands). The lane waits on P2a's settlement for MECHANICAL reasons
  (one worktree, one branch, one local fixer at a time) + the pre-check result. A fresh
  helper-ipc-diet build is needed regardless (the pin discipline).

### THE FIXER SPEC (dispatch ONLY after: P2a settled + the pre-check bracket ABOVE the floor)
- Gate: STRATA_ROUTER_FUSED, default 0, read at first use (static const, house convention).
- Kernel: ONE launch - bf16 matvec of w_router against f32 x + softmax-over-all + the
  rank-based top-k + gather + clamp + renormalise; writes ONLY ids and weights.
- Bitwise targets: bf16_gemv_fp32_mmvf (native_bf16.cu:61-110) + native_router_top10/
  _multi (native_router.cu:45/:100), AND the bf16_gemv_split tpr=32 arm
  (bf16_gemv.cu:224-229) - both activation contracts.
- Call sites: layer.cpp:417-423; mtp.cpp:1268-1275; verify.cpp:2230-2239.
- Fallbacks: the Q3 list - every consumer that needs logits or the LFUSE arm keeps the
  two-launch path.
- Guard: router_fused_parity.cpp per Q4; ctest green; CUDA + HIP builds, the gfx906
  configure + the canonical ldd shape.
- Default-path integrity: gate 0 => byte-identical; say how it was checked.
- Hard stop: bitwise failure => ABANDON.
