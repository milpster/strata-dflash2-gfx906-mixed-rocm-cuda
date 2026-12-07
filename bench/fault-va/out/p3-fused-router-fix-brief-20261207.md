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
