castagna-veloce-dspine-investigation-2026-12-02.md

Operator-ordered investigation (2 rounds, surplus deepseek-v4.1-flash; round 2 at max
effort). Sources: the castagna-veloce repo + docs, the ProCreations Flash-Next DSpine
preview (config.json/export-receipt.json/metrics.json verified), Tencent/DSpine, PR
ggml-org#31941 + #32016, Ajay9o9/llama.cpp@dspine, dspine-trainer SPEC.md, milpster/
gfx906-llama-cpp, 0xSero/GLM-5.3-Flash-DSpine.

WHAT THEY ARE
- castagna-veloce: MIT llama.cpp fork tuned for gfx906 (MI50/MI60). Our closest public
  sibling. +23% decode, +70-75% pp vs stock on Qwen3.8 27B (their rig, 8x MI50).
- DSpine: a speculative-decoding DRAFTER (Tencent YouTu, arXiv 2609.36173) riding the
  DFlash lattice. Not a quant format. Reference impl: PR ggml-org#31941 (open, dirty),
  fork Ajay9o9@dspine (cleaner, rebased on the merged #32016 refactor).

THE PREVIEW (ProCreations Flash-Next DSpine) - VERIFIED FROM CONFIG FILES
- 6 dense draft layers, hidden 2560, FFN 10240, block 16, taps [1,12,23,34,45], each
  tap = FP32 mean of 4 HC streams (lossy); codebook 248320x1024 BF16 (PCA of the base
  LM head, Qwen Community License 1.0); 941M params, bytes reconcile exactly; ctx 4096;
  proposal vocab restricted to 189,090 ids; qwenfast_w8 + row_int8 head kernels private.
- The failure claim is modelled, not measured: 'an estimate from offline acceptance,
  not a matched end-to-end benchmark'. The real numbers (metrics.json, CPU FP32):
  tau ~1.87 tokens/round (T0 b8 1.8677) vs the dense reference 4.5-7.2 - about 1/3.
  First-position accuracy 0.514 (near coin-flip). The authors' own structural fix (extra
  final-layer features) missed their pre-registered +0.05 adoption rule. Position: a
  research artifact / warm-start base, NOT a fixable near-miss.
- No GGUF conversion exists of it; conversion needs the frozen embedding + W8 head from
  the 186 GB NVFP4 base. Two independent MoE DSpine attempts both trail DFlash2 on prose
  (this one; and 0xSero/GLM-5.3-Flash-DSpine, CC-BY-NC-ND, weights withheld).
- License reading: internal research + internal serving unencumbered; redistribution
  needs the Qwen notice; MaaS needs a separate Qwen license. Legal read is the
  operator's, not ours.

TRACKER CORRECTION: Strata#7279 claims tencent/Qwen3.8-27B-DSpine-b16 is 'the family
Strata serves as Qwen3.8-Flash-Next'. FALSE: the 27B is dense; Flash-Next is the
48-layer/512-expert MoE. Correct the issue before anyone acts on it.

THE GFX906 ECONOMICS (the deciding numbers)
- SPEC.md CUDA reference verify curve (our target, production kernels): n1 5.43 ms,
  n4 7.70, n8 10.10 -> n8/n1 = 1.86x. DSpine's premise is 'a 6-8-position verify costs
  about the same as one token'.
- Nobody has measured this curve on gfx906. It is the gate, and it is cheap.
- Round-1 claim 'spec decode loses on gfx906' was OVERSTATED: those were DSpark-on-
  DeepSeek-V4.1 numbers. milpster/gfx906-llama-cpp (our exact rig: 2x Radeon VII +
  3080) measures DFlash2 at +43% TG (9.8 -> 14.0 tok/s @120k).
- The n8/n1 gate: <= 1.5x -> DSpine viable if a MoE head ever reaches tau >= 3.0;
  1.5-2.5x -> neutral-to-negative, stay DFlash2/MTP; >= 2.5x -> structurally
  impossible on gfx906, close permanently.

THE RECOMMENDATION (committed)
PATH (C): skip DSpine, take the castagna kernels - in order:
  1. i-quant MoE decode kernels (IQ3_XXS experts - our serving format; 41->62 tok/s
     class on their GLM-5.3 runs)
  2. small-batch matvecs 1-16 tokens (verify batches + a future drafter bridge)
  3. router + top-k single kernel (trivial, every MoE layer)
  4. expert-grouped quantized MoE prefill GEMM (682->960 class)
  5. LLAMA_MTP_DRAFT_VOCAB (~15 host lines; diff our draft_vocab_test first) +
     LLAMA_CKPT_LAST_VERIFY
  6. tools/mi50/dspark_remap.py (DSpark GGUF ingestion we lack)
Then the gate: measure OUR n1/n4/n8 verify cost on gfx906 with the ported matvecs.
REFUSE: any work on the current preview (tau 1.87, first-position 0.514, two
independent MoE failures). Falsifier that flips to path (b, train a head): a MoE DSpine
head at tau >= 3.0 at b6 AND gfx906 n8/n1 <= 1.5x - both, not either.

CAUTIONS: the HC persistent-decode gfx906 deadlock (their issue #2, uint32 barrier
overflow) + an open leak report (issue #3) - port the fixes, not just the features.
Radeon VII large-BAR/P2P for their peer-write trick: unconfirmed on our card (rBAR
unreliable on Radeon VII; MI50 P2P broken in ROCm) - assume host staging.

REMAINING UNKNOWN: the gfx906 verify curve is ours to measure; the MoE-underperformance
mechanism (routing/gather across 512 experts?) is an unverified inference.

## ADDENDUM 2026-12-02 (the adoption-plan collision pass, oracle-verified SOUND)

Two corrections to this record's takeable list, found by the adoption plan's collision pass
(bench/fault-va/out/castagna-adoption-plan-2026-12-02.md, round-1 oracle review verified both):

1. Item 5 (LLAMA_MTP_DRAFT_VOCAB) is already ours, and stricter: a rank-selected draft-vocab subset
   (data/draft_vocab_en.bin 40,525 tokens; _cyrillic.bin 58,963) with --mtp-draft-vocab FILE,
   df2_vocab_resolve and STRATA_MTP_FULL_HEAD as the full-vocab reference arm
   (src/core/mtp.cpp:727-810, src/spec/draft_vocab_test.cpp, src/program/generate.cpp:1172).
   No port; the item drops from the take-set.
2. Item 6 (dspark_remap.py) is already ours for the served path: pack_gguf.py --dspark-gguf maps a
   dflash-arch DSpark GGUF into our pack's mtp.0-2 with --dspark-noise-token / --dspark-markov-rank,
   and ista_intake.py runs it (tools/dsv41/pack_gguf.py:160-165,463,725; ista_intake.py:46-53,153-154;
   src/dsv41/ds4_model.hpp:56). The residual gap is the standalone DFlash loader only
   (src/core/dflash.cpp:393 refuses markov/conf_proj) = the adoption plan's P6.

The "four items already ours in stronger form" accounting: d (the expert-grouped MoE prefill GEMM, at
parity/ahead via the in-place pointer table), e (the draft-vocab subset, above), and the two corrections
in this addendum.
