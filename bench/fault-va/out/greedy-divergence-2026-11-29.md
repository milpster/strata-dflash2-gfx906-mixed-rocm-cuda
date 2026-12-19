# Greedy divergence 2026-11-29 — reproduced live, characterized, pre-existing

Operator released the residue ("go", 20:0x). Item 1 closed by live probes on the serving prod
(engine pid 4172487, sha 6bb8a506, COLD_FILL=3 / READ_WINDOW=8) plus a records recon.

## Live reproduction (same boot, sequential requests, temp 0)

| probe | result |
|---|---|
| 4 prompts x 8 repeats, max_tokens 32 (20:15) | echo/prose identical; arith 1/8 diverged (64 vs 57 chars, split at char 53); code 3/8 diverged (71 vs 87, split at char 51) |
| arith+code x 8, max_tokens 256 (20:16) | answers deterministic (13/45 chars); code THINKING diverged 1/8 (209 vs 202 chars), answer unchanged |
| rerun 32-token sequence (20:17) | arith mode-flipped 2/8: 54-char complete thinking vs 64-char truncated; code identical |
| arith+code x 8, max_tokens 64 (20:17) | answers deterministic; arith thinking flipped 54 vs 71 chars |

Aggregate: 4 divergent of 32 requests at mt=32 (12.5% ~ the historical 1-in-8); divergence
always inside reasoning_content; the content (answer) was identical in every repeat of every
probe tonight. The 32-token cap makes it visible as truncated-vs-complete mode flips; hashing
only content masks it entirely.

## Characterization

- The nondeterminism is per-request on one boot (no fresh boots needed to reproduce).
- It lives in the thinking stream; the greedy ANSWER path is deterministic across all tonight's
  data (echo 4bfca41d family, arith f891e36e, code, prose all stable in content).
- No engine-log correlation: zero pool/refill/refusal lines in the probe windows (engine log
  prod-swift15-...-193701-4171309.log, 20:15-20:18).

## The historical observation, corrected by recon (explorer, 20:18)

The promotion's 1-in-8 (champion-promotion-2026-11-29.md:93-106) was SAME-BOOT (pid 2624229),
post-leg first-requests after the sanity row — not fresh boots; the oracle's "fresh boots" phrase
described the gate probes, not the original. The original divergent pair split at ~token 10 with
a wording change, cause left open [U].

## Prior history — the phenomenon predates tonight's promotion

- bench/ab-v0210/notes/sha-reproducibility.md:8-10 — cross-boot 7 distinct shas from 8 gens;
  within-boot divergence 2026-11-11; mechanism account :20-25 (placement/timing near-tie parity
  flips compound once one token differs).
- journal/serving-tg-reeval-split-retest-2026-11-11.md — 3/3 divergence on a pin; 5 distinct
  shas from 5 with STRATA_IQ_MT_MIN=1 (multi-token i-quant path).
- bench/results/2026-09-28-rope-scaling/README.md:41 — 64-token greedy prompt diverges after
  ~19 tokens.
- journal/JOURNAL-2026-10-24-strata-merge-prep.md:506,521 — drafter/verify near-tie parity flip
  at token index 1.

## Conclusion

Not a regression of the promoted tuple: same-boot thinking-stream nondeterminism with a
documented history back to 2026-09-28, deterministic answers on every probe tonight. The
quality-gate gates A/B stand (their metric was the scored logits path, which is bit-identical).
Remaining, optional, parked: a cross-binary rate comparison (P0 vs P1 tuple) would need
operator-approved boot windows; given the pre-existing history and stable answers it is low
priority. Artifacts: this dir (sha_leg reruns, probe_full.py + JSONs).
