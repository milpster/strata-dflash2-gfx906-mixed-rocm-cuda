# Operator report - the 2026-12-07 autonomous window (drafted while lanes finish)

## The headline question: did the prompt-processing / anchor fix work?
NO as an "anchor-consume" fix - and the reason is now proven, not guessed:
1. The gen-end anchor (74657 tokens) is STRUCTURALLY unconsumable for any next prompt
   shorter than it (best()'s p<n gate). The anchor only ever serves longer continuations.
2. The production loss is the 16k-LADDER GAP: 14256 re-read tokens, ~13745 between the
   59696 rung and the true shared prefix - a consumable anchor would not have recovered them.
3. The production app DIVERGES inside the prompt body (two independent published
   generations fail the token test at the same floor; conv-808's own 73947 checkpoint
   rejected BELOW 73947). Candidate causes: history compaction, system-prompt/tool-list
   churn, non-deterministic history. QUANTIFIED (the 1746-park tuple table, frozen snapshot,
   parent-verified): 98.2% of consumable turns reuse less than the anchor (avg gap 12852
   tokens; avg R/n 0.785); 106 turns reuse nothing; the worst-5 gaps are FULL misses at
   ~200k-token conversations (R=0 with n=A+5 - eviction-churn and identity-mismatch are the
   candidates, separable with the new STRATA_DISK_BEST_TRACE). Final ticket:
   bench/fault-va/out/prod-app-history-rewrite-ticket-20261207.md
4. The engine is NOT exonerated on the disk path: the live soak proved the IN-SESSION
   chain reuses the turn boundary (99.8% reuse, -91% wall for a faithful client), but
   ZERO disk restores occurred in the soak - the disk-path turn-boundary question is
   OPEN and is what the in-flight fixer lane's measurement vehicle (the best() trace)
   will settle with K from a real session replacement.

## Your decision pending: the 2*lent reserve default
- Safety (why it exists): it removes the pool-ENOBUFS refusal at the final lent refill.
- Measured cost (the tps leg, identity exact-sha clean): pp80k prefill +4.24% SLOWER
  (read 491.1 vs 511.5 tok/s; 178.414 s vs 171.157 s; the variance floor is 0.22%).
- Mechanism: 2*lent reserves 29.78 GiB -> cold-fill cap 0 -> 0 resident pins vs the
  champion's 7888 (the predicted -25.9% resident experts, measured live as ~4% prefill).
- Options: (a) keep 2*lent + accept ~4% prefill-read cost; (b) revert the default to
  1*lent, keep the cap==0 clamp + asymmetry fix (both steps-0/0b-verified live); (c) 2*lent
  off-by-default behind a knob. The agent promotes nothing; the evidence pack is journaled.

## Window verdicts (all journaled, commits pushed through 14ace3a5f1)
- Steps 0/0b: PASSED - the 2*lent reserve live (cap 0, 0 refusals), the cap==0 clamp
  held (fill-nothing, not fill-until-refuse), both legs byte-identical output.
- The tps leg: identity MATCH (ad834eb05... exact), speed -4.24% (above).
- P2a parity legs: DEFERRED - a harness defect, NOT an engine defect, now ROOT-CAUSED
  (explorer verdict parent-verified on every claim): the GPU test binaries are fine (their
  code objects are byte-identical to the engine's) - ctest registers them with NO
  ENVIRONMENT property, so they inherit the shell and load a MIXED runtime stack (ROCm
  7.15's libhsa-runtime 1.21 under HIP 6.1's libamdhip64), which rejects the bare-gfx906
  code objects at first kernel launch. This box already root-caused the same symptom
  (docs/work/MIXED_P2_REFERENCE.md:216). There was never a green build-906 engine run to
  explain - prod serves the 2026-12-01 pin (6e2b48f4), and the build-906 engine bytes
  (31b40ec36e) DID serve cleanly under the canonical env in this window's boots. Fix brief
  with candidates F1-F4 written (bench/fault-va/out/p2a-harness-env-fix-brief-20261207.md);
  oracle round 1 in flight; the fixer is serialized behind the anchor fixer (same branch);
  the 3-arm GPU env confirm + the P2a legs re-run in a parent-owned window after.
- Prod: restored on the champion pair (engine 6e2b48f4 / helper 9d16742d), anchor env
  armed, verified serving with real completions.

## Traps recorded this window (so they are never paid again)
- A detached prod boot from a code-mode call MUST use setsid (nohup alone: the call's
  process-group teardown TERMed a boot at 29 s of fill).
- The prod engine's serve lines go to the CHAMPION log (config log field), not the boot
  elog; engine stderr vs elog confusion burned grep time twice.
- The parent shell's empty CUDA_VISIBLE_DEVICES hides all GPUs (always env -u).

## In flight (host-notified)
- The anchor fixer lane: the best() trace (M1) + the diag_boot allowlist (M2) + the
  park->restore->park nested guard + the turn-boundary pair guard - the K-measurement
  vehicle; then oracle review.
- The P2a harness-env fix: oracle round 1 (the fix spec), then the fixer lane; the GPU
  3-arm confirm + the P2a legs re-run in a parent-owned window after.
- The champion-log tuple extractor: the park->restore table for the app-side ticket.

## Queued behind those
- The C2 turn-boundary publish/pin candidate (ONLY if K justifies it; constraints priced
  in the brief); the W2 parity window (scripts verified present); the F1/F2 seam tests +
  error-text fix (serialized on the same branch); P2b/P3/P4/P8 per their gates.
