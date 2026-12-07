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
   churn, non-deterministic history. App-side ticket drafted:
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
- P2a parity legs: DEFERRED - a harness defect, NOT an engine defect: every
  kernel-launching test binary fails at first launch ('Cannot find CO in the bundle for
  ISA gfx906:sramecc+:xnack-') while the ENGINE from the same build runs fine; the only
  green record of these harnesses was a different machine's CUDA build - they were never
  proven on this box. Root-cause explorer in flight.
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
- The P2a harness-defect explorer (read-only): why the harness fatbin COs fail while the
  engine's identical-format fatbin works.
- The champion-log tuple extractor: the park->restore table for the app-side ticket.

## Queued behind those
- The C2 turn-boundary publish/pin candidate (ONLY if K justifies it; constraints priced
  in the brief); the W2 parity window (scripts verified present); the F1/F2 seam tests +
  error-text fix (serialized on the same branch); P2b/P3/P4/P8 per their gates.
