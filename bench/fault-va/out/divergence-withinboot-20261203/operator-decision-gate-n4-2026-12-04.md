# OPERATOR DECISION - the n=4 gate verdict, the fix path, and what is not decided

FINAL (2026-12-04). All reviews closed: the archive-script lineage (APPROVE-WITH-CHANGES
ff87579883 -> the restore applied + verified -> the hardening a998095883 -> the confirm round
SATISFIED -> the README completeness note 0d0f507402) and the n=4 report lineage (review
3ddf022864 APPROVE-WITH-CHANGES, nine defects -> the repair 6ae81fc359 -> the round-2
re-review 85b731c822 APPROVED, three cosmetic notes only, none blocking). The facts below
are settled, cited, and oracle-approved.

## What the measurements say

1. THE GATE VERDICT (the n=4 window, 12 boots x 1 leg, 2026-12-04, archive MANIFEST fa139d2e):
   F1 (--adapt-every 100000): speed clause +9.19% vs B0 (bar +2.0%) PASS; sha clause FAIL
   (no F1 leg equals any B0 leg; F1 drew four distinct cold shas in four legs).
   -> F1 DOES NOT PASS. F2 (--adapt-every 0): +11.09%, the cost bound, cannot pass by
   construction. Arm means: B0 32.90 / F1 35.925 / F2 36.55 gen_tps.
   (Source: logs/gate-summary.txt + the 12-04 ledger rows, archived.)

2. THE SPEED CLAUSE IS UNDECIDABLE AT n=4 - and at any n below the power bar. The box's
   noise floor on byte-identical work is 6.8-13.7%; the oracle power note: a 2% bar needs
   9-47 legs/arm (95% half-width 0.98*s; n >= 9604*s^2). The +9.19% is a four-leg point
   estimate. The DIRECTION is confirmed - the adaptive tier costs speed - but the precise
   price is not measured. (Source: the DC report's power note, oracle-approved.)

3. THE TEMP-0 REPRODUCIBILITY FAILURE, as far as measurement goes: the source acts PER
   PREFILL - one boot, eight cold sends, four distinct reply shas, with the per-(chunk,gpu)
   expert group-split counter signature wobbling between sends (the double-cold measurement,
   oracle-approved with limits 1-10). The UPSTREAM COMPONENT - what makes the group split
   wobble - is NOT identified. That is the open engineering question. The within-boot and
   cross-boot drift are consistent with the same per-prefill race; "necessarily the same
   axis" is not established (the dump alignment is unresolved).

4. THE SHA CLAUSE CANNOT DECIDE THIS MECHANISM: cross-boot equality is possible (~44% per
   pair per the DC report's sum(p^2)) but unreliable at any n. A gate keyed on it will pass
   or fail by race luck, not by correctness. (B0's dfbc3bf4 recurring in 3 of 4 legs at n=4
   is the observed equality - exactly the luck the clause would mistake for determinism.)

## The decision the operator owns (the agent promotes nothing)

A. PURSUE THE FIX - the deterministic prefill group-split: locate the upstream race
   (candidate: the per-(chunk,gpu) group-split ordering at prefill), pin it, build the
   candidate, and run a validation window (temp-0 sha equality as the pass signal, the
   same regime: greedy temp 0, template 1367e0c0, :8009, memory fields beside speed).
B. ACCEPT AND DOCUMENT - retire the sha clause from the gate, document temp-0
   non-reproducibility as a known limit, keep the speed clause measured at its honest
   power bar (9-47 legs/arm when a speed decision is needed).
C. BOTH - document now (B), fix later (A) on the operator's schedule.

## State at the time of this memo

- Nothing was promoted. Prod untouched by the test arms: the engine verified 6e2b48f4,
  the F1/F2 flags lived only in the window's arm boots.
- The n=2 gate originals restored (57 paths from 7fcf722a4a); the n=4 evidence durable
  in git (the archive, 8b3de30a8a) and byte-verified.
- The gate's speed bar remains the operator's regime; no agent changed it.
