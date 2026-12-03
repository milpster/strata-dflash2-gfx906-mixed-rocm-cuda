# Leg boot identities — the 14 castagna legs, 2026-12-03

## REVISED (the oracle adjudication, 76332fdc8a — the v1 "three binaries" finding is VOID)

The v1 of this file (d0e9662c26) claimed the legs ran three binaries. That finding is REFUTED by
three independent sources, and is hereby withdrawn:

1. DECISIVE: every record's engine_sha256 field (read from /proc/<pid>/exe by ab9_driver.py
   AFTER the requests, reason: null) is 28c318602f3461a5... (fix1) on ALL 14 legs, all records.
2. The harness identity files agree.
3. The LAST "engine started" line before each leg's req0 window is fix1 on all 14 legs.

Root cause of the error: the v1 extraction used grep -m1 (first match), but the leg logs carry
APPENDED rehearsal boot lines — a harness defect (boots append into leg logs; it must stop).
A4-r1's log holds a wt boot at 03:07:20 (rehearsal) and the REAL boot at 05:14:21 (fix1); its
req0 window [14204:33988] starts after the second. The v1 timestamps/batches were rehearsal
artifacts.

THE TRUE IDENTITY: all 14 legs ran fix1 28c31860, ONE flag set, ONE sequential batch
(04:48:52 - 06:11:43). The arms' knobs ride the arm configs (records/<LEG>/<LEG>-tg120k.json):
A4 carries GRID_STRIDE=1 + GY=8, LIVE on fix1 (the engine's own print + /proc environ) —
A4-r1 is interpretable, NOT quarantined; its row keeps only a run-to-run claim (A4-r2 is the
clean replicate).

The two-boot window verdict is UNAFFECTED (both DIV-A1 boots: fix1, want-sha match).
No re-measurement warranted; the B0/F1/F2 gate leg stands.

Side finding (oracle): the wt pin's README source line is wrong (its binary lacks two reads
321023f602 contains) — do NOT reuse the worktree pin.

## The v1 table (binary column WRONG for the five rows marked *) — kept for the record

| leg | binary (per-record engine_sha256) | real boot (2026-12-03) |
|---|---|---|
| A0-r1 | fix1 28c31860 * | in the 04:48-06:11 batch |
| A0-r2 | fix1 28c31860 | as v1 |
| A1-r1 | fix1 28c31860 * | in the 04:48-06:11 batch |
| A1-r2 | fix1 28c31860 | as v1 |
| A2-r1 | fix1 28c31860 * | in the 04:48-06:11 batch |
| A2-r2 | fix1 28c31860 | as v1 |
| A3-r1 | fix1 28c31860 * | in the 04:48-06:11 batch |
| A3-r2 | fix1 28c31860 | as v1 |
| A4-r1 | fix1 28c31860 * (wt 03:07 line = rehearsal) | after 05:14:21 |
| A4-r2 | fix1 28c31860 | as v1 |
| A5-r1 | fix1 28c31860 | as v1 |
| A5-r2 | fix1 28c31860 | as v1 |
| A6-r1 | fix1 28c31860 | as v1 |
| A6-r2 | fix1 28c31860 | as v1 |

## The occupier incident (stands)

The occupier wake naming div-b2/q14-diag was CONFABULATED and was caught before entering the
record; llamacpp-lane content work remains discontinued pending the operator's decision.

---
Provenance: v1 parent-extracted (wrong, grep -m1 over appended rehearsal lines); revised per
oracle-adjudication-binary-confound-2026-12-03.md (76332fdc8a), its three sources
parent-reproduced (all 14 engine_sha256 = 28c31860; A4-r1's two start lines; the window
offsets).
