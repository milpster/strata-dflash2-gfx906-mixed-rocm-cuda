# Oracle re-review - n=4 gate result, round 2

Reviewed: 6ae81fc359 (gate-n4-result-2026-12-04.md revised + journal erratum), against
oracle-review-gate-n4-result-2026-12-04.md (3ddf022864) and the archive.
Method: read-only CPU checks. No boot, no GPU, no :8009, no restore.

## Verdict

**APPROVED.** All nine defects are fixed at the requirement I named, both unnumbered items landed,
and the revision introduced no new error in the report. The measurement and the gate outcome are
unchanged: twelve legs, twelve rc=0, F1 and F2 fail the sha clause, the speed clause is not settled
at n=4.

## D1-D9

| # | requirement | verified in 6ae81fc359 |
|---|---|---|
| D1 | withdrawn claim gone; my arithmetic carried | grep for unsatisfiable / cannot be satisfied / no arm can hold / at any n / more legs only make: **none** in the report. Replacement carries sum(p^2)=0.4375, ~44% per pair, B0-L1 identical across windows (0ea5d1a6/dfbc3bf4, engine 28c31860, prompt c773f0e4, template 1367e0c0, boots 12611/41610 vs 281829), (6/8)^4 = 0.3164 -> 0.32 |
| D2 | B0-L1 in the identical list | report now: B0-L2, F1-L1, F1-L2, F2-L1 differ; B0-L1 and F2-L2 byte-identical. Re-checked against 7fcf722a4a: B0-L1 0ea5d1a6/dfbc3bf4 both windows; B0-L2 317b5816/ade371e2 -> ee4cebc0/ff7406f7; F1-L1 2c7ecaac -> a949bae8; F1-L2 8f725dce -> 4d057a8e; F2-L1 d02d3f77 -> 3d7007e1; F2-L2 2c7ecaac both |
| D3 | 24 files, not six | "24 uncommitted n=2 boot sidecars (four per reused key ...) across the six reused keys" in the table and in the closing paragraph |
| D4 | loadavg 1.77 | "1.43 1.77 3.02" with run log:25 (quiet) and :40 (loadavg); source line 40 verified verbatim |
| D5 | L5 names the right block | L5: per-leg sha column is req1; the within-arm block prints request-0 and request-1 groupings separately |
| D6 | req1 recurrence, two-value set, clause field | B0 req1 dfbc3bf4 L1/L3/L4 + ff7406f7 L2; B0's four cold draws 0ea5d1a6 x3 + ee4cebc0; gate_summarize.py:128 coded on req0; gate-summary.txt:1-2 header mislabel; F1/F2 req0 sets disjoint from B0's (verified) |
| D7 | correct citation | cites gate-summary.txt:18-20; adds the stale-header note (line 17 "two legs per arm" vs the printed "legs 4"; gate_summarize.py docstring lines 11-12) |
| D8 | erratum citation | C1 cites erratum 9d839680d1 with the six ledger values 7169/7125/7119/7115/7112/7285 |
| D9 | restore applied at every spot | s6 table row, s6 prose, s8 item 4, intro ("has reverted"), footer. Live tree verified here: ledger 7 lines, 0 rows dated 2026-12-04, B0-L1 ts 2026-12-03T22:42:01, record shas 0ea5d1a6/dfbc3bf4 |

## The two unnumbered items

- L4: "tps is request-0 generation tps (the engine's request-0 summary line, gate_leg_metrics.py:12);
  walls are the request pair's" - correct, and gate_leg_metrics.py line 12 is that definition.
- Journal erratum: correct. It names both halves wrong ("unsatisfiable" not in the DC report's limits;
  cross-boot equality achievable) and cites the 0ea5d1a6/dfbc3bf4 cross-window equality. No withdrawn
  claim is reintroduced. One pre-existing assertion of the same claim remains at journal:727, inside
  the older "ORACLE REVIEW CLOSED (221915ccf1 -> 661e2dead6)" entry; the revision did not touch it and
  it is not a reintroduction. Journals are append-only here and the new erratum at :848 reverses it,
  so no edit is needed; a forward pointer at :727 is the only cheap improvement if that entry is
  opened again.

## No new error

- Rewritten s5b re-checked against records-repointed: req0 sets B0 {0ea5d1a6 x3, ee4cebc0},
  F1 four distinct, F2 {3d7007e1, 2c7ecaac x2, 688b0981}; req1 recurrence as stated; arithmetic
  (6/8)^4 = 0.3164 rounding to 0.32 holds; the paragraph does not contradict s4's 0.98*s bound.
- The 12 per-leg rows and the verdict block are untouched (diff 3a9334ba26..6ae81fc359: no table or
  verdict line changed; 12 rows present).
- Archive re-verified here: sha256sum -c MANIFEST.sha256 = 237 OK; README.md is outside the manifest
  (0 hits), so the 0d0f507402 note does not break the digest.
- Commit identities cited by the revision all exist and say what is claimed: 0d0f507402 (README
  completeness, docs-only), ff87579883 (archive-script APPROVE-WITH-CHANGES), e56dbf5d4a (restore),
  f6a399b7d1 / eb1e4fe206 (script, guard), 480c5f2118 (six-leg strings), 9d839680d1 (swap erratum).

## Cosmetic, no edit required for the report to stand

- Journal :851/:970/:990 say "~0.32 by chance per pair". 0.32 is the four-leg clause probability
  (all four candidate draws inside B0's two-value set); the per-draw-pair figure is 0.4375, cited two
  lines above. The report itself states it without "per pair". "per (candidate, baseline) arm pair"
  or "per four-leg arm" would be exact if the journal is touched again.
- Report :195 "What the gate needs is every draw staying equal" is loose (B0's own draws differ); the
  parenthetical at :196-197 defines the clause exactly. Optional tightening: "every candidate draw
  landing in B0's reference set".
- s5a cites the docstring as "lines 11-13"; the quoted sentence is line 11 (line 12 continues it).

STATUS: APPROVED - the report may stand as the window's result.
