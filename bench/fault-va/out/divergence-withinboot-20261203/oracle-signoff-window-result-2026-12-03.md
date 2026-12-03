# Oracle sign-off - the revised two-boot result (8447aea47e)

Final gate on window-result-twoboot-2026-12-03.md (348 lines) against the required changes in
oracle-review-window-result-2026-12-03.md (2b80a5555b). Documents only: no GPU, no boot, nothing on
:8009. I re-read the revised report, re-checked each required item against the dumps, the elogs and
the source read sites, and recomputed every number the rewrite introduced.

**Verdict: APPROVE-WITH-CHANGES - two single-number errata only.** All six required changes landed
correctly and no substantive claim moved. Two arithmetic slips were introduced by the rewrite itself
(R1, R2 below); each is a one-token edit and neither affects a verdict, a table row, or a limit.
Apply them and this report is signed off.

## 1. Per-item confirmation

| # | required change | where it landed | status |
|---|---|---|---|
| O1 | carrier narrowed to "the adaptive tier is NECESSARY"; swap = leading carrier, not separated; `--adapt-every 100000` named with generate.cpp:11741 (tier-off) and adapt_async_default.hpp:14 (identity-gate value) | headline verdict (lines 6-9); s3 "What this knob establishes" with the two-variable table; the separating-arm paragraph; s6 provenance rows for both read sites | **LANDED**, and the two-variable table is a better device than my prose |
| O2 | +2 read-tail alignment rule; G3 passing 179/179 + 299/299; 7-row G4 table at the flipped row; "above-ceiling 5.6-10.9" withdrawn | s2.3 opening paragraph (records 0/1 = pos 119914 T=4 and 119918 T=1, round k = segment start + 2 + k); G3 paragraph; G4 table with the flipped-row column; the closing "Correction to the earlier draft ... are **void**" | **LANDED**. I re-verified the table against the dump: all seven aligned records (203/492/726/980/1306/1509/1847), all flipped rows, all margins and all deltas match my re-derivation exactly |
| O2b | 161-row stronger test | s2.3 "The stronger test also passes" | **LANDED**, and the count is right (93 rows from s8 + 68 from s7, shape-matched rounds only) |
| O2c | round-20 clustering = position 119967's 0.0154 margin | s2.3 last paragraph | **LANDED** |
| O3 | cold localisation: records 0-4 byte-equal, record 5 = round 3 (pos 119925) first difference max|d| 0.6977, first committed-id difference at round 20 | s4 localisation table plus the sentence naming the action window as "between round 2 and round 3" | **LANDED** and correct: I re-read both dumps; records 0-4 equal, record 5 max|d| 0.6977, first trace id difference at round 20 pos 119967 |
| O3b | 8b2eb9b4 identified as the FIRST_LOGITS row, not dump record 0 | s2.2 parenthetical and s4 "Precision on the artifact" | **LANDED**, and I verified the identity independently: FIRST_LOGITS .0 (argmax 760, margin 5.8787, sha 8b2eb9b4) == logits-dump record 1 (pos 119918, T=1, argmax 760, margin 5.8787). Exact on all four fields |
| Q3b | 2x2 = 16/17 with the exception at the tier-setting boundary; noise report's "per-launch numeric noise / always-noisy warm path" retracted for the warm path | s4 consequence 2 and the "Retraction owed to the noise report" paragraph; L10 records that the noise report itself still needs the edit | **LANDED** (the retraction is correctly scoped to the warm path, and it correctly leaves the 14-leg table untouched) |
| O5 | print site generate.cpp:26062, not 25193 | s2.4 and the s6 provenance row ("@ 321023f602 (not :25193)") | **LANDED** |
| O6 | 14.3%, not 13% | L1 ("<= 14.3% (95%, rule of three: 3/21)") | **LANDED**; 3/21 = 14.29% |
| O7 | boot-order confound named | s1 confounds row plus a "why order is unlikely" row; also L11 | **LANDED** |
| L8-L10 | added | L8 (n=1 boot-level), L9 (no 100000 arm), L10 (noise report clause standing), plus L11 for order | **LANDED**, all four |

Two things the writer did beyond the list, both correct and both worth keeping: L2 now names the
analysis file's misalignment as the reason the alignment rule must land in analyze_withinboot.py
rather than restating it as a precondition, and L3 separates what was re-checked here (the s3 row)
from what rests on my re-derivation alone (the other six rows and the 161-row test). That is the
honest split and it should survive any further edit.

## 2. The two errata

### R1 (line 131) - the delta/margin floor is 2x, not 5x

> "(delta/margin 5x-332x)"

The maximum is right (s5, send side: 2.9912/0.0090 = 332x). The minimum is not: **s3's reference
side is 0.2636/0.1340 = 1.97x**. Full range over the 14 (send, side) ratios:

| send | ref side | send side |
|---|---|---|
| s2 | 39.2x | 18.6x |
| s3 | **1.97x** | 9.1x |
| s4 | 53.2x | 13.8x |
| s5 | 194x | 332x |
| s6 | 50.1x | 11.1x |
| s7 | 8.6x | 107x |
| s8 | 6.1x | 5.1x |

**Repair:** "5x-332x" -> "**2x-332x**". The claim it supports ("the perturbation exceeds the margin in
both runs") is unaffected; 1.97x still exceeds 1.

### R2 (line 274) - the 2x2 row sums to 18 in a sentence that says 17

> "**The 2x2 becomes 16 of 17** - 7 counters-same/reply-same, 1 counters-same/reply-drift (boot 2),
> 0 the other way, 10 counters-drift/reply-drift."

7 + 1 + 0 + 10 = 18, not 17. The noise report's cells are 6 same/same and 10 drift/drift
(firstlogit-noise-and-counter-correlation s5; I counted the 16 rows again). Adding boot 2 changes
only the counters-same/reply-drift cell, from 0 to 1.

**Repair:** "7 counters-same/reply-same" -> "**6** counters-same/reply-same". Then 6+1+0+10 = 17 and
"16 of 17" is consistent: 16 agreements, one exception, and the exception is the tier setting.

Neither errata touches a table, a verdict, a limit or the next-leg design. They are the kind of slip
a rewrite introduces when a number is carried in prose rather than recomputed.

## 3. Cross-document note (not a repair for this file)

The noise report still calls TESTPREFAULT "the same-boot TESTPREFAULT cold-vs-cold pair"
(firstlogit-noise-and-counter-correlation s5 footnote). My counter-table review (7f5a42b4de) showed
that log spans four "engine started" lines and two pids (2817336 and 3519959), so that pair is
cross-boot. This report is clean on the point - s5 Q1 correctly treats the same-boot double cold
prefill as *not yet run* - but the noise report needs the same edit, and L10 should eventually cite
both documents. Until then, do not cite TESTPREFAULT as the separating measurement.

## 4. What is now settled and what is not

| claim | status after this window |
|---|---|
| the adaptive tier is necessary for the within-boot divergence | **settled** (one flag, 0/21 -> 21/21, same pin/template/protocol) |
| the swap is the carrier, as distinct from the tier-off placement | **open**, and the separating arm is named (`--adapt-every 100000`) |
| token-1 divergence is impossible at the observed margin | **settled** (margins 5.6-5.99 vs deltas <= 1.53; and the cold send's first difference is at round 3, not token 1) |
| flips occur where the perturbation exceeds a thin margin | **settled** on 7/7 flips and 161 shape-matched rows |
| counter equality certifies a reply | **bounded** to within one tier setting (16 of 17, one exception at the boundary) |
| the warm path is per-launch noisy | **withdrawn** for the warm path; the noise report still needs the edit |
| which experts or which layer moves | **open** (G5 unanswered; depth needs a build) |
| the cost of reproducibility | **open** (the B0/F1/F2 keep-gate window, s5 Q2) |

## 5. Verdict

**APPROVE-WITH-CHANGES.** All six required changes landed, correctly and with better structure than
the review asked for; the G4 table, the cold localisation and the 2x2 population are all verified
against the raw artifacts. Two single-number errata remain (R1: 5x -> 2x; R2: 7 -> 6). With those
applied the report is signed off, the two-boot window is closed, and the next GPU leg is the
B0 / F1 / F2 keep-gate window in oracle-review-window-result s8.
