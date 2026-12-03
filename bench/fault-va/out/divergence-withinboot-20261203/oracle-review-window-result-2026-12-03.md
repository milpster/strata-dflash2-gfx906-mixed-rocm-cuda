# Oracle review - the two-boot result (DIV-A1-LG, DIV-A1-AD0)

Reviews window-result-twoboot-2026-12-03.md (260 lines) against
oracle-redesign-window-knob-2026-12-03.md (59f513a237). Documents only: no GPU, no boot, no
process touched, :8009 not contacted. I re-read the two analysis logs, re-derived the load-bearing
numbers from the two dumps on /home, and re-read the read sites at 321023f602.

**Verdict: APPROVE-WITH-CHANGES.** The experiment and the PASS are sound: one flag, same pin,
same template, same protocol, fresh cache; 0/21 -> 21/21. The conclusion needs one word narrowed
("the adaptive tier", not "the swap"), and s2.3 of the report is wrong on its own terms: G3 did
not fail, and the G4 split is an artifact of a 2-record misalignment. Corrected, the near-tie
prediction holds 7 of 7, not 3 of 7.

## 1. Q1 - is the causal inference sound?

**Yes for necessity, not yet for the named mechanism.**

| fact I re-checked | result |
|---|---|
| config diff LG vs AD0 | args: +--adapt-every 0 only; env keys identical, only the three per-boot artifact paths differ (spectrace, firstlogits, logits dump) plus the cache dir and log path; both caches fresh (generations=0) |
| pin, helper, template, protocol | identical (identity.txt:5-7 in both; template 1367e0c0; 8 sends, 1 cold + 7 warm) |
| boot 1 | 8/8 distinct replies, 0/21 warm-warm first-logits byte-equal |
| boot 2 | 1 reply (2c7ecaac), 21/21 pairs and 303/303 records byte-equal |

So "disabling the adaptive tier removes the within-boot divergence" is measured, not inferred.
What the arm does **not** isolate: --adapt-every 0 disables the whole tier
(adaptive = adapt_every > 0 && adapt_swaps > 0, generate.cpp:11741), and the placement state
changes with it - 1.97 CPU experts/layer-window constant vs 0.48-0.99 average with the tier on
(report s3). The report notes that difference and still attributes to "the swap". Two variables
moved: the swap schedule and the tier-off placement. The report's own sentence "it does not
remove CPU experts - it fixes them at a higher count" is the evidence that they are not separated.

**Required wording:** "the adaptive tier is necessary for the divergence" (measured), and "the
swap is the leading carrier" (not yet separated). The separating arm is --adapt-every 100000:
the tier stays on (so the initial placement is the tier-on one), but no swap round fires in a
~300-round send. That is the value the source's own identity gates use
(adapt_async_default.hpp:14, "The identity gates run with --adapt-every 100000"). It is also the
only candidate that can plausibly satisfy the keep-gate's sha clause, because 0 changes the
cold reply (2c7ecaac vs the baseline 0ea5d1a6) while 100000 should keep the initial placement.

**Confound the report does not name:** boot 2 ran second. One boot per arm cannot exclude an order
/ page-cache effect. It is unlikely (boot 1 reproduces the earlier DIV-A1 0/21), but it belongs in
the limits, not in "confounds: none named".

## 2. Q2 - the G4 split: artifact, not a second mechanism

**The G4 table is misaligned by two records, and it reads the wrong row.** The dump carries two
read-tail records per request (pos 119914 T=4 and pos 119918 T=1, the 5-token read split 4+1), so
for every send **round k = record (segment start + 2 + k)**. Proof, exact and cheap:

| check | result |
|---|---|
| record 2 (pos 119919, T=5) row argmaxes | 1156, 682, 3766, 264, 1546 |
| spec-trace round 0 committed ids | 1156, 682, 3766 |
| G3 on the aligned mapping, send 1 / send 2 | **179/179 and 299/299 rounds agree** (pos, T and last committed id) |

So G3 passes; it "failed" only because record 0 was compared to round 0. The report then read the
G4 margin at nominal record k = segment + k, i.e. round k-2, and at the record's last row rather
than the row that flipped. Re-derived from the dump, all seven splits are the same event:

| send | first id split | aligned record (pos, T) | flipped row | margin s1 / send | max abs delta at that row | delta / margin |
|---|---|---|---|---|---|---|
| s2 | r20 | 203 (119967, 3) | 2 | 0.0154 / 0.0325 | 0.6041 | 39x / 19x |
| s3 | r8 | 492 (119938, 4) | 0 | 0.1340 / 0.0290 | 0.2636 | 2x / 9x |
| s4 | r1 | 726 (119922, 5) | 1 | 0.0091 / 0.0352 | 0.4844 | 53x / 14x |
| s5 | r20 | 980 (119967, 3) | 2 | 0.0154 / 0.0090 | 2.9912 | 194x / 332x |
| s6 | r20 | 1306 (119967, 3) | 2 | 0.0154 / 0.0694 | 0.7707 | 50x / 11x |
| s7 | r29 | 1509 (119995, 3) | 2 | 0.0660 / 0.0053 | 0.5695 | 8.6x / 107x |
| s8 | r38 | 1847 (120022, 3) | 2 | 0.1158 / 0.1395 | 0.7042 | 6x / 5x |

Every flip is a thin-margin flip at the flipped row, and the perturbation at that row exceeds the
margin in both runs. The report's "above ceiling 5.6-10.9" margins are the wrong record's last row
(e.g. its s3 0.2728 is record 490 = round 6; the round-8 record is 492).

**The stronger test, and it passes:** over the pre-split rounds of s7 and s8 (161 committed rows
compared where the window shapes match), **0 rows flipped while max abs delta < margin**, and every
observed flip had delta >= margin. That is the near-tie prediction in its exact form, and it is
falsifiable - it just was not tested. Note what makes the "above ceiling" sites look thick: all
three round-20 splits (s2, s5, s6) are the same position 119967, whose committed-row margin in s1 is
0.0154; the round-20 clustering is a thin-margin position in the prompt, not a special round.

**Answer: no second mechanism.** The swap perturbs every row by <=0.6 (one 2.99 outlier) and only
rows with margin below that flip; the flip row need not be thin before the perturbation only if the
perturbation is larger than the margin, which is exactly what is measured.

Required change: replace s2.3's G3/G4 paragraphs and the "refuted as a universal rule" sentence
with the aligned table; add the alignment rule to analyze_withinboot.py and make the G3 check
(last committed id == argmax at row len(ids)-1) a hard gate, since it passes exactly.

## 3. Q3 - the two new findings

### (a) Cold logits equal, cold reply different: the action window is round 3, not "after the first window"

Both dumps are on disk, so the cold send can be localised exactly. Records 0-4 are byte-equal
across boots; **record 5 (round 3, pos 119925, T=5) is the first difference, max abs delta 0.6977**.
The committed ids agree through round 19 and first differ at **round 20 (pos 119967)** - the same
thin-margin position as the warm splits. So the adapt path's action window is "between round 2 and
round 3 of the cold send", and its first committed consequence is at round 20.

Two precisions the report should carry: the artifact 8b2eb9b4 is the FIRST_LOGITS dump, which is
dump record 1 (pos 119918, T=1, the first-token logits), not record 0 - that is why "first window"
and "token 1" are the same thing here; and "later in the decode" understates a fact that was in
hand. The report's reading (adapt acts after the first window, not at token 1) is correct.

### (b) 16/16 counters with a different reply: the 2x2 gains an exception, and the "same-arm" justification is wrong

The noise report's 2x2 is **not** over same-arm comparisons: its 16 rows include A2-r1 vs A0-r1,
A3-r2 vs A0-r1, A4-r1, A5-r1, A6-r2 and so on (firstlogit-noise-and-counter-correlation s5). Boot 2
is a 17th cold comparison with counter evidence: counters 16/16 identical to A1-r1, reply 2c7ecaac
vs 0ea5d1a6. So the 2x2 becomes **7 same / 1 same-counters-drift-reply / 0 / 10 = 16 of 17**, one
exception, and the exception is the adaptive-tier setting. The direction "counter drift => reply
drift" survives 10/10; the direction "counter equality => reply equality" now has a boundary.

Correct bound: counter equality certifies the **prefill fingerprint within one tier setting**; it
does not certify generation, and it does not cross the tier setting. That is a narrower statement
than "same arm", and it is the one the fix has to respect.

**A retraction the report owes the noise report:** its s6 reads the within-boot warm divergence as
"per-launch numeric noise on the cache-resume path". Boot 2 shows 21/21 warm-warm pairs byte-equal
across seven separate HTTP requests with the tier static. The warm path is not per-launch noisy; it
is tier-schedule-driven. The noise report's "always-noisy warm/decode path" must be withdrawn or
conditioned on the tier changing. Nothing in the 14-leg table moves.

## 4. Q4 - G5 dead: correct outcome, wrong line, and not worth a window

I verified the outcome independently: no "routed experts per window width" and no "GPU stages per
window width" in either elog, in either boot console (logs/boot-DIV-A1-*.console, 256 B each, two
launcher lines) or in the launcher logs (logs/prod-swift15-...-20261203-20*.log). The print is
generate.cpp:26062 (stdout printf, gated on route_stats_report() non-empty, which needs
rs_on_ from verify.cpp:1147) - **not** 25193-25203, which is the verifier setup. The conclusion
stands, the citation does not.

Worth a dedicated window? **No.** The carrier is established causally; routing evidence would only
name which experts moved, and the logits dump already gives the consequence. The cheap move is to
capture the engine's stdout into the elog in the boot path (one redirect) and let the next leg
produce ROUTE_STATS and VERIFY_PROFILE for free. Do not spend a boot on it.

## 5. Q5 - the single next measurement

The gate as written (castagna window record: "keep gate >= +2.0% gen_tps with the completion sha
byte-equal to A0's, memory fields beside every rate") **cannot pass a pure reproducibility fix**:
--adapt-every 0 changes the completion sha by construction, so it fails the sha clause before
speed is considered. The leg's job is therefore to price the fix and to test the one arm that can
satisfy both clauses, not to "pass".

Design (one boot window, operator regime unchanged: template 1367e0c0, greedy temp 0, n=2 legs/arm,
tg120k ctx 663838, engine :8009, ledger sha-guarded):

| arm | config | purpose | prediction |
|---|---|---|---|
| B0 | A1.json (tier on, default) | reference for tps and sha | cold reply 0ea5d1a6; 0/21 warm-warm |
| F1 | A1 + --adapt-every 100000 | tier on, no swap round fires: separates swap from tier-off placement; the promotion candidate | cold reply 0ea5d1a6 (same initial placement); 21/21 warm-warm byte-equal |
| F2 | A1 + --adapt-every 0 | the measured arm; prices the full tier-off | 2c7ecaac; reproducible within the boot |

Per leg: gen_tps, ttft, completion sha, and the memory fields the operator requires
(max_rss_mib, min_avail_mib, max_swap_used_mib, per-card max_vram_mib) beside every rate; two legs
per arm so the within-arm repeat sha is itself a measurement. No logits dump in this leg (it costs
the per-window sync and ~8 GB; sha and repeat equality are the metrics). Capture engine stdout.

Reading: F1 passes the gate only if gen_tps >= B0 + 2.0% **and** sha == B0's; F2 cannot pass it and
is the cost bound. If F1 is sha-equal and reproducible, the tps delta is the price of
reproducibility and the operator decides whether the gate applies to a correctness fix. If F1 is
*not* sha-equal, the swap/placement separation is unresolved and the double-cold measurement below
becomes the next step, not this one.

**The double-cold question:** boot 2's 16/16 counter match to A1-r1 under a static tier is strong
evidence that A1-r2's prefill drift is tier-schedule-driven, but it is not the separating
measurement (one cold prefill per boot, and the arms differ). It is no longer on the critical path:
run the same-boot double cold prefill (cache bypass, MMQ logging on) only if F1 fails to reproduce
the baseline sha. Cost if run: one extra cold send (~4.5 min) inside the F1 boot.

## 6. Q6 - overreach and missing limits, with line refs

| # | line | problem | correction |
|---|---|---|---|
| O1 | :96-99 | "G3 FAILED ... voids G2's round reading" | G3 passes 179/179 and 299/299 on the +2 read-window offset; the mapping is exact |
| O2 | :105-128 | G4 table and "refuted as a universal rule" | table is two records early and reads the last row; corrected: 7/7 thin-margin flips, delta >= margin every time |
| O3 | :136-139 | "the adaptive CPU-expert swap is the carrier" | the arm disables the tier (generate.cpp:11741) and changes the placement; say "the adaptive tier", and add the 100000 arm |
| O4 | :206-207 | "the 2x2 ... is over same-arm comparisons" | it is over all 16 cold comparisons including cross-arm; boot 2 makes it 16/17, one exception, at the tier-setting boundary |
| O5 | :142 | "generate.cpp:25193-25203" | the print is 26062; 25193 is verifier setup |
| O6 | :254 | "<= 0.13 (95%, rule of three on 21 pairs)" | 3/21 = 14.3% |
| O7 | :20 | "confounds: none named" | boot order is unnamed; add it |

Missing limits: (L8) no second adapt-off boot, so the boot-level determinism claim is n=1 while the
within-boot 21/21 is a real bound; (L9) no --adapt-every 100000 arm, so swap vs placement is
unseparated; (L10) the noise report's "per-launch numeric noise" reading is left standing although
this window contradicts it for the warm path.

## 7. Required changes before this report is final

1. Recompute s2.3 with the +2 offset and the flipped row; delete "refuted as a universal rule".
2. Narrow s3 to "the adaptive tier is necessary"; name the two moved variables; add the 100000 arm.
3. Rewrite s4 consequence 2 (2x2 population, 16/17) and add the noise-report retraction.
4. Fix the G5 citation to generate.cpp:26062 and state that no captured stream has the output.
5. Fix the rule-of-three number; add the boot-order confound and L8-L10.
6. Add the alignment rule and the hard G3 gate to analyze_withinboot.py (fixer, CPU only).

## 8. The next GPU leg (executable, <=10 lines)

1. One boot window, engine :8009, pin 28c31860 unchanged, template 1367e0c0, greedy, tg120k ctx 663838.
2. Capture the engine's stdout into the elog (one redirect) so ROUTE_STATS/VERIFY_PROFILE land.
3. Arms: B0 = A1.json; F1 = A1 + --adapt-every 100000; F2 = A1 + --adapt-every 0; n=2 legs each.
4. Per leg record gen_tps, ttft, completion sha, max_rss_mib, min_avail_mib, max_swap_used_mib, per-card max_vram_mib.
5. Also record the two legs' sha equality per arm (reproducibility is the point, not just the rate).
6. Expect B0 = 0ea5d1a6, F1 = 0ea5d1a6 and 21/21, F2 = 2c7ecaac and 21/21; anything else is the finding.
7. F1 is the promotion candidate only if sha == B0's and gen_tps >= B0 + 2.0%; report F2 as the cost bound.
8. Do not run the double-cold separating measurement unless F1's sha differs from B0's.
9. No logits dump in this leg; no FIT17 build; nothing on :8009 outside the window.
10. Report tps with its memory fields beside it; a reproducibility claim is never reported apart from its cost.
