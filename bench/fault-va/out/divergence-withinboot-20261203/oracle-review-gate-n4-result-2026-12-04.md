# Oracle review - n=4 gate result

Reviewed: gate-n4-result-2026-12-04.md, commit 3a9334ba26 (2026-12-04 05:49:33).
Sources: archive divergence-withinboot-20261203-n4-20261204 (README, VERIFIED.json, MANIFEST,
records-repointed x12, window/gate-progress.tsv, window/logs/gate-summary.txt,
window/logs/gate-legs-n4-run.log, window/configs), the n=2 commit 7fcf722a4a, the DC report and
its review, gate_summarize.py, gate_leg_metrics.py, the journal.
Method: read-only. Every number below was re-read from the named file. No boot, no GPU, no :8009,
no process signals, no restore.

## Verdict

**APPROVE-WITH-CHANGES.** The measurement and the gate outcome stand: twelve boots, twelve rc=0,
twelve distinct engine pids, F1 and F2 fail the sha clause, the speed clause is not settled at
n=4. Five textual defects must be fixed before this file is quoted as current; two of them (D1,
D6) are substantive claims the archive contradicts, and the rest are factual slips. No re-run is
needed and no number in the per-leg table or the arm means changes.

## Item-by-item

| item | result | note |
|---|---|---|
| (a) per-leg table vs ledger and records | PASS | all 12 rows (gen_tps, ttft_s, req1 sha, rss, avail, swap) match window/gate-progress.tsv; the 12 VRAM rows match .mem.max_vram_mib (card2/card3/card4/nvidia0); helper 7145 MiB in all 12; all rc=0; 12 distinct engine pids as listed |
| (b) arm means and deltas | PASS | B0 32.9000, F1 35.9250, F2 36.5500 recomputed exactly; +9.195% -> "+9.19%" and +11.094% -> "+11.09%" correct; spans 2.43 / 5.01 / 4.10% correct. Note the summary prints F1 as 35.92 (2dp); the report's 35.925 is its own value and is labelled as such |
| (c) req0 sets and the two axes | PASS, with D5/D6/D7 | req0 sets verified per record: B0 {0ea5d1a6 x3, ee4cebc0}, F1 4 distinct, F2 {3d7007e1, 2c7ecaac x2, 688b0981}; within-leg equality 8/8 on F1/F2 and 4/4 differing on B0, all verified; p = (5,1,1,1)/8 and sum(p^2) = 28/64 = 0.4375 verified from the DC report s7 item 3. The report keeps the warm read separate from a second cold draw, which is the required reading |
| (d) no overclaims | **FAIL as written** - D1, D6 | the speed-clause arithmetic is right (0.98*s, n >= 9604*s^2, 9-47 legs/arm, all from DC s9 item 1) and "every F1 leg faster than every B0 leg" is true (B0 max 33.2, F1 min 34.7). But s5b asserts the forbidden unsatisfiability claim and gets the mechanism backwards; the archive refutes it. See D1 |
| (e) provenance and limits | PASS, with D2/D3/D9 | archive MANIFEST 237 OK, digest fa139d2e...f9e169e matches VERIFIED.json; 7fcf722a4a is the 57-path allow-list (digest 8f05e2ea...bd7d); archive-script commits f6a399b7d1 / eb1e4fe206 exist; 12 boot json/env/console and 12 sampler consoles in the archive; 18 helper logs. Swap ranges 4062-4300 vs 7112-7285 verified. Two factual errors in s6 (D2, D3) and stale "pending" text (D9) |
| (f) unsupported assertions / moved numbers | **FAIL as written** - D2, D3, D4, D5, D7 | four concrete slips listed below; everything else checked holds (run-log citations :1, :2, :3, :25, :27, :40, :60, :587; template 1367e0c0; prompt c773f0e4 / 663838 bytes; ctx 663838; max_tokens 1024; temp 0; enable_thinking false; engine 28c31860; hlog 1310/1310 x12; config shas f470e80e / bb611cc3 / 1a7921cb) |

## Defects, with the exact edit

### D1 (s5b, lines 176-181) - the unsatisfiability claim, refuted by the archive

The text says "the clause cannot be satisfied by drawing more legs from the same mechanism - more
legs only make the inequality more likely to be observed, not less", and "no arm can hold sha
equality across boots while the prefill path acts per prefill". Both are wrong for the same
reason, and the second is contradicted by a record in this very archive: **B0 is the adaptive arm,
and B0-L1's request-0 and request-1 shas are byte-identical in the n=2 and the n=4 windows**
(0ea5d1a6 / dfbc3bf4; same engine 28c31860, prompt c773f0e4, template 1367e0c0, ctx 663838; boot
12611/41610 then 281829). An arm whose adaptive tier acts during serving did hold sha equality
across boots. That is also exactly what DC s7 item 3 predicts at 0.4375 per pair - equality is
possible and common in a minority of pairs - and the oracle review of that report bans the word
"unsatisfiable".

The mechanism claim is inverted too: more legs make a *FAIL* harder to obtain by luck, and equally
expose an arm that does hold equality. A single cross-boot pair carrying no mechanism information is
right; "cannot be satisfied ... at any n" is not the same statement.

Replace the paragraph with the arithmetic that is already in the report's own s4:

> Therefore: **no arm satisfied the sha clause at n=4.** That is a statement about this draw, not
> about the mechanism. With the DC window's p = (5,1,1,1)/8, two cold draws land equal with
> probability sum(p^2) = 0.4375 (DC s7 item 3), and B0-L1 shows it across windows - its n=2 and n=4
> records carry identical request-0 and request-1 shas on the same engine, prompt and template, in
> two separate boots. What the gate needs is every draw staying equal, and the per-prefill race
> makes that unlikely rather than impossible: the clause as coded (every F1 req0 sha inside B0's
> reference set, gate_summarize.py:128) passes by chance at about (6/8)^4 = 0.32 under the DC
> frequencies. A FAIL at n=4 is therefore weak evidence about F1; more legs make a FAIL harder to
> obtain by luck, and would equally expose an arm that holds equality. The operative reading of the
> F1 sha FAIL in s3 is procedural - F1 does not pass - and it is not evidence that F1 is uniquely
> bad.

The journal carries the same overclaim ("unsatisfiable-by-this-mechanism at any n, exactly as the DC
report's limits state"); the DC report does not say that. Correct the journal line in the same
commit or add an erratum, otherwise the next report inherits it again.

### D2 (s6, lines 196-199) - B0-L1 does not differ from its n=2 counterpart

The text lists B0-L1 among the legs "each differing from its n=2 counterpart". It does not: the n=2
record committed at 7fcf722a4a reads 0ea5d1a6 / dfbc3bf4, identical to the n=4 record. The legs
that differ are B0-L2 (317b5816/ade371e2 -> ee4cebc0/ff7406f7), F1-L1 (2c7ecaac -> a949bae8),
F1-L2 (8f725dce -> 4d057a8e) and F2-L1 (d02d3f77 -> 3d7007e1). F2-L2 (2c7ecaac) is called out
correctly; B0-L1 must join it, not the "differing" list. This is the same fact D1 needs.

Replace with:

> At report time the live window tree held the n=4 records in the six reused directories (B0-L1
> 0ea5d1a6/dfbc3bf4, B0-L2 ee4cebc0/ff7406f7, F1-L1 a949bae8, F1-L2 4d057a8e, F2-L1 3d7007e1).
> Checked against the n=2 records committed at 7fcf722a4a: B0-L2, F1-L1, F1-L2 and F2-L1 differ,
> while **B0-L1 (0ea5d1a6/dfbc3bf4) and F2-L2 (2c7ecaac) are byte-identical across the two
> windows**, so for those two legs the sha alone cannot distinguish them. B0-L1 is the cross-boot
> equality s5b relies on.

### D3 (s6, line 193) - the lost sidecar count is 24, not six

"six **uncommitted** n=2 boot sidecars - configs/boot-<KEY>.json, logs/boot-<KEY>.env,
logs/boot-<KEY>.console, logs/sampler-<KEY>.console for the reused keys" is four files per key
across six reused keys = **24 files**. The README's "What cannot be restored" says six *keys*.
Reword to "24 uncommitted n=2 boot sidecars (four per reused key: configs/boot-<KEY>.json,
logs/boot-<KEY>.env, logs/boot-<KEY>.console, logs/sampler-<KEY>.console) across the six reused
keys".

### D4 (s1, line 33) - loadavg digit

The source (run log:40, and the boot env block, two occurrences) reads 1.43 1.77 3.02. The report
says 1.43 1.75 3.02. One-digit fix; cite run log:40 for it as well as the env block.

### D5 (L5, line 214) - the equality block is not "the warm re-read"

The within-arm equality block prints **both** a request-0 line and a request-1 line per arm
(gate-summary.txt:18-20). Only the per-leg sha column is request 1. Reword to: "the summary's
per-leg sha column is request 1; its within-arm block prints the request-0 and request-1 groupings
separately. This report names req0 and req1 separately in s5 and does not read the ledger column as
a cold sha."

### D6 (s5b, after line 168) - the missing req1 recurrence and B0's own spread

s5b names only the req0 recurrence (0ea5d1a6 3 of 4). The column the per-leg table prints is req1,
and it shows its own recurrence: **dfbc3bf4 in B0-L1/L3/L4, ff7406f7 in B0-L2**. That is the
visible 3-of-4 cross-boot equality in the gate's own table and it should be named as such, not
left implicit. Add after the table:

> The same reading applies to the printed column, which is request 1: B0's req1 is dfbc3bf4 in
> L1/L3/L4 and ff7406f7 in L2, a second observed 3-of-4 recurrence. And B0's own four cold draws
> are not all equal (0ea5d1a6 in three, ee4cebc0 in one), so "sha == B0" at n=4 has a two-value
> reference set, not one value; the clause is coded on req0 (gate_summarize.py:128,
> all(x["req0_sha256"] in base_shas)), while the summary's per-leg sha column is req1 and its
> header line 1 calls that column "request 0" (gate-summary.txt:1-2). The verdict does not change -
> F1's and F2's req0 sets are disjoint from B0's - but the decision variable and the printed column
> are not the same field.

### D7 (s5a, line 148) - the citation is the wrong block

"the summary file prints the same grouping" is not true of s5a's table: the summary prints an
across-leg grouping per arm, request-0 and request-1 as separate lines, not the within-leg
req0-vs-req1 pairing. Drop the clause or replace it with "the summary's lines 18-20 print the
request-0 and request-1 groupings across each arm's legs".

### D8 (C1, line 41) - stale journal quote

The report says "the journal quotes the 12-03 range as 7100-7169". The journal corrected that at
05:50:08, one minute after this report: erratum 9d839680d1 gives 7169/7125/7119/7115/7112/7285 ->
7112-7285. The report's own 7112-7285 is right; cite the erratum instead of the superseded text.

### D9 (s6 line 194, s8 item 4, footer line 238) - stale status

"pending the oracle review of the archive script", "The live-tree restore ... pending", and
"STATUS: pending oracle review" were true at authoring. The archive-script review has since landed
APPROVE-WITH-CHANGES (ff87579883) and the restore was applied (journal e56dbf5d4a); the live tree
again holds the n=2 ledger (7 lines, no 2026-12-04 rows, B0-L1 ts 1796334121). Update the three
places and set the footer to this verdict.

## Source artifacts the report should mention, not defects

- gate-summary.txt line 17 says "within-arm repeat equality (two legs per arm)" and then prints
  "legs 4". gate_summarize.py's own docstring (lines 11-13) still says "the two legs' sha
  equality". Both are the same stale count that 480c5f2118 fixed in gate_legs.sh; the report quotes
  the block as evidence and should say the header is stale.
- gate_leg_metrics.py defines gen_tps from request 0's summary line only; L4's "walls and tps are
  request-level" is looser than the instrument. "tps is request-0 generation tps; walls are the
  request pair's" would be exact.

## What is confirmed and does not change

Twelve legs, twelve boots, twelve rc=0, F1 fails the sha clause, F2 cannot pass by construction,
the +9.19% and +11.09% are point estimates inside a 6.8-13.7% noise floor, 9-47 legs per arm are
needed for the 2% bar, and the per-leg and per-card memory numbers are exact against the archive.
