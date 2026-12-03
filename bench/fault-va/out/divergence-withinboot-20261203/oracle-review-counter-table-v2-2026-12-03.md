# Oracle review - the v2 prefill-counter table (fixed keying)

Reviews leg-prefill-counter-table-v2-2026-12-03.md (397 lines) and leg_prefill_counter_table_v2.py
against leg-prefill-counter-table-2026-12-03.md, leg_prefill_counter_table.py and
analyze_withinboot.py:parse_counters. Documents only: no GPU, no boot, nothing on :8009. I re-ran the
v2 script, diffed its pasted output against the run, re-implemented the parse independently, and read
the raw records and elogs for A6-r2, A1-r1, A5-r1 and the whole TESTPREFAULT log.

**Verdict: APPROVE-WITH-CHANGES.** The table is right and I can reproduce it exactly: 16 keys per
leg, A6-r2 = 4 differing keys (not 6), 13 rows unchanged, clean set 5 legs. The prose around it has
four defects, one of which is substantive: the TESTPREFAULT section is not a same-boot comparison and
never was, so the one measurement the noise report still needs is still not done.

## 1. What I verified independently

| check | result |
|---|---|
| script re-run | rc=0, 221 lines, byte-identical to the pasted "Real script output" (diff empty) |
| independent parser (my own, from raw bytes) | 16 keys on all 14 legs; helper differs on 9 legs / 32 key-chunks; experts and tokens identical on every key of all 14 |
| A6-r2 raw values | gpu0 c1-c8 = 10239 8408 8770 9025 9210 9344 **9506 8507**; gpu1 = 6420 5799 5780 **5849** 5826 5931 5814 **4914**. Ref (A1-r1, clean, all 16 equal) gpu0 c7 9507, c8 8501; gpu1 c4 5850, c8 4898. Four value diffs exactly as tabled |
| A6-r2 chunk-major first diff | c1g0 eq, c1g1 eq, c2g0 eq, c2g1 eq, c3g0 eq, c3g1 eq, c4g0 eq (9025), c4g1 5849 vs 5850 -> **gpu1 c4**; gpu-major first = gpu0 c7. Both as tabled |
| A6-r2 chunk-9 counters | at log line 90/94, **after** the prompt line at 81: gpu0 6383/135728/6383 experts 1193; gpu1 4488/96120/4488 experts 575, tokens 534 both. Exactly the wrap table |
| A6-r2 v1 keys | the v2 script's v1 emulation reproduces v1's published 6 (4 value + 2 presence) and every other leg's count 0/7/4/11/7/6/10/12/4/0/0 |
| A1-r1 | all 16 counters equal to ref, sha 0ea5d1a684a4 -> clean, 0 keys. Confirmed |
| A5-r1 "second prompt line moves no key" | prompt lines at line 82 and 88, counters on 2-55; the second is a wrap-up prompt with no counters after it. Claim correct |
| NUL bytes | **0 in all 14 elogs and in TESTPREFAULT** - the slice-then-strip rule is a no-op on this dataset |

So: claim 1 (one row changed, A6-r2 6 -> 4), claim 2 (clean set), claim 3 (16 keys everywhere) and the
per-key values are all correct and reproducible. The remaining findings are about the prose.

## 2. The keying mirrors parse_counters, and that is the right call

The request/pass/relative-chunk logic is line-for-line the same as analyze_withinboot.py:135-182,
including the ordering of the three tests (prompt line, then tokens line, then counter line), the
per-gpu non-advancing-chunk pass split, the (req,pass) first-chunk table, and the tokens-by-absolute-
chunk map. Nothing diverges. Two notes:

| # | note |
|---|---|
| K1 | the **pass rule is inert on this dataset**: later_passes = "-" for all 14 legs, so v2 exercises only the prompt-line rule. The pass rule is inherited correctness, not demonstrated here |
| K2 | tokens_by_chunk is keyed by absolute chunk and never cleared, and a repeated absolute chunk inside a pass would overwrite it. Harmless here (no repeated chunks), but it is a latent coupling if a future boot re-prefills the same absolute chunk |

## 3. Defects in the prose

### D1 (substantive) - TESTPREFAULT is not a same-boot comparison, and never was

Report line 148: "Same boot, records/TESTPREFAULT/, log TEST-PREFAULT-engine.log". That is false, and
the log says so twice:

| evidence | value |
|---|---|
| "engine started" lines in TEST-PREFAULT-engine.log | **4**, at bytes 323 (12:10:53), 30796 (12:26:36), 59229 (12:35:53), 81795 (12:43:22) |
| TESTPREFAULT-tg120k.json mem.engine_pid | 2817336 |
| TESTPREFAULT-tg120k-2.json mem.engine_pid | 2817336 (same boot as tg120k) |
| TESTPREFAULT-tg120k-b2.json mem.engine_pid | **3519959** |

The compared pair is tg120k req0 (window [11446:25098], boot 1) vs tg120k-b2 req0 (window
[41920:57017], boot 2, startup banner at 40110). The "b2" in the name is boot 2. So the row tabled as
"Same-boot cold-vs-cold still diverged" is a **cross-boot** comparison - the same class as the A-arm
16/16 table, not the separating measurement.

Consequence, and it is the important one: the noise report's s6 asks for "a same-boot double cold
prefill with MMQ logging on", and TESTPREFAULT supplies neither half. It has 0 MMQ lines (correctly
noted) *and* it is two boots (not noted). The open question the earlier reviews parked on that
measurement is **still open**, and no document in this directory should be read as having closed it.
The v2 sentence "The MMQ absence does not hide that finding" is true but misleading: the finding it
refers to (cold-vs-cold divergence) is cross-boot, so it was never the thing TESTPREFAULT was run for.

### D2 - the 48 old-format chunk lines are 3 x 16, not 2 x 16, and the third prefill is unrecorded

48 = three cold prefills of the same 119919-token prompt, one per boot that got that far:

| boot | startup banner | prefill chunk lines | in a record? |
|---|---|---|---|
| 1 | 9636 | 11547-21437 (16) | yes, tg120k req0 |
| 2 | 40110 | 42021-51910 (16) | yes, tg120k-b2 req0 |
| 3 | 68542 | 70453-80343 (16) | **no record, and no prompt line** (boot 4 starts at 81795) |
| 4 | 91108 | none | - |

Boot 3's prefill is a third cold sample of the same prompt that no record covers: 16 chunk lines, no
prompt line, so no response sha. The report's "old-format lines = 48" is accurate but unaccounted,
and a reader will read it as two sends. Name the third sample and say it cannot be used (no sha, no
completion) - it is the closest thing in this dataset to a second cold prefill and it is in a
different boot anyway.

### D3 - the wrap read is a wrap-up request, not "the second send"

Report line 111: "A6-r2's second send re-read 535 prompt tokens". The record's second send is the
5-token read, not the 535-token one. The three prompt lines in A6-r2's log are:

| byte | line | which request |
|---|---|---|
| 31425 | prompt 119919 = 0 reused + 119919 read, 516 generated | record request 0 (sha 8fc01e49) |
| 36395 | prompt 120449 = 119914 reused + **535 read**, 383 generated | **neither record request** - a wrap-up request inside request 0's byte window |
| 37930 | prompt 119919 = 119914 reused + **5 read**, 490 generated | record request 1 (sha b08d1723), window starts at 36799 |

So parse_counters' "request 1" is a **segment index**, not the HTTP request index, and the chunk-9
counters belong to request 0's *service* (its wrap-up), not to request 1. The exclusion is still
correct and the 4-key result is unaffected, but the label in the wrap section and the sentence at
line 111 are wrong, and they will mislead anyone who later joins these counters to the record's
requests[].

### D4 - "only one leg has a wrap read inside the request-0 window" is false

Line 92 and line 103. Five of the 14 legs have a wrap-up request; two land inside window 0; one of
those two produced counters:

| leg | wrap-up prompt | inside window 0? | counters? |
|---|---|---|---|
| A5-r1 | 120449 = 120430 reused + 19 read | **yes** (32894 < 33295) | no (19 tokens is below the chunk size) |
| A6-r2 | 120449 = 119914 reused + 535 read | **yes** (36395 < 36799) | **yes**, 2 chunk-9 lines |
| A1-r2 | 120449 = 120430 reused + 19 read | no (34761 > 32065) | no |
| A2-r1 | 120449 = 120430 reused + 19 read | no (76203 > 73510) | no |
| A4-r1 | 120449 = 120430 reused + 19 read | no (36513 > 33988) | no |

The report contradicts itself here: line 95-96 says A5-r1 has two prompt lines in window 0, line 92
says no leg other than A6-r2 has a wrap read in window 0. A5-r1's second prompt line *is* a wrap read
(19 tokens read), it just has no MMQ counters.

Why this matters beyond bookkeeping: **whether the wrap-up lands inside the recorded window is a
timing race**, not a property of the arm. A6-r2 got 535 tokens of wrap because its cache state
differed; the other four got 19. v1's 6-key A6-r2 was therefore luck of timing, and the same error
class could have hit any leg. That is the strongest argument for the fixed keying, and the report
should make it instead of the "only one leg" framing.

### D5 (minor) - the v1-vs-v2 comparison is narrower than the claim

Line 91 claims "same key count, same first-diff cell in both scan orders, same field set", but the
script's DIFF vs v1 block compares only (len(dk1), chunk-major first cell) against (len(dk2),
chunk-major first cell). The gpu-major cell and the field set are not computed there. I checked both
against v1's document by hand and they do match for all 13 rows, so the claim is true - it is just
asserted rather than derived, which is exactly the kind of thing this re-derivation was supposed to
remove.

### D6 (minor) - "maxr finding (carried from v1, unchanged)" is a correction, not a carry

v1's prose said "at gpu0 chunk6 of A3-r1, A4-r1, A5-r1 ONLY maxr differs and groups/ngx agree". That
was wrong for two of the three: v2's own output shows A4-r1 gpu0 c6 groups 9344 -> 9345 and A5-r1
9344 -> 9350 alongside the maxr change. v2 states the corrected version in its parenthetical but
labels the item "unchanged". Say "corrected".

### D7 (minor) - "log decoding: raw byte window sliced first, NULs stripped after"

Listed under "Fixed semantics", but v1's read_window (leg_prefill_counter_table.py:33-38) already
sought first and stripped after, and there are **0 NUL bytes in all 15 logs involved**, so the rule
is a no-op here. Keep it as a precaution; do not present it as part of what was fixed.

## 4. What this changes downstream

| document | effect |
|---|---|
| the noise report's 2x2 (16/16) | **unchanged**. A6-r2 stays counters-drift -> reply-drift (4 keys instead of 6, same cell). The report says "same verdict (dirty), smaller count" but does not state the 2x2 consequence; add one line |
| the clean set (A0-r2, A1-r1, A4-r2, A5-r2) | **unchanged**, and now 13/13 comparisons agree on both metrics (4 clean, 9 dirty; the 5/5 wording counts the reference against itself) |
| the noise report's separating measurement | **still unperformed** (D1). This is the one place the v2 report could have corrected a standing error and did not |
| my two-boot review (2b80a5555b) s5, "run the double cold only if F1 fails to reproduce the baseline sha" | unchanged as advice, but note that TESTPREFAULT is not that measurement, so nothing in the record yet bears on within-boot prefill determinism |
| the 14-leg table as evidence about routing | unchanged: a differing count means the forward pass routed differently, and the A6-r2 correction does not weaken that |

## 5. Missing limits

| # | limit |
|---|---|
| L1 | the pass rule is inert on all 14 legs (K1): v2 demonstrates the prompt-line rule only |
| L2 | the record's per-request byte windows are **not request-aligned**: window k contains request k's lines and the following wrap-up segment (and for A6-r2 that segment's counters). This is a defect in the record producer, not only in v1's parser; future tables should not treat requests[k].elog_start/end as "request k" |
| L3 | TESTPREFAULT spans 4 engine starts and 2 pids (D1); the log is a shared append target |
| L4 | TESTPREFAULT's old format has no gpu tag, so slot0/slot1 is line order. In boot 3 the two per-chunk lines interleave out of order (chunk1, chunk2, chunk1 at 70453/70581/70708), so the mapping is an assumption; in boots 1-2 it holds, and the experts_host magnitude (about 20k vs 30-47k) makes slot identity inferable, but say so |
| L5 | 16 of the 48 old-format lines belong to an unrecorded, incomplete prefill (D2) |
| L6 | the wrap-up request's own response is not in any record, so its 383 generated tokens have no sha and cannot be compared |
| L7 | the table compares only request 0 of each leg; nothing here says anything about later requests, which the DIV window showed to be the noisier path |

## 6. Required changes

1. Retitle and rewrite the TESTPREFAULT section: it is cross-boot (pids 2817336 vs 3519959; four
   "engine started" lines), it is not the noise report's separating measurement, and that measurement
   remains open.
2. Account for the 48 chunk lines (3 x 16) and name boot 3's unrecorded prefill.
3. Fix line 111: the 535-token read is a wrap-up request inside request 0's window, not "the second
   send"; and state that parse_counters' "request" is a prompt-line segment, not the record's request.
4. Fix lines 92 and 103: two legs have a wrap-up inside window 0 (A5-r1, A6-r2); five had a wrap-up at
   all; the position is a timing race. Replace the "only one leg" framing with that argument.
5. Fix line 142: helper_pairs differs on **9** legs (32 key-chunks), not 11 - I counted both from the
   script output and from an independent parse.
6. Relabel the maxr item "corrected", not "unchanged" (D6); drop the NUL-ordering row from "Fixed
   semantics" or mark it a precaution (D7).
7. Extend the DIFF vs v1 block to compare the gpu-major cell and the field set, so the "both scan
   orders" claim is computed (D5).
8. Add L1-L7.

## 7. Verdict

**APPROVE-WITH-CHANGES.** The corrected table is right and reproducible, and the A6-r2 correction
(6 -> 4 keys, the two extra being a wrap-up's chunk-9 counters) is confirmed from the raw bytes. No
row, no first-diff cell and no clean-set member changes. The changes required are all in the prose:
the TESTPREFAULT section must stop calling itself same-boot (D1), the wrap read must be attributed to
the wrap-up request rather than "the second send" (D3), the "only one leg" and "11 legs" counts must
be corrected (D4, D5), and the pass rule must be declared untested on this dataset (L1).
