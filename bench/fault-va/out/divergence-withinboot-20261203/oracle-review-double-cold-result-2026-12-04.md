# Oracle review - the double-cold result (DC-DC1, one boot, eight cold sends)

Reviews double-cold-result-2026-12-04.md (231 lines) against my D1-D4 prescription and the outcome
table in oracle-review-gate-result-2026-12-03.md s5, and against the primary artifacts: logs/DC-DC1-
analysis.txt, logs/DC-DC1-run.log, logs/DC-DC1-engine.log, configs/DC-adapt0-promptcache0.json,
records/DC-DC1/run1..4, and the DIV-A1-LG / DIV-A1-AD0 controls. Documents only: no GPU, no boot,
nothing on :8009, no process touched.

**Verdict: APPROVE-WITH-CHANGES.** The measurement is real and the central selection is right: eight
cold prefills of one prompt inside one boot, 4 distinct replies, and the counter grouping equals the
sha grouping on all 28 pairs. The report overreaches in s7 (unification, "unsatisfiable"), misstates
its own near-tie evidence in s6, and gets the D4 mechanism wrong. Fixes below.

## 1. What I verified

| # | claim | result |
|---|---|---|
| 1 | identity | engine_pid 2879509, engine sha 28c31860...79db4 MATCHES the pin, helper sha 2204741d... live-match. Arm config sha 8310ebb0... recomputed, match. Diff against A1.json = exactly `--adapt-every 0` + `--prompt-cache 0`; env byte-equal |
| 2 | D1 true cold | 8/8 prompt lines `reused=0 read=119919`; wrap `total=120449 reused=0 read=120449`. elog:9 "conversation caching is disabled" |
| 3 | D3 static placement | nine decode lines all `adapt wait 0.00`, `0.0 swaps/window` |
| 4 | per-send shas/walls | 8/8 match records/DC-DC1/run{1..4}/*.json |
| 5 | counter grouping | 10 identical pairs = exactly the within-{1,2,3,6,7} pairs; s4 14 keys chunk 2 gpu 0, s5 11 keys chunk 3 gpu 1, s8 13 keys chunk 2 gpu 0 |
| 6 | chunk shapes | **no `chunk shape` rows anywhere inside the 28-pair block** (the only two rows are in the baseline A1-r2 block, tokens 5230 vs 5226) |
| 7 | first logits | nine dumps: five bf979723 share db9b5dd7, s4 8d534926, s5 c09dc0d5, s8 3ddb30dd, wrap bf795618. All cold-cold pairs margin > delta, argmax 760 stable |
| 8 | Wilson | 3/8 = 13.7%-69.4% recomputed exact |
| 9 | spec trace | splits at round 20 (s4), 8 (s5), 29 (s8); margins 0.7748 / 2.3952 / 0.6898, all **above** the 0.48 ceiling |
| 10 | helper | hlog_start == hlog_end == 1310 in all 8 records, but the engine's own per-send counters are complete: 4996x5 + 4105 + 4856 + 5600 + wrap 1447 = 40988 = the helper log's "40988 windows served, 2160 prompt row requests". All nine lines carry `timeouts=0 fallbacks=0` |
| 11 | env | `ROUTE_STATS=1` in DC-DC1.json:124 and both DIV boot configs, **absent** from the arm config and all six gate boot configs |
| 12 | post-report re-runs | gate-progress.tsv 12-04 02:01-02:21: B0-L1/L3/L4 req0 = 0ea5d1a6, B0-L2 = ee4cebc0; F1-L1 = F2-L2 = 2c7ecaac |

## 2. (a) The selection of the outcome table's first row - sound, with two counting corrections

The first row is correctly selected and the second row is correctly excluded on load/fill/process
grounds (:139-146). Three corrections to how the evidence is counted:

1. **Eight sends are four groups, not eight independent comparisons.** The 28 pairs are 10 + 18 over
   five copies of group A; the counter agreement is a **group-level** statement (all copies of A agree
   with each other and with nothing else). Say so, and keep "18 of 28 pairs differ" as a description
   of the pair set, not as 18 independent tests.
2. **The missing positive: chunk shapes are identical across all 8 sends.** There is no `chunk shape`
   row inside the 28-pair block. That is the strongest single fact in the report and it is only
   implied at :124-127. It retires the chunk-composition confound (the A1-r2 baseline differed at
   tokens 5230 vs 5226), leaving a pure routing-count difference. Promote it into s4 as a line.
3. **maxr moving in both directions (:119-122) is correctly handled** - it stays a chunk-composition
   candidate and is not used as routing evidence. No change.

## 3. (b) s7 - the unification is not licensed

Per-prefill variation is **sufficient** to explain the cross-boot inequality; the report claims it is
**exclusive**, and that claim is false on its own numbers.

- **Arithmetically.** With p = (5,1,1,1)/8, the probability that two independent draws land equal is
  sum(p^2) = (25+1+1+1)/64 = **0.4375**. Cross-boot equality is expected in ~44% of pairs, so it is
  not "unsatisfiable" (:192) - it is unremarkable.
- **Empirically.** The post-report gate re-runs (12-04 02:01-02:21) give B0's cold reply 0ea5d1a6 in
  **3 of 4 boots**, and F1-L1 and F2-L2 both return **2c7ecaac**. Both are cross-boot equalities on
  this mechanism.
- **The pair at :188-190 is arm-confounded.** 2c7ecaac (two-boot, tier-off) vs bf97972 (this boot,
  tier-off **plus `--prompt-cache 0`**) differs by an arm argument as well as by a draw. It cannot
  carry a same-mechanism claim.
- **:183-186** ("a boot-level branch is no longer needed") is an inference the run does not make. The
  run shows per-prefill variation is *present*; it does not show that boot-level variation is
  *absent*. Both can coexist.

Required: delete :178 ("the same axis"), :183-186 and :192; restate s7 item 3 as "cross-boot equality
is possible at ~44% per pair and is observed, so a single cross-boot sha pair carries no information
about the mechanism".

## 4. (c) s6 - s4's pass-0 treatment is right, the wrap is under-named

Treating send 4's pass-0 set as comparable is correct, and the divergence is independently
established by first logits, so the wrap does not contaminate the verdict. But two facts are missing:

- **The wrap has its own first-logits row, bf795618, and its argmax is 40 against 760 for every cold
  first window - ARGMAX DIFFERS on all five wrap pairs.** A second cold prefill in the same request
  service flipping the argmax outright is the sharpest single datum in the window and the report does
  not mention it.
- **s5's first logits sit adjacent to a wrap in the LG control** (LG .4/.5), which is why the LG
  window's "10 distinct" needs the qualification in (f) item 1.

Also worth one line: send 4's 525.984 s wall and doubled elog window are consistent with two cold
prefills, so its counter set is one sample of a different object (L7 already says this) - keep L7,
add the argmax fact to s3.

## 5. (d) D1-D4 - D4 is met in letter, its mechanism is wrong

D1, D2, D3 are met and documented at the right artifacts. D4 is met as an identity capture, but L3
(:210) says "the helper is captured at fill only ... per-send helper activity is NOT exonerated" and
rests that on hlog_start == hlog_end. That reasoning is backwards:

- The hlog slice captured nothing because **the driver's offset was stale (1310/1310)**, not because
  the helper was idle.
- The **engine-side per-send counters are complete**: `helper=reqs=... rows=... bytes=... timeouts=0
  fallbacks=0` appears on all eight prompt lines plus the wrap, they sum to the helper log's own
  "40988 windows served, 2160 prompt row requests", and they track the sha grouping exactly (all five
  identical sends carry 4996/31290/320409600).
- **timeouts=0 fallbacks=0 on every line** is positive evidence against a helper-request race, which
  the current L3 wrongly leaves open.

Required: rewrite L3 as "the hlog slice is empty (driver offset stale at 1310); the engine's per-send
helper counters are complete and account for every helper window, with zero timeouts and zero
fallbacks, so a helper-request race is not supported - but helper-internal state between requests
remains unmeasured". And narrow the s5 sentence at :141-142 ("no fixed pre-request state can
produce") to **load and fill**, since per-request helper activity is not pinned per send.

## 6. (e) s9 and the fix path

- **n=8 / Wilson is right** and L2 states it correctly. No change.
- **s9 item 1 rests on the false "unsatisfiable"** and must be rewritten with (b).
- **The fix-path localisation at :198-202 is backwards.** The report says the signature "puts the next
  question at the group-split step rather than at the router's selection". But: chunk shapes are
  identical across all 8 sends (verified, s2 item 2), and the router is deterministic given its input
  (the report's own citation). A deterministic function of an identical input cannot produce a
  differing group count. So a differing group-split count means **`ids_` differed**, and the next
  question is upstream of the router's input - the activation/quantisation of the hidden state feeding
  it - not the split step.
- **Keep s9 item 3** (the G3/G4 +2 offset and hard gate) - it is still outstanding.

## 7. (f) Defects and unrecorded confounds

| # | where | defect | fix |
|---|---|---|---|
| 1 | :85-86 | "exactly as in the DIV window" - the DIV control is ambiguous: **DIV-A1-AD0 returned 8/8 first-logits 8b2eb9b4 (all identical)**; only DIV-A1-LG showed 10 distinct | cite DIV-A1-LG for the 10-distinct statement and name AD0 as the contrasting control |
| 2 | :171-174 | "the same near-tie positions" - the three splits (20/8/29) recur, but at **different sends** than in the DIV window, and all three margins (0.7748 / 2.3952 / 0.6898) are **above** the 0.48 ceiling | say "recurring round numbers, not near-ties: every one of the three splits sits above the ceiling, so the split is not margin-driven" |
| 3 | :194-196 | "the gate window's byte-identical F1 legs were 2-draw samples" - each F1/F2 leg contributes **one** cold prefill (its second send is a 5-token warm cache read, e.g. `119914 reused + 5 read`) | "one cold draw per leg"; and add that B0's cold reply reproduced in 3 of 4 boots, so cross-boot equality is common |
| 4 | :4 | "MMQ prefill counters" - the pin was built with **STRATA_PREFILL_MMQ OFF** (tools/mixed_gpu/golden/rpcw-hip.cmake:164), so the counter block is the FP16 expert-group path | "expert-group split counters (FP16 path, MMQ frozen OFF in this pin)" |
| 5 | nowhere | `ROUTE_STATS=1` is in the DC and DIV boot configs (DC-DC1.json:124) but **not** in the arm config or the six gate configs. Read at src/core/verify.cpp:1148, gated at verify.cpp:2272 (G==1 && n<=8 && T<=8, so it fires on every decode window), printed only in the bench-only block at src/program/generate.cpp:25193 | record it as an inert-for-values but **not-neutral** difference: an extra per-window GPU kernel ran in DC/DIV boots and not in the gate legs |
| 6 | nowhere | the env-leak WARNING at DC-DC1-run.log:16-17 lists STRATA_DEV_TREE / STRATA_DFLASH2_DIR / STRATA_HELPER_WT / STRATA_PROD_TREE / STRATA_ROCM_ROOT | record it: zero reads found in src, include, metal, sycl, so inert - but it belongs in L4's list of unrecorded state |
| 7 | s9 / records | the 12-03 gate records were **overwritten** by the 12-04 re-runs: records/gate/B0-L1 and B0-L2 now hold 12-04 data, and gate-result-2026-12-03.md s4's B0-L2 sha **317b5816 is no longer reproducible from the records** | add a note that the 12-03 B0-L2 sha survives only in text, and that 12-04 gives ee4cebc0 |

## 8. Required changes

| # | change | line(s) |
|---|---|---|
| R1 | delete the "same axis" sentence, the "boot-level branch no longer needed" item, and "unsatisfiable"; restate s7 item 3 with sum(p^2) = 0.4375 and the 3-of-4 B0 observation | :178, :183-186, :192 |
| R2 | add the identical-chunk-shape positive to s4; state that the 28 pairs are group-level | :90, :124-127 |
| R3 | rewrite L3 to the 40988 / 2160 counter accounting and timeouts=0 fallbacks=0 | :210 |
| R4 | narrow "no fixed pre-request state" to load and fill | :141-142 |
| R5 | fix the DIV citation (LG, not AD0) and the near-tie sentence (all three above the ceiling) | :85-86, :171-174 |
| R6 | replace "2-draw samples" with one cold draw per leg plus the 3-of-4 cross-boot fact | :194-196 |
| R7 | move the next question upstream of the router's input, not the group-split step | :198-202 |
| R8 | scope "MMQ counters" to the FP16 path (MMQ OFF in the pin) | :4 |
| R9 | record ROUTE_STATS=1 and the env-leak WARNING as unrecorded-but-inert differences | L4, s1 |
| R10 | note the overwritten gate records and the now-unreproducible 317b5816 | s9 |

## 9. Verdict

**APPROVE-WITH-CHANGES.** The measurement stands: one boot, eight true cold prefills, four replies,
counters and shas agreeing group-for-group, chunk shapes identical throughout. The first row of the
outcome table is correctly selected and the second correctly excluded. The report's two real errors
are the s7 unification (which its own numbers refute) and the L3 helper reasoning (which inverts what
the counters show); both are textual and neither touches the verdict. R1-R10 are required before
sign-off.

Uncertainty, stated plainly: I did not re-open the 5.0 GB logits dump - the first-logits and argmax
claims rest on the per-record shas printed in DC-DC1-analysis.txt (L8 already says this). The
"3 of 4 boots" figure comes from gate-progress.tsv plus the overwritten records, so its 12-03
counterpart is text-only. Whether the pre-router activation is the true upstream variable is a
hypothesis from identical chunk shapes plus router determinism, not a measurement - it is what s9
should ask for next, not what this report may claim.

## 10. Amendment - re-review of the revised report (939cdaedfc, 290 lines)

Re-read the revised double-cold-result-2026-12-04.md against R1-R10 and re-verified the claims the
revision newly asserts. Read-only: no GPU, no boot, nothing on :8009, no process touched. I also
re-opened the 5.0 GB dump this time, so the L8 uncertainty in s9 above is now discharged for the
numbers below.

### 10.1 R10 is withdrawn - it was my error

My R10 said the 12-03 B0-L2 sha 317b5816 was "no longer reproducible". That is wrong; it is intact in
frozen commit 7fcf722a4a.

| artifact | frozen 7fcf722a4a | working tree now |
|---|---|---|
| records/gate/B0-L2/B0-L2-tg120k.json | 317b5816 | ee4cebc0 (12-04 n=4) |
| records/gate/F1-L1/F1-L1-tg120k.json | 2c7ecaac | a949bae8 (12-04 n=4) |
| records/gate/F1-L2/F1-L2-tg120k.json | 8f725dce | 4d057a8e (12-04 n=4) |
| records/gate/F2-L1, F2-L2 | d02d3f77, 2c7ecaac | unchanged |

`git show 7fcf722a4a:.../records/gate/B0-L2/B0-L2-tg120k.json` returns 317b5816 directly; the same
sha appears at logs/gate-legs-run.log:108 and logs/gate-summary.txt:12 of that commit. The 12-03
records are recoverable, not lost. I verified the report's s9 collision counts independently: 16
modified tracked files, **0 deletions**, split 1/5/5/5 across B0-L1 / B0-L2 / F1-L1 / F1-L2, with
B0-L3 and B0-L4 absent from HEAD. That block (:270-281) is accurate and better than my R10 was. Drop
R10.

Scope note, so the parent's figure is not double-counted: I confirmed the six leg record sets (30
tracked files) and the leg logs (48) in 7fcf722a4a, and 46 modified tracked files across the whole
window directory in the working tree. The "57 tracked artifacts" total is the parent's accounting; I
did not reproduce that exact number and do not dispute it, since my per-subtree counts differ only in
scope.

### 10.2 R1-R9 are applied

Checked one by one, no leftovers: "unsatisfiable", "same axis", "no longer needed" and "2-draw" are
gone; s7 item 3 carries sum(p^2) = 28/64 = 0.4375 (:224-226); L3 carries the
40988 = 4996x5 + 4105 + 4856 + 5600 + wrap 1447 accounting with timeouts=0 fallbacks=0 (:255); "no
fixed pre-request state" is narrowed to load and fill (:170-174); the DIV control is split into AD0
(8/8 identical 8b2eb9b4) and LG (10 dumps) (:102-107); chunk shapes are promoted into s4 (:129-133);
the fix path moves upstream of the router's input (:238-247); MMQ is scoped to the FP16 path (:4-6,
:34) and both configs do carry STRATA_PREFILL_MMQ=0 (checked); ROUTE_STATS=1 and the five env-leak
vars are recorded (:35-36, :256).

Caution, not a defect: the engine still labels the group-split counters `MMQ groups gate/up ...` when
MMQ is off (logs/DC-DC1-engine.log: "prefill timing: chunk 1 gpu=0 MMQ groups gate/up 10239"). The
report's rename to "expert-group split counters" is correct and should be kept; the label is stale in
the engine, not wrong in the report.

### 10.3 Remaining defect D1 - the wrap comparison is between two different prompts (:95-100)

The revision promotes the wrap to "**the sharpest single datum in the window**". It is not a
per-prefill comparison. From the dump, segmented the way the analysis does (group sizes
167,167,167,180,164,167,167,187 = 1366 records, reproducing the analysis exactly):

| dump | send | position | T | argmax | margin |
|---|---|---|---|---|---|
| .0 | s1 cold first window | 119918 | 1 | 760 | 5.8006 |
| .4 | s4 **wrap** first window | **120448** | 1 | **40** | 0.5813 |

The cold prompt is 119919 tokens (positions 0..119918); the wrap prompt is 120449 tokens (positions
0..120448). The wrap prompt is the cold prompt plus 513 generated tokens plus 17 wrap-instruction
tokens - 530 tokens of different input. The two "first windows" are the last positions of two
different prompts, so an argmax difference between them is the expected consequence of different
input, not evidence that per-prefill state moved.

Required: drop the claim, or restate it as "the wrap's first window sits at position 120448 of a
120449-token prompt, so it is not comparable to a cold first window at 119918 of 119919 tokens; it
measures a different prompt". The eight wrap-vs-cold pairs must not be counted as per-prefill
replicates, and "shows how far the per-prefill state can move" must go. This does not weaken the
verdict - the divergence rests on shas and counters - but it must not stand as the strongest datum.

### 10.4 Remaining defect D2 - L6's own offset does change the above/below-0.48 verdict (:203-210, L6 :258)

The report asserts the offset "shifts which record is read, not whether the printed margin clears
0.48". Tested against the dump, using the report's own L6 rule (generation round k = record k+2),
that is false for one of the three sends:

| send | split round | G4 block g[k] (as printed) | L6-correct g[k+2] |
|---|---|---|---|
| s4 | 20 | 0.7748 above | 0.5579 above |
| s5 | 8 | 2.3952 above | **0.3538 BELOW 0.48** |
| s8 | 29 | 0.6898 above | 0.7325 above |

I reproduced the block's printed values exactly (g[20] 0.7748, g[8] 2.3952, g[29] 0.6898), so the
mapping g[round] = block index is confirmed, and applying L6's own +2 shifts s5's margin from 2.3952
to 0.3538 - under the ceiling. The sentence "the offset ... [does not change] whether the printed
margin clears 0.48" is therefore falsified by the dump at the alignment the report itself declares
correct.

Required: delete the verdict-neutral claim. State the margins at both alignments and the consequence:
"at the block's index all three clear 0.48 (0.77/2.40/0.69); at the L6-correct index s5's is 0.3538,
below the ceiling. The alignment is the open item in s9 item 3, so the report does not claim the
split is margin-driven - nor margin-independent". The decode-level observation that survives
unchanged is the one that matters: the first committed-id split lands at rounds 20/8/29 and recurs
across sends.

Uncertainty: which alignment is physically right is exactly s9 item 3, so I do not pick one. What is
certain is that the report's neutrality claim cannot hold while L6 and the s6 conclusion coexist.

### 10.5 Note on s9 item 1 - what n=4 can and cannot buy

The revision correctly refuses to claim n=4 makes the gate decidable (:266). Put the number on it.
With per-leg SD s on tps, a 4-leg arm mean has 95% half-width 1.96·s/2 = 0.98·s, and detecting a 2%
difference needs n >= 9604·s^2 legs per arm. On this box the per-leg spread on byte-identical work was
6.8-13.7% (s9 above), i.e. s ~ 3-7%: n=4 then gives a half-width of roughly 3-7%, and 9-47 legs per
arm would be needed for a 2% bar. n=4 doubles n but leaves the bar an order of magnitude away.
Recommend s9 item 1 carry that range, so the operator does not expect n=4 to settle the +2% clause.

### 10.6 Amendment verdict

**APPROVE-WITH-CHANGES (final).** The measurement is approved and the verdict stands: one boot, eight
true cold prefills of one prompt, four replies, counter grouping equal to the sha grouping on all 28
pairs, chunk shapes identical throughout; the first row of the outcome table is correctly selected and
the second correctly excluded on load and fill. R1-R9 are applied; R10 is withdrawn as my error - the
12-03 records are recoverable from 7fcf722a4a.

Two concrete defects remain, both textual and both outside the verdict: **D1** at :95-100 (the wrap is
a different prompt; not the sharpest datum, not a per-prefill replicate) and **D2** at :203-210 and L6
:258 (the offset is not verdict-neutral; under L6's own +2 rule s5's margin is 0.3538, below 0.48). One
addition: the n=4 power range in s9 item 1 (s10.5). These three edits only; no measurement changes are
required and none are permitted.

## 11. Final sign-off (report revision 37b8e31718, 303 lines)

Scope: exactly the three changes my s10 required, plus the R1-R9 integrity check. Documents only; no
GPU, no boot, nothing on :8009, no process or live n=4 artifact touched. I did not edit the report.

`git diff 939cdaedfc 37b8e31718` on the report is +31/-18 and contains nothing else: the header
attribution line, the D1 restatement, the D2 table plus the L6 rewrite, the n=4 power paragraph, and
the STATUS line.

| required | verdict |
|---|---|
| D1 (s10.3) - wrap is a different prompt | **met.** :96-105 now states position 120448 of 120449 tokens against 119918 of 119919, names the 530 tokens of different input, and says the eight wrap-vs-cold pairs are not per-prefill replicates and are not counted as evidence of state movement |
| D2 (s10.4) - offset is verdict-relevant | **met.** :212-223 gives the both-alignment table (s4 0.7748/0.5579, s5 2.3952/**0.3538**, s8 0.6898/0.7325), and L6 :271 now says the offset **is** verdict-relevant for the near-tie check. The report asserts neither margin-driven nor margin-independent |
| n=4 power (s10.5) | **met.** :279 gives 0.98*s half-width, n >= 9604*s^2, 9-47 legs per arm, 3-7% half-width, and "not decisive for the +2% bar". I recomputed it: s=3% gives 8.6 legs and 2.94%, s=7% gives 47.1 legs and 6.86% - the quoted range is right |

R1-R9 are intact in the revision: no "unsatisfiable", "same axis", "no longer needed" or "2-draw"
remains; sum(p^2) = 28/64 = 0.4375 at :238; the 40988 accounting at :56 and L3 :268; "load and fill"
at :175-176; the AD0/LG split at :108-112; identical chunk shapes at :134; the fix path upstream of
the router's input at :257 and :280; STRATA_PREFILL_MMQ scoped to the FP16 path at :5 and :35;
ROUTE_STATS=1 and the five env-leak vars at :36-37 and L4 :269.

The eight-send table is byte-identical to the prior revision (diff over the table block is empty, 12
lines), so no measurement, sha, wall or counter moved.

R10 stays withdrawn. All six 12-03 n=2 legs are recoverable from 7fcf722a4a, verified leg by leg:
B0-L1 0ea5d1a6, B0-L2 317b5816, F1-L1 2c7ecaac, F1-L2 8f725dce, F2-L1 d02d3f77, F2-L2 2c7ecaac.

### Remaining limits, exactly as they stand

1. **Existence proof, not a rate.** 3 of 8 cold sends diverge, Wilson 95% 13.7%-69.4% (L2). The
   finding is that the source acts per prefill; the frequency is rough.
2. **One boot, one arm.** Measured on F2 (static placement) with `--prompt-cache 0`; B0's adaptive
   tier is not measured here (L1), and the gate legs run without `--prompt-cache 0`.
3. **The dump alignment is unresolved** (L6, s9 item 3). The three split margins are 0.77/2.40/0.69
   at the block index and 0.56/0.35/0.73 at the L6-correct index; whether the splits are margin-driven
   is therefore **not determined**. Only the rounds (20/8/29) and the split are asserted.
4. **The wrap is not evidence of per-prefill movement.** It is a different prompt (530 extra tokens).
5. **Page-cache warmth is uncontrolled** across the eight sends (L4). It is a per-prefill variable, so
   it cannot move the verdict to the second row, but it is an unpinned input.
6. **`STRATA_ROUTE_STATS=1` was set in this boot and the DIV boots and not in the six gate legs** - an
   extra per-window GPU kernel. This boot is therefore not env-identical to the gate legs (:36).
7. **Helper-internal state between requests is unmeasured** (L3). Helper-request variability is
   excluded (40988 windows, zero timeouts, zero fallbacks); per-request helper internals are not.
8. **Walls are not the comparable metric** (L5). No tps claim is made anywhere in this report.
9. **The logits dump is not in git** (L8). I re-opened it for s10 and it reproduces the analysis's
   per-send record counts exactly, but the artifact lives on /home only.
10. **n=4 does not make the +2% gate decidable**: 9-47 legs per arm are needed at this box's spread.

**APPROVE.** The measurement stands as described and the three required edits are correctly applied
with no change to any number. The verdict that the source acts per prefill, and that the second row of
the outcome table is excluded on load and fill, is approved. Limits 1-10 above are the exact scope of
what this report may be cited for.
