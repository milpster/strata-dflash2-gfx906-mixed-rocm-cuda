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
