# Window result - two boots, DIV-A1-LG and DIV-A1-AD0 (2026-12-03 20:43-21:05)

Scope: the two-boot window designed in oracle-redesign-window-knob-2026-12-03.md s4 and s8.
Boot 1 = instrumented A1, default `--adapt-every`. Boot 2 = A1 + `--adapt-every 0`, the causal arm.
Read-only: nothing was run, no process touched, :8009 not contacted. One file written (this one).

**Verdict in one line: boot 2 PASSES the pre-registered criterion - 21 of 21 warm-warm first-logits
pairs byte-identical, 28 of 28 including the cold row - against boot 1's 0 of 21. `--adapt-every 0`
removes the within-boot divergence completely, so the adaptive CPU-expert swap is the carrier.**

## 1. Window identity

| field | boot 1 | boot 2 | source |
|---|---|---|---|
| key | DIV-A1-LG | DIV-A1-AD0 | logs/boot-DIV-A1-LG.env:1; logs/boot-DIV-A1-AD0.env:1 |
| pin | castagna-ab-pin-20261203-fix1, engine sha256 28c31860...79db4 | same | logs/DIV-A1-LG-identity.txt:5; logs/DIV-A1-AD0-identity.txt:5 |
| helper | rpcw-cuda sha 2204741d..., live sha matches | same | identity.txt:6-7 in both |
| config | configs/DIV-A1-LG.json sha d033467d | configs/DIV-A1-AD0.json sha 6b8a8425 | boot env:2-3 |
| arm | A1 verbatim (STRATA_NATIVE_MOE_LPR=1), no `--adapt-every` in .args | A1 + `--adapt-every 0`; source configs/A1-adapt0.json sha 1a7921cb | DIV-A1-LG-engine.log:6 (no flag); DIV-A1-AD0-engine.log:6 (flag); window-progress.tsv:23 |
| request template | sha 1367e0c0...8abd, temperature 0, enable_thinking false, max_tokens 1024 | same | logs/DIV-A1-LG-run1-driver.log, "request.template_sha256" |
| sends | 8 (4 driver calls DIV1..DIV4), 1 cold + 7 warm, greedy | same | LG-analysis:8-19; AD0-analysis:8-19 |
| conversation cache | /home/srcds/strata-window-caches/DIV-A1-LG, generations=0 bytes=0 (fresh) | .../DIV-A1-AD0, generations=0 bytes=0 (fresh) | LG-engine.log:76; AD0-engine.log:76 |
| steps | 11 of 11 rc=0 (20:43:42-20:53:55) | 12 of 12 rc=0 (20:54:38-21:05:01, incl. the armconfig row) | window-progress.tsv:12-22; :23-34 |
| dump | /home/.../DIV-A1-LG-logits.bin 6.75 GiB | .../DIV-A1-AD0-logits.bin 8.11 GiB | window-progress.tsv:21,33; LG-analysis:183; AD0-analysis:155 |
| prod after | restored, health 200, engine 6e2b48f4 | - | JOURNAL, "THE TWO-BOOT WINDOW - DECISIVE" (run report, no on-disk artifact) |
| confounds | none named; both boots' env snapshots identical in clock and pinning (card2 700 MHz, card3 808 MHz manual; mem_available 51934 / 52018 MiB) | same | boot env:7-10 in both |
| env leak | STRATA_AI_DIR / STRATA_DATA_DIR reported unset before both boots (the harness's own leak warning is the check) | same | run report; oracle-review-window-harness s4 C8 |

Fresh `/home` caches per boot come from the runner's `--key NAME` path derivation (JOURNAL, "--key NAME"),
so boot 2's send 1 is a true cold prefill and boot 1's artifacts are untouched.

Two deviations from the design, both recorded and neither weakening the result:

| # | design (oracle s4.3) | what ran | effect |
|---|---|---|---|
| D1 | boot 2 = control with **no** STRATA_LOGITS_DUMP | boot 2 carried the dump too (8.11 GiB) and produced the full per-record section | Boot 1 carried the identical dump and still diverged 21/21, so the per-window host copy is **not** the suppressor of the race. Boot 2 also gains the per-record equality (303/303). The pre-registered criterion is measured on DUMP_FIRST_LOGITS, present in both boots |
| D2 | boot 2 env delta = ROUTE_STATS only | ROUTE_STATS=1 in **both** boots' configs | No effect on the verdict; see 2.4 - it printed nothing in either boot |

Both boots also share `STRATA_ROUTE_TAIL_SKIP=7` ON (default), which "answers differ slightly"
(LG-engine.log:78; AD0-engine.log:78). It is identical in both, so it is a shared constant, not a confound.

## 2. The result, in the oracle's read order

### 2.1 Reply shas

Boot 1, DIVERGENT - 8 sends, 8 distinct replies (the DIV-A1 0/21 null reproduced):

| send | request | kind | sha16 | generated |
|---|---|---|---|---|
| s1 | run1/DIV1/req0 | cold | 0ea5d1a684a4997c | 526 |
| s2 | run1/DIV1/req1 | warm | dfbc3bf43f655348 | 799 |
| s3 | run2/DIV2/req0 | warm | fc7110101d1b1952 | 644 |
| s4 | run2/DIV2/req1 | warm | 91d27ad54bb6d984 | 612 |
| s5 | run3/DIV3/req0 | warm | 550ffb9f7193a6fd | 514 |
| s6 | run3/DIV3/req1 | warm | 331af8d30885a72d | 552 |
| s7 | run4/DIV4/req0 | warm | 9bd340d312e295b9 | 512 |
| s8 | run4/DIV4/req1 | warm | bc4089fc126cb17e | 480 |

Source: LG-analysis:8-19 (shas, generated), :82-92 ("8 sends -> 8 distinct replies: DIVERGENT",
"7 -> 7 distinct replies: warm-to-warm DIVERGENT").

Boot 2, IDENTICAL - 8 sends, 1 distinct reply 2c7ecaacf8d9230d, 844 generated in all 8
(AD0-analysis:8-19, :80-83: "8 sends -> 1 distinct reply: IDENTICAL", "warm-to-warm IDENTICAL").
Corroboration: the spec trace is identical in every round for 7 sends (301 rounds each) and for
s8 over its 274 rounds, where only the length differs (AD0-analysis:131-152).

**Pre-registered criterion (oracle s4.3): PASS = 21 of 21 warm-warm first-logits pairs byte-identical.**
Boot 2: 21 of 21 identical in all 303 records; 28 of 28 including the cold row
(AD0-analysis:171-196). Boot 1: 21 of 21 pairs differ, first at record 0
(LG-analysis:199-223). **PASS.**

### 2.2 First logits

Boot 1 (10 dumps, .5 and .8 are wrap re-reads of a different prompt and excluded): 21 warm-warm
pairs, none byte-equal, max|delta| 0.58-1.53, top-5-restricted delta <= 0.4784, argmax 760 in all
21, margin 5.5954-5.9870 (LG-analysis:94-158; the per-pair table starts at :107). Every one of the
21 is labelled "margin>delta: argmax stable by margin".

Boot 2: 8 dumps, every one sha 8b2eb9b47cdc353b, 993280 bytes / 248320 floats; all 28 pairs
`eq yes`, max|delta| 0, top5|d| 0, margin 5.8787 in every dump (AD0-analysis:85-130).

One cross-boot fact follows directly: boot 1's cold dump .0 is **also** 8b2eb9b47cdc353b
(LG-analysis:96), i.e. the cold first-window logits are byte-identical in both boots. Boot 2's
eight dumps equal boot 1's cold dump, and boot 1's warm dumps are the ones that moved.

### 2.3 G1 / G2 / G4 on boot 1's logits dump

G1 live-ness: 21 of 21 warm pairs differ at record 0, and 21 of 21 differ at some record
(LG-analysis:222-223). The race is live in the dump - so the dump's per-window sync does not
suppress it, and "deterministic under per-window sync" is not the reading of boot 1.

G2 first differing position: for all 21 warm pairs, first differing (rec,row,col) = **r0 row0 col0**
(LG-analysis:200-221). The difference is present at the first row of the first record, i.e. in the
5-token read window itself. No decode-round localisation is needed to state that.

G3 consistency (dump last-row argmax vs spec-trace committed id) **FAILED**: agreement 2-9 of
179-301 rounds, first disagreement r0 dump 198 vs trace 3766, in every send (LG-analysis:226-236).
By the design's own rule this makes the record->round mapping nominal and voids G2's *round*
reading - G2 survives only in the position sense above, which is all that is used here.

G4 near-tie prediction (oracle s4.2: "the first committed-id split occurs at the first round whose
margin is below the delta at that row"; the ceiling is 0.48, the DIV-A1 top-5 delta):

| send | first split vs s1 | nominal record | last-row margin at that record | below 0.48? |
|---|---|---|---|---|
| s1 | none over 179 rounds | - | - | - |
| s2 | round 20 | 20 | 10.8604 | no (23x ceiling) |
| s3 | round 8 | 8 | **0.2728** | **yes** |
| s4 | round 1 | 1 | 5.5954 | no (12x) |
| s5 | round 20 | 20 | 10.7477 | no (22x) |
| s6 | round 20 | 20 | 10.8203 | no (23x) |
| s7 | round 29 | 29 | **0.3040** | **yes** |
| s8 | round 38 | 38 | **0.2231** | **yes** |

Source: LG-analysis:238-248 (margins, split rounds); split rounds also at :159-180.
Rows with top-1 margin below 0.48 per send: s1 87/702, s2 154/1104, s3 99/847, s4 121/849,
s5 133/1216, s6 84/746, s7 131/1225, s8 66/604 - 11-14% of rows (LG-analysis:187-198).

**Does the falsifiable prediction hold? Plainly: it SPLITS.** Three of the seven splits (s3, s7, s8)
sit below the 0.48 ceiling, at margins 0.2728 / 0.3040 / 0.2231 - exactly the thin-margin signature
the oracle predicted, and those three are the predicted kind of site. Four of the seven (s2, s4, s5,
s6) sit at last-row margins 5.6-10.9, which is 12-23x the ceiling and cannot be a token-level
near-tie at that row. So the near-tie reading is confirmed **where the margin is thin and refuted as
a universal rule**, with two caveats that keep it from being decisive either way: (i) the G4 read
uses only the record's LAST row, while a verify record has T rows and the committed ids come from
several of them, so a split at a thick last row is consistent with a thin row elsewhere in the same
record - a row-level read is needed to adjudicate those four; (ii) 11-14% of all rows are already
below the ceiling, so "a thin row was hit" is not by itself improbable. The margin split is a
description of how the divergence surfaces, not the load-bearing test - boot 2's byte-equality is.

Boot 2's G4 for completeness: no committed-id split in any of the 8 sends (301/301/.../274 rounds);
near-row counts identical in all 8 sends (112 of 1096 rows), smallest margin identical to 4 decimals
(0.0001 at r288 row4) - a single deterministic trajectory (AD0-analysis:159-170, :210-220).

### 2.4 Route stats (G5)

`STRATA_ROUTE_STATS=1` was set in **both** boots (configs/DIV-A1-LG.json and DIV-A1-AD0.json, env),
but **no usable route-stats output exists**. The report string "routed experts per window width"
appears 0 times in either elog (grep count 0 on both files).

Proximate reason, from the read sites: the report is printed inside the per-request bench block at
generate.cpp:25193-25203, and that block is stdout, while the elog carries stderr only - the same
block's "rounds of", "verify window", "dispatch" and "adaptive tier" lines are equally absent
(grep count 0 on both elogs). So the counters may well have been collected and simply never reached
the log. Whether `rs_on_` was set cannot be decided from these artifacts.

Consequence: **G5 is unanswered.** There is no routing evidence on the warm path from this window,
and no route-stats number should be cited from it.

## 3. Causal conclusion

`--adapt-every 0` eliminates the within-boot divergence entirely, on the same pin, same template,
same 8-send protocol, and a fresh cache:

| | boot 1 (default `--adapt-every`, 4) | boot 2 (`--adapt-every 0`) |
|---|---|---|
| reply shas | 8 distinct | 1 distinct (2c7ecaac) |
| warm-warm first-logits | 0 of 21 byte-equal | 21 of 21 byte-equal |
| per-record equality | 21 of 21 pairs differ at r0 row0 | 303/303 records equal for all 21 pairs |
| swaps/window | 4.6-11.3, e.g. 10.6 on the first warm send | 0.0 |
| CPU experts per layer-window | 0.48-0.99 (0.56-1.19 entries) | 1.97 (2.89 entries), constant |
| adapt wait | 0.11 ms/window | 0.00 |
| cache hit rate | 96.6-98.3% | 91.1%, constant |

Sources: LG-engine.log:162,171,179,187,195,213,221,229,234,242 (decode timing, swaps, CPU experts);
LG-engine.log:163-246 (hit rates); AD0-engine.log:162-223 (0.00 adapt wait, 0.0 swaps, 1.97 CPU
experts, 91.1%); LG-analysis:82-92,199-223; AD0-analysis:80-83,171-196.

This is the oracle's leading hypothesis confirmed as a causal statement: the adaptive tier swap is
what changes the arithmetic that evaluates a given routed expert, run to run, inside one boot
(oracle-redesign s2.3, s2.4 rank 1). The elog evidence that made the hypothesis: "per layer-window:
CPU experts 0.87 (1.04 entries), VRAM hits 33.83, PCIe 0.00; 10.6 swaps/window"
(LG-engine.log:162), and 33745 of 335040 routed rows served over PCIe or from the other GPU
(LG-engine.log:166). With the swap rounds off, the placement is fixed for the whole boot and every
send takes the identical arithmetic path.

Note what the knob does NOT do: it does not remove CPU experts - it fixes them at a higher count
(1.97 vs 0.48-0.99) and drops the hit rate to 91.1%. So the defect is not "experts on the CPU"; it
is the *changing* of tier between evaluations of the same expert. That distinction is what the fix
work has to respect.

## 4. The cold-sha observation

| fact | value | source |
|---|---|---|
| A1-r1 baseline cold reply | 0ea5d1a684a4997c | AD0-analysis:67-73; LG-analysis:69-75 |
| boot 1 cold reply | **0ea5d1a684a4997c**, and 16 of 16 pass-0 counter keys identical to A1-r1 | LG-analysis:69-75 ("A1-r1/A1 16 0 - identical") |
| boot 1 cold first-window logits | 8b2eb9b47cdc353b | LG-analysis:96 |
| boot 2 cold reply | **2c7ecaacf8d9230d** (differs), 844 generated vs boot 1's 526 | AD0-analysis:9,80 |
| boot 2 cold counters vs A1-r1 | **16 of 16 identical** ("A1-r1/A1 16 0 - identical") | AD0-analysis:67-73 |
| boot 2 cold first-window logits | 8b2eb9b47cdc353b - the same bytes as boot 1's cold dump | AD0-analysis:87; LG-analysis:96 |

Both facts stand: boot 1's cold send reproduced the A1-r1 baseline exactly, counters and reply.
Boot 2's cold send is deterministic (it equals its own 7 warm sends) but its reply differs from the
baseline - so the adapt path shapes the cold generation too, even though the cold prefill counters
are byte-identical to the baseline's.

Two consequences worth stating, both measured rather than inferred:

1. The cold reply difference is **not** at token 1 and not in the first window. Boot 2's cold
   first-window logits are the same 8b2eb9b4 bytes as boot 1's cold dump, whose reply is 0ea5d1a6;
   the replies differ (844 vs 526 generated) later in the decode.
2. The cold MMQ pass-0 counters are **insensitive** to the adapt knob (0 differing keys in both
   boots against A1-r1). So counter equality is not a sufficient certificate once the tier layout
   changes: two boots with identical cold counters produced different cold replies. This does not
   break the noise report's 2x2, which is over same-arm comparisons (firstlogit-noise-and-counter-
   correlation s5, 16/16); it adds the arm boundary as a case the 2x2 does not cover.

## 5. What this window does NOT answer

| # | open question | why this window cannot answer it | what would |
|---|---|---|---|
| Q1 | Is the cross-boot counter/reply drift (A1-r2, A2..A6) the same adapt mechanism acting at prefill? | boot 1 is a single cold prefill per boot; the 2x2 correlation is consistent with the adapt path acting at prefill too, but one cold sample per boot cannot separate a per-boot branch from a per-launch race | the noise report's separating measurement: **a same-boot double cold prefill with MMQ logging on** (firstlogit-noise-and-counter-correlation s6; TESTPREFAULT design on this pin) |
| Q2 | Does `--adapt-every 0` cost throughput? | adapt exists for speed; nothing was measured for a speed claim - one boot each, both with the dump on, no repetition | an A/B keep-gate window under the operator regime, per-leg tps + memory |
| Q3 | Where in the forward pass does the swapped-tier arithmetic differ (kernel, layer)? | no depth dump on this pin under `--layer-split 30` (oracle-redesign s4.1) | a build-side hidden-state tap, fixer work |
| Q4 | Does the fixed layout (1.97 CPU experts, 91.1% hit rate) itself change the reply? | it does: boot 2's reply is 2c7ecaac, not the baseline 0ea5d1a6 | already answered as a fact; the *consequence* for output identity is a product decision |

Raw observations that bear on Q2 but are not a speed claim: warm wall 21.9-50.1 s (boot 1) vs
25.7-27.4 s (boot 2), and decode 84.0-97.2 ms/window (boot 1) vs 84.2-89.8 ms/window (boot 2), all
with the dump active (LG-analysis:8-19; AD0-analysis:8-19; LG-engine.log:162-242; AD0-engine.log:162-223).
Adapt wait is 0.11 ms/window, so the adapt path is nearly free in time on this config while buying
hit rate; no tps number is claimed here.

## 6. Provenance

| claim | file:line |
|---|---|
| pin, engine and helper shas, live match | logs/DIV-A1-LG-identity.txt:5-7; logs/DIV-A1-AD0-identity.txt:5-7 |
| config paths and shas; no / with `--adapt-every 0` in args | logs/boot-DIV-A1-LG.env:2-3; logs/boot-DIV-A1-AD0.env:2-3 |
| engine command lines | DIV-A1-LG-engine.log:6; DIV-A1-AD0-engine.log:6 |
| arm config sha 1a7921cb | window-progress.tsv:23 |
| template sha 1367e0c0, temperature 0 | logs/DIV-A1-LG-run1-driver.log (request.template_sha256, request.settings) |
| boot 1 sends, shas, verdicts | logs/DIV-A1-LG-analysis.txt:8-19, :82-92 |
| boot 2 sends, shas, verdicts | logs/DIV-A1-AD0-analysis.txt:8-19, :80-83 |
| boot 1 pairwise first logits | logs/DIV-A1-LG-analysis.txt:94-158 |
| boot 2 pairwise first logits (all zero) | logs/DIV-A1-AD0-analysis.txt:85-130 |
| G1/G2/G3 boot 1 | logs/DIV-A1-LG-analysis.txt:199-236 |
| G4 boot 1 (split rounds, margins, near counts) | logs/DIV-A1-LG-analysis.txt:187-198, :238-248 |
| boot 2 per-record equality, G4 | logs/DIV-A1-AD0-analysis.txt:159-196, :210-220 |
| boot 2 spec trace identical | logs/DIV-A1-AD0-analysis.txt:131-152 |
| cold vs A1-r1 in both boots (16/16 identical) | LG-analysis:69-75; AD0-analysis:67-73 |
| swap/CPU-expert/hit-rate numbers | DIV-A1-LG-engine.log:162-246; DIV-A1-AD0-engine.log:162-223 |
| route-stats print site and its guard | src/program/generate.cpp:25193-25203; src/core/verify.cpp:1147-1155, :2706-2731 |
| cache dirs fresh (generations=0) | DIV-A1-LG-engine.log:76; DIV-A1-AD0-engine.log:76 |
| steps, rc, times, dump sizes | window-progress.tsv:12-22, :23-34 |
| prod restored, 6e2b48f4, health 200 | JOURNAL, "THE TWO-BOOT WINDOW - DECISIVE" (run report, no on-disk artifact) |
| design: two boots, G1-G6, pass criterion, carrier hypothesis | oracle-redesign-window-knob-2026-12-03.md s2.3, s4.2, s4.3, s8 |
| 2x2, separating measurement | firstlogit-noise-and-counter-correlation-2026-12-03.md s5, s6 |

## 7. Limits

| # | limit | consequence |
|---|---|---|
| L1 | one boot per arm | the elimination is demonstrated once. 21/21 bounds the per-pair divergence rate under adapt-off at <= 0.13 (95%, rule of three on 21 pairs); it is not a rate estimate |
| L2 | G3 failed, so record k is nominally round k | the G4 margin column is a per-record measurement with an uncertain round label; the row-level reading the four above-ceiling splits need is not available |
| L3 | G4 uses the record's last row only | a split at a thick last row is not evidence of a thick-margin flip; the four above-ceiling sites stay unadjudicated |
| L4 | G5 produced nothing | no routing evidence on the warm path; the mechanism is established causally (the knob) but not measured at the router |
| L5 | dump-to-send mapping is by prompt-line count, marked UNCERTAIN in both analysis files | for boot 1 only .0 (the first dump, cold) is load-bearing, and for boot 2 all 8 shas are equal, so the mapping cannot change either verdict |
| L6 | both boots ran with the full logits dump | per-window sync is excluded as a suppressor by boot 1's 21/21 divergence under the same instrumentation, but neither boot measures the undumped timing |
| L7 | no speed measurement | no tps claim, in either direction |
