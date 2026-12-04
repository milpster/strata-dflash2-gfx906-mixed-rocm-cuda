# The n=4 gate window result - B0/F1/F2 x L1-L4, twelve boots (2026-12-04 01:54-03:14)

Scope: the operator's gate redesign, four legs per arm instead of two. Twelve boots, twelve legs,
all rc=0. This report states the gate verdict, then separates the three things the window can and
cannot settle: the speed clause, the sha clause, and the per-prefill race the within-arm repeats
measure.

**Verdict in one line: F1 does not pass the gate - its speed clause passes at +9.19% against a
+2.0% bar, and its sha clause fails. The +9.19% is a four-leg point estimate inside this box's
noise floor, so it is not decisive evidence of a speed gain; the sha failure is what decides the
gate.**

Provenance note for the reader: every window number here is read from the immutable archive
`divergence-withinboot-20261203-n4-20261204`, not from the live window tree, because the provenance
restore has reverted the live tree to the older n=2 artifacts (s6). The archive's manifest verifies:
237 files, `sha256sum -c MANIFEST.sha256` returns 237 OK and the manifest digest
`fa139d2e25f6b93a66152a837e5c6f32f43d9cc574517166a32ce87b0f9e169e` matches VERIFIED.json
(README.md; VERIFIED.json; checked here).

## 1. Window identity

| field | value | source |
|---|---|---|
| legs | 12: B0-L1..L4, F1-L1..L4, F2-L1..L4, all rc=0 | archive window/gate-progress.tsv, the 12 rows dated 2026-12-04 |
| boots | 12 distinct boots - every leg has its own engine_pid (281829, 606962, 921859, 1243120, 1532421, 1821233, 2110389, 2425765, 2725830, 3005078, 3294747, 3570147) | archive records-repointed/<KEY>/*.json (.mem.engine_pid) |
| keys | fresh per-leg keys (B0-L1 ... F2-L4); the spent L1/L2 caches cleared before the run | JOURNAL-2026-12-03-withinboot-window-setup.md, "THE n=4 GATE PREP" entry; archive window/logs/gate-legs-n4-run.log ("cache cleared") |
| pin | engine sha256 28c31860...79db4, MATCHES; helper sha256 2204741d... | archive window/logs/gate-legs-n4-run.log:1; identical in all 12 records (.engine_sha256) |
| arms | B0 = A1.json verbatim (no argument added); F1 = A1 + `--adapt-every 100000`; F2 = A1 + `--adapt-every 0` | archive window/logs/gate-legs-n4-run.log (arm lines); config shas f470e80e / bb611cc3 / 1a7921cb |
| request template | sha 1367e0c0...8abd, temperature 0, greedy, enable_thinking false, max_tokens 1024 | archive window/logs/gate-legs-n4-run.log:2; all 12 records (.request.template_sha256, .settings) |
| prompt | tg120k, ctx 663838, sha256 c773f0e4..., 663838 bytes | archive run log:3; all 12 records (.ctx, .prompt_sha256) |
| engine address | 127.0.0.1:8009, gpu [0,1], layer_split 30 | archive window/configs/boot-B0-L1.json; run log |
| order | sequential, one boot per leg, 01:54:50 - 03:14:00 | archive window/gate-progress.tsv (12 timestamps); run log |
| quiet box | "quiet check: :8009 health code 000 (nothing listening)" before the run; cards at fixed clocks (card2 700 MHz, card3 808 MHz manual); loadavg 1.43 1.77 3.02 | archive window/logs/gate-legs-n4-run.log:25 (quiet check) and :40 (loadavg); the boot env block |
| prod | stopped ~01:52, restored + verified **05:43**: health 200, engine 6e2b48f4, real completion ok | JOURNAL, "THE n=4 GATE WINDOW RAN" entry; /mnt/srcds/Strata/logs/prod-swift15-f16kv-dflash-w4-q4_0-mixed-20261204-054151-1982644.log (05:43), supervisor generation 1 attached |
| helper | filled 3599 slots (6.70 GiB), stopped: budget, device free 697 MiB of 7842 MiB | archive window/logs/gate-legs-n4-run.log:60 |

Confounds, all named by the journal and none hidden:

| # | confound | consequence |
|---|---|---|
| C1 | **swap residue is much lower than the 12-03 gate window** - 4062-4300 MiB here against 7112-7285 MiB in the six 12-03 rows of the same ledger (journal erratum 9d839680d1: the earlier 7100-7169 was wrong; the ledger's 12-03 values are 7169/7125/7119/7115/7112/7285) | a boot-state difference **between** the two windows. It does not confound the 12-04 arms against each other: all twelve legs share the same low-residue boot state (s7) |
| C2 | **prod-down gap 03:14-05:43** - the runner exited at 03:14 and the parent's session gap delayed the restore | no measurement falls in the gap; the engine was not serving. Recorded because the box state at restore time is not the box state at run time |
| C3 | the runner's own say line still reads "six boots, six legs" (gate-legs-n4-run.log:27 "six boots B0/F1/F2 x L1/L2", :587 "six boots, six legs") | a stale cosmetic string in gate_legs.sh. The ledger proves 12 rows / 12 rc=0 / 12 distinct engine pids. No number in this report comes from that string |

## 2. The per-leg table

`gen_tps`, `ttft_s`, the ledger sha and the memory columns are from the archive ledger; the per-card
VRAM is from each leg's record `mem.max_vram_mib`. ttft is given to the ledger's precision (the
summary file rounds it). The ledger's sha column is **request 1** by that file's convention (s7).

| leg | arm | gen_tps | ttft_s | sha (req1) | rss_MiB | min_avail_MiB | swap_MiB | vram card2 / card3 / card4 / nvidia0 |
|---|---|---|---|---|---|---|---|---|
| B0-L1 | B0 | 32.9 | 231.175 | dfbc3bf43f655348 | 36526 | 12002 | 4300 | 16087 / 15616 / 464 / 7145 |
| B0-L2 | B0 | 32.4 | 234.968 | ff7406f732552f0a | 36549 | 10802 | 4110 | 16088 / 15616 / 471 / 7145 |
| B0-L3 | B0 | 33.1 | 239.256 | dfbc3bf43f655348 | 36493 | 11506 | 4108 | 16086 / 15614 / 475 / 7145 |
| B0-L4 | B0 | 33.2 | 230.728 | dfbc3bf43f655348 | 36589 | 12542 | 4105 | 16087 / 15616 / 439 / 7145 |
| F1-L1 | F1 | 34.7 | 231.273 | a949bae83ab4f5c5 | 36539 | 12652 | 4073 | 16086 / 15615 / 438 / 7145 |
| F1-L2 | F1 | 36.4 | 229.655 | 4d057a8e6690d0be | 36550 | 12575 | 4073 | 16088 / 15616 / 438 / 7145 |
| F1-L3 | F1 | 36.1 | 230.490 | 2c7ecaacf8d9230d | 36505 | 12900 | 4073 | 16085 / 15614 / 438 / 7145 |
| F1-L4 | F1 | 36.5 | 229.477 | c5781955cf5ff298 | 36558 | 12680 | 4073 | 16085 / 15613 / 438 / 7145 |
| F2-L1 | F2 | 37.6 | 227.555 | 3d7007e1329573ad | 36609 | 12310 | 4073 | 16087 / 15615 / 438 / 7145 |
| F2-L2 | F2 | 36.1 | 231.481 | 2c7ecaacf8d9230d | 36617 | 12376 | 4070 | 16087 / 15616 / 438 / 7145 |
| F2-L3 | F2 | 36.4 | 230.352 | 688b09812c9dd839 | 36618 | 12247 | 4062 | 16087 / 15615 / 438 / 7145 |
| F2-L4 | F2 | 36.1 | 231.300 | 2c7ecaacf8d9230d | 36500 | 12746 | 4062 | 16085 / 15614 / 438 / 7145 |

Source: archive window/gate-progress.tsv (12 rows dated 2026-12-04) for gen_tps, ttft_s, sha, rss,
avail, swap; archive records-repointed/<KEY>/<KEY>-tg120k.json for mem.max_vram_mib. The summary
file's per-leg table agrees on every gen_tps, rss, avail, swap and VRAM figure and rounds ttft to
0.1 s (archive window/logs/gate-summary.txt).

Memory is recorded beside every rate, as the standing rule requires. The three arms are
indistinguishable in memory: rss 36493-36618 MiB, min_avail 10802-12900 MiB, swap 4062-4300 MiB,
card2 16085-16088 MiB, card3 15613-15616 MiB. The 3080 helper sits at 7145 MiB in every leg.

## 3. The gate verdict

The gate has two clauses: speed (gen_tps >= B0 + 2.0%) and sha (== B0).

| arm | legs | gen_tps mean | vs B0 | speed clause | sha clause | result |
|---|---|---|---|---|---|---|
| B0 | 4 | 32.90 | +0.00% | - | reference | the baseline |
| F1 | 4 | 35.925 | **+9.19%** | **PASS** (bar +2.0%) | **FAIL** | **F1 DOES NOT PASS the gate** |
| F2 | 4 | 36.55 | +11.09% | passes the bar | FAIL | the cost bound; cannot pass by construction |

Source: archive window/logs/gate-summary.txt, gate block, quoted verbatim: "F1: speed clause PASS
(+9.19% vs the 2.0% bar), sha clause FAIL / VERDICT: F1 DOES NOT PASS the gate" and "F2 (the cost
bound; cannot pass by construction): gen_tps 36.55 (+11.09% vs B0), sha != B0". Means recomputed
here from the 12 ledger rows and matching: B0 32.9, F1 35.925, F2 36.55; percentages 9.19% and
11.09%.

The summary's own note, quoted: "F1 is NOT sha-equal to B0: per the oracle the swap/placement
separation is unresolved and the double-cold measurement becomes the next step". That note predates
the double-cold measurement; s5 reads the sha result against the approved double-cold verdict.

F2 is a bound, not a candidate. Its arm disables the adaptive tier entirely (`--adapt-every 0`), so
it prices the cost of adaptation rather than proposing a serving configuration. It cannot pass
because the gate requires sha equality with B0 and F2 changes the placement policy by construction.

## 4. The speed clause is not decisive at n=4

The +9.19% is a four-leg point estimate. It sits inside this box's measured noise floor, so it must
not be read as a settled speed gain.

| fact | value | source |
|---|---|---|
| oracle noise floor on byte-identical work | 6.8-13.7% | double-cold-result-2026-12-04.md s9 item 1 (the approved DC report's power note) |
| B0's own four legs | 32.4-33.2, a 2.43% span around the 32.9 mean | archive ledger; span computed here |
| F1's four legs | 34.7-36.5, a 5.01% span | archive ledger; span computed here |
| F2's four legs | 36.1-37.6, a 4.10% span | archive ledger; span computed here |
| 95% half-width of a 4-leg mean | 1.96*s/2 = **0.98*s** | DC report s9 item 1 |
| legs per arm for a 2% bar | n >= 9604*s^2; at s ~ 3-7% that is **9-47 legs per arm** (a two-arm difference may need more) | DC report s9 item 1 |

The arithmetic is the oracle's, restated for this window: with per-leg SD s, a four-leg arm mean has
a 95% half-width of 0.98*s, so at this box's spread the interval around any arm mean is several
percent wide - wider than the 2% bar and comparable to the observed 9.19% gap. The direction is
consistent across all four F1 legs (34.7, 36.4, 36.1, 36.5 against B0's 32.9, 32.4, 33.1, 33.2, so
every F1 leg is faster than every B0 leg), which is stronger than the point estimate alone; it is
still not a resolved magnitude.

So: the speed clause is **not** settled at n=4, the gate is **not** decidable on speed, and nothing
here is a fresh speed claim. The gate verdict in s3 rests on the sha clause, which does not depend on
this arithmetic. The operator should not read n=4 as having closed the +2% question - the oracle's
recommendation was that it carries the 9-47 legs/arm range so no one expects it to.

## 5. The within-arm repeat shas as the race measurement

Two distinct axes. They must not be merged, and the approved double-cold report keeps them apart
(double-cold-result-2026-12-04.md s7 items 3-4).

### 5a. Within a leg: request 0 (cold prefill) against request 1 (warm cache read)

| leg | req0 (cold) sha16 | req1 (warm) sha16 | equal? |
|---|---|---|---|
| B0-L1 | 0ea5d1a684a4997c | dfbc3bf43f655348 | no |
| B0-L2 | ee4cebc0cbb07499 | ff7406f732552f0a | no |
| B0-L3 | 0ea5d1a684a4997c | dfbc3bf43f655348 | no |
| B0-L4 | 0ea5d1a684a4997c | dfbc3bf43f655348 | no |
| F1-L1 | a949bae83ab4f5c5 | a949bae83ab4f5c5 | **yes** |
| F1-L2 | 4d057a8e6690d0be | 4d057a8e6690d0be | **yes** |
| F1-L3 | 2c7ecaacf8d9230d | 2c7ecaacf8d9230d | **yes** |
| F1-L4 | c5781955cf5ff298 | c5781955cf5ff298 | **yes** |
| F2-L1 | 3d7007e1329573ad | 3d7007e1329573ad | **yes** |
| F2-L2 | 2c7ecaacf8d9230d | 2c7ecaacf8d9230d | **yes** |
| F2-L3 | 688b09812c9dd839 | 688b09812c9dd839 | **yes** |
| F2-L4 | 2c7ecaacf8d9230d | 2c7ecaacf8d9230d | **yes** |

Source: archive records-repointed/<KEY>/<KEY>-tg120k.json, .requests[0] and .requests[1]
.response_sha256; the summary's lines 18-20 print the request-0 and request-1 groupings across each
arm's legs (archive window/logs/gate-summary.txt:18-20).

Note: the summary's header line 17 still reads "within-arm repeat equality (two legs per arm)" and
gate_summarize.py's docstring (lines 11-13) still says "the two legs' sha equality", while the block
prints "legs 4". That is the same stale count 480c5f2118 fixed in gate_legs.sh; it is a cosmetic
header, not a data issue - the block prints four legs per arm.

The pattern is clean and it is the known one: on the two static-placement arms the cold prefill and
the warm re-read agree in all 8 legs; on B0, the arm whose adaptive tier acts during serving, they
differ in all 4 legs. This is the within-boot warm-path determinism the gate window was designed
around, and it reproduces at n=4.

### 5b. Within an arm, across legs: the four request-0 cold shas

Each leg contributes **one** cold draw, not two. The second send is a 5-token warm cache read, not a
second cold prefill (DC report s7 item 4, quoting F1-L1's prompt lines: "0 reused + 119919 read",
then "119914 reused + 5 read"). So the four req0 shas per arm are four independent draws from the
per-prefill distribution - the race-frequency measurement.

| arm | req0 shas across L1-L4 | distinct | pattern |
|---|---|---|---|
| B0 | 0ea5d1a684a4997c / ee4cebc0cbb07499 / 0ea5d1a684a4997c / 0ea5d1a684a4997c | 2 | 0ea5d1a6 in 3 of 4 legs |
| F1 | a949bae83ab4f5c5 / 4d057a8e6690d0be / 2c7ecaacf8d9230d / c5781955cf5ff298 | 4 | all four distinct |
| F2 | 3d7007e1329573ad / 2c7ecaacf8d9230d / 688b09812c9dd839 / 2c7ecaacf8d9230d | 3 | 2c7ecaac in 2 of 4 legs |

Source: archive records-repointed/<KEY>/<KEY>-tg120k.json, .requests[0].response_sha256.

The same reading applies to the printed column, which is request 1: B0's req1 is dfbc3bf4 in
L1/L3/L4 and ff7406f7 in L2, a second observed 3-of-4 recurrence. And B0's own four cold draws
are not all equal (0ea5d1a6 in three, ee4cebc0 in one), so "sha == B0" at n=4 has a two-value
reference set, not one value; the clause is coded on req0 (gate_summarize.py:128,
all(x["req0_sha256"] in base_shas)), while the summary's per-leg sha column is req1 and its
header line 1 calls that column "request 0" (gate-summary.txt:1-2). The verdict does not change -
F1's and F2's req0 sets are disjoint from B0's - but the decision variable and the printed column
are not the same field.

Read against the double-cold verdict: **cross-boot sha equality is possible, not impossible.** With
the DC window's p = (5,1,1,1)/8, two independent draws land equal with probability sum(p^2) =
28/64 = **0.4375**, so equality is expected in roughly 44% of pairs (double-cold-result-2026-12-04.md
s7 item 3). B0's req0 0ea5d1a6 recurring in 3 of 4 legs is exactly such an observed equality, and so
is F2's 2c7ecaac in 2 of 4.

Therefore: **no arm satisfied the sha clause at n=4.** That is a statement about this draw, not
about the mechanism. With the DC window's p = (5,1,1,1)/8, two cold draws land equal with
probability sum(p^2) = 0.4375 (DC s7 item 3), and B0-L1 shows it across windows - its n=2 and n=4
records carry identical request-0 and request-1 shas on the same engine, prompt and template, in
two separate boots. What the gate needs is every draw staying equal, and the per-prefill race
makes that unlikely rather than impossible: the clause as coded (every F1 req0 sha inside B0's
reference set, gate_summarize.py:128) passes by chance at about (6/8)^4 = 0.32 under the DC
frequencies. A FAIL at n=4 is therefore weak evidence about F1; more legs make a FAIL harder to
obtain by luck, and would equally expose an arm that holds equality. The operative reading of the
F1 sha FAIL in s3 is procedural - F1 does not pass - and it is not evidence that F1 is uniquely
bad.

## 6. The provenance note

The n=4 run reused the L1/L2 artifact paths of the frozen n=2 window, because gate_legs.sh keys legs
by ARM-Lk only. Six working-tree copies were overwritten in place as the run progressed.

| item | value | source |
|---|---|---|
| n=4 evidence | archived to divergence-withinboot-20261203-n4-20261204: 237 files, MANIFEST sha256 fa139d2e...f9e169e, 12 repointed records, 12 new + 6 kept helper logs | archive README.md; VERIFIED.json; manifest verified here (237 OK) |
| n=2 originals | committed at 7fcf722a4a8cfdcc2ae09fcd903e235c2ec870c3, the 57-path allow-list (digest 8f05e2ea...bd7d); recoverable | archive README.md; VERIFIED.json; git show 7fcf722a4a |
| repointed records | the 12 records with .elog/.hlog pointing into the archive; digests, request indices and log windows unchanged | archive README.md; confirmed here on B0-L1 (.elog under ...-n4-20261204/window/logs) |
| permanently lost | 24 **uncommitted** n=2 boot sidecars (four per reused key: configs/boot-<KEY>.json, logs/boot-<KEY>.env, logs/boot-<KEY>.console, logs/sampler-<KEY>.console) across the six reused keys. They were never committed, so no commit can restore them | archive README.md ("What cannot be restored"); JOURNAL, provenance entry |
| live-tree restore | **applied and verified** - the live tree is back to the n=2 originals (7 ledger lines, no 2026-12-04 rows, B0-L1 ts 2026-12-03T22:42:01) | JOURNAL, restore entry e56dbf5d4a; archive_gate_window_run.py committed at f6a399b7d1, guarded at eb1e4fe206, reviewed APPROVE-WITH-CHANGES at ff87579883; archive README completeness note 0d0f507402 |

At report time the live window tree held the n=4 records in the six reused directories (B0-L1
0ea5d1a6/dfbc3bf4, B0-L2 ee4cebc0/ff7406f7, F1-L1 a949bae8, F1-L2 4d057a8e, F2-L1 3d7007e1).
Checked against the n=2 records committed at 7fcf722a4a: B0-L2, F1-L1, F1-L2 and F2-L1 differ,
while **B0-L1 (0ea5d1a6/dfbc3bf4) and F2-L2 (2c7ecaac) are byte-identical across the two
windows**, so for those two legs the sha alone cannot distinguish them. B0-L1 is the cross-boot
equality s5b relies on.

The restore has since been applied and verified (journal e56dbf5d4a): the live window tree again
holds the 12-03 n=2 content, and the n=4 evidence lives in the archive. That is why this report
reads the archive, not the live tree: a report written against the restored live tree would
silently mix two windows.

Nothing was deleted and no committed record was lost. The loss is confined to 24 uncommitted
sidecar files that the n=2 run never committed; their n=4 counterparts are in the archive.

## 7. Limits

| # | limit | consequence |
|---|---|---|
| L1 | n=4 legs per arm | four draws per arm. Better than two, still small: the per-arm span here is 2.4-5.0% and the oracle's floor is 6.8-13.7% |
| L2 | the speed clause is undecidable at this n | 9-47 legs per arm would be needed for a 2% bar at this box's spread (s4). The +9.19% is a direction, not a priced magnitude |
| L3 | swap-residue confound **between** the two windows | 4062-4300 MiB here vs 7112-7285 MiB in the 12-03 rows. Cross-window speed comparison is confounded by boot state; **within** the 12-04 window all twelve legs share the same low-residue state, so the arm comparison is internally consistent |
| L4 | walls and tps are request-level | tps is request-0 generation tps (the engine's request-0 summary line, gate_leg_metrics.py:12); walls are the request pair's. Per-window timing (the decode-timing lines) would be a sharper instrument and is not used here |
| L5 | the ledger sha column is request 1 | the summary's per-leg sha column is request 1; its within-arm block prints the request-0 and request-1 groupings separately. This report names req0 and req1 separately in s5 and does not read the ledger column as a cold sha |
| L6 | the helper log slice is stale again | hlog_start == hlog_end == 1310 in all 12 records, the same stale-offset defect the DC report recorded (its L3). The engine-side per-send helper counters are the usable evidence; no per-leg helper activity is claimed here |
| L7 | nothing is promoted | the promotion decision and the fix-path decision are the operator's. This report prices a bound and states a gate result |
| L8 | the arm means are point estimates | B0 32.9, F1 35.925, F2 36.55 are arithmetic means of four legs each, with no interval attached. The interval is what s4's arithmetic bounds |

## 8. Next

| # | item | owner / note |
|---|---|---|
| 1 | **F1 does not pass (sha clause)** | the gate result stands and does not depend on the speed arithmetic. The operator decides what follows from a candidate that is faster on every leg but cannot hold sha equality |
| 2 | **the adaptive tier's speed cost direction is confirmed, its magnitude is not priced** | F2 (+11.09%) bounds the cost of removing adaptation; F1 (+9.19%) sits inside the noise floor. Pricing either needs 9-47 legs per arm, or a sharper instrument (per-window timing) |
| 3 | **the fix path remains the open engineering question** | a deterministic prefill group-split, localised upstream of the router's input per the DC report's s7: chunk shapes are identical across cold prefills, the router is deterministic given its input, so a differing group count implies the router's input differed. That is a hypothesis to measure, not a result |
| 4 | **the live-tree restore** | applied and verified (journal e56dbf5d4a): `--restore-originals --apply` put the 57 n=2 paths back from 7fcf722a4a, and the archive README carries the completeness note (0d0f507402). The 24 lost sidecars stay lost |
| 5 | **the n=2 cross-window comparison** | any speed comparison against the 12-03 window must carry L3's swap-residue confound; the 12-03 arms and the 12-04 arms did not run in the same boot state |

Every number above is from the files named beside it: the immutable archive's
window/gate-progress.tsv (the 12 rows dated 2026-12-04), window/logs/gate-summary.txt,
window/logs/gate-legs-n4-run.log, window/configs/boot-B0-L1.json, records-repointed/<KEY>/*.json
(all 12, shas and walls re-read here), README.md and VERIFIED.json (manifest verified here: 237 OK,
digest match); and from the live tree only the journal
JOURNAL-2026-12-03-withinboot-window-setup.md (the n=4 entries), the approved
double-cold-result-2026-12-04.md (its limits and power note) and its review
oracle-review-double-cold-result-2026-12-04.md.

STATUS: revised per oracle review 3ddf022864 (D1-D9); pending re-review.
