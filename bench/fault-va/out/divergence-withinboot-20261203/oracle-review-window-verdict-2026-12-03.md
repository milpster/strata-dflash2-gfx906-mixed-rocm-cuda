# Oracle review - the within-boot divergence window verdict (DIV-A1)

Review of window-verdict-2026-12-03.md (168 lines) against logs/DIV-A1-analysis.txt (181),
window-progress.tsv, leg-prefill-counter-table-2026-12-03.md, my own
oracle-review-window-harness-2026-12-03.md (commit 01b8841161) and
oracle-review-arms-divergence-map-2026-12-03.md s4. Read-only: no GPU, no build, no boot, nothing on
:8009, no process touched. One elog byte window was re-read (send 5, [36830:43016]); that is the only
thing I executed. Everything else is from files on disk.

VERDICT: **APPROVE-WITH-CHANGES**. The observational core is measured and holds: 8 sends -> 8 shas,
7/7 warm, every warm-warm first-logit pair bytes-not-equal with a stable argmax 760. The fold's
direction is right and (c) is correctly parked. But **three mechanism sentences are wrong or
unsupported, and they are the sentences the next window is built on**; two numbers in s2.2 are wrong;
and I found one **live analyzer defect that will corrupt the next window's counter comparison**.
None of that changes what the window measured - it changes what the measurement licenses.

## 1. Q1 - the fold: approve the observations, reject two mechanism sentences

### 1.1 What holds (re-checked against the analysis, no disagreement)

| claim | status | check |
|---|---|---|
| 8 sends, 8 distinct shas; 7/7 warm distinct | HOLDS | analysis:6-16, 82-91; all eight sha16 values distinct |
| every warm-warm first-logit pair bytes-not-equal | HOLDS | 0 of 21 pairs; range 0.58-1.53 recomputed pair by pair |
| argmax 760 in every warm-warm pair; top5 4/5-5/5 | HOLDS | no 3/5 and no argmax split among the 21 |
| wrap rows .5/.8 are a different prompt, 4.75-12.67 | HOLDS | .5-.8 = 4.747 is the low end, as quoted |
| cold s1 sha = 0ea5d1a6, 16/16 keys identical to A1-r1 | HOLDS | analysis:69-80 |
| A1-r2 8 of 16 keys, chunks 5-7, +2/+2/+25, helper_pairs 198/203/197 -> 195/202/196 | HOLDS | analysis detail rows; maxr absent on every differing key, as stated |
| 10/10 steps rc=0 | HOLDS | window-progress.tsv:1-11 |

### 1.2 The inference "first-logits differ -> noise enters in prefill numerics upstream of the router" is NOT sound as written

The dump is **248320 floats = the vocabulary logits** (analysis:95-104). That vector is produced at the
**end** of the first window's forward pass - after every MoE layer and every router in the network. A
difference in it therefore cannot be located "upstream of the router's top-k amplification"
(verdict:58-62). The artifact supports exactly one statement:

> the first window's forward pass is not reproducible bit-for-bit within one boot.

It cannot place the noise before the router, at the router, or after it. The verdict's own s4 Q1 admits
this ("Why do groups/ngx vary between boots? ... one cold sample per boot"), so s2.2 and s4 contradict
each other.

Two further problems with the same sentence:

- **"at the level of the last bits" (verdict:60-61) is quantitatively wrong, and it matters.**
  fp32 logits at magnitude ~10 have an ULP near 1e-6; a max|delta| of 1.0 is ~1e6 ULP, not last bits.
  A reordered reduction or a different atomic accumulation order moves a logit by ~1e-3; a *changed
  expert set* moves it by O(0.1-1). The measured band (0.58-1.53, top5 still 4/5-5/5) is the
  changed-expert-set band. So **the magnitude argues for a routing flip and against "tiny pre-router
  noise that gets amplified"** - the opposite of what the verdict says. The verdict reaches the right
  next step (TOPK bisect) from a premise that points away from it.
- **"prefill numerics" is the wrong name for 7 of 8 sends.** A warm send runs no chunked prefill; its
  first window is a 5-token read through `ver.run` (my s3.2). Only send 1 prefills. The verdict writes
  "prefill/window" once (verdict:60) and "prefill numerics" elsewhere; name it **first-window
  forward-pass numerics**.

### 1.3 Alternative readings of the same argmax-stable / delta-differing pattern

| # | reading | verdict's support | my read |
|---|---|---|---|
| R1 | marginal routing flip at one or more layers (the 14-leg mechanism) | not adopted | **best fit**: magnitude 0.5-1.5, top of distribution stable, first crossing at varying depth |
| R2 | GEMM / two-GPU all-reduce reduction-order noise | this is what "last bits" implies | **contradicted by magnitude** (~1e-3 expected, 0.5-1.5 measured) |
| R3 | lossy KV park/restore, i.e. a different restored KV per send | not tested | **not supported**: the cold .0 row's deltas to the seven warm rows are 0.51-1.15, i.e. *inside* the warm-warm band; a lossy restore would add a distinguishable extra perturbation. Caveat: the dumps carry no bitwise KV comparison |
| R4 | the dump's own sync perturbing the window it measures | not mentioned | cannot create the differences - identical for all sends (my R6). Can only mask |
| R5 | the flip is structured, not diffuse: s2 and s6 both first-differ at round 20 on the *same* alternative id 7611 | verdict:84 calls the depths "not one fixed position ... consistent with accumulated noise" | **weaker than stated**: 3 of 7 first-differ at exactly round 20, and two of them pick the same neighbour. That is a small set of specific near-ties crossed in different orders, not a geometric spread of accumulated noise |

R5 is a real difference in the next window's target: "accumulated noise crossing margins" predicts no
preferred crossing round; "a few specific near-ties" predicts exactly the observed clustering and says
the *identity* of the near-tie is reproducible even when the crossing is not.

### 1.4 A statistic the window should have reported and did not

Max|delta| over 248320 entries is a tail statistic. It says nothing about **how stable token 1 is**.
The dumps already on disk can give, at CPU cost: max|delta| restricted to the top-5 of either vector,
the delta at position 760, and the **top-1 margin** (logit[760] - runner-up) against the delta at those
positions. Without it, "the argmax survives" is not evidence of robustness - it may be a knife-edge
that happened to fall the same way 21 times. This is the one missing measurement that could change the
next window's design, and it costs no GPU.

### 1.5 Number errors in s2.2

| verdict | correct | why |
|---|---|---|
| "warm vs warm (28 pairs)" (verdict:51) | **21 pairs** | 7 warm first-window dumps, C(7,2)=21 |
| "35 non-wrap pairs" (verdict:52) | **28 pairs** | 8 non-wrap dumps, C(8,2)=28 = 21 warm-warm + 7 cold-warm |
| "same (760) in all 28" | in all 21 | follows |

The three quoted ranges (0.58-1.53, 0.51-1.53, 4.75-12.67) are correct - I recomputed every pair. Only
the counts are wrong. The counts matter because "0 of 21" and "0 of 28" are the numbers that become the
next window's null, and a wrong n in the pre-registered baseline is a free way to lose an argument later.

### 1.6 s3(b) closes the cache-restore candidate without evidence

verdict:123-125: "warm sends with identical cache state ... Per-launch numeric noise therefore exists
independently of any cache restore difference". Two problems:

- **Every warm send IS a cache restore.** There is no warm send that is not one. What is identical is
  the *reuse count* (119914 reused, 5 read), not the cache state. The claim as written is not
  falsifiable by this window.
- The verdict's own evidence (s1 line 21, "Send 2 is the RAM-tier resume; sends 3-8 restore after a disk
  park (analysis:6-16, cache column)") **is not in the cache column**: sends 2 through 8 print the
  identical token string `disk_park_skip1,idle_skip1,parked1` (analysis:7-16). The tier distinction is
  an inference the cited source does not carry. Cite the elog park/restore lines or drop the tier claim.

What *is* supported: the delta magnitudes do not cluster by send index or by the printed cache-event
column, and the cold (no-restore) row sits inside the warm band. That is enough to say a lossy restore
is not the dominant term; it is not enough to say the restore path is excluded.

## 2. Q2 - is (c) moot, partly answered, or still required?

**Moot as a window, and answered negatively as a test.** The trigger in my s3.5 was explicit: (c) only
if the warm sends come back identical. They came back 7/7 distinct. (c) was a *chunked-prefill* test;
the defect is now demonstrated on a path that runs no chunked prefill. It cannot localize what it was
built to localize.

"Partly answered" (verdict:128) is right but understates the record. Pooling every cold boot of the
A0/A1 pair on this pin:

| boot | cold sha | canonical 0ea5? |
|---|---|---|
| A0-r1 | 0ea5d1a6 | yes |
| A0-r2 | 0ea5d1a6 | yes |
| A1-r1 | 0ea5d1a6 | yes |
| A1-r2 | 02beed93 | no |
| DIV-A1 s1 | 0ea5d1a6 | yes |

That is **4/5 on the canonical value, not 1/2**. (Arm caveat: A1 = A0 + STRATA_NATIVE_MOE_LPR=1, so the
pool mixes one knob; I leave out A4-r2/A5-r2 although they also land on 0ea5, because their knobs
differ.) The consequence is the opposite of what a rate estimate would be for: **cold-vs-cold equality
is a test with a ~80% false-pass rate on the unmodified arm.** It cannot certify a knob, and 3 boots
cannot fix it (0 of 3 has a 95% upper bound of 0.71, so "three identical" would prove nothing either).

The single question a 3-boot window could answer that nothing else does: *the false-pass rate of cold
equality, precisely enough to be used as a pass criterion.* The pooling above already answers it well
enough to reject the criterion. So: **do not spend the window.** What replaces it is a within-boot
statistic whose null is "never equal" - warm first-logit byte equality, baseline 0 of 21. That is the
only metric in the artifact set with a near-zero false-pass rate, and it costs ~2.5 min of warm sends
instead of ~35 min of boots.

## 3. Q3 - the correlation is strong; "MMQ grouping" is the wrong name for it

### 3.1 Not n=2, and the verdict under-uses its own best evidence

Between boots the correlation is **n=14 and 14/14** (leg-prefill-counter-table, committed): the clean
set {A0-r1, A0-r2, A1-r1, A4-r2, A5-r2} is *exactly* the set with zero counter keys differing *and*
sha 0ea5, and all 9 dirty legs have counter drift. The verdict cites that table only for TESTPREFAULT
(verdict:130, 160) and never uses its clean-set agreement, which is stronger than the in-window n=2 it
does use. Use it.

### 3.2 But the counter is a routing detector, not a measure of MMQ kernel variance

`groups == ngx == #(layer,expert) launches` is computed **from** the routing output (my s4, read from
prefill.cpp:6746,6759). If routing were identical, the grouping counts would be identical. So a
groups/ngx change is a *symptom of a changed routing decision*, one step downstream of the router's
output - it is not evidence about the MMQ kernel's determinism. "The MMQ grouping variance between
boots is the entry-point candidate" (verdict:118) conflates the detector with the mechanism, and s4 Q1
("Why do groups/ngx vary?") shows the verdict does not actually know the mechanism.

Sharper and defensible: **the measured correlate is a changed routing decision (expert set), which
accompanies reply divergence 14/14 between boots and 2/2 in-window.** Whether the router kernel itself
is nondeterministic (TOPK_FIT17/TOPK_REG) or is faithfully amplifying a last-bit difference in its
input is exactly the question the bisect answers - and a negative bisect would be informative, not a
dead end.

### 3.3 A competing mechanism the verdict omits

maxr-only divergence at **gpu0 chunk 6 in A3-r1, A4-r1, A5-r1** (4907544 -> 4907520, groups/ngx equal;
leg-prefill-counter-table, "maxr finding"). From the s5 wrap counters I read, 534 tokens give
133648+96120 = 229768 rows, i.e. maxr = sum over (token,layer) of k, not tokens x k. A top-k flip
*preserves* that total; a -24 change means either the chunk held a different number of tokens or some
(token,layer) routed to fewer than k experts (row drop / tail-skip). That is a **chunk-composition or
row-drop mechanism**, not a marginal top-k flip, and it is absent from the verdict. It is also the one
piece of committed evidence pointing at boot-level chunking rather than at routing.

### 3.4 Cheap thickening, no GPU, in value order

| # | item | cost | what it buys |
|---|---|---|---|
| 1 | cite the 14-leg clean-set agreement (already committed) | 0 | turns n=2 into n=14 |
| 2 | **s5's two counters are the wrap-up's 535-token read, not a warm counter**: I read the elog window - chunk 9, gpu0 groups 7032 maxr 133648, gpu1 5089/96120 | already done here | the counter path is **not blind on warm sends, it is blind on reads <= --short-read (64)**. s5's wrap read 535 > 64 printed; s7's wrap read 19 < 64 did not. This is a free instrumentation lever for the bisect |
| 3 | top-5-restricted delta + top-1 margin from the existing dumps (s1.4) | ~20 lines CPU | decides whether token-1 stability is luck or robustness |
| 4 | A6-r2's counter diff is **4 keys, not 6**: 2 of the "presence" keys are the wrap's chunk 9, not routing (see L1 in s5.2) | 0 | removes a spurious structural finding |
| 5 | the s2-vs-s3-8 tier claim | elog grep | needed before tier can be used at all |

## 4. Q4 - the next GPU window

### 4.1 Split the proposed step; only half of it belongs in a GPU window

"First-flip localization" as normally meant (which kernel first diverges; router input vs router
output) needs a hidden-state dump at layer boundaries - that is a **build**, i.e. fixer work, not a
driver window. Do not bolt it onto the bisect. The bisect is the right *single* window because it is
decisive in both directions:

| outcome | conclusion | next |
|---|---|---|
| PASS (deterministic) | the gfx906 top-k kernel is the mechanism | confirm on the cold path via counters; then the fix |
| FAIL (still nondeterministic, same band) | TOPK_* excluded for ~12 min of GPU | the build-side localization is now justified |
| PARTIAL (e.g. 18/21 pairs equal) | the knob removes one of several sources | repeat the same arm once before moving on |

### 4.2 What the bisect must compare - all three artifacts, one primary

Given warm sends already diverge at token 1 with the same argmax, **reply shas cannot be the primary
metric**: under the baseline the arm produces 7 distinct shas no matter what the knob does. The
comparison set, with the null each one has:

| rank | metric | baseline (DIV-A1, same pin/arm/template) | rule |
|---|---|---|---|
| **1 PRIMARY** | first-logits **byte equality**, warm-vs-warm | **0 of 21 pairs equal** | determinism = 21/21 equal; one differing pair refutes |
| 2 | max&#124;delta&#124; distribution | 0.58-1.53, top5 4/5-5/5 | readout of *how* it failed; a collapse to ~1e-3 rather than 0 is a third, pre-registered outcome ("reduction-order noise, not routing") |
| 3 | spec-trace first-differ round | 1 / 8 / 20 / 29 / 38 | corroboration; must be "none" if the logits are equal |
| 4 | reply shas | 7/7 distinct | corroboration only, never pass/fail |
| 5 | cold counters (1 send) | vs A1-r1 (0 keys) and A1-r2 (8 keys) | **non-decisional, n=1**: report, do not gate |

Item 1 is the only metric in the whole artifact set whose baseline is "never equal", which is why it
carries the pass/fail. This is also the reason DIV-A1 is reusable as the control: the metric is
*boot-local* (each boot is its own null), so comparing the knob boot's within-boot equality rate to
DIV-A1's does not inherit the between-boot confound that sinks the cold-vs-cold design.

### 4.3 Arms and sends

| field | value | reason |
|---|---|---|
| boots | **1** | one boot = one arm; the env is read once (static), so a knob cannot be toggled per send |
| arm | **A1 + STRATA_GFX906_TOPK_FIT17=0**, TOPK_REG left at 2 | FIT17 is the specialised narrow-fit kernel, the one whose behaviour can depend on the top-k count boundary (s4 Q1's "count-dependent split") |
| sends | 1 cold + 7 warm, same template sha 1367e0c0, same pin sha verified, fresh cache dir | keeps both comparators alive: warm band and cold counters |
| port / prod | :8009 rule as usual; prod down only for the boot | standing lane rules |

**Same A1 config: yes.** A1 is the only arm that has both a clean cold baseline (0ea5 = A1-r1) and a
measured warm divergence, and A1-r1/A1-r2 are its counter baselines. The two knob keys are inherited
from A0, so the arm is A1 with exactly one key changed - the smallest possible delta, and the only one
whose result is interpretable against this window.

### 4.4 Optional free add, if the analyzer is touched first

Give one warm send a read > 64 tokens (s3.4 item 2) so the chunked path prints routing counters on a
warm send. That would tie a warm send's logits to a counter tuple - the exact gap in s4 Q3 - at the
cost of one send and no build. Do it only if the pass-keying fix (s5.2) is in; otherwise those
counters land in pass 0 and poison the comparison.

## 5. Q5 - overreach and missing limits

### 5.1 Claims that overreach their citation

| # | claim | line | problem |
|---|---|---|---|
| O1 | "noise enters in the prefill numerics upstream of the router's top-k amplification ... at the level of the last bits" | 58-62 | dump is downstream of every router; magnitude is ~1e6 ULP, not last bits; warm sends run no prefill |
| O2 | "the MMQ grouping variance between boots is the entry-point candidate" | 118 | the counter measures routing output; grouping is computed from it. Symptom, not entry point |
| O3 | "measured twice ... once as a between-launch logit difference with no counter drift visible" | 119-120 | absence of counters is not absence of drift; warm sends print none (verdict itself says so at 141) |
| O4 | "Per-launch numeric noise therefore exists independently of any cache restore difference" | 125 | every warm send is a restore; only the reuse count is identical |
| O5 | "Send 2 is the RAM-tier resume; sends 3-8 restore after a disk park (cache column)" | 21 | the cache column prints the same tokens for s2-s8 |
| O6 | "28 pairs" / "35 non-wrap pairs" | 51-52 | 21 / 28 |
| O7 | "the flip is not one fixed position ... consistent with accumulated last-bit logit noise" | 84 | 3 of 7 at round 20, two of them on the same alternative id 7611: structured near-ties, not a uniform crossing depth |
| O8 | "confounds: none named ... quiet box, no game" | 19 | sourced to an "operator run report" with no on-disk artifact; the strongest environmental premise in the report has no file |

### 5.2 Missing limits

| # | missing limit | consequence |
|---|---|---|
| L1 | **live analyzer defect**: pass detection keys on `chunk == 1 and gpu in seen_chunk1` (analyze_withinboot.py:113-116), but the chunk index **continues across requests within a boot** - s5's wrap is chunk 9, and the analyzer filed it as pass 0 ("2+0", and s1-vs-s5 reports chunk 1-8 as present->absent). Any wrap read > 64 tokens therefore injects extra pass-0 keys | in a cold-vs-cold window (the only place counters are decisive) this produces false "present -> absent" divergence. My C7 was applied but does not cover it. **MUST fix before any window compares cold sends** |
| L2 | the dump->send mapping is "by prompt-line count" (analysis:94) - the dump files carry no request id | mapping is an inference; correct here (it reconciles with the wrap lines) but unverified |
| L3 | the dump is assumed to be pre-sampling raw logits | source-read (generate.cpp:23452-23466), not disassembled; if it is post-processing, the delta reading changes |
| L4 | one boot | establishes existence, not rate. The 7/7 warm result bounds the per-launch divergence rate only at >=0.65 (95%) |
| L5 | no top-1 margin / top-5-restricted delta | "argmax survives" is unquantified (s1.4) |
| L6 | the maxr-only divergence in A3-r1/A4-r1/A5-r1 is not addressed | a competing mechanism (chunk composition / row drop) is left out of the fold |
| L7 | A1-r1's log is appended across 4 boots (my s7, arms review s7) | "byte-identical to A1-r1" rests on the record's elog byte window being right - it is, but say so |

### 5.3 One thing the report gets right that is worth keeping verbatim

The s2.4 comparison direction (window value -> baseline value) is unambiguous and correct: the window
reproduces A0-r1/A1-r1's 9210 and A1-r2 is the +2 outlier, so the cold send landed on the clean value
and the *baseline* is the drifted one. That framing survives every change below.

## 6. Changes required

| # | change | where | cost |
|---|---|---|---|
| C1 | rewrite s2.2's mechanism sentence: "the first window's forward pass is not bit-for-bit reproducible; the delta magnitude (0.5-1.5, top5 4/5-5/5) is the changed-expert-set band, so a routing flip is the best-fitting reading, and the dump cannot place it before or at the router" | verdict 58-64 | 1 para |
| C2 | delete "upstream of the router", "last bits", "prefill numerics" for warm sends; rename to first-window forward-pass numerics | 58-62, 125 | 3 phrases |
| C3 | fix the pair counts to 21 and 28 | 51-52 | 2 numbers |
| C4 | s3(b): replace "independently of any cache restore difference" with "the deltas do not cluster by send index or by the printed cache-event column; the cold row sits inside the warm band, so a lossy restore is not the dominant term". Drop or evidence the RAM-tier/disk-park split | 21, 123-125 | 2 sentences |
| C5 | s3(a): replace "MMQ grouping variance ... entry point" with "changed routing decision"; drop "no counter drift visible"; add the 14-leg 14/14 clean-set agreement; add the maxr-only divergence as an open competing mechanism | 116-122 | 1 para |
| C6 | s3(c): replace "1 of 2" with the pooled 4/5, and state the consequence - cold equality has a ~80% false-pass rate and cannot be a pass criterion | 128-131 | 2 sentences |
| C7 | record the quiet-box/no-game confound in a file, or mark it unverified | 19 | 1 line |
| C8 | add L1 (pass keying) to the limits **and fix the analyzer before the next window** | s5 / analyzer:113-116 | ~10 lines + 1 self-test case |
| C9 | add the top-5-restricted delta and top-1 margin to the analysis before the next boot | analyzer | ~20 lines |
| C10 | add L2/L3 (dump mapping, raw-logits assumption) to the limits | s5 | 2 lines |

## 7. Verdict

**APPROVE-WITH-CHANGES.** The window is sound, the run is clean, and the central observation - warm
sends diverge with the argmax intact - is measured, not inferred. The fold's *conclusions* survive; its
*mechanism sentences* do not, and C1-C6 are required before this report is cited as the basis for the
next window. C8 is required before the next window runs at all.

**The single recommended next GPU window (one boot, ~12 min):**

1. Arm: A1 with **STRATA_GFX906_TOPK_FIT17=0** only (TOPK_REG stays 2); same pin sha, same template, fresh cache.
2. Sends: 1 cold + 7 warm, identical body, greedy.
3. Primary: **warm-vs-warm first-logits byte equality** - baseline 0/21, pass = 21/21.
4. Secondary: max|delta| band (0.58-1.53 today; 0 = pass, ~1e-3 = pre-registered "reduction-order, not routing"), spec first-differ (1/8/20/29/38 today; "none" = pass), reply shas (corroboration only).
5. Cold counters vs A1-r1/A1-r2: **report only, n=1, never a gate**.
6. Preconditions: C8 (pass keying) and C9 (top-5/margin) in place; the 21/28 counts corrected.
7. Do not add a second arm, a second boot, or build-side localization to this window.
