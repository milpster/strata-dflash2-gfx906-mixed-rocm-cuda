# Window verdict - within-boot divergence, DIV-A1 (2026-12-03 19:27-19:36)

Scope: one boot, eight identical greedy sends, read in the oracle's order
(warm-vs-warm shas -> first logits -> spec trace -> cold counters vs A1-r1/A1-r2).
Evidence: logs/DIV-A1-analysis.txt (181 lines) unless a row says otherwise.
Read-only: nothing was run, no process touched, :8009 not contacted.
Revision: mechanism sentences and pair counts corrected per
oracle-review-window-verdict-2026-12-03.md C1-C7 (sections 1.2, 1.3, 1.5, 1.6, 2, 3, 5).

## 1. Window identity

| field | value | source |
|---|---|---|
| boot | DIV-A1, one engine process, engine_pid 3683151 | window-progress.tsv:4-5 |
| pin | castagna-ab-pin-20261203-fix1, engine sha256 28c31860... | JOURNAL setup header; oracle-review-window-harness s1 row 2 (sha recomputed, MATCH) |
| arm config | castagna-ab-window-2026-12-03/configs/A1.json (A0 + STRATA_NATIVE_MOE_LPR=1) | JOURNAL setup, "WHY A1" |
| request template | sha 1367e0c0..., .temperature = 0 (greedy from the template, not the config) | JOURNAL setup, "WHY THE WINDOW IS GREEDY" |
| sends | 8 (4 driver calls DIV1..DIV4); s1 cold read=119919, s2-s8 warm reused=119914 read=5 | analysis:18-28 |
| steps | 10 of 10 rc=0 (traces, config, boot 19:29:09, identity, run1-run4, analysis 19:36:09, stop 19:36:34) | window-progress.tsv:1-11 |
| prod after | restored, health 200, engine 6e2b48f4 | run report, no on-disk artifact (see confounds) |
| confounds | none recorded in an on-disk artifact. The quiet-box / no-game premise is UNVERIFIED (no file carries it; oracle review s5.1 O8). STRATA_AI_DIR and STRATA_DATA_DIR were reported unset before the boot, which the harness's own env-leak warning is the check for (oracle-review-window-harness s4 C8) | oracle review s5.1 O8; oracle-review-window-harness s4 C8 |

Cold send wall 262.75 s; warm sends 12.6-37.5 s (analysis:6-16). The cache column prints the same
park/skip/park tokens for s2 through s8 (analysis:7-16); a RAM-tier versus disk-park split between
those sends is NOT carried by that column and is dropped here (oracle review s1.6, O5). Two wrap-up
re-reads exist: s5 at 535 read tokens, s7 at 19 (analysis:24,26).

## 2. Verdict, in the oracle's read order

### 2.1 Response shas - 8 sends, 8 distinct replies: DIVERGENT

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

7 warm sends -> 7 distinct warm replies (analysis:82-91). The warm path is not deterministic on this
pin. A warm send runs no chunked prefill: its first window is a 5-token read through ver.run, which
still runs attention, MoE and routing (oracle-review-window-harness s3.2).

### 2.2 First logits - the first window's forward pass is not bit-reproducible

10 dumps (one per first window; .5 and .8 are the 120449-token wrap-up re-reads, a different prompt
and excluded). Eight first-window dumps: .0=s1 cold, .1=s2, .2=s3, .3=s4, .4=s5, .6=s6, .7=s7,
.9=s8 (analysis:94-105). Each dump is 248320 floats: the vocabulary logits.

| pair set | n pairs | bytes equal | max abs delta | argmax | top5 overlap |
|---|---|---|---|---|---|
| warm vs warm (7 dumps) | 21 | none (0 of 21) | 0.58-1.53 | same (760) in all 21 | 4/5-5/5 |
| non-wrap, including the cold .0 row (8 dumps) | 28 | none (0 of 28) | 0.51-1.53 | same (760) in all 28 | 4/5-5/5 |
| wrap rows .5/.8 vs any other dump | 17 | none | 4.75-12.67 | 40 / 1919 vs 760 | 1/5-5/5 |

Counts corrected: 21 warm-warm pairs (C(7,2)) and 28 non-wrap pairs (C(8,2)), not 28 and 35
(oracle review s1.5, O6). The three ranges are unchanged and were recomputed pair by pair
(analysis:107-153). The 0.51 minimum is the cold-vs-warm pair .0/.7; warm-only is 0.58-1.53.

Interpretation (oracle review s1.2, s1.3, C1, C2). The dump is produced at the END of the first
window's forward pass, after every MoE layer and every router. So the artifact supports exactly one
statement: the first window's forward pass is not reproducible bit-for-bit within one boot. It cannot
place the noise before the router, at the router, or after it. The sentence "upstream of the router's
top-k amplification" is withdrawn, and so is "prefill numerics" as a name: only send 1 prefills; the
correct name is first-window forward-pass numerics.

The magnitude is the part that discriminates. fp32 logits of order 10 have an ULP near 1e-6, so a
max|delta| of 0.5-1.5 is on the order of 1e6 ULP, not "the last bits" (withdrawn). A reordered
reduction or a different atomic accumulation order moves a logit by about 1e-3; a changed expert set
moves it by 0.1-1. The measured band, with the top of the distribution stable at 760 and top5 at
4/5-5/5, is the changed-expert-set band.

| # | reading of the same pattern | standing |
|---|---|---|
| R1 | marginal routing flip at one or more layers | BEST FIT: magnitude 0.5-1.5, top of distribution stable, first crossing at varying depth |
| R2 | GEMM / two-GPU all-reduce reduction-order noise | CONTRADICTED by magnitude (expect ~1e-3, measured 0.5-1.5) |
| R3 | lossy KV park/restore, a different restored KV per send | NOT SUPPORTED: the cold .0 row's deltas to the warm rows are 0.51-1.15, inside the warm band (s1.6, C4). Caveat: the dumps carry no bitwise KV comparison, so this is "not the dominant term", not "excluded" |
| R4 | the dump's own sync perturbing the window it measures | cannot create the differences (identical for every send); can only mask |
| R5 | structured near-ties rather than diffuse accumulated noise | SUPPORTED by the trace (s2.3): 3 of 7 first-differ at round 20, two of them on the same alternative id |

So the first generated token's logits already differ on every launch within one boot, with the argmax
unchanged (760). The best-fitting reading is a changed expert set somewhere in the first window's
forward pass; the dump cannot say where. The argmax survives at token 1, so the first committed token
agrees and the replies diverge only from the spec rounds on (2.3).

### 2.3 Spec trace - first differing round per send

Rounds are traced from the second window on (generate.cpp:23240, first_window excluded), so token 1
is only in the logits dump. Reference: s1 first round commits [1156, 682, 3766].

| send | rounds | first diff vs s1 | ids at that round | reference ids |
|---|---|---|---|---|
| s1 | 179 | none | - | - |
| s2 | 299 | round 20 | [487, 328, 7611] | [487, 328, 29554] |
| s3 | 239 | round 8 | [10968] | [24297] |
| s4 | 233 | round 1 | [264, 1546, 1248] | [264, 10632] |
| s5 | 190 (+133 wrap block) | round 20 | [487, 328, 39242] | [487, 328, 29554] |
| s6 | 192 | round 20 | [487, 328, 7611] | [487, 328, 29554] |
| s7 | 186 (+136 wrap block) | round 29 | [487, 328, 8298] | [487, 328, 23429] |
| s8 | 143 | round 38 | [487, 328, 3112] | [487, 328, 5334] |

(analysis:155-176). Warm-vs-warm divergence is direct: s4 diverges at round 1, s3 at round 8. The
depth is not a fixed position, but the pattern is not a diffuse spread either: 3 of 7 sends first
differ at exactly round 20, and two of those (s2, s6) pick the same alternative id 7611. That reads
as a small set of specific near-ties crossed in different orders, not as uniformly accumulating noise
(oracle review s1.3 R5, O7). It predicts that the identity of a near-tie is reproducible even when the
crossing is not, which is a different target for the next window than "accumulated noise".

### 2.4 Cold counters vs the two recorded baselines

| baseline | keys compared | keys differing | first differing | detail |
|---|---|---|---|---|
| A1-r1/A1 (sha 0ea5d1a684a4997c) | 16 | 0 | - | byte-identical, same sha as the window cold send |
| A1-r2/A1 (sha 02beed9361ef4720) | 16 | 8 | chunk 5 gpu 0 | groups/ngx 9210->9212, helper_pairs 198->195 |

A1-r2 detail, pass 0, window value -> baseline value (analysis:69-80):

| key | fields |
|---|---|
| chunk 5 gpu 0 | groups_gu/dn 9210->9212, ngx_gu/dn 9210->9212, helper_pairs 198->195 |
| chunk 5 gpu 1 | groups/ngx 5826->5828 |
| chunk 6 gpu 0 | helper_pairs 203->202 |
| chunk 6 gpu 1 | groups/ngx 5931->5956 |
| chunk 7 gpu 0 | groups/ngx 9507->9510, helper_pairs 197->196 |
| +3 more keys | groups/ngx only |

The comparison direction is unambiguous and worth keeping: the window reproduces A1-r1's 9210 and
A1-r2 is the +2 outlier, so the cold send landed on the clean value and the baseline is the drifted
one (oracle review s5.3). maxr is equal on every differing key here; the difference is in the count
of routed (layer,expert) pairs and in helper_pairs. Chunks 1-4 are identical to both baselines.
Caveat: A1-r1's engine log is appended across 4 boots, so "byte-identical to A1-r1" rests on the
record's elog byte window being the right slice; it is, but the dependency is recorded (oracle review
s5.2 L7).

## 3. The fold

(a) Cold-vs-cold reproduction is not universal, and the correlation is stronger than two samples.
Across the committed 14 legs the clean set {A0-r1, A0-r2, A1-r1, A4-r2, A5-r2} is exactly the set with
zero counter keys differing and sha 0ea5d1a6; all 9 dirty legs have counter drift (leg-prefill-counter-table
s1, "Attribution"; oracle review s3.1). That is 14 of 14 legs, not the in-window 2. The measured
correlate is a changed routing decision, i.e. a different expert set, which accompanies reply
divergence 14/14 between boots and 2/2 in-window.

Naming correction: groups and ngx are computed FROM the routing output (groups == ngx == the number of
(layer,expert) launches), so a groups/ngx change is a symptom of a changed routing decision one step
downstream of the router. It is not a measurement of MMQ kernel variance, and "the MMQ grouping
variance between boots is the entry-point candidate" is withdrawn (oracle review s3.2, O2). Whether the
router kernel itself is nondeterministic (TOPK_FIT17/TOPK_REG) or is faithfully amplifying a last-bit
difference in its input is exactly what the bisect answers; a negative bisect is informative.

Absence of counters is also not absence of drift: warm sends print none for reads of at most 64 tokens
(s3.4 item 2), so the withdrawn "no counter drift visible" claim (O3) cannot be made either way.

Competing mechanism, previously omitted: maxr alone diverges at gpu0 chunk 6 of A3-r1, A4-r1 and
A5-r1 (4907544 -> 4907520) with groups/ngx equal (leg-prefill-counter-table, "maxr finding"; oracle
review s3.3). maxr is the chunk's total routed rows. A marginal top-k flip preserves that total, so a
-24 change means either the chunk held a different number of tokens or some (token,layer) routed to
fewer than k experts (row drop, or tail-skip). That is a chunk-composition or row-drop mechanism
pointing at boot-level chunking rather than at routing, and it stays open.

(b) Within one boot, the seven warm sends share the same reuse count (119914 reused, 5 read) and give
7 distinct replies, different first-token logit bytes, the same argmax (760), and a first differing
spec round of 1/8/20/29/38. What this supports: the deltas do not cluster by send index or by the
printed cache-event column, and the cold row, which is no restore at all, sits inside the warm band.
So a lossy park/restore is not the dominant term (oracle review s1.6, C4). What it does not support:
"independently of any cache restore difference" is withdrawn, because every warm send IS a restore and
only the reuse count is identical; the claim as written is not falsifiable by this window (O4).

(c) The parked cold-vs-cold 3-boot window is MOOT, and answered negatively as a test (oracle review
s2). Its trigger was "only if the warm sends come back identical"; they came back 7/7 distinct, and it
was a chunked-prefill test while the defect is now demonstrated on a path that runs no chunked
prefill. Pooling every cold boot of the A0/A1 pair on this pin:

| boot | cold sha | canonical 0ea5? |
|---|---|---|
| A0-r1 | 0ea5d1a6 | yes |
| A0-r2 | 0ea5d1a6 | yes |
| A1-r1 | 0ea5d1a6 | yes |
| A1-r2 | 02beed93 | no |
| DIV-A1 s1 | 0ea5d1a6 | yes |

That is 4 of 5 on the canonical value, not 1 of 2 (arm caveat: the pool mixes one knob, A1 = A0 +
STRATA_NATIVE_MOE_LPR=1; A4-r2 and A5-r2 also land on 0ea5 but are left out because their knobs
differ). The consequence is the opposite of a rate estimate: cold-vs-cold equality has a ~80%
false-pass rate on the unmodified arm, cannot certify a knob, and 3 boots cannot fix it (0 of 3 has a
95% upper bound of 0.71, so "three identical" would prove nothing either). Do not spend the window.

What replaces it is a within-boot statistic whose null is "never equal": warm-vs-warm first-logits
byte equality, baseline 0 of 21 (oracle review s2, s4.2). It has a near-zero false-pass rate and
costs ~2.5 min of warm sends instead of ~35 min of boots, and it is boot-local, so comparing a knob
boot to DIV-A1 does not inherit the between-boot confound that sinks cold-vs-cold.

Next GPU step, split as the oracle requires (s4.1). First-flip localization in the strict sense
(which kernel diverges, router input versus router output) needs a hidden-state dump at layer
boundaries, which is a build and therefore fixer work, not a driver window. The single GPU window is
the knob bisect: one boot, A1 plus STRATA_GFX906_TOPK_FIT17=0 (TOPK_REG stays 2), 1 cold + 7 warm,
same pin and template, fresh cache. It is decisive in both directions: 21/21 equal means the top-k
kernel is the mechanism; still-divergent in the same band excludes TOPK_* for ~12 min and justifies
the build-side work; a partial result means the knob removes one of several sources. Primary metric is
first-logits byte equality; max|delta| band and spec first-differ round are readouts; reply shas are
corroboration only; the cold counters are n=1 and never a gate.

## 4. Open questions this window cannot answer

| # | question | why the window cannot answer it |
|---|---|---|
| Q1 | Why does the routing decision differ between boots, and why do groups/ngx follow it? The detector is the routing output; the causes to test are a nondeterministic router kernel (thread scheduling, count-dependent top-k split) versus a last-bit input difference the router amplifies faithfully. helper_pairs 203->202 and 198->195 suggest a count-dependent boundary | one cold sample per boot; the counter path prints only for reads above 64 tokens, so no within-boot counter series exists on the 5-token warm windows (oracle review s3.4 item 2; analysis:30-66) |
| Q2 | Do the first-token logit deltas scale with chunk count or with helper pairing? | the deltas are measured on the 5-token window read, which runs no chunked prefill and prints no counters; the cold send's counters and its logits are not separable from the cache-path difference in one sample |
| Q3 | Is the per-launch logit noise the same mechanism as the between-boot routing difference, or a second one? | both are visible, but no artifact ties a warm send's logits to a counter tuple. One lever exists without a build: give one warm send a read above 64 tokens so the chunked path prints counters (oracle review s3.4 item 2, s4.4); the pass-keying fix has landed (commit 4b691acc, L1 below), so logs/DIV-A1-analysis-passfix.txt is the corrected evidence and the counters would now be keyed to that send |
| Q4 | Is token-1 stability at argmax 760 luck or margin? | max|delta| is a tail statistic; the top-5-restricted delta and the top-1 margin are computable from the existing dumps at CPU cost and were not computed (oracle review s1.4) |

## 5. Provenance

| claim | file:line |
|---|---|
| 8 sends, 8 shas, warm 7/7 | DIV-A1-analysis.txt:6-16, 82-91 |
| prompt totals, cold 119919, warm 119914/5 | DIV-A1-analysis.txt:18-28 |
| counters print only above 64 read tokens (s5 wrap 535 printed, s7 wrap 19 did not) | DIV-A1-analysis.txt:7-16, 24, 26; oracle-review-window-verdict-2026-12-03.md s3.4 item 2 |
| cold vs A1-r1 identical, vs A1-r2 8 keys | DIV-A1-analysis.txt:69-80 |
| 10 first-logits dumps, mapping, shas | DIV-A1-analysis.txt:94-105 |
| pairwise deltas, argmax, top5; counts 21 and 28 | DIV-A1-analysis.txt:107-153; oracle-review-window-verdict-2026-12-03.md s1.5 |
| logits are vocab-wide and downstream of every router; ULP magnitude | oracle-review-window-verdict-2026-12-03.md s1.2 |
| ranked readings R1-R5 | oracle-review-window-verdict-2026-12-03.md s1.3 |
| cold row inside the warm band (R3 not supported) | oracle-review-window-verdict-2026-12-03.md s1.3, s1.6 |
| spec-trace rounds and first differing round | DIV-A1-analysis.txt:155-176 |
| round-20 clustering / same alternative id 7611 | DIV-A1-analysis.txt:169, 173; oracle-review-window-verdict-2026-12-03.md s1.3 R5 |
| pin sha, template, A1 rationale, 8-send rationale | JOURNAL-2026-12-03-withinboot-window-setup.md (header, "WHY A1", "WHY THE WINDOW IS GREEDY", C5) |
| read order, first-logits > spec-trace > counters | oracle-review-window-harness-2026-12-03.md s3.4, s6 |
| warm send = 5-token window read through ver.run, router exposed | oracle-review-window-harness-2026-12-03.md s3.2 |
| env-leak warning | oracle-review-window-harness-2026-12-03.md s4 C8 |
| 14-leg clean set, clean-set agreement n=14 | leg-prefill-counter-table-2026-12-03.md s1, "Attribution"; oracle-review-window-verdict-2026-12-03.md s3.1 |
| groups/ngx computed from routing | oracle-review-window-verdict-2026-12-03.md s3.2 (source: prefill.cpp:6746,6759) |
| maxr-only divergence at gpu0 chunk 6 | leg-prefill-counter-table-2026-12-03.md "maxr finding"; oracle-review-window-verdict-2026-12-03.md s3.3 |
| TESTPREFAULT two cold prefills diverged in one boot | leg-prefill-counter-table-2026-12-03.md "TESTPREFAULT" |
| pooled 4/5 cold evidence and ~80% false-pass | oracle-review-window-verdict-2026-12-03.md s2 |
| (c) moot; replacement metric 0/21; bisect design and outcomes | oracle-review-window-verdict-2026-12-03.md s2, s4.1, s4.2, s4.3 |
| first-flip localization is build-side, not a driver window | oracle-review-window-verdict-2026-12-03.md s4.1 |
| steps, rc, boot/stop times | window-progress.tsv:1-11 |
| prod restore health 200 / engine 6e2b48f4 | run report, not in the analyzer output |

## 6. Limits

| # | limit | consequence |
|---|---|---|
| L1 | RESOLVED as of commit 4b691acc (fixer lane, parent-verified, pushed). Counters are now keyed (request, pass, relative chunk, gpu) instead of (pass, raw chunk, gpu), which is what the defect needed: pass detection keyed on chunk == 1 (analyze_withinboot.py:113-116) while the chunk index continues across requests within a boot, so s5's 535-token wrap read became chunk 9 and was filed as pass 0 ("2+0"). Self-test 57/57. Corrected artifact: logs/DIV-A1-analysis-passfix.txt (200 lines); the pre-fix output stays at logs/DIV-A1-analysis.txt as the record | exactly one comparison verdict changed: the s1-vs-s5 "present -> absent" false divergence is now NOT COMPARABLE (passfix:50), every other pair verdict is unchanged, and the cold-vs-cold key counts stand (A1-r1 0 keys, A1-r2 8 keys, passfix:82-95), so s2.4 is unaffected. A6-r2 is confirmed at 4 keys, not 6 (oracle review s5.2 L1, C8) |
| L2 | the dump-to-send mapping is "by prompt-line count" (analysis:94); the dump files carry no request id | the mapping is an inference. It reconciles with the wrap lines, but it is unverified (oracle review s5.2 L2) |
| L3 | the dump is assumed to be pre-sampling raw logits | source-read (generate.cpp:23452-23466), not disassembled; a post-processing dump would change the delta reading (oracle review s5.2 L3) |
| L4 | one boot | establishes existence, not rate. 7/7 warm bounds the per-launch divergence rate only at >=0.65 (95%) (oracle review s5.2 L4) |
| L5 | no top-5-restricted delta and no top-1 margin | "the argmax survives" is unquantified and may be a knife-edge that fell the same way 21 times (oracle review s1.4, s5.2 L5) |
| L6 | the maxr-only divergence (A3-r1, A4-r1, A5-r1) is not resolved | a chunk-composition / row-drop mechanism competes with the routing reading (oracle review s3.3, s5.2 L6) |
| L7 | A1-r1's engine log is appended across 4 boots | the byte-identical claim depends on the record's elog window being the right slice; it is, but the dependency is recorded (oracle review s5.2 L7) |
| L8 | counter semantics are source-read, not disassembled | groups == ngx == number of (layer,expert) pairs is a reading; the raw counts are measured |
| L9 | warm read-path attribution is source-read | the log evidence is independent: 0 counter lines on every warm window at or below 64 read tokens, 16 on the cold one |
