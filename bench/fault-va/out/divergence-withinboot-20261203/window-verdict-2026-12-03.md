# Window verdict - within-boot divergence, DIV-A1 (2026-12-03 19:27-19:36)

Scope: one boot, eight identical greedy sends, read in the oracle's order
(warm-vs-warm shas -> first logits -> spec trace -> cold counters vs A1-r1/A1-r2).
Evidence: logs/DIV-A1-analysis.txt (181 lines) unless a row says otherwise.
Read-only: nothing was run, no process touched, :8009 not contacted.

## 1. Window identity

| field | value | source |
|---|---|---|
| boot | DIV-A1, one engine process, engine_pid 3683151 | window-progress.tsv:4-5 |
| pin | castagna-ab-pin-20261203-fix1, engine sha256 28c31860... | JOURNAL setup header; oracle-review-window-harness s1 row 2 (sha recomputed, MATCH) |
| arm config | castagna-ab-window-2026-12-03/configs/A1.json (A0 + STRATA_NATIVE_MOE_LPR=1) | JOURNAL setup, "WHY A1" |
| request template | sha 1367e0c0..., .temperature = 0 (greedy from the template, not the config) | JOURNAL setup, "WHY THE WINDOW IS GREEDY" |
| sends | 8 (4 driver calls DIV1..DIV4); s1 cold read=119919, s2-s8 warm reused=119914 read=5 | analysis:18-28 |
| steps | 10 of 10 rc=0 (traces, config, boot 19:29:09, identity, run1-run4, analysis 19:36:09, stop 19:36:34) | window-progress.tsv:1-11 |
| prod after | restored, health 200, engine 6e2b48f4 | operator run report (not in the analyzer output) |
| confounds | none named: quiet box, no game, STRATA_AI_DIR/STRATA_DATA_DIR unset before boot per the env-leak warning | operator run report; warning defined in oracle-review-window-harness s4 C8 |

Cold send wall 262.75 s; warm sends 12.6-37.5 s. Send 2 is the RAM-tier resume; sends 3-8 restore
after a disk park (analysis:6-16, cache column). One wrap-up re-read exists in s5 and s7 (prompt
120449, analysis:24,26).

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
pin, with the conversation cache warm and no chunked prefill.

### 2.2 First logits - the first token's logits already differ

10 dumps (one per first window; .5 and .8 are the 120449-token wrap-up re-reads, a different prompt
and excluded). Eight first-window dumps: .0=s1 cold, .1=s2, .2=s3, .3=s4, .4=s5, .6=s6, .7=s7,
.9=s8 (analysis:94-105).

| pair set | bytes equal | max abs delta | argmax | top5 overlap |
|---|---|---|---|---|
| warm vs warm (28 pairs) | none | 0.58-1.53 | same (760) in all 28 | 4/5-5/5 |
| including the cold .0 row (35 non-wrap pairs) | none | 0.51-1.53 | same (760) | 4/5-5/5 |
| wrap rows .5/.8 vs any first dump | none | 4.75-12.67 | 40 / 1919 vs 760 | 1/5-5/5 |

Note on the range: the 0.51 minimum is the cold-vs-warm pair .0/.7; among the seven warm dumps
alone the range is 0.58-1.53. Both are measured (analysis:107-153).

Interpretation: the first generated token's logits already differ on every launch within one boot,
and they differ as bytes while the argmax is unchanged (760). The nondeterminism is therefore
upstream of the router's top-k amplification: it is in the prefill/window numerics themselves, at
the level of the last bits. The argmax survives at token 1, so the first committed token agrees and
the replies diverge only from the spec rounds on (2.3). This is the same "marginal top-k flip"
shape the 14-leg table measured between boots, now measured between launches of one boot with
identical cache state.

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

(analysis:155-176). Warm-vs-warm divergence is direct: s4 diverges at round 1, s3 at round 8. Three
sends (s2, s5, s6) hold s1's ids for 19 rounds and split at round 20 on the third id, and s7/s8
split at 29/38. So the flip is not one fixed position: the same input drifts apart at different
depths per launch, consistent with accumulated last-bit logit noise crossing a top-2 margin at
different points.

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

maxr is equal on every differing key here; the difference is in the count of routed (layer,expert)
pairs and in helper_pairs. Chunks 1-4 are identical to both baselines.

So cold-vs-cold on this pin splits 1 of 2: the window's cold send reproduces A1-r1 byte-exactly
(16/16 keys, same sha) and does not reproduce A1-r2 (8 of 16 keys, different sha). The reply
divergence between the window and A1-r2 is accompanied by counter drift at chunks 5-7, and the
drift direction is count-level (+2, +2, +25) with helper_pairs falling 198/203/197 -> 195/202/196.

## 3. The fold

(a) Cold-vs-cold reproduction is not universal. A1-r1 reproduced byte-exact, A1-r2 did not, on the
same pin, arm, config, prompt and template. Counter drift (groups, ngx, helper_pairs) at chunks 5-7
accompanied the reply divergence. The MMQ grouping variance between boots is the entry-point
candidate, and it is now measured twice: once as a between-boot difference (this section) and once
as a between-launch logit difference with no counter drift visible (2.2, warm sends print no
counters).

(b) Within one boot, warm sends with identical cache state (119914 reused, 5 read) give 7 distinct
replies, different first-token logit bytes, the same argmax (760), and a first differing spec round
that varies 1/8/20/29/38. Per-launch numeric noise therefore exists independently of any cache
restore difference and independently of the chunked prefill.

(c) The parked cold-vs-cold 3-boot window is now PARTLY answered: reproduction is stochastic, not a
property of the tuple (1 of 2 baselines matched, and the neighbouring 4b8251e9 pin also gave two
different cold prefills in one boot, leg-prefill-counter-table s"TESTPREFAULT"). A 3-boot window
would estimate that rate but would not localize the flip. The next GPU step per the standing verdict
is the first-flip localization plus the STRATA_GFX906_TOPK_FIT17 / STRATA_GFX906_TOPK_REG knob
bisect, now aimed at both axes: the boot-level MMQ grouping variance and the per-launch first-token
logit noise. A bisect that only targets chunk scheduling would leave (b) unexplained; one that only
targets the router kernel must explain why the router's own argmax is stable at token 1.

## 4. Open questions this window cannot answer

| # | question | why the window cannot answer it |
|---|---|---|
| Q1 | Why do groups/ngx vary between boots? Thread scheduling in the MMQ grouping pass, Tensile kernel selection, or a count-dependent split? helper_pairs 203->202 and 198->195 suggest the split depends on the number of pairs, i.e. on an input-dependent boundary | one cold sample per boot; no counter is printed on warm sends (6 of 7 warm sends have none, analysis:178-181), so no within-boot counter series exists |
| Q2 | Do the first-token logit deltas scale with chunk count or with helper pairing? | the deltas are measured on the 5-token window read (warm), which runs no chunked prefill and prints no counters; the cold send's counters and the cold send's logits are not separable from the cache-path difference in one sample |
| Q3 | Is the per-launch logit noise the same mechanism as the between-boot grouping variance, or a second one? | both are visible, but no artifact ties a warm send's logits to a counter tuple |

## 5. Provenance

| claim | file:line |
|---|---|
| 8 sends, 8 shas, warm 7/7 | DIV-A1-analysis.txt:6-16, 82-91 |
| prompt totals, cold 119919, warm 119914/5 | DIV-A1-analysis.txt:18-28 |
| counter detector blind on warm sends (6 of 7) | DIV-A1-analysis.txt:178-181; also :30-66 (every warm pair "NOT COMPARABLE") |
| cold vs A1-r1 identical, vs A1-r2 8 keys | DIV-A1-analysis.txt:69-80 |
| 10 first-logits dumps, mapping, shas | DIV-A1-analysis.txt:94-105 |
| pairwise deltas, argmax, top5 | DIV-A1-analysis.txt:107-153 |
| spec-trace rounds and first differing round | DIV-A1-analysis.txt:155-176 |
| pin sha, template, A1 rationale, 8-send rationale | JOURNAL-2026-12-03-withinboot-window-setup.md (header, "WHY A1", "WHY THE WINDOW IS GREEDY", C5) |
| read order, first-logits > spec-trace > counters, conditional second window | oracle-review-window-harness-2026-12-03.md s3.4, s6 |
| warm send = 5-token window read through ver.run, router exposed | oracle-review-window-harness-2026-12-03.md s3.2 |
| 14-leg counter semantics and clean set | leg-prefill-counter-table-2026-12-03.md s1, s"Attribution" |
| TESTPREFAULT two cold prefills diverged in one boot | leg-prefill-counter-table-2026-12-03.md s"TESTPREFAULT" |
| steps, rc, boot/stop times | window-progress.tsv:1-11 |
| prod restore health 200 / engine 6e2b48f4 | operator run report, not in the analyzer output |

Limit: the counter semantics (groups == ngx == number of (layer,expert) pairs) are read from the
worktree source the pin was built from, not disassembled; the raw counts are measured, the reading
of what they count is not. The warm read-path attribution is likewise source-read
(oracle-review-window-harness s7), but the log evidence for it is independent: 0 counter lines on
every warm window, 16 on the cold one.
