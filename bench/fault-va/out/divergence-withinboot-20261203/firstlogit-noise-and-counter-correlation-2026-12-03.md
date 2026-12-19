# First-token logit noise vs counter-drift / reply-divergence — within-boot window DIV-A1, 2026-12-03

Sections 1-4 are the verbatim output of `bench/fault-va/out/divergence-withinboot-20261203/firstlogit_noise_stats.py`
(`python3 firstlogit_noise_stats.py` from this dir; READ-ONLY; no writes to the window dir).

Provenance.
- Logit numbers: the 10 raw float32 dumps `logs/DIV-A1-firstlogits.txt.{0..9}` (993280 B = 248320 logits each) — authoritative.
  `logs/DIV-A1-analysis-passfix.txt` exists (the C8-corrected re-analysis) and is the source used here for the dump->send
  mapping and the pairwise cross-check. The pre-fix `logs/DIV-A1-analysis.txt` also exists; its first-logits section
  (mapping, max|delta|, argmax, top5) is identical to the passfix one — only the counter-keying sections differ (C8),
  and no counter number below comes from either file (see next line).
- Validation: 10/10 dump sha256/16 match the analysis mapping; 28/28 pairwise agree with the artifact
  (max|delta| within 1e-3, argmax, top5).
- Counter comparisons: re-derived from each record json's request-0 byte window (`elog_start:elog_end`,
  NULs stripped, pattern `strata prefill timing: chunk N gpu=G MMQ …`, key = (gpu, chunk), request-0 pass-0 only —
  same method as `leg_prefill_counter_table.py`); the two window cold-pair rows match `DIV-A1-analysis-passfix.txt`
  (routing groups/ngx keys; the harness tuple also counts helper_pairs-only keys — noted per row).
- Reply shas: read directly from the record jsons (`requests[0].response_sha256`): window `records/run*/DIV*-tg120k.json`,
  baselines `../castagna-ab-window-2026-12-03/records/A*-r*/*.json`.
- Classification: kind is data-derived, not label-read — s1 (`run1/DIV1/req0`) is the only send whose prompt line has
  `reused=0 read=119919` -> cold; s2..s8 are conversation-cache warm sends. Dumps `.5` (s5 wrap) and `.8` (s7 wrap)
  are excluded from every first-vs-first pair and appear only in section 2.
- TRANSCRIPTION NOTE (parent): the authoring session's file writes failed to reach disk three times (host write
  failures; its script write landed, these report writes did not — even a 1-byte probe was lost). The parent
  transcribed this report verbatim from the session's verified transcript. Every number was independently
  parent-reproduced: the script run (10/10 sha assertions, 28/28 cross-check) and spot-checks against the passfix
  artifact (the .1-vs-.3 worst pair 1.529281, the .0 dump sha 8b2eb9b47cdc353b, the 2x2 counts).

## 1. Pairwise, the 8 first dumps (lower triangle; s1..s8 by send order; s1 is the cold send)

analysis source: logs/DIV-A1-analysis-passfix.txt
sha assertions: 10/10 dumps match the analysis mapping sha16

| pair | sends | kind | max\|delta\| | argmax a (val) | argmax b (val) | argmax same | top5 |
|---|---|---|---|---|---|---|---|
| .0 vs .1 | s1-s2 | cold-warm | 0.932914 | 760 (24.1059) | 760 (24.2610) | yes | 5/5 |
| .0 vs .2 | s1-s3 | cold-warm | 0.699889 | 760 (24.1059) | 760 (24.2992) | yes | 5/5 |
| .0 vs .3 | s1-s4 | cold-warm | 1.149566 | 760 (24.1059) | 760 (24.0742) | yes | 4/5 |
| .0 vs .4 | s1-s5 | cold-warm | 0.716257 | 760 (24.1059) | 760 (24.1503) | yes | 5/5 |
| .0 vs .6 | s1-s6 | cold-warm | 0.710598 | 760 (24.1059) | 760 (24.2951) | yes | 4/5 |
| .0 vs .7 | s1-s7 | cold-warm | 0.512405 | 760 (24.1059) | 760 (24.3648) | yes | 5/5 |
| .0 vs .9 | s1-s8 | cold-warm | 0.767986 | 760 (24.1059) | 760 (23.9073) | yes | 5/5 |
| .1 vs .2 | s2-s3 | warm-warm | 0.924182 | 760 (24.2610) | 760 (24.2992) | yes | 5/5 |
| .1 vs .3 | s2-s4 | warm-warm | 1.529281 | 760 (24.2610) | 760 (24.0742) | yes | 4/5 |
| .1 vs .4 | s2-s5 | warm-warm | 0.730054 | 760 (24.2610) | 760 (24.1503) | yes | 5/5 |
| .1 vs .6 | s2-s6 | warm-warm | 0.780177 | 760 (24.2610) | 760 (24.2951) | yes | 4/5 |
| .1 vs .7 | s2-s7 | warm-warm | 0.687478 | 760 (24.2610) | 760 (24.3648) | yes | 5/5 |
| .1 vs .9 | s2-s8 | warm-warm | 1.045964 | 760 (24.2610) | 760 (23.9073) | yes | 5/5 |
| .2 vs .3 | s3-s4 | warm-warm | 1.250632 | 760 (24.2992) | 760 (24.0742) | yes | 4/5 |
| .2 vs .4 | s3-s5 | warm-warm | 0.882172 | 760 (24.2992) | 760 (24.1503) | yes | 5/5 |
| .2 vs .6 | s3-s6 | warm-warm | 0.990742 | 760 (24.2992) | 760 (24.2951) | yes | 4/5 |
| .2 vs .7 | s3-s7 | warm-warm | 0.807523 | 760 (24.2992) | 760 (24.3648) | yes | 5/5 |
| .2 vs .9 | s3-s8 | warm-warm | 0.651652 | 760 (24.2992) | 760 (23.9073) | yes | 5/5 |
| .3 vs .4 | s4-s5 | warm-warm | 1.267232 | 760 (24.0742) | 760 (24.1503) | yes | 4/5 |
| .3 vs .6 | s4-s6 | warm-warm | 1.341810 | 760 (24.0742) | 760 (24.2951) | yes | 5/5 |
| .3 vs .7 | s4-s7 | warm-warm | 1.290097 | 760 (24.0742) | 760 (24.3648) | yes | 4/5 |
| .3 vs .9 | s4-s8 | warm-warm | 1.399893 | 760 (24.0742) | 760 (23.9073) | yes | 4/5 |
| .4 vs .6 | s5-s6 | warm-warm | 0.876715 | 760 (24.1503) | 760 (24.2951) | yes | 4/5 |
| .4 vs .7 | s5-s7 | warm-warm | 0.583279 | 760 (24.1503) | 760 (24.3648) | yes | 5/5 |
| .4 vs .9 | s5-s8 | warm-warm | 0.708706 | 760 (24.1503) | 760 (23.9073) | yes | 5/5 |
| .6 vs .7 | s6-s7 | warm-warm | 0.800677 | 760 (24.2951) | 760 (24.3648) | yes | 4/5 |
| .6 vs .9 | s6-s8 | warm-warm | 0.793943 | 760 (24.2951) | 760 (23.9073) | yes | 4/5 |
| .7 vs .9 | s7-s8 | warm-warm | 0.802402 | 760 (24.3648) | 760 (23.9073) | yes | 5/5 |

cross-check vs DIV-A1-analysis-passfix.txt pairwise columns: 28/28 agree (max|delta| 1e-3, argmax, top5); mismatches=none

All 28 pairs: **argmax identical** (token 760) despite max|delta| up to 1.53 — the first sampled token of the window
never differs; the divergence the shas show enters downstream (spec rounds 1-38 per `logs/DIV-A1-spectrace.txt`).

## 2. Wrap-vs-wrap (wraps excluded from section 1)

| pair | sends | max\|delta\| | argmax a (val) | argmax b (val) | argmax same | top5 |
|---|---|---|---|---|---|---|
| .5 vs .8 | s5wrap-s7wrap | 4.747120 | 40 (21.0914) | 1919 (18.7825) | NO | 5/5 |

The two wrap dumps are different prompts (post-reply wrap-up reads: 535 vs 19 new tokens), so the argmax difference
(40 vs 1919) is expected and not evidence of noise; the pair is listed only because the task asks for the section.
First-vs-wrap pairs reach max|delta| 11.8-12.7 (cross-prompt, meaningless as noise).

## 3. Per-dump summary (reference = .0 s1)

| dump | send | role | file sha256/16 | argmax id | argmax val | top5 ids (desc) | max\|delta\| vs ref |
|---|---|---|---|---|---|---|---|
| .0 | s1 | first/cold | 8b2eb9b47cdc353b | 760 | 24.1059 | [760, 1919, 9764, 248069, 8160] | 0.000000 |
| .1 | s2 | first/warm | 2ba2d0f052fb867b | 760 | 24.2610 | [760, 1919, 9764, 248069, 8160] | 0.932914 |
| .2 | s3 | first/warm | a2162ab5e404d2e7 | 760 | 24.2992 | [760, 1919, 9764, 248069, 8160] | 0.699889 |
| .3 | s4 | first/warm | 120ed77bcdbf8acf | 760 | 24.0742 | [760, 9764, 1919, 248069, 16] | 1.149566 |
| .4 | s5 | first/warm | dbfb921430c34fa7 | 760 | 24.1503 | [760, 1919, 9764, 248069, 8160] | 0.716257 |
| .5 | s5 | wrap/warm | aa44bbdbb07864dd | 40 | 21.0914 | [40, 1919, 2523, 2064, 2] | 12.174065 |
| .6 | s6 | first/warm | 20525f018fb58900 | 760 | 24.2951 | [760, 1919, 9764, 248069, 16] | 0.710598 |
| .7 | s7 | first/warm | 9831920b0fb48722 | 760 | 24.3648 | [760, 1919, 9764, 248069, 8160] | 0.512405 |
| .8 | s7 | wrap/warm | aa7232e868fc8bc2 | 1919 | 18.7825 | [1919, 40, 2064, 2, 2523] | 12.263600 |
| .9 | s8 | first/warm | e3a4775377cfd884 | 760 | 23.9073 | [760, 1919, 9764, 248069, 8160] | 0.767986 |

## 4. Delta distribution, worst warm-vs-warm first pair

pair .1 vs .3 (s2 vs s4, max|delta|=1.529281), N=248320

| threshold | logits differing | % of vocab |
|---|---|---|---|
| >0.01 | 241500 | 97.2535% |
| >0.1 | 181932 | 73.2651% |
| >1.0 | 222 | 0.0894% |
| any nonzero | 248320 | 100.0000% |

stats: max=1.529281 mean=0.228862 median=0.194744 p99=0.74742

Two sends of the same boot, same cached prompt, produce first-window logits that differ on **100%** of the vocab,
with **97%** differing by more than 0.01 and **73%** by more than 0.1. Per the passfix artifact's C9 columns the
noise stays out of the decision region — top-5-restricted max|delta| <= 0.478 vs top-1 margins 5.60-5.99 — so every
first token survives, but the whole trailing distribution (and every spec acceptance check over it) is different.

## 5. Counter equality vs reply equality — all cold comparisons (window + 14-leg records)

Pass-0 request-0 MMQ routing counters, key (gpu, chunk), re-derived from the record json byte windows; reply shas
from the same jsons. Reference replies: A0-r1 = 0ea5d1a684a4997c; window s1 = 0ea5d1a684a4997c; A1-r1 = 0ea5d1a684a4997c.

| cold pair | counters differing (first) | reply sha a / b | counters | reply |
|---|---|---|---|---|
| window-s1 vs A1-r1 | 0 | 0ea5d1a684a4 / 0ea5d1a684a4 | same | same |
| window-s1 vs A0-r1 | 0 | 0ea5d1a684a4 / 0ea5d1a684a4 | same | same |
| window-s1 vs A1-r2 | 7 routing (+1 helper_pairs-only = 8 by harness tuple); first gpu0 chunk5 | 0ea5d1a684a4 / 02beed9361ef | drift | drift |
| A0-r2 vs A0-r1 | 0 | 0ea5d1a684a4 / 0ea5d1a684a4 | same | same |
| A1-r1 vs A0-r1 | 0 | 0ea5d1a684a4 / 0ea5d1a684a4 | same | same |
| A1-r2 vs A0-r1 | 7; first gpu0 chunk5 | 02beed9361ef / 0ea5d1a684a4 | drift | drift |
| A2-r1 vs A0-r1 | 4; first gpu0 chunk7 | ae02a187ec7d / 0ea5d1a684a4 | drift | drift |
| A2-r2 vs A0-r1 | 11; first gpu0 chunk3 | 1f4397ea53d0 / 0ea5d1a684a4 | drift | drift |
| A3-r1 vs A0-r1 | 7; first gpu0 chunk5 | 4ed076ab2585 / 0ea5d1a684a4 | drift | drift |
| A3-r2 vs A0-r1 | 6; first gpu0 chunk6 | 6376292c6b4b / 0ea5d1a684a4 | drift | drift |
| A4-r1 vs A0-r1 | 10; first gpu0 chunk3 | 8825cd0a726a / 0ea5d1a684a4 | drift | drift |
| A4-r2 vs A0-r1 | 0 | 0ea5d1a684a4 / 0ea5d1a684a4 | same | same |
| A5-r1 vs A0-r1 | 12; first gpu0 chunk3 | 563d06ff7c7a / 0ea5d1a684a4 | drift | drift |
| A5-r2 vs A0-r1 | 0 | 0ea5d1a684a4 / 0ea5d1a684a4 | same | same |
| A6-r1 vs A0-r1 | 4; first gpu0 chunk7 | 59634061c5a8 / 0ea5d1a684a4 | drift | drift |
| A6-r2 vs A0-r1 | 6 (4 value + 2 presence); first gpu1 chunk4 | 8fc01e49678a / 0ea5d1a684a4 | drift | drift |

2x2 over ALL 16 cold comparisons with counter evidence:

| | reply same | reply drift |
|---|---|---|
| **counters same** | 6 | **0** |
| **counters drift** | **0** | 10 |

**Counter equality predicts reply equality in every observed case, in both directions — 16/16, no exception.**
(The same-boot TESTPREFAULT cold-vs-cold pair is direction-consistent too — all 16 timing tuples differ and replies
differ — but it logged no MMQ counters, so it is not in the 2x2; see `leg-prefill-counter-table-2026-12-03.md`.)

## 6. Where the nondeterminism enters, and the one separating measurement

The two observations pull apart. **Within one boot**, the single cold prefill has fixed MMQ grouping for every later
warm send, yet the first-window logits differ on 100% of the vocab (73% by >0.1, up to 1.53) and all 8 replies are
distinct — so per-launch numeric noise is demonstrably present on the cache-resume / generated-token path and is
sufficient to diverge replies without any prefill-counter change. **Across boots**, cold-path output is otherwise
bit-reproducible — seven different boots (A0-r1/r2, A1-r1, A4-r2, A5-r2, window s1) produced the byte-identical cold
reply 0ea5d1a684a4997c — and every cross-boot reply divergence co-occurs with MMQ pass-0 counter drift, 16/16.
That splits the failure into a deterministic-but-two-way-branched cold path, whose only observed failure mode is
**MMQ grouping drift at prefill time** (the counters count router pair-selection, so they are not a passive
symptom: a differing count means the forward pass genuinely routed differently), and an always-noisy warm/decode
path that is invisible to every counter logged so far (warm sends print none). This does not yet decide whether
grouping drift is a boot-level decision state or just the same per-launch race measured at prefill granularity,
because no boot has ever produced two MMQ-instrumented cold prefills of the same prompt. **The single separating
measurement: a same-boot double cold prefill with MMQ logging on** — run the same prompt cold, then force a full
re-prefill (conversation cache bypass) of that same prompt as a second cold request-0 within the same boot, dumping
pass-0 counters + first-window logits for both (exactly the TESTPREFAULT experiment, but on this pin, which logs
MMQ lines; TESTPREFAULT logged zero). If the two in-boot prefills' counters are **identical while logits/replies
still differ**, grouping is a stable per-boot decision and the divergence source is purely per-launch numeric
noise — counter correlation across boots is then confound, not cause. If the in-boot counters **also drift**,
grouping is re-decided per prefill and "boot-level grouping" is not a separate layer at all: one per-launch race
explains both the counter drift and the reply drift.


## ERRATUM (2026-12-03, post two-boot window + oracle reviews)

Three claims above are corrected. Nothing else changes: sections 1-4 stand as measured, and the
corrected text is kept in place as the record - read this section as the standing version.

**E1 - the separating measurement is still unperformed.** s6 proposes a same-boot double cold
prefill, and the TESTPREFAULT row is offered as that experiment. It is not one: TEST-PREFAULT-engine.log
holds four "engine started" lines, and the compared pair runs on different pids (tg120k 2817336,
tg120k-b2 3519959 - "b2" is boot 2). That makes it a cross-boot comparison of the same class as the
A-arm table, not the within-boot test. The question s6 leaves open is still open, and no document in
this directory has closed it. Source: oracle-review-counter-table-v2-2026-12-03.md, defect D1.

**E2 - "per-launch numeric noise on the cache-resume path" is retracted for the warm path.** Boot 2
of the two-boot window (`--adapt-every 0`, tier static) produced 21 of 21 warm-warm first-logits
pairs byte-equal across seven separate HTTP requests, with all 8 replies identical (2c7ecaacf8d9230d).
The warm path is therefore not per-launch noisy; its divergence follows the adaptive tier's schedule,
and boot 1 (tier on) reproduced 0 of 21 under the identical protocol. Source:
window-result-twoboot-2026-12-03.md (revised, 8447aea47e) and
oracle-review-window-result-2026-12-03.md s3b.

**E3 - the 2x2 is 16 of 17, not 16 of 16.** The population already includes cross-arm rows (A2-r1,
A3-r2, A4-r1, A5-r1, A6-r2 and others against A0-r1), so "counter equality predicts reply equality"
was never a same-arm claim. Boot 2 adds one exception: 16 of 16 cold counters identical to A1-r1, yet
a different reply (2c7ecaac vs 0ea5d1a6), at the tier-setting boundary - giving 7 same / 1
counters-same-reply-drift / 0 / 10. Counter equality certifies the prefill fingerprint within one
tier setting; it is not a certificate across arms. Source: the same two documents (oracle review
O4, s3b).
