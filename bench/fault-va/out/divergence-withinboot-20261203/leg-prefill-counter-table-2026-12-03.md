# Leg prefill-counter divergence table — castagna A/B window, independent re-derivation

Date: 2026-12-03. Produced by `bench/fault-va/out/divergence-withinboot-20261203/leg_prefill_counter_table.py`
(run with /mnt/srcds/Strata/.venv/bin/python; READ-ONLY over
`bench/fault-va/out/castagna-ab-window-2026-12-03/records/`; no writes to the castagna window dir).
Counter lines were extracted from per-request engine-log byte windows
(`.elog` path, `.requests[0].elog_start:.elog_end` in each leg json, NULs stripped before parsing),
pattern: `strata prefill timing: chunk N gpu=G MMQ groups gate/up X down Y | sum(maxr) gate/up A down B |
sum(ngx) gate/up C down D | ...` → per-(gpu,chunk) counter tuple. Reference = A0-r1 req0.

Every table row below is attributable through the Attribution table (leg → json → log → byte window → request 0).

## 14-leg table — cold req0 vs A0-r1 req0 (16 keys = chunks 1-8 × gpu 0/1, except A6-r2: 18 keys)

| leg | 1st diff (chunk-major) | 1st diff (gpu-major) | n differing keys | fields that differ |
|---|---|---|---|---|
| A0-r1 | none (ref) | — | 0 | — |
| A0-r2 | none | none | 0 | — |
| A1-r1 | none | none | 0 | — |
| A1-r2 | gpu0 chunk5 | gpu0 chunk5 | 7 | groups, ngx |
| A2-r1 | gpu0 chunk7 | gpu0 chunk7 | 4 | groups, ngx |
| A2-r2 | gpu0 chunk3 | gpu0 chunk3 | 11 | groups, ngx |
| A3-r1 | gpu0 chunk5 | gpu0 chunk5 | 7 | groups, ngx, **maxr** (chunk6) |
| A3-r2 | gpu0 chunk6 | gpu0 chunk6 | 6 | groups, ngx |
| A4-r1 | gpu0 chunk3 | gpu0 chunk3 | 10 | groups, ngx, **maxr** (chunk6) |
| A4-r2 | none | none | 0 | — |
| A5-r1 | gpu0 chunk3 | gpu0 chunk3 | 12 | groups, ngx, **maxr** (chunk6) |
| A5-r2 | none | none | 0 | — |
| A6-r1 | gpu0 chunk7 | gpu0 chunk7 | 4 | groups, ngx |
| A6-r2 | **gpu1 chunk4** | gpu0 chunk7 | 6 (4 value + 2 presence) | groups, ngx; + chunk9 present only in A6-r2 |

Two scan orders are reported because they differ for exactly one leg (A6-r2): "chunk-major" = chronological
(chunk 1 gpu0, chunk 1 gpu1, chunk 2 gpu0, …); "gpu-major" = all gpu0 chunks 1-8 first, then gpu1 (the oracle's convention).

Per-key first-difference values (ref → leg; gu_groups = dn_groups = gu_ngx = dn_ngx on every key, both sides —
consistent with the FP16 prompt-arm counter semantics groups==ngx==#(layer,expert) pairs):

| leg | key | delta |
|---|---|---|
| A1-r2 | gpu0 chunk5 | 9210 → 9212 (+2) |
| A2-r1 | gpu0 chunk7 | 9507 → 9499 (−8) |
| A2-r2 | gpu0 chunk3 | 8770 → 8768 (−2) |
| A3-r1 | gpu0 chunk5 | 9210 → 9214 (+4) |
| A3-r2 | gpu0 chunk6 | 9344 → 9348 (+4) |
| A4-r1 | gpu0 chunk3 | 8770 → 8765 (−5) |
| A5-r1 | gpu0 chunk3 | 8770 → 8773 (+3) |
| A6-r1 | gpu0 chunk7 | 9507 → 9503 (−4) |
| A6-r2 | gpu0 chunk7 | 9507 → 9506 (−1) (gpu-major) |
| A6-r2 | gpu1 chunk4 | 5850 → 5849 (−1) (chunk-major) |

maxr finding (not in the oracle table): at **gpu0 chunk6** of A3-r1, A4-r1, A5-r1 ONLY maxr differs and groups/ngx agree:
A0-r1 = 4907544, all three legs = 4907520. Every other differing key in all 14 legs is groups+ngx (maxr equal).

## Attribution (14 legs; each row = requests[0], i.e. the cold request, in that leg's window)

| leg | json (records/) | log | byte window | keys | resp_sha12 | engine pid |
|---|---|---|---|---|---|---|
| A0-r1 | A0-r1/A0-tg120k.json | A0-r1-engine.log | [53495:73379] | 16 | 0ea5d1a684a4 | 31796 |
| A0-r2 | A0-r2/A0-tg120k.json | A0-r2-engine.log | [12111:31996] | 16 | 0ea5d1a684a4 | 2019382 |
| A1-r1 | A1-r1/A1-tg120k.json | A1-r1-engine.log | [53555:73514] | 16 | 0ea5d1a684a4 | 317850 |
| A1-r2 | A1-r2/A1-tg120k.json | A1-r2-engine.log | [12111:32065] | 16 | 02beed9361ef | 2305767 |
| A2-r1 | A2-r1/A2-tg120k.json | A2-r1-engine.log | [53551:73510] | 16 | ae02a187ec7d | 595471 |
| A2-r2 | A2-r2/A2-tg120k.json | A2-r2-engine.log | [12111:32068] | 16 | 1f4397ea53d0 | 2593060 |
| A3-r1 | A3-r1/A3-tg120k.json | A3-r1-engine.log | [42864:62818] | 16 | 4ed076ab2585 | 885783 |
| A3-r2 | A3-r2/A3-tg120k.json | A3-r2-engine.log | [12111:32071] | 16 | 6376292c6b4b | 2878177 |
| A4-r1 | A4-r1/A4-tg120k.json | A4-r1-engine.log | [14204:33988] | 16 | 8825cd0a726a | 1169411 |
| A4-r2 | A4-r2/A4-tg120k.json | A4-r2-engine.log | [12111:31903] | 16 | 0ea5d1a684a4 | 3165825 |
| A5-r1 | A5-r1/A5-tg120k.json | A5-r1-engine.log | [12111:33295] | 16 | 563d06ff7c7a | 1455184 |
| A5-r2 | A5-r2/A5-tg120k.json | A5-r2-engine.log | [12111:31904] | 16 | 0ea5d1a684a4 | 3447905 |
| A6-r1 | A6-r1/A6-tg120k.json | A6-r1-engine.log | [12111:31821] | 16 | 59634061c5a8 | 1736499 |
| A6-r2 | A6-r2/A6-tg120k.json | A6-r2-engine.log | [12111:36799] | **18** | 8fc01e49678a | 3731178 |

Cross-check: the 4 MMQ-identical legs (A0-r2, A1-r1, A4-r2, A5-r2) are exactly the 4 legs whose cold response sha
equals A0-r1's (0ea5d1a684a4) — clean set 5/5 on both metrics, independently re-derived.

## TESTPREFAULT (records/TESTPREFAULT/, same boot: TEST-PREFAULT-engine.log)

This boot logged the OLD timing format (no gpu tag, two lines per chunk = gpu0 line then gpu1 line) and
**0 MMQ counter lines in the whole log** (grep count over the full 93,208-byte log). The MMQ routing-counter
table therefore CANNOT be computed for TESTPREFAULT — not comparable to the 14-leg table by construction.
Old-format timing fields compared instead: (chunk, slot) → tokens, experts_host, PLE, setup, sync, after
(wall ms excluded as boot-variable).

| send | status | first-diff | n keys | fields |
|---|---|---|---|---|
| TESTPREFAULT-tg120k req0 | COLD-ref | — | 16 | (ref; 16 prefill chunk lines, wall 397.5 s) |
| TESTPREFAULT-tg120k req1 | WARM | — | — | NOT COMPARABLE (0 prefill chunk lines, 26.8 s) |
| TESTPREFAULT-tg120k-2 req0 | WARM | — | — | NOT COMPARABLE (0 prefill chunk lines, 19.8 s) |
| TESTPREFAULT-tg120k-2 req1 | WARM | — | — | NOT COMPARABLE (0 prefill chunk lines, 18.8 s) |
| TESTPREFAULT-tg120k-b2 req0 | COLD | chunk1 slot0 | 16/16 | experts_host (all 16), PLE (1), setup (5) |
| TESTPREFAULT-tg120k-b2 req1 | WARM | — | — | NOT COMPARABLE (0 prefill chunk lines, 15.1 s) |

Attribution: all six sends → log TEST-PREFAULT-engine.log; windows req-by-req: tg120k [11446:25098]/[25098:27000],
tg120k-2 [27000:28584]/[28584:30168], tg120k-b2 [41920:57017]/[57017:58602] (from requests[].elog_start/elog_end).

Notable within-boot finding the MMQ absence cannot hide: tg120k req0 (first cold send) and tg120k-b2 req0
(second cold send, same boot, same prompt sha c773f0e4…) produced **different cold prefills**: all 16 chunk-slot
timing tuples differ, and the response shas differ (0ea5d1a684a4 vs 5ef330374f2a). A re-prefill of the same
prompt inside one boot diverged — and the first cold send's sha equals A0-r1's clean sha while the second does not.
(The experts_host/setup/PLE fields themselves are timing/load counters, not routing counters, so they evidence
the fact that the two prefills took different paths but are not the routing-counter metric of section 1.)

## Verdict vs oracle review section 4

(oracle-review-arms-divergence-map-2026-12-03.md §4, read only for comparison)

**AGREEMENT (core finding confirmed independently):**
- Clean/dirty split identical: {A0-r2, A1-r1, A4-r2, A5-r2} identical to A0-r1; all other 9 legs dirty — matches §4.
- First-differing (gpu, chunk) cells match §4 exactly for 13/14 legs, and for A6-r2 too **under the gpu-major scan
  order** §4 uses (its table shows A6-r2 = gpu0 chunk7; mine does as well under that order).
- Chunks 1–2 identical in all legs: confirmed (earliest first-diff is chunk3).
- Every dirty leg's first §4-order difference on gpu0: confirmed under §4's order.

**REFINEMENTS / PARTIAL DISAGREEMENTS (this table extends §4):**
1. Scan-order caveat: chronologically (chunk-major) A6-r2's earliest diverging key is **gpu1 chunk4**, not gpu0
   chunk7 — §4's "every dirty leg's first difference is on gpu=0" is an artifact of the gpu-major scan; it holds
   for 9/10 dirty legs in chronological order too (fails only for A6-r2).
2. maxr is NOT globally unchanged: §4 says fields = "groups/ngx only" and "maxr UNCHANGED". At first-diff chunks
   this holds everywhere, but at **gpu0 chunk6** of A3-r1, A4-r1, A5-r1 maxr alone differs (4907544→4907520).
   §4's blanket "groups/ngx only" field column is incomplete for these 3 legs.
3. §4's delta range "±2..5" is not universal: observed first-diff deltas span −8…+4 (A2-r1 = −8, A6-r2 = −1).
4. §4 has no TESTPREFAULT rows; this table adds them and shows the MMQ comparison is impossible there
   (0 MMQ lines logged) and that the warm sends are NOT COMPARABLE — but the same-boot cold-vs-cold
   comparison diverged (different prefills, different response shas).
5. New structural finding: A6-r2's cold req0 prefilled an extra 9th chunk (both gpus) that no other leg has —
   not in §4.

**One-line verdict:** independent re-derivation AGREES with oracle §4 on every first-diff cell (under its scan
order), the clean set, and the groups==ngx==pairs semantics, but EXTENDS/AMPLIFIES it: maxr divergence exists at
chunk6 in 3 legs, the ±2..5 range has outliers, A6-r2's true chronological first-diff is gpu1 chunk4, and the
same-boot TESTPREFAULT cold-vs-cold re-prefill itself diverged without any MMQ counters being logged.
