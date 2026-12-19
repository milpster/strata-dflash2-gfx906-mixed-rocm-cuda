# Leg prefill-counter divergence table v2 — FIXED counter keying (castagna A/B window)

Date: 2026-12-03, revision 2 (repairs after oracle review `oracle-review-counter-table-v2-2026-12-03.md`:
D1-D7 and limits L1-L7 applied; the table itself is unchanged and was confirmed correct and reproducible).
Produced by `bench/fault-va/out/divergence-withinboot-20261203/leg_prefill_counter_table_v2.py`
(run with `/mnt/srcds/Strata/.venv/bin/python`; READ-ONLY over
`bench/fault-va/out/castagna-ab-window-2026-12-03/records/`; nothing written there, nothing on :8009, no GPU work).
Reference = **A0-r1 request 0 pass 0**. Every leg row is attributable through the attribution block in the pasted
output (leg -> json -> log -> raw byte window -> request 0).

## Why v1 was wrong, in one paragraph

v1 keyed counters by the **raw absolute chunk number** found in the request-0 byte window. The engine prints a
request's prefill counters *before* that request's prompt line (measured: DIV-A1 send 5 = main prompt line, wrap
counters, wrap prompt line). A6-r2's request-0 window holds exactly that shape: 16 cold counters, prompt line,
**2 chunk-9 wrap counters**, wrap prompt line. v1 filed those two wrap counters as request-0 pass-0 "presence"
keys and counted 6 differing keys. The fixed keying (analyze_withinboot.py `parse_counters`, commit 4b691acc, C8)
terminates a request at its prompt line, so the chunk-9 counters fall into a **later prompt-line segment** — the
wrap-up read that belongs to request 0's own service — and never touch the cold pass 0. A6-r2's real
request-0-pass-0 diff is **4 keys**.

Note on naming, because it misleads: `parse_counters`' "request" is a **prompt-line segment index**, not the
record's `requests[]` index. The wrap-up segment is segment 1 but it is not record request 1 (see D3 below).

## Fixed semantics used here (mirrors analyze_withinboot.py:parse_counters)

| rule | implementation |
|---|---|
| request boundary | a `strata serve: prompt ...` line terminates a request; counters before prompt line k are request k-1 |
| pass boundary | within a request, per gpu: `chunk <= last chunk seen` starts a new pass (chunk number is boot-wide) |
| chunk storage | relative to the pass's first chunk, so a request starting at chunk 9 aligns with one starting at chunk 1 |
| cold detector | request 0 pass 0 only |
| wrap reads | request >= 1 -> separate section, never counted against a cold send's pass 0 |
| log decoding | raw byte window sliced first, NULs stripped after — **precaution only, a no-op on this dataset** (0 NUL bytes in all 14 leg elogs and in the TESTPREFAULT log; v1 already sliced before stripping) |

## 14-leg table (corrected) — req0 pass0 vs A0-r1 req0 pass0

16 keys per leg (chunks 1-8 x gpu 0/1), A6-r2 included: **16 keys, not 18**.

| leg | 1st diff (chunk-major) | 1st diff (gpu-major) | n req0-pass0 keys differing | fields that differ |
|---|---|---|---|---|
| A0-r1 | none (ref) | none | 0 | — |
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
| A6-r2 | **gpu1 chunk4** | gpu0 chunk7 | **4** (v1: 6) | groups, ngx |

Two scan orders are kept from v1 because they still differ for A6-r2 only: "chunk-major" = chronological
(chunk1 gpu0, chunk1 gpu1, ...); "gpu-major" = all gpu0 chunks first, then gpu1.

Per-key first differences (ref -> leg; `groups` = gu_groups = dn_groups = gu_ngx = dn_ngx on every key, both
sides — the FP16 prompt-arm counter semantics groups==ngx==#(layer,expert) pairs):

| leg | key | delta |
|---|---|---|
| A1-r2 | gpu0 chunk5 | 9210 -> 9212 (+2) |
| A2-r1 | gpu0 chunk7 | 9507 -> 9499 (-8) |
| A2-r2 | gpu0 chunk3 | 8770 -> 8768 (-2) |
| A3-r1 | gpu0 chunk5 | 9210 -> 9214 (+4) |
| A3-r2 | gpu0 chunk6 | 9344 -> 9348 (+4) |
| A4-r1 | gpu0 chunk3 | 8770 -> 8765 (-5) |
| A5-r1 | gpu0 chunk3 | 8770 -> 8773 (+3) |
| A6-r1 | gpu0 chunk7 | 9507 -> 9503 (-4) |
| A6-r2 | gpu1 chunk4 | 5850 -> 5849 (-1) (chunk-major first) |
| A6-r2 | gpu0 chunk7 | 9507 -> 9506 (-1) (gpu-major first) |

maxr at chunk6 — **a correction of v1's prose, not a carry**: v1 said "at gpu0 chunk6 of A3-r1, A4-r1, A5-r1
ONLY maxr differs and groups/ngx agree". That is true for A3-r1 only. In A4-r1 groups/ngx move 9344 -> 9345 and
in A5-r1 9344 -> 9350 alongside the maxr pair 4907544 -> 4907520. Every other differing key in all 14 legs is
groups+ngx with maxr equal.

## Diff vs v1 — which rows changed and why

Computed inside the same run from the same byte windows (both parsers live in the v2 script). The block now
compares **four** things per leg — key count, chunk-major first cell, **gpu-major first cell** and the
**differing-field set** — so the "both scan orders, same field set" claim is derived rather than asserted. (The
oracle had hand-verified the gpu-major cells and field sets for the 13 unchanged rows; the script now computes
them and agrees.)

| leg | v1 n keys | v1 1st (chmaj / gpmaj) | v2 n keys | v2 1st (chmaj / gpmaj) | fields same | changed |
|---|---|---|---|---|---|---|
| A0-r1, A0-r2, A1-r1, A1-r2, A2-r1, A2-r2, A3-r1, A3-r2, A4-r1, A4-r2, A5-r1, A5-r2, A6-r1 | 0/0/0/7/4/11/7/6/10/0/12/0/4 | identical in both orders | same | identical in both orders | **yes** | **no** |
| A6-r2 | **6** | gpu1 c4 / gpu0 c7 | **4** | gpu1 c4 / gpu0 c7 | no (v1 adds `missing_ref`) | **YES** |

Only **A6-r2** changes, and only in its key count: 6 -> 4. Cause = wrap-read contamination. v1's two extra keys
were `gpu0 chunk9` and `gpu1 chunk9`; they were **presence** keys (missing on the A0-r1 side), i.e. not counter
values at all but an extra chunk that only A6-r2's window contained — the sole reason v1's field set for this leg
also carries a `missing_ref` entry. Under the fixed keying those two counters sit in a wrap-up segment at relative
chunk 1 (a 534-token wrap read) and are listed in the wrap section below. v1's first-diff cells for A6-r2
(gpu1 chunk4 chunk-major, gpu0 chunk7 gpu-major) survive unchanged, because they were genuine request-0 value
diffs.

**No leg has a later pass in request 0** (`later_passes` = `-` for all 14): the pass rule is *inert on this
dataset*. What fixes A6-r2 is the request rule (prompt line), not the pass rule; the pass rule is inherited
correctness that this window does not exercise (L1).

## Wrap reads — per leg, in their own section

The chunk-9 counters are a **wrap-up request** of the same service, not "the second send". A6-r2's log carries
three prompt lines:

| byte | line | which request |
|---|---|---|
| 31425 | prompt 119919 = 0 reused + **119919 read**, 516 generated | record request 0 (sha 8fc01e49) |
| 36395 | prompt 120449 = 119914 reused + **535 read**, 383 generated | **neither record request** — the wrap-up segment, inside request 0's byte window |
| 37930 | prompt 119919 = 119914 reused + **5 read**, 490 generated | record request 1 (sha b08d1723), window starts at 36799 |

So the counters belong to request 0's *own service* (its wrap-up read), not to record request 1. The exclusion is
still correct and the 4-key result is unaffected.

Counters produced by wrap-ups (only A6-r2's wrap-up was large enough to prefill a chunk):

| leg | prompt-line segment | pass | rel chunk | gpu | groups_gu/dn | maxr_gu/dn | ngx_gu/dn | experts | helper | tokens |
|---|---|---|---|---|---|---|---|---|---|---|
| A6-r2 | 1 | 0 | 1 | 0 | 6383 | 135728 | 6383 | 1193 | 2260 | 534 |
| A6-r2 | 1 | 0 | 1 | 1 | 4488 | 96120 | 4488 | 575 | 0 | 534 |

Wrap-up prompts across the 14 legs — **two land inside window 0, only one of them produced counters**:

| leg | wrap-up prompt | inside window 0? | counters? |
|---|---|---|---|
| A5-r1 | 120449 = 120430 reused + **19 read** | **yes** (32894 < 33295) | no (19 tokens is below the chunk size) |
| A6-r2 | 120449 = 119914 reused + **535 read** | **yes** (36395 < 36799) | **yes**, the 2 chunk-9 lines above |
| A1-r2 | 120449 = 120430 reused + 19 read | no (34761 > 32065) | no |
| A2-r1 | 120449 = 120430 reused + 19 read | no (76203 > 73510) | no |
| A4-r1 | 120449 = 120430 reused + 19 read | no (36513 > 33988) | no |
| the other 9 legs | no wrap-up prompt in the log | — | — |

5 of 14 legs had a wrap-up request at all; 2 landed inside the recorded window 0; 4 landed just outside it.

**Why this, and not leg-count, is the argument for the fixed keying:** whether the wrap-up falls inside the
recorded byte window is a **timing race**, not a property of the arm. A6-r2's cache state gave it a 535-token wrap
(so its tail prefill produced a chunk); the other four got 19 tokens (below the chunk size, no counters), and four
of those five wrap-ups landed a few kilobytes past the window end. v1's 6-key A6-r2 row was therefore luck of
timing: the same error class could have hit any leg whose wrap-up drifted into its window, and it would have
silently added presence keys there too. That is the real justification for keying by prompt line instead of by raw
chunk number.

## A6-r2 explicitly confirmed: 4 keys, not 6

| leg | req0-pass0 keys | differing req0-pass0 keys | the 4 keys (ref -> A6-r2) |
|---|---|---|---|
| A6-r2 | 16 | **4** | gpu1 c4 5850->5849; gpu0 c7 9507->9506; gpu0 c8 8501->8507; gpu1 c8 4898->4914 |

v1's 6 = these 4 value diffs + 2 presence keys (`gpu0 c9`, `gpu1 c9`) that are the wrap-up counters above. With
the wrap-up removed from the cold detector the leg is dirty on 4 of 16 keys — same verdict (dirty), smaller count.

Downstream consequence for the noise report's 2x2: **A6-r2 stays counters-drift -> reply-drift.** The cell does not
move; only the size of the drift (4 keys instead of 6) changes. The report should say so in one line rather than
implying a reclassification.

## Clean set re-verified (v1: A0-r2, A1-r1, A4-r2, A5-r2)

| leg | req0-pass0 keys | differing keys | resp_sha12 |
|---|---|---|---|
| A0-r1 (ref) | 16 | 0 | 0ea5d1a684a4 |
| A0-r2 | 16 | 0 | 0ea5d1a684a4 |
| A1-r1 | 16 | 0 | 0ea5d1a684a4 |
| A4-r2 | 16 | 0 | 0ea5d1a684a4 |
| A5-r2 | 16 | 0 | 0ea5d1a684a4 |

Clean set confirmed: **4 clean legs** (A0-r2, A1-r1, A4-r2, A5-r2), i.e. 13/13 comparisons of the other legs
against the reference agree on both metrics — 4 clean, 9 dirty (7, 4, 11, 7, 6, 10, 12, 4, 4 keys) — and exactly
those 4 legs plus the reference share the response sha `0ea5d1a684a4`. (The earlier "5/5" phrasing counted the
reference against itself; the honest count is 4 clean vs 13 compared.)

## Fields outside the v1 field set (reported, not used for the table)

The fixed parse also carries `experts`, `helper_pairs` and `tokens` per key. Over req0 pass0:
`experts` and `tokens` are **identical on every key of all 14 legs**; `helper_pairs` (helper-held pairs, i.e.
RTX 3080 helper occupancy) differs on **9 legs / 32 key-chunks** (A1-r2, A2-r1, A2-r2, A3-r1, A3-r2, A4-r1,
A5-r1, A6-r1, A6-r2), e.g. A2-r2 gpu0 c3 210->211, A4-r1 gpu0 c6 203->193, A5-r1 gpu0 c6 203->196. That is a
load/occupancy counter, not a routing counter, and it is not part of the v1 table, so it does not change any row —
but it is the only extra field that moves.

## TESTPREFAULT — CROSS-BOOT, not a same-boot comparison (corrected; v1 was wrong)

Correction of the v1 wording "same boot": `records/TESTPREFAULT/`, log `TEST-PREFAULT-engine.log`, is **not a
single boot**. The log is a shared append target and holds **4 `engine started` lines** (line-start bytes
323, 30796, 59229, 81795), and the record pids disagree:

| json | mem.engine_pid | boot |
|---|---|---|
| TESTPREFAULT-tg120k.json | 2817336 | boot 1 |
| TESTPREFAULT-tg120k-2.json | 2817336 | boot 1 (same boot as tg120k) |
| TESTPREFAULT-tg120k-b2.json | **3519959** | **boot 2** ("b2" = boot 2) |

The row below therefore compares **tg120k req0 (boot 1, window [11446:25098]) against tg120k-b2 req0 (boot 2,
window [41920:57017])** — a **cross-boot** comparison, the same class as the A-arm 16/16 table, not a within-boot
one.

Consequence: the noise report's separating measurement — a **same-boot double cold prefill with MMQ logging on** —
is supplied by neither half of TESTPREFAULT (0 MMQ lines *and* two boots). **That measurement is still
unperformed**; nothing in this directory may be read as having closed it. v1's sentence "The MMQ absence does not
hide that finding" was true but misleading: the finding it refers to is cross-boot, so it was never the thing
TESTPREFAULT was run for.

The old-format timing comparison is carried over unchanged (it is valid as a cross-boot comparison of two cold
prefills). 0 MMQ counter lines in the whole 93,208-byte log, so the MMQ routing table cannot be computed here;
fields compared are tokens, experts_host, PLE, setup, sync, after (wall excluded as boot-variable):

| send | status | first-diff | n keys | fields |
|---|---|---|---|---|
| TESTPREFAULT-tg120k req0 | COLD-ref (boot 1) | — | 16 | (ref; wall 397.5 s, sha 0ea5d1a684a4) |
| TESTPREFAULT-tg120k req1 | WARM | — | — | NOT COMPARABLE (0 prefill chunk lines, 26.8 s) |
| TESTPREFAULT-tg120k-2 req0 | WARM | — | — | NOT COMPARABLE (0 prefill chunk lines, 19.8 s) |
| TESTPREFAULT-tg120k-2 req1 | WARM | — | — | NOT COMPARABLE (0 prefill chunk lines, 18.8 s) |
| TESTPREFAULT-tg120k-b2 req0 | COLD (boot 2) | chunk1 slot0 | 16/16 | experts_host (all 16), PLE (1), setup (5) |
| TESTPREFAULT-tg120k-b2 req1 | WARM | — | — | NOT COMPARABLE (0 prefill chunk lines, 15.1 s) |

Cross-boot cold-vs-cold: tg120k req0 (boot 1, sha 0ea5d1a684a4) vs tg120k-b2 req0 (boot 2, sha 5ef330374f2a), all
16 chunk-slot timing tuples differ. That is a **boot-to-boot** divergence and does not bear on within-boot prefill
determinism.

### The 48 old-format chunk lines are 3 x 16, and the third prefill is unrecorded

`prefill timing: chunk` count = 48 is accurate but must be accounted for: it is **three** cold prefills of the
same 119,919-token prompt, one per boot that got that far.

| boot | `engine started` at | prefill chunk lines (bytes) | in a record? |
|---|---|---|---|
| 1 | 323 | 11547-21437 (16) | yes, tg120k req0 |
| 2 | 30796 | 42021-51910 (16) | yes, tg120k-b2 req0 |
| 3 | 59229 | 70453-80343 (16) | **no record, and no prompt line** (boot 4 starts at 81795) |
| 4 | 81795 | none | — |

Boot 3 ran a third cold prefill of the same prompt that no record covers: 16 chunk lines, **no prompt line**, so no
response sha and no completion. It **cannot be used** — but it is the closest thing in this dataset to a second
cold prefill, and it is in a different boot anyway, so it does not close the same-boot question either.

Also note (L2): the record windows are not request-aligned. Boot 2's req0 window [41920:57017] additionally holds a
wrap-up prompt at byte 56615 (120449 tokens = 120431 reused + **18 read**) which produced no chunk lines, exactly
like the A-arm wrap-ups.

### slot0/slot1 is line order, and boot 3 shows it interleaving

The old format has no gpu tag, so slot0/slot1 is **line order**, an assumption. In boots 1-2 the two lines per
chunk appear gpu0-then-gpu1 consistently, and the experts_host magnitudes (about 20k for slot0 vs 30-47k for
slot1) make slot identity inferable. In **boot 3 the first lines interleave out of order** — chunk1 at 70453,
chunk2 at 70581, chunk1 at 70708, chunk2 at 71841 — so for that unrecorded prefill the slot mapping would not hold.
It does not affect any number here (boot 3 is not compared), but it is why slot identity is stated as an
assumption rather than a fact.

## Limits

| # | limit |
|---|---|
| L1 | the pass rule is **inert on all 14 legs** (`later_passes` = `-`): v2 demonstrates the prompt-line rule only |
| L2 | the record's per-request byte windows are **not request-aligned**: window k holds request k's lines plus the following wrap-up segment (and, for A6-r2, that segment's counters). A defect in the record producer, not only in v1's parser — do not treat `requests[k].elog_start/end` as "request k" |
| L3 | TESTPREFAULT spans 4 engine starts and 2 pids; the log is a shared append target |
| L4 | TESTPREFAULT's old format has no gpu tag, so slot0/slot1 is line order; boot 3 interleaves out of order, so the mapping is an assumption (boots 1-2 hold, and experts_host magnitude makes slot identity inferable) |
| L5 | 16 of the 48 old-format lines belong to an unrecorded, incomplete prefill (boot 3) |
| L6 | the wrap-up request's own response is in no record, so its 383 generated tokens have no sha and cannot be compared |
| L7 | the table compares only request 0 of each leg; nothing here says anything about later requests, which the DIV window showed to be the noisier path |

## Verdict

The fixed keying changes **one cell of one row**: A6-r2 goes from 6 differing keys to **4**, because two of the
six were a wrap-up read's chunk-9 counters, not cold pass-0 counters. Every other row, every first-diff cell in
both scan orders (now computed, not asserted), the clean set (A0-r2, A1-r1, A4-r2, A5-r2) and the old-format
TESTPREFAULT comparison are unchanged from v1; the maxr-at-chunk6 prose is corrected (A4-r1 +1, A5-r1 +6 on
groups/ngx alongside maxr). The corrected table is 14 legs x 16 keys — no leg has 18 keys. The TESTPREFAULT log is
**cross-boot** (2 pids, 4 engine starts) and the same-boot double cold prefill the noise report needs is **still
unperformed**.

## Real script output

```
REFERENCE A0-r1 req0: A0-r1-engine.log window=[53495:73379] req0-pass0 keys=16 chunks= [1, 2, 3, 4, 5, 6, 7, 8]
keying = FIXED (request terminated by prompt line; pass split on non-advancing chunk;
        chunk stored relative to pass start; req0 pass0 = cold detector)

=== WINDOW STRUCTURE PER LEG (req0 window: prompt lines / MMQ lines / req0 pass0 keys) ===
leg     json_reqs MMQ  prompt  pass0_keys  later_passes  wrap_reqs unmatched
A0-r1           2   16       1          16 -             -                 0
A0-r2           2   16       1          16 -             -                 0
A1-r1           2   16       1          16 -             -                 0
A1-r2           2   16       1          16 -             -                 0
A2-r1           2   16       1          16 -             -                 0
A2-r2           2   16       1          16 -             -                 0
A3-r1           2   16       1          16 -             -                 0
A3-r2           2   16       1          16 -             -                 0
A4-r1           2   16       1          16 -             -                 0
A4-r2           2   16       1          16 -             -                 0
A5-r1           2   16       2          16 -             -                 0
A5-r2           2   16       1          16 -             -                 0
A6-r1           2   16       1          16 -             -                 0
A6-r2           2   18       2          16 -             r1:2              0

=== 14-LEG TABLE — req0 pass0 vs A0-r1 req0 pass0 (FIXED keying) ===
leg     1st(chmaj)     1st(gpu-major)  n_keys fields
A0-r1   none           none                 0 -
A0-r2   none           none                 0 -
A1-r1   none           none                 0 -
A1-r2   gpu0 c5        gpu0 c5              7 dn_groups,dn_ngx,gu_groups,gu_ngx
A2-r1   gpu0 c7        gpu0 c7              4 dn_groups,dn_ngx,gu_groups,gu_ngx
A2-r2   gpu0 c3        gpu0 c3             11 dn_groups,dn_ngx,gu_groups,gu_ngx
A3-r1   gpu0 c5        gpu0 c5              7 dn_groups,dn_maxr,dn_ngx,gu_groups,gu_maxr,gu_ngx
A3-r2   gpu0 c6        gpu0 c6              6 dn_groups,dn_ngx,gu_groups,gu_ngx
A4-r1   gpu0 c3        gpu0 c3             10 dn_groups,dn_maxr,dn_ngx,gu_groups,gu_maxr,gu_ngx
A4-r2   none           none                 0 -
A5-r1   gpu0 c3        gpu0 c3             12 dn_groups,dn_maxr,dn_ngx,gu_groups,gu_maxr,gu_ngx
A5-r2   none           none                 0 -
A6-r1   gpu0 c7        gpu0 c7              4 dn_groups,dn_ngx,gu_groups,gu_ngx
A6-r2   gpu1 c4        gpu0 c7              4 dn_groups,dn_ngx,gu_groups,gu_ngx

--- per-key diff details (ref -> leg; groups/ngx/maxr on the v1 fields) ---
A0-r1: IDENTICAL (16/16 req0-pass0 keys)
A0-r2: IDENTICAL (16/16 req0-pass0 keys)
A1-r1: IDENTICAL (16/16 req0-pass0 keys)
A1-r2: gpu0 chunk5 [gu_groups:9210->9212; dn_groups:9210->9212; gu_ngx:9210->9212; dn_ngx:9210->9212]
A1-r2: gpu1 chunk5 [gu_groups:5826->5828; dn_groups:5826->5828; gu_ngx:5826->5828; dn_ngx:5826->5828]
A1-r2: gpu1 chunk6 [gu_groups:5931->5956; dn_groups:5931->5956; gu_ngx:5931->5956; dn_ngx:5931->5956]
A1-r2: gpu0 chunk7 [gu_groups:9507->9510; dn_groups:9507->9510; gu_ngx:9507->9510; dn_ngx:9507->9510]
A1-r2: gpu1 chunk7 [gu_groups:5814->5816; dn_groups:5814->5816; gu_ngx:5814->5816; dn_ngx:5814->5816]
A1-r2: gpu0 chunk8 [gu_groups:8501->8498; dn_groups:8501->8498; gu_ngx:8501->8498; dn_ngx:8501->8498]
A1-r2: gpu1 chunk8 [gu_groups:4898->4907; dn_groups:4898->4907; gu_ngx:4898->4907; dn_ngx:4898->4907]
A2-r1: gpu0 chunk7 [gu_groups:9507->9499; dn_groups:9507->9499; gu_ngx:9507->9499; dn_ngx:9507->9499]
A2-r1: gpu1 chunk7 [gu_groups:5814->5869; dn_groups:5814->5869; gu_ngx:5814->5869; dn_ngx:5814->5869]
A2-r1: gpu0 chunk8 [gu_groups:8501->8525; dn_groups:8501->8525; gu_ngx:8501->8525; dn_ngx:8501->8525]
A2-r1: gpu1 chunk8 [gu_groups:4898->4863; dn_groups:4898->4863; gu_ngx:4898->4863; dn_ngx:4898->4863]
A2-r2: gpu0 chunk3 [gu_groups:8770->8768; dn_groups:8770->8768; gu_ngx:8770->8768; dn_ngx:8770->8768]
A2-r2: gpu1 chunk3 [gu_groups:5780->5796; dn_groups:5780->5796; gu_ngx:5780->5796; dn_ngx:5780->5796]
A2-r2: gpu0 chunk4 [gu_groups:9025->9023; dn_groups:9025->9023; gu_ngx:9025->9023; dn_ngx:9025->9023]
A2-r2: gpu1 chunk4 [gu_groups:5850->5842; dn_groups:5850->5842; gu_ngx:5850->5842; dn_ngx:5850->5842]
A2-r2: gpu1 chunk5 [gu_groups:5826->5810; dn_groups:5826->5810; gu_ngx:5826->5810; dn_ngx:5826->5810]
A2-r2: gpu0 chunk6 [gu_groups:9344->9341; dn_groups:9344->9341; gu_ngx:9344->9341; dn_ngx:9344->9341]
A2-r2: gpu1 chunk6 [gu_groups:5931->5954; dn_groups:5931->5954; gu_ngx:5931->5954; dn_ngx:5931->5954]
A2-r2: gpu0 chunk7 [gu_groups:9507->9514; dn_groups:9507->9514; gu_ngx:9507->9514; dn_ngx:9507->9514]
A2-r2: gpu1 chunk7 [gu_groups:5814->5811; dn_groups:5814->5811; gu_ngx:5814->5811; dn_ngx:5814->5811]
A2-r2: gpu0 chunk8 [gu_groups:8501->8492; dn_groups:8501->8492; gu_ngx:8501->8492; dn_ngx:8501->8492]
A2-r2: gpu1 chunk8 [gu_groups:4898->4923; dn_groups:4898->4923; gu_ngx:4898->4923; dn_ngx:4898->4923]
A3-r1: gpu0 chunk5 [gu_groups:9210->9214; dn_groups:9210->9214; gu_ngx:9210->9214; dn_ngx:9210->9214]
A3-r1: gpu0 chunk6 [gu_maxr:4907544->4907520; dn_maxr:4907544->4907520]
A3-r1: gpu1 chunk6 [gu_groups:5931->5973; dn_groups:5931->5973; gu_ngx:5931->5973; dn_ngx:5931->5973]
A3-r1: gpu0 chunk7 [gu_groups:9507->9495; dn_groups:9507->9495; gu_ngx:9507->9495; dn_ngx:9507->9495]
A3-r1: gpu1 chunk7 [gu_groups:5814->5853; dn_groups:5814->5853; gu_ngx:5814->5853; dn_ngx:5814->5853]
A3-r1: gpu0 chunk8 [gu_groups:8501->8512; dn_groups:8501->8512; gu_ngx:8501->8512; dn_ngx:8501->8512]
A3-r1: gpu1 chunk8 [gu_groups:4898->4780; dn_groups:4898->4780; gu_ngx:4898->4780; dn_ngx:4898->4780]
A3-r2: gpu0 chunk6 [gu_groups:9344->9348; dn_groups:9344->9348; gu_ngx:9344->9348; dn_ngx:9344->9348]
A3-r2: gpu1 chunk6 [gu_groups:5931->5958; dn_groups:5931->5958; gu_ngx:5931->5958; dn_ngx:5931->5958]
A3-r2: gpu0 chunk7 [gu_groups:9507->9503; dn_groups:9507->9503; gu_ngx:9507->9503; dn_ngx:9507->9503]
A3-r2: gpu1 chunk7 [gu_groups:5814->5790; dn_groups:5814->5790; gu_ngx:5814->5790; dn_ngx:5814->5790]
A3-r2: gpu0 chunk8 [gu_groups:8501->8504; dn_groups:8501->8504; gu_ngx:8501->8504; dn_ngx:8501->8504]
A3-r2: gpu1 chunk8 [gu_groups:4898->4931; dn_groups:4898->4931; gu_ngx:4898->4931; dn_ngx:4898->4931]
A4-r1: gpu0 chunk3 [gu_groups:8770->8765; dn_groups:8770->8765; gu_ngx:8770->8765; dn_ngx:8770->8765]
A4-r1: gpu1 chunk3 [gu_groups:5780->5805; dn_groups:5780->5805; gu_ngx:5780->5805; dn_ngx:5780->5805]
A4-r1: gpu0 chunk4 [gu_groups:9025->9035; dn_groups:9025->9035; gu_ngx:9025->9035; dn_ngx:9025->9035]
A4-r1: gpu1 chunk5 [gu_groups:5826->5772; dn_groups:5826->5772; gu_ngx:5826->5772; dn_ngx:5826->5772]
A4-r1: gpu0 chunk6 [gu_groups:9344->9345; dn_groups:9344->9345; gu_maxr:4907544->4907520; dn_maxr:4907544->4907520; gu_ngx:9344->9345; dn_ngx:9344->9345]
A4-r1: gpu1 chunk6 [gu_groups:5931->5961; dn_groups:5931->5961; gu_ngx:5931->5961; dn_ngx:5931->5961]
A4-r1: gpu0 chunk7 [gu_groups:9507->9504; dn_groups:9507->9504; gu_ngx:9507->9504; dn_ngx:9507->9504]
A4-r1: gpu1 chunk7 [gu_groups:5814->5806; dn_groups:5814->5806; gu_ngx:5814->5806; dn_ngx:5814->5806]
A4-r1: gpu0 chunk8 [gu_groups:8501->8494; dn_groups:8501->8494; gu_ngx:8501->8494; dn_ngx:8501->8494]
A4-r1: gpu1 chunk8 [gu_groups:4898->4908; dn_groups:4898->4908; gu_ngx:4898->4908; dn_ngx:4898->4908]
A4-r2: IDENTICAL (16/16 req0-pass0 keys)
A5-r1: gpu0 chunk3 [gu_groups:8770->8773; dn_groups:8770->8773; gu_ngx:8770->8773; dn_ngx:8770->8773]
A5-r1: gpu1 chunk3 [gu_groups:5780->5815; dn_groups:5780->5815; gu_ngx:5780->5815; dn_ngx:5780->5815]
A5-r1: gpu0 chunk4 [gu_groups:9025->9035; dn_groups:9025->9035; gu_ngx:9025->9035; dn_ngx:9025->9035]
A5-r1: gpu1 chunk4 [gu_groups:5850->5833; dn_groups:5850->5833; gu_ngx:5850->5833; dn_ngx:5850->5833]
A5-r1: gpu0 chunk5 [gu_groups:9210->9195; dn_groups:9210->9195; gu_ngx:9210->9195; dn_ngx:9210->9195]
A5-r1: gpu1 chunk5 [gu_groups:5826->5835; dn_groups:5826->5835; gu_ngx:5826->5835; dn_ngx:5826->5835]
A5-r1: gpu0 chunk6 [gu_groups:9344->9350; dn_groups:9344->9350; gu_maxr:4907544->4907520; dn_maxr:4907544->4907520; gu_ngx:9344->9350; dn_ngx:9344->9350]
A5-r1: gpu1 chunk6 [gu_groups:5931->5964; dn_groups:5931->5964; gu_ngx:5931->5964; dn_ngx:5931->5964]
A5-r1: gpu0 chunk7 [gu_groups:9507->9510; dn_groups:9507->9510; gu_ngx:9507->9510; dn_ngx:9507->9510]
A5-r1: gpu1 chunk7 [gu_groups:5814->5876; dn_groups:5814->5876; gu_ngx:5814->5876; dn_ngx:5814->5876]
A5-r1: gpu0 chunk8 [gu_groups:8501->8503; dn_groups:8501->8503; gu_ngx:8501->8503; dn_ngx:8501->8503]
A5-r1: gpu1 chunk8 [gu_groups:4898->4895; dn_groups:4898->4895; gu_ngx:4898->4895; dn_ngx:4898->4895]
A5-r2: IDENTICAL (16/16 req0-pass0 keys)
A6-r1: gpu0 chunk7 [gu_groups:9507->9503; dn_groups:9507->9503; gu_ngx:9507->9503; dn_ngx:9507->9503]
A6-r1: gpu1 chunk7 [gu_groups:5814->5807; dn_groups:5814->5807; gu_ngx:5814->5807; dn_ngx:5814->5807]
A6-r1: gpu0 chunk8 [gu_groups:8501->8504; dn_groups:8501->8504; gu_ngx:8501->8504; dn_ngx:8501->8504]
A6-r1: gpu1 chunk8 [gu_groups:4898->4945; dn_groups:4898->4945; gu_ngx:4898->4945; dn_ngx:4898->4945]
A6-r2: gpu1 chunk4 [gu_groups:5850->5849; dn_groups:5850->5849; gu_ngx:5850->5849; dn_ngx:5850->5849]
A6-r2: gpu0 chunk7 [gu_groups:9507->9506; dn_groups:9507->9506; gu_ngx:9507->9506; dn_ngx:9507->9506]
A6-r2: gpu0 chunk8 [gu_groups:8501->8507; dn_groups:8501->8507; gu_ngx:8501->8507; dn_ngx:8501->8507]
A6-r2: gpu1 chunk8 [gu_groups:4898->4914; dn_groups:4898->4914; gu_ngx:4898->4914; dn_ngx:4898->4914]

--- extra fields (experts / helper_pairs / tokens) over req0 pass0 ---
A1-r2: gpu0 chunk5 [helper:198->195]
A1-r2: gpu0 chunk6 [helper:203->202]
A1-r2: gpu0 chunk7 [helper:197->196]
A1-r2: gpu0 chunk8 [helper:200->201]
A2-r1: gpu0 chunk7 [helper:197->203]
A2-r2: gpu0 chunk3 [helper:210->211]
A2-r2: gpu0 chunk4 [helper:205->204]
A2-r2: gpu0 chunk5 [helper:198->203]
A2-r2: gpu0 chunk6 [helper:203->201]
A2-r2: gpu0 chunk7 [helper:197->198]
A2-r2: gpu0 chunk8 [helper:200->198]
A3-r1: gpu0 chunk5 [helper:198->207]
A3-r1: gpu0 chunk6 [helper:203->196]
A3-r1: gpu0 chunk7 [helper:197->207]
A3-r1: gpu0 chunk8 [helper:200->198]
A3-r2: gpu0 chunk6 [helper:203->199]
A3-r2: gpu0 chunk7 [helper:197->198]
A3-r2: gpu0 chunk8 [helper:200->195]
A4-r1: gpu0 chunk3 [helper:210->211]
A4-r1: gpu0 chunk4 [helper:205->204]
A4-r1: gpu0 chunk6 [helper:203->193]
A4-r1: gpu0 chunk8 [helper:200->197]
A5-r1: gpu0 chunk3 [helper:210->211]
A5-r1: gpu0 chunk4 [helper:205->199]
A5-r1: gpu0 chunk5 [helper:198->203]
A5-r1: gpu0 chunk6 [helper:203->196]
A5-r1: gpu0 chunk7 [helper:197->200]
A5-r1: gpu0 chunk8 [helper:200->196]
A6-r1: gpu0 chunk7 [helper:197->203]
A6-r1: gpu0 chunk8 [helper:200->195]
A6-r2: gpu0 chunk7 [helper:197->196]
A6-r2: gpu0 chunk8 [helper:200->196]

=== WRAP READS (request >= 1 inside the request-0 byte window) — NOT cold pass 0 ===
These are the counters v1's raw keying filed as pass-0 presence keys.
A6-r2: req1 pass0 gpu0 relchunk1 [groups_gu=6383 groups_dn=6383 maxr_gu=135728 maxr_dn=135728 ngx_gu=6383 ngx_dn=6383 experts=1193 helper=2260 tokens=534]
A6-r2: req1 pass0 gpu1 relchunk1 [groups_gu=4488 groups_dn=4488 maxr_gu=96120 maxr_dn=96120 ngx_gu=4488 ngx_dn=4488 experts=575 helper=0 tokens=534]

=== LATER PASSES OF REQUEST 0 (pass >= 1: a re-prefill inside the same request) ===
none: every leg has exactly one pass in request 0 (no re-prefill before the prompt line)

=== DIFF vs v1 (raw-chunk keying) — computed from the same windows ===
compares FOUR things per leg, not just the count and the chunk-major cell:
  n keys, chunk-major 1st cell, gpu-major 1st cell, and the differing-field set
leg     v1n  v1_chmaj     v1_gpmaj     v2n  v2_chmaj     v2_gpmaj     fields_same row_changed why
A0-r1      0 none         none            0 none         none         yes         no          -
A0-r2      0 none         none            0 none         none         yes         no          -
A1-r1      0 none         none            0 none         none         yes         no          -
A1-r2      7 gpu0 c5      gpu0 c5         7 gpu0 c5      gpu0 c5      yes         no          -
A2-r1      4 gpu0 c7      gpu0 c7         4 gpu0 c7      gpu0 c7      yes         no          -
A2-r2     11 gpu0 c3      gpu0 c3        11 gpu0 c3      gpu0 c3      yes         no          -
A3-r1      7 gpu0 c5      gpu0 c5         7 gpu0 c5      gpu0 c5      yes         no          -
A3-r2      6 gpu0 c6      gpu0 c6         6 gpu0 c6      gpu0 c6      yes         no          -
A4-r1     10 gpu0 c3      gpu0 c3        10 gpu0 c3      gpu0 c3      yes         no          -
A4-r2      0 none         none            0 none         none         yes         no          -
A5-r1     12 gpu0 c3      gpu0 c3        12 gpu0 c3      gpu0 c3      yes         no          -
A5-r2      0 none         none            0 none         none         yes         no          -
A6-r1      4 gpu0 c7      gpu0 c7         4 gpu0 c7      gpu0 c7      yes         no          -
A6-r2      6 gpu1 c4      gpu0 c7         4 gpu1 c4      gpu0 c7      NO          YES         v1 presence keys gpu0c9,gpu1c9 are wrap-read counters; n 6->4; fields dn_groups,dn_ngx,gu_groups,gu_ngx,missing_ref -> dn_groups,dn_ngx,gu_groups,gu_ngx

rows changed vs v1 (any of n / chmaj / gpmaj / fields): A6-r2

--- attribution (14 legs; requests[0] = the cold request, that leg's byte window) ---
A0-r1   json=A0-r1/A0-tg120k.json log=A0-r1-engine.log req=0 window=[53495:73379] mmq=16 prompts=1 pass0_keys=16 resp_sha=0ea5d1a684a4 pid=31796
A0-r2   json=A0-r2/A0-tg120k.json log=A0-r2-engine.log req=0 window=[12111:31996] mmq=16 prompts=1 pass0_keys=16 resp_sha=0ea5d1a684a4 pid=2019382
A1-r1   json=A1-r1/A1-tg120k.json log=A1-r1-engine.log req=0 window=[53555:73514] mmq=16 prompts=1 pass0_keys=16 resp_sha=0ea5d1a684a4 pid=317850
A1-r2   json=A1-r2/A1-tg120k.json log=A1-r2-engine.log req=0 window=[12111:32065] mmq=16 prompts=1 pass0_keys=16 resp_sha=02beed9361ef pid=2305767
A2-r1   json=A2-r1/A2-tg120k.json log=A2-r1-engine.log req=0 window=[53551:73510] mmq=16 prompts=1 pass0_keys=16 resp_sha=ae02a187ec7d pid=595471
A2-r2   json=A2-r2/A2-tg120k.json log=A2-r2-engine.log req=0 window=[12111:32068] mmq=16 prompts=1 pass0_keys=16 resp_sha=1f4397ea53d0 pid=2593060
A3-r1   json=A3-r1/A3-tg120k.json log=A3-r1-engine.log req=0 window=[42864:62818] mmq=16 prompts=1 pass0_keys=16 resp_sha=4ed076ab2585 pid=885783
A3-r2   json=A3-r2/A3-tg120k.json log=A3-r2-engine.log req=0 window=[12111:32071] mmq=16 prompts=1 pass0_keys=16 resp_sha=6376292c6b4b pid=2878177
A4-r1   json=A4-r1/A4-tg120k.json log=A4-r1-engine.log req=0 window=[14204:33988] mmq=16 prompts=1 pass0_keys=16 resp_sha=8825cd0a726a pid=1169411
A4-r2   json=A4-r2/A4-tg120k.json log=A4-r2-engine.log req=0 window=[12111:31903] mmq=16 prompts=1 pass0_keys=16 resp_sha=0ea5d1a684a4 pid=3165825
A5-r1   json=A5-r1/A5-tg120k.json log=A5-r1-engine.log req=0 window=[12111:33295] mmq=16 prompts=2 pass0_keys=16 resp_sha=563d06ff7c7a pid=1455184
A5-r2   json=A5-r2/A5-tg120k.json log=A5-r2-engine.log req=0 window=[12111:31904] mmq=16 prompts=1 pass0_keys=16 resp_sha=0ea5d1a684a4 pid=3447905
A6-r1   json=A6-r1/A6-tg120k.json log=A6-r1-engine.log req=0 window=[12111:31821] mmq=16 prompts=1 pass0_keys=16 resp_sha=59634061c5a8 pid=1736499
A6-r2   json=A6-r2/A6-tg120k.json log=A6-r2-engine.log req=0 window=[12111:36799] mmq=18 prompts=2 pass0_keys=16 resp_sha=8fc01e49678a pid=3731178

=== TESTPREFAULT same-boot sends (OLD format, 0 MMQ lines: carried over unchanged) ===
log TEST-PREFAULT-engine.log: MMQ lines WHOLE-LOG = 0, old-format lines = 48
cold reference: ('TESTPREFAULT-tg120k', 0) (earliest send with prefill chunk lines)
send                             status   1st-diff   n_keys fields
TESTPREFAULT-tg120k req0         COLD-ref n/a            16 -
TESTPREFAULT-tg120k req1         WARM     NOT COMPARABLE (0 prefill chunk lines, wall=26.8s)
TESTPREFAULT-tg120k-2 req0       WARM     NOT COMPARABLE (0 prefill chunk lines, wall=19.8s)
TESTPREFAULT-tg120k-2 req1       WARM     NOT COMPARABLE (0 prefill chunk lines, wall=18.8s)
TESTPREFAULT-tg120k-b2 req0      COLD     slot1c0        16 PLE,experts_host,setup
    chunk1 slot0 [experts_host:19728->19695; PLE:352->1; setup:30->23]
    chunk1 slot1 [experts_host:30582->30573]
    chunk2 slot0 [experts_host:28655->28010]
    chunk2 slot1 [experts_host:36647->36615]
    chunk3 slot0 [experts_host:43294->42543]
    chunk3 slot1 [experts_host:37552->38166; setup:2->5]
    chunk4 slot0 [experts_host:44339->43989; setup:1->0]
    chunk4 slot1 [experts_host:39857->38063]
    chunk5 slot0 [experts_host:46421->45274; setup:1->0]
    chunk5 slot1 [experts_host:40247->40661]
    chunk6 slot0 [experts_host:46781->46811]
    chunk6 slot1 [experts_host:39281->39783; setup:1->4]
    chunk7 slot0 [experts_host:47441->47422]
    chunk7 slot1 [experts_host:41039->41042]
    chunk8 slot0 [experts_host:47748->47746]
    chunk8 slot1 [experts_host:22269->22466; setup:1->0]
TESTPREFAULT-tg120k-b2 req1      WARM     NOT COMPARABLE (0 prefill chunk lines, wall=15.1s)

--- TESTPREFAULT attribution ---
TESTPREFAULT-tg120k req0: log=TEST-PREFAULT-engine.log window=[11446:25098] chunk_lines=16 wall=397.5s resp_sha=0ea5d1a684a4
TESTPREFAULT-tg120k req1: log=TEST-PREFAULT-engine.log window=[25098:27000] chunk_lines=0 wall=26.8s resp_sha=dfbc3bf43f65
TESTPREFAULT-tg120k-2 req0: log=TEST-PREFAULT-engine.log window=[27000:28584] chunk_lines=0 wall=19.8s resp_sha=fc7110101d1b
TESTPREFAULT-tg120k-2 req1: log=TEST-PREFAULT-engine.log window=[28584:30168] chunk_lines=0 wall=18.8s resp_sha=91d27ad54bb6
TESTPREFAULT-tg120k-b2 req0: log=TEST-PREFAULT-engine.log window=[41920:57017] chunk_lines=16 wall=413.9s resp_sha=5ef330374f2a
TESTPREFAULT-tg120k-b2 req1: log=TEST-PREFAULT-engine.log window=[57017:58602] chunk_lines=0 wall=15.1s resp_sha=d149e3ba626a
```

ADDENDUM (2026-12-03, per oracle-adjudication-binary-confound-2026-12-03.md): every leg's
per-record engine_sha256 (read from /proc/<pid>/exe by ab9_driver.py after the requests) is
28c318602f3461a5... (fix1) on all 14 legs — one binary, one flag set, one sequential boot
batch 04:48:52-06:11:43. Cross-leg rows compare same-binary runs.
