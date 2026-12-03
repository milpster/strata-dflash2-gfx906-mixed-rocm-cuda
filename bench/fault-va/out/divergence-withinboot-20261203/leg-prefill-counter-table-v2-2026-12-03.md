# Leg prefill-counter divergence table v2 — FIXED counter keying (castagna A/B window)

Date: 2026-12-03. Produced by `bench/fault-va/out/divergence-withinboot-20261203/leg_prefill_counter_table_v2.py`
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
terminates a request at its prompt line, so the chunk-9 counters belong to **request 1** and never touch the cold
pass 0. A6-r2's real request-0-pass-0 diff is **4 keys**.

## Fixed semantics used here (mirrors analyze_withinboot.py:parse_counters)

| rule | implementation |
|---|---|
| request boundary | a `strata serve: prompt ...` line terminates a request; counters before prompt line k are request k-1 |
| pass boundary | within a request, per gpu: `chunk <= last chunk seen` starts a new pass (chunk number is boot-wide) |
| chunk storage | relative to the pass's first chunk, so a request starting at chunk 9 aligns with one starting at chunk 1 |
| cold detector | request 0 pass 0 only |
| wrap reads | request >= 1 -> separate section, never counted against a cold send's pass 0 |
| log decoding | raw byte window sliced first, NULs stripped after (offsets are raw `os.stat().st_size`) |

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

maxr finding (carried from v1, unchanged): at **gpu0 chunk6** of A3-r1, A4-r1, A5-r1 the maxr pair differs
(4907544 -> 4907520) while groups/ngx agree in A3-r1 and move by +1/+6 in A4-r1/A5-r1. Every other differing key
in all 14 legs is groups+ngx with maxr equal.

## Diff vs v1 — which rows changed and why

Computed inside the same run from the same byte windows (both parsers live in the v2 script), so the comparison is
derived, not asserted.

| leg | v1 n keys | v1 1st diff | v2 n keys | v2 1st diff | changed |
|---|---|---|---|---|---|
| A0-r1, A0-r2, A1-r1, A1-r2, A2-r1, A2-r2, A3-r1, A3-r2, A4-r1, A4-r2, A5-r1, A5-r2, A6-r1 | 0/0/0/7/4/11/7/6/10/0/12/0/4 | none..gpu0 c7 | same | same | **no** |
| A6-r2 | **6** | gpu1 c4 | **4** | gpu1 c4 | **YES** |

Only **A6-r2** changes, and only in its key count: 6 -> 4. Cause = wrap-read contamination. v1's two extra keys
were `gpu0 chunk9` and `gpu1 chunk9`; they are **presence** keys (missing on the A0-r1 side), i.e. they were
not counter values at all but an extra chunk that only A6-r2's window contained. Under the fixed keying those two
counters are request 1 pass 0, relative chunk 1 (a 534-token wrap read), and are listed in the wrap section below.
v1's first-diff cells for A6-r2 (gpu1 chunk4 chunk-major, gpu0 chunk7 gpu-major) survive unchanged, because they
were genuine request-0 value diffs.

Every other leg's row is byte-identical to v1: same key count, same first-diff cell in both scan orders, same
field set. No leg other than A6-r2 has a wrap read inside its request-0 window (window structure table in the
pasted output: `wrap_reqs` = `-` for 13 of 14 legs).

Checked and cleared: **A5-r1** has 2 prompt lines in its request-0 window, but the second one sits *after* all 16
counters (lines 82 and 88 vs counters on lines 2-55), so it moves no key — A5-r1 pass0 stays 16 keys and its row
is unchanged. **No leg** has a later pass in request 0 (`later_passes` = `-` for all 14): there is no same-request
re-prefill anywhere in this window, so the pass rule itself changes nothing here; it is the request rule (prompt
line) that fixes A6-r2.

## Wrap reads — listed per leg, in their own section

Only one leg of the 14 has a wrap read inside the request-0 byte window:

| leg | request | pass | rel chunk | gpu | groups_gu/dn | maxr_gu/dn | ngx_gu/dn | experts | helper | tokens |
|---|---|---|---|---|---|---|---|---|---|---|
| A6-r2 | 1 | 0 | 1 | 0 | 6383 | 135728 | 6383 | 1193 | 2260 | 534 |
| A6-r2 | 1 | 0 | 1 | 1 | 4488 | 96120 | 4488 | 575 | 0 | 534 |
| A0-r1 .. A6-r1 (13 legs) | — | — | — | — | none | none | none | none | none | none |

Reading: A6-r2's second send re-read 535 prompt tokens; the engine prefilled that tail as boot-wide chunk 9 (534
tokens on both gpus, 1 token counted elsewhere) after the first prompt line. These two counters are the pair v1
reported as A6-r2 "chunk9 present only in A6-r2". They are a warm wrap read, not part of the cold prefill.

## A6-r2 explicitly confirmed: 4 keys, not 6

| leg | req0-pass0 keys | differing req0-pass0 keys | the 4 keys (ref -> A6-r2) |
|---|---|---|---|
| A6-r2 | 16 | **4** | gpu1 c4 5850->5849; gpu0 c7 9507->9506; gpu0 c8 8501->8507; gpu1 c8 4898->4914 |

v1's 6 = these 4 value diffs + 2 presence keys (`gpu0 c9`, `gpu1 c9`) that are the wrap read above. With the
wrap read removed from the cold detector the leg is dirty on 4 of 16 keys — same verdict (dirty), smaller count.

## Clean set re-verified (v1: A0-r2, A1-r1, A4-r2, A5-r2)

| leg | req0-pass0 keys | differing keys | resp_sha12 |
|---|---|---|---|
| A0-r1 (ref) | 16 | 0 | 0ea5d1a684a4 |
| A0-r2 | 16 | 0 | 0ea5d1a684a4 |
| A1-r1 | 16 | 0 | 0ea5d1a684a4 |
| A4-r2 | 16 | 0 | 0ea5d1a684a4 |
| A5-r2 | 16 | 0 | 0ea5d1a684a4 |

4 clean legs + the reference = 5 identical on the counter metric, and exactly those 5 legs share the response sha
0ea5d1a684a4. **Clean-set count confirmed: 4/4 from v1, 5/5 with the reference, on both metrics independently.**
The other 9 legs are dirty (7, 4, 11, 7, 6, 10, 12, 4, 4 keys).

## Fields outside the v1 field set (reported, not used for the table)

The fixed parse also carries `experts`, `helper_pairs` and `tokens` per key. Over req0 pass0:
`experts` and `tokens` are **identical on every key of all 14 legs**; `helper_pairs` (helper-held pairs, i.e.
RTX 3080 helper occupancy) differs on gpu0 chunks in 11 legs, e.g. A2-r2 gpu0 c3 210->211, A4-r1 gpu0 c6
203->193, A5-r1 gpu0 c6 203->196. That is a load/occupancy counter, not a routing counter, and it is not part of
the v1 table, so it does not change any row — but it is the only extra field that moves.

## TESTPREFAULT — carried over unchanged (it logged 0 MMQ lines)

Same boot, `records/TESTPREFAULT/`, log `TEST-PREFAULT-engine.log`. This boot logged the **OLD** timing format
(no gpu tag, two lines per chunk) and **0 MMQ counter lines in the whole 93,208-byte log** (`MMQ groups` count 0,
`prefill timing: chunk` count 48). The MMQ routing table therefore cannot be computed for TESTPREFAULT; it is
compared chunk-wise on the old-format fields (tokens, experts_host, PLE, setup, sync, after; wall excluded as
boot-variable). Result identical to v1:

| send | status | first-diff | n keys | fields |
|---|---|---|---|---|
| TESTPREFAULT-tg120k req0 | COLD-ref | — | 16 | (ref; wall 397.5 s, sha 0ea5d1a684a4) |
| TESTPREFAULT-tg120k req1 | WARM | — | — | NOT COMPARABLE (0 prefill chunk lines, 26.8 s) |
| TESTPREFAULT-tg120k-2 req0 | WARM | — | — | NOT COMPARABLE (0 prefill chunk lines, 19.8 s) |
| TESTPREFAULT-tg120k-2 req1 | WARM | — | — | NOT COMPARABLE (0 prefill chunk lines, 18.8 s) |
| TESTPREFAULT-tg120k-b2 req0 | COLD | chunk1 slot0 | 16/16 | experts_host (all 16), PLE (1), setup (5) |
| TESTPREFAULT-tg120k-b2 req1 | WARM | — | — | NOT COMPARABLE (0 prefill chunk lines, 15.1 s) |

Same-boot cold-vs-cold still diverged: tg120k req0 (sha 0ea5d1a684a4) vs tg120k-b2 req0 (sha 5ef330374f2a), all
16 chunk-slot timing tuples differ. The MMQ absence does not hide that finding.

## Verdict

The fixed keying changes **one cell of one row**: A6-r2 goes from 6 differing keys to **4**, because two of the
six were a warm wrap read's chunk-9 counters, not cold pass-0 counters. Every other row, every first-diff cell in
both scan orders, the maxr-at-chunk6 finding, the clean set (A0-r2, A1-r1, A4-r2, A5-r2) and the TESTPREFAULT
result are unchanged from v1. The corrected table is 13 legs x 16 keys plus A6-r2 x 16 keys — no leg has 18 keys.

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
leg     v1_keys v1_1st         v2_keys v2_1st         row_changed why
A0-r1         0 none                 0 none           no          -
A0-r2         0 none                 0 none           no          -
A1-r1         0 none                 0 none           no          -
A1-r2         7 gpu0 c5              7 gpu0 c5        no          -
A2-r1         4 gpu0 c7              4 gpu0 c7        no          -
A2-r2        11 gpu0 c3             11 gpu0 c3        no          -
A3-r1         7 gpu0 c5              7 gpu0 c5        no          -
A3-r2         6 gpu0 c6              6 gpu0 c6        no          -
A4-r1        10 gpu0 c3             10 gpu0 c3        no          -
A4-r2         0 none                 0 none           no          -
A5-r1        12 gpu0 c3             12 gpu0 c3        no          -
A5-r2         0 none                 0 none           no          -
A6-r1         4 gpu0 c7              4 gpu0 c7        no          -
A6-r2         6 gpu1 c4              4 gpu1 c4        YES         v1 presence keys gpu0c9,gpu1c9 are wrap-read counters; n 6->4

rows changed vs v1: A6-r2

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
