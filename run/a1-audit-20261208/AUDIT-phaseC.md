# PHASE-C AUDIT — explorer counter-claims G1..G6

Read-only, static. No GPU, no :8009, no boots, no writes outside run/a1-audit-20261208/.
Engine logs read through NUL strip. Every number below is from an on-disk artifact;
paths are given. Predictions and code-path reasoning are marked UNCONFIRMED STATIC.

## 0. Reliability caveat found this phase (read first)

| # | Finding | Evidence |
|---|---|---|
| R1 | record.prompt_sha256 is a CORPUS hash, not a request-body hash. The same value e0f53e97.. sits on requests whose engine serve line reports 65k, 80k, 91k, 100k, 220k, 230k prompt tokens. | repeatability-20261208/records + logs; leg_exact.py output |
| R2 | Repeat-window elog_start/elog_end CROSS BOOT boundaries (cmp-champ-p1 = [26140,169242]; boot #2 at offset 117457). Per-leg counters sliced from that log are unusable. | run/a1-audit-20261208/bootmap.py |
| R3 | Consequently my own Phase-C escalation claim "era-A tails are 18, 19 and 279 read" is WITHDRAWN: those tails came from R2 slices. | self-correction |

Era legs (pristine / hunt / A1 / A2) each have ONE boot per log and clean single
serve lines; their counters below are sound.

## 1. Fill epoch — the discriminator the explorer missed

Verbatim "STRATA_COLD_FILL=3: streamed set ..." lines (residency_verbatim.py):

| window | pairs | helper-resident | lending | boot count |
|---|---|---|---|---|
| pristine-20261208 champ / prev | 9493 | **3934** | 2 x 29.78 | 1 / 1 |
| boxspeed..ctrl-bootA / clean-bootB | 9493 | **3934** | 2 x 29.78 | 1 / 1 |
| gpu-stage-profile a1-clean / a2-profile | 9493 | **3934** | 2 x 29.78 | 1 / 1 |
| repeatability champ (4 boots) | 9744 | **3683** | 2 x 29.78 | 4 |
| repeatability prev (boots 1,2,3,5) | 9744 | **3683** | 2 x 29.78 | 4 |
| repeatability prev (boot 4 = cmp-prev-p10) | 9493 | **3934** | **1 x 14.89** | 1 |

This is the same split the 00:4x temp-0 investigation already pinned
(JOURNAL-live-racedraw-20261204.md:3535): harness fill-mib 7000 -> 3683 resident vs
prod fill-mib 7500 -> 3934; same binary 6e2b48f4 gives ad834eb0 at 3934 and
3a34f959 at 3683; four binaries at 3683 all give 3a34f959.

**Therefore the "many distinct shas" picture is a fill-epoch artifact, not intrinsic
nondeterminism.** Every era leg that produced ad834eb0 ran at 3934; every leg that
produced 3a34f959 ran at 3683.

## 2. G1 — seg-1 identity across the two eras

Sound single-boot legs, seg 1 (the 80066-token request):

| leg | engine | seg1 | gen | accepted | ckpt | helper reqs/rows/bytes | final sha |
|---|---|---|---|---|---|---|---|
| pristine cmp-champ-p1 | 76fdc2f4 | 80066 read | 257 | 174/212 | 5 | 2407/15095/154572800 | ad834eb0 |
| pristine cmp-prev-p1 | 6e2b48f4 | 80066 read | 257 | 174/212 | 5 | 2407/15095/154572800 | ad834eb0 |
| hunt ctrl-bootA | 76fdc2f4 | 80066 read | 257 | 174/212 | 5 | 2407/15095/154572800 | ad834eb0 |
| hunt clean-bootB | 76fdc2f4 | 80066 read | 257 | 174/212 | 5 | 2407/15095/154572800 | ad834eb0 |
| A1 a1-clean | 76fdc2f4 | 80066 read | 257 | 174/212 | **6** | 2407/15095/154572800 | 1f2fa267 |
| A2 a2-profile | 76fdc2f4 | 80066 read | 257 | 174/212 | **6** | 2407/15095/154572800 | 1f2fa267 |

**GRADE: PARTIAL.** Counters CONFIRMED identical in all six legs (helper traffic
byte-for-byte equal; 257/174-of-212 identical). "Text identical" is **UNPROVABLE**:
no response text is stored anywhere in these trees (only sha256 of the final reply).
The only seg-1 difference is the checkpoint count, 5 -> 6, which is the gen anchor.

Seg 2 (first PROVABLE divergence):

| era | seg2 | gen | accepted | helper reqs/rows/bytes |
|---|---|---|---|---|
| A (pristine champ, pristine prev, hunt A, hunt B) | 80340 = 80322 reused + **18** read | **188** | **120/172** | 1984/12250/125440000 |
| B (A1, A2) | 80341 = 80322 reused + **19** read | **198** | **128/174** | (n/a) |

## 3. G2 — "N checkpoints" field and the anchor->seam causation

**F2 (checkpoints is a phrase-count artifact): REFUTED at source.**
The field is a stored counter, not a string count: generate.cpp:23525-23528 prints
req_times.ckpts, i.e. checks.size(). On disk it varies per leg (5 in era A, 6 in
era B), consistent with a real quantity.

**Seam coupling (18-vs-19 read tracks GEN_ANCHOR): SUPPORTED on the sound set.**
Era A = 4/4 legs at 18 read / 188 gen / 120-of-172. Era B = 2/2 at 19 / 198 /
128-of-174. The only output-relevant delta between them is GEN_ANCHOR=1 (+MIN 16384),
see G4. My earlier "not era-locked" escalation rested on R2 slices and is withdrawn.

**Causation: HIGH, not sole cause (UNCONFIRMED STATIC).** generate.cpp:23132-23185
captures the anchor at 80322 (deepest 80061 + 261 tail tokens) and parks a 40 MiB
sidecar; the continuation then resumes at 80322+19 = 80341 instead of the natural
80322+18 = 80340, i.e. the anchor truncates the assistant tail by one token that the
next turn must re-decode. That explains the +1 read and the shifted generation
count without invoking any other knob. It is not proven to be the sole cause because
no leg isolates it at fixed fill.

## 4. G3 — the four closed claims, corrected

The explorer's count is a cold+warm conflation. Reference (audit_repeat.py,
rec_kind.py over repeatability-20261208/records):

| set | legs | distinct shas | mode |
|---|---|---|---|
| prefill ("cold") | 14 | **11** | 4/14 (3a34f959) |
| warm | 14 | 4 | **8/14** (3da8d039) |
| all records | 28 | 13 | 8/28 = 3da8d039, a WARM sha |

So "15 distinct / 28, mode 8/28" is **WRONG**: 8/28 is the warm leg sha, and the
records cannot even establish "same request" (R1).

ad834eb0 across engines: **CONFIRMED**. It appears on 0bdfbdf1 (14 legs,
ab-v0210/rpcprof/out/s1s3-ab-20261205/S1-A-pp80k-*, S3-B-pp80k.json), on 76fdc2f4
(pristine/hunt) and on 6e2b48f4 (pristine cmp-prev). A sha therefore is not a binary
fingerprint; it is a (binary, fill-topology, GEN_ANCHOR) function.

## 5. G4 — era-delta env consumers

| knob | era A | era B | consumer | output-relevant? |
|---|---|---|---|---|
| STRATA_GEN_ANCHOR | 0 | 1 (+MIN 16384) | generate.cpp:23132-23185 | **YES** |
| STRATA_RPC_PROFILE | 1 | absent | prefill.cpp:5573, 6654 (timing fills only) | no |
| STRATA_DBG_PROMPT_HELPER | 1 | absent | prefill.cpp:6777 (single debug print) | no |
| STRATA_SPEC_TRACE | '' | absent | generate.cpp:21500, guarded by tf[0] != '\0' -> '' == OFF | no |
| STRATA_PREFILL_HELPER_PIPE | 0 | absent | prefill.cpp:3526, default false -> 0 == absent | no |
| STRATA_COLD_FILL | 3 | 3 | fill policy | equal, but fill-mib differed (G1) |

Control already on disk: A1 vs A2 differ ONLY in STRATA_VERIFY_PROFILE and produce
the same sha 1f2fa267 (V4(ii)), so the observer layer provably does not move output.
**Ranking unchanged; GEN_ANCHOR is the only output-relevant knob in the delta.**

## 6. G5 — discriminator menu (PROPOSALS ONLY; measurement freeze active)

Cost basis: measured pristine leg wall 162.2 s and hunt 171.5 s, fill 11.6 s
(pristine log), so one boot + one 2-segment pp80k leg is ~5-6 min prod-down.

| option | varies | prediction | prod-down | value |
|---|---|---|---|---|
| P0 promote decision | nothing | n/a | 0 (no GPU) | decide the deployment gap (see 7) |
| D1 | era-A env + GEN_ANCHOR=1 at fill 7500 | 6 ckpt / 19 read / 198 gen / 1f2fa267 | ~6 min | isolates the ONE causal knob |
| D2 mirror | era-B env + GEN_ANCHOR=0 at fill 7500 | 5 / 18 / 188 / ad834eb0 | ~6 min | only needed if D1 diverges |
| D3 | same-boot n=3, --texts-dir | sha repeat + body hash | ~12 min | the only option that makes "same request" provable |

ab9_driver.py:343 does have --texts-dir (writes request/reply texts), so D3 is
executable and should be attached to D1 rather than run alone.

**Recommendation:** P0 as a decision (no GPU), then D1 + --texts-dir. D2 only as the
mirror. D3's n=3 is not needed until the body hash exists.

## 7. G6 — append-only supersede wording

Timestamp note: the master journal does NOT contain 16:4x or 17:0x entries
(headers jump 16:3x at :3498 to 17:1x at :3499), and 15:1x at :3404 is an unrelated
entry ("two review-surfaced pre-existing defects"). The supersede below is by
content, and the citation mismatch is itself flagged.

1. Replace "pass-1 text differs":
   "Seg-1 counters are identical in all six era legs (80066 read, 257 generated,
   174 of 212 accepted, helper 2407 reqs / 15095 rows / 154572800 bytes). No
   response text is stored, so pass-1 text identity is UNMEASURED; the first
   measured divergence is the seg-2 read count (18 vs 19)."

2. Replace "leading: timing-sensitive reduction under diagnostic env":
   "Leading cause is the helper fill epoch: fill-mib 7000 -> 3683 resident vs
   7500 -> 3934 (JOURNAL :3535). Observer/diagnostic env is not implicated:
   A1 vs A2 (only STRATA_VERIFY_PROFILE differs) give the same sha at +3.3% cost."

3. Replace "CLASS CHANGED (third signature)":
   "1f2fa267 is the deterministic GEN_ANCHOR=1 variant of ad834eb0, not a third
   class. The prod launcher exports STRATA_GEN_ANCHOR=1
   (launch-prod-anchorfix-k1-parkgain60k-ram2048-armed-20261209.sh:69-70), so
   prod's cold completion is 1f2fa267; 'byte-identical to ad834eb0' holds only
   against a GEN_ANCHOR=0 reference."

4. Replace the temp-0 gate usage and the "15/28" instability count:
   "Temp-0 equality is a function of fill topology: 3934 -> ad834eb0, 3683 ->
   3a34f959, reproducible within an epoch and across binaries. A temp-0 sha gate
   is valid only when fill-mib/residency is pinned and recorded beside the sha.
   The window's records store only the corpus hash, so they cannot declare any
   nondeterminism class; the counts are 14 prefill / 11 distinct and 14 warm / 4
   distinct (mode 3da8d039, 8/14), not 15/28."

## 8. Affected CLOSED claims restated

| claim | restatement |
|---|---|
| V4(i) era boundary | The boundary is the fill epoch (3934 vs 3683), not an env switch. |
| V3 remainder | Unchanged: verify 59.62 = 32.28 + 26.41 + 0.04 (+0.89 reconciliation); remainder is compute. |
| Promoted engine | Phase-B deployment gap stands: run/candidate-pin-20261209-anchorfix-k1/rpcw-hip/strata = 76fdc2f4, built 12-07 20:34, predates fix 94a15195ea (12-08 14:27:51). |

## 9. Still unknown / unconfirmed

- U1 Whether the repeat window's prefill legs were the same rendered body. The
  corpus hash cannot answer it; only --texts-dir can.
- U2 Why repeat boot #4 (cmp-prev-p10) ran 1 x 14.89 lending while its four
  siblings ran 2 x 29.78; the placement differs, so that leg is not comparable.
- U3 The anchor's exact +1-read mechanism is static reasoning at
  generate.cpp:23132-23185, not a measurement.
