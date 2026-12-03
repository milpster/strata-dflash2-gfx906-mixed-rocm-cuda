# Oracle adjudication - the three-binary claim, A4-r1, and the two-boot verdict

Adjudicates leg-boot-identity-2026-12-03.md against the 14 castagna records, the per-leg elogs,
the harness identity files and the arm configs. Documents only: no GPU, no boot, nothing on :8009.
I read the raw artifacts, re-derived every leg's binary from three independent sources, and
diffed the 14 command lines.

**Headline: the three-binary finding is VOID. All 14 measured legs ran one binary, fix1
28c31860...079db4, one flag set, 14 separate boots. The identity file tabulated the FIRST
"engine started" line in each append-only leg log, and those lines are rehearsal boots that
served no request (its own extraction command, leg-boot-identity:7, is `grep -m1`).**

## Verdicts in one table

| # | question | verdict |
|---|---|---|
| Q1 | does the three-binary span damage a standing claim? | **NO DAMAGE - the span does not exist.** 2x2, clean set and drift rows are all same-binary; no document needs a weakened claim, three need the correction |
| Q2 | must A4-r1 be quarantined? | **NO - interpretable.** It ran fix1 with the same arm env as A4-r2 (both live: GRID_STRIDE=1, GY=8); the pair is one experiment with two outcomes (10 keys vs 0) |
| Q3 | does any of this change the two-boot verdict? | **NO - unaffected and confirmed** on 8 records + 2 identity files, all fix1 |
| Q4 | corrections / re-measurement | **3 documents corrected, 2 one-line additions, 0 re-measurement, 1 harness fix**; the same-boot double cold stays the only open measurement |

## 1. Evidence: one binary, fourteen boots

| source | what it says | where |
|---|---|---|
| the record, written by the driver from **/proc/pid/exe after the requests** | 14/14 legs: engine_sha256 28c318602f3461a5...079db4, engine_exe run/castagna-ab-pin-20261203-fix1/rpcw-hip/strata, engine_identity_reason **null** (verified, not a fallback) | records/<LEG>/<LEG>-tg120k.json; ab9_driver.py:194-220 |
| the harness identity files (want-sha asserted) | A4-r1 05:15:38 MATCHES 28c31860; DIV-A1-LG 20:45:02 and DIV-A1-AD0 20:55:58 MATCH the same | logs/A4-r1-identity.txt, logs/DIV-A1-*-identity.txt |
| the log itself, **last** start before the measured window | fix1 in 14/14 legs (table below) | logs/<LEG>-engine.log |

| leg | starts in log | last start before req0 window | boot | req0 window |
|---|---|---|---|---|
| A0-r1 | 4 | fix1 | 04:48:52 | [53495:73379] |
| A0-r2 | 1 | fix1 | 05:33:23 | [12111:31996] |
| A1-r1 | 4 | fix1 | 04:55:16 | [53555:73514] |
| A1-r2 | 1 | fix1 | 05:39:48 | [12111:32065] |
| A2-r1 | 4 | fix1 | 05:01:29 | [53551:73510] |
| A2-r2 | 1 | fix1 | 05:46:14 | [12111:32068] |
| A3-r1 | 4 | fix1 | 05:08:00 | [42864:62818] |
| A3-r2 | 1 | fix1 | 05:52:37 | [12111:32071] |
| A4-r1 | 2 | fix1 | 05:14:21 | [14204:33988] |
| A4-r2 | 1 | fix1 | 05:59:03 | [12111:31903] |
| A5-r1 | 1 | fix1 | 05:20:45 | [12111:33295] |
| A5-r2 | 1 | fix1 | 06:05:22 | [12111:31904] |
| A6-r1 | 1 | fix1 | 05:27:03 | [12111:31821] |
| A6-r2 | 1 | fix1 | 06:11:43 | [12111:36799] |

The boots are **one sequential batch**, 6:13-6:31 apart (04:48:52 -> 06:11:43), all r1 before all
r2. There is no "r1 batch 02:23-03:07" and no "A5-r1 05:20 / A6-r1 05:27" exception.

**What the prior boots are.** The A0-A3 r1 logs carry three earlier starts (original 02:23-02:32,
original again ~13 min later, wt 02:59-03:05); A4-r1 carries one (wt 03:07:20, at byte 323).
They are rehearsal boots: **0 prompt lines appear before any measured window in all 14 legs**, so
none of them served a request. The three prior boots in the A0-A3 logs each loaded the weights;
A4-r1's single prior boot died before the weight load. The r2 legs, A5-r1 and A6-r1 have no prior
boot in their logs.

**Flag sets: one, not two.** After normalising `--conversation-cache-dir <CACHE>`, the 14 start
lines are byte-identical in flags. The "two flag sets, one per binary generation" claim
(leg-boot-identity:40) is wrong for the same reason as the binary claim.

**Reproduction (three commands, no GPU):**

```
tr -d '\0' < logs/A4-r1-engine.log | grep 'engine started'      # two lines: wt 03:07:20, fix1 05:14:21
python3 -c 'import json;print(json.load(open("records/A4-r1/A4-tg120k.json"))["engine_sha256"])'
# 28c318602f3461a5... = fix1; the req0 window [14204:33988] starts after the 05:14:21 boot (byte 2416)
```

The mechanism is visible in the file under review: its extraction is `grep -m1 'engine started'`
(leg-boot-identity:7), which returns offset 323 - the rehearsal boot - in every r1 log. Five rows
(A0-r1, A1-r1, A2-r1, A3-r1, A4-r1) are wrong; nine are right.

## 2. Q1 - no standing claim is damaged, because the span does not exist

**(a) the 2x2 counter/reply correlation (16/17): unaffected.** All 16 cold comparisons are
same-binary, cross-arm, cross-boot, exactly as they were described before the identity file
existed. No cell moves, including boot 2's exception at the tier boundary.

**(b) the clean set: the "cross-binary counter equality strengthens the reading" argument is
void**, because the dataset contains no cross-binary comparison at all. What replaces it is
stronger, and it was already on disk - the **within-arm pairs** (same binary, same env, same
flags, same prompt, different boot):

| arm | env delta vs A0 | r1 keys | r2 keys | req0 sha r1 / r2 |
|---|---|---|---|---|
| A0 | none | 0 | 0 | 0ea5d1a6 / 0ea5d1a6 |
| A1 | LPR=1 | 0 | 7 | 0ea5d1a6 / 02beed93 |
| A2 | RG=4 | 4 | 11 | ae02a187 / 1f4397ea |
| A3 | GRID_STRIDE=1 | 7 | 6 | 4ed076ab / 6376292c |
| A4 | GRID_STRIDE=1, GY=8 | 10 | 0 | 8825cd0a / 0ea5d1a6 |
| A5 | LPR=1, RG=4, GS=1, GY=8 | 12 | 0 | 563d06ff / 0ea5d1a6 |
| A6 | SWIGLU_FUSED=1 | 4 | 4 | 59634061 / 8fc01e49 |

Four arms give both outcomes on identical inputs (A1 clean->dirty, A4 and A5 dirty->clean), A0 is
clean twice, and A6's two 4-key rows are **different key sets** (r2 adds gpu1 c4). That is the
sentence the record should carry: *the prefill counters are decided per boot, not per arm and not
per binary.* It is a same-binary statement and needs no second binary to stand.

**(c) the cross-leg drift rows: "drift on both binaries" is unsupported.** A2-r1 ran fix1 and
drifts. The correct statement is: drift on one binary, 14 boots, 7 arm configs.

**Consequence for the 2x2's 16 comparisons:** they are 16 cold prefills from 14 boots of one
binary plus the two DIV-A1 boots, and they remain comparable. Nothing is re-run.

## 3. Q2 - A4-r1 is interpretable, not quarantined

| check | result |
|---|---|
| binary | fix1 28c31860 (record, identity file at 05:15:38, last start 05:14:21) |
| arm env | configs/A4.json adds **STRATA_NATIVE_MOE_GRID_STRIDE=1** and **STRATA_NATIVE_MOE_GY=8**; logs/A4-r1-knob-environ.txt shows both PRESENT in /proc/1169411/environ |
| liveness on fix1 | logs/A4-r1-knob.txt (engine's own after-leg print): `lpr=2 rg=8 grid_stride=1 gy=8`; `strings` finds both names in the fix1 binary |
| A4-r2 | identical config and env, 0 keys, req0 0ea5d1a6 - the clean replicate |
| contamination | none: the 03:07 wt boot in the same log served no request (0 prompt lines before the window) |

So A4-r1 and A4-r2 are **the same experiment with two outcomes**. No quarantine, and no arm
effect may be claimed from the pair either.

The parent's wt hypothesis was **directionally right but moot**: the wt binary really does lack
both A4 env reads (`strings`: STRATA_NATIVE_MOE_GRID_STRIDE 0, STRATA_NATIVE_MOE_GY 0, while
fix1 has 1 and 1), so a wt boot would indeed have made the A4 knobs dead and the pair two
experiments. It just did not happen. **Side finding (pin provenance):** the wt pin's README says
`source: helper-ipc-diet @ 321023f602`, and that commit contains both reads
(include/strata/kernels/iq_kernels.hpp, src/kernels/cuda/iq_kernels.cu), so the wt binary was not
compiled from the source its README names. Do not reuse that pin without re-deriving its
provenance from the binary.

**What the v2 A4-r1 row can still claim:** same-binary, same-config run-to-run prefill divergence,
10 of 16 keys, first at gpu0 c3, including the maxr change at gpu0 c6 (4907544 -> 4907520). It may
not be cited as "the A4 arm drifts", and it is the **third**-largest count, not the second
(A5-r1 12, A2-r2 11, A4-r1 10).

## 4. Q3 - the two-boot verdict is unchanged

| check | result |
|---|---|
| identity files | DIV-A1-LG 20:45:02 and DIV-A1-AD0 20:55:58: fix1, want-sha MATCH, helper sha 2204741d in both |
| records | 8/8 under records/DIV-A1-LG/run1-4 and records/DIV-A1-AD0/run1-4: engine_sha256 28c31860, exe ...fix1..., reason null |
| verdict | 0/21 -> 21/21 with `--adapt-every 0`: one pin, one template, one protocol. No change |

The correction changes only the *reason* it is unaffected: the 14 legs are on the same binary as
the two-boot window, not on a different one. The PASS is not more or less strong; it is the same
PASS with one fewer confound to name.

## 5. Q4 - what the record needs

| # | document | correction | priority |
|---|---|---|---|
| 1 | leg-boot-identity-2026-12-03.md | **withdraw the finding**: one binary (fix1), one flag set, 14 boots 04:48:52-06:11:43; the earlier starts are rehearsal boots; delete the A4-r1 quarantine item and the "spans both binaries" implications (s1-4, lines 35-54) | must |
| 2 | leg-decode-timing-2026-12-03.md:6 | revert "THREE binaries" to one binary (28c31860); the timing figures are untouched | must |
| 3 | JOURNAL-2026-12-03-withinboot-window-setup.md:512-540 | the appended section is wrong; replace with this correction. Its own header (line 9) already said fix1 for the 14 window legs | must |
| 4 | knob-existence-finding-2026-12-03.md | fact 1 stands and is now stronger; add that both dead TOPK keys sit in **every** arm config (A0-A6), not only A1's, so no arm is distinguished by them - the arm deltas are the five live native-MoE keys + SWIGLU_FUSED | should |
| 5 | leg-prefill-counter-table-v2-2026-12-03.md | add one provenance line: all 14 legs engine_sha256 28c31860 (record field). No row, cell or count changes | should |
| 6 | window-result-twoboot / oracle-signoff | **no change** - "same pin" is right | - |

**Re-measurement: not warranted for the binary question.** Nothing was measured on another binary,
so there is nothing to re-run; the record's own engine_sha256 already answers it at zero cost.
Two things are worth doing instead:

1. **Harness fix (not a measurement):** never append a boot to an existing leg log. Use a
   per-boot log name, or truncate at boot. Four boots in one file is what made `grep -m1` wrong,
   and the same failure mode will recur on the next window.
2. **The gate window (B0 / F1 `--adapt-every 100000` / F2 0) is unchanged** and remains
   comparable to A1-r1/A1-r2: same binary, same arm env, same template. Optional and cheap: add
   **one same-boot second cold prefill** to F1's boot (~4 min) - it is the only measurement still
   open (TESTPREFAULT was cross-boot), and F1's boot is the natural host. The earlier rule (run it
   only if F1 fails the baseline sha) is still sound if the operator prefers it.

## 6. Missing limits

| # | limit |
|---|---|
| L1 | all 14 legs are **one binary, 14 boots**; no claim in this directory can be about binary differences, including the withdrawn "clean set spans binaries" reading |
| L2 | the leg logs are append targets holding 1-4 boots; identity must come from the record's engine_sha256 or the last start before the window, never from `grep -m1` |
| L3 | the record's engine_sha256 is the image mapped at the end of the leg (ab9_driver engine_identity), so it says which binary produced the leg, not what sits at the pin path now |
| L4 | boot-history asymmetry: the A0-A3 r1 legs each had three prior weight loads, A4-r1 had none, the r2 legs and A5/A6-r1 had no prior boot. Named, but it does not separate clean from dirty (A1-r2 is dirty with a cold history; A4-r2/A5-r2 are clean with one) |
| L5 | the wt pin's README source line is wrong (binary lacks two reads the named commit contains); no measured leg used it |
| L6 | the arm set differs only by env, never by command line: A0 none, A1 LPR=1, A2 RG=4, A3 GS=1, A4 GS=1+GY=8, A5 all four, A6 SWIGLU_FUSED=1. Every arm also carries the two dead TOPK keys |
| L7 | the maxr change (4907544 -> 4907520 at gpu0 c6) appears in A3-r1, A4-r1 and A5-r1 but not in their r2 partners; whether it is a separate signature needs the same-boot double cold, not more boots |
| L8 | the rehearsal boots are not a cross-binary measurement: they served no request, so no cross-binary counter or reply comparison exists anywhere in the record |

## 7. Verdict

| question | verdict |
|---|---|
| Q1 | **NO DAMAGE - finding void.** One binary; the 2x2 and clean set are unaffected, and the within-arm pairs give the same-binary evidence the withdrawn cross-binary reading was trying to supply |
| Q2 | **INTERPRETABLE, NOT QUARANTINED.** A4-r1 = fix1 + A4's live env; the pair is one experiment with two outcomes |
| Q3 | **UNAFFECTED and confirmed** on 8 DIV-A1 records + 2 identity files |
| Q4 | **3 corrections + 2 additions, no re-measurement, 1 harness fix**; the same-boot double cold remains the only open measurement |

**Required changes:** (1) rewrite leg-boot-identity-2026-12-03.md; (2) revert the "THREE binaries"
line in leg-decode-timing-2026-12-03.md:6; (3) correct JOURNAL-2026-12-03-withinboot-window-setup.md:512-540;
(4) add the "all arms carry the dead TOPK keys" note to knob-existence-finding; (5) add the
engine_sha256 provenance line to the v2 counter table; (6) stop appending boots into leg logs
before the gate window. No leg needs re-running for this, and the B0/F1/F2 design stands.
