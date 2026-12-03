# The gate-leg window result — B0/F1/F2, 2026-12-03

PROVENANCE: parent-authored. The prod-occupant report lane (llamacpp) could not compose it —
its read results never reached its own context (the same channel defect as the timing-table
attempt; the session refused to fabricate, which is correct). Every number below was read by
the parent from logs/gate-summary.txt, gate-progress.tsv and records/gate/<LEG>/<LEG>-tg120k.json.
Revised once to apply the oracle's review (oracle-review-gate-result-2026-12-03.md): the gate
verdict, the within-leg table, the cross-boot table and the per-leg numbers are unchanged; the
withdrawals and qualifications are marked as such.

## 1. Window identity

Six boots, six legs, all rc=0, 22:35-23:17, sequential, quiet box (no game, no concurrent
workload; per-leg samplers ran). Pin 28c31860 (castagna-ab-pin-20261203-fix1, per-leg
engine_sha256 from /proc after the requests), template 1367e0c0, greedy temp 0, tg120k
ctx 663838, engine :8009 (prod stopped for the window; restored + verified after: health 200,
engine 6e2b48f4, real completion ok). Engine stdout was captured into every elog; that closes the
stdout-plumbing question only. The captured lines are the serve handshake
(`INFO logit_bias=1 ... expert_slots=10703 expert_cache_mib=21018 ... engine=0.1.57`,
`READY 262144 stop keep`), i.e. the load-time slot budget, not per-round routing. **G5
(ROUTE_STATS routing evidence on the warm path) remains OPEN** and is unreachable on --serve
(section 7). Confounds: boot order is sequential (B0 -> F1 -> F2); the box was quiet; each leg
cleared its own cache.

## 2. The gate table (per leg; memory fields beside every rate)

| leg | arm | gen_tps | ttft_s | cold sha (req0) | rss MiB | min_avail MiB | swap MiB | vram card2/3/4/nvidia0 |
|---|---|---|---|---|---|---|---|---|
| B0-L1 | B0 (A1 default) | 32.5 | 251.2 | 0ea5d1a684a4997c | 36496 | 11466 | 7169 | 16086/15615/464/7145 |
| B0-L2 | B0 | 29.8 | 237.1 | 317b5816aab6d7c1 | 36529 | 11073 | 7125 | 16086/15615/464/7145 |
| F1-L1 | F1 (adapt-every 100000) | 32.2 | 254.1 | 2c7ecaacf8d9230d | 36600 | 9797 | 7119 | 16086/15615/464/7145 |
| F1-L2 | F1 | 34.6 | 242.8 | 8f725dce10c015c0 | 36538 | 9309 | 7115 | 16086/15615/464/7145 |
| F2-L1 | F2 (adapt-every 0) | 37.1 | 232.5 | d02d3f77a4d480a2 | 36541 | 11186 | 7112 | 16088/15616/464/7145 |
| F2-L2 | F2 | 35.2 | 239.9 | 2c7ecaacf8d9230d | 36543 | 8039 | 7285 | 16088/15616/464/7145 |

Source: gate-progress.tsv / gate-summary.txt. The cold sha column above is request 0, read from
each record's requests[0].response_sha256 — **the sha256 column in gate-summary.txt and
gate-progress.tsv is the record sha (request 1), although gate-summary's header calls it request 0**
(verified: B0-L1 shows dfbc3bf4 there, 0ea5d1a6 here). The gate's own sha clause is computed from
request 0, so this table is the authoritative one; the two primary artifacts need the column
relabelled or a req0 column added. VRAM is flat across all arms (2 MiB on card2, 1 MiB on card3);
the memory spread that does exist is given in section 5.

## 3. Within-leg equality (request 0 = cold, request 1 = warm; from the leg records)

| leg | req0 sha | req1 sha | verdict |
|---|---|---|---|
| B0-L1 | 0ea5d1a6 | dfbc3bf4 | DIFFERS (the known within-boot divergence) |
| B0-L2 | 317b5816 | ade371e2 | DIFFERS |
| F1-L1 | 2c7ecaac | 2c7ecaac | **EQUAL** |
| F1-L2 | 8f725dce | 8f725dce | **EQUAL** |
| F2-L1 | d02d3f77 | d02d3f77 | **EQUAL** |
| F2-L2 | 2c7ecaac | 2c7ecaac | **EQUAL** |

## 4. Within-arm cross-boot (cold shas, two legs each)

B0: 0ea5d1a6 vs 317b5816 — DIFFERS. F1: 2c7ecaac vs 8f725dce — DIFFERS. F2: d02d3f77 vs
2c7ecaac — DIFFERS. **No arm reproduces its cold sha across separate boots — including F2
(adapt-every 0).**

## 5. The gate verdict (the oracle's reading rule: gen_tps >= B0 + 2.0% AND sha == B0's)

| arm | mean gen_tps | delta vs B0 31.15 | sha clause | verdict |
|---|---|---|---|---|
| B0 | 31.15 | — | — | reference |
| F1 | 33.40 | **+7.22%** (bar +2.0%) | FAIL (no F1 leg equals any B0 leg) | **DOES NOT PASS** |
| F2 | 36.15 | +16.05% | FAIL by construction | the cost bound |

The sha clause decides this verdict on its own: no F1 leg equals any B0 leg. The speed clause
passed **as written** (+7.22% against a +2.0% bar) but is **not decidable at n=2 on this metric**,
and must not be quoted as a measured arm effect:

| evidence | value |
|---|---|
| noise floor on byte-identical work, one boot | 2c7ecaac / 844 tokens, DIV-A1-AD0: 31.1, 31.4, 32.2, 32.2, 32.9, 32.9, 33.1, 33.2 tok/s across 8 requests — **6.8%** spread |
| the same output across all boots | the same 8 plus F1-L1 32.2 and F2-L2 35.2 — **13.2%** |
| a second byte-identical output | 0ea5d1a6 / 526 tokens: 29.1, 30.9, 32.5, 32.5, 32.7, 33.0, 33.1 across seven boots — **13.7%** |
| within-arm spread, same config | B0's own two legs: 32.5 vs 29.8 — **8.67%** |
| Welch, two legs per arm | B0 -> F1 d = 2.25, se = 1.81, t = 1.25 (df 2), **95% CI of the difference [-17.7%, +32.2%] of B0** |
| one F1 leg against B0's upper leg | F1-L1 32.2 is **-0.92%** vs B0-L2's 32.5; a +2% bar taken from B0's upper leg (33.15) would fail it |

**Memory cost, with its spread** (per-leg records): max_rss 36496-36600 MiB (**104 MiB**),
max_swap_used 7112-7285 MiB (**173 MiB**), min_avail 8039-11466 MiB (**3.4 GiB**, page-cache
dependent and not arm-attributable). VRAM is the flat field (section 2). "No measurable memory
cost" therefore means "within the run-to-run spread", not "measured as zero".

**Structural point for the operator:** the +2.0% gate bar sits below this box's boot-to-boot noise
floor on byte-identical work (6.8-13.7%), so **the gate cannot be decided at n=2 with request-level
gen_tps**. Decide it with >=4-6 legs per arm, or move the metric to the per-window timing the
engine already prints (180-300 windows per leg: ms/window, tokens/window, swaps/window), which has
a real sample size. This is a property of the gate as written, not of this window.

## 6. The two findings

FINDING 1 — THE SEPARATION LANDED (within-boot axis). The arms separate swap activity from the
tier's static presence, and the separation is measured in the instrument, not inferred from flags:

| leg | adapt wait (ms/window) | swaps/window | cold == warm |
|---|---|---|---|
| B0-L1 | 0.11 | 10.6 | no |
| B0-L2 | 0.12 | 8.8 | no |
| F1-L1 | 0.00 | 0.0 | yes |
| F1-L2 | 0.00 | 0.0 | yes |
| F2-L1 | 0.00 | 0.0 | yes |
| F2-L2 | 0.00 | 0.0 | yes |

(First `strata decode timing` line of each of the six elogs.) Tier present but idle (F1) is
within-boot byte-identical exactly like tier absent (F2); tier present and firing (B0) diverges in
both legs. Four of four legs agree: **the swap events, not the tier's static presence, are the
within-boot carrier.** The wording is "state drift between the two sends", not "nondeterminism":
with the tier firing, the first request's swaps move the expert placement, so the second request
starts from a different state; F1/F2 are reproducible because nothing changes between their two
sends. The promotion consequence differs — any configuration that adapts during serving still
drifts, so the fix is "no adaptation during serving" or "make send 2 independent of send 1".

The within-boot instrument here is completion-sha equality of cold vs warm, a weaker test than the
DIV-A1 window's 21/21 first-logit identity; it is a valid proxy because that window showed the sha
tracks the logits, but it is a proxy.

WITHDRAWN from Finding 1 (oracle review E4): the speed decomposition "+7.22% is what the swap
machinery costs, the remaining +8.8% is the tier-off placement". It is refuted by the engine's own
window timing: the direct adapt cost is 0.11 ms of an 80-90 ms window (**0.14%**), adapt join is
0.00 in every leg, and B0's verify time (71.52) is *lower* than F1's (76.97). The visible correlate
is the draft stage (17.17 vs 8.70 ms/window), which is equally consistent with swap bandwidth
contention and with the different generated text; nothing here separates them. No component
attribution is supported.

FINDING 2 — THE CROSS-BOOT DRIFT DOES NOT REQUIRE THE ADAPT PATH. Every arm drifts across boots,
including F2, and F2 has `--adapt-every 0`, so no adapt round can fire. Cross-boot variation
therefore does not require adapt events. The boots produced: F1-L1 and F2-L2 = 2c7ecaac (the
DIV-A1-AD0 reply, 4/4 runs there), B0-L1 = 0ea5d1a6 (the castagna baseline), B0-L2 = 317b5816,
F1-L2 = 8f725dce, F2-L1 = d02d3f77. The "small attractor set" reading is descriptive at n=6, not a
measured property.

Qualifications (oracle review B1, B2, B4, B6):

- "A boot-level **branch**" is an interpretation, not a measurement: the data distinguish neither
  "fixed at load/fill" from "decided per prefill" from "set by decode order". That is exactly what
  the double-cold measurement decides (section 8).
- It is independent of adapt **events**, not of the tier's configuration: F2 is still the tier-off
  code path.
- **B0 fails the sha clause against itself** (0ea5d1a6 vs 317b5816). Cross-boot sha equality is
  therefore unsatisfiable on this pin by **any** arm, including the unmodified default — so "F1 does
  not pass" is not evidence about F1. The evidence is the within-boot axis (Finding 1) and the
  speed cost (section 5). The oracle's design predicted F1 = 0ea5d1a6 ("same initial placement");
  that prediction is refuted: the cold reply is a per-boot draw, not a function of the tier setting.
- Two boot-level candidates are unexcluded and both are visible in the records: the **helper**
  (3599 slots filled per boot; the helper log slice is empty in every record, hlog_start ==
  hlog_end == 1310) and the **page cache** (cached_start 5144-9419 MiB; min_avail 8039-11466).
  Either would produce the observed signature. They are candidates, not causes.

### Limits

| # | limit |
|---|---|
| M1 | n=2 legs per arm, and the within-arm spread (8.67% on B0) exceeds the claimed arm effect; no rate here is a precision estimate |
| M2 | gen_tps is request 0 only, and every arm generated different text (774-1371 chars, 512-844 tokens), so the arms never did the same work; a rate on different text is not a like-for-like comparison |
| M3 | boot order is sequential B0 -> F1 -> F2 and unrandomised; an order or page-cache effect is not excluded |
| M4 | the helper log slice is empty in all six records, so a helper-side per-boot source is unexcluded |
| M5 | page-cache state varied across the window (cached_start 5144-9419 MiB) |
| M6 | the gate's +2.0% bar is below the metric's noise floor on identical work, so the gate as written is undecidable at this n (section 5) |

## 7. Deviations from the oracle's design (both forced, recorded)

- SIX BOOTS, not one: --adapt-every is a boot argument (generate.cpp:4183), so the three arms
  cannot share a boot; the castagna one-boot-per-leg regime (own cleared cache) was reused, not
  invented. The oracle's design item 1 ("one boot window") was inconsistent with its own item 3
  (three arms, n=2 legs) and is corrected by this deviation. The consequence is that the arms are
  cross-boot, which is why the noise floor in section 5 governs the speed claim.
- ROUTE_STATS NOT SET: the summary block (generate.cpp:26053-26089) sits outside the serve block
  (12037-24544, which ends `return 0` at 24545) — on --serve it is unreachable; setting it would be
  a dead knob. **Consequence: G5 stays open.** The stdout tee delivers the serve path's own state lines
  (READY/INFO/RESUME/REUSED/SAVED/RESTORED/DCACHE), which no captured elog held before, but no
  routing evidence exists in this window and none can be produced on this pin through --serve.
  Section 1's earlier "G5 closed" reading is withdrawn by this note.

## 8. Next step (per the oracle's pre-registered design)

F1's sha failure triggers the SAME-BOOT DOUBLE COLD PREFILL separating measurement — the one still
unperformed (TESTPREFAULT was cross-boot; the noise report's erratum E1). Finding 2 does not answer
it: Finding 2 is about variation **between** boots; this measurement is about whether two cold
prefills **inside one boot** agree. The two outcomes remain distinct: if they differ, the source
acts per prefill (a prefill-path race, removable at runtime); if they agree, the source is fixed
before any request (load, fill, page cache, helper) and no serving-side knob removes it.

Requirements (oracle review D1-D4):

1. **Name the bypass.** With the conversation cache on, the second identical send is the 5-token
   warm read (verified in all six elogs). Use `--prompt-cache 0` or `--conversation-cache-slots 0`
   (generate.cpp:4199, 4646-4648) so both sends are "0 reused + 119919 read"; record it as a config
   difference from the measured arms.
2. **Compare both halves.** Prefill counters (STRATA_PREFILL_TIMING=1, already on) **and** the
   completion sha. The DIV window localized the cold send's first difference at round 3, not token
   1, so a prefill-identical / completion-divergent outcome is only visible if the sha is compared.
3. **Host it in a static-placement boot** — F1 (adapt-every 100000) or F2, never B0: the first
   send's swaps in B0 would move the placement before the second send and confound prefill
   determinism with state drift.
4. **Capture the helper log.** hlog_start == hlog_end in every record, so the helper branch cannot
   be excluded; record its fill line and slice for the double-cold boot.

Cost: one boot (~5 min) with the existing two-request leg — the bypass turns both requests into
cold prefills, so it is one boot, not "one extra cold send".

Until then: F1 does not pass (and no arm could, given B0's own cross-boot sha failure), F2 prices
the full tier-off at +16.05% by point estimate, and NO arm is cross-boot reproducible on this pin.

STATUS: oracle changes applied per oracle-review-gate-result-2026-12-03.md; open items G5 (routing
evidence unreachable on --serve) + the operator decision (double-cold scope, gate redesign at
n>=4-6 or per-window timing).
