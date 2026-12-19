# Oracle review - the gate-leg window result (B0 / F1 / F2)

Reviews gate-result-2026-12-03.md (93 lines) against the design in
oracle-review-window-result-2026-12-03.md s5 + s8, and against the primary artifacts:
logs/gate-summary.txt, gate-progress.tsv, records/gate/<LEG>/*.json, the six elogs, and the
DIV-A1-AD0 / castagna records used as controls. Documents only: no GPU, no boot, nothing on :8009.
I re-ran gate_leg_metrics.py over the six records (it reproduces gate-progress.tsv exactly) and
re-derived the noise floor from byte-identical outputs already on disk.

**Verdict: APPROVE-WITH-CHANGES.** The gate verdict is right, and both findings contain a real
result: the within-boot separation landed (F1 and F2 clean, B0 dirty) and the cross-boot drift is
demonstrably not adapt-dependent. Two claims must be withdrawn: the speed clause is **not
decidable** at n=2 on this metric (the noise floor on byte-identical work is 6.8-13.7%, larger
than the +7.22% it is asked to resolve), and **G5 is not closed** (no route stats exist; the
report contradicts its own deviation note). The mechanism attribution (+7.22% swaps / +8.8%
placement) is not supported by the engine's own window decomposition.

## 1. What I verified

| check | result |
|---|---|
| six legs, one binary | 6/6 records: engine_sha256 28c31860...079db4, exe .../castagna-ab-pin-20261203-fix1/rpcw-hip/strata, engine_identity_reason **null** |
| within-leg equality (report :36-41) | **6/6 as tabled**: B0 req0!=req1 (0ea5d1a6/dfbc3bf4, 317b5816/ade371e2); F1-L1, F1-L2, F2-L1, F2-L2 req0==req1 |
| cross-boot (report :45-47) | B0 0ea5d1a6 vs 317b5816; F1 2c7ecaac vs 8f725dce; F2 d02d3f77 vs 2c7ecaac. All three arms drift |
| gen_tps reproducibility | gate_leg_metrics.py re-run on the six records reproduces the tsv exactly (32.5, 29.8, 32.2, 34.6, 37.1, 35.2) |
| 2c7ecaac = DIV-A1-AD0 | verified: **4/4 runs, 8/8 requests** in records/DIV-A1-AD0 = 2c7ecaac, all 844 generated tokens |
| 0ea5d1a6 = A1-r1 baseline | verified; also A0-r1, A0-r2, A4-r2, A5-r2 in the castagna window |
| ROUTE_STATS deviation | **correct**: the serve block ends `return 0` (generate.cpp:24545); the summary at 26053-26089 is unreachable under --serve |
| arm premise (F1 fires no swap) | **measured, not assumed**: B0 req0 decode line "adapt wait 0.11 ... 10.6 swaps/window"; F1/F2 "adapt wait 0.00 ... 0.0 swaps/window" (six elogs) |
| helper evidence | **none**: hlog_start == hlog_end == 1310 in all six records - the helper's fill is not in any record |

## 2. (a) Finding 1 - the separation is sound, the speed attribution is not

**The separation itself is sound and now measured.** My open question was "swap vs tier-off
placement". The arms separate it cleanly:

| leg | adapt wait | swaps/window | CPU experts | draft ms/window | cold==warm |
|---|---|---|---|---|---|
| B0-L1 | 0.11 | 10.6 | 0.87 | 17.17 | no |
| B0-L2 | 0.12 | 8.8 | 0.76 | 15.28 | no |
| F1-L1 | 0.00 | 0.0 | 1.97 | 8.70 | yes |
| F1-L2 | 0.00 | 0.0 | 1.67 | 8.70 | yes |
| F2-L1 | 0.00 | 0.0 | 2.75 | 8.70 | yes |
| F2-L2 | 0.00 | 0.0 | 1.97 | 8.63 | yes |

Tier present but idle (F1) is clean exactly like tier absent (F2); tier present and firing (B0) is
dirty in both legs. Four of four legs agree with the carrier statement, and the mechanism is
visible in the instrument rather than inferred from flags: 0.0 vs 8.8-10.6 swap rounds per window.

Two qualifications the report should carry:

| # | qualification |
|---|---|
| Q1 | the words "the within-boot **nondeterminism** is GONE" prejudge the mechanism. With the tier firing, the first request's swaps change the expert placement, so the second request starts from a different state - that is **state drift**, not necessarily per-window nondeterminism. F1/F2 are reproducible because nothing changes between the two sends. The distinction matters for promotion: any arm that adapts during serving still drifts, so the fix is "no adaptation" or "make send 2 independent of send 1", not "remove a noise source" |
| Q2 | the within-boot test here is completion-sha equality of cold vs warm, a weaker instrument than the DIV-A1 21/21 first-logit identity. It is a valid proxy (the DIV window showed the sha tracks the logits), but say so |

**The speed attribution is not justified, and the report's own inputs refute it.**

| # | evidence | consequence |
|---|---|---|
| S1 | **noise floor on byte-identical work.** 2c7ecaac / 844 tokens: DIV-A1-AD0 measured 31.1, 31.4, 32.2, 32.2, 32.9, 32.9, 33.1, 33.2 **within one boot** (8 requests), plus F1-L1 32.2 and F2-L2 35.2. Within-boot spread **6.8%**, overall 13.2%. 0ea5d1a6 / 526 tokens: 29.1, 30.9, 32.5, 32.5, 32.7, 33.0, 33.1 across seven boots = **13.7%** | the +7.22% is at the bottom of the metric's own noise band; n=2 per arm cannot resolve it |
| S2 | Welch on the two legs/arm: d = 2.25, se = 1.81, t = 1.25 (df 2), **95% CI of the difference [-17.7%, +32.2%] of B0** | the +2.0% bar sits inside the interval; "PASS" is a point estimate, not a measurement |
| S3 | B0's own two legs differ by **8.67%** (32.5 vs 29.8, same config); F1-L1 (32.2) is **-0.92%** against B0's upper leg and below a +2% bar taken from it (33.15) | the arm effect is smaller than the within-arm spread |
| S4 | the engine's decomposition puts the **direct** adapt cost at 0.11 ms of an 80-90 ms window (**0.14%**) with adapt join 0.00, and B0's verify (71.52) is *lower* than F1's (76.97) | "what the swap machinery itself costs" is not 7.22% as measured; the visible correlate is the draft stage (17.17 vs 8.70 ms/window), which is equally consistent with swap bandwidth contention and with the different generated text - no artifact here separates them |
| S5 | every arm produced a **different completion** (774-1371 chars, 512-844 tokens), so the arms did not do the same work; tps is a rate on different text | the speed clause is only meaningful when the sha clause passes - the two clauses are not independent |

**So:** keep Finding 1's carrier statement, drop "nondeterminism" (Q1), and replace the speed
paragraph (:57-58) and the parenthetical (:67-68) with: *the tier-enabled configuration is slower
by a point estimate of +7.22% (F1) and +16.05% (F2), which is inside the metric's noise floor on
identical work; the direct adapt cost is 0.14% of the window; no component attribution is
supported.*

**Structural consequence for the operator's gate:** a +2.0% bar on request-level gen_tps is below
this box's noise floor (6.8-13.7% on identical output). The gate cannot be decided at n=2 with
this metric. Either raise n to >=4-6 legs/arm, or use the per-window timing the engine already
prints (180-300 windows/leg, ms/window and tokens/window) so the estimate has a real sample size.
This is not a defect of this report; it is a defect of the gate as written, and it should be
fixed before any promotion decision rests on it.

## 3. (b) Finding 2 - core sound, "branch" overstated, and one consequence is missing

**Sound:** F2 has `--adapt-every 0`, so no adapt round can fire, yet its two boots produced
d02d3f77 and 2c7ecaac. Cross-boot variation therefore does **not require** the adapt path. That is
a clean, useful result and it is the right answer to "is the cross-boot drift the adapt mechanism
acting at prefill?" - no, or at least not only.

| # | correction |
|---|---|
| B1 | "a boot-level **branch**" (:71-72) is an interpretation. The data distinguish neither "fixed at load/fill" from "per-prefill race" from "decode-order"; that is exactly what the double-cold must decide. Say "a per-boot source that does not require the adapt path" and reserve "branch" until the measurement |
| B2 | "**independent of the adapt path**" is right for adapt *events*; F2 is still the tier-off code path, so it is not independent of the tier's configuration. Say "independent of adapt events" |
| B3 | the attractor language (:72-75) is descriptive at n=6 and should be labelled so. Verified: 2c7ecaac is the DIV-A1-AD0 reply (4/4 runs), 0ea5d1a6 the castagna baseline; the other three are new |
| B4 | **missing consequence:** the reference arm fails the sha clause against itself (B0-L1 0ea5d1a6 vs B0-L2 317b5816). A cross-boot sha equality test is therefore **unsatisfiable on this pin by any arm, including the unmodified default**. "F1 does not pass" must not be read as evidence about F1; the gate cannot certify any fix. State this at :54 and :88 |
| B5 | my design's F1 prediction was wrong and the report should say so plainly: I predicted F1 = 0ea5d1a6 "same initial placement" (oracle-review-window-result s5/s8 item 6). F1 produced 2c7ecaac and 8f725dce. The cold reply is not a function of the tier setting or the initial placement; it is a per-boot draw. That refutes the premise behind the sha clause, not just the prediction |
| B6 | two unexcluded boot-level candidates, both visible in the records: the **helper** (fill 3599 slots per boot; hlog slice empty in every record) and the **page cache** (cached_start 5144-9419 MiB, min_avail 8039-11466). A helper-side or read-order effect would produce exactly the observed signature. Name them as candidates, not as causes |

## 4. (c) The two deviations - both accepted

| # | deviation | verdict |
|---|---|---|
| C1 | six boots, not one | **accepted; my design was wrong here.** "--adapt-every is a boot argument" is correct (generate.cpp:4183), and three arms x n=2 legs forces six boots. My s8 item 1 ("one boot window") was internally inconsistent with item 3 (three arms, n=2). The consequence is that the arms are cross-boot, which is precisely why the noise floor in s2 applies to the speed claim |
| C2 | ROUTE_STATS not set | **accepted as correct**: the serve block returns at generate.cpp:24545, so the summary at 26053-26089 never runs under --serve; the deviation's reasoning is right |

But C2's consequence is mis-stated at :14. **G5 is not closed.** G5 was "routing on the warm path:
ROUTE_STATS lines for two identical warm sends" (oracle-redesign-window-knob s4; window-result-twoboot
:150-166, L4). No ROUTE_STATS output exists in this window either. The READY/INFO lines are the
serve handshake - `INFO logit_bias=... expert_slots=10703 expert_cache_mib=21018 ... engine=0.1.57`
and `READY 262144 stop keep` - i.e. the load-time slot budget, not per-round routing. The stdout
tee closes the *plumbing* question (serve-path stdout is now captured) and nothing else. :14
contradicts :81-84 in the same document.

## 5. (d) The double-cold measurement - still the right question, but the design needs four fixes

Finding 2 does **not** answer it. Finding 2 is about variation *between* boots; the double-cold is
about whether two cold prefills *inside one boot* agree. The two outcomes it separates remain
distinct and both live:

| outcome | meaning |
|---|---|
| two cold prefills differ (counters and/or completion) | the source acts per prefill - a race in the prefill path, and a runtime fix could in principle remove it |
| two cold prefills agree | the source is fixed before any request (load, fill, page cache, helper) - the fix is in the load path, and no serving-side knob can remove it |

The report's §8 framing is right, but four things must be specified or the measurement cannot run:

| # | requirement |
|---|---|
| D1 | **name the bypass.** With the conversation cache on, the second identical send is the 5-token warm read (verified in all six elogs). The available bypass is `--prompt-cache 0` or `--conversation-cache-slots 0` (generate.cpp:4199, 4646-4648), which makes both sends "0 reused + 119919 read". Name it and record it as a config difference from the measured arms |
| D2 | **measure both halves.** Compare the prefill counters (STRATA_PREFILL_TIMING=1, already on) **and** the completion sha (first-logits optional). The DIV window localized the cold send's first difference at round 3, not token 1, so a prefill-identical / completion-divergent outcome is only visible if the sha is compared |
| D3 | **host it in a static-placement boot.** F1 (adapt-every 100000) qualifies - no swaps fire - and F2 is cleaner still. Do **not** host it in B0: the first send's swaps would move the placement before the second send and confound prefill determinism with state drift |
| D4 | **capture the helper.** hlog_start == hlog_end in every record, so the helper branch cannot be excluded. Record the helper log slice and its fill line for the double-cold boot |

Cost: one boot (~5 min) with the existing two-request leg, not "one extra cold send" - the bypass
turns both requests of a leg into cold prefills.

## 6. (e) Overreach and missing limits, with line refs

| # | line | problem | correction |
|---|---|---|---|
| E1 | :14 | "G5 closed" | **false**: no route stats; READY/INFO is the handshake. G5 stays open (s4, C2 above) |
| E2 | :54 | "speed clause PASS (+7.22%)" | a 2-leg point estimate inside a 6.8-13.7% noise floor and a [-17.7%, +32.2%] CI; one F1 leg is -0.92% vs B0's upper leg. State the spread and call the clause undecidable |
| E3 | :57-58 | "COSTS speed ... Memory cost: none measurable" | the direction is right; "none measurable" needs the spread: rss 36496-36600 (104 MiB), swap 7112-7285 (173 MiB), min_avail 8039-11466 (3.4 GiB). Say "within the run-to-run spread" |
| E4 | :67-68 | "+7.22% is what the swap machinery itself costs, and the remaining +8.8% the tier-off placement" | not supported: direct adapt cost 0.11 ms/window (0.14%), adapt join 0.00, B0's verify lower than F1's; the draft stage differs by 8.5 ms/window but is confounded with content. Withdraw the decomposition |
| E5 | :68 | "+8.8%" | basis ambiguity: F2 is +8.23% relative to F1, or +8.83% as an additive share of B0 (7.22+8.83=16.05). State which |
| E6 | :70-72 | "boot-level branch ... NOT the adapt mechanism acting at prefill" | B1/B2: "a per-boot source not requiring adapt events"; "acting at prefill" is untested here |
| E7 | :88-93 | "F1's sha failure triggers ..." | add B4: the sha clause is unsatisfiable cross-boot (B0 vs itself), so the failure is not evidence about F1; and add D1-D4 |
| E8 | :29-30 | "the arms cost no extra memory" | true for rss/vram (2 MiB on card2, 1 MiB on card3); min_avail is not arm-attributable. Already said for min_avail; extend to swap |

**Primary artifacts that also need repair** (the report cites them as sources):

| # | artifact | defect |
|---|---|---|
| P1 | logs/gate-summary.txt:2 vs :4-9 | the header says "request 0 = the leg's cold prefill, the comparable request" but the sha256 column is the **record sha (req1)**: B0-L1 shows dfbc3bf4 where the report's table correctly shows 0ea5d1a6. A reader checking the summary against the report sees a contradiction. Add a req0 column or relabel |
| P2 | gate-progress.tsv | same: the sha256 column is req1. The gate's own sha clause uses req0 (gate_summarize.py base_shas), so the two artifacts disagree |
| P3 | gate-summary.txt:12-14 | "DIFFERS (0ea5d1a684a4 == 317b5816aab6)" uses `==` as a separator inside a DIFFERS line |
| P4 | gate-summary.txt:21, :24 | :21 repeats "speed clause PASS"; :24 says "the swap/placement separation is unresolved", contradicting the report's Finding 1. The summary is stale relative to the report |

**Missing limits:** (M1) n=2 legs/arm and the within-arm spread (8.67% on B0) exceeds the claimed
effect; (M2) gen_tps is request-0 only, and every arm generated different text, so no same-work
comparison exists; (M3) boot order B0 -> F1 -> F2 is sequential and unrandomised; (M4) the helper
log slice is empty in all six records, so a helper-side per-boot source is unexcluded; (M5) page
cache state varied (cached_start 5144-9419 MiB); (M6) the gate's +2.0% bar is below the metric's
noise floor, so the gate as written is undecidable at this n.

## 7. Required changes

1. Withdraw :14 "G5 closed"; state that G5 remains open and that the stdout tee closes only the
   plumbing question.
2. Rewrite :54-58 and :67-68: keep the direction, report the spread (B0 8.67%, same-output
   6.8-13.7%, CI [-17.7%, +32.2%]), and delete the "+7.22% swap machinery / +8.8% placement"
   decomposition. Declare the speed clause undecidable at n=2 on this metric.
3. Add to :54 and :88 that the sha clause is unsatisfiable cross-boot (B0 fails against itself),
   so "F1 does not pass" is not evidence about F1; the within-boot axis is the evidence.
4. Record the measured carrier evidence in Finding 1 (adapt wait 0.11 vs 0.00; 8.8-10.6 vs 0.0
   swaps/window) and replace "nondeterminism" with "state drift between the two sends" (Q1).
5. Reword Finding 2 (B1, B2): "a per-boot source that does not require adapt events"; label the
   attractor set descriptive at n=6; name the helper and page-cache candidates as unexcluded (B6).
6. Add the four double-cold requirements (D1-D4), including the bypass flag, and correct the cost
   line (one boot, two cold prefills, not one extra send).
7. Add M1-M6, and repair the primary artifacts P1-P4 (req0 column or relabel; the `==` separator;
   the stale note at gate-summary:24).
8. State that my s8 item 1 ("one boot window") was wrong and that the six-boot deviation is the
   correct reading of my own design.

## 8. Verdict

**APPROVE-WITH-CHANGES.** The gate verdict stands (F1 does not pass; F2 is the cost bound), the
within-leg and cross-boot tables are exact, and both findings carry a real result: the within-boot
carrier needs swap activity rather than the tier's static presence (measured: 0.0 vs 8.8-10.6
swaps/window), and the cross-boot drift does not require the adapt path (F2 drifts with the tier
off). What must change is the interpretation around them: the speed clause is not decidable at
n=2 on a metric whose noise floor on identical work is 6.8-13.7%, the mechanism decomposition is
unsupported by the engine's own window timing, and "G5 closed" is false. The double-cold remains
the right next measurement and Finding 2 does not answer it; it needs the bypass flag, the
completion sha, a static-placement boot, and the helper log before it can.
