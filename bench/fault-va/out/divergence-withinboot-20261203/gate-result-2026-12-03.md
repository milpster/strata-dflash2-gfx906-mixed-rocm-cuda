# The gate-leg window result — B0/F1/F2, 2026-12-03

PROVENANCE: parent-authored. The prod-occupant report lane (llamacpp) could not compose it —
its read results never reached its own context (the same channel defect as the timing-table
attempt; the session refused to fabricate, which is correct). Every number below was read by
the parent from logs/gate-summary.txt, gate-progress.tsv and records/gate/<LEG>/<LEG>-tg120k.json.

## 1. Window identity

Six boots, six legs, all rc=0, 22:35-23:17, sequential, quiet box (no game, no concurrent
workload; per-leg samplers ran). Pin 28c31860 (castagna-ab-pin-20261203-fix1, per-leg
engine_sha256 from /proc after the requests), template 1367e0c0, greedy temp 0, tg120k
ctx 663838, engine :8009 (prod stopped for the window; restored + verified after: health 200,
engine 6e2b48f4, real completion ok). Engine stdout captured into every elog (G5 closed:
READY/INFO lines present — stderr alone never carries them). Confounds: boot order is
sequential (B0 -> F1 -> F2); the box was quiet; each leg cleared its own cache.

## 2. The gate table (per leg; memory fields beside every rate)

| leg | arm | gen_tps | ttft_s | cold sha (req0) | rss MiB | min_avail MiB | swap MiB | vram card2/3/4/nvidia0 |
|---|---|---|---|---|---|---|---|---|
| B0-L1 | B0 (A1 default) | 32.5 | 251.2 | 0ea5d1a684a4997c | 36496 | 11466 | 7169 | 16086/15615/464/7145 |
| B0-L2 | B0 | 29.8 | 237.1 | 317b5816aab6d7c1 | 36529 | 11073 | 7125 | 16086/15615/464/7145 |
| F1-L1 | F1 (adapt-every 100000) | 32.2 | 254.1 | 2c7ecaacf8d9230d | 36600 | 9797 | 7119 | 16086/15615/464/7145 |
| F1-L2 | F1 | 34.6 | 242.8 | 8f725dce10c015c0 | 36538 | 9309 | 7115 | 16086/15615/464/7145 |
| F2-L1 | F2 (adapt-every 0) | 37.1 | 232.5 | d02d3f77a4d480a2 | 36541 | 11186 | 7112 | 16088/15616/464/7145 |
| F2-L2 | F2 | 35.2 | 239.9 | 2c7ecaacf8d9230d | 36543 | 8039 | 7285 | 16088/15616/464/7145 |

Source: gate-progress.tsv / gate-summary.txt. VRAM is stable across all arms (the arms cost no
extra memory); min_avail is the noisiest field (8039-11466, page-cache dependent).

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

The adaptive tier COSTS speed: B0 31.15 -> F1 33.40 (no swaps firing) -> F2 36.15 (tier off).
Memory cost: none measurable (rss/vram flat across arms).

## 6. The two findings

FINDING 1 — THE SEPARATION LANDED (within-boot axis): F1 (tier ON, no swap round fires) is
WITHIN-BOOT BYTE-IDENTICAL — cold == warm in BOTH legs — exactly like F2. B0 diverges
within-boot in both legs. With the tier present but the swaps disabled, the within-boot
nondeterminism is GONE: **the SWAP EVENTS, not the tier's static presence, are the within-boot
carrier.** This resolves the oracle's open "swap vs tier-off placement" question for the
within-boot axis (the F1 speed delta +7.22% is what the swap machinery itself costs, and the
remaining +8.8% to F2 is the tier-off placement change).

FINDING 2 — THE CROSS-BOOT DRIFT IS A SEPARATE BRANCH: every arm drifts across boots,
INCLUDING F2 — so the cross-boot drift is NOT the adapt mechanism acting at prefill; it is a
boot-level branch independent of it. The boots sample a small set of cross-boot attractors:
F1-L1 and F2-L2 both produced 2c7ecaacf8d9230d (the DIV-A1-AD0 reply), B0-L1's cold reproduced
0ea5d1a6 (the A1-r1 baseline), B0-L2/F1-L2/F2-L1 produced three further distinct shas
(317b5816, 8f725dce, d02d3f77).

## 7. Deviations from the oracle's design (both forced, recorded)

- SIX BOOTS, not one: --adapt-every is a boot argument, so the three arms cannot share a boot;
  the castagna one-boot-per-leg regime (own cleared cache) was reused, not invented.
- ROUTE_STATS NOT SET: the summary block (generate.cpp:26053-26089) sits outside the serve
  block (12037-24544, which ends return 0) — on --serve it is one-shot-inert; setting it would
  be a dead knob. The stdout tee still delivers the serve path's own stdout state lines
  (READY/INFO/RESUME/REUSED/SAVED/RESTORED/DCACHE), which no captured elog held before.

## 8. Next step (per the oracle's pre-registered design)

F1's sha failure triggers the SAME-BOOT DOUBLE COLD PREFILL separating measurement — the one
still unperformed (TESTPREFAULT was cross-boot; the noise report's erratum E1). Its question:
is the cross-boot drift (Finding 2) produced at prefill (a same-boot second cold prefill with a
bypassed/resumed cache would then diverge) or by a boot-level branch before any request? Cost
per the oracle: one extra cold send (~4.5 min) inside one boot. Until then: F1 does not pass,
F2 prices the full tier-off at +16.05%, and NO arm is cross-boot reproducible on this pin.
