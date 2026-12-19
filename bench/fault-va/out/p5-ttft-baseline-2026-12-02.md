# P5 TTFT baseline: the champion's inter-turn TTFT (2026-12-02, 20:08-20:09 UTC)

Status: **MEASURED - the round-15 precondition is met.** Three ttft3 legs on the live champion, one boot,
six inter-turn samples: **mean 5.853 s, range 5.479-6.409 s**. The champion's inter-turn TTFT straddles the
~6 s line round 15 drew: the mean is below it, two of six samples are above it, and the >=1 % keep-gate
(58.5 ms) sits at the optimistic end of the merge residual's 45-60 ms estimate. The run-to-run spread
(0.930 s peak-to-trough) is **15.5-20.7x** the residual's best case, so the gate is marginal-to-unfalsifiable
at feasible n. **Recommendation: park the merge-first residual without spending the A/B leg; the cached-prefix
gap is the real TTFT prize.**

CPU/disk work only: records read, nothing built, no boot, :8009 not contacted, run/ not touched, no push.

## 0. Decision readout against the round-15 rule

Round 15 (bench/fault-va/out/castagna-p5-investigation-2026-12-02.md @ 783505e6d1, oracle round 15 SOUND):
the champion's inter-turn TTFT must be measured once, FIRST; "if the measured baseline is >= ~6 s, the >=1 %
keep-gate is unreachable and the residual should be parked without spending the A/B leg"; a >=1 % gate on a
metric with multi-second run-to-run variance "needs enough repeats to beat that noise or the leg is
unfalsifiable"; and the unexplained inter-turn gap is likely worth more TTFT than the merge ever will.

| the rule's test | what the baseline says |
|---|---|
| the champion's inter-turn TTFT, measured first | **DONE.** 5.853 s mean over 6 samples, one boot, one binary |
| is the baseline >= ~6 s, i.e. is the >=1 % gate unreachable? | **It straddles.** Mean 5.853 (< 6); samples 6.409 and 6.087 (2 of 6) >= 6; 5.580 / 5.823 / 5.479 / 5.737 below. A 1 % gate is **58.5 ms**; the residual's best case is 45-60 ms = **0.77-1.03 %** of the mean. The gate is reachable only by the top of that estimate, and then only if the effect is real |
| does the noise beat the gate? | **Yes, by an order.** Within-boot SD is **0.344 s** (5.9 % of the mean); the effect is **0.17 SD**. A two-sample arithmetic at that SD needs **~555 legs per arm** for 80 % power at 58.5 ms (arithmetic, not a measurement). The contract's W2 shape is **2 ttft3 legs per arm** = 4 inter-turn samples, whose smallest resolvable shift is **~0.96 s (16 % of the mean)** - 16x the gate |
| is the gap worth more than the merge? | **Yes, and it is now quantified.** The champion sits **2.2 s above** the best pin on record (arm B, 3.651 s) for the *same-shaped* cached-prefix turn. That is **37-49x** the residual's 45-60 ms |

**Verdict: park the merge-first residual (STRATA_MERGE_FIRST_SERIAL) without spending the A/B leg.** The gate
is not merely unreachable at 5.85 s; it is below the metric's resolution at any n the contract can afford.
The gap localization is the TTFT prize and already has an instrument (W2t, STRATA_TRACE, below).

## 1. What was measured

| item | value |
|---|---|
| harness | `bench/ab-v0210/rpcprof/port_ab_ttft.py`, the frozen template. One leg = one 3-turn conversation: turn 1 reads the frozen 2k corpus cold, turns 2-3 append a short user line to the same conversation, so their TTFT is the cached-prefix turn latency production serves |
| client number | wall to the first non-empty streamed delta |
| server number | the server's own activity events from GET /v1/telemetry (queued / admitted / first_token / finished), independent of client scheduling |
| template | `temperature 0, enable_thinking false, reasoning_effort low`, stream true; template_sha256 `ac4b38626a931a12d53a553880d88d881196fa0b06570f34d71e9c1a9144a2e3` - **the same template the W2 ttft3 legs used**, so the template is not a regime difference |
| corpus | `bench/ab-v0210/rpcprof/out/port-ab-20261123/corpus/ttft2k.ctx11064.bin`, sha256 `349827f01baac1c03ca2173c1074ad0d4e28b511ac92536a9748596c15aa45a7` (re-hashed here, matches the record) |
| turns / cap | 3 turns, max_tokens 64, finish_reason length on all 9 turns |
| legs | 3 (`ttft3`, `ttft3r2`, `ttft3r3`), run back-to-back on **one live process**, 38 s and 18 s apart (ts 1796242088.35 / 1796242126.116 / 1796242144.243) |
| regime | idle prod between windows: no concurrent client load, the game down (window brief); corroborated in-record by **queued -> admitted of 10-20 us on every turn**, i.e. no queue wait |
| engine | `/mnt/srcds/Strata/run/candidate-pin-20261201-upstream-ports/rpcw-hip/strata`, sha256 `6e2b48f45d26fa2095c61909dd7d6f574d058fe7cab9b3a9a7a5f951a9bca70c`, pid **4092553** - the champion binary, read by the harness through `/proc/<pid>/exe` after the requests. The same pid is named as the champion engine in `champion-promotion-pipe-2026-12-02.md` |
| champion tuple | Qwen3.8-Flash-Next UD-IQ3_XXS, `--gpu 0,1 --layer-split 30 --prefill 16384 --spec 5 --dflash-block 7 --kv int8`, helper on the 3080, pipe tier on (`STRATA_PREFILL_HELPER_PIPE=1`, promoted 17:06 the same day). **Caveat:** the leg records carry no engine log (elog/hlog empty), so the env set is taken from the promotion record, not re-read |

## 2. The numbers

| leg | turn 1 TTFT s | turn 2 TTFT s | turn 3 TTFT s | turn 1 wall s | turn 2 wall s | turn 3 wall s | prompt t1/t2/t3 | cached t1/t2/t3 |
|---|---:|---:|---:|---:|---:|---:|---|---|
| ttft3 | 21.536 | **6.409** | **6.087** | 24.645 | 9.026 | 8.473 | 2057 / 2150 / 2168 | 0 / 2052 / 2052 |
| ttft3r2 | 0.257 | **5.580** | **5.823** | 2.455 | 7.539 | 7.888 | 2057 / 2150 / 2168 | 2052 / 2052 / 2052 |
| ttft3r3 | 0.247 | **5.479** | **5.737** | 2.513 | 7.572 | 7.874 | 2057 / 2150 / 2168 | 2052 / 2052 / 2052 |

**Inter-turn (turns 2-3), n=6:** mean **5.8525 s**, SD 0.3443, CV 5.9 %, min **5.479**, max **6.409**,
range **0.930 s**. Two samples >= 6 s, four below.

Turn 1: 21.536 s cold on leg 1 (0 cached of 2057), 0.257 / 0.247 s on legs 2-3 (fully cached) - the same
conversation's prefix is still resident between legs, so only leg 1 pays the cold prefill. Inter-turn walls
are 7.539-9.026 s; the decode tail (wall - TTFT) is 1.96-2.62 s for 64 tokens, i.e. **~25-33 tok/s**, so the
TTFT term is 60-80 % of an inter-turn wall.

Cross-check: client and server numbers agree within **2-3 ms** on all six inter-turn turns (6.409/6.407,
6.087/6.084, 5.580/5.579, 5.823/5.821, 5.479/5.477, 5.737/5.735), so the number is not a client artefact.

## 3. Memory (per record)

| leg | max_rss MiB | min_avail MiB | max_swap MiB | card2 MiB | card3 MiB | card4 MiB | nvidia0 MiB | page cache start->end MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| ttft3 | 36,477 | 14,088 | 5,319 | 16,339 | 16,261 | 367 | 7,591 | 4,795 -> 4,927 |
| ttft3r2 | 36,478 | 14,049 | 5,066 | 16,339 | 16,261 | 367 | 7,591 | 4,928 -> 4,971 |
| ttft3r3 | 36,480 | 14,036 | 5,065 | 16,339 | 16,261 | 367 | 7,591 | 4,971 -> 4,974 |

max_rss is **36,477-36,480 MiB = 35.62 GiB** (the window brief's "~36.5 GiB" is 0.9 GiB high; the MiB
figures are the records'). VRAM is identical across the three legs: the engine holds the same set, no
reallocation between legs. Swap in use 5.07-5.32 GiB is **residue from earlier windows**, not this
measurement's - named, not controlled.

## 4. The prior on-record values, and why they are not this

The P5 investigation's precondition cites the only inter-turn numbers then on record: **3.577 s (arm B) /
6.904 s (arm A)**, port_ab_contract.py:509-511. Those are two single samples. The full ttft3 sample on disk
(records/port-ab-20261123/W2-*-sht-*, W2b-*-sht-*, 9 legs) shows each arm is **stable at its own level**:

| sample | engine pin | inter-turn s | n | turn-1 mean s |
|---|---|---|---:|---:|
| W2/W2b arm A | `run/fsclamp-bin/rpcw-hip/strata` 4b8251e9 (W2b r3/r4; the three W2 r0-r2 records name no engine) | 6.752-7.346, mean **7.021** | 10 | 21.885 (n=5) |
| W2/W2b arm B | `run/port0218-nohuge-bin/rpcw-hip/strata` 15d330ea (W2b r3/r4; W2 r0/r2 name no engine) | 3.425-3.881, mean **3.651** | 8 | 15.208 (n=4) |
| champion today | `run/candidate-pin-20261201-upstream-ports/rpcw-hip/strata` 6e2b48f4 | 5.479-6.409, mean **5.853** | 6 | 21.536 (n=1 cold) |

**What this changes.** The "3.5 s unexplained gap" is not run-to-run noise: across 5 arm-A boots and 4 arm-B
boots on two days (2026-11-24 and -26), each arm reproduced its level to within ~0.6 s. It is an
**arm-level (binary/tree) difference** of 3.37 s on a turn whose cached count is **identical (2052) and whose
fresh delta is the same shape (~93-116 tokens)** in every record. So the cost that differs sits in the
small-delta read/window path, not in the cache state - which is exactly the term the P5 investigation's
1024-token stream floor and staged-walk note (prefill.cpp:263-275, 3970; generate.cpp:20022-20025) points at.
The champion has given back **2.2 s** of arm B's level while matching arm A on the cold turn 1 (21.5 vs
21.9 s), so the change between those pins did not reach the cold path.

**Regime difference (why these are orientation, not a pooled sample):** the W2/W2b legs ran inside the
contract's short boot group (pp2k + pp8k + ttft3 in one boot, 2 claim boots per arm + one pilot, ABBA
interleaved, on two different engine+server trees); today's ran as three consecutive legs on the **live
champion between windows**, one boot, no A/B, no pilot. Same leg, same template sha, same corpus sha, same
turn lines, same 64-token cap - the leg is comparable, the boots are not. The 3.37 s arm split is not a
run-to-run variance estimate for one binary and is never pooled into today's 0.930 s.

## 5. The notable observation: 95 % cached, still 5.5 s to first token

Turns 2-3 are **95 % cache hits** (2052 of 2150 and 2052 of 2168; 95.4 % / 94.6 % - the brief's "~96 %"
rounds up, the records say 95 %) and still take **5.479-6.409 s** to the first token. The cached set stays
pinned at 2052 across both turns, so each inter-turn turn re-reads the previous reply plus the new line as a
fresh **98-116-token** delta, and that ~100-token delta costs ~5.5 s - **~56 ms per fresh token** against
~10.5 ms per token on the 2057-token cold prefill. A delta two orders of magnitude smaller than the cold
prompt costs a quarter of its TTFT: the small-delta **fixed** cost dominates, not the tokens.

That is the gap round 15 said to localize, and it is **~100x** the merge residual's 45-60 ms. The
localization instrument already exists and was prepared by the same investigation: window **W2t** with
`STRATA_TRACE=1` (the admission line's drain / prompt / read / windows / K / first-window / slot
checkpoints, generate.cpp:23493-23506), gated by `bench/fault-va/w_ttft_trace.sh` so a trace run with no
"strata trace: admission" line is a FAILED run. The arm-level split above narrows what to trace: the
champion's small-delta path against 15d330ea's, at the same cached count and delta size.

## 6. Limits

- **One boot, one process (pid 4092553), three consecutive legs.** The 0.930 s spread is within-boot; no
  boot-to-boot component is measured here. The historical arms' within-arm spread across boots (0.46-0.60 s)
  is the same order, so the noise argument stands, but this record does not prove it.
- **Idle regime.** No concurrent load, the game down, no queue wait. Not the soak or game-coexistence
  regime, and the numbers are not a production-load claim.
- **One corpus shape:** 2057 tokens at ctx 11,064. Nothing here says what a 32k or 144k conversation costs.
- **n=6 inter-turn samples, n=1 cold turn-1 sample.** Enough to fix the level and the spread, not enough to
  resolve a 1 % effect - which is the finding, not a defect.
- **The frozen template's temperature 0 differs from the soak discipline's sampling.** TTFT is the
  first-token time and sampling acts on decode, not on the first-token path, so the level should carry; named
  because it is a difference. The replies are not bit-stable across legs (legs 1 and 3 turn-1 text identical,
  leg 2 differs at 279 vs 285 chars), though the prompt token counts did not move (2150 / 2168 in all legs).
- **No engine log and no trace in these records** (elog/hlog empty), so the env set comes from the promotion
  record and the gap's internal phase split is not measured here.
- **Swap residue 5.07-5.32 GiB and min_avail ~14.0 GiB** are boot-state facts from earlier windows, named
  and not controlled.
- The champion binary was **not re-hashed** in this lane (no run/ access); the identity is as the harness
  recorded it through `/proc/<pid>/exe`, corroborated by the pid in the promotion record.

## Sources

Records: bench/fault-va/out/helper-stage4-window-20261202/records/TTFT-CHAMPION/TTFT-CHAMPION-ttft3.json,
-ttft3r2.json, -ttft3r3.json. Prior sample: bench/ab-v0210/rpcprof/out/port-ab-20261123/records/
W2-{A,B}-sht-r*/{A,B}-ttft3.json and W2b-{A,B}-sht-r*/{A,B}-ttft3.json (9 legs).
Harness: bench/ab-v0210/rpcprof/port_ab_ttft.py (client/server TTFT, inter-turn wall, engine identity),
bench/ab-v0210/rpcprof/ab9_driver.py (MemSampler, engine_identity).
Context: bench/fault-va/out/castagna-p5-investigation-2026-12-02.md (round-15 rule, residual magnitude,
W2t instrument), bench/ab-v0210/rpcprof/port_ab_contract.py:509-511 and :1044-1052 (the prior pair, arm A's
different server tree), bench/fault-va/out/champion-promotion-pipe-2026-12-02.md (champion config, pid 4092553).
