# Cold-fill round 3 (2026-11-29, 13:49-14:28) - the event named, leg D, n=2

Status: COMPLETE. Five legs booted, five finished, **0 faults, 0 refusals, 0 text divergence**. The round-2
internal 144,423-token generation is **named and switched off**, leg D ran and **did not refuse**, and the
nominated tuple reproduced on the judged terms to within 0.25 %.

Corrections applied 2026-11-29 against the review (bench/fault-va/out/review-tg-ab/
review-coldfill-round3-2026-11-29.md, f9c0a96c20): the event re-named to the **0.1.45 answer_room cap** with
its citations repaired and its cost corrected to **20.00 s** (the event's own 3.3 s park was left in the
residual), so R2 event-free is **286.0 s / -8.74 %**; round-3 walls scoped as **non-thinking walls**; leg D
re-framed as the counterfactual that *explains* the [D] (MAX_MIB citation to generate.cpp:17150); the
three-boot agreement added and the R3c-vs-R2c tuple delta printed; the "unreachable by fill size" overreach
qualified with the untested workload route; the two boot-cache instruments separated; the restore's timing
corrected. The refusal instrument is carried as **test debt**, not as a property of the tuple.

Engine: run/round2-20261129/rpcw-hip/strata, sha256 6bb8a5067b8d2ae5e5086ee6a33e44c82c7fb45b68bacd4d25a8beb3a6bf5fbf
(unchanged from round 2); helper 9d16742d (unchanged); :8009 only; every boot through diag_boot.sh with
WANT_SHA, engine sha asserted from /proc/PID/exe (5/5 matched); every stop through diag_stop.sh.

Request body: pinned template configs/request-template.json, sha 3a30fb4675c5 -
{"temperature": 0, "enable_thinking": false, "reasoning_effort": "none",
 "chat_template_kwargs": {"enable_thinking": false}, "stream": false}.
Corpus unchanged (dec144k.ctx796618.bin, sha 6559450...), max_tokens 1024, cold request then the same
prompt warm, then the two-request text probe. The template removes the thinking (item A), so the prompt is
**143,865 tokens instead of 143,893** (-28) and one `serve: prompt` line is printed per request in all
five legs - the continuation is gone.

## 0. Verdicts

| # | rule | verdict |
|---|---|---|
| 1 | event named + quantified, round-2 walls re-printed event-free | **DONE, re-named by the review: it is the 0.1.45 `answer_room` cap** (`serve/server.py:222` `ANSWER_ROOM_MIN_CAP = 1024`, the cap at :6409-6415, the wrap-up at :6757). The `reasoning_budget_tokens` path (#123) does **not** bind here: the budget is 2000 against a 512 cap (host log line 17: "thinking capped at 512 of max_tokens 1024 ... (budget 2000)"), so over-attributing it is wrong, and the previously cited server.py:5515 is a `time.sleep(0.5)`. Behaviour: thinking hits the 512 cap, the host issues a **second native generation inside the same request**, prompt 143,893 + 530 = **144,423**. Cost **20.00 s, not 16.7**: R2's cold slice has **two** disk parks and `decompose.py`'s `parks[:1]` left the event's own 3.3165 s park in the residual; with both in, 267.746 + 14.818 + 3.3214 + 3.3165 + 16.688 = 305.890 s against a wall of 306.008 s, residual **0.118 s** - the same 0.12 s every other leg carries. So **R2 event-free = 286.0 s (-8.74 % of the 306.01 s cold wall), not 289.3 / -9.8 %**; R3 stays 261.0 s. Absent in R0/R1 - a lottery, not a constant. Turned off from the driver side in round 3: the round-2 body's top-level `enable_thinking` is not read by the OpenAI frontend, and its `reasoning_effort: low` *enabled* thinking. **Round-3 walls are non-thinking walls** (§5) |
| 2 | leg D: does the dump fire, does it confirm the lend-refill arithmetic? | **THE DUMP DID NOT FIRE, and D is the counterfactual that EXPLAINS the [D].** The boot printed **cap 14.88 of 32.00 GiB against MAX_MIB=18432 requested**: `STRATA_COLD_FILL_MAX_MIB` is applied as `cap = std::min(cap, max_mib << 20)` (**generate.cpp:17150**), a **ceiling, not a target**, and the engine's own cap is the reserve formula itself, 14.88 GiB. Filled 7,889 pairs = 14.88 GiB, **0 refused, 1 skipped (hard pins)**, request clean. Round 1's F2 printed `cap 30.00 of 32.00, slack 2048` and filled the whole **18.15 GiB** set - that formula subtracted **only slack, no lent and no ring** - so its pin left the 14.89 GiB lend no room (18.15 + 14.89 + 1.90 = 34.94 > 32.00) and the first post-prompt refill died. **The reserve subtraction IS the fix**, and D is that experiment's counterfactual: same 18 GiB intent, a cap that reserves the lend, survival. A refusal is therefore **unreachable by fill size [M]** - it remains reachable **by workload** (the 325 MiB slack is the only free pool memory: concurrency or a chunk needing more than the planned lend), which **no leg attempted**. What is measured is the survival half + the explanation; the direct measurement of a refusal stays **[D]** and is carried as **test debt** |
| 3 | R2c/R3c within +/-8 % of R2/R3 on read / prefill-wall / disk? | **YES - HOLDS, the tuple is nominate-ready.** R2c vs R2: prefill **-0.16 %** time (538.2 vs 537.4 tok/s), disk0 **-0.14 %**, disk1 **-0.23 %**. R3c vs R3: prefill **+0.22 %** (584.7 vs 586.1), disk0 **+0.16 %**, disk1 **-0.15 %**. Worst judged term **0.23 %** against a +/-8 % rule. The wall moved (+0.6 %, +4.1 %) purely through gen/acceptance, which is the excluded metric. **The stronger true statement is the three-boot agreement on the =3 arm** (R2, R2c, D): read 537.4 / 538.2 / 535.7 tok/s (**0.47 %**), disk0 206.38 / 206.09 / 205.96 GiB (**0.20 %**), disk1 187.74 / 187.31 / 187.90 (**0.31 %**). Note the pairs are **cross-body** (thinking on vs off); there is no same-body repeat in either window, so the boot-to-boot spread above is what the data actually bounds |
| 4 | text divergence / boot cache / fault | **clean on the fault and cache terms; the text probe compares thinking, not answers (corrected 2026-11-29).** 5/5 probes identical (4bfca41d, 80 chars) - but `probe_text.py` sends max_tokens 32 with `reasoning_effort: low`, which *enables* thinking (the OpenAI frontend ignores top-level `enable_thinking`), so every probe reply is truncated `reasoning_content`, not an answer. What is proven is that the engine reproduced its truncated thinking prefix in all five boots; no probe in this series compared answers. Test debt. 0 "Memory access fault", 0 "no room to copy expert", 0 refusals |

## 1. Legs

| leg | knobs | COLD wall s | read tok/s | prefill ms | gen tok/s | accept | CUDA0 disk GiB | CUDA1 disk GiB | cap GiB | min_avail | max_swap | max_rss | probe |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **D** | =3, MAX_MIB 18432 | 296.33 | 535.7 | 268,558 | 32.0 | 62.1 % | 205.96 | 187.90 | 14.88/32.00 | 13,318 | 3,043 | 37,175 | 4bfca41d |
| **R2b** | =2 | 387.79 | 398.9 | 360,626 | 26.2 | 59.3 % | 315.25 | 269.51 | 14.88/32.00 | 11,052 | 2,989 | 37,089 | 4bfca41d |
| **R3b** | =2, WINDOW=8 | 285.11 | 550.1 | 261,502 | 26.5 | 66.0 % | 313.81 | 285.78 | 14.86/31.98 | 10,054 | 2,965 | 37,106 | 4bfca41d |
| **R2c** | =3 | **291.18** | **538.2** | 267,318 | 33.3 | 68.8 % | **206.09** | **187.31** | 14.88/32.00 | 13,334 | 3,043 | 37,082 | 4bfca41d |
| **R3c** | =3, WINDOW=8 | **271.69** | **584.7** | 246,039 | 32.6 | 66.5 % | **202.50** | **198.19** | 14.86/31.98 | 13,839 | 3,043 | 36,676 | 4bfca41d |

Round-2 references (same binary, thinking ON): R1 (=2) 366.15 / 412.4 / 315.45 / 273.65; R2 (=3) 306.01 /
537.4 / 206.38 / 187.74; R3 (=3, win8) 265.93 / 586.1 / 202.19 / 198.49.

Every leg is [M] on the judged terms. VRAM identical across the window: card2 16,350-16,356, card3
16,239-16,241, nvidia0 7,775, iGPU 425-480 MiB.

## 2. Decision rule 2 in detail - what leg D measured

| the leg's premise | what the boot line printed |
|---|---|
| MAX_MIB 18432 makes the fill 18 GiB, past the 14.88 + 14.89 + 1.90 feasibility line, so the refill refuses | `cap 14.88 of 32.00 GiB usable (lent 14.89 + ring 1.90 + blob 0.00 reserved, slack 325 MiB, requested 0, floor 325); filled 7889 pairs = 14.88 GiB in 11.3 s (0 refused, 1 skipped) (HARD pins)` |

MAX_MIB is a **ceiling**: `if (max_mib > 0) cap = std::min(cap, max_mib << 20)` (**generate.cpp:17150**). At
18432 MiB the min() keeps the engine's own 14.88 GiB. The reserve formula is the feasibility line itself, so
no fill size can cross it: `pin + lent + ring + blob <= usable` holds **by construction** for the fill.

**Why the round-1 death happened, and why that makes D the counterfactual rather than a refutation.** F2's
boot printed `cap 30.00 of 32.00 GiB usable (slack 2048 MiB, requested 2048, floor 325)` and filled the whole
18.15 GiB set with 0 skipped: that commit's cap subtracted **slack only**, no lent and no ring. 18.15 + 14.89
+ 1.90 = **34.94 GiB against 32.00**, so the first post-prompt lend refill could not fit and died
(`refilling a lent slot failed: No buffer space available`). The reserve subtraction is the fix. D is the same
18 GiB intent against a cap that reserves the lend - and it survives with 0 refusals. Ten boots of this
binary (5 round-2 + 5 round-3) with 0 refusals is the empirical face of that.

**What is still untested [U]:** the 325 MiB slack is the only free pool memory, so a refusal remains
reachable by **workload** - a second lend set (concurrency) or a request whose chunk needs more than the
planned lend. No leg attempted that. The guard is therefore **unexercised**, and that is test debt: it is not
a property of the tuple and it does not block the nomination.

D also reproduces R2's disk - 205.96 vs 206.38 GiB (-0.2 %) - so the leg cost nothing in comparability.

## 3. Decision rule 3 in detail - the n=2 judgement

| rep vs base | prefill (read) time | read rate | CUDA0 disk | CUDA1 disk | gen rate | accept |
|---|---:|---:|---:|---:|---:|---|
| **R2c vs R2** | **-0.16 %** | +0.15 % | **-0.14 %** | **-0.23 %** | -4.0 % | 68.7 -> 68.8 % |
| **R3c vs R3** | **+0.22 %** | -0.24 % | **+0.16 %** | **-0.15 %** | -23.3 % | 84.9 -> 66.5 % |
| **R3c vs R2c (the tuple, same body)** | **-7.96 %** | **+8.7 %** | **-1.74 %** | **+5.81 %** | -2.1 % | 68.8 -> 66.5 % |
| round-2 R3 vs R2 (same body) for comparison | -8.31 % | +9.1 % | -2.03 % | +5.73 % | +22 % | 68.7 -> 84.9 % |
| R2b vs R1 (its true partner) | +3.35 % | -3.27 % | -0.06 % | -1.51 % | -14.7 % | 62.6 -> 59.3 % |
| R2b vs R2 (what the table labels it) | +34.7 % | -25.8 % | +52.8 % | +43.6 % | -24.5 % | 68.7 -> 59.3 % |
| R3b vs R3 (what the table labels it) | +6.5 % | -6.1 % | +55.2 % | +44.0 % | -37.7 % | 84.9 -> 66.0 % |

**The judged terms are stable to a quarter of a percent on the nominated tuple**, and the **tuple advantage
reproduces across bodies to 0.1 pp on disk** (-1.74 % / +5.81 % here against -2.03 % / +5.73 % in round 2):
the window-8 duplicate-read cost is a property of the tuple, not of a boot. The wall and the gen rate are not
stable (acceptance 59-85 % across nine runs), which is exactly why they are not judged, and why this row's
wall delta (-6.69 %) sits ~2 pp off round 2's (-8.74 %).

**The strongest statement the data supports is not "n=2" but the three-boot agreement of the =3 arm.**
R2, R2c and D are three independent boots of `COLD_FILL=3`: read **537.4 / 538.2 / 535.7 tok/s (0.47 %)**,
disk0 **206.38 / 206.09 / 205.96 GiB (0.20 %)**, disk1 **187.74 / 187.31 / 187.90 (0.31 %)**. No same-body
repeat exists in either window, so that spread - not a repeat count - is what bounds the judged terms.

**The table's R2b/R3b COLD_FILL=2 knob contradicts their own label "the n=2 rep of R2/R3"**: R2 ran =3.
Rather than guess, both readings were run. The =2 legs are reps of **R1** (R2b vs R1: read +3.4 %, disk
-0.06 % / -1.5 %), and they lose to the pinned arm on disk by 43-55 % - the evictable pin is re-read almost
immediately at this pool tightness, as in round 2. Window 8 on top of =2 (R3b) recovers wall (285.1 s) but
not disk (313.8 GiB): there is nothing left to cache. The promotion case belongs to **R2c/R3c**.

## 4. Memory cost (a speed claim never travels alone)

| leg | min_avail MiB | max_swap MiB | max_rss MiB | admissibility: driver's 1st page-cache sample MiB | context only: pre-boot /proc/meminfo Cached MiB |
|---|---:|---:|---:|---:|---:|
| D | 13,318 | 3,043 | 37,175 | 15,526 | 10,962 |
| R2c | 13,334 | 3,043 | 37,082 | 14,751 | 9,757 |
| R3c | 13,839 | 3,043 | 36,676 | 14,850 | 11,453 |
| R2b | **11,052** | 2,989 | 37,089 | 14,918 | 12,545 |
| R3b | **10,054** | 2,965 | 37,106 | 15,189 | 1,755 |

The evictable arm is the memory-hungry one: it drops its pins under pressure and re-reads them, and it ran
2.3-3.8 GiB lower on available memory than the pinned arm (numbers [M]; mechanism [S] - re-reads churn the
page cache and drain it, R2b's cached_end 1,656 MiB). One boot per arm, so the magnitude is indicative. The
pinned arm is both the fast one and the gentler one.

R3b is the report's own best evidence that page cache is not the carrier: it booted from the emptiest cache
of the window (1,755 MiB Cached) in ~130 s and it produced the fastest wall (285.1 s, 550.1 tok/s). The
**admissibility instrument is the driver's first sample** (14,751-15,526 MiB); the `/proc/meminfo` Cached
column is context and is not comparable across legs.

## 5. What this window does and does not establish

- [M] The 144,423-token event is named - the **0.1.45 answer_room cap** - quantified at **20.00 s** and
  removed from the round-3 legs. With it out, R3 beats R2 by **8.3 % of read time (the judged term)**, and by
  **11.0 % of prefill wall on the same-body round-2 basis** (round-2 §5.1 has the term table; the
  11.4-12.0 % an earlier draft printed mixed bodies and is retracted).
- [M] **Round-3 walls are non-thinking walls.** Production traffic does not get this: a thinking request with
  max_tokens >= 1024 and no budget hits the same cap and pays the same shape of cost, about half of
  max_tokens. At this prompt that is **+20 s on a ~306 s cold wall (6.5 %)** and it can roughly double a warm
  turn (R3 warm 37.4 s vs R3c 21.2 s). The promotion note must say so.
- [M] The wrap-up path itself is not abandoned: round 2 exercised it under the pin - R2 and R3 both ran the
  535-token re-read after the lend refill and **survived, 0 refusals**. Round 3 is the clean arm, not the only
  coverage.
- [M] The round-2 winner reproduces on read and disk to within 0.25 %, and the =3 arm's three boots agree to
  0.20 % / 0.31 % on disk: the tuple (**=3**, optionally + window 8) is **nominate-ready**.
- [M] MAX_MIB cannot raise the cold fill; the reserve formula makes the round-1 death **unreachable by fill
  size**. The death's arithmetic is now explained (F2 subtracted slack only) rather than merely unreplicated.
- **[D] / test debt:** no dump has ever fired on this binary. The refusal remains reachable by **workload**
  (325 MiB slack; concurrency or a larger chunk), untested here. That is test-infrastructure debt - a
  workload-driven leg would exercise it - and it does **not** block the nomination.
- Not measured: the old binary was not re-run, so the 18.15 GiB death remains a round-1 record; window 8's
  warm-wall +5 s (round-2 §6) did not reproduce at the judged level (R3c warm 21.2 s vs R3 37.4 s); the
  535-token re-read at 55 tok/s is a separate engine defect and is the next engine item, not a fill item.

## 6. Handoff state and what the GPU hold deferred

**All five planned legs landed** - nothing is deferred on that side: D, R2b, R3b, R2c, R3c, cold + warm,
probes, records, samples. The window's own legs ended at 14:28; the box was **not** at rest after that (see
the boot below).

**Champion restore: the boot landed at 14:36:37, i.e. AFTER the 14:1x hold was issued and BEFORE it was read
at 14:39** (server started 14:36:37, engine 14:36:38; corrected from an earlier draft that claimed 14:38
"before the hold", which that draft's own parenthetical contradicted). The restore was **in motion when the
hold directive landed and completed after it**; the timing was disclosed to the operator in the handoff reply,
and **nothing booted after the restore**. The operator is asked to confirm the boot was acceptable - it was
not re-booted to fix a timestamp. :8009 carries:

| item | value |
|---|---|
| engine | /mnt/srcds/Strata/run/champion-pin-20261128/rpcw-hip/strata, pid 1487513, sha256 **87d267784ae66fb444bc6fe12efa782219fd27560e995d7989aa40ce84b576b4** |
| boot flags | --serve --gpu 0,1 --pack /mnt/srcds/ai/iq3xxs-ud --native <Qwen3.8-Flash-Next-UD-IQ3_XXS GGUF> (+ the pack's dense shards) |
| launcher | launch-prod-ud-iq3xxs-dflash-w4-q4_0-mixed.sh with STRATA_PROD_WORK=/mnt/srcds/Strata/run/port0218-server, STRATA_PROD_BIN=/mnt/srcds/Strata/run/champion-pin-20261128, STRATA_PROD_CONFIG=/mnt/srcds/Strata/prod-config-champion-20261128.json, STRATA_PROD_HELPER_FILL_MIB=7500 |
| server | /mnt/srcds/Strata/run/port0218-server/serve/server.py, pid 1487124 |
| helper | champion-pin-20261128/rpcw-cuda/strata-expert-helper, sha256 9d16742d..., **fill 3,934 slots / 7.32 GiB / 67 MiB device free** (slots cap 4600, fill-mib cap 7500) |
| health | {"status":"ok", max_context 262144, model swift-1.5-ud-iq3xxs-managed, loaded true} on 127.0.0.1:8009 |

**Deferred by the GPU hold:** the single-completion probe on the restored champion (the round-2 restore
used "2 + 2 -> 2 + 2 = 4"): identity, fill and health are verified, the completion is a GPU use and was not
run. Nothing else is deferred - no leg was cut.

**A restore trap worth recording:** the first restore attempt used
launch-prod-swift15-f16kv-dflash-w4-q4_0-mixed.sh, which does **not** read STRATA_PROD_\*; it booted
v0219/build-mixed-gpu/rpcw-hip/strata with v0215/serve/server.py, which died on
`blk.0.attn_gate.weight: this pack holds the tensor only in its GGUF form (run with --native SHARD1)` and
loop-restarted 9 generations. The launcher that honours the pin is
**launch-prod-ud-iq3xxs-dflash-w4-q4_0-mixed.sh** (STRATA_PROD_TREE/WORK/BIN/CONFIG at lines 20-39). The
loop was stopped through its state file, then stop-all.sh was run, then the correct launcher booted
cleanly first generation.

Artifacts: configs/ (5 configs + manifest + request template, all sha-pinned), logs/ (engine + run logs per
leg, probes, pool-dump files: all empty), records/ (per-leg driver records), samples/ (1 Hz), make_configs.py,
run_leg3.sh, run_chain.sh, summarize.py, plan.md, and the round-2 decompose.py for the event terms.
