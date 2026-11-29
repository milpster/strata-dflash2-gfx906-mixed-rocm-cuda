# Cold-fill round 3 (2026-11-29, 13:49-14:28) - the event named, leg D, n=2

Status: COMPLETE. Five legs booted, five finished, **0 faults, 0 refusals, 0 text divergence**. The round-2
internal 144,423-token generation is **named and switched off**, leg D ran and **did not refuse**, and the
nominated tuple reproduced on the judged terms to within 0.25 %.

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
| 1 | event named + quantified, round-2 walls re-printed event-free | **DONE.** It is the host's **reasoning-budget wrap-up continuation** (server.py #123 + answer_room): the thinking reaches the 512-token cap of max_tokens 1024, the host issues a **second native generation inside the same request**, prompt 143,893 + 530 thinking = **144,423**. Cost (measured): R2 16.7 s, R3 4.9 s, O0 4.2 s; absent in R0/R1 - a lottery, not a constant. Round-2 walls re-printed event-free in round-2 §5.1 (R2 289.3 s, R3 261.0 s). Turned off from the driver side in round 3: the round-2 body's top-level `enable_thinking` is not read by the OpenAI frontend, and its `reasoning_effort: low` *enabled* thinking |
| 2 | leg D: does the dump fire, does it confirm the lend-refill arithmetic? | **THE DUMP DID NOT FIRE - and it cannot fire through this knob.** The boot line printed **cap 14.88 of 32.00 GiB usable against MAX_MIB=18432 requested**: `STRATA_COLD_FILL_MAX_MIB` is applied as `cap = min(cap, max_mib)` (generate.cpp:17144), a **ceiling, not a target**, and the engine's own cap is already `usable - lent - ring - blob` = 14.88 GiB. Filled 7,889 pairs = 14.88 GiB, **0 refused, 1 skipped (hard pins)**, request completed. Because the reserve terms are subtracted when the fill is sized, `pin + lent + ring + blob` can never exceed `usable`, so the post-prompt refill always fits **by construction**: a refusal is unreachable by fill size on this binary. The cap math is not wrong; the leg's sizing premise was. What is measured is the **survival** half (14.88 GiB pinned, 0 refusals, clean request); the death half stays **[D]** (round-1 F2, older binary *and* older cap formula) |
| 3 | R2c/R3c within +/-8 % of R2/R3 on read / prefill-wall / disk? | **YES - n=2 HOLDS, the tuple is nominate-ready.** R2c vs R2: prefill **-0.16 %** time (538.2 vs 537.4 tok/s), disk0 **-0.14 %**, disk1 **-0.23 %**. R3c vs R3: prefill **+0.22 %** (584.7 vs 586.1), disk0 **+0.16 %**, disk1 **-0.15 %**. Every judged term inside 0.25 %. The wall moved (+0.6 %, +4.1 %) purely through gen/acceptance, which is the excluded metric |
| 4 | text divergence / boot cache / fault | **clean.** 5/5 probes identical (4bfca41d, 80 chars), 0 "Memory access fault", 0 "no room to copy expert", 0 refusals, 0 dumps. Boot cache (driver's first sample) 14,751-15,526 MiB, spread 775 MiB - inside the 2 GiB rule |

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

MAX_MIB is a **ceiling**: `if (max_mib > 0) cap = std::min(cap, max_mib << 20)` (generate.cpp:17144). At
18432 MiB the min() keeps the engine's own 14.88 GiB. The reserve formula is the feasibility line itself, so
no fill size can cross it: the refusal that would print `pool at the refusal` (and the lend-refill arithmetic
with it) is **unreachable from this knob on this binary**. The instrument stays in place and unexercised.
D also reproduces R2 exactly - 205.96 vs 206.38 GiB (-0.2 %) - so the leg cost nothing in comparability.

## 3. Decision rule 3 in detail - the n=2 judgement

| rep vs base | prefill (read) time | read rate | CUDA0 disk | CUDA1 disk | gen rate | accept |
|---|---:|---:|---:|---:|---:|---|
| **R2c vs R2** | **-0.16 %** | +0.15 % | **-0.14 %** | **-0.23 %** | -4.0 % | 68.7 -> 68.8 % |
| **R3c vs R3** | **+0.22 %** | -0.24 % | **+0.16 %** | **-0.15 %** | -23.3 % | 84.9 -> 66.5 % |
| R2b vs R1 (its true partner) | +3.35 % | -3.27 % | -0.06 % | -1.51 % | -14.7 % | 62.6 -> 59.3 % |
| R2b vs R2 (what the table labels it) | +34.7 % | -25.8 % | +52.8 % | +43.6 % | -24.5 % | 68.7 -> 59.3 % |
| R3b vs R3 (what the table labels it) | +6.5 % | -6.1 % | +55.2 % | +44.0 % | -37.7 % | 84.9 -> 66.0 % |

**The judged terms are stable to a quarter of a percent on the nominated tuple**; the wall and the gen rate
are not (acceptance 59-85 % across nine runs), which is exactly why they are not judged. The gen spread is
also why D's wall (296.3 s) sits 1.8 % above R2c's (291.2 s) at identical knobs.

**The table's R2b/R3b COLD_FILL=2 knob contradicts their own label "the n=2 rep of R2/R3"**: R2 ran =3.
Rather than guess, both readings were run. The =2 legs are reps of **R1** (R2b vs R1: read +3.4 %, disk
-0.06 % / -1.5 %), and they lose to the pinned arm on disk by 43-55 % - the evictable pin is re-read almost
immediately at this pool tightness, as in round 2. Window 8 on top of =2 (R3b) recovers wall (285.1 s) but
not disk (313.8 GiB): there is nothing left to cache. The promotion case belongs to **R2c/R3c**.

## 4. Memory cost (a speed claim never travels alone)

| leg | min_avail MiB | max_swap MiB | max_rss MiB | boot cache MiB |
|---|---:|---:|---:|---:|
| D | 13,318 | 3,043 | 37,175 | 15,526 |
| R2c | 13,334 | 3,043 | 37,082 | 14,751 |
| R3c | 13,839 | 3,043 | 36,676 | 14,850 |
| R2b | **11,052** | 2,989 | 37,089 | 14,918 |
| R3b | **10,054** | 2,965 | 37,106 | 15,189 |

The evictable arm is the memory-hungry one: it drops its pins under pressure and re-reads them, and it ran
2.3-3.8 GiB lower on available memory than the pinned arm. The pinned arm is both the fast one and the
gentler one. R3b's boot took ~130 s instead of ~80 s and it started from a nearly empty page cache
(1,755 MiB Cached, R2b 12,544 MiB) - its admissibility number is the driver's first sample, not
/proc/meminfo, per the standing rule.

## 5. What this window does and does not establish

- [M] The 144,423-token event is named, quantified and removed; with it out, R3 beats R2 on prefill by
  8.3 % of read time and 11.4-12.0 % of prefill wall (round-2 §5.1 has the term table).
- [M] The round-2 winner reproduces on read and disk to within 0.25 %: **n=2 holds, the tuple (=3, and
  =3 + window 8) is nominate-ready**.
- [M] MAX_MIB cannot raise the cold fill; the reserve formula makes the round-1 death unreachable.
- [D] still [D]: no dump has ever fired on this binary. The lend-refill arithmetic is arithmetic. Closing it
  needs a build (or a test harness) that can force a refusal, not a fill-size knob.
- Not measured: the old binary was not re-run, so the 18.15 GiB death remains a round-1 record, not a
  round-3 leg; window 8's warm-wall +5 s (round-2 §6) was not re-investigated (R3c warm 21.2 s vs R3 37.4 s
  at the judged level, so it did not reproduce).

## 6. Handoff state and what the GPU hold deferred

**All five planned legs landed** - nothing is deferred on that side: D, R2b, R3b, R2c, R3c, cold + warm,
probes, records, samples. The window ended at 14:28 and the box has been at rest since.

**Champion restore: completed at 14:38, before the operator's GPU hold arrived** (14:1x directive read at
14:39). It is therefore NOT deferred - it was already up, and it is untouched since. :8009 carries:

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
