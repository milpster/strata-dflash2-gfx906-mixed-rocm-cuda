# Review: cold-fill round 3 (2026-11-29)

Audit of `bench/fault-va/out/coldfill-round3-2026-11-29.md` (89dd3f695b + 48b4dc8cee), records/logs/configs
only; no GPU work, no :8009 traffic. Round-2 priors: review-coldfill-round2-2026-11-29.md (8de2472249).
Tags: [M] measured, [D] derived from measured terms, [S] read from source/config, [U] unknown.

## 0. Verdicts

| # | check | verdict |
|---|---|---|
| 1 | event named + switched off, round-2 walls event-free | **Naming [M], citations wrong, cost 3.3 s short.** It is the 0.1.45 **answer_room** wrap-up (server.py:222 `ANSWER_ROOM_MIN_CAP=1024`, cap at :6409-6415, wrap-up at :6757), not the #123 budget (host log line 17: "thinking capped at 512 of max_tokens 1024 ... (budget 2000)" - the 2000 never binds). Round 2 re-printed event-free, but R2 is **289.3 s where it should be 286.0 s**: the event's own 3.3 s park is left in the residual. Switch-off is legitimate for the fill terms; round 3 no longer exercises the wrap-up path at all - one sentence missing |
| 2 | leg D: does the dump fire, is the arithmetic confirmed | **D cannot refuse, and the report's reason is right [M]: MAX_MIB is a ceiling (generate.cpp:17150, not :17144) and the engine's own cap is the reserve formula itself, so no fill size can cross it. The [D] does not fall - it is now *explained*:** F2's cap was `30.00 of 32.00, slack 2048` with no lent/ring term, so its 18.15 GiB pin left the 14.89 GiB lend no room; the reserve subtraction *is* the fix, and D is that experiment's counterfactual. A fired instrument is still [D]. My round-2 demand (MAX_MIB=18432) could not have worked; that is on me |
| 3 | n=2 holds on read / prefill-wall / disk | **YES [M]**, worst judged term 0.23 % against a +/-8 % rule. But "n=2" is a **cross-body** rep (thinking on vs off): there is no same-body repeat. The stronger available statement: the =3 tuple has **three** boots (R2, R2c, D) agreeing to 0.20 % disk0 / 0.31 % disk1 / 0.47 % read rate. Stage-2's own R2b/R3b mislabel flag is good practice |
| 4 | nominate-ready | **YES for the cold-fill tuple (=3 hard pin; window 8 optional on top), after 3 text edits and 1 operator record.** Nothing technical remains: the only open item is a fired refusal instrument, which is a test-infrastructure debt, not a property of the tuple. Edits: event cost to 20.0 s / -8.7 %; scope the walls as non-thinking; count D as the third boot. Operator: the champion's boot at **14:36:37** landed *inside* the 14:1x hold as the report itself dates it |
| 5 | caveats, consistency, round-2 corrections | **Applied, all 7 [M].** Remaining: two instruments called "boot cache", two overreaching phrases (11.4-12.0 % "prefill wall"; "box at rest since 14:28"), and the one number worth printing is missing (the R3c-vs-R2c delta) |

## 1. The event: what it is, what it costs, what removing it costs the comparison

[M] Behavioural identification, and it is sound: round 2's body sent a **top-level** `enable_thinking: false`
(frontend reads only `chat_template_kwargs`, `serve/frontend.py` `effort_kwargs`) plus
`reasoning_effort: "low"`, which the frontend maps to `{"reasoning_effort": "low"}` - thinking stayed on.
The host then printed `thinking capped at 512 of max_tokens 1024 to leave room for the answer (budget 2000)`
(`logs/prod-swift15-...-112337-1324332.log:17`), wrapped at 512, and issued a second native generation
whose prompt is 143,893 + 530 = 144,423. Round 3's body (`configs/request-template.json`, sha 3a30fb4675c5)
closes it from the driver side: one `serve: prompt` per request, prompt 143,865.

**Citation fixes [S]:** round-2 §5.1 cites `serve/server.py:5515` for the answer_room cap; line 5515 is
`time.sleep(0.5)` in the VRAM-free wait. The cap lives at :6409-6415 with `ANSWER_ROOM_MIN_CAP = 1024` at
:222. The "#123" reference is the `reasoning_budget_tokens` path (:226, :6757); at a 2000 budget against a
512 cap it does not bind, so naming it "#123 + answer_room" over-attributes. One phrase is enough:
the **0.1.45 answer_room cap**.

**The 3.3 s under-count [M], and it is provable from the report's own residual column.** The engine writes one
`disk park` line per parked conversation, immediately before the next `serve: prompt` line. R2's cold slice
(elog 12269-36556) contains **two**:

| offset | line | conversation | park |
|---:|---|---|---:|
| 31007 | `conversation cache: disk park streamed 144406 ...` | cold conv 143,893+513 | 3.3214 s |
| 35847 | `conversation cache: disk park streamed 144700 ...` | **event conv 144,423+277** | 3.3165 s |

`decompose.py` sums `parks[:1]`, so the second lands in the residual - which is exactly why R2's residual is
**3.44 s** and R3's is **0.12 s**. Closure with both parks: 267.746 + 14.818 + 3.3214 + 3.3165 + 16.688 =
305.890 s against a wall of 306.008 s, residual **0.118 s** - the same 0.12 s every other leg carries. So the
event costs **20.00 s** (9.83 prefill + 6.86 gen + 3.32 park), not 16.69, and:

| leg | wall | event (their) | event (corrected) | event-free wall |
|---|---:|---:|---:|---:|
| R2 | 306.01 | 16.69 | **20.00** | **286.00** (theirs: 289.32) |
| R3 | 265.93 | 4.93 | 4.93 | 261.00 |

R3 vs R2 is therefore **-8.74 % of wall**, not -9.8 %. Round-2 §5's "the same measurement counted either side
of the residual" is not a defence: the park is a distinct 3.3 s term of the event, and no other leg shows a
residual above 0.12 s.

**What the switch-off changes about the legs [M]/[S]:**
- Fill, pin, disk totals, prefill rate: unchanged. The fill happens at boot; the prompt differs by 28 template
  tokens. Round-2 and round-3 arms are comparable on the judged terms.
- The **wrap-up second prefill is gone from round 3**. Round 2 did exercise it under the pin - R2 and R3 both
  ran a 535-token re-read after the lend refill and **survived (0 refusals)** - so the production path is
  covered, just not in the clean window. The report should say that in one line instead of only listing it as
  not-measured.
- **Round-3 walls are non-thinking walls [M].** A production thinking request with max_tokens >= 1024 and no
  budget hits the same cap [S: server.py:6409-6415] and pays the same shape of cost; the size scales with half
  of max_tokens, so 512 is one instance, not a constant [S]. At this prompt that is +20 s on a 306 s cold wall
  (6.5 %) and it can double a warm turn (R3 warm 37.4 s vs R3c 21.2 s). This belongs in the promotion note.
- The **535-token re-read at 9.65 s (55.4 tok/s)** against 537 tok/s on 143,893 tokens is a separate engine
  defect (round-2 §6, still unexplained, window 8 not the cause since it appears without it). It should be
  filed as the next engine item; it is not a fill-accounting item and it does not block this nomination.

## 2. Leg D: why an 18 GiB request survived, and what it does to the death attribution

**MAX_MIB never entered the min [M].** D's boot line prints the full term list:
`cap 14.88 of 32.00 GiB usable (lent 14.89 + ring 1.90 + blob 0.00 GiB reserved, slack 325 MiB, requested 0,
floor 325); filled 7889 pairs = 14.88 GiB in 11.3 s (0 refused, 1 skipped)`, and `D-run.log:33` confirms
`STRATA_COLD_FILL_MAX_MIB=18432` was exported. `if (max_mib > 0) cap = std::min(cap, max_mib << 20)`
(`src/program/generate.cpp:17150`) is a ceiling: 18,432 MiB loses to 14.88 GiB. **A ceiling cannot raise a
fill.** My round-2 demand was mis-specified - no knob exists that raises the pin past the reserve terms.

**Was the fill smaller than requested?** No: the set is 9,493 pairs, 7,889 filled, 1 skipped (hard pins), and
14.88 GiB is the whole cap. **Did the feasibility line move?** No: lent 14.89 + ring 1.90 + blob 0.00 + slack
0.325 = 17.11 GiB of reserve against a 32.00 GiB pool, so the pin cap is 14.88 GiB and
`pin + reserve + slack = 32.00` by construction. **Is the refusal path harder to reach than the arithmetic?**
It is unreachable *by fill size* [M]: the cap is derived from the same terms the refill needs, so a fill can
never eat the lend's room. Ten boots of this binary (5 round-2 + 5 round-3) with 0 refusals is the empirical
face of that.

**The [D] stands - and is now explained [D]/[M].** Round 1's F2 printed
`cap 30.00 of 32.00 GiB usable (slack 2048 MiB, requested 2048, floor 325)` and filled the entire
**18.15 GiB** set (`9493 pairs ... 0 skipped`), i.e. the cap formula at that commit subtracted only slack, no
lent and no ring. 18.15 + 14.89 + 1.90 = 34.94 GiB against 32.00: the first post-prompt lend refill had to
fail, and it did (`refilling a lent slot failed: No buffer space available`). So D is not a refutation of the
attribution, it is the **counterfactual experiment**: same 18 GiB intent, a binary whose cap reserves the
lend, survival. What remains [D] is only the direct measurement of a refusal.

**One route out is still untested and should be named [U]:** the 325 MiB slack is the only free pool memory,
so a refusal is still reachable by *workload*, not by fill size - a second lend set (concurrency) or a request
whose chunk needs more than the planned lend. No leg attempted that. Either add it to the round-4 plan or say
plainly that the guard is unexercised.

**D is a boot of the tuple, not just a failed leg [M]:** 7889 pairs / 14.88 GiB / 205.96 / 187.90 GiB / 535.7
tok/s. Count it in n.

## 3. What reproduced (n=2, cross-body)

Recomputed from `summarize.py` and the records; acceptance/gen excluded per the standing rule.

| pair | read ms | read rate | disk0 | disk1 | wall event-free |
|---|---:|---:|---:|---:|---:|
| R2c vs R2 | -0.16 % | +0.15 % | -0.14 % | -0.23 % | +0.6 % |
| R3c vs R3 | +0.22 % | -0.24 % | +0.16 % | -0.15 % | +4.1 % |
| **R3c vs R2c (the tuple, not printed)** | **-7.96 %** | **+8.7 %** | **-1.74 %** | **+5.81 %** | **-6.69 %** |
| round 2, R3 vs R2 (same body) | -8.31 % | +9.1 % | -2.03 % | +5.73 % | -8.74 % |

The last two rows are the window's strongest result and the report never prints the third: the **tuple
advantage reproduces across bodies to 0.1 pp on disk** (-1.74/-2.03 and +5.81/+5.73), so the window-8
duplicate-read cost is a property of the tuple, not of a boot. The wall difference (-6.69 vs -8.74 %) is the
4.1 % gen/acceptance swing, which is why it is not a judged term.

**The honest defect in "n=2":** every pair is one boot on each side, and **no same-body repeat exists** in
either window. What the data *does* bound is the boot-to-boot spread of the judged terms: the =3 arm's three
boots read at 537.4 / 538.2 / 535.7 tok/s and 206.38 / 206.09 / 205.96 GiB (disk0) - 0.47 % and 0.20 %.
State that instead of "n=2" alone; it is stronger and it is true.

The =2 legs are reps of **R1**, not of R2/R3 (report §3 flags this itself and prints the contradiction row).
Agreed [M]: 315.25/269.51 against R2's 206.38/187.74 is the evictable pin re-reading itself, and window 8 on
top of it recovers wall (285.1 s) but not disk (313.8 GiB) - there is nothing left to cache. That is a
useful negative result and it matches round 2's R1-vs-R2 in direction and size.

## 4. Memory, and what the evictable arm's numbers mean

| leg | min_avail MiB | max_swap MiB | max_rss MiB | driver boot-cache MiB | pre-boot Cached MiB |
|---|---:|---:|---:|---:|---:|
| D | 13,318 | 3,043 | 37,175 | 15,526 | 10,962 |
| R2c | 13,334 | 3,043 | 37,082 | 14,751 | 9,757 |
| R3c | 13,839 | 3,043 | 36,676 | 14,850 | 11,453 |
| R2b | 11,052 | 2,989 | 37,089 | 14,918 | 12,545 |
| R3b | 10,054 | 2,965 | 37,106 | 15,189 | **1,755** |

The pinned arm's 2.3-3.8 GiB availability advantage over the evictable arm is [M] as numbers, [S] as mechanism
(re-reads churn the page cache and drain it: R2b cached_end 1,656 MiB). One boot per arm, so treat the
magnitude as indicative. R3b's **1,755 MiB** pre-boot cache is the report's own best evidence that page cache
is not the carrier: the emptiest-cache leg was the fastest wall of the window (285.1 s, 550.1 tok/s).

## 5. Report hygiene

Applied from my round-2 audit, all seven [M]: event-free re-print (§5.1), [D]/[M] relabel, ring 384
slots/stage = 1.9046 GiB, R3's +20.3 MiB scratch (23,998,464 vs 2,666,496 B), boot-cache max 1,092 MiB,
9 min 28 s, R2 strand 221,651 ms without its tail chunk. Good.

Verified independently and correct: 5/5 probes `4bfca41d`/80 chars, 0 "Memory access fault", 0 "no room to
copy expert", 0 refusals, all five `*-pool-dump.txt` 0 B, VRAM card2 16,350-16,356 / card3 16,239-16,241 /
nvidia0 7,775 / iGPU 425-480 MiB, all walls close to their printed terms within 0.12 s, and the "inside
0.25 %" claim (worst term -0.16 % on R2c's read time, 267,318 vs 267,746 ms).

Overreach, three items:
1. "`pin + lent + ring + blob <= usable` by construction" is right for fill size; the **slack** is what a
   workload can still exhaust (see §2). Say "by fill size".
2. "8.3 % of read time and **11.4-12.0 % of prefill wall**" mixes bodies: it charges R2's event re-read to R2
   and nothing to R3. The same-body tuple delta is 11.0 % (round 2). Keep the 8.3 % as the judged term.
3. Verdict 4 calls the boot cache "inside the 2 GiB rule" from the **driver's first sample** (spread 775 MiB)
   while §4 reports **pre-boot `/proc/meminfo` Cached** 1,755-12,545 MiB. Two instruments, one label. Pick
   the driver's sample, per the standing rule, and drop the /proc numbers or label them as context.
4. "The box has been at rest since 14:28" is contradicted by the champion boot at 14:36:37.

## 6. Procedure: the restore and the hold

[M] The champion is up and untouched: `127.0.0.1:8009` -> server pid 1487124, engine pid 1487513,
`/proc/1487513/exe` -> `run/champion-pin-20261128/strata-engine`, sha256
`87d26778...b576b4`, helper `9d16742d...`; server started **14:36:37**, engine 14:36:38.

[D] The report's framing "restore completed at 14:38, **before** the operator's GPU hold arrived (14:1x
directive read at 14:39)" does not hold on its own parenthetical: 14:36 is after 14:1x. The boot landed
inside the hold window and so did the health `GET` on :8009 (line 120). Nothing was harmed - the champion is
the state the operator wants - but the label should read "restored at 14:36, i.e. after the 14:1x hold was
issued and before it was read at 14:39", and the operator should confirm the boot was acceptable. Do not
re-boot it now to fix a timestamp.

[S] The restore-trap note (§6) is accurate and worth keeping: `launch-prod-swift15-...` reads
`STRATA_PROD_TREE` but not `STRATA_PROD_WORK/BIN/CONFIG`, so it boots v0219 + v0215 with the wrong pack form;
`launch-prod-ud-iq3xxs-dflash-w4-q4_0-mixed.sh` (lines 20-39) is the pinned launcher.

## 7. Bottom line

The round-3 window answered all three of my demands and none of the answers went the report's direction:
the event is named and is the **0.1.45 answer_room cap** (cost 20.0 s, so -8.7 %, not -9.8 %); D proved
**MAX_MIB cannot raise the cap** and, with F2's slack-only formula, the death attribution is now explained
rather than merely unreplicated; the judged terms reproduce to 0.23 % and the tuple advantage to 0.1 pp on
disk. The tuple **(COLD_FILL=3 hard pin at the engine's own cap, optionally + `STRATA_POOL_READ_WINDOW=8`)
is nominate-ready** on the cold-fill question, with the walls scoped as non-thinking and the unexercised
refusal instrument carried as test debt.
