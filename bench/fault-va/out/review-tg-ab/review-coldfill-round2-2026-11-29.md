# review: cold-fill round 2 (2026-11-29) - seven checks

Scope: records, logs and configs of `bench/fault-va/out/coldfill-round2-2026-11-29`
(report 1038108a4f, 178 lines), plus the round-1 artifacts it cites. Read-only; no boot,
no :8009 traffic, worktree untouched. Tags: [M] measured, [D] derived/recomputed,
[S] static source, [U] unresolved.

## 0. verdicts

| # | check | verdict | the number that decides it |
|---|---|---|---|
| 1 | R2 hard pin survives at the engine's sized cap | **PASS [M]** | 0 refused, 0 faults, 1 skipped, 14.75 GiB of hits on every chunk 3-9 |
| 2 | the [D]->[M] conversion (two sizes, one tuple) | **PARTIAL** - [M] as arithmetic, [D] as a measurement | 18.15+14.89 = 33.04 > 32.00 impossible; 14.88+14.89+1.90 = 31.67 feasible |
| 3 | the corrected cap accounting (14.86-14.88, ring 1.90) | **PASS [M]**, two label errors | ring = 384 slots/stage x 2.66 MB x 2 = 1.9046 GiB, not "~192 per stage" |
| 4 | R1 evictable pins are not a lever vs my L2 line | **PASS [M]**, but the report compares the wrong pair | R1 vs R2 differ in one knob: 366.15 vs 306.01 s at the same 14.88 cap |
| 5 | R3's -13.1 % refutes my flat prediction | **REFUTED AS STATED** | -8.7 % wall, -8.3 % read, -11.0 % prefill wall after one correction |
| 6 | O0->R0 AB is promotion evidence for the O(1) index | **NOT PROMOTION-READY** | 18 commits, n=1, no knob; the decode gain's mechanism is the pool's job time |
| 7 | R3 is nominate-ready as the next champion | **NOT YET** - it is the best arm, the report is not yet the evidence | demands listed in 7 |

## 1. the wall model that closes all five legs

Every round-2 wall is `own prefill + own gen + own park (3.3 s) + one internal event` [D]:

| leg | wall | prefill | gen | own park | internal | sum | resid |
|---|---:|---:|---:|---:|---:|---:|---:|
| O0 | 465.639 | 442.386 | 19.892 | 3.32 | 0 (it lands in the warm) | 465.60 | +0.04 |
| R0 | 389.671 | 367.423 | 18.838 | 3.32 | 0 | 389.58 | +0.09 |
| R1 | 366.153 | 348.927 | 13.818 | 3.31 | 0 | 366.06 | +0.10 |
| R2 | 306.008 | 267.746 | 14.818 | 3.32 | 20.02 | 305.90 | +0.11 |
| R3 | 265.929 | 245.498 | 12.063 | 3.33 | 4.93 | 265.82 | +0.11 |

## 2. the correction the report is missing: an internal 144,423-token event

`logs/R2.engine.log:191` and `logs/R3.engine.log` print
`strata serve: prompt 144423 tokens = 143888 reused + 535 read in 9829 ms, 278 generated`,
plus `chunk 10 tokens 534` on both cards (`R2.engine.log:180-186`, 4,683 + 3,809 ms).
There is **no such request** in the host log (2 completions only:
`/mnt/srcds/Strata/logs/prod-swift15-...-112337-1324332.log`) nor in
`records/<K>/<K>-dec144k.json` (2 requests). It is engine/server-internal, carried by the
conversation-cache path (`park-gain`, `disk-idle-save`, the draft-ring rewind that prints
immediately before the chunk-10 lines). Provenance [U], the cost [M]:

| leg | read | gen | park | total | where |
|---|---:|---:|---:|---:|---|
| O0 | 0.339 | 3.898 | - | 4.24 | warm wall |
| R2 | 9.829 | 6.859 | 3.32 | 20.02 | **cold wall** |
| R3 | 0.361 | 4.569 | - | 4.93 | **cold wall** |
| R3 | 9.651 | 7.252 | 3.32 | 20.23 | warm wall |

Consequences: the report's §6 "535-token re-read at 9.65 s ... the tail path at window 8"
is misattributed (the same event fires in R2 with no window), and R3's warm row is that
event, not a lever cost. Corrected comparisons, removing the event from both sides:

| comparison | printed | corrected |
|---|---:|---:|
| R2 vs R0 wall | -21.5 % | **-26.0 %** (286.0 vs 386.4) |
| R2 vs R0 prefill wall (aggregate "GPU timeline") | -30.9 % | -30.9 % (227.1 vs 328.6) |
| R3 vs R2 wall | -13.1 % | **-8.7 %** (261.0 vs 286.0) |
| R3 vs R2 read | +9.1 % | +9.1 % (586.1 vs 537.4) |
| R3 vs R2 prefill wall | -11.0 % | -11.0 % (202.2 vs 227.1) |
| R1 vs R0 wall | -6.0 % | -6.1 % (362.9 vs 386.4) |

The read and prefill-wall deltas are clean (the counters are per-request). Only the wall
needs the correction, and it is the wall the report headlines.

## 3. cap accounting: verified term by term

`cap = usable - lent - ring - blob - slack` (`generate.cpp:17136-17151`) [S]:
32.00 - 14.89 (4024+3752 lent slots, 7.45+7.44 GiB, `R2.engine.log:63-64`) - 1.90 -
0.0025 - 0.325 = 14.88 [D]. The "0.33 GiB spare" **is** the slack (the transient floor
4x32xblob = 325 MiB, `generate.cpp:17136`), not independent evidence: pin+lent+ring+blob+slack
sum to usable **by construction**. So the pool is full to the copy-lease window at fill end;
a second concurrent request has nothing to lease - batch slots must stay off with this cap.

Two corrections the report needs:
- the ring is **384 slots per lending stage**, not ~192: 384 x 2,662,400 x 2 stages =
  1.9046 GiB prints as 1.90. The term is right and not a double charge of `lent`: the ring
  is its own allocation (`prefill.cpp:3186`, subtracted from the layout at `prefill.cpp:3199`).
- R3's 31.98 usable is not drift: window 8's scratch ring is 23,998,464 B vs 2,666,496 B
  (`R3.engine.log` `RAM pool store` line vs `R2.engine.log:28`), i.e. +20.3 MiB of pool [M].

Robustness the report does not claim and should: `ring_slots` is a constant 384 for every
chunk >= 1024 tokens (`prefill.cpp:446-453`, pinned share branch) and `--prefill 16384` caps
the chunk, so the boot reservation is worst-case and no later request can exceed it [S].

## 4. R1 vs R2 is the clean A/B the report does not use

R1 and R2 have the same binary, the same cap (14.88, same lent/ring terms, 7,889 pairs) and
differ in one knob (COLD_FILL=2 vs 3 = evictable vs hard) [M] configs diff. The report
compares R1 to R0 instead, which mixes the binary and the fill in.

| metric | R0 | R1 evictable | R2 hard |
|---|---:|---:|---:|
| cold wall (corrected) | 386.4 | 362.9 (-6.1 %) | **286.0 (-26.0 %)** |
| CUDA0 miss GiB | 322.39 | 315.45 (-2.2 %) | **206.38 (-36.0 %)** |
| CUDA0 hit GiB | 21.67 | 28.62 (+6.95) | **139.13 (+117.5)** |
| decode cache hit | 97.6 % | 97.6 % | 97.0 % |

My round-1 L2 line ("the pin must be evictable at a 16.8 GiB cap") was the conservative
answer and the data refutes it as a **design rule**: evictability is the liveness net (it is
what kept R1 alive) but it captures 47 % of itself in chunks 1-2 and is gone by chunk 3,
while the hard pin at the same cap holds 14.75 GiB for all seven remaining chunks at a cost
of 0.6 pp of decode hit rate. The safety is the **cap**, not evictability.

## 5. F2 -> R2: upgrade the claim, fix its wording

F2 was `COLD_FILL=2` in binary `ce71b12b`, cap 30.00 of 32.00 with slack-only terms, and it
filled the whole 18.15 GiB set (0 skipped) [M] `coldfill-2026-11-29/logs/F2.engine.log`.
The death text is `refilling a lent slot failed: No buffer space available`
(`/mnt/srcds/Strata/logs/prod-swift15-...-090449-2182354.log:48-50`). So the report's "this
exact tuple dies at 18.15 GiB and lives at 14.88" (report:26, :112) is wrong on two counts:
the binary and the cap formula both changed, and the arms have different knob numbers. What
is [M] is stronger and does not need the sweep: with a hard pin the lend must fit beside it,
18.15+14.89 = 33.04 > 32.00 is **impossible**, 14.88+14.89+1.90 = 31.67 is not - and the
observed error is exactly a lend refill with no room. The boundary between the sizes stays
unmeasured because the dump never fired (0/5 legs, all `*-pool-dump.txt` 0 B).

## 6. the index AB

`ef5c885e..0c6b2dde97` is 18 commits (batch 5, the fold repair, the helper fill cap, the whole
pool series), one boot per side, and there is no index knob [S] - so the AB cannot isolate the
index and the report's own §2 admits it. Two things I can now say beyond round 1:

- the decode gain is real and mechanical, and it is **not** a prefill hit-test: 104.69 -> 87.21
  ms/window at the same draft acceptance (66.7 % vs 65.6 %), from per-layer host **jobs
  26.30 -> 13.78 ms** [M] (`decode timing` lines). That is the pool's lock/job work
  (15e4a8db3e, 023eda0d0f), i.e. the pool series again.
- gen tok/s cannot be used as a promotion criterion (below), so the round-1 bar ("+5 % gen
  in both boots") should be dropped and the bar restated as wall **and** read, two boots each.

Verdict: the binary's default path is faster (wall and read reproduce), but a promotion
announcement that names the O(1) index would be unsupported. Name the bundle.

## 7. gen is a lottery at n=1; no verdict may rest on it

Draft acceptance across the five legs: 384/576 = 66.7, 385/587 = 65.6, 270/431 = 62.6,
336/489 = 68.7, **376/443 = 84.9** %; avg T 4.03/3.72/3.80/3.75/4.23; tokens/window
3.02/2.78/2.75/2.89/3.74 [M]. The sampler is temp 1.0 (prod template), so the text and its
predictability differ per boot. R3's verify cost per window is *worse* than R2's
(66.14 vs 61.83 ms) and R3's per-layer host the same order, so its +22 % gen is the
acceptance lottery, not window 8. Same-binary spread is already +-6 % (R0 31.9, R1 30.7,
R2 34.7); R3's 42.5 is the acceptance tail. Every "gen" cell in the report's verdict rows
must be deleted or marked non-comparable.

## 8. champion nomination

R3 is the best measured arm [M]: lowest cold wall (261.0 corrected), best read (586.1),
lowest disk on the binding strand (202.19 GiB, -2.0 % vs R2), and the +5.8 % on CUDA1's miss
bytes is inside the +8 % non-binding guard I set. It is **not nominate-ready on this report**.
What to demand first, cheapest first:

1. name the 144,423-token path in code, then re-run R2/R3 with that path off (or print the
   walls with and without it): the R3-vs-R2 delta is -8.7 %, not -13.1 %.
2. one leg on the same binary: `COLD_FILL=3` + `STRATA_COLD_FILL_MAX_MIB=18432` - expect the
   refusal and the dump. This closes the [D]->[M] *and* exercises the instrument that has
   never printed on any leg.
3. n=2 on R2 and R3 (my standing bar), boot cache within 2 GiB, judged on read and prefill
   wall and disk bytes only.
4. report the warm row's composition: O0 19.75 (4.24 event), R0 14.55 (clean), R1 16.99
   (clean), R2 16.83 (clean), R3 37.37 (+16.9 event) - no lever cost is visible in it.
5. fix the factual slips: the admissibility line (report:13-14) says "every leg within
   229 MiB of R0" while O0 is **1,092 MiB** from R0; "11 s apart on the clock" (report:62) is
   9 min 28 s (O0 end 11:00:31, R0 start 11:02:43); R2's strand (report:125) includes the
   tail chunk - 226,334/211,519 ms should be 221,651/207,710 for the nine chunks.
6. optional, one leg: the ring charge is 1.90 GiB of the 32.00; `STRATA_PREFILL_RING=192`
   would return 0.95 GiB to the cap (+6.4 % fill) *if* the ring's sources are already inside
   the loan - [D]/[U], and the dump now makes that leg cheap to judge.

## 9. what holds up, and what I got wrong

Holds [M]: 0 refusals/faults/engine exits; 5/5 probes 4bfca41d 80 chars identical within the
boot; the disk-byte column and the per-chunk series; the boot-cache instrument and - the
point the report under-plays - its **direction**: the faster legs carried *less* page cache
than R0 (R2 -229 MiB, R3 -319 MiB at the driver's sample), so the wall gains are not cache
art. Pre-boot `Cached` (2,778-13,813 MiB) is not the instrument: the model load rewrites it.

My errors: the 16.8 GiB cap target is not what ran and is not needed; "the pin must be
evictable" is not the design rule; and my round-1 flag that the fill is not
observation-neutral on the reply channel is **withdrawn** - the C0-vs-F1 probe difference did
not reproduce on any of these five legs.
