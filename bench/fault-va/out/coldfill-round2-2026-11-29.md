# Cold-fill round 2, evictable vs hard pins (2026-11-29, 10:51-11:41)

Status: COMPLETE. Five legs booted and all five finished their request. **No refusal, no fault, no
engine exit, no output-text divergence.** Round 1's window stopped on a death; this one has no death to
explain, and that is the result.

Corrections applied 2026-11-29 against the audit (bench/fault-va/out/review-tg-ab/
review-coldfill-round2-2026-11-29.md, 8de2472249): R3-vs-R2 restated on event-free terms (rule 5),
[D]/[M] relabelled (rule 4), ring 384 slots/stage = 1.9046 GiB and R3's +20.3 MiB scratch (section 4),
boot-cache maximum 1,092 MiB (admissibility, rule 6), 9 min 28 s boot-to-boot (section 2), R2 strand
221,651 ms without its tail chunk (section 5). The internal 144,423-token generation that inflated the
round-2 walls is named and quantified at the end of section 5.

Engine: run/round2-20261129/rpcw-hip/strata, sha256
6bb8a5067b8d2ae5e5086ee6a33e44c82c7fb45b68bacd4d25a8beb3a6bf5fbf (helper-ipc-diet 0c6b2dde97, the
evictable-pin fix at 0d0fa01a3f). O0 is the champion binary run/champion-pin-20261128/rpcw-hip/strata,
87d26778. Helper 9d16742d everywhere (unchanged). Every boot through diag_boot.sh with WANT_SHA; the
per-leg engine sha was asserted from /proc/PID/exe (5/5 matched). Legs are one boot each.

Admissibility: boot cache (the driver's first sample, the readknob rule's instrument) O0 16,050 / R0 14,958
/ R1 14,760 / R2 14,729 / R3 14,639 MiB. Among R0-R3 the spread is **229 MiB**; **O0 is 1,092 MiB above
R0**, which is the real maximum and still inside the 2 GiB rule. (Corrected: the first text said every leg
was within 229 MiB, which is true only of R0-R3.)
Routing fingerprint identical on R0/R1/R3 (13,645 / 7,558 experts per chunk); R2 also identical for its nine
full chunks and carries an extra 534-token tail chunk (caveats). Text probes: **all five legs byte-identical
inside the boot** on the same sha (4bfca41d, 80 chars) - the C0-vs-F1 fill probe difference of round 1 did
**not** reproduce.

## 0. Verdicts

| # | rule | verdict |
|---|---|---|
| 1 | **O0 vs R0**: does the -16.6 % reproduce on the same day, default path only? | **YES - it reproduces.** Cold wall **465.6 -> 389.7 s (-16.3 %)**, read **325.3 -> 391.6 tok/s (+20.4 %)**, gen **28.9 -> 31.9 (+10.4 %)**. The O(1) index claim is real evidence for the promotion call. Caveat: gen also moved, so not all of it is a prefill hit-test - the mechanism is reproduced, not isolated |
| 2 | **R1** (evictable pins): does the request survive, what did it buy? | **IT SURVIVES - and the pin's bytes are mostly evicted.** Cold **366.2 s** vs R0 389.7 (**-6.0 %**), read 412.4 (+5.3 %), gen 30.7 (-3.8 %); disk **-2.2 %** on CUDA0. The 14.88 GiB fill delivered **+6.95 GiB of hits (47 % of itself)**, all in chunks 1-2; chunks 3-9 are byte-identical to R0. Liveness proven, the lever is not: **below the -25 % bar** |
| 3 | **R2** (hard pins, same cap): does it die? | **NO - it lives, and it is the winner.** Cold **306.0 s** (**-21.5 % vs R0**, -34.3 % vs O0), read **537.4** (+37.2 %), gen 34.7; disk **CUDA0 206.38 GiB = -36.0 %**, CUDA1 187.74 = **-30.2 %**. The hard pin holds **14.75 GiB of hits on every chunk 3-9** (vs 0 for R0). The engine's own cap is what saved it: same tuple, 18.15 GiB, died last window |
| 4 | **R2's dump** confirms lent+pin>usable? | **NO DUMP PRINTED - nothing refused in any leg (0 of 5).** The [D]->[M] conversion did not happen because the sized cap prevented the death. What is [M] is the survival itself: 5/5 booted at 14.86-14.88 GiB and 5/5 finished their request with 0 refusals. The death at 18.15 GiB (round 1 F2) and the survival at 14.88 GiB are **not one tuple**: the binary changed (0d0fa01a3f) and with it the cap formula, so `pin + lent + ring + blob <= usable` is **[M] as arithmetic on measured terms, [D] as a direct measurement of the death**. The instrument is in place and fires on any refusal; it had nothing to report |
| 5 | **R3** (winner + window 8) vs R2: does the window still carry? | **YES for the wall, barely for disk - once the internal event is removed.** Cold **265.9 s** vs 306.0 s. Both walls contain a second, engine-internal generation (§3.1): 4.9 s in R3, 16.7 s in R2. Event-free the wall is **261.0 vs 286.0 s = -8.74 %** (corrected: the event costs 20.00 s, not 16.7 - its own 3.3 s disk park was left in the residual). Read time **-8.3 %**, prefill wall on the same-body basis **-11.0 %**; gen time +22 % is the acceptance lottery (68.7 % vs 84.9 %), not window 8. CUDA0 disk -2.0 %, CUDA1 **+5.7 %** (the duplicate-read cost, inside the +8 % bound). Serialization was the remaining carrier of the *wall*; the disk bytes were already won by the pin |
| 6 | divergence / boot-cache / fault | **clean on all three.** 5/5 probes identical within the boot, max boot-cache delta **1,092 MiB (O0 vs R0; R0-R3 spread 229 MiB)**, 0 "Memory access fault", 0 "no room to copy expert", 0 refusals, min_avail 13.1-13.5 GiB and swap 3.05 GiB flat on every leg |

Net: **the cold-fill works end-to-end now.** The pin at the engine's own cap (-36 % disk, -21.5 % wall)
is the lever; window 8 on top is another -13.1 % of wall. Evictable pins are the safety net that keeps the
request alive, not the lever: when the pool is this tight they are re-read almost immediately.

## 1. Legs (standing regime: dec144k cold then warm, tg cap 1024)

| leg | knobs | COLD wall s | COLD read tok/s | COLD gen tok/s | WARM wall s | COLD accept | CUDA0 disk GiB | CUDA1 disk GiB | min_avail | max_swap | max_rss |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **O0** old 87d26778 | none | 465.64 | 325.3 | 28.9 | 19.75 | 384/576 | n/a* | n/a* | 13,250 | 3,051 | 37,134 |
| **R0** new, control | none | 389.67 | 391.6 | 31.9 | 14.55 | 385/587 | 322.39 | 268.90 | 13,361 | 3,051 | 37,196 |
| **R1** evictable | COLD_FILL=2 | 366.15 | 412.4 | 30.7 | 16.99 | 270/431 | 315.45 | 273.65 | 13,317 | 3,051 | 37,206 |
| **R2** hard pin | COLD_FILL=3 | **306.01** | **537.4** | 34.7 | 16.83 | 336/489 | **206.38** | **187.74** | 13,155 | 3,051 | 37,209 |
| **R3** R2 + window 8 | =3, WINDOW=8 | **265.93** | **586.1** | **42.5** | 37.37 | 376/443 | **202.19** | 198.49 | 13,510 | 3,050 | 36,681 |

\* O0 is the champion binary: its chunk lines carry no gpu= field and no hit/miss split, so its disk bytes
cannot be read (and were not needed - the AB is judged on wall/read/gen, §2). Memory beside every row
above; VRAM was 16,239-16,242 (card3), 16,348-16,354 (card2), 7,775 (nvidia0), 425 (iGPU) on every leg.

Against the two reference points: cold wall vs **C0** 429.58 s -> R1 **-14.8 %**, R2 **-28.8 %**, R3
**-38.1 %**; vs **~553 s** -> R1 **-33.8 %**, R2 **-44.7 %**, R3 **-51.9 %**.

## 2. O0 vs R0 - the isolated old-vs-new rep (rule 1)

| metric | O0 (87d26778) | R0 (6bb8a506) | delta |
|---|---:|---:|---:|
| cold wall | 465.639 s | 389.671 s | **-75.97 s, -16.3 %** |
| cold read | 325.3 tok/s | 391.6 tok/s | **+20.4 %** |
| cold gen | 28.9 tok/s | 31.9 tok/s | **+10.4 %** |
| CUDA0 strand | (no gpu= field) | 324,525 ms | - |
| boot cache | 16,050 MiB | 14,958 MiB | 1,092 MiB (inside 2 GiB) |

Both default paths, same config, same helper, same pack, same boot cache within 1.1 GiB (1,092 MiB),
**9 min 28 s apart boot-to-boot** (O0 10:51:25, R0 11:00:53; corrected from "11 s apart", which was the
gap between O0's stop and R0's boot, not between the two samples). Round 1's C0-vs-band delta (-16.6 %) is reproduced as a binary-to-binary delta (-16.3 %). The
promotion evidence is real. It is still not *isolated to the index*: the build carries the pool series and
gen moved +10.4 %, which a prefill hit-test cannot produce - so "the index is why" remains an inference,
now with an AB behind it rather than a cross-night band.

## 3. Disk bytes (the judged metric), per chunk, per strand

CUDA0 disk GiB per chunk (13,645 experts each):

| leg | c1 | c2 | c3 | c4 | c5 | c6 | c7 | c8 | c9 | total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| R0 | 19.34 | 24.15 | 39.84 | 39.84 | 39.84 | 39.84 | 39.84 | 39.84 | 39.84 | 322.39 |
| R1 | 13.09 | 23.46 | 39.84 | 39.84 | 39.84 | 39.84 | 39.84 | 39.84 | 39.84 | 315.45 |
| **R2** | **13.09** | **17.67** | **25.09** | **25.09** | **25.09** | **25.09** | **25.09** | **25.09** | **25.09** | **206.38** |
| **R3** | **13.09** | **16.33** | **24.28** | **24.46** | **24.62** | **25.03** | **25.11** | **25.11** | **24.17** | **202.19** |

CUDA1 disk GiB per chunk (7,558 experts each):

| leg | c1 | c2 | c3 | c4 | c5 | c6 | c7 | c8 | c9 | total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| R0 | 23.77 | 34.23 | 34.27 | 33.27 | 34.49 | 33.41 | 34.05 | 34.54 | 6.88 | 268.90 |
| R1 | 23.42 | 35.99 | 35.53 | 33.98 | 34.25 | 35.18 | 34.82 | 34.43 | 6.07 | 273.65 |
| **R2** | **18.41** | **23.92** | **23.76** | **23.36** | **23.23** | **23.04** | **22.83** | **23.58** | **5.49** | **187.74** |
| **R3** | **18.31** | **25.11** | **25.11** | **25.11** | **25.11** | **24.91** | **24.76** | **25.11** | **4.97** | **198.49** |

Read: **R1's pin is gone by chunk 3** (c3-c9 byte-identical to R0): with the pool this tight the evictable
pin is evicted during chunk 1-2's own churn. **R2/R3's hard pin survives every chunk** and serves 14.75-
15.6 GiB per chunk. That is the whole difference between the two arms, and it is why R1 is -2.2 % while
R2 is -36.0 %.

Hit totals on CUDA0: R0 21.67, R1 28.62, R2 139.13, R3 136.92 GiB. The fill is 14.88 GiB (7,889 pairs of
the 9,493 streamed); R1 realised +6.95 GiB of it (47 %), R2 +117.5 GiB over the request (it is re-served
every chunk).

## 4. Pool dumps and the fill lines

**No refusal occurred in any leg**, so no `pool at the refusal` line exists to quote (0 hits for the string
in all five engine logs; the dumps would have gone to logs/<KEY>-pool-dump.txt and that file is empty on
every leg). Rule 4 therefore cannot convert the [D] to [M] this window - the cap removed the death before
it could speak. What the boot lines say instead (all five prints read from the engine log):

| leg | cap | of usable | lent | ring | blob | filled |
|---|---:|---:|---:|---:|---:|---:|
| R1/R2 | 14.88 GiB | 32.00 | 14.89 | 1.90 | 0.0025 | 7,889 pairs / 14.88 GiB / 11.3 s |
| R3 | 14.86 GiB | 31.98 | 14.89 | 1.90 | 0.0025 | 7,879 pairs / 14.86 GiB / 11.1 s |

The cap that actually bound is **14.86-14.88 GiB**, below both the review's 16.8 and our belt (MAX_MIB
17203). The ring term is 1.90 GiB, not the 0.31 GiB the review assumed: `Prefill::ring_slots_for` on a
16,384-token chunk is **384 slots per lending stage** (not ~192), and the ring is charged **once per
stage**, at this pack's 2,662,400-byte blob: 384 x 2,662,400 x 2 = 2,044,723,200 B = **1.9046 GiB**. It is
the ring's own byte budget (RING_BYTES / slot count), **not a second charge of the lent bytes**.

R3's usable reads 31.98 GiB rather than 32.00 because window 8 raises the pool's scratch from 2,666,496 to
23,998,464 B (**+20.3 MiB**): a reading-window cost, not drift, and it lowers R3's cap to 14.86 GiB.

The old window's death was pin 18.15 + lent 14.89 = 33.04 > 32.00; at 14.88 the same sum is 29.77 + ring
1.90 = 31.67 < 32.00, with **0.33 GiB spare - and that spare IS the cold-fill slack** (325 MiB floor plus
rounding). It is the only room the boundary refill has to return the loans, so batch slots must stay off:
they would spend it.

## 5. Ramp (CUDA0 tok/s per chunk, the prefill curve)

| leg | c1 | c2 | c3 | c4 | c5 | c6 | c7 | c8 | c9 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| R0 | 784.0 | 613.2 | 454.4 | 433.9 | 417.5 | 411.6 | 395.1 | 400.2 | 307.8 |
| R1 | 850.9 | 645.8 | 478.1 | 464.2 | 443.7 | 433.7 | 429.0 | 419.3 | 321.6 |
| R2 | 850.5 | 749.9 | 673.1 | 655.2 | 641.5 | 622.0 | 622.1 | 607.7 | 492.7 |
| R3 | 851.7 | 871.5 | 817.8 | 798.4 | 787.5 | 767.1 | 747.8 | 743.3 | 616.7 |

Strand cost (CUDA0/CUDA1 ms): R0 324,525/280,088; R1 306,003/271,786; R2 226,334/211,519; R3
185,486/192,225. R3's curve is flat from c2 (871 -> 617); R0's decays 784 -> 308.

R2's CUDA0 strand is **226,334 ms across 10 chunks**, and its last chunk is the 534-token tail (4,683 ms):
**221,651 ms without it**, which is the like-for-like figure against R3's 185,486 ms over 9 chunks. The
ramp table above already excludes that tail (c9 is the 12,816-token chunk on every leg).

### 5.1 The internal 144,423-token generation in these walls (named)

Three of the leg slices contain a **second `serve: prompt 144,423 tokens` line**: O0 (in its warm request),
R2 and R3 (in their cold requests). It is not a client request. It is the host server's **reasoning-budget
wrap-up continuation** of the **0.1.45 `answer_room` cap** (`serve/server.py:222` `ANSWER_ROOM_MIN_CAP =
1024`, the cap at :6409-6415, the wrap-up at :6757; corrected 2026-11-29 from "server.py:5515", which is a
`time.sleep(0.5)`, and from "#123", whose `reasoning_budget_tokens` path is 2000 against a 512 cap and so
does not bind), the thinking hits that cap (512 of max_tokens 1024), the host asks
the model to wrap up, and then issues a **second native generation inside the same API request** whose
prompt is the first prompt plus the 530 thinking tokens: **143,893 + 530 = 144,423** (`144,405`/`143,888`
reused + `18`/`535` read; the draft ring is rewound to 143,888 for it).

| leg | slice | event prefill | event gen | event | residual | wall | wall without event |
|---|---|---:|---:|---:|---:|---:|---:|
| O0 | warm | 0.34 | 3.90 | 4.24 | 0.07 | 19.75 | 15.51 |
| R0 | cold | - | - | 0 | 0.09 | 389.67 | 389.67 |
| R1 | cold | - | - | 0 | 0.09 | 366.15 | 366.15 |
| R2 | cold | 9.83 | 6.86 | **20.00** (16.69 + its 3.32 park) | 0.118 | 306.01 | **286.00** |
| R3 | cold | 0.36 | 4.57 | **4.93** | 0.12 | 265.93 | **261.00** |

R3's event cost only 4.93 s because its prefix was already cached (0.36 s re-read); R2 had to re-read 535
tokens at 54.4 tok/s (9.83 s). Both rounds' walls are **thinking walls** - production traffic that does not
pin the thinking off pays this shape of cost.

R2's cold slice carries **two** disk-park lines - the cold conversation's 3.3214 s and the event
conversation's own 3.3165 s (144,700 tokens) - and only the first was counted at first, which is why the
earlier residual read 3.44 s there and 0.12 s everywhere else. With both parks in: 267.746 + 14.818 +
3.3214 + 3.3165 + 16.688 = 305.890 s against a wall of 306.008 s, residual **0.118 s**, matching every other
leg. So the event costs **20.00 s**, and **R2 event-free is 286.0 s - R3 vs R2 is -8.74 % of wall** (not
289.3 s / -9.8 %). An earlier draft claimed this was 'the same measurement counted either side of the
residual'; it is not - the park is a distinct 3.3 s term of the event.

It is a lottery, not a constant: it fires only when the thinking actually reaches 512 tokens, which is why
R0 and R1 have none. The switch that removes it is the driver's, not the engine's: the parity body sent a
top-level `enable_thinking: false`, which the OpenAI frontend does not read (`serve/frontend.py` reads
`chat_template_kwargs`), while `reasoning_effort: low` was read and keeps thinking on. Round 3 pins
`{"chat_template_kwargs": {"enable_thinking": false}, "reasoning_effort": "none"}` and the event is gone:
one `serve: prompt` per request, prompt 143,865 tokens.

## 6. Cost of the window (R3) and of the hard pin

- R3 vs R2: warm **37.37 s vs 16.83 s**. Both prompt and decode are normal in it (prompt 207 ms, 176
  windows at 76.95 ms), and the log shows a **535-token re-read at 9.65 s (55.4 tok/s)** plus a second
  534-token chunk 10 - the tail path at window 8, unexplained in full (caveats).
- R2/R3 both log an extra **534-token chunk 10** (1,174 / 600 experts): +1.44 GiB acquired on R2 vs R0,
  +0.13 GiB of it disk. Not a different prompt (same prompt sha); a prefill tail-plan detail.
- R3's CUDA1 disk **+5.7 % vs R2** = the duplicate misses window 8 is expected to cost; inside the +8 %
  bound the re-specified guard sets, so reported, not a stop.

## 7. Text and correctness

All five legs' probes are the same sha (**4bfca41d, 80 chars, identical within each boot**). The cold and
warm replies differ across legs in sha (each boot's own text) as before; no leg produced a refusal, an
empty reply, or a non-stop finish. 0 faults, 0 copy refusals.

**What that sha actually compares (corrected 2026-11-29, promotion review §5): thinking text, not
answers.** `probe_text.py` sends max_tokens 32 with `enable_thinking: false, reasoning_effort: low`;
the OpenAI frontend does not read the top-level `enable_thinking` and `reasoning_effort: low`
*enables* thinking, so every probe reply is `reasoning_content` truncated by the token cap (the host
says `the reply reached max tokens while still thinking, so it has no answer`, once per probe
request). "Identical" here means the engine reproduced its truncated thinking prefix across boots.
No probe in this series has ever compared two answers. Test debt: raise max_tokens above the thinking
block, or send the template body. Separately, the 2026-11-29 promotion window recorded one genuine
greedy divergence on the **first request after a leg** (1 in 8, wording differing from ~token 10),
which this window's probe sequence did not sample - see champion-promotion-2026-11-29.md §3.

## 8. Caveats

- **n=1 per arm.** -2.2 % (R1) is inside this box's noise; -36 % / -21.5 % (R2) and -13.1 % (R3) are not.
- O0's disk bytes are **not measurable** (old binary has no gpu= field and no pool split); the AB rests on
  wall/read/gen, which are the same instrument on both sides.
- **R2 carries an extra 534-token tail chunk** in its cold slice; its disk total is ~0.13 GiB high for it.
  This is why the routing fingerprint check flags R2: nine full chunks identical, plus the tail chunk.
- R3's warm row is an outlier for the reason in §6 and is not used for any verdict.
- The cap that bound (14.86-14.88 GiB) is the engine's own formula with both cards' rings charged; the
  review's 16.8 GiB number is not what ran, and the report says so rather than assuming the target was hit.
- The 18.15 GiB death vs the 14.88 GiB survival is **two boots**, not a sweep: the boundary between them
  is unmeasured.
- The index AB is one boot per side; the review's promotion bar asked for two each. It reproduces cleanly,
  but two more boots would make it the official rep.

## 9. Restore

Champion restored 11:43 through its prod launcher, `STRATA_PROD_HELPER_FILL_MIB=7500`,
`STRATA_PROD_BIN=run/champion-pin-20261128`, `STRATA_PROD_CONFIG=/mnt/srcds/Strata/prod-config-champion-20261128.json`,
`STRATA_PROD_WORK=/mnt/srcds/Strata/run/port0218-server` (both absolute - the launcher `cd`s to WORK first).

| check | value |
|---|---|
| engine | pid 1768172, sha256 **87d26778...b576b4** (the champion build) - the same binary O0 ran |
| helper | fill **3,934 slots / 7.32 GiB / 67 MiB free** (slots cap 4600, fill-mib cap 7500) |
| health | ok, max_context 262144, model swift-1.5-ud-iq3xxs-managed |
| faults | 0 |
| one completion | "What is 2 + 2?" -> **"2 + 2 = 4"**, finish=stop |

## 10. Artifacts

configs/{O0,R0,R1,R2,R3}.json + manifest.json (shas), make_configs.py, run_leg.sh, extract.py, plan.md;
logs/<KEY>.engine.log, <KEY>-identity.txt, <KEY>-run.log, <KEY>-probe.json, <KEY>-dec144k-text.json,
<KEY>-boot-cache.txt, <KEY>-pool-dump.txt, extract-<KEY>.txt, boot-<KEY>.{env,console}, pin.txt, pin-O0.txt;
records/<KEY>/<KEY>-dec144k.json + leg-window.json; samples/<KEY>.jsonl.
