# Review: champion promotion 2026-11-29 (R3 cold-fill tuple to prod)

Audit of `bench/fault-va/out/champion-promotion-2026-11-29.md` (3cdc35c806, config 0f19798c1f) and
`bench/fault-va/out/promotion-20261129/`, records/logs/env only; no GPU work, no :8009 traffic.
Tags: [M] measured, [D] derived, [S] source/config, [U] unknown.

## 0. Verdicts

| # | check | verdict |
|---|---|---|
| 1 | identity | **PASS [M]**, one word wrong: the cold-fill line is **not** character-identical to R3c's - it differs in the fill duration (**10.5 s vs 11.2 s**), everything constitutive matches. Independently confirmed live: pid 2624229, `/proc/2624229/exe` sha **6bb8a506**, env `COLD_FILL=3 / READ_WINDOW=8 / PREFILL_TIMING=1 / DECODE_TIMING=1 / RAM_BUDGET=36864`, helper 3,934 slots / 7.32 GiB / 41 MiB free, :8009 listening, server `--config prod-config-champion-20261129.json` |
| 2 | sanity row | **PASS, two gaps.** Read 566.7 tok/s and wall 281.73 s are in band and the decomposition closes (0.099 s). **The disk term - the primary judged term - is missing from the record**; recomputed it is CUDA0 **205.30** / CUDA1 **198.46 GiB**, i.e. **+1.38 % / +0.14 % vs R3c** and **-0.38 % / +5.95 % vs R2c**, which reproduces the window-8 duplicate-read signature exactly. Warm "in band" is quoted against R3's event-inflated 37.4 s; the clean warm band is 16.8-24.7 s and 24.64 sits at its top, explained by gen (21.1 s) |
| 3 | wrap-up did not fire | **PASS [M]**, consistent with the answer_room analysis: thinking capped at 512, reached **375** (cold) / **473** (warm), closed itself, one generation, `stop` - the continuation only fires when the cap is hit. Honestly scoped ("not on these rows"), and the path is shown live on the 16-token probe. One slip: "absent in R0/R1 in round **3**" - those are round-2 legs |
| 4 | memory | **Observation [M], attribution partly wrong [S].** Swap in use does not consume MemAvailable, so "swap residue" cannot explain the 4 GiB drop; the vision server (974 MiB RSS) explains ~1 GiB and the rest is the desktop (waterfox/spotify/2x bun) plus a leaner page cache. Swap is **flat** (row max 4,414, second row 4,407, now 4,388 MiB) so it is carried-in residue, not row pressure [D]. Margin is adequate for one request, but prod runs **4 GiB leaner than the venue it was signed off in** |
| 5 | deviations | **Two of three soundly handled, all disclosed.** (a) two boots verified: elog has two engine starts (15:21:23, 15:26:41), **0** `prefill timing` lines before the second fill, 56 after - boot1 really ran without the timing keys. (b) helper correction right in conclusion, **wrong in provenance**: 381fa4c9 **does exist** - it is `build-cuda-check/strata`, the **CUDA engine** build, not a helper; the helper rebuilt in that check is `0fe06596` and was never promoted. (c) probe: scoping right, **cause wrong** (section 5) |
| 6 | rollback | **Materials PASS [M], instruction incomplete.** 11-28 pin intact (strata-engine 87d26778, helper-patient 9d16742d, symlinks resolve), config 6f9f20c9 untouched, markers repointed. "Rollback is one boot" is only true with the env triple; the launcher's defaults are the **2026-11-25** tuple (section 6) |
| 7 | record | Four overreaches and four missing items (section 7). None changes the outcome |

## 1. Identity: what I verified, independently

| item | report | independent check |
|---|---|---|
| engine sha | 6bb8a506 | `sha256sum /proc/2624229/exe` = 6bb8a506... [M] |
| cold fill | cap 14.86/31.98, 7,879 pairs, 0 refused/1 skipped | boot line matches R3c in every term **except the fill wall (10.5 vs 11.2 s)** [M] |
| read_window | 8 | `read_window=8` in the pool store line, both boots; scratch 23,998,464 B [M] |
| helper | 3,934 slots / 7.32 GiB / 41 MiB free | helper log of the live boot [M] |
| runtime libs | hipblas/amdhip 6.1.0, rocblas xnack | `/proc/2624229/maps`: 6.1.0 + `rocm-gfx906-xnack/lib/librocblas.so.4.1` [M]. **Bare `ldd` resolves all three to /opt/rocm-6.4.4** - cite maps, not ldd, or the check is unreproducible |
| config delta | "four env keys and nothing else" | diff is 4 env keys **+ `exe` + `log`** (`make_prod_config.py` allows exactly those three top-level keys) [S] |
| completion | `2 + 2 = 4`, stop | host log has `done: 32 tokens ... (stop)` and the elog a 60-token prompt/32 gen; **the response body is in no artifact** [U] |

## 2. The sanity row against the arms

| leg | read ms | tok/s | wall s | gen ms | CUDA0 GiB | CUDA1 GiB |
|---|---:|---:|---:|---:|---:|---:|
| R2c (=3, window 1) | 267,318 | 538.2 | 291.18 | 20,433 | 206.09 | 187.31 |
| **sanity1 (promoted)** | **253,851** | **566.7** | **281.73** | 24,545 | **205.30** | **198.46** |
| R3c (=3, window 8) | 246,039 | 584.7 | 271.69 | 22,225 | 202.50 | 198.19 |
| R3 (=3, window 8, round 2) | 245,498 | 586.1 | 265.93 | 12,063 | 202.19 | 198.49 |

[D] Residual 281.729 - (253.851 + 24.545 + 3.234 + 0) = **0.099 s**, same as every leg. [M] One prompt
line per request, 0 reused on the cold row, so no event and no restore.

The row is **3.1 % below the two window-8 boots on read and 5.3 % above the window-1 boots**, i.e. it
sits between the arms rather than on R3c. The report says so (line 80) but still calls the band
"535.7 (D) - 584.7 (R3c)", a band that mixes both arms. On disk it is unambiguous and better evidence
than the band: **CUDA0 within 1.4 % of R3c and CUDA1 +5.95 % over R2c**, the same duplicate-read
signature R3c shows over R2c (+5.81 %). That is the identification the record should lead with, and it
is the one number the record does not print.

## 3. The wrap-up: not fired, and what that does and does not mean

[M] One `serve: prompt` per request in both wrapup rows; `thinking: 375 of budget 512` then
`done: 532 tokens ... (stop)`; warm 473 then 843. The 0.1.45 answer_room cap wraps only when the
thinking *reaches* it, so "no event at 375/473" is the expected behaviour, not a property of the tuple.

Two things the record should say and does not:
1. The **cold + thinking** case is not a gap: round 2's R3 leg is the promoted tuple exactly (same
   binary, same two knobs, cold, thinking on) at 265.93 s with a 4.93 s event - so the case is measured,
   just in round 2.
2. answer_room is unchanged by the promotion, so the 20 s shape is still live for any request whose
   thinking hits the cap. The record scopes this correctly in prose ("the path exists ... did not trigger
   here"); the sentence "absent in R0/R1 in round 3" should read **round 2**.

## 4. Memory: the numbers are disclosed, the mechanism is not what it says

| row | min_avail | max_swap | max_rss | first cache | end cache |
|---|---:|---:|---:|---:|---:|
| round-3 venue | 13,318-13,839 | 3,043 | 36,676-37,175 | 14,751-15,526 | - |
| sanity1 | **9,267** | **4,414** | 37,105 | 13,021 | 7,374 |
| wrapup1 | 9,504 | 4,407 | 36,457 | 7,620 | 7,696 |

[M] The engine's peak RSS is unchanged (37.1 GiB), so the tuple costs no more than the arm. [D] Swap is a
plateau, not growth: 4,414 in the first row, 4,407 in the second, 4,388 now - so it was carried in and
the row added ~0. [S] But swap-in-use is **not** a MemAvailable consumer; the ~4 GiB gap is the vision
server (974 MiB measured now) plus the desktop (~2 GiB of browser/bun/spotify) plus a 1.7 GiB lower page
cache. The correct label is "carried-in swap + co-tenant processes", not "swap residue".

Margin for a 62 GiB box: **adequate for this lane, thin as a policy.** MemAvailable 9.27 GiB with 33.7 GiB
of pool mlocked and ~3 GiB free; a second concurrent cold request cannot start anyway (282 MiB VRAM free
on card2), so the binding constraint is VRAM, not RAM. What is missing is a stated floor: the venue had
13.3 GiB and prod has 9.3 GiB, and nothing in the record says what value is unacceptable. Recommend a
recorded alarm (MemAvailable < 6 GiB) and a decision on strata-vision (stop it when idle, or own the
1 GiB).

## 5. The probe divergence: right scope, wrong cause

[M] The probe texts are thinking, not answers (`The user wants me to reply with exactly...`), and the host
says `the reply reached max tokens while still thinking` 8 times - once per probe request. The scoping is
correct and important: "5/5 identical (4bfca41d)" in rounds 2-3 was the same quantity, so **no probe in
this series ever compared answers**. That correction should be carried into the round-2/3 records too.

[S] The **cause** does not hold. The two texts are not the same sentence truncated at different points;
they differ from roughly the tenth token:

| run | text (80-83 chars) |
|---|---|
| 0 | "The user wants me to reply with exactly **one specific sentence and nothing else. Let**" |
| 1 | "The user wants me to reply with exactly **the sentence "the pinned experts are the**" |

A truncation point moves the *end*, not the wording. So this is a genuine greedy divergence at
temperature 0 on the **first request after the measured leg**, and six later runs reproduced
`4bfca41d`. That is a real reproducibility result (1 in 8, first-request-shaped), and it should be
carried as an open [U] with a named hypothesis - cold-after-leg state, not test debt alone. The test debt
(max_tokens above the thinking block, or the template body) is still real and correctly named.

## 6. Rollback: materials good, command absent

[M] `run/champion-pin-20261128`: `strata-engine` 87d26778, `strata-expert-helper-patient` 9d16742d,
symlinks `rpcw-hip/strata -> ../strata-engine` and `rpcw-cuda/strata-expert-helper ->
../strata-expert-helper-patient` both resolve; `prod-config-champion-20261128.json` 6f9f20c9 is clean in
git and differs from the new config only in the 4 env keys, `exe` and `log`. So the old tuple boots
unmodified [M].

[S] But "rollback is one boot" needs the environment: `launch-prod-ud-iq3xxs-dflash-w4-q4_0-mixed.sh`
defaults to `run/port0218-nohuge-bin` + `prod-config-port0218-userptr0.json`, i.e. the **2026-11-25**
tuple. A bare launcher run is not a rollback to 11-28. The record (and CHAMPION.md) should carry the
four-line block it used: `STRATA_PROD_BIN=run/champion-pin-20261128`,
`STRATA_PROD_CONFIG=prod-config-champion-20261128.json`, `STRATA_PROD_HELPER_FILL_MIB=7500`,
`STRATA_PROD_WORK=run/port0218-server`, as one copy-paste command.

## 7. Corrections the record owes (none of them blocks the promotion)

1. "character-identical" / "byte-identical" cold-fill line -> **identical except the fill wall (10.5 vs
   11.2 s)**. Same fix in CHAMPION.md and CHAMPION.json `state`.
2. "381fa4c9 does not exist on this box" -> it exists: `Strata-wt-helper-ipc/build-cuda-check/strata`
   = 381fa4c9e7..., the **CUDA engine**; the CUDA helper rebuilt there is `0fe06596` and was never
   promoted. The journal line that caused the confusion ("CUDA side: build-cuda-check/strata sha256
   381fa4c9..., strata-expert-helper rebuilt") conflates the two: the digest is the engine's. Promote as
   `9d16742d` (**PASS** - it is the binary every round-2/3 leg ran, and the helper does not carry the
   changed pool strings) and fix the journal label.
3. "four env keys and nothing else" -> four env keys **plus `exe` and `log`**, as the writer script
   documents and asserts.
4. "the two timing keys ... change no behaviour" -> they add event marks and per-chunk/per-window log
   paths (`prefill.cpp:1691,2363,3359`). Say "no measured effect at this resolution" instead; the
   measured cost is not separable at n=1.
5. Add the **disk totals** of the sanity row (205.30 / 198.46 GiB) - the judged primary term.
6. Apply the **2 GiB boot-cache rule**: 13,021 MiB is 1,829 MiB from R3c (inside) and 2,505 MiB from D
   (outside). The row is faster than both window-1 arms with *less* cache, so the direction is benign -
   but say it rather than leave it unchecked. Note no `*-boot-cache.txt` was captured, so only the
   driver's first sample exists.
7. Warm row: cite the **clean** band (16.8-24.7 s), not R3's event-inflated 37.4 s.
8. Save the `2 + 2 = 4` response body; today the claim has no artifact.
9. Two slips: "absent in R0/R1 in round 3" (round 2); "two boots of the tuple, both rows" (both rows ran
   on the second boot; the two boots are identity-only and live).

Inherited, not new: the refusal dump is still unexercised (round-3 [D] stands), and `pool at the
refusal` = 0 here for the same structural reason - `MAX_MIB` is a ceiling and the cap already reserves
the lend.

## 8. Bottom line

The promotion **stands**. Independent checks confirm the serving identity end to end (sha, env, helper,
config, :8009), the sanity row is in band on read and - recomputed - on disk within 1.4 % of R3c with the
window-8 signature intact, the wrap-up correctly did not fire and is honestly scoped, the memory cost is
disclosed, and the rollback material is intact. The defects are documentary: one false identity word
("character-identical"), a misdiagnosed probe divergence, a wrong provenance for 381fa4c9, and four
missing numbers (disk totals, boot-cache comparison, clean warm band, the rollback command).
