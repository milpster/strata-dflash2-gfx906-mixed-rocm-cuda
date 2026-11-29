# Champion promotion 2026-11-29 - the R3 cold-fill tuple serves prod

Operator decision 2026-11-29 (15:1x): promote the round-3 tuple. Executed 15:20-15:31. The GPU
hold was lifted by the same decision, and the prod-down window is his authorization.

Corrections applied 2026-11-29 against the review (`bench/fault-va/out/review-tg-ab/review-promotion-2026-11-29.md`, `70cf4bb68d`) - **nine documentary fixes, promotion unchanged**:
the identity word (the cold-fill line matches R3c in every constitutive term but the fill wall,
10.5 vs 11.2 s); `381fa4c9`'s provenance (it exists - the CUDA *engine*, not a helper) and the
mislabelled journal line behind that error; the probe divergence re-diagnosed as a genuine greedy
divergence (1 in 8), not a truncation move; the **disk terms led in the sanity verdict** (205.30 /
198.46 GiB, the window-8 signature); the clean warm band (21.1-24.7 s) instead of R3's
event-inflated 37.4; the boot-cache check stated as numbers (1,829 MiB from R3c, inside the 2 GiB
rule; 2,505 from D, outside); the env-set wording (`exe`/`log` included); "no behaviour change" ->
"no measured effect"; the ldd check rewritten as the one that reproduces (`/proc/maps`, since bare
`ldd` resolves to 6.4.4); and the memory attribution corrected (swap does not consume MemAvailable -
it is co-tenants plus carried-in swap, with the tuple's RSS unchanged). Plus the rollback command
with its env triple, the round-2 (not round-3) R0/R1 reference, and the `2+2=4` reply body, now an
artifact.

Engine **6bb8a5067b8d2ae5e5086ee6a33e44c82c7fb45b68bacd4d25a8beb3a6bf5fbf**, helper
**9d16742d5f30e9c199989f27643ee434e7aec66407f02e5cec36355109ba57b2** (unchanged), config
`prod-config-champion-20261129.json`, :8009 only, every boot and stop through the on-disk
scripts as separate invocations.

## 1. The tuple, and what differs from the 2026-11-28 champion

| | 2026-11-28 champion | 2026-11-29 promoted |
|---|---|---|
| engine | 87d26778 (batch-4 F1) | **6bb8a506** (sized cold-fill cap, evictable pins, pool dump at every refill refusal) |
| helper | 9d16742d | 9d16742d (same file, re-pinned) |
| config | prod-config-champion-20261128.json | prod-config-champion-20261129.json |
| env | - | **+ STRATA_COLD_FILL=3, STRATA_POOL_READ_WINDOW=8** |
| measurement | - | + STRATA_PREFILL_TIMING=1, STRATA_DECODE_TIMING=1 |

The source is `0d0fa01a3f` in the `helper-ipc-diet` worktree (7 files: the cold-fill cap, the
evictable pins, the refusal dump); the two commits after it are journals and touch no source. The
pin is `run/champion-pin-20261129/` (`rpcw-hip/strata`, `rpcw-cuda/strata-expert-helper`,
`SHA256SUMS`).

**The library check, written as the one that reproduces** (a bare `ldd` does not): the binary carries
no RPATH, so bare `ldd` resolves all three to `/opt/rocm-6.4.4/lib` - a newer userspace this box
neither links nor runs against (7.2.4 is installed here too). The runtime
resolution must be read from the live process:

```
tr '\0' '\n' < /proc/<pid>/maps | grep -oE '/[^ ]*lib(hipblas|amdhip64|rocblas)\.so[^ ]*' | sort -u
  /opt/rocm-6.1.0/lib/libamdhip64.so.6.1.60100
  /opt/rocm-6.1.0/lib/libhipblas.so.2.1.60100
  /home/srcds/rocm-gfx906-xnack/lib/librocblas.so.4.1
```

That is the machine facts' expected pair plus the xnack rocblas, from the process itself. The
`LD_LIBRARY_PATH=/home/srcds/rocm-gfx906-xnack/lib:/opt/rocm-6.1.0/lib` in the boot environment is
what produces it; nothing loads from 6.4.4 at run time.

The config is the champion config plus **four env keys and two paths** — the four keys, and
`exe`/`log` repointed at the new pin and a new dated log. Nothing else differs: `make_prod_config.py`
allows exactly those three top-level keys (`exe`, `log`, `env`) and asserts every other key
byte-identical, refusing to write on any drift. The two timing keys are there because the verified
round-3 arms ran with them; they add event marks and per-chunk/per-window log paths
(`src/.../prefill.cpp:1691, 2363, 3359`) with **no measured effect at this resolution** — n=1 cannot
separate their cost, so this is an absence of evidence, not a proof of zero.
`prod-config-champion-20261128.json` is untouched (sha checked before and after).

## 2. Identity, from the boot's own lines

| item | value |
|---|---|
| engine sha (`/proc/PID/exe`) | 6bb8a5067b8d2ae5... |
| pool | pool_bytes=34359738368 usable_bytes=34335739904, read_window=8 |
| cold fill | cap **14.86 of 31.98 GiB** usable (lent 14.89 + ring 1.90 + blob 0.00 reserved, slack 325 MiB, requested 0, floor 325) |
| filled | **7,879 pairs = 14.86 GiB in 10.5 s (0 refused, 1 skipped)**, HARD pins |
| prompt-path borrows | CUDA0 4,024 slots (7.45 GiB); CUDA1 3,752 of 5,410 (7.44 GiB) |
| helper | preflight budget 7,527.2 MiB, **3,934 slots / 7.32 GiB**, free 41 MiB of 7,842 |
| health | ok, max_context 262,144 |

**The cold-fill line matches the R3c leg in every constitutive term, and differs in one number: the
fill wall, 10.5 s here against 11.2 s there** (an earlier draft said "character-identical", which that
duration contradicts). Cap 14.86 of 31.98 GiB, lent 14.89 + ring 1.90, slack 325, 7,879 pairs,
0 refused, 1 skipped: identical. Fill duration is I/O-bound and not a tuple property.

The expected "14.88 of 32.00" is the older formula's rounding of the same reserve; the arm that was
verified prints 14.86 of 31.98, and prod prints the same.

## 3. Completion and probe

One completion: `{"content": "2 + 2 = 4", "finish_reason": "stop"}`, 32 tokens, matching the
champion's own record. The reply body had no artifact at first (review 2026-11-29 §1); it is now
recorded at `bench/fault-va/out/promotion-20261129/logs/completion-2plus2.txt` together with the
engine and host log lines that corroborate it (`prompt 60 tokens ... 32 generated in 1431 ms`,
`done: 32 tokens in 3 s (22.4 tok/s) (stop)`).

**Probe: one divergence in the first pair, then six identical, and the cause is NOT the instrument.**
The first pair returned 83 and 80 characters; three repeats afterwards plus three more later all
returned `4bfca41d` at 80/80, the sha rounds 2 and 3 reported. An earlier draft called the cause a
truncation-point move inside the thinking block. That is **wrong**, and the two texts disprove it:

| run | text |
|---|---|
| 0 | The user wants me to reply with exactly **one specific sentence and nothing else. Let** |
| 1 | The user wants me to reply with exactly **the sentence "the pinned experts are the** |

A truncation point moves the *end* of one sentence; these diverge in **wording from about the tenth
token**. So this is a **genuine greedy divergence at temperature 0** on the **first request after the
measured leg**, 1 in 8 runs, and six later runs reproduced `4bfca41d`. Carried as an open **[U]** with
the hypothesis "cold-after-leg state" (the request comes after the leg has churned the page cache and
the helper's residency), not as a probe defect.

What remains true and is test debt: the probe compares **thinking text, not answers**. `probe_text.py`
sends max_tokens 32 with `enable_thinking: false, reasoning_effort: low`; the OpenAI frontend does not
read the top-level `enable_thinking`, and `reasoning_effort: low` *enables* thinking, so both texts are
`reasoning_content` and the host says, once per probe request, "the reply reached max tokens while
still thinking, so it has no answer". **No probe in this series, rounds 2 and 3 included, ever compared
answers** - their "5/5 identical" is this same quantity, and that correction is carried into the
round-2/3 records. Fix: max_tokens above the thinking block, or the template body.

Neither the divergence nor the probe's scope blocks the promotion: the promotion's evidence is the
sanity row and the engine's own lines. The 1-in-8 reproduction result does need a fresh window to
characterize, and it is the next non-fill item.

## 4. The same-day dec144k sanity row, against the round-3 band

`sanity1`: the round-3 request template (thinking off, sha 3a30fb4675c5), corpus dec144k
(sha 6559450...), max_tokens 1024, one cold request then the same prompt warm, 1 Hz sampler.

| term | measured | reference | verdict |
|---|---|---|---|
| **disk CUDA0** | **205.30 GiB** | R3c 202.50 / R2c 206.09 | **+1.38 % vs R3c, -0.38 % vs R2c** |
| **disk CUDA1** | **198.46 GiB** | R3c 198.19 / R2c 187.31 | **+0.14 % vs R3c, +5.95 % vs R2c** |
| cold prefill | 253,851 ms = 566.7 tok/s (143,865 read, **0 reused**) | 538.2 (R2c) / 584.7 (R3c) | between the arms |
| cold wall | 281.73 s | 271.7 (R3c) / 291.2 (R2c) / 296.3 (D) | between the arms |
| decomposition | 253.851 + 24.545 + 3.234 = 281.630 vs 281.729 wall | 0.1 s in every leg | **residual 0.099 s** |
| warm | 24.64 s (143,858 reused + 7 read in 275 ms, 793 gen) | clean band 21.1-24.7 s | top of band, gen-bound |

**The disk term is the identification, and it leads.** 205.30 / 198.46 GiB reproduces window 8's own
duplicate-read signature: R3c over R2c is **-1.74 % on CUDA0** and **+5.81 % on CUDA1**. This row
moves the same way - **-0.38 % on CUDA0** (window 8 still saves its re-reads) and **+5.95 % on
CUDA1** (it still pays the duplicate reads on the second strand). The promoted row carries the
signature on the strand where that arm pays and not on the one where it saves - which is what
`STRATA_POOL_READ_WINDOW=8` is supposed to do. That is stronger evidence than the read rate, because
disk is the judged term and it is stable to 0.2 % across boots.

Read and wall sit *between* the arms, not on R3c: 566.7 is 5.3 % above the window-1 boot (538.2) and
3.1 % below the window-8 boot (584.7). The 3.1 % is **larger than the =3 arm's 0.47 % three-boot
spread**, so this boot genuinely read slower than R3c - it is not noise, and this record does not
claim it landed on R3c. It is inside the sign-off band (535.7-584.7), and the disk terms carry the
window-8 signature that identifies the arm. One boot; a second would be needed to say whether the read
rate or the disk totals are the more repeatable witness for this tuple.

**Warm: 24.64 s is the top of the clean band, not "in band" against an inflated figure.** The clean
(non-event) warm walls are 21.1-24.7 s in round 3 (D 24.73, R3b 24.70, R2c 24.08, R3c 21.25; the
older round-1 arms are faster again at 16.8-17.0 s). R3's 37.4 s in round 2 was **event-inflated** and
was never a valid reference. 24.64 is at the band's top and is gen-bound: 21.1 s of its 24.6 s is
generation at 37.6 tok/s, and the 0.28 s "read" is cache. Nothing here is a read claim.

**Boot cache, against the 2 GiB rule:** the driver's first page-cache sample is 13,021 MiB, which is
**1,829 MiB from R3c (inside the rule)** and **2,505 MiB from D (outside it)**. So on the strictest
comparison this row started from a cooler cache than the arm it is matched to — and it is faster than
both window-1 arms (538.2 / 535.7 tok/s) with less cache, so the direction is benign, but the number
is stated rather than left unchecked. No `*-boot-cache.txt` was captured for this boot, so the
driver's first sample is the only admissibility value that exists here.

## 5. Does the thinking wrap-up fire on the promoted tuple?

**No, not on these rows.** `wrapup1` ran the **default prod body** (no template, so thinking on)
with the same corpus. The host logged "thinking capped at 512 of max_tokens 1024 to leave room
for the answer (budget 2000)", the model thought ~375 of 512 tokens, then answered, and each
request produced **one** generation ending `stop`:

| row | engine lines | finish |
|---|---|---|
| wrapup1 cold | 1 prompt line, 532 generated in 14,983 ms (35.5 tok/s) | `done: 532 tokens (stop)` |
| wrapup1 warm | 1 prompt line, 843 generated in 23,190 ms (36.4 tok/s) | `done: 843 tokens (stop)` |

No second native generation, so **no event cost: 0 s** here. The answer_room cap wraps only when the
thinking *reaches* it, so "no event at 375/473 of 512" is the expected behaviour, not a property of the
tuple. The event is a lottery on whether the thinking runs out of room: absent in R0/R1 in **round 2**
(an earlier draft said round 3), and the continuation path is live and visible on the 32-token probe
("the reply reached max tokens while still thinking, so it has no answer").

**The cold + thinking case is not a gap.** Round 2's **R3** leg is this tuple exactly — same binary,
same two knobs, cold, thinking on — at **265.93 s with a 4.93 s event**. So the case was measured; it
was not repeated here. And answer_room is untouched by the promotion, so the 20 s shape stays live for
any request whose thinking hits the cap; the promotion does not remove it. What is *not* measured is
this tuple's cold+thinking cost at a prompt where the thinking actually hits the cap — that is the
round-2 R3 number, at round-2's cache state, not a new one.

The row is **not** a cold row and its wall is not comparable: the prefix was still in the
conversation cache from `sanity1`, so the engine restored 143,888 tokens **from the disk checkpoint
in 20,769 ms** (counted in the engine's "read" at 0.2 tok/s) and read 5 tokens. Its 39.4 s wall is
that restore, not a prefill. Residual 0.086 s.

## 6. Memory beside the row, and the confound

| row | driver 1st page-cache sample MiB | max_rss MiB | min_avail MiB | max_swap MiB | VRAM CUDA0 / CUDA1 / helper MiB |
|---|---:|---:|---:|---:|---|
| sanity1 | 13,021 (end 7,374) | 37,105 | **9,267** | **4,414** | 16,358 / 16,265 / 7,801 |
| wrapup1 | 7,620 (end 7,696) | 36,457 | 9,504 | 4,407 | 16,365 / 16,269 / 7,801 |

The round-3 legs ran at min_avail 13,318-13,839 and max_swap 3,043. This window ran ~4 GiB lower on
available memory. **The earlier draft's explanation - "swap residue" - was wrong**, and the review is
right: swap-in-use does not consume MemAvailable. The gap is co-tenants plus a cooler page cache, not
the tuple:

- **swap is a plateau, not row pressure**: 4,414 MiB in the first row, 4,407 in the second, 4,374
  measured when these corrections were applied. It was carried in before the window and the rows added
  ~0 - a fact about the box, not a cost of the tuple.
- **~0.95 GiB** is `strata-vision` (952 MiB RSS, measured with these corrections), which the round-3
  window did not have.
- **~3.4 GiB** is the desktop, measured the same way: spotify 1,829 MiB, two bun processes 987 MiB,
  waterfox 537 MiB, plus the isolated processes those spawn.
- the remainder is a ~1.7 GiB lower page cache than the legs carried at their first sample.
- **the tuple costs nothing more**: peak RSS is 37,105 MiB here against 36,676-37,175 in the legs -
  the same number.

The earlier draft said 974 MiB and ~2 GiB; both are restated to what was measured, because the point is
arithmetic the operator can check. The co-tenant figures are snapshots at correction time; the row-time
figures stand in the table above.

**The binding constraint is VRAM, not RAM**: card2 is full - 2 MiB free when these corrections were
applied (282 MiB at review time; card3 99, card4 39 of 512, helper 391 of 8,192) - so a second
concurrent cold request cannot start whatever MemAvailable says. It is not a leak: the fill and the
prompt-path borrows account for the cards, and the rows added nothing (max VRAM 16,358 / 16,265 in
sanity1 against 16,365 / 16,269 in wrapup1). RAM margin is adequate for this lane and **thin as
policy**: the venue was signed off at 13.3 GiB and prod now runs at 9.3 GiB **with no stated floor**.
Recommended for the operator, not decided here: record an alarm at MemAvailable < 6 GiB, and decide on
`strata-vision` (stop it when idle, or own its ~1 GiB).

## 7. The outgoing tuple's last state (preserved)

Captured 15:20:17 before the stop: engine pid 1,487,513, `/proc/exe` = `87d26778...b576b4` (the
2026-11-28 champion), helper pid 1,486,741, health ok, context 262,144, fill 3,934 slots (7.32 GiB),
67 MiB free of 7,842. `run/champion-pin-20261128` is intact (`strata-engine` 87d26778,
`strata-expert-helper-patient` 9d16742d, both symlinks resolve) and
`prod-config-champion-20261128.json` is clean at `6f9f20c9`.

**Rollback is one boot only with its environment.** The launcher's defaults are the **2026-11-25**
tuple (`run/port0218-nohuge-bin` + `prod-config-port0218-userptr0.json`), so a bare launcher run is
not a rollback to 11-28. The exact block, as used:

```sh
./stop-all.sh                      # stop, verified quiet - separate invocation
STRATA_PROD_TREE=/mnt/srcds/Strata \
STRATA_PROD_WORK=/mnt/srcds/Strata/run/port0218-server \
STRATA_PROD_BIN=/mnt/srcds/Strata/run/champion-pin-20261128 \
STRATA_PROD_CONFIG=/mnt/srcds/Strata/prod-config-champion-20261128.json \
STRATA_PROD_HELPER_FILL_MIB=7500 \
  bash launch-prod-ud-iq3xxs-dflash-w4-q4_0-mixed.sh
```

Verify after boot: engine `87d26778`, helper 3,934 slots / 7.32 GiB, and the cold-fill line absent
(the 2026-11-28 tuple does not run `STRATA_COLD_FILL`); health ok, context 262,144.

## 8. Deviations, reported as they are

1. **Two boots, not one, and both measurement rows ran on the second.** The first (engine start
   15:21:23) verified identity but carried only the two knobs; the verified arms also ran
   `STRATA_PREFILL_TIMING`/`STRATA_DECODE_TIMING`, so prod was stopped and re-booted (engine start
   15:26:41, healthy 15:28:28). **Both the sanity row and the wrap-up row ran on the second boot** —
   the first boot produced no measurement at all. The log confirms the distinction: 0
   `prefill timing` lines before the second fill, 56 after. `logs/boot.log` is the first,
   `logs/boot2.log` the second.
2. **The helper reference "381fa4c9" is a mislabel, and the earlier draft's claim that it does not
   exist was wrong.** It does exist: `Strata-wt-helper-ipc/build-cuda-check/strata` is
   `381fa4c9e7203cf7…` — the **CUDA engine** build, not a helper. The CUDA helper rebuilt in that same
   check is `0fe06596…` and was **never promoted**. The journal line that caused this
   (`Strata-wt-helper-ipc/journal/coldfill-evictable-pins-2026-11-29.md:45`) reads "…381fa4c9…,
   strata-expert-helper rebuilt, 0 errors", which conflates the engine's digest with the helper's
   rebuild; the digest is the engine's. Promoting `9d16742d` is correct: it is the helper every
   round-2 and round-3 leg ran, it is what CHAMPION.json records, and the helper does not carry the
   changed pool strings. The journal line is corrected in place (commit c6c5c01353 on
   `helper-ipc-diet`).
3. **The probe divergence** in section 3 is a **genuine greedy divergence on the first request after
   the leg** (1 in 8), left open [U] with the cold-after-leg hypothesis - not an instrument artifact.
   The instrument defect is separate: the probe compares truncated thinking, never answers.
4. Nothing else deviated: every fault class 0, `pool at the refusal` 0, refusals 0, and the cold-fill
   line matching the verified leg in every constitutive term but the fill wall (10.5 vs 11.2 s).

## 9. Files

`bench/fault-va/out/promotion-20261129/`: `make_prod_config.py` (writes and asserts the config),
`sanity_row.sh`, `wrapup_row.sh`, `summarize_promotion.py` -> `summary.json` (every timing number
above, derived), `disk_and_cache.py` (the disk terms and boot-cache deltas, derived through the
round-2 extractor), `fix_champion_state.py` (this review's CHAMPION.json wording),
`records/sanity1`, `records/wrapup1`, `samples/`, and `logs/`: `boot.log`, `boot2.log`,
`identity-lines.txt`, `old-tuple-last-state.txt`, `completion-2plus2.txt`, `sanity-run.log`,
`wrapup-run.log`, and the probe files incl. the divergent `sanity1-probe.json`.
