# How to optimise serving on this box — 2026-11-25

**Status:** draft. Corrected after an adversarial review, after the W4 2×2 completed on
2026-11-26, and after both headline numbers were re-derived from the records. Every claim is
either cited to a log/record or labelled as unconfirmed static analysis, and §8 states what each
remaining item waits on. **Updated 2026-11-27:** the GPU fault's cause is found and its fix is
**promoted** by operator order (20:19–20:27), with the scope caveats in §9; §9 is rewritten around
`journal/fault-cause-2026-11-26.md` and keeps its earlier fault models only as marked history.
§1's attribution now includes the practical 240k workload.

Arms. **A** = fork engine 0.1.57 (binary `4b8251e9`, tree tip `564e1dbbea`, `run/fsclamp-bin`)
+ helper `9d16742d` + server tree `v0215`. **B** = upstream 0.2.18 port engine 0.1.64
(`15d330ea`, tip `db5bc3ab10`, `run/port0218-nohuge-bin`) + helper `58c3ae02` + server
`run/port0218-server`. The arm pins are **binary** sha256s, not commits.

---

## 1. Bottom line

1. **The pairing effect is real, it is asymmetric, and it shows in DECODE — not in prefill.**
   Corrected 2026-11-26 after the same cell produced two prefill figures 19 % apart:

   | engine | with its own server | with the other server | change (decode, request 0 / request 1) |
   |---|---|---|---|
   | **A engine 0.1.57** | 30.05 / 24.75 tok/s | **25.5 / 21.45** | **−15.1 % / −13.3 %** |
   | B engine 0.1.64 | 32.65 / 28.75 tok/s | 31.9 / 26.4 | −2.3 % / −8.2 % |

   The A-engine figures are **two reps that agree exactly** (25.5 and 25.5 on request 0) across
   boots whose swap differed by 11.7 GiB. The port engine barely notices the fork's server. So
   the fork engine loses ~15 % of its decode rate when the port's server drives it, and that is
   reproducible in a way the prefill numbers are not.


   **The gap is a rate difference at equal work, which is what makes the arena hypothesis
   credible.** Across all four of those legs the *work* is identical — 513 generated tokens and
   378/431 draft accepts on request 0, 162 and 104/149 on request 1, 545 and 355/550 on request 2:

   | leg | req 0 | req 1 | req 2 |
   |---|---|---|---|
   | A engine + v0215 (r1) | 30.1 tok/s | 24.7 | 28.7 |
   | A engine + v0215 (r2) | 30.0 tok/s | 24.8 | 28.4 |
   | A engine + port0218 (r1) | **25.5** | **21.8** | **24.9** |
   | A engine + port0218 (r2) | **25.5** | **21.1** | **25.6** |

   Same tokens, same accepts, same drafts offered: the port server costs a constant ~15 % of the
   decode rate and changes nothing about the work performed. An allocator/arena difference is
   precisely the class of cause that produces a constant factor with identical output, and it does
   **not** explain the prefill instability in the same cell — which is a further reason to treat
   the two measurements as separate questions.

   **Withdrawn: the −26.8 % prefill headline.** `W4-A-dec-r1` and `W4-A-dec-r2` are the *same*
   cell (A engine + port server) and they read 279.2 and 234.7 tok/s — 19 % apart, and the
   *slower* one is the clean-swap leg, the opposite of what the memory confound predicts. One
   reliable rep against a native mean is not a −26.8 % effect; it is an unstable cell.

   **Candidate mechanism, verified in source:** the port server sets `MALLOC_ARENA_MAX=2` for
   the engine child (`run/port0218-server/strata_control/childenv.py:22-28`, applied by
   `arena_env()` and `limit_own_arenas()`, `runtime.py:1657`), while the fork side never sets it
   anywhere (`strata_control/` and `v0215/` contain no reference).

   **Tested 2026-11-26 02:03 — the arena cap is real but minor.** One boot of the same cell with
   `MALLOC_ARENA_MAX=8` exported (an explicit value beats the server's 2; the engine's own
   `/proc/<pid>/environ` was read to prove it, and it carried 8):

   | request | native v0215 | port server, arena=2 | port server, **arena=8** | gap recovered |
   |---|---|---|---|---|
   | 0 (513 tokens, 378/431) | 30.0 tok/s | 25.5 | **26.4** | ~20 % |
   | 1 (162 tokens, 104/149) | 24.8 | 21.1–21.8 | **22.2** | ~23 % |
   | 2 (545 tokens, 355/550) | 28.6 | 24.9–25.6 | **26.3** | ~32 % |

   So the allocator is **one contributor, not the cause**: it accounts for roughly a fifth to a
   third of the ~15 % decode penalty, and ~10 % remains. Any plan that stops here would attribute
   the whole gap to a setting that explains a third of it. The remaining candidates are the server's
   own per-token work (it is the same tree that reads and re-serialises the stream) and the helper's
   interaction with a foreign server, neither of which is measured.

   One incidental observation, not a claim: this boot's prefill was 575.7 s (249.9 tok/s) against
   613.2 s (234.7) at the same cell with arena=2. That is the faster end of this cell's known 19 %
   spread, so it is consistent with the arena change helping prefill slightly *or* with the noise
   the cell already had.
2. **The 144k arm delta does not resolve — measured properly on 2026-11-26, not argued.**
   W5 ran 4 claims per arm interleaved, all inside a **1.9–2.2 GiB swap band** (the band W2 never
   held), and its own verdict is that no arm effect is resolvable:

   | arm | claim legs | median | within-arm spread |
   |---|---|---|---|
   | A | 254.2, 256.2, 259.5 | **256.20** | 2.07 % |
   | B | 250.3, 250.7, 251.9, 253.5 | **251.30** | 1.27 % |
   | delta | | **−1.91 %** | **inside A's own spread** |

   Two things follow, and both matter more than the delta:

   * **The arm difference is not real at 144k.** −1.91 % with a 2.07 % spread on one arm is not a
     result; W2's −4.7 % was the same artefact measured with looser control.
   * **Both arms are ~20 % slower than W2 measured them** (A 320.6 → 256.2, B 305.6 → 251.3) while
     swapping *less* (1.9–2.2 GiB against W2's ~3 GiB). So the 20 % is not memory. It is the box
     or session state, and it means **W2's absolute rates cannot be compared with tonight's** —
     only within-session comparisons are valid. That is a stronger constraint than the swap
     correlation this report opened with.
3. **Memory state is a confound to record, not the explanation.** Across the eight pre-2×2 legs
   swap correlated with rate at **r = −0.90** (six legs under 9 GiB: 311.3 tok/s; two over:
   282.4), but both high-swap legs were later-session W4 legs, so swap and session were collinear
   and that correlation cannot separate them. W5 then ran the controlled version — 1.9–2.2 GiB
   throughout — and found **no arm effect at all** (item 2). So memory explained the *old* spread;
   what remains is a session-level shift affecting both arms equally. Every leg now reports its
   swap beside its rate, and a leg far outside the run's band is dropped rather than adjusted.
4. **My earlier W4 conclusion was wrong, and has now been replaced by a real one.** I had
   reported "B-engine+A-server 285.7" as a cross cell. Its boot record says
   `arm B, server_arm B`: it was a **native B control** booted under a cross-cell key, because
   `--server-arm` was never passed. `w4_finish.sh` now derives the server arm from the
   window's schedule (commit `f3ae1a25dd`), the two cross cells were re-run on 2026-11-26 at
   swap 0, and item 1 above is the result. The old claim is withdrawn; the new one is measured.
5. **The inter-turn gap is one FIXED charge per prefill run — not a slower re-read (corrected
   2026-11-26).** A costs 7.46/7.19 s per turn against B's 3.83/3.92 s, and the engine's trace
   locates it on one step: `read N tokens (batched)` takes **6,162/6,073 ms on A against
   2,764/2,657 ms on B**, while windows (~100–200 ms) and checkpoint save (0–9 ms) are noise.
   **But N is 94 and 113, not 2,052** — 2,052 is the *reused* count, and the earlier text read the
   reused count as the read count. Fitting every batched read in the four legs (12 per arm, three
   sizes; 24 is both arms) separates a constant from a per-token term:

   | arm | fit: ms = fixed + k × tokens (n = 6 reads: the four `r1`/`r2` legs) | at 94 tok | at 2,052 tok |
   |---|---|---|---|
   | A | **5,062 + 10.37** × tokens | 6,037 | 26,358 |
   | B | **1,687 + 9.93** × tokens | 2,620 | 22,055 |

   **Both fits, stated once (2026-11-27).** The table above is the two-reps-per-arm fit (n = 6 per
   arm). §3's fit uses **all 12** batched reads per arm — four at each of 94, 113 and 2,052 tokens,
   counted in `logs/W2t-*.engine.log` — and gives **5,043 + 10.38** and **1,749 + 9.90**, i.e.
   **3,294 ms** of fixed charge. The two agree on the shape; the **12-read fit is the operative
   one**, and it is what §3, §6 row 9 and the TTFT closure use.

   So A pays **~3.4 s more of fixed cost** and only **0.44 ms/token** more (4.4 %). The fixed term is
   **~78 % of the A−B gap at 2,052 tokens and ~99 % of it at 94**. Two honest limits on that
   decomposition: its intercept is **pinned by the single 2,052-token point**, and it is an
   *effective* offset rather than a constant of nature — B's own pp2k→pp8k pair fits a 19.5 s offset
   at 3.2 ms/token, so the offset is state-dependent. What proves the charge repeats **per run** is
   not the fit but A's two consecutive short reads inside one process (6,162 → 6,073 ms, same work). The prefix is never re-read
   (`2052 reused`); what costs seconds is the compute of the *fresh suffix*, which below the
   1,024-token stream floor is a staged walk whose cost saturates near 100 tokens — 94 tokens
   already route ~84 % of each layer's expert set, so it cannot be amortised over so short a read.
   Not checkpointing, not eviction, and **not** a disk restore (no W2 engine log carries a
   conversation-cache restore line). Which kernel path makes A's fixed charge 3.3 s larger is the
   open question at §6 row 9.
6. **Both remaining engine axes favour B, and both are now measured rather than assumed.**
   W6 disabled B's own int8 kernels (the pass criterion being the boot line changing to the FP16
   path): it costs B **−6.5 % on pp2k, −2.3 % on pp8k, −7.5 % at 144k**. W7 gave B arm A's larger
   dense residency (301 matrices / 2,331.54 MiB instead of 188 / 1,474.17 MiB, again proven from
   the boot line): it costs B **~11 % at 144k**. So B's int8 kernels and its stage-weight trimming
   are both *advantages*, and neither axis can explain an A win anywhere.
7. **B's TTFT advantage is real, and it is a different window from the one the mechanism was
   measured in (corrected 2026-11-26).** The largest figure, **A 23.16 s against B 15.66 s,
   −32.40 %** (ranges 23.14–23.18 / 15.64–15.67), is **W2b** `r3`/`r4`. The window that carries the
   trace is **W2t**, and its own turn-1 gap is smaller and much tighter: **28.72 s against 24.40 s,
   −15.1 %** across three reps each (28.63/28.76/28.72 against 24.30/24.40/24.40). Both are
   measurements; the −32.40 % must not be attributed to the W2t legs.

   **The mechanism is not a re-read either.** Turn 1 reuses nothing (`2057 tokens = 0 reused` on
   every leg), so nothing can be re-read. The mechanism is item 5's per-run charge, and it closes
   exactly: **3,294 ms fixed + 0.48 ms × 2,057 = 4.28 s**, against W2t's measured turn-1 gap of
   28.76 − 24.40 = **4.36 s**.
8. **Where the time goes is now measured, and it is the down-projection GEMM (§10).** Window 13
   (two cold 58k reads, timing on) puts 79.7 / 81.3 % of the read wall in CUDA0's chunk loop, inside
   which **gemm down is 63.1 / 71.5 %**; the copy stall is 2.7 / 2.5 % there but **22.8–49.6 %** on
   CUDA1's chunks. Window 16's independent spans put the expert block at **75.5 / 82.6 %** of the
   producer loop (§10.6). The structural cause is the prompt path's **7.45 GiB slot loan**, which
   leaves 1,353 of 9,125 expert pairs resident and streams ~49 GB per chunk. The next targets, each
   with its test, are §10.8.

### Attribution, metric by metric (added 2026-11-27)

What the recorded windows attribute, and what they do not. No figure here is new; each is the
one already measured in §1–§5, with the window that produced it.

| metric | attribution | evidence | not established — and the measurement that would close it |
|---|---|---|---|
| **144k prefill** | **no arm effect** — the delta is inside A's own spread | W5, 4 claims per arm scheduled (A `r4` lost to a fault) in a 1.9–2.2 GiB band: −1.91 % against 2.07 % (§1 item 2, `journal/session-2026-11-26-overnight.md`) | nothing, for the arm question. **How B's internally-measured advantages (int8 7.5 %, trim ~11 %, §1 item 6) coexist with a null arm delta is not established**: they are B-against-B deltas and are not additive. One cell with both knobs switched on B, in one band, would price the pair; A cannot take B's kernels, so an arm sum stays unverifiable |
| **short prefill (pp2k/pp8k)** | B reads faster in **every** leg (≈84/182 against A's ≈72/161) | W2b + W2, §6 row 5; counts unequal (A=4, B=3) so the runner prints no delta | a **claimable** delta and its mechanism: one boot of `STRATA_EXPERT_I8=0` on B at the short shape (§6 row 9 / §8 A8), plus `STRATA_PREFILL_TIMING=1` on A (§6 row 9b) |
| **TTFT, turn 1** | **B faster**, and the mechanism is located: a **fixed charge per prefill run**, not a slower re-read | **−32.40 %** at 2 v 2, W2b r3/r4: A 23.16 s against B 15.66 s (23.14–23.18 / 15.64–15.67); W2t's own 3 v 3 gap −15.1 % (28.72 against 24.40). 3,294 + 0.48 × 2,057 = 4.28 s against 4.36 s measured (§1 item 7) | **which kernel path** makes A's constant ~3.3 s larger — §6 row 9b, unconfirmed static analysis. W6 bounds the missing int8 kernels at ~40 % of it and has no ~100-token shape |
| **inter-turn (~100-token continuation)** | same fixed charge as TTFT: the fresh suffix's batched read, A 6.16/6.07 s against B 2.76/2.66 s | W2t `STRATA_TRACE`; client-side A 7.46/7.19 s against B 3.83/3.92 s (§3) | **part-closed 2026-11-27:** a 240k continuation now measures its 535 new tokens at **45.7 tok/s** (staged), but 535 new tokens is not ~100, so the short-chunk share at the A/B shape is still unmeasured. The A8 inter-turn leg remains the measurement |
| **practical 240k workload** (production-shaped) | cold 240k **324.1 / 325.5 tok/s staged** against **319.9 direct** — indistinguishable within single-leg noise; TG **25.6 / 24.5 / 25.9 tok/s** at 514 generated; the continuation reuses 239,388 tokens and reads 535 new ones at **45.7 tok/s** | `bench/fault-va/out/tg-ab/20261127-193112.{md,json}`; engine judge lines in `bench/fault-va/out/tg-ab/boots/20261127-193112-*/logs/ptrguard-*.engine.log` (§9 *Practical workload*) | the **paired harness comparison**: the run closed INCOMPLETE (0 pairs formed — the 512-token thinking cap splits one read into a cold prefill plus a KV-reusing answer, so it writes two judge lines; window-check fix queued; boot 4 refused by the 40 GiB disk gate), so the price rests on one staged/direct pair, not a sample |
| **TG / decode** | **not attributable.** Every W2 decode figure is 512–545 generated tokens against the contract's 1,000-token floor (§7), and W4's pairing signal (30.05/24.75 against 25.5/21.45 on requests 0/1) is at 162–545 tokens, not a TG rate | W4 2×2 (§1 item 1); W8 at 58k is **A n=1** (1,201 at 24.7–24.8) against **B n=2** (1,538 at 27.8–27.9), §6 row 3 | **one more A claim rep at 58k with `max_tokens 2048`**, to reach 2 v 2 at ≥1,000 generated tokens. A **256-token decode comparison** would describe the per-token split at equal work, but at 256 tokens it is even further below the floor and can never become a TG claim |
| **the pairing (server) effect** | A's engine loses **~15 %** of decode under B's server and B's engine barely notices; the allocator accounts for **~20–32 %** of it | W4 cross cells at swap 0, arena boot (§1 item 1) | the **remaining ~10 %**: one boot of the same W4 cell with the next candidate (server-side per-token work), §6 row 10 |

---

## 2. The cold 144k prefill legs of W2 and W4 (ten, incl. both W4 reps)

Cold means `0 reused` on the judge line. Rate is the engine's own
`prompt 143893 tokens = 0 reused + 143893 read in N ms` figure.

**Scope note, added 2026-11-27.** This table is the W2+W4 family only. W5's 144k claims
(03:14–04:48) and the W6/W7 144k legs (05:54–07:25) are **not** added to it — the report's own
rule is that absolute rates are comparable only inside one session and swap band, so those legs
are quoted inside their own windows (§1 items 2 and 6). The heading used to read "every cold 144k
prefill leg measured", which stopped being true once W5 and W6/W7 ran.

| leg | engine | server | prefill tok/s | max swap MiB | min avail MiB |
|---|---|---|---|---|---|
| W2-A-dec-r0 | A | A | 303.2 | 2,908 | 13,248 |
| W2-A-dec-r1 | A | A | **322.4** | 2,968 | 11,193 |
| W2-A-dec-r2 | A | A | **318.9** | 3,372 | 13,033 |
| W2-B-dec-r0 | B | B | 311.9 | 3,514 | 12,736 |
| W2-B-dec-r1 | B | B | 298.7 | **8,011** | 9,415 |
| W2-B-dec-r2 | B | B | **312.5** | 3,599 | 12,077 |
| W4-A-dec-r1 | A | **B** | 279.2 | **11,724** | 9,066 |
| W4-B-dec-r1 †| B | B | 285.7 | **13,808** | 10,158 |
| **W4-A-dec-r2** †† | **A** | **B** | **234.7** | **0** | 13,103 |
| **W4-B-dec-r2** | **B** | **A** | **285.8** | **0** | 11,857 |

† `W4-B-dec-r1` is a **native B control** booted under a cross-cell key (see item 4); it is not
a cross cell.

†† `W4-A-dec-r2` has **two readings in one engine log**, because the arena test later re-booted
the same key instead of using its own: **234.7 tok/s** at the port server's default
`MALLOC_ARENA_MAX=2` (the cross-cell figure this table cites) and **249.9 tok/s** at
`MALLOC_ARENA_MAX=8` (the arena leg). Both lines are in
`logs/W4-A-dec-r2.engine.log`; the *record* for that key now points at the arena leg, so a reader
who opens the JSON will see 249.9. That is a process defect worth naming: **a variant boot must
carry its own key**, or it silently replaces the result it is being compared against. The figure
this table needs is the 234.7 line, and it is still there. The two rows in bold are the genuine cross cells, added 2026-11-26 and both at
swap 0, which is why they carry the weight in item 1.

Claim legs (r1, r2 per arm, the contract's sample): A **320.65**, B **305.60**, delta **−4.7 %**.

| slice | n | mean tok/s | reads as |
|---|---|---|---|
| all legs under 9 GiB swap | 6 | **311.3** | the arms' normal band (all W2 legs) |
| all legs at/over 9 GiB swap | 2 | **282.4** | **−9.3 %**, but these are also the two later-session W4 legs, so this is "session", not necessarily "swap" |
| B claim legs, excluding the 8 GiB-swap leg | 1 | 312.5 | −2.5 % vs A, not −4.7 % |
| A engine vs B engine, **same server, same window** | 1 / 1 | 279.2 vs 285.7 | **B +2.3 %** |

`max_rss` is ~41 GiB in every leg, so the swap differences are **box state** (what else ran,
page cache, prior boots) rather than an arm property. That is the confound to control, and it
was not controlled in W2.

**What this means for every number below:** a prefill comparison is only interpretable inside
one swap band. Any future leg must report `max_swap_used_mib` beside its rate, and a leg over
~9 GiB is not comparable with the W2 baseline.

---

## 3. The inter-turn gap: a fixed charge per prefill run, not a re-read (corrected 2026-11-26)

Same three-turn shape, same conversation, both arms. **Both arms park and both evict at the
same 512 MiB ceiling** (`dropped 1 parked conversation to the disk tier`, A `:121`, B `:128`);
each leg evicts twice (`evictions=2`).

| turn | A (`W2-A-sht-r1`) | B (`W2-B-sht-r2`) |
|---|---|---|
| read after the drop | `2052 reused + 99 read in 6865 ms (14.4 tok/s)` `:124` | `2052 reused + 99 read in 3382 ms (29.3 tok/s)` `:124` |
| next turn | `2052 reused + 118 read in 6714 ms (17.6 tok/s)` `:128` | `2052 reused + 118 read in 3685 ms (32.0 tok/s)` `:131` |

Inter-turn mean over turns 2–3: **A 6.904 s, B 3.577 s** (`journal/w2-window-2026-11-24.md`).

**What the logs do not say.** `grep -c 'conversation cache: restored'` is **0 in all twelve
W2 engine logs**; the only "restored" lines concern a draft ring, not a snapshot. The prefix
was served from cache (`2052 reused`), which is why the cost is a 99-token continuation rather
than a snapshot read. So the 3.5 s gap is real and unexplained by anything currently logged.

**The instrument already exists and needs no code.** `STRATA_TRACE` makes the engine print, per
admission, exactly the decomposition this question needs (`src/program/generate.cpp:23493-23506`):

```
strata trace: admission of slot N: drain <ms>, prompt <ms> (read <ms>, windows <ms>,
  K checkpoint(s) <ms> = sync <ms> + save <ms> + evict <ms>, rest <ms>), first window <ms>,
  slot copy <ms>, slot freed <ms>, checkpoint copy <ms>
```

None of the twelve W2 boots had it set (`grep -c 'strata trace:'` = 0 in every log), which is why
the gap was unattributed. **It was run on 2026-11-26 and it names the term — but not the one this
section expected.** Windows are ~100–200 ms and checkpoint saves 0–9 ms on both arms, so eviction
bookkeeping is not the gap; the whole difference sits on `read N tokens (batched)`, the compute of
the fresh suffix. That step is 6,162/6,073 ms on A against 2,764/2,657 ms on B.

**The gap is a constant, not a rate.** The trace prints the number of tokens that step read, and it
is **94 and 113**, not 2,052: 2,052 is the *reused* count on the `prompt … = 2052 reused + 99 read`
line that follows. **Corrected 2026-11-27:** the fit below uses **12 batched reads per arm** — four
at each of 94, 113 and 2,052 tokens, counted in `logs/W2t-*.engine.log` (12 per arm; 24 is both
arms together, which an earlier version of this sentence wrongly called the fit's sample). Fitting
them:

| arm | fit ms = fixed + k × tokens | at 94 tok | at 2,052 tok | per-token, k |
|---|---|---|---|---|
| A | **5,043 + 10.38** × tokens | 6,019 ms | 26,346 ms | 10.38 ms |
| B | **1,749 + 9.90** × tokens | 2,680 ms | 22,069 ms | 9.90 ms |

A's per-token cost is within **4.6 %** of B's; it pays **3,294 ms more of fixed charge**. That fixed
term is 77 % of the A−B gap at 2,052 tokens and 99 % at 94, and it is what the 3.6 s client-side
inter-turn gap and W2t's 4.36 s turn-1 gap are made of. Two consequences:

* **"A re-reads the prefix 2.2× slower" is withdrawn.** Nothing re-reads the prefix — both arms
  report `2052 reused`, and neither log carries a conversation-cache restore line. The 2.2× ratio
  is real only between the *94-token* reads, and it is a ratio of largely constant costs.
* **A constant charge per prefill run cannot be amortised by a longer read**, which is why A loses
  most on short turns (TTFT, inter-turn) and least on the 144k prefills, where 3.3 s is 1.3 %.

**Why a fixed charge is physically plausible:** below the 1,024-token stream floor both engines take
the same staged walk, and a 94-token chunk already routes ~84 % of each layer's expert set (K=10,
512 experts; 1 − (1 − 10/512)^94 ≈ 0.84). The charge is therefore (distinct experts per layer) ×
(per-expert cost) — saturated by ~100 tokens, i.e. independent of read length. **What differs is the
kernels used on that walk**, and that is where the candidate cause sits: see §6 row 9. The
discriminating measurement is not another boot of A but `STRATA_EXPERT_I8=0` on B at the short
shape, since W6 already showed the knob binds.

**Do not** raise the ceiling on faith. The drop message prints resident bytes *after* eviction
(`src/program/generate.cpp:13497-13516`), so "294 + 375 MiB against 512" is not a working set;
the leg's own counters show **784 MiB for two parked snapshots** (`822624624` bytes, B `:127`),
and five conversations are parked per leg. A ceiling that removes the drop would need
**≥ 2 GiB**, and those snapshots are anonymous host memory (`generate.cpp:1499-1503`) — exactly
what Linux swaps on a box whose worst leg already used 8 GiB. Any such trial must report
`max_swap_used_mib` and must not run on a leg that is already swapping.

---

## 4. Sample size: what any future boot can and cannot buy

| design | minimum exact two-sided p | so it can |
|---|---|---|
| 2 v 2 (W2, today) | 0.33 | describe a direction |
| 3 v 3 | 0.10 | describe more tightly |
| 5 v 5 | 0.008 | **only here** can a claim be confirmatory |

Three boots per arm **cannot** produce a confirmatory result. What they can do is narrow the
range, which is what the short shapes need: at W2, B was n=1 on pp2k, pp8k and ttft3 because
`W2-B-sht-r1` died on a kernel ring timeout and GPU reset (`exit code -7`). **Superseded
2026-11-27:** W2b added B `r3`/`r4`, so B is now n=3 on pp2k and pp8k and ttft3 is 2 v 2
(§6 row 5; `bench/ab-v0210/rpcprof/out/port-ab-20261123/records/W2b-B-sht-r3/`,
`bench/ab-v0210/rpcprof/out/port-ab-20261123/records/W2b-B-sht-r4/`).

**One caveat on the ttft3 figures specifically, found while wiring a runner for them:** every
`ttft3` record in W2 carries `engine_sha256: None`, while its pp2k/pp8k siblings carry the
engine sha. The harness does not fail such a record — `engine_identity_problems()`
(`port_ab_legs.py:757-759`) calls it "informational only … a weaker record, not a failed one",
so historical windows are not retro-failed — but it does mean the 20.849 s vs 14.601 s and the
6.904 s vs 3.577 s were **unattributed to an engine**. They are a property of the pair and of the
boot's own log, nothing stronger. A future ttft3 delta needs new boots, which is exactly what the
`W2t` window provides.

**Closed 2026-11-27: the new boots did carry the sha.** Every `ttft3` record in `W2t` and `W2b`
names its engine — `4b8251e9…` on arm A and `15d330ea…` on arm B (for example
`bench/ab-v0210/rpcprof/out/port-ab-20261123/records/W2t-A-sht-r0/A-ttft3.json`,
`bench/ab-v0210/rpcprof/out/port-ab-20261123/records/W2b-B-sht-r3/B-ttft3.json`). So §1 item 7's 23.16 s
against 15.66 s and 28.72 s against 24.40 s **are** attributed to an engine; only W2's own
sha-less ttft3 rows stay a property of the pair, and they are history here.

---

## 5. Prefill: what differs, and what is still unexplained

**The mmq lead is dead — verified, not inferred.** Both arms run it off and say so:
`prefill mmq: off (env=0) [built=1]` (A) and `[built=0]` (B). `built()` is a compile-time link
property; B's lineage deleted the kernels and
`/mnt/srcds/Strata-wt-0218/engine/src/prefill/mmq_absent.cpp:19` is `bool built() { return
false; }`. With `env=0` on both sides the guard cannot affect timing, and a "size threshold"
on it would change nothing.

**What does differ** (`journal/prefill-static-diff-ab-2026-11-25.md`, UNCONFIRMED STATIC
ANALYSIS):

| axis | A | B | separable by |
|---|---|---|---|
| expert kernel class (mmq off) | FP16 dequant + GEMM (source only — **no boot line**) | own int8 dot kernels, `prompt kernels: … 48 of 48 layers on the int8 kernels` (boot line) | `STRATA_EXPERT_I8=0` on B, proved by that line changing |
| `trim_stage_weights` default | `false` (`src/program/generate.cpp:943`) | `true` (`engine/src/program/generate.cpp:1291`) | `--no-trim-stage-weights` on B |
| dense matrices resident | 301 (2,331.54 MiB) | 188 (1,474.17 MiB) | same leg, re-read |
| cache slots / resident experts | 4,951 / 9,125 | 5,739 / 11,149 | same leg, re-read |
| helper binary | `9d16742d` | `58c3ae02` | **not separable by any existing cell** |
| pool hugepage opt-in | absent | `STRATA_POOL_NOHUGEPAGE=1` | B-only; static diff dismisses it because `resident_pairs=0` in that window |
| spill tier | absent (flag not implemented) | `--conversation-spill-mib 0` | structural |

**Measured 2026-11-26 (W6): the kernel direction is in B's favour, and it is a few percent.**
Disabling B's own int8 kernels (so it takes the FP16 path, the pass criterion being the boot line
changing from `48 of 48 layers on the int8 kernels` to `48 of 48 layers on the FP16 path`) costs:

| shape | W6 FP16 path | B normal int8 | cost |
|---|---|---|---|
| pp2k | 79.0 (78.7, 79.2) | 84.4 | **−6.5 %** |
| pp8k | 178.2 (177.3, 179.2) | 182.4 | **−2.3 %** |
| dec144k | 232.6 (231.9, 233.2) | 251.3 | **−7.5 %** |

So B's int8 kernels are worth 2–7.5 % over the FP16 fallback, which is a real axis and it favours
B. It also retires the last version of the "B pays a kernel handicap" idea: B is not handicapped by
its kernels, it is helped by them, and the FP16 path A uses is the slower one.

**This is also the number that bounds §6 row 9b, and it is why that row is not closed.** pp2k is the
same shape as the 2,052-token batched read: at it, A is **19.4 % slower than B** (26,346 against
22,069 ms, §3), while removing B's int8 kernels costs **1.73 s of that 4.35 s gap — ~40 %**. So the
missing int8 expert kernels account for about two-fifths of A's deficit at that shape and no more;
**≈2.6 s (60 %) is some other part of A's fixed per-run charge.** W6 also has **no ~100-token
shape**, so it cannot bound the short-chunk share, and its legs carry no `strata trace:` lines. W6's logs carry no `strata trace:` lines, so
the fixed term cannot be read off them directly — the separating measurement is `STRATA_EXPERT_I8=0`
on B at the *short* shape, where the fixed term is 99 % of the gap instead of 77 %.

**Corrected 2026-11-27: there is no long-context deficit left to explain, and the two axis deltas
do not add up to a prediction.** W5 then measured the arm comparison properly — 4 claims/arm in a
1.9–2.2 GiB band, −1.91 % against A's own 2.07 % spread (§1 item 2) — so "B does not win there" is
now "neither arm wins there", and the 144k-specific candidates listed here (own-int8 per-layer
host work and group planning, the helper binary, memory state) have nothing left to explain.

What the two axes *do* say is narrower than the sentence they replaced. W6 and W7 are **B
against B**: switching B's int8 kernels off costs 7.5 % at 144k, and giving B A's dense residency
costs ~11 %. Both are B-internal worths, measured in the same 2.2 GiB band as W5's B claims. They
are not additive, and no cell puts both knobs on B beside A, so **no measurement decomposes the
absent arm delta into these axes** — that sum is not a decomposition, and treating it as one
would be a finding this report does not have.

### Where the prefill time actually goes (`STRATA_ENGINE_SPANS=1`, 2026-11-26)

The engine's own spans answer this directly. Numbers are the warmup boots
(`W3s-{A,B}-spans-r0`), from `engine_breakdown.py`; the *shares* are structural and do not
depend on the claim/warmup distinction.

| stage | A engine (0.1.57) | B engine (0.1.64) |
|---|---|---|
| **expert** (claiming layers, n=390) | **79.3 %** (603.60 s) | **78.5 %** (573.13 s) |
| **router** | 19.9 % (151.56 s) | 20.9 % (152.34 s) |
| — of which **barrier** | **99.7 % of router** (272.28 s) | 99.7 % (278.64 s) |
| attention | 0.3 % (2.47 s) | 0.2 % (1.68 s) |
| intake / tail per chunk | 709 µs / 17.9 ms | same order |
| post (peer-served half) | 81.6 % of non-claiming layers | 78.5 % |
| gdn layer median | 1,983.8 ms | 1,825.8 ms |

**Corrected 2026-11-26:** the first version of this table was tabulated from
`W3s-A-spans-r0.engine.log` **while that leg was still writing it** (the breakdown was run at
00:13; the leg's last judge line landed at 00:15:45), which is why it read 78.0/21.2/0.4 and gave
seconds that implied a 648.7 s base no slice of the finished log contains. The values above are
from the completed logs (624 span lines, 26 chunk lines, 15 pass lines). **The conclusion is
unchanged and in fact sharper:** expert dominates, router is almost entirely a barrier, and the
mix is the same in both engines.

Three conclusions, and they remove three earlier suspects:

1. **The expert path is the cost** (78.5–79.3 %), and the router is almost entirely a **barrier** —
   the engine is *waiting on its peer*, not computing. Chunking and PCIe staging are irrelevant:
   `intake_us` is 709 µs against a 28 s chunk.
2. **The stage mix is the same in both engines.** The arms differ in absolute per-layer cost
   (A's gdn layers median 1,983.8 ms against B's 1,825.8 ms — a 158 ms gap, not the 244 ms this
   paragraph first claimed from the partial log), not in where the time goes. So no tuning of
   chunk size or stream overlap can explain the pairing effect in §1.
3. **The instrumentation is not free, and it is not neutral between arms.** Uninstrumented, A
   leads (320.6 vs 305.6); instrumented, B leads (248.2 vs 260.2). A loses **22.6 %** to the
   spans and B **14.9 %**. So span *rates* must never be compared across engines — only span
   *shares*, which is what the table above uses.

**Measured 2026-11-27:** window 13's per-phase timings confirm and refine this picture — CUDA0's
loop is the critical path, the down product is 63.1 % of it, and the copy stall is a
consumer-stage, tail-chunk effect. §10 carries the breakdown, the structural cause and the plan.

---

## 6. Ranked actions

| # | Action | Why | Cost | Decides |
|---|---|---|---|---|
| 1 | ~~Test `MALLOC_ARENA_MAX`~~ **done — one contributor, not the cause** | arena=8 recovered only ~20–32 % of the −15.1 % decode gap (26.4 / 22.2 / 26.3 against 25.5 / 21.1–21.8 / 24.9–25.6) | done, one boot | the remaining ~10 % is **not** the allocator: the next candidates are the port server's own per-token work and its interaction with a foreign helper's engine, neither measured |
| 2 | ~~Run one ttft3 pair with `STRATA_TRACE=1`~~ **done 2026-11-26** | the gap is the batched **fresh-suffix** read: A 6.16/6.07 s against B 2.76/2.66 s, with checkpoints and windows negligible. The ~2.2× ratio on that step is real but is a ratio of largely constant costs, not a re-read (§3) | done | **the gap is a fixed charge, not a rate** — A 5,043 + 10.38 × tokens against B 1,749 + 9.90 (§3). The earlier "A re-reads the prefix 2.2× slower" is **withdrawn**: the trace's read is the 94-token fresh suffix and both arms report `2052 reused`. The next question is **which kernel path** makes A's constant ~3.3 s larger (§6 row 9b) |
| 3 | **A `max_tokens 2048` leg** — **done 2026-11-26; the sample is A=1, B=2 and the spare rep was spent** | 6 of 12 W2 legs produced **no TG number at all**: thinking is capped at 512 by the answer-room rule. The 2,048 cap works — B generated **1,538 tokens at 27.8–27.9 tok/s** on two claim reps, A **1,201 at 24.7–24.8** on one. A's second rep faulted, and so did the spare re-run at 13:39, so **2 v 2 was not reached within the budgeted spares**. W8's own claim note already says its rate is descriptive at n=2 | done | whether an A−B TG delta exists at 58k needs more boots, and each attempt is void at mode A's measured rate (10 in 55 cold 58k reads ≈ 18 %, §9) — **the missing measurement is one A claim rep with `max_tokens 2048`**. Both engines here are the pre-fix binary; the fixed binary (§9) is **not promoted**, so a 58k boot still runs the pre-fix refill path |
| 4 | ~~Establish the 144k noise floor~~ **done 2026-11-26 (W5)** | 4 claims/arm interleaved in a 1.9–2.2 GiB band: A 256.20 (spread 2.07 %), B 251.30 (1.27 %), delta −1.91 % **inside A's noise** | done | **no arm effect at 144k**, and both arms are ~20 % below W2's rates at *lower* swap — so the box/session state, not memory, sets the absolute level |
| 5 | ~~3 more B short boots~~ **done 2026-11-26 (W2b)** | B is now n=3 on pp2k/pp8k and 2 v 2 on ttft3, interleaved with A in one session. **ttft3 is the one equal-count shape: A 23.16 s against B 15.66 s, −32.40 %**, with ranges 23.14–23.18 and 15.64–15.67 — the tightest and largest effect in the whole dataset. pp2k/pp8k read B faster (≈84/182 against A's ≈72/161) but their counts are unequal (A=4, B=3) because one B boot was killed by a GPU reset, so the runner refuses to print a delta there | done | **B's short-shape and TTFT advantage is real and reproducible**; the pp2k/pp8k *sizes* remain descriptive |
| 6 | ~~`STRATA_EXPERT_I8=0` on B~~ **done 2026-11-26 (W6, `--check` PASS)** | the knob bound — the boot line changed from `48 of 48 layers on the int8 kernels` to `48 of 48 layers on the FP16 path` — and the FP16 fallback costs **pp2k −6.5 %, pp8k −2.3 %, dec144k −7.5 %** against B's normal int8 path | done | **B's own int8 kernels are genuinely faster than the FP16 path**, by 2–7.5 % depending on shape. So the kernel axis is real and in B's favour, and it does not explain A's advantage anywhere |
| 7 | ~~`--no-trim-stage-weights` on B~~ **done 2026-11-26 (W7, `--check` PASS)** | the flag bound: dense residency moved from B's default **188 matrices / 1,474.17 MiB to 301 / 2,331.54 MiB**, exactly arm A's set. Holding A's larger residency **costs B ~11 %** at 144k: 222.8 and 225.4 tok/s against its normal 251.3 | done | **B's trim default is a gain, not a handicap** — the freed ~857 MiB buys expert cache slots that are worth more than the dense weights. The residency half of the pair delta is B's advantage |
| 8 | ~~Helper swap leg~~ **closed — not worth a boot** | the two helpers are protocol-compatible (`kProtoVersion=2`, the wire headers byte-identical across lineages, no rebuild needed), and their telemetry on the same 144k shape is indistinguishable: identical 6.83 GiB fill, **0 timeouts, 0 CPU fallbacks** on all four legs, and prompt claims of 0.0996 % (A) vs 0.1392 % (B) of expert rows. A helper bounded at ≤0.14 % cannot explain a −26.8 % pairing penalty | a 3-boot check exists (~40 min) and its expected result is a null | nothing worth deciding |
| 9 | **A's 3,294 ms fixed charge per prefill run** (rank 2) — measured 2026-11-26, source diff done | the fit in §3 says the gap is a constant, not a rate: A 5,043 + 10.38 × tokens against B 1,749 + 9.90 × tokens, so per-token differs 4.6 % and the fixed term is 77 % of the gap at 2,052 tokens and 99 % at 94. It is what W2t's turn-1 gap is made of — 3,294 + 0.48 × 2,057 = 4.28 s against 4.36 s measured — and most of the inter-turn gap | **one boot**: `STRATA_EXPERT_I8=0` on B at the short shape (the knob binds — W6) | whether the largest measured effect in the dataset is a config fix or engine work |
| 9b | **Ranked candidates, unconfirmed** (repaired after review 2026-11-26): **(1)** A's sub-floor walk is serialised at ring depth 2 with **one stream wait per expert** — ~20,700 waits at 160–250 µs ≈ 3.3–5.2 s of staging-latency exposure, not FLOPs | the walk is identical on both arms (MMQ off); what differs is the wait structure and the kernels | **one boot**: `STRATA_PREFILL_TIMING=1` on A separates wait-copy / gather / host-grouping from dequant / GEMM (`STRATA_ENGINE_SPANS=1` also works; both strings verified in the A binary). Fallback `STRATA_PREFILL_MMQ=1`, void if `mmq::fits` declines on gfx906 | **(2)** ~1,236 fewer stage-1 pair matches, ≈1,040 extra expert blobs per run; **(3)** the missing int8 expert kernels, **capped at 1.0–1.7 s ≈ 40 % of the 4.35 s gap**. **Not a candidate:** a THP/pool-hugepage difference — A's binary has no `STRATA_POOL_NOHUGEPAGE` at all (0 strings against B's 2) and the fork already madvises NOHUGEPAGE at `src/core/expert_source.cpp:4039`, so setting it on A is a no-op that reads as a false negative. "A loads all 301 dense matrices per stage" is **unverified** — it comes from a total-only print |
| 10 | **The ~10 % of the decode gap the arena setting does not explain** | the arena cap recovered ~20–32 % of the −15.1 %; the remainder sits in the port server's own per-token work or its interaction with the helper, neither measured | 1 boot of the same W4 cell with the next candidate (server-side) | whether any of the pairing penalty is recoverable without touching the engine |

**Done since the first draft:** the W4 2×2 ran with the derived `--server-arm` on 2026-11-26
(cells at swap 0), which produced action 1 and replaced the earlier veto-only use of W4. **§10.8 is
the successor ranked list**, built on window 13's per-phase timings; the rows above are done or
superseded.

---

## 7. What not to do, and why

| Don't | Why |
|---|---|
| Read the 144k −4.7 % as an engine effect | A spans 1.1 %, B spans 4.5 %, the swap confound is 9 %, and the one clean same-server pairing favours **B** |
| Cite the 58k W1f sample as evidence about 144k | it is the `pp239k` **byte** name for a corpus that serves **58,423 tokens** — a *shorter* context, not longer; its within-arm spread (31 %) dwarfs every effect here |
| Treat `p = 1.00` as "no difference" | at 3 v 3 the minimum attainable is 0.10, and the suppressed median there was **−8.1 %**, in the same direction as the delta being dismissed |
| Report any W2 decode number as TG | 512–545 generated tokens against a 1,000 floor |
| Raise `--conversation-cache-ram-mib` to 1 GiB | the working set is ≥784 MiB for two snapshots and five park per leg; and the snapshots are swappable host memory |
| Chase mmq `built=` | both arms run mmq **off** (`env=0`) |
| Read the trace's read count as the reused count | `read 94 tokens (batched)` is the **fresh suffix**; `2052` is the *reused* count on the following line. Treating 2,052 as the read produced a "2.2× re-read" claim that the fixed+linear fit refutes — the per-token cost differs by 4.6 % |
| Attribute the A−B gap to the KV/prefix or a cache restore | the prefix is never re-read (`2052 reused` on both arms); no W2 log carries a conversation-cache restore line, and the cost sits on the fresh suffix's prefill |
| Re-open THP, mlock or relief re-ranking | all three retracted with evidence (`journal/fault-investigation-corrections-2026-11-24.md`) |
| Keep hunting the permission fault **as an env problem** | **Cause found 2026-11-27; the env is not it.** On this gfx906 build the pinned-staging path was compiled out, so expert refills copied straight from the RAM pool; the fix stages them through pinned memory and a pinned ring (§9, `journal/fault-cause-2026-11-26.md` *Root cause*, *The fix*). **Superseding the history in this row:** `HSA_USERPTR_FOR_PAGED_MEM=0` was verified present in the engine's own environ in every guarded run that recorded it (windows 1, 2, 4, 5, 6, same file), and the GPU still faulted on pool memory with it set (window 4), so it is neither the fix nor a mitigation, and the `b7d46f9f80` promotion is superseded rather than merely under-evidenced. The earlier withdrawal text stays as written: it was promoted on **10/10 clean cold 58k boots** against a 4-in-9 baseline (P=0.003), that evidence was **ten reads inside one boot** and separates nothing, and at boot level there was no demonstrated benefit (2 of 6 boots faulted with it, 4 of 19 without, Fisher p ≈ 0.6) |

---

## 8. State of every item — what is ready, and what it waits on

Everything below needs the GPU to itself, which means **prod down**. Nothing here waits on code
any more, except where the "waits on" column says so. **Updated 2026-11-27:** the fault fix is
**promoted** — prod serves `run/staged-fix-pin` (§9) — so a window that needs the pre-fix refill
path must pin its own pre-fix binary, and every rate in this report was measured on the A/B arm
pins listed at the top — **except the practical 240k row (§9)**, whose staged legs ran on
`20b86c87…` (now the promoted engine) and whose direct leg ran on the pre-fix `c21bba2c…`.

| # | Item | State | Waits on |
|---|---|---|---|
| A1 | `MALLOC_ARENA_MAX=8` (rank 1) | **done 2026-11-26** — recovers ~20–32 % of the decode gap, so it is one contributor, not the cause (§1 item 1) | — |
| A2 | ttft3 with `STRATA_TRACE=1` (`W2t`) | **done 2026-11-26** — the gap is the batched read, and its fixed term is 3,294 ms per run (§3) | — |
| A3 | TG at 2,048 tokens (`W3t`) | **done** — the cap reaches 2,048 and the floor is clear; the claim sample was lost to a fault (§6 row 3) | **one more A claim rep at 58k** with `max_tokens 2048` if a 2 v 2 TG rate is wanted; on the pre-fix arm binaries it still carries mode A's per-read risk |
| A4 | 144k noise floor (`W5`) | **done** — no arm effect, 1.9–2.2 GiB band (§1 item 2) | — |
| A5 | B short shapes to n=3 (`W2b`) | **done** — ttft3 at 2 v 2, −32.40 % (§1 item 7) | — |
| A6 | 58k measurement (`W8`) | **done** — 2 of 6 boots faulted with the env on, and a 13:39 spare rep (the same key re-run) also faulted, so A's claim sample stays **1** against B's **2**; mode **A** settled (§9, decision sheet) | — for a decision. **Updated 2026-11-27:** the fix is promoted for prod; the A/B arms this item measured still run their pinned pre-fix binaries, so a window on them still exercises the pre-fix refill path (§9) |
| A7 | `STRATA_EXPERT_I8=0` / `--no-trim-stage-weights` (`W6`, `W7`) | **done** — both knobs bind, and both favour B (§1 item 6) | — |
| **A8** | **`STRATA_EXPERT_I8=0` on B at the SHORT shape** (rank 9) | **not run** — one boot; the knob already proved to bind under `W6`. It is the only measurement that separates the int8 kernels' share from the ~2.6 s of A's fixed charge they do not explain (§5), and it must include an **inter-turn leg** so the ~100-token continuation is covered, which W6's pp2k legs are not | prod down |
| — | **the fault fix** (`2c0491368c` + `5f0ddfcd30`) | **promoted 2026-11-27** — prod serves `run/staged-fix-pin` (`20b86c87`, helper `9d16742d`); evidence is windows 9/10/11/12 — **12 cold reads each, 0 faults** (W9 on `5241c3d1…` guard on; W10/W11/W12 on `20b86c87…` guard on/off/off) — plus 2 clean **staged** 240k legs (and the pre-fix direct leg) and the promotion boot; the 48 is a count of observations, not a denominator (§9; fault journal *Promotion*; `ENGINE-PIN.txt` line 107) | the **paired staged-vs-direct price**: the 2026-11-27 practical run closed INCOMPLETE (0 pairs, window-check defect queued, boot 4 disk-gated). Open families stay in §9: two pre-fix unguarded faults, `fill_slot`, the ring caveats, boot-stage `strata verify` faults |
| — | **W4 cells 3–4** | **done 2026-11-26** | — |
| — | **W3s span pair** | **done, but no claim leg** — A r1 faulted, B r1 was refused by the gate | a re-run; it is a 58k boot, so it carries mode A's per-read risk (§9) unless the staged-fill fix is promoted first |
| — | **restore-path instrumentation** | **not needed** — `STRATA_TRACE` already prints the decomposition (§3) | — |

The order the queue runs in is in `journal/measurement-queue-2026-11-26.md`, with the prod-down
boundary and the four pre-window conditions written out.

---

## 9. The fault: the staging path was compiled out on gfx906 (2026-11-27 — cause found)

**Status: cause found, fix validated, and now promoted** (operator order, 2026-11-27 20:19–20:27).
The promotion's scope is narrower than "fixed": the promoted engine is the **fork lineage, not the
0.2.18 port build**, and the project's ~30-clean-read bar was **not met in a single comparable
class**. The 48 clean cold 58k reads are **four separate 12-read observations, not a denominator**:
window 9 (12, `5241c3d1…`, guard on), window 10 (12, `20b86c87…`, guard on), window 11 (12,
`20b86c87…`, guard off) and window 12 (12, `20b86c87…`, guard off) — **no single class reaches
30** — plus 2 clean **staged** 240k legs (and the pre-fix direct leg) and the promotion boot. The
two pre-fix unguarded faults and the boot-stage faults remain unexplained. The clean windows
**support** the staged fix; they are **not proof that every crash class is eradicated**. The record
lives in `journal/fault-cause-2026-11-26.md` (*Root cause*, *The fix*, *Window 9*, *Window 10*,
*Window 11*, *Window 12*, *Promotion*, *The practical 240k + 1024 A/B*) and in
`bench/fault-va/out/diag/ENGINE-PIN.txt` (line 107), and is **not duplicated here** — this section
states the conclusion and points at it. What follows the divider is the 2026-11-26 record, kept as
written so the trail stays legible, with its mechanism sentences marked superseded.

### The cause

This box compiles the engine with `-DSTRATA_HIP_GFX906` and **not** `-DSTRATA_USE_HIP`
(`build-906/CMakeCache.txt`). At commit `1bf637d4bc`, `src/core/expert_cache.cpp` guarded the
pinned-staging path with `#if defined(STRATA_USE_HIP)` alone — the `blocking_staging_` allocation,
its callers in `open()`/`open_sized()`, its free in `close()`, and the staged body of
`fill_slot_blocking`. On gfx906 that buffer was therefore **never allocated**, and
`fill_slot_blocking` compiled the `#else`: a synchronous **direct**
`cudaMemcpy(dst, host_blob, n, cudaMemcpyHostToDevice)` out of the engine's RAM pool.
`fill_slot_queued` and `fill_slot_queued_parts` were direct `cudaMemcpyAsync` from the pool as
well.

**So expert refills copied straight from the RAM pool**, which is exactly why the GPU held an
address inside it. That also settles the two things the 2026-11-26 models could not: why
`STRATA_REFILL_BLOCKING=1` changed nothing (it selected a path whose difference had been compiled
out — the validation arms' equal read cost and equal fault behaviour both follow), and why every
fault address landed in the 32 GiB pool and not in a device mapping.

### The fix

`2c0491368c` widens every staging guard to
`#if defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906)`. Pinned staging is now allocated once at
`open()` (2,176,000 B per cache), and queued fills stage through a **pinned ring**: depth
`STRATA_REFILL_RING` (default **8**, clamp 1–64), 8 × 2,176,000 B ≈ 16.6 MiB, allocated lazily, a
slot reused only after an event recorded on the same stream completes — ≈18.7 MiB pinned per cache
in total. `5f0ddfcd30` repairs the ring. The change was reviewed and approved independently, with
three caveats recorded for the queued path: `queued_ring_record` swallows a `cudaEventRecord`
failure and leaves the slot marked free; `queued_ring_parts` can return false mid-loop with earlier
pieces in flight and no event; and `fill_slot` (`expert_source.cpp:5599`, the R4 hit-admit decode
fill) still copies directly from a `PoolLease` on a non-legacy stream, with 0 hits so far.

### Evidence: three diagnostic windows, kept as three separate observations

| window | path | engine | cold reads | faults |
|---|---|---|---|---|
| 9 (guard on, staged blocking) | `bench/fault-va/out/diag/validation/20261127-014500.{md,json}` | `5241c3d1…` | 12 | **0** |
| 10 (guard on, default queued ring) | `bench/fault-va/out/diag/validation/20261127-032000.{md,json}` | `20b86c87…` | 12 | **0** |
| 12 (guard off, default staged path) | `bench/fault-va/out/diag/validation/20261127-163000.{md,json}` | `20b86c87…` | 12 | **0** |

**Three windows, three 0/12 observations.** Every read was cold (`0 reused`), every boot
`complete True` / `harness_rc 0`, and window 12 closed at 17:18:07 with 4/4 boots clean. Window 10
ran the **default** queued path — 23,316 `queued_staged` fills per boot and zero ring notices — so
the new default has been exercised, not only the switch. Window 12 ran that same default with the
guard **off**, so it carries no guard lines by construction (`bench/fault-va/out/window12-analysis.md`).

**The counts are not pooled, and no probability is computed from them (corrected 2026-11-27).**
Windows 9/10 and 12 are different guard/clock classes, and reads inside one boot share a pool, a
cache state and a warm-up, so they are correlated rather than independent draws. An earlier version
of this paragraph summed 24 reads and quoted "≈3.5 % by chance" (0.87²⁴); that arithmetic is
**withdrawn** for both reasons, as is the "≈1.5 % at 30 reads" extrapolation. The project's
~30-clean-read bar is still not met by any **single** window. For scale, the same window type on the
pre-fix binary (window 8, guard on and the same switch) faulted once, 1 fault in 9 reads by the
engine logs.

These are **diagnostic windows, not measurement legs**. They count **cold reads**, not boot events,
and they support the staged fix without proving that every crash class is eradicated (status line
above, and the open list below).

### Speed is not established

| configuration | engine | read tps | per-leg min available | max swap |
|---|---|---:|---:|---:|
| guard off, direct copy (historical control `20261126-212400`) | `083942f6…` | **212.7** | 11,550–12,080 MiB | 2,785 MiB |
| guard off, default staged path (window 11, `20261127-142500`) | `20b86c87…` | **190.6** | 6,552 MiB | 4,170 MiB |
| guard off, default staged path (window 12, `20261127-163000`) | `20b86c87…` | **263.5** | **8,237** MiB | **5,714 MiB** |

**No row-to-row comparison in that table is a speed result, in either direction.**

* **The control's 212.7 is biased upward.** It is a mean of boot means, and its boot 2 faulted at
  read 2: that boot fired two reads, only the first wrote a judge line (236.1), and the second has
  no record. On clean boots only the control reads **204.96** (pooled boot means) or **208.07**
  (per-read mean over its 10 good reads). 212.7 is kept for continuity with the earlier text; the
  clean-boot figures are the fairer reference and the old figure is **not** silently replaced.
* **Window 12 against that control is not a measured speedup and not a measured penalty.** The
  windows differ in engine build (`20b86c87…` against `083942f6…`), in day and box state (no
  `prereq0` snapshot exists for the control; W12's snapshots record non-engine RSS of 7.0–9.8 GiB
  across its four boots), and in **clocks: no persisted artefact of either window records
  sclk/mclk**, so equal clocks cannot be
  shown from the records. The operator intended clocks to stay unchanged; that is intent, not
  recorded telemetry. W12 also ran with **2.4–3.8 GiB less available system memory and 1.1–2.9 GiB
  more swap** per leg than any control leg — the direction argues against the faster window being
  memory-handicapped, but **no decomposition is claimed**, and the earlier phrase "part path cost,
  part desktop" is withdrawn in the settled note. **Only per-leg driver memory is quoted here; idle
  `/proc/meminfo` readings are never used**, since they are taken with no engine holding the pool.
* **The copy-cost arithmetic is an estimate, not a bound.** 7,772 refills × 2,176,000 B ≈ 16.9 GB of
  extra host memcpy per 58k read ≈ 1.7 s at an **assumed** 10 GB/s. That is an orientation figure:
  it is **not** an established upper bound on pinning, ring, CPU or memory-state costs, and the
  earlier "under 1 %" / "bounded by construction" phrasing is **withdrawn** as a claim.

The settled analysis is `bench/fault-va/out/window12-analysis.md` (sha256 `1b862ea5…`), with its
read-only commands and exit statuses in `bench/fault-va/out/window12-validation.log` (sha256
`5dd76468…`).

**What would settle speed:** an interleaved staged-vs-direct A/B — same build, same clocks, same box
state, alternating boot by boot — which has **not** been completed (the 2026-11-27 attempt below ran
but its harness closed INCOMPLETE), and a 256-token decode leg may still EOS early (W12's own reads
generated 8–12 tokens, so it carries **no long TG claim**). The fixed binary has no direct path, so
the direct arm needs a pre-fix build.

### Practical workload: 240k + 1024 (2026-11-27 19:31, `tg-ab/20261127-193112`)

The first production-shaped run of the price question. **Its harness closed INCOMPLETE** and its own
summary says no comparative conclusion may be drawn: the window check demanded exactly one judge
line per read, but the boot's own line says `thinking capped at 512 of max_tokens 1024 to leave room
for the answer` (`bench/fault-va/out/tg-ab/boots/20261127-193112-staged-b1/logs/W8-A-pp-r0-boot.log:17`),
so the first request produced **514 tokens** (512 thinking + wrapping) and a KV-reusing answer
continuation followed — **two judge lines for one read** — so **0 pairs formed**. The queued
window-check fix must accept N judge lines for any multi-request read; boot 4 was refused by the
40 GiB disk gate. The **engine's own
judge lines are valid measurements**, taken from each boot's preserved engine log:

| boot | cold 240k prefill | TG | continuation |
|---|---|---|---|
| staged b1 | **324.1 tok/s** (239,393 tokens, 0 reused) | 25.6 tok/s at 514 generated | 239,923 = **239,388 reused + 535 read in 11,706 ms (45.7 tok/s)**, 494 generated at 25.1 |
| direct b1 (pre-fix) | **319.9 tok/s** (239,393, 0 reused) | 25.9 at 514 | 239,388 reused + 535 read in 11,677 ms (45.8), 494 at 25.3 |
| staged b2 | **325.5 tok/s** (239,393, 0 reused) | 24.5 at 514 | 239,388 reused + 535 read in 11,816 ms (45.3), 494 at 24.3 |

Drafts accepted were ~396–398 of 408–417 on the cold reads and 394 of 396 on the continuations; every
cold read was `0 reused` and no log carries a `non-finite` line. **The price:** cold 240k staged
324.1/325.5 against direct 319.9 — **indistinguishable within single-leg noise**, and consistent with
the estimate in "Speed is not established" above, which remains an estimate. It is **not** a paired
sample: one staged/direct pair, different boots, no paired harness numbers. The **continuation** is
the new measurement the attribution table was missing: reusing 239k KV, the read costs 535 new
tokens at 45.7 tok/s rather than a 240k re-read at ~324 — the reused-KV discount is measured, at 535
new tokens, **not** at the ~100-token shape where A's fixed charge is largest.

### Promoted — and what is still open

**Promoted 2026-11-27 (operator order, 20:19–20:27).** Prod serves the pinned staged-fix tuple:
engine `20b86c87…` from `run/staged-fix-pin`, helper `9d16742d…`, config
`prod-config-staged-fix-20261127.json`, verified boot (`pool_bytes=34359738368`,
`--kv-resident-mib 4096` with 262144 of 262144 cells resident, expert cache pre-filled 4951 of
4951 slots, helper filled 3655 slots at 6.83 GiB, a real completion, 0 `non-finite` lines). The
record is `journal/fault-cause-2026-11-26.md` *Promotion* and `bench/fault-va/out/diag/ENGINE-PIN.txt`
line 107. **Scope caveats, kept from that record:** the promoted engine is the **fork lineage, not
the 0.2.18 port build**; the **~30-clean-read bar was not met in one comparable class** (four
separate 12-read windows, listed in the status line above — observations, not a denominator — and
2 clean **staged** 240k legs plus the pre-fix direct leg, plus the promotion boot); and the two
pre-fix unguarded faults and the boot-stage `strata verify` faults are **unexplained and
uncovered**. Whether mode A (budget a
spare rep) is still required on the promoted tuple is an **operator decision, not a measurement**;
this report does not retire it, and every pre-fix leg it measured still carries it.

* the **~30-clean-read bar**, counted per window and per class — no single window has more than
  12, and the three windows are **not** summed;
* **speed at production settings** — the interleaved staged-vs-direct A/B above, which ran on
  2026-11-27 and closed INCOMPLETE (0 pairs formed; one extracted staged/direct pair at 240k,
  §9 *Practical workload*); a repaired window check and a free disk headroom are what it needs next;
* the two **pre-fix blocking-arm faults** (`0x7f9ed7bd2000`, `0x7f9f1d5f9000`) printed no
  `pool_base`, so their membership in the pool was never established; they remain unexplained;
* the direct `fill_slot` copy (`expert_source.cpp:5599`) — 0 hits so far, so it is untested rather
  than cleared;
* the oracle's three **queued-path caveats** (above);
* the **five faults inside the engine's own `strata verify`** listed further down: they have no
  containment of their own, and the fixed-binary windows count cold reads, so they do not
  separately clear that boot-stage family.

---

### As it stood on 2026-11-26 — kept as history, superseded as mechanism

The tables below are accurate **descriptions of the pre-fix binary** (all boots, the previous clock
regime): the per-read rates, the position table and the size bands were counted from engine logs and
were not revised. What they are **not** is the mechanism. Read every "the unit is a cold 58k read",
"positional/cumulative" and "mid-band" claim below as a pre-fix observation, not a cause.

Every engine log on this box was scanned for the XDMA memory-access fault, and the timing is
unambiguous:

| boots that faulted | completions before the fault |
|---|---|
| `W1-A-pp-r1`, `W1-B-pp-r1`, `W1d-B-pp-r0`, `W3-A-pp-r0`, `W3t-B-pp-r1`, `W3t-B-pp-r2`, `W5-A-dec-r4`, `W7-B-dec-r0`, `W8-A-pp-r2`, `W8-B-pp-r0` | **none — the boot's first large prefill** |
| `W3s-A-spans-r1`, `W3s-B-spans-r0` | one, but it was **144k**; the fault hit that boot's first **58k** |

**10 of 12 with nothing before them, and the other two on the boot's first 58k.** Read alone that
looks like a first-touch signature, and that is what this section concluded — twice — before two
later experiments refuted it below. The unit is neither a boot's first read nor the first read of a
given size: it is **a cold 58k read, wherever it falls in a boot** — for every fault with a read in
flight; five faults needed no read at all, below — with risk rising by position (6 in 42, 1 in 8, then
two cells that exist only in the diagnostic catch boots, on 3 and 2 reads).

**The size matters within a boot, which W3s shows directly.** Both of its boots did this:

```
W3s-A-spans-r1:  served 143,893 tokens at 256.4 tok/s   -> clean
                 then the 58,423-token leg               -> FAULT   (same engine, same boot)
W3s-B-spans-r0:  served 143,893 tokens at 260.2 tok/s   -> clean
                 then the 58,423-token leg               -> FAULT   (same engine, same boot)
```

So a boot can serve a 143k read and then fault on its 58k read minutes later: the boot's own
health is not the unit, and a warmup that serves one size does not protect a leg that serves
another.

**But "only the first read of a size is at risk" is refuted** — the prime repeats faulted on the
*second* cold read of a boot whose prime had already come through cold and clean. What the evidence
supports, and no more, is a per-read rate by size: across every cold 58k read attempted, 10 of 55
faulted, 18 % (Wilson 95 % 10-30 %); the 29 warm 58k repeats never faulted. The rate rises by
position — 6 in 42, 1 in 8, 1 in 3, 2 in 2 — but positions 3 and 4 rest on the three diagnostic catch
boots alone, with n = 3 and 2. 144k cold reads have run at ~4 %, and 2k/8k at 0 %.

**What the ten-in-one-boot run actually shows: less than it looks.** `b58_loop.sh` served ten cold
58k prefills inside one boot, all clean (`journal/userptr0-cold58k-2026-11-25.md`). That is
consistent with "only the first read of a size is at risk" (ten reads, one risk, survived at 86 %)
**and** with "the boot's first cold read is at risk, whatever its size" — both predict 10/10 at
p ≈ 0.86. It separates nothing.

**A prime needs a corpus with a different WORD STREAM, and with `seed` it has one — tested
2026-11-26.** A prime built from a same-seed corpus is served **warm** (58,932 of 58,951 tokens
reused) because the generator emits one word stream per byte size; it never performs the cold read
it is meant to absorb. With `seed=1730` the words genuinely differ (7.0 % of body bytes in common),
and one boot then delivered two **cold** 58k reads:

| leg | its own judge line | read |
|---|---|---|
| prime, `alt58k` seed 1730 | `58400 tokens = 0 reused + 58400 read` | **235,575 ms** |
| measured, `pp239k` | `58423 tokens = 0 reused + 58423 read` | **292,168 ms** |

Both completed with **no fault**, in one boot. That looked like exactly what option B needs — and
then three repeats on the same pattern **refuted it**:

| boot | cold prime | cold measured read | fault |
|---|---|---|---|
| 11:11 | 235,575 ms | 292,168 ms | none |
| 11:43 | 232,658 ms | 294,476 ms | none |
| 11:55 | 236,328 ms | 289,670 ms | none |
| **12:07** | **cold, clean** | **FAULT** | **1** |

**Three clean pairs and then a fault on the *second* cold read of a boot whose prime had already
succeeded.** So the risk does not belong to a boot's first read of a size, and priming does not
protect the read that follows it. Over those four boots that is **1 fault in 8 cold 58k reads
(12.5 %)**; pooled with W8's boots and the two clean re-runs it was counted at the time as **3 in 16
(≈19 %)** on the window and prime legs, and **6 in 27 (≈22 %)** once the diagnostic catch boots were
added. **Both of those pooled figures are superseded:** they omitted the W1/W1d/W3/W3p family of 58k
boots, and an independent re-derivation over all boots gives **10 in 55 (≈18 %)**
(`bench/fault-va/out/position-table-check.md`). So the "0.9 % steady state" figure quoted above is
about *warm* requests and does not describe cold 58k reads.

**Option B is refuted by a direct counterexample, and so is the strict "first touch only" model.**
The risk belongs to a cold 58k read, wherever it falls in a boot. What remains is to budget for it
(option A) or to test whether the corpus is the variable at all (option D2, now implemented).

**Method note, because it nearly produced the opposite conclusion:** this test's first verdict was
"both legs WARM, INCONCLUSIVE". It was reading the last judge line of the boot's *shared, appended*
engine log, which belongs to whatever ran last, not to the leg under test. Read from each leg's own
record window, both were cold. The harness has now hit this defect four times; every reader must
take the leg's recorded byte window.
Across the whole box: 12 faults on the order of 76 boots, and only **2 in 213 completed requests
(0.9 %)** — but those 213 requests are nearly all *warm* reads, so that figure says nothing about
cold 58k reads. Counting every cold 58k read attempted, **10 in 55 faulted (≈18 %)**
(`bench/fault-va/out/position-table-check.md`).

**It is not simply "bigger is riskier" — it is a MID-BAND effect.** Grouping every boot by the size
of its *first* leg, with position held constant:

| first leg size | boots | completed | faulted | rate |
|---|---|---|---|---|
| 2k / 8k | 20 | 20 | 0 | **0 %** |
| **58k** | 28 | 24 | 4 | **14 %** |
| 144k | 26 | 24 | 2 | **8 %** |

58k faults at nearly twice 144k's rate. So the candidate is not size but the **40k–100k band** — and
in this harness that band is exactly **one corpus**, `pp239k`, which carries every 58k leg. Size and
corpus are therefore perfectly confounded in the existing data, and no amount of re-reading it can
separate them. **The separating test was tried on 2026-11-26 and it cannot work — the confound is structural.**
The plan was one boot serving an alternate 58k corpus (same 323,200 bytes, different bytes), then
pp239k. What the run found:

| fact | evidence |
|---|---|
| the corpora **do** differ as files | sha `9e47de68…` vs `210b16b3…` |
| but their **bodies are identical** | **323,159 / 323,159 bytes in common — 100 %** |
| because the generator is one stream per size | `random.Random(1729)`, same seed and draw order (`champions_prepare.py:249`); only the head tag and the truncation tail differ |
| so the alternate "prime" was served **warm** | `prompt 58951 tokens = 58932 reused + 19 read` |

`build_paired_prompt` therefore produced **one prompt per byte size**, so at that point a second
corpus of the same size was not constructible. **It now is.** `build_paired_prompt(seed=…)` was
added on 2026-11-26 with the default frozen at 1729 — all five corpora regenerate to their recorded
sha256, so no pinned input moves — and `seed=1730` yields genuinely different words (7.0 % of body
bytes in common instead of 100 %). The size-vs-corpus confound is therefore separable. D2 was
costed at **~13.5 h of GPU** for a decisive answer, at the then-measured 11 % rather than the 18 %
now measured (pending recomputation — decision sheet; the rate is position-dependent, so batch 2-3
cold reads per boot, §9),
against option A which costs nothing, so it should be run only if a fault ever lands on a corpus
other than `pp239k`.

**Superseded 2026-11-27: D2 needs neither the recomputation nor the 13.5 h.** The cause is the
refill copy's *source*, not the prompt: the corpus was never the variable, and a corpus experiment
cannot speak to it. That recomputation is therefore dropped, not answered.

One incidental data point, not a result: that boot's first **cold** 58k read (`pp-a`, `0 reused`,
294,738 ms) completed cleanly at 198.2 tok/s with no fault. At a 14 % per-boot rate one clean boot
separates nothing.

Three consequences followed, and they matter more than another env knob — **all three were tested
the same evening, and the last two were wrong**:

1. **The 10/10 evidence separates nothing, and never did.** `b58_loop.sh` served ten cold 58k
   prefills in one boot, all clean. Under "only the first read of a size is at risk" that is ten
   reads with one risk, survived at 86 %; under "every cold 58k read carries risk" it is ten reads
   survived at (1 − 0.11)^10 ≈ 31 % (0.11 as then measured). Both fit, so the run could not
   distinguish them, and the
   prime repeats then showed the per-boot model is not what governs.
2. **The cheap decisive test was run, and it refuted the model.** Four boots fired a cold prime and
   then the measured cold read: three clean pairs, then a **fault on the second cold read of a boot
   whose prime had already come through cold and clean**. The risk attaches to each cold read, not
   to a boot and not to the first touch of a size.
3. **The fix that followed from it — a prime — is therefore refuted**, not merely unproven: a prime
   cannot absorb a risk that attaches to every cold read. What remains is option A (accept the
   measured per-read rate — 10 in 55 ≈ 18 %, position-dependent — and budget a spare rep per arm)
   or D2 (is the corpus the variable?), and D2 was costed at
   ~13.5 h of GPU for a decisive answer on the then-measured 11 % (pending recomputation at the 18 %
   now measured) — so **A is the settled plan**
   (`journal/decision-58k-first-touch-2026-11-26.md`). **Superseded 2026-11-27:** the cause is
   found and D2 is moot (above); **A remains the operating plan only because the fix is not
   promoted**.

**Corrected the same evening: at BOOT level the env shows no benefit at 58k.** The first version of
this section said the env "halved the fault rate", comparing 4 of 7 *legs* with 2 of 6 *boots* — two
different units. Counting boots throughout:

| shape family | env | boots | completed | void + fault | rate |
|---|---|---|---|---|---|
| **58k** | **with** | 6 | 4 | 2 | **33 %** |
| **58k** | without | 19 | 15 | 4 | **21 %** |
| other (2k/8k/144k) | without | 51 | 49 | 2 | **4 %** |

So at 58k the env is **not** a demonstrated improvement (2/6 against 4/19; Fisher's exact p ≈ 0.6, and
the point estimate is in the wrong direction). What the table does show beyond doubt is the **shape**:
21–33 % at 58k against **4 %** everywhere else. The production env is therefore not the lever it was
believed to be for this fault, and applying it harness-wide would buy nothing measured while
invalidating every existing pin.

**Two different rates, and only one of them is about this fault.** Across every engine log on the
box, 68 boots completed at least one request and **213 requests completed in total with 2 faults
after a boot's first completion — 0.9 %**. But those requests are nearly all *warm*: a warm read
reuses a prefix and touches almost nothing, so 0.9 % describes warm traffic and does not describe
the shape under test. Counting **cold** 58k reads instead — all boots, with the two earlier
partial counts kept and marked superseded:

| what is counted | rate |
|---|---|
| warm requests, box-wide | 2 / 213 = **0.9 %** |
| **cold 58k reads**, all boots | **10 in 55 = 18 %** (Wilson 95 % 10-30 %) |
| excluded from that denominator | 29 warm 58k repeats (none faulted) and 172 judge lines of other lengths (2,057-2,170 ×65, 8,032 ×12, the 59,989 prompt ×13, 143,893/144,423 ×82), plus `W5-A-dec-r4`, which faulted mid-prefill at checkpoint 131072 inside a 144k read |
| **cold 58k reads**, window and prime legs only — *superseded* | ~~3 in 16 ≈ 19 %~~; the denominator omitted the W1/W1d/W3/W3p 58k boots (all-boots view of the same family: 7 in 44 ≈ 16 %) |
| **cold 58k reads**, adding the three diagnostic catch boots — *superseded* | ~~6 in 27 ≈ 22 %~~; reachable only by dropping a prime pair and counting one boot-stage fault as a read. Do not use |
| boots that fault at 58k, env on | 2 / 6 = **33 %** |

**But a flat per-read rate is the wrong shape, and the diagnostics show why.** Grouping every cold
58k read on record by its POSITION within its boot:

| position in the boot | reads | faults | rate | basis |
|---|---|---|---|---|
| 1st | 42 | 6 | 14 % | all boots |
| 2nd | 8 | 1 | 13 % | all boots |
| 3rd | 3 | 1 | 33 % | **catch boots only** |
| 4th | 2 | 2 | 100 % | **catch boots only** |

The rate rises by position — 6 in 42, 1 in 8, 1 in 3, 2 in 2 — but positions 3 and 4 rest on the
three diagnostic catch boots alone, with n = 3 and 2, so the rise past the second read is a shape and
not a measured size.

**A per-read rate does not describe every fault.** The fault does not need a read in flight: five
boots faulted inside the engine's own `strata verify` self-test before any request existed, so the
per-read rate describes reads, not boot risk. All five faulted between two `captured the N-token
window` lines with 0 judge lines and no leg fired: `W3-A-pp-r0`, `W3t-B-pp-r1`, `W3t-B-pp-r2`,
`W7-B-dec-r0` and `W8-A-pp-r2` b0. They are excluded from the 10-in-55 rate. `W8-A-pp-r2` b0 is
the boot an earlier count wrongly took as a read.

The prime-repeats refutation above (**a fault on the second cold read after a clean cold prime**)
also settles what the unit is: not "a boot's first large prefill" and not "the first read of a
size", but **a cold 58k read, wherever it falls in a boot** — the unit of the per-read rate. It is
not the unit of every fault: the five boot-stage faults above need no read at all. That is why every
per-boot statistic tonight was noisier than the within-boot ones — and why a session with many boots
pays a rate a session with few does not.

**What this does not say:** it does not identify the underlying mechanism, and it does not clear the
env of value — the boot-level rate is 2/6 with it against 4/19 without, which is not a demonstrated
difference either way at these samples. **Superseded 2026-11-27:** the mechanism is identified
above, and the env is cleared as a fix — it was present in the guarded runs that still faulted.

---

### Where the fault actually lands, and what that rules out (2026-11-26, caught in the act)

Three diagnostic boots fired seed-varied cold 58k reads while `/proc/<engine>/maps` was sampled. Each
faulted, and every faulting address was **inside the engine's own 32 GiB RAM-pool mapping** — the
mapping's size equals the declared `pool_bytes=34359738368` exactly:

| run | seeds | reads before the fault | fault address, offset into the pool |
|---|---|---|---|
| 1 | 1730-1735 | 3 | `0x7f54481e3000`, 14.3 GiB |
| 2 | 1730-1735 | 3 | `0x7ee5c43ec000`, 21.7 GiB |
| 3 | **1740-1745** | 2 | `0x7f4ca2dc0000`, ~21.5 GiB |

At fault time the pool VMA reads **Rss 32.00 GiB, Locked 33,554,432 kB, AnonHugePages 30.58 GiB**, with
`VmSwap 0`. So:

* **Not reclamation.** The pages are resident and `mlock`ed; the kernel did not take them. `mlock` and
  THP were both already retracted as explanations, and this is consistent with that.
* **Not THP alone.** Arm B's pool is explicitly `MADV_NOHUGEPAGE` (logged every boot) and B has faulted
  seven times, so THP cannot be necessary for the fault.
* **Not a registration gap in the arena.** The pool store and its adapter carry **no GPU registration at
  all** (`cudaHostRegister|hipHostRegister|HostGetDevicePointer|hsa_amd|userptr|device_alias` return
  nothing over `pool_expert_store.cpp` and `pool_expert_source_adapter.cpp`), and the arena's
  registration lines appear in no W8 boot log. There is no registration to have a gap in.
* **Not the prompt.** Run 3 changed the seed order and the fault moved *earlier* (read 3), so it is not
  seed 1733 and not a fixed read index: the trigger is **positional/cumulative**, after 2-3 cold reads.

**What that leaves:** the GPU is dereferencing an address in host memory that the pool owns and that is
supposed to be a *source* for copies, never a device target. With `xnack-` such an access cannot be
retried, so it is fatal on the spot. **Followed up 2026-11-27:** the guard that this paragraph said
was being built ran, and with its `bytes=` token it put the fault inside the source range of the
`generate:refill.lease_fill` line printed immediately before it (windows 7 and 8). The source read
then found the compiled-out staging path, so the call site is named, not inferred — §9 above and
`journal/fault-cause-2026-11-26.md` *Root cause*.

## 10. Where the time goes — the prefill bottleneck and the plan (measured 2026-11-27)

Window 13 ran the staged engine (`20b86c87…`) with `STRATA_PREFILL_TIMING=1` and two cold 58k
reads (boot `20261127-213100`, seeds 1730/1731, 0 faults). Its analysed record is
`bench/fault-va/out/window13-prefill-attribution.md`; the preserved engine log it cites is
`bench/fault-va/out/diag/logs/W8-A-pp-r0-20261127-213100.engine.log` (line numbers below are that
file's, `E:n` in the note), and the run summary is
`bench/fault-va/out/diag/validation/20261127-213100.md` (mean 227.7 tok/s).

**Correction trail.** The raw timing lines invite a first reading — "`experts_host` is 95–100 % of
each chunk wall, so the host expert path is the whole prefill cost". That reading is **wrong and
superseded here**: `experts_host` is the issue thread's busy time, which is ≈ the chunk wall because
that thread has no other work. It merges pool reads, the helper round trip and the H2D **enqueue**,
and it excludes the transfer itself. The measured bottleneck is the GPU's down-projection GEMM, with
the copy stall as a second, stage-asymmetric term (§10.4–§10.5).

### 10.1 The read wall

| segment | read 1 (230,359 ms) | % | read 2 (289,597 ms) | % |
|---|---:|---:|---:|---:|
| CUDA0 stage chunk loop, 4 chunks (`E:96` / `E:144`) | 183,563 | 79.7 | 235,479 | 81.3 |
| CUDA1 stage's last chunk (`E:99` / `E:147`) | 27,085 | 11.8 | 32,181 | 11.1 |
| conversation-cache disk park (`E:122` / `E:150`) | 1,728 | 0.8 | 1,712 | 0.6 |
| unmeasured residual (intake, checkpoints, verifies, park-gain) | 17,983 | 7.8 | 20,225 | 7.0 |

The residual is a subtraction, not a measurement. The read is **CUDA0's loop plus CUDA1's last
chunk**: the pipeline overlaps CUDA1's first three chunk groups, not its last.

### 10.2 Inside CUDA0's chunk loop (the critical path)

| phase | read 1 (`E:96`, GPU 183,405 ms) | % | read 2 (`E:144`, GPU 235,319 ms) | % |
|---|---:|---:|---:|---:|
| **gemm down** | **115,658** | **63.1** | **168,295** | **71.5** |
| gemm gate/up | 18,397 | 10.0 | 18,483 | 7.9 |
| qsa attention | 11,272 | 6.1 | 10,892 | 4.6 |
| gdn + gdn recurrence | 5,889 + 4,151 | 5.5 | 5,970 + 4,163 | 4.3 |
| qsa select + qsa proj | 2,416 / 2,295 | 2.6 | 2,412 / 2,285 | 2.0 |
| **wait copy** (GPU stalled on expert copies) | **5,015** | **2.7** | **6,000** | **2.5** |
| hc read: down + silu | 3,241 | 1.8 | 1,981 | 0.8 |
| dequant | 2,943 | 1.6 | 2,850 | 1.2 |
| embed+steps / router+shared / host grouping | 1,044 / 1,312 / 1,148 | 1.9 | 997 / 1,307 / 1,043 | 1.4 |
| combine | 2,019 | 1.1 | 1,967 | 0.8 |

CUDA0's shares are cumulative over four chunks; CUDA1's (§10.3) are per chunk. The two are not
directly comparable.

### 10.3 Inside CUDA1's 16,384-token chunks

| | chunk 1 | chunk 2 | chunk 3 | tail 9,243 tok |
|---|---:|---:|---:|---:|
| wall (`E:83/88/93/99`) | 41,224 | 48,646 | 56,954 | 27,085 |
| GPU timeline | 39,783 | 47,221 | 55,532 | 26,296 |
| **gemm down** | 14,930 (37.5 %) | 21,597 (45.7 %) | 29,398 (52.9 %) | 3,957 (15.0 %) |
| gemm gate/up | 4,178 | 3,977 | 3,991 | 3,125 |
| **wait copy** | 11,102 (**27.9 %**) | 12,677 (**26.8 %**) | 12,649 (**22.8 %**) | 13,045 (**49.6 %**) |

Wall minus GPU is 1,441 / 1,425 / 1,422 / 789 ms — exactly that stage's "after each chunk" host
work (`E:84`, `E:89`, `E:94`, `E:100`) — so the GPU is busy 96.5–97.5 % of every chunk wall.

### 10.4 The bottleneck, in plain words

**Prefill is GPU-compute-bound on the MoE down-projection**, not on the host. The down product is
63.1 % of the read-1 critical stage and 71.5 % of read 2 (§10.2), and it carries almost all of the
growth as a read advances: over the four chunks — three 16,384-token chunks and the 9,243-token
tail — CUDA0's loop goes 25,186 → 41,548 → 53,308 → 62,231 ms (**×2.47**), and on CUDA1's three
full chunks the GPU goes 39,783 → 47,221 → 55,532 ms (**×1.40**) with **gemm down accounting for
+14,468 ms of the +15,749 ms (91.9 %)**. The cost model explains it (source-cited in the note):
the MMQ down product is a grouped launch **gridded by `max_rows`**, the most rows any one expert in
the group has (`moe_mmq.hpp:67`, set at `prefill.cpp:6414-6459`), so every expert in a group pays
for the group's widest expert — **super-linear in routing skew**, and strongly non-linear in token
count (the 9,243-token tail's gemm down costs 3,957 ms, 13.5 % of the
full chunk's 29,398 ms).

**The host expert path is secondary overall but first-order on the consumer stage.** "Wait copy" —
GPU time stalled on expert copies — is 2.7 % / 2.5 % of CUDA0's GPU time (2.2 % / 2.1 % of the read
wall) but **22.8–27.9 % per full chunk and 49.6 % on the 9,243-token tail** on CUDA1. The tail chunk
(27.1 s) sets the read's end, and 49.6 % of its GPU time — 13,045 ms — is this stall. Window 16's
spans cannot split that stall from the GEMM on the CUDA1 half (§10.6), so it stays single-instrument.

**Why the host path exists at all — the structural cause.** The prompt path **borrows 4,029 CUDA0
cache slots and 3,743 of CUDA1's 4,174 for its own buffers** — 7.45 GiB each (`E:61`, `E:62`;
`generate.cpp:929-931`) — and a lent slot's expert is **not in VRAM** during the prompt. From the
log's own counts, 4,951 − 4,029 = **922** and 4,174 − 3,743 = **431** slots still hold experts, i.e.
**1,353 of the 9,125 profiled pairs (14.8 %)** remain resident during an instrumented prefill. Each
chunk therefore streams **~23,223 pairs ≈ 49 GB** at ~2.1 MB per blob (largest 2.66 MB, `E:12`) —
about **3 MB of expert bytes per token** — 0.8–1.2 GB/s of host traffic at the observed 41–62 s per
chunk, with page cache holding only 41 % of the experts (`E:29`). Window 16's independent spans
corroborate the expert block at **75.5 / 82.6 %** of the producer loop (§10.6).

### 10.5 The TG price, and the request-shape caveat

Window 15 (`20261127-214500`, clean, 0 faults) gives the sustained long-TG figure on the same
staged engine: `prompt 58400 tokens = 0 reused + 58400 read in 235549 ms (247.9 tok/s), 1198
generated in 52395 ms (22.9 tok/s), drafts accepted 799 of 1131` — 4 checkpoints, 0 timeouts, 0
fallbacks, 0 `non-finite`. At 58k context, **long decode runs at 22.9 tok/s** against 247.9 tok/s
prefill. It is one run, not a distribution.

**The request-shape caveat** that §9's practical run exposed: the boot's own line is
`thinking capped at 512 of max_tokens 1024 to leave room for the answer`, so a max_tokens-1024
request emits 512 thinking tokens, then a wrapping token, then a **second, KV-reusing request** for
the answer. That is what produced two judge lines per read in `tg-ab/20261127-193112` — a harness
window-check mismatch, not an engine event — and it also means a "1024-token TG" leg is really two
decodes. Any future long-TG comparison must state which cap it ran under.

### 10.6 The span cross-check — window 16 (shares only)

Window 16 ran the same staged engine with `STRATA_ENGINE_SPANS=1` and the phase timer **off**, so it is an
independent instrument rather than a repeat: two cold 58k reads, 0 faults, boot `20261127-215118`
(`bench/fault-va/out/window16-span-crosscheck.md`; elog
`bench/fault-va/out/diag/logs/ptrguard-W8-A-pp-r0-20261127-215118.engine.log`). Every share below is
**within one half's own layer loop**; the two halves are separate walks the pipeline overlaps and are
never added.

| CUDA0 (layers 0-29, 4 chunks) | window 13 (CUDA events) | window 16 (spans) | diff |
|---|---:|---:|---:|
| loop total, read 1 / read 2 | 183.4 / 235.3 s | 181.8 / 236.7 s | −0.9 % / +0.6 % |
| expert block, read 1 / read 2 | 75.8 / 81.4 % | **75.5 / 82.6 %** | −0.3 / +1.2 pt |

The expert block is window 13's `gemm down` + `gemm gate/up` + `dequant` + `combine`; the spans measure
it as one field (`expert_us`, "the primary's own expert work and the combine"). **Two unrelated instruments
agree within 1.2 points on both reads**, and the expert block is the only segment that grows across the
four chunks (**×4.04** in read 1) while the router span falls (11.18 → 7.53 s). That corroborates §10.4's
down-product finding at the level the spans can see it; the internal split stays a single-instrument
result.

**The helper is not what the producer waits on.** The engine's own `wait_us` — "the TRUE helper exposure
on the critical path" — is **0.163 / 0.144 s per read: 0.09 / 0.06 % of the CUDA0 loop** (0.07 / 0.05 % of
the read wall). Every round trip this boot arrived inside the primary's expert window. On the 18-layer
CUDA1 half, which claims nothing, the undivided post-plan remainder (expert compute, combine, write-back,
copy waits included) is **79.4 / 83.5 %** of its loop. The spans **cannot split copy-wait from GEMM**
there, so §10.4's 23–50 % CUDA1 copy-wait figure stays a **single-instrument** result.

**Read 2's slowdown is a start-state effect, not accumulation.** The read wall rose 232.6 → 291.7 s
(**+59.1 s**); the CUDA0 expert block accounts for **+58.1 s of it (98.4 %)**, with the router (−1.7 s) and
attention (−1.4 s) envelopes *shrinking* and the claim/wait/apply path flat to 5 ms. Read 2 is also
slower in its **first** chunk (+11.3 s of expert time), before anything could accumulate — consistent with
it starting at **71 MiB free VRAM** against read 1's 284 MiB. That strengthens target 5 of §10.8
(`--vram-reserve-later-mib 600`).

**What the cross-check does not say.** It does not re-derive `gemm down` 63.1 / 71.5 % — the spans have no
field inside the expert block. `wait_us` (helper RPC) and window 13's `wait copy` (device stall) are
different waits with the same word; `attn_us`/`barrier_us` are host-clock envelopes and are not comparable
to a window-13 row. One boot, two reads, instrumented: the shares are within-read ratios, the tok/s are
not a performance claim.

### 10.7 What remains unattributed (and the one span item that closed)

* **The instrumentation cost.** Window 13's reads ran at 253.5 / 201.9 tok/s (mean 227.7) with
  `STRATA_PREFILL_TIMING=1`; uninstrumented same-binary windows read 220.9–320.3 tok/s on read 1
  and 171.9–282.6 on read 2 across four boots each. The knob's overhead is **inside the
  window-to-window spread** and is not resolvable from this data — not shown material, not shown
  free. An in-boot A/B (2 reads with, 2 without, same boot) is the only clean test.
* **The short-prefill regime** (< one 16,384-token chunk): the loan, the pipeline and stream-all
  change shape there; no read in window 13 is that small. One read with the timing knob.
* **The 240k shape's staging mix.** The practical legs read 239,393 tokens at 324.1 / 325.5 tok/s
  (§9), *better* per token than this window's 3.95 ms/token, so whatever grows here does not keep
  growing with position — but no `STRATA_PREFILL_TIMING` run exists at 240k. One instrumented 240k
  read is the test.
* **Growth past the third full chunk**, and **`maxr`/`ngx` per chunk** — the counters that would
  turn §10.4's cost model into a cause. The one-line instrument is `prefill.cpp:6924`.
* **The 7.8 % residual** is a subtraction, not a measurement.
* **The gap to earlier champions** — the 239,663-token read at **347.0 tok/s**
  (`journal/pool-admission-fix-2026-11-21.md`) against the practical legs' 324.1 / 325.5 — is **not
  attributed**. Clocks, helper build and box state are the standing candidates, and **no artefact
  records sclk/mclk**, so "same clocks" would be intent, not telemetry (§9).
* **Window 16 span cross-check — closed 2026-11-27 (§10.6).** Shares only: the spans put CUDA0's loop
  within 1 % of window 13's and the expert block within 1.2 points on both reads; the helper's
  critical-path exposure is 0.09 / 0.06 %, and CUDA1's copy-wait split remains single-instrument.

### 10.8 The plan — ranked targets, each with its test

Ranked by (share of time attacked × strength of evidence). This is the successor to §6's list, which
belongs to the previous phase and is done or closed.

| # | target | why this data supports it | the one test |
|---:|---|---|---|
| 1 | **Size the prefill chunk from the I/O model, not the fixed `--prefill 16384`** | each chunk re-streams every expert the GPU does not hold, so **chunk count, not chunk size, sets the I/O**: 4 passes × ~49 GB ≈ 200 GB per read. `prefill_plan::choose` exists for this and was bypassed by the flag; smaller chunks are strictly worse, bigger ones are VRAM-bound through the loan | one boot, 3 reads: `--prefill 16384`, `--prefill auto`, `--prefill 24576`; compare wall, tokens/read and predicted-vs-actual seconds |
| 2 | **The MMQ down product** (63.1 / 71.5 % of the critical stage, +91.9 % of its growth) | §10.2, §10.4: one phase, gridded by `max_rows`, super-linear in skew; a 10 % cut is ~5 % of the read | add `maxr`/`ngx`/`experts_streamed` to the chunk line (`prefill.cpp:6924`), then A/B group composition (`STRATA_MMQ_GROUP_SORT`, `MMQ_GROUP`) on one 58k read |
| 3 | **Shrink the prompt path's slot loan** | 7,772 of 9,125 slots are lent for the whole prompt; each recovered removes ~2.1 MB per chunk, and no new code is needed (the ring is 162 MiB of the 7.45 GiB, `E:63`) | one read with `--no-prefill-borrow` (or a smaller `STRATA_PF_GROUP_SCRATCH` / `STRATA_RING_BYTES`) at a chunk that still fits; compare wait copy and wall |
| 4 | **CUDA1's copy stall** (22.8–27.9 % of that stage, 49.6 % of its tail) | the consumer stage, not the producer, starves; `STRATA_PREFILL_ROUTED_STREAM=1` drops entries no token of the chunk routes to (`prefill.cpp:4076-4084`) — exactly this stall | one read with `STRATA_PREFILL_ROUTED_STREAM=1`; compare "wait copy" on the per-chunk lines |
| 5 | **Give the card VRAM back** (`--vram-reserve-later-mib 600`) | read 2 began at 71 MiB free (`E:125`) and was 20 % slower per token than read 1 at 284 MiB (`E:78`), with the down share up 63.1 → 71.5 % | one boot, 2 reads, same seeds, reserve raised; compare read 2's chunk walls |
| 6 | **Print the helper's blob share** (`helper_blobs_` / `helper_bytes_`) | the helper holds 3,655 of 15,451 eligible pairs (`E:47`, `E:50`) ≈ 24 % of a chunk's pairs, but its byte/time share is unobservable | add the counter to the read summary (`remote_experts.cpp:951-952`); only then judge `--expert-helper-slots` |

**Not funded on this evidence:** a larger device cache (284 / 71 MiB free — no room),
`STRATA_IO_PREFETCH=1` (pays from 55 % page-cache coverage; this box is 41 %, `E:29`), and
`STRATA_SWAPIN_DEPTH` beyond 64 (already 64 / ring 128, and the stall is not in the pool).

## Sources

| what | path |
|---|---|
| W2 numbers, arm inventory, oracle corrections | `journal/w2-window-2026-11-24.md` |
| prefill static diff, two lineages (UNCONFIRMED) | `journal/prefill-static-diff-ab-2026-11-25.md` |
| all cold 144k legs with memory (W2+W4 table; W5/W6/W7 legs are per-window) | `out/port-ab-20261123/records/{W2,W4}-*/[AB]-dec144k.json` |
| cell identity per boot | `out/port-ab-20261123/boots/W{2,4}-*.json` (`arm`, `server_arm`, `server_tree`, `helper_sha256`) |
| judge lines | `out/port-ab-20261123/logs/*.engine.log` |
| contract constants, claim rule, TG floor | `bench/ab-v0210/rpcprof/port_ab_contract.py` |
| the withdrawn `HSA_USERPTR` evidence (superseded as a fix) | `journal/userptr0-cold58k-2026-11-25.md` |
| fault located in the 32 GiB pool, **its cause**, the fix, and windows 9–11 | `journal/fault-cause-2026-11-26.md` (*Root cause*, *The fix*, *Window 9*, *Window 10*, *Window 11*) |
| window 13 per-phase attribution, engine log and summary | `bench/fault-va/out/window13-prefill-attribution.md`, `bench/fault-va/out/diag/logs/W8-A-pp-r0-20261127-213100.engine.log`, `bench/fault-va/out/diag/validation/20261127-213100.md` |
| window 15 sustained long-TG judge line | `bench/fault-va/out/diag/logs/W8-A-pp-r0-20261127-214500.engine.log` |
| promotion record, the practical 240k+1024 run, and the promoted boot | `journal/fault-cause-2026-11-26.md` (*Promotion*, *The practical 240k + 1024 A/B*), `bench/fault-va/out/diag/ENGINE-PIN.txt` (line 107), `bench/fault-va/out/tg-ab/20261127-193112.{md,json}`, `logs/engine-prod-staged-fix.log` |
| window 12 diagnostic and its speed/memory analysis (settled note) | `bench/fault-va/out/window12-analysis.md`, `bench/fault-va/out/diag/validation/20261127-163000.{md,json}`, `bench/fault-va/out/window12-validation.log` |
| short-shape and TTFT numbers re-derived from the records | `journal/report-verification-2026-11-26.md` |
| window declarations and the measurement queue | `journal/measurement-queue-2026-11-26.md` |
| W2b/W2t/W4/W5/W6/W7 window results | `journal/session-2026-11-26-overnight.md`, `journal/window-w4-w3s-2026-11-26.md` |
| retractions | `journal/fault-investigation-corrections-2026-11-24.md` |

## What this report cannot support

1. **No arm effect at 144k, measured not assumed.** W5 put 4 claims per arm in a 1.9–2.2 GiB
   swap band: A median 256.20 (spread 2.07 %), B 251.30 (1.27 %), delta −1.91 % — inside A's own
   spread. Both arms also run ~20 % below W2's rates at *lower* swap, so W2's absolute numbers
   cannot be compared with tonight's at all.
2. **A claim-sample TG rate on one arm only.** W8 produced 1,538 generated tokens at 27.8–27.9
   tok/s on B and 1,201 at 24.7–24.8 on A, so the 1,000-token floor is clear — but only 1 boot of A
   survived, and reaching 2 v 2 needs another. **Corrected 2026-11-27:** the 58k shape is **not**
   cleared, and the reason is not the environment variable this item named — that is not a fault fix
   at all (§9). With it on, 2 of 6 W8 boots faulted and the prime repeats lost 1 of 9 cold 58k
   reads (10 in 55 cold 58k reads ≈ 18 % over all boots; position-dependent, §9). **Updated
   2026-11-27:** the fix that addresses the cause is **promoted for prod**, but the arms this 58k
   sample came from are pre-fix pins and still carry mode A; whether the promoted tuple needs a
   spare rep is an operator decision (`journal/decision-58k-first-touch-2026-11-26.md`, §9).
3. **No confirmation.** Nothing here has the sample size for p < 0.05; every comparison is a
   direction.
4. ~~No mechanism for the inter-turn gap.~~ **Located and then corrected 2026-11-26.** The gap is
   the `read N tokens (batched)` step (A 6.16/6.07 s against B 2.76/2.66 s, `STRATA_TRACE`), and
   the fit in §3 shows it is a **fixed 3,294 ms per prefill run** rather than a slower re-read: no
   prefix is re-read on either arm, per-token cost differs by 4.6 %, and the constant term is what
   the TTFT penalty and the inter-turn gap are made of. **What remains unknown** is which kernel
   path makes A's constant 3.3 s larger; the candidate is the missing int8 expert prompt kernels
   (§6 row 9b), it is unconfirmed static analysis, and W6's 6.5 % at pp2k against A's 19.4 % at the
   same shape says it cannot be the whole of it.
5. **That the fault is fixed, or that the fix is free.** Windows 9, 10 and 12 are three separate
   0/12 cold-read observations on the staged binary (guard on, guard on, guard off). They support
   the staged fix; they are **not** proof that every crash class is eradicated — the unresolved
   families are listed in §9. They are not pooled, and no probability is computed from them: reads
   in one boot are correlated, so the earlier "≈3.5 % by chance" arithmetic is withdrawn. Window 12
   read at 263.5 tok/s against the historical control's 212.7, but that control is biased upward (a
   fault-truncated boot 2), the two windows differ in build, day, box state and unrecorded clocks,
   and W12 carries no long TG claim (8–12 generated tokens), so **no speed claim** is made in
   either direction. The copy-cost figure is an estimate at an assumed 10 GB/s, **not** an upper
   bound. **The fix is promoted** (operator order, 2026-11-27 20:19–20:27) on the scope caveats in
   §9 — fork lineage, not the port build; the ~30-read bar not met in one class; open fault
   families. Promotion does not turn any of the above into a speed or eradication result.
