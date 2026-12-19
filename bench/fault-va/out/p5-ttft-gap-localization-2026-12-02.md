# TTFT gap localization: where the 3.37 s and the 2.2 s go

2026-12-02, revision 2 (oracle round 19 folded). Read-only analysis: no boots, no code changes,
no GPU, nothing touched `:8009`, no `run/` state written. This file is the only artefact.

Scope: the inter-turn (turns 2-3) client TTFT of a ~2,150-token conversation whose 2,052-token
prefix is cached, so each turn reads a ~95-120-token fresh suffix. Two gaps: **arm A - arm B =
3.369 s** and **champion - arm B = 2.202 s** (1.901 s against W2t's own B).

---

## 0. The two gaps, as measured

| gap | fast | slow | metric | n | delta | sources |
|---|---|---|---|---|---|---|
| A - B | B **3.952 s** | A **7.321 s** | client TTFT, turns 2-3, one window, one instrument | 6 + 6 | **3.369 s** | `records/W2t-{A,B}-sht-r{0,1,2}/{A,B}-ttft3.json` |
| champion - B | B **3.651 s** | champion **5.853 s** | same metric, **different windows** | 8 + 6 | **2.202 s** | B: `p5-ttft-baseline-2026-12-02.md:88` (W2/W2b pooled); champion: `helper-stage4-window-20261202/records/TTFT-CHAMPION/*.json` |

Against W2t's own B (3.952 s) the champion delta is **1.901 s**. The 2.2 s figure is the
baseline document's, and it is a cross-window number; §4 treats that as a limit, not a detail.
Per-sample values: A 7.445 / 7.120 / 7.456 / 7.193 / 7.576 / 7.134; B 3.831 / 4.358 / 3.825 /
3.922 / 3.841 / 3.934; champion 6.409 / 6.087 / 5.580 / 5.823 / 5.479 / 5.737.

### 0.1 Provenance: which tree each code cite belongs to

Three source maps are in play, and their line numbers **drift** — the same construct sits at
:456 in one and :458 in another. Every cite below is written `commit:path:line`, and no line
number is quoted without the tree it was read in. This is the read-path-ab.md:12-19 standard.

| map | tree | commit | engine | role |
|---|---|---|---|---|
| **A** | `/mnt/srcds/Strata` (branch `fixer/castagna-p1-p5-20261202`) | `8b51db631c` | 0.1.57 | arm A's `run/fsclamp-bin` lineage; `prefill.cpp` last committed `ea6b6aa903` (2026-10-17), clean in the working tree |
| **champion** | `/mnt/srcds/Strata-wt-helper-ipc` | carrier `7f68dd9db7` (branch `fixer/upstream-ports-20261130` @ `dcc35064f4`) | 0.1.57 | the champion binary `6e2b48f4...` was built 2026-12-01 00:29 from this worktree's `build-ports`, and the pin README records engine files byte-identical to the carrier (`git diff --stat 7f68dd9db7 dcc35064f4 -- src/ include/` is empty) |
| **B** | `/mnt/srcds/Strata-wt-0218/engine` | `db5bc3ab10` | 0.1.64 | arm B's `run/port0218-nohuge-bin` port lineage |

Two consequences a reader needs:

* **`/mnt/srcds/Strata-flake-ab` is not a map for anything here.** Its `prefill.cpp` was last
  written 2026-12-02 19:49, after every boot quoted below; a cite read there reproduces the
  number but not the binary. The earlier draft of this report carried a mix of that map and the
  `wt-helper-ipc` **HEAD** (`bbab2eb85c`, `prefill.cpp` written 2026-12-02 02:24, also after the
  boots) — that is the drift the review caught, and it is corrected throughout.
* **Two files do not exist in map A at all**: `src/core/ram_pool.cpp` and
  `src/core/pool_expert_store.cpp` (and `STRATA_SESSION_RESTORE_PINNED` has 0 occurrences in A's
  `conversation_file.cpp`). Any cite to them is `7f68dd9db7:` or `db5bc3ab10:engine/` and is
  marked so.

**Unconfirmed:** that A's binary `4b8251e9...` was built from exactly `8b51db631c`. The binary
carries no commit stamp, and A's tree is not frozen. What *is* checked: map A is 0.1.57, its
constructs reproduce the prior-art note's numbering (:456 / :6516 / :6528 / :6566), and it holds
**0** `i8_expert` strings, matching A's binary (0). The champion's tie is by build record, not
by stamp; B's is by the port lineage plus the `0.1.64` version string inside the binary.

---

## 1. Established facts

Every number with the record it comes from. Nothing here is inferred.

| # | fact | number | source |
|---|---|---|---|
| 1 | the whole A-B gap sits in one traced step | A `read 94/94/113 tokens (batched)` = **6166.4 / 6140.2 / 6045.7 ms**; B `read 95/95/113` = **2652.7 / 2770.8 / 3085.3 ms** | `logs/W2t-{A,B}-sht-r{0,1,2}.engine.log` `strata trace:` |
| 2 | checkpoint save is equal | A 92.4 / 88.2 / 89.5 ms; B 93.8 / 94.4 / 84.8 ms | same logs |
| 3 | slot refill is equal | A 1902.1 / 621.0 / 609.3 ms; B 1884.4 / 589.6 / 605.3 ms | same logs |
| 4 | the 4-token window read is equal | A 187.3 / 100.0 / 91.9 ms; B 223.8 / 83.3 / 84.5 ms | same logs |
| 5 | nothing re-reads the prefix | `cached_tokens` **2052** on all 6+6 turns; `2052 reused` on the engine line; no restore line | the 6 ttft3 records + the logs |
| 6 | the fixed/per-token split, all 12 reads/arm | A **5043 + 10.38 x tokens**; B **1749 + 9.90 x tokens** → **3294 ms fixed**, per-token differs 4.6 % | `journal/optimisation-report-2026-11-25.md:242-315` (§3) |
| 7 | the cold 2052-token read is only 19 % slower on A | A 26406.2 / 26293.5 ms; B 22171.6 / 21960.4 ms → **1.191x** | both A and B values are in the `r0` logs, which each hold two boots (`W2t-A-sht-r0.engine.log`, `W2t-B-sht-r0.engine.log`) |
| 8 | the same delta read is 2.3x slower on A | 6166.4 / 2652.7 = **2.325x** | facts 1, 7 |
| 9 | the cost ratio holds in both layer groups | A layers 0-29 **3230.7 ms**, 30-47 **2935.7 ms**; B **1310.3 / 1342.4 ms** → **2.47x / 2.19x** | derived from the `prompt chunk 0 of N stage [0,30)` / `stage [30,48)` elapsed timestamps, per the derivation below |
| 10 | both arms take the batched path for this delta | 94/95/113 tokens > the `--short-read` default **64** | `8b51db631c:src/program/generate.cpp:1105` (default), `:20037` (the predicate) |
| 11 | A and B differ in exactly one env key | `STRATA_POOL_NOHUGEPAGE=1` (B only); args differ only by B's `--conversation-spill-mib 0` | `configs/W2t-A-sht-r0.json` vs `W2t-B-sht-r0.json` |
| 12 | the binaries differ | A `4b8251e9e063...` (`run/fsclamp-bin`, 0.1.57), B `15d330ea4d0e...` (`run/port0218-nohuge-bin`, **0.1.64**), champion `6e2b48f4...` (`run/candidate-pin-20261201-upstream-ports`, 0.1.57) | `port_ab_configs.py:42,59`; `p5-ttft-baseline-2026-12-02.md:89`; `sha256sum` of the champion binary; `strings` of each |
| 13 | the champion prints a per-chunk FP16 down config | `strata prefill fp16 down config: ... one gemm.f16 (hipBLAS) launch per expert; no explicit tile` — **≈2,200 occurrences at reading time** | `logs/engine-prod-champion-20261129.log`; printed by `7f68dd9db7:src/prefill/prefill.cpp:2363-2369` |
| 14 | the champion's inter-turn read, same shape | 98 tok **6367 / 5537 / 5436 ms**; 116 tok **6042 / 5781 / 5694 ms** | `logs/engine-prod-champion-20261129.log` `prompt ... = 2052 reused + N read` |
| 15 | the champion's own 19-token turn is cheap | `prompt 2110 tokens = 2091 reused + 19 read in 338 ms` | same log |
| 16 | the champion's per-phase split, 60-160-token chunks | 115 chunk lines: GPU timeline mean **4130 ms**, **gemm gate/up 1647 (40 %)**, gemm down 622 (15 %), gather 606, dequant 413, gdn 142, wait copy 368 | same log `strata prefill timing: N tokens, GPU timeline ...` |
| 17 | the champion is instrumented differently from B | champion env has `STRATA_PREFILL_TIMING=1` and `STRATA_DECODE_TIMING=1`; B's legs run `STRATA_TRACE=1` | `prod-config-champion-20261201-ports.json`; W2t leg configs |
| 18 | W2t walls are declared non-comparable to other windows | "never comparable wall" | `bench/ab-v0210/rpcprof/port_ab_contract.py:497-560` |
| 19 | prior static A/B diff already exists | localizes the same step to "the expert path of the fresh suffix" and rules out lookup/copy/checkpoint | `bench/fault-va/out/read-path-ab.md:100-300` |
| 20 | only B's binary carries the `every chunk runs` wording | `strata: prompt kernels: every chunk runs 48 of 48 layers on the int8 kernels.` appears in B's log (2x, one per boot); the string `every chunk runs` exists in **B's binary only**, and `own_only_line.hpp` is absent from map A and from the champion carrier | the three engine logs; `strings` of each binary; `db5bc3ab10:engine/include/strata/prefill/own_only_line.hpp:60` |

Fact 9's derivation, because the two `stage` numbers are **elapsed-since-prompt-start**, not
durations. For A r0 turn 2 they read `32550.3` then `35781.0`, so layers 0-29 took
`35781.0 - 32550.3 = 3230.7 ms`, and layers 30-47 took the read total minus that,
`6166.4 - 3230.7 = 2935.7`. For B r0: `27639.7` then `28950.0`, so layers 0-29 =
`28950.0 - 27639.7 = 1310.3 ms` and 30-47 = `2652.7 - 1310.3 = 1342.4`. The same split
reproduces on every short read in all four logs (A r0/r1, B r0/r1), and each pair sums to its
read total exactly (6166.4, 6047.4, 6140.2, 6045.7, 6162.0, 6072.9; 2652.7, 2846.8, 2770.8,
3085.3, 2764.4, 2657.1). An earlier draft added the two stage numbers as if they were
durations, which exceeded the read total in the same row — that is the arithmetic the review
caught, and it is not what this table now reports.

Two consequences of fact 7 against fact 8, and they are the core of this report: the arms are
**within 19 %** when 2,052 tokens are read, and **2.3x apart** when ~95 are read. That is a
per-request charge, not a rate difference. The fit in fact 6 puts 3.294 s of the 3.369 s gap in
the intercept.

---

## 2. The exact A-vs-B delta

**3.369 s**, of which **3.294 s is the fixed term** and **≤0.054 s is what is left of the
per-token term**. The per-token term is 0.48 ms/token (A's 10.38 against B's 9.90) and the
suffix is 113 tokens at most, so 0.48 x 113 = **54 ms**, not the 75 ms an earlier draft stated.
What **cancels is the common per-token cost**: both arms read the same ~94-116 tokens at
~10 ms/token, so each pays ~1.1 s of it and it drops out of the difference. The per-token
**difference** does not cancel: it contributes 0.48 x 113 = 54 ms, **1.6 % of the gap**. So
3.294 + 0.054 = 3.348 s against a measured 3.369 s, leaving a **RESIDUAL of 0.021 s
(0.6 %)**. The residual is not a term and is not attributed.

The report's own closure of the same fit, for reference: 3,294 ms fixed + 0.48 ms x 2,057 =
4.28 s against a measured turn-1 gap of 4.36 s (`optimisation-report-2026-11-25.md:157-160`).

Everything else in the turn is equal or larger on the fast arm: checkpoint save (fact 2), refill
(fact 3), window read (fact 4), reuse count (fact 5), helper traffic (A 718 reqs / 3,955 rows
against B 584 / 3,113, i.e. 27 % *more* on the slow arm — `read-path-ab.md:2.4`). So the delta
is not lookup, not admission, not eviction, not disk, not the server, and not the checkpoint.

The shape of the cost is the shape of a per-distinct-expert charge: it is **flat in read length**
— the fit's own slope adds only **+7.0 %** on B (2,680 -> 2,868 ms) and **+3.3 %** on A
(6,019 -> 6,216 ms) over the 94 -> 113 step, i.e. +20 % tokens buys well under +20 % cost — and
it holds in **both layer groups** (fact 9, 2.19x and 2.47x). The raw B pair (2,653 -> 3,085 ms,
+16.3 %) is boot noise on top of that slope and is not the shape evidence. The candidate mechanism is
(distinct experts per layer) x (per-expert cost), which saturates near 100 tokens because a
94-token chunk already routes ~84 % of each layer's expert set (K=10 of 512:
1 - (1 - 10/512)^94, `optimisation-report-2026-11-25.md:297-300`). **Honest limit:** a +20 %
change in tokens is too small a lever to separate "per distinct expert pair" from "a flat
per-layer charge" — both predict what fact 9 and the 94-vs-113 pair show. That ambiguity does not
change the bet in §8; it changes which follow-up would refine it (§6 item 2).

What does **not** explain it: the `--short-read` switch. The cliff in §3 is real but both arms
are on the same side of it for this delta (fact 10), so it cannot produce 3.37 s.

---

## 3. Why the champion's 338 ms turn is not a contradiction

The champion's `+19 read in 338 ms` and its `+98 read in 6367 ms` are **two different code
paths**, not one path with a cliff:

| delta tokens | path | cost |
|---|---|---|
| <= 64 (`--short-read` default) | `read_windows`, 5 tokens at a time, misses on the CPU | 19 tok = 338 ms = **17.8 ms/token** (matches the source's "a window costs ~16 ms a token") |
| > 64 | `read_part`, the batched prompt path | 98 tok = 5537-6367 ms = **56-65 ms/token** |

The predicate is `8b51db631c:src/program/generate.cpp:20036-20037` (`b - a > req_short_read` ->
false -> batched), the branch is `8b51db631c:src/program/generate.cpp:21317` /
`:21334` (same file and commit), and the trace line that prints `(batched)` or `(windows)` is
`8b51db631c:src/program/generate.cpp:21382`. So no hypothesis in §5 has to explain both numbers; 338 ms is
evidence *for* the mechanism, since the window path costs 16-18 ms/token while the walk costs
56-65.

**The code already expected a fixed charge.** Its own comment says the batched path "costs
~300 ms per run however few tokens it has" (`8b51db631c:src/program/generate.cpp:20021-20027`).
That is **6-17x below** the 1.75-5.04 s intercept this report measures. The design anticipated a
constant; what is pathological is its magnitude, and that is exactly what the ranking in §5 is
about.

---

## 4. Champion vs B: same charge, one window further apart

Engine-side, on the same ~95-116-token delta and the same 48-layer split:

| arm | read of the fresh suffix | per-layer (48 layers) | ratio to B |
|---|---|---|---|
| B (0.1.64) | 2653-3085 ms | 55-64 ms | 1.0 |
| A (0.1.57 fork) | 6046-6166 ms | 126-128 ms | **2.12-2.32x** (mean 2.24) |
| champion (0.1.57 carrier) | 5436-6367 ms | 113-133 ms | **1.94-2.40x** (mean 2.13) |

The champion sits **on A's side**, not near B, and the per-layer ratio **does not separate the two
0.1.57 arms**: like-for-like it is 2.12-2.32x for A (mean 2.24) and 1.94-2.40x for the champion
(mean 2.13) — overlapping bands, a 5 % gap between the means while the individual pairs span
1.94-2.40x. So the champion's 0.23-0.57 s advantage over A is **not** in its per-token
rate; it is in its **fixed charge**, which is where §8's ordering puts it.

The client-side 1.9-2.2 s is the same charge seen through a different amount of overhead outside
the read, and the champion's pairing is **tight**: matched by turn (the 98-token reads belong to
the 2150-token turn, the 116-token reads to the 2168-token turn), the six pairs are

| read ms | client TTFT s | overhead ms |
|---|---|---|
| 6367 | 6.409 | 42 |
| 6042 | 6.087 | 45 |
| 5537 | 5.580 | 43 |
| 5781 | 5.823 | 42 |
| 5436 | 5.479 | 43 |
| 5694 | 5.737 | 43 |

**42-45 ms of overhead in every pair** — 0.7 % of the read. That is much tighter than the earlier
draft's "~0-0.4 s", and it makes the engine-side number and the client-side number the same
quantity for the champion. (The earlier draft paired `6042` with `5.580`, which is impossible:
a 6042-ms read cannot sit inside a 5.580-s turn. The pairing above is the correct one.)

B, by contrast, pays **1.04-1.51 s** outside its read (client TTFT minus the batched read;
turn 2 **1.04-1.18 s**, turn 3 **1.27-1.51 s**), of which the named parts are the refill
0.59-0.62 s, the window read 0.08-0.11 s and the checkpoint 0.09 s, and the rest is intake. That is why 2.9-3.4 s of engine-side difference appears as
1.9-2.2 s of client difference.

**Limit on this comparison:** the champion's walls come from a live prod run with
`STRATA_PREFILL_TIMING=1` + `STRATA_DECODE_TIMING=1`, B's from bench boots under
`STRATA_TRACE=1` (fact 17), and the contract declares such walls non-comparable (fact 18). The
comparable quantity is the engine's own read timer, which is what the table above uses.

---

## 5. Ranked hypotheses

### 5.1 For the 3.369 s (A - B)

| rank | hypothesis | code path | for | against / bound |
|---|---|---|---|---|
| **1** | **The below-floor staged expert walk is serialised per expert on A**: each routed expert is dequantised to FP16 and run through three FP16 GEMMs, with a **2-expert dequant ring** and **one stream wait per expert** | `8b51db631c:src/prefill/prefill.cpp:456` (`constexpr int DQ = 2`), `:225` (`STAGE = 8`), `:6516` and `:6528` (the two `m.gemm.f16` calls), `:6566` (`cudaStreamWaitEvent(m.cs, m.copied[stage_of[j]], 0)`, per expert), floor `:269` (`kStreamAllMinDefault = 1024`; `:263` is `RING_MAX` and unrelated) | explains flat-in-length and both layer groups; ~48 x ~432 experts ≈ 20,700 staged blobs x ~160 us ≈ 3.3 s (estimate, `read-path-ab.md:121-145`) | the API cost of a record+wait is ~3 us on Linux (`8b51db631c:src/prefill/prefill.cpp:4161-4163`), so the exposure must be DMA latency per blob, not API time; **this is unconfirmed static analysis** |
| **2** | **The kernel class of the sub-floor split**: B runs *all 48 layers* on the int8 kernels even below the floor; A has no int8 expert kernels at all and runs the FP16 path | `db5bc3ab10:engine/include/strata/prefill/own_only_line.hpp:24-26` (`own_only_count_layer`, the `small` split = `i8` if the layer takes int8) and `:60` (the "every chunk runs" wording); `db5bc3ab10:engine/include/strata/kernels/i8_expert_rule.hpp:35` ("without them the layer runs each expert on the FP16 path (4 - 5 times slower on an RX 6700 XT)"); B's boot line (fact 20) | the only arm-stable, binary-level difference that orders B below both 0.1.57 arms; W6 shows the knob binds | **bounded**: disabling B's int8 kernels costs only **6.5 % at pp2k** (B 79.0 against 84.4 tok/s), i.e. ~1.0-1.7 s ≈ 30-50 % of the 3.29 s, no more (`optimisation-report-2026-11-25.md:348-400`); no ~100-token shape was measured |
| **3** | **Residency**: A holds 1,236 fewer expert pairs on stage 1 (4,174 against 5,410 of 9,216), so ~1,040 more blobs stream per run at ~432 distinct experts x 18 layers | `read-path-ab.md:2.3`, A `:74`, B `:57` | same direction, per-pair shape | ~55 % streamed against ~41 %; it changes the *number* of pairs, not the per-pair cost, and it cannot be sized without the per-pair cost that hypothesis 1 needs anyway |
| ~~4~~ | ~~THP / `STRATA_POOL_NOHUGEPAGE`~~ | `7f68dd9db7:src/core/ram_pool.cpp:249-262`; `8b51db631c:src/core/expert_source.cpp:4039` | B is the only arm with it | **rejected, twice**: A's binary contains **0** occurrences of the string, so the env is a no-op on A and any A leg with it reads as a false negative; and the expert weights come from mmap'd pack files, not from the arena (`read-path-ab.md:2.4`). The A-side madvise cite is **conditional** — it sits inside `if (arena != nullptr && numa.place)` (`:4038`) and A sets no `STRATA_NUMA_SPLIT` (checked: no NUMA key in A's leg config), so it does not fire; the mmap reason is the decisive one |

Ordering logic: hypothesis 2 is capped at ~40 % by a measurement, hypothesis 1 is the only
candidate that can carry the remaining ~60 % and it predicts both shape facts. Hypotheses 1 and 2
are not exclusive; their sum is the fixed charge.

### 5.2 For the 2.202 s (champion - B)

| rank | hypothesis | code path | for | against / bound |
|---|---|---|---|---|
| **5** | **The same per-expert FP16 walk, on the 0.1.57 carrier**: the champion prints `one gemm.f16 (hipBLAS) launch per expert` for **every chunk** | `7f68dd9db7:src/prefill/prefill.cpp:2363-2369` (the print, gated on `STRATA_PREFILL_TIMING` and `!mmq_plan().any`, inside `Prefill::carve`, once per chunk shape) | **positive evidence only**: ≈2,200 such prints; and its per-layer ratio is **1.94-2.40x** B's on the identical shape, mean 2.13 (fact 14 against fact 1, as §4) | cross-window (hypothesis 7). The absence of an int8 line is **not** evidence — that string exists in B's binary only (fact 20), so A and the champion cannot print it whatever kernels they run |
| **6** | **The champion-only env keys price a per-fill or per-read charge**: `STRATA_REFILL_STAGE_ALL=1` stages every hit-admit fill through the pinned ring; `STRATA_POOL_READ_WINDOW=8` bounds the pool miss reads; `STRATA_STAGE_TRIM=1` trims each later card's dense weights; `STRATA_SESSION_RESTORE_PINNED=1` page-locks restore blocks | `7f68dd9db7:src/core/expert_cache.cpp:973-1000` (`dma_from_host`; the gate at `:980`); `7f68dd9db7:src/core/pool_expert_store.cpp:117-123`; `7f68dd9db7:src/program/generate.cpp:5776-5784` (`trim_asked` at `:5780`, the `STRATA_STAGE_TRIM` getenv gate at `:5781`; the parent corrected this cite after the fold put it at 5740-5743, which is the native-pack print); `7f68dd9db7:src/core/conversation_file.cpp:1750-1754` (`pin_` / `order_`, the latter reading `HSA_USERPTR_FOR_PAGED_MEM`) | the champion is the only arm carrying them, and A/B differ in exactly one env key, so only these can explain the champion-specific part | none measured at the ~100-token shape. **Also**: on HIP a pool-sourced fill is staged **always** — `const bool stage = stage_all || ptr_guard_in_pool(host_src)` (`expert_cache.cpp:989` in the carrier) — so `REFILL_STAGE_ALL`'s *incremental* cost is only for **non-pool** sources, which is a narrower claim than "every fill" |
| **7** | **Instrument/window confound**: the 2.2 s is partly the difference between a live `PREFILL_TIMING+DECODE_TIMING` run and a `STRATA_TRACE` bench boot | `port_ab_contract.py:497-560` (the "never comparable wall" rule) | the contract forbids the comparison that produced 2.202 s | it cannot be *dismissed*, only excluded by putting the champion on the same instrument (§6, item 3). Note it does not remove the gap: the champion's own read-to-TTFT overhead is 42-45 ms (§4), so the engine-side read is the dominant term |

---

## 6. Discriminating measurements, cheapest first

Every item boots engines on **the two Radeon VIIs and the 3080 expert helper**, so every item
needs a **prod-down window** — this is the journal's own condition on the A8 row
(`optimisation-report-2026-11-25.md:508`, "prod down"). The boots also stay off `:8009`: trial
socket only.

| # | measurement | what it decides | prod cost | pass / fail |
|---|---|---|---|---|
| **1** | **B at the short shape with `STRATA_EXPERT_I8=0`** — declared as A8, never run | hypothesis 2 against 1: the only measurement that separates the kernel class at the ~95-token shape, where the fixed term is 99 % of the gap instead of 77 % | **prod down**, one boot | **PASS** = the boot line changes from `48 of 48 layers on the int8 kernels` to `... on the FP16 path` **and** the batched read rises from 2.65-3.09 s toward 4-5 s. **FAIL** = the line changes and the read stays within ~10 %, i.e. hypothesis 2 is its measured 6.5 % and hypothesis 1/3 carry the rest |
| **2** | **A with `STRATA_PREFILL_TIMING=1`** (§6 row 9b; both timing strings verified present in the A binary) | splits A's read into wait-copy / gather / host-grouping against dequant / GEMM, i.e. hypothesis 1 against 2+3 without changing the path; also the only item that can separate "per pair" from "per layer" (a second delta size, ~2x) | **prod down**, one boot | wait-copy >= 2 s -> hypothesis 1; dequant+GEMM dominant -> hypothesis 2 |
| **3** | **one ttft3 leg on the champion with `STRATA_TRACE=1`** | hypothesis 7, and puts the 2.2 s on the same footing as the 3.37 s (read / checkpoint / refill / windows split) | **prod down**, one boot, and it displaces the live champion | if the champion's read is still 5.4-6.4 s on B's instrument, the 2.2 s is engine, not instrument |
| **4** | **champion with `STRATA_REFILL_STAGE_ALL` unset** | hypothesis 6, its main key | **prod down**, one boot | a read drop of ~1 s prices the key; a drop under 200 ms retires it |

Item 1 needs no new code and no new arm: arm B's binary is the only one that carries the knob
(`STRATA_EXPERT_I8` appears in neither A's nor the champion's binary), and the knob's binding was
already proved under W6 by the boot line changing.

---

## 7. What could not be verified (unconfirmed static analysis)

| item | why it is not confirmed |
|---|---|
| A's binary was built from `8b51db631c` | no commit stamp in `4b8251e9...`; the tree is not frozen. Corroborated only by version, construct numbering and the 0 int8 strings |
| the champion's binary was built from `7f68dd9db7` | by build record (`run/candidate-pin-20261201-upstream-ports/README.md`: `build-ports`, 2026-12-01 00:29, engine files byte-identical to the carrier), not by a stamp |
| the ~20,700 staged blobs x ~160 us = 3.3 s arithmetic of hypothesis 1 | the per-blob exposure was never timed on this box at this shape; 160 us is the source-diff estimate (`read-path-ab.md:142`), and the API cost alone (~3 us) would be 60 ms |
| "A's walk is at ring depth 2" | read from `DQ = 2` / `STAGE = 8` in map A, not from an A log (A prints no ring line) |
| the champion's per-layer *split* (which layers take int8, if any) | the carrier predates `own_only_line.hpp` and prints no `prompt kernels:` line; only the per-chunk FP16 down config is direct evidence |
| hypothesis 2's size at ~100 tokens | W6 measured pp2k/pp8k/144k only, and its legs carry no `strata trace:` lines |
| the 2.202 s itself | cross-window and cross-instrument (facts 17, 18); it is a real observation of two instrumented runs, not a contract-comparable wall |
| "per distinct expert pair" vs "per-layer fixed charge" | at 94 vs 113 tokens (+20 %) the two are indistinguishable in this data (fact 9 and fact 1 agree with both) |
| the effect of the champion-only env keys | none has been booted at this shape; the claim is from the code that reads them, not from a delta |

---

## 8. The bet

**Bet on hypotheses 1 + 2 as one mechanism:** the ~3.3 s fixed charge is the below-floor staged
expert walk, priced per distinct expert (hence flat in read length and present in both layer
groups), and the per-expert price is set by the build's kernel class and staging depth — B's
0.1.64 runs all 48 layers on the int8 kernels with a grouped flush; A's 0.1.57 fork and the
champion's 0.1.57 carrier run per-expert FP16 dequantise + GEMMs, A at a 2-deep ring with one
wait per expert.

That mechanism **orders B below the other two**, and no further. The fixed-charge ordering it
predicts is

| arm | fixed charge | how |
|---|---|---|
| B | **1.75 s** | the fitted intercept (fact 6) |
| champion | **4.47-4.81 s** | 5436 - 9.90 x 98 = 4.47 s at its fastest sample; 5780 - 9.90 x 98 = 4.81 s at its mean, using B's per-token rate |
| A | **5.04 s** | the fitted intercept (fact 6) |

The kernel class cannot produce the **champion-below-A** step (0.23-0.57 s): both are 0.1.57
without the int8 kernels, so that step needs hypothesis 3 (residency) or hypothesis 6 (the
champion-only keys), and neither is measured. The champion's staging depth is also unknown (§7).
So the honest claim is: **the mechanism explains why B is ~3 s ahead of both 0.1.57 arms; the
champion-vs-A step is open.**

**Cheapest next measurement: item 1 — one boot of arm B at the short shape with
`STRATA_EXPERT_I8=0`.** One env key, no code, no build, trial socket, **one prod-down window**.
It is the only measurement that separates the ~60 % from the ~40 % at the shape where the gap
actually hurts, and its pass/fail is a boot line that the harness already checks.
