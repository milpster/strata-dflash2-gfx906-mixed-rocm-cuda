# review: read-path knob window (SWAPIN_DEPTH / STAGER_BATCH / IO_PREFETCH)

target: bench/fault-va/out/readknob-2026-11-29.md (134 lines, commit 8257444414 + 892d860226)
reviewer: oracle (read-only). evidence: logs/K{0,1,2,3}.engine.log, configs/K*.json,
records/K*/*-dec144k.json, extract_leg.py, gate55-2026-11-29/logs/gate55_base.engine.log.
tags: [M] measured from these artifacts, [D] derived by reading artifacts/source, [S] source/docs, [U] unverified.

## verdicts

| # | claim (report line) | verdict | why |
|---|---|---|---|
| 1 | K1 is a regression, "CUDA0 c1 wall +34.5 %" (:12, :92) | **SUPPORTED** | c1 31,555 vs 23,468 ms = +34.5 % [M]. Direction and c1 magnitude hold. |
| 2 | per-chunk CUDA0 table (:78-81) | **WRONG from c2** (K1, K2 only) | two cells off by one print position; strand +11.4 % is really **+8.2 %** [M]. §1. |
| 3 | K2 is an exact replicate of K1, not an independent arm (:13, :31-32) | **SUPPORTED** | boot lines: K0 "runs up to 64 (ring 128)", K1/K2 "runs up to 128 (ring 128)" — identical window [M]. |
| 4 | K3 (IO_PREFETCH) is a weak positive (:14, :98-110) | **NOT SUPPORTED** | the knob arms `FileExpertSource`, which is **not** `srcp` on this tuple, so its 8 to-read threads had nothing to read; the -2.3 % window delta is noise [S]. §3. |
| 5 | mechanism: "the read window at depth 64 is already past the optimum … deeper hurts monotonically" (:17-18, :92-95) | **WRONG for this arm** | every prompt expert byte is read through `PoolExpertSourceAdapter::copy_blobs` -> `store_.acquire` under one mutex: read depth is **1 at every SWAPIN_DEPTH**. The knob moved claim granularity only [S/D]. §2. |
| 6 | K0 is the control (:11) | **SUPPORTED**, with a +4.5 % caveat | 309.8 tok/s vs gate55 A 296.5 tok/s; same tuple, same night, same sign as the gate spread [M]. |
| 7 | "split by print order, uniform across these logs" (:126-127) | **FALSE** [M] | K1/K2 do not print A,B,A,B. This is the root cause of verdict 2. §1. |
| 8 | "their 0.5 % agreement" (:118-119) | **WRONG** | K1 465,957 vs K2 471,833 ms = 1.3 % as printed, 1.4 % corrected [M]. |

Net: the window keeps one usable result — **K1's c1 wall and strand cost are real** — and loses three:
the strand magnitude, the K3 positive, and the read-depth explanation. The table must be rebuilt from the
logs before this is cited anywhere.

## 1. the table error (one swapped cell pair per row, not a shift)

Print order, verbatim from the logs [M]:

| leg | first chunk lines as printed |
|---|---|
| K0 | c1, c1, c2, c2, c3, c3, … (strict A,B alternation) |
| K1 | c1, **c2**, c1, c2, c3, c3, c4, c4, … (A1, A2, B1, B2, then alternating) |
| K3 | strict A,B alternation |

`extract_leg.py:34-37` takes `lines[:18]` and pairs `pairs[0::2]`/`pairs[1::2]`, assuming alternation. For K1/K2 the
first four lines are A1, A2, B1, B2, so the report's CUDA0 row is `[A1, B1, A3..A9]` and its CUDA1 row is
`[A2, B2..B9]`. Exactly one cell pair is exchanged: report CUDA0.c2 = 416.4 tok/s (39,350 ms = **B1**) where the
truth is **625.5** (26,193 ms); report CUDA1.c1 = 625.5 where the truth is **416.4**.

Corrected CUDA0 (binding, tok/s) [M]:

| leg | c1 | c2 | c3 | c4 | c5 | c6 | c7 | c8 | c9 | strand ms | vs K0 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| K0 | 698.1 | 505.9 | 348.1 | 333.6 | 327.4 | 310.8 | 306.2 | 300.2 | 230.9 | 418,358 | — |
| K1 | 519.2 | **625.5** | 352.2 | 309.2 | 296.5 | 283.2 | 274.7 | 269.1 | 207.0 | **452,800** | **+8.2 %** |
| K2 | 516.8 | **599.6** | 344.7 | 306.7 | 292.7 | 280.9 | 273.0 | 262.4 | 205.6 | **459,089** | +9.7 % |
| K3 | 691.7 | 503.6 | 344.0 | 334.3 | 321.6 | 308.0 | 299.1 | 276.4 | 237.2 | 425,065 | +1.6 % |

Only K1/K2 c2 (and their CUDA1 c1) change; K0/K3 are untouched because they alternate from the first line.
The regression survives at +8.2 %, still outside the pre-committed ±5 % rule; **the +11.4 % quoted in §4 and the
"1.26 % replicate" are artifacts of the pairing, not of the run**. The corrected shape also matters: on both 128
legs c2 is FASTER than c1 (K1 26,193 < 31,555 ms; K2 27,325 < 31,705 ms) and the decay knee moves from c2 to c3.
K1 c1+c2 = 57.7 s vs K0 55.9 s (+3.2 %), K2 59.0 s (+5.6 %): "slower from the first chunk" is true at c1 and
partly recovered by c2, so the report's "monotonic decay, no knob flattens it" needs to say *the c1 knee deepens*,
not that the whole strand shifts.

## 2. the mechanism the report states cannot be produced by this arm

The champion tuple runs with `STRATA_RAM_BUDGET_MIB`, so `srcp = ram_budget_managed ? adapter : src`
(src/program/generate.cpp:8648 [S]) and every prompt expert read is `PoolExpertSourceAdapter::copy_blobs`
-> `store_.acquire(l,e)` (src/core/pool_expert_source_adapter.cpp:210, :227), which takes the store's `mu_` for the
whole read (src/core/pool_expert_store.cpp:345). `copy_blobs` walks its run with `kCopyLeaseWindow = 4` leases and
one pread at a time. Therefore:

| what the knob could move | what it cannot move |
|---|---|
| how many blobs one stager thread claims per call (64 vs 128) | the number of reads in flight: **1**, under the store mutex, at every setting |

`swapin_window` (include/strata/core/swapin_depth.hpp:50-63, threads=32) sets run and ring; the boot lines confirm
run 64/ring 128 (K0) vs run 128/ring 128 (K1/K2). With ~455 jobs per layer (13,645/30) a run of 128 lets ~4 threads
hold claims where 64 lets ~7. That is a scheduling/granularity difference, and it is the thing that was measured.
"The read window at depth 64 is past the optimum" [S] is not established by these legs: the read window never changed.
The defensible statement is the empirical one already in §0: **on this tuple, 128 is slower than 64**. Keep that,
drop the depth explanation until a leg changes the actual read depth.

## 3. K3 is inert on this arm, so its positive is a measurement artifact

`STRATA_IO_PREFETCH=1` arms `FileExpertSource`'s direct-window prefetch; on this tuple `srcp` is the pool adapter, so
the threads it starts have no reads to issue [S]. The evidence in the report does not rescue it:

| pair in the report | problem |
|---|---|
| cold window 105.13 -> 102.71 ms (-2.3 %), acceptance 66.7 -> 69.7 % (:100-108) | -2.3 % is inside this box's leg noise (the report itself says ±8 %); n=1 |
| COLD TG 26.9 -> 27.5 paired with **WARM** TG 37.4 -> 41.8 (:103, :109) | the two columns are different request types; the +11.8 % is not a cold-leg result |
| matched warm spans 74.77 -> 66.93 ms (-10.5 %, 2.79/2.80 tok/window) | warm TG inside **one** boot varies 32.2 / 36.5 / 41.5 tok/s (gate55_base.engine.log), so warm TG is not a leg-level metric at n=1 [M] |

## 4. what this window leaves standing, and the design impact

| finding | status |
|---|---|
| the champion's stager setting (64) is empirically better than 128 on this tuple | [M] keep, without the read-depth story |
| cold prefill is dominated by the pool's per-pair serialised work, not by staging depth | [D] the only read-side lever this window leaves |
| K3 (io prefetch) changes nothing on the pool arm | [S] drop the "weak positive" |
| anything about the new `STRATA_POOL_READ_WINDOW` | **not measured** — it is not in engine 87d26778 (`strings` has no such symbol) |

Two carry-overs for the cold-fill validation window:

- **The pool-free control leg must pass `--mmap-experts` explicitly** as well as unsetting `STRATA_RAM_BUDGET_MIB`;
  without it `srcp` becomes `arena_src`, a third arm (design-coldfill-2026-11-29.md E.136).
- **Run the reviewed binary, not this one.** build-906/strata (sha 76bee020…, 07:17) carries `gpu=%d` on both chunk
  lines (src/prefill/prefill.cpp:7174, :7186), so the strand split that this window had to guess at is printed. Do not
  reuse `extract_leg.py`'s pairing on the next window; read the field, or the stage's expert count (13,645 vs 7,558).
