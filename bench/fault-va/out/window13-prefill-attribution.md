# Window 13 — where prefill time goes, and the mechanism behind it

**Artefacts** (read-only analysis, 2026-11-27). Engine `20b86c87`, `STRATA_PREFILL_TIMING=1`, guard off,
2 cold 58k reads (seeds 1730/1731), boot `20261127-213100`. Sources cited as `file:line` from the **deployed
worktree** `/mnt/srcds/Strata-wt-helper-ipc` (HEAD `5f0ddfcd30`), which is what `build-906/strata` was built from.

- Engine log (cited as `E:n`): `bench/fault-va/out/diag/logs/W8-A-pp-r0-20261127-213100.engine.log` (27,607 B).
- Harness log: `.../logs/validate-20261127-213100-boot1-20261127-212939.log` (cited `B:n`).
- Summary: `.../validation/20261127-213100.md` (2 reads, 0 faults, mean **227.7 tok/s**).

> **Artefact hazard, flagged.** `.../logs/W8-A-pp-r0.engine.log` (the alias the brief points at) is **being
> overwritten right now by window 15** (mtime 21:47, 12,130 B, zero timing lines). The timestamped copy above is
> the settled one and is the only one cited here. Also: it holds **36** `strata prefill timing` lines, not 42
> (16 chunk + 10 group + 10 host).

## 0. How to read the log: two stages, two lines per chunk

The read is a 30/18 layer split (E:45) with a chunk pipeline, so **every chunk index is printed twice**, once by
each stage. The first stage (layers 0-29, CUDA0) is called once for the whole prompt and prints one cumulative
group line at its end (`E:96`, `E:144`, n = 58,395 / 58,455). The last stage (layers 30-47, CUDA1) is handed one
chunk per call (`prefill.cpp:6981-6987`, `6995` "the last stage reports the chunk") and prints one group line per
chunk (`E:83,88,93,99` and `E:131,136,141,147`). So **CUDA0's per-phase shares are cumulative over 4 chunks; CUDA1's
are per 16,384-token chunk.** Do not compare the two directly.

## 1. Attribution (measured; every figure has its line)

### 1a. The read wall, per read

| segment | read 1 (230,359 ms, E:123) | % | read 2 (289,597 ms, E:151) | % |
| --- | ---: | ---: | ---: | ---: |
| CUDA0 stage chunk loop, 4 chunks (E:96 / E:144 wall) | 183,563 | 79.7 | 235,479 | 81.3 |
| CUDA1 stage's last chunk group (E:99 / E:147 wall) | 27,085 | 11.8 | 32,181 | 11.1 |
| conversation-cache disk park (E:122 / E:150) | 1,728 | 0.8 | 1,712 | 0.6 |
| **unmeasured residual** (intake, checkpoints, verifies, park-gain) | 17,983 | 7.8 | 20,225 | 7.0 |

The residual is `read wall − the three rows above`; it is not printed by any timing line. The read is
**CUDA0's loop plus CUDA1's tail chunk**: the pipeline overlaps CUDA1's first three chunk groups but not its last.

### 1b. Inside CUDA0's chunk loop (the critical path)

| phase | read 1 (E:96, GPU 183,405 ms) | read 2 (E:144, GPU 235,319 ms) |
| --- | ---: | ---: |
| **gemm down** | **115,658 (63.1%)** | **168,295 (71.5%)** |
| gemm gate/up | 18,397 (10.0%) | 18,483 (7.9%) |
| qsa attn | 11,272 (6.1%) | 10,892 (4.6%) |
| gdn + gdn recurrence | 5,889 + 4,151 (5.5%) | 5,970 + 4,163 (4.3%) |
| hc read: down+silu | 3,241 (1.8%) | 1,981 (0.8%) |
| dequant | 2,943 (1.6%) | 2,850 (1.2%) |
| qsa select / qsa proj | 2,416 / 2,295 (2.6%) | 2,412 / 2,285 (2.0%) |
| combine | 2,019 (1.1%) | 1,967 (0.8%) |
| **wait copy** (GPU stalled on expert copies) | **5,015 (2.7%)** | **6,000 (2.5%)** |
| embed+steps / router+shared / host grouping | 1,044 / 1,312 / 1,148 (1.9%) | 997 / 1,307 / 1,043 (1.4%) |
| hc read, all other hc sub-phases | 16 + 1,981+1,493+605+400 | 16 + … |

(All other phases are ≤ 0.6% each; the brief's "embed+steps 0.4-1.5%, gdn 1.6-3.2%, qsa proj 0.8-1.3%, hc read
0.0%" reproduce exactly at E:96/E:144 and E:83/88/93.)

### 1c. Inside CUDA1's equal-sized 16,384-token chunks (E:83, E:88, E:93; tail E:99)

| | chunk 1 | chunk 2 | chunk 3 | tail 9,243 tok |
| --- | ---: | ---: | ---: | ---: |
| wall (group line) | 41,224 | 48,646 | 56,954 | 27,085 |
| GPU timeline | 39,783 | 47,221 | 55,532 | 26,296 |
| **gemm down** | 14,930 (37.5%) | 21,597 (45.7%) | 29,398 (52.9%) | 3,957 (15.0%) |
| gemm gate/up | 4,178 | 3,977 | 3,991 | 3,125 |
| **wait copy** | 11,102 (27.9%) | 12,677 (26.8%) | 12,649 (22.8%) | **13,045 (49.6%)** |
| qsa attn | 2,317 | 2,444 | 2,452 | 1,459 |
| qsa select | 163 | 517 | 732 | 563 |
| dequant | 1,277 | 1,130 | 1,131 | 1,087 |

wall − GPU = 1,441 / 1,425 / 1,422 / 789 ms = exactly the "after each chunk" host work of that stage
(E:84, 89, 94, 100). So **the GPU is busy 96.5-97.5% of every chunk wall**; the host is not idle-waiting at the
chunk level.

### 1d. Share of the wall spent waiting on the host expert path

Split by stage, because the two differ by an order of magnitude:

| | stall on expert copies ("wait copy") | as % of that stage's GPU timeline | as % of the read wall |
| --- | ---: | ---: | ---: |
| CUDA0 (layers 0-29), read 1 / 2 | 5,015 / 6,000 ms | 2.7 / 2.5% | 2.2 / 2.1% |
| CUDA1 (layers 30-47), chunks 1-3 | 11,102-12,677 ms per chunk | 22.8-27.9% per chunk | — |
| CUDA1, 9,243-token tail chunk | 13,045 ms | 49.6% | 5.7 (of read 1) |

**So: on the producer stage the host expert path is *not* the bottleneck (2.5-2.7%); on the consumer stage it is a
first-order term (23-50%).** `experts_host` itself is ~100% of each chunk wall (95.4-100.0%, E:80…E:146) — that is
structural, not a bottleneck measure; see §3.

### 1e. The instrumentation cost of `STRATA_PREFILL_TIMING` cannot be resolved here

| | read 1 | read 2 | mean |
| --- | ---: | ---: | ---: |
| w13, **timing on** (`20261127-213100.md`) | 253.5 | 201.9 | 227.7 |
| w12, timing off, same sha (`20261127-163000.md`, 4 boots) | 286.5 / 295.1 / 320.3 / 295.2 → 299.3 | 228.8 / 253.5 / 282.6 / 250.4 → 253.8 | 263.5 |
| w11b, timing off (`20261127-142500.md`, 4 boots) | 220.9 / 240.7 / 232.9 / 225.9 → 230.1 | 179.2 / 179.1 / 171.9 / 172.5 → 175.7 | 190.6 |

Window-to-window spread on *uninstrumented* read 1 alone is **220.9-320.3 tok/s (45%)**, and w13 ran with *more*
free memory than either (min avail 12,334 MiB vs 8,237 / 6,552). w13's 253.5 sits inside the uninstrumented range.
**Verdict: the knob's overhead is ≤ the window-to-window spread and is not measurable from this data. It is *not*
shown to be material, and it is not shown to be free.** An in-boot A/B (2 reads with, 2 without, same boot) is the
only clean test.

## 2. The per-chunk growth: what it is not, and what is left

Measured, both stages, equal 16,384-token chunks:

- CUDA0: 25,186 → 41,548 → 53,308 → 62,231 ms (E:80, 85, 90, 95), **×2.47**.
- CUDA1: GPU 39,783 → 47,221 → 55,532 ms (E:83, 88, 93), **×1.40**; of the +15,749 ms, **gemm down is +14,468
  (91.9%)**, wait copy +1,547, qsa attn +135, everything else flat (gate/up 4,178→3,991, dequant 1,277→1,131).

What it is **not**, each excluded by a number or a source line:

| candidate | excluded by |
| --- | --- |
| expert-cache LRU thrash | the device cache is `PROFILE, ranked by routing frequency, **no eviction**` (E:42), pre-filled 4,951/4,951 and 4,174/4,174 at boot (E:38, E:45). Nothing is evicted during the read, so there is no miss *growth*. |
| a growing staged byte count | the stream plan is *stream-all*: every non-resident expert of every layer, once per chunk, unconditionally (`prefill.cpp:3983-4025`; `prefill_plan.hpp:11-13`: "a chunk of stream_all_min_tokens or more streams EVERY expert the GPU does not hold, once per chunk"). Bytes per chunk are constant by construction. |
| pool / staging throughput decaying | "wait copy" is flat, 11,102 → 12,677 → 12,649 ms (E:83, 88, 93), and so is "host staging" per chunk (39,501 / 47,178 / 55,271 ms → equal to the chunk wall, §3). |
| foresight swap or the router look-ahead | 0 experts served, 0 copies (E:121, E:149). |
| VRAM pressure *within* the read | free VRAM is constant at 284 MiB through read 1 (E:76, E:78); the 71 MiB warning is at the *start of read 2* (E:125), and the capture ladder (124 → 86 → 71 MiB) runs *after* read 1. (Same card state during chunks 1-3.) |
| attention / prefix length | qsa attn is flat (2,317 → 2,444 → 2,452, E:83/88/93); only qsa select grows (163 → 517 → 732), i.e. 0.4 → 1.3% — the length-dependent term is real but small. |

What **is** left: the growth is entirely inside the MMQ **down** product, whose cost model is a grouped launch
gridded by `max_rows` — "the most rows one expert has (the launch grid)" (`moe_mmq.hpp:67`), set per group as
`dn.max_rows = maxr` (`prefill.cpp:6414-6459`, assigned at `:6459`). Every expert of a group pays the group's widest expert, so the
phase is super-linear in routing skew, and it is strongly non-linear in token count: the 9,243-token tail chunk
(56% of 16,384) costs 3,957 ms, **13.5%** of the 29,398 ms the full chunk cost (E:99 vs E:93).

**Honest limit:** the log prints neither `experts_streamed` per chunk nor `maxr`/`ngx` per layer, and the growth
breaks monotonicity once (read 2: chunk 6 36,075 ms, E:136 → chunk 7 35,450 ms, E:141), so "skew grew" is the *cost
model* the data points at, not a proven cause. The one-line instrument that settles it: log
`stats_.experts_streamed`, the layer's `ngx` and `maxr` per chunk at `prefill.cpp:6924`.

**Cross-check that rules out "positional degradation":** the 240k practical legs ran 239,393 tokens at **324.1 tok/s**
(738.668 s; `bench/fault-va/out/review-tg-ab/review-final-docs.md:25`, same engine) — *better* per token than this
window's 3.95 ms/token, on 4x the chunks. Whatever grows here does **not** keep growing with position; this
window's chunk-level rate (16,384 / 41.2 s = 397 tok/s) is already above the 240k legs' aggregate. The 58k shape's
227.7 tok/s is dominated by the 19-20% that is *not* the chunk loop (§1a) and by read 2.

## 3. What `experts_host` actually measures: **(c) both, undifferentiated** — and it is issue-thread time, not wall-wait

Exact path (deployed worktree):

1. The staging plan queues one job per non-resident expert per chunk (`prefill.cpp:3983-4025`):
   `m.src->transient(l,e)` → the source itself fills the stager buffer (`:4001-4004`); otherwise the file/mmap
   pointer goes in as a job (`:4017-4021`).
2. `issue_until` (`prefill.cpp:4037-4058`) does, per entry: `m.stager->wait(en.job)` → `cudaMemcpyAsync(...H2D...)`
   → `cudaEventRecord`, wrapped by `ms_experts_host += ms_since(th)` (`:4049-4055`). Declared as "host time
   staging non-resident experts" (`include/strata/prefill/prefill.hpp:36`).
3. `Stager::wait` is a **spin** on the `ready[]` flag (`prefill.cpp:918-921`); the worker sets it after either a
   plain `memcpy` from the file/mmap (`:845-846`) or `from->copy_blobs(...)` (`:858`).
4. For helper-held expert pairs `copy_blobs` is `RemotePrefillSource::copy_blobs`
   (`src/core/remote_experts.cpp:912-960`): one batched `copy_cached_blobs` D2H from the helper's VRAM, **blocking**
   (`:942`), and the misses go on to the file source in the same call (`:957-958`).
5. With the threaded issuer the same counter is merged from the issuer thread (`prefill.cpp:4106, 4163, 6907`).

Therefore:

- **It is both**, in one number: the engine's own host pool reads (file/mmap → stager buffer), the helper round
  trip (helper VRAM → pinned buffer, over the socket), and the H2D *enqueue* — for whichever job is at the head of
  the queue. It cannot be split by source from this log: `helper_blobs_` / `helper_bytes_`
  (`remote_experts.cpp:951-952`) are accumulated and never printed.
- **It excludes the transfer**: the DMA is only *enqueued*; the GPU-side stall is a separate phase, "wait copy",
  whose mark is recorded **before** `wait_copied` (`prefill.cpp:6538, 6567`), so it is charged correctly.
- **It is not a bottleneck metric.** The issue thread has no other work, so it is either spinning in
  `Stager::wait` or enqueuing; its busy time is ≈ the chunk wall by construction (hence 95.4-100.0% in every chunk
  line). The bottleneck evidence is 1c/1d: GPU-busy 96.5-97.5% of the wall, with 2.7% (CUDA0) / 23-50% (CUDA1) of
  that GPU time *stalled on copies*, and 63-72% of it in the down product.

**Why the host path is so large at all** (this is the structural finding): the prompt path **borrows 4,029 CUDA0
cache slots (7.45 GiB) and 3,743 of CUDA1's 4,174 (7.45 GiB) for its own buffers** (E:61, E:62;
`generate.cpp:929-931`), and "a lent slot's expert is **not in VRAM** during the prompt" (`prefill_plan.hpp:11-13`).
Arithmetic from the log's own counts: 4,951 − 4,029 = **922** and 4,174 − 3,743 = **431** slots still hold experts,
i.e. **1,353 of the 9,125 profiled pairs (14.8%)**, so each chunk streams **~23,223 pairs ≈ 49 GB** at ~2.1 MB per
blob (largest blob 2.66 MB, E:12) — about **3 MB of expert bytes per token**. At the observed 41-62 s per chunk
that is 0.8-1.2 GB/s of host traffic (page cache holds only 41% of the experts, E:29).

## 4. Optimization candidates the data supports, ranked

Ranked by (share of time attacked × strength of evidence). Each has its one test.

| # | candidate | why this data supports it | the one test |
| ---: | --- | --- | --- |
| 1 | **Choose the prefill chunk from the I/O model instead of the fixed `--prefill 16384`** | Each chunk re-streams *every* expert the GPU does not hold (`prefill_plan.hpp:11-24`), so **the chunk count, not the chunk size, sets the I/O**: 4 passes × ~49 GB ≈ 200 GB per read. `prefill_plan::choose` exists for exactly this and was bypassed by the explicit flag. Smaller chunks are strictly worse here (more passes); bigger ones are VRAM-bound through the loan. | one boot, 3 reads: `--prefill 16384` (today), `--prefill auto`, `--prefill 24576`; compare read wall + `tokens/read` and print the planner's predicted vs actual seconds |
| 2 | **The MMQ down product (63.1 / 71.5% of the critical stage, +91.9% of the growth)** | §1b, §2: one phase, gridded by `max_rows` (`moe_mmq.hpp:67`), super-linear in skew; a 10% cut is ~5% of the read | add `maxr`/`ngx`/`experts_streamed` per chunk to the chunk line (`prefill.cpp:6924`), then A/B group composition (`STRATA_MMQ_GROUP_SORT`, `MMQ_GROUP`) on one 58k read |
| 3 | **Shrink the prompt path's loan so more experts stay resident** | 7,772 of 9,125 cache slots are lent to buffers for the whole prompt (§3); every one recovered removes ~2.1 MB per chunk from the stream, and needs no new code (the ring is only 162 MiB of the 7.45 GiB — E:63 — so the per-token buffers are the mass) | one read with `--no-prefill-borrow` (or a smaller `STRATA_PF_GROUP_SCRATCH`/`STRATA_RING_BYTES`) at a chunk that still fits; compare wait copy + wall |
| 4 | **CUDA1's copy stall (23-50% of that stage's GPU time, 48% of its tail chunk)** | §1c/1d: the consumer stage, not the producer, starves; `STRATA_PREFILL_ROUTED_STREAM=1` drops entries no token of the chunk routes to (`prefill.cpp:4076-4084`), which is exactly this stall (eligibility: single GPU, no peer prompt ring — worth checking, the peer ring is off here, E:75) | one read with `STRATA_PREFILL_ROUTED_STREAM=1`; compare "wait copy" on E:83-type lines |
| 5 | **Give the card VRAM back (`--vram-reserve-later-mib 600`, the engine's own advice)** | read 2 ran at 71 MiB free (E:125) and was 20% slower per token than read 1 at 284 MiB (E:78), with the down product's share up 63.1 → 71.5% | one boot, 2 reads, same seeds, reserve raised; compare read 2's chunk walls |
| 6 | **Print the helper's blob share** (`helper_blobs_`/`helper_bytes_`) | the helper holds 3,655 of 15,451 eligible pairs (E:47, E:50) ≈ 24% of a chunk's pairs, but its byte/time share is unobservable today | add the counter to the read summary line (`remote_experts.cpp:951-952`); only then judge `--expert-helper-slots` / `--expert-helper-relay` |

Not supported by this data (do not fund them on this evidence): larger device cache (VRAM is at 284/71 MiB — there is
no room), `STRATA_IO_PREFETCH=1` (the engine's own rule: it pays from 55% page-cache coverage; this box has 41%,
E:29), `STRATA_SWAPIN_DEPTH` beyond 64 (already 64 / ring 128, E:63, and the stall is not in the pool).

## 5. What this window does NOT answer

- **The 240k shape's staging mix.** Its 324.1 tok/s (`review-tg-ab/review-final-docs.md:25`) has no
  `STRATA_PREFILL_TIMING` run; whether its per-chunk cost is the same down-product term is unknown.
- **The short-prefill regime** (< one 16,384 chunk): the loan, the pipeline and stream-all all change shape there;
  no read in this window is that small (the tail chunks are 9,243/9,303 tokens *inside* a longer read).
- **Decode.** 8 tokens per read. E:124/E:152 are decode-only (93.5% / 97.0% hit rate) and say nothing about prefill.
- **Whether the growth continues past chunk 3.** Only three full chunks per read; the 4th is partial.
- **The instrumentation cost** (§1e): no in-boot A/B.
- **Routing skew / `maxr` per chunk** — the two counters that would turn §2's cost model into a cause.
- **The 7.8% residual** (§1a) is a subtraction, not a measurement: it bundles intake, the conversation-cache
  checkpoints, the verify captures and the harness's own read timing.
- **Which stage's asymmetry is intrinsic**: CUDA1 is 1.5-1.7x more expensive *per layer per chunk* than CUDA0 across
  every phase, and carries the drafter planes/taps and the head; this window does not separate the two.
