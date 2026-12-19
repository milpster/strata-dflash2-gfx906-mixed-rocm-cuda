# P5 investigation: a verify-shaped last prompt chunk on the native serving path

Read-only static analysis. 2026-12-02. Tree /mnt/srcds/Strata @ 783505e6d1 (this commit; analyzed at
3d0598d508, an ancestor - the intervening src/ diff is one line in iq_moe_decode_parity.cpp, no cited
site affected), branch
fixer/castagna-p1-p5-20261202. No builds, no boots, no GPU work, :8009 untouched.

Champion tuple the analysis is against (CHAMPION.json, prod-config-champion-20261201-ports.json):
Qwen3.8-Flash-Next UD-IQ3_XXS, `--gpu 0,1 --layer-split 30 --prefill 16384 --spec 5
--dflash-block 7 --kv int8`, expert helper on the 3080 (4600 slots), FS tier on
(STRATA_FS_ADMIT=2, STRATA_FS_SLOTS=3,2 per the launcher comment), short-read default 64.

## VERDICT (one line)

P5 as written is DEAD: the prompt path captures no graph, the decode path owns its own T-keyed
graphs, and no site shapes a chunk to a verify batch. One residual survives - the merge-first
seam (STRATA_ADMIT_MERGE_FIRST, already in-tree, gated off on the champion by five conditions)
- worth exactly one decode window (~45-60 ms) per request, and worth one A/B leg only after the
champion's inter-turn TTFT is measured once, because that baseline is unknown.

## 1. The last chunk today

### 1.1 The geometry sites

| site | line | what it actually does |
|---|---|---|
| `request_chunk` | generate.cpp:10910-10916 | rounds up to 256 **for the loan/buffer size only**, then min(max_chunk); unchanged by STRATA_PREFILL_EQUAL |
| `equal_chunk` | generate.cpp:10924-10931 | STRATA_PREFILL_EQUAL-gated (10924, off by default). **Keep-whole**: `if (n <= 1 \|\| last < stream_all_min_tokens()) return plain;` (10930) - it evens chunks out, it never reshapes one to a verify shape |
| `planned_chunk` | generate.cpp:10939-10942 | plan `< cap` -> `balanced_chunk`, else `equal_chunk` |
| serve lend | generate.cpp:20404 | `planned_chunk(tokens, o.prefill_chunk, pf_plan_chunk)` - sizes the **loan**, not the run |
| the chunk loop | prefill.cpp:3712 | `for (c0 = 0; c0 < n; c0 += C)`, `T = min(C, n - c0)`, `C = m.T = o.prefill_chunk` (16384) -> the last chunk is the **natural remainder**, no shaping |
| stream-all gate | prefill.cpp:3970 | `stream_all = ring > STAGE && T >= stream_all_min()` - a chunk >= 1024 streams every non-resident expert of every layer; below it, only its own routed set |
| stream floor | prefill.cpp:266-275 | kStreamAllMinDefault = 1024; STRATA_PREFILL_STREAM_MIN overrides; with the CPU share armed its limit IS this value |
| the last prompt token | generate.cpp:21279 (serve), 23799 (CLI) | `cuts = {..., n - 1}` / `n_batched = n_prompt - 1`: the last prompt token is **never read by the prompt path**; it is the first verify window |

So on the native path the "last chunk" is one of three things, and none of them is verify-shaped:

1. **nothing** - a part of <= 64 tokens (short_read, generate.cpp:1105, windows_ok at
   generate.cpp:20036-20041) is read by verify windows at S tokens each, not by the prompt path;
2. **the whole delta in one chunk** - a delta of 65..16384 tokens is ONE chunk (T = n-1 <= 16384,
   no remainder at all);
3. **a remainder** - only a prompt longer than 16384 tokens leaves one (n_batched mod 16384).

### 1.2 What it costs

Cost model from the code: a chunk >= 1024 pays one **full expert pass** (every layer x every
expert the GPU does not hold, ~22400 pairs x ~1.5 MB ~= 33 GB over PCIe at 16384 tokens) plus the
dense compute and attention over the accumulated context; a chunk < 1024 pays only its own routed
experts (prefill.cpp:3970, and the kStreamAllMin comment at prefill.cpp:263-268 with the measured
1500-token numbers).

Measured on this box, champion engine log (logs/engine-prod-champion-20261129.log, 1407 requests,
`strata serve: prompt N tokens = R reused + D read in X ms`):

| tokens read (D) | requests | median D | median read | implied |
|---|---|---|---|---|
| <= 64 (windows path) | 300 | 18 | 396 ms | window-bound, no batched chunk |
| 65-512 | 117 | 208 | 10.9 s | one chunk, staged walk |
| 513-2048 | 144 | 1102 | 18.4 s | one chunk |
| 2049-16384 | 714 | 9416 | 45.4 s | one chunk, no remainder |
| > 16384 | 132 | 18690 | 83.5 s | 2+ chunks, the last a remainder |

Confounds named: this file is appended per generation, so it spans boots with different
boot states (swap residue, a fault window); the bucket medians are the profile, not a benchmark.
Warm-delta samples in the same log: `52 reused + 5 read in 130 ms`, `143858 reused + 7 read in
275 ms` (a 144K conversation) - i.e. 5-7 tokens through 2 windows.

Consequence for P5: **975 of 1407 requests (69%) have no remainder chunk at all**, 300 have no
batched chunk at all, and only 132 have a remainder - and a remainder >= 1024 is a full pass that
no reshaping can remove (the tokens must still be read).

### 1.3 How the tail gates TTFT

| step | line | note |
|---|---|---|
| prompt parts read | 21330-21425 | `read_windows` (<= 64) or `read_part` (batched) |
| final refill (synchronous) | 21436-21460 | the loan (measured: 4024 slots / 7.45 GiB on CUDA0 + 3752 of 5410 on CUDA1) is refilled into the same slots; STRATA_REFILL_OVERLAP is gated off here |
| `REUSED n` | 21486 | the server is told the prompt is read |
| first window | 21487-21490, 22352 | T = 1 (or merge_T) - the last prompt token alone |
| first token `T <id>` | 22742 | printed after the window's commit; serve/server.py:1955 forwards it at once |

TTFT = read + final refill + **one verify window**. The window is not overlapped with anything on
this tuple.

## 2. The decode-entry seam

| structure | where | available on the champion? |
|---|---|---|
| KV of the prompt rows | written by the prompt path / the part's windows | yes (that is the read) |
| drafter context + taps | prefill.on_chunk (MTP/DFlash2 rows per chunk), `set_taps(..., n-2047, 2048)` | yes, already used |
| verify CUDA graphs | src/core/verify.cpp:2840 (`exec_[sel_long_][T]`), capture at 2853/3019 | captured **by the decode path, keyed by T**, on first use; nothing in src/prefill captures (grep cudaStreamBeginCapture/cudaGraphInstantiate under src/prefill: 0 hits) |
| merge-first (prompt tail + first token in ONE window) | merge_from 21290-21309, applied 21330, T at 22352 | **no** - five gates below |
| final-refill overlap | 21436 (`refill_overlap && merge_at < 0 && admit_slot < 0 && !pipe && o.batch == 0 && stages.empty() && ... && fs_swap == nullptr`) | no (fs_swap set, stages non-empty) |
| prompt-usage promotion | 21463 STRATA_WINDOW_POPULATE (`!pipe && stages.empty() && ...`) | no (layer split) |
| expert cache left by the tail | the loan is refilled after the read (20371+) | overwritten before the first window |

The merge-first gates that block it on the champion (21292-21299):

1. `admit_slot < 0` - it is a batch-admission feature; prod serves serial requests;
2. `max_new != 1` - it only merges single-token requests, not chat turns;
3. `fs_swap` - the champion's FS tier (STRATA_FS_ADMIT=2, fs_swap built at 15608-15617) returns -1;
4. `host_res` all-resident - impossible here (~2200 slots for 48x512 pairs);
5. it only fires for a **windowed** last part (`if (win) merge_at = ...`, 21330), so a batched last
   part never merges.

Its own comment (generate.cpp:373-382) states the exactness condition plainly: "A row computes
what it computes in any window **while every expert is in VRAM**". That condition is never true on
this tuple.

## 3. The residual hypotheses

| # | hypothesis | mechanism | magnitude (estimate) | cost / risk | status |
|---|---|---|---|---|---|
| H1 | shape the last chunk to exactly the verify T | a 6-token batched chunk would leave a decode-shaped chunk behind | negative: a chunk below 1024 is a staged walk that "costs ~300 ms per run however few tokens it has" (20022-20025) against a ~50 ms window; it feeds no decode structure | none worth it | **dead** |
| H2 | the prompt path pre-establishes the first window's row geometry | the first window would reuse a graph the prompt path instantiated | 0 | the graphs are captured by verify.cpp per T (2840/2853); a prefill chunk runs different kernels and cannot populate them | **dead** |
| H3 | the tail's routing warms the helper/cache for the first window | the tail's routed experts stay resident for the first decode token | <= 20-50 ms, and only if the sets matched | the first decode token's routing is only known by computing that token (it IS the first window); measured decode hit rate 87-98% leaves 5-50 of 384 pairs to fetch; the loan refill overwrites the ring anyway | **dead** |
| H4 | the 1024 stream threshold tuned for the champion's tail | a smaller tail would not stream all experts | 0 on 69% of requests (no tail); <= a full pass on the 132 remainder requests | 1024 is a measured kernel-selection floor (prefill.cpp:263-268: below ~1000 the output changed on Q2_0); on this tuple the CPU share's limit IS that value | **dead** |
| H5 | merge the last part's tail into the first window (merge-first, widened) | one window instead of two: the part's last <= 8 prompt tokens ride in the first window, row T-1 is the first token | **one window: ~45-60 ms** at short context, 70-90 ms at 144K. On a <=64-token delta that is 1 of 2 windows = 35-46% of the engine's 130 ms; on a batched delta it is 0.1-0.5% | arithmetic-changing on the streaming tier (rows move to another window shape, expert source/order can differ) - the plan's "80k-infill sha identical" guard cannot hold | **survives** |

Typical window cost on this box (champion decode timing lines, generate.cpp:23079/23092):
68.75-110.05 ms per window at avg T 3.16-3.83 is the central ~71% band of the 1406 decode-timing
lines (median 91.3 ms; true extremes 53.06-657.67 ms); a T=1 window carries the same per-layer host and
GPU-reach waits (~50-60 ms of it) with one row, and the observed minimum window cost (~53 ms) sits
above the residual's 45-60 ms estimate, so the estimate is conservative.

## 4. Verdict

**(a) one bounded lane: STRATA_MERGE_FIRST_SERIAL.**

| item | value |
|---|---|
| what it is | widen merge_from (21292-21299) to the serial, streaming, layer-split path for the **windowed** last part only: drop `admit_slot < 0`, `max_new != 1`, `fs_swap` and the all-resident requirement; keep `!pipe`, `!kvg.on`, no images, no peer/remote, `to == n-1`, `hist_n == 0 \|\| pen_prompt` |
| what it is not | not an extension to batched parts (their gain is 0.1-0.5% for the same risk), and not a new mechanism - the code, the merge arithmetic and the T=merge_T window already exist (22352) |
| gate | `STRATA_MERGE_FIRST_SERIAL=1`, default 0; default path byte-identical |
| A/B leg | the existing ttft3 leg (bench/ab-v0210/rpcprof/port_ab_ttft.py, 3 turns on SHAPES.ttft2k; turns 2-3 are the cached-prefix turns) plus pp2k/pp8k from the same boot; 2 boots per arm ABBA + 1 discarded warmup |
| keep-gate | `ttft_inter_turn_s` (turns 2-3) **falls >= 1%**; `ttft_turn1_s` within -0.5%; pp2k/pp2048 within -0.5%; and a first-token KL / greedy-sha record on the 3 turns, because the arithmetic changes |
| precondition (one boot, first) | measure the champion's ttft3 turn-2/3 wall and the first-window cost. The only inter-turn number on record is unexplained (3.577 s arm B / 6.904 s arm A, port_ab_contract.py:509-511); at 3.577 s a 45-60 ms saving is 1.3-1.7%, at 6.904 s it fails the gate |

The plan's guard for P5 ("the 80k-infill sha must be identical - this changes scheduling, never
arithmetic") is **not satisfiable** by any surviving form: the only seam left moves prompt rows
between window shapes on a streaming expert tier, which the engine's own merge comment conditions
on all-resident experts. The operator therefore signs an arithmetic change, not a scheduling one.

## 5. The doors, closed

| door | line |
|---|---|
| equal_chunk keep-whole, STRATA_PREFILL_EQUAL, inert by default | generate.cpp:10924, 10930 |
| no chunk shaping anywhere else | request_chunk 10910-10916, planned_chunk 10939-10942, prefill.cpp:3712 |
| the last prompt token is never read by the prompt path | generate.cpp:21279 (serve), 23799 (CLI) |
| no graph capture in the prompt path | grep cudaStreamBeginCapture / cudaGraphInstantiate under src/prefill: 0 hits |
| the decode path's graphs are its own, per T | src/core/verify.cpp:2840, 2853 |
| merge-first exists but is gated off here | generate.cpp:21292-21299, 21330 |
| refill overlap and window populate gated off here | generate.cpp:21436, 21463 |
| the 1024 stream floor is a measured kernel boundary | prefill.cpp:263-275, 3970 |

## Sources

Code: src/program/generate.cpp (all line numbers above), src/prefill/prefill.cpp,
src/core/verify.cpp, serve/server.py:1955, CHAMPION.json, prod-config-champion-20261201-ports.json,
bench/ab-v0210/rpcprof/port_ab_ttft.py, bench/ab-v0210/rpcprof/port_ab_contract.py:509-511,
bench/fault-va/out/castagna-adoption-plan-2026-12-02.md (P5 row).
Measurements: logs/engine-prod-champion-20261129.log (1407 prompt summaries, the decode timing
lines, the loan sizes, the decode hit rates). Confounds: multi-generation log, mixed boot states.

## Oracle round 15 - provenance and the residual's conditions

Verdict SOUND: P5-as-written dead with the doors correctly named; the residual correctly
bounded, gated, and honestly framed. The three NICEs above (the tree-stamp, the FS_SLOTS
digit, the typical-band framing) folded by 7360ea658c-era parent commit. The residual carries a
CONDITIONAL endorsement: the champion's inter-turn TTFT must be measured once, FIRST - if the
measured baseline is >= ~6 s, the >=1% keep-gate is unreachable and the residual should be parked
without spending the A/B leg; a >=1% gate on a metric with multi-second run-to-run variance needs
enough repeats to beat that noise or the leg is unfalsifiable; and the unexplained ~3.5 s inter-turn
gap (port_ab_contract.py:509-511, never localized) is ~60x the residual's best case - localizing it
is likely worth more TTFT than the merge ever will.
