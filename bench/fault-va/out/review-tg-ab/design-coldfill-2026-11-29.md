# design brief: cold fill of the managed RAM pool

audience: the fixer lane. scope: design only, records + source read, no boot, no GPU work, no :8009 traffic.
tags: [M] measured from the artifacts named, [D] derived by reading them, [S] source, [U] unverified.
engine line numbers: /mnt/srcds/Strata-wt-helper-ipc (branch helper-ipc-diet, HEAD db160596c0), the tree the
champion binary 87d26778 was built in; main-tree numbers only where they differ.

premise: docs/review-gate55-window-2026-11-29.md §7. gate55 closed the residency branch; the read path carries the
PP question. The fill is the lever that can remove most of that read without changing the model, the pack or the plan.

## 0. what already exists (build on it, do not re-derive)

| thing | state | where |
|---|---|---|
| a cross-chunk cache of staged pair bytes | exists, 512 MiB cap, ON in gate55 base | PromptStageMemo, prefill.cpp:678-718, env STRATA_PROMPT_STAGE_MEMO (configs/gate55_base.json) |
| a boot pre-load recommendation for the pool | written 2026-11-20, never built | bench/ab-v0210/notes/managed-ram-pool-trial-attribution-20261120.md §3 |
| the pool already gets filled at boot | yes, with the VRAM profile set | see §3.3 below |
| pool counters | exist in code, one boot print, one at-exit print, no per-request print | pool_expert_store.hpp Stats; generate.cpp:8420, :26075 |
| routing dump | exists for DECODE only (pool doorbell), record format + consumer | generate.cpp:719/3923/10448, writers :1694-1709, tools/make_profile.py |

The 2026-11-20 note's proposal ("pre-load the top-N ranked pairs into the pool at boot ... then LRU retains them
because demand fits under them") is right in mechanism and wrong in two assumptions for this tuple: demand does not
fit under the pool, and the pool is not empty at request time. §3 states both with the numbers.

## 1. where the fill hooks

Three seams were asked about; only one is real on this tuple.

| seam | verdict | cite |
|---|---|---|
| helper kFill | NOT the RAM pool. It fills the out-of-process VRAM helper ("the fill copies GiB: a long, bounded wait") | expert_helper_socket.cpp:526-563 [S] |
| pool store API | the only path the prefill read uses: stager -> `from->copy_blobs` -> adapter -> `store_.acquire` per pair | prefill.cpp:862 [S]; pool_expert_source_adapter.cpp:210-254 [S] |
| boot-time pre-request hook | correct and race-free: after the pool is open and `ram_budget_managed=true` (generate.cpp:8431), and before the detached stdin reader thread starts (worktree :17035, inside the block whose first statement is :17036; main tree :16697) | [S] |

Fill implementation, smallest correct shape: a `PoolExpertStore::preload(const int32_t* layers, const int32_t*
experts, size_t n)` that calls the existing `acquire` per pair and **keeps the returned lease** in a vector until
teardown. Keeping the lease is the pin: the pool's range stays allocated and `PoolExpertCache::release` is the only
caller that would drop the cache's own reference (pool_expert_cache.cpp:156), and nothing calls it on this path [S].
No new allocator, no new reader, no new lock.

Do not reuse `available()` (adapter:246) for this: it reads the blob and drops the lease, i.e. it fills and pins
nothing, and on a miss it duplicates the read [S].

## 2. how the working set is known before the cold read

Measured, and this is the important part: **the per-chunk demand is byte-identical on every chunk of a request.**

| stage | experts/chunk | bytes/chunk | identical over | cite |
|---|---:|---:|---|---|
| CUDA0 (layers 0-29) | 13,645 | 27,190,348,800 (25.93 GiB) | chunks 1-9 of both requests in the log | [M] gate55_base.engine.log |
| CUDA1 (layers 30-47) | 7,558 | 16,126,899,200 (15.38 GiB) | same | [M] |

A 16,384-token chunk routes 131,072 pairs over the stage's 15,360 / 9,216 pairs, so each chunk touches essentially
the **whole stage table** and touches it in the same layer order every chunk. Above roughly 4k tokens the working set
is therefore static, known from the pack layout alone, and needs no capture and no manifest at all [D].

That kills most of the expected cost of this lever. Manifest work is only for the small-chunk regime:

| when | mechanism |
|---|---|
| chunks >= ~4k tokens (the case in every record) | whole stage table minus the VRAM/helper-resident set, in layer order. No capture. |
| smaller chunks | `on_routes(layer, ids, T*K)` fires per layer in the host-grouping path (prefill.cpp:5314, contract hpp:280) and is currently wired only under ram_adapt2 (generate.cpp:17091). Chain it: do not add a second hook. |
| persisted manifest | key = sha256(corpus bytes) + sha256(pack experts.bin) + expert_layout geometry + chunk size + split point; content = per-layer pair bitmaps; invalidate on any key field change; store beside data/expert-profile.bin. |

`--dump-routing` cannot seed a prompt fill: both writers are the decode pool adapter (generate.cpp:1694-1709,
1726-1732), and the prompt path never passes through `drive_pool` [S]. A manifest that reuses its record format is
still the cheapest choice, because tools/make_profile.py already reads it.

## 3. which lever, and what carries the decay

### 3.1 page-cache warming: dead by construction

| fact | cite |
|---|---|
| the pool reads `O_RDONLY | O_DIRECT` | bounded_direct_reader.cpp:51 [S] |
| the prompt path's `read_direct` on Linux opens its own O_DIRECT descriptors and submits with io_submit, depth 256 | expert_source.cpp:2831, :2949-2960 [S] |
| gate55 base is a pool run (STRATA_RAM_BUDGET_MIB=36864), so its prefill reads are the adapter's O_DIRECT reads | configs/gate55_base.json; generate.cpp:8648 [S] |

So gate55's flat read rate across a 7.6 GiB page-cache range [M: review §1] is explained by bypass, not by
"disk I/O does not matter". Any design that warms the page cache measures nothing here. Say this before anything else
in the write-up of the next window.

### 3.2 pool fill: necessary, not sufficient

With a stable cyclic working set larger than the cache, LRU yields ~0 hits:

| element | behaviour | cite |
|---|---|---|
| hit test | linear scan of the whole LRU list, per acquire | pool_expert_cache.cpp:72 [S] |
| miss | first-fit over a std::list<Range>, then evict the LRU tail one entry per retry | pool_expert_cache.cpp:106-110; ram_pool.cpp:286-310 [S] |
| pinning | none anywhere: any entry can be the evicted tail | pool_expert_cache.cpp:107 [S] |
| demand vs capacity | 41.31 GiB per chunk vs 32.0 GiB usable pool (34,357,071,872 B) | [M] log :28 + the table in §2 |

A fill into an unpinned pool is therefore deleted inside the chunk that follows it: the sweep re-reads the whole set
in the same order every chunk, so the tail is always the head of the next chunk. **The fill needs a pin, and the pin
is the actual design change; the preload is the cheap part.**

### 3.3 the pool is already 66 % full of the wrong data

The VRAM expert cache's boot profile fill reads its 11,149 slots through `srcp`, i.e. through the pool adapter, and
releases the borrower but not the cache reference:

| step | cite |
|---|---|
| profile fill calls `srcp->blob_stable` then `fill_slot_blocking`, then `srcp->release` | generate.cpp:9504-9530 [S] |
| the adapter's release drops only its own borrower, never the store's cache entry | pool_expert_source_adapter.cpp:575-581 [S] |
| result: 5,739 + 5,410 = 11,149 pairs resident in the pool at request start, ~21.3 GiB (11,149 x 1.951 MiB mean blob) | [M] log :45, :47 (10.64 + 10.75 GiB of VRAM, same pairs) [D] |

Those 11,149 pairs are exactly the pairs the prompt path does **not** stream (they are served from VRAM or the helper,
and the prompt borrows 4,024 + 3,752 of those slots [M] log :63-64). Their pool copies are inert for prefill, and they
are the LRU tail at request start, so chunk 1 deletes them. Two consequences:

1. the fill's first job is to spend the pool on the **streamed** set instead of the VRAM set, which is a change of
   who fills the pool, not new I/O;
2. the "resident_pairs=0 ... hits=0 misses=0" boot line [M, all three logs] is printed *before* any of this
   (generate.cpp:8420 is inside the open block) and says nothing about the request. Never quote it as a measurement.

### 3.4 staging-path fix: also needed, and it shares the win with the fill

Per pair the engine pays, under one global mutex: full LRU scan + first-fit alloc + eviction + a 2 MiB O_DIRECT pread
(pool_expert_cache.cpp:69-133). A hit replaces the pread with a 2 MiB memcpy done outside the lock
(pool_expert_source_adapter.cpp:233 [S]) and still pays the scan. So the two levers overlap.

One fact deserves its own line, because it may be the whole deficit: **the pool serialises every read in the process.**
`acquire` holds the store's single `mu_` across `reader(...)` (pool_expert_cache.cpp:69 and :121), and the stager
calls it pair by pair, so the pool's queue depth is 1 — while the pool-free path submits batches with io_submit at
depth 256 (expert_source.cpp:2949-2960 [S]). Per-pair numbers agree with a single 2 MiB pread in flight: 24.1 s /
13,645 pairs = 1.77 ms/pair at c1 ~ 1.2 GiB/s, i.e. one stream, not the drive's 2.5-4 GiB/s [M walls, D rate].

**Most likely carrier of the decay: the per-pair pool work serialised under one mutex — one 2 MiB pread at queue depth
1 plus an O(entries) scan and a first-fit alloc/evict — not raw drive bandwidth.** Grounds:

| observation | value | status |
|---|---|---|
| bytes per chunk are constant, per-pair wall is not | the 25.93 GiB strand: 1.08 GiB/s at c1 (24.1 s) -> 0.45 GiB/s at c8 (57.5 s); the 15.38 GiB strand: 0.50 -> 0.31 GiB/s. Which printed line is CUDA0 is inference until §5 lands | [M] walls from the log, [D] the strand pairing |
| a bandwidth-limited read cannot slow down while its bytes stay equal | - | [D] |
| residency reaches the pool's capacity (~16.4k pairs) by chunk 2 and stays there; the scan and the free-list walk are O(entries)/O(fragments) under the same lock | 0 -> 16.4k entries | [S], [D]; the per-request hit count was never printed, so the reuse share is [U] |
| magnitude: 13,645 pairs x ~100 ns/entry at ~16k entries ~ 1.3-1.6 ms/pair vs 1.77 ms/pair at c1 and 4.21 ms/pair at c8 | scan alone cannot explain c1; it can carry the growth | [D], [U] the per-entry constant |

Evidence that separates the carriers, and it does not exist in any record yet: a **pool-free control leg**
(`STRATA_RAM_BUDGET_MIB` unset) on the same corpus. It runs FileExpertSource's batched io_submit reader with depth 256
under no global peak-per-pair lock (expert_source.cpp:2949-2960 [S]). If that leg's per-chunk walls are far below
gate55's, the carrier is the pool path; if they are the same, it is not.

## 4. gating and safety

| item | decision |
|---|---|
| switch | `STRATA_COLD_FILL`: unset/0 = today's path, byte-identical; 1 = fill the streamed set in layer/profile order, unpinned; 2 = fill and pin (the recommended arm); `STRATA_COLD_FILL_MANIFEST=<path>` selects a manifest fill. Cached getenv, the repo's existing pattern (pool_expert_source_adapter.cpp:51, ram_pool.cpp:243) [S] |
| preconditions | only when `ram_budget_managed`; nothing when the pool is off, so every pool-free run stays byte-identical [S: generate.cpp:8648] |
| where | boot only, single-threaded, before the stdin reader (:17035). No request can race, no lock order changes. |
| memory | **no new RSS.** The 36 GiB (4 GiB outside_owned + 32 GiB pool) is locked at boot; measured RSS 37,039-37,172 MiB already includes it [M]. Cost is boot time only: 25.93 GiB at the measured profile-fill rate of 863 MB/s = ~30 s [M: log :45], [D]. |
| headroom | the fill trades decode headroom for prefill speed. Cap with `STRATA_COLD_FILL_MAX_MIB` (default: leave `STRATA_COLD_FILL_SLACK_MIB` = 2048 free) and log the arithmetic at boot. |
| manifest miss | one stderr line, fall back to today's path, never fail or slow the request. |
| fill read failure | non-fatal. The prompt path's `copy_blobs` failure is `std::abort()` (prefill.cpp:865); the fill must not inherit that. |
| order | fill in layer order, so the pinned region is coherent with the read order and with LRU's own order. |

## 5. the per-chunk timing line: exact fix

Facts:

- the chunk wall line is prefill.cpp:7167-7176: `strata prefill timing: chunk %lld tokens %lld wall %.0f ms | experts_host ...` — no device, no stage id [S];
- both layer-split stages emit it with the same `chunk N` (76 lines for 38 chunks in gate55_base [M]), so chunk 1 appears twice with 24,100 ms and 30,720 ms and nothing says which strand is which;
- the neighbouring `rpcprofile: span` line's `pipe=%d` is `hp_pipe ? 1 : 0`, the helper-pipe flag (prefill.cpp:7132-7141) — adding `pipe=` to the chunk line would be **wrong**;
- `m.device` is set unconditionally per Prefill instance (`cudaGetDevice(&m.device)`, prefill.cpp:2006) and a layer split gives one Prefill per stage (generate.cpp:12683) [S];
- `es_gpu` is set only when `STRATA_ENGINE_SPANS` is on (prefill.cpp:3612-3615) and is the wrong source here.

Fix, one field, no behaviour change: print `gpu=%d` from `m.device` on both chunk lines (7167 and 7177). Then every
chunk series in every future log is attributable, and the c1..c8 vs c9 comparison is per strand instead of by log
order. This is a prerequisite of the whole design: without it the window in §6 cannot be read.

## 6. minimal validation window

Instruments to add first (all cheap, all missing):

| instrument | where | why |
|---|---|---|
| per-chunk hit/miss/evict **byte** split | `PoolExpertCache::Stats` gains hit_bytes/miss_bytes/evicted_bytes (it already has hits/misses/evictions by pair, header) and the delta goes on the chunk line | the fill's whole claim is "N % of demand bytes became memcpy"; no record has this number |
| per-chunk pread time, alloc/evict time and mutex wait inside `acquire` | time `reader(...)` (pool_expert_cache.cpp:121), `pool_alloc` (:108) and the `unique_lock` (:69) | splits the per-pair cost into read vs bookkeeping vs wait: this alone answers the carrier question |
| the at-exit store line | already written (generate.cpp:26075-26087) | never printed in gate55 because the engines were killed [S]; stop killing, or print at each request end |

Window: one boot per leg, the identical gate55_base.json tuple and corpus, chunk 16,384:

| leg | change | reads |
|---|---|---|
| L0 | today (fill off) | gpu= + per-chunk hit/miss bytes: the honest baseline |
| L1 | `STRATA_RAM_BUDGET_MIB` unset (pool-free control) | FileExpertSource's batched reader on the same corpus |
| L2 | `STRATA_COLD_FILL=2` (fill + pin, streamed set) | hit share of demand bytes, per-chunk walls |
| L3 | L2 + the staging-path fix (hit-test index, misses issued outside the store mutex / in batches) | only if L2 falls short of the decision rule, which is the expected case if §3.4 is right |

Decision rule:

- **carrier**: if L1's per-chunk walls on the binding strand are >= 25 % below L0, the carrier is the pool path
  (lock/scan/alloc), not the drive; a fill alone will then under-deliver and L3 is mandatory.
- **lever**: promote L2 only if the binding strand's c1-c8 walls fall >= 25 % vs L0 **and** the hit split shows
  >= 60 % of demand bytes served from the pool **and** c9/c10 and decode TG do not regress.
- **flat result** (L2 ~ L0 with a high hit share) is a finding, not a failure: it prices the scan/copy cost that the
  fill cannot remove, and it is the number the staging-path fix then has to beat.
- budget: 3-4 legs x ~8 min + boots, about 40 minutes, one boot at a time on :8009 by the parent.

## 7. the one risk that can make this measure flat

A hit is not free, and the fill does not touch the two things that may dominate: the **serialisation** and the
per-pair bookkeeping. A hit is still one acquire (a full linear LRU scan under the store's global mutex) plus a 2 MiB
memcpy, issued pair by pair from the same stager threads that serviced the miss. So the hit path inherits the
queue-depth-1 bottleneck of §3.4 — a memcpy is faster than a pread, but if the wall is shared-mutex turnover rather
than bytes, converting 25.9 GiB of preads to memcpys changes little. The pin also grows the resident set to the
pool's capacity immediately instead of by chunk 2, which lengthens the scan slightly and sooner.

Concretely: the fill can only deliver the ratio (per-pair memcpy + scan) / (per-pair pread + scan). If the scan and
the lock are ~35 % of the per-pair cost at c8, the best case is 4.21 -> ~1.5 ms/pair; if they are ~70 %, it is
4.21 -> ~3 ms/pair and the lever reads as flat. Mitigation in the same change: hash index for the hit test, and issue
the misses outside the lock (or in batches), which is the staging-path fix of §3.4 — i.e. ship the fill and the
de-serialisation together or the window cannot attribute the result.

## citations

worktree (/mnt/srcds/Strata-wt-helper-ipc): prefill.cpp:678-718, 862, 865, 2006, 3612-3615, 3869, 5314, 7132-7141,
7167-7176, 7177; include/strata/prefill/prefill.hpp:280; src/core/pool_expert_cache.cpp:55-165; src/core/ram_pool.cpp:
243, 286-310; src/core/pool_expert_source_adapter.cpp:51, 210-254, 262-300, 575-604; include/strata/core/
pool_expert_store.hpp:75-135; src/platform/bounded_direct_reader.cpp:51, 150; src/core/expert_source.cpp:2831,
2949-2960; src/program/generate.cpp:719, 8278-8440, 8648, 9504-9530, 10448-10470, 12683, 1694-1732, 17036, 17091,
26075-26087; src/core/expert_helper_socket.cpp:526-563.
main tree (/mnt/srcds/Strata): src/program/generate.cpp:16697, 16752; src/prefill/prefill.cpp:6951-6957.
records: bench/fault-va/out/gate55-2026-11-29/{.md,configs/gate55_base.json,logs/gate55_{base,nohuge,prefetch}.engine.log};
bench/fault-va/out/review-tg-ab/review-gate55-window-2026-11-29.md;
bench/ab-v0210/notes/managed-ram-pool-trial-attribution-20261120.md; bench/ab-v0210/out/RESULTS-shortpp-S.md A/B4/A/B5.
