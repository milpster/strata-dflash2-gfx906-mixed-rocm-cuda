# review: cold-fill implementation (STRATA_COLD_FILL + STRATA_POOL_READ_WINDOW)

target: worktree /mnt/srcds/Strata-wt-helper-ipc @ 5aa565cfe3 (helper-ipc-diet), built as
build-906/strata sha256 76bee020… (07:17, ldd resolves hipblas/amdhip64 -> /opt/rocm-6.1.0/lib and
rocblas -> /home/srcds/rocm-gfx906-xnack/lib, i.e. the champion's runtime). Commits: 6c877b2401 (gpu=%d on the
chunk lines), e68a47a31d (hit/miss byte split), 0fbc2c471f (fill+pin, index), 5aa565cfe3 (read window).
reviewer: oracle, read-only. source-only; no boot, no GPU work, no :8009 traffic. Nothing here has been measured.
tags: [M] measured, [D] derived, [S] source/static read, [U] unverified.

## go / no-go

**GO for the validation window, conditional on three items** (all cheap, none touch the default path):

1. clamp `STRATA_COLD_FILL_SLACK_MIB` to >= a transient-demand floor (§2). Today `=0` turns a boot knob into
   `std::abort()` on the first post-fill miss.
2. move the `index_` insert ahead of the read so no allocation happens after shared state mutates (§1).
3. every leg must diff the **output text** against C0, not only the timing lines (§2, decode refusals are silent).

## verdicts

| check | verdict | what |
|---|---|---|
| 1 default path identical | **approve with a fix** | behaviour-identical (same eviction order, same LRU, same errors) but not instruction-identical, and one new failure mode: `index_[key]` allocates after the read `noexcept`-terminating [S]. §1 |
| 2 pin soundness | **must-fix** | cap math is 130 MiB optimistic but the real issue is the slack: `copy_blobs`' abort is unreachable only while free >= blob_max, which the fill makes an operator knob [S]. §2 |
| 3 read outside the mutex | **approve** | per-miss destination, per-read O_DIRECT scratch, pread on an immutable fd: safe. Dedupe is post-read, so a race wastes one read. Two new close()/open() races are unasserted [S]. §3 |
| 4 set derivation | **approve** | set and order match what the stager streams; the cap truncates a layer prefix, so predict ~60-70 % of chunk bytes as hits [D]. §4 |
| 5 leg matrix | **proposed** | 5 legs, one decision rule and one expected byte-split each [D]. §5 |
| 6 contributing rules | **record only** | SYCL is a fork tree; the shared TUs are Metal/Windows-facing but unbuildable here; two raw NUL bytes make the two main files binary to git [S]. §6 |

## 1. check 1 - is the default path byte-identical

| gate | default | trace |
|---|---|---|
| `STRATA_COLD_FILL` 0/unset | body skipped | `if (managed_store && ram_budget_managed)` then `if (cfill > 0)`; no vector, no call, no print (generate.cpp:17045-17051, :17083-17106) |
| `STRATA_POOL_READ_WINDOW` 1 | one scratch buffer | ring loop is `if (read_window > 1)` (pool_expert_store.cpp:127-135); `read_window_ = scratch_ring_.empty() ? 1 : …` (:142); `parallel = read_window_ > 1 && !pin` (:326) |
| eviction order, no pinned entries | identical | the new scan starts at `it = lru_.end()` and decrements, so the first candidate is `lru_.back()`; on an empty list `end() == begin()` and the loop body never runs, `victim == end()` -> break, same `no_buffer_space` as the old `!lru_.empty()` guard (pool_expert_cache.cpp:131-146) |
| LRU semantics | identical | hit = `splice(begin)`; commit = splice into front (cache:98, :169) |
| index consistency | intact | all three erase paths sync it: eviction :142, release :285-289, clear :299 |

Three differences that are real, none of them behavioural:

| # | difference | price |
|---|---|---|
| 1 | `index_[key] = lru_.begin()` at commit (cache:170, :262) **allocates or rehashes after the read succeeded** | violates the file's own contract "nothing throws after shared state starts mutating" (cache:7-11). `PoolExpertStore::acquire_impl` is `noexcept` (store:310) and its prefill caller aborts on failure (prefill.cpp:862-865), so a `bad_alloc` here is a process death, not an error return [S] |
| 2 | the default path now locks `mu_` **twice** per acquire (store:315-327 then :345) | one extra uncontended lock pair per pair (~40 ns against a ~1.9 MiB pread), and the critical section is no longer atomic: `close()` can land between them and reset `scratch_`, after which `read_exact` gets a null scratch and the acquire fails (no crash) [S] |
| 3 | hit test O(1) instead of an O(entries) scan | the win, ~16k pointer chases removed per hit |

Suggested fix for 1+2 together (small, keeps the parallel path intact):

```
std::unique_lock<std::mutex> lk(mu_);      // one lock, not two
… geometry …
const bool parallel = read_window_ > 1 && !pin;
if (parallel) lk.unlock();                  // only the opt-in path leaves the lock
…                                   // the default path continues under lk, exactly as before
```
and insert the index node inside the existing `try` (cache:117-126) pointing at `pending_list.begin()` — a
`std::list` iterator survives `splice`, so the mapping is valid once the node is spliced in, and `bad_alloc` then
happens before any pool allocation or shared mutation. Erase it on the read-failure path.

Wording: 5aa565cfe3 says the default path is "today's path bit for bit". With the index in place that is only true for
*behaviour*. Say byte-for-byte in output, and list the two additions above.

## 2. check 2 - pin soundness

**The cap.** `cap = usable - slack`, `usable = capacity - scratch_bytes()` (generate.cpp:17079, store hpp:119).
Two small leaks:

| leak | size |
|---|---|
| `scratch_bytes()` returns `scratch_` only, never `scratch_ring_` (hpp:119) | (N-1) x 2.67 MiB = 83 MiB at N=32; `stats().usable_bytes` and the printed cap are both optimistic |
| `preload` caps on the unrounded `blob`, counts the rounded `lease.size()` (store:266-272) | <= one page per pair, ~47 MiB at 11.5k pairs |

Total ~130 MiB against 2048 MiB of slack: it does not break anything, but the printed "cap X of Y GiB usable" is not
the reservation. Include the ring in `scratch_bytes()`.

**Fragmentation.** `pool_alloc` is first-fit over an ordered partition and `LeaseState::~LeaseState` coalesces both
neighbours (ram_pool.cpp:310-325, :104-117). The fill is one ascending pass at boot on an empty cache, so the pinned
block is a contiguous prefix and the free space is one tail range; request-time allocs split from the tail and
frees merge back. No fragmentation risk [S].

**Transient demand** (what the slack must cover): `kCopyLeaseWindow = 4` leases per stager thread
(adapter:216-219) x 32 stager threads (swapin_depth.hpp:50-63) x 2.67 MiB max blob = **342 MiB**. Under 2048 MiB [D].

**Is `copy_blobs`' abort still unreachable?** No — it is now conditional on the slack.

| step | where |
|---|---|
| pool refuses, every remaining entry pinned -> `victim == lru_.end()` -> break, keep `no_buffer_space` | cache:135-140 |
| retry gate is OFF by default -> refusal returned at once | adapter:351-357 |
| `copy_blob` -> `return false` | adapter:199-203 |
| `copy_blobs` -> `return false` | adapter:239-241 |
| **`std::abort()`** | prefill.cpp:862-865 |
| same class, helper fallback: refusal -> `err` + `return false` | prefill.cpp:6957-6965 |

Before the fill, "all entries pinned" was impossible, so the abort could only be reached with no free range at all.
After the fill it is reachable by construction the moment free < blob_max: `STRATA_COLD_FILL_SLACK_MIB=0` fills the
pool to capacity, every entry is pinned, and the next miss aborts the engine.

**must-fix:** in the hook, `slack = max(requested, kCopyLeaseWindow * 32 * blob_max)` (~342 MiB) or a plain 512 MiB
floor, and print the effective value. Alternatively make `preload` leave that much free by itself. Add nothing to the
request path; the guard belongs at boot.

**Memory on the 62 GiB box.** The fill spends pool bytes that are already locked (design-coldfill §4), so it adds no
RSS; the ring buffers are pool too. The fill cannot move max_rss. What it moves is the **evictable fraction of the
pool: 32.0 -> 2.0 GiB**, and that is what decode borrows from.

**The silent one.** A decode refusal is not an error: `borrow_admit` returns `nullptr` (adapter:427-430) and
`borrow_locked` simply does not register the pair (adapter:571-572). If the 2 GiB working set cannot hold the
non-filled 11.3 GiB of streamed demand plus decode's borrowers, output degrades with no line in the log. This is the risk the timing table cannot
see; the window must compare generated text (and PP) against C0.

## 3. check 3 - the read outside the mutex

| question | answer |
|---|---|
| who owns the destination | the miss allocates it from the pool under the cache mutex (cache:216) into the caller's local `pending_list`; nothing else can see it until publish |
| who owns the O_DIRECT staging buffer | a per-read member of the pool ring, taken in `take_read_buf` under `ring_mu_` only (store:278-299) and returned immediately after `read_exact` (store:335-338). With the window at 1 there is no ring and the single `scratch_` is used under the store mutex, i.e. the old path |
| is the reader concurrent-safe | yes: `read_exact` is `const noexcept` over immutable `fd_/size_/alignment_` and uses `pread` (bounded_direct_reader.cpp:91-104, :31-36). No shared cursor |
| what dedupes two misses on one pair | nothing does, until after the read: the second thread re-checks `index_` under the lock and answers the published entry, dropping its duplicate buffer (cache:250-260). Cost: one wasted 1.9 MiB read and one wasted pool range; no corruption |
| what is still under the lock | allocation, eviction, splice, lease copy. A **hit** is a hash lookup + splice + refcount bump, and the memcpy happens in the adapter *after* the lease is returned (adapter:205) — so the fill does not have to serialise its memcpy. That is the important half of the brief's flat-risk. With READ_WINDOW=1 the store mutex is still taken once per pair even for a hit (store:345) |

The O(entries) scan is **not** gone, it moved: for eviction the code walks from `lru_.end()` until it finds an
unpinned node (cache:136-139). With the fill, pinned entries *are* the tail, so a miss that needs room walks ~11.5k
nodes before it reaches a victim — and once the pool is full (guaranteed by the fill) every miss needs room. Estimate
0.1-0.6 ms per miss, i.e. 5-8 s per 9-chunk run at 1.9 GiB/s: not fatal, but it is the growth term the index was
supposed to remove. Fix is four lines: keep `unpinned_count_`, and (a) break before scanning when it is 0, (b) better,
keep a second list of evictable nodes.

Two races the change adds, both unasserted rather than unsafe-by-construction:

| race | why it is not hit today |
|---|---|
| `close()` (or `open()`) while a parallel read is in flight: `reader_.close()` / `scratch_ring_ = std::move(ring)` | the store is opened once at boot and destroyed at teardown; the header should say so, because `acquire_impl`'s own comment relies on it (store:331-332) |
| a duplicate publish while another thread evicts | both under `mu_`; fine |

## 4. check 4 - the set and its order

`served_elsewhere` (generate.cpp:17053-17062) is `host_res` when the token graph built it (:10941-10949, one slot
table over all stages) and otherwise `xcache` + every stage cache; the helper is excluded separately with
`helper_tier_p->holds` (:17070). That is the same test the stager uses to decide what it will stream
(prefill.cpp:4134-4141), so the fill set is the streamed set [S].

Order is `for l, for e` ascending, which is the stager's own order ("every non-resident expert of every layer, layer
by layer in id order", prefill.cpp:4071). Order decides *which* pairs hit, not how many: ascending order spends the
cap on a contiguous layer prefix, so the miss tail is the high layers of every chunk. Fine for the aggregate; it would
matter only if a future leg fills partially on purpose.

Arithmetic [D]:

| quantity | value | source |
|---|---|---|
| full table | 48 x 512 = 24,576 pairs | config + chunk lines |
| streamed set = the fill set | 13,645 (layers 0-29) + 7,558 (layers 30-47) = 21,203 pairs = 43,317,248,000 B = 41.31 GiB | gate55 chunk lines |
| pool | 32.0 GiB usable, 2.67 MiB scratch, 2.66 MiB max blob | boot line, pool_expert_store.cpp:27 |
| cap at the shipped slack | 30.0 GiB = **72.6 % of the set** | 32.0 - 2.0 |
| because the order is layer-major | the filled prefix is all of CUDA0's 25.93 GiB plus ~4.1 GiB of CUDA1's layers 30-33 | derived |
| predicted per chunk | **CUDA0 hit ~25.9 GiB / miss ~0; CUDA1 hit ~4.1 GiB / miss ~11.3 GiB**; process hit fraction ~73 % | derived |

That is the falsifiable prediction, and it is sharper than a single percentage: the binding stage should become
read-free while the non-binding stage keeps streaming 11.3 GiB. Decision rule for the window: **CUDA0's `pool miss`
per chunk must collapse to ~0**; CUDA1's may stay near 11.3 GiB with no harm, because it has ~80 s of slack
(readknob §4). If CUDA0's miss does not collapse, the fill either did not reach the cap or its prefix is being evicted,
and neither the pair counts nor the timing line would have said so before this counter existed.

Caveat on the premise: equal *bytes* per chunk on c1..c9 (27,190,348,800 + 16,126,899,200) is necessary but not
sufficient for an equal *set*, and the per-chunk `experts`/`blobs` counters are per-stage counts, so they cannot
detect a routing change either. The hit/miss split is the first instrument that can.

## 5. check 5 - the leg matrix

Five legs, one tuple (champion 7500 fill, same prompt, same 9 chunks), one boot each, prod stopped, stop and boot as
separate invocations. Budget ~8.5 min per leg from the readknob walls (452-471 s strand) plus 30-70 s of fill.

| leg | COLD_FILL | READ_WINDOW | question | decision rule | byte split must show |
|---|---|---|---|---|---|
| C0 | 0 | 1 | today, same day | reference | hit ~0, miss 41.31 GiB/chunk |
| F1 | **1** | 1 | what a fill that is swept away buys | c1 improves, c2..c9 return to C0 | hit elevated on c1 only, miss back to 41.31 GiB from c2 |
| F2 | **2** | 1 | the pin | CUDA0 strand falls well past the ±5 % rule; CUDA1 unchanged | **CUDA0 hit ~25.9 / miss ~0, CUDA1 hit ~4.1 / miss ~11.3 GiB, every chunk** (§4) |
| W1 | 0 | **8** | de-serialisation alone, no fill | walls improve with an identical hit/miss split | identical to C0 — this leg is what stops F2's win being attributed to the window |
| W2 | **2** | 8 | does the window still matter once CUDA0 no longer reads | W2 vs F2; expect flat, since only ~11.3 GiB of CUDA1 reads remain | hit unchanged, miss ~11.3 GiB on CUDA1 only |

Rules: F1 vs C0 separates "the boot read" from "the pin". W1 vs C0 must move **nothing** in the byte split; if it does,
the read window is touching the counters, which would be a bug. W2 vs F2 is the only leg that can show the window's
value while the pool is a hit machine; if it is flat, the fill already removed the serialised reads and the window
should be dropped rather than tuned.

Additional members on every leg, because they decide promotion and not speed:

| member | why |
|---|---|
| `STRATA_COLD_FILL` boot line (pairs / GiB / seconds / refused / skipped) | the fill's own cost and whether it reached the cap |
| output text vs C0 (same prompt, same sampling) | decode refusals are silent (§2) |
| max_rss / min_avail / max_swap / per-card VRAM | standing rule; predicted unchanged, so a move is a finding |
| the `gpu=%d` field on both chunk lines | the strand split that broke the readknob table; the reviewed binary prints it |

Do **not** add a pool-free arm to this matrix: it answers "what does the pool cost", not "does the fill work", and
E.136 warns it needs `--mmap-experts` explicitly. Take it separately if the operator wants the pool's absolute price.

## 6. check 6 - contributing rules

| backend | does it build the touched files | consequence |
|---|---|---|
| HIP/CUDA (this box) | `strata_core` includes pool_expert_{cache,store,source_adapter}.cpp and bounded_direct_reader.cpp (CMakeLists.txt:705-707); `strata` includes generate.cpp (:1343) | built here; build-906 sha 76bee020 is the reviewed code |
| SYCL | **no**: separate fork, `sycl/CMakeLists.txt` resolves its own `src/prefill/prefill.cpp` and `src/program/generate.cpp` (:275, :284), and CMakeLists.txt:24 refuses SYCL together with CUDA/HIP | **nothing to build**; record, does not block |
| Metal | **shared** TUs: `metal/CMakeLists.txt:129` compiles `${S}/program/generate.cpp` and `:103` the shared prefill.cpp — but its host list (:96-106) has no ram_pool / pool_expert / bounded_direct TU, while generate.cpp already instantiates `PoolExpertStore` unconditionally (:8277-8282) | pre-existing, not this diff; but the two shared TUs have no build path on this box. Record in the PR |
| Windows | store refuses to open (bounded_direct_reader is Linux-only, bounded_direct_reader.cpp:94-97), fill inert; new code is std-only (`<condition_variable>`, vector) | compiles; unvalidated |

**must-fix before the PR:** two raw NUL bytes were introduced into source — generate.cpp:17048 (in 0fbc2c471f) and
pool_expert_store.cpp:124 (in 5aa565cfe3); both were clean at db160596c0 [M: `tr -cd '\000' | wc -c`]. Both
compilers accept and preserve them with a warning (g++ "null character(s) preserved in literal", clang
`-Wnull-character`), so it is not a build break — but it makes both files **binary to git** (`--numstat` prints
`- -`), so their diffs cannot be read in review, `git blame` and every text tool degrade, and this review had to
strip NULs to read the code. Replace with `'\0'`.

## limits

- Everything here is static. No boot, no GPU work, no :8009 traffic; the fill's boot cost (30-70 s for 30 GiB at the
  measured 0.45-1.07 GiB/s per-pair rate) is an inference, not a measurement.
- The predicted split (CUDA0 hit ~25.9 GiB / miss ~0, CUDA1 ~4.1 / ~11.3) assumes the streamed set is identical on every
  chunk and that the fill reaches the cap in layer order; only the window can confirm.
- The Metal and Windows rows are read, not built.
