# seam GPU fault — consolidated diagnosis, 2026-11-30

Engine elogs read via `tr -d '\0'`. Fault set: 7 events, 2026-11-29 02:10:04 through 14:54:58.
Sources: `logs/engine-prod-champion-20261129.log` (fault lines 3141, 3493, 3870, 4174, 4387, 5760, 6010),
`prod-config-champion-20261129.json`, kernel dmesg signatures in `seam-gpu-fault-diagnosis-2026-11-30/notes.md`.

Tagging: [M] measured/read from an artifact, [D] derived from code, [S] static analysis not yet run, [U] unresolved.

## 1. What faulted [M]

| # | time | GPU | engine pasid | fault address | chunk in flight |
|---|---|---|---|---|---|
| 1 | 02:10:04 | 09:00.0 (node-2) | 9544 | 0x7fcdd7dc0000 | 142-tok tail, stage gpu=1 |
| 2 | 02:28:46 | 09:00.0 | 9550 | 0x7f1e755b6000 | 12479-tok, gpu=1 |
| 3 | 02:50:35 | 04:00.0 (node-1) | 9555 | 0x7fba4d7f3000 | 1183-tok, gpu=1 |
| 4 | 03:05:51 | 09:00.0 | 9562 | 0x7fcdee9c1000 | 75-tok tail, gpu=1 |
| 5 | 03:15:58 | 09:00.0 | 9568 | 0x7fb54f795000 | 6216-tok, gpu=1 |
| 6 | 14:35:58 | 09:00.0 | 9579 | 0x7f26ffff8000 | 13825-tok, gpu=1 |
| 7 | 14:54:58 | 09:00.0 | 10053 | 0x7fa9909ed000 | 15320-tok, gpu=1 |

Kernel signature identical on all [M]: mmhub0 no-retry page fault, UTCL2 client **XDMA (0x0)**,
`PERMISSION_FAULTS 0x3`, `MAPPING_ERROR 0x0`, `WALKER_ERROR 0x0`, `RW 0x0` (**read**).
ROCr then prints `Memory access fault ... Page not present or supervisor privilege`; engine exits -6 (SIGABRT).

Everything else about these addresses matches an **H2D copy engine read of a host page that is not
present**: read-only, XDMA client, no walker/mapping error (the PTE exists, the page behind it does not),
or a page whose backing was returned to the kernel after the copy was queued.
Death #2's burst walked adjacent 4 KiB pages (0x7fb54f78b000 … f7af000) — a strided walk over a host
buffer, i.e. the copy engine advancing through a buffer whose pages were being torn down under it.

Every fault lands 2–8 lines after a `strata prefill timing: chunk N tokens … gpu=1 | experts_host …` line
plus its `pool hit … miss …` sibling [M]. The last line before the ROCr error is always the chunk
summary, never a decode line. **The fault is correlated with a prefill expert-streaming chunk, not decode.**

## 2. The prod tuple, and which H2D paths are live [M/D]

Prod args/env (`prod-config-champion-20261129.json`): `--pcie-frac 0 --layer-split 30`, managed RAM pool
(`STRATA_RAM_BUDGET_MIB=36864`, `pool_bytes=34359738368`), `--expert-helper-slots 4600`,
`--expert-helper-ram-relief`; gates `STRATA_REFILL_STAGE_ALL=1`, `STRATA_SESSION_RESTORE_PINNED=1`,
`STRATA_PROMPT_STAGE_MEMO=1`, `STRATA_SWAPIN_DEPTH=64`, `STRATA_POOL_READ_WINDOW=8`, `STRATA_COLD_FILL=3`,
`STRATA_STAGE_TRIM=1`, `STRATA_PREFILL_HELPER=1`, `STRATA_PREFILL_CPU_SHARE=auto`, `HSA_ENABLE_SDMA=1`,
`HSA_USERPTR_FOR_PAGED_MEM=0`; **no** `STRATA_ARENA_MMAP`, **no** `STRATA_POOL_NOHUGEPAGE`.

Direct-from-pool DMA branches, all proven inert for this tuple [D]:

| branch | site | why inert |
|---|---|---|
| streamed walk, memo-skipped direct DMA | `prefill.cpp:4217` | `PoolExpertSourceAdapter::transient()==true` for every pair ⇒ `en.job >= 0` always |
| same, threaded issuer | `4326`, `4381` | same |
| per-layer walk `pinned` test | `6345`, `6399` | `pinned(l,e) && !transient(l,e)` — the pool is both, so excluded |
| per-layer `stage_one` direct branch | `7972`, `8039`, `8174` | same test |
| peer ring `p_issue_until` | `4097` | `--pcie-frac 0` ⇒ `ps_frac == 0` ⇒ `ps_on` false |

⇒ In every prod prompt path an expert blob reaches the GPU **only** by the `Stager` copying the pair into its
own pinned ring buffer and the copy engine reading that buffer. `Stager`'s ring is therefore the only host
memory the prompt's XDMA reads [D].

The managed pool itself is one `PROT_READ|PROT_WRITE` anonymous `mmap` of 32 GiB, fully pre-faulted and
`mlock`ed at `Pool::create` (`ram_pool.cpp:201-290`); `MADV_NOHUGEPAGE` only under
`STRATA_POOL_NOHUGEPAGE` (absent); `munmap` only in `PoolStateDeleter` (`ram_pool.cpp:184-196`). A pool page
cannot become not-present while the pool lives [D]. The prior record already rejected pool THP collapse as
the mechanism and `STRATA_POOL_NOHUGEPAGE` as a mitigation (`journal/fault-cause-2026-11-26.md:386-405`).

## 3. The `Stager` and its ring [D]

`Stager` (`prefill.cpp:725-942`): `init` allocates `kRing` (default 16; `STRATA_STAGER_RING`; lifted by
`STRATA_SWAPIN_DEPTH=64` ⇒ ring 64, batch 64/8 run) buffers of `MAXBLOB()` bytes with
`cudaHostAlloc(..., cudaHostAllocDefault)`, plus one `cudaEvent_t dma_done[i]` per slot. Worker threads
`memcpy` job `i`'s bytes into `buf[i % kRing]`, set `ready[i]`, and the issuing thread does
`cudaMemcpyAsync(stage_dev, buf[i % kRing], bytes, HostToDevice, m.copy)` then
`issued_one(i)` = `cudaEventRecord(dma_done[i % kRing], m.copy)`.

Slot reuse is guarded: a worker about to write `buf[i % kRing]` waits on the `issued` watermark and then on
`cudaEventSynchronize(dma_done[i % kRing])` — the event of the DMA that last read that slot [D].
So a *ring slot* cannot be refilled under a live DMA within one generation.

`finish()` (`:935`) only drains the **worker threads** (`active == 0`). It does **not** wait for `m.copy`.
`~Stager` (`:787`) calls `finish()`, joins the threads, then `cudaEventDestroy(dma_done[i])` and
`cudaFreeHost(buf[i])` for every slot. `Prefill::release` (`:1490-1535`) does `cudaStreamSynchronize(m.copy)`
— so the *teardown* ordering is safe as long as `release()` runs before the `Stager` is destroyed, which it
does (`impl_.reset()` destroys `Impl` and its `unique_ptr<Stager>`) [D].

## 4. Open at this point [U]

* The exact host buffer behind the faulting XDMA read is **not yet pinned**. `Stager`'s ring is the leading
  candidate by elimination (§2), but the fault could equally be one of the other mid-request `cudaFreeHost`
  sites that free a pinned buffer while a copy queued on `m.copy` still reads it. The mid-chunk
  `cudaFreeHost` sites found so far: `prefill.cpp:5298` (`m.cpu_x`), `5322` (`m.cpu_rows`),
  `5798`/`5811` (`m.cpu_rows`/`m.cpu_ones`), `2113` (`m.grp_host`).
* `~Stager`'s `finish()` not draining `m.copy` is a real gap in the *contract*, but only reachable if
  `release()` is bypassed or `reset()` is called with a chunk's copies still queued.
* Whether any of the mid-chunk frees above is actually reachable while a copy on `m.copy` (not `m.cs`) still
  reads the freed buffer. `m.cpu_rows`/`m.cpu_ones` are read on `m.cs` (`:6841`, `:6844`), `m.cpu_x` on
  `m.cs` (`:5310`), `m.grp_host` on `m.cs` via `copy_i32`/`up_ring` — so the cross-stream question is
  whether `m.cs`'s sync at `:5311` precedes each free. That check is the immediate next step.

## 5. Status at checkpoint (parent request)

Traced so far: the fault signature (XDMA read, page-not-present, host VA, under a prefill chunk); the
prod tuple's full H2D inventory, with every direct-from-pool DMA branch proven inert; the pool's own
lifetime (cannot unmap mid-run); the `Stager` ring's reuse and teardown guards.
Remains: pin the faulting buffer among the remaining mid-request pinned-buffer frees
(`prefill.cpp:5298/5322/5798/5811/2113`), then the minimal fix, then the build, then GPU-free tests.

Blocker: none that needs help. The next step is a bounded code read (stream ordering around those five
sites), which I am doing now.


## 6. Completed audit (this pass) — what is exonerated, and what is left

### 6.1 Correction to §2/§3 of this record

Prod's expert source is **`PoolExpertSourceAdapter`** (`generate.cpp:8685`: `srcp = ram_budget_managed ? &*managed_adapter : &src`),
with `FileExpertSource` underneath as the store's file reader. Two earlier candidates are **retracted**:

* **Zero-copy page-cached experts are not active.** The prod boot line reads
  `file tier (experts.bin): io prefetch stays off by default here`, so `linux_file_defaults()` is false and
  `d.cold_mode = 0` (`expert_source.cpp:5091`). The GPU never computes from the mapping in this tuple. [M]
* **The Stager ring fallback (`pageable[i]`) is not the source.** No boot line reports a refused
  `cudaHostAlloc`, and §3 already shows slot reuse is event-guarded. [D]

### 6.2 The pool is never a DMA source — THP on the pool cannot be the mechanism

`PoolExpertSourceAdapter` answers `transient()==true` for every pair (`pool_expert_source_adapter.hpp:94`) and
`pinned()==true` for every pair (`:148`). Every consumer that hands a pointer to a copy engine tests both:
* prefill streamed walk — `prefill.cpp:4158` `if (m.src->transient(l,e))` → Stager job; `4217/4326/4381` (`en.job < 0`,
  DMA from `en.blob`) are unreachable.
* prefill per-layer walk — `6360/6394/8175`: `pinned(l,e) && !transient(l,e)` is false → `stage_one`'s direct-arena
  branch (`6399/8179`) takes the Stager path instead.
* decode PCIe share — `expert_source.cpp:5187`: `src = (pinned && !transient) ? blob(...) : nullptr` → `nullptr`, so
  `Verifier::fetch_dma` (`verify.cpp:3775`) receives `n == 0` and only raises the flag.
* lent-slot refill — `generate.cpp:20957`/`21004`: the source pointer feeds `fill_slot_queued_staged`, which stages
  into the cache's pinned queued ring (`expert_cache.cpp:1044`, `STRATA_REFILL_STAGE_ALL=1` in prod) before any DMA.

⇒ No GPU translation ever covers a pool page in this tuple, so **pool THP collapse/split cannot produce these faults**.
This independently confirms the prior record's rejection (`journal/fault-cause-2026-11-26.md:386`) and closes that line
rather than reopening it. [D]

### 6.3 Every remaining H2D source is pinned or ringed

| source | allocation | guard |
|---|---|---|
| `Stager::buf[]` | `cudaHostAlloc` | per-slot `dma_done` event (`prefill.cpp:791-800`) |
| `ple_emb_host[2]` | `cudaHostAlloc` | `ple_copied` event; next gather waits it (`3986`) |
| `hand[2]` / `hand_in_` | `cudaHostAlloc` | `hand_ev`/`hand_done` |
| `cpu_rows`/`cpu_ones`/`cpu_x`/`grp_host` | `cudaHostAlloc` | `cudaFreeHost` on the same stream order |
| `up_ring`/`steps_up`/`tok_up` | `PinnedRing` (`pinned_ring.hpp`) | one event per slot |
| `RegionStream` restore blocks | `cudaHostRegister` | per-block + per-device events, wait before refill |
| `ExpertCache` fills | pinned queued ring | `queued_ring_record` per slot |

### 6.4 What is left [U]

Two possibilities survive, and static analysis cannot separate them:

1. **Driver-level invalidation of a correctly pinned range.** `ram_pool.cpp:245` states the pool is a KFD userptr
   range and that amdgpu invalidates the GPU queues' view when the CPU page tables under it change. §6.2 shows no
   translation covers the pool, so the equivalent question is now whether any *other* large host range the engine
   registers (`complement_host_`, `xstage_`, `RegionStream` blocks) can be re-registered or page-advised while a
   copy is queued. All are event-ordered in code, but ordering is only as good as the event actually being recorded
   on the stream the copy ran on.
2. **A pinned buffer freed while a copy is queued on a stream `Prefill::release()` does not drain.** `release()`
   synchronizes `hp_cs`, `cs`, `copy`, `kv_copy`, `ple_copy` (`1490-1536`) and then frees. The pipelined
   chunk hand-off runs the next stage on `hand_worker`/`std::async`, whose copies read `hand[b]` on the *next*
   stage's streams; nothing in `release()` drains those. Every fault lands exactly at that boundary (last chunk of a
   prefill, §1).

**Named blocker (needs the parent's GPU window; this lane does no boots):** one faulting boot with
`STRATA_PTR_GUARD=1` plus a `/proc/<pid>/maps` snapshot taken at the fault, so the 7 fault VAs can be tested for
membership in `hand[]`, the Stager ring, `complement_host_` and the pool. Every earlier window had the guard on but
no fault, or a fault with no guard — the containment has never been measured for these VAs. Without it, any fix here is
a guess, and the pool-THP fix in particular would re-apply a mitigation already rejected on measurement.

### 6.5 Candidate 2 is closed as well

The pipeline does drain before any free: `Prefill::drain_pipeline` (`prefill.cpp:8879`) waits `next_run_.get()`
(and recurses into the next stage), and a stage's `run_impl` synchronizes `cs` **and** `m.copy` before it returns
(`prefill.cpp:8844-8851`). `hand_in_` is cleared on reset (`:7734`). So `hand[b]` cannot be freed under a queued copy,
and `release()`'s stream list is sufficient because the chain is already joined.

### 6.6 Conclusion of the static pass

Every host-to-device source in the prod tuple has now been traced to a pinned, ringed or event-ordered allocation, and
every free that could race a copy has been shown to follow a sync. **Static analysis does not yield a culprit, and no
fix is justified from code alone.** What is proven:

* the pool is not DMA-sourced (§6.2), so THP on the pool is not the mechanism, and `STRATA_POOL_NOHUGEPAGE` must not be
  re-proposed as a fix. It was rejected on measurement at `journal/fault-cause-2026-11-26.md:386`, and §6.2 now shows
  no GPU translation ever covers the pool in this tuple;
* owner-pointer confusion is excluded for every PCIe/decode fetch (`expert_source.cpp:5187` returns `nullptr` for the
  managed pool);
* the prefill-to-decode boundary is drained (§6.5), so the fault is not a free-while-queued defect on `hand[]`.

That leaves a driver-level invalidation of a range the engine believes is pinned, or a buffer whose provenance is not
visible in this tree. Two components remain unaudited line by line: the helper IPC path and `dflash_runtime`.

**The one measurement that would separate these** is a faulting boot with `STRATA_PTR_GUARD=1` plus a
`/proc/<pid>/maps` snapshot at the fault, so the 7 fault VAs can be tested for membership in `hand[]`, the Stager ring,
`complement_host_` and the pool. That needs a GPU run and belongs to the parent's window.
### 6.7 The two remaining components are audited and exonerated

The last pass closed the two components §6.6 listed as unaudited.

**Helper IPC** (`src/core/expert_helper_socket.cpp`, 1355 lines; `expert_helper_fallback.cpp`, 257 lines): **zero**
`cudaMemcpy`, `cudaMemcpyAsync`, `cudaHostAlloc`, `cudaHostRegister` or `cudaFreeHost` calls in either file. It moves
bytes over a socket on the CPU side only, so it cannot be the source of an XDMA read. [D]

**`dflash_runtime.cpp`** — four H2D sources, all ordered:

| site | source | ordering |
|---|---|---|
| `host_staged_copy` (`654-667`) | `cudaHostAlloc(cudaHostAllocMapped)` stage | `cudaStreamSynchronize(cs)` before `cudaFreeHost(stage)` |
| `upload` weights (`395`) | `artifact_.host_data()`, mmap'd artifact | boot-time only (`generate.cpp:8110`, once per process); the artifact mapping outlives the engine |
| `upload` norms (`422`) | `std::vector<float> wide` (pageable) | boot-time only; `upload` ends with `cudaStreamSynchronize(cs_)` (`:626`), so the pageable vectors are dead before it returns |
| `head_ids_` (`735`) | pageable `std::vector<int32_t>` | **blocking** `cudaMemcpy` |

**`dflash2.cpp`** — the one denial worth naming: the deferred-rows upload (`651`) reads `dpend_`, and `dpend_` is
`cudaHostAlloc(..., cudaHostAllocPortable)` (`dflash2.cpp:625`, declared pinned at `dflash2.hpp:191`) — pinned, not a
candidate. The ring rebuild's pageable sources (`859-861`) are followed by `cudaStreamSynchronize(cs_)` (`:863`) before
the vectors die. [D]

The `upload` weight and norm copies are async from pageable/mmap'd memory, which is the class this engine documents as
a hazard (`pinned_ring.hpp` header). They are **not** the cause of these faults: they run once at boot, while every fault
landed 2-16 hours into a boot, and the artifact mapping is never `munmap`ped or `MADV_DONTNEED`ed while the drafter
lives. Flagged as a latent wart, not a fix for this incident — changing it would violate the "no unmeasured change to a
default path" rule for no gain here.

### 6.8 Final position of this lane

The static audit is **complete**: every host-to-device source in the promoted tuple is pinned, ringed and event-ordered,
and every free that could race a copy follows a sync. **No code defect in this tree explains the 7 faults**, and I have
not committed a fix, because the only one I could justify from code (`STRATA_POOL_NOHUGEPAGE` as a default) is the
mitigation this record's predecessor already rejected on measurement, and §6.2 proves the pool is never DMA-sourced here.

One latent wart is named and deliberately left alone (§6.7: `dflash upload()` async-from-pageable at boot).

**The blocker is a measurement, not a code change.** It needs the parent's GPU window:

1. one boot with `STRATA_PTR_GUARD=1` on the champion tuple;
2. a `/proc/<pid>/maps` snapshot taken **at** the fault (a watcher on the engine log for `Memory access fault`);
3. containment of the fault VA against: `hand[]`, the `Stager` ring, `complement_host_`, `xstage_`, `dpend_`, and
   the pool base.

That single artifact converts this from "every source is guarded" to a named buffer, and the fix follows from it. No
earlier window produced it: the guarded boots ran clean, and the faulting boots had no guard.

## 7. Oracle review of this audit (2026-11-30, read-only) — v1

Read at the champion source 0c6b2dde97 (the seam worktree) and the artifacts the record cites; tags as in §0.
Verdict first: every exoneration I could check holds at the cited sites, with one pool consumer missing from
the enumeration whose safety is an env gate rather than structure; the retraction is right; the blocker's core
is right, its guard half is over-priced and under-specified, and one prior-window statement is wrong. The call
is in §7.5.

### 7.1 Exonerations re-checked — hold [D]/[M]

* io-prefetch retraction: holds. `engine-prod-champion-20261129.log` prints `file tier (experts.bin): io prefetch
  stays off by default here` 23 times [M]; `d.cold_mode` defaults to 0 without `linux_file_defaults()`
  (expert_source.cpp:5091, read in the champion tree) [D]. Note the line lives in the engine elog, not the
  2026-11-30 server logs.
* Helper IPC zero-CUDA: holds — 0 matches for cudaMemcpy/cudaMemcpyAsync/cudaHostAlloc/cudaHostRegister/
  cudaFreeHost/cudaMalloc in expert_helper_socket.cpp and expert_helper_fallback.cpp [D].
* Spot-checked at the cited sites and read as the record says: Stager slot-reuse event guards and ~Stager
  ordering, release()'s stream syncs before every cudaFreeHost, run_impl's cs+copy tail syncs,
  drain_pipeline's next_run_.get(), the hand_in_ reset, dflash upload()/host_staged_copy()/dflash2
  ring-rebuild syncs, the pool's mlock (munmap only in the deleter) [D]; transient()==true and pinned()==true
  for every pair, verified in include/strata/core/pool_expert_source_adapter.hpp [D].
* One nit [M]: §3 says the prod Stager ring is 64; the boot line reads `STRATA_SWAPIN_DEPTH=64: ... (ring 128,
  ~162 MiB of staging in flight per run)`.

### 7.2 The enumeration gap: the hit-admit fill [D]

§6.2's table (prefill walks, decode PCIe share, lent-slot refill) omits a fourth pool consumer: the R4
hit-admit fill on the decode path (expert_hit_run → ExpertCache::fill_slot → dma_from_host,
expert_cache.cpp:947-1010). Its source is a pool lease (`d.src->blob()`), and it is the ONE path whose
"never hand the pool to the copy engine" is an ENV GATE, not structure: dma_from_host keeps a bare
cudaMemcpyAsync from the source by default and stages through the pinned queued ring only under
STRATA_REFILL_STAGE_ALL (the code's own comment: "the memory-fault fix's STRATA_REFILL_STAGE_ALL"). The
champion promotion set that gate to 1 (armed 2026-11-28; run/champion-pin-20261128 README, the promotion
runbook's /proc/<engine>/environ knob proof, and configs/seam-only.json:108 all record it) [M], so the
exoneration holds for the 2026-11-29 tuple — but the record's "no GPU translation ever covers a pool page"
should say "while STRATA_REFILL_STAGE_ALL=1", because this is exactly the path
journal/fault-cause-2026-11-26.md (2026-11-27 sections) left open as an outstanding caveat after the
staging fix, and a config regression silently re-arms the measured fault class.

### 7.3 History the record under-cites [M]

The 11-26/11-27 journal is this incident's direct ancestor and the record cites it only for the THP
rejection. It established: pre-fix, gfx906 compiled the staging out and refills copied straight from the
pool (faults measured inside the pool, containment exact via the guard's bytes= token, windows 7/8); the
fix 2c0491368c — an ancestor of the champion, merge-base verified [D]; windows 9/10, 0 faults in 12+12
cold reads on the fixed binary. Two consequences:

* §6.8's "the guarded boots ran clean, and the faulting boots had no guard" is wrong as written: windows
  1, 4, 7 and 8 faulted WITH the guard armed. The clean guarded windows (9, 10) ran the fixed binary.
  What is true is narrower: no window paired a fault with a maps snapshot.
* A guarded boot did once produce the discriminating artifact (the lease_fill line with bytes=), but at a
  known cost: 100k-315k guard lines per boot, read walls 210-294 s → 339-386 s, instrumentation effects
  not excludable (journal, window 2).

### 7.4 The blocker

* Right and necessary core: nothing else records the ranges. The pool base is in NO boot line (the
  "RAM pool store:" lines print sizes only) [M], so a maps sample is the only route to containment for
  the 7 VAs.
* Under-specified: the engine exits -6 moments after the ROCr abort, so a watcher reacting to the fault
  line is too late. It must be the CONTINUOUS sampler that already exists and worked
  (bench/fault-va/fault_maps_probe.py, 401 samples on 2026-11-26). "A snapshot at the fault" should say so.
* Over-built: the guard is the expensive half with the worst record (equality cannot match a mid-blob
  fault; caps hid hits; floods; timing perturbation). A passive sampler costs no dedicated window: the
  fault recurs on its own under agent load (7 in one day), so arming the sampler plus a fault watcher on
  the next natural boot takes the containment for free [D]. The maps time series is itself discriminating:
  a fault VA inside the stable pool VMA = the window-7/8 class again (then read /proc/<pid>/environ for the
  §7.2 gate); inside a VMA that appears and disappears across samples = a freed-buffer-under-copy; inside
  no sampled VMA = an overrun or a range this tree does not own.
* Missed discriminator: AMD_SERIALIZE_COPY=3 / AMD_SERIALIZE_KERNEL=3 (lifetime race vs deterministic bad
  access) was the journal's planned next step and is absent here [D].
* THP: closed twice over for the POOL (arm B with MADV_NOHUGEPAGE faulted 7x; §6.2) — but THP on non-pool
  REGISTERED host ranges (any cudaHostRegister over malloc-backed, THP-eligible memory, e.g. the
  RegionStream restore blocks, for which §6.3 cites no site) is closed by neither argument [S].
* An un-engaged fact: notes.md records /mnt at 100% with truncated ring sidecars and "pair lost" exploding
  from gen2 on. A truncated restore sidecar is a plausible mapping-size vs copy-size mismatch → a copy
  running past a mapping end, which is exactly this signature; nothing in the record tests it [U].
* §1's "not decode" overstates: notes.md has every death mid-decode of the dying request (token 698/714,
  669/692, 88/108, 1670/1682) [M], and decode emits no per-fill lines, so "the last line is a chunk
  summary" does not exclude a decode-side fill — the §7.2 path above all.

### 7.5 Verdict

The negative result is sound for the 2026-11-29 tuple, with the §7.2 exception named. The window IS worth
spending, but not as designed: spend a passive maps-sampler window on the next natural boot (fault_maps_probe
plus a fault watcher, no STRATA_PTR_GUARD, no perturbation); add the guard or AMD_SERIALIZE_COPY only if the
maps series is inconclusive. Cheapest first readout: pool VMA membership of the fault VA, then
/proc/<pid>/environ for STRATA_REFILL_STAGE_ALL on the faulting boot.

### 7.6 Addendum (same reviewer, same day, after re-reading the champion config and the registration sites)

Two refinements to §7.2/§7.4, both from the artifacts themselves:

* The champion config confirms the gate directly: `prod-config-champion-20261129.json:108` carries
  `"STRATA_REFILL_STAGE_ALL": "1"` [M], so the §7.2 qualifier is not a hypothesis about the tuple — the
  tuple's own config file states it. Any future tuple without that line re-arms the direct pool copy on
  the hit-admit fill, unmeasured and silent.
* The §7.4 THP-on-registered-ranges question is sharper than "unaudited": the RegionStream restore blocks
  are `cudaHostRegister(Portable)` over **malloc-backed** memory (`src/core/conversation_file.cpp:1876`),
  the path prod arms via `STRATA_SESSION_RESTORE_PINNED=1` [M]. That is exactly the class THP collapse can
  invalidate under a queued copy, it is the one registered range in the tuple that is NOT pool memory
  (so §6.2's pool argument does not cover it), and notes.md's own facts lean on it: every fault sat near a
  park/restore resume, and 3 of 5 in the first chunk-lines after a disk-tier restore [M]. The record
  checks the restore blocks' *event ordering* (§6.3) but never their *page-type stability*. A one-line
  check on the faulting boot — `grep -i huge /proc/<pid>/smaps` over the restore-block ranges — would
  have settled it, and it slots into the §7.4 passive window at no extra cost [S].

No change to the §7.5 verdict. The named candidates the passive maps window should test, in order of
prior probability after this review: (1) a Stager-ring or hand[] slot freed under a queued copy — a VMA
that vanishes between samples; (2) the restore-block registered range (§7.6) — a fault VA inside a
malloc-backed, THP-eligible, `cudaHostRegister`ed block, with `AnonHugePages > 0` in its smaps; (3) the
pool VMA — the window-7/8 class, which would immediately direct attention to the §7.2 gate on that boot.

## 7. The passive sampler's capture (measured) and the code pass it triggered

### 7.1 Capture #8, 19:13:08 — fault 8 is inside the pool VMA [M]

| field | value |
|---|---|
| capture | bench/fault-va/out/fault-maps-passive-20261130/capture-20261130-191308.md |
| time / engine | 19:13:08, pid 405885, supervisor generation 9 |
| GPU node / VA | node-2, 0x7f524e9fb000 |
| fault line | Memory access fault by GPU node-2 (Agent handle: 0x39ea8690) on address 0x7f524e9fb000. Reason: Page not present or supervisor privilege |
| elog | engine-prod-champion-20261129.log, line 6546 (8th abort) |
| containing VMA | 0x7f4ddc800000-0x7f55dc800000, 32768.00 MiB, rw-p, [anonymous] |
| offset in VMA | 0x4721fb000 = 19,094,548,480 B = 17.78 GiB |
| ring containment | 240 of 240 pre-fault snapshots, one distinct range/backing |
| pre-fault smaps | Rss 33554432 kB, Locked 33554432 kB, AnonHugePages 33554432 kB, Swap 0, THPeligible 1 |
| VmFlags | rd wr mr mw me lo ac sd (lo = locked; no nh flag) |

Capture #9 at 19:13:15 is weaker evidence: the supervisor's generation went 9 -> 10 and the watcher saw
no fault line in its read window (engine 1007500 attached, ring of 1 snapshot). It confirms the respawn,
not a containment. [M]

### 7.2 What the capture settles [D]

1. NOT a use-after-free of the mapping: the 32 GiB VMA is present, with the same range and backing, in
   every one of the 240 pre-fault snapshots.
2. NOT kernel reclaim: the VMA is fully mlocked (Locked == Rss) and Swap is 0.
3. NOT the disk-full sidecar candidate: 20 GiB was free at capture time.
4. The pool IS covered by a GPU translation at the moment of fault. A read fault that reports
   "Page not present" at a host VA inside this VMA means the GPU's page table had an entry for that VA
   and the entry was not present. So a GPU-visible view of pool memory exists in this tuple.

Point 4 retracts the CONCLUSION of section 6.2 of this record. Section 6.2 traced every consumer in code
and showed each one tests pinned() && !transient() (which the pool adapter answers true and true, so the
expert is staged). That code reading is still correct as a reading, and every one of those sites is still
excluded. What is now refuted is the inference drawn from it - "therefore no GPU translation ever covers
a pool page" - which the capture measures to be false. The unguarded seam is therefore one this audit
did not enumerate, not one it enumerated and cleared.

### 7.3 The zap audit, completed this pass [D]

Every site in the champion tree that can make a page not-present for the GPU, and whether it can name
pool memory:

| site | what it does to the range | can it name pool memory |
|---|---|---|
| ram_pool.cpp PoolStateDeleter (:190) | munmap + munlock at final teardown only | no (teardown) |
| ram_pool.cpp Pool::create (:956) | mlock the whole mapping, once | no (boot) |
| expert_source.cpp release_pair (:7141-7240) | cudaHostUnregister the span, MADV_DONTNEED the interior, re-register remainders | no - needs ArenaExpertSource, gated on srcp == &arena_src |
| expert_source.cpp refill_pair (:7031+) | unregister/re-register around a promote | no - same gate |
| expert_source.cpp set_unfilled/drop (:6815) | MADV_DONTNEED the pair's interior pages | no - same gate |
| expert_source.cpp drop_file_cache (:3876) | MADV_DONTNEED the file mapping | no - the file mapping, not the pool |
| expert_source.cpp :4066/:4109/:7075/:7113/:7194 | cudaHostRegister of arena/complement spans | no - arena sources only |
| generate.cpp pin_blobs (:501-520) | cudaHostRegister spans | no - pin_blobs_on() requires STRATA_ARENA_MMAP=1, unset in prod |
| conversation_file.cpp RegionStream (:1780,:1876) | register/unregister its own 16 MiB aligned_alloc blocks | no - separate allocations, cannot overlap the pool |
| conversation_file.cpp cudaHostUnregister (:1780) | after an event drain | no - same blocks |

The pool subtree itself - ram_pool.cpp, pool_expert_store.cpp, pool_expert_cache.cpp,
pool_expert_source_adapter.cpp - contains ZERO madvise, munmap, cudaHostRegister and
cudaHostUnregister calls. Verified by grep over all four translation units. [D]

So no engine code in the pooled tuple explicitly zaps pool memory, and no engine code registers it
either: the pool's 32 GiB is an anonymous mmap that the engine never hands to a registration API. The
GPU-visible view therefore comes from the copy path itself, not from a registration the engine keeps.
That is the shape that matches the fault: a copy API invoked with a pool pointer, where the runtime maps
the source for the transfer and then tears that mapping down, while another queued transfer still holds
a translation into the same range.

### 7.4 What this rules out for good [D]

- THP collapse or split of the pool is NOT the mechanism, again and independently: the pre-fault smaps
  is 100 percent AnonHugePages and the predecessor record (journal/fault-cause-2026-11-26.md:386) already
  measured faults on boots whose pool VMA carried the nh flag with anonhuge_kb=0. A mechanism that is
  present in one faulting boot and absent in another cannot be the cause. STRATA_POOL_NOHUGEPAGE stays
  rejected as a fix.
- NUMA balancing cannot be the invalidator on this box: /proc/sys/kernel/numa_balancing reads 0 and the
  machine has a single NUMA node. [M]
- The disk-full sidecar is excluded by 20 GiB free at the fault. [M]

### 7.5 Still open [U]

Which copy call is handed a pool pointer without staging is not yet pinned to one line. The candidates
that survive the audit all share one shape: a batched or direct host-to-device copy whose source is
resolved from the expert source at call time, with no pool test at the boundary. Two remain unread to
the end:

1. the adaptive tier's batched swap copy (generate.cpp:16571 and :25362, core::copy_blobs with a
   gathered source vector and the copy_notes hand-off);
2. the same tier's single copy in (generate.cpp:16805, cudaMemcpyAsync from b returned by a_from).

Both are reachable only with the adaptive tier armed. [U]

The fix does not need that identification to be correct, and that is why it is written the way it is:
rather than gate one more call site, test the pool range AT the copy boundary, unconditionally, and
stage whenever the source is pool memory. That removes the class for every present and future caller,
including the two above, without depending on an environment variable and without touching a default
that has been measured.

## 8. Root cause pinned, and the fix (2026-11-30, second pass) [Zap: NONE — the crash is a copy, not a zap]

### 8.1 The named path

The fault is NOT a zap racing a copy. It is a copy issued from memory that has no registration the
engine keeps:

| step | file : line | what it does |
|---|---|---|
| 1 | generate.cpp:16787 (a_from) | `if (src.pinned(...)) if (const uint8_t* b = src.resident_blob(...)) return b;` — the pool adapter answers pinned() == true for every pair, so this returns a POOL pointer |
| 2 | generate.cpp:16806 (a_in_one) | `cudaMemcpyAsync(h.cache->device_slot(w.slot), b, ..., cudaMemcpyHostToDevice, h.stream)` — hands that pool pointer straight to the copy engine |
| 3 | generate.cpp:16543 / :25369 (batched) | `cp_src.push_back(b)` then core::copy_blobs |
| 4 | include/strata/core/dma_batch.hpp:65 (copy_blobs) | `cudaMemcpyAsync(dst[i], src[i], bytes[i], cudaMemcpyHostToDevice, st)` — src[i] is the same pool pointer |

STRATA_REFILL_STAGE_ALL does not gate any of these: it only reaches ExpertCache::dma_from_host
(expert_cache.cpp:979), and the adaptive tier calls cudaMemcpyAsync / copy_blobs directly, around
that seam. The adaptive tier IS armed in prod ("usage 22.2 / 7.9 / 13.4 swaps per window" in the
champion elog) via --expert-profile.

Why this matches the capture exactly: the pool's 32 GiB is an anonymous mmap (ram_pool.cpp:236) that
the engine NEVER registers — the pool subtree has zero cudaHostRegister (section 7.3). A copy queued
from it therefore depends on the runtime's transient mapping of a userptr range. When a second queued
transfer still holds a translation into that range as the transient mapping is torn down, the GPU takes
an mmhub0 PERMISSION fault ("Page not present or supervisor privilege") at a host VA the CPU still holds
fully resident, locked and THP-backed — which is precisely what capture #8 measured (Rss == Locked ==
AnonHugePages == 33554432 kB, Swap 0, VMA present in all 240 snapshots).

So: no engine zap exists to name (section 7.3), and the operator's three zap candidates are all
correctly excluded. The unguarded seam was a COPY, not a zap.

### 8.2 The fix, and why it is at the boundary

Gating one more call site would leave the class open for the next caller. Instead the pool range is
tested AT the copy, unconditionally:

1. ptr_guard.cpp:196 `ptr_guard_in_pool()` / `:201 ptr_guard_pool_offset()` — always-on query over the
   range PoolExpertStore::open() publishes (pool_expert_store.cpp:157). Two relaxed loads and a compare;
   no dependency on STRATA_PTR_GUARD.
2. expert_cache.cpp:989 `const bool stage = stage_all || ptr_guard_in_pool(host_src);` — dma_from_host
   stages any pool-sourced copy through the pinned queued ring, whatever the environment says.
3. generate.cpp:503 `adapt_copy_h2d_pool_safe()` — the adaptive tier's copy-in goes through
   dma_from_host when the source is pool memory, and through the unchanged path otherwise.
4. generate.cpp:16543 / :25369 — a pool source never enters the batch (copy_blobs would hand it to the
   copy engine); it takes the staged single-copy path. Every other source batches exactly as before.

The default path is unchanged for every non-pool source: same call, same stream, same ordering. A pool
source keeps its bytes alive across the DMA by the same note_async_read / queued_ring_record discipline
the refill paths already use.

### 8.3 Validation run [M]

| item | result |
|---|---|
| build | build-poolfix, Release, gfx906, ROCm 6.1.0 userspace; configure needs `-DCMAKE_HIP_FLAGS=--gcc-install-dir=/usr/lib/gcc/x86_64-linux-gnu/15` (host GCC 16 headers break clang-17's HIP probe) |
| target | `ninja strata` exit 0; warnings only (pre-existing unused-result on HIP) |
| sha256 | be9116a3420ee594d29e4695de55912669010c77a623e04e8eb2110c2a3f7240 |
| ldd (documented runtime env) | libhipblas.so.2 + libamdhip64.so.6 -> /opt/rocm-6.1.0/lib; librocblas.so.4 -> /home/srcds/rocm-gfx906-xnack/lib — identical resolution to the known-good build-906 |
| tests | ram_pool_test_mock, ram_pool_test_real_mock, ram_pool_nonlinux_probe, pool_expert_cache_test, pool_expert_store_test, pool_expert_source_adapter_test: 6/6 passed |
| new checks | pool_expert_store_test 202 checks, 0 failures, 9 of them the new ptr_guard query (first/last pool byte, one past the end, stack, null, offsets) |
| NOT run | no boot, no GPU, no :8009 traffic — the fix is code + build only, per the fixer lane |

Two pre-existing CUDA-only test targets (dflash_head_bf16_test, dflash_tap_collect_test) fail to
compile in a HIP configuration for missing cuda* names. They are unrelated to this diff and were not
touched.

### 8.4 What this does not prove [U]

The fix removes the pool pointer from every copy engine in the adaptive tier and at ExpertCache's H2D
seam. It does not by itself prove the fault cannot recur: only a sustained agent load on a booted
engine can. That window is the parent's, on the operator's word. If it does recur, the remaining
candidate is a copy site outside the adaptive tier that also bypasses dma_from_host — the same test
now answers that question directly, since ptr_guard_in_pool() can be checked at any boundary without
arming an environment variable.

## 9. Oracle review of the fix branch `fixer/pool-zap-vs-copy-20261130` (2026-11-30, read-only) — v1.1

(v1 committed as 0f2cbcd7bb; v1.1 corrects three line citations — `a_in_one` :16820-16834, its comment
:16824-27, the `dma_from_host` stage test expert_cache.cpp:989 — and changes no verdict.)

Read at the branch HEAD 70cabee25f and at the base afb8a50553, against the capture and this record.
Scope: code + build artifacts only (no builds, no boots, no :8009, no test execution — read-only lane).
Verdicts first: root cause CONFIRMED at the base; the fix is complete at every path a whole-tree sweep
found, minimal, and race-free; ONE MUST-FIX decision (§9.3) before the window so its measurement is
clean; tests cover the primitive, not the boundary; the build claim holds exactly. The window is worth
spending once §9.3 is decided.

### 9.1 Root cause — holds at the base [D]

Verified line by line in the base tree (afb8a50553):

* `a_from` (base, the `src.pinned(w.layer, w.in)` → `src.resident_blob(...)` pair, ~:16788): the pool
  adapter answers `pinned()==true` for every pair, so a_from returns a raw POOL pointer for every
  resident pair. Non-resident pairs take the exchange bounce buffer (`FileExpertSource::exchange_buffer`,
  expert_source.cpp:4423 — engine-owned `xstage_`/`exchange_storage_`, outside the pool range).
* `a_in_one` (base :16801-16812): `cudaMemcpyAsync(dst, b, ...)` — the pool pointer straight to the copy
  engine. Both call sites route through it (`a_copy_in` :16823, `a_stage_in` → `w.from` :16843).* The batched sites (base, the `dma_mode != 0 && slot >= 0 && b != nullptr` batch branch, serve ~:16541
  and the generate twin at ~:25365): `b` from `srcp->blob_stable()` (a pool loan) is pushed into `cp_src`
  → `core::copy_blobs` → dma_batch.hpp:65 — on HIP a plain per-source `cudaMemcpyAsync` loop (the
  `cudaMemcpyBatchAsync` branch compiles out under `STRATA_HIP_GFX906`).
* `STRATA_REFILL_STAGE_ALL` gates only `ExpertCache::dma_from_host` (expert_cache.cpp:979) — it never
  reached any of these sites.
* The pool is never registered: my own grep of the pool subtree — ZERO `cudaHostRegister`;
  `munmap` only in `PoolStateDeleter` (ram_pool.cpp:190, teardown); `MADV_NOHUGEPAGE` only under
  `STRATA_POOL_NOHUGEPAGE` (ram_pool.cpp:256, absent in prod). A pool pointer handed to
  `cudaMemcpyAsync` therefore rides the runtime's transient mapping of a userptr range — exactly the
  fault shape capture #8 measured (stable, locked, resident VMA; XDMA read; PERMISSION).

Independent corroboration [M]: the queued ring's own header comment (expert_cache.cpp:566-570) documents
this exact fault class as ALREADY MEASURED on the refill path pre-11-26-fix: "on gfx906 the pool's host
pages are not registered with the runtime, and a copy engine read of them faults with 'page not present'
(measured: 1.78 MB into a 2.18 MB blob)". The 11-29/11-30 faults are the same class on a seam that fix
never covered — the adaptive tier's own copy sites.

### 9.2 Completeness — every pool-pointer consumer swept [D]

Whole-tree sweep of every consumer that resolves a pointer from the expert source and could hand it to
a copy engine:

| consumer | status at the branch |
|---|---|
| serve adapt, batched :16543 → copy_blobs :16590 | guarded — a pool source never enters `cp_src`; it takes the staged single-copy path |
| generate adapt, batched :25369 → copy_blobs :25387 | guarded, same rule |
| `a_in_one` :16821 (both callers) | routed through `dma_from_host`, which stages pool sources always |
| `ExpertCache::fill_slot` (expert_cache.cpp:965), generate.cpp:11645, peer_experts.cpp:382 | all through the fixed `dma_from_host` |
| decode PCIe share (expert_source.cpp:5187) | `(pinned && !transient)` — pool answers transient=true → `nullptr`; inert by structure |
| prefill walks (4158/6360/6394/7979/8046/8175) | `transient()==true` → the Stager's CPU memcpy into its `cudaHostAlloc` ring; no pool DMA |
| `fill_slot_queued_staged` (17662/21027/24730) and `fill_slot_blocking` (9561/9745) | staged ring / blocking sync copy; boot-and-refill paths, not the fault signature |
| ds4_model.cu:4591 | its own `os::anon_alloc` RAM tier, `cudaHostRegister`ed under `DS4_COPY_PIN` — NOT the managed pool; the store blob is CPU-copied into staging; the DSV41 flow is not the prod model's path; out of tuple |
| helper IPC / fallback (expert_helper_fallback.cpp:96) | CPU-only blob reads into jobs |
| `ExpertSource::copy_blobs` callers | CPU-side copies into destination buffers, not GPU DMA |
| STRATA_EXPERT_NIBBLE paths | not in the prod env tuple [M]; not examined in depth [S] |

⇒ **No remaining racing path in the prod tuple.** The boundary design (the in-pool test inside
`dma_from_host` + the two batched-site exclusions) also converts the §7.2/§7.6 env-gate exposure into
structure: a future tuple that drops `STRATA_REFILL_STAGE_ALL` no longer silently re-arms the direct
pool copy on the hit-admit fill. That closes the config-regression risk this record's §7.2 named.

### 9.3 MUST-FIX-1 (decide before the window): `a_in_one` stages ALL sources under the prod gate [D]

`dma_from_host`'s stage test is `stage_all || ptr_guard_in_pool(host_src)` (expert_cache.cpp:989).
`a_in_one` (:16820-16834) calls `dma_from_host` DIRECTLY — not through `adapt_copy_h2d_pool_safe`'s
`in_pool` short-circuit. The prod tuple sets `STRATA_REFILL_STAGE_ALL=1`
(prod-config-champion-20261129.json:108), so on the PROD tuple every `a_in_one` copy now stages through
the pinned queued ring — including NON-pool sources: a_from's exchange bounce buffers (the non-resident
pairs). Pre-fix, `a_in_one` did a raw `cudaMemcpyAsync` for every source regardless of the gate.

Consequences: +1 CPU memcpy per adaptive copy-in; ring slot occupancy (depth 8 default,
`STRATA_REFILL_RING` 1-64); a possible blocking `cudaEventSynchronize` on the job thread when the ring
wraps. Not a correctness bug — the ring is the path the 11-26 fix validated (windows 9/10 clean) — but
the record's §8.2 "The default path is unchanged for every non-pool source" and the code comment at
:16824-27 ("For every other source this is exactly the cudaMemcpyAsync it replaced") are true only of
the DEFAULT env, not of the gate-armed prod tuple. A tps delta in the validation window would conflate
the pool fix with this mechanism change.

Decide one before the window:
(a) narrow `a_in_one` to pool-only staging — `if (!ptr_guard_in_pool(b))` raw `cudaMemcpyAsync`, else
`dma_from_host`; one line, strictly narrower, the A/B then measures ONLY the pool fix — RECOMMENDED; or
(b) keep as-is, amend §8.2 and the code comment to name the deviation, and accept the conflated
measurement. Either way the claim text must stop overstating.

### 9.4 Races — none found [D]

* `queued_ring_take` (expert_cache.cpp:631-674): reserve under the mutex, wait OUTSIDE it on the slot's
  recorded event, re-validate after. `queued_ring_record` takes the mutex, so the wait cannot deadlock
  against it. The event is GPU progress; the copies it waits for were queued by the same serial loop.
* Ring full → `cudaEventSynchronize` blocks the job thread: a throughput cost, not a deadlock.
* `ensure_queued_ring` fails closed on a grow while a slot is reserved or in flight (the F2 comment).
* `in_pool()` (ptr_guard.cpp:41-56): acquire-load of base + relaxed-load of bytes, set once at store
  open before serving threads (size first, base released — a reader that sees the base sees its size);
  the only tear window is before open, when no copies run. Benign.
* Ordering at the batched site: staged copies issue inline during the loop on the SAME stream as the
  later batch; issuing copies inline-during-the-loop is the pre-existing `dma_mode == 0` fallback's own
  shape, not a new pattern. `a_in_one` issues on `h.stream` as before. `a_back`'s D2H writes the
  exchange buffer, not a pool source.
* The pool loan at the batched site: the CPU memcpy into the ring runs synchronously INSIDE
  `dma_from_host`, before `note_async_read` records the loan's release — the loan is held longer than
  needed. Conservative, not racy.
* Poison discipline: a failed event record or failed wait permanently poisons the slot; fail-loud, no
  silent reuse.

### 9.5 Tests — cover the primitive, not the boundary [D]

The 9 checks (pool_expert_store_test) unit-test the always-on query: `host_range` publication, first and
last pool byte in, one past the end out, stack/null out, offsets 0/4096/outside-0 — with no
`STRATA_PTR_GUARD` set. No check feeds a pool pointer through a copy boundary: `dma_from_host`'s stage
branch, the batched exclusions and `a_in_one`'s routing are verified by code reading only (a GPU-free
boundary test would need a runtime). Acceptable for the fixer lane; the validation window IS the
boundary's test. The 6/6 targets, 202-checks pass is fixer-reported [M-from-report]; not re-run here
(read-only discipline).

### 9.6 Build — claim holds [M]

* `build-poolfix/strata` exists (48.9M); sha256
  `be9116a3420ee594d29e4695de55912669010c77a623e04e8eb2110c2a3f7240` — exact match.
* NEEDED sonames: `libhipblas.so.2`, `libamdhip64.so.6` — the correct gfx906 set, not the 7.x misbuild.
* ldd WITH the documented env (`LD_LIBRARY_PATH=/home/srcds/rocm-gfx906-xnack/lib:/opt/rocm-6.1.0/lib`):
  hipblas/amdhip64 → `/opt/rocm-6.1.0/lib`; rocblas → `/home/srcds/rocm-gfx906-xnack/lib` — identical
  to the known-good build-906. As claimed.
* Trap named: ldd WITHOUT the env resolves all three to `/opt/rocm-6.4.4` (the loader's default). The
  binary is fine; the env is load-bearing. Prod boots with `lib_dirs`, so no action needed.

### 9.7 Verdict

Root cause confirmed; the fix is complete against this sweep, minimal, and race-free, with one
MUST-FIX decision (§9.3) to make BEFORE the window so the tps readout is attributable. Tests and build
as claimed (test run fixer-reported). **The window is worth spending** once §9.3 is decided — on the
natural-boot regime §7.5 already priced (passive sampler on, no STRATA_PTR_GUARD): fault recurrence is
the discriminator, clean tps the second readout.

### 9.8 Decision on §9.3 (MUST-FIX-1) — NARROW, applied 2026-11-30 20:0x [M]

The parent decided NARROW (option a) before the validation window. Grounds: the window's tps readout
must be attributable to the pool fix alone, and option (b) would have conflated it with ring occupancy
and one extra host memcpy per non-pool adaptive copy.

The change, on `fixer/pool-zap-vs-copy-20261130`:

* `a_in_one` (generate.cpp:16820-16846) now tests `ptr_guard_in_pool(b)` itself: a NON-pool source takes
  the previous raw `cudaMemcpyAsync` verbatim (same call, same stream, same ordering); only a POOL
  source is routed to `dma_from_host`. Under the prod tuple's `STRATA_REFILL_STAGE_ALL=1` this no longer
  stages the exchange bounce buffers, so the only behavioral delta vs the base is the pool path.
* `dma_from_host`'s internal `stage_all || ptr_guard_in_pool(host_src)` test is unchanged and stays as
  defense in depth for its other callers (fill_slot, generate.cpp:11645, peer_experts.cpp:382) — those are
  the hit-admit/refill seams, and staging them under the gate is the pre-existing 11-26 behavior.
* The code comment at the site now states pool-only, and names why stage-all would conflate.

### 9.9 Corrected claims (supersedes §8.2's last paragraph) [M]

* §8.2 said "The default path is unchanged for every non-pool source". That was true of the DEFAULT env
  only: the first cut of `a_in_one` called `dma_from_host` directly, so under `STRATA_REFILL_STAGE_ALL=1`
  (the prod tuple) it staged non-pool sources too. After the narrowing this sentence is true of BOTH
  envs: for a non-pool source `a_in_one` is the pre-fix `cudaMemcpyAsync`, gate or no gate.
* §9.5's point stands and is now stated plainly: the 9 checks unit-test the QUERY (`ptr_guard_in_pool` /
  `_offset`) — publication, first/last byte in, one past out, stack/null out, offsets. They do NOT
  exercise a copy boundary: `dma_from_host`'s stage branch, the two batched-site exclusions and
  `a_in_one`'s routing are verified by code reading only, because a GPU-free boundary test would need a
  runtime. **The validation window is the boundary's real test.**

### 9.10 Rebuild and retest after the narrowing [M]

| item | result |
|---|---|
| build | build-poolfix, Release, gfx906, ROCm 6.1.0 userspace, same configure (incl. `--gcc-install-dir=/usr/lib/gcc/x86_64-linux-gnu/15`) |
| target | `ninja strata` exit 0 |
| sha256 (NEW) | da0749c7adf8385554fd8c67e6cb0983fe629f330bd982aaed8366ee25ee657f (supersedes be9116a3420ee594d29e4695de55912669010c77a623e04e8eb2110c2a3f7240) |
| ldd (documented runtime env) | UNCHANGED: hipblas/amdhip64 -> /opt/rocm-6.1.0/lib, rocblas -> /home/srcds/rocm-gfx906-xnack/lib |
| tests | 6/6 pool targets passed; pool_expert_store_test 202 checks, 0 failures |
| commits | fix branch 7f68dd9db7 (code); this record on the bench branch |
| NOT run | no boot, no GPU, no :8009 — the window remains the operator's, on his word |

## 10. Validation window 2026-11-30 20:1x-20:3x: boot, pin verification (ops lane) [M]

### 10.1 Anomaly found and corrected BEFORE the window was usable: the pin carried an unbootable build

Boot attempt 1 (20:24, pin sha da0749c7) crash-looped generations 1-5, each pair exiting within
seconds. The elog's last line was:

    strata generate: dflash2: rebuild with -DSTRATA_ENABLE_DFLASH2=ON (experimental runtime)

Cause: MY build-poolfix configure omitted the box's DFlash2 set. build-906 (the box's known-good
reference, and the seam pin) reads `STRATA_ENABLE_DFLASH2=ON / STRATA_HAVE_DFLASH2=OFF`;
build-poolfix read `OFF/ON`. The fix code was never at fault: DFlash2 is a compile-time option the
prod tuple requires, and the binary I built lacked it.

Correction: reconfigured build-poolfix with `-DSTRATA_ENABLE_DFLASH2=ON -DSTRATA_HAVE_DFLASH2=OFF`,
rebuilt from the same branch HEAD 7f68dd9db7, and re-pinned. This changes the engine sha again:

| item | value |
|---|---|
| unbootable binary (da0749c7...) | archived to /tmp/opencode/strata-poolfix-unbootable-da0749c7; NOT the pin |
| BOOTABLE pin sha (new) | b118f63c450853f29ab4ec32b2011bfecafab573285e498c36ef3e9b1a0d988e |
| ldd (documented env) | unchanged: hipblas/amdhip64 -> /opt/rocm-6.1.0/lib, rocblas -> rocm-gfx906-xnack/lib |
| DFlash2 | compiled in (`strings` no longer contains the rebuild message; the elog shows the 5-layer load) |
| branch HEAD | 7f68dd9db7 (unchanged; only the build configuration differed) |

### 10.2 Boot attempt 2 (20:29): up and verified [M]

| check | result |
|---|---|
| stop-prod.sh | "TERM supervisor 3744201 / done - 0 strata prod processes remain" |
| quiet | :8009 not listening, supervisor pid dead, engine pid dead, elog size flat over 10 s |
| engine pid / generation | pid 204611, supervisor supervisor_pid 202637, state attached |
| pin from /proc | readlink -f /proc/204611/exe = run/champion-pin-20261130-poolfix/rpcw-hip/strata; sha256 of /proc/204611/exe = b118f63c... (exact match to the pin) |
| env tuple | STRATA_REFILL_STAGE_ALL=1, STAGE_TRIM=1, COLD_FILL=3, POOL_READ_WINDOW=8, RAM_BUDGET_MIB=36864, SESSION_RESTORE_PINNED=1 — all present |
| elog after the 20:29 start | 0 "dflash2: rebuild" lines, 0 permission/fault/abort lines; dflash loaded 5 layers, 521.4 MiB |
| health | HTTP 200 on 127.0.0.1:8009/health |
| completion probe (health is not enough) | real chat completion, content "window ok", HTTP 200, 2.09 s wall; timings prompt 61 tok / 45.8 tok/s, predicted 40 tok / 29.2 tok/s, draft 20, accepted 15 |
| sampler | re-attached itself: sampler.log:1294 "ATTACH pid=204611 via=supervisor engine_pid gen=1 elog=.../engine-prod-champion-20261129.log off=1510017" — not restarted by this lane |

Bundle log: logs/window-poolfix-boot-20261130.log. Rollback to the seam pin remains one boot per
run/champion-pin-20261130-poolfix/ROLLBACK.txt. No load agent dispatched, nothing promoted.

**Standing caveat for the window's readout:** the pin's sha is b118f63c..., not da0749c7... — the
latter could not boot. The record's §9.10 sha line is superseded by §10.1; the code, branch HEAD and
the reviewed diff are unchanged.
