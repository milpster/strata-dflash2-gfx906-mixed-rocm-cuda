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
