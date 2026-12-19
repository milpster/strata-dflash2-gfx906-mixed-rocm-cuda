# The 2026-12-03 03:44 XDMA fault: a recurrence of the measured pre-fix pool->copy class

Read-only investigation, 2026-12-03. No boot, no GPU work, nothing on :8009. One file written (this one).
Tags: [M] read from an artifact, [D] derived from code, [S] static analysis, [U] unresolved.

## 0. Verdict first

| question | answer |
|---|---|
| same class as the 2026-11-24 .. 11-30 XDMA band? | **YES** - identical kernel signature, and the faulting engine is the same sha that was measured faulting on 11-23 22:32 [M] |
| was the old cause the "peer / DMA read of host pages" pattern? | **YES, one specific member of it**: a copy engine reading the engine's 32 GiB *managed RAM pool*, which the engine never registers with the runtime [M+D] |
| did the old fix land? | YES: 2c0491368c + 5f0ddfcd30 (11-28 staging) then ed6d7a1f2b / 0255536904 / aefd8ccf68 / 7f68dd9db7 (11-30 boundary test) [M+D] |
| is the faulting engine (4b8251e9) a pre-fix binary? | **YES** - it has none of them [D] |
| was tonight's boot even the pair it claims to be? | **NO** - the pin's helper filename was missing, the launcher fell back to the live prod helper [M] |
| containment of tonight's fault VA measured? | **NO** - no maps sampler ran on this boot [U] |
| can the current arm binary (321023f602) reproduce it? | no unguarded pool->copy seam found in that tree [D]; residual: the guard is pool-scoped only [U] |

## 1. The old problem, exactly

Signature (one record, 2026-11-24 00:49:26, `journal/amdgpu-userptr-fault-diagnosis-2026-11-24.md:14-22`):
`[mmhub0] no-retry page fault (src_id:0 ring:24 vmid:8)`, `Faulty UTCL2 client ID: XDMA (0x0)`,
`PERMISSION_FAULTS: 0x3`, `WALKER_ERROR: 0x0`, `MAPPING_ERROR: 0x0`, `RW: 0x0` (read),
`IH client 0x12 (VMC)`, host VA `0x7f...`; ROCr then prints `Page not present or supervisor privilege` and the
engine exits -6.

What the address is (measured, not inferred):

| fact | value | source |
|---|---|---|
| 11 fault VAs inside 147,456 B (144 KiB) | `0x7f422bd93000` .. `0x7f422bdb7000` | 11-24 journal :40-48 |
| containing VMA | `7f3d64800000-7f4564800000 rw-p`, anonymous, **32.0 GiB** | 11-24 journal :50-56 |
| that VMA in 67 of 67 pre-fault snapshots, same range/backing | pool alive, page present | 11-24 journal :57 |
| engine's own pool | `pool_bytes=34359738368` | 11-24 journal :58 |
| process swap | `Swap: 0` | 11-24 journal :59 |
| capture #8 (11-30 19:13) | VA `0x7f524e9fb000`, pool VMA, **17.78 GiB** in; Rss=Locked=AnonHugePages=33554432 kB, Swap 0, 240/240 snapshots | `bench/fault-va/out/seam-gpu-fault-diagnosis-2026-11-30.md` section 7.1 |

So the page was present, locked, resident, and the GPU's translation of it was revoked: the GPU was reading
**host pool memory** through a mapping the engine never owns. The pool is one anonymous 32 GiB `mmap`
(`ram_pool.cpp` Pool::create, mlock), and the pool subtree contains **zero** `cudaHostRegister` [D,
seam-gpu-fault-diagnosis section 7.3].

Root cause (11-30, section 8.1, confirmed by the oracle review section 9.1): an expert blob resolved from the
managed pool was handed straight to a copy engine -
`a_from` -> `src.resident_blob()` (pool answers `pinned()==true`, adapter hpp:144) -> `a_in_one` ->
`cudaMemcpyAsync(..., cudaMemcpyHostToDevice, stream)`; and the batched twin `copy_blobs` ->
`dma_batch.hpp:65`. A copy queued from an unregistered range rides the runtime's **transient** userptr mapping;
when a second queued transfer still holds a translation into that range while the mapping is torn down, the GPU
takes an mmhub0 PERMISSION fault at a host VA the CPU still holds. `STRATA_REFILL_STAGE_ALL` never reached those
sites.

The fix chain:

| commit | what | where |
|---|---|---|
| 2c0491368c + 5f0ddfcd30 | staging guards compiled on gfx906 (`STRATA_USE_HIP || STRATA_HIP_GFX906`), fills stage through the pinned ring | 11-28, `memory-fault-cause-analysis-2026-11-28.md` section 2 |
| ed6d7a1f2b | `ptr_guard_in_pool()` - always-on pool-range query, no env gate | branch `fixer/pool-zap-vs-copy-20261130` |
| 0255536904 | `dma_from_host`: `stage = stage_all \|\| ptr_guard_in_pool(host_src)` | same |
| aefd8ccf68 + 7f68dd9db7 | adaptive tier: pool sources never enter the batch and route through the ring at both sites | same |

All four are ancestors of the helper-ipc lineage HEAD (321023f602) - i.e. of tonight's A0..A6 arm binary [D].

## 2. Tonight's fault vs that signature

| field | 2026-11-24 band [M] | 2026-12-03 03:44 [M, parent dmesg] |
|---|---|---|
| hub / ring / vmid | `[mmhub0]` ring:24 vmid:8 | same |
| UTCL2 client | `XDMA (0x0)` | `XDMA (0x0)` |
| IH client | `0x12 (VMC)` | `0x12 (VMC)` |
| PERMISSION_FAULTS / RW | `0x3` / read | `0x3` / read |
| address | host VA `0x7f42...`, 11 VAs in 144 KiB | host VA `0x7f1339be7000`/`be8000`..`bef000`, 9 pages in 36 KiB |
| process | `strata` only | `strata` pid 474397 only |
| containment | inside the 32 GiB pool VMA, 67/67 | **not measured** |
| engine | fork `4b8251e9` (event #1, 11-23 22:32:16) | fork `4b8251e9` - the same binary |

**Verdict: match on class, containment unmeasured.** Two things make this more than a look-alike:
1. The kernel signature is field-for-field the same, and it is a signature that never mixes classes on this box
   (11-24 journal:23-27: by client 40 XDMA vs 74 TCP, never mixed).
2. The faulting engine is **the very binary** that produced band event #1 on 2026-11-23 22:32:16
   (11-24 journal:34, "fork `4b8251e9`"). It is not a lookalike on a fixed binary; it is the pre-fix binary.

What is *not* established: whether `0x7f1339bef000` is inside this boot's pool VMA. The window's per-boot
sampler (`logs/sampler-TEST-FSCLAMP.console`, `samples/TEST-FSCLAMP.jsonl`) records GPU telemetry only; the
passive maps probe (`bench/fault-va/fault_maps_probe_passive.py`) was not armed for this boot, so there is no
`capture-*.md` for it. The address shape (a burst of adjacent 4 KiB pages inside one host buffer) and the
0x7f.. band are consistent with the pool, but "consistent" is all it is [U].

## 3. Mechanism: why THIS binary copies pool memory in decode, and what the helper pair changes

### 3.1 The binary is pre-fix at every seam that matters [D]

Checked in the engine's own tree (fork tip `564e1dbbea`, 2026-11-21 23:38, the 0.1.57 engine that built 4b8251e9):

| seam | old tree (564e1dbbea) | current arm tree (321023f602) |
|---|---|---|
| adaptive tier copy-in (blocking tier, the one this tuple runs) | `b = srcp->blob_stable(...)` (pool lease) generate.cpp:16556 -> `adapt_copy_h2d` :16576 -> `cudaMemcpyAsync` :492, **no pool test** | `adapt_copy_h2d_pool_safe` generate.cpp:503, pool sources staged |
| adaptive tier batched copy | `copy_blobs` at :16610 / :25207, pool source enters the batch | excluded when `ptr_guard_in_pool(b)` :16583 / :25444 |
| async tier copy-in | `a_from` :16829 -> `a_in_one` :16844 raw copy | `ptr_guard_in_pool(b)` :16871 |
| R4 hit-admit fill | `ExpertCache::fill_slot` :784 -> raw `cudaMemcpyAsync` :797 (blocking :848, queued :892) | routes through `dma_from_host`, `stage = stage_all \|\| ptr_guard_in_pool` expert_cache.cpp:989 |
| pool-range query | absent (`ptr_guard_in_pool` count 0) | `src/core/ptr_guard.cpp` |

`adapt_copy_h2d` is the plain copy here because `STRATA_USE_HIP` is not defined on this box (only
`STRATA_HIP_GFX906`), so the kernel branch of #884 compiles out (generate.cpp:476-496) - exactly the same
guard-shape defect the 11-28 record fixed in expert_cache.cpp.

The tuple does exercise that seam: the decode timing line prints `32.0 swaps/window` for the second small request
(`TEST-FSCLAMP-engine.log`, line 110), i.e. the blocking adaptive tier is swapping, and each swap's copy-in is a
pool->GPU DMA read.

### 3.2 The helper pair does change the swap set - at the code level [D], causality [U]

The adaptive tier's candidate list excludes pairs the helper holds:

    if (r[e] < 0) { if (u[e] >= 2.0f && !helper_holds(l, e)) cand.emplace_back(u[e], e); }

`generate.cpp:16772` (async tier) and `:16410`, `:25077`; `helper_holds` at `:10346-10353` reads
`RemoteExperts::holds()` over the helper proxies. `disjoint_adapt_enabled()` is **ON whenever a helper proxy is
registered** (`expert_helper_candidates.cpp:189-192`, env unset) - and a proxy is registered here
(`expert-helper proxy: 3599 experts`).

The two boots differ exactly in that input:

| | TEST-FSCLAMP (faulted) | TEST-REPLICA (passed) |
|---|---|---|
| engine | 4b8251e9 | 4b8251e9 |
| helper | **2204741d** (live prod / v0211 helper) | **9d16742d** (era helper) |
| helper fill | **3599 slots, 6.70 GiB** (`fill stopped: budget`) | **3913 slots, 7.32 GiB** |
| free VRAM at hello | 7557 MiB of 7842 | 7557 MiB of 7842 |
| swaps/window (small req) | 32.0 | not printed for the same request |
| offload share (small req) | 11.7% / 11.7% | (only the big leg: 12.5% / 12.2%) |
| outcome | died in decode, 4 window captures in | 790 tokens, engine alive |

314 fewer helper-held pairs means 314 more pairs are eligible swap-in candidates, so more
`srcp->blob_stable()` pool pointers reach `adapt_copy_h2d` per decode window - i.e. **more draws from the
faulting seam**. That is the most likely link between the helper pair and tonight's fault.

Marked [U] because it is not proved: the offload counter (a different quantity - entries served by the other
card) reads *lower* on the faulted boot (11.7% vs 12.5%), and a transient-mapping race need not fire on every
leg. A single passing replica leg does not clear a race.

Other co-candidates in the same binary, all the same class: the R4 hit-admit fill (`expert_cache.cpp:784/797`,
taken whenever a routed expert is admitted to a VRAM cache slot in decode - the path the 11-28 record named as
the outstanding caveat), and the prompt stager refills (`fill_slot_queued*`).

### 3.3 What the engine was doing when it died [M]

`tr -d '\0' < logs/TEST-FSCLAMP-engine.log`, last lines: the 119,914-token prompt had finished (chunk 9, 353.7 s
GPU timeline); then four graph captures - `capturing the 3-token window (325 MiB of VRAM free)`,
`(572 MiB)`, `capturing the 2-token window (325 MiB)`, `(572 MiB)` - each `upload no error, sync no error`;
then `Memory access fault by GPU node-2 ... on address 0x7f1339bef000`, then the respawn's boot lines.

The capture lines are **graph captures** (`src/core/verify.cpp:2849` print, `:2996` success print), not DMAs.
The fault therefore landed in the decode/verify phase immediately after the 2-token window graph was captured -
the phase where the adaptive tier's copy-ins and the hit-admit fills run, on a card with 325-572 MiB free.

The boot console also settles a claim in the record: `boot-TEST-FSCLAMP.console:1` reads
`Missing executable: /mnt/srcds/Strata/run/fsclamp-bin/rpcw-cuda/strata-expert-helper` and `:3`
`generation 1: helper exited; restart/refill in 2s`. The pin ships the helper as `strata-expert-helper-patient`
(`run/fsclamp-ref-pin-20261203/SHA256SUMS`: 9d16742d), not under the name the launcher boots, so the boot ran on
the **fallback prod helper 2204741d** (`TEST-FSCLAMP-identity.txt`). TEST-FSCLAMP therefore never tested the pair
it was labelled with; the label "engine 4b8251e9 + era helper" is wrong for this boot.

## 4. Can the current pair reproduce it?

**No unguarded pool->copy seam is left in the tree tonight's arms were built from** (helper-ipc-diet 321023f602,
pinned `run/castagna-ab-pin-20261203-fix1`) [D]:

| seam | guard |
|---|---|
| `ExpertCache::dma_from_host` | `const bool stage = stage_all \|\| ptr_guard_in_pool(host_src);` expert_cache.cpp:989 - always on, no env |
| `ExpertCache::fill_slot` (hit-admit) | routes through `dma_from_host` (:965) |
| adaptive tier copy-in | `adapt_copy_h2d_pool_safe` generate.cpp:503; `a_in_one` pool-only branch :16871 |
| adaptive tier batched | pool source never enters `cp_src`: :16583, :25444 |
| verifier / decode PCIe share | `(pinned && !transient)` expert_source.cpp:5188 - the pool answers transient=true, so the sink gets `nullptr` and `fetch_dma` copies nothing (verify.cpp:3839-3851) |

The pool adapter still answers `pinned()==true` for every pair (it must), so it is the guard, not the adapter,
that keeps pool bytes off the copy engine. The guard's range is published once at store open and read
lock-free, so it is cheap and always armed.

Residual risk, stated plainly [U]: the guard is **pool-scoped**. A non-pool host range that the engine hands to a
copy without pinning would not be caught (the 11-30 record's section 8.4 says the same: the fix removes the pool
pointer, it does not prove the fault cannot recur). Tonight's 14 clean legs on the current binary are the
measurement that it does not, in this tuple.

## 5. What would close the open half

One boot of the *old* pair with `bench/fault-va/fault_maps_probe_passive.py --start` armed (it costs nothing,
reacts to the fault line and keeps a 60-snapshot ring). If `0x7f1339be*` falls inside the 32 GiB anonymous VMA
in all pre-fault snapshots, the class match is complete and the mechanism in section 3.2 is confirmed by
measurement. If it falls in no sampled VMA, the class is a different one (an overrun) and this report's section 3
must be re-read.

## Sources

`journal/amdgpu-userptr-fault-diagnosis-2026-11-24.md`; `bench/fault-va/out/device-va-investigation.md`;
`bench/fault-va/out/memory-fault-cause-analysis-2026-11-28.md`;
`bench/fault-va/out/seam-gpu-fault-diagnosis-2026-11-30.md` (sections 7-9);
`bench/fault-va/out/fault-maps-passive-20261130/README.md` and `capture-20261130-191308.md`;
`bench/fault-va/out/castagna-ab-window-2026-12-03/` (`window-record-2026-12-03.md`,
`diagnosis-prefill-gemm-2026-12-03.md`, `logs/TEST-FSCLAMP-*`, `logs/TEST-REPLICA-*`);
`run/fsclamp-ref-pin-20261203/{README.md,SHA256SUMS}`; `run/castagna-ab-pin-20261203/SHA256SUMS`;
trees `564e1dbbea` (fork 0.1.57, the faulting engine) and `321023f602` (helper-ipc-diet, tonight's arms).
