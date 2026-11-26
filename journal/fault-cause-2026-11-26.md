# The XDMA fault: caught in the act, and it lands in the engine's own RAM pool

2026-11-26. Read-only source work plus one diagnostic boot. This file records what was MEASURED; the
mechanism is still open and is labelled as such.

## Why this run existed

Every earlier attempt measured the fault from its consequences (a boot died; a leg had no judge line).
The fault prints one host address and no owner:

```
Memory access fault by GPU node-2 (Agent handle: 0x1c9af9b0) on address 0x7f5adf5e4000.
Reason: Page not present or supervisor privilege.
```

The build is `gfx906:sramecc+:xnack-`. **With xnack disabled a GPU page-not-present fault cannot be
retried**, so the page must be resident at the moment the GPU touches it. The deciding question was
therefore *which mapping the address belongs to*, which nothing in the engine log answers.

## The run

`bench/fault-va/fault_catch.sh 6`: one boot, **six seed-varied cold 58k reads** (seeds 1730-1735,
built through `build_paired_prompt(seed=...)`), under the window's production memory path, with
`fault_maps_probe.py` sampling `/proc/<engine>/maps` continuously (401 samples).

One boot rather than six because the fault is a per-READ event (3 in 16 cold reads measured earlier);
repeating one prompt would not work, since a repeat is served warm and warm reads have never faulted.
The diagnostic ran under the window's **warmup** key (no claim value), stashing and restoring that
key's records/evidence, and kept its own log.

## What it found

| fact | value |
|---|---|
| faulted leg | **read 4 of 6** (seed 1733), after three clean cold reads in the same boot |
| GPU node / address | **node 2**, `0x7f54481e3000` |
| containing mapping | `0x7f50b4e00000-0x7f58b4e00000`, perms `rw-p`, path **[anonymous]** |
| its size | **32,768.0 MiB** |
| the engine's own declaration | `STRATA_RAM_BUDGET_MIB=36864 … pool_bytes=34359738368` → **32,768 MiB** |
| offset of the fault inside it | `0x3933e3000` ≈ **14.3 GiB** |
| process at the last sample | `VmRSS 37,748,556 kB`, `VmHWM 37,819,368 kB`, **`VmSwap 0 kB`** |

**So the address the GPU faulted on is inside the engine's 32 GiB RAM pool, and the process had it
resident with nothing swapped out.** The page was present to the CPU and not present to the GPU.

## What this rules out

* **Not the mmap'd expert pack.** The address is not in a file-backed mapping; the expert tier would
  show a pathname ending `experts.bin`.
* **Not the heap.** `[heap]` is `0x54fa000-0x3ece7000` (919.9 MiB) — a different range entirely.
* **Not swap.** `VmSwap = 0` at the last sample, so "page not present" is not "page swapped out".
* **Not a device arena.** It is `rw-p` anonymous host memory, not `/dev/kfd` or `/dev/dri`.

The staging ring is also anonymous, and three other anonymous regions of 174-207 MiB are in the map —
but the faulting address is not in them. The mapping it IS in is exactly the pool's declared size,
which is what makes this identifiable rather than suggestive.

## What it does not say

It does not yet say *why* the GPU's view of a resident pool page is invalid. Candidates, all
unconfirmed: the registration path for pool memory (a userptr/host-lock registration that can be
invalidated, versus a GTT/VRAM allocation that cannot); page migration under khugepaged or compaction
invalidating a GPU PTE; or a pool region the engine hands to the GPU before it is committed.
`HSA_USERPTR_FOR_PAGED_MEM=0` was ON in this boot (verified from `/proc/<pid>/environ`), so the
simple paged-userptr explanation is already excluded.

The next step is to read the pool's GPU registration path and then test it with one env lever,
counting faults per cold READ rather than per boot.

## Method notes

* The probe reads each leg's fault state from the boot's own log, and this run used a fresh key, so
  no earlier boot's fault could be inherited.
* `fault_catch.sh`'s own counter was broken for this run (`grep -ac … || echo 0` emits "0\n0", which
  breaks the integer test), so the script continued instead of stopping; the probe caught the fault
  and classified it. Fixed after the run, with the reason recorded at the function.
* 4 of the 6 planned reads ran: the fault ended the boot.
