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

## Second catch: the same read, the same region, and the pool is fully backed (2026-11-26 15:10)

The probe was re-run with the log preserved (`fault_catch.sh` fixed to copy it before restoring). It
faulted again, and the artefacts settle three things:

| fact | run 1 (14:41) | run 2 (15:15) |
|---|---|---|
| faulted leg | read 4 of 6 (seed 1733) | **read 4 of 6 (seed 1733)** |
| GPU node / address | node 2, `0x7f54481e3000` | node 2, `0x7ee5c43ec000` |
| containing mapping | 32,768.0 MiB anonymous rw-p | **the same, 32,768.0 MiB anonymous rw-p** |
| offset inside it | 14.3 GiB | 21.7 GiB |
| pool VMA state at fault | not sampled | **Rss 32.00 GiB, Locked 33,554,432 kB, AnonHugePages 30.58 GiB** |
| process | VmRSS 37.7 GiB, VmSwap 0 | VmRSS 37.7 GiB, VmSwap 0 |

### What this adds

1. **The page is backed and locked.** The pool VMA is fully resident, fully `mlock`ed, and 95 % of it is
   2 MiB huge pages (`/sys/.../enabled` is `[always]`, defrag `defer`). So "page not present" cannot be
   "the kernel took the page": the host view is complete and unevictable.
2. **THP is not necessary for the fault.** Arm B's pool is explicitly `MADV_NOHUGEPAGE` (logged every
   boot: `RAM pool: 32768.0 MiB ... transparent huge pages off`) and B has faulted 7 times. So the THP
   angle cannot be the whole story, and the earlier retraction's per-VMA evidence (`nh`, `anonhuge_kb=0`)
   describes the port config, not this one — the two arms are in different THP states and both fault.
3. **It reproduces on the same leg.** Two independent boots faulted on **read 4 of 6**, the same seed,
   at the same kind of address: deep inside the pool (14.3 GiB, then 21.7 GiB). That is not the ~19 %
   per-read rate — it is deterministic, which pointed at the *content* (the experts that seed routes to)
   or at a threshold crossed by cumulative reads, not at a random race. **Both of those readings were
   then refuted by the seed-order run below (15:32): the fault is positional/cumulative, not content.**

### The mechanism this points to

Host side is sound (resident, locked, contiguous). Therefore the GPU's mapping for that address is what
is missing or stale. The engine's own code says this state exists: `register_after_fill` **stops at the
first driver refusal** and the remainder is documented as *"resident with no alias, the UMA degrade"*
(`src/core/expert_source.cpp`, `register_whole`). With `xnack-` the GPU cannot take a page fault and
retry, so any kernel handed an address in the unaliased remainder dies exactly as observed.

The one thing not yet established is whether the faulting address is inside a registered range. The
engine prints registration outcomes (`strata pin: register-last: ...`, `registered what stayed behind`)
— **neither line appears in any W8 boot log**, including the two that faulted, so on this configuration
the whole-arena registration path is not armed at all. What registers the pool for the GPU here is not
visible in the log, which is the gap the next experiment targets.

### Next experiment (cheap, no build)

`fault_catch.sh 6 16 1740` — the same six reads with a **different seed order**, so read 4 is no longer
seed 1733. If the fault moves with the seed, the trigger is the expert set that prompt routes to (a
content/alias-coverage problem). If it stays on read 4, the trigger is positional or cumulative (a
threshold in the pool's registration or residency). Either answer halves the search.

## The registration path: the pool store has none (source, 15:23)

The faulting 32 GiB mapping is the **RAM pool store** — its declared `pool_bytes=34359738368` is exactly
the mapping's size. Reading that code (`pool_expert_store.cpp`, 303 lines, and
`pool_expert_source_adapter.cpp`, 584 lines, at commit `db5bc3ab10`) produces a deliberate negative:

* `grep` for `cudaHostRegister|hipHostRegister|HostGetDevicePointer|hsa_amd|userptr|device_alias|alias`
  over the store and its adapter returns **nothing**. The pool store is pure host memory with no GPU
  registration of any kind.
* The only GPU registration in the lineage is the *arena* path (`expert_source.cpp:4107/4151/7172/7211`,
  `pinned.cu`), and its outcome lines (`strata pin: register-last: ...`) appear in **no W8 boot log** —
  so on this configuration that path is not armed.

**So a GPU page fault inside the pool store cannot be a registration gap: there is no registration to
have a gap.** The GPU is not supposed to dereference pool addresses at all — the pool is a host-side
blob cache that bytes are copied *from*. A fault at an address inside it therefore means a pointer into
host memory reached a kernel where a device pointer was expected: either a host base was used to compute
a device address, or a stale host pointer was passed through the PCIe alias path.

**Superseded 2026-11-26, 16:50 — see *Guarded-window result* at the end of this file.** The guarded
engine was armed and printed only its two expected host-handoff seams, and **no guarded host `ptr`
matches the fault address**. So "a host pointer escaped through a guarded seam" is not supported; on
gfx906/HIP an address numerically inside the pool range can be a *device* address. The paragraph
above is kept as written.

With `xnack-` such an address can neither be faulted in nor retried, so the failure is immediate and
final — which is exactly the observed signature.

Status: **mechanism hypothesis, unconfirmed.** It is consistent with every measurement (resident,
locked, unaliased host memory; fault deep inside it; deterministic on the same leg) and with the code,
but no instrument has yet named the pointer's origin. The remaining step is an engine build that
prints, at submission, any device pointer that falls inside the pool's host range — that catches the
bug in the act instead of inferring it.

**Status updated 2026-11-26, 16:50:** that build now exists and has run, and its verdict is
**negative** — the host-pointer reading above is superseded. The instrumented result, the addresses
and what it leaves open are in *Guarded-window result* at the end of this file.

## Seed-order experiment: the trigger is positional, not the corpus (15:32)

Three catch runs, each one boot firing seed-varied cold 58k reads:

| run | seeds | reads completed before the fault | fault |
|---|---|---|---|
| 1 (14:41) | 1730-1735 | 3 | read 4 (seed 1733), inside the 32 GiB pool |
| 2 (15:15) | 1730-1735 | 3 | read 4 (seed 1733), inside the 32 GiB pool |
| 3 (15:32) | **1740-1745** | 2 | **read 3 (seed 1742)**, inside the 32 GiB pool |

Runs 1 and 2 shared a seed order, so "read 4, seed 1733" looked deterministic. Run 3 changes the
seeds and the fault **moves earlier** (read 3), which rules out both simple stories:

* **not the corpus** — the fault does not follow seed 1733 to its new position;
* **not a fixed read index** — it happened at read 3, not read 4.

What is left is a **positional/cumulative trigger**: the fault lands on a cold read once a couple have
succeeded (2-3 reads, ~12-17 minutes of serving), always inside the same 32 GiB host mapping.
**Qualified 2026-11-26, 16:50:** the guarded run faulted on **read 1 of 4**, so this is a tendency,
not a law — see *Guarded-window result* below. That is
consistent with a resource that fills or a state that changes as reads accumulate, not with a property
of one prompt.

Addresses across the three faults: `0x7f54481e3000`, `0x7ee5c43ec000`, `0x7f4ca2dc0000` — three
different host addresses, all inside a 32,768.0 MiB anonymous rw-p mapping, at 14.3 GiB, 21.7 GiB and
~21.5 GiB into it respectively.

**Consequence for the next step:** since the fault is positional, the instrument must catch the
*pointer* at submission, not try to correlate with prompt content. That is an engine change: an
env-gated guard that flags any device pointer falling inside the pool's host range.

## Incident 2026-11-26 16:11: a guard proved by booting (factual record)

A lane under a "no boots" instruction booted the live tree at **16:11:31** while proving a guard.

| fact | value |
|---|---|
| what ran | `bench/fault-va/fault_catch.sh` with defaults |
| what it booted under | the window key **`W8-A-pp-r0`**, on port **:8009** |
| why its guard allowed it | that runner's window-key check refused only when `boots/$KEY.json` / `.evidence.json` **existed**; both had been moved to quarantine earlier the same afternoon, so the key looked unused — but it still belonged to a measurement window, whose records directory still held the window's warmup record |
| how it ended | killed during read 1 of 6 at **16:14:37**; `port_ab_stop.sh` reported `TERM supervisor` then `QUIET`; no `:8009` listener, no `pair_supervisor`, no `rpcw-hip` engine left; VRAM back to ~469 MiB |
| what caught it | the runner's new fail-closed verification, added earlier the same hour: `boots.json absent-before-PRESENT-after`, exit **4**. The diagnostic's `boots/W8-A-pp-r0.json` was moved to `bench/fault-va/out/stash/W8-A-pp-r0-20261126-161131/contamination-diagnostic-boot.json`, and the tree then re-verified every artefact `SAME` or `absent-before-absent-after` |
| what was not lost | no measurement: the window's claim artefacts (`W8-A-pp-r1`, `W8-A-pp-r2`, `W8-B-pp-r1`, `W8-B-pp-r2`) were untouched and no claim record changed |
| the fix | the window-key guard now refuses by **key identity** — a key in a declared window's schedule is refused whether or not its artefacts currently exist, derived from the contract rather than a hardcoded list — with `--allow-window-key` as the explicit override |

**The lesson:** a guard whose condition is "is this artefact present" protects only the artefacts it can
see; a guard must key on what the thing *is*. A lane told not to boot must not boot to prove a guard —
fixtures exist for that.

## Guarded-window result: armed, and no guarded host pointer matches the fault (2026-11-26 16:50, diagnostic — not a measurement)

One diagnostic boot of the guarded engine: worktree `helper-ipc-diet`, commit **`a88212a72a`**,
`STRATA_PTR_GUARD=1`, `STRATA_PTR_GUARD_ABORT` unset (verified absent from the engine's own
`/proc/<pid>/environ`), arm A, the W8 tuple, every path under `bench/fault-va/out/diag/`. It fired
four seed-varied cold 58k reads and **faulted on read 1**:

| fact | value |
|---|---|
| fault | `Memory access fault by GPU node-2 (Agent handle: 0x89f94f0) on address 0x7f9b499f6000.` / `Reason: Page not present or supervisor privilege.` |
| guard output | **10 lines, all from the two expected host-handoff seams**: `pool_store:acquire` ×5 and `pool_adapter:blob_stable` ×5 |
| pool range as printed | `pool_base 0x7f9880e00000`, `pool_bytes 34359738368` (32 GiB) → **`0x7f9880e00000`-`0x7fa080e00000`** |
| fault address against it | **inside**, at offset `0x2c8bf6000` = **11.1 GiB** |
| any guard line whose `ptr` equals the fault address | **none** |
| `guard_verdict.py` | **NEGATIVE, exit 4** |

**What that means, stated plainly.**

* **The guard was armed**, and proven armed: the runner read `STRATA_PTR_GUARD=1` from the engine's own
  environ. This is not an unarmed run.
* **No host pointer was handed to a kernel through a guarded seam whose value matches the fault.** The
  earlier reading in this file — the GPU dereferencing pool-owned host memory handed over by the engine —
  is therefore **not supported by the instrumented run** and is marked superseded above.
* On gfx906/HIP with unified addressing, device virtual addresses occupy the same numeric space as host
  addresses, so an address numerically inside the pool's range can be a **device** address. The live
  hypothesis is a **stale or unmapped device mapping** (or a userptr problem), not an escaped host pointer.
* **Timing:** the fault hit on **read 1 of 4**, whereas the three unguarded catch runs hit reads 4, 4 and
  3. Read 1 can fault, so "positional within a boot" is a tendency and not a law.

**Still open, and an investigation is running:** which subsystem allocates device virtual addresses that
can collide with that range, and whether any free or unmap takes one away while it is still referenced.
The instrument has narrowed the question; it has not answered it. The fault is **not** explained.
