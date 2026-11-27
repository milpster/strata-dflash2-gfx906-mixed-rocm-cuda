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

**Superseded 2026-11-26, 16:50 — and un-superseded the same evening, see below.** The guarded engine
was armed and printed only its two expected host-handoff seams, with **no printed host `ptr` matching
the fault address**; that was read as "the host-pointer reading is unsupported". Both halves of that
reading are now corrected: the ten lines are the instrument's **cap** (4 + 4 + 2 notices, so a hit
beyond the fourth at either seam is invisible), and `bench/fault-va/out/maps/W8-A-pp-r2/last.maps`
shows device VRAM as *named* `rw-s` mappings — the largest 9.2 GiB `/dev/dri/renderD129` and 8.3 GiB
`renderD130` — beside the `32,768.0 MiB rw-p` anonymous pool, so a device address does not lie inside
this VMA. **The paragraph above is the live hypothesis again.** See *Guarded-window result* at the end
of this file.

With `xnack-` such an address can neither be faulted in nor retried, so the failure is immediate and
final — which is exactly the observed signature.

Status: **mechanism hypothesis, unconfirmed.** It is consistent with every measurement (resident,
locked, unaliased host memory; fault deep inside it; deterministic on the same leg) and with the code,
but no instrument has yet named the pointer's origin. The remaining step is an engine build that
prints, at submission, any device pointer that falls inside the pool's host range — that catches the
bug in the act instead of inferring it.

**Status updated 2026-11-26, 16:50:** that build now exists and has run, and its scripted verdict
was **negative** — which was briefly read as superseding the host-pointer reading above.

**Reversed the same evening:** the verdict proves nothing of the kind. The guard prints at most four
hits per expected seam, and this run printed exactly four at each, so any later hit is invisible; the
maps evidence below also rules the device-VA reading out. **The host-pointer hypothesis stands.** See
*Guarded-window result* at the end of this file.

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

## Guarded-window result: armed, but the guard capped its output — verdict INCONCLUSIVE (2026-11-26 16:50, diagnostic — not a measurement; corrected the same evening)

One diagnostic boot of the guarded engine: worktree `helper-ipc-diet`, commit **`a88212a72a`**,
`STRATA_PTR_GUARD=1`, `STRATA_PTR_GUARD_ABORT` unset (verified absent from the engine's own
`/proc/<pid>/environ`), arm A, the W8 tuple, every path under `bench/fault-va/out/diag/`. It fired
four seed-varied cold 58k reads and **faulted on read 1**:

| fact | value |
|---|---|
| fault | `Memory access fault by GPU node-2 (Agent handle: 0x89f94f0) on address 0x7f9b499f6000.` / `Reason: Page not present or supervisor privilege.` |
| guard output | **10 lines**: 4 `pool_store:acquire` + 4 `pool_adapter:blob_stable` + 2 cap notices (`capped at 4 lines … further hits are counted, not printed`), at printed offsets **2.6 / 4.8 / 6.8 / 8.9 MB** |
| pool range as printed | `pool_base 0x7f9880e00000`, `pool_bytes 34359738368` (32 GiB) → **`0x7f9880e00000`-`0x7fa080e00000`** |
| fault address against it | **inside**, at offset `0x2c8bf6000` = **11.1 GiB** |
| any guard line whose `ptr` equals the fault address | **none printed** — and absence cannot be concluded, because every hit past the fourth at a seam is counted, not printed |
| `guard_verdict.py` | **NEGATIVE, exit 4** → now read as **INCONCLUSIVE — instrument cap** |

**What that means, stated plainly.**

* **The guard was armed**, and proven armed: the runner read `STRATA_PTR_GUARD=1` from the engine's own
  environ. This is not an unarmed run.
* **The ten lines are a cap, not the whole account.** `include/strata/core/ptr_guard.hpp:39` sets
  `kExpectedPerWhere = 4`, and `ptr_guard.cpp:101-127` prints only the **first four hits per expected
  seam**, then a "further hits are counted, not printed" notice. This run printed exactly four at each
  seam, the last at 8.9 MB, while the fault sits at 11.1 GiB. Any hit at either seam past the fourth is
  invisible, so the run **neither confirms nor refutes** an escaped pool host pointer. The scripted
  verdict is therefore **INCONCLUSIVE — instrument cap**, not NEGATIVE.

  **Label superseded the same evening (window 4):** `guard_verdict.py` tests exact equality, which a
  copy source that faults mid-blob can never match, so its printed label carries no weight; its
  "device-VA collision / no host pointer escaped" wording is wrong for the maps reason above. The tool
  is being corrected. See *Window 4* at the end of this file.
* **An address inside the `rw-p` pool VMA is host memory.** `bench/fault-va/out/maps/W8-A-pp-r2/last.maps`
  shows device VRAM as *named* mappings in the same address space - the largest `rw-s` mappings are
  9.2 GiB to `/dev/dri/renderD129` and 8.3 GiB to `renderD130`, with `---p` reservations - beside the
  `32,768.0 MiB rw-p` anonymous pool. A device VA therefore does not lie inside that anonymous VMA, and
  the earlier host-pointer reading in this file stands.
* **Timing:** the fault hit on **read 1 of 4**, whereas the three unguarded catch runs hit reads 4, 4 and
  3. Read 1 can fault, so "positional within a boot" is a tendency and not a law.

**What is being changed, and why.** The per-seam cap is being removed so that no hit is invisible, and a
second guard is being added at the **pool lease → queued expert-cache fill** boundary
(`src/program/generate.cpp:20660-20719`, with its peer/remote siblings). An independent investigation
ranked that family first because it is the only one that touches freshly acquired blobs, and because
the fault offset grows with each cold read - 11.1 → 14.3 → 21.7 GiB across runs.

**Planned discriminating test:** boot with `STRATA_RAM_BUDGET_MIB=8192` and check whether the fault
address tracks the new `pool_base`. If it does, the pool host pointer is confirmed.

**Still open.** The cause is **not** found and the fault is **not** explained: which code path presents a
pool address, and why the offset grows with each cold read, are still open questions under investigation.

## Window 2 (moved pool): the read was refused, so nothing was tested (2026-11-26 18:34, diagnostic — VOID as a test)

Window 1's verdict was inconclusive because the guard capped its output. The planned discriminator was
to move the pool: boot with `STRATA_RAM_BUDGET_MIB=8192` and see whether the fault address tracks the new
`pool_base`. The harness gained a validated `--set-env` for exactly this.

Measured, from `bench/fault-va/out/diag/logs/run8g-20261126-183445.log`:

| fact | value |
|---|---|
| budget patch | applied: `STRATA_RAM_BUDGET_MIB=8192: outside_owned=4294967296 pool_bytes=4294967296 store open` — a **4 GiB pool** (the 4 GiB `--kv-resident-mib` is subtracted from the 8 GiB budget) |
| guard state | armed and proven from the engine's environ; `STRATA_PTR_GUARD_ABORT` absent; `HSA_USERPTR_FOR_PAGED_MEM=0` present |
| the read | **refused** at 58,395 of 58,400 prompt tokens: `refilling a lent slot failed: No buffer space available`; server returned **HTTP 400**; driver exited **rc 1** |
| guard output in that one read | **114,856 lines / 21 MB**: `pool_store:acquire` 103,466, `pool_adapter:blob_stable` 9,127, `generate:refill.lease_fill` 2,263 |
| kernel fault | **none on this run** |

**Window 2 is void as a test.** The request never completed, and "no fault" on a request that was refused
at 58,395 of 58,400 tokens is evidence about nothing. The budget test needs a pool large enough to serve a
58k prompt; **4 GiB is not**.

**The flood is a design finding.** A count-based cap hides information either way - window 1 lost hits
past the fourth, this one produced ~115k lines in a single read. The instrument is therefore being changed
to **deduplicate by `(where, offset)`** for the two high-frequency adapter seams, while keeping the
structural seams - the six fill boundaries and every `device_alias` return - **lossless**, since those are
the ranked suspect and cost only thousands of lines per read.

**One uncertainty, stated and not concluded.** The capped run faulted on read 1 and this uncapped one did
not, and an instrument that writes ~115k lines can change timing. **Instrumentation effects cannot be
excluded for this window**, so neither the budget change nor the absence of a fault here is read as
evidence about the fault.

## Window 4 (uncapped guard, 32 GiB pool): the fault is in pool memory again, and the refill fill is the leading suspect (2026-11-26 19:14, diagnostic — not a measurement)

Boot: the guard build at worktree commit `99b4c361a6` (binary sha
`58f87c3945381647a126d522838047f812fdb674b4a2ff5e6e33efb8820bd609`), 32 GiB pool
(`pool_bytes=34359738368`), `STRATA_PTR_GUARD=1` read from the engine's own
`/proc/1864348/environ`, `STRATA_PTR_GUARD_ABORT` absent, `HSA_USERPTR_FOR_PAGED_MEM=0` present.
Preserved log: `bench/fault-va/out/diag/logs/ptrguard-W8-A-pp-r0-20261126-191441.engine.log`
(33,652,757 bytes).

| fact | value |
|---|---|
| read 1 (seed 1730) | completed, driver rc 0, no fault, **104,057 guard lines** |
| read 2 (seed 1731) | **kernel fault**: `Memory access fault by GPU node-2 (Agent handle: 0xf5f54f0) on address 0x7f92a8bc9000. Reason: Page not present or supervisor privilege.` |
| pool base as printed | `pool_base=0x7f8fa0e00000` → fault offset `0x307dc9000` = 13,016,797,184 bytes = **12.12 GiB** |
| guard lines, whole boot | **179,124** |
| exact matches between a guard `ptr` and the fault address | **0** |
| seam mix | `pool_store:acquire` 154,127; `generate:refill.lease_fill` 15,434; `pool_adapter:blob_stable` 9,467; `pool_adapter:note_async_read` 96; all other seams (`plan.ptr/ptr2/staging`, every `device_alias`, `pin_blobs.register`, the peer and remote fills) **0** |
| last 10 lines before the fault | **all `generate:refill.lease_fill`**, layer 47, experts 190, 194, 202, 203, 204, 205, 206, 207, 209, 210. The final line: `ptr=0x7f92a8baa000 offset=13016670208 detail=layer=47 expert=210 slot=1943 fill=queued_staged` |
| fault against that pointer | **126,976 bytes above** it |
| nearest other guarded pointers | 94,208 bytes below (`pool_store:acquire`, layer=12 expert=223) and 77,824 bytes above (`pool_store:acquire`, layer=32 expert=346) |

**Established.** The fault is in **host pool memory**, for the fifth time (offsets so far: 14.3, 21.7,
~21.5, 11.1, 12.12 GiB). `HSA_USERPTR_FOR_PAGED_MEM=0` was set in this run and the GPU still faulted on
pool memory, so that setting does not keep the GPU from reading the pool directly.

**Not established.** That the faulting access was the refill copy of that blob. The guard line does not
record the blob length, so containment cannot be shown from this log; the copies are asynchronous, so the
last line before the fault need not be the faulting one; and this is one sample. It is the **leading
suspect**, not the cause.

**Why exact equality cannot decide this:** guarded pointers are blob starts, and a copy that faults
mid-blob is never equal to one. The tool printed `NEGATIVE`; that label, and the "device-VA collision /
no host pointer escaped" wording it carries, are superseded here for that reason and for the maps reason
already recorded above. The tool is being corrected.

**Harness incident (factual).** This run's closing summary was lost to
`diag_boot.sh: line 1379: syntax error near unexpected token '('` because the script was edited on disk
(commit `7873378c58`) while the run was in flight. The engine log had already been preserved and the stop
by pid completed; the box was clean afterwards. **Rule: a script is frozen while a window runs from it.**

**Next steps (one line each).** The guard is being changed to record the copy length, so containment can
be tested. Then a serialization test (`AMD_SERIALIZE_COPY=3`, `AMD_SERIALIZE_KERNEL=3`) to separate a
lifetime race from a deterministic bad access.

## Window 5: four cold reads completed clean (2026-11-26 19:40, diagnostic — not a measurement)

Run log `bench/fault-va/out/diag/logs/run5-20261126-194015.log`; preserved engine log
`bench/fault-va/out/diag/logs/ptrguard-W8-A-pp-r0-20261126-194015.engine.log` (70,942,427 bytes).

| fact | value |
|---|---|
| launch | 19:40:15, with `PREREQ0_WAIVE_NONENGINE=1` |
| preflight | recorded the waiver and its reading: non-engine RSS **8.55 GiB**, `VERDICT: OPEN (WAIVED: nonengine_rss by operator)`; the waiver is the operator directive of 2026-11-23 recorded in `port_ab_prereq0.py` (normal desktop usage is the waived idle baseline). Every other gate passed. **A boot condition of this run, not a measurement change.** |
| engine | guard build at worktree commit `73378c3f36` (binary sha `083942f6b28a5643a2748fe07155e9bec71909b8c0a6b945319b2432dc86fd5f`), 32 GiB pool |
| guard state | `STRATA_PTR_GUARD=1` read from `/proc/3026825/environ`; `STRATA_PTR_GUARD_ABORT` absent; `HSA_USERPTR_FOR_PAGED_MEM=0` present |
| reads | **four cold reads, all completed**, driver rc 0 each, **no kernel fault**: seeds 1730 (19:41:30-19:47:09), 1731 (to 19:54:07), 1732 (to 20:00:18), 1733 (to 20:06:26) |
| closing line | `reads fired: 4; guard lines: 414621; kernel fault lines: 0`; stopped by pid and closed normally |

**No fault means containment was not tested.** The instrument now records the copy length, but there was
no fault to match it against.

**A clean 4-read boot is not evidence of a fix, or that the fault is gone.** This is the first boot in
which a fourth cold 58k read completed. Seeds 1731 and 1733 faulted in earlier runs (window 4 read 2, and
the first two catch boots) and were clean here, so the fault is not tied to those seeds either.

Guarded diagnostic boots, kept **separate from the all-boots table** because the instrument differs — these
are diagnostics, not measurement legs:

| window | log | cold reads | faults | cells |
|---|---|---|---|---|
| 1 | `run-20261126-174712.log` | 1 | 1 | read 1 faulted |
| 2 | `run8g-20261126-183445.log` | 0 | — | **void** (read refused, no test) |
| 3 | `run3-20261126-185044.log` | 1 | 0 | read 1 clean |
| 4 | `run4-20261126-191441.log` | 2 | 1 | read 1 clean, read 2 faulted |
| 5 | `run5-20261126-194015.log` | 4 | 0 | four clean |
| **pooled, queued baseline (window 2 excluded)** | | **8** | **2** | **2 in 8 cold reads — queued-refill diagnostics only; window 6 runs a different refill mode and is **not** pooled here** |

Reads took **5 min 39 s to 6 min 58 s**, longer than the unguarded **210 to 294 s**, consistent with the
roughly 100,000 guard lines each read prints.

## Correction: pool THP collapse is not the mechanism, and `STRATA_POOL_NOHUGEPAGE=1` is not a mitigation (2026-11-26)

An independent review proposed that transparent huge pages collapsing in the pool under a live GPU mapping
is the leading mechanism, and named `STRATA_POOL_NOHUGEPAGE=1` as the immediate mitigation. **Rejected,
on evidence already in the record** — the argument is not restated here, only its sources cited:

* this file, *Second catch* / *What this rules out* (2026-11-26 15:10): arm B's pool is explicitly
  `MADV_NOHUGEPAGE` (logged every boot) and B has faulted seven times;
* `journal/fault-investigation-corrections-2026-11-24.md` §2, row "the pool got huge pages anyway despite
  `MADV_NOHUGEPAGE`" (2026-11-24 22:55) and §3: the 32 GiB pool VMA reads `anonhuge_kb=0` with the `nh`
  flag — two boots faulted with the knob on, with the pool verified free of huge pages.

**Established.** Every fault address lies in host pool memory. The expert refill copy is the only guarded
path that hands the GPU a pool pointer. By the model pack's manifest a layer-47 blob is **2,662,400 bytes**,
so window 4's fault lies inside the last issued refill's source range — an inference from the manifest, not
yet an observation.

**Not established.** The mechanism: what leaves a page of a locked pool unmapped for the GPU. The
candidates remain open and none is picked here.

**Next step: window 6 with the existing switch `STRATA_REFILL_BLOCKING=1`**, which copies through pinned
memory so that no pool pointer reaches the GPU. A pool fault with it on would refute the refill-copy
location; clean reads support it only across many reads (target about **30 cold reads over about 10
boots**).

## Window 6: the blocking refill seam switched, four cold reads completed (2026-11-26 20:51, diagnostic — not a measurement)

`STRATA_REFILL_BLOCKING=1` was set for the causal test: refills copy through pinned memory, so no pool
pointer reaches the GPU. It is one guarded boot per mode, and nothing here is a rate.

Artifacts: `bench/fault-va/out/diag/logs/run6-20261126-205132.log` (71,279,076 bytes),
`bench/fault-va/out/diag/logs/ptrguard-W8-A-pp-r0-20261126-205132.engine.log` (70,463,347 bytes, 0 NUL),
`bench/fault-va/out/diag/verdict6.txt`, and `bench/fault-va/out/diag/records/A-cold{1,2,3,4}-20261126-205132.json`
(per-request byte windows applied to the preserved log before stripping NULs). The window-5 artifacts keep
their own `194015` stamp; no file is shared or overwritten.

| boot condition | value |
|---|---|
| launch / gates | 20:51:32; every gate passed. The preflight snapshot the run log links is `prereq0-20261126-205136.json` (non-engine RSS 8.69 GiB, `VERDICT: OPEN (WAIVED: nonengine_rss by operator)`); the `prereq0-20261126-205132.json` snapshot is the earlier dry run |
| engine | PID **2074583**, sha `083942f6b28a5643a2748fe07155e9bec71909b8c0a6b945319b2432dc86fd5f` — the same binary as window 5 — 32 GiB pool (`STRATA_RAM_BUDGET_MIB=36864`) |
| env proven from `/proc/2074583/environ` | `STRATA_PTR_GUARD=1`, `STRATA_REFILL_BLOCKING=1`, `HSA_USERPTR_FOR_PAGED_MEM=0`; `STRATA_PTR_GUARD_ABORT` absent; `AMD_SERIALIZE_KERNEL`/`AMD_SERIALIZE_COPY` absent; `STRATA_POOL_NOHUGEPAGE` absent |
| teardown | stop by exact pid from 21:16:12, normal close; records written 21:16:27 |

| read | prompt tokens | reuse | wall | read | generated |
|---|---|---|---|---|---|
| 1 (seed 1730) | 58,400 | 0 | 299.717 s | 196.6 tok/s | 8 |
| 2 (seed 1731) | 58,460 | 0 | 363.156 s | 162.0 tok/s | 8 |
| 3 (seed 1732) | 58,334 | 0 | 384.794 s | 152.6 tok/s | 12 |
| 4 (seed 1733) | 58,416 | 0 | 351.544 s | 167.2 tok/s | 8 |

All four driver rc 0 with no kernel fault. `verdict6.txt`: `GUARD VERDICT: NO FAULT (exit 0)`, one engine
start, guard armed with no cap notice and **0 unparsed** lines, 413,065 guard lines. The refill seam
switched: **7,772 `fill=blocking` per request, 31,088 total, and zero `queued_staged`**, against window 5's
31,088 `queued_staged`. The manifest check matched **31,088 fill-boundary lines over 48 layers, 0
mismatches** (`/mnt/srcds/ai/iq3xxs-ud/native_experts.txt`). Same four prompt and returned content hashes as
window 5 — a sameness check on prompt and reply only, **not** logits or long-decode parity: 8-12 actual
tokens per request means **no TG claim**.

Paired timings with their memory, since a wall is not readable without it: walls 299.717 / 363.156 /
384.794 / 351.544 s against window 5's 339.011 / 416.736 / 370.866 / 367.924 s; recorded peak engine RSS
**36,901 vs 37,322 MiB**, min available **8,265 vs 8,694 MiB**, max swap **2,018 vs 3,632 MiB** (W5 vs W6,
peak legs), and per-GPU peaks from `mem.max_vram_mib` essentially unchanged (card2 16,356 both; card3
16,299 vs 16,298; `nvidia0` 7,275 vs 7,301; card4 468 vs 470 MiB).

**What this shows.** The exercised refill seam switched to the blocking path, and this guarded boot
completed four cold reads. It does **not** establish a fault-rate change — the guarded queued baseline stays
**2 faults in 8 cold reads** (below) and is **not** repooled with this mode — and it does not establish the
precise runtime cause. The knob changes scheduling as well as source buffering, so a timing difference
here is not attributable to one of them. THP remains **not necessary** for the fault and is **not excluded**
as a contributor.

**Clock regime (operator-reported, 2026-11-26).** The operator reports having experimentally downclocked the
GPUs into a known-good state, in case clocks were contributing, and that performance may now be worse for
that reason. The exact clock settings and when they were applied relative to the completed windows have
**not** been independently established here. Treat the next runs as a **new clock regime** — this
window's own walls may predate the change, since the timing is not established: clocks stay exactly as they
are, a same-regime control runs first, a clean treatment run is **not** credited as a fix if that control no
longer reproduces the fault, and speed or fault denominators from different regimes are never combined.

**Next evidence, not a conclusion:** a reproducing unguarded control under the same setup, then a
fresh-boot guard-off blocking validation, counting boot-stage faults separately from cold-read faults, on
an operator booking. No promotion follows from this window.

## Validation arms at the downclocked clocks: blocking refills do not prevent the fault (2026-11-26 21:24-23:16, diagnostic — not a measurement)

Two arms, both with the guard **off**, four boots x three cold reads per arm, run at the operator-reported
downclocked clocks. Control: no mitigation. Treatment: `--set-env STRATA_REFILL_BLOCKING=1`. Sources:
`bench/fault-va/out/diag/validation/20261126-212400.{md,json}` and `.../20261126-223000.{md,json}`; run logs
`logs/validate-control-20261126-212400.log`, `logs/validate-treatment-20261126-223000.log`; the eight boot
logs `logs/validate-<stamp>-boot<k>-*.log`; each boot's engine log named by its own `engine log kept at`
line; records `records/A-cold<r>-<boot-stamp>.json` with their `elog_start`/`elog_end` windows.

| | control `20261126-212400` | treatment `20261126-223000` |
|---|---|---|
| launched | 21:28:47 | 22:29:18 |
| overrides | none | `STRATA_REFILL_BLOCKING=1`, proven present in the engine environ at 22:30:21; `AMD_SERIALIZE_KERNEL`/`AMD_SERIALIZE_COPY`/`STRATA_POOL_NOHUGEPAGE` absent |
| engine | `083942f6b28a5643…` (all four boots) | `083942f6…` on boots 1-3. **Boot 4 ran `62ecafad3442e92b…`**, its exe recorded as `(deleted)` — one binary was replaced on disk mid-arm; both faults fell on `083942f6…` |
| cold reads / faults | 11 / **1** = 0.0909, Wilson 95 % [0.0162, 0.3774] | 12 / **2** = 0.1667, Wilson 95 % [0.0470, 0.4480] |
| boots clean / faulted | 3 / 1 (boot 2, read 2) | 2 / 2 (boots 1 and 2, both **read 3**) |
| fault address | `0x7f95ecfe9000` | `0x7f9ed7bd2000`, `0x7f9f1d5f9000` |
| status | complete, 0 failed boots | complete, 0 failed boots |

| boot | control tps / max RSS / min avail / max swap | treatment tps / max RSS / min avail / max swap |
|---|---|---|
| 1 | 204.9 / 36,802 / 11,946 / 2,785 | 218.4 / 37,326 / 11,281 / 2,782 |
| 2 | 236.1 / 36,737 / 11,945 / 2,784 | 219.1 / 36,905 / 11,696 / 2,781 |
| 3 | 204.4 / 36,818 / 11,915 / 2,783 | 200.6 / 36,843 / **10,511** / 2,779 |
| 4 | 205.6 / **36,923** / **11,550** / 2,782 | 205.4 / 36,925 / 11,508 / 2,776 |

Pooled: control mean 212.7 tok/s, min avail 11,550 MiB, max swap 2,785 MiB, max RSS 36,923 MiB; treatment
210.9 tok/s, min avail 10,511 MiB, max swap 2,782 MiB, max RSS 37,326 MiB. Per-card VRAM peaks are in both
jsons (card2 16,352-16,368; card3 16,274-16,294; card4 390; `nvidia0` 7,301 MiB).

**The falsification, stated precisely.** With blocking refills every refill copies through pinned staging and
**no pool pointer reaches the GPU on that path** — and the fault still occurred, twice, on the unchanged
binary. So the pool-refill copy is **not a necessary cause** of the fault. It does not follow that another
path is now known to cause it, and the two arms' intervals overlap widely, so this is **not** a
demonstration that blocking is worse. Window 6's clean guarded boot is explained by chance — 0.82⁴ ≈ 45 % at
the 0.18 per-read rate this file's intervals use — not by a fix.

**No measurable read cost.** Pooled means 212.7 and 210.9 tok/s, with per-read walls overlapping (control
243.8-327.9 s, treatment 243.0-327.6 s) and the memory figures above beside them, as the operator rule
requires. Neither equality nor a difference is claimed beyond noise.

**The shared signature, as a temporal association only.** In the control's faulting boot and in both
treatment faulting boots the fault line follows, within 1-9 lines, the tail of the **preceding read's**
conversation-cache block: a `disk park streamed … conv-N.sess` line, `parked to disk only (… snapshot
1397/1398 MiB over the 512 MiB RAM ceiling …)`, then the three `checkpoint at … is target-only` lines. The
parked session tracks the read completed before the fault — `conv-1.sess` in the control (read 1 done, read
2 faults), `conv-2.sess` in the treatment (read 2 done, read 3 faults). Window 4 is **not** part of this
adjacency: its fault sits 75,071 lines after its last `parked to disk only`. Three boots, one sequence, no
causal claim.

**What cannot be decided yet.** Both arms ran with the guard off, so neither boot printed a `pool_base`;
the three fault addresses cannot yet be classified as pool memory, a device mapping, or an unrelated host
mapping. The next window runs guard r6 (`ee2cc75dcb`, "guard conversation-cache copy sources and
destinations") with the guard **on**, to print the pool base and every conversation-cache copy operand so the
address can be classified objectively.

**Clock regime.** Both arms ran at the operator-reported downclocked clocks. The 2-in-8 queued diagnostic
figure and every earlier window belong to the **previous** regime and are **not** pooled with these arms. The
`71 MiB of VRAM free` warning is context only: it appears once in every preserved log from 19:14 onward,
clean boots included.

**The seam check.** In the treatment arm's engine line `--kv-mode` is **absent** (0 occurrences) while
`--kv int8` and `--kv-resident 262144` are set, so the mapped host-KV operand path is inactive here. That is
why the conversation-cache host-pointer hypothesis narrows to the disk-park/restore path rather than the
mapped-KV path.

## Window 7: the fault address lies inside the queued refill's own source range (2026-11-26 23:51 - 2026-11-27 00:14, diagnostic — not a measurement)

Guard **on** (r7, binary `507eea2eb5881d5670658b452ee09c48788ff687d0843e30730149799d81fbaa`), **no**
mitigation, the same downclocked clocks, fired through the reviewed runner `c90d3d802f`. Sources: run log
`logs/validate-w7-20261126-235200.log`; boot 1 log `logs/validate-20261126-235200-boot1-20261126-235131.log`;
engine log `logs/ptrguard-W8-A-pp-r0-20261126-235131.engine.log` (35,101,238 bytes, 0 NUL, line numbers below
are that file's).

| fact | value |
|---|---|
| boot 1, read 1 (seed 1730) | clean: 58,400 tokens, 0 reused, 279,742 ms (208.8 tok/s), driver rc 0; record wall 282.312 s |
| boot 1, read 2 (seed 1731) | **fault**: `Memory access fault by GPU node-2 (Agent handle: 0x25215520) on address 0x7f69b71fe000. Reason: Page not present or supervisor privilege.` |
| boot 1 close | `reads fired: 2`, **176,584** guard lines, one fault line, stopped cleanly |
| pool | `pool_base=0x7f6748e00000`, `pool_bytes=34359738368` → `0x7f6748e00000`-`0x7f6f48e00000` |
| fault in pool | **inside**, at `0x26e3fe000` = 10,436,978,688 bytes ≈ **9.72 GiB** |
| line 176696 (immediately before the fault on line 176697) | `where=generate:refill.lease_fill in_pool=1 ptr=0x7f69b71fa000 offset=10439598080 detail=layer=40 expert=204 slot=3605 fill=queued_staged bytes=2176000` |
| fault against that pointer | **16,384 bytes (four pages) above** it, inside the copy's own `[ptr, ptr + 2,176,000)` |
| exact `ptr` matches | **0**; nearest below is that same lease, nearest above a `pool_store:acquire` **32,768 bytes** above |

**The containment, stated precisely.** The queued fill copies the pool blob with a direct
`cudaMemcpyAsync(dst, host_blob, n, cudaMemcpyHostToDevice, (cudaStream_t) 0)` H2D on stream 0
(`src/core/expert_cache.cpp:848`). The fault address lies **inside the source range of the refill line printed
immediately before it**, four pages in — the first direct containment at a fault. This restores support for
the refill copy as **the faulting access in the queued configuration**.

**Do not overstate.** The copies are asynchronous, so the line immediately before the fault need not be the
faulting copy; and this is containment in one boot. A second boot was launched at 00:02:59 and the run was
interrupted by SIGTERM (validation summary `INCOMPLETE`, status 143), so only boot 1 was summarised; that
second boot's engine log carries one further fault, `0x7f05813ff000`, **110,592 bytes** into a 2,176,000-byte
layer-41 fill — the same shape, not a second measurement.

**The open question, as two branches.** The two blocking-arm faults (`0x7f9ed7bd2000`, `0x7f9f1d5f9000`) ran
with the guard off, so neither has a `pool_base` and their membership is unknown. Window 8 (guard on **and**
`STRATA_REFILL_BLOCKING=1`) classifies them. **If they are outside the pool**, the arms' faults are a
different mechanism from this one. **If they are inside it**, the blocking path still hands the pool to the
GPU somewhere, which would contradict the code and become the next thing to find. Neither branch is chosen
here.

**The conversation-cache association weakens.** This fault is adjacent to a refill line (one line away),
not to the park/checkpoint block: no `conv-2.sess` line appears in this log at all, and the nearest
`parked to disk only` is **72,229 lines earlier**. That association held adjacently in two boots of the
previous window and is now weaker — temporal, two boots, not reproduced here.

**Correction to this file's earlier wording.** The window-4 note put its fault inside the layer-47 blob by
the model pack's manifest size (2,662,400 bytes); window 7's size comes from the guard line's own `bytes=`
token, which is stronger evidence and does not depend on the manifest. The window-4 sentence is left as
written; this supersedes it as the better-sourced statement.

## Root cause: on gfx906 the staging path was compiled out, so every refill copied straight from the pool (2026-11-27)

**The build.** This box compiles the engine with `-DSTRATA_HIP_GFX906` and **not** `-DSTRATA_USE_HIP`
(`build-906/CMakeCache.txt`: `STRATA_HIP_GFX906:BOOL=ON`, no `STRATA_USE_HIP`; confirmed by
`ninja -C build-906 -t commands strata`).

**The code.** At commit `1bf637d4bc`, `src/core/expert_cache.cpp` guarded the pinned-staging path with
`#if defined(STRATA_USE_HIP)` alone — `:549` (the `blocking_staging_` allocation in
`ensure_blocking_staging`), `:650` and `:688` (its two callers in `open()`/`open_sized()`), `:706` (its free
in `close()`) and `:819` (the staged body of `fill_slot_blocking`). On gfx906 the buffer was therefore
**never allocated**, and `fill_slot_blocking` compiled the `#else` at `:829`: a synchronous **direct**
`cudaMemcpy(dst, host_blob, n, cudaMemcpyHostToDevice)` out of the engine's RAM pool. `fill_slot_queued`
(`:848`) and `fill_slot_queued_parts` (`:892`) were direct `cudaMemcpyAsync` from the pool too.

**Why the knob did nothing.** `STRATA_REFILL_BLOCKING=1` only chose a path whose distinction from the default
had been compiled out. The arms' equality of read cost (212.7 vs 210.9 tok/s) and their equal fault behaviour
both follow from that, without any claim about clocks.

**What pinned it.** Window 7 (queued, guard on): faults at `0x7f69b71fe000` and `0x7f05813ff000`, each inside
its boot's pool and **16,384 B and 110,592 B into** the 2,176,000-byte source of the `generate:refill.lease_fill`
line immediately before the fault. Window 8 (blocking on, guard on, knob proven present): boot 2 faulted at
`0x7f651db7f000`, inside the pool `0x7f6174e00000`-`0x7f6974e00000`, **1,785,856 B into** a `fill=blocking`
blob of 2,176,000 B — and that address is itself the start of a blob acquired earlier (line 182892,
`layer=18 expert=396`). Exactly **one** containing range existed in the whole log, and it was that refill line.
Every window-7 and window-8 fault address tested is inside its own boot's pool; the guard's `bytes=` token made
each containment exact. The record's containments stand.

## The fix (commit `2c0491368c`, binary sha `5241c3d119c144e70e58866ff2803149d3045d13b2af28fc6ec73b4962217d11`)

* Every staging guard widened to `#if defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906)` at `:549`, `:747`,
  `:785`, `:803`, `:917`, `:946`, `:1005`, plus the header's members; the `#else` (CUDA) bodies untouched.
* Pinned staging is now allocated once at `open()`: 2,176,000 B (≈ 2.08 MiB) per cache.
* Queued fills stage through a pinned ring: depth `STRATA_REFILL_RING` (default **8**, clamp 1-64),
  8 × 2,176,000 B ≈ 16.6 MiB, allocated lazily on first use; a slot is reused only after an event recorded on
  the same (legacy) stream completes. Total pinned ≈ 18.7 MiB per cache, freed in `close()`.
* Reviewed and **APPROVED** independently, with three caveats recorded for later (queued path, not the blocking
  path): `queued_ring_record` swallows a `cudaEventRecord` failure and leaves the slot marked free;
  `queued_ring_parts` can return false mid-loop with earlier pieces in flight and no event; and `fill_slot`
  (`expert_source.cpp:5599`, the R4 hit-admit decode fill) still copies directly from a `PoolLease` on a
  non-legacy stream, which has shown 0 hits in every guarded window so far.

## The harness defect that made guarded exit codes meaningless (commit `86b068f089`)

`bench/fault-va/diag_boot.sh:1601` before the fix (line 926 after it) decided the exit on
`FAULT == 1 || total_guard > 0`. With `STRATA_PTR_GUARD=1` the second term is always true, so **every guarded
boot exited 3 whatever its faults**. Window 8 boot 1 is the example: `reads fired: 3; guard lines: 315858;
kernel fault lines: 0`, **0 matches** for all three fault patterns in its preserved engine log, harness exit 3,
and the runner had to call the boot `UNKNOWN`. The verdict now keys on `FAULT == 1 || total_fault > 0` only.
Consequence for this record: the per-read fault-line counts in every guarded window remain sound, but **any
guarded window's exit code from before this fix does not describe its faults**.

## What this cause does not explain, and what is not claimed

* The two unguarded blocking-arm faults (`0x7f9ed7bd2000`, `0x7f9f1d5f9000`) had no `pool_base`, so their
  membership in the pool was never established. They remain **open**, not explained by this cause.
* Window 9 (guard on, blocking on, the fixed binary) is **running now**; its result belongs in a later section
  and is not cited here.
* The fault is **not** claimed fixed. What is established is the compiled-out path, the containments above, and
  the corrected exit-code semantics.

## Window 9: 0 faults in 12 cold reads on the staged-fill binary (2026-11-27 01:45, diagnostic — not a measurement)

Guard **on**, `--set-env STRATA_REFILL_BLOCKING=1` proven present in the engine's own environ at
**01:35:11** (PID 2155065), engine binary
`5241c3d119c144e70e58866ff2803149d3045d13b2af28fc6ec73b4962217d11` (the staged-fill build, commit
`2c0491368c`), harness `86b068f089`, runner `c90d3d802f`, the same downclocked clocks. Sources:
`validation/20261127-014500.{md,json}`, `logs/validate-w9-20261127-014500.log`, the four boot logs
`logs/validate-20261127-014500-boot{1..4}-*.log`, and each boot's engine log named by its own
`engine log kept at` line.

| boot | reads | faults | read tps | max RSS MiB | min avail MiB | max swap MiB |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 3 | 0 | 176.1 | 36,948 | 11,850 | 2,156 |
| 2 | 3 | 0 | 173.0 | 36,930 | 12,050 | 2,132 |
| 3 | 3 | 0 | 171.1 | 36,953 | 12,051 | 2,132 |
| 4 | 3 | 0 | 171.8 | 36,947 | 12,112 | 2,128 |

**0 faults in 12 cold reads**, every boot clean, `complete True`, 0 failed boots, pooled mean 173.0 tok/s.
Wilson 95 % for 0/12 is **[0.0000, 0.2425]**; P(0 faults | 0.18) = **0.0924**, P(0 faults | 0.10) = **0.2824**.
All twelve reads were cold — `0 reused` on every `strata serve: prompt N tokens = 0 reused + N read` line —
with per-read walls **293.3-385.9 s** and 315,467-316,477 guard lines per boot. (The summary's verdict line
reads "No fault observed in 12 cold read(s) (guard off)"; its own metadata and the boot logs say guard **on**
— a wording defect in the report, not in the run.)

**Comparison, and what it is worth.** The same window type on the **pre-fix** binary (window 8, guard on and
the same switch, whose "blocking" was a direct pool copy) faulted once: boot 2, read 3, `0x7f651db7f000`,
inside the pool, **1,785,856 B into** a 2,176,000 B `fill=blocking` blob — 1 fault in 9 reads by the engine
logs. Twelve clean reads is about **19 % likely by chance** at the ~13 % per-read rate seen in this clock
regime (0.87¹² ≈ 0.19). So this is **strong evidence that the staged path removes the faulting read, not proof
of a fix**.

**Corrected 2026-11-27 (correction trail; the sentence above is kept as written):** that `0.87¹²` figure is
**withdrawn as a probability**. It assumes independent reads at one per-read rate, and reads are correlated
within a boot (the risk rises by position, measured). It is retained only as the arithmetic that was quoted at
the time; it is not a valid chance estimate.

**Mechanism, briefly.** The GPU copy now reads engine-owned pinned staging instead of the RAM pool, so the
source of an H2D refill is no longer pool memory. `generate:refill.lease_fill` still prints the pool pointer
by design, so its presence is **not** a fault signal.

**Still unproven.** The project's ~30-clean-read bar is not met. And the **default** (queued) path through the
new pinned ring has **not** been exercised on a boot: this window used `STRATA_REFILL_BLOCKING=1`, which now
really takes the staged blocking path.

**The oracle's three open caveats remain outstanding, not tested:** `queued_ring_record` swallowing a
`cudaEventRecord` failure and leaving the slot free; `queued_ring_parts` returning false mid-loop with
earlier pieces in flight and no event; and `fill_slot` (`expert_source.cpp:5599`) still copying directly
from a `PoolLease` on a non-legacy stream, with 0 hits so far.

**Not claimed:** the fault is **not** fixed, this is one window, and nothing is promoted.

## Window 10: the default queued path through the new ring, 0 faults in 12 cold reads (2026-11-27 03:20-04:12, diagnostic — not a measurement)

Guard **on**, **no** `STRATA_REFILL_BLOCKING` — the engine's own environ at boot says
`STRATA_REFILL_BLOCKING absent (not requested)` — engine binary
`20b86c871d07aa7abdc3d68c0cccd8abfcba9b94e56d527fd77abb43dcb182db` (ring-repaired build, commits
`2c0491368c` + `5f0ddfcd30`), harness `86b068f089`, runner `ddbe0abbc9`, the same downclocked clocks.
Sources: `validation/20261127-032000.{md,json}`, `logs/validate-w10-20261127-032000.log`, the four boot logs
`logs/validate-20261127-032000-boot{1..4}-*`, and each boot's engine log named by its own
`engine log kept at` line.

| boot | reads | faults | read tps | max RSS MiB | min avail MiB | max swap MiB |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 3 | 0 | 187.1 | 36,949 | 12,034 | 2,127 |
| 2 | 3 | 0 | 193.3 | **37,438** | **11,626** | 2,113 |
| 3 | 3 | 0 | 193.2 | 36,947 | 12,122 | 2,112 |
| 4 | 3 | 0 | 193.9 | 36,948 | 12,136 | 2,112 |

**0 faults in 12 cold reads**, every boot clean, `complete True`, 0 failed. Wilson 95 % for 0/12
**[0.0000, 0.2425]**; P(0 | 0.18) = **0.0924**, P(0 | 0.10) = **0.2824**. Every read was **cold** (`0 reused`
on all twelve); per-read walls 263.1-348.2 s from the records. The fill seam ran the **default queued path**:
**23,316 `fill=queued_staged` per boot (≈ 7,772 per read) and zero `fill=blocking`**, with **zero**
`queued staging ring` or `poisoned` notices in any of the four preserved logs — the ring never lost a slot.
(The summary's verdict line now reads "guard on, STRATA_PTR_GUARD=1": runner `ddbe0abbc9` fixed the hardcoded
"guard off" text that window 9's report carried.)

**The cumulative result, and its limit.** With window 9 (staged blocking, 12/12 clean) the fixed binary now has
**24 clean cold reads across 8 boots, 0 faults**. At the ~13 % per-read rate seen in this clock regime, that is
about **3.5 % by chance** (0.87²⁴ ≈ 0.035); reaching the project's ~30-read bar would put that at about **1.5 %**
(0.87³⁰ ≈ 0.015). Twenty-four clean reads is strong evidence; it is still **short of the project's own bar**.

**Corrected 2026-11-27 (correction trail; the figures above are kept as written):** the `0.87²⁴` and `0.87³⁰`
percentages are **withdrawn as probabilities**. They treat reads as independent at one rate across boots,
guard modes and the day's clock regimes, and the reads are boot-correlated; they are kept only as the
arithmetic quoted at the time. W12's section and the report now state no such cross-window probability.

**Speed is not established.**

| configuration | read tps |
|---|---:|
| guard off, direct copy (control arm) | 212.7 |
| guard off, pre-fix "blocking" (also a direct copy) | 210.9 |
| guard on, queued direct — window 7, **one** read | 208.8 |
| guard on, staged blocking — window 9 | 173.0 |
| guard on, staged ring — window 10 | 191.9 |

The guard writes ~100,000 lines per read, and the last two rows rest on 12 reads each while the queued-direct
row is a single pre-fix sample, so the guarded rows are not a speed measurement of the fix. **The cost of the fix at production
(guard-off) settings is unmeasured.** A back-of-envelope sketch (corrected 2026-11-27: an estimate, **not** a
bound — see the window-11 correction trail): 7,772 refills × 2,176,000 B ≈ **16.9 GB** of extra host memcpy per
58k read ≈ **1.7 s at an assumed 10 GB/s**, under **1 %** of a ~280 s read, plus ~18.7 MiB of pinned RAM per
cache. The honest test is a **guard-off A/B, not yet run**.

**What changed in the data path.** Both the switch and the **default queued path** now stage through pinned
memory, so the default path itself has changed; that change is what windows 9 and 10 exercise. Nothing has been
promoted.

**Still open.** The two pre-fix blocking-arm faults (`0x7f9ed7bd2000`, `0x7f9f1d5f9000`) remain unexplained
(no `pool_base` was printed), and the direct `fill_slot` copy at `expert_source.cpp:5599` remains untested
(0 hits so far).

## Window 11: guard-off speed pricing of the staged ring, confounded by box state (2026-11-27 14:25-15:30, diagnostic — not a measurement)

Guard **off**, **no** switch — the default queued path through the pinned ring — engine
`20b86c871d07aa7abdc3d68c0cccd8abfcba9b94e56d527fd77abb43dcb182db`, harness `d80383300c`, runner
`ddbe0abbc9`, the same downclocked clocks. Sources: `validation/20261127-142500.{md,json}`,
`logs/validate-w11b-20261127-142500.log`, the four boot logs `logs/validate-20261127-142500-boot{1..4}-*`,
each boot's engine log by its `engine log kept at` line.

| boot | reads | faults | read tps | max RSS MiB | min avail MiB | max swap MiB |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 3 | 0 | 187.6 | 36,917 | 8,613 | 2,857 |
| 2 | 3 | 0 | 198.5 | **37,410** | 8,833 | **4,170** |
| 3 | 3 | 0 | 190.4 | 36,816 | 8,519 | 3,012 |
| 4 | 3 | 0 | 185.8 | 37,293 | **6,552** | 2,991 |

**0 faults in 12 cold reads**, every boot clean, `complete True`, 0 failed; pooled **190.6 tok/s**. All twelve
reads were cold (`0 reused`) with 8-12 generated tokens.

**The comparison, and the confound.** The guard-off **direct-copy control** from the same clocks
(`20261126-212400`) read at **212.7 tok/s** with min avail **11,550 MiB**, max swap **2,785 MiB**, max RSS
**36,923 MiB**. Window 11 is **190.6 tok/s, −10.4 %**, consistent across all four boots (185.8-198.5). But the
box had roughly **half the free memory** (6,552 against 11,550 MiB) and about **50 % more swap** (4,170 against
2,785 MiB) while it ran. That is a **boot-state confound**, named here as the project's rule requires, so **a
10 % read penalty is not established**. The fix's own cost was sketched as: 7,772 refills ×
2,176,000 B ≈ **16.9 GB** of extra host memcpy per read, ≈ **1.7 s at an assumed 10 GB/s**, under **1 %** of a
~280 s read, plus ~18.7 MiB of pinned RAM per cache.

**Corrected 2026-11-27 (correction trail, this paragraph's first wording kept above in spirit, not in claim):**
the first version said this cost was "bounded by construction" and "under 1 %". It is **not** a measured bound.
The 16.9 GB is a counting estimate, the 10 GB/s is **assumed**, and the sketch covers only host memcpy — it does
not measure pinning, ring bookkeeping, CPU time or the memory state of the box. The fix's production cost
remains **unmeasured**; only a paired, same-session guard-off A/B can price it.

**What would settle it:** a matched re-run on a comparably quiet box, or an **interleaved staged-vs-direct A/B**.
The fixed binary has no direct path, so the direct arm needs a pre-fix build.

**Process incident, recorded because it changed the schedule.** A first attempt at this window (stamp
`20261127-133500`, boot 1 at 13:38:29) was aborted at **14:09:26**: `diag_boot.sh` was edited while the window
was running from it (`d80383300c`, the `--max-tokens` change), bash's incremental parse broke boot 2's closing
section (`line 1663: syntax error near unexpected token ')'`), the harness exited **2**, and the runner stopped
with an INCOMPLETE summary rather than dropping a flag. That attempt's boot 1 was a complete clean boot, and
boot 2's three reads were cold and clean but its closing summary was lost. **Rule re-affirmed: no edit to a
script while a window runs from it.**

**Not run yet:** the new `--max-tokens 1..2048` exists for a real decode-length TG measurement, and no such
measurement has been made.

**Not claimed:** no speed result, the fault is **not** fixed, and nothing is promoted.

## Window 12: 0 faults in 12 cold reads on the staged binary, guard off (2026-11-27 16:27-17:18, diagnostic — not a measurement)

Sources: `bench/fault-va/out/diag/validation/20261127-163000.{md,json}` and
`logs/validate-w12-20261127-163000.log`; per-boot logs `validate-20261127-163000-boot{1..4}-*`; per-stamp
engine logs `ptrguard-W8-A-pp-r0-20261127-{162708,164055,165322,170504}.engine.log`. Guard **off**
(`STRATA_PTR_GUARD is not set`), **no** `--set-env` overrides, engine
`20b86c871d07aa7abdc3d68c0cccd8abfcba9b94e56d527fd77abb43dcb182db` (the staged binary), 4 boots x 3 cold
reads, run 16:27:08 to 17:18:07, **complete true**, 0 failed boots.

Frozen evidence: `bench/fault-va/out/window12-validation.log` (sha256 `5dd7646846a2d9834a7e53ea7e104d61e547d48aa3643c7222b3169b69897498`),
which records the commands and exits below, and the explorer's frozen note `bench/fault-va/out/window12-analysis.md`
(sha256 `1b862ea5a4f62f439cd7513bcdf4a88476255a8692b07661616167878c56571f`).

| boot | reads | faults | read tps | max RSS MiB | min avail MiB | max swap MiB |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 3 | 0 | 243.5 | 36,780 | 8,345 | 3,588 |
| 2 | 3 | 0 | 269.0 | 36,731 | **8,237** | **5,714** |
| 3 | 3 | 0 | 286.4 | 36,827 | 8,716 | 5,066 |
| 4 | 3 | 0 | 255.2 | **37,396** | 9,194 | 4,995 |

**0 faults in 12 cold reads**; pooled arithmetic mean of the per-boot means **263.5 tok/s**; pooled in-leg min
MemAvailable **8,237 MiB**, peak swap used **5,714 MiB**, peak RSS **37,396 MiB**. Cold proof from the per-stamp
engine logs: each boot carries three `prompt N tokens = 0 reused + N read` judge lines, all twelve with
`0 reused`, and **0 matches** for all three fault patterns. The records' `elog` field points at the shared
`W8-A-pp-r0.engine.log`, which the last boot overwrites, so per-read evidence was taken from the per-stamp
files (the explorer note's §7 records the same trap).

**What this window cannot show.** With the guard off, `guard lines: 0` on every boot means the instrumentation
was **absent**, not that a guard check passed, so W12 cannot confirm a ring event failure, a poison notice or a
lost slot; those need a guarded window. A loose `ring` search is a false positive: it matches substrings of
"capturing" and "firing", and the 12 word-boundary hits are descriptive config text (`STRATA_SWAPIN_DEPTH`
"ring 128", a page-cache "ring sidecars" line). **No matching line appears in the checked logs** — and with
the guard off there is no ring instrumentation at all, so that absence is **not a negative test** of the ring
(validation log §C2).

**Descriptive history, not a comparison.** W11 read 190.6 tok/s and the 2026-11-26 direct-copy control 212.7.
That 212.7 is a **fault-truncated sample**: its boot 2 fired two reads but only the first has a judge line
(236.1 tok/s) and the second record is **absent**, so the boot mean rests on that one fast read; its clean boots
averaged **204.96** (`bench/fault-va/out/window12-analysis.md` §2 — the
explorer's note, not rewritten here). Neither window recorded sclk/mclk — the validation log's clock
section is empty — so "same clocks" is the operator's intent, **not** an artifact claim. W12 is **not** a
same-day interleaved direct-vs-staged A/B and the box state differed, so W12 being faster establishes
**neither a speedup nor an absence of cost**. An idle-vs-in-leg memory comparison across windows is invalid,
and no causal memory decomposition is offered here: the per-process contributions of the harness path and the
desktop are unmeasured.

**One number to ignore.** `ENGINE-PIN.txt` line 98 prints `swap used -193723 MiB`; that is a launch-time awk
that read `SwapTotal`/`SwapFree` in the wrong order, not a measurement (analysis note §6). Every memory figure
above comes from the per-leg records.

**No cross-window accounting.** There is no pooled fault denominator, probability or rate spanning windows,
clock regimes, guards or failure classes here. W12 supports its own **0/12** observation — it does not support
eradication, and the per-read analysis belongs to the explorer's note, not this section.

**Pending:** a paired, same-session prefill and TG price (the `--max-tokens` path has not been run), then an
independent review. Nothing is promoted and nothing is pushed.

## Promotion: prod now serves the staged-fix engine (operator order, 2026-11-27 20:19-20:27)

Armed at commit `e46cc7c6fe`: `run/staged-fix-pin/` (engine `20b86c87…` as `strata-engine` and
`rpcw-hip/strata`, helper `9d16742d…` run with `--fill-mib 7000`, the helper log's `fill-mib cap 7000`),
config `prod-config-staged-fix-20261127.json` (the validated W8-A tuple: reserves 256/192, budget 36,864,
spill off, slots 4600), and `PROMOTION-PLAN.md`. Booted
through the prod launcher (`launch-prod-ud-iq3xxs-dflash-w4-q4_0-mixed.sh` with `STRATA_PROD_BIN`,
`STRATA_PROD_CONFIG`, `STRATA_PROD_WORK`).

Verified from `logs/engine-prod-staged-fix.log`, `logs/prod-swift15-…-2126895.log` and `-helper.log`:

| fact | evidence |
|---|---|
| engine in place | `engine started: /mnt/srcds/Strata/run/staged-fix-pin/rpcw-hip/strata …`; the file's sha256 is `20b86c871d07aa7abdc3d68c0cccd8abfcba9b94e56d527fd77abb43dcb182db` |
| pool and KV | `STRATA_RAM_BUDGET_MIB=36864: outside_owned=4294967296 pool_bytes=34359738368 store open`; `--kv-resident-mib 4096: … resident 262144 of 262144 asked cells (3.1 GiB)` |
| cache | `expert cache auto: … -> 3699 slots` then `pre-filled 4951 of 4951 slots from the profile in 10.0 s (982 MB/s); slot 0 verified` |
| helper | `listening` on both channels; `fill preflight: device free 7569 MiB of 7842 MiB`; `filled 3655 slots (6.83 GiB)`; `fill stopped: fill-mib; device free now 567 MiB of 7842 MiB` |
| a real completion | through :8009 returned exactly `promotion-probe-ok` — **parent-attested only**: no readable log carries that text, and the citable artefact is the judge line; the engine's judge line for it reads `prompt 102 tokens = 55 reused + 47 read in 1058 ms (44.4 tok/s), 5 generated in 864 ms (5.8 tok/s)` |
| token health | **0** `non-finite`/`#879` lines across all three logs |
| recorded | `bench/fault-va/out/diag/ENGINE-PIN.txt` line 107, the parent's promotion line at 20:2x |

**Honest scope.** The promoted engine is the helper-ipc-diet fork lineage, **not** the 0.2.18 port build prod
served before. The project's ~30-clean-read bar was **not** met, and no single class of clean read reaches 30:

| window | clean cold 58k reads | engine | guard |
|---|---:|---|---|
| 9 | 12 | `5241c3d1…` | on, staged blocking |
| 10 | 12 | `20b86c87…` | on, default ring |
| 11 | 12 | `20b86c87…` | off |
| 12 | 12 | `20b86c87…` | off |

Those **48 observations** are listed as observations only — they are **not** a denominator, a rate or a
probability, and they are not pooled across engines, guard states or clock regimes. Alongside them: **2 staged
240k legs (plus the pre-fix direct leg)**, and this promotion boot. The two pre-fix unguarded faults and the
boot-stage faults remain unexplained and uncovered. Nothing was pushed to the fork.

## The practical 240k + 1024 A/B closed INCOMPLETE (2026-11-27 19:31, `tg-ab/20261127-193112`)

Report `bench/fault-va/out/tg-ab/20261127-193112.{md,json}`. Boots 1-3 ran clean (staged b1, direct b1, staged
b2); **boot 4 (direct b2) was refused by the preflight's disk gate** — `cache filesystem free 34.3 GiB < 40 GiB`
— after ten boots' 1.4 GiB regenerable caches accumulated. About 25 GiB was reclaimed afterwards and the cache
directories removed.

**Every read was rejected by the harness's own window check** — `2 judge lines in this read's engine-log window
(want exactly 1)` — so **0 pairs formed**. The cause is a harness defect, not an engine fault: the boot log
(`bench/fault-va/out/tg-ab/boots/20261127-193112-staged-b1/logs/W8-A-pp-r0-boot.log:17`) records "thinking
capped at 512 of max_tokens 1024 to leave room for the answer (budget 2000)", so the **thinking cap** splits one
read into two requests — 514 generated for the cold 240k, then a KV-reusing answer continuation. The queued
window-check fix must therefore accept **N judge lines** for any multi-request read, not exactly one.

The engine judge lines are valid measurements, taken from each boot's preserved engine log:

| arm / boot | cold 240k prefill | TG (thinking segment) | continuation |
|---|---|---|---|
| staged b1 | **324.1 tok/s** (239,393 tokens, 0 reused, 514 generated) | 25.6 tok/s | 239,923 = **239,388 reused** + 535 read, 11.7 s, **45.7 tok/s**, 494 generated |
| direct b1 | **319.9 tok/s** (239,393, 0 reused, 514) | 25.9 tok/s | 239,388 reused + 535 read, 11.7 s, **45.8 tok/s**, 494 generated |
| staged b2 | **325.5 tok/s** (239,393, 0 reused, 514) | 24.5 tok/s | 239,388 reused + 535 read, 11.8 s, **45.3 tok/s**, 494 generated |

The TG column is the decode rate of the 514-token thinking segment (512 thinking + wrapping), **not** the
answer: 25.6 tok/s is that segment, and the answer is the continuation — 494 tokens at about **25.1 tok/s**
(25.3 and 24.3 on the other two boots). 514 + 494 = 1,008 generated per read, split across the thinking-capped
request and its continuation; the two requests, not the total, are why the window carried two judge lines. No `non-finite` line appears in any of
them. The continuation line is the KV-reusing inter-turn measurement the earlier attribution
was missing.

**What the A/B did not deliver:** its own paired comparison. The price therefore rests on the parent-extracted
first pair — 324.1 staged against 319.9 direct, within single-leg noise — and on the earlier back-of-envelope
sketch (16.9 GB ≈ 1.7 s at an **assumed** 10 GB/s), which this journal has already labelled an estimate, **not a
measured bound**. There is **no "no cost proven"** statement, and no promotion or push follows from the A/B.
