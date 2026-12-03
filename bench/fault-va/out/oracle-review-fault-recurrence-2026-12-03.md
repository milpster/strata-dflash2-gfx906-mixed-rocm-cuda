# Oracle adversarial review - xmda-fault-recurrence-2026-12-03

Read-only. No boot, no GPU, nothing on :8009. Reviewed:
`bench/fault-va/out/xmda-fault-recurrence-2026-12-03.md` (201 lines). Evidence read:
`journal/amdgpu-userptr-fault-diagnosis-2026-11-24.md`,
`bench/fault-va/out/seam-gpu-fault-diagnosis-2026-11-30.md`,
`bench/fault-va/out/castagna-ab-window-2026-12-03/{window-record,logs/*}`,
live `journalctl -k` (2026-12-03 03:44:20-31), git trees `564e1dbbea` and `321023f602`,
`run/fsclamp-ref-pin-20261203/`, `run/castagna-ab-pin-20261203-fix1/`,
`bench/fault-va/fault_maps_probe_passive.py`.

## Verdict

**APPROVED-WITH-NOTES.** The headline holds: the 12-03 03:44 event is the same kernel
class, on the same binary sha as band event #1, and the binary predates every fix commit.
Two load-bearing sections do not hold as written and must be corrected before they are used
to plan the remeasure: the section 3.2 helper arithmetic (contradicted by the cited logs)
and the section 5 probe plan (the probe cannot capture on a trial-lane boot).

## a. Class match - holds, with two unstated differences

Live kernel record, 2026-12-03 03:44:25, pid 474397 (`journalctl -k`, not archived in the
window dir):

| field | 11-24 band | 12-03 | match |
|---|---|---|---|
| hub / ring / vmid | mmhub0 ring:24 vmid:8 | mmhub0 ring:24 vmid:8 | yes |
| UTCL2 client | XDMA (0x0) | XDMA (0x0) | yes |
| IH client | 0x12 (VMC) | 0x12 (VMC) | yes |
| VM_L2_PROTECTION_FAULT_STATUS | 0x00800031 | 0x00800031 | yes (report omits; strengthens) |
| MORE_FAULTS / PERMISSION / WALKER / MAPPING / RW | 0x1 / 0x3 / 0x0 / 0x0 / 0x0 | identical | yes |
| process | strata only | strata pid 474397 only | yes |
| pasid | 1256 | 2984 | expected (new process) |
| record count | 10 per event, all XDMA | 10 records, 9 client lines, all XDMA | yes (one line truncated) |
| containment | 32 GiB anon VMA 67/67 | unmeasured | [U] |

Differences the report's table (line 70) gets wrong or omits:

1. **Address count/span is wrong.** klog has **10** page addresses, not 9, and they span
   **64 KiB in two clusters**: `be7000..bed000` (7 pages) and `bf5000..bf7000` (3 pages),
   with a 32 KiB hole. The report's "9 pages in 36 KiB" and "`be8000..bef000`" imply a
   contiguous 36 KiB run that the kernel did not log. HIP's own address
   `0x7f1339bef000` (engine log:164) is **not** one of the 10 klog pages - the same
   pattern as 11-24, where HIP's `0x7f422bd98000` was listed separately from the 10 klog
   addresses (11-24 journal:40-48). That pattern matches; the report's numbers do not.
2. **Phase/line adjacency differs and is not flagged.** The band's measured pattern is
   "every fault lands 2-8 lines after a prefill chunk summary; the last line before the
   ROCr error is always the chunk summary, never a decode line" (11-30 record:20-22). Here
   the last lines before the fault are four `strata verify: captured the N-token window`
   lines (engine log:155-163), i.e. after the 5,226-token prefill summary at :152-153.
   Whether this is a late prefill copy or a decode copy is **not established**; the report
   states decode as fact (section 3.3). The class (pool bytes on a copy engine) is the same;
   the phase is not, and the report should say so.

## b. Pre-fix binary - holds, but the report cites the wrong kind of evidence

- `4b8251e9` is a **binary sha256 prefix**, not a git object (`git cat-file -t 4b8251e9`:
  "Not a valid object name"). The report calls it "fork 4b8251e9" and "fork tip 564e1dbbea"
  (lines 73, 91), copying the 11-24 journal's build label ("fork" vs "port") as if it were a
  git lineage. Source of the sha: `journal/pool-admission-fix-2026-11-21.md:786` ("Built
  `4b8251e9e06334a8...` ... staged in `run/fsclamp-bin/`"), commit `3b0dede7cb`.
- Tree check is clean: `564e1dbbea` lacks **all six** fixes and `321023f602` contains
  **all six** (`git merge-base --is-ancestor`). `564e1dbbea` is not an ancestor of
  `321023f602` (different branches: `merge-helper-ipc-diet` vs `helper-ipc-diet`).
- The decisive argument the report does not make: the binary's mtime is **2026-11-21
  23:39:58** (`stat run/fsclamp-bin/rpcw-hip/strata`), and the first fix commit is
  **2026-11-27 01:20:46** (`2c0491368c`). A binary built six days before the first fix
  cannot contain any of them. That is airtight and independent of the tree attribution;
  add it.
- **Provenance conflict the report should have caught.** The report cites
  `run/fsclamp-ref-pin-20261203/{README.md,SHA256SUMS}` as a source. That README says
  "source: helper-ipc-diet @ **321023f602**" and "build options: ... MISSING" for the
  `4b8251e9` engine. Both cannot be true of a binary that is bit-identical to the
  2026-11-21 build. The "source" line is auto-filled from the current checkout, not the
  build tree; the pin directory is a single copied file (`/tmp/opencode/fsclamp-ref-build`
  holds only `strata`). Do not use that README as provenance; use the 11-21 journal plus
  the mtime. This is the same class of mislabel the report is about, in a file it cites.

## c. Seam table - old-tree citations real; current-tree guards real; two wrong citations

Old tree (`564e1dbbea`), all verified by `git show`:

| claim | line | verdict |
|---|---|---|
| `b = srcp->blob_stable(...)` | generate.cpp:16556 | real |
| `adapt_copy_h2d` call | :16576 | real |
| raw `cudaMemcpyAsync` | :492 | real |
| `copy_blobs` batch | :16610, :25207 | real |
| `a_from` pool lease | :16829 | real |
| `a_in_one` raw copy | :16844 | real |
| hit-admit `fill_slot` | expert_cache.cpp:784 -> :797 | real |
| "blocking :848, queued :892" | - | **labels swapped**: :848 is `fill_slot_queued` (raw), :892 is `fill_slot_queued_parts` (raw); the blocking fill's raw copy is :829 under `#if defined(STRATA_USE_HIP)` |
| `STRATA_USE_HIP` not defined on gfx906 | generate.cpp:476-496 | real: CMakeLists:1011 and :306 show `STRATA_HIP_GFX906` is the macro, `STRATA_USE_HIP` comes only from the separate `strata_hip_runtime` target |

Current tree (`321023f602`), all verified:

| claim | line | verdict |
|---|---|---|
| `dma_from_host` stage gate | expert_cache.cpp:989 | real, `stage_all \|\| ptr_guard_in_pool(host_src)` |
| `fill_slot` routes through `dma_from_host` | :965 | real |
| `adapt_copy_h2d_pool_safe` | generate.cpp:503-514 | real |
| batch exclusions | :16583, :25444 | real |
| `a_in_one` pool branch | :16871 | real |
| `(pinned && !transient)` | **src/core**/expert_source.cpp:5188 | real (path is `src/core`, not `src/program`) |
| verifier sink citation | **verify.cpp:3839-3851** | **wrong**: that range is softmax/logsumexp; `Verifier::fetch_dma` is at :3775-3793. The substantive claim still holds via :5188, but the citation is false |

Missed seams: I swept every `cudaMemcpyAsync`/host-pointer consumer that can take a pool
pointer. None is missed **inside the pool-scoped guard**, and the report's residual caveat
is right. Specifically: `ForesightSwap::request` excludes transient sources at
expert_source.cpp:7672 (the pool answers `transient()==true`,
pool_expert_source_adapter.hpp:94), so its `fill_loop` copy at :7577 never sees a pool
pointer; `PoolExpertSourceAdapter::copy_blobs` does a CPU `memcpy` into the caller's
buffer (pool_expert_source_adapter.cpp:233); the raw copies at expert_cache.cpp:1014/1044/
1087/1165 are all in non-HIP `#else` branches. Two additions the report should make:
`fill_slot_queued` now stages **unconditionally** on gfx906 (expert_cache.cpp:1054-1096) -
an extra guard not in its section 4 table; and the pool range really is published from the
full 32 GiB mapping (`ptr_guard_set_pool_range` from `host_range()`, pool_expert_store.cpp:
157,371-381; `ptr_guard_in_pool` is never env-gated, ptr_guard.cpp:196-199).

## d. Helper-pair arithmetic - not sound as written

- A slot **is** an (l,e) pair: 4,600 slots = 9,200,281,600 B (engine log:51) => 2,000,061 B
  per slot, one expert blob. That part is fine.
- The sentence at line 132 is contradicted by the same logs. Eligible pairs at startup:
  **13,873** on the faulted boot (engine log:50, 10,703 held by a cache) vs **15,451** on
  the passed boot (replica log:977, 9,125 held by a cache). The passed boot had **1,578
  more** eligible pairs, not 314 fewer. The 314 is the helper-slot delta (3,599 vs 3,913);
  the engine's own cache-held count moves 1,578 the other way, so "314 fewer helper-held =>
  314 more candidates" is not the operative quantity and points the wrong way across these
  two boots.
- 314 is also a **set-size delta, not copies per window**. The measured per-window figure
  is 32.0 swaps/window (engine log:110). Do not convert a candidate-set delta into
  "copy-ins per window".
- The [U] marking is honest, but the text still calls it "the most likely link" (line 140).
  Demote it to "an uncontrolled difference between the boots". The simpler, better
  supported statement is already in the report's own section 3.1: the pre-fix binary has
  six live pool->copy seams, and the 11-30 record measured this exact class on the refill
  path **before** the adaptive tier existed (queued-ring header, quoted at 11-30:542-569).
  No helper-pair story is needed to explain a recurrence on a pre-fix binary.

## e. Mislabelled boot - confirmed, and the control has the same defect

- `logs/boot-TEST-FSCLAMP.console:1` is exactly
  `Missing executable: /mnt/srcds/Strata/run/fsclamp-bin/rpcw-cuda/strata-expert-helper`;
  `:3` is `generation 1: helper exited; restart/refill in 2s`. The pin ships
  `strata-expert-helper-patient` (`run/fsclamp-ref-pin-20261203/SHA256SUMS`: 9d16742d).
  `logs/TEST-FSCLAMP-identity.txt` shows helper `2204741d`. Confirmed.
- The report misses that **TEST-REPLICA is mislabelled too**: its console shows 15
  consecutive generations failing with
  `connect to .../pa-W1-A-pp-r0.sock failed: helper connect failed ... the CPU path stays in
  use`, and the 790-token leg is generation 16 (engine log:935 start, :983
  `expert-helper proxy: 3913 experts`). The final leg did have the helper, so the table's
  row is defensible - but the report should say the control is generation 16 of 16, not a
  clean boot.

## f. Containment remeasure - the right idea, not executable as written

The probe exists and can do the classification: `fault_maps_probe_passive.py` matches the
engine by cmdline (`/rpcw-hip/strata` + `--serve`, :88-104), classifies the VA against the
frozen pre-fault ring (STABLE / APPEARS / NONE, :212-233), and writes the VMA range, size,
perms and path into the capture doc (:520-560). The STABLE test is the same 11-24 test
(all snapshots, same range/backing). But:

1. **It cannot capture on a trial-lane boot - observed live.** `SUPERVISOR` is
   hardcoded to `run/prod-swift15-f16kv-mixed-supervisor.json` (:67), and `log_path` is set
   **only** from that supervisor's `engine_stderr_log` (:378-386). A trial boot runs under
   `run/trial-spill40-supervisor.json` (gen 1, elog `.../TEST-PREFAULT-engine.log`). The
   remeasure is already running (probe pid 2905989, armed 2026-12-03 12:12, out-dir
   `fault-maps-passive-20261203`) and its `sampler.log` says:
   `ATTACH pid=2817336 via=cmdline scan gen=2 elog=/mnt/srcds/Strata/logs/engine-prod-champion-20261129.log`.
   It attached to the trial engine but watches the **prod** elog and the prod generation
   counter, so it will sample maps, never see the TEST-PREFAULT fault line, and never write a
   capture. Section 5 as written does not work.
2. **Ring size is wrong.** Default `--ring` is 240 in memory; `--ring-dump` 60 is the
   on-disk cap (:716-718). The report says "keeps a 60-snapshot ring" (line 187).
3. **The gate must use the new boot's VA.** Line 187 says "If `0x7f1339be*` falls inside..."
   - that is the old boot's address; a new boot will fault at a new VA. Read it from the
   new elog line.
4. **One boot is not a reliable discriminator.** Of the two old-binary boots in this window,
   one faulted (TEST-FSCLAMP) and one passed (TEST-REPLICA). Plan "boot until a fault
   occurs, bounded N", each with the probe armed, rather than "one boot".
5. The PASS gate should assert the VMA is the 32 GiB anonymous one (size 32768.00 MiB,
   `rw-p`, `[anonymous]`, offset inside), not merely outcome STABLE - a stable file-backed
   VMA would also classify STABLE and would be a different class.

## Blockers (fix before this report is used to plan work)

| id | blocker | fix |
|---|---|---|
| B1 | section 3.2 arithmetic contradicted by the logs (13,873 vs 15,451 eligible; 314 is a slot delta, not copies/window) | delete the "314 more copy-ins" chain; state the helper difference as uncontrolled, or drop section 3.2 to a note |
| B2 | section 5 probe cannot capture on the trial lane (prod supervisor hardcoded), wrong ring size, reuses the old VA | add `--supervisor`/env override and assert the trial elog; fix 240/60; read the new VA; bounded-N boots |
| B3 | false citations: `verify.cpp:3839-3851` (softmax; fetch_dma at :3775), "9 pages in 36 KiB" (10 pages, 64 KiB, two clusters), "current arm binary (321023f602)" (source commit; binaries are 28c318602f fix1 / 1d9362ef earlier pin) | correct each |
| B4 | pre-fix provenance rests on an uncited journal and is contradicted by the cited ref-pin README ("source 321023f602") | cite `journal/pool-admission-fix-2026-11-21.md:786` + the mtime argument; mark the ref-pin README's source line wrong |

## Changes to the remeasure plan (beyond B2)

1. Decide the phase first. The band is **prefill-correlated** (11-30:20-22); the 12-03 event
   follows the verify captures. If the remeasure wants the band, drive cold prefill with the
   helper attached; if it wants the decode seam, drive decode windows. Do not mix them and
   call it one discriminator.
2. Archive the kernel block. `journalctl -k` is a ring buffer; the 12-03 block exists only
   there today. Save it into the window dir with the boot.
3. Add a negative control: arm the same probe on the next current-binary boot. A clean
   capture there is as informative as a faulting one on the old binary.
4. For section 4, state the base rate instead of "14 clean legs". Of the old-binary
   boots in this window, TEST-FSCLAMP faulted while TEST-REPLICA (16 generations) and the live
   TEST-PREFAULT are clean so far - roughly 1 of 3, not a per-boot certainty. The report's 14
   arm boots on 28c318602f (plus TEST-FIX1, and TEST-ENV1123/F16OFF/KNOBS3/MMQ1 on 1d9362ef)
   give an illustrative p of a few 1e-5 under a 1/3 rate. That is a real measurement and it is
   stronger than the current sentence.
5. Note that the pool store is open but logs `resident_pairs=0 hits=0 misses=0` at startup
   (engine log:28) and the tuple also logs `experts via mmap` (:31). The managed-store path
   is live (generate.cpp:17544 acquires a pool lease and calls `fill_slot_queued_staged`),
   so the seam exists - but whether any pair was pool-resident at fault time is unmeasured
   and should be [U], not assumed.

## Not verified

No boot, no probe run of my own, no GPU work. I observed the already-running probe
read-only (pid 2905989) and read its `sampler.log`. The operator's dmesg paste is **not** in
the window record (grep for `mmhub|XDMA` in `castagna-ab-window-2026-12-03/` finds only the
engine-log fault line); the kernel evidence I used is the live journal.
