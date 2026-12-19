# POOLFIX PROMOTION 2026-11-30 ~22:00 (operator order, "Promote now")

The XDMA read-after-unmap fault is closed and the fixed engine serves prod. This file is the
promotion record; the diagnosis arc is bench/fault-va/out/seam-gpu-fault-diagnosis-2026-11-30.md
§§1-10 and is cited, not repeated.

## 1. The arc (one line each)

| # | event | tag |
|---|---|---|
| 1 | 8 XDMA faults kill the champion 02:10 -> 19:13 on 2026-11-30; the 19:13 fault #8 is captured live at VA 0x7f524e9fb000 | [M] |
| 2 | capture #8: the VA is INSIDE the 32 GiB pool VMA 0x7f4ddc800000-0x7f55dc800000, STABLE in all 240 pre-fault snapshots, Rss == Locked == AnonHugePages == 33554432 kB, Swap 0 | [M] |
| 3 | so the page is present and resident and the GPU's view was invalidated: not use-after-free, not reclaim, not disk | [D] |
| 4 | whole-tree zap sweep: the pool subtree (ram_pool, pool_expert_store, pool_expert_cache, pool_expert_source_adapter) has ZERO madvise/munmap/register calls; THP, NUMA balance (sysctl 0, one node) and disk all excluded by measurement | [M]/[D] |
| 5 | root cause: a COPY — the pool is an anonymous mmap the engine never registers, so a copy queued straight from it rides the runtime's transient userptr mapping; a second queued transfer holding a translation into that range faults mmhub0 PERMISSION at a host VA the CPU still holds resident and locked | [D] |
| 6 | the named seam: generate.cpp a_from returns a pool loan (the adapter answers pinned()==true), a_in_one hands it to cudaMemcpyAsync, and the two batched sites push it into core::copy_blobs -> dma_batch.hpp:65 | [D] |
| 7 | fix: always-on ptr_guard_in_pool() at the three copy boundaries; pool sources staged through the pinned queued ring; non-pool unchanged | [D] |
| 8 | independent audit (whole-tree, read-only): no remaining racing path in the prod tuple | [D] |
| 9 | GLM oracle review: root cause CONFIRMED, completeness COMPLETE, ONE MUST-FIX — a_in_one staged ALL sources under STRATA_REFILL_STAGE_ALL=1, conflating the fix with stage-all ring occupancy | [D] |
| 10 | MUST-FIX-1 decided NARROW: a_in_one tests ptr_guard_in_pool itself, non-pool takes the exact previous cudaMemcpyAsync; dma_from_host's internal gate kept as defense in depth | [M] |
| 11 | validation window 20:29-22:00: one boot anomaly (see §5), then ZERO faults over ~95 min | [M] |
| 12 | promotion: operator order 21:5x, "Promote now"; records only, no boot, no restart | [M] |

## 2. The promoted tuple

| item | value |
|---|---|
| engine sha256 | b118f63c450853f29ab4ec32b2011bfecafab573285e498c36ef3e9b1a0d988e |
| engine pin | run/champion-pin-20261130-poolfix/rpcw-hip/strata |
| engine real path | Strata-wt-helper-ipc/build-poolfix/strata |
| source | seam carrier afb8a50553 (champion source 0c6b2dde97 + the answer_room seam's 3 hunks) + fix branch fixer/pool-zap-vs-copy-20261130 @ 7f68dd9db7 |
| helper | 9d16742d5f30e9c199989f27643ee434e7aec66407f02e5cec36355109ba57b2 (unchanged, symlinked) |
| config | prod-config-champion-20261130-poolfix.json = the seam config with only exe + trial_note changed |
| launcher | launch-prod-ud-iq3xxs-dflash-w4-q4_0-mixed.sh |
| boot env triple | STRATA_PROD_BIN=run/champion-pin-20261130-poolfix, STRATA_PROD_CONFIG=prod-config-champion-20261130-poolfix.json, STRATA_PROD_HELPER_FILL_MIB=7500 |
| serving since | 2026-11-30 20:29:15, pid 204611, supervisor generation 1 |

Identity from the boot's own lines: read_window=8, pool_bytes=34359738368, helper fill 7500 MiB ->
3,934 slots / 7.32 GiB, 41 MiB free of 7,842 (the same preflight line as the 2026-11-29 and seam
boots); health ok, context 262,144. Env triple verified from /proc/204611/environ: STRATA_REFILL_STAGE_ALL=1,
STRATA_STAGE_TRIM=1, STRATA_COLD_FILL=3, STRATA_POOL_READ_WINDOW=8, STRATA_RAM_BUDGET_MIB=36864,
STRATA_SESSION_RESTORE_PINNED=1. [M]

## 3. Window evidence (the gate)

| readout | value | tag |
|---|---|---|
| duration | 20:29 -> 22:00 (~95 min); ~67+ min of sustained growing-context agent load | [M] |
| kernel faults after the 20:29 start | 0 | [M] |
| elog abort total | 8, unchanged (all pre-window) | [M] |
| sampler captures in the window | 6 files, 20:24-20:29, all "generation jump, no fault line" = dups of the failed boot #1; no fault address | [M] |
| old binary's expected faults in this profile | 1-6 (it faulted every 10-50 min) | [D] |
| completion probe | "window ok", HTTP 200, 2.09 s; prompt 61 tok / 45.8 tok/s, predicted 40 tok / 29.2 tok/s, draft 20 accepted 15 | [M] |
| decode A/B | 49 turns avg 29.7 tok/s (fixed) vs 26.6 tok/s (pre-fix comparable: the 19:13 generation-10 log, same agent profile) — NO regression | [M] |
| expert cache | 95.0 % hit | [M] |
| memory | 50 / 62 GiB used, 0 swap, flat | [M] |

Caveat [U]: the window is one profile on one box; the A/B is 49 turns of a live agent workload, not
a pinning benchmark, and the two legs are separated in time (the pre-fix figure is the 19:13
generation-10 log).

## 4. Rollback

One boot to the seam pin, no re-pin of any file:

  STRATA_PROD_BIN=run/champion-pin-20261130-seam \
  STRATA_PROD_CONFIG=prod-config-champion-20261130-seam.json \
  setsid nohup ./launch-prod-ud-iq3xxs-dflash-w4-q4_0-mixed.sh >> logs/rollback-boot.log 2>&1 &

Deep rollback: run/champion-pin-20261129 + prod-config-champion-20261129.json. All pairs untouched.
Per-pin reminder: run/champion-pin-20261130-poolfix/ROLLBACK.txt. [M]

## 5. The boot anomaly (named, not hidden)

The first pin, da0749c7 (built 20:08), was UNBOOTABLE: its configure omitted
-DSTRATA_ENABLE_DFLASH2=ON -DSTRATA_HAVE_DFLASH2=OFF (the box's DFlash runtime flags per the machine
facts), so the engine aborted with "dflash2: rebuild with -DSTRATA_ENABLE_DFLASH2=ON" in a supervisor
crash loop (generations 1-5). The rebuild at 20:27 from the same branch HEAD 7f68dd9db7 added the
flags and is b118f63c, the promoted sha. This was a build-configuration defect in the ops lane, not a
defect in the fix; the code, branch HEAD and the reviewed diff are unchanged. [M]/[D]

## 6. Standing watchdog

The passive sampler stays armed (pid 333724) against logs/engine-prod-champion-20261129.log and the
supervisor state; it re-attaches to each generation by itself. Fault recurrence remains the
discriminator over long runs, so leave it running. [M]

## 7. Open follow-ups

| # | item | state |
|---|---|---|
| 1 | STRATA_POOL_READ_WINDOW width (8) has never been swept on the FIXED path; 8 is carried from the 2026-11-29 promotion, not re-measured with the fix in | open [U] |
| 2 | the two plan one-liners pending in the upstream update plan | open [U] |
| 3 | the 9 ptr_guard checks unit-test the QUERY; the copy BOUNDARY is covered by code reading plus this window's zero-fault run — a GPU-free boundary test needs a runtime | accepted [S] |
