# Refusal instrument 2026-11-29 — reachable only by boot flag, not by workload

Operator released the residue ("go", 20:0x). Item 2 recon complete (two explorer passes, 20:2x-20:4x).

## The instrument

dump_pool_at_refusal (generate.cpp:3800-3816, in the champion source /mnt/srcds/Strata-wt-merge
= main; symbol absent from the stale main tree): one ASCII fprintf(stderr) + fflush, guarded by
g_pool_expert_store != nullptr; prints usable/pinned/lent/ring/free/largest_free +
capacity/scratch/resident_pairs/hits/misses/evictions/err. ASCII only — survives the elog
tr -d '\0'. Six call sites (22133, 22261, 22269, 23431, 23846, 24788), all refill-failure hooks:
it fires when refill()/refill_issue()/managed lent refill returns false, for a pool refusal that
means acquire() = std::errc::no_buffer_space (pool_expert_store.cpp:270, ram_pool.cpp:338 —
first-fit found no range of blob_bytes 2.54 MiB). Also fires on non-pool refill errors with
healthy pool numbers (a false-positive class, generate.cpp:3800-3812).

## Why it never fired — reachable only by boot flag (read + measured)

- g_prompt_lent_bytes is a file-STATIC, BOOT-ONLY value (generate.cpp:3790, 12632-12639): the
  loan is ONE fixed region per lending stage (top cache slots lend_first..slots, generate.cpp:932-933,
  12660), reused and refilled every chunk — never per-request, never cleared, no workload can
  inflate it (only --prefill chunk sizes / STRATA_SPLIT_RING, generate.cpp:12639, 11456).
- Concurrent prompts are COALESCED, not given a second loan set: BCO reads waiting prompts in the
  same layer-major pass (generate.cpp:17237-17239); misses serialise under the store mu_ unless
  STRATA_POOL_READ_WINDOW unlocks 8 concurrent miss reads (pool_expert_store.cpp:117-135, 313-353).
- The promoted prod config passes no --batch/--slots/parallel: the server asks 0 slots, the engine
  reports batch_slots=0, serving is one-at-a-time FIFO (prod-config-champion-20261129.json args;
  server.py:1424-1429, 1215).
- Measured from the live champion log (logs/engine-prod-champion-20261129.log): usable 31.98 GiB;
  lent 14.89 (CUDA0 7.45 + CUDA1 7.44, 7776 slots) + ring 1.90 + blob ~0 + slack floor 325 MiB ->
  cap 14.86 GiB, filled 7879 pairs, 0 refused. After fill: pins 14.86 + lent 14.89 + ring 1.90 =
  31.65 of 31.98 — headroom 325 MiB BY CONSTRUCTION (generate.cpp:17248-17251). A second lent set
  would need +14.89 GiB -> 46.54 vs 31.98, ~14.6 GiB over: impossible.

## Verdict

On the promoted tuple the instrument cannot fire through the serving path, by design: the
refusal precondition (non-evictable demand beyond the pool) is excluded by the boot-time loan
plan and the cap formula, and no request pattern reaches it. The unit tests cover the refusal
construction itself (store test 5 "live borrower blocks second admission", 193 checks; cache test
7 "full-pool alloc refused with live borrower", 132 checks) — what is untested is only the dump
firing in a live boot. The only levers that could fire it live: a boot with --batch > 0 (the
untraced cache_.acquire_parallel eviction/fragmentation branch may refuse at largest_free < blob)
or a larger --prefill/ring (real lent/ring above the boot-captured value), or an engine-direct
batch driver that also raises the loan. Any of those needs an operator-approved window with a
non-prod boot config.

## Disposition

Presented to the operator: (a) a boot-flag leg in a window (~30-60 min: trial boot with --batch 2
or inflated ring, fire the dump once, verify readability, restore prod), or (b) close as
unreachable-by-design with this record. Unit-level coverage stands either way.

CLOSED by the operator (20:4x, "Close it"): option (b) — unreachable-by-design on the promoted
tuple, unit-level coverage stands, no window spent.
