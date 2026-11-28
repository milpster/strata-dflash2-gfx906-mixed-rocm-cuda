# Memory-fault fix (2026-11-28): the three gates

Branch `helper-ipc-diet`, worktree `/mnt/srcds/Strata-wt-helper-ipc`, from `9a0fb674e3`.
CPU build only; no boot, no GPU, no `:8009`, no push.  Source for the cause:
`bench/fault-va/out/memory-fault-cause-analysis-2026-11-28.md`.

| gate | commit | default | what it does |
|---|---|---|---|
| `STRATA_REFILL_STAGE_ALL=1` | `aded7fc1d7` | **off** (bare copies) | the three pool→device copies the staged fix missed go through the cache's pinned queued ring |
| `STRATA_SESSION_RESTORE_PINNED=1` | `2998f9be26` | **off** (pageable) | the disk restore's 16 MiB blocks are page-locked and event-ordered before reuse |
| `STRATA_ARENA_MLOCK=1` | — (no code) | — | **not implemented: the pool is already mlocked unconditionally** |

## Gate 1 — STRATA_REFILL_STAGE_ALL

New `ExpertCache::dma_from_host` (`src/core/expert_cache.cpp`) keeps the bare
`cudaMemcpyAsync` by default and, gate on, stages the bytes through the existing pinned queued ring
(`ensure_queued_ring` + `queued_ring_take` + `queued_ring_record(..., stream)`; the slot's event is
recorded on the caller's stream, so it is never reused under a live copy).  Parsed by the cuda-free
`refill_stage_all_on()` in `include/strata/core/expert_cache.hpp`.

Call sites changed (each also a pin for the review):
- `ExpertCache::fill_slot` (`src/core/expert_cache.cpp`, the R4 hit-admit fill, caller
  `src/core/expert_source.cpp:5599`);
- the elastic-K/V trim refill (`src/program/generate.cpp`, the `kvg_trim` lambda, was the bare
  `cudaMemcpyAsync(..., nullptr)`);
- the `PeerExperts::adapt` swap fill (`src/core/peer_experts.cpp`).

Tests: the knob matrix (unset/empty/`0`/garbage off; any truthy integer on) is in
`tests/core/expert_cache_ring_pick_test.cpp`.  The staged copy itself needs a device.

## Gate 2 — STRATA_SESSION_RESTORE_PINNED

`RegionStream` (`src/core/conversation_file.cpp`) now, gate on: `cudaHostRegister`s each 16 MiB
block when it is allocated (first block in the constructor, the lazy second in `second()`; a refused
registration warns once and leaves that block pageable), and gives each block a `cudaEvent` on the
thread's private copy stream.  `record_block(cur)` runs after the sink returns (all copies it queued
are ordered), `wait_block(nxt)` runs before the read-ahead `pread` writes into that block again.
Gate off: no registration, no events, no waits — today's pageable queued path.

Parser: `include/strata/core/session_restore_knobs.hpp` (cuda-free); matrix in
`tests/core/conv_cache_knobs_test.cpp`.  The pinning/event path needs a device;
`conversation_copy_streams_test` is the HIP-side test and was **skipped** on this CPU lane.

## Gate 3 — STRATA_ARENA_MLOCK: source/note disagreement (no code)

The cause note says the knob "exists, default off" and cites `pin_budget.hpp:146-156`.  The source
does not contain `STRATA_ARENA_MLOCK` anywhere (`grep -r` over `src/` and `include/`); the only
mention is a comment at `src/core/ram_pool.cpp:237`.  The RAM pool is **already fully mlocked**
unconditionally: `ram_pool.cpp:256-268` mlock()s the whole anonymous mapping in bounded steps before
any lease is handed out, and `stats.locked_bytes = pool_bytes` on success.  The existing A/B knob for
the pool is `STRATA_POOL_NOHUGEPAGE` (`ram_pool.cpp:240-253`).  A new default-off gate would therefore
be a no-op lever.  **Decision needed from the parent/operator if a non-locked arena arm is wanted**:
that is a code change (make the mlock conditional), not a knob addition.

## Validation the parent's windows must run

From the cause note §5-§6 (the two shapes that actually faulted, plus the standing control):
1. **decode shape** — a ≥30k-context request generating ≥600 tokens at **<200 MiB free VRAM**
   (the 01:09:58 shape), 4 boots; `STRATA_PTR_GUARD=1` on this arm (no pool pointer may reach a copy
   source), memory ledger beside every leg.
2. **restore shape** — a **≥40k-token disk restore, ≥3 restores per boot** (the 01:30:10 shape).
3. **standing control** — the dec144k cold read (the prefill band unchanged).
Pass = 0 faults per shape per arm; run the gates on their own arms against the off arm.

## Pins

Batch 3's journal pins still hold on this tree except where noted here; this change moved:
`moe_combine` unchanged; the gate-1 call sites shifted only within their functions
(`expert_cache.cpp` `fill_slot` copy block, `generate.cpp` `kvg_trim`, `peer_experts.cpp` `adapt`), and
`conversation_file.cpp`'s `RegionStream` grew its pin/event members.  The cause note's
`conversation_file.cpp:1744-1798` and `conversation_copy.hpp:154-166` were re-read and match.

## Evidence

`build-906/strata` sha `4ee94e32fd…` (batch-3 repair) → `e30958de65…` (gate 1) → `1b87d53008…`
(gate 2).  `ninja -C build-906 strata` exit 0 after each.  Focused suite: `conv_cache_test`,
`conv_cache_knobs_test`, `slot_history_test`, `expert_cache_ring_pick_test`, `prefill_plan_test`,
`share_rules_test`, `pipeline_chunks_test` — results below in the commit.  ldd unchanged.
