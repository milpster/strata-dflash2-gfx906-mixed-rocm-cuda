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

## Round-2 repair (oracle R1-R8)

- **R1 (blocking, fixed):** RegionStream holds one event per block **per device** (the thread's private streams, conversation_detail::thread_copy_handles().streams); record_block records each stream on its own device and wait_block synchronizes each before the block is refilled.  A create/record failure warns once per block (R4) instead of silently turning the gate off.
- **R2 (blocking, fixed):** the single-block walk (or a failed second-block allocation) now runs wait_block(cur) before its pread_bytes into the same block.
- **R3 (blocking, fixed):** queued_ring_take now RESERVES its slot inside queued_ring_mu_ (used_[i] = 1 before it returns), then waits on the slot's previous event with the mutex RELEASED (a record blocked on the mutex cannot deadlock it), then re-validates under the lock and re-picks if a failed record poisoned the slot meanwhile.  record is record-only (the take owns the reservation); poison, release and ensure run under the same lock (release/ensure through lock-free bodies).  The staging memcpy and the DMA run between take and record on a slot no other take can select, so the token thread (fill_slot) and the generate thread (kvg_trim, fill_slot_queued_staged) cannot share a staging buffer.
- **R4 (fixed):** the pin warning is per block (pin_warned_[2]) and the event-record warning is per block (record_warned_[2]).
- **R5 (named residual):** ForesightSwap::fill_loop (src/core/expert_source.cpp:7577) still DMAs from a pool blob; prod reports "0 copies" every request, so it is not the observed fault and is **not** gated here.
- **R6 (fixed):** dma_from_host caches the gate in a function-local static.
- **R7 (named):** at generate.cpp:11589-11597 the bare copy's error used to surface at the later cudaDeviceSynchronize; it now returns false from the enclosing lambda (success path identical).
- **R8 (fixed):** ~RegionStream synchronizes each block's events before destroying them.

## Round-4 repair (oracle F1/F2)

- **F1 (blocking, fixed):** the ring state is now three-valued: 0 free, 1 RESERVED by a take that has not recorded yet, 2 IN FLIGHT (recorded; its event must complete first).  `queued_ring_pick` skips poisoned and reserved slots; an in-flight slot is pickable and its take waits on the event before staging.  A reserved slot is never picked - even with an older, completed event - so two takes cannot share one staging buffer.  `record` sets 2 after a successful record; `poison` leaves the state as it is.  The ring-pick test has the reserved and in-flight rows.
- **F2 (blocking, fixed):** `ensure_queued_ring` sizes the ring ONCE to `max(bytes, blob_)` and refuses any grow while a slot is reserved or in flight (fail closed); the release path waits only on state-2 events, so a reserved-but-unrecorded slot can never be freed under a live memcpy/DMA.

## Round 5 — the validation regression (2026-11-28 window)

The fault-validation window (bench/fault-va/out/faultval-report-2026-11-28.md) proved gate 2 deterministically corrupts the first decode after a ~48k disk restore: 4/4 attempts on both gates, 2/2 with gate 2 alone; gate 1 alone and gate-off decode cleanly.  The engine line: restored 47972 tokens (checkpoint), then non-finite logits (#879) at position 47972 (row 0) - exactly the mounted prefix.

**Root cause (source):** RegionStream::stream() (src/core/conversation_file.cpp) is called once per REGION and every call starts again at buf_; the previous region's LAST block was recorded but never waited for, and the first pread of the next region overwrote buf_ while its queued H2D copy still read it.  With gate 2 OFF the blocks are pageable, and WITH HSA_USERPTR_FOR_PAGED_MEM=0 the driver stages such an H2D effectively synchronously at enqueue - the old code was safe by accident, ONLY in that runtime state (the validation configs all derive from prod-config-staged-fix-20261127.json, which sets the variable to 0; port_ab_boot.sh's env -u leaves it unset).  cudaHostRegister (gate 2) makes the copy truly asynchronous, so the same code corrupts the K/V at every region boundary, which is the mounted prefix -> #879.

**F3 (round 6, fixed):** the ordering is now independent of the pin gate.  `pin_` (STRATA_SESSION_RESTORE_PINNED) registers the blocks; `order_` (record + wait) is on when pin_ is on OR HSA_USERPTR_FOR_PAGED_MEM is unset/empty/non-zero/garbage - an explicit "0" with the gate off is the only unordered arm (the byte-identical default).  Truth table in conv_cache_knobs_test section 8b.  Note for the re-validation runbook: the regression was caught by the validation window, not by the CPU tests, because the test models the reuse RULE rather than RegionStream itself.

The leading hypothesis (a stream missing from the per-device event set) is NOT what the source shows: copy_nonblocking queues on private_stream() for the thread and the current device (src/core/conversation_copy.hpp:89-105), and record_block walks that same thread_copy_handles() set.  The device set was complete; the wait that was missing is the stream() ENTRY refill.

**Fix:** wait_block(cur) before the first pread_bytes() in stream() (src/core/conversation_file.cpp, the first-block path), so a new region never refills a block a copy still reads.  Gate 2 stays default off; the off path is unchanged.  Test: conversation_copy_streams_test section 4 models the reuse rule with a cudaHostRegister-ed block and the event wait (device-gated; skips with exit 77 on this CPU lane).

**Re-validation (required):** re-run the ON and gate-2-only restore arms at the 48k shape (3 restores per boot, both stages) and require clean decode (no #879) plus 0 faults; gate 1 stays exonerated.  The gate-off and PIN controls are unchanged.

## Evidence

`build-906/strata` sha `4ee94e32fd…` (batch-3 repair) → `e30958de65…` (gate 1) → `1b87d53008…`
(gate 2) → `51d08ca136…` (round-2 repair) → `21ceaab8b1…` (round-3 repair) → `69ac59a4eb…` (round-4 repair) → `d532c0e38d…` (round-5 regression fix) → `f7cd2f81b2…` (round-6 F3).  `ninja -C build-906 strata` exit 0 after each.  Focused suite: `conv_cache_test`,
`conv_cache_knobs_test`, `slot_history_test`, `expert_cache_ring_pick_test`, `prefill_plan_test`,
`share_rules_test`, `pipeline_chunks_test` — results below in the commit.  ldd unchanged.
