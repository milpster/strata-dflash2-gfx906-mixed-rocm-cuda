# cold fill: evictable pins, sized cap, refusal dump (2026-11-29)

Source: oracle review of the cold-fill window (bench/fault-va/out/review-tg-ab/review-coldfill-window-2026-11-29.md,
b59aae3e68, main tree). Code + builds only; no boots, no GPU work, nothing on :8009.

## the failure the window measured ([M] text, [D] arithmetic)

F2 (fill + pin) died on the post-prompt final refill: `refilling a lent slot failed: No buffer space available`,
HTTP 400, engine exit 1. Boundary peak = pin 18.15 GiB + the prompt's lent set 14.89 GiB (7.45 CUDA0 + 7.44 CUDA1)
= 33.04 GiB against 32.00 GiB usable. The refill is the act that hands the loans back; it lifts them one part at
a time while the pin stays whole, so the acquire finds no free range. During prefill the cache's own entries were
the victims and the loop succeeded; at the boundary the victims' ranges are still lent and `lru_.erase` drops only
a reference. It is not the decode working set and not the 2,048 MiB slack (13.85 GiB was free; 2,048 was the cap
subtraction). The refusal diagnostic printed 0 times in all four legs - it sat on the copy path, not on this refill.

## the fix (0d0fa01a3f)

- Evictable pins, STRATA_COLD_FILL=2: PoolExpertStore::preload no longer keeps a second lease in pinned_ (the
  cache entry's lease is the pin's only reference), and the eviction scan takes `pinned` entries unless they are
  hard pins (`!it->pinned || it->evictable`). A pin evicted under pressure is simply re-read on its next use, so a
  full pool can never refuse the request path.
- STRATA_COLD_FILL=3 keeps the old arm (lease held in pinned_, eviction skips it) so a pin that cannot be taken
  back stays measurable against the evictable one at one size.
- Cap: `usable - lent_set - ring - blob_max`, printed at boot with each term beside requested/floor/effective.
  lent_set and the ring slot count are captured where the loans are sized (g_prompt_lent_bytes / _ring_slots /
  _lend_parts in generate.cpp). On the F2 tuple the terms are 32.00 - 14.89 - 0.65 (both cards' rings) - 0.003 =
  ~16.45 GiB; the review's 16.8 charged one card's ring. STRATA_COLD_FILL_SLACK_MIB still reserves further and
  now defaults to 0, STRATA_COLD_FILL_MAX_MIB still caps, and the stager's transient floor stays the minimum.
- Every refill refusal now calls dump_pool_at_refusal(): usable, pinned, lent, ring, free, largest free block,
  plus capacity/scratch/resident/hits/misses/evictions and the error text. Pool::largest_free_bytes() separates
  fragmentation from exhaustion. Sites: the prompt's four refill deaths and the managed lent-slot refill (whose
  old print now routes through the same function).

## CPU checks

build-906: pool_expert_cache_test 132 checks 0 failures, pool_expert_store_test 193 checks 0 failures.

## builds

gfx906 (machine-facts configure, DFlash2 pair): build-906/strata sha256
6bb8a5067b8d2ae5e5086ee6a33e44c82c7fb45b68bacd4d25a8beb3a6bf5fbf. ldd:
libhipblas.so.2 -> /opt/rocm-6.1.0/lib, libamdhip64.so.6 -> /opt/rocm-6.1.0/lib,
librocblas.so.4 -> /home/srcds/rocm-gfx906-xnack/lib (the expected set, no misbuild).
CUDA side (build-cuda-check, sm86, shared files only): the **CUDA engine** build-cuda-check/strata
sha256 381fa4c9e7203cf701ee1888f25dd75b624626251e763a3baab7484087264be1; the CUDA
**strata-expert-helper** rebuilt in the same check is
0fe065967c1ce6b9ae7c01c437e0a8f3b2fe912c7a24bd9002f8ef95007ef91f and was never promoted.
(Corrected 2026-11-29: this line previously read "...381fa4c9..., strata-expert-helper rebuilt", which
conflated the engine's digest with the helper's rebuild. The helper prod and every round-2/3 leg ran is
9d16742d.)

Both binaries carry the new boot line ("lent %.2f + ring %.2f + blob %.2f GiB reserved"), the arm label and the
refusal dump string (checked with strings).

## round 2

Harness in the main tree: bench/fault-va/out/coldfill-round2-2026-11-29/ (make_configs.py R0-R3, run_leg.sh,
extract.py keyed on per-chunk disk bytes, plan.md). Not booted here - the parent runs it.
