# 2026-11-27 - the gfx906 refill staging path (root cause of the pool fault)

## Measured

With `STRATA_REFILL_BLOCKING=1` present, a boot faulted at 1,785,856 bytes into
a 2,176,000-byte blob of a `generate:refill.lease_fill ... fill=blocking` line.
The GPU was reading the pool mapping during the fill.

## Cause

The box compiles with `-DSTRATA_HIP_GFX906` and NOT `-DSTRATA_USE_HIP`.  Every
guard that selected the pinned-staging path read `#if defined(STRATA_USE_HIP)`,
so on gfx906 `fill_slot_blocking` compiled the direct `cudaMemcpy(dst, host_blob)`
branch, `blocking_staging_` was never allocated (both open() callers and
ensure_blocking_staging were in the same guard), and the queued fills
(`fill_slot_queued`, `fill_slot_queued_parts`) copied straight from the pool.

## Fix

- Guards at expert_cache.cpp:549 (ensure_blocking_staging), :747/:785 (both
  open callers), :803 (close) and :917/:946/:1005 (blocking/queued/parts) now
  read `#if defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906)`; the header's
  private members use the same condition.  CUDA's `#else` bodies are untouched.
- The queued path stages through a small ring of pinned host buffers (one blob
  each, depth STRATA_REFILL_RING default 8), memcpy's the blob into a slot,
  enqueues the H2D copy from that slot and records an event; a slot is reused
  only after its event completes.  Ring freed in close().

## Cost

blob 2,176,000 B: blocking staging 2,176,000 B (2.08 MiB) allocated once at open;
ring 8 x 2,176,000 = 17,408,000 B (16.60 MiB) allocated once, lazily, on the
first queued fill.  Total ~18.68 MiB pinned per cache.

## Verified / not verified

Verified from the preprocessed output with the build's own flags: the staging
body and the ring body are compiled now, and were absent before (same flags).
Unverified without a boot: the ring's event/stream ordering and the copy itself.
`fill_slot` (the caller-supplied-stream variant) still copies from its source
directly and is outside this change.
