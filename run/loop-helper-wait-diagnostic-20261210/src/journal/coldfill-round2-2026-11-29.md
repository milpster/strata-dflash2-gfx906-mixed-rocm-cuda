# cold-fill round 2: the sized cap is the fix (2026-11-29, 10:51-11:41)

Window: bench/fault-va/out/coldfill-round2-2026-11-29/ (report at bench/fault-va/out/coldfill-round2-2026-11-29.md,
main tree 1038108a4f). Engine 6bb8a506 (this branch, 0d0fa01a3f + 0c6b2dde97), helper 9d16742d. Five legs,
one boot each, guarded boots (WANT_SHA, sha asserted from /proc/PID/exe, 5/5), :8009 only.

## results [M]

| leg | knobs | cold wall s | read tok/s | gen tok/s | CUDA0 disk GiB | CUDA1 disk GiB |
|---|---|---:|---:|---:|---:|---:|
| O0 old 87d26778 | none | 465.64 | 325.3 | 28.9 | n/a (no gpu= field) | n/a |
| R0 new control | none | 389.67 | 391.6 | 31.9 | 322.39 | 268.90 |
| R1 evictable pins | COLD_FILL=2 | 366.15 | 412.4 | 30.7 | 315.45 (-2.2 %) | 273.65 |
| R2 hard pins | COLD_FILL=3 | 306.01 | 537.4 | 34.7 | 206.38 (-36.0 %) | 187.74 (-30.2 %) |
| R3 R2 + window 8 | =3, WINDOW=8 | 265.93 | 586.1 | 42.5 | 202.19 (-37.3 %) | 198.49 (+5.7 % vs R2) |

- The AB reproduces: old -> new, default path only, -16.3 % wall / +20.4 % read / +10.4 % gen.
- R1 survives but its pin is evicted by chunk 3 (chunks 3-9 byte-identical to R0); it realised 6.95 GiB of
  its 14.88 GiB fill as hits. Evictable pins = liveness, not a lever at this pool size.
- R2 keeps 14.75 GiB of hits on every chunk; the same tuple at 18.15 GiB died last window, at 14.88 it
  lives. The cap formula (usable - lent - ring - blob) is what separates them: 29.77 + 1.90 = 31.67 < 32.00.
- The cap that bound was 14.86-14.88 GiB, not 16.8: Prefill::ring_slots_for on a 16,384-token chunk is
  ~192 slots per lending stage, charged on both stages (1.90 GiB). The review's 0.31 GiB ring was one card.
- R3 adds -13.1 % wall and +9.1 % read on R2 with CUDA1 disk +5.7 % (duplicate misses, inside the +8 % bar).

## notes for the next sizing

- No refusal anywhere, so the new pool dump has not yet printed once: the [D]->[M] conversion for the
  failure arithmetic is the two-size comparison, not a dump.
- If durable hits from an EVICTABLE pin are ever wanted, the pool must hold the pin plus the chunk demand
  (a pin that is evicted in chunk 1 buys ~2 %); the harm free-pin policy would be "evict unpinned first,
  pins only as last resort" - not implemented, not measured.
- R2/R3 log an extra 534-token tail chunk (1,174/600 experts) that R0/R1 do not; +1.44 GiB acquired,
  +0.13 GiB disk on R2. Prefill tail plan, not a different prompt (same sha).
- R3's warm row is 37.4 s vs 16.8: a 535-token re-read at 9.65 s plus a 534-token chunk 10 in the warm
  slice. Unexplained in full; no verdict rests on it.

## build and hardware

Engine builds unchanged from the fix commit: gfx906 6bb8a506 (ldd = rocm-6.1.0 hipblas/hip, xnack
rocblas), CUDA 381fa4c9. Box state: swappiness 1, 40 GiB disk free after the cache clear; min_avail
13.1-13.5 GiB and swap 3.05 GiB flat on every leg (no pressure on the fill arms).

Champion restored 11:43: 87d26778, helper 3,934 slots / 7.32 GiB / 67 MiB free, 0 faults, "2 + 2 = 4".
