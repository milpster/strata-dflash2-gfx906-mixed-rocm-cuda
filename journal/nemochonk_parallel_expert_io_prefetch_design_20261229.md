# NemoChonk parallel streamed-expert I/O — design v2.3 (2026-12-29)

Read-only design lane. Nothing built, booted, staged or committed. Prod 8009 untouched.
Repo /mnt/srcds/land-nemochonk/merge, branch nemochonk-merge. The baseline for every arm is
**478a4f1358** (v1 said 7f0f686221, which is its parent). HEAD has since moved to **e392473b83**
("[Engine] add opt-in rocBLAS tuning table for NemoChonk prompt GEMMs"), which touches only
nc_kernels.cu and nc_rocblas_tuning.hpp; **nc_engine.cu and nc_gguf.hpp are unchanged**, so every
line citation below was re-verified against the current tree.

Scope: remove the serial, blocking expert-weight reads in the cold stage of prefill.
Quality-neutral: same bytes, same kernels, same precision, same context, same arithmetic order.
Every number is a code fact (file:line), a measured number with its source, or arithmetic labelled
as such.

Revision note (v2, after Oracle review; superseded by v2.2's order below). Two things changed the
shape of the plan at v2:

- C1+C3 (parallel read pool + early batch-0 submit) was ranked first and alone. **v2.2 demotes it to
  conditional priority 3**: A1 stats and layer-major super-chunk rev4 now come before it.
- **C2 (prefetch/ping-pong) is demoted to a separate later arm.** Its gain is bounded by
  1/max(s, 1-s), i.e. at most 2x and only at s = 0.5, while C1's gain 1/(1-s+s/k) already approaches
  that ceiling for s <= 0.5 as k grows (3.4). Leading with the weaker lever is wrong.

Revision note (v2.1, after re-reading the W1 bundle's own legs_table.csv). Three corrections that
change the numbers, not the plan:

- The ladder is now taken from **out/nemochonk_window_20261229_prefill_config_bundle_w1/legs_table.csv**
  (18 legs at the time of writing: the chunk/context ladder, the promote=0 pair, the scope24 pair,
  and the 120k leg; later work must re-read the file, not trust this count), not from the summary
  table in the layer-major journal. Volume is **MiB/token**, not MB.
- **The rchar/read split is measured** (0.87-1.19), so the page-cache hypothesis is dead and the
  read really comes off storage.
- **promote=0 cuts 21-24% of the read volume and is 10-21% slower** at chunk 8192 (3.3). That is the
  single strongest piece of evidence that the wall at large chunks is not read-bound, and it caps
  what any I/O-only change can be worth.

Revision note (v2.2, after Oracle review of v2.1). The Oracle answered the priority question and
returned five defects (d1-d5), all fixed here. The plan's order is now:

1. **A1 stats-only first** (`STRATA_NC_STREAM_STATS`, zero speed change). It yields s,
   active_MiBps, read_bytes vs rchar, and a per-phase split. Nothing else is judged before it.
2. **Layer-major super-chunk rev4** (APPROVED) is the priority-1 code change, ahead of the pool.
3. **C1+C3 parallel pool is conditional**: build it only if A1 shows s >= 0.3 or the read on the
   critical path. C2 stays a later arm.
4. **Compute track runs in parallel**: grouped MXFP4 wider groups, dp4a, and the dense-F32 /
   rocBLAS tuned-table producer. `has_bf16_tc` is false on gfx906, so the BF16 dense cache is
   skipped; the F32 prefill path is the live dense path. The rocBLAS table committed inert at
   e392473b83 needs its tuned-table producer.

**400 tok/s at 120k is not reachable by I/O alone.** The I/O ceiling at chunk >= 4096 is 577 tok/s
(3.5, and the measured 120k leg clears it at 638/1,009 tok/s), the measured read share is 7-23% of
the wall and 10.5% at 120k (3.3), and the remaining 2-4x must come from
the compute track. The v2.x design body below (sections 1-9) is kept for when C1+C3 is built.

Revision note (v2.3, after Oracle re-review of v2.2). Three mechanical defects fixed, no change to
the plan: the ladder is now **18 legs** with the measured **l9a 120k** row (2.08 MiB/token, chunk
8192, ceilings 638/1,009 tok/s, both clear 400); the 120k point is added to 3.3 (16.63 GiB/chunk,
10.5% of the wall) and C1 is stated as **~1.1x at 120k**; the rchar/read band is widened to
**0.87-1.19** (l9a 0.876).

Out of scope for this document: the 7.91 GiB duplicate host copies and the 950 MiB VRAM reserve
(other lanes). Layer-major/super-chunk reordering is the priority-1 code change (item 2 above) and
is owned by its own lane; this document keeps the I/O pool design for when its gate opens.

---

## 1. Code facts

| fact | where |
|---|---|
| Stage = 2 buffers, index toggled once per batch | nc_engine.cu:523-536, :3387-3389 |
| Slots per buffer: clamp(32MiB/max_eb_total, max(4,top_k), 32) | nc_engine.cu:5448-5450 |
| Stage buffers pinned, charged to the host budget | nc_engine.cu:5452-5470 |
| `ev_cold_compute` created **and pre-recorded at load**; `ev_cold_copy` created at load but **not recorded there** (it is recorded per batch inside the cold loop) | nc_engine.cu:5483-5485 (create), :3435 (record) |
| Cold loop: host sync on prev compute event -> serial read -> H2D -> wait -> kernel | nc_engine.cu:3386-3453 |
| Host stall: `cudaEventSynchronize(ev_cold_compute[buf])` at the top of each batch | nc_engine.cu:3390 |
| Serial per-expert read on the engine thread, via `read_expert_blob` | nc_engine.cu:3401-3404 |
| `read_expert_blob`: resident memcpy branch, format guard, bad_alloc text, counters | nc_engine.cu:2356-2382 |
| Format guard rejects everything but MXFP4 and KQUANT | nc_engine.cu:2361-2367 |
| Counters incremented per **non-resident** expert, inside the reader | nc_engine.cu:2376-2379 |
| `gguf_read_one_expert`: two ranges, up then down; MXFP4 path allocates 2 vectors per call | nc_engine.cu:2330-2351, vectors :2338-2339 |
| 4 H2D copies on g.copy_stream, one event, compute waits it | nc_engine.cu:3427-3452 |
| Cold list ascending by expert id; **may contain resident experts** under use_pcie_cold | nc_engine.cu:2967, :3140-3144 |
| Cold list final only after this layer's router D2H | nc_engine.cu:2849, :3184-3194 |
| Guard: streamed expert with no stage fails closed | nc_engine.cu:3184-3194 |
| `pread` on shared O_RDONLY fds, chunked to completion, no shared file position | nc_gguf.hpp:717-741, fd opened :617-621 |
| `fds_` is private; only `close()` touches it | nc_gguf.hpp:713, :510-521 |
| GGUF/stores closed in unload; both streams synchronised before the free | nc_engine.cu:3709-3711, :677-680 |
| Promotion: 8 pinned slots, copy_stream, submitted after up_proj | nc_engine.cu:487, :3496-3547, :2774-2786 |
| Streamed counters counted but never printed | journal/host_ram_budget_implementation_results_20261228.md:101 |

---

## 2. Expert geometry (probed from the GGUF, this box)

Model UD-Q4_K_XL, 28 MoE layers of 40 blocks, E=512, top-10, L=768, I=4096, experts MXFP4_BLK.

| quantity | value |
|---|---|
| one range (up_exps or down_exps) per expert | 1,671,168 B = 1.594 MiB |
| ranges per expert | 2, distinct tensor bases |
| staged blob per expert, eb.total() | 3,342,336 B = 3.188 MiB (816 x 4 KiB) |
| slots per buffer | min(max(32MiB/3.19MiB = 10, 10), 32) = **10**, not 19 |
| pinned stage total | 2 x 31.9 MiB + groups/tok/wt (max_tk = 1024x10) = 64.3 MiB |
| promotion ring | 8 x 3.19 MiB = 25.5 MiB pinned |
| full sweep of all layers | 28 x 512 x 3.188 MiB = 44.6 GiB |

Correction to the v1 premise: 1.65 MiB is one of the two ranges, not the expert. The blob is
3.19 MiB, so one buffer holds 10 experts and one batch is 31.9 MiB.

Residency, from the `[nc] Host expert budget:` line of each boot:

| boot | VRAM instances | host-only | streamed | f = streamed/14336 |
|---|---|---|---|---|
| 2026-12-28 legB (journal/gpu_window_host_ram_budget_and_device_local_probe_20261228.md:868-871) | 6216 (43.4%) | 3339 | **4781** (14.88 GiB) | **0.333** |
| 2026-12-29 (run/nemochonk-probe-8010.log) | 4312 (30.1%) | 5205 | **4819** (15.00 GiB) | **0.336** |

f is not a constant: it moves with --vram-experts-gb, --vram-reserve-gb and --host-total-gb, so it is
a recorded input per boot, never assumed (7.1). The volume arithmetic in this document uses the
measured 0.333; the difference to 0.336 is negligible for it.

---

## 3. What the last window measured

### 3.1 Prefill, chunk and context ladder

Primary source, all 18 legs of the 2026-12-29 W1 bundle:
**out/nemochonk_window_20261229_prefill_config_bundle_w1/legs_table.csv** (columns `read_gib`
from /proc/diskstats and `rchar_gib` from /proc/<pid>/io, `mb_tok_read` = read_gib x 1024 / ptok,
so it is **MiB per token**). This table supersedes the summary in
journal/nemochonk_layer_major_superchunk_prefill_design_20261229.md:562-572 for two reasons: it has
every leg including the promote=0 pair, the scope24 pair and the 120k leg, and it carries the
rchar column.

| leg | chunk | promote | prefill tok/s | MiB/token | rchar MiB/token | rchar/read | wall-equiv MiB/s |
|---|---|---|---|---|---|---|---|
| l1a 8k | 1024 | 3 | 52.4 | 9.43 | 8.23 | 1.15 | 479 |
| l1b 8k | 1024 | 3 | 66.3 | 7.27 | 6.31 | 1.15 | 474 |
| l1c 16k | 1024 | 3 | 67.4 | 7.24 | 6.09 | 1.19 | 485 |
| l1d 32k | 1024 | 3 | 73.6 | 6.41 | 5.53 | 1.16 | 467 |
| l2a 8k | 2048 | 3 | 65.4 | 6.19 | 5.88 | 1.05 | 392 |
| l2b 16k | 2048 | 3 | 75.2 | 5.34 | 4.59 | 1.16 | 398 |
| l3a 8k | 4096 | 3 | 77.2 | 4.51 | 4.12 | 1.09 | 330 |
| l3b 16k | 4096 | 3 | 89.6 | 3.64 | 3.30 | 1.10 | 317 |
| l4a 8k | 8192 | 3 | 84.5 | 3.29 | 3.29 | 1.00 | 253 |
| l5a 8k ctx 262k | 8192 | 3 | 87.7 | 3.25 | 3.07 | 1.06 | 264 |
| l5b 16k ctx 262k | 8192 | 3 | 105.0 | 2.42 | 2.36 | 1.03 | 242 |
| l6a 8k | 1024 | 0 | 63.8 | 3.87 | 3.93 | 0.98 | 238 |
| l6b 16k | 1024 | 0 | 64.0 | 3.39 | 3.85 | 0.88 | 212 |
| l7a 8k | 8192 | 0 | 78.8 | 2.48 | 2.53 | 0.98 | 176 |
| l7b 16k | 8192 | 0 | 82.7 | 1.91 | 2.03 | 0.94 | 150 |
| l8a 8k scope24 | 1024 | 3 | 54.7 | 8.38 | 7.66 | 0.91 | 451 |
| l8b 16k scope24 | 1024 | 3 | 72.8 | 6.26 | 5.50 | 0.88 | 450 |
| l9a 120k ctx 262k | 8192 | 3 | 106.6 | 2.08 | 1.82 | 0.88 | 220 |

The l8a/l8b pair is the **scope24** boot (24/24/0 VRAM experts per GPU) against the 22/22/0 scope of
every other leg, so it is included for completeness but is **not** directly comparable to the
22/22/0 rows: it is a different residency split. Its MiB/token (8.38 / 6.26) falls inside the
22/22/0 chunk-1024 range (6.41-9.43), consistent with a slightly larger VRAM scope. It is the only
leg pair that varies scope, and it confirms the same warm-up shape (8.38 -> 6.26 across 8k -> 16k).

The l9a row is the **120k leg** (120,005 tokens, chunk 8192, ctx 262144, promote 3, 22/22/0, hit
59.4%, 1,134.8 s wall). It is the same config as l5b (chunk 8192, ctx 262144, promote 3) but a
**different boot** (b9_120k vs b5a_ctx262144), so the 2.08 vs 2.42 MiB/token gap mixes depth with
boot; it is not a same-boot pair. Its rchar/read is 0.876, the low end of the band.

Both volume columns are the /proc/<pid>/io delta taken **around the curl only** (run_leg.sh:19-38),
so they contain no model load. The l1a -> l1b drop (9.43 -> 7.27 MiB/token) is promotion warm-up:
the same boot's hit% rises 76.5 -> 88.7 between the two legs, so the promotion ring filled during
l1a and l1b then served more experts from VRAM. **Only same-depth, same-chunk legs are comparable**,
and even those differ by 1.27x (66.3/52.4).

Four facts that drive the design:

1. **Within-boot spread is 1.27x** (l1a 52.4 vs l1b 66.3, same boot, same chunk, same config), and
   the mechanism is promotion warm-up, not random noise. One leg per arm proves nothing; every key
   arm needs a repeat and a warm repeat (7.1).
2. **MiB/token falls 9.43 -> 1.91** as chunk, context and promote change. That trend is the one the
   volume model rests on, because it is a ratio of a large read to a large token count. It is the
   number that decides whether 400 tok/s is reachable (3.5).
3. **rchar/read is 0.87-1.19, i.e. the process asks for essentially what the device delivered.**
   So there is **no large page-cache saving in these legs**: the read is really coming off storage.
   This kills the "part of the volume must be served from page cache" hypothesis in v1, and it
   means the measured MiB/token is a storage figure, not a cache-inflated one. The low end is the
   120k leg l9a at 0.876 (213.5/243.6); the 1.15-1.19 amp on the chunk-1024 legs is the only
   abnormal value: the device delivered 15-19% more than the process requested, which is readahead,
   and it is the one place a readahead policy could still be tuned.
4. **The engine's wall-equivalent read rate never exceeds ~0.51 GB/s** (l1c, 485 MiB/s), while the
   disk does 2,098 MiB/s at 4 threads (3.2). The gap is 4.3x-14.0x against that rate depending on
   setting (3.3), and C1 is the change that can move it.

### 3.2 Disk reality (measured, this box, this drive)

| configuration | rate |
|---|---|
| 1 thread, expert-pattern pread | 1.39 GB/s (1,326 MiB/s) |
| 4 threads, expert-pattern pread | 2.2 GB/s (2,098 MiB/s) |

Drive: WDC PC SN530 SDBPNPZ-1T00-1114, 1 TB, on /dev/nvme0n1p2
(/sys/block/nvme0n1/device/model; df -h /mnt). Measured by this lane on 2026-12-29 with
out/nemochonk_io_investigation_20261229/idle_disk_read_scaling.py, which preads the real
1,671,168-byte expert ranges of three MoE layers in shuffled order at 1, 2, 4 and 8 threads after
POSIX_FADV_DONTNEED. **The script's stdout was not persisted to a file**, so these two numbers are a
lane measurement, not a journaled one: re-run the script inside the window and record its output
before any arm is judged on them. The 2,098 MiB/s ceiling used in 3.5 and 4.4 depends on that
re-run; until it is logged, treat the 4-thread ceiling as provisional.

The old 350 MiB/s figure was read from inside the engine under load; the bare drive does 2.2 GB/s at
4 threads, so the engine (or its read pattern) is part of the limit. Extra workers beyond 4 buy
little (1.39 -> 2.2 GB/s from 1 -> 4 threads). v1's "1800 MiB/s from 4-8 workers" is withdrawn; the
numbers to design against are these two.

### 3.3 The read's share of the wall, per chunk

`MiB/token x tok/s` is the read volume per second of wall: the rate the engine sustains while also
computing (3.1's last column). Its reciprocal view is what prices C1. Per **chunk**, using each
leg's own wall divided by its chunk count (all from legs_table.csv):

| leg | read per chunk (GiB) | at 2,098 MiB/s | chunk wall | share if the read ran at drive speed |
|---|---|---|---|---|
| l1a chunk 1024, 8k | 9.43 | 4.6 s | 20.2 s | 23% |
| l1b chunk 1024, 8k | 7.27 | 3.5 s | 15.7 s | 23% |
| l1d chunk 1024, 32k | 6.41 | 3.1 s | 14.1 s | 22% |
| l2b chunk 2048, 16k | 10.68 | 5.2 s | 27.5 s | 19% |
| l3a chunk 4096, 8k | 18.03 | 8.8 s | 55.9 s | 16% |
| l3b chunk 4096, 16k | 14.54 | 7.1 s | 47.1 s | 15% |
| l4a chunk 8192, 8k | 26.29 | 12.8 s | 106.2 s | 12% |
| l5b chunk 8192, 16k, ctx 262k | 19.41 | 9.5 s | 82.2 s | 12% |
| l7b chunk 8192, 16k, promote 0 | 15.27 | 7.5 s | 104.2 s | 7% |
| l8a chunk 1024, 8k, scope24 | 8.39 | 4.1 s | 19.0 s | 22% |
| l8b chunk 1024, 16k, scope24 | 6.26 | 3.1 s | 14.3 s | 21% |
| l9a chunk 8192, 120k, ctx 262k | 16.63 | 8.1 s | 77.5 s | 10.5% |

Read per chunk is `read_gib / (ptok / chunk)` in GiB, the same unit as the CSV's `read_gib`; the
drive-speed time is `GiB x 1024 / 2,098` seconds, and the share is that time over the leg's own
`wall_s / (ptok / chunk)`. (v2.1 mixed decimal GB with GiB here and was 5-8% off.)

**The measured 120k point is the low end of the band.** l9a reads 16.63 GiB per chunk, 8.1 s at
2,098 MiB/s inside a 77.5 s chunk wall: **10.5%** at drive speed (16.6% at 1,326 MiB/s). So C1's
gain at 120k is only **1.09x at k = 4.3 and 1.11x at k = 14** — not the 1.21x-1.87x the 8k-16k rows
suggest. The 7-23% band still holds (10.5% is inside it), but the 120k leg sits at its low end.

Two conclusions, both load-bearing:

- **The read could occupy only 7-23% of the wall even at full drive speed.** That is the hard
  ceiling on any I/O-only change: **1/(1-s) puts C1's best case at ~1.08x-1.30x** on these legs,
  before k is even considered. It is also why the wall-equivalent rate (150-485 MiB/s) must never be
  read as a bandwidth: it is a volume divided by a wall it shares with 77-93% compute.
- **The volume per token is not the limiter at large chunks.** At l5b the volume is 2.42 MiB/token,
  19.41 GiB per chunk, which needs 9.5 s at drive speed inside an 82.2 s wall. So ~73 s per chunk is
  wall that no I/O change touches, and that is where 105 tok/s at 262k actually goes.

**The promote=0 legs cut read volume and got no speed, which is the most important row set here.**
The clean pair is same-ctx, same-chunk, only promote differs (ctx 262144, chunk 8192):

| legs | promote | MiB/token | tok/s |
|---|---|---|---|
| l5a / l5b | 3 | 3.25 / 2.42 | 87.7 / 105.0 |
| l7a / l7b | 0 | 2.48 / 1.91 | 78.8 / 82.7 |

promote=0 reads **24% / 21% less per token and is 10% / 21% SLOWER**. The l6a/l6b pair (chunk 1024,
promote 0) is not clean because that boot also changed ctx to 262144, so it is excluded from the
argument. The mechanism is in the boot lines (`Host expert budget:` line, b7 vs b4 engine log,
both at the same 16.15-16.20 GiB host budget): promote=0 puts **5,205** experts in the host arena
against **3,698** for promote=3, and streams **4,819** against **6,732**. Fewer experts are read
from disk, but the ones that are not read now execute through the slower host path, and **that cost
outweighs the read saving.** The promotion ring is the thing that makes a streamed expert cheap on
its second use, which is exactly the residency lever 3.3 says this document does not touch.

So the honest reading is the opposite of v1's: at chunk 8192 the wall is not read-bound, and cutting
1.4x of the read volume bought nothing. This is the strongest single argument for C1 being a modest
win rather than the path to 400 tok/s, and it is why A1's `read_share_pct` is the gate on all
further I/O work.

### 3.4 Why prefetch is demoted (no FLOP estimates needed)

Let R be the time the read takes today (serialised), C the compute time, W = R + C the chunk wall,
and s = R/W the read share. Then:

- **C1 (parallel read, k times faster)**: W' = R/k + C, gain = 1 / (1 - s + s/k).
- **C2 (overlap read with compute)**: W'' = max(R, C), gain = 1 / max(s, 1-s).

C2's gain is therefore **bounded by 2x, reached only at s = 0.5**, and it is 1/(1-s) for s < 0.5 and
1/s for s > 0.5. With s in the measured band (3.3: the read is 7-23% of the wall at drive speed,
10.5% at the measured 120k point, and s >= that because today's read is slower than drive speed):

| s | C2 gain = 1/max(s,1-s) | C1 gain at k = 4.3 | C1 gain at k = 14.0 |
|---|---|---|---|
| 0.07 | 1.08x | 1.06x | 1.07x |
| 0.23 | 1.30x | 1.21x | 1.27x |
| 0.50 | 2.00x | 1.62x | 1.87x |
| 0.70 | 1.43x | 2.16x | 2.86x |
| 0.90 | 1.11x | 3.23x | 6.09x |

Two things follow, and they are the whole demotion argument:

- **For s <= 0.5, C1 approaches C2's ceiling as k grows** (C1's gain tends to 1/(1-s) = C2's gain),
  so a fast enough pool captures most of what overlap would give, without a second staging buffer,
  without the event bookkeeping, and without touching the copy ordering.
- **For s > 0.5, C2 is strictly worse than C1** (1/s < 1/(1-s+s/k) for any k > 1), because
  overlapping a read that dominates the wall only hides the small compute part.

So C2 is worth an arm only after A1 shows s in the 0.3-0.5 band, where its 1.3x-2.0x is not already
captured by C1. Leading with it would be leading with the weaker lever.

### 3.5 The 120k / 400 tok/s target

Ceiling = drive rate / volume per token, in MiB throughout, with the measured 1,326 MiB/s (1
thread) and 2,098 MiB/s (4 threads) from 3.2 and the measured volume ladder from 3.1:

| leg (MiB/token) | ceiling at 1,326 MiB/s | ceiling at 2,098 MiB/s |
|---|---|---|
| l1a chunk 1024, 8k (9.43) | 141 tok/s | 222 |
| l1b chunk 1024, 8k (7.27) | 182 | 289 |
| l1d chunk 1024, 32k (6.41) | 207 | 327 |
| l2b chunk 2048, 16k (5.34) | 248 | 393 |
| l3a chunk 4096, 8k (4.51) | 294 | 466 |
| l3b chunk 4096, 16k (3.64) | 365 | **577** |
| l5b chunk 8192, 262k (2.42) | 547 | 865 |
| l7b chunk 8192, 16k, promote 0 (1.91) | 695 | 1,099 |
| l9a chunk 8192, 120k, ctx 262k (2.08) | 638 | **1,009** |

The l7b row is the highest ceiling among the 8k-16k rows and it is the **slowest** leg at chunk
8192 (82.7 tok/s). That is the whole point of 3.3's promote finding: a ceiling is not a forecast.

Caveat that must travel with this table: **every volume above except l9a is an 8k-32k leg**, and
the volume falls with depth (l1a 9.43 -> l1d 6.41 at the same chunk and config). The 120k leg l9a
is now measured directly at 2.08 MiB/token (chunk 8192), lower than its 16k sibling l5b (2.42), so
the 120k ceilings are **higher** than the 8k-32k rows suggest: 638 tok/s at 1,326 MiB/s and 1,009
at 2,098 MiB/s, **both clear 400**. Note l9a is a different boot (b9_120k) from l5b
(b5a_ctx262144): same config, not same boot, so the 2.08 vs 2.42 gap mixes depth and boot.

The scope24 pair (l8a 8.38, l8b 6.26 MiB/token) is deliberately **not** in this table: it runs a
different residency split (24/24/0 VRAM experts per GPU vs 22/22/0), so its volume would price a
configuration the other rows do not use. Its ceilings would be 158/250 (l8a) and 212/335 (l8b)
tok/s at 1,326/2,098 MiB/s; they are recorded for completeness, not as target rows.

The l1a -> l1b drop (9.43 -> 7.27 MiB/token, 52.4 -> 66.3 tok/s) is **not** load and **not** noise:
run_leg.sh takes the /proc/<pid>/io delta around the curl only, so no load is in these numbers. The
engine line shows hit% rising 76.5 -> 88.7 across the two legs of the same boot, i.e. the promotion
ring filled during l1a and l1b then served more experts from VRAM. That is a warm-up effect, and it
is why 7.1 requires two boots per arm and a warm repeat.

Answers to the Operator target:

- **400 tok/s at 120k is inside the I/O ceiling at chunk >= 4096 and outside it at chunk 1024.**
  At chunk 1024 the ceiling is 222-290 tok/s even at the 4-thread rate; at chunk 4096/16k it is 577
  and at chunk 8192 it is 865. At the 1-thread rate only chunk >= 8192 clears 400. The measured
  120k leg (l9a, chunk 8192) reads 2.08 MiB/token, ceiling 638/1,009 tok/s — both clear 400.
  **So the I/O ceiling does not deliver the target even where it permits it**: the measured walls
  sit 4-7x below those ceilings (l3b 89.6 vs 577, l5b 105.0 vs 865, l9a 106.6 vs 1,009), and the
  read is only 7-23% of the wall (10.5% at 120k). The remaining 2-4x is the compute track, not this
  document.
- **The drive is not the binding constraint at any measured setting; the wall is.** The read costs
  7-23% of the chunk wall at drive speed (3.3), so an I/O-only change has a hard ceiling of
  ~1.08x-1.30x on these legs. Buying bandwidth cannot beat that; only overlapping the read or
  reading less can.
- **120k in 300 s (400 tok/s), on volume**: at the measured 120k volume of 2.08 MiB/token (l9a)
  the prompt is 120,000 x 2.08 MiB = 243.8 GiB = 262 GB, which at 2,098 MiB/s is **119 s** — well
  inside the 300 s budget, leaving 181 s for compute. At 3.64 MiB/token it is 426.6 GiB = 458 GB,
  **208 s**; at 9.43 MiB/token (chunk 1024) it is 1,105 GiB = 1,187 GB, **539 s at the 4-thread
  rate, i.e. the budget is exceeded by reading alone**. So chunk 1024 cannot reach 400 tok/s at
  120k on volume, and chunk 4096 reaches it only if the read is nearly fully overlapped.
- **Can the read be hidden?** On volume yes, on today's structure no. The read needs 7-23% of the
  wall at drive speed, so a fully overlapped reader leaves 77-88% of the wall to compute. Reading
  less is the only lever that changes the volume itself: layer-major reads each expert once per
  super-chunk, 14.88 GiB per sweep (other lane).
- **The 105 tok/s at l5b against its own 865 tok/s I/O ceiling** is the clearest statement that the
  engine at large chunks is not I/O-bound. That is why A1 goes first: it is the cheapest way to find
  out where the wall actually is, and at chunk 1024 the read is demonstrably on the critical path.

---

## 4. Priority 3 (conditional) — C1 read pool + C3 early batch-0 submit

**Build this only if A1 shows s >= 0.3 or the read on the critical path** (the order list at the
top of this document). The body below is the complete design for when that gate opens; it is not
the first change.

### 4.0 The correctness rule C1 must respect (review defect 2)

The cold list is **not** all streamed. When `use_pcie_cold` is true (:3140-3144) it also carries
**resident** experts that are staged through PCIe so the GPU kernel can run them, and those are
served by the `host_resident` memcpy inside `read_expert_blob` (:2358-2360). The engine thread
calls exactly that function today (:3404).

So the pool job is **`read_expert_blob(m, e, cfg, dst, err, /*count_stats=*/false)`**
(nc_engine.cu:2356), never a direct `gguf_read_one_expert`. That keeps, for free: the
resident/streamed decision (:2357-2360), the format guard and its exact error text (:2361-2367),
the bad_alloc catch and its message (:2369-2375).

Counters: `read_expert_blob` adds one stream and `eb.total()` bytes per **non-resident** call
(:2376-2379). With `count_stats=false` in the workers, the engine thread adds, once per batch,
`n_file` streams and `n_file * eb.total()` bytes, where `n_file` counts the jobs with
`!m.host_resident(e)` evaluated on the engine thread before submitting. Totals are then identical
to today's, race-free, and a resident staging copy is not miscounted as a file read — which is what
today's single-threaded path already does. **A failed batch adds nothing**: the engine thread checks
the returned errors after `wait_all()` and returns the first non-empty one before any H2D or
kernel, and `n_file` is summed from completed jobs only, so a failed job contributes no stream and
no bytes.

### 4.1 C1 mechanics

New `engine/src/nemochonk/nc_io_pool.hpp/.cpp`, added to `engine/src/nemochonk/CMakeLists.txt`.

- W workers (default 4, clamped 1..8), one condvar, **no spinning**: one batch is 10 experts =
  33.4 MB, and at today's 150-485 MiB/s wall-equivalent rate that is one batch every 69-223 ms per
  layer (3.1), so the spin-then-park pattern of CpuMxfp4Pool (nc_cpu_mxfp4.cpp:640-700) would burn
  cores between batches for nothing.
- Job = `(const MoeLayerWeights* m, int e, uint8_t* dst)`, executed as
  `read_expert_blob(*m, e, cfg, dst, err, false)`.
- Per-worker scratch: one reusable pair of raw buffers of `m.eb.raw_w1` / `raw_w2` (1.594 MiB
  each, 4 workers = 12.8 MiB plain heap, not pinned). `gguf_read_one_expert` gains an optional
  scratch pointer pair (:2338-2339); default nullptr keeps today's allocation path byte for byte.
  This removes 2 x 1.6 MiB heap allocate/free plus their page faults per expert.
- Reads go through `read_slice` -> `read_raw` -> `pread` on the shared fd
  (nc_gguf.hpp:642-654, :717-741). No locking: pread has no shared file position, and the load-time
  fan-out (:2463, :2507) already relies on that.
- Errors: one `std::string` per job, returned in job order, the loader's idiom (:2464, :2473). The
  engine thread returns the first non-empty error before launching anything.

Concurrency, stated exactly (review defect 7): **W workers means at most W concurrent preads**, because each
worker runs its expert's two ranges in sequence (:2330-2351). v1's "20 outstanding preads" was
wrong. If W proves insufficient the follow-up is to split the job per range — `(e, up)` and
`(e, down)` as separate jobs — which doubles concurrency without raising W. Same measurement
decides both (4.3).

Why this is the right move once A1 puts the read on the critical path:

- today the read is on the critical path twice: serially on the engine thread (:3401-3404), then
  behind a host wait on compute (:3390);
- 1,326 MiB/s is available at 1 thread and 2,098 MiB/s at 4 (3.2), against an in-engine figure of
  at most 485 MiB/s by the wall-equivalent definition (3.1);
- A1 measures s on today's serial path; the pool is what turns that measurement into a faster read.

### 4.2 C3 early batch-0 submit (corrected per review defect 6)

v1 called this "pure win, no ordering change". Wrong as written: the next layer's batch 0 is read
into `h_cold_stage[cur]`, and that host buffer may still be feeding a pending H2D. C3 therefore
ships with two explicit gates:

```
at the end of sync_and_dispatch_moe, after the fail-closed guard (:3184-3194):
  if (!plan.cold_pcie.empty())
      n = g.cold_stage_cur;                      // buffer the first batch of THIS layer uses
      if (buf_copy_valid[n] && cudaEventQuery(ev_cold_copy[n]) != cudaSuccess)
          cudaEventSynchronize(ev_cold_copy[n]);// gate 1: previous H2D that read it is done
      submit pool job for cold_pcie[0 .. min(cold_stage_slots, n_total))
      early_batch = n; early_valid = true
```

- gate 1 needs `buf_copy_valid[n]` because `ev_cold_copy[n]` has **no record at load**: the load
  path creates it (:5483) and records only `ev_cold_compute` (:5485). The first record of
  `ev_cold_copy[n]` happens inside the cold loop on copy_stream (:3435), which is *after* C3 would
  want to query it. Without the flag, the first early submit in the process would
  `cudaEventQuery`/`Synchronize` an event that has never been recorded. Either the flag or a
  load-time pre-record works; the design prefers the flag for C1+C3 and says so in 9.1.
- gate 2 (device) is untouched: the H2D for that batch is still issued inside `finish_moe_routed`
  on copy_stream, still preceded by `cudaStreamWaitEvent(copy_stream, ev_cold_compute[n])` (the
  in-stream replacement for today's host sync at :3390) and followed by the 4 memcpys. **C3 moves
  the read only, never the copy.**
- Position against promotion: this layer's promotion H2D is submitted after up_proj (:3496), i.e.
  before the next layer's batch-0 H2D reaches copy_stream. FIFO is therefore promote(layer b) ->
  cold batch 0 (layer b+1): no reordering hazard, and C3 does not displace the promotion copy. With
  `STRATA_NC_COLD_STREAM=1` the cold copies leave copy_stream and the question disappears.
- `finish_moe_routed` consumes `early_valid/early_batch`: batch 0 skips its read and waits on the
  pool; every later batch reads inline exactly as today.

### 4.3 Instrumentation the change must carry (review defect 9)

`host_file_streams` / `host_file_stream_bytes` are counted (nc_engine.hpp:124-125, :2376-2379)
and never printed (journal/host_ram_budget_implementation_results_20261228.md:101).
`STRATA_NC_STREAM_STATS=1` prints, once per chunk:

```
[nc-stream] chunk=<n> T=<tokens> layers=28 cold_experts=<X> resident_copies=<Y> file_jobs=<F>
            read_bytes=<R> rchar_delta=<r> active_read_ms=<A> wall_ms=<Wd>
            volume_MiB_per_token=<p> wall_equiv_MiBps=<pw> active_MiBps=<pa> read_share_pct=<s>
```

| field | definition |
|---|---|
| `read_bytes` | sum of `eb.total()` over non-resident jobs (== today's host_file_stream_bytes) |
| `rchar_delta` | `/proc/self/io: rchar` delta across the chunk: catches re-reads, cache hits and reads the counter missed |
| `active_read_ms` | per-worker sum of CLOCK_MONOTONIC around each job, accumulated with `fetch_add`; `read_wall_ms = active_read_ms / W` is the read wall, separate from the chunk wall |
| `wall_ms` | chunk start to end, **includes compute** |
| `volume_MiB_per_token` | `read_bytes / tokens` |
| `wall_equiv_MiBps` | `read_bytes / wall_ms` — v1's number, the I/O share of the wall, **not a bandwidth** |
| `active_MiBps` | `read_bytes / (active_read_ms / W)` = `read_bytes * W / active_read_ms` — the true read rate, and the only number C1 is judged on |
| `read_share_pct` | `read_wall_ms / wall_ms` = `(active_read_ms / W) / wall_ms` — how much of the wall the read could be covering |

Both `read_bytes` and `rchar_delta` are reported because the page-cache share (6.1) is only
separable with both. It is also what closed the question in 9.7: rchar/read of 1.15 on l1a rules out
a missing counter, so the gap between the measured volume and the residency arithmetic is routing,
not measurement. The field stays in the line so every later arm re-checks it.

### 4.4 Expected effect of C1+C3

If a fraction s of the chunk wall is spent waiting on reads and the read becomes k times faster,
tok/s scales by 1 / (1 - s + s/k). Neither input is measured, but both are now bounded:

- `s >= 7-23%` (10.5% at the measured 120k point, 3.3), and `s <= ~90%` by definition. s is the
  *stall* share, and it is larger than the volume share whenever the read is serialised: today the
  engine thread reads one expert at a time (:3401-3404) and then waits on compute (:3390), so a
  batch with any read at all blocks for at least that read's latency. 7-23% is a floor.
- `k = 2,098 MiB/s / active_rate`. active_rate cannot exceed the wall-equivalent rate, so against
  150-485 MiB/s (3.1) **k is between 4.3x and 14.0x**, not the 3.5x v1 guessed. C1 realises k only
  if the pool actually reaches drive rate at W workers.

| s (read wait share of wall) | k = 4.3x | k = 14.0x |
|---|---|---|
| 23% | 1.21x | 1.27x |
| 50% | 1.62x | 1.87x |
| 70% | 2.16x | 2.86x |
| 90% | 3.23x | 6.09x |

Applied to the measured legs:

| leg | today | s = 0.23, k = 4.3 | s = 0.5, k = 4.3 | s = 0.5, k = 14.0 |
|---|---|---|---|---|
| l1a/l1b chunk 1024, 8k | 52.4-66.3 tok/s | 64-81 | 85-108 | 98-124 |
| l3b chunk 4096, 16k | 89.6 tok/s | 109 | 145 | 167 |
| l5b chunk 8192, 262k | 105.0 tok/s | 128 | 170 | 196 |
| l7b chunk 8192, 16k, promote 0 | 82.7 tok/s | 100 | 134 | 154 |

At the measured 120k point (l9a, s = 0.105) C1 is **1.09x at k = 4.3 and 1.11x at k = 14** —
116-118 tok/s from today's 106.6.

- **The realistic band is 1.09x-1.87x**, from the measured 120k point (s = 0.105, 1.09x-1.11x) up
  to s = 0.5. The 8k-16k rows sit at 1.21x-1.87x; the 120k leg is the low end at ~1.1x. Reaching
  400 tok/s needs s = 0.9 together with k = 14, which 3.3 contradicts: the read can only ever be
  7-23% of the wall at drive speed, so s well above 0.5 would mean the engine is spending most of
  its wall inside a read that the drive could finish in a fifth of the time — possible in
  principle, but it must be *measured*, and A1 is what measures it. This document does not claim C1
  delivers 400 tok/s.
- **What C1 is worth is "whatever s is, the read stops serialising".** If A1 shows s near its 7-23%
  floor, the honest conclusion is that the read is already mostly hidden, the remaining wall is
  compute, and effort belongs on the layer-major and dp4a lanes. That is a real finding.
- **120k at 400 tok/s is not reachable from I/O alone at chunk 1024** on volume grounds regardless
  of k (3.5: 539 s of reads against a 300 s budget). It needs chunk >= 4096 and near-full overlap.

---

## 5. Later arm — C2 ping-pong prefetch

Only after C1+C3 are measured, and only if A1 puts s in the 0.3-0.5 band where C2's 1/max(s,1-s)
is not already captured by C1 (3.4).

Restructure the cold block (nc_engine.cu:3377-3453). Buffer roles split: `h_cold_stage[b]` frees
on the copy event, `d_cold_stage[b]` frees on the compute event; today both collapse into one host
wait on the *compute* event (:3390).

```
phase 0 (buffer from g.cold_stage_cur, NOT hardcoded 0)
  b = g.cold_stage_cur;                        // persists across layers and chunks (:3387-3389)
  wait pool done for batch 0 (submitted by C3, or submit now);
  if (buf_compute_pending[b]) streamWait(copy_stream, ev_cold_compute[b]);
  4 memcpys -> record ev_cold_copy[b]; buf_copy_valid[b] = true;
  streamWait(g.stream, ev_cold_copy[b])

loop base = 0, step cold_stage_slots
  b = g.cold_stage_cur; g.cold_stage_cur ^= 1;  n = g.cold_stage_cur   // same toggle as today
  if (batch b+1 exists)
      if (buf_copy_valid[n] && cudaEventQuery(ev_cold_copy[n]) != cudaSuccess)
          cudaEventSynchronize(ev_cold_copy[n]);
      submit pool job batch b+1 -> h_cold_stage[n]
  streamWait(g.stream, ev_cold_copy[b]); kernel(batch b); record ev_cold_compute[b];
      buf_compute_pending[b] = true
  wait pool done; streamWait(copy_stream, ev_cold_compute[n]);
  4 memcpys batch b+1; record ev_cold_copy[n]; buf_copy_valid[n] = true;
      streamWait(g.stream, ev_cold_copy[n])
```

Points v1 got wrong or left implicit:

- **phase 0 must take `g.cold_stage_cur`** and flip it once per batch; hardcoding buffer 0 breaks
  after the first layer, because the counter persists across layers and chunks.
- **`ev_cold_copy` is not recorded at load** (:5483 creates, :5485 records only the compute
  event; the copy event is first recorded at :3435 inside the loop). v2 uses `buf_copy_valid` plus
  `buf_compute_pending`; the alternative is to pre-record both at load and keep the record valid
  across unload.
- device overwrite is ordered in-stream by `cudaStreamWaitEvent(copy_stream, ev_cold_compute[n])`,
  the GPU-side equivalent of today's host sync, so the host never waits on compute.
- an early-submitted batch 0 from C3 has no H2D yet, so phase 0 skips its first `streamWait` when
  `buf_compute_pending[b]` is false.
- the pool is joined before any error return, and no job outlives its batch.
- tail batch keeps `n_exp < cold_stage_slots` and the same H2D length (:3427).
- `COLD_STAGE_BUFS = 3` removes the host query entirely, at +31.9 MiB pinned; its own arm.

---

## 6. Risks

### 6.1 Page cache versus the anonymous arena (highest blast radius, but a low-value arm)

Cache hints are a v1 idea; v2 keeps the policy **unchanged** in C1+C3 and tests it separately,
because the machinery is not free (review defect 8). The measured rchar/read ratio of 0.87-1.19
(3.1) also means the warm-cache benefit this arm would trade against is **not currently large**:
the process already asks for essentially every byte the device delivers, so DONTNEED can only
remove readahead overlap, which is the 1.15-1.19 amp on the chunk-1024 legs and nothing more. That
makes A7 a low-value, low-risk arm rather than a promising one, and it is why it stays last:

- `posix_fadvise` needs the fd, and `fds_` is private (nc_gguf.hpp:713): it needs an accessor
  such as `int fd_of(int shard) const`, a header change.
- it must run **after the pread returns**, not after the H2D: the pages the pread populated are what
  is droppable, and the pinned stage copy is what makes them safe to drop.
- it works at **page granularity**: expert ranges are 32-byte aligned (probed offsets mod 4096 =
  3296 and 2272), so a range shares its edge pages with the neighbouring tensor. Dropping can evict
  a page the next expert's read is about to want, turning a warm neighbour cold. Arm only, with its
  own measurement.
- the underlying danger is unchanged: a host arena of 16.15-18.36 GiB (2.1's budget lines) that is
  a KFD userptr range and is **not actually pinned** (VmLck 0 in earlier windows,
  notes/2026-11-14-residency-and-upstream-recommendations.md section A). Page-cache pressure can
  push reclaim onto those pages, suspending GPU queues until the whole registered range re-faults
  4 KiB at a time: a hang, not a slowdown. Every arm samples MemAvailable, swap and buff/cache.
  This risk is **not changed by C1**: the pool only adds plain-heap scratch and the same preads.

### 6.2 Pinned bytes and accounting

C1+C3 adds no pinned bytes (same two stage buffers, same promotion ring). Pool scratch is plain
heap and must **not** be charged as pinned (:5452-5460 is the pinned path). C2's
`COLD_STAGE_BUFS = 3` arm must charge +31.9 MiB there before allocating.

### 6.3 copy_stream contention with promotion

Unchanged by C1+C3 (C3 moves only the read). C2 puts the next layer's batch-0 H2D behind this
layer's promotion H2D on one stream; the `STRATA_NC_COLD_STREAM` arm measures that.

### 6.4 Exact-math invariants

- same bytes: the pool calls `read_expert_blob`, so the same conversion (:2341-2344) writes the
  same OCP layout into the same slot offset;
- same batch partition: `base += cold_stage_slots` unchanged, so the same experts land in the same
  kernel launch with the same grouping and accumulation order;
- same H2D: one memcpy of `n_exp * eb.total()` plus the three packet copies;
- no change to kernel, router, expert selection, precision, KV dtype or chunk default.

### 6.5 Rule 55 gate

Every arm needs temp-0 sha256 reproducibility of a 512-token greedy output on a **warm** engine
against A0. A pool or thread-count change that breaks the sha is a bug, not a norm.

### 6.6 Pool lifetime and teardown (review defect 3)

The pool holds `const MoeLayerWeights*` and preads on fds owned by `impl_->gguf` / `impl_->st`,
which `unload()` closes at :3709-3711. Required, all of it:

- `NcIoPool::~NcIoPool()`: set stop, notify, join every worker. No detached threads.
- `unload()` destroys the pool **before** those `close()` calls: `impl_->io_pool.reset();` above
  `impl_->st.close();`. A pool alive at fd close is a use-after-close: preads on recycled
  descriptors, writing into freed staging.
- every error path that leaves `finish_moe_routed` / `sync_and_dispatch_moe` while jobs may be in
  flight calls `wait_all()` before returning, at the same places the fail-closed guard returns
  (:3184-3194, :3404). Nothing may return while a worker still holds a pointer into `h_cold_stage`.
- unload already synchronises both streams before freeing the stage (:677-680), so the order must
  be pool -> streams -> free; the pool join is the missing link.

---

## 7. A/B plan

Probes on 8010 only, next to prod, as in the 2026-12-28 window
(journal/gpu_window_host_ram_budget_and_device_local_probe_20261228.md). The testing regime is the
operator's; these arms are variants and instrumentation inside it.

### 7.1 Boot confounds that must be pinned (review defect 10)

| knob | rule |
|---|---|
| `--vram-experts-gb` | one recorded value across arms. W1 boots differed 5,894 / 5,222 / 3,906 VRAM experts (journal/nemochonk_layer_major_superchunk_prefill_design_20261229.md:577-578); that alone moves f and the volume per token |
| `--host-experts-gb` / `--host-total-gb` | one recorded value across arms |
| `--chunk`, `--ctx`, `--memory-max-gb` (22), `--vram-reserve-gb` | fixed per ladder row, recorded per boot. The flag is `--vram-reserve-gb` (nc_main.cpp:144, :923; launcher env `NC_VRAM_RESERVE_GB`, journal/start_dflash2_probe_window_20261227.sh:14, :198), not `--vram-reserve-mib` |
| repeats | **two boots per key arm** (A0, A2, A3), because the within-boot spread was 1.27x (l1a 52.4 vs l1b 66.3, 3.1) |
| warm/cold | every leg labelled `cold` (cache dropped, first request at boot) or `warm` (repeat); never averaged together |

### 7.2 Arms

| arm | code state | purpose |
|---|---|---|
| A0 baseline | **pure HEAD 478a4f1358**, no changes | reference, two boots |
| A1 stats only | 478a4f1358 + `STRATA_NC_STREAM_STATS` | s, active_MiBps, read_bytes vs rchar |
| A2 pool W=1 | C1+C3, 1 worker | isolates "off the engine thread, streaming identical" |
| A3 pool W=4 | C1+C3, 4 workers | main candidate, matches the 2.2 GB/s knee |
| A4 pool W=8 | C1+C3, 8 workers | confirms the knee, expect little over W=4 |
| A5 split ranges | A3 + per-range jobs (2x concurrency at same W) | only if A3/A4 are still read-limited |
| A6 prefetch | A3 + C2 | later arm, worth 1/max(s,1-s) at most 2x, only if A1 puts s in 0.3-0.5 (3.4) |
| A7 advance | A3 + DONTNEED after pread returns (6.1) | page-cache policy, separate arm |

Ladder per arm: 8k, 16k, 120k at chunk 1024 as the comparison row, plus chunk 4096 for the 400 tok/s
target. Fresh cold prompt, then one warm repeat; greedy, temp 0.

### 7.3 Per-arm record

| metric | source |
|---|---|
| read_bytes, rchar_delta, active_read_ms, wall_ms | `[nc-stream]` line (4.3) |
| `active_MiBps` (true rate) and `wall_equiv_MiBps` (I/O share) | same line, both required |
| `read_share_pct` | same line, the number that prices every later lever |
| volume_MiB_per_token | same line, compared against 3.1 |
| prefill tok/s at 8k/16k/120k | the `[nc-http] ... pp=<n> (<t> tok/s)` lines in run/nemochonk-probe-8010.log (that file is rewritten by every boot, so cite its content, not its line numbers) |
| memory | RSS VmHWM, MemAvailable min, swap, buff/cache per leg |
| pinned bytes | engine host-budget report line |
| correctness | temp-0 sha256, 512-token greedy, warm engine, vs A0 |

### 7.4 Decision rules

- A1 vs A0 must agree within the repeat spread before A2 is trusted; if not, the boots are not
  comparable and s is unresolved.
- A2 vs A1 = cost of the thread hop alone; A3 vs A2 = the parallel gain; A4 vs A3 = the knee.
- C1 ships if A3 beats A0 by more than the A0 repeat spread at both 8k and 120k.
- A6 ships only if A1/A3 put s in the 0.3-0.5 band, where C2's 1/max(s,1-s) is not already
  captured by C1 (3.4). Below 0.3 the read is nearly hidden and above 0.5 overlap is the weaker
  lever; both cases retire the arm.
- A7 ships only if it holds MemAvailable min above the 8 GiB abort floor without losing throughput.
- A3 supersedes the promote question rather than assuming it: the promote=0 legs (3.3) prove volume
  is not the only lever, so no arm may change promote and the pool together.
- Every arm applies the same volume check as 3.1: read_gib and rchar_gib must both be recorded, and
  a leg whose rchar/read departs from the 0.87-1.19 band seen today is a counter bug, not a win.

---

## 8. Expected gains, restated honestly

| change | measured basis | estimate |
|---|---|---|
| A1 stats-only (priority 1) | `STRATA_NC_STREAM_STATS` (4.3) | zero speed change; yields s, active_MiBps, read_bytes vs rchar, per-phase split. Gate on everything below |
| layer-major super-chunk rev4 (priority 2) | APPROVED, other lane | priority-1 code change ahead of the pool; removes the read from the critical path |
| C1+C3 (conditional, priority 3) | wall-equivalent read rate 150-485 MiB/s today, disk 1,326-2,098 MiB/s (3.1, 3.2); volume at drive speed is 7-23% of the wall, **10.5% at the measured 120k leg** (3.3) | 1.09x-1.11x at 120k; 1.08x-1.30x at the 8k-16k floor; 1.2x-1.9x if s is 0.5 (4.4). Build only if A1 shows s >= 0.3 or the read on the critical path |
| C2 prefetch (later arm) | gain is 1/max(s,1-s), capped at 2x at s = 0.5 (3.4) | 1.08x-1.30x at the measured s floor; only worth an arm if A1 puts s in 0.3-0.5 |
| compute track (parallel) | grouped MXFP4 wider groups, dp4a, dense-F32 / rocBLAS tuned-table producer; `has_bf16_tc` false on gfx906 so BF16 dense cache skipped, F32 prefill is the live dense path; table committed inert at e392473b83 needs its producer | the remaining **2-4x** to 400 tok/s |
| 400 tok/s at 120k | 3.5 | **not reachable by I/O alone**: the measured 120k leg already clears the I/O ceiling (l9a 638/1,009 tok/s vs 106.6 actual), read share 10.5% of the wall (3.3), remaining 2-4x from the compute track |
| **the negating measurement** | promote=0 cuts 21-24% of the volume and is 10-21% **slower** at chunk 8192 (3.3) | at chunk 8192 the wall is not read-bound, so no I/O-only change can pay there |

No claim here is measured by this lane. The window decides, and A1 decides what C1 is worth before
anyone argues about prefetch.

---

## 9. Open questions for Oracle

1. `ev_cold_copy` pre-record at load (:5485 records only the compute event; the copy event is
   created at :5483 and first recorded at :3435) versus the per-buffer `buf_copy_valid` flag: the
   design prefers the flag for C1+C3 and needs one of the two for C2. Any reason to prefer the
   pre-record?
2. cslots: keep 10 (byte-identical partition) or grow to 16 (fewer events per layer, changes group
   composition and needs the sha gate)?
3. Is the arena pageability finding (notes/2026-11-14..., section A) still current? The measured
   rchar/read of 0.87-1.19 says DONTNEED now has little to buy (6.1), so the question is whether the
   hang risk is worth running A7 at all rather than whether DONTNEED should become the default.
4. Layer-major lane: does it keep a per-layer `cold_pcie` of the same shape, so this pool is reused
   unchanged, and does it own both the chunk-size decision and the 400 tok/s target?
5. Should the pool be shared with the load-time fan-out (:2463, :2507) and the promotion read
   (:3531-3534), or stay request-time only?
6. Does the gfx906/HIP path tolerate a second H2D stream plus in-stream WaitEvent next to the peer
   path's own streams, or is one copy stream mandatory on this box?
7. The volume tension, now with the rchar split in hand: l1a reads 10.1 GB (9.43 GiB) per
   1024-token chunk, while the residency arithmetic predicts 28 layers x 171 streamed experts x
   3.342 MB = **15.9 GB per chunk**, because 1024 tokens x top-10 is 10,240 selections over 512
   experts, so essentially every expert fires in every layer. Measured is **1.6x below** that, and
   rchar/read = 1.15 says the process asked for *more* than the device delivered, so a missing
   counter is ruled out. The gap is real and has three named contributors, not one: (a) **routing
   skew** — the 171 streamed experts per layer are not all routed by every chunk; (b) **promotion
   warm-up** — l1a's hit% is 76.5 and l1b still reads 7.3 GiB/chunk at hit 88.7, so the streamed set
   shrinks as the ring fills; and (c) **ring growth** — promote=3 fills the VRAM ring during the
   run, so the streamed set is not a static 16.0 GB for the whole leg. Which is the honest volume
   budget for A3's expectation, and does the same effect make layer-major's 14.88 GiB per sweep
   optimistic?
8. For 400 tok/s at 120k: accept chunk 4096 and its VRAM cost (chunk-scoped scratch 0.49 GiB/GPU at
   chunk 1024, measured headroom 955 MiB), or defer the target to layer-major?
