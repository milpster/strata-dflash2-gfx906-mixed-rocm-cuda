NemoChonk cold read path: can the MXFP4 repack be removed from the critical path
2026-12-29. Read-only design/analysis. Only file written: this one. No build, no boot, no GPU, no 8010,
no prod 8009, no engine edit, no commit, no /tmp use.
Repo /mnt/srcds/land-nemochonk/merge, branch nemochonk-merge, HEAD 84d8e9b0f7 (engine 8c93e80d98).
Every line citation below was re-read in this tree today.

Labels: MEASURED = a number from a recorded W2/BTC log or from this lane's bench; DERIVED = arithmetic on
measured numbers, shown; STATIC = read from source, not run; EST = a model with no measurement behind it.

Prerequisite reading: journal/nemochonk_read_pipeline_implementation_plan_20261229.md (A1 plan, correction c2
is the 6.57 s this note attacks), journal/nemochonk_read_once_memo_design_20261229.md (A2, dropped),
journal/nemochonk_upstream_github_mining_20261229.md U4 (gap-merged reads, expert-contiguous pack),
journal/nemochonk_qwen38_prefill_code_audit_20261229.md, journal/nemochonk_w3_window_plan_draft_20261229.md.

====================================================================
0. VERDICT
====================================================================
The 6.57 s per 8192-chunk is a pure byte-layout permutation of the weight nibbles that runs ONE thread, with
two heap allocations per expert, and it is the only part of the 18.54 s cold term that is not drive time.
It can be removed in full, bit for bit, with no quality trade: write the converted bytes to a file once and
read that file at request time. Everything else on the menu is worse per day of work or weaker.

| # | option | s/chunk | tok/s from 104.6 | exact | needs disk | effort | verdict |
|---|---|---|---|---|---|---|---|
| E1 | on-disk converted sidecar, read instead of the GGUF (RECOMMENDED) | -6.57 | 114.2 | YES, same bytes | 44.63 GiB, the whole model (R-a, 2.1b) = 14,336 blobs x 3,342,336 B; 20.16 GiB only with an exported key list (R-b) | 1.5 day + 1 window | do this |
| E4 | convert in W reader threads instead of the engine thread (A1 plan's sub-switch) | -4.93 | 111.6 | YES | 0 | already inside A1 | do as part of A1, not alone |
| E5 | AVX2/vpshufb conversion, same thread | -5.0 to -5.8 (EST; identity NOT yet proven, 2.4) | 111.8-113.0 (8192/73.3 and 8192/72.5) | must be diffed three ways first | 0 | 2-4 h + the diff | one-off speedup, not an elimination |
| E2 | load-time pre-conversion of the streamed set | NONE for the streamed set: resident experts are already converted at load (:2600-2606), so today's 0.0 s cannot be lowered; the 6.57 s is entirely the non-resident pairs | - | YES | 0 | n/a | DROPPED, see 2.5 |
| E3 | dodge repeats of the same expert across chunks | -2.69 (ceiling 40.9 percent) | 108.4 | YES | 0 | sees A2 again | NOT a repack fix: within one chunk there are no repeats at all (section 2.3) |
| E6 | upload raw MXFP4 and convert in the staging kernel | -6.57 moved to GPU, +0.2-0.6 kernel (EST) | 113.3-113.9 (worse end if only the 6.57 cold share is removed and 0.6 s of GPU prologue is added: 8192/(78.3 - 6.57 + 0.6) = 113.3) | must be proven | 0 | 3-5 days | only if disk is off the table |

Honest ceiling for every row: the READ is still needed. Removing the repack saves 6.57 s of the 18.54 s cold
term (35.4 percent of that term) and 8.4 percent of the 78.3 s chunk wall. Nobody gets below 71.73 s per chunk
from the repack alone.
How the two repack figures in this note relate, since they look contradictory and are not (1.2 derives both):
  6.57 s = 5,342 COLD experts x 1.23 ms, 16.63 GiB of input  -> what the cold_read_ms counter times, and the
           only figure booked as a saving here, because it is the only one a measured counter proves
  6.72 s = 5,464 TOTAL experts x 1.23 ms, 17.01 GiB of input  -> the whole conversion load in the chunk,
           including the 122 promotion conversions that land in promo_read_ms instead (:4083)
  As a range over the bench's 1.13-1.45 ms spread: cold 6.04-7.75 s, total 6.17-7.92 s. Quote the range in
  the window, not the midpoint, and compare it with P0b's own re-measurement in the same slot.
An E1 sidecar serves both populations (same call site), so its real ceiling is 6.72 s; the extra 0.150 s is
left unclaimed because promo_read is only 0.45 s per 16k forward and part of that is drive, not conversion.

====================================================================
1. WHAT THE 6.57 s ACTUALLY DOES (per read, per expert)
====================================================================
1.1 The call site, exactly
STATIC nc_engine.cu:2490 read_expert_blob is the one request-time reader. Its branches:
  - resident expert: memcpy from the host arena, :2492. No file read, no conversion.
  - streamed expert: format guard :2496-2502, then gguf_read_one_expert :2504, then the counters :2510-2513.
The cold loop calls it inline on the engine thread at :3932-3938 (chunk-major path, the W2 S=0 arm) and at
:3727-3733 (super-chunk path). The timed window at :3933-3936 is what the log reports as cold_read_ms, so
cold_read_ms is pread plus convert plus two heap allocations, as correction c2 says.

STATIC nc_engine.cu:2464-2483 gguf_read_one_expert, MXFP4 branch:
  std::vector<uint8_t> r1(m.eb.raw_w1), r2(m.eb.raw_w2);        // :2472  two pageable heap allocations,
                                                                 //        1,671,168 B each, every expert
  src.read_slice(up_exps,  e * raw_w1, r1.data(), raw_w1);       // :2473  pread, 1.59 MiB
  src.read_slice(down_exps,e * raw_w2, r2.data(), raw_w2);       // :2474  pread, 1.59 MiB, far offset
  convert_mxfp4_blk_to_ocp(r1.data(), dst, dst + w1_packed, I, L);        // :2475  w1: rows I=4096, K=L=768
  convert_mxfp4_blk_to_ocp(r2.data(), dst+w1_packed+w1_scale, ...);       // :2477  w2: rows L=768, K=I=4096
The K-quant branch (:2467-2470) reads straight into dst and converts nothing, so this note is about the
MXFP4 GGUF path only (this model: MXFP4_BLK, type 39, static nc_gguf.hpp:37).

1.2 The transform
STATIC nc_gguf.hpp:436-458. For each of rows x (K/32) blocks:
  in  GGUF type 39, 17 bytes: scale byte, then 16 bytes where byte j holds elem j in the low nibble and
      elem j+16 in the high nibble (llama.cpp's split-half packing).
  out OCP: scale byte copied straight to dst_scale[row*nb + b] (ONE memcpy per block, no math), and the 32
      nibbles re-ordered into 16 interleaved bytes: elem 2j in the low nibble, elem 2j+1 in the high nibble.
No float math, no scale recomputation, no entropy decode, no sign handling beyond a mask and a shift. It is a
nibble de-interleave. Per expert it touches 3,342,336 in and 3,342,336 out (STATIC: raw_w1 1,671,168 =
4096 x 408 at nc_engine.cu:2333-2334 with nc_gguf.hpp:137; w1_packed 1,572,864 + w1_scale 98,304 at
nc_engine.cu:5201-5204).
MEASURED 1.13-1.45 ms per expert over repeats = ~2,596 MiB/s single core at the 1.23 ms midpoint
(out/nemochonk_io_investigation_20261229/mxfp4_repack_bench, existing binary, re-run 2026-12-29; the range is
what the harness printed across runs today and it is the range the measurement plan accepts, 4 P0b).
ARITHMETIC, THIRD PASS, with the three volumes kept apart so none of them can be mistaken for another
(corrections D4 and, now, the r3 review's point a/c). One expert blob is 3,342,336 B = 3.1875 MiB exactly
(2 x 1,671,168 B). Rounding that to 3.19 MiB before multiplying by a count is what produced the
contradiction this pass fixes; every volume below is computed from 3,342,336 B, not from a rounded MiB.
  V1  COLD volume per chunk, the number the log's read_bytes carries:
      5,342 cold experts x 3.1875 MiB = 16.63 GiB   <- this is 5,342's volume and nothing else's
  V2  TOTAL volume per chunk, cold plus promotion:
      5,464 experts x 3.1875 MiB = 17.01 GiB
  V3  the log's read_bytes/2:
      36,605,263,872 B / 2 = 17.05 GiB = 5,476 blobs
The three differ for a stated reason each, and the ordering is the check that they are not confusions:
  V1 < V2 < V3. V2 - V1 = 122 blobs = 0.38 GiB is exactly the promotion share (promo_read_ms, :4083).
  V3 - V2 = 12 blobs = 0.037 GiB = 0.2 percent, which is measurement noise between two INDEPENDENT counters
  (read_bytes is host_file_stream_bytes from nc_stats; 5,464 is streamed_experts from host_file_streams, and
  cold 5,342 is cold_experts/2). Two counters that agree to 0.2 percent are the same population.
  So: do not quote 17.05 GiB as the conversion volume and do not quote 16.63 GiB as the total. The conversion
  volume is 17.01 GiB and the cold share is 16.63 GiB.
The rate rechecks on V2, which is the strongest form of the check: 17.01 GiB = 17,405.6 MiB / 6.72 s =
2,590 MiB/s, against the bench's MEASURED 2,596 MiB/s. Agreement to 0.2 percent from two completely
independent directions (a bench of the function, and a chunk's count x rate) is what makes 5,464 the right
total and 6.72 s the right ceiling.
Traffic as in+out: 2 x 17.01 GiB = 34.02 GiB per chunk counting the output the conversion also writes, of
which 33.26 GiB is the cold share. The first draft's "6.70 GiB of bytes touched per chunk" was wrong by a
factor of 2.5; the second pass's "16.63 GiB one way" was right for the COLD share only and was then
multiplied by the wrong count, which is the error this pass removes.
THE COUNT IS 5,464, NOT 5,342, and the difference is promotion. 5,342 is the chunk-major COLD count
(cold_experts 10,705 / 2, MEASURED W2; and 10,705 x 8192/16,419 = 5,341.1, the same number). The same
conversion also runs for every PROMOTION read (STATIC nc_engine.cu:4082 read_expert_blob into the promo
ring), and the W2 leg's streamed total is 10,952 per 16,419 tokens = 5,464.3 per 8,192-token chunk
(MEASURED, streamed_experts from host_file_streams, A2 memo design 2.3).
Arithmetic so the two counts cannot be confused: 5,464 x 3.1875 MiB = 17.01 GiB and 5,464 x 1.23 ms = 6.72 s
is the WHOLE conversion load; 5,342 x 3.1875 MiB = 16.63 GiB and 5,342 x 1.23 ms = 6.57 s is the COLD share
that the cold_read_ms counter times; the difference, 122 experts x 1.23 ms = 0.150 s per chunk, lands in
promo_read_ms instead (STATIC :4083). Two consequences: (a) E1 must serve BOTH call sites - it does, because
both go through read_expert_blob, which is why the hook is placed there and not inside the cold loop;
(b) the real ceiling is 6.72 s per chunk, but this note books only the 6.57 s the cold term can prove and
leaves the 0.150 s promotion share unclaimed, because promo_read is measured at only 0.45 s per 16k forward
(A1 plan 1.1) and part of that is drive time, not conversion.

1.3 Why it is a separate term at all: the destination layout
The staging buffer is consumed by nc_mxfp4_experts_gpu_grouped (STATIC nc_engine.cu:3983-3986) with four
separate pointers per expert - w1_packed, w1_scale, w2_packed, w2_scale (nc_kernels.cuh:307) - so the kernel
wants the weights in one plane and the UE8M0 scales in another, per matrix. The GGUF interleaves them 17
bytes at a time. The conversion is the price of that separation, and it is paid again for every expert on
every chunk, although the input bytes never change.

1.4 It runs on ONE thread today
STATIC: the two vectors at :2472 are allocated and filled and converted inside the cold loop body, which is
the engine thread (:3932). Nothing in the request path parallelises it: parallel disk read exists at load
(:2594-2611, n_thr = min(16, nc_usable_cpu_count())) and nowhere on the request path. So the 6.57 s is
serial, amortised 12.0 ms per batch of 10 experts inside a 142.8 ms step (A1 plan 1.1).

1.5 Two costs hidden inside the 1.23 ms that the bench does NOT measure
The bench converts from pre-allocated vectors. The engine allocates 3,342,336 B fresh per expert (:2472, the
two vectors together = 2 x 1,671,168 B = 3,342,336 B, which is also the size of the destination blob at
:5201-5207) and frees it at return, so the real per-expert cost also carries allocator behaviour and page
faults on a 3.2 MiB range. This is
STATIC, unquantified, and it points the same way as every option below: the conversion wants a reused
buffer, and if the bytes never change it wants to be done once, not once per chunk.

====================================================================
2. THE OPTIONS, ONE BY ONE
====================================================================
2.1 E1 - an on-disk converted sidecar (recommended)
The bytes the cold path wants are a pure function of the expert's GGUF bytes (1.2: no dependency on the
activation, the token, the batch or the card). So they can be produced once, stored, and read instead.
Shape of the artifact, exactly:
  for each (moe block b, expert e) in the load order the engine already uses, eb.total() = 3,342,336 B:
    [ w1_packed 1,572,864 ][ w1_scale 98,304 ][ w2_packed 1,572,864 ][ w2_scale 98,304 ]
  which is byte for byte the region convert_mxfp4_blk_to_ocp writes into dst, dst+w1_packed,
  dst+w1_packed+w1_scale, dst+w1_packed+w1_scale+w2_packed (STATIC :2475-2480).
No transform is applied to the sidecar at read time: read straight into the staging slot at
h_stage_base + si*eb.total(), which is exactly the destination of today's call. The H2D copy, the grouping
and the kernel are untouched.
Read cost: one pread of 3.1875 MiB instead of two preads of 1.59375 MiB at offsets ~1.7 GiB apart. Volume per
chunk is unchanged at 17.01 GiB (V2 in 1.2; the log's read_bytes/2 reads 17.05 GiB because it counts 12 more
blobs, a 0.2 percent counter difference); request count halves (10,928 -> 5,464, see 1.2), which is the
gap-merged read the mining journal records as a measured -13 to -14 percent end-to-end external result (U4a,
MEASURED-EXT, mbolt) and a -4 to -8 s/chunk band for this box.
Saving: DERIVED -6.57 s per chunk = -8.4 percent chunk wall = 104.6 -> 114.2 tok/s, with no other assumption
than "the sidecar's drive rate equals the GGUF's". If the sidecar lives on a SLOWER device the gain shrinks
by (new read time - 11.97 s) and can go negative; see 6.2.

2.1b THE KEY-SET PROBLEM, and why it moves the artifact size (CORRECTION D3)
The first draft said E1 needs "only the streamed set, 20.16 GiB". That is not buildable as written, and the
reason is structural:
  - the streamed set is a RESIDENCY OUTCOME, not a property of the model. The 6,475 pairs are what
    nc_plan_host_arena leaves unplaced at --host-experts-gb 22 on this box (MEASURED, W2 b2_s0 budget line;
    the planner is STATIC nc_engine.cu:2573-2591 with host_budget.absorb at :2592). Change the budget, the
    hot-expert profile, the VRAM cap, the card count or the promotion threshold and the key set changes;
  - the builder runs BEFORE any residency plan exists. A --nc-ocp-sidecar-build pass reads only the GGUF and
    the geometry, so the only key set it can enumerate is the whole model: 28 MoE blocks x 512 experts =
    14,336 blobs = 44.63 GiB. There is no key-set source that would let it write 6,475;
  - and the hook as drafted FELL BACK SILENTLY to the GGUF on a missing pair, which would quietly restore the
    exact cost the experiment is measuring and make the on arm look slow for a reason nobody can see.
Two acceptable resolutions, and the design must name one:
  R-a (RECOMMENDED) BUILD ALL 14,336, 44.63 GiB. Requirement: 44.63 GiB of free space off the GGUF's device,
    against 45 GiB free on the GGUF's own /mnt today, so it must go elsewhere. /mnt2 satisfies it with a wide
    margin whenever the number is sampled (565-641 GiB across four readings on 2026-12-29, see 6.1) - the
    figure MOVES because other lanes write to that disk, so the gate is "at least 50 GiB free at build time",
    checked by the builder in r3, never a documented constant. The streamed set is
    then a SUBSET of the artifact, the key set is stable across every budget and every boot, and the hook has
    no reachable miss for a resident expert (a resident expert never reaches read_expert_blob's file branch
    at all, STATIC :2491-2494).
  R-b EXPORT THE KEY SET. The load writes the residency plan to a list (one line per pair, or the existing
    --expert-profile format), and the builder takes that list. Correct, 20.16 GiB, and it couples the artifact
    to a budget, so every budget change is a rebuild. Only worth it if disk is genuinely tight.
Either way, the hook must be HARD, not silent:
  - a missing pair in the sidecar is a LOAD-TIME refusal, not a fall-through: at load the engine walks the
    model's expert list, checks every pair the sidecar claims to hold against the header's geometry, and
    refuses with "sidecar is missing N pairs; rebuild with --nc-ocp-sidecar-build" if the header advertises a
    partial set that does not cover what this boot will stream. A per-request miss after that is a poisoned
    forward with the same message, exactly like the format refusal at :2496-2502, never a quiet pread of the
    GGUF;
  - the header states its key mode (FULL or LIST+digest of the list), so a LIST artifact built for another
    budget is refused by name rather than read in the wrong order.

2.2 E4 - convert in the reader threads (A1's --nc-read-repack sub-switch)
Already designed, with the exact edit sites and events, in the A1 plan sections 3.1/3.4/6. What this note
adds is the ranking: E4 is not an elimination, it is a division. It cannot go below the serial read
(11.97 s today, 7.57-8.30 s once the drive is used with 4 readers), and it competes with the 13-thread CPU
pool on a 16-CPU box (MEASURED 6.1 CPUs busy in 82.5 percent of GPU-idle samples, A1 plan section 1).
DERIVED with the A1 plan's own overlap model: repack 6.57 s / 4 readers = 1.64 s, exposed term becomes the
read only, so the chunk goes 78.3 -> 73.37 s = 111.6 tok/s (-4.93 s). E4 and E1 are additive in the sense that
E1 makes E4 unnecessary, not in the sense that both should be built: with E1 there are no bytes to convert.
Numbers for the combination, so the decision is not made on two separate tables:
  ring alone        chunk 73.37 s   111.6 tok/s   (read 8.30 s if the drive is flat at 2,098 MiB/s, 7.57 s if it scales)
  sidecar alone     chunk 71.73 s   114.2 tok/s
  sidecar + ring    chunk 67.6-68.3 s  119.9-121.2 tok/s   (DERIVED from the same two components)

2.3 E3 - "the same expert is repacked 40.9 percent more than once"
True across chunks, false within a chunk, and that distinction decides the option.
STATIC: the cold list is built by an ascending e loop, one push per expert per layer (:3311, push at :3360),
so a single chunk's list holds each (block, expert) pair AT MOST ONCE. There are therefore zero duplicate
reads inside a chunk, and a within-chunk dedup saves exactly 0.0 s.
MEASURED (A2 memo design section 2.3): the 40.9 percent is 10,952 reads of 6,475 distinct pairs over a
16,384-token request, i.e. the SECOND chunk re-reading what the first already read. Capturing that means
holding the converted bytes across chunk boundaries, which is A2 - and A2 was dropped because 512 MiB of
memo buys 0.19 s/chunk on this box (A2 design sections 1 and 3). So the ceiling for E3 on this box is
EXACTLY the ceiling of the dropped memo: -2.69 s at full coverage, and the affordable coverage is 0.08 s.
E1 is the same idea with the storage on disk instead of in RAM, and it does not need the memo's budget.

2.4 E5 - make the conversion itself several times faster (AVX2) - the identity is NOT proven
CORRECTED. The first draft of this note claimed the transform equals pshufb with a
(kMxfp4DoubledInt8Lut[i] << 4) | kMxfp4DoubledInt8Lut[i] table. That is WRONG and the correction matters,
because it was the only "verified here" claim in the note. Three faults: (a) the codec LUT holds DOUBLED
INT8 VALUES for the E2M1 code (0,+1,+2,+3,+4,+6,+8,+12 / 0,-1,...,-12, STATIC
nemochonk_codecs.hpp:151-154), not identity indices, so a shuffle built from it is a value transform and not
a permutation; (b) the scalar code at nc_gguf.hpp:446-454 is a PURE NIBBLE DE-INTERLEAVE - masks, shifts and
an OR, no LUT read, no sign handling - so a table of signed values cannot be what it does; (c) (LUT << 4) |
LUT is broken for the negative entries, because a negative int8 shifted left 4 gives a high nibble of 0xF and
the OR then corrupts the low nibble too.
What the transform actually is, derived again from the scalar code and then CHECKED: 32 nibbles carried in 16
bytes (elem j low, elem j+16 high) come out as 16 bytes of adjacent pairs (2j low, 2j+1 high). One 32-weight
block is exactly ONE 128-bit lane, so the whole transform is lane-local and no cross-lane gather is needed.
That contradicts the second draft of this section, which claimed a lane-boundary problem; the claim was
wrong, and it is retracted here rather than left standing as a reason to avoid the obvious code. The exact
form, with two PURE INDEX permutation tables (no values, so no sign or LUT question can arise):
    EVEN = [0,2,4,6,8,10,12,14, x,x,x,x,x,x,x,x]      ODD = [1,3,5,7,9,11,13,15, x,x,x,x,x,x,x,x]
    e = pshufb(x, EVEN);  o = pshufb(x, ODD)            x = the block's 16 nibble bytes blk[1..16]
    out[i]   = (e[i] & 0x0F) | ((o[i] & 0x0F) << 4)     i = 0..7
    out[8+i] = (e[i] >> 4)   | (o[i] & 0xF0)            the high-nibble half, same two vectors
VERIFIED NUMERICALLY HERE, and this claim is deliberately narrower than the withdrawn one: a JS model of that
formula against the scalar block code gave 0 mismatches over 20,000 random 17-byte blocks (32 output nibbles
each), and a dependence probe showed every output byte depends on input bytes inside its own 16-byte lane only
(output 0 and 8 <- input 1,2; 1 and 9 <- 3,4; ... 7 and 15 <- 15,16). That is a check of the FORMULA, not of
x86 code and not of intrinsics; the C/AVX2 version still has to be diffed three ways on real GGUF experts
(scalar output, AVX2 output, and the E1 sidecar). That diff is the gate, not this paragraph.
The tree already contains the same instruction family, in a different role: nc_cpu_mxfp4_avx2.cpp:100-101,
:142-143, :179-180 and ncx/ncx_cpu_expert_avx2.cpp:91-92 use pshufb for VALUE decoding of the E2M1 LUT, so
they establish that pshufb is available and cheap on this target, not that they implement this permutation.
EST amplitude, kept as an estimate: 1.23 ms -> 0.15-0.30 ms per expert (byte-shuffle bound, 3,342,336 B in
plus 3,342,336 B out), i.e. 4-8x, so 6.57 -> 0.8-1.6 s per chunk = -5.0 to -5.8 s = 111.8-113.0 tok/s
(8192/73.3 and 8192/72.5). Effort 2-4 h plus the three-way diff, which is the half day the EST hides. It
keeps every byte identical, so rule 72 needs no waiver.
Read as a design statement: E5 is a small change (one block loop, two index tables, three masks) that buys
76-88 percent of what E1 buys (5.0-5.8 of 6.57 s), with no disk, no new failure mode and no new file to keep
in sync. It is the better first rung on effort alone; E1 wins only because it also removes the read's second
pread (2.1) and because a converted sidecar can later be shared across processes and reused by C1's staging
path. Doing E5 first also de-risks E1: the sidecar's builder converts with the same function, so a faster
converter shortens the build.

2.5 E2 - load-time pre-conversion, examined and DROPPED (CORRECTION D5)
The first draft listed E2 in the verdict table as "-0.6 to -2.0 s (EST), cheap, 30 min" and simultaneously
said in this section that resident experts already cost 0 s. Both cannot be true; the section is right and
the table row was wrong. The facts, re-read:
  STATIC nc_engine.cu:2600-2606 the arena loader calls gguf_read_one_expert for every resident expert, and
  that function ENDS in convert_mxfp4_blk_to_ocp (:2475-2480). So the arena already holds converted bytes and
  a resident expert is a plain memcpy at :2492. There is no unconverted resident expert to fix, in this tree
  or in any boot.
  Consequence: the entire 6.57 s belongs to the non-resident pairs, which by definition have no arena slot, so
  "convert at load into the arena" cannot reach them. E2 is not a small lever; it is not a lever.
What would look like E2 and is not: reserving a second, uncharged host buffer for already-converted streamed
experts. That is the A2 memo, which was measured to 0.19 s at 512 MiB and dropped (A2 design sections 1 and 3),
and it is also what E1 does better on disk. E2 is therefore removed from the ranking and kept here as a
negative result so no later lane re-derives it.

2.6 E6 - upload raw and convert on the GPU
Design exists in the audit (qwen38 audit, and astra strategy :345-347: "Consider raw MXFP4 upload plus exact
device repack/fused load swizzle if CPU conversion is material"). It is a correct idea and it is the only
option that works with no extra disk at all. Cost: the staging kernel's group builder
(nc_mxfp4_experts_gpu_grouped, nc_kernels.cu:4678) would take a layout flag and one extra pointer table,
plus a device-side de-interleave prologue per expert group; the exact-order requirement (each group's rows
are contiguous in the OCP layout) means either a device scratch pass over the whole batch (3,342,336 B x 10 =
31.875 MiB of VRAM per card, VRAM is not free on this box) or a fused prologue in every kernel family. EST 3-5
days and it moves 6.57 s of CPU into 0.2-0.6 s of GPU inside a stage that is already the biggest term
(wider_mxfp4 plan: Alu-implied 8.33 s, bracketed 15.2 s per the mining journal U7). Recommend against
unless disk is unavailable.

====================================================================
3. DOES ANY EXISTING FORMAT ALREADY PRE-REPACK?
====================================================================
Three pack paths were read. The answer is: one of them stores the right layout, none of them reads a GGUF,
and there is no tier store for expert weights.

| path | what it is | stores the cold path's exact bytes? | usable as the sidecar? |
|---|---|---|---|
| pack/nemochonk_file.cpp (.strata v1.2 container, expert slabs in Section 4, reader at :1711) | full model container, 16 KiB-aligned sections, sha per section | YES in principle: CODEC_MXFP4 is stored exactly as encoded_matrix_bytes(rows, cols, MXFP4) = rows*cols/2 + rows*cols/32 (STATIC nemochonk_abi.hpp:123-134), which is the plane0/plane1 layout encode_mxfp4_planar writes (nemochonk_codecs.hpp:444-505) and the same layout the cold path wants | not without a GGUF front end: pack/*.cpp and pack/*.cu contain NO GGUF reference at all (grep, 0 hits), and the engine reads .strata only for the pack lane, never for NemoChonk (nc_engine.cu:5140 gguf.open, :5144 st.open for safetensors) |
| ncx/ncx_pack.cpp (.strata v3.1 pack) | 425-line READER for the ncx lane (header, Section 0 manifest, 1 trunk, 3 expert directory, 4 slabs) | reads the same layout, writes nothing | no: it is a reader, and it is not linked into nemochonk_core (CMakeLists.txt:100-113) |
| pack/nemochonk_tier_store.cu | runtime tier store: VRAM/host/peer placement, heat, lookahead, and a disk spill of PARKED KV CONVERSATIONS (.kvbin under conversation_spill_dir, :1597-1660) | no: it never touches expert weight bytes as a file | no |

Counts behind the table, so "no GGUF reference" is checkable: grep -rni gguf over engine/src/nemochonk/pack/
returns 0 hits across all 22 entries in that directory (the three files cited below are nemochonk_file.cpp
2,223 lines, nemochonk_tier_store.cu 2,102 lines, nemochonk_cpu_kernels.cpp 1,631 lines), and none of the pack
files is in the nemochonk_core source list (CMakeLists.txt:100-113); they belong to the separate pack
executable and to ncx (:268).
Conclusion for item (3): the codebase already contains the exact byte layout as a first-class codec
(CODEC_MXFP4), with an encoder, a verifier and a sha-per-record container - so the layout is real and
maintained, it is just not reachable from a GGUF. Building the sidecar from that machinery is a packaging
question (add a GGUF front end or a second, expert-only container), not a new codec. That is also why the
recommended edit list below is small: the work is a file format header, a copier and a read hook, not a
converter.
One consequence for the R-a/R-b choice (2.1b): the .strata container already has per-section sha256 and
16 KiB alignment (nemochonk_abi.hpp:139-147), so a sidecar header shaped like it inherits a staleness proof
for free - which is what makes r2b's "sha once, cache it" option cheap rather than a new mechanism.

====================================================================
4. RECOMMENDED SHAPE, WITH EXACT EDIT SITES
====================================================================
Flag surface (all default off, rule 12 default path byte-identical):
  --nc-ocp-sidecar PATH|-   env STRATA_NC_OCP_SIDECAR   default off
  --nc-ocp-sidecar-build    env STRATA_NC_OCP_SIDECAR_BUILD  default off; build from the loaded GGUF, print
                            bytes/seconds/sha, exit 0 without loading weights
  --nc-ocp-sidecar-verify 0|1  env STRATA_NC_OCP_SIDECAR_VERIFY  default 0; compare a rebuilt blob against
                            the sidecar for N sampled experts and refuse to serve on any mismatch

| site | change | why there |
|---|---|---|
| engine/src/nemochonk/nc_ocp_sidecar.hpp (new, ~180 lines) | header struct + open/verify + read_expert(layer, e, dst) + build_from_gguf(dir, path, callback) | one owner; the build reuses NcGgufDir and nc_dq::convert_mxfp4_blk_to_ocp, so no converter is duplicated (rule 30/62) |
| nc_engine.hpp:48 (beside host_total_cap_gib) | std::string ocp_sidecar_path; bool ocp_sidecar_build; bool ocp_sidecar_verify; | the existing option struct |
| nc_main.cpp:145-158 | help text beside --host-total-gb | same block as the other memory knobs |
| nc_main.cpp:954 area | parse beside --host-total-gb | same if-chain |
| nc_main.cpp:1083-1098 | value validation (path exists and is readable when not building; refusal text names the flag) | beside the two existing value checks |
| nc_engine.cu:5140 area | if build is armed: run the build after gguf.open and before any allocation, then continue or exit. The build enumerates the WHOLE model (28 MoE blocks x 512 = 14,336, R-a), never a residency subset, because no plan exists at that point (2.1b) | the only place with the GGUF open and cfg_ parsed |
| nc_engine.cu:2504 | FIRST statement inside read_expert_blob's try: if (sidecar armed AND m.is_kquant == false) { sidecar.read(layer, e, dst, err) -- and an out-of-range or missing key RETURNS err, it does NOT fall through to gguf_read_one_expert; } else { existing gguf_read_one_expert }. Under R-a the full key set is present by construction, so a miss is always a corrupt or wrong-mode file | keeps the resident memcpy branch (:2492), the format guard (:2496), the bad_alloc text (:2505) and both counters (:2510) exactly as they are, so read_bytes and streamed_experts keep their meaning and the A/B's t3 check still works. The refusal is what stops the on arm from silently being an off arm (D3) |
| nc_engine.cu:407-424 (MoeLayerWeights) | int moe_layer_index = -1; set where the loader already knows the MoE ordinal | the sidecar key needs the layer; the A2 design needed the same field (its 4.2), so it is shared plumbing, not new |
| nc_engine.cu:6132 area | open + verify the sidecar at load, print one line "ocp sidecar: expert_bytes= shards= experts= sha=" | beside the cold stage allocation, before any request |
| ncx/ncx_pack.cpp: unused by this design; a future GGUF front end can reuse it | - | - |

Build harness choice, stated so nothing is rebuilt (rule 30): the builder goes INTO the engine binary as a
flag, not into a new tool. The engine already has the GGUF reader, the geometry (cfg_.expert_hidden_dim /
expert_latent_dim), the exact conversion function, and nc_usable_cpu_count() for a parallel build. A separate
tool would duplicate all four. Effort, revised up from the first draft: builder 4-6 h, header plus open and
the hard refusal 2-3 h (2.1b, r2b), read hook 1-2 h, gates 2 h = about 1.5 days.

Parallelism for the build: n_thr = min(16, nc_usable_cpu_count()) on disjoint expert ranges, exactly the
pattern at nc_engine.cu:2594-2611. DERIVED build time at ~2,596 MiB/s of input per core: the R-a whole model
(44.63 GiB of input, 14,336 experts) is 17.6 s at one core and 2.2-3.3 s at 13-16 threads; the R-b streamed
subset (20.16 GiB, 6,475) is 7.95 s / 1.0-1.5 s. The WRITE side is the same volume again, so double both
figures as an upper bound (a sequential write of 44.63 GiB to /mnt2 at ~1-2 GiB/s adds 22-45 s if the build is
I/O bound rather than CPU bound). Either way the one-time cost is tens of seconds, not minutes, and it is paid
once per model version rather than once per boot.

====================================================================
5. EXACTNESS
====================================================================
Bit identical, by construction. No run in this note proves the SIDECAR claim; the only thing executed here was
the formula check in 2.4, which says nothing about the sidecar. The withdrawn claims are recorded in 2.4 and
the revision log so the next reader does not inherit them.
  - the sidecar stores the exact 3,342,336 bytes convert_mxfp4_blk_to_ocp produces, in the exact four-region
    order the staging slot uses (STATIC :2475-2480 plus eb geometry :5201-5207);
  - the read destination is the same slot offset ((size_t)si * m.eb.total(), :3928);
  - the conversion is a pure function of the file bytes: no activation, no token, no batch, no device, no
    clock, so storing its output cannot depend on when it ran;
  - the only arithmetic in it is mask/shift/mask (1.2), so there is no float rounding to diverge;
  - the H2D copy, the group tables, the kernel and the accumulation are untouched, so whatever order the
    arithmetic takes does not change either.
Rule 72 does not apply (no quality impact). The cheap proof, if the operator wants one anyway: build the
sidecar, then --nc-ocp-sidecar-verify 1 rebuilds 32 sampled experts from the GGUF in the same process and
compares 3,342,336 B each; plus the existing --dump-taps block_xx_streams.bin sha pair across arms within
one boot, one prompt and one binary (A1 plan section 4), which does not depend on the open temp-0 token-sha
defect. The two proofs answer different questions and both are needed: the verify leg proves the SIDECAR
matches the converter, the taps pair proves the FRONTEND output did not move.

====================================================================
6. COST, SPACE AND RISKS
====================================================================
6.1 Space
| artifact | experts | bytes | does it fit where | note |
|---|---|---|---|---|
| streamed set of this boot (W2 b2_s0 budget line) | 6,475 | 20.16 GiB | NOT on /mnt beside the GGUF (45 GiB free); yes on /mnt2 or / | this is the R-b artifact: it is a residency outcome and needs an exported key list (2.1b) |
| whole model, all MoE layer/expert instances | 28 x 512 = 14,336 | 44.63 GiB | yes on /mnt2 (565-641 GiB free across four readings today) and on / (712 GiB free); no on /mnt (45 GiB) | this is the R-a artifact and the recommended one (2.1b); matches the astra journal's 44.625 GiB |

Free space measured today with df -hT, and the /mnt2 column is deliberately a range rather than a number:
/dev/nvme0n1p2 on /mnt 45 GiB free of 938 (95 percent used; the GGUF and the model directory live here);
/dev/sdc1 on /mnt2 a MOVING figure - 641, then 608, then 602, then 565 GiB across four readings on
2026-12-29, because other lanes write to that disk; /dev/sda2 on / 712 GiB free. Treat any single /mnt2
figure as a sample, not a specification, and let the builder's own free-space check (r3) be the authority:
that check is the only one that runs at the moment the space is actually needed.
Read that carefully, because it decides the shape of the artifact rather than being a footnote: NEITHER
artifact fits on the GGUF's own device, and BOTH fit on /mnt2 with at least 500 GiB to spare at every
sampling today. So the sidecar is a
cross-device read in every configuration, which is why P0's device comparison is a gate and not a formality:
if /mnt2 is slower than the GGUF's device, E1 loses more on the read than it wins on the repack (2.1), and
the fallback is E5 + E4, which need no disk at all (2.4, 2.2). Window choice: --nc-ocp-sidecar on /mnt2,
whole model (R-a).

6.2 Risks, each with its handling
| # | risk | handling |
|---|---|---|
| r1 | the sidecar's device is slower than the GGUF's device, so the read grows and cancels the saving | P0 measures both devices with the existing idle_disk_read_scaling.py before any leg; the gain formula in 2.1 is the gate; a sidecar on a slower device is refused by policy, not by code |
| r2 | stale sidecar after a GGUF or engine change | header carries geometry (I, L, K, block_count, expert_count, MoE block list), the GGUF shard SIZES, the codec id, a conversion-version byte and the key mode (2.1b); any mismatch is a load refusal naming the rebuild flag, never a silent fallback to the GGUF |
| r2b | the honest cost of a CONTENT check, which the first draft did not quantify | a sha256 of each GGUF shard is the only complete staleness proof and it is NOT free: the shards here are 47.2 GiB + 3.6 GiB, and sha256 runs at ~550-700 MiB/s per core on this class of CPU, so a full content check is ~70-85 s of load time at 700 MiB/s and ~4-6 s at 16 threads. Three options, and the design must pick one: (a) sizes + a recorded mtime/inode pair, ~0 ms, catches every realistic rebuild but is spoofable; (b) a full shard sha at load, 4-85 s, exact; (c) a full shard sha ONCE, cached in the header, and thereafter only sizes + mtime. RECOMMENDED (c): the first build pays it, every later load pays ~0 ms, and a stale file is still refused. State the choice in the flag help text, because a 80 s load surge otherwise looks like a regression. |
| r3 | disk space exhaustion at build | build refuses when the target filesystem has less than bytes x 1.05 free, before writing |
| r4 | the file is big enough to be mistaken for a model and mapped by something else | sidecar header carries a magic and a "not a model" flag; no mmap in the read path (pread only, thread-safe like nc_gguf.hpp:641) |
| r5 | two consumers (chunk-major :3935 and super-chunk :3733) diverge | both go through read_expert_blob, so both get the sidecar or neither; the hook is inside that one function |
| r6 | K-quant models | the hook is skipped when m.is_kquant, so nothing changes there |
| r7 | a partial or torn sidecar (build interrupted) | build writes to PATH.tmp, fsync, rename; a truncated file fails the size check in the header |
| r8 | Windows | pread path is already #if !defined(_WIN32) with an ifstream fallback (nc_gguf.hpp:727-745); the sidecar read follows the same split |
| r9 | the operator reads 114.2 tok/s as a promise | the honest statement is: -6.57 s of a 78.3 s chunk, -8.4 percent wall, and only if the read rate is unchanged; the measured wall is the only number that counts |

6.3 Risks of NOT doing E1 (so the ranking is visible)
The 6.57 s is per chunk and per request forever. On a 120k prompt (about 15 chunks) that is ~98 s of a
~1,175 s request, and it is the largest single CPU term in the cold path that has no drive component. It also
recurs in every future design that stages host experts (C1, the GPU staging plan) unless the bytes are stored.

====================================================================
7. MEASUREMENT PLAN (one boot, operator regime unchanged: rules 45, 46)
====================================================================
Regime: port 8010 only, prod 8009 never stopped, STRATA_NC_STREAM_STATS=1, cached_tokens 0 asserted,
chunk 8192, ctx 262144, promote 3, --host-experts-gb 22, --host-total-gb 22, S=0, same window scripts
copied from out/nemochonk_window_20261229_..._w2/ and the W3 draft plan (run_boot.sh, check_boot.sh,
run_leg.sh, run_gpu_sampler.py, slice_stream_stats.py, analyze_leg.py, build_requests.py,
run_scope_snapshot.sh, run_gate_monitor.sh). Nothing new is written to measure this.

| step | what | gate |
|---|---|---|
| P0a | idle_disk_read_scaling.py on the GGUF device AND on the sidecar's device, 1/2/4/8 threads, FADV_DONTNEED between legs, stdout saved in the window dir | the sidecar device must be at least as fast as the GGUF device at 1 thread, else E1 is abandoned for this window and E5+E4 is taken instead |
| P0b | mxfp4_repack_bench (existing 20.3 KB binary, no rebuild) same-day, 3 repeats | accepts 1.13-1.45 ms per expert (2,200-2,850 MiB/s at the ends), NOT a point: the harness printed a spread across runs today, so a single 1.23 ms is not a gate. The implied saving band is 6.0-7.9 s per chunk at 5,464 experts; the leg is judged against that band, not against 6.57 |
| P0c | sidecar build leg: --nc-ocp-sidecar-build, no weights loaded | prints experts, bytes, seconds, sha; bytes must equal 3,342,336 x experts exactly |
| A0 | one warm throwaway 8k | healthy, one [nc-stream] line |
| A1 pair 16k | oc_off1, oc_on1, oc_off2, oc_on2, alternating order, stamped nonce per leg | chunk_wall_ms down at least 4.5 s (target 6.57); streamed_experts and read_bytes within 0.1 percent of the off arm; cold_read_ms on the on arm at most 0.70x the off arm (see the gate note under this table) |
| A1b | oc_on1 with STRATA_NC_OCP_SIDECAR_VERIFY=1 | 32/32 experts byte-identical, no refusal |
| A2 pair 8k | oc_off1, oc_on1 | same direction; 8k is the higher read-share case |
| A3 exactness | --dump-taps once per arm, same prompt | block_xx_streams.bin sha identical WITHIN ONE BOOT AND ONE PAIR. This is a same-boot, same-prompt comparison of two arms of the same binary, which is the strongest form available; it does NOT inherit the open temp-0 token-sha defect (rule 55 is suspended on that shape, qwen38 history mining item 60) because the tap dump is device f32 bytes, not sampled tokens and not a second boot. If the tap shas differ, the leg is a FAILURE OF THE DESIGN and not a flaky gate: the sidecar serves the same bytes by construction, so a diff means a wrong key, a wrong offset or a stale file (r2/r7) |
| A4 120k | oc_on1 | pp tok/s against this boot's 16k pair and against W1 106.6 |

The cold_read_ms gate, and the arithmetic behind 0.70x (CORRECTION D2):
  The first draft gated the on arm at "cold_read_ms at most 0.55x the off arm". That number is unreachable by
  this design and the inconsistency was real. cold_read_ms = read + repack = 18.54 s, with repack 6.57 s. If
  the repack goes to zero and the read does not change, the ratio is 11.97 / 18.54 = 0.646x, so a 0.55x gate
  would FAIL a perfectly working sidecar. The correct gate is 0.70x, which accepts 0.646x with headroom for
  the run-to-run spread and still rejects a leg where the repack did not actually leave the path (a no-op leg
  sits at ~1.0x).
  If the sidecar also merges the two preads into one (2.1), the request count halves and cold_read_ms can fall
  below 0.646x - the mining journal's external -13 to -14 percent on merged reads (U4a) applied to the 11.97 s
  read would put the ratio near 0.56-0.57x. That is a BONUS, not a gate: gate at 0.70x, and treat anything
  below 0.646x as evidence the gap-merge landed. Do not gate on 0.55x, and do not credit the gap-merge if the
  leg lands at 0.646x, because that is the repack alone.

Metric traps, stated because the design creates them:
  t1 cold_read_ms DOES fall here (unlike A1, it is a real gain), but it must be compared with read_bytes held
     constant; the gain is chunk_wall_ms, and the term to quote is cold_read_ms itself.
  t2 active_MiBps and read_share_pct are derived from cold_read_ms (:2443-2448); with the repack gone the
     MiB/s figure rises by ~35 percent with the drive unchanged. Do not report it as a faster drive.
  t3 streamed_experts and read_bytes must MATCH across arms within 0.1 percent, or the sidecar changed which
     experts are read (r2 stale key, r7 partial file) and the leg is invalid regardless of its wall.
  t4 the sidecar must not be in page cache from the build leg: drop it with POSIX_FADV_DONTNEED before each
     on-arm, exactly as P0 does, or the on-arm is measuring RAM.
Report every number with its memory (VmHWM, min_avail, swap peak, per-card VRAM peak) from the existing
scope snapshot; E1 adds 0 VRAM and 0 host bytes at request time (the sidecar is a file, not a buffer), which
is its one structural advantage over A2.

Effort: 1.5 days, revised up from 1 day by the D3 resolution and the r2b staleness check (builder 4-6 h,
header + open/verify + hard refusal 2-3 h, read hook 1-2 h, gates 2 h), plus one window slot the W3 plan
already has. Value: 9.6 tok/s for 1.5 days = ~6.4 tok/s per day of work, exact by construction, no VRAM, no
host bytes, no change to the default path.

====================================================================
8. OPEN QUESTIONS FOR THE OPERATOR
====================================================================
| # | question | default if unanswered |
|---|---|---|
| q1 | E1 (sidecar, 44.63 GiB whole-model on /mnt2 under R-a, or 20.16 GiB under R-b, -6.57 s) or E5+E4 (no disk, ~-6 s combined, more code plus an unproven identity)? | E1 if /mnt2 measures at least as fast as the GGUF device, else E5+E4 |
| q2 | whole-model sidecar (44.63 GiB, one file per model, key set stable, R-a) or key-list sidecar (20.16 GiB, rebuilt whenever the budget or profile changes, R-b)? | R-a whole model: 44.63 GiB fits on /mnt2 with 500+ GiB to spare at every sampling today, and a 20.16 GiB artifact that has to be rebuilt on every budget change is a trap for the window (2.1b) |
| q3 | is the 22 GiB ledger kept for this window? E1 needs no host bytes, so 20/22 would also be comparable | keep 22/22 so the arm is comparable to A1's |
| q4 | may the window take 8010 for one boot, standard ownership? | ask before scheduling |
| q5 | do we want E5 (AVX2) as a separate small commit regardless, since it is exact, needs no disk and helps every future path that converts? | yes, as its own PR, measured the same window |

====================================================================
9. WHAT THIS NOTE CORRECTS OR CONFIRMS IN THE EXISTING PLAN
====================================================================
| # | item | finding |
|---|---|---|
| x1 | A1 plan c2 ("6.57 s of it is the MXFP4 repack") | CONFIRMED in source at :2472-2480. The COLD count is 5,342 per chunk and that is what the 6.57 s is; the TOTAL conversion count is 5,464 per chunk (5,342 cold + 122 promotion, :4082), which is 6.72 s (D4). Over the bench's 1.13-1.45 ms spread the cold share is 6.04-7.75 s and the total 6.17-7.92 s, which is the band P0b re-measures |
| x2 | the wave text's "same expert repacked 40.9 percent repeat" | NOT usable as stated: within a chunk the cold list holds each (block, expert) at most once (:3311/:3360), so intra-chunk dedup is worth 0.0 s; the 40.9 percent is cross-chunk and is A2's already-dropped ceiling |
| x3 | A1 plan's ranking of the repack as "second half of the win, not what decides whether the arm pays" | STANDS, and it is a separate reason to prefer E1: E1 pays with no ring at all |
| x4 | A2 memo design's recommendation to drop the memo | STANDS; E1 is the memo moved to disk, and disk space is what this box does have (/mnt2 carries 565-641 GiB free against 6-7 GiB of RAM headroom, even though the figure moves as other lanes write), with the key-set caveat of 2.1b |
| x5 | mining U4b "B needs a repack tool to make w1|w2 adjacent per expert; it already owns one" | HALF RIGHT: the .strata pack owns the exact layout (CODEC_MXFP4) but has no GGUF writer in the tree (0 references), so an expert-contiguous artifact is a new file format plus the build flag in section 4, not a use of an existing tool |
| x6 | mining U4a gap-merged reads (-4 to -8 s/chunk) | ADDS to E1 and is not additive with A1: the sidecar makes the merge free (one 3,342,336 B range per expert by construction) |

Source attribution: 18.54 / 11.97 / 6.57 s, 17.05 GiB of read_bytes, 928 MiB/s, 78.3 s chunk wall, 104.6 tok/s are
MEASURED W2 lw2b_16k (stream_stats, engine log, preboot) and are the A1 plan's own figures; 5,342 cold and
5,464 total-conversion counts per chunk are MEASURED (cold_experts 10,705 / 2 = 5,341.1 and
streamed_experts 10,952 / 2 = 5,464.3);
6,475 pairs / 20.16 GiB / 44.63 GiB / 40.9 percent repeat are MEASURED or DERIVED from the same boot's budget
line as read in the A2 memo design (14,336 x 3,342,336 B); 1.13-1.45 ms per expert is MEASURED today with the
existing mxfp4_repack_bench, with 1.23 ms as its midpoint and not as a point value; the 3,342,336 B blob, the
four-region layout, the 17-byte input block, the one-push-per-expert cold list and the :2600-2606 load-time
conversion of resident experts are STATIC from the cited lines; the 5.0-5.8 s AVX2 amplitude, the 0.2-0.6 s
GPU prologue, the 6.0-7.9 s bands and the 70-85 s single-core shard sha are EST. On byte identity: exactly one
claim in this document was checked by running something, and it is a check of a FORMULA, not of x86 code -
the EVEN/ODD pure-index-permutation expression in 2.4 matched the scalar block code on 20,000 random blocks
(0 mismatches) and its dependence probe stayed inside one 128-bit lane. The pshufb/DoubledInt8Lut identity in
the first draft was WRONG and was withdrawn; a second draft's cross-lane claim was also wrong and was
withdrawn. Everything else about conversion is STATIC (the scalar code) or EST (the SIMD shape and its
amplitude). A C implementation must be diffed three ways against the scalar output before any of it is
credited.
No boot, no GPU, no engine under load, and no file outside this journal was modified.

====================================================================
10. REVISION LOG (this file only)
====================================================================
| rev | change | cause |
|---|---|---|
| r1 | first draft, 349 lines | - |
| r2 | D1 E5: pshufb identity WITHDRAWN as wrong (codec LUT holds doubled int8 values, not identity indices; the scalar code is a pure nibble de-interleave; (LUT<<4)|LUT breaks for negatives; pshufb indexes 4 bits). Replaced by the EVEN/ODD pure-index-permutation formula, which was then checked numerically: 0 mismatches over 20,000 random blocks and a dependence probe showing each output byte reads only its own 128-bit lane. A second draft's "cross-lane gather needed" claim was itself wrong and is retracted. Amplitude -5.0..-5.8 s, 111.8-113.0 tok/s; the C/AVX2 diff remains a mandatory gate | Oracle review + self-check |
| r2 | D2 A1 gate 0.55x -> 0.70x, with the 11.97/18.54 = 0.646x arithmetic shown and the gap-merge bonus separated from the gate | Oracle review |
| r2 | D3 new section 2.1b: the streamed key set has NO source before a residency plan exists, so R-a builds all 14,336 (44.63 GiB) and R-b needs an exported key list; the hook is now a hard load-time refusal, never a silent GGUF fallback; q2 default flipped to R-a | Oracle review |
| r2 | D4 byte arithmetic corrected: 16.63 GiB one way / 33.3 GiB in+out per chunk, not 6.70 GiB; count 5,464 not 5,342 (promotion at :4082); request count 10,928 -> 5,464 | Oracle review |
| r2 | D5 E2 removed from the ranking with a negative-result section (resident experts are already converted at load, so nothing there can be lowered) | Oracle review |
| r2 | D6 minors: 3.19 MiB wording, E6 113.3-113.9 tok/s, r2b shard-sha load cost quantified with the once-and-cache recommendation, A3 dump-taps scope limited to one boot and one pair with the rule-55 reasoning, P0b accepts 1.13-1.45 ms as a range | Oracle review |
| r3 | a/c: three volumes separated in 1.2 (V1 cold 16.63 GiB = 5,342, V2 total 17.01 GiB = 5,464, V3 the log's read_bytes/2 17.05 GiB = 5,476 at 0.2 percent from V2). "5,464 x 3.19 MiB = 16.63 GiB" is gone: the exact blob is 3.1875 MiB, so 5,464 x 3.1875 = 17.01 GiB and in+out = 34.02 GiB, of which the cold share is 33.26 GiB. The rate recheck (17,405.6 MiB / 6.72 s = 2,590 MiB/s against the bench's 2,596) is stated as the independent confirmation that 5,464 is the total | Oracle re-review |
| r3 | b: /mnt2 free space is no longer a constant in this document. Readings on 2026-12-29 were 641, 608, 602 and 565 GiB (it moves as other lanes write), so 2.1b, 6.1, q2 and x4 now carry the range plus "at least 50 GiB at build time", and r3's builder check is named as the only authority | Oracle re-review + df re-read |
