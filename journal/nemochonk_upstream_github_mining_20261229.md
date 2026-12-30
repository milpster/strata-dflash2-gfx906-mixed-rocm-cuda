NemoChonk gfx906 MoE prefill: upstream GitHub technique mining (work-order group 2)
2026-12-29. Read-only. Only file written: this one. No engine edit, no build, no boot, no GPU, no 8009/8010,
no commit, no prod contact.
Project /mnt/srcds/land-nemochonk/merge, branch nemochonk-merge, HEAD 0131576af5 (engine 8c93e80d98,
nc_engine.cu unchanged since).

Labels: MEASURED-EXT = a number recorded by the cited external source. DERIVED = arithmetic on a measured
number, shown. STATIC = read from local source, not run. EST = a model with no measurement.
Nothing here is a NemoChonk measurement. No claim in this file was produced by running this box.

Anchor wall (from journal/nemochonk_w2_analysis_and_next_wave_plan_20261229.md 1.1, MEASURED, 16k S=0
column of that table, i.e. leg lw2b_16k, 8192-token chunk equivalent, 104.6 tok/s):
  cpu_join 32.06 s, gpu_sync 23.01 s, cold_read 18.54 s, router_sync 4.24 s, promo 0.23 s, h2d 0.05 s,
  summed 78.13 of a 78.3 s chunk. Two byte figures must be kept apart: read_bytes 17.01 GiB is the total
  streamed volume including promotions, while cold_read 18.54 s is the cold read alone, about 16.63 GiB,
  i.e. ~919 MiB/s. Drive measured 2,098 MiB/s. Read stage is 32 MiB / 10 slots, depth 1-2
  (nc_engine.cu:604 COLD_STAGE_BUFS=2, :6134 cslots, nc_gguf.hpp:732 pread).
  Grouped MXFP4 W1/W2: 60.5 instr/token, 8 FMA, 50/52 VGPR, 0 spill, 1301/1251 instr bodies.

====================================================================
1. DUPLICATION MAP - what this box already has a design for
====================================================================
| idea class | existing design | verdict for this mining pass |
|---|---|---|
| deep async read ring + O_DIRECT for streamed experts | A1 in w2_analysis 3.1 (from the Qwen3.8 lane) | UPSTREAM AGREES AND ADDS PARAMETERS. Do not re-design; import the ring geometry and the measured magnitude (U1) |
| cross-chunk read-once / memo | A2 in w2_analysis 3.1 | unchanged; U5 shows a cheaper first step |
| GPU staging of host-resident misses | C1 in w2_analysis 3.3 | untouched by upstream; no external analogue found |
| wider MXFP4 groups | C2 + wider_mxfp4_implementation_plan | UPSTREAM DOES NOT SUPPORT THE WIDTH AS WRITTEN. U2 prices occupancy, U10 removes one proposed variant |
| dense FP16 dense-GEMM route | B2 + qwen38 audit P3 | UPSTREAM SUPPORTS IT WITH LARGE MEASURED GAINS AND ONE HARD WARNING (U8) |
| tolBLASt / hipBLASLt as an alternative | open question | CLOSED: not available on gfx906 (U9) |
| cross-card pipeline, ring-2 | C3 | untouched; U11 corrects one constant (handoff rate) and kills graph plumbing |
| DSA indexer + attention | C5 | U10 partially argues against two of its proposed variants |
| rocBLAS solution table | B3 (dropped) | U8 does not resurrect it; the table is a small multiplier on a small stage |

====================================================================
2. TOPIC 1 - ASYNC I/O AND EXPERT STREAMING ON LINUX
====================================================================

U1 (rank 1, duplicates A1 - as corroboration and parameter source)
  Source: ggml-org/llama.cpp docs/moe-cache.md (master) and PR #33698 "moe-cache: pipelined direct I/O
  reads of the uploaded experts" (merged 2ed8d09, Dec 2026); earlier sweep in PR #34226; trigger policy in
  docs/moe-cache.md "Models larger than the RAM".
  What it does: when unpinned mmap'd host experts exceed 1.2x available memory (cgroup limit on Linux), the
  MoE cache stops faulting pages and reads with direct I/O: "8 threads read the experts into a ring of slots,
  and each slot is uploaded as soon as its read is done, so the reads overlap the uploads." The PR commit
  text gives the exact geometry: "a ring of 32 pinned slots of 2 MiB per device instead of a 512 MiB stage.
  Each slot is uploaded as soon as its read is done, and an event recorded after the upload gates the reuse
  of the slot, so the reads overlap the uploads and no synchronize is needed between calls." For large
  batches the uploads are queued and issued together at the end of the expert copy, "so that the pipeline is
  not drained after each run of experts". Platforms: Linux O_DIRECT, Windows unbuffered overlapped, macOS
  F_NOCACHE; staging 64 MiB per GPU in all three.
  Measured magnitude: UNVERIFIED. The prompt 23.8 -> 69.2 t/s table (direct I/O off / auto / force-off) is
  attributed to PR #34226 by a search result, but the fetched PR body does not contain that table, so this
  file does not carry it as evidence. What IS verified from the fetched text of #33698 and docs/moe-cache.md
  is the mechanism (8 threads, 32 x 2 MiB pinned ring, event-gated reuse, issue-at-end for large batches,
  the 1.2x-available-memory trigger). No magnitude is claimed from upstream.
  Applicability to NemoChonk: exact. B reads experts one at a time with a synchronous pread inside the
  dispatch (two slices per expert, see U4a), through 2 ping-pong buffers of 32 MiB (10 experts), i.e. 32 MiB
  in flight at depth 1.
  Gain rationale tied to the 78.3 s wall: cold_read 18.54 s = ~16.63 GiB at ~919 MiB/s of a 2,098 MiB/s
  drive (17.01 GiB is read_bytes including promotions; the cold figure is stated separately here).
  Ring geometry, with the two read units kept apart so they cannot be confused:
    - llama.cpp's unit is 2 MiB (its own slot size, for its own expert layout);
    - NemoChonk's read unit is one tensor slice of 1.594 MiB, and an expert is two slices = 3.1875 MiB.
  Stated per card: 32 slots x 1.594 MiB = 51 MiB, or 32 slots x 3.1875 MiB (one expert blob per slot) =
  102 MiB per card, 204 MiB for the pair. U1's own arithmetic below prices the blob unit, so the figure to
  carry forward is 32 x 3.1875 MiB = 102 MiB per card. A 64-slot ring at the same unit would be 204 MiB per
  card, 408 MiB for the pair.
  At the drive's own measured rate the same cold volume (16.63 GiB = 17,029 MiB) is 8.12 s, so -10.4 s/chunk
  if the term is fully exposed: 104.6 x 78.3/(78.3 - 10.4) = 120.7 tok/s. That is inside W2's existing A1
  band 115-127, and it is EXACT by construction (same bytes, same offsets).
  Effort: unchanged from A1, 3 days. Memory: the ring is pinned host memory on a budget that is already
  exactly full at 20.00/20.00 GiB, so any ring arm boots with --host-total-gb 22 (w2_analysis 2.8 #3). The
  ring itself is the smaller part of that: 32 x 3.1875 MiB = 102 MiB per card, 204 MiB for the pair.
  New content worth importing that A1 does not state: (a) the ring geometry (upstream's own unit is
  32 slots x 2 MiB per device; see the unit warning above before copying the number), (b) the slot-reuse gate
  is an event recorded after the upload, not a stream synchronize, (c) large-batch uploads are issued
  together at the end of the copy phase rather than drained per expert run, (d) the 1.2x-RAM trigger, which
  tells us B is firmly in the direct-I/O regime and that page-cache arms are the wrong default here (B's
  rchar equals read_bytes on every leg: zero page-cache hits).

U2 (rank 2, analysis, not code) - the measured ALU ceiling at low occupancy. See section 3 (U6-related row);
  it is listed once, under topic 2, because it is a VALU-occupancy fact.

U3 (rank 5) - io_uring instead of libaio io_submit
  Source: PR #31469 "llama : add out-of-core MoE expert streaming with VRAM slot pool and RAM victim cache"
  by zyxciss (ggml-org/llama.cpp). Describes itself as an "asynchronous io_uring / O_DIRECT pager"; the
  commit text: "Streams routed-expert weight slices straight out of the GGUF with O_DIRECT via io_uring into
  pinned staging, then DMAs them to the caller. The kernel page cache is never consulted." Also measured
  there: slice alignment overhead 0.120% for O_DIRECT alignment-down.
  Background on the syscall choice: YDB engineering blog "How io_uring Overtook libaio" (measured across
  kernels; io_uring consistently ahead, with an IOMMU trap noted).
  Applicability: A1 as written in the Qwen3.8 lane uses io_submit. io_uring with IORING_SETUP_SQPOLL removes
  the submit syscall from the calling thread entirely, which matters here because the engine thread is the
  same thread that does cpu_join 32.06 s of work. Both are viable; io_uring is more portable to newer kernels
  and needs no signal-based AIO completion.
  Gain rationale: not additive to U1. It is a second-order choice of mechanism once depth exists. Its one
  independent value is CPU-side submission cost, and B's CPU is the measured bottleneck in 82.5% of the
  neither-busy samples.
  Effort: +1 day over io_submit. Exact: reads are unchanged.
  Two hard negative lessons from the same PR, both directly applicable:
  (a) "Prefill paging now gated on the shared moe_chunk_max ceiling so both graph remap and callback agree:
      large prefill batches run full tensors with zero QD1 stalls (fixes a 4x PP collapse from unconditional
      paging)". A slot-pool pager applied to prefill collapsed prompt processing 4x. B's cold path is a
      prefill pager already, and this warns that shrinking the unit of streaming (per slot) without keeping
      the batch large is a loss.
  (b) "Admission control keeps a demand reserve of free staging slots and the pager drops stale
      completed-unclaimed reads first, so prefetch can never starve demand", and "batch pinning so a miss
      never evicts an expert the current batch still needs". Any look-ahead added to A1 needs both.

U4 (rank 4) - on-disk expert layout and gap-merged slice reads
  Source: doramirdor/mbolt (documented in ggml-org/llama.cpp discussion #18758, "Mmap faster than direct I/O
  for MoE models"). MEASURED-EXT on Qwen3-Next-80B-A3B IQ3_XXS, M5 Pro internal SSD:
    - explicit slice reads (pread of the selected experts' non-resident slices as sorted, gap-merged ranges,
      mincore-checked) beat page faults by +13-14% end-to-end on both stock and relaid-out files;
    - replaying the exact per-token read pattern, cold: co-activation-ordered expert layout cuts reads/token
      1418 -> 775; an interleaved layout where each expert's up|gate|down are contiguous cuts it to ~370,
      "2.23x faster cold decode I/O".
  Applicability to NemoChonk: two separate pieces.
  (a) Gap merging. B reads each expert as TWO separate slices that sit far apart in the GGUF, w1 and w2
      (nc_engine.cu:2468-2469 and :2473-2474 inside gguf_read_one_expert, one read_slice per tensor, via
      nc_gguf.hpp:642). Each slice is 1,671,168 B = 1.594 MiB (raw_w1/raw_w2 built at nc_engine.cu:2333-2334
      from nc_config.hpp:83-84: 4096 rows x 768 values at 17 B per 32-value block). So the read UNIT is
      1.594 MiB and an expert costs two of them.
      Within one tensor, only CONSECUTIVE ids (e, e+1) are adjacent, so a merge is possible only between
      experts that are both cold and adjacent in the batch, and only inside one stage batch of
      g.cold_stage_slots = 10 experts (nc_engine.cu:6134; the batch loop is :3911-3926). The S=0 anchor leg
      reads through the chunk-major call site :3935, not the super-chunk site :3733.
      Order: CONFIRMED ascending, so the merge is available in principle. The cold plan is built by an
      ascending e loop (nc_engine.cu:3311-3360) and consumed in that order (:3911-3926). The earlier caveat
      in this note is therefore resolved: YES, ascending.
      Arithmetic per 8192-token equivalent: ~10,930 preads (~21,900 per full 16,419-token chunk), observed
      ~1.73 ms per request (18.54 s / ~10,700), ideal 0.76 ms for 1.594 MiB at 2,098 MiB/s, so ~56% of the
      per-request cost at depth 1 is not transfer. Merging a consecutive pair replaces two 1.73 ms requests
      with one 3.19 MiB request of ~2.49 ms, i.e. ~0.97 ms saved per merged pair; at full density that is
      ~5.2 s/chunk, and the band is -4 to -8 s/chunk.
      Density, and it is the limit on the claim: at 16k, 10,705 cold experts over 28 layers is ~382 of 512
      experts per layer; at 8k it is 6,412 over 28, i.e. ~229 of 512. So "halves the request count" holds
      near full density and less so at 8k.
      NOT additive with U1 as written. The 56% non-transfer is depth-1 per-request latency, which an
      asynchronous ring of 32 outstanding reads is designed to hide. U1 and U4a attack the same 18.54 s from
      the same direction; the merged-request saving must be modelled against a ring that already overlaps the
      per-request cost, and must not be summed with U1's -10.4 s.
  (b) Expert-contiguous pack file. B needs a repack tool to make w1|w2 adjacent per expert; it already owns
      one (engine/src/nemochonk/pack/nemochonk_file.cpp, nemochonk_tier_store.cu, ncx_pack.cpp). The
      measured external gain for the layout alone is up to 2.23x on cold read requests. B's physical volume
      would not change; the request count would fall from ~2 per expert to 1.
  Effort: (a) hours, (b) days. Exact: both are the same bytes; a repack must be verified byte-for-byte
  (ncx_pack.cpp already has that habit).

U5 (rank 6) - probe the drive's own depth/size knee instead of assuming it
  Source: magnitudedev/magnitude, inference/seismic/io/src/disk/probe.rs (long design note in the source).
  MEASURED-EXT specimens it reports: GB10 NVMe reaches 10.1-10.2 GB/s at 8 MiB in flight in reads of 128 KiB
  to 2 MiB, but only 4.5-5.2 GB/s at 2 MiB; a 1.9 MB record alone reads in 0.41 ms as one read and 0.65 ms
  as fifteen 128 KiB reads at once; an RTX 3090 host (Xeon E5-2696 v3) needs 16 MiB in flight in 128 KiB
  reads to approach the device's 3.6 GB/s; threads reading the same sizes reach 5.1 GB/s where the engine
  reading the same ranges reaches 3.86.
  Applicability: B has one measured point (2,098 MiB/s at 4 readers, parallel_expert_io_prefetch:215-240) and
  one measured operating point (~919 MiB/s at depth 1). A 1-hour probe on this NVMe at 0.5/1/2/4 MiB reads at
  1/2/4/8/16/32 in flight would set A1's ring size and read unit from data rather than from llama.cpp's
  defaults for a different drive. The note's own conclusion is the transferable rule: "so only a volume can
  say how it is read best, and it is probed".
  Effort: half a day, no engine code. Value: prevents buying the wrong ring geometry.

U6 (rank 9) - WILLNEED on routed experts only
  Source: llama.cpp PR #26003 "--lazy-experts", commit 5463696. "only non-expert regions are prefetched and
  experts fault in on demand", and it records that with enough RAM "system page cache turns out to be more
  efficient at managing the experts if you give it all the free memory". Also fixed a real trap: posix_madvise
  ranges must be page-aligned.
  Applicability: low for B today. The trigger in U1 (1.2x available memory) is the reason: B reads ~16.6 GiB
  per chunk with zero page-cache reuse, against a 22 GiB cgroup (memory.max 23,622,320,128 B) and 9,375 MiB
  = 9.16 GiB minimum available on the anchor leg (window_summary.txt:37, b2_s0_monitor.txt:17). A
  page-cache arm is only worth revisiting after A2's memo exists, and A2 already covers the profitable part.
  Note: engine/include/strata/kernels/ngram.hpp:287-288 already records that MADV_RANDOM is a no-op on Linux.

====================================================================
3. TOPIC 2 - MoE GROUPED GEMM, TOKEN LOOP AND REGISTERS ON gfx906 / CDNA1
====================================================================

U7 (rank 2 overall, zero code) - MEASURED occupancy ceiling, which can account for most of the missing 1.8-2.4x
  Source: LaoBro/ComfyUI-GPU-Tuning docs/GFX906_EXPERIMENTS.md and docs/GFX906.md. Measured on MI50/MI60
  gfx906, per-die at 60 CU @ 1725 MHz. Nominal 1-MAC/lane rates computed from those clocks:
    pure v_fma_f32 loop, 4 / 8 / 16 waves per SIMD : 3.64 / 4.80 / 5.69 TMAC/s  (nominal 6.624) = 55 / 72 / 86 %
    pure v_pk_fma_f16  , 4 / 8 / 16 waves          : 6.28 / 9.56 / 11.39 TMAC/s (nominal 13.25) = 47 / 72 / 86 %
    pure dot4 loop     , 4 / 8 / 16 waves          : 12.9 / 16.4 / 18.0 TMAC/s (nominal 26.5) = 49 / 62 / 68 %
    pure dot2 loop with 8 accumulators, 16-32 waves: 12.0 TMAC/s (nominal 13.25) = 90 %
    "4-wave VALU ceiling": dot2 7.23, dot4 12.8 TMAC/s.
  The four rules the same page draws from it, verbatim in meaning: "1 block/CU = 4 waves + a big register
  tile is the common optimum here, not more waves"; "pure fp32 FMA is faster than the dot paths where the
  conversion cost cannot be amortised"; "do not use launch_bounds to force occupancy, reduce live ranges and
  let the allocator place it" (forcing it spilled 163 B and ran 7.7x slower); "b128 LDS access is far faster
  than b32" (LDS measured 1.9-3.9 / 4.3-8.8 / 9.5-11.2 TB/s for b32 / b64 / b128, same source).
  Why this matters to NemoChonk, and it is the single most useful external fact in this file:
  wider_mxfp4_implementation_plan 2.5 derives an ALU-implied MoE stage of 8.33 s from 26.8 TFLOPS pair peak
  at 12.9% FMA density, and then cannot explain the design's 15-20 s estimate (gap 1.8-2.4x). That 8.33 s
  number assumes every FMA issues at the full nominal rate. B's grouped kernel runs at 50 VGPR, which is
  4 waves/SIMD and 8 CTAs/CU (wider_mxfp4:2.2), and at 4 waves the measured ceiling of a pure
  dependency-limited 1-MAC loop is 55% of nominal. Substituting 0.55 gives
  28.8 TFLOP / (26.8 x 0.129 x 0.55) = 15.2 s/chunk, which sits inside the design's own 15-20 s band.
  What this does and does not establish, stated as narrowly as the evidence allows: it shows the 8.33 s
  DENOMINATOR was optimistic by roughly 1.8x and that the gap is the low-occupancy VALU ceiling rather than
  a scheduling bug or a mystery. It does NOT measure NemoChonk's stage, and 15.2 s is not a measurement of
  this kernel: the 55% comes from synthetic loops on another project's card, the 12.9% FMA density is a
  static count, and the real kernel is LDG-latency bound rather than purely dependency bound. Treat 15.2 s
  as an upper-bracket prior for planning, and the timer in the plan's step 0 as the only source of truth.
  Consequence 1 (raises the value of step 1): the mask rewrite is worth 1.91x on a 15.2 s bracketing value
  rather than on 8.33 s, i.e. -7.2 s/chunk -> 104.6 x 78.3/(78.3 - 7.2) = 115.2 tok/s, against the plan's
  112.4 tok/s at the 8.33 s denominator. Both are planning figures until step 0 runs; the point is that the
  plan's open point P2 should be answered toward the larger stage, not the smaller.
  Consequence 2 (argues against G=32 at the first rung): the measured curve rises steeply with waves, so
  halving waves/SIMD from 4 to 2 (the plan's own register estimate for G=32) moves the kernel down that
  curve. G=32's estimated +9% from weight-load sharing is therefore not obviously positive once occupancy is
  priced. G=16 (no occupancy change, 6.3% predicted) and the LDS-resident R-row variant are the rungs the
  external data supports. This is an EST argument layered on a MEASURED-EXT throughput curve; it is a
  direction, not a prediction.
  Consequence 3 (bounds every "2x packed" hope): dot4 at 4 waves is 48% of its nominal and dot2 55%, so the
  2x packing advantage survives but the occupancy penalty applies to it identically. No packing trick
  recovers the 55% -> 86% gap except more waves or more ILP.

U8 (rank 5) - DPP / ds_swizzle instead of __shfl_xor in the per-row reduction
  Source, three independent gfx906 projects, same conclusion:
    - exabit-io/llama.cpp-gfx906-tuning ISA-NOTES.md s.3b: "__shfl_xor compiles to ds_bpermute_b32 on GCN, a
      trip through the LDS crossbar; DPP row shifts and v_readlane do the same in-register. Every kernel's
      final per-row reduction pays it. Small, and in every kernel."
    - LaoBro GFX906_EXPERIMENTS (hardware note): "DPP / ds_bpermute_b32 / SDWA / v_perm_b32 are available and
      cheap; an in-row shuffle via DPP is about 2x faster than an LDS round trip."
    - sixvolts/llamacpp-gfx906-furnace README: "DPP/ds_swizzle warp reductions ... single VALU lane exchanges
      instead of ds_bpermute LDS roundtrips in every warp reduction backend-wide", and a sibling Strata gfx906
      fork records the count: "5,010 ds_bpermute_b32 -> 0" in one kernel family (QPhuGit GFX906_OPTIMIZATION).
  Applicability: B's grouped kernels reduce with an XOR tree of __shfl_xor (nc_kernels.cu:4090-4092 W1,
  :4177 W2, XOR 4,2,1 and 16,8,4,2,1), and the HIP shim's logical width defaults to 32 (I:116-120), so W2's
  tree is 5 steps and W1's 3. The same pattern is in MQA (K:3193-3272), the radix emit (K:2885-3044) and WY.
  Gain rationale: not separable from the 60.5 instr/token count, because the reduction is once per (row,
  token) and the token body is 60.5. It is an LDS-unit pressure cut, not an ALU cut; LaoBro calls it small.
  Honest band: 1-3% on the MoE stage, and it applies to every kernel in the chunk at once. Exact IF the same
  XOR partner order and the same add order are kept, which is checkable against the existing per-expert
  partial-equality gate (w2_analysis 8.2a). Effort: 1 day plus the ISA read-back.
  Note: exabit measured the opposite move (loading whole 32-weight blocks, staging one LDS copy of
  activations) losing 16-52% because of the barrier; see U11.

U9 (rank 7) - per-arch tile and shape tables beat a generic table by 30-37% on this silicon
  Source: exabit-io/llama.cpp-gfx906-tuning, reports/2026-09-08-night-report.md TODO 12 ablation (MEASURED):
  "the fork's gfx906 MMQ config table alone gives +30% four-die and +37% one-die Q8_0 prefill on stock
  b10288 (89% of the whole fork's gain) and +16-21% at 16-32 slots", at "no change to the arithmetic".
  Same repo, DECISIONS-2026-09-22.md, is honest that the "+33% prefill from the fork tile table" headline was
  "attributed by inspection, never isolated" until that ablation.
  Applicability: B has no tile table. Its analogue is per-group-length shape selection: the group builder in
  ncx already buckets experts by pair count into NT_M 1 / 2 / 4 (ncx_expert_grouped_hip.inc
  k_group_pairs_bucket_hip) while the engine's non-TC grouped kernels take one fixed 8-token shape
  (engine/include/strata/nemochonk/nc_grouped_tokens.hpp:17, :21: nc_mxfp4_grouped_tokens_non_tc = 8 is the
  default and the TC family is 64). So the technique exists in-repo and is not linked into nemochonk_core
  (qwen38 audit 8.4 / P8).
  Gain rationale: the win in llama.cpp came from matching tile shape to the actual group size, which is the
  same lever as widening, but without the occupancy loss U7 warns about, because each bucket keeps its own
  register budget. Band on B: unmeasured; the closest local proxy is the wider-groups table.
  Effort: wiring a linkage is unknown; the bucketing code is already written. Prefer this before writing a
  new global-width flag (rule 30 / 62).

U10 (rank 10, negative result worth knowing) - a pure-void VALU loop is not the limit; dependency and LDS are
  Sources and MEASURED-EXT numbers:
    - LaoBro: fused attention ablation, "the throughput of the LDS reads inside the dot loop is the single
      largest cost, 39-44%, more than the dot instructions themselves"; deleting non-dot instructions gave no
      speedup, "they are fully hidden behind the dot issue"; splitting accumulators across phases lost 4-11%.
    - LaoBro: a fully unrolled inline-asm variant with fewer static instructions ran 0.94x SLOWER: "fewer
      wait instructions does not mean faster, you must interleave to hide latency".
    - exabit ISA-NOTES s.3, on the 8-column MMVQ step: "not issue-bound: 70% of the time the SIMDs wait on
      loads, 96 per wave behind a 15-deep wait chain at the four waves per SIMD that 64 VGPRs allow"; the fix
      that won was "fewer instructions per dot product" (+62%) and "more rows per loaded block" (+36%), while
      "staging one LDS copy of the activations per block lost 16-52%: the barrier", and "rows 8 lost to
      register pressure".
  Applicability: this is external corroboration for two choices already in the wider-MXFP4 plan - keep
  __launch_bounds__(128,4), and prefer A3 (read the existing f32 image, fewer instructions per token) over the
  LDS-activation variant on the first rung. It is also a warning that "stage activations into LDS" as the astra
  journal proposes in its W1/W2 initial variants carries a measured 16-52% loss in the closest analogue.
  Recommendation: variant B (LDS activation) should not be sizeable until A3 has been measured, and the
  barrier cost must be in its model.

U11 (informational, no action) - dp4a and dot8 are real but do not reach B's activation dtype
  Sources and MEASURED-EXT: skyne98/wiki-gfx906 (4x gfx906, 60 CU @ 1725 MHz): sdot4 ~21.7-22.3 TOPS
  dependency-chained, 43.0-44.4 TOPS with ILP4; sdot8 43.5-44.4 chained, 85.3-86.2 ILP4, i.e. "ILP4 results
  are roughly 81% of simple theoretical peak". LaoBro gives the same lesson independently ("keep 4-8
  independent dot chains per thread"). ruquant/RESULTS.md ships a real W4A4 model on v_dot8_i32_i4 with
  +64-66% prefill over Q4_0 on one MI50 (pp2048 503.7 vs 306.8 t/s) at KLD 0.0425 vs 0.0259.
  Applicability: B's activations are BF16, so neither dot primitive applies exactly - this restates the astra
  journal's 2.3 finding with external throughput data rather than arithmetic. The one new operational point is
  ILP4 > chained by ~2x on both sdot4 and sdot8: if any branch of B's grouped loop is a single dependency
  chain, four independent accumulators is worth up to 2x on that branch. B's W1/W2 already keeps 8 acc[m]
  chains, so this is likely satisfied; worth one ISA read to confirm the k-word loop is not serialised.

====================================================================
4. TOPIC 3 - DENSE PROMPT GEMM ON gfx906
====================================================================

U12 (rank 3, closes an open question) - hipBLASLt IS NOT AVAILABLE ON gfx906. Definitively.
  Source: mixa3607/ML-gfx906 rocm/HIPBLASLT-GFX906.md, with upstream citations pinned to specific revisions:
    - ROCm 6.3.3 has no *gfx906* files in lib/hipblaslt/library;
    - TheRock ROCm 7.14 builds hipBLASLt only for gfx1100 and packages no lib/hipblaslt/library/gfx906;
    - upstream hipBLASLt's tensilelite_supported_architectures.cmake omits gfx906, and there are no vega20
      Tensile logic files;
    - "The retained gfx906 loader branch is therefore compatibility code, not a complete supported
      implementation. Without the corresponding hipblaslt/library/gfx906 assets it fails during heuristic
      selection."
  Corroboration: ROCm/TheRock issue #1944 lists gfx906 as "not currently supported" by rocWMMA; PyTorch
  issue #204634 is an open report that torch._int_mm reaches hipBLASLt on gfx906 where it does not exist.
  Consequence for NemoChonk: the only vendor BLAS on this box stays rocBLAS 6.1.0, and the existing
  STRATA_NC_ROCBLAS_TUNING path (nc_rocblas_tuning.hpp:397 rocblas_gemm_algo_solution_index) is the whole
  vendor lever. Do not spend a task on hipBLASLt. No code change.

U13 (rank 4) - the FP16 dense route is worth 1.15-1.9x on gfx906, measured on sibling Strata builds, with one
  hard quality warning
  Sources, all gfx906, all MEASURED-EXT:
    - SensuiProductions/qwen4-35b-a3b-mi50 README_en.md, one MI50 16 GB, Qwen4-35B-A3B UD-Q4_K_M, chunk 8192,
      120 W cap: stock PROMPT_F16=0 602-656 tok/s -> "+ FP16 prefill + 77-row rocBLAS table + small-N BF16"
      1,154.3 tok/s full-chunk prefill, prompt end-to-end 1,077.0 tok/s (11.75 s). That is 1.76-1.92x on
      prefill. Further rows add a Tile-8 K-quant kernel (1,216.2) and a wave64 fdot2 attention (1,238.4).
    - webzone/strata-gfx906 docs/GFX906.md, 2x MI50 32 GB, Qwen4 UD-Q4_K_XL: a f16c rocBLAS solution table
      with 80 rows / 58 tuned solutions moved 8K cold prefill 1,448 -> 1,525-1,528 tok/s (+5.5%), with
      "0 non-finite FP16 outputs" under STRATA_HGEMM_CHECK=1. A sibling doc records the f16o dispatcher as
      "up to 2.7x faster on narrow shapes, 23.0 TFLOPS / 86% FP16 peak".
    - The honest counter-example: exabit ISA-NOTES s.3, "Closed questions": "rocBLAS fp16 GEMM for prefill
      (GGML_CUDA_FORCE_CUBLAS) ties MMQ within the run-to-run band on a single die and was retired".
  Reconciling the three: exabit's comparison is FP16 rocBLAS versus llama.cpp's int8 MMQ (dp4a at 27% of int8
  peak), so a tie there is a statement about MMQ's strength, not about FP16. NemoChonk has no int8 path on
  gfx906 (nc_arch_policy.cuh:44-56 selects fp32_prefill), so the relevant comparison is FP16 rocBLAS versus
  B's FP32 SGEMM, exactly the comparison the two Strata forks won 1.5-1.9x on.
  Gain rationale on B's wall: the dense stage is still unmeasured (10-15 s EST of 78.3 s). Applying 1.5-1.9x
  to 12.5 s gives -4.2 to -5.9 s/chunk = 110.5-113.2 tok/s if the stage is that large, and nothing if it is
  not. This is why the audit's ordering (timer first, then the route) is right, and U13 does not change it;
  it only raises the value of the second step.
  WARNING, and it is the most important sentence in this section: webzone reports, on the same class of
  engine, that "upstream STRATA_HIP_PROMPT_F16=1 corrupts Qwen4 prompt activations even at
  STRATA_HGEMM_GFX906=0, causing repetition loops and failing 8K needle recall. Keeping STRATA_HIP_PROMPT_F16
  off passes every quality and 8K/22.5K needle test." A dense FP16 arm on NemoChonk therefore needs an
  end-to-end needle and logits/KL gate, not a kernel-level parity check alone.
  Considered and DROPPED: the small-N Wave64 kernel. Sensui records that "N <= 4 BF16 projections (Qwen4
  hyper-connection inject N=4, K=8192 and shared gate N=1, K=2048)" are computed "directly in a Wave64
  FP16 * BF16 -> FP32 reduction kernel (52 ms across 40 layers at T=8192)". NemoChonk has no such shape.
  Its dense GEMMs are all M=T with N in the thousands: the router gate GEMM is M=T, N=512, K=3072
  (nc_engine.cu:2960 with nc_config.hpp:44,80) and the shared gate/up is M=T, N=4096, K=3072
  (nc_engine.cu:3008 and :1792-1793 with nc_config.hpp:83). The N<=4 shapes that motivated the Sensui
  kernel belong to Qwen4's hyper-connection inject and are not this model. There is nothing to port, and the
  recommendation is withdrawn rather than left for someone to chase.
  Effort: the FP16 route alone is the audit's P3, 2-3 days plus a window.

U14 (informational) - gfx906 itself is a marginal target for vendor BLAS
  sixvolts/reinstinct gfx906-inference-engine-design.md records: "Starting with ROCm 6.4.0, AMD stopped
  shipping pre-compiled Tensile library files for gfx906"; "hipBLASLt is primarily gfx90a+ / CDNA2+"; and
  "rocBLAS Tensile gfx906 configs degrade over time" (risk table). Local evidence agrees:
  docs/work/rocblas-gfx906-bug-report.md in this repo documents the ROCm 6.1.0 PlaceholderLibrary NULL
  dereference on this exact box, for any shape lacking both a tuned and a fallback kernel. Practical
  consequence: any new N,K,T that B sends to rocBLAS must be proven to have a kernel, and the
  nc_rocblas_tuning.hpp refusal path (:397-410, three refusals then fall back) is what keeps that safe.
  A dense FP16 arm should enumerate its shapes against the shipped gfx906 Tensile library first.

====================================================================
5. TOPIC 4 - ATTENTION AND DSA ON gfx906
====================================================================

U15 (rank 8, corroboration + one new technique) - prompt attention that reads only selected keys, and the
  measured fact that qsa/DSA-style selection is the non-reproducibility source
  Source: sixvolts/llamacpp-gfx906-furnace README (4x MI50, Qwen3.8-Flash-Next / Swift 1.5, UD-Q4_K_XL,
  layer split). MEASURED-EXT on that box: prefill 8K 887 -> 1251 t/s, 32K 867 -> 1561 t/s, and
  "QSA prompt attention reads only each row's selected keys once the context is 3x the selection (flat cost
  in depth: pp4096 at 48K depth 622 -> 1150 t/s together with the larger staging)".
  Second source, 0c33/sglang-gfx906 README, on the same model family: "Not bit-reproducible beyond ~2k
  tokens: once a query sees more compressed blocks than the QSA top-k keeps (512 blocks = 2048 tokens), the
  selection kernel (fast_topk, as upstream on HIP) breaks score ties and orders its output with shared-memory
  atomics. Identical requests then pick different, equally scored blocks, so greedy outputs and logprobs can
  differ between runs. Up to that point repeated runs are bit-identical."
  Applicability and why it ranks: (a) the second item is independent external evidence for exactly the class
  of bug W2 measured on the unmodified control binary (w2_analysis 2.7, two same-boot warm greedy runs, sha
  differ at char 0 and char 21). It names the mechanism: top-k score ties resolved by a shared-memory atomic
  ticket order, in a selection kernel of the same shape as B's k_dsa_radix_topk / emit11 (nc_kernels.cu:2885-
  3044). ATTRIBUTION: this is NOT a new hypothesis for this repo. The parallel lane already reached it from
  local source independently and in more detail - journal/nemochonk_temp0_nonreproducibility_investigation_
  20261229.md:107-123 names the three ticket sites (:2934-2946, :3020-3026, :3083-3096) and states that "when
  two keys tie at the threshold, the ticket order also changes WHICH key is emitted, and then the attention
  input itself differs". This file adds only the external corroboration (that a different gfx906 engine, on a
  different model, exhibits the same class of failure from the same class of kernel) and the note that B's
  astra read independently flags the atomic emit order. It is corroboration for that lane's leading
  hypothesis, not a competing one, and it must not be counted as a second finding. (b) the furnace depth-flat prompt
  attention is the same class as B's DSA MQA; B's MQA16 already shares K/V through LDS, so the transferable
  part is only the "read only selected keys, once per row" structure, which B has. No new kernel.
  Effort on (a): hours to inspect, and it unblocks every sha-based gate plus the wider-groups acceptance gate.

U16 (informational, argues against two proposed variants) - prefetching and cross-tile staging can lose
  Sources: dc740/gfx906 README and test_variants table (MEASURED-EXT, D=128, S=4096, B=1, fp16): defaults on
  10.63 ms, all compile-time flags off 14.44 ms, the delta "mostly USE_ILV removing the 2-way LDS bank
  conflict". LaoBro: "deleting the K cross-tile prefetch is 6.7% faster (bit-identical), V register prefetch
  5% slower", and "attention here is a VALU-issue-bound matmul (QK+PV ~95% of the time), not
  softmax/barrier-bound".
  Applicability: the astra journal's DSA section proposes (i) "double-buffered 8-key LDS tiles and earlier
  index/KV loads" and (ii) a 4-query x 32-key tile. (i) has a measured counter-example on this silicon in the
  closest kernel class; (ii) is not contradicted (it reduces workgroup count and key-load requests, which is
  the LDS-read term LaoBro says dominates). Keep (ii), demote (i) to "measure before building", and add the
  bank-conflict/interleave lesson: for head_dim 128 a lane-to-dim interleave removed a 2-way conflict worth
  3.8 ms of 14.4 ms in that kernel.

U17 (informational) - DeepSelect: the official DSA top-k kernels do not exist for HIP
  Source: deepseek-ai/DeepSelect README. Provides top-k for the DSA lightning indexer and the sampler, 2-20x
  over torch.topk, "supports NVIDIA CUDA and Huawei Ascend platforms"; topk must be <= 4096, "mainly optimized
  for topk=512 (i.e. DeepSeek V4's topk)". Its deep-dive doc (docs/DeepSelect-deep-dive.md) is an algorithmic
  reference for a fused radix select at scale.
  Applicability: B uses topk 2048 with an 11+11+10-bit radix that the qwen38 audit already grades FULL and
  deterministic in structure (audit 8.3). Nothing to port; the CUDA source is a cross-check reference for
  hist/scatter structure only. No action.

====================================================================
6. TOPIC 5 - OTHER MEASURED FACTS THAT CHANGE A LOCAL NUMBER
====================================================================

U18 (rank 11) - peer copy rate on gfx906 is 5-6.5 GB/s, not nominal PCIe3 x16
  Source: skyne98/ruquant RESULTS.md, box description: "4x MI50 32 GB (gfx906, 1 TB/s HBM2, ~826 GB/s
  measured), GPUs on PCIe 3.0 through the CPU (peer writes 5-6.5 GB/s)". Corroborated in kind by
  sixvolts/llamacpp-gfx906-furnace: "gfx906 PCIe peer copies crash inside the HIP runtime, so the build uses
  -DGGML_CUDA_NO_PEER_COPY=ON" - i.e. on this silicon the peer path is not even reliably available and a
  host-staged copy is the normal answer.
  Effect on a local number: the astra journal 1.3 sizes the cross-card handoff (288 MiB) at "about 19 ms at
  nominal x16". Taking ruquant's 5-6.5 as GiB/s (their box quotes HBM in the same decimal style, so the unit
  is ambiguous), 288 MiB is 44-58 ms; read as decimal GB/s it is 46.5-60.4 ms. Either way the handoff is
  44-60 ms per chunk, small against 78.3 s, so the conclusion stands, but the constant is wrong by 2.3-3x and
  should not be quoted again as 19 ms. Also worth noting for C3 (cross-card pipeline): B's handoff today is a
  memcpyPeerAsync after a stream sync (nc_engine.cu:7163-7181: stream sync :7172, memcpyPeerAsync :7174,
  host-staged bridge fallback :7176-7180); if gfx906 peer copies are fragile on this runtime, the safe form is the pinned
  host bridge the furnace fork uses, which that fork measured at pp8192 877 -> 1978 t/s once the copies were
  asynchronous from pinned per-copy-slot staging.

U19 (rank 12, kills a family of ideas) - launch overhead and megakernels on gfx906 are already measured
  Source: skyne98/ruquant RESULTS.md, from their fusion study: "a kernel boundary in a HIP graph costs ~1.3 us
  and a persistent kernel's grid barrier no less once there is work between. A megakernel would not pay on
  gfx906."
  Effect: 4,096 launches per chunk at 1.3 us is 5.3 ms, 0.007% of the wall, and it agrees with the astra
  journal's own 41 ms estimate at 10 us. Two independent numbers now say launch count and graph capture are
  not a NemoChonk prefill lever. Remove them from consideration, and note that the same source shows
  small-kernel count is a decode problem (21.5 ms token, 1,300 small kernels at ~4 us) and not a prefill one.

U20 (informational) - achievable HBM on gfx906 is 82-87% of nominal, and packed layouts can lose half the sector
  Source: exabit ISA-NOTES s.1 and s.3b: "HBM2: 1024 GB/s nominal; 840 GB/s in the first report's plain read,
  880-892 read / 713-718 copy in the run-through's HIP probe at every power cap", and "HBM ECC does not cost
  bandwidth worth chasing: 880-892 GB/s of a 1024 nominal is the usual non-ECC HBM2 result". LaoBro's
  hardware note is harsher for its access pattern: "HBM measured far below nominal, and an interleaved layout
  loses about half the sectors" (~410 GB/s interleaved to 674 GB/s for an lm_head GEMV).
  Effect: any NemoChonk arithmetic that multiplies by "~1 TB/s" should use 0.85 TB/s, and any new tensor
  layout (U4b repack, wider-group staging) must be checked for sector loss, not just for coalescing.

U21 (informational, blocked by exactness) - requantising the experts to W4A4 would buy ~2x MAC density
  Source: skyne98/ruquant RESULTS.md: Qwen3.8-27B in pure W4A4 (int4 x int4 on v_dot8_i32_i4), pp2048 503.7
  t/s versus Q4_0 (int4 x int8) 306.8 t/s on one MI50, i.e. +64%, at KLD 0.0425 versus 0.0259 and top-1
  91.44% versus 93.34%.
  Applicability to B: B's routed weights are MXFP4 (exactly representable as integers x 0.5^scale) but its
  activations are BF16, so W4A4 requires quantising activations, which is a quality change on a model whose
  expert set is 44.6 GiB and would need requantisation of the whole file. Blocked by the exactness gates and
  out of scope. Recorded so it is not re-proposed as a free 2x.

====================================================================
7. RANKED LIST (tok/s per effort, on the 78.3 s / 104.6 tok/s anchor)
====================================================================
| # | item | src | dupl. | s/chunk | tok/s | exact | effort | note |
|---|---|---|---|---|---|---|---|---|
| 1 | U1 read ring (32 slots x 3.1875 MiB = 102 MiB/card), event-gated reuse, large-batch issue-at-end | llama.cpp #33698, moe-cache.md | A1 (same item) | -10.4 | 120.7 | YES | 3 d | give A1 these parameters; mechanism verified, upstream magnitude unverified |
| 2 | U7 occupancy ceiling: price 4 waves at 55% not 100% | LaoBro gfx906 experiments | NEW | 0 direct | +2.8 on any stage fix | n/a | 0 (analysis) | shows the 8.33 s denominator is ~1.8x optimistic, not how large the real stage is; raises the mask step's planning value from 112.4 to 115.2; argues against G=32 |
| 3 | U12 hipBLASLt closed; stop looking | mixa3607, TheRock #1944 | NEW | 0 | 0 | n/a | 0 | closes a question, prevents wasted work |
| 4 | U13 FP16 dense route, with a needle/KL gate (small-N kernel dropped: no such shape here) | Sensui, webzone (and exabit counter-example) | B2 / audit P3 | -4.2 to -5.9 | 110.5-113.2 | NO (sign-off) | 2-3 d | timer must come first; audit P3 confirmed, plus a hard quality warning |
| 5 | U15 external corroboration for the top-k tie/atomic emit order suspect | sglang-gfx906, furnace | local lane already has it (temp0 investigation:107-123) | 0 | 0 | YES | 0 | not a new item; supplies a second-site analogue to that lane's hypothesis |
| 6 | U4a gap-merged slice reads (consecutive ids, inside a 10-expert batch) | mbolt (#18758) | NEW | -4 to -8 | 111-116 | YES | hours | order confirmed ascending; NOT additive with #1 - both attack the same depth-1 per-request cost |
| 7 | U8 DPP/ds_swizzle instead of __shfl_xor in every reduction | exabit, LaoBro, furnace | NEW | small | 1-3% of stage | YES if same XOR order | 1 d | touches W1, W2, MQA, radix, WY |
| 8 | U5 probe the drive's depth/size knee | magnitude probe.rs | NEW | sets #1's ring | - | n/a | 0.5 d | prevents buying the wrong ring geometry |
| 9 | U4b expert-contiguous pack file (w1+w2 adjacent) | mbolt | partial (pack tooling exists) | part of #6 | - | YES if verified | 2-3 d | 2.23x on cold read requests in the external measurement |
| 10 | U9 per-group-length bucketing (ncx already has it) | exabit TODO 12 | in-repo, unlinked | unmeasured | - | YES | unknown | reuse before writing a global width flag |
| 11 | U18 peer rate 5-6.5 GB/s, host-bridge handoff for C3 | ruquant, furnace | corrects C3 | 0 | 0 | n/a | 0 | 288 MiB handoff is 44-60 ms (44-58 as GiB/s, 46.5-60.4 as GB/s), not 19 ms |
| 12 | U19 kernel boundary 1.3 us: graphs and megakernels are not a lever | ruquant | kills an idea | 0 | 0 | n/a | 0 | agrees with the astra journal's own 41 ms bound |
| - | U3 io_uring SQPOLL instead of io_submit | llama.cpp #31469 | variant of A1 | 0 additive | 0 | YES | +1 d | only worth it if submit cost shows in the CPU term |
| - | U16 demote cross-tile prefetch and LDS double buffering in DSA | dc740, LaoBro | corrects C5 | 0 | 0 | n/a | 0 | keep the 4-query x 32-key tile, drop the prefetch |
| - | U6 WILLNEED-only lazy experts | llama.cpp #26003 | A2-adjacent | ~0 | 0 | YES | 0 | not worth it: ~16.6 GiB of cold read per chunk against 9,375 MiB (9.16 GiB) minimum available on the anchor leg, and A2 already covers the reuse |
| - | U11 dp4a / dot8 | skyne98, ruquant | astra 2.3 restated | 0 | 0 | NO | - | blocked by the BF16 activation dtype |
| - | U21 W4A4 requantisation | ruquant | new, blocked | - | - | NO | large | record only, do not propose |
| - | U17 DeepSelect | deepseek-ai | none (B's radix is FULL) | 0 | 0 | n/a | 0 | reference only, no HIP |

Do not add the rows. #1, #4 and #6 act on three different terms: #1 and #6 on cold_read, #4 on the dense
stage. #2 and #7 act on the MoE stage. #5 is a gate, not a speed item.
#1 and #6 do NOT compose arithmetically: both remove depth-1 per-request cost from the same 18.54 s, and an
asynchronous ring (#1) already overlaps most of the per-request latency that gap merging (#6) would save.
Model them as overlapping, take the larger, or measure #6 alone at unchanged depth first.

====================================================================
8. CORRECTIONS THIS PASS MAKES TO EXISTING JOURNALS
====================================================================
| where | existing text | correction | basis |
|---|---|---|---|
| wider_mxfp4_implementation_plan 2.5 | "the unexplained gap falls to 1.8-2.4x ... the denominator is still unmeasured" | the 8.33 s denominator assumes 100% of nominal FMA rate; at the kernel's 4 waves/SIMD the measured ceiling of a dependency-limited 1-MAC loop is 55%, which puts the ALU-implied stage at 15.2 s, inside the design's own 15-20 s band. This is a bracketing prior, not a measurement of this kernel | U7, MEASURED-EXT curve |
| wider_mxfp4_implementation_plan 9 / open point P2 | "if the true stage is 8 s the top of the range is 116 tok/s" | the better planning bracket is 15 s rather than 8.33 s, so the mask step is worth 115.2 tok/s, not 112.4, until step 0's timer says otherwise | U7, DERIVED |
| wider_mxfp4_implementation_plan 7.1 step 3 (G=32) | +9% from width alone at G=32, occupancy loss treated as a risk | with the measured occupancy curve, halving waves/SIMD 4 -> 2 is a throughput penalty on the same axis that gives the 55% -> 86% gain at 16 waves. G=16 and the bucketed/r-row forms are the rungs the external data supports | U7 |
| astra 1.3 card handoff | "about 19 ms at nominal x16" | 44-60 ms at the measured 5-6.5 GB/s gfx906 peer write rate (44-58 ms if read as GiB/s, 46.5-60.4 ms as GB/s) | U18 |
| astra 2.2 W1/W2 initial variants | "Stage activations cooperatively into LDS" | the closest measured analogue lost 16-52% to the barrier; keep A3 first and price the barrier | U10 |
| astra 2.5 DSA | "double-buffered 8-key LDS tiles and earlier index/KV loads" | cross-tile prefetch measured 6.7% SLOWER and V register prefetch 5% slower on this class of kernel; keep the 4-query x 32-key tile instead | U16 |
| astra 2.6 scheduling | "Even 4096 launches at an illustrative 10 microseconds each would account for only 41 ms" | confirmed externally at 1.3 us per HIP-graph boundary, with a measured statement that persistent kernels do not pay on gfx906 | U19 |
| w2_analysis 2.7 determinism | "suspicion pointed at the sampling path rather than the GEMMs" | a second gfx906 project reports the same symptom traced to top-k score ties and shared-memory atomic emit order in the selection kernel, i.e. the same kernel class as k_dsa_radix_topk/emit11. This agrees with the local lane's own reading (temp0 investigation:107-123), so the sampling-path suspicion should be demoted below it | U15 + temp0 investigation |
| audit P3 / w2 B2 | FP16 dense route, "bounded by P1 unless reads are already cheap" | confirmed and strengthened: 1.76-1.92x on prefill measured on a sibling gfx906 build, and +5.5% from the table alone. Add the quality warning (a Strata fork lost needle recall with PROMPT_F16=1). The small-N Wave64 kernel that Sensui reports does NOT apply: NemoChonk's dense shapes are all M=T with N in the thousands, so no port candidate exists | U13 |
| astra open question 6 / any hipBLASLt hope | - | closed: no hipBLASLt on gfx906 in any ROCm generation checked, by three independent lines of upstream evidence | U12 |

====================================================================
9. SOURCES (all external, with the claim they carry)
====================================================================
Official / maintainer sources
  ggml-org/llama.cpp docs/moe-cache.md (master) - direct I/O trigger, ring, tiers, in-graph lookup <= 8 tokens.
  ggml-org/llama.cpp PR #33698 + merged commit 2ed8d09 - 8 threads, 32 x 2 MiB pinned ring, event-gated reuse.
  ggml-org/llama.cpp PR #34226 - macOS direct I/O. The 23.8 -> 69.2 t/s prompt table sometimes attached to
    this PR is UNVERIFIED: it did not appear in the fetched PR body, so no magnitude is claimed from it.
  ggml-org/llama.cpp PR #31469 - io_uring/O_DIRECT pager, alignment-down 0.120%, admission control, the 4x
    prefill collapse from unconditional paging.
  ggml-org/llama.cpp PR #26003 / commit 5463696 - --lazy-experts WILLNEED, page cache beats explicit tiers when
    RAM suffices, posix_madvise page-alignment trap.
  ggml-org/llama.cpp discussion #18758 (doramirdor/mbolt) - +13-14% from explicit slice reads over faults;
    layout 1418 -> 775 -> ~370 reads/token, 2.23x cold I/O.
  deepseek-ai/DeepSelect - official DSA top-k, CUDA and Ascend only, topk <= 4096.
  ROCm/rocm-libraries (via mixa3607/ML-gfx906 HIPBLASLT-GFX906.md) - gfx906 absent from
    tensilelite_supported_architectures.cmake; TheRock builds hipBLASLt for gfx1100 only.
  ROCm/TheRock issue #1944 - gfx906 "incompatible" with rocWMMA.
Community gfx906 work, all with hardware measurement
  LaoBro/ComfyUI-GPU-Tuning docs/GFX906_EXPERIMENTS.md, GFX906.md, HIP_KERNELS.md - the VALU/dot occupancy
    curve, launch_bounds spill result, LDS b32/b64/b128 rates, DPP vs ds_bpermute, attention ablation.
  exabit-io/llama.cpp-gfx906-tuning ISA-NOTES.md, DECISIONS-2026-09-22.md, reports/2026-09-08-night-report.md -
    per-target MMQ table +30-37%, the FORCE_CUBLAS tie, the 8-column MMVQ diagnosis, HBM 880-892 GB/s.
  skyne98/wiki-gfx906 - dot4/dot8 chained vs ILP4 throughput, clamp/overflow behaviour, peak derivation.
  skyne98/ruquant RESULTS.md - W4A4 on v_dot8, peer writes 5-6.5 GB/s, HIP graph boundary 1.3 us, no-pay
    megakernel.
  SensuiProductions/qwen4-35b-a3b-mi50 README_en.md - 602-656 -> 1,154.3 tok/s from FP16 prefill + table +
    small-N BF16 (that kernel's shapes do not exist in NemoChonk, see U13); the per-kernel ms deltas; the
    MI50 wave/VGPR occupancy note.
  webzone/strata-gfx906 docs/GFX906.md - f16c table 1,448 -> 1,525-1,528 tok/s, up to 2.7x on narrow shapes,
    and the PROMPT_F16=1 quality failure.
  QPhuGit/Strata-gfx906-Gemini docs/GFX906_OPTIMIZATION.md - 5,010 ds_bpermute -> 0, DPP/ds_swizzle habits,
    the two-tier bitwise-parity discipline.
  sixvolts/llamacpp-gfx906-furnace README - prefill 887 -> 1251 (8K) and 867 -> 1561 (32K), depth-flat prompt
    attention, async staged copies 877 -> 1978 t/s pp8192, gfx906 peer copies crashing in HIP.
  sixvolts/reinstinct gfx906-inference-engine-design.md - ROCm support timeline, no BF16, no matrix cores,
    rocBLAS tall-skinny degradation.
  0c33/sglang-gfx906 README - the tie-break/atomic top-k non-determinism statement, no host HMM on gfx906,
    grouped MMQ 3.7-5.7x per MoE layer for prefill.
  dc740/gfx906, nick413-bit/gfx906-fa-vllm - gfx906 flash attention without MFMA, USE_ILV bank-conflict fix.
  magnitudedev/magnitude inference/seismic/io/src/disk/probe.rs - read depth and read size curves, per-volume
    knee, the rule that only the volume can say how it is read best.
  YDB engineering blog, "How io_uring Overtook libaio" - syscall-level async I/O comparison.

Limits, stated plainly
  - Every number attributed to an external source is that source's own measurement on its own hardware
    (mostly MI50/MI60 16-32 GB at 1725-1825 MHz or a Radeon Pro VII), not on this box. Nothing here was run
    on this machine.
  - The 55%/86% occupancy curve comes from one community project's synthetic loops; it is used to explain a
    gap, not as a calibration of NemoChonk's kernel. The claim is "the 8.33 s denominator is a 100%-of-peak
    assumption and the measured ceiling at 4 waves is 55%", not "the stage is exactly 15.2 s".
  - U4a's cold-batch order is now CONFIRMED ascending from source (plan built nc_engine.cu:3311-3360,
    consumed :3911-3926), but the merge is limited to consecutive ids inside one 10-expert stage batch and its
    saving overlaps U1's, so it is not additive. The -4 to -8 s band is an estimate, not a model of a ring.
  - Every MEASURED-EXT figure in this file is another project's measurement on another project's hardware.
    None of it is a measurement of this box, this engine or this model, and none of it substitutes for the
    stage timers the local plans already require before any change is judged.
  - No upstream project in this list runs NemoChonk's GDP/DSA architecture, so no kernel here is a port; the
    transfers are mechanisms, constants and negative results.
  - No Oracle approval claimed. No build, no measurement, no window, no prod contact in this pass.
