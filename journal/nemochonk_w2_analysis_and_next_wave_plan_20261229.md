NemoChonk W2 read-out and next prefill wave plan
2026-12-29. Read-only analysis. Only file written: this one. No build, no boot, no GPU, no prod contact,
no commit, no code edit.

Sources, and how each number is labelled:
  MEASURED  a number read from W2 output under
            out/nemochonk_window_20261229_nemochonk_superchunk_stream_stats_and_rocblas_table_w2/
  DERIVED   arithmetic on measured numbers, shown.
  STATIC    read from engine source, not run.
  EST       a model with no measurement behind it, band given.
The four decompositions below are per 8192-token chunk equivalent so 8k and 16k legs compare directly. The
six counters are additive host-thread blocks and they close on the wall to within 0.2-0.4 percent on every
S=0 leg, so they may be summed and read as a budget (STATIC: nc_engine.cu:3032, :3198, :3566, :3719, :3734,
:3820, :3918, :3936, :4017 each add one term around one blocking call; :2436 prints them).

====================================================================
1. WALL DECOMPOSITION OF THE S=0 LEGS
====================================================================

1.1 The numbers, per 8192-token chunk
MEASURED: w2/lw2a_8k_stream_stats.txt, w2/lw2b_16k_stream_stats.txt, w2/lw4b_8k_stream_stats.txt
(the last is the S=16384 boot that fell through to the chunk-major loop, so it is a second control).

| term | 16k S=0 s | share | 8k S=0 s | share | 8k control s | share | what blocks the host thread |
|---|---|---|---|---|---|---|---|
| cpu_join | 32.06 | 40.9% | 40.86 | 44.5% | 32.74 | 39.2% | wait_groups_async on the CPU expert pool, :4016 |
| gpu_sync | 23.01 | 29.4% | 22.34 | 24.3% | 22.98 | 27.5% | stream sync after the grouped MoE launches, :3198 :3566 |
| cold_read | 18.54 | 23.7% | 23.12 | 25.2% | 22.75 | 27.2% | synchronous pread of one expert at a time, :3733 :3935 |
| router_sync | 4.24 | 5.4% | 4.73 | 5.1% | 4.51 | 5.4% | router gate GEMM + D2H of ids and weights, :3032 |
| promo | 0.23 | 0.3% | 0.53 | 0.6% | 0.37 | 0.4% | promotion ring copy |
| h2d | 0.05 | 0.1% | 0.06 | 0.1% | 0.06 | 0.1% | non-expert H2D |
| summed | 78.13 | 99.8% | 91.64 | 99.7% | 83.41 | 99.8% | |
| chunk wall | 78.3 | 100% | 91.9 | 100% | 83.6 | 100% | |
| pp tok/s | 104.6 | | 89.1 | | 98.0 | | |

The pp tok/s row is chunk-only: chunk_tokens / chunk_wall_ms, the 2-token tail excluded (16,419 / 156.940 =
104.6; 8,227 / 92.310 = 89.1; 8,227 / 83.954 = 98.0). legs_table.csv pp_tps is not this number: it folds the
2-token tail into both sides and reads 103.94 / 87.87 / 96.64 on the same three legs. Both are MEASURED, and
the difference is under 1 percent; the chunk-only figure is used everywhere in this document because every
other row in the table is a chunk quantity.

1.2 What limits prefill now
Not one kernel. The three large terms (cpu_join + gpu_sync + cold_read) are 94.0 percent of the 16k chunk
wall and 93.9 percent of the 8k one; the six counters together are 99.8 and 99.7 percent. All three are
SERIALISED IN ONE HOST THREAD: the thread reads an expert, waits for its DMA, launches, joins the CPU pool,
and only then asks for the next read. Nothing overlaps the read with the join, so the chunk is a sum and not a
maximum. Two independent measurements say the same thing:
  - GPU sampler, 16k S=0 (MEASURED w2/lw2b_16k_gpu.csv): union-busy 63.2 percent of 326 samples, both busy
    1.2 percent, card2-only 16.9, card3-only 45.1, NEITHER busy 36.8 percent.
  - In 82.5 percent of the neither-busy samples the engine process holds >= 40 percent of 16 CPUs, mean 38.1
    percent (about 6.1 CPUs) (MEASURED, same file). So the idle GPU time is CPU-bound, not I/O-bound, in the
    majority of cases and read-bound in the rest.
DERIVED, the exposure that matters: 78.3 s x 36.8 percent = 28.8 s of the 16k chunk has both cards idle.
That is 2.6 s more than cpu_join alone and it is bounded above by cpu_join + cold_read (50.6 s), which is
consistent with the two terms alternating inside one thread.

1.3 The read term is not drive-limited, it is depth-limited
MEASURED: read_bytes / cold_read_ms = 928 MiB/s at 16k (889-940 across all S=0 legs; 827-940 across the
super-chunk legs). Expert blob 3.261 MiB at 16k (3.294 at 8k) and 10,705 cold experts per 16k chunk in
1,097 batches, i.e. 9.76 experts per batch (MEASURED, same files). The batch cap is the staging buffer, not
the drive: STATIC nc_engine.cu:6134 sizes it as min(max(32 MiB / max_eb_total, floor_sl), 32) = 10 experts of
3.19 MiB, held in 2 ping-pong buffers (COLD_STAGE_BUFS, :604) and filled by a synchronous pread inside the
dispatch (:3733, :3935 -> read_expert_blob :2490 -> nc_gguf.hpp:642 plain pread); the H2D of a batch runs on
copy_stream with an event pair (:3962-:3974, :3984-:3989). The drive measures 2,098 MiB/s in the design
journal (parallel_expert_io_prefetch_design_20261229.md:215-240), so it is running at 44 percent of its own
measured capability. Page-cache hits are nil: rchar equals read_bytes on every leg, so every read is a device
read.

1.4 Why the 8k leg is slower per token (a residency effect, not a size effect)
MEASURED: lw2a_8k VRAM hit 63.9 percent, 20.54 GiB read per chunk, 91.9 s; lw2b_16k hit 78.6 percent, 17.01
GiB, 78.3 s; lw4b_8k (later boot, same token count as lw2a) 19.37 GiB, 83.6 s, 98.0 tok/s. The 8k S=0 leg
is the first request of its boot and pays 3.5 GiB more read per chunk. DERIVED: 3.53 GiB at 928 MiB/s =
3.9 s of the 8.3 s gap, and the rest is more cold experts (6,412 vs 6,051). CONCLUSION: 8k and 16k tok/s
must never be read as a prompt-size effect, and a first-request leg is not a comparable baseline.

1.5 Per layer at 16k, S=0
MEASURED, the 16k chunk divided by 28 MoE layers: router 304 ms, cold_read 1,327 ms, gpu_sync 1,647 ms,
cpu_join 2,295 ms; 39.2 cold batches and 382 cold experts per layer (the per-8192-token equivalents are half:
152 / 662 / 822 / 1,145 ms, 19.6 batches, 191 experts). Per batch of 9.76 experts the 16k chunk is 143 ms:
read 33.9, GPU wait 42.0, CPU join 58.6, router 7.8. DERIVED GPU rate on expert work: 382 experts x 2 x 768
x 4096 x 2 x (8192/512 routed tokens per expert) is far too coarse to quote, so use the direct check instead:
the grouped MXFP4 stage moves 250-470 GFLOP/s, i.e. 2-3.5 percent of the card's 13.8 TFLOPS FP32 peak
(prefill_compute_track_design_20261229.md:47, MEASURED pin), which is what the wider-groups design predicted
from register pressure and not bandwidth (wider_mxfp4_expert_groups_design_20261229.md:43-45).

1.6 The super-chunk legs do not close, and that is the loss mechanism
MEASURED: S=8192 at 16k (lw3b) covers only 76.8 percent of wall with the six counters; S=8192 at 8k (lw3a)
83.6 percent; the real S=16384 leg (lw4a at 16k) 79.9 percent. These are SIX-COUNTER closures, not three-term
ones: the three large terms alone are 65.3 percent at 16k S=8192 and 72.1 at 8k S=8192. In per-8192-token
equivalents the 16k S=8192 leg is an 89.7 s chunk of which 68.9 s is timed and 20.8 s is untimed. The shift
is diagnostic rather than mysterious:
  router_sync 4.24 -> 10.02 s (+5.8), cold_read 18.54 -> 20.80 (+2.3), cpu_join 32.06 -> 35.72 (+3.7), and
  gpu_sync collapses 23.01 -> 2.04 (-21.0) because the S-wide router commit funnels the GPU debt into one wait
  that the timers no longer see. The router figure is the per-8192-token equivalent of lw3b's raw
  router_sync_ms 20,081.4 over its 16,419-token chunk (MEASURED lw3b_16k_stream_stats.txt); lw3a gives 10.92
  per 8192 and lw2b 4.24, so the router counter is 2.36x per 8192, not four times. Read: the super-chunk did
  not add work, it removed the places where the host thread could check, and it made the router 2.4x more
  expensive per chunk (8,502.7 -> 20,081.4 ms) while the GPU wait moved into the join. Combined with 90.79
  tok/s at 16k against 103.94 at S=0 (MEASURED legs_table.csv), the verdict in window_summary.txt section 1
  stands and this analysis does not reopen it.

====================================================================
2. THE SIX DESIGNS REVIEWED AGAINST W2
====================================================================

Verdict vocabulary: STANDS (W2 supports it), STANDS-WEAKER (gain real, band narrowed), SUPERSEDED (W2 removed
its premise), BLOCKED (cannot be measured until a gate is fixed), DROP.

| design | W2 verdict | the one W2 number that decides it |
|---|---|---|
| cross-card pipeline, ring-2 (cross_card_pipeline_design:295, :331) | STANDS-WEAKER | GPU union-busy 63.2 percent = 49.5 s of 78.3 s measured, against the design's 46.1 s model; 1.68x floor survives, 1.80x needs a second host thread |
| GPU staging of host-resident misses (cpu_expert_path_design:600-608) | STANDS, bigger | cpu_join measured 32.06 s/chunk = 40.9 percent, against the design's 25.97 s model (the model is 19 percent low and must be re-scaled) |
| wider MXFP4 expert groups, G=32 (wider_mxfp4:140-149) | STANDS-WEAKER | the 15-20 s/chunk MoE stage is what it multiplies; +2.9 to +5.3 s/chunk = 109-114 tok/s, and the stage is 2-3.5 percent of FP32 peak so it is register-bound as claimed |
| dense prompt GEMM gfx906 + rocBLAS table (dense_prompt_gemm:1.6, option A-D) | BLOCKED on a timer, table DROP for now | 12 rows / 7 tuned fired at request level, derived ceiling 287 ms of a 78.3 s chunk = 0.37 percent wall; the table leg lw2t_16k is confounded (43.3 vs 38.7 GiB read, 65.3 vs 78.6 percent hit) so its 89.68 tok/s is not an effect |
| VRAM packing to a 300 MiB reserve (vram_packing:203-208) | STANDS for decode, and its exactness claim needs a correction | +364 experts is 8.4 percent of 4,312; at S=0 headroom is 931/967 MiB so the reserve ladder is live; its section 4.3 "none of this changes arithmetic" is true only while an expert stays on the same side of the CPU/GPU divide (2.6) |
| DSA indexer and attention on gfx906 (dsa_indexer:155-180) | BLOCKED, rank unchanged | W2 has no indexer timer; the only exposure it could hide in is gpu_sync 23.0 s, and the design's own gate 0 is a timer, not a change |

2.1 The pipeline carrier fits, and that is new
DESIGN ASSUMED 930/964 MiB headroom (cross_card_pipeline_design:341). W2 MEASURED 931/967 at S=0 with
vram_experts 4,312 (legs_table.csv rows lw2a/lw2b, window_summary.txt section 7). One carrier is
8192 x 3 x 3072 x 4 B = 288.0 MiB per card, the same size as the existing d_streams buffer (:5631,
cross_card_pipeline_design:126, :136). So adding a second carrier per card leaves 643 / 679 MiB, which clears
the 512 MiB post-load gate with 131 / 167 MiB to spare. The design's own exclusion no longer applies: with
the super-chunk carrier (498.9 MiB at S=8192, 997.8 at S=16384) present the sum was 786.9 MiB/card and left
143.1 / 177.1 MiB (cross_card_pipeline_design:341-342), far under the gate. W2 killed the super-chunk carrier
at every S, so the pipeline gets that VRAM back. This is the single clearest gain W2 hands to a design.

2.2 Does the overlap lever still give 1.68-1.80x
The 1.68x floor was "delete everything that is not GPU work from 77.5 s" -> 46.1 s -> 179 tok/s
(cross_card_pipeline_design:115). W2 corroborates the floor: union-busy at 16k S=0 is 63.2 percent of the wall
= 49.5 s, so 49.5 s of GPU work in a 78.3 s chunk is real and measured, and 78.3 s -> 49.5 s is 1.58x from the
union number alone or 1.68x on the design's stricter 46.1 s. The UPPER end does not survive unchanged. 1.80x
(192 tok/s) required the CPU term to fit inside the GPU window, and W2 shows the opposite: 82.5 percent of
the GPU-idle samples have the CPU at >= 40 percent of the box, so the CPU term is exposed rather than
slack. A ring-2 pipeline on one host thread therefore lands at 1.5-1.68x, and 1.80x needs the second host
thread the design already asks about (cross_card_pipeline_design:407, Q1). Revision to the design: band
1.50-1.68x, 157-177 tok/s, and state the thread requirement as part of the arm rather than an option.

2.3 GPU staging: the term is measured at 32 s, and the design's 8.8-15x ratio is a transport ratio
MEASURED cpu_join 32.06 s/chunk at 16k S=0. The design modelled 25.97 s from 567,840 routed pairs x 12.58
MFLOP at 275 GFLOP/s (cpu_expert_path_design:648-653). The model is 19 percent low, so every project built on
it moves with it: the term to remove is 32 s, not 26.
The design's headline "8.8x to 15x cheaper per expert than the pool" (cpu_expert_path_design:4.3) compares
memcpy + H2D (0.83 ms per expert) against CPU COMPUTE (7.3-12.6 ms per expert). It omits that the staged expert
still has to be COMPUTED on the GPU. Corrected, per expert:
  transport 0.83 ms, plus GPU compute 2.01 GFLOP, against a CPU compute of 2.01 GFLOP in 7.3-12.6 ms.
  So the honest per-expert comparison is "0.83 ms + GPU_COMPUTE" versus 7.3-12.6 ms, and the gain is set
  entirely by the ratio of GPU to CPU arithmetic rate, not by the link.
DERIVED over the whole set: 3,549 host-only experts x 2.01 GFLOP = 7.14 TFLOP of work that moves (the design's
own figure, :648), plus 3,549 x 3.19 MiB = 11.05 GiB of link = 1.9 s at 6.3 GB/s. The GPU already services
21.7-24.7 TFLOP in the same chunk (:655), so 7.14 TFLOP is +29 to +33 percent of its arithmetic in a chunk
whose union-busy is 63.2 percent (49.5 s of 78.3 s). Two cases, and W2 measures both bounds:
  all of the added GPU work hides in the 28.8 s of both-cards-idle wall -> net -32 + ~2 = -30 s, but that
  crosses the 49.5 s union-busy floor (78.3 - 30 = 48.3 s), so the good end is capped at -28.8 s, exactly the
  floor (cpu_expert_path_design:521-533 works the same cap)
  none of it hides and the GPU is the limit -> net -32 + 16 + 1.9 = -14 s
So the band is -14 to -28.8 s/chunk = 128-165 tok/s (1.22-1.58x), and which end it lands on is a scheduling
question that one 16k A/B pair answers. The design's own caveat is right for this reason ("measure end-to-end
wall, not the per-expert ratio", :4.3 last line) and the 8.8-15x should not be quoted again.

2.4 Wider groups: the multiplier is right, the stage it multiplies is small
The G=32 table (wider_mxfp4:140-149) gives 1.24-1.36x on the MoE stream at 160 tokens/expert, i.e. +2.9 to
+5.3 s of a 76.85 s chunk = 109-114 tok/s at 120k. W2's per-batch arithmetic agrees in shape: 42.0 ms of the
143 ms batch is GPU wait, and the MoE launches are the part of it the kernel change touches. Two W2 facts
raise the value of doing it here: the stage runs at 2-3.5 percent of FP32 peak (so no bandwidth ceiling blocks
a 1.3x) and gpu_sync is exposed 23.0 s at 16k S=0 (so the saved time lands on the wall, not in slack). The
bit-exactness claim at every width (wider_mxfp4:36-42) still needs a baseline that reproduces, which W2
removed (2.7).

2.5 The two timer-first designs stay timer-first
Dense stage: W2 has no per-stage timer, so the design's 10-15 s EST (dense_prompt_gemm:1.6, 55.46 TFLOP/chunk
at 3.7-5.5 TFLOPS) is still the only figure and the 1.10-1.18x fused route is still stacked on it. W2 does
add one useful constraint: the whole chunk is 78.3 s and gpu_sync is 23.0 s, so a 10-15 s dense stage can only
exist inside gpu_sync + cpu_join; a dense stage timer D0 costs one leg and must come before any dense change.
DSA indexer: unchanged in rank for the same reason, and the design's own gate 0 already says timer first
(dsa_indexer:155).

2.6 VRAM packing: the exactness claim needs one correction before it is quoted
vram_packing:322-326 argues "none of this changes arithmetic... that is exact, not within rounding". The first
half is true: every residency site is filled from the same GGUF slices and a streamed expert is bit-identical
to a resident one (STATIC nc_engine.cu:2490-2496, comment "a streamed expert and a resident one are bit
identical"). The second half is not, for this specific change. Packing raises VRAM residency, which moves
experts off the CPU pool onto the GPU, and cpu_expert_path_design:4.2 and :480 establish that moving an expert
across that divide changes its accumulation order (CPU scale-first with an hsum256 tree vs GPU shfl butterfly
with atomicAdd into latent_accum). So packing alone is exact when it only re-sites a GPU expert, and a
rounding change when it converts a host-only expert into a VRAM-resident one. The design must say which of the
two it is doing at each rung (P3 changes 384 entries of the reserve, P5 300), and the operator must sign off on
the second class. This is a wording defect in a design that is otherwise the cleanest of the six.

2.7 One W2 finding reorders everything: the baseline does not reproduce
window_summary.txt section 6: byte-identical greedy requests at temperature 0 differ on the unmodified control
binary (g5_b1_a 01ea7301 vs g5_b1_b 8e841d93, difference at char 0), and on the S=0 arm too (char 21).
Therefore C1, C1b, C4 and C5 all read NOT ESTABLISHED, and no arm in the next wave can be accepted on a token
sha. Three consequences for the plan:
  (a) rule 55 applies to the baseline, not to an arm: this is a bug in the engine's sampling path (or its
      tie-break), not a property of any change, and it must be fixed or explicitly waived before a
      rounding-changing arm is measured. It also blocks the wider-groups bit-exactness gate, which is W2-safe
      only in principle.
  (b) rule 72 supplies the route the operator already has: a temp-0 sha gate may be waived where the quality
      impact is minor or nil, replaced by a proper quality gate and an operator sign-off. GPU staging and
      arena re-spread are exactly that class (cpu_expert_path_design:617 says both change rounding and neither
      may be justified on speed alone), so they should be proposed as sign-off arms with a before/after quality
      gate, not rejected for want of a sha.
  (c) the memory gate still works. The design journals' own VRAM and residency checks are unaffected by the
      determinism finding and remain the only hard gates standing.

2.8 The conflicts the next owner inherits
| # | conflict | resolution proposed |
|---|---|---|
| 1 | pipeline ring-2 wants 288 MiB/card; packing wants the reserve ladder down to 300-450 MiB | they cannot both be "free": run the pipeline first (it reuses the VRAM the super-chunk freed), and re-derive the packing rungs against the carrier present |
| 2 | packing calls itself exact (vram_packing:322-326); cpu_expert_path calls a site change rounding (cpu_expert_path:480) | split packing into re-site (exact) and host-to-VRAM conversion (sign-off), as in 2.6 |
| 3 | host budget is exactly full at 20.00/20.00 GiB (MEASURED w2/b2_s0_preboot.txt, nc_memory=22/22/0) | any new pinned buffer (stager ring, read-once memo, second host bridge) needs --host-total-gb 22 in the same boot, and the boot must prove the arena cap did not silently drop |
| 4 | W1's 120k anchor (106.6 tok/s) vs W2's 16k S=0 (103.94) | different prompt sizes and different boots; use W2's 16k S=0 pair as the reference arm for the next window and keep W1's 120k for the confirmation leg only |

====================================================================
3. THE NEXT PREFILL WAVE
====================================================================

Ordering rule given by the operator: Qwen3.8-derived first, upstream GitHub second, own ideas third. Rank is
by tok/s per effort. Both are shown, and section 3.4 reconciles them: the ranking wins, and the best item
happens to be a Qwen3.8 transfer, so the two orders agree.

Every gain below is a delta on the same reference, the 16k S=0 leg at 78.3 s/chunk and 104.6 tok/s, with the
arithmetic written out so it can be checked against the table in 1.1.

3.1 Group A, derived from the Qwen3.8-Flash-Next lane (journal/nemochonk_qwen38_prefill_code_audit_20261229.md)

A1 read pipeline: a stager thread with a deep queue in front of the cold stage
  Transfer: audit P1 item 6.1-6.3 (prefill.cpp:723-949 kRing 16 / kMaxBatch 32; expert_source.cpp:3090
  SYS_io_submit, :828 O_DIRECT; swapin_depth.hpp STRATA_SWAPIN_DEPTH, prod 64). ABSENT in B: B reads one
  expert at a time inside the dispatch (:3733, :3935) through a 10-slot / 32 MiB stage (:6134).
  Gain DERIVED from measured: cold_read 18.54 s/chunk at 928 MiB/s = 17.0 GiB per chunk. The drive measures
  2,098 MiB/s (parallel_expert_io_prefetch:215-240). At depth the exposed read is
  max(0, 17.0 GiB / 2,098 MiB/s - overlap) with the whole 8.3 s of drive time available behind 55 s of
  compute, so -8 to -14 s/chunk = 115-127 tok/s (1.10-1.22x). The floor case, only half the drive's own
  capability, is -7 s = 111 tok/s.
  Memory: host pinned ring only; at 64 slots x 3.19 MiB = 204 MiB, which needs --host-total-gb 22 (2.8 #3).
  VRAM: 0.
  Exactness: reads are the same bytes at the same offsets, so this is EXACT by construction; no sign-off.
  Risk: read order changes, which can only change timing. O_DIRECT needs alignment handling and a fallback.
  Effort: 3 days including one window.
  Measurement: A/B inside one boot at 16k (the reference pair), reporting cold_read_ms, active_MiBps,
  batches, and the neither-busy share with the CPU figure; then the 120k confirmation.

A2 read-once window / prompt-stage memo across chunks
  Transfer: audit P2 items 5 and 6 (A/include/strata/core/read_once.hpp:1-37 STRATA_READONCE_MIB;
  prefill.cpp:676 PromptStageMemo, 512 MiB per request, in A's prod config).
  Gain DERIVED: it is worth nothing until A1 exists (the memo needs somewhere to hit). Then the marginal read
  it removes is bounded by the chunk-to-chunk overlap, which is EST 15-30 percent at this routing (adjacent
  chunks route to nearly the same experts, audit item 5). -2.5 to -5 s/chunk = 108-112 tok/s.
  Memory: 512 MiB host per request, on a budget that is exactly full. This is the item that forces
  --host-total-gb 22 and should be argued against the stager ring, not alongside it.
  Exactness: EXACT (same bytes). Effort: 2 days. Rank: below A1, and only after A1 proves the read term
  responds at all.

3.2 Group B, upstream GitHub

B1 atomics pin and a deterministic reduction order, to restore a usable gate
  Source: hipblasSetAtomicsMode(NOT_ALLOWED) on every leg, measured -0.02 percent prefill and it makes shas
  readable (prefill_compute_track:1.5, from history items 53-54). Gain 0 tok/s, and it is the cheapest thing
  in the list that raises the value of every other item, because it is the likely half of the W2 determinism
  bug on the GEMM side.
  Exactness: it changes association, so it is a rounding change; it needs the same sign-off class as staging,
  and it is the arm most likely to make rule 55 testable again.
  Effort: half a day plus the determinism investigation (sampling path suspicion, window_summary.txt section
  6). Rank: not a speed item; a gate item, and it should be the first leg of the next window for that reason.

B2 dense stage timer, then a hipBLASLt / FP16 route
  Source: dense_prompt_gemm options D and the rocBLAS route ranking; +11-14 percent measured on an RX 6700 XT
  at 2K (docs/AMD_HIP.md:593), unmeasured on gfx906. Gain EST 1.5-4 s/chunk = 106-110 tok/s, and the timer
  must come first because W2 cannot place a 10-15 s stage inside a 78.3 s chunk.
  Exactness: ROUNDING for the FP16 route (operands narrower), and that sign-off is ALREADY GRANTED: FP16
  prompt GEMM is approved as a signed-off rounding arm, D-a's f16 C narrowing is named in it, and the WikiText
  PPL/KLD quality gate replaces the temp-0 sha (nemochonk_fp16_prompt_gemm_implementation_plan_20261229.md:9,
  :417-419). Only the dense stage timer D0 is still open work here. Effort: 2-3 days. Rank: mid.

B3 rocBLAS tuning table, further work
  DROP for this wave. W2 MEASURED the request-level ceiling: 7 tuned rows fire about 287 ms per 8192-token
  chunk, 0.37 percent of 78.3 s. Even a perfect table is under the boot-to-boot spread (W1 recorded 1.27x
  within-boot spread at this size, W2 legs_table.csv lw1a vs lw2a). Do not spend a window on it; the per-key
  GEMM gains stand on their own and need no follow-up.

3.3 Group C, own ideas

C1 GPU staging of host-resident expert misses (the largest single term)
  Gain DERIVED (arithmetic in 2.3, do not quote the design's 8.8-15x): removes cpu_join, measured 32.06
  s/chunk; adds 1.9 s of link and 7.14 TFLOP of GPU arithmetic, +29 to +33 percent of what the card already
  does in the chunk. Hides fully in the 28.8 s both-cards-idle wall -> -28.8 s (the 49.5 s union-busy floor
  caps it there); hides not at all -> -14 s. Net -14 to -28.8 s/chunk = 128-165 tok/s (1.22-1.58x), and the
  pair decides the end.
  Memory: +0 VRAM (it reuses the cold-stage path), but the stage must hold a second batch stream, and the
  host budget must rise for that stage; --host-total-gb 22.
  Exactness: ROUNDING, operator sign-off, rule 72 route (2.7b). Quality gate: logits/KL and ordered top-k on
  the 120k prompt against the same binary without the arm, since a token sha is unavailable.
  Risk: it moves work onto a card that is already 63.2 percent busy, so the worst case is a wash rather than a
  loss; the failure mode to watch is H2D serialising against the launch it feeds, which the design names
  (:4.3) and which one leg will show.
  Effort: 5-6 days including a window and the quality gate.
  Measurement: 16k A/B pair first (cold_read_ms, cpu_join_ms, gpu_sync, union-busy, neither-busy CPU), then
  8k, then 120k only if the pair clears 120 tok/s.

C2 wider MXFP4 groups, G=32, at both launch bounds
  Gain MEASURED-adjacent: 1.24-1.36x on a 15-20 s stage = +2.9 to +5.3 s/chunk = 109-114 tok/s; it is the
  cheapest real kernel win because the stage is register-bound at 2-3.5 percent of peak.
  Memory: LDS only, no VRAM. Exactness: bit-exact per the design, but the gate needs B1.
  Effort: 2-3 days. Rank: best kernel item, third overall.

C3 cross-card pipeline, ring-2 carriers
  Gain: 78.3 s -> 49.5 s union = 1.58x from the measured union, 1.68x on the design's 46.1 s model =
  157-177 tok/s. Now affordable: 643/679 MiB headroom left against the 512 MiB gate (2.1).
  Memory: +288.0 MiB/card VRAM, and a second host thread (that is the real cost, not the VRAM).
  Exactness: it re-slices the same work, so the arithmetic per expert is unchanged; sign-off not needed on
  exactness grounds, but a thread-model change needs a determinism argument, which B1 gives.
  Effort: 8-10 days. Rank: it overlaps the same 32 s that C1 removes, so it is an alternative to C1 and not a
  successor; on tok/s per day it is behind C1 and it is the most expensive item in the wave.

C4 VRAM packing down the reserve ladder
  Gain: +364 experts (+8.4 percent of 4,312) and it is the only item that raises hit percent at all. Prefill
  gain itself is small and DERIVED-negative for read cost only (more resident means fewer cold experts):
  EST -1 to -3 s/chunk. Its real payoff is decode residency, and its real value to this wave is that it
  competes with C3 for the same VRAM (2.8 #1).
  Effort: 2 days, config-only, but must be re-derived against the pipeline carrier if C3 ships.
  Exactness: split at each rung, per 2.6. Rank: park until C3 and C1 are decided.

C5 DSA indexer and attention
  Gain EST 2-5 s/chunk (the design's own numbers are EST off a FLOP model, dsa_indexer:175). Timer first.
  Effort: 3-4 days. Rank: after C2, because its gain is less certain and it has no measured stage.

3.4 The order, by tok/s per effort

| rank | item | group | gain s/chunk | tok/s | 1x | memory | exact | effort | tok/s per day |
|---|---|---|---|---|---|---|---|---|---|
| 1 | A1 read pipeline, stager + deep ring + O_DIRECT | A | -8 to -14 | 115-127 | 1.10-1.22 | 204 MiB host pin | YES | 3 d | 4-8 |
| 2 | C1 GPU staging of host-only misses | C | -14 to -28.8 | 128-165 | 1.22-1.58 | 0 VRAM, stage host | NO, sign-off | 6 d | 4-10 |
| 3 | C2 wider MXFP4 groups, G=32 | C | -2.9 to -5.3 | 109-114 | 1.04-1.09 | 0 | YES (gate needs B1) | 3 d | 2-3 |
| 4 | C3 cross-card pipeline, ring-2 | C | -28.8 to -32 (union) | 157-177 | 1.50-1.68 | +288 MiB/card + thread | YES per expert | 9 d | 5.8-8.0 |
| 5 | B1 atomics pin + determinism | B | 0 | 0 | 1.00 | 0 | NO, sign-off | 1 d | gate |
| 6 | A2 read-once memo | A | -2.5 to -5 | 108-112 | 1.03-1.05 | 512 MiB host | YES | 2 d | 1-3 |
| 7 | C5 DSA indexer, timer then D1 | C | -2 to -5 EST | 107-111 | 1.03-1.05 | LDS only | partly | 4 d | 1-2 |
| 8 | B2 dense timer then FP16 route | B | -1.5 to -4 EST | 106-110 | 1.02-1.04 | +0 | NO, sign-off GRANTED | 3 d | 1-2 |
| 9 | C4 VRAM packing | C | -1 to -3 | 106-108 | 1.01-1.03 | consumes headroom C3 needs | partly | 2 d | 0-1 |
| DROP | B3 more rocBLAS table work | B | -0.29 ceiling | 104.9 | 1.004 | 0 | YES | done | below noise |

Read the table with three rules. C1 and C3 are alternatives on the same 28.8-32 s. A1 is the shared
prerequisite of C1 and A2 (all three need the same staged read path). And a band is not a point: C1's 1.22-1.58x spans a
factor its own A/B pair has to close, which is why it ranks second on the high end and first on effort risk.
Never sum the column.

3.5 The single highest-value next change
Widen and asynchronise the cold-stage read path (A1): a stager thread, a ring of 8-16 batches instead of 2,
16-64 reads in flight via io_submit, O_DIRECT, and the read issued a layer ahead rather than inside the
dispatch.

Why this one and not the bigger C1:
  - It is the largest EXACT gain available: 8-14 s of 78.3 s, 1.10-1.22x, no sign-off, no rounding argument,
    and it cannot make the output differ.
  - Its ceiling is set by a measured 2.26x drive headroom (928 MiB/s used of 2,098 MiB/s measured), not by a
    model, and the limiter is a 32 MiB host buffer (:6134) rather than physics. C1's gain, by contrast, is a
    ratio of two arithmetic rates (2.3) and lands anywhere in a 1.22-1.58x band.
  - It is the precondition of two items above and one below it: C1 stages host-only experts through this same
    ring (its 0.83 ms/expert estimate assumes the read path is not serialised), and A2 needs the same ring to
    memo into. Doing C1 first would pay the same host-side plumbing twice.
  - It runs on the current binary's regime, needs no new GPU code, and one 16k A/B pair inside one boot
    settles whether the term responds. If it does not, C1's central premise is also suspect and the wave has
    to be re-ranked before five days are spent on it.

Immediate companions, in this order and in the same window where the code allows it: B1 (the atomics pin and
the determinism investigation, half a day, because it is the only route back to a usable gate) and C2 (G=32,
three days, the cheapest real kernel win and the one item that is bit-exact by design).

3.6 Gates and sign-off, stated before any work starts
| gate | who | what it blocks |
|---|---|---|
| operator sign-off under rule 72 (quality gate replaces temp-0 sha) | operator | C1, C3's thread model, B1, C4's conversion rungs. B2's FP16 route is already granted (below) |
| the determinism bug (baseline does not reproduce at temperature 0) | engine lane, one boot | every sha-based gate; find it before it is waived, because rule 55 makes it a bug, not a property |
| --host-total-gb 22 in any boot that adds pinned host memory | window owner | A1, A2, C1 (budget is at 20.00/20.00 today) |
| VRAM post-load 512 MiB gate with the carrier present | window owner | C3, C4 (both draw on the same 679 MiB) |
| resident-set proof that the arena cap did not drop | window owner | every leg whose host ledger changed |

B2's FP16 route is the one closed sign-off in the wave, and it should be copied rather than re-argued: FP16
prompt GEMM is approved as a signed-off rounding arm, variant D-a's f16 C narrowing is named inside the
sign-off, and the WikiText full-vocabulary PPL/KLD gate replaces the temp-0 sha
(nemochonk_fp16_prompt_gemm_implementation_plan_20261229.md:2, :9, :417-419;
nemochonk_quality_gate_design_20261229.md:24-36). What is still open in B2 is the dense stage timer D0, not the
rounding.

3.7 Measurement plan, in the standing regime
The regime is the operator's and is not changed here (rules 45, 46): one boot per leg through the existing
window script, port 8010 only, prod 8009 never stopped, STRATA_NC_STREAM_STATS=1, cached_tokens 0 asserted on
every leg, chunk 8192, ctx 262144, promote 3, --host-experts-gb 22.
| step | legs | gate to continue |
|---|---|---|
| 0 reference pair | 16k then 8k, S=0, two boots, identical leg order | both legs within the recorded boot spread; publish chunk_wall_ms, cpu_join, gpu_sync, cold_read, union-busy |
| 1 A1 | 16k A/B inside one boot, then a second boot reversed | cold_read drops by >= 30 percent and chunk wall by >= 5 s, GPU union-busy unchanged or better |
| 2 C2 | G=32 vs G=8, 16k pair, both launch bounds | stage time down 1.2x or better; selection identical per row |
| 3 C1 | 16k pair, then 8k | cpu_join down >= 60 percent, chunk wall down >= 15 s, no GPU-capacity regression |
| 4 confirmation | 120k, S=0, one boot | pp tok/s against W1's 106.6 and against the same-day reference pair; report VL min, swap peak, per-card VRAM peak with every number |
Non-comparable legs are labelled as such: a first-request leg is not a baseline (1.4), and lw2t_16k is not a
table effect (2.0).

3.8 What this wave does not do
It does not reopen the super-chunk: W2 measured it slower at S=8192 and S=16384, at both prompt sizes, and
nothing here depends on S>0. It does not claim 400 tok/s: the exact-and-cheap items sum to about 1.10-1.30x and
the aggressive ones to 1.22-1.68x, and the only path to the top of that range is removing the CPU term (C1) or
overlapping it (C3), both of which are measured bands rather than points. It does not quote a request-level rocBLAS number. It does not use a token sha as a gate
until the baseline reproduces or the operator waives it under rule 72.
