NEMOCHONK CPU EXPERT PATH: measurement, exact-order math, arena placement, GPU staging, decode budget
2026-12-29. Branch nemochonk-merge. Read-only survey; only file written: this one.
No engine edit, no build, no boot, no GPU, no prod 8009 call, no staging/commit, no contact with other lanes.
Revision 4 corrects three Oracle defects in the W2-derived block of 4.3: the 21.7-24.7 TFLOP figure is cited to
this document's own FLOP split at :438-439 (it is the pair's chunk arithmetic, not one card's), the 16 s no-hide
term is derived as 7.14 TFLOP / 0.44 TFLOP/s = 16.3 s, and the good end of the band is capped at the measured
49.5 s GPU union-busy, so it is -28.8 s/chunk and not -30. The no-hide end is -14 s and is still a gain; a wash
needs H2D serialisation the model does not contain.
Revision 2: Oracle review returned 14 defects (6 blocking); all 14 are answered inline where they occur. The
answers are marked "corrected" or "WITHDRAWN" so a reader can see what changed and why. Revision 3 withdraws the
"8.8x to 15x cheaper per expert" transport ratio (see 4.3 and the review-status note at the end): a staged
expert still costs its GPU arithmetic, so the claim survives only as the measured -14 to -28.8 s/chunk =
128-165 tok/s band (the good end is capped by the pair's measured 49.5 s GPU union-busy). Two structural results:
item (b) is withdrawn entirely (premise false, see 2.2) and the safe CPU path is therefore worth a few percent
of prefill, not tens - which promotes GPU staging from "one option" to the only lever with scale.

LINE REFERENCE CONVENTION
A:file:line  = engine/src/nemochonk/nc_cpu_mxfp4.cpp        (unmodified in the working tree)
B:file:line  = engine/src/nemochonk/nc_cpu_mxfp4_avx2.cpp    (unmodified)
H:file:line  = engine/src/nemochonk/nc_cpu_mxfp4.hpp         (unmodified)
G:file:line  = engine/include/strata/nemochonk/nc_host_expert_budget.hpp (unmodified)
K:file:line  = engine/src/nemochonk/nc_kernels.cu            (unmodified)
X:file:line  = engine/src/nemochonk/nc_engine.cu at 88f0c03a30 (the pre-super-chunk baseline)
XU:file:line = the same file as committed by the other lane in 8c93e80d98, which is reachable as HEAD
               5d267d616c (a docs commit on top). The super-chunk work is +901/-63 lines in 35 hunks over
               nc_engine.cu (plus +8 hpp, +36 main.cpp); an earlier revision printed +961/-63 in 57 hunks,
               which was measured mid-edit before that lane committed. All XU line numbers here were taken
               from the working tree while it was uncommitted and are re-checked only where noted; the X
               numbers are the stable ones and are given alongside.

Facts used from Astra's strategy journal (journal/nemochonk_gfx906_prefill_kernel_strategy_astra_20261229.md
sections 2.1, 3, 3.3, 4) and from the measured probe boot (run/nemochonk-probe-8010.log:3-12):
  - 919 neither-busy 0.5 s sampler intervals at 120k; 761 have zero read growth and engine user CPU at or above
    40 percent of the whole 16-CPU machine = 380.5 s = 25.97 s per 8192-token equivalent (33.8 percent of a
    76.8 s chunk).
  - about 270 CPU-seconds charged per 8192 tokens; 7 logical CPUs are 43.75 percent of the machine; the
    independent CPU ceiling is about 212 tok/s at unchanged CPU demand. About 47 percent of charged CPU work,
    spin and waiting included, must disappear or move.
  - CPU pool = 6 workers + 1 async coordinator; the engine thread runs worker 0 inside run_groups.
  - measured arena 16.15 GiB: host-only 3549/10024 resident (11.05 GiB), VRAM copies 1640/4312 (5.10 GiB),
    streamed 6475 experts (20.16 GiB). Card2 164 slots/MoE, card3 144 slots/MoE (probe log lines 5-7).
  - card2 busy 18.1 percent, card3 busy 42.7 percent.
  - this model: 40 blocks, 28 MoE, 512 experts, top-10, L=768 latent, I=4096 inter (nc_config.hpp:80-84).
    Expert blob 3.19 MiB measured (14.88 GiB / 4781 experts).
  - geometry at chunk 8192: 28*10*8192 = 2,293,760 routed pairs per chunk; per layer 81,920 pairs over 512
    experts = 160 pairs per expert average, i.e. 20 groups of 8 per expert (derived). Every host-resident
    expert of every layer therefore fires every chunk, and nearly every group is a full 8-token group.

NOTHING HERE WAS MEASURED BY ME. Every number is quoted from the sources above or is arithmetic shown in full.
Arithmetic I derived is marked (derived).

============================================================================
1. MEASUREMENT FIRST: WHAT TO INSTRUMENT, WHERE, AND HOW TO SEPARATE SPIN FROM WORK
============================================================================

1.1 Why the existing A1 line is not enough
X:80-98 (XU:100-127) defines NcStreamStats: router_sync_ms, cold_read_ms, h2d_copy_ms, gpu_sync_ms, cpu_join_ms,
promo_ms, promo_read_ms. Astra 3.3 already states the limits: cpu_join_ms measures the remaining wait after
concurrent work, not total CPU cost; the line is per forward call and most counters are request-cumulative.
There is no counter for CPU compute at all, so today a chunk that is 33.8 percent CPU wall and a chunk that is
33.8 percent engine spin are indistinguishable. The instrumentation below fixes exactly that and nothing else.

1.2 Per-phase CPU times inside the pool (the core of the request)
All of these live in CpuMxfp4Pool only; they are per-thread numbers accumulated by the worker that produced them,
so there is no shared atomic on the hot path.

| id | counter | where | how |
|---|---|---|---|
| C1 | w1_us[tid], w1_rows[tid] | A:776-872 phase 0 tile loop | one timestamp before the loop, one after; accumulate per thread |
| C2 | w2_us[tid], w2_rows[tid] | A:898-1008 phase 1 tile loop | same, around the per-worker while loop |
| C3 | act_tanh_us, act_round_us, act_n | A:804-810, A:826, A:841, A:855, A:872 (all W1-side), A:92-96 | separate the std::tanh from the two bf16_round_f32 calls |
| C4 | red_us[tid], red_elems | A:886-897 (phase 3), A:1097-1101 (serial tail) | time the TLS reduction only |
| C5 | spin_us, yield_us, park_us per tid | A:726-742 (spin, yield), A:744-755 (park) | three timestamps per wake cycle |
| C6 | join_spin_us, join_yield_us, join_park_us | A:1075-1077 (run_phase join), A:710-717 (wait_groups_async) | the engine-side join, split the same three ways |
| C7 | phase_us[4] | A:1063-1102 (run_phase lambda) | one timestamp per phase boundary on the coordinating thread |
| C8 | useful_us, lane_occupancy | derived | useful_us / (num_threads * (phase_us[0]+phase_us[1])) |

Cost when off and when on, stated per counter instead of as one blanket number (an earlier revision claimed
"4 clock_gettime per tile, 0.5 percent" for all of them, which is wrong for the per-row counters):
  - C1, C2, C4, C7: per PHASE or per TILE, so 2-4 clock reads per tile. A W1 tile is 64 rows x 768 MAC =
    49k MAC (A:777-778), about 15-30 us, so 0.1 us is under 1 percent. This is the cheap form and it is what
    the counters should be.
  - C3 is the expensive one and must NOT be per row: a tile has 64 rows and the activation runs once per row,
    so per-row timestamps are 64 x 2-3 clock_read plus two stores each, i.e. roughly 3-5 us per tile on top of a
    15-30 us tile - 10-30 percent, which distorts the very number it measures. Use one of two cheaper forms:
    rdtsc on a sampled row (every 16th) and scale, or count only (act_n, and a saturated/not-saturated tally)
    with no timestamps at all. Counting alone is enough to answer "what fraction saturates", which is what
    item 2.4 d2 needs.
  - C5, C6 are per wake cycle, not per tile: a handful of reads per phase per thread. Negligible.
  - C8 is derived from C1-C4, no new reads.
So: per-phase/per-tile clocks everywhere, plus per-row COUNTS (not clocks) for the activation. That keeps the
whole diagnostic under 1 percent while still answering the spin-versus-work and saturation questions. Oracle's
answer on Q3 also applies: all of it stays behind STRATA_NC_STREAM_STATS=2.

1.3 Per-layer group and placement counts (the layer story behind 18.1 vs 42.7)
Add to MoeDispatchPlan (struct at X:2834, cpu_groups at X:2851; the working tree moved it to XU:2878 with
cpu_groups at XU:2895 and added cpu_windows there):

| id | counter | where |
|---|---|---|
| L1 | n_cpu_groups, n_cpu_pairs, group-length histogram 1..8 | the count<=8 bucket cut at X:3244-3258 (default XU:3391-3407, super-chunk window XU:3361-3389). X:3391-3407 is the peer grouped call, not the cut |
| L2 | n_gpu_groups, n_peer_groups, n_cold_experts per layer | plan.n_gpu_groups etc. exist, but are never printed per layer |
| L3 | distinct CPU ids, distinct streamed ids, distinct VRAM ids | one bit per expert id, accumulated at the bucket push sites X:3125-3133 (XU:3141-3166). Neither range is by itself a per-expert id bit today |
| L4 | per-layer cpu_join_ms and the four phase_us | pass NcStreamStats into finish_moe_routed (X:3431) and stamp per layer |

Print one line per layer at a new level STRATA_NC_STREAM_STATS=2, so level 1 output stays byte-identical.
Twenty-eight lines of about 180 bytes is 5 KiB per chunk. This is the artifact that proves or kills the
front-loaded-arena hypothesis from Astra 2.1 without a profiler.

1.4 Separating spin from useful work without a profiler
The pool spin/yield/park structure is A:726-755 (workers) and A:648-677 (async coordinator). Three timestamps per
wake cycle suffice: enter_spin, enter_yield, enter_park, exit. Then
  spin  = yield_start - enter_spin     (burns a CPU)
  yield = park_start  - yield_start     (burns a CPU and re-enters the run queue: arguably worse)
  park  = exit        - park_start      (frees a CPU)
Summed over a chunk this is the only honest split of the measured 380.5 s of high user CPU with zero read
growth. Two cross-checks need no code: perf 7.0.14 is on the box and perf_event_paranoid=2 allows a same-user
perf stat -p on our own process, and /proc/<pid>/task/<tid>/stat utime+stime gives per-thread CPU seconds with
no privileges at all. The second one alone can prove that six workers plus a coordinator plus the engine thread
are all hot at once.

1.5 What must not be instrumented
No per-row clock, no cudaEvent to time a CPU section, no change to stream ordering. The A1 journal's rule
(journal/nemochonk_stream_stats_instrumentation_20261229.md, 'no sync, launch, ordering, memory layout or math
was changed') is the standing constraint and this design keeps it.

============================================================================
2. EXACT-ORDER CPU MATH: EIGHT CHANGES, WITH ARITHMETIC AND EXACTNESS RISK
============================================================================

2.0 What exact has to mean here, from the code
CPU W1 per row (B:81-113): per 32-weight block b it builds blk_acc as one mul plus three fmadd (B:106-109), then
folds the block scale with a fourth fmadd (B:110), and finally reduces with hsum256_ps_avx2 (B:19-25):
Let s0..s7 be the eight lanes of the accumulator, halves lo = [s0,s1,s2,s3] and hi = [s4,s5,s6,s7]. The
function does s = add(lo, hi), then two _mm_hadd_ps, which expands to exactly
  ((s0+s4) + (s1+s5)) + ((s2+s6) + (s3+s7))
- checked against B:19-25. An earlier draft printed ((s0+s4)+(s2+s6)) + ((s1+s5)+(s3+s7)); that is the GPU
shfl_xor butterfly with offsets 4,2,1 (K:4090-4092), not the CPU tree. The conclusion is unchanged (the two
trees differ, so any CPU-to-GPU move changes bits), but the tree itself is now stated correctly.
So the canonical CPU order for one row is
  total[j] = sum over b, ascending, of (blk_acc_b[j] * scale_b), each blk_acc[j] = (((q0*x0 + q1*x1) + q2*x2)
  + q3*x3) in fp32 FMA, followed by the hadd tree above.
Lane and block mapping matters too, and an emulation must reproduce it: CPU lane j accumulates positions
j, j+8, j+16, j+24 of each 32-weight block (eight __m256 lanes, one block at a time) and walks blocks 0..23
ascending (B:106-110, B:138-149). The GPU W1 kernel instead gives each of eight sub-lanes every EIGHTH block
and, inside a block, four consecutive 8-weight chunks (K:4033-4082). So the divergence is not only the
reduction tree and the scale fold: it is also which positions share an accumulator.
The multi-token path (B:162-200) is DIFFERENT: it folds the block scale into each weight first (B:184-187) and
then issues four fmadd per block per token (B:192-197), still reducing each token with hsum256 (B:200). Same
maths, different float bits from B:81-113. Every change below states which of these orders it preserves.
Second detail, activation rounding, stated precisely: clamped_relu2_scalar (A:92-96) rounds
c = clamp*tanh(x/clamp) to BF16 and then returns bf16_round_f32(c*c). d_clamped_relu2 (K:156-161) is NOT the
same thing internally: it rounds c to BF16 once and returns c*c as fp32, so the second BF16 rounding happens in
the caller's BF16 STORE (K:3950, K:4095). The W1 grouped kernel therefore matches the CPU because of the store,
not because of the helper - which matters, because an fp32 output path would silently drop the second round.
d_clamped_relu2_fp32 (K:163-167) does not round c at all and is the one variant that cannot match the CPU.
Third: CPU B:140/B:177 and GPU K:3942/K:4035/K:4123 all compute 0.5f * e8m0_to_f32 in fp32. Good.
Fourth, already-diverged: the CPU divides (x / clamp_scale, A:94) and the GPU multiplies by inv_clamp
(K:156-161). Irrelevant for this model's power-of-two clamp, but it is why 2.4 d3 is a gate and not a swap.

2.1 (a) Fuse the scalar activation into the multi-token row kernel - a DECODE item, not a prefill item
Corrected scope. An earlier draft aimed this at the W1 cnt=1 path (A:790-814) and claimed 5-12 percent of
phase 0. That is wrong on both halves:
  - at chunk 8192 the groups are count 8 almost everywhere (2.3), so the cnt=1 MXFP4 branch is nearly dead
    code in prefill; a change there cannot move phase 0;
  - and the kernel shape it proposed to copy is not what the draft said. B:177-187 decodes ONE 32-weight block
    of ONE row into w0..w3 (four __m256 of eight weights); it is not an 8-row panel. The eight-row thing is the
    acc[m] loop over TOKENS at B:192-197.
So state it as it is: this is a DECODE (T=1) item, where cnt==1 is the normal case, and in prefill it only
touches the tail groups.
What actually costs, at cnt=1: A:804-814 computes four rows with nc_mxfp4_gemv_4rows_avx2_impl (B:119-160) and
then calls clamped_relu2_scalar four times (A:804-807) plus, for the row remainder, A:810. The dot already
returns through hsum256 into out4[4], so the activation is a separate pass over four floats and the two BF16
roundings sit on that path.
Exact change: add a 4-row kernel that keeps the B:119-160 body verbatim and applies clamped_relu2_scalar to
each of out4[0..3] before returning, writing the activated values into the destination row. Dispatch it at the
cnt==1 W1 call sites (A:804-814). No dot operation, no lane mapping, no reduction changes.
Expected gain: 1-3 percent of decode CPU time, not 5-12 percent of prefill phase 0. It removes a function call
and a stack round trip over four floats; that is a small win and should be described as one. In prefill it is
counted in the tail-group cost only.
Exactness risk: none, provided the frozen function is clamped_relu2_scalar unchanged (A:92-96) and out4 is the
same hsum256 result.
If a multi-token panel is wanted instead (decode is cnt<8 by definition, so this only matters for prefill
tails), it must preserve the SCALE-FIRST order of B:184-197, not the B:145-149 order - in that function the
block scale is folded into w0..w3 before the fmadds (B:184-187, B:192). A panel that reorders that is not
bit-exact and may not be described as risk-free.
Effort: about 40 lines in the AVX2 TU plus two dispatch sites, testable bit-for-bit against the current path
through nc_unit_test.cpp.

2.2 (b) WITHDRAWN: the premise was false, and the proposed change would buy nothing
An earlier draft claimed 10-20 percent of phase 0 from re-cutting the work unit as (expert-run, tile), and
ranked it the largest safe win. Oracle rejected it and the rejection is correct on all three points:
  - grouping is already expert-major. The builder walks experts in ascending order and emits that expert's
    count<=8 groups back to back (bucket cut at X:3244-3258, the peer/grouped call at X:3391-3407 for HEAD; the
    default cut at XU:3391-3407 and the super-chunk window cut at XU:3361-3389 for the committed tree). With
    about 20 groups per expert per chunk, groups of one expert are ALREADY adjacent in plan.cpu_groups.
  - the work index is (group, tile), not group-only: w / tiles_per_grp picks the group, w % tiles_per_grp picks
    the row tile (A:783-786, TILE-granular r0..r1 at A:787-789). Six workers therefore take DIFFERENT ROW TILES
    of the same expert, not six copies of one expert's bytes. Row tiles partition the expert's row range, so the
    bytes each worker touches are already disjoint.
  - the reuse is already happening, at the right size. A W1 expert is 4096 rows x 768 weights at 4 bits, which
    is about 1.5 MiB, not 3.19 MiB (3.19 MiB is W1+W2, and W2 is only touched in phase 1). Three or four such
    experts fit in the 16 MiB L3 (lscpu), so an expert's rows stay resident across its ~20 groups and across the
    six workers' tiles without any repartitioning.
Why the proposal could not have worked anyway: an (expert-run, tile) unit still hands the TILES of one expert to
several workers, so it does not create single-worker ownership. To get ownership the kernel itself would have
to loop over all groups of an expert inside one row pass, which means either re-reading and re-activating the
intermediate rows per group or holding every group's inter_buf for that expert at once - 20 groups x 8 tokens x
4096 inter values is a much larger buffer and a new kernel design, not a 60-line change.
Verdict: removed from Wave 1, removed from the top-5 list, and the 10-20 percent claim deleted. Anyone who wants
the expert-in-L3 property should verify it first with the C1/C2 counters (does w1_us scale with rows, or with
groups?) rather than with a repartitioning change.
What remains of the idea, if anything is to be salvaged: a per-expert row-major traversal is worth revisiting only
alongside a larger inter_buf, and only after section 1 shows that W1 bytes miss L3 at all. Today nothing shows
that, and static reading suggests they do not.

2.3 (c) Specialize full 8-token AVX2 groups vs tails
What: at chunk 8192 nearly every group is count 8 (160 pairs per expert average, derived), so the tail path is
the exception. B:162-200 has one path with a runtime cnt; acc[8] cannot be fully unrolled when cnt is a runtime
register loop bound (B:192-197).
Exact change: add nc_mxfp4_row_multi_tok8_avx2_impl with compile-time cnt=8 and a fully unrolled acc[8], keep the
existing function for cnt<8, and dispatch on cnt in mxfp4_row_multi_tok (A:200-214).
Exactness risk: none; the per-token order (B:192-197) and the per-token hsum (B:200) are preserved.
Expected gain: 5-15 percent of the multi-token path from unrolling and removing the register spill that a
runtime cnt forces. Cheapest experiment in this document.
Effort: about 40 lines in B, one dispatch line in A.

2.4 (d) Scalar std::tanh and the two BF16 roundings - the underrated item
What: clamped_relu2_scalar (A:92-96) runs once per (W1 row, token), and only on the W1 side: A:804-807 and A:810
(cnt=1 MXFP4), A:826 (cnt>1 MXFP4), A:841 (KQUANT), A:855 and A:872 (the S_K tails). W2 output is NOT activated -
phase 1 writes my_out[r] += value*weight with no tanh (A:933-940) - so the cost is in phase 0 only.
HOW MANY CALLS, properly counted (derived): host-only resident experts receive 160 routed pairs each per chunk
(81920 pairs per layer / 512 experts = 160), and there are 3549 of them, so 3549 * 160 = 567,840 (expert, token)
pairs on the CPU per chunk. Each pair produces I = 4096 activated intermediate values:
  567,840 * 4096 = 2.33e9 tanh calls per chunk at the uniform-routing ceiling (1.35e9 at the lower bound).
That is not a rounding error. Absolute cost, computed two independent ways:
  cycles  = 2.33e9 calls * 30-50 cycles = 7.0e10 to 1.17e11 cycles
  seconds = that / (7 threads * 4.2e9 Hz) = 2.4 to 4.0 s of parallel wall per chunk.
So the scalar tanh alone is 2.4-4.0 s of the 25.97 s high-CPU window at the ceiling routing, 1.4-2.3 s at the
lower bound - that is 9.2-15.4 percent of the window (4.2-6.6 percent at the lower bound). The earlier draft
printed 10-18 percent and derived it from a wrong denominator; the figures above are the corrected ones.
It sits inside the W1 tile, so it also lengthens the tile's critical path. Fractions that are worth quoting and
are consistent: W1 is half the CPU FLOPs, 12.99 s at the ceiling, so 2.4-4.0 s is 18.5-30.8 percent of W1 (not
the 20-35 percent printed earlier). It is the largest bit-exact CPU-math item outside the dot kernels themselves
and it is invisible in every current counter, because no counter covers the activation at all.
Options, in increasing risk:
  d1 a vectorized polynomial tanh: a different function with different bits. REFUSE unless the operator accepts a
     changed activation.
  d2 Saturation early-out, provably bit-exact. For large x, 16.0f * tanhf(x/16.0f) is exactly 16.0f in float, so
     bf16_round gives exactly 16.0f and the second round of c*c gives exactly 256.0f. A pre-check
     'if (x > T) return 256.0f;' is bit-identical for every x above the smallest threshold T where both roundings
     yield those constants. T must be derived, not guessed: binary-search the smallest float x with
     float(clamped_relu2_scalar(x, 16.0f)) == 256.0f, and pin it with a unit test that sweeps the boundary in
     both directions. Gain equals the saturated fraction of the 2.33e9 values, which must be counted (C3 can do
     it with one compare in a diagnostic build). Cost: one compare and one predictable branch.
  d3 hoist the division: A:94 divides by clamp_scale, and clamp is 16.0f (nc_config.hpp:89), a power of two, so
     x/16.0f is exact and equals x*(1/16); the GPU already passes inv_clamp (K:654, K:3999). Take the multiply
     form ONLY behind a gate (1.0f/clamp)*clamp == 1.0f, else keep the division. 1-3 percent of the activation,
     provably bit-exact.
  d4 VERIFY THE SYMBOL: std::tanh on a float argument must resolve to tanhf, not to the double tanh with a cast.
     If it resolves to the double overload, every value is double-rounded and differs from tanhf by up to an ulp -
     which is also a CPU-versus-GPU divergence nobody has checked. One objdump of nc_cpu_mxfp4.cpp.o for the
     tanhf and tanh symbols settles it and costs nothing.
  d5 lookup table with interpolation: different bits. REFUSE.
  d6 there is no sharing to exploit: at cnt=8 no (row, token) input repeats, so tanh values cannot be memoised.
     Fewer clamped values per token means wider groups (c), not a faster tanh.
Recommendation: d4 (free, a verification), then d3, then d2 after the saturated fraction is counted.
Exactness risk: zero for d4, d3 and d2 with their stated gates. Effort: d4 none, d3 three lines, d2 about 15
lines plus the boundary unit test.

2.5 (e) TLS reduction and synchronization: spin versus futex/event parking
What: A:726-730 spins 2000 pause iterations, then yields for up to 5 ms (A:731-742), then parks on a condvar
(A:744-755). The engine join A:1075-1077 is a bare pause loop with no yield and no park, and wait_groups_async
(A:710-717) spins 1000 pauses then yields, forever. Every pause iteration is a full logical CPU out of only
seven, competing with the engine thread (queue_moe_router X:2880-2920, the H2D copies, promotion, up_proj) and
the HTTP thread. This is the most plausible mechanism for the measured 380.5 s.
Exact change, three independent arms, all output-neutral:
  e1 run_phase join (A:1075-1077): 2000 pauses, then one yield, then a bounded wait on a futex that the last
     worker signals (C++20 atomic wait on a 4-byte word is lock-free here, or a condvar that already exists).
     Wake latency grows by one wake, 2-5 us, times 4 phases times 28 layers = 0.2-0.6 ms per chunk. If it buys
     back 1 percent of 76.8 s (0.77 s) it wins by three orders of magnitude.
  e2 wait_groups_async (A:710-717): same treatment on async_done_ (needs an int32 mirror word for a futex, or
     std::atomic<uint32_t>::wait).
  e3 worker idle policy (A:726-755): shorten the spin (2000 to about 200 pauses) and park sooner. This is the arm
     that actually reduces the measured user CPU; the risk is parking past the next phase, which is why C5 must
     exist first.
Exactness risk: none; pure scheduling. The one trap is e3 making the pool slower than the GPU work it overlaps.
Expected gain: BOUNDED, NOT KNOWN, see 3.3. The CPU pool is asked for 4.1 to 7.1 TFLOP per chunk, which over the
measured 25.97 s is 160 to 275 GFLOP/s, i.e. 17 to 29 percent of the AVX2 peak of seven Zen3 threads. Both ends
are inside capacity, so the window is fully consistent with zero spin AND with a spin-heavy window; the arithmetic
cannot choose. What it does say is that (e) is bounded above by the whole 25.97 s and realistically by a few
seconds. Do NOT promise 13 s from spin removal. C5/C6 plus perf IPC settle it, and (e) stays in Wave 1 because it
is free and correct, not because it is the lever.
Effort: about 40 lines in A, no ABI change.

2.6 (f) Arena memory layout: contiguity, prefetch, page faults, mlock
What exists: G:73-149 lays experts out in ascending expert index, 64-byte aligned, one contiguous allocation per
MoE layer (X:2516 call, X:2541 allocate; XU:2560 call, XU:2585 allocate). Within a layer an expert is already
contiguous (w1_packed, w1_scale, w2_packed, w2_scale back to back, G:135-145). Missing:
  f1 huge pages are not requested. THP is 'always' on this box (/sys/kernel/mm/transparent_hugepage/enabled), so
     the 16 GiB mapping is 2 MiB-backed in practice; but the fill is interleaved across seven threads
     (X:2551-2568 / XU:2595-2612, n_thr = min(16, nc_usable_cpu_count()) = 7 here, loop 'for e = t; e < E;
     e += n_thr'), so seven threads fault the same 2 MiB pages at once. Add one madvise(MADV_HUGEPAGE) after the
     allocation and switch the fill to contiguous per-thread ranges. Load-time only, zero serving risk.
  f2 no serving-time first-touch prefetch and none is needed: the arena is fully written by that same fill loop
     at load (X:2551-2568 / XU:2595-2612).
  f3 no mlock, and mlock is NOT recommended: the box has 95 GiB swap and the memory gate is the real bound; a
     promoted --host-experts-gb 22 run already peaked at its 22 GiB cgroup (Astra 4).
  f4 software prefetch inside the kernels is the real memory-layout lever. B:145-149 loads x0..x3 per block and
     walks four row streams with stride packed_stride: 384 B for W1 (H/2 = 768/2), 2048 B for W2 (I/2 = 4096/2).
     For W2 the four rows are 2 KiB apart, so each block touches four cache lines 2 KiB apart - a four-way
     stride. _mm_prefetch of each stream one block ahead is a pure hint and changes no bit. Highest expected
     value micro change for W2: estimated 5-20 percent on a stride-2K pattern.
Exactness risk: f1, f2, f4 none (syscall and hint only). Effort: about 10 lines.

2.7 (g) Thread count and oversubscription
What: nc_auto_cpu_threads (A:595-605) returns affinity_count - 3. The probe boot passed --cpu-threads 7
explicitly (probe log line 4: CPU=7 thr) with cpuset 0-2,4-7.
Topology, corrected: this is a Ryzen 9 5900HX, 8 cores / 16 threads, and the SMT siblings on this box are
0-1, 2-3, 4-5, 6-7 (read from /sys/devices/system/cpu/cpuN/topology/thread_siblings_list - note cpu2 is 2-3, not
4-5 as an earlier draft said). So the allowed set 0-2,4-7 is SEVEN logical CPUs on FOUR physical cores: cores
0 and 1 contribute both siblings each, cores 2 and 3 contribute one. Seven threads on four cores is a 1.75x
thread-to-core oversubscription, worse than the 1.4x the earlier draft assumed, and three of the seven threads
are SMT siblings competing with their partner.
Who runs the pool, corrected: the pool is 6 workers plus an async coordinator, and the coordinator itself calls
run_groups (A:679-684). In the async path the coordinating thread - not the engine thread - is the one running
work, and it enters run_single_range(0) then spins on done_count_ (A:1072-1076). The engine thread's own work
(memcpys, promotion, up_proj) is additional load on the same four cores.
Exact change: none in code. This is a boot-parameter arm, already scheduled in the W1 window plan
(journal/nemochonk_prefill_bundled_window_plan_20261229.md:207, D1 --cpu-threads 4, expected
neutral-to-negative). The right question is not fewer threads but which CPUs the pool owns. Recommendation:
run the sweep AFTER e1-e3, because parked workers make a smaller pool cheap; today a smaller pool just moves
the spin.
Effort: 0 lines, one boot per arm.

2.8 (h) Cache one 768/4096-wide row (about 3/16 KiB), not the whole expert
Rows are already streamed: per row, per 32-weight block, the kernel loads 16 B of packed weights (B:141)
plus 1 B of scale (B:140), so four rows cost 64 B + 4 B of scale per block - not the "128 B plus 32 B" an
earlier draft printed. There is no whole-row cache to add. The useful reading of this item:
  - for W1 there is no row cache to add; 2.2 is withdrawn (see there) and 2.1 is a decode-only item;
  - for W2 the input is the inter_buf row for a token (A:922, A:948), 4096 inter values as BF16 = 8 KiB per
    token, or 16 KiB if held as fp32. Per group of 8 tokens the W2 kernel reads 768 rows against 8 activation
    rows, so the activation traffic is 768 * 8 tokens * 16 KiB = 96 MiB per group, i.e. 12 MiB per token, which
    is the same activation row re-read for all 768 output rows. An 8 KiB (or 16 KiB) row does not fit the 32 KiB
    Zen3 L1D alongside the weight stream, and 8 tokens' worth (64-128 KiB) is exactly what L2 holds - which is
    why cnt=8 beats cnt=1. The earlier draft printed "4096 rows * 4 vectors * 32 B = 64 MiB"; that arithmetic is
    512 KiB per token, not 64 MiB, and it mixed the fp32 byte count with the row count. Within the block loop
    (B:192-197) each token has its own x, so again there is nothing to hoist across tokens.
Conclusion stated plainly: for W2 there is no row-cache win beyond prefetch (f4); the win is widening the group
(c). For W1 there is nothing to cache that is not already cached - 2.2 is withdrawn and 2.1 is decode-only. This
item is reported as already done, which is itself a finding.

2.9 Summary of section 2

| item | change | files | est. gain on the CPU phase | exactness | effort |
|---|---|---|---|---|---|
| a | activation fused into the 4-row kernel | B:119-160; A:804-814 | 1-3 pct of DECODE CPU (tails only in prefill) | bit-exact | 40 lines |
| b | expert-run work units | withdrawn (2.2) | none: premise false | - | 0 |
| c | cnt=8 specialized AVX2 row kernel | B:162-200 new; A:200-214 | 5-15 pct of the multi-token path | bit-exact | 40 lines |
| d | tanh: symbol check, inv_clamp gate, saturation early-out | A:92-96 | the tanh COSTS 9.2-15.4 pct of the CPU window; the gain is the saturated fraction of that, unknown until counted | bit-exact under gates | 18 lines |
| e | hybrid spin/yield/futex at three join points | A:710-717, A:1075-1077, A:726-755 | bounded, not known | scheduling only | 40 lines |
| f | MADV_HUGEPAGE, contiguous fill, W2 prefetch | X:2541 (XU:2585); B:145-149 | load time; 5-20 pct of W2 | bit-exact | 10 lines |
| g | thread count / CPU set sweep | boot flag only | unknown, measure | none | 0 |
| h | row cache | - | already done | - | - |

Expected total for the safe half, recomputed after removing (b) and re-scoping (a). What is left that touches
prefill: (c) 5-15 percent of the multi-token path, (f) 5-20 percent of W2, (e) an unknown bounded amount, and
(d) up to 9.2-15.4 percent of the window if the saturation fraction is high. Taking the low ends and treating the
path shares as fractions of their own half of the CPU FLOPs, the defensible range is 1-3 s of the 25.97 s wall
(4-12 percent of it), i.e. 1.3-3.9 percent of the 76.8 s chunk. That is a very different number from the 5-10 s
the earlier draft printed, and the difference is entirely the withdrawn item (b). Say it plainly: the safe,
bit-exact CPU work available here is worth a few percent of prefill, not tens. Everything of consequence needs
the GPU-staging lever (section 4) and an operator decision.

============================================================================
3. ARENA PLACEMENT: FRONT-LOADED VERSUS PROPORTIONAL
============================================================================

3.1 What the code does (verified)
The budget is one global counter (G:113-124, absorbed at X:2548 / XU:2592) spent in load order (X:5977-5989 /
XU:6530-6544: the per-GPU placement loop over gpu_moes, GPU 0 first). Per layer G:118-131 spends host-only first,
then VRAM-copy duplicates. With a cap that runs out, GPU0's layers take it all and GPU1's layers get nothing - exactly Astra 2.1's
reconstruction: ten full layers plus 69 experts of layer 11 on card2; 1323 streamed on card2, 5152 on card3.
One correction to a common reading: GPU1's layers are not streamed to card3 from card2. Each MoE layer belongs
to one card (placement_.block_start/end, X:6088-6094), and a non-resident expert of that layer is read into that
same card's cold stage (chunk-major cold loop X:3480-3570, layer-major XU:3681-3790). So the
imbalance is: card2's layers do CPU work in 10 of
14 layers and stream in 4 (plus 69 of 348 experts in layer 11), while card3's layers stream in 14 of 14 and
never touch the CPU pool.

3.2 What spreading the arena would change
Front-loaded (today): card2 = 10 CPU-heavy layers + 4 streamed; card3 = 14 streamed, no CPU.
Proportional (derived, corrected): split the 3549 host-only experts and the 3237.5 streamed-layer-experts by
expert capacity, not by layer count - card2 has 164 slots/MoE x 28 = 348 per layer slot set, card3 has 144 x 28 =
368, so the capacity ratio is 348:368 or 48.6:51.4 percent:
  - host-only CPU experts: 1774.5 to card2, 1774.5 to card3, i.e. 1774.5/348 = 5.10 layers on card2 and
    1774.5/368 = 4.82 layers on card3;
  - streamed experts: 3237.5 each, i.e. 3237.5/348 = 9.30 layers on card2 and 3237.5/368 = 8.80 on card3.
So the proportional split is about 5.1 CPU layers plus 8.9 streamed layers per card, both cards alike, plus the
~5 layers of VRAM duplicates that come with the CPU layers. An earlier draft wrote 9.1 CPU / 4.9 streamed - wrong
by a factor of nearly two, because it divided by card2's 348 for both cards and mixed layer counts with
per-card totals.
Effect on the critical path: Astra 3.2 measured the two sides at 39.68 s and 36.43 s per period, which is 8.2
to 8.9 percent apart (the earlier draft said "within 8 percent"), despite 18.1/42.7 GPU busy. That is the decisive fact: the front-loaded split is not
obviously wrong, because CPU seconds and disk seconds happen to cost about the same per layer here. Re-spreading
redistributes which resource each card waits on; it does not remove work.
Risk: it changes WHICH experts run on CPU versus GPU, hence promotion eligibility (the host-resident miss gate
at X:3043-3064, the candidate scan at X:3136-3150, both repeated at XU:3148-3169 and XU:3245-3255), m.lru_clock
ordering and plan.promote_candidates, and
therefore rounding. Verdict: guarded experiment with operator sign-off, only after section 1 exists so the cards
can be compared per layer instead of per 0.5 s sampler interval.

3.3 The FLOP check that reorders this whole document
Count the work the CPU pool is actually asked for (all derived, geometry 28 MoE layers, top-10, chunk 8192,
I = 4096, L = 768, 512 experts, 3549 host-only resident experts):
  - pairs per layer = 8192 * 10 = 81,920; pairs per chunk = 28 * 81,920 = 2,293,760.
  - CPU pairs per chunk = 3549 experts * 160 pairs per expert = 567,840, i.e. 24.8 percent of all routed pairs.
    THIS IS THE UNIFORM-ROUTING FIGURE AND IS AN UPPER BOUND. The probe measured hit = 59.4 percent while VRAM
    covers only 4312/14336 = 30.1 percent of layer-experts, so routing is strongly skewed toward the resident
    set and the real CPU share is lower than 24.8 percent. The honest bounds are: lower bound near
    (1 - 0.594) * 3549/10024 = 14.4 percent if the non-VRAM split follows the pool share, upper bound 24.8
    percent under uniform routing. So 7.14 TFLOP is a CEILING, and the true figure is probably 4-7 TFLOP.
    Only the per-layer L1 counts (section 1.3) settle it.
  - FLOPs per pair: W1 = 4096 rows * 768 K = 3.146 M MAC, W2 = 768 rows * 4096 K = 3.146 M MAC, so 6.29 M MAC =
    12.58 MFLOP per (expert, token) pair.
  - CPU work per chunk = 567,840 * 12.58 MFLOP = 7.14 TFLOP (ceiling); 4.1 TFLOP at the 14.4 percent bound.
  - Against the measured 25.97 s high-CPU wall that is 275 GFLOP/s (ceiling) or 160 GFLOP/s (lower bound).
Capacity test: Zen3 with two 256-bit FMA units at about 4.2 GHz is a nominal 134 GFLOP/s per core, so seven
threads is about 940 GFLOP/s peak. 275 is 29 percent of peak and 160 is 17 percent. Both are ordinary
efficiencies for a loop that converts int8 to fp32, applies a LUT, runs four fmadd per 32 weights and one scalar
tanh per output, and BOTH ARE WITHIN CAPACITY - which means the 25.97 s wall is fully consistent with doing only
real arithmetic and zero spin, and is also consistent with a mixture. This arithmetic therefore cannot settle the
spin question; it only bounds it. What it does settle is the shape of the answer: if the CPU is doing 160-275
GFLOP/s of useful work, then micro-optimisation and parking (2.1-2.5) can shave seconds, and only two levers can
remove the term - do the work on a GPU, or make fewer experts host-only. The measurement that resolves it is
perf stat IPC plus the per-layer L1 counts, not another estimate.
Why the GPU side of the same sum is worth checking first: total routed work per chunk is 2,293,760 pairs x
12.583 MFLOP = 28.86 TFLOP. The GPU takes the remainder: 28.86 - 7.14 = 21.7 TFLOP at the 24.8 percent CPU
ceiling, and 28.86 - 4.1 = 24.7 TFLOP at the 14.4 percent bound. (An earlier draft printed 21.8 and "16 to 21",
which was an arithmetic slip; the pair is 21.7 and 24.7.) At 40-ish percent card busy that implies the GPU kernels
run at a few percent of the pair's 27 TFLOP/s FP32 peak - i.e. GPU time is dominated by
waiting for the 20.16 GiB of streamed expert bytes, not by arithmetic. That asymmetry (CPU arithmetic-bound at 29 percent of its own peak, GPU read-bound at a few
percent of its own) is the single most useful fact in this document: the two resources fail in opposite
directions, and the CPU's 4-7 TFLOP is the cheapest thing on the box to move. Open question Q6 asks Oracle to
confirm the GPU-side efficiency from a measured kernel time, because this estimate rests on a busy percentage
from a 0.5 s sampler.

3.4 Promotion interaction
promote_thresh=3 (probe log line 4) and MAX_PROMO_BATCH=6 (X:431) mean a hot host-only expert is LRU-promoted and
then stops being a CPU miss. Any arena re-split changes which experts become candidates and when, so it changes
residency over time, not just a static split. Another reason to keep it separate and signed off.

============================================================================
4. OPT-IN GPU STAGING OF HOST-RESIDENT MISSES: THE EXACTNESS GATE
============================================================================

4.1 The machinery exists but is gated off on HIP by construction
use_pcie_cold (X:3188-3192 / XU:3307-3310) requires nc_tc_ok(g.sm_version), and nc_tc_ok (X:43-48) returns
false unconditionally under STRATA_USE_HIP. So on gfx906 no host-resident expert is ever staged; only truly
non-resident experts are, because they must run somewhere (the cold_pcie push at X:3241 / XU:3358-3360). The
staging buffers are allocated whenever --host-experts-gb is set (X:5565-5619 / XU:6109-6168), so the memory is
already paid for.
First concrete design statement: the DECISION to stage must be separated from cold_grp.use_tc. That means a new
per-layer or per-expert flag that routes a host-resident CPU bucket into plan.cold_pcie with use_tc=false, while
nc_tc_ok stays untouched. The cold path already supports use_tc=false (the cold loop head at X:3485-3488 and its
use_tc test at X:3566; nc_plan_mxfp4_grouped in
engine/include/strata/nemochonk/nc_grouped_tokens.hpp:20-34 caps non-TC at 8 tokens). Astra 2.1 item D states
the same constraint: never enable TC on HIP to accomplish this.

4.2 Is the CPU dot order emulatable on the GPU? Not as-is; here is the precise mismatch
CPU W1 per row (B:106-113) does, per 32-weight block b and in ascending b:
  blk_acc = mul(q0, x0); blk_acc = fma(q1, x1, blk_acc); blk_acc = fma(q2, x2, blk_acc);
  blk_acc = fma(q3, x3, blk_acc); total = fma(blk_acc, vs, total)
with vs = 0.5f * e8m0 (B:140), so the block scale is applied AFTER the four partial products; the row then
reduces with hsum256 (add(lo,hi) then two hadd, B:19-25), tree ((s0+s4)+(s1+s5)) + ((s2+s6)+(s3+s7)).
GPU W1 per row: the scale is folded into each weight first - sc_half = 0.5f * d_e8m0_to_f32 (K:4035), then
w0..w7 = dequant * sc_half (K:4063-4070 for the HIP branch) - then eight chained fmaf into acc[m]
(K:4081-4082), and the row sum is an 8-lane __shfl_xor_sync butterfly with offsets 4,2,1 (K:4090-4092).
THREE independent differences, not two:
  (i) scale before versus after the products - different float bits, not merely a different order;
  (ii) a shfl butterfly tree versus add+hadd - a different reduction tree;
  (iii) lane and block mapping. The CPU gives each accumulator lane positions j, j+8, j+16, j+24 of a block and
       walks blocks ascending (B:106-110). The GPU gives each of eight sub-lanes every eighth block, strided by
       8 (K:4033), and inside a block each sub-lane takes four 8-weight chunks (K:4036-4082). So the set of
       values that share one accumulator differs, which is a third source of bit differences independent of (i)
       and (ii).
At cnt>1 the CPU path (B:184-200) applies the scale first like the GPU, but still reduces with hsum256 per token,
while the GPU W2 reduces with a 32-lane butterfly (K:4177-4183) and atomicAdds into latent_accum (K:4181).
Therefore the CPU order IS emulatable - reproduce the mul+3fma+fma(blk,scale,total) sequence, the hadd tree,
AND the lane/block mapping - but it would be a new kernel whose only purpose is to match another kernel's
rounding, slower than the existing one, and the W2 atomicAdd order across blocks would still need control
(Astra 2.2 already notes a deterministic per-route partial buffer costs 8192*10*768*4 = 240 MiB per card).
Verdict: take the operator-sign-off route (a temp-0 rep baseline changes), not the emulation route. Oracle's
answer on Q1 confirms this reading.

4.3 What a staging arm should be if signed off
  arm A: today's baseline.
  arm B: host-resident CPU buckets of a layer go to plan.cold_pcie with use_tc=false, gated to chunks at or above
         cold_stage_min_t (default 512, X:587) and to buckets large enough to amortise 3.19 MiB. Cost model,
         per staged expert: one 3.19 MiB memcpy out of the arena (it is RAM-resident, so a memcpy not a pread:
         X:2448-2452 / XU:2492-2495), about 0.33 ms at 10 GB/s (3.19 MiB = 3.345 MB), plus one 3.19 MiB H2D at
         6.3 GB/s, 0.53 ms, so about 0.86 ms per expert of TRANSPORT. The CPU alternative for the same expert is
         160 pairs (derived) * 12.58 MFLOP = 2.01 GFLOP, which at the 275 GFLOP/s aggregate of 3.3 is 7.3 ms of
         chunk wall (12.6 ms at the 160 GFLOP/s lower bound).
         CORRECTED COST COMPARISON (revision 3): 0.86 ms of transport is NOT the whole cost of a staged expert,
         and "8.8x to 15x cheaper" (revisions 1 and 2, :4.3, Wave 2 and Top-5 finding 2) was a transport ratio,
         not a work ratio. The staged expert still has to be COMPUTED, on the GPU, for the same 2.01 GFLOP:
           staged: 0.86 ms of memcpy + H2D, PLUS 2.01 GFLOP of GPU arithmetic
           CPU:    2.01 GFLOP of CPU arithmetic in 7.3-12.6 ms, and no link at all
         So the honest per-expert statement is "0.86 ms + GPU_COMPUTE versus 7.3-12.6 ms", and the gain is set by
         the ratio of GPU to CPU arithmetic rate, not by the link. There is no 8.8x to 15x per expert, and this
         document withdraws it.
         WHAT THE WHOLE SET ACTUALLY BUYS, from the measured W2 numbers (w2_analysis:2.3 and 3.3 C1, and this
         document's own FLOP split at :438-439):
         cpu_join is MEASURED at 32.06 s/chunk at 16k S=0, not the 25.97 s modelled here (the model is 19 percent
         low). The chunk is 2,293,760 pairs x 12.583 MFLOP = 28.86 TFLOP in total, of which the pair's GPU side
         already carries 21.7-24.7 TFLOP (:438-439). Staging moves 3549 host-only experts x 2.01 GFLOP = 7.14
         TFLOP onto that same GPU side, which is +29 to +33 percent of the pair's existing chunk arithmetic, plus
         3549 x 3.19 MiB = 11.05 GiB of link, i.e. 1.9 s at 6.3 GB/s. Two cases:
           all of the added GPU work hides in the 28.8 s of both-cards-idle wall -> the subtraction gives
           -32 + ~2 = -30 s/chunk, but that is CAPPED at the 49.5 s union floor to -28.8 s/chunk (see below)
           none of it hides and the pair's GPU is the limit -> the 7.14 TFLOP is charged at the rate the pair is
           already running at: 21.7 TFLOP / 49.5 s of measured GPU union-busy = 0.44 TFLOP/s, so
           7.14 / 0.44 = 16.3 s, and net -32 + 16.3 + 1.9 = -13.8, i.e. -14 s/chunk. Feasibility check on that
           charge: union-busy becomes 49.5 + 16.3 = 65.8 s, still inside the 78.3 s chunk, so no end of this
           band needs more card time than the chunk contains. A strictly serialised reading of the same 65.8 s
           busy would put the wall there instead (-12.5 s), so -14 is the OPTIMISTIC edge of the no-hide case
           rather than its worst case.
         THE 49.5 s FLOOR, which caps the good end: the measured GPU union-busy is 49.5 s of the 78.3 s chunk,
         so no arm can take the wall below 49.5 s. -32 s would give 78.3 - 32 = 46.3 s, and -30 s gives 48.3 s -
         both UNDER the floor and therefore not attainable. The attainable good end is a 28.8 s cut, 78.3 - 28.8
         = 49.5 s, i.e. exactly the union floor. That is the cap this document uses, and it is the same 49.5 s
         that produces 165 tok/s (8192 / 49.5); the two ends are consistent only with the cap applied.
         So the defensible band is -14 to -28.8 s/chunk, i.e. 128-165 tok/s (1.22-1.58x), and a 16k A/B pair
         decides which end it lands on. The worst case is NOT a wash: -14 s is still a gain, and it is the end
         that assumes none of the added GPU work hides at all. A wash (0 s) needs something this model does not
         contain - H2D serialising against the work it feeds, or the card running below the 0.44 TFLOP/s it
         already achieves - which is exactly what the pair and the H2D counters are for. The gain must be
         measured as end-to-end wall.
  arm C: arm B plus the accepted-output diff: logits, ordered routed indices, greedy tokens, sha of a warm temp-0
         run, plus tools/nemochonk_quality_gate.py.
  kill condition: any nonzero greedy-token diff at temp 0 without an explicit operator waiver.
Record for every report: moving a host-resident expert from the CPU pool to any GPU kernel changes that
expert's accumulation order. It is not rounding-neutral unless the CPU order is emulated, so it requires
operator sign-off.

============================================================================
5. DECODE IMPACT: CPU MISS COST VERSUS PCIE, AND 8.66 TO 30 tok/s
============================================================================

5.1 Bytes per token at 120k
Measured basis: 28 MoE layers, top-10, expert blob 3.19 MiB
(journal/nemochonk_qwen38_decode_and_serving_transfer_20261229.md:168-169, which also records 892.5 MiB =
935.9 MB -> 140-151 ms at 6.2-6.7 GB/s).
  - all-miss routed bytes per token = 28 * 10 * 3.19 MiB = 892.5 MiB = 935.9 MB, so 140-151 ms per token =
    6.6-7.2 tok/s. (An earlier draft of this document quoted 133-144 ms and 7.0-7.5 tok/s; that treated MiB as
    MB and was optimistic by about 5 percent.)
  - measured hit 59.4 percent at 80k (probe log line 12). 892.5 * 0.406 = 362.4 MiB = 380.2 MB, which at
    6.2-6.7 GB/s is 56.7-61.3 ms (the earlier draft said 54-58 ms, same MiB/MB slip).
    Measured decode at 80k was 8.66 tok/s = 115 ms per token, so link service is about half the token and the
    rest is per-layer launch, router sync and join (derived).
  - routed bytes per token are flat with depth (KV is device-resident), so at 120k the byte budget is unchanged
    and only attention grows. Decode here is a byte budget, not a kernel-speed problem.
On the CPU pool at decode: T=1, so one (layer, expert) miss is 6.29 M MAC = 12.58 MFLOP for one token. 280 misses
per token (28 layers * 10) = 3.52 GFLOP per token, which matches the Qwen3.8 journal's 1.76 G params -> 3.5
GFLOP. At 100-130 GFLOP/s across seven CPUs that is 27-35 ms per token = 28-37 tok/s, in parallel with GPU
hits. The same bytes over the link are 140-151 ms per token = 6.6-7.2 tok/s. So the CPU path is 4.0-5.6x the
link at decode (140-151 / 27-35), which is the Qwen3.8 measured lesson applied here, slightly stronger than the
2.5-5x an earlier draft quoted.
Target check, stated exactly: 30 tok/s is 33.3 ms per token. At the pessimistic 35 ms pool time the pool alone
gives 28.6 tok/s, so 30 tok/s requires the pool at or below 33.3 ms AND full overlap with the GPU hit path -
not a margin, a requirement.

5.2 Why the measured decode was 8.66 and not 28-37
Two causes visible in the code, both testable with no new code:
  (i) promotion competes. The dispatch reason matters here and an earlier draft got the branch wrong: at T=1
      plan.use_grouped_gpu is false (X:2960), so the bucketing path that contains the use_pcie_cold decision is
      not even taken. The per-task path runs instead (X:3042-3061 / XU:3148-3166) and sends host-resident misses
      to the CPU pool with no use_pcie_cold test at all - which is the right outcome, but for a different reason
      than "the else branch of the bucketed path". So host-resident misses DO reach the pool at decode, and
      promote_thresh=3 still fires a promotion per hot host-only expert (X:3619, batch 1 at decode), each one a
      GGUF read when the expert is not resident or a memcpy plus a 3.19 MiB H2D when it is (X:3645-3663). A
      promotion moves work from the CPU path to VRAM - correct for steady-state TG, but it costs link bytes on
      the token that triggers it.
  (ii) the decode CPU kernel is not the shape an earlier draft named. cnt=1 W1/W2 go through
      nc_mxfp4_gemv_4rows_avx2_impl (B:119-160), not the single-row B:81-113 path; the 4-row kernel keeps the
      SAME block-scale-after-products order as B:106-110 but does four rows per pass, and it is the one that also
      needs the four scalar activations per pass (A:804-807). So decode is not "the slowest shape", it is the
      4-row shape with a per-row activation tail - which is exactly the 2.1 scope, and it means the 100-130
      GFLOP/s figure has to be measured on that kernel, not inferred.

5.3 What to measure for the 8.66 to 30 target
  D-a: STRATA_NC_STREAM_STATS=1 across a 200-token decode; cpu_join_ms per token gives the pool's exposed share.
  D-b: --promote 0 with the pool on, one A/B boot each. Removes promotion H2D from the critical path.
  D-c: --cpu-threads sweep at decode only (7 vs 5 vs 3). The Qwen3.8 kernel used a 3-worker pool for decode.
  D-d: hit share: every point is 8.93 MiB less to move per token; Qwen3.8's 0.85 ms per point on a 1.65 MiB blob
       scales to about 1.6 ms per point here.
Target arithmetic: 30 tok/s is 33.3 ms per token. If the pool serves all misses in 27-35 ms in PARALLEL with
GPU hits, 30 is reachable only when the GPU hit path is at or below 33 ms and the pool is overlapped, not joined.
The current join (X:3595 wait_groups_async, then a memcpy, then nc_add_f32 at X:3606-3609) is a hard
serialisation at the end of every layer. That is the decode twin of section 2.5 and the same fix applies.

============================================================================
6. RANKED IMPLEMENTATION WAVES
============================================================================

Wave 0 (no ENGINE change; it is NOT zero work - 0.2 needs the C5-C8 counters, so it carries the instrumentation
  patch): settle the measurement.
  0.1 One boot with STRATA_NC_STREAM_STATS=1, one 8k leg and one 120k leg; record cpu_join_ms, per-thread
      /proc/<pid>/task/<tid>/stat CPU seconds, and one perf stat -p sample (IPC is the discriminator: high IPC at
      high user time means the FLOP estimate in 3.3 is right and the wall is compute; low IPC means spin or
      stalls). Deliverable: the spin-versus-compute split.
  0.2 Same boot: --cpu-threads 7 / 6 / 5, which requires C5-C8 to exist first (see 1.2). An earlier revision
      listed this wave as "0 lines", which was wrong: 0.1 needs nothing, 0.2 needs the counters.
  Cost: the instrumentation patch plus three boots by the window plan's own leg budget (8k ~2.5 min, 16k ~4.5 min,
  120k 27 min, about 2 min per boot). This wave decides every later one.

Wave 0b (no boot, 5 minutes, do it before Wave 1): objdump the built nc_cpu_mxfp4.cpp.o and check whether the
  activation calls tanhf or the double tanh (item 2.4 d4). Oracle answers Q7: std::tanh on a float argument
  resolves to tanhf, there is no double overload in this toolchain - so the check is a cheap confirmation, and
  the divergence it was meant to catch does not exist.

Wave 1 (section 2 items c, a, d, f, e - (b) is withdrawn; 148 lines in A+B: 40 (c) + 40 (a) + 18 (d) +
  10 (f) + 40 (e), plus the counters):
  1.1 (c) cnt=8 specialized kernel, 40 lines.
  1.2 (a) activation fused into the 4-row kernel, 40 lines. Decode-weighted; in prefill it only helps tails.
  1.3 (d) tanh inv_clamp gate (3 lines), then the saturation early-out with its pinned boundary test (15 lines).
  1.4 (f) MADV_HUGEPAGE, contiguous arena fill, W2 prefetch, 10 lines.
  1.5 (e) hybrid join and earlier parking, 40 lines, C5/C6 before and after - last in the wave because it is the
      one arm whose gain is unknown until the counters exist.
  Measure: 8k leg twice (about 5 min at the window plan's ~2.5 min per leg, not the ~18 min an earlier revision
  assumed), 16k (4.5 min), then 120k (27 min); A1 stats every leg. Bit check: warm temp-0 greedy sha against
  control. IMPORTANT correction on that check: at 7 threads the cross-thread last-bit order already depends on
  which tile went to which tid (A:886-897), so a 7-thread sha may legitimately differ from control and prove
  nothing. The exactness arm is --cpu-threads 1, where tile assignment is deterministic and an EQUAL sha is
  required. A 7-thread diff is a signal to investigate, not automatically a defect.

Wave 2 (guarded, needs operator sign-off; Oracle confirms Q1 that this and Wave 3 change rounding and cannot be
  waved through on speed alone): GPU staging of host-resident misses (section 4) with use_tc=false; promotion
  as a separate arm. Measure an 8k/16k pair for CPU-phase removal, then the full quality gate. Shape, stated
  exactly: host-only experts are 3549 of the 5189 arena-resident experts (68.4 percent of the ARENA, which is a
  different quantity from a share of the pairs and is what an earlier revision misquoted). Of the pairs on
  card2, the CPU's share is 567,840 / 1,146,880 = 49.5 percent at the uniform ceiling and 28.8 percent at the
  14.4 percent bound, so staging removes about 29-50 percent of card2's pairs, not 68 percent. The 0.86 ms of
  memcpy plus H2D is NOT a work comparison against the pool: a staged expert still costs its 2.01 GFLOP of GPU
  arithmetic, so the earlier "8.8x to 15x cheaper per expert" is withdrawn (4.3). Against the MEASURED 32.06
  s/chunk cpu_join, the whole set adds 7.14 TFLOP (+29 to +33 percent of the card's existing chunk arithmetic)
  and 1.9 s of link, for a net -14 to -28.8 s/chunk = 128-165 tok/s (w2_analysis:2.3, 3.3 C1; the good end is
  the 49.5 s GPU union-busy floor, not the -30 the earlier arithmetic printed). The risks are exactness and H2D
  serialisation, not FLOP capacity - plus the open question of whether the added GPU work hides at all.

Wave 3 (guarded, needs sign-off): arena re-spread (section 3), only after Wave 0 proves which stage is exposed,
  and only with the per-layer L1-L4 counters, because the measured 39.68/36.43 s split says the current split is
  already nearly elapsed-balanced.

Open questions, with Oracle's answers now recorded
  Q1 Does the operator accept any changed output (GPU staging, arena re-spread) as a signed-off regime change,
     or is exactness absolute? Sections 3 and 4 hinge on this single answer.
     ANSWERED: both change rounding and both require operator sign-off. Neither may be justified on speed alone.
  Q2 May the pool's spin policy change alone (Wave 1.5, the old 1.1)? It is output-neutral by construction but it
     changes the CPU time profile against which every existing gate was measured.
     NOT ANSWERED by Oracle (the numbering in the review refers to the old 1.1 = item (b), not to parking).
  Q3 Is a per-thread /proc read acceptable as always-on instrumentation, or must everything stay behind
     STRATA_NC_STREAM_STATS?
     ANSWERED: everything stays behind STRATA_NC_STREAM_STATS=2.
  Q4 What tolerance counts as a CPU win: a paired 8k A/B inside one boot, or a 120k confirmation? Astra 3.1 is
     explicit that 25.97 s is a sampler association, not a measured join timer.
  Q5 Does Wave 2 need the 240 MiB per card deterministic W2 partial buffer (Astra 2.2) for temp-0 reproducibility,
     or is the existing atomicAdd accumulation accepted as-is?
  Q6 3.3 bounds the CPU term at 4-7 TFLOP per chunk (160-275 GFLOP/s, 17-29 percent of AVX2 peak) but cannot
     prove how much of the 25.97 s window is spin, and it reads the GPU as read-bound from a busy-percentage
     sampler. Must a measured per-kernel time on the resident grouped W1/W2 and a perf IPC sample confirm both
     before Wave 2 is scoped, or is the bound enough to rank GPU staging first?
  Q7 Section 2.4 item d4: does std::tanh here resolve to tanhf or to the double overload?
     ANSWERED: it resolves to tanhf. There is no double overload in play, so the suspected pre-existing
     divergence does not exist. Item d4 is downgraded from a risk to a one-line confirmation.

Review status: revision 1 was NOT APPROVED with 14 defects (6 blocking). This revision answers all 14 at the site
of each, and revision 3 adds one wording fix from the W2 review: the "8.8x to 15x cheaper per expert" transport
ratio is withdrawn in 4.3, Wave 2 and Top-5 finding 2, and replaced by the measured end-to-end band
(-14 to -28.8 s/chunk = 128-165 tok/s, capped by the measured 49.5 s union-busy;
nemochonk_w2_analysis_and_next_wave_plan_20261229.md:2.3, 3.3 C1).
What follows are revision 2's answers: (1) item (b) withdrawn in 2.2, (2) item (a) re-scoped to decode in 2.1,
(3) hsum tree corrected in 2.0, (4) GPU activation rounding stated precisely in 2.0, (5) proportional split
recomputed in 3.2, (6) GPU FLOP bounds corrected in 3.3, (7) lane/block mapping added to 4.2,
(8) CPU topology and pool-owner corrected in 2.7, (9) MiB/MB link arithmetic corrected in 5.1,
(10) T=1 dispatch path corrected in 5.2, (11) instrumentation cost
re-stated in 1.2, (12) the 68 percent claim reworded in Wave 2, (13) citations re-derived throughout,
(14) fractions, leg times, line totals and the exactness arm corrected in 2.4, 2.9 and Wave 1.

============================================================================
7. TOP 5 FINDINGS
============================================================================
1. THE SPIN-VERSUS-WORK QUESTION CANNOT BE ANSWERED BY ARITHMETIC, AND THAT IS THE FINDING THAT REORDERS THE PLAN.
   3549 host-only experts x 160 pairs x 12.58 MFLOP = 7.14 TFLOP per chunk at the uniform ceiling and about 4.1
   TFLOP at the skew-adjusted lower bound. Over the measured 25.97 s wall that is 160 to 275 GFLOP/s, i.e. 17 to
   29 percent of the AVX2 peak of seven Zen3 threads - and both figures are inside capacity, so the window fits
   zero spin or a spin-heavy mix equally well. The one thing this proves is that the CPU term is 4-7 TFLOP of work
   that exists only because those experts have nowhere but the CPU to run, so micro-optimisation and parking
   (2.1-2.5) can shave seconds but only two levers remove the term: a GPU for the work, or fewer host-only
   experts. The pool IS a hard spin pool (A:726-755, join A:1075-1077), but its size must be measured with C5/C6
   and perf IPC before anyone promises a number. In the same chunk the GPU services 21.7-24.7 TFLOP and is
   read-bound at a few percent of peak, not arithmetic-bound. The two resources fail in opposite directions.
2. The CPU's exact reduction is block-scale-after-four-partials then add+hadd (B:106-113, B:19-25). The GPU does
   scale-into-each-weight (fold K:4081-4082) then an 8-lane shfl butterfly (K:4090-4092). GPU staging of host
   misses is therefore NOT rounding-neutral and cannot be made so by a flag: it is either an emulation kernel (slower than
   the existing GPU kernel) or an operator-signed-off change. That is the only lever with the arithmetic to
   remove the whole CPU term - measured at 32.06 s/chunk, not the 25.97 s modelled here - and the honest return
   is net -14 to -28.8 s/chunk = 128-165 tok/s, because the staged experts still cost 7.14 TFLOP of GPU
   arithmetic (+29 to +33 percent of the pair's existing chunk work) plus 1.9 s of link (4.3, w2_analysis:2.3),
   and the good end is capped by the measured 49.5 s union-busy of the 78.3 s chunk. The older
   "8.8x to 15x cheaper" is a transport-only ratio and is withdrawn. That combination - a large but conditional
   gain and a rounding change - is exactly why it cannot be waved through on speed grounds.
3. THE SCALAR TANH IS BIGGER THAN IT LOOKS AND WAS MISSED BY EVERY EXISTING COUNTER. Each (expert, token) pair
   activates I = 4096 values (A:804-810, A:826, A:841), so the chunk does 2.33e9 tanh calls at the routing
   ceiling. At 30-50 cycles each over seven threads that is 2.4-4.0 s of the 25.97 s CPU window (1.4-2.3 s at the
   lower bound), and no existing counter sees any of it. Two free wins: confirm the symbol resolves to tanhf not the
   double overload (2.4 d4), and add a proven-saturation early-out at 256.0f (2.4 d2, bit-exact with a pinned
   boundary test).
4. The arena is front-loaded, but the measured stage split is nearly balanced in time (39.68 vs 36.43 s per
   period, Astra 3.2) despite 18.1/42.7 GPU busy. Re-spreading is not the obvious win it looks like, and it
   changes CPU-versus-GPU expert assignment, promotion eligibility and rounding. Guarded wave, not Wave 1.
   Decode is the same fact from the other side: the pool's 4.0-5.6x advantage over the PCIe link there is the same
   latency-hiding property, not extra throughput.
5. The safe bit-exact half is SMALLER THAN IT LOOKED, and one item is withdrawn. Expert-run work units
   (the old item b) are gone: grouping is already expert-major, the work index already splits different ROW
   TILES across workers, and a W1 expert is about 1.5 MiB so three or four already sit in the 16 MiB L3 (2.2).
   What remains that touches prefill is a cnt=8 specialized AVX2 row kernel (B:162-200, 5-15 percent of the
   multi-token path), W2 prefetch and arena huge pages (f), the tanh saturation early-out (d), and the join
   parking (e, bounded but unmeasured). Together that is 1-3 s of the 25.97 s CPU wall, i.e. a few percent of
   prefill - not the 5-10 s an earlier revision claimed. Every one of them preserves the per-lane FMA order and
   the ((s0+s4)+(s1+s5))+((s2+s6)+(s3+s7)) hsum tree. The honest conclusion: prefill speed has to come from
   moving work off the CPU (section 4), not from tuning it.

============================================================================
8. PROVENANCE AND LIMITS
============================================================================
Read: engine/src/nemochonk/nc_cpu_mxfp4.cpp (1125 lines), nc_cpu_mxfp4_avx2.cpp (500), nc_cpu_mxfp4.hpp (166),
engine/include/strata/nemochonk/nc_host_expert_budget.hpp (349), nc_grouped_tokens.hpp, nc_kernels.cu (MXFP4
grouped and batched kernels, 3900-4200 and 4450-4600), nc_engine.cu at 88f0c03a30 and as committed in
8c93e80d98, nc_engine.hpp, nc_config.hpp, nc_gguf.hpp (convert_mxfp4_blk_to_ocp), CMakeLists.txt,
journal/nemochonk_gfx906_prefill_kernel_strategy_
astra_20261229.md sections 2.1, 2.2, 3, 3.3, 4, journal/nemochonk_stream_stats_instrumentation_20261229.md,
journal/nemochonk_qwen38_decode_and_serving_transfer_20261229.md sections 1, 2, 5.1, 8, 9, 10,
journal/nemochonk_prefill_bundled_window_plan_20261229.md sections 4.4 and 5.1, run/nemochonk-probe-8010.log.
Machine facts used: nproc 16, Ryzen 9 5900HX, 8 cores/16 threads, thread_siblings 0-1/2-3/4-5/6-7 (read from
/sys/devices/system/cpu/cpuN/topology/thread_siblings_list), L3 16 MiB, THP=always, perf 7.0.14,
perf_event_paranoid=2, 62 GiB RAM, 95 GiB swap.
CMake flags, corrected: engine/src/nemochonk/CMakeLists.txt has the AVX2 TU at -O3 -mavx2 -mfma -mf16c
(:181), nc_sk_dispatch.cpp and sk_codecs_base.cpp at :182-183, sk_codecs_avx2.cpp at :184-185 with
-ffp-contract=off, and the HIP TU at :197-:200 with -ffp-contract=fast -fgpu-flush-denormals-to-zero plus
-freciprocal-math and -fno-math-errno. nc_cpu_mxfp4.cpp itself carries no explicit -mno-avx (an earlier revision
said it did); it is simply compiled without the AVX2 flags.

Not done: no engine edit, no build, no boot, no GPU run, no measurement, no prod 8009 call, no staging or commit,
no contact with the lane that owns the super-chunk edits in nc_engine.cu/hpp/main.cpp (now committed as
8c93e80d98, reachable at HEAD 5d267d616c).
Limits: every performance number in sections 2, 3 and 4 is arithmetic on quoted measurements, not a measurement.
Several of them changed in this revision and the old values are named wherever they were wrong, so a reader can
trace the correction. The single largest correction is that item (b) is withdrawn, which cuts the safe CPU path
from 5-10 s to 1-3 s of the 25.97 s wall.
The 275 GFLOP/s aggregate and the 7.3 ms per expert figures depend on the 3549-expert, 160-pairs and 12.58 MFLOP
inputs and on the 25.97 s wall; the 29 percent-of-peak reading also depends on a 4.2 GHz clock assumption.
The 160 pairs per expert is derived from 8192 rows times top-10 over 512 experts and must be replaced by the L1
histogram when a layer's routing is skewed, which it certainly is. Section 4's staging gain is NOT the
transport ratio revisions 1 and 2 quoted. It is the end-to-end band -14 to -28.8 s/chunk = 128-165 tok/s, taken
from the measured 32.06 s/chunk cpu_join in W2, not from this document's 25.97 s model
(nemochonk_w2_analysis_and_next_wave_plan_20261229.md:2.3, 3.3 C1). The good end is capped by the measured
49.5 s GPU union-busy, which is why it is not the -30 the uncapped subtraction suggests; that end assumes the
added 7.14 TFLOP hides in the both-cards-idle wall. The other end assumes it does not hide at all, and
serialisation of H2D against the work it joins would push past it toward a wash. Astra 2.1 item D is right that
this needs the exactness gate before any speed claim.
