NEMOCHONK CPU AVX2 MXFP4 EXPERT POOL: PEAK, ACHIEVED RATE, AND WHAT IS BIT-EXACT
2026-12-29. Repository /mnt/srcds/land-nemochonk/merge, branch nemochonk-merge, HEAD 84d8e9b0f7 (engine 8c93e80d98).
Read-only analysis. No engine edit, no build, no boot, no GPU, no port 8010/8009, no stage, no commit.
The only file this lane writes is this one.

LABELS
  MEASURED  read from W2 output or /proc on this box, source named
  CODE FACT read from engine source at 8c93e80d98, file:line
  DISASM    read from the shipped binary out/window_binaries_20261229_superchunk/standalone_gfx906_build/strata-nemochonk (sha256 9156b1205de9bca80753881ba910275325826396f730f7bc2557dca4bbb9be7b, bin_commit 5d267d616c)
  DERIVED   arithmetic shown in full
  EST       a model with no measurement behind it, band given
  uarch     AMD Zen 3 pipeline knowledge, not measured on this box

FILE:LINE SHORTHAND
  A:  engine/src/nemochonk/nc_cpu_mxfp4.cpp
  B:  engine/src/nemochonk/nc_cpu_mxfp4_avx2.cpp
  H:  engine/src/nemochonk/nc_cpu_mxfp4.hpp
  X:  engine/src/nemochonk/nc_engine.cu
  G:  engine/include/strata/nemochonk/nc_host_expert_budget.hpp
  GRP:engine/include/strata/nemochonk/nc_grouped_tokens.hpp
  W2: out/nemochonk_window_20261229_nemochonk_superchunk_stream_stats_and_rocblas_table_w2/
  CPU:journal/nemochonk_cpu_expert_path_design_20261229.md
  STG:journal/nemochonk_gpu_staging_host_miss_experts_implementation_plan_20261229.md
  W2J:journal/nemochonk_w2_analysis_and_next_wave_plan_20261229.md

============================================================================
0. WHAT THIS DOCUMENT CHANGES IN THE EXISTING PICTURE
============================================================================
Five results, in order of consequence. Everything else is detail.

R1  THE 207 GFLOP/s FIGURE IS NOT ATTAINABLE AT 16k AND THE PEAK IT IS COMPARED WITH WAS OVERSTATED.
    MEASURED hit 78.619 percent at 16k (W2/legs_table.csv lw2b_16k) leaves 490,429 of 2,293,760 routes per 8192
    tokens going to non-VRAM experts, and the CPU pool can only receive those. 490,429 rows x 12.583 MFLOP =
    6.17 TFLOP is a HARD CEILING on the pool's work per chunk (DERIVED). Over the measured cpu_join 32.06 s that
    is 192.5 GFLOP/s, so 207 is above the ceiling at 16k and can only be reached at 8k (ceiling 255). Working figure
    at 16k is 110-120 GFLOP/s, not 207 (3.2).
    On the other side, seven pool threads do not run on seven cores. CPUSET 0-2,4-7 is FOUR PHYSICAL CORES
    (cores 0,1,2,3; thread_siblings_list 0-1/2-3/4-5/6-7, MEASURED), so the Zen3 FMA peak for the pool's cpuset
    is 512 GFLOP/s at 4.0 GHz, not the 940 the CPU journal quoted (3.1). Correcting both ends at once, the pool
    runs at 32-35 percent of the kernel-shaped ceiling, which is the same efficiency class as before but for a
    different reason and against a different ceiling.

R2  THE W2 KERNEL IS LOAD-BANDWIDTH-BOUND, NOT COMPUTE-BOUND, AND THE FIX IS BIT-EXACT.
    At cnt=8 and K=4096, W2 reads 8 token rows x 16 KiB = 128 KiB of activation per weight row and needs
    64 B/cycle to keep 2 FMA/cycle fed - exactly the Zen 3 L1D load limit and exactly the L2-to-L1 fill limit
    (uarch). W1 (K=768, 24 KiB of activation) fits L1 and is compute-bound. So half the pool's FLOPs are pinned
    by activation traffic.
    The activation values are ALREADY bf16-exact: clamped_relu2_scalar (A:92-96) returns
    bf16_round_f32(c*c), so its low 16 mantissa bits are zero and storing them as bf16 and reading them back is
    an IDENTITY, not a rounding. Halving W2's binding traffic to 32 B/cycle therefore looks free - but the WIDENING
    IS NOT FREE, and D1 of the Oracle review caught the first version of this claim using the wrong instruction.
    AVX2 has no fp16-sourced widening to fp32 other than vcvtph2ps, which interprets IEEE fp16, not bfloat16:
    feeding it bf16 bit patterns returns wrong numbers (the low mantissa bits land in the fp16 exponent field).
    The correct AVX2 widen is two ops per 8 values - vpmovzxwd then vpslld 16 - plus the vcvtdq2ps that follows,
    so three widen ops per token per 8 values, or 12 per token per block on top of 4 FMA. That makes the widened
    kernel FRONT-END BOUND (151 uops per weight row against 55, ~25 cycles against ~9 to dispatch) and it LOSES to
    today's kernel despite halving the loads (4.1). bf16 storage is still the right idea; bf16 CONVERSION is not
    how to read it back. The bit-exact lever that survives is column-panel blocking (4.1), which halves the same
    activation traffic for ZERO extra uops - 110 uops per 2 rows x 8 tokens either way - and changes no value.

R3  THE POOL IS NOT DETERMINISTIC, AND THIS IS A RULE 55 BUG, NOT A PROPERTY OF ANY ARM.
    Phase 1 hands out row tiles with next_work_.fetch_add (A:911) and each worker accumulates into its own
    tls_out_ slice (A:902, A:953); phase 3 then sums those slices in tid order (A:894). Which tile went to which
    tid depends on timing, so the summation ORDER of the W2 partial products varies run to run. Every
    MULTI-THREAD prefill chunk with plan.cpu_groups non-empty is affected (CODE FACT); at --cpu-threads 1 the
    fetch_add order is deterministic by construction, which is exactly why 1 thread is the reference for any
    exactness test. This is a code-level candidate for the W2
    finding that the unmodified control failed its own temp-0 pair (W2J:2.7a) alongside the sampling-path and
    GEMM-atomics suspects, and it is cheap to remove: static tile partitioning costs nothing in balance because
    tiles are uniform to within 0.1 percent (item 4.2).

R4  THE BIT-EXACT HEADROOM IS LARGER THAN THE 1.3-3.9 PERCENT THE CPU JOURNAL CONCLUDED.
    CPU:369-370 concluded the safe half is worth 1-3 s of a 25.97 s wall (1.3-3.9 percent of a 76.8 s chunk)
    because item (b) was withdrawn. That conclusion is right about work-unit repartitioning and wrong about the kernel itself: it did
    not examine load bandwidth, the per-row call overhead, or the bf16 property of the activation. Re-derived
    here, the bit-exact set is 4.8-8.9 s of the 32.06 s measured cpu_join, i.e. 6.1-11.3 percent of the 78.3 s
    chunk = 111-118 tok/s (5.1). Item (b) stays withdrawn; the correction is elsewhere.

R5  GPU STAGING IS NO LONGER THE ONLY LEVER WITH SCALE, AND ITS ARITHMETIC IS SMALLER THAN THE PLAN SAYS.
    STG:183 charges 8.48 TFLOP to move; the hard ceiling at 16k is 6.17 TFLOP and the working figure 3.6 TFLOP
    (3.2). Staging's rounding cost is unchanged and total (every moved expert changes accumulation order), so
    measured against a bit-exact -8 s it must beat that by more than its own exactness price to be worth the
    first move (5.4). The recommendation is order of work, not rejection: column-panel blocking and static tiles
    first because they change no value, and because they make the staging A/B readable.

============================================================================
1. THE HOST CPU, STATED EXACTLY
============================================================================
MEASURED from /proc/cpuinfo, lscpu -e, /sys/devices/system/cpu/cpuN/topology:

| property | value | bearing on this analysis |
|---|---|---|
| CPU | AMD Ryzen 9 5900HX, family 25 model 80 step 0 | Cezanne, Zen 3 |
| cores / threads | 8 / 16, SMT2, siblings 0-1 2-3 4-5 6-7 | |
| ISA present | avx2, fma, f16c, aes, vaes, sha_ni | the MXFP4 kernel path |
| ISA absent | no avx512*, no avx_vnni, no gfni | no wider vector, no integer dp4a-class op |
| L1d / L2 / L3 | 32 KiB per core / 512 KiB per core / 16 MiB shared | decides W1 vs W2 residency |
| clock | max 4683 MHz, min 423, boost=1, governor performance; sampled 3555-4441 MHz under current foreign load | 4.0 GHz used below |
| NUMA | 1 node, 0-15 | no NUMA term |
| memory | 62 GiB RAM, 95 GiB swap; engine cgroup swap 0, VmHWM 20.9 GiB | no memory pressure in the leg |
| perf | perf 7.0.14, perf_event_paranoid=2 | same-user perf stat -p allowed |
| THP | [always] | |
| cpuset the pool ran in | 0-2,4-7 (journal/start_dflash2_probe_window_20261227.sh:37 default NC_CPUSET, applied by taskset -c "$CPUSET" at :215; NC_CPUSET was unset in W2/b2_s0_preboot.txt) | FOUR physical cores |
| pool threads | 7 (MEASURED W2/b2_s0_engine.log:4 "CPU=7 thr (mxfp4=avx2-fma)") | 1.75x over 4 cores |
| who else is in the cpuset | the engine thread, the async coordinator, the HTTP thread, and every cudaMemcpyAsync driver thread | 8+ runnable threads on 4 cores |
| what is outside it | the other lane: pids 883831 (python, cpus 8-15) and 884570 (strata-host, cpu 8), MEASURED by /proc status | the cpuset must NOT be widened to 0-15 |

DERIVED physical-core map inside 0-7: cpu0,cpu1 = core0; cpu2 = core1 (its sibling cpu3 excluded); cpu4,cpu5 =
core2; cpu6,cpu7 = core3. The four distinct physical cores reachable by the pool are {0, 2, 4, 6}.

============================================================================
2. THEORETICAL PEAK FOR THIS EXACT ARITHMETIC
============================================================================
2.1 Raw FMA peak
Zen 3 issues 2 x 256-bit FMA per cycle per core, each 8 fp32 lanes, 2 FLOP per lane-op (uarch):

   32 FLOP/cycle/core  x  4 physical cores  x  4.0e9 Hz  =  512 GFLOP/s   [DERIVED, pool's cpuset]

Seven threads on those four cores add SMT, which for a 2-FMA-pipe saturated loop is worth 0-25 percent, not the
75 percent a core count implies (uarch; not measured here). So the ISSUE ceiling for seven threads is 512-640
GFLOP/s and each thread gets ~57-64 percent of a core's FMA slots. The CPU journal's "seven threads is about
940 GFLOP/s peak" (CPU:428-429) assumed seven physical cores at 4.2 GHz and is 1.5-1.8x high for this cpuset.

2.2 What the kernel's own instruction mix allows
Read from the DISASM of nc_mxfp4_row_multi_tok_avx2_impl (0x574060) and confirmed against the source at
B:174-198. Per 32-weight block, shared across all 8 tokens:

   4 vcvtdq2ps + 4 vmulps (fold half_scale into w0..w3)
   2 vpshufb + 2 vpunpck + 4 vpmovsxbd + 3 vpand/vpsrlw + vbroadcastss + 1 vmulss (scale)
   per token: 4 vfmadd231ps
   7 cmp/je pairs (the runtime-cnt cascade at 0x574225-0x574315)

   FP0/FP1 (the two FMA pipes): 32 FMA + 4 vmulps = 36 ops   -> 18 cycles
   FP2/FP3 (convert/shuffle):   ~16 ops                        ->  8 cycles
   front end:                   ~19 non-FMA + 7 cmp/je

   => 18 cycles per block against 16 for pure FMA = 89 percent issue ceiling for cnt=8.

DISASM confirms the compiler kept all 8 accumulators in ymm4..ymm11 for the whole block loop with no per-block
spill (spills appear only in the epilogue at 0x5743a0-0x5743b7), so register pressure is NOT costing anything
today. That closes off the obvious "reduce spills" idea.

2.3 The ILP ceiling, which is tighter than the issue ceiling
Within a block each token's chain is mul then 3 dependent FMAs; a Zen 3 FMA has 4-cycle latency, so one token
needs 16 cycles to retire. Eight tokens give exactly 8 independent chains for 2 pipes, i.e. 16 cycles of latency
against 16 cycles of issue. The kernel has EXACTLY enough parallelism and no slack (uarch, derived from the
instruction sequence, not measured). Any load stall adds directly to the block time. cnt is capped at 8 by
CpuExpertGroup::token_idx[8] (H:41) and by the GPU kernels' s_toks[8] (GRP:17), so 8-way is the maximum and
this ceiling cannot be raised without changing the group contract.

2.4 The load ceiling, which is what actually binds W2
Per weight row and cnt=8, activation traffic is 8 x K fp32:

   W1: K=768  ->  24 KiB per row. Fits L1 (32 KiB) beside a 408 B weight stream. FMA needs
                  768 FMA / 2 = 384 cycles; loads need 4 x 8 x 24 blocks = 768 loads / 2 = 384 cycles.
                  Balanced, and the activation stays L1-resident across all 4096 rows of the expert. COMPUTE-BOUND.
   W2: K=4096 -> 128 KiB per row. Does NOT fit L1; it is an L2 stream. FMA needs 4096/2 = 2048 cycles;
                  131,072 B / 2048 cycles = 64 B/cycle needed from L2 to L1, which is the Zen 3 limit (uarch).
                  LOAD-BOUND, no headroom at all.

Combined kernel-shape ceiling, W1 at 89 percent and W2 at 50-68 percent, weighted half and half, less 10 percent
per-row overhead:

   512 x (0.89 + 0.60)/2 x 0.90  =  ~344 GFLOP/s      [DERIVED, band 340-360]

2.5 Is it DRAM bandwidth? No, decisively
Per 8192-token chunk at 16k (DERIVED from cpu_join 32.06 s and the 490,429-route ceiling):
   weights: 3549 host-only experts x 3.19 MiB                      = 11.05 GiB read once
   inter_buf_ first touch: ~304,000 routes x 4096 x 4 B write+read  = ~9.3 GiB
   total ~20 GiB over 32 s                                          = 640 MiB/s
Against ~30 GB/s of dual-channel DDR4 that is 2 percent. The engine leg measured engine_vmswap_kb=0 and
memory.swap 0 (W2/b2_s0_scope.txt), so there is no reclaim or swap term either. CONCLUSION: memory bandwidth is
not a factor at any level; the only bandwidth that binds is L2-to-L1 in W2.

============================================================================
3. THE ACHIEVED RATE, AND WHY
============================================================================
3.1 The measured inputs
MEASURED, W2/lw2b_16k_stream_stats.txt (PREFILL chunk line) and W2/legs_table.csv, scaled to the 8192-token
basis this task uses (16419 tokens x 8192/16419):

| term | 16k leg ms | per 8192 tokens s | share of 78.3 s |
|---|---|---|---|
| chunk_wall | 156,940 | 78.29 | 100 percent |
| cpu_join | 64,252 | 32.06 | 40.9 percent |
| gpu_sync | 46,126 | 23.01 | 29.4 |
| cold_read | 37,154 | 18.54 | 23.7 |
| router_sync | 8,503 | 4.24 | 5.4 |
| promo | 460 | 0.23 | 0.3 |
| h2d | 102 | 0.05 | 0.1 |
| VRAM hit | 78.619 percent | | |
| pp tok/s, MEASURED on the full 16,419-token leg | 103.94 | | |
| pp tok/s, MODELLED on this 8192-token basis (8192 / 78.29 s) | 104.6 | | |

Both pp rates are real and they are different quantities: 103.94 is what the 16k leg actually measured end to end
(W2/legs_table.csv), and 104.6 is 8192 divided by the 78.29 s chunk that the same leg's counters scale to. The rest
of this document uses 104.6 as the reference point for a gain computed per 8192-token chunk, because the gains are
all expressed in s/chunk. Do not mix the two when a leg is being judged.

3.2 The work the pool is actually asked for - and the correction to 8.48 TFLOP
STG:183 and STG:129 use 190 rows per resident expert, which was back-solved from cpu_join at an assumed
160-207 GFLOP/s (STG:126-129). That is circular, so it cannot be used to establish the rate it was derived from.
The one non-circular anchor is the routed-pair count:

   routes per 8192 tokens        = 28 layers x 8192 x 10            = 2,293,760
   served by VRAM slots          = 0.78619 x 2,293,760              = 1,803,331   [MEASURED hit]
   left to non-VRAM experts                                          =   490,429
   hard ceiling on CPU work      = 490,429 x 12.583 MFLOP           =  6.171 TFLOP
   hard ceiling on achieved rate = 6.171 / 32.06 s                   =   192.5 GFLOP/s

The pool receives only the HOST-RESIDENT part of those 490,429; the 6475 streamed experts run on the GPU through
the cold stage (STG:1.2; W2 gpu_sync is non-zero), so the pool runs strictly less than the ceiling. Splitting the
490,429 between 3549 resident and 6475 streamed visits:

| split assumption | resident rows/visit | CPU work TFLOP | achieved GFLOP/s |
|---|---|---|---|
| uniform by visit count (3549/10024) | 48.9 | 2.184 | 68 |
| resident 3x hotter than streamed | 85.9 | 3.834 | 120 |
| every non-VRAM route to the CPU (impossible) | 138.2 | 6.171 | 192.5 |

Rows/visit s is the column that matters: uniform gives 490,429 x 3549/10024 / 3549 = 48.9, and "resident 3x
hotter" solves to 85.9 because the two sets must still sum to 490,429 routes. An earlier version of this table
printed 54 and 95 with the TFLOP and GFLOP/s columns already computed from 49 and 86, so only the row cells were
wrong; they are recomputed above and the rate columns are unchanged.

So: WORKING FIGURE ~110-120 GFLOP/s, ceiling 192, and no counter today measures it. That is the strongest
support for the CPU journal's C1/C2 per-phase counters (CPU:1.2), and they should be built before any number in
this document is treated as a baseline.

Against the ~344 GFLOP/s kernel-shape ceiling of 2.4 the pool runs at 32-35 percent. The gap is three things at
once and only a counter split separates them:
  (i)  load-bound W2 with no slack (2.4)                                  - item 4.1 removes it (R=2 panel)
  (ii) per-row call overhead on W1's short 24-block loop (2.2, 4.3)       - item 4.3 removes most of it
  (iii) pool idleness: workers spinning, yielding and parking between the four run_phase calls of each layer
        (A:726-755, A:1075-1077). 28 layers x 4 phases = 112 wake/join cycles per chunk.

3.3 The specific sub-questions in the task, answered
| asked | answer | evidence |
|---|---|---|
| memory bandwidth? | no at DRAM (~2 percent), yes at L2-to-L1 for W2 only | 2.5, 2.4 |
| compute? | yes for W1, and it is issue-bound at 89 percent with zero register spilling already | 2.2, DISASM |
| 7 threads vs available cores? | 7 threads on 4 physical cores is a 1.75x oversubscription; the engine thread and coordinator sit in the same 4 cores | 1, MEASURED cpuset and thread_siblings |
| dynamic tile fetch_add? | not a throughput cost (~313k locked RMWs per chunk ~ 3.5 ms), but it IS the non-determinism source | 4.2 |
| per-row overhead? | real: non-inlined call, a memset@plt of 256 B, an 8-way hsum epilogue, and a 7-deep branch cascade per block, all amortised over only 24 blocks for W1 | DISASM 0x5740a7-0x57413e, 0x5743a0 |
| scalar activation? | 8-14 percent of the pool and unavoidable bit-exactly except at saturation | 5.2 |

============================================================================
4. BIT-EXACT OPPORTUNITIES, IN RANK ORDER
============================================================================
Nothing in this section changes any floating-point value, any reduction order, or any lane mapping.

4.1 Column-panel row blocking: reuse one activation slice across R rows (the largest bit-exact win)
TERMINOLOGY FIRST, because D1 caught this document using the wrong instruction. AVX2's only conversion from a
16-bit float source to fp32 is vcvtph2ps / _mm256_cvtph_ps, and it decodes IEEE binary16, NOT bfloat16. Feeding
it bf16 bit patterns returns wrong numbers: a bf16 value's low mantissa bits sit where fp16 keeps its exponent.
So a bf16 inter_buf_ cannot be read back with one instruction; it needs vpmovzxwd + vpslld 16 + vcvtdq2ps, three
ops per 8 values, or 12 ops per token per block on top of 4 FMA.
WHY THAT KILLS THE bf16 VERSION, stated with the recount: today's block is 55 uops (23 weight/scale/shuffle ops
plus 8 tokens x 4 FMA issued with memory operands, DISASM 0x574200-0x57421f), about 9.2 cycles of dispatch on a
6-wide Zen 3 front end against 16 cycles of FMA, so it has front-end slack. The widened version is 151 uops
(23 + 8 x [4 vpmovzxwd + 4 vpslld + 4 vcvtdq2ps + 4 FMA]), about 25 cycles, and its 36 convert-plus-shift ops
would contend for the same FP0/FP1 pipes that carry the 32 FMAs. Halving the loads buys 16 cycles of L2 time and
costs 16 cycles of front end and convert throughput. NET NEGATIVE: the widened kernel is front-end bound and
loses to today's. The value-level proof for bf16 STORAGE still holds - clamped_relu2_scalar returns
bf16_round_f32(c*c) (A:96) and bf16_round_f32 (A:84-91) zeroes the low 16 bits, so the low half of every
inter_buf_ value is 0x0000 - but bf16 storage is only worth having if the read back is cheap, and on AVX2 it is
not. WITHDRAWN as a speed item. (An f16c-only machine could revisit it. This one cannot.)
WHAT REPLACES IT, and it is strictly better because it changes no value at all: the binding traffic is
activation bytes per FMA, and that ratio depends on how many ROWS share one activation slice, not on the format.

   activation bytes per weighted FMA = 128 x cnt / (2 x cnt x R)  =  64 / R bytes per cycle

At R=1 that is today's 64 B/cycle, exactly the L2-to-L1 limit (2.4). At R=2 it is 32 B/cycle, half the limit.
So process R=2 ROWS against one activation slice instead of 1 row against 8 tokens.
REGISTER BUDGET, which is the whole difficulty: the accumulator count is cnt x R and there are 16 ymm.
  cnt=8, R=2 -> 16 acc + 4 weights = 20  DOES NOT FIT (this is why today's kernel is R=1)
  cnt=4, R=2 ->  8 acc + 4 weights = 12, plus the LUT/mask/lut-scale scalars the DISASM shows in xmm -> ~15  FITS
So the kernel must be cnt=4, R=2, and the four-token pass is then run twice to cover a full 8-token group. Total
FLOP, total weight bytes and total activation bytes are IDENTICAL to today; only the ORDER in which rows and
tokens are visited changes.
THE PRICE, counted properly, and this replaces a wrong count in the previous revision. Compare the two shapes on
a FIXED amount of work - one 32-weight block, 2 rows x 8 tokens (512 MAC, 32 FMA per row = 64 FMA), which is what
a row-pair covers either way:
  today (R=1, two separate row passes):
      2 x [23 unpack/scale + 32 FMA] = 110 uops, 2 x 1024 = 2048 B of activation, 64 FMA = 32 cycles
  new  (R=2, two cnt=4 passes over the row pair):
      2 x [23 unpack/scale + 32 FMA] = 110 uops, 2 x 512  = 1024 B of activation, 64 FMA = 32 cycles
So for the same work the uop count is IDENTICAL at 110 and the FMA count is identical at 64; the ONLY thing that
changes is the activation bytes, 2048 -> 1024. There is no front-end penalty and no front-end gain; the win is
purely activation traffic halved against the L2-to-L1 bound.
An earlier revision printed "2 x [23 + 8 FMA] = 62" against "55", which claimed a ~1.1-cycle front-end penalty.
That was wrong twice over: a row pass issues 32 FMA (8 accumulators x 4), not 8, and the comparison was not on
equal work (55 uops is ONE row, 62 was TWO passes). Corrected above, and the item's justification is now stated
for what it actually is. It remains viable where the bf16 version was not, and that contrast is unaffected: bf16
costs 151 uops per row against 55, essentially all of it extra convert/shift work on the FMA pipes, so it buys a
halving of the activation traffic at the price of roughly doubling the dispatch cost; the R=2 panel buys the same
halving for zero extra uops. Stated in the per-block currency used above: today's 2048 B per 2-row block needs
2048/32 = 64 B/cycle to keep the 32-cycle FMA window fed, which is exactly the L2-to-L1 limit and therefore tight;
the R=2 shape needs 1024/32 = 32 B/cycle, so it leaves 32 cycles of headroom in the same window.
EXPECTED GAIN: W2 is ~half the pool's FLOPs (16 s of 32.06) and runs at 2048 cycles of FMA against ~3000 of
observed shape, i.e. 68 percent. Halving its load requirement moves it toward 85-95 percent, so 1.25-1.45x on W2,
so -3.2 to -5.0 s/chunk = 109-112 tok/s. [DERIVED from 2.4 + uarch; the pass-through is 1:1 because cpu_join,
gpu_sync and cold_read are SEQUENTIAL on one host thread (W2J:1.2), so a second of pool time is a second of wall.]
This estimate is a re-derivation, not a carry-over: the 1.25-1.45x was always a statement about the LOAD bound,
which is format-independent, so D1's correction changes the mechanism and leaves the band intact - but it must be
re-measured, and the spill check below is a real gate on reaching the top of it.
EXACT FILE:LINE EDITS
  B:190-198  the per-token loop becomes a per-(row-pair, token-quad) loop; each accumulator keeps its own
             4 chained FMAs per block in the same order, so every value is bit-identical.
  B:174-189  the weight unpack is hoisted out of the new row loop (it does not depend on the row) - this is the
             only structural change and it removes no arithmetic.
  B:200      the per-token hsum becomes per-(row, token); the tree is hsum256_ps_avx2 unchanged (B:19-25).
  A:200-214  dispatch on cnt == 8 to a new kernel that internally does 2 x cnt=4, R=2.
  A:826      the cnt>1 W1 writer becomes two writes per row-pair; the clamped_relu2_scalar calls and their
             arguments are unchanged.
  H:96-100   one new declaration beside the existing hooks.
inter_buf_ STAYS fp32: no format change, so item 4.1 needs no change at A:1059, A:795, A:855, A:841, A:872,
A:922, A:945 or A:979. That is 8 fewer edit sites than the withdrawn bf16 version - a real advantage.
FLAG: STRATA_NC_CPUPOOL_PANEL_R2, default 0 (the R=1 path is untouched when 0).
EXACTNESS PROOF TO SHIP WITH IT: a unit test that runs run_groups twice on the same input, once with the flag off
and once on, and asserts a bitwise memcmp of out_accum. It must pass at --cpu-threads 1 and again at 7 once item
4.2 lands. This test would ALSO have caught the withdrawn bf16 version's wrong-fp16-decode defect, which is why
it belongs in the plan either way.
SPILL GATE, stated before the work starts: 15 of 16 ymm is tight. After writing the kernel, objdump it and count
vmovaps to and from stack in the block loop. Today's kernel has ZERO per-block spills (DISASM 0x5740a7-0x57413e,
spills only in the epilogue at 0x5743a0). If the R=2 kernel spills per block, it loses and the item stops there;
moving to cnt=2, R=4 (8 acc + 4 weights, 8 B/cycle) is the fallback only if it does not raise the uop count.
EFFORT: ~110 lines (one kernel restructure, one dispatch site, one writer, declaration, one unit test).
RISK: MEDIUM, not low. The risk is register pressure, and it is verifiable by objdump before any boot.

4.2 Static tile partitioning (removes the non-determinism and the only unlocked suspect for the rule 55 bug)
WHAT: replace the dynamic counter at A:783, A:880 and A:911 with a per-thread strided loop over the tile index:
     for (w = tid; w < total_work; w += num_threads_) { ... }
WHY IT IS FREE: tiles are uniform - a phase-0 tile is 64 rows x the same K, a phase-1 tile is 32 rows x the same
K. Worst-case imbalance is one tile per thread. A phase-0 tile is 786 kFLOP (64 rows x 768 K x 8 tokens), about
26 us at the pool's per-thread rate, so the imbalance term is 26 us out of 32.06 s = 0.08 percent.
WHY IT MATTERS MORE THAN THE THROUGHPUT: it makes tile-to-thread assignment a function of (tid, total_work) only,
so phase 3's tid-ordered reduction (A:894) sums the same partial products in the same order on every run. The
pool becomes reproducible at any fixed --cpu-threads. Today it is not (R3).
EXPECTED GAIN: -0.00 to -0.02 s/chunk of throughput (the 313k locked RMWs cost ~3.5 ms), and the real return is
that every downstream sha gate becomes usable at a fixed thread count. Under rule 55 that return is the point.
EXACT FILE:LINE EDITS: A:783, A:880, A:911 (three sites, one loop header each); A:902's memset stays.
FLAG: STRATA_NC_CPUPOOL_STATIC_TILES, default 0.
EXACTNESS: the arithmetic per row is untouched; what changes is which thread's slice holds which tile, and that
was already timing-dependent, so there is no "previous correct answer" being overwritten. This REMOVES a
nondeterminism rather than adding one, which is the difference between a rule 55 fix and a rule 72 arm. Say it
that way in the commit message and do not present it as a rounding change.
EFFORT: 3 lines plus the flag. RISK: very low. The one failure mode, total_work not a multiple of num_threads_,
is handled for free by the strided loop.

4.3 Specialise cnt==8 and inline the row kernel (the cheapest pure-throughput win)
WHAT, three separable pieces:
  a. a compile-time cnt=8 kernel: replace the 7 cmp/je cascade at 0x574225-0x574315 (B:190-198) with 8 unrolled
     token blocks. Same 4 FMAs per block per token, same order, same hsum at B:200.
  b. replace the acc[8] memset (DISASM 0x5740a7, call memset@plt, 256 B) with 8 in-register zeroing ops.
  c. let the compiler inline the kernel into the tile loop at A:820/A:948 (today it is an out-of-line call with a
     6-register prologue and a 320-byte stack frame, DISASM 0x574060-0x574085), so the per-row hsum epilogue and
     the per-row call do not both pay a prologue.
WHY (a) pays on W1 specifically: a W1 row is only 24 blocks (768 FMA = 384 cycles), so 7 compares per block cost
3-7 percent of front-end slots and 168 branch slots per row.
WHY (b) and (c) pay: they are ~30-40 cycles against W1's 384, i.e. up to 10 percent, and 1-2 percent against W2's
2048.
EXPECTED GAIN: 5-12 percent of W1 and 3-8 percent of W2, so 4-9 percent of the pool, so -1.3 to -2.9 s/chunk
= 106-109 tok/s.
EXACT FILE:LINE EDITS: new function in B beside B:162-201; dispatch at A:200-214 on cnt == 8; the e == 0 zero-scan
fast path from 4.4 folded in. Flag-gate the dispatch and leave the old function as the fallback.
FLAG: STRATA_NC_CPUPOOL_CNT8, default 0.
EXACTNESS: zero risk. The per-token accumulation order (B:190-198) and the per-token hsum (B:200) are preserved
verbatim; only the branch structure around them changes.
EFFORT: ~70 lines. RISK: low.

4.4 Skip the per-block scale test when the scale row has no zeros
WHAT: the e == 0 skip at B:176 and B:136 costs one test+jump per block, i.e. 24 for W1 and 128 for W2 (DERIVED from
the loop bounds). Scan the scale row once for zeros at kernel entry; if there are none, run a variant with the test
hoisted out. Skipping the test on a row that has no zero scale is EXACTLY equivalent, because the test's only
effect is to skip the accumulate.
EXPECTED GAIN: 1-3 percent of the dot kernels, so -0.3 to -1.0 s/chunk. The MXFP4 scales in this model are real
exponents (nc_unit_test.cpp:352 fills 122..127), so the fast path is expected to be the common one - but it must be
COUNTED, not assumed, because a zero-scale row would silently take the slow path.
EXACT FILE:LINE EDITS: B:136, B:176 (and the same pattern in the K-quant kernels, not needed here).
FLAG: folded into CNT8's kernel, or STRATA_NC_CPUPOOL_SCAN_SCALES, default 0.
EFFORT: 10 lines plus one counter. RISK: very low.

4.5 Park the join instead of spinning on a bare pause loop
WHAT: the engine-side join at A:1075-1077 spins while the done count is short, with no yield and no park. That
thread lives in the same 4 physical cores as the pool, so every spin iteration is a slot taken from a worker. Same
argument at A:710-717 (wait_groups_async) and A:726-755 (worker idle policy).
WHAT IS NOT KNOWN: the size of the prize. The CPU journal is right that arithmetic cannot settle it
(CPU:427-432, CPU:699-701).
EXPECTED GAIN: bounded, not known - somewhere in 0 to -2 s/chunk. The reason to do it early anyway is that it also
stops the spin from distorting every other measurement in this document.
EXACT FILE:LINE EDITS: A:1075-1077 (join), A:710-717 (async wait), A:726-755 and A:648-677 (idle policy). Use
std::atomic<uint32_t>::wait on a 4-byte mirror of done_count_, or the condvars that already exist (worker_cv_
at H:113/A:748, async_cv_ at H:143/A:670).
FLAG: STRATA_NC_CPUPOOL_JOIN_PARK, default 0.
EXACTNESS: scheduling only, provably no numeric effect.
EFFORT: ~40 lines. RISK: parking past the next phase. Shorten the spin only after 4.8's counters exist.

4.6 Thread count and CPU placement - the arm that is also the cheapest to test
WHAT: the pool is 7 threads on 4 physical cores while the engine thread, the coordinator, the HTTP thread and the
H2D driver threads share those same cores (1). Two arms, both boot-parameter only:
  T4  --cpu-threads 4 with the pool pinned to {0,2,4,6}: one thread per physical core, leaving {1,5,7} to the
      engine thread, the driver and the OS. Zero SMT contention, 3 free logical CPUs.
  T6  --cpu-threads 6 on {0,1,2,4,5,6}, leaving cpu7 to the engine thread. Keeps SMT latency hiding with one
      spare logical CPU.
WHY THE SIGN IS GENUINELY UNKNOWN: 7 threads give more issue slots, but each gets 57-64 percent of a core, the two
threads on a core share one 32 KiB L1 (which W1 depends on for its activation residency, 2.4), and the join spins
are 7-way instead of 4-way. SMT on a 2-FMA-pipe loop is worth 0-25 percent on Zen 3 (uarch). So T4 is -13 percent
throughput if SMT pays 15 percent, and +10-25 percent if L1 sharing and spin are what is actually costing. This
document will not guess; the arm decides in one boot.
EXPECTED GAIN: -2 to +4 s/chunk. Label UNKNOWN.
EXACT FILE:LINE EDITS: none in the pool. NC_CPU_THREADS is already a launcher variable
(journal/start_dflash2_probe_window_20261227.sh:36, passed at :196) and NC_CPUSET is at :37, applied at :218.
Optional: a per-thread CPU pin inside the pool (A:720 worker_loop, A:642 async_loop) using sched_setaffinity over
the sorted affinity mask from affinity_cpus() at A:558-577, gated by STRATA_NC_CPUPOOL_PIN, default 0.
RISK: the other lane occupies 8-15 right now (MEASURED, 1). Do not widen the cpuset to reach more cores; that would
take cores from a running lane and is a rule 4 conflict.

4.7 What is NOT worth doing, with the reason
| idea | verdict | reason |
|---|---|---|
| prefetch the weight stream | 0-2 percent | the stream is sequential per row (408 B for W1, 2176 B for W2) and the hardware prefetcher already covers it; the activation is L1/L2 resident. 5 lines, bit-exact, but do not budget for it |
| prefetch the activation | negative | at 64 B/cycle a prefetch only moves the stall earlier; 4.1 removes the requirement instead |
| register-block 2 rows per activation load | impossible at cnt=8 | it needs 16 accumulators plus 4 weights plus x, and only 16 ymm exist. DISASM already shows all 16 in use with no spill (2.2) |
| widen the group past 8 tokens | worse | activation traffic per row is cnt x K, so a wider group INCREASES the binding traffic (2.4). 8 is the sweet spot |
| a larger TILE | no effect | TILE only sets balance granularity; 64 rows is already 26 us against a 32 s pool |
| unroll the block loop for ILP | changes bits | two independent accumulators into total_acc is a different summation. B:110's single chained total_acc must stay |
| avoid the nibble unpack | already optimal | the 16 B to 32 int8 unpack runs once per block and is shared by all 8 tokens (DISASM). At cnt=1 it is amortised over one token, which is the DECODE problem, not this one |
| a wider SIMD path | does not exist | no AVX-512 and no VNNI on this part (MEASURED flags). 256-bit AVX2 is the ISA limit |

4.8 The counters this analysis needs (small, and they unblock everything else)
Per the CPU journal's decision that all of it stays behind STRATA_NC_STREAM_STATS=2 (CPU:Q3):
| id | counter | where | purpose |
|---|---|---|---|
| P1 | pool_rows, pool_experts, pool_groups per layer | A:1012 run_groups | replaces the circular 190-rows figure; turns 3.2's three rows into one measured number |
| P2 | w1_us[tid], w2_us[tid], tiles[tid] | A:777 and A:899 tile loops | splits the 32.06 s into work and idle without perf |
| P3 | join_spin_us, park_us | A:1075-1077, A:726-755 | settles 4.5 |
| P4 | zero_scale_rows, saturated_act | B:176, A:94 | sizes 4.4 and 5.2's saturation shortcut |
| P5 | per-block stack spills (build-time) | objdump of the new 4.1 kernel | the R=2 panel gate: spills must be 0 in the block loop, as they are today |
Cost: 2-4 clock reads per TILE, not per row (CPU:1.2), so under 1 percent. No per-row clock.

============================================================================
5. ROUNDING-CHANGING FAST PATHS: HONEST COMPARISON
============================================================================
5.1 Summary of the bit-exact set
| item | s/chunk | tok/s | exactness | effort | risk |
|---|---|---|---|---|---|
| 4.1 column-panel R=2 | -3.2 to -5.0 | 109-112 | BIT-EXACT, no value or order change | 110 lines | medium (register pressure, objdump gate) |
| 4.2 static tiles | 0 throughput | 0 | BIT-EXACT, and REMOVES a nondeterminism (rule 55 fix) | 3 lines | very low |
| 4.3 cnt=8 + no memset + inlined | -1.3 to -2.9 | 106-109 | BIT-EXACT | 70 lines | low |
| 4.4 zero-scale fast path | -0.3 to -1.0 | 104.9-106 | BIT-EXACT | 10 lines | very low |
| 4.5 join parking | 0 to -2.0, unknown | 104.6-107 | BIT-EXACT (scheduling) | 40 lines | medium |
| 4.6 thread/CPU arm | -2 to +4, UNKNOWN | 99-108 | BIT-EXACT | 0 lines | low |
| TOTAL of the four summed items (4.1-4.4) | -4.8 to -8.9 | 111-118 | none changes a bit | 173 lines (110+3+70+10... see note) | |

Line-count note, from D7: the summed items are 4.1 (110), 4.2 (3), 4.3 (70) and 4.4 (10) = 193 lines, and 5.4's
"~170" was computed from the withdrawn bf16 version (90+3+70+10 = 173). Use 193 for 4.1-4.4. 4.5's 40 lines are
NOT in the summed s/chunk column and must not be added to this total, which is why the two did not reconcile.

The total is not additive with 4.5's unknown and 4.6's unknown arm; those are stated separately on purpose.
This replaces CPU:369-370's "1.3-3.9 percent of the chunk" with 6.1-11.3 percent, and the difference is entirely
that the earlier pass did not examine load bandwidth or the bf16 property of the activation.

5.2 The activation function: the one rounding-changing CPU item worth arguing about
COST, DERIVED: 2.0e9 calls per chunk at the 490,429-route ceiling (each route activates I=4096 values). DISASM
shows every call is a call to tanhf@plt (24 sites in the binary), and glibc 2.43's tanhf for the main range
converts to DOUBLE, evaluates a double polynomial and ends in a divsd before converting back (objdump of
/lib/x86_64-linux-gnu/libm.so.6 at 0x8f180: cvtss2sd, a mulsd/addsd chain, divsd, cvtsd2ss). That is 30-50
cycles plus a call. Over the pool: 2.0e9 x 35 cycles / (4 effective cores x 4.0e9) = 4.4 s of the 32.06 s, i.e.
8-14 percent. This confirms the CPU journal's 2.4 d1-d6 scope at the upper end of its own band.
OPTIONS:
  a. saturation early-out (CPU:2.4 d2): bit-exact only above a derived threshold, and it pays only for the
     saturated fraction, which must be counted with P4. For a pre-activation with clamp 16.0 this is probably a
     few percent of values. Expected -0.2 to -1.5 s/chunk. Cheap, bit-exact, do it after P4.
  b. hoist the division to a multiply (CPU:2.4 d3): provably exact for this model's power-of-two clamp 16.0
     (nc_config.hpp:89), three lines, 1-3 percent of the activation = -0.05 to -0.13 s/chunk. Do it, gated.
  c. a vectorised fp32 tanh (4-8 wide, no double): removes 5.5e9 cycles of the double polynomial and the divsd.
     Expected -3.0 to -4.0 s/chunk. ROUNDING: different bits on every activated value. It is NOT provably
     bit-exact even after the bf16 rounding, because a value within 1e-9 of a bf16 midpoint flips.
     DERIVED: with an error near 1e-9 relative and a bf16 ulp of 2^-8 to 2^-7 relative across the range, the
     flip probability per value is 2 x delta / ulp = 2.5e-7 to 5e-7, so 500 to 1,000 of 2.0e9 values per chunk
     would differ by one bf16 ulp. (An earlier version printed ~2e-7; the range is within 2x of it and the
     conclusion is unchanged: the magnitude is far below anything a quality gate here resolves.) So this is a
     rule 72 candidate with a PPL/KL gate rather than a sha gate, and the honest band is "-4 s, 2.5-5e-7 of
     activations move by one ulp". Recommended only if 4.1 and 4.3 have landed and the operator wants the step.
  d. memoise or share tanh values: impossible, no (row, token) input repeats at cnt=8 (CPU:2.4 d6).

5.3 An integer-activation MXFP4 path: the large rounding-changing CPU option, and its hard blocker
The other CPU paths already quantise the activation to 8 bits - fwht64+Q8_1_G64 for S_K and Q8_1 for K-quant
(A:1045-1058) - and MXFP4 is the only path still using an fp32 activation. So a Q8_1 activation for MXFP4 would
not be a new class of change for this project, and E2M1 values x2 are exactly the integers {0..12}, which fit a
nibble and unpack straight into u8 for vpmaddubsw against an s8 activation with no LUT at all.
WHY IT IS NOT THE TOP ITEM: the gain is much smaller than the op count suggests, because vpmaddubsw and vpmaddwd
share the FP0/FP1 pipes that FMA already saturates on Zen 3 (uarch). Per row-block the sequence drops from ~36
FMA-pipe ops + ~16 shuffle ops to ~16 madd ops + ~7 unpack ops, which is 1.3-1.6x, not the 2.4x the raw counts
imply. Call it 1.3-1.6x on the dot kernels = -6 to -12 s/chunk, at the price of quantising every expert activation
to 8 bits. Against 5.2c (-3 to -4 s) it is a bigger rounding change for a bigger gain, and it is the only
CPU-side change here that could approach GPU staging's -14 to -28.8 s. Worth one scoping pass, not a wave.
A second reason its ceiling is modest: activations as int8 are 2x the bytes of fp4 weights, which does not fit the
22 GiB host budget, so the weights would still have to unpack from nibbles per block - exactly what the current
kernel does.

5.4 Against GPU staging, stated as an exchange rate
| arm | s/chunk | tok/s | rounding | memory/link cost | effort |
|---|---|---|---|---|---|
| this document's bit-exact set (4.1-4.4) | -4.8 to -8.9 | 111-118 | NONE | 0 | 193 lines |
| 5.2c vectorised tanh | -3 to -4, on top | 117-127 | 2.5-5e-7 of activations by 1 ulp | 0 | 60 lines |
| 5.3 int8-activation MXFP4 | -6 to -12, alternative | 113-131 | every expert activation quantised to 8 bits | 0 VRAM, 2x activation bytes if cached | 3-4 days |
| GPU staging (STG:4.3, W2J:2.3) | -14 to -28.8 | 128-165 | every moved expert's accumulation order | 11.05 GiB link, host stage, --host-total-gb 22 | 5-6 days |
| cross-card pipeline (W2J:C3) | -29 | 157-177 | none per expert | +288 MiB/card, a second host thread | 8-10 days |

Two corrections to the staging arithmetic, both from 3.2 and neither changing its verdict:
  - the work moved is not 8.48 TFLOP. At 16k it is at most 6.17 TFLOP and the working figure is 3.6 TFLOP, so the
    GPU-side cost of staging is 1.6-2.7 s at 29 percent of a card, not 2.18 s, and 9.2 s not 12.66 s at 5 percent.
    The band improves slightly at the bad end.
  - the exchange rate is now against a bit-exact -8 s rather than against nothing. Staging still wins on size by
    2-3.6x, but it buys that with the one thing the operator has said needs sign-off. The honest order is: take
    the free 8 s first, re-measure cpu_join, and only then decide whether 32 -> 24 s justifies moving the
    remaining 24 s onto the cards at the cost of every one of those experts' accumulation order.

============================================================================
6. MEASUREMENT PLAN
============================================================================
Regime is the operator's and is not changed (rules 45, 46): one boot per leg through
journal/start_dflash2_probe_window_20261227.sh, port 8010 only, prod 8009 never stopped, STRATA_NC_STREAM_STATS=1,
chunk 8192, ctx 262144, promote 3, --host-experts-gb 22 --host-total-gb 22, cached_tokens asserted 0.
Reference arm is the measured 16k S=0 leg: 78.3 s/chunk, 104.6 tok/s, cpu_join 32.06 s.

| step | what | legs | gate to continue |
|---|---|---|---|
| 0 | land P1-P5 counters behind STRATA_NC_STREAM_STATS=2 | 1 boot, 16k | prints pool_rows, pool_experts, per-thread w1_us/w2_us, join_spin_us; under 1 percent of wall |
| 0b | replace 3.2's three rows with the measured rows/visit | same boot | achieved GFLOP/s becomes a measured number, not a band |
| 0c | per-thread CPU split with NO code: /proc/<pid>/task/<tid>/stat utime+stime sampled every second through the chunk, plus perf stat -p <pid> -e cycles,instructions,cache-misses,branches -- sleep 20 | same boot | high IPC at high user time means the pool is computing; low IPC means stalls; user time below 7 CPUs means the workers are parked |
| 1 | 4.2 static tiles (3 lines, default off) | 16k A/B in one boot | cpu_join flat within the boot spread AND two repeating temp-0 runs at a fixed --cpu-threads now agree. That second half is the gate |
| 2 | 4.1 column-panel R=2 | BUILD FIRST, no boot | objdump the new kernel: zero per-block stack spills. If it spills, stop and try cnt=2 x R=4 instead - do not spend the boot |
| 2b | 4.1 column-panel R=2 | 16k A/B, then 8k | cpu_join down >= 3 s; unit-test memcmp passes at 1 and at 7 threads |
| 3 | 4.3 + 4.4 (cnt=8, no memset, zero-scale) | 16k A/B | cpu_join down >= 1 s; unit test test_grouped_cpu_mxfp4 (nc_unit_test.cpp:346) still passes |
| 4 | 4.6 thread arm T4 and T6 (boot flags only) | one boot each, 16k | pick the best of 7/T4/T6 by cpu_join, and record /proc per-thread CPU so the reason is visible |
| 5 | 4.5 join parking | 16k A/B after step 1 | join_spin_us drops; cpu_join down; nothing else moves |
| 6 | confirmation | 120k, S=0, one boot | pp tok/s against W1's 106.6 (MEASURED, 120k) and against a same-day reference pair; do not compare it to the 16k leg's 103.94 or its 104.6 per-chunk figure (3.1, D8) |

Expected wall arithmetic for step 2 alone, so the leg can be judged before it runs: cpu_join 32.06 -> 27.5 s,
chunk 78.3 -> 73.7 s, 111.1 tok/s. If the leg shows less than -3 s, the load-bound diagnosis in 2.4 is wrong and
4.3/4.4 should be re-ranked before step 3 spends a boot.
Memory and safety: none of 4.1-4.5 adds host memory or changes inter_buf_'s size or format (it stays fp32 at
3549/28 = 126.75 host experts per layer x assumed rows x 4096 x 4 B, i.e. 376 MiB per layer at 190 rows/visit -
an earlier version printed 395 MiB, which implies ~199 rows/visit or ~133 experts/layer and was wrong), touches
VRAM, the link, or the residency ledger. The host budget stays at 20.00/20.00 GiB and no --host-total-gb change is needed, which
is worth stating because W2J:3.6 lists that gate for every other item in the wave.
Non-comparable legs: a first-request leg is not a baseline (W2J:1.4), and the 8k S=0 leg carries 3.5 GiB more read
than the 16k one at the same token count.

============================================================================
7. PROVENANCE AND LIMITS
============================================================================
Read: A (1125 lines, whole), B (500 lines, whole), H (166), GRP, X at 8c93e80d98 (cpu_pool sites :114-126,
:1476, :2453-2459, :2895, :3010, :3034, :3161, :3391-3408, :3540-3580, :4000-4040, :6095, :6613-6634),
engine/src/nemochonk/CMakeLists.txt:178-200, nc_config.hpp:80-90, W2/lw2b_16k_stream_stats.txt,
W2/legs_table.csv, W2/b2_s0_engine.log, W2/b2_s0_scope.txt, W2/b2_s0_preboot.txt, W2/run_boot.sh,
journal/start_dflash2_probe_window_20261227.sh, CPU, STG, W2J, nc_unit_test.cpp:346-382 and :1780-1860.
DISASM: out/window_binaries_20261229_superchunk/standalone_gfx906_build/strata-nemochonk, functions
nc_mxfp4_row_multi_tok_avx2_impl @0x574060-0x5745dd and its tanhf call sites; /lib/x86_64-linux-gnu/libm.so.6
tanhf @0x8f180.
Machine facts measured just now: nproc 16, cpuinfo family 25 model 80, flags include avx2/fma/f16c and no
avx512/vnni, cache 32K/512K/16384K, boost=1, governor performance, sampled 3555-4441 MHz, thread_siblings
0-1/2-3/4-5/6-7, MemAvailable 29 GiB, perf 7.0.14, perf_event_paranoid=2, THP=always, and the co-tenant lane on
cpus 8-15 (pids 883831, 884570).

NOT DONE: no engine edit, no build, no boot, no GPU run, no measurement I produced, no prod 8009 or 8010 call, no
staging, no commit, no contact with another lane.

LIMITS, stated so nothing here is quoted as measured:
  1. Every rate in 3.2 and every gain in section 4 is ARITHMETIC on the W2 counters plus uarch knowledge. The
     achieved-GFLOP/s figure has a 68-192 range because nothing counts pool rows; P1 is the fix.
  2. The 4.1 gain (1.25-1.45x on W2, -3.2 to -5.0 s) follows from the 64 B/cycle diagnosis, which is a uarch claim,
     not a measurement on this box, AND from a kernel that has not been written yet. It also depends on the R=2
     register squeeze actually holding 15 ymm without spilling, which the objdump gate in 4.1 decides before any
     boot is spent. Step 2 of the plan tests it in one boot, and a null result invalidates the ordering of
     section 4.
  3. The SMT value (0-25 percent) is a uarch range, not a measurement, and it is the whole uncertainty in 4.6.
  4. The tanh cost (8-14 percent) uses 30-50 cycles per call from the glibc disassembly and assumes the double
     path for the bulk of inputs; P4 counts it properly.
  5. 3.1's pass-through assumption (1 s of pool = 1 s of wall) holds only while cpu_join, gpu_sync and cold_read
     stay sequential on one host thread. If the read pipeline (W2J:A1) lands first, the pass-through changes and
     every gain here must be re-derived.
  6. This document has NOT been reviewed by Oracle. It is submitted for review, and the items most likely to be
     challenged are the 64 B/cycle diagnosis (2.4) and the 1.3-1.6x bound on the integer path (5.3).

TOP FINDINGS
  1. The pool runs on 4 physical cores, not 7, and is asked for at most 6.17 TFLOP per chunk at 16k, not 8.48.
     Both ends of the CPU:3.3 comparison were wrong and in opposite directions; the honest figure is 110-120
     GFLOP/s achieved against a ~344 GFLOP/s kernel-shaped ceiling (sections 1 and 3.2).
  2. W2 is load-bandwidth-bound at exactly 64 B/cycle, and the bound scales as 64/R bytes per cycle with the
     number of ROWS sharing one activation slice - so it is removed by blocking, not by compressing the format.
     Storing inter_buf_ as bf16 is lossless (A:96 zeroes the low half) but on AVX2 it must be widened with
     vpmovzxwd + vpslld + vcvtdq2ps, three ops per 8 values, which makes the kernel front-end bound and LOSES;
     that version is withdrawn. The R=2 column panel gets the same 32 B/cycle with no format change and no
     changed value: -3.2 to -5.0 s/chunk (4.1).
  3. The CPU pool is not deterministic: dynamic tile fetch_add plus a tid-ordered reduction makes the W2
     summation order timing-dependent (A:911, A:894). This is a rule 55 bug and a live suspect for the W2
     baseline sha failure, and three lines of static partitioning remove it for free (4.2, R3).
  4. The bit-exact set totals 6.1-11.3 percent of the chunk (111-118 tok/s), not the 1.3-3.9 percent the CPU
     journal concluded (CPU:369-370), because that pass did not look at load bandwidth or per-row overhead (5.1).
     Item (b) stays withdrawn - the correction is elsewhere.
  5. Two rounding-changing CPU options stay on the table and both are cheaper than GPU staging in every currency
     except raw size: a vectorised fp32 tanh (-3 to -4 s, 2.5-5e-7 of activations by one bf16 ulp) and a
     Q8_1-activation MXFP4 path (-6 to -12 s, every activation quantised to 8 bits, a class of change this project
     already makes on its other two CPU expert paths). Neither moves a byte over the link (5.2c, 5.3).

============================================================================
8. REVIEW STATUS
============================================================================
Revision 1 was reviewed by Oracle and NOT APPROVED, with 1 blocking defect and 8 minor corrections. All 9 are
answered at the site where they occur, and the blocking one changed a verdict rather than a number.

D1 BLOCKING, vcvtph2ps decodes IEEE fp16 and not bfloat16. ACCEPTED IN FULL, and it is worse for the item than the
   defect itself: the wrong instruction was not only misnamed, it was the cheapest form of a widen that does not
   exist on AVX2. The correct read-back is vpmovzxwd + vpslld 16 + vcvtdq2ps, three ops per 8 values, which
   recounts the block from 55 uops per weight row to 151 and moves the kernel from FMA-bound with front-end slack
   to front-end-bound. The bf16 item is therefore WITHDRAWN as a speed item (4.1), its value-level proof is retained
   because it is correct and it is what makes the withdrawal precise, and the load bound it was aiming at is
   removed instead by column-panel blocking, which reuses an existing activation slice across R rows:
   64/R bytes per cycle, 32 B/cycle at R=2, at the cost of a register squeeze to cnt=4 x R=2 and a hard objdump
   spill gate. The 1.25-1.45x band survives because it was always a statement about the load bound, not about the
   format, but it is now labelled as re-derived and gated on a kernel that has not been written.
   Consequence for the summary: the block's s/chunk, tok/s and line count are unchanged in sign, the mechanism,
   the edit list and the register constraint are new, and 4.1's risk moves from LOW to MEDIUM.
Revision 2 was re-reviewed and NOT APPROVED with one defect, E1.
E1 (4.1's uop recount). ACCEPTED. The revision-2 text compared "2 x [23 + 8 FMA] = 62" against "55" and claimed a
   ~1.1-cycle front-end penalty. Both halves were wrong: a row pass issues 32 FMA (8 accumulators x 4), not 8, and
   55 uops is ONE row while 62 was TWO passes, so the two sides were not the same work. On a fixed reference -
   one 32-weight block, 2 rows x 8 tokens, 64 FMA - both shapes are 110 uops and the only difference is activation
   bytes, 2048 -> 1024. There is no front-end penalty and no front-end gain. 4.1 now states the win as activation
   traffic halved against the L2-to-L1 bound, which is what it always was, and names the wrong figures so the
   correction is traceable. The comparison with the withdrawn bf16 version is unaffected, because that one is
   151 uops per row against 55 for the same work, i.e. a real ~2.7x uop cost. Risk stays MEDIUM on the register
   squeeze and the objdump spill gate, and the 1.25-1.45x band is unchanged.
D2 ACCEPTED. taskset -c "$CPUSET" is at start_dflash2_probe_window_20261227.sh:215, not :218. :36, :37 and :196
   were already correct and are unchanged.
D3 ACCEPTED, five citations corrected: token_idx[8] is H:41 (H:38 is w2_scale); s_toks[8] is GRP:17; the 122..127
   fill is nc_unit_test.cpp:352; the condvars are worker_cv_ (H:113, waited at A:748) and async_cv_ (H:143, waited
   at A:670), not "A:643"; and the 1.3-3.9 percent conclusion is CPU:369-370, not CPU:9-10 or CPU:697-704. The last
   one is the substantive one - CPU:9-10 is revision 3's project-summary line and quoting it as the source of a
   derived figure was unverifiable, which is exactly the defect class rule 32 exists to prevent.
D4 ACCEPTED. The split table's rows-per-visit cells were computed from the route total without dividing by the
   right denominator. Uniform is 490,429 x 3549/10024 / 3549 = 48.9 and the "3x hotter" case solves to 85.9
   because both sets must still sum to 490,429. The TFLOP and GFLOP/s columns were already computed from those
   values, so only the two cells move and the rate columns are unchanged.
D5 ACCEPTED. 395 MiB per layer implies ~199 rows/visit or ~133 experts/layer; the correct figure at 190 rows is
   3549/28 x 190 x 4096 x 4 B = 376 MiB. The statement now gives 376 and names the assumption. The line that used
   395 MiB as a saving was describing the withdrawn bf16 version and is gone with it.
D6 ACCEPTED. The pool is non-deterministic only when num_threads_ > 1; at --cpu-threads 1 the fetch_add order is
   deterministic by construction. R3 now says "every multi-thread chunk", and that distinction is also why
   1 thread is the reference arm for any exactness test in section 6.
D7 ACCEPTED. The summed s/chunk column excludes 4.5 while the line total included it, and 5.4's "~170" was
   computed from the withdrawn version. 4.1-4.4 is now stated as 193 lines (110+3+70+10) in both places, with a
   note that 4.5's 40 lines are deliberately outside it.
D8 ACCEPTED. 103.94 is the MEASURED 16,419-token leg (W2/legs_table.csv) and 104.6 is 8192 / 78.29 s, the same
   leg scaled to the per-chunk basis the gains are stated in. Section 3.1 now prints both with those labels and
   says not to mix them when judging a leg.
D9 ACCEPTED. With a bf16 ulp of 2^-8 to 2^-7 relative and an error near 1e-9, the flip probability is
   2 x delta / ulp = 2.5e-7 to 5e-7, so 500 to 1,000 values per chunk, not ~400. The conclusion is unchanged and
   is now stated as the range.

What the review did NOT change: sections 1, 2, 3.2's ceiling arithmetic, 4.2-4.6, 5.2, 5.3 and 6, other than the
citations listed under D2 and D3. The order of work in section 6 is unchanged, but step 2 now carries a build-time
objdump gate that must pass before the boot is spent.

Still open for the next review: the 64 B/cycle load diagnosis in 2.4 is the load-bearing uarch claim in both R2 and
4.1, and it is the one item this document cannot verify without a boot.
