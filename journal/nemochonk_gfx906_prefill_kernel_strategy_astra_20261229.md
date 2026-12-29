NemoChonk gfx906 prefill kernel strategy
2026-12-29 | Astra | independent read-only analysis
Project /mnt/srcds/land-nemochonk/merge
Branch nemochonk-merge | HEAD 88f0c03a30

Verdict

400 tok/s is not ruled out by the arithmetic capacity of two Radeon VIIs. It is not supported by any measured implementation yet. The strongest immediate opportunity is the CPU expert path, followed by overlapping the two cards and improving grouped GPU experts. A faster dense GEMM alone cannot close the gap.

New finding from the existing 120k sampler: 761 of 919 classifiable neither-busy intervals have zero growth in both read counters AND engine user CPU at least 40% of the entire 16-thread machine. This accounts for approximately 26.0 s per 8192-token equivalent. The CPU pool is a stronger suspect than storage for most of the apparent GPU-idle wall.

An idealized replay of the observed two-card phases gives 192 tok/s with perfect overlap and unchanged work. Halving both phases as well gives 384 tok/s. Reaching 400 needs more than that, or a materially different schedule.

No file edited, no build, no GPU use, no boot, no prod call. All code conclusions are unconfirmed static analysis. Calculations below are estimates unless explicitly identified as recorded measurements or recomputations from recorded samples. No Oracle approval claimed.

Source shorthand

E = engine/src/nemochonk/nc_engine.cu at HEAD 88f0c03a30
E-live = same file, uncommitted snapshot inspected during this review
K = engine/src/nemochonk/nc_kernels.cu
Q = engine/src/nemochonk/nc_kquant_kernels.cu
C = engine/src/nemochonk/nc_config.hpp
CPU = engine/src/nemochonk/nc_cpu_mxfp4.cpp
AVX = engine/src/nemochonk/nc_cpu_mxfp4_avx2.cpp
G = engine/include/strata/nemochonk/nc_grouped_tokens.hpp
H = engine/include/strata/nemochonk/nc_host_expert_budget.hpp
I = engine/include/strata/hip_compat/intrinsics.hpp
W1 = out/nemochonk_window_20261229_prefill_config_bundle_w1/
CT = journal/nemochonk_prefill_compute_track_design_20261229.md
SC = journal/nemochonk_layer_major_superchunk_prefill_design_20261229.md
BW = journal/nemochonk_prefill_bundled_window_plan_20261229.md
IO = journal/nemochonk_parallel_expert_io_prefetch_design_20261229.md
W2 = journal/nemochonk_superchunk_window_w2_plan_20261229.md
SI = journal/nemochonk_superchunk_implementation_20261229.md

1. First-principles roofline

1.1 Recorded baseline

W1/b9_120k_engine.log:3-12 and W1/legs_table.csv:19:

Prompt                    120005 tokens, cached 0
Prefill                   106.6 tok/s
Decode tail               16 tokens, 1.81 tok/s
Client wall               1134.806 s
Prefill inferred          1125.75 s from rounded engine rate
TTFB                      1126.42 s
Context, KV               262144, BF16
Chunk                     8192, promote 3
GPU0 / GPU1               blocks 0-19 / 20-39
GPU0 / GPU1 expert slots  164 / 144 per MoE layer
VRAM experts              4312 / 14336
Host-only                 3549, 11.05 GiB
Host duplicate copies     1640, 5.10 GiB
Streamed                  6475, 20.16 GiB
Reported hit              59.4% of expert lookups
GPU peak                  15438 / 15404 MiB
GPU headroom              930 / 964 MiB
VmHWM                     21269 MiB
Min available             12269 MiB
Max system swap used      5461 MiB sampled; engine VmSwap zero
Scope                     22 GiB max/min, swap max 0
Scope peak                22 GiB, oom_kill 0
Card2 kernel lines        104, resets 0

W1/l9a_120k_result.txt:1-9, l9a_120k_gpu.csv:1-2273, b9_120k_scope.txt:1-12. Existing system swap, page cache and any concurrent workload remain confounds.

Use 120005/8192 = 14.649 equivalent full chunks. Actual large-window count is 15 including a partial tail. Prefill budget is 76.848 s per equivalent chunk, not 77.47 s including decode. The latter is appropriate when comparing whole-leg sampler and I/O totals. W1/window_summary.txt:88-91 explains why chunk_flag says 1024 while the engine confirms 8192.

The HTTP prefix split may create a separate two-token forward. Do not silently treat 5317 as the only possible final GEMM M. See nc_http_server.hpp:991-1037, W2:413-434 and W2:490-498.

1.2 Geometry and arithmetic

Correction to the premise: 171 is not the number of experts per layer. It was the old streamed count divided by 28 (SC:36-51). This model has 512 per MoE layer, 10 selected per token, 28 MoE layers, 32 GDP mixers, 8 DSA mixers, 4 dense FFNs, 40 engine blocks. The current streamed pool averages 231.25 instances per MoE layer before routing and promotions.

C:42-116,460-539; E:2147-2286,5293-5294; tools/hip/tune_rocblas.cpp:263-295; W1/b9_120k_engine.log:3-8.

The recorded shard counts are 541+57 F32, 359+35 Q8_0 and 52+4 MXFP4, hence 598/394/56. Source brainfile.txt:9263-9265. I verified the recorded inventory and loader mapping, not a fresh scan of the external model files. nc_gguf.hpp:29-37,154-159.

One MAC = two FLOPs. Count prompt projections, not total stored parameters or the vocabulary head at every position. The head normally runs once on the final row, E:6771-6780. Token embedding is a gather, not a dense vocabulary GEMM.

Estimated projection work, T=8192:

Stage                    MAC/token G   TFLOP/chunk
GDP input and output       1.97237        32.315
DSA projections            0.22974         3.764
Four dense FFNs            0.30199         4.948
MoE shared FFNs            0.70464        11.545
MoE router                 0.04404         0.722
MoE latent down/up         0.13212         2.165
Projection total           3.38490        55.458
Routed experts             1.76161        28.862
DSA score, mean depth      0.24577         4.027
Sparse MQA QK and PV       0.13422         2.199
GDP WY main products       0.12898         2.113
Total useful work          5.65547        92.659

Formulas:

GDP = 32*3072*(18528+1536).
DSA projections = 8*3072*(4740+512+4096).
Dense FFN = 4*2*3072*12288.
Shared = 28*2*3072*4096.
Router = 28*3072*512.
Latent = 28*2*3072*768.
Routed = 28*10*2*768*4096.

The GDP projection dimensions are independently recorded from the actual GGUF in journal/nemochonk_rocblas_table_producer_20261229.md:38-51. Verify all resolved sizes from the loaded model before fixing a permanent table.

DSA score FLOPs = 2*T*8*4*128*mean_valid_positions. A fresh 120005-token prompt averages 60003 valid positions, not 120000. A full chunk ending at 120005 averages 115909.5, or 7.779 TFLOP; 120000 valid positions throughout would cost 8.053 TFLOP. Do not extrapolate the first 8k score time linearly to a late 8k chunk.

Sparse MQA = 4*T*8*16*256*2048, ignoring short-prefix truncation. Actual FP32 online softmax adds output rescaling, exponentials and normalization; the multiply-add work with rescaling is nearer 2.75 TFLOP. K:3193-3272,3600-3624.

WY main products per 32-token head block:
2*(128*96*128 + 96*192*96 + 128*64*128 + 160*64*96).
Multiply by 256*24*32. The four contributions are 0.618, 0.696, 0.412 and 0.387 TFLOP. K:2153-2216,2252-2316. Factorization, preparation and scalar work are additional. CT:21's 0.65 TFLOP is roughly the first product alone.

The 92.659 TFLOP total is an algorithmic estimate, not executed instruction count. It excludes most elementwise, histogram, conversion and scheduling work, and includes expert work executed on CPU. It does not double-count DSA scores as dense GEMM work.

1.3 Bytes

Dense trunk

3.3849G projection weights correspond to 3.35 GiB if all were Q8_0 (34 B per 32). Actual F32 routing/small projections change this slightly; inspect the dtype manifest. An all-FP32 image of these dimensions is 12.61 GiB across the pair. Do not confuse that with the measured dense allocations, which include scratch and other tensors.

Current Q8_0 path: one compressed read, FP32 scratch write and GEMM read of weights; BF16 input read, FP32 input write and GEMM read; FP32 GEMM output write, conversion read and BF16 output write except FP32 destinations. Q:999-1006,1542-1572,1679-1706.

Estimated logical minimum for these passes is about 180 GB/chunk with fully stacked projections, about 228 GB if completely unstacked. Actual HBM traffic depends on cache and tile rereads. Arithmetic intensity on this accounting is roughly 243-309 FLOP/B, far above the FP32 HBM ridge. At 1 TB/s, even 180 GB is 0.18 s of ideal single-card streaming, not an explanation for a 10-15 s dense estimate.

The big opportunity is sustained SGEMM efficiency and avoiding unnecessary passes, not keeping every weight decompressed. The GDP input alone is 32.315 TFLOP minus its output projection share, and one 18528*3072 FP32 weight matrix costs 217.1 MiB.

Routed experts

One expert = 2*768*4096*17/32 = 3342336 B = 3.1875 MiB. Both matrices include E8M0 scales. All 14336 distinct layer/expert instances total 44.625 GiB. E:2292-2300,2423-2436.

8192*28*10 = 2293760 routed token/expert pairs. Mean over all 512 experts is 160 tokens/layer/expert. This is not a measured group-length distribution.

If every pair ran on GPU, with perfectly full groups:

Group       Logical weight reads/chunk     Weight-only FLOP/B
8                 892.5 GiB                      30.1
16                446.3 GiB                      60.2
32                223.1 GiB                     120.5
64                111.6 GiB                     240.9

Actual sum is blob_bytes * sum(ceil(n_e/group_width)) over GPU-served experts. Tails raise volume; CPU-served groups lower GPU volume; caches can lower HBM reads. This is NOT disk traffic.

W1 intermediate is 17.5 GiB written and another 17.5 GiB read for all pairs. W2 performs up to 1.762 billion FP32 accumulator updates. More importantly the current activations are loaded inside each output-row dot product. The logical BF16 operand loads before cache/broadcast reuse can reach 28.86 TB/chunk across W1 and W2. W1 has 16 output rows/block, W2 only four. Reusing the activation tile across rows is at least as important as widening the weight group.

K:4015-4096,4108-4182,4701-4709.

Storage and active distinct experts

W1/l9a_120k_result.txt:7 records:

read_bytes 261612212224 B = 243.645 GiB
rchar      229287591936 B = 213.541 GiB

Physical storage equivalents: 243.6*1024/15/3.1875 = 5217 blobs per actual large chunk, or 186/layer. Exact recorded bytes give 5218. Expressed per full-chunk equivalent it is 5343 blobs, 16.632 GiB.
Requested bytes divide EXACTLY into 68601 expert blobs, or 4573.4 per large chunk and 163.3/layer. Physical/requested ratio = 1.141. Neither is a direct count of distinct active experts. Physical bytes include storage amplification; requested bytes include promotions, the HTTP tail, decode and possible other reads. They exclude VRAM and CPU-resident hits. Distinct active experts must be counted separately by layer, residency and visit. The current evidence cannot establish D(8192).

At unchanged physical volume the target requires 831.6 MiB/s sustained over the whole turn. IO:193-207 reports isolated 1326/2098 MiB/s at one/four readers, explicitly without preserved benchmark stdout. At those rates storage service would take 12.84/8.12 s per equivalent chunk. The often-quoted 10.5% is a drive-speed estimate, NOT measured exposed read stall. At 400 tok/s the same 8.12 s is already 39.6% of the budget before overlap.

PCIe lower bounds at nominal PCIe3 x16, approximately 15.75 GB/s each direction: 14.58 GiB requested per equivalent chunk would take about 0.99 s if all were transferred once. The entire 11.05 GiB CPU-only arena staged once would add about 0.75 s. These are payload estimates, not measured link rates. Actual negotiated links, host copy, repack, contention, P2P and DMA overlap must be measured.

Card handoff is 8192*3*3072*4 = 288 MiB, about 19 ms at nominal x16. The synchronization before it can cost much more; the transfer alone cannot explain tens of seconds.

DSA and WY

At mean depth the indexer evaluates about 3.932 billion query/key pairs per equivalent chunk. Current score kernel logically loads one 256 B key per pair, about 938 GiB, plus about 472 GiB of query/weight loads repeated per eight keys. Scores are written once and scanned up to six times by radix selection, about 103 GiB more. At fixed 120k these figures nearly double. Cache hits matter; these are logical accesses, not measured HBM bytes.

K:2726-2783,2885-2944,3100-3136; E:553,2702-2720.

MQA selected K+V reads are about 128 GiB/chunk if shared once across all 16 heads, before cache effects. Current MQA16 already shares through LDS, K:3201-3247. Do not multiply this HBM estimate by another 16.

WY block structure K:1863-1873 gives approximately 71.4 GiB of aggregate full-block footprint across all chunks/heads/layers before multipass accesses. The workspace is recycled and aliased with dequant/indexer scratch, E:5459-5475; that alias constrains additional streams.

1.4 Hardware comparison

Per-card nominal planning ceilings at about 1.746 GHz, 60 CUs, 3840 lanes:

Resource                 One card       Pair if truly concurrent
FP32 FMA                  13.4 TF/s          26.8 TF/s
Packed FP16               26.8 TF/s          53.6 TF/s
Signed INT8 dot4          53.6 TOPS         107.2 TOPS
HBM2                      ~1 TB/s            ~2 TB/s
VRAM                      16 GiB             32 GiB, not unified

INT8 counts multiply and add separately, four products per dot. These numbers assume ideal issue, not sustained application throughput. Radeon VII has no FP16 matrix core; packed arithmetic is not Tensor Core GEMM. Official references: https://amd.com/en/products/graphics/radeon-vii and https://amd.com/en/products/specifications/professional-graphics/9381+9386+4491+4481+4486 (Vega20 MI50 comparison); AMD ISA index https://rocm.docs.amd.com/en/latest/reference/gpu-arch/index.html. I did not verify the full ISA PDF or measure sustained rates.

Useful work now: 92.66/76.85 = 1.21 TFLOP/s, including CPU work. Target: 4.52 TFLOP/s, about 34% of a single nominal card or 17% of the pair. Absolute ideal FP32 time, ignoring all other costs, is 6.91 s serialized or 3.46 s concurrent. This is not an achievable wall estimate.

Provisional classification:

Dense large SGEMMs: compute/implementation limited; dequant and conversions bandwidth/launch limited separately.
Grouped GPU MoE: mixed activation traffic, unpack/conversion, instruction dependency, registers and atomics; not demonstrated HBM-bound by weight bytes.
CPU expert path: strong evidence of CPU capacity plus join latency.
DSA score: low logical intensity, repeated query/key loads and shuffle overhead. Radix: atomics, serial dependency and insufficient parallel rows.
MQA/WY: reductions, barriers, softmax recurrence, small batched GEMMs and state dependency.
Scheduling: serial layer ownership, blocking host dispatch, staging and device idle bubbles.

The 15-20/10-15/5-8/2-4 s stage split remains CT:23-36's hypothesis. It is not a profile.

2. Kernel and scheduling strategy

2.1 First remove unexplained CPU wall

New sampler analysis

W1/l9a_120k_gpu.csv:1-2273, run_gpu_sampler.py:68-80,91-110 and analyze_gpu.py:27-32.

2272 samples, 0.5 s cadence:

Both cards >50%                29
Only card2 >50%               382
Only card3 >50%               941
Neither >50%                  920

Of 2271 intervals with a preceding sample, 919 are neither-busy. 763 have zero physical read growth. 761 have zero physical and requested read growth and engine user CPU >=40%. Their estimated duration is 380.5 s, or 25.97 s per equivalent chunk. Even restricting to both cards exactly zero gives 757 such high-CPU/no-read intervals.

The sampler divides process CPU ticks by all-machine ticks, not seven allowed CPUs. Ryzen 5900HX has 16 logical CPUs (journal/host-coexistence-2026-11-06.md:21-22). Seven fully active logical CPUs therefore show 43.75%. The median of neither-busy intervals is 44%. See also raw CSV:9-23 for the first example.

Approximately 270 CPU-seconds per 8192 tokens are charged to the process during the sampled prefill span. Seven logical CPUs at 400 tok/s provide only 143.36 CPU-seconds per equivalent chunk. At unchanged CPU demand the independent CPU ceiling is approximately 212 tok/s. About 47% of charged CPU work, including spin and waiting, must disappear or move elsewhere. This is a capacity estimate from rounded sampler percentages, not a count of useful CPU FLOPs.

Why the cards differ

E:5907-5919,5976-5994 visits GPU0's MoE layers before GPU1's. E:2493-2516,2548 spends one global remaining host budget. H:113-124 fills host-only then duplicate copies within each layer, not proportionally across cards.

The b9 allocation exactly reconstructs:

GPU0 non-VRAM/layer = 512-164 = 348.
Ten full layers = 3480 host-only + 1640 duplicates.
Remaining host-only = 3549-3480 = 69 in layer 11.
GPU0 streamed = 14*348-3549 = 1323.
GPU1 streamed = 14*(512-144) = 5152.
Total = 6475.

Unconfirmed static inference: essentially the entire CPU arena is front-loaded on card2/GPU0's layers (GPU0 mapping brainfile.txt:10466). Card3/GPU1 instead receives most streamed experts and computes them on GPU. This predicts high CPU/idle GPU early and sustained storage/GPU activity late. The sampler agrees: 966 intervals with user CPU >=30% and no physical reads have zero card3 >50% samples. Of all card3 >50% intervals, 835/970 have positive physical read growth.

This is why equal GPU busy percentages are not the optimization target. Balance elapsed critical-path service, including CPU and storage, not arithmetic utilization alone.

Current HIP routing is explicit. E:43-48 forces nc_tc_ok false. E:3188-3191,3235-3258 sends host-resident misses to CPU and nonresident misses to GPU staging. STRATA_PCIE_COLD_PREFILL alone cannot override that logic. E:3407-3425 starts the CPU job; :3591-3614 joins it and adds its contribution.

Ranked experiments:

A. Profile actual CPU MXFP4 W1, W2, scalar activation, TLS reduction, spin, useful worker time, engine join and per-layer group lengths. The seven-thread pool creates six workers plus an async coordinator, with the coordinator executing worker 0 during run_groups; the engine thread and HTTP/runtime threads compete for the same allowed CPUs. CPU:611-623,687-760,1063-1101. Do not describe this as seven workers plus an eighth full compute worker.

B. Optimize CPU without changing expert placement. Predecode a row panel once into reusable thread-local FP32 scratch, process successive groups of the same expert before eviction, specialize full eight-token AVX2 groups, retain the present per-lane FMA and horizontal reduction order. Cache one 768/4096-wide row in about 3/16 KiB, not the entire expanded expert. Profile scalar std::tanh separately. Preserve its two BF16 roundings and CPU input order. AVX:19-25,162-200; CPU:92-96,815-826,944-954.

C. Investigate event-based parking of the engine join and bounded worker yielding. Avoid changing the approved CPU mask. Reevaluate the existing seven-thread setting against one alternate only with authorization. A speedup is real only if cycles saved exceed the lost useful parallelism.

D. Test an opt-in GPU staging route for large host-resident expert buckets, using the existing ping-pong buffers. Never enable TC on HIP to accomplish this. Gate the staging decision separately from the grouped kernel type. Select by measured total cost: CPU compute and exposed join versus host copy, H2D and GPU compute. Retain the CPU fallback for short/cold groups.

D is not automatically numerically neutral. AVX:174-200 accumulates channel positions modulo eight and uses hsum; GPU W1/W2 use different trees and GPU tanhf. A strict solution must emulate the original CPU dot order, activation and accumulation boundaries or prove byte equality. Otherwise D requires operator sign-off. Moving host-only experts into existing GPU kernels without that proof is not an exact-path change.

E. Only after measuring A-D, consider spreading the fixed arena budget across layers/cards. This could improve overlap but changes which experts run on CPU, promotion eligibility and therefore rounding. Treat it as a separate guarded experiment, not a free scheduling fix. Preserve promote=3 and the measured residency control.

2.2 Grouped GPU MXFP4

The cap is a correctness limit of the current kernels. G:5-9,17-31; K:4021-4025,4032,4074,4108-4121,4162; E:3159-3161,3485-3488. Raising only the host cap can drop tokens. nc_unit_test.cpp:1367-1385 pins this behavior.

Design a new gfx906 SIMT family, not a wider call to the existing family.

W1 initial variant: 128 threads, two wave64s, 16 rows per block, logical eight-lane reductions. Preserve blk = lane + 8*j, four packed words per block, the nested per-word FMA order in K:4081-4082 and XOR 4,2,1. Keep the existing clamped squared-ReLU and intermediate BF16 conversion. Start with group 16, then 32.

W2 initial variant: compare 128 and 256 threads, four/eight output rows, logical 32-lane reductions. Preserve blk = lane + 32*j, FMA order K:4169-4170 and XOR 16,8,4,2,1 through K:183-186. Do not collapse two logical warps into one 64-lane sum. HIP shim width defaults to 32, I:116-120.

Stage activations cooperatively into LDS. Example W1 strip: eight logical K lanes times eight BF16 values times 32 tokens = 4 KiB per word iteration. W2 equivalent = 16 KiB. Load coalesced, arrange as packed BF16 pairs with padded/swizzled row pitch, retain token order, measure bank conflicts. Double-buffer only where occupancy survives. A complete 32-token W2 panel of 1024 K elements would consume 64 KiB before metadata; do not allocate it.

For 32/64-token coverage, separate macro-group width from live accumulator count. Compare 16 and 32 FP32 accumulators/thread; a 64-token macro-group can share packed weights across multiple token microtiles in LDS instead of 64 live accumulators/thread. Maintain full- and tail-group paths. Reject spills and sustained occupancy collapse even when nominal weight traffic falls.

HIP weight decode is K:4063-4070 and :4151-4158, not the CUDA PRMT branch. The current d_e2m1_2x_reg already uses the register literal 0xC8643210, K:174-180. Compare:

1. Existing variable shift, signed magnitude and FP32 multiply by the block scale.
2. Packed nibble extraction plus v_perm_b32 byte LUT for {0,1,2,3,4,6,8,12}, then sign application and FP32 conversion. I:57-63 provides the permutation primitive.
3. Exact FP32 bit-pattern construction for the eight magnitudes and sign, retaining the current E8M0 scale treatment and exceptional values.

Benchmark in the complete dot kernel, not just unpack instructions. Preserve negative zero, scale=0 and any exceptional exponent behavior. Test all 16 nibbles and all 256 scale codes before accepting an alternative.

Preserve token identity and group bounds in resident, cold, peer and super-chunk dispatch. Extend the existing grouping planner with a separate supported SIMT variant and explicit capacity; never overload use_tc. Keep old width 8 as fallback and reference. Test counts 1,7,8,9,15,16,17,31,32,33,63,64,65 and long skewed experts. Include cold staging and mixed resident/CPU groups.

Persistent W1/W2 work queues are secondary. At 8192 tokens there is abundant work already. Test a queue of expert-row tiles sorted by stable expert/group addresses only if timing shows dispatch overhead or tail imbalance. A single persistent kernel cannot safely fuse W1 and W2 without a valid inter-block completion protocol. Keep a kernel boundary first.

W2 atomicAdd K:4181 is order-sensitive. Wider groups can alter the addition order even when each dot is identical. Validate individual expert contributions before their sum. A deterministic per-route partial buffer for a full chunk would cost 8192*10*768*4 = 240 MiB/card; tile it or reuse dead scratch if needed. A new deterministic reduction order is itself a rounding change unless it reproduces the accepted reference.

2.3 DP4A and numerical boundaries

Commit 478a4f1358 maps signed four-byte products to __builtin_amdgcn_sdot4(a,b,c,false), I:32-37. Its recorded 0/16384 mismatches establish integer primitive correctness only.

MXFP4 E2M1 is exactly representable as signed integers times 0.5*E8M0. The ACTIVATIONS are not int8. W1 reads BF16 latent values, W2 reads BF16 intermediate values. The large Q8_0 prompt GEMMs similarly use BF16 inputs widened to FP32.

Therefore:

MXFP4 x existing BF16 -> FP32: no exact general dp4a substitution.
Q8_0 x existing BF16 -> FP32: no exact general dp4a substitution.
Q8_0 x an already quantized Q8 activation: signed integer products are exact within block, but block-scale application and reduction order still matter.
Q4/Q8 x Q8: preserve each format's scales, zero-point corrections and reduction order. Q4_K is not this model's routed weight type.

Example: BF16 values 1 and 1/256 share a block. Symmetric int8 quantization using amax/127 rounds the second to zero. That changes the input, not merely its floating-point rounding. K:199-218 shows the existing quantization contract.

Even with integral operands, a block sum followed by one scale multiply need not match the baseline nested fmaf sequence. Integer exactness is not FP32 evaluation-order equivalence.

The existing Q8_0 GEMV already uses STRATA_DP4A at Q:397-432 for M<=6 paths Q:1517-1528,1654-1665. The S_K path K:4768-4847 is not the only call site in the engine. W1 reported SK=0 and KQ_exp=0. The committed instruction therefore has no demonstrated large-prefill gain.

Do not put a new activation-quantized dp4a path on the exact roadmap. A theoretical lossless decomposition of BF16 into exponent-binned integer fragments would also have to reproduce all original FP32 rounding boundaries; the added work and proof burden make that a poor first experiment.

2.4 Dense Q8_0

Verified route: nc_arch_policy.cuh:42-55 selects FP32 prefill on Vega20. K:1367-1379 dispatches KQ. Q:1561-1572,1698-1706 performs Q8_0 to FP32, BF16 input to FP32, FP32 GEMM and optional BF16 output. E:6008 skips BF16 dense caching.

KQ_lin=393 is a loader counter, not measured GEMM calls per chunk. Stacked weights increment by items.size(), E:2084,2136. GDP and DSA inputs can be stacked according to dtype, E:2156-2187,2221-2249. Count real calls, dimensions, dtype, transpose/stride, stack mode, elapsed time and table hit/fallback.

Priority 1: use the already committed KQ tuning hook. HEAD contains ba6695123b. Q:1567 and :1703 now call nc_tuning::launch for large FP32 KQ products. nc_rocblas_tuning.hpp:354-389 is opt-in and exact-keyed. Reuse tools/hip/tune_rocblas.cpp:263-301. Cover actual observed M values including partial tails; do not assume 8192 rows cover every call. Reject any solution with changed output bits unless approved. Ensure stock fallback is unchanged when the table is off.

Priority 2: eliminate repeated activation conversion for multiple projections sharing the same immutable input, where scratch lifetime permits. Verify stacked modes first. Compare a Q8_0 unpack kernel using 32 lanes per 34-byte block, aligned vector loads where safe, per-block scale broadcast and packed signed-byte conversion against Q:999-1006. Do not introduce unaligned wide loads across 34-byte boundaries.

Priority 3: prototype fused Q8_0 dequant plus FP32 GEMM on the dominant measured shape only. Start 64x64 output tile, 256 threads, 4x4 FP32 register tile/thread, K strip 32. Both widened operands require 16 KiB LDS per strip, 32 KiB double-buffered before padding. Cooperatively unpack Q8_0 weights and widen BF16 A, retain FP32 FMA and existing output rounding. Compare against the entire tuned dequant+SGEMM+cast chain. A fused kernel with a different K reduction is not automatically exact.

Priority 4: a small FP32 weight cache only if measured dequant time justifies it at fixed residency. Full-cache feasibility is poor. One fused GDP matrix costs 217.1 MiB; current post-load margins above the 512 MiB gate are only 418/452 MiB. Do not spend reserve as if free, nor double-count dequant scratch once cached. The present WY workspace aliases that scratch.

FP16, v_dot2_f32_f16 and v_pk_fma_f16 are separate sign-off research. BF16 to FP16 can overflow or underflow; dequantized Q8_0 weights need not be exactly FP16; FP16 output changes rounding again. A FP16-in/FP32-out variant reduces one risk, not all. No FP16 speed credit in this exact strategy.

2.5 DSA, sparse attention and WY

First candidate: tile several query rows per key load without changing a single query's reduction.

Current K:2726-2783 uses 128 threads for eight keys of one query, 16 lanes/key, four index heads. At mean depth this is approximately 492 million workgroups/chunk; at fixed 120k nearly 983 million. E:2710-2718 submits 32-row query tiles, 2048 score/topk calls per full chunk across eight DSA layers.

Compare four queries x 32 keys per block, with keys and queries loaded cooperatively into approximately 8+4 KiB LDS before padding. Keep the logical 16-lane dot, the eight-element scalar order, XOR 8,4,2,1, head order, fmax and fmaf exactly. Loop over key subtiles and reuse the query tile. This reduces nominal workgroup count 16x and key-load requests 4x; neither is a predicted wall speedup.

Second candidate: radix selection. K:2885-2944 launches one 256-thread block per query, four histogram scans, a greater-than scan and an equality scan. Only 32 blocks are active in each call, less than one per CU on a card. K:3123-3136's multi-block hist11 route is T==1 only.

Try increasing query tile to 64/128 only after measuring. FP32 score scratch at ctx 262144 grows from 32 to 64/128 MiB/card. Alternative: multiple histogram blocks per row, deterministic integer histogram reduction, retain the old final emit code and order. The current atomic emit order can affect both threshold ties and downstream online softmax. Comparing top-k sets alone is insufficient; compare ordered indices, selected scores, final attention and logits.

MQA: K:3174-3284,3600-3624 already processes 16 heads with a shared KV tile and one split for large prefill. Experiment with double-buffered 8-key LDS tiles and earlier index/KV loads while keeping the sequential softmax order. Never change topk 2048, KV precision, valid positions or online softmax partition without approval.

WY: retain the recurrence order and current sequential kernel. K:2282-2309 already defaults to persistent seq2. Profile prepare, Gram, factor, WU and state loop separately. NCX_WY_PROF exists but K:2262-2266,2338-2349 uses static event storage and synchronizes every profiled sub-batch. Validate per-device event ownership before relying on it in two-card execution; use it for diagnostics, not acceptance timing.

2.6 Scheduling, streams and graphs

The router already runs before the mixer on the pre-mixer shortcut, E:6615-6624. Shared FFN is queued before the host waits, E:6652-6656,6682-6688. Do not propose moving it earlier without tracing this existing overlap.

E:2897-2918 copies routing IDs, weights and the full FP32 latent image before ev_router. Per full chunk this is 689.5 MiB over 28 layers, of which 672 MiB is latent data. The GPU1 layers with no CPU work should not need that host latent image. Separate route-ready from latent-ready events. Submit IDs/weights first, form buckets and begin reads while the mixer runs, request latent transfer only where host work exists. Preserve the shortcut data and do not read a host buffer before its event.

Separate staged read, repack, copy submission and compute. E:2428-2436 currently allocates two vectors and converts MXFP4 block layout per streamed expert. Reuse bounded buffers, measure conversion and allocation independently, retain exact nibble order. E:3490-3568 already has two staging buffers; a single host thread waits for prior compute before refilling each. Separate host-buffer reuse after DMA from device-buffer reuse after compute. Add bounded read-ahead only where measurements show a critical path.

Consider raw MXFP4 upload plus exact device repack/fused load swizzle if CPU conversion is material. Avoid transferring a second copy, and test raw versus OCP layouts exhaustively.

Cross-card pipeline: card2 processes chunk i+1's first 20 blocks while card3 processes chunk i's last 20. Each card retains ordered GDP state and DSA append order. No independent time-axis split of attention. The current outer GPU loop and source-stream sync at E:6582-6605 prevent sustained concurrent card execution.

Start with two single-owner stage workers and a bounded handoff. Preserve per-device streams/events, per-layer promotion order, absolute KV positions and final commit order. Do not share the existing mutable CPU pool, host staging, stats, dequant scratch or promotion descriptors between concurrent owners without an ownership protocol. No checkpoint may observe partial later-chunk state. Poison and drain both stages on failure.

One extra 8192-row carrier is 288 MiB; a second entire scratch set is not implied. First attempt reuse of the existing separate per-card carriers with an explicit copy-completion fence. Add a ring only when the dependency diagram requires it. Streaming transfers from NVMe and concurrent CPU expert jobs may compete for the same seven logical CPUs; ideal overlap assumes they do not.

Graphs last. E:6661 restricts the existing GDP segment graph to chunk<=6. A prefill graph would require fixed-address, fixed-shape segments between dynamic boundaries, not replaying host file reads or dispatch. Reuse hip/nc_lbench.cu:1-4,37-66 for launch and 64 MiB read calibration. Even 4096 launches at an illustrative 10 microseconds each would account for only 41 ms; measure actual queue gaps before building graph plumbing.

3. Gains and measurements

3.1 Single-lever arithmetic

Assume a stage of x seconds is independently sped up r times. New wall = 76.848 - x*(1-1/r). These are examples, not measured forecasts.

Lever                 Assumed x     r       Saved s    Result tok/s
High-CPU idle subset    26.0       2.0       13.00         128.3
GPU MoE                 17.5       1.5        5.83         115.4
Dense                   12.5       1.3        2.88         110.8
Indexer                  6.5       2.0        3.25         111.3
Attention/WY             3.0       1.5        1.00         108.0
Storage service          8.12      2.0        4.06         112.5

The 26 s is a sampler association, not a measured CPU join timer. The GPU stage estimates are CT:28-31 midpoints. Storage service may already overlap all other rows. Never add nested or concurrent timings.

Even deleting the entire nominal 31.3 s neither-busy wall gives only approximately 180 tok/s. Deleting the modeled 8.12 s storage service gives 119.2 tok/s. Exact 400 requires improvement on both CPU and GPU stages.

At fixed expert distribution, width 8->32 cuts the perfectly packed weight-load term by 75%. To give 1.5x stage speed, at least 44.4% of the original time must scale with that term. If unpack, activation loads and row reductions dominate, widening alone will miss.

Super-chunk S=16384 reduces 15 large visits to eight. Even if read volume scaled exactly with visit count and the entire 8.12 s were exposed, this saves 3.79 s/chunk, giving 112.1 tok/s. Additional gain must be demonstrated through other mechanisms. It may also lose CPU overlap.

3.2 Combined schedule estimate from recorded samples

Recomputation method for reproduction from W1/l9a_120k_gpu.csv:

Identify intervals with eng_user_pct>=30 and no change in eng_read_bytes_mib. Join intervals separated by at most four seconds and discard groups shorter than ten samples. This produces 15 high-CPU phases. Use the first subsequent card3_busy>50 sample within each period as an approximate stage boundary. Stop the last period at elapsed 1127 s, near measured TTFB.

Start row / first card3 row:
7/99, 172/262, 337/421, 493/570, 640/716,
791/868, 939/1015, 1087/1170, 1240/1321, 1397/1472,
1543/1619, 1693/1766, 1840/1916, 1992/2067, 2138/2190.

First 14 whole periods average 39.68 s before the card3 boundary and 36.43 s after. This is much closer to balanced elapsed service than the 18.1/42.7 GPU-busy percentages suggest.

For each period i with observed durations A_i and B_i, simulate one producer and one consumer:

producer_finish += a*A_i
consumer_finish = max(consumer_finish, producer_finish) + b*B_i

a,b are residual fractions of the original stage time, not speedup factors. This model ignores contention, additional handoff, checkpoint and scheduling overhead. It is deliberately optimistic.

Residual A   Residual B   Replayed s/120k   tok/s
1.00         1.00              624.5         192.2
0.72         0.80              471.0         254.8
0.65         0.75              439.0         273.3
0.50         0.50              312.3         384.3
0.45         0.50              294.4         407.7
0.42         0.48              281.3         426.5

Using the end of the high-CPU period instead of first card3 activity as the stage boundary changes the no-optimization estimate to 176.3 tok/s. At residual 0.45/0.50 this alternative gives only 354.8. The true cut must be measured before relying on the 400 scenario. The promising 407.7 case has only 5.7 seconds of slack over the entire turn.

The useful conclusion is that a two-stage pipeline is plausible for 150, approximately 25-35% stage service reductions plus overlap are needed for 250, and approximately halving both complete stages plus overlap is needed for 400.

3.3 Measure first

A1 STRATA_NC_STREAM_STATS is committed, not present in the W1 binary. W2:133-140.

A1 meanings at E:2393-2416,3740-3743,6515-6524,6806-6809:

- read_bytes is logical streamed blob bytes, not /proc read_bytes.
- cold_read_ms includes allocation, reads and repack.
- promo_read_ms is inside promo_ms.
- h2d_copy_ms times host submission, not DMA completion.
- router_sync_ms includes GPU work preceding ev_router, not necessarily GPU idle.
- cpu_join_ms measures remaining wait after concurrent work, not total CPU cost.
- The printed line is per forward call. Most counters accumulate since request reset, not per internal 8192 chunk.

The A1 read_share_pct is active host-call time over wall, not exposed storage stall. Distinguish all three: physical volume, host service time and uncovered critical-path delay.

Required next diagnostic, opt-in and low perturbation:

1. Per card, internal chunk, block, CPU monotonic start/end of route wait, grouping, file allocation/pread/repack, CPU issue/completion/join, cold-buffer wait, promotion, handoff and final drain.
2. Per-device stream events around dequant, A conversion, SGEMM, C cast, GPU resident W1/W2, cold W1/W2, H2D, D2H, DSA scores, radix, MQA, WY prepare/Gram/factor/WU/state.
3. Collect events at natural synchronization points, not after every kernel. Keep separate streams and device clocks separate; correlate with host markers.
4. Per layer: distinct VRAM/CPU/streamed IDs, assigned rows, count histograms, actual grouped width, cold batches, blob reads, H2D bytes, promotions and duplicate transfers.
5. CPU: task-clock, useful time by phase, spin/yield and TLS merge. GPU: generated ISA, VGPR/SGPR, scratch spills, LDS, active waves, HBM/L2 traffic and barrier/atomic stalls where a compatible counter tool exists.
6. Measure timing-enabled versus disabled control. An intrusive trace is not a speed result.

Existing tools: nc_lbench.cu, Q8_0 table producer, nc_unit_test.cpp:37,202,346,383,927,1272,1367 and tools/nemochonk_quality_gate.py:94,750-760. No duplicate benchmark framework is needed.

AMD HIP event documentation: https://rocm.docs.amd.com/projects/HIP/en/latest/how-to/hip_runtime_api/multi_device.html. Current documentation was available, not version-matched 6.1.0; rocBLAS documentation query had no matching 6.1 entry. The dispatch statements here come from project source. Validate new runtime behavior against the actual 6.1.0/xnack libraries, not ROCm 7. AGENTS.md:105-128.

4. Ranked roadmap

All proposed experiments are recommendations, not changes to the operator's regime. Use paired control/candidate comparisons unless the already authorized plan specifies otherwise. Keep the approved regime, model, context, KV, promote, CPU mask, memory limits and applicable window rules. No default changes. No quality relaxation.

Milestone       s/8192    s/120005    Saved vs baseline
150              54.61      800.03          22.23
250              32.77      480.02          44.08
400              20.48      300.01          56.37

Milestone 1: 150 tok/s

1. Complete A1 measurement and add the missing phase ownership evidence. Reproduce the effective 8192 control and validate the stage boundary hypothesis.
2. Investigate CPU saturation and the skewed arena allocation. Optimize existing CPU math and reuse before changing CPU/GPU placement.
3. Measure opt-in FP32 table coverage and bitwise parity. Run the existing super-chunk identity and 2x tests, but do not assume their gain.
4. Prototype the two-card pipeline at unchanged chunk and arithmetic where actual timelines show enough independent work.

Go if the trace shows more than 22.2 s/chunk of recoverable work or safe concurrent service, then confirm actual 120k pp>=150. No-go on a CPU-only schedule that leaves charged CPU work near 270 CPU-seconds/chunk and no safe path to reduce it.

Milestone 2: 250 tok/s

1. Land the demonstrably exact overlap path, if viable.
2. Run GPU grouped 8 versus 16, then winner versus 32 with fixed residency and matching routes. Compare W1 and W2 separately. Reject nonzero spills that erase stage gains, or group/tail parity defects.
3. Optimize CPU MXFP4 and file conversion; test host-resident GPU staging only under the exactness gate.
4. Measure DSA 4-query/32-key score tile and wider radix row batch at real depth. Retain only gains exceeding repeat spread.

Go if measured end-to-end stage service approaches the 0.72/0.80 replay case, including actual overlap overhead, and CPU demand fits 229.4 CPU-seconds/chunk. Confirm at 120k. An attractive individual kernel result is not sufficient.

Milestone 3: 400 tok/s

1. Drive dominant GPU expert tiles toward 32/64 token reuse with activation sharing. Test persistent queue only on measured imbalance.
2. Tune the dominant GDP dense shapes and evaluate fused FP32 dequant only against the tuned complete chain.
3. Remove remaining exposed CPU joins, storage/repack delays and DSA selection stalls. Add bounded parallel reads only when queue-starvation evidence justifies them.
4. Rebalance stages using measured completion time. Target approximately 18 s of service per full chunk per card, with enough slack for fill, drain, tail, host and DMA interference.

Go only with measured 120005-token pp>=400, cached=0, ctx=262144, BF16 KV, identical accepted quality, memory gates and reproducible warm controls. If the measured critical path remains above 20.48 s or unchanged CPU work exceeds 143.36 CPU-seconds/chunk, report the remaining bound rather than projecting a win from nominal TOPS.

Quality and safety gates at every milestone

- Warm same-prompt temp-0 reproducibility before comparisons. Investigate baseline nondeterminism, including CPU work assignment, GPU atomics and ordered top-k selection. Do not automatically waive a failed SHA.
- Compare intermediate expert outputs, ordered routed/DSA indices, BF16 boundaries, FP32 accumulators, logits and greedy tokens wherever available.
- Existing quality runner bars are additional checks, not permission to introduce rounding or activation quantization. No FP16 or changed reduction order without operator sign-off.
- Keep context, KV precision, top-k counts, full routing and recurrence. No token skipping or approximate attention.
- Record peak VRAM per card, VmHWM, RSS, min available, system swap, engine swap, scope peak, clock and fault state with every speed.
- Keep 512 MiB post-load headroom, existing W4 and fault gates. W1 reached its 22 GiB cgroup peak despite zero engine swap. Extra pinned RAM is not free.

5. Disagreements and gaps in existing designs

5.1 Compute-track design, CT

CT:9-14. Good anchor, but 77.4 s is whole-leg time. Use 76.85 s for pp targets.

CT:16-21. Projection FLOPs and depth-dependent scores need distinct accounting. Do not count DSA score work in the trunk and again as a separate stage. Main WY products exceed the quoted 0.65 TFLOP.

CT:27-36. Neither-busy wall is not automatically router, storage or card starvation. The sampler shows substantial CPU occupancy and zero reads during most of it. Card2's low GPU utilization is consistent with CPU-side service, not necessarily an idle first stage.

CT:44,68. S=4096 is not a valid super-chunk for the current 8192 control. S=8192 is the identity-width case. The first true doubling is 16384, already reflected in W2:309-322.

CT:46,56,65. The KQ hook is now committed at Q:1567,1703. Do not implement it again.

CT:47-48. The HIP unpack branch is K:4063-4070. Width is a hard kernel capacity. Exact integer weights do not make BF16 activations integral. Remove dp4a from the exact large-prefill speed forecast.

CT:49. The proposed 1.40x inference from utilization sums is not a scheduling bound. Reconstruct the two serial stage service times. Their measured proxies are materially better balanced than the busy percentages suggest.

CT:50-51. Router synchronization and CPU join savings are unmeasured; the CPU term may be substantially larger than 2-5 s. CPU pool implementation is six worker threads plus async coordinator at the configured seven, CPU:618-622.

CT:54. The 2.943G block cache parameter total does not reconcile with the nominal shape sum of 3.385G including router. Obtain a resolved per-tensor dtype/shape ledger. The general conclusion that full caching is infeasible remains correct.

CT:87-94. A1 is per forward with request accumulators. It does not establish uncontended stage times or DMA durations.

5.2 Layer-major super-chunk, SC

SC:36-59,559-583. Historical residency and inferred D(S) do not transfer to b9. The 171 figure is an older streamed subset. Use actual distinct IDs, not physical storage equivalents. A one-point saturation fit is not a validated prediction.

SC:154-173. The design reduces wait count, but postponing the single route-ready event until the end of a much larger visit can also delay CPU work. Count wait duration, CPU overlap and the time to first useful cold transfer, not only number of waits.

SC:178-181. The generalization that every nonresident expert goes to GPU is wrong for arena-resident misses on HIP. E:3235-3258 is decisive.

SC:208-249,325-337. Recount the actual implementation, not just the design table. E-live:68-75 and SI:61-72 include d_groups, giving 63856 B/token. At 8192 this is 498.875 MiB/card, at 16384 997.75 MiB/card gross. The incremental carrier over the existing 8192 allocation is about 498.875 MiB/card, approximately 11.18 slot-sets before rounding and other allocations. Do not subtract the allocation again after cudaMemGetInfo. SI:90-95 already recognizes this.

SC:357-388. Atomic routed accumulation is not the only reproducibility concern. CPU dynamic work assignment and TLS reduction, ordered DSA threshold emission, promotion event readiness and changed CPU/GPU placement can also affect results. Keeping attention subshape constant is necessary, not sufficient, for bitwise equivalence.

SC:636-655. The S=8192 prediction of 170-240 tok/s was made against a 1024 base. It cannot be applied as uplift over today's actual chunk 8192. The 353 MiB/s wall rate is not a demonstrated drive ceiling.

SC:660-666. Cross-card pipelining deserves early design work because storage-only super-chunk savings are limited and the recorded phases show unusually useful overlap potential.

Uncommitted implementation, separate from the design:

The latest snapshot inspected reads each cold expert once before emitting its groups, E-live:3707-3722,3741-3742. An earlier in-progress snapshot repeated reads per segment; that was corrected during this review. Do not attribute that old defect to the later file.

Remaining checks, unconfirmed static analysis:

- E-live:3586-3593,3638-3659,5729 uses one pinned h_sc_groups buffer for successive asynchronous copies. Verify host reuse is fenced; device stream ordering alone is not proof the host may overwrite the source.
- E-live:5598,7420-7435 similarly reuses h_emb_stage across embedding subwindows. Verify completion before host overwrite.
- E-live:3780-3806 runs CPU windows synchronously after GPU submissions, unlike HEAD's early async launch. SI:96-98 acknowledges the lost overlap. Its cpu_join_ms includes the synchronous CPU run, so comparing that field directly against HEAD's remaining async wait is misleading.
- Verify S==Tmax does not change placement, group scheduling, CPU execution mode or promotion cadence enough to invalidate the identity claim. Identity width is not proof of identity execution.

These line numbers refer to a changing working tree. Recheck the final commit before implementation decisions.

5.3 Bundled window plan, BW

BW:43-83,430-435. The 30B active parameter and 60 GFLOP/token premise is obsolete. The shape calculation is about 11.3 GFLOP/token of useful prefill work at average depth. The conclusion that dp4a is mandatory does not follow.

BW:60-73,100-117. Whole-wall read rate is not device bandwidth. Wider grouped expert kernels reduce GPU-side logical weight rereads, not the once-per-expert file reads in HEAD E:3504-3537. They should not be judged primarily by read_bytes/token.

BW:144-178. The dp4a primitive is valid and useful for existing quantized paths. It is not an enabled Q8_0 large-prefill acceleration. gfx906 already has an explicit FP32 architecture classification in nc_arch_policy.cuh:42-55; a generic arch-class patch must identify a remaining misdispatch first.

BW:323-339. Busy-share threshold alone cannot prove compute versus read bound on a CPU/GPU hybrid with sequential layers. W1's high-CPU/no-read intervals directly demonstrate the omitted third case.

BW:385-408. The fixed three-cycle cumulative regime and the 120k speed probe are different measurements. tools/nemochonk_benchmark_regime.py:505-521,626-629,993-1004 appends prior turns and checks prompt+generation against context. Three 120k cumulative blocks cannot fit ctx 262144. Do not shorten the regime or claim it passed. Oracle/operator must reconcile the full-regime context separately without changing this 262144 speed target.

BW:411-424. Some baseline and unknown statements are historical. The measured 120k W1 leg now exists. W2:440-451 also explicitly records that super-chunk logits/KL are not collectable as designed. Its authorized token/needle substitute is a test policy, not proof of FP32 bitwise equivalence.

The RTX comparison is real but not comparable at face value. docs/NEMOCHONK.md:152-155 reports 1948.69 tok/s pp4K on two RTX 3090s, ctx 32768, Peer-Direct, 99.9% VRAM hit, eprof=1. Our measurement is a 120k request, ctx 262144, split blocks, 59.4% hit, eprof=0. It is an existence proof for a different execution regime, not an 18.3x same-work kernel gap.

6. Open questions for Oracle

1. Does the reconstructed front-loaded arena allocation explain the measured high-CPU phases? Require per-layer CPU/VRAM/streamed task counts and CPU runtime before assigning savings.

2. What is the exact numerical contract for moving a CPU expert to GPU? Is CPU-order emulation mandatory, or may an explicitly signed-off GPU reference replace it? Without approval retain present assignment.

3. Can the current CPU worker scheduling, W2 atomic adds and DSA emit order pass warm repeated logits SHA? If not, which reference execution order must be made deterministic before optimizing?

4. Can a two-stage pipeline use separate card-local carriers without an extra full carrier, preserve promotion readiness and checkpoint semantics, and safely share the seven-CPU mask? What measured overlap invalidates the proposed schedule?

5. Can the super-chunk identity arm retain async CPU execution and prove pinned H2D source ownership? Are the host reuse checks above resolved in the final commit?

6. Which exact FP32 GEMM solutions match the control output bits on actual GDP, shared, DSA and partial-tail shapes? Is the reported table hit rate weighted by stage time rather than call count?

7. Does DSA require identical ordered top-k IDs in addition to scores and selected set? The current online MQA order suggests yes.

8. Can diagnostic logits capture be added without changing arithmetic or the approved regime, given W2's unavailable C4? Token equality alone cannot certify exact rounding.

9. How should the cumulative three-cycle final benchmark be reconciled with the 262144 context target? Preserve the fixed regime until the operator explicitly decides.

10. What is the go/no-go when the measured CPU-demand floor or slowest pipeline stage excludes 400 despite successful kernel microbenchmarks? Recommend reporting the measured bound, not authorizing lossy math by implication.

TOP 5 FINDINGS
1. 761 of 919 neither-busy intervals show zero reads and >=40% whole-machine engine CPU: approximately 26 s/chunk of CPU-associated GPU idle.
2. The host allocation exactly fits ten full early MoE layers plus 69 experts of the eleventh, leaving GPU1's 5152 non-VRAM experts streamed; this explains much of the card asymmetry.
3. Useful prefill work is approximately 92.7 TFLOP/chunk; 400 needs 4.52 TFLOP/s, not the older 24 TFLOP/s estimate.
4. DP4A is not an exact replacement for BF16 activation products; prioritize CPU reuse, wave64 FP32 grouped tiles, activation reuse and the committed FP32 tuning hook.
5. Ideal observed-phase replay gives 192 tok/s from overlap alone and 384 after halving both stages; 400 needs still deeper service reductions with verified exactness and memory headroom.
