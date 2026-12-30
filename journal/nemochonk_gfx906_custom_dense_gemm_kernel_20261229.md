NemoChonk custom gfx906 dense prompt GEMM, 2026-12-29

Compile-only prototype. No GPU execution, timing, service contact, engine changes or commit. Runtime correctness and any speedup are unverified.
Branch nemochonk-merge started at 0131576af5; concurrent docs moved HEAD to 84d8e9b0f7. The KQ, engine and tuner sources did not change between them. nc_engine.cu matches 8c93e80d98.
K = tools/hip/nc_dense_gfx906.hip; B = tools/hip/build_nc_dense_gfx906.sh; E = engine/src/nemochonk; Q = E/nc_kquant_kernels.cu.
P = journal/nemochonk_fp16_prompt_gemm_implementation_plan_20261229.md; D = journal/nemochonk_dense_prompt_gemm_gfx906_design_20261229.md.
S = journal/nemochonk_gfx906_prefill_kernel_strategy_astra_20261229.md; G = journal/nemochonk_quality_gate_design_20261229.md.

Why hand-written HIP, FP32 output
P:44-104 reports 49,744 dot2 and 174,112 mix instructions across HHS, but already predicts 1.96 MAC/arithmetic instruction for its half-output picks at M=8192. HSS float-output picks are 1.00. These are static picker estimates, not a dispatch trace (run/nc_rocblas_f16_contrast.py:10-15,23-35). The alternative-library journal was absent at review.
Target that HSS gap directly without rebuilding Tensile or rounding C through half. No claim over HHS. The related RDNA2 kernel unpacks other weight formats and its dispatcher excludes gfx906 (E/ncx/ncx_hip_gemm.cuh:590-646,720-745); this one consumes the existing dense buffers.

M=8192. W[N,K], A[M,K] contiguous half; C[M,N] contiguous float = A W^T, alpha=1 beta=0. K:66-111,130-134; tools/hip/tune_rocblas.cpp:271-295,423-442.
N x K           calls/chunk    TFLOP/chunk
18528 x 3072         32          29.841
12288 x 3072          4           2.474
3072 x 12288          4           2.474
3072 x 4096          36           7.422
3072 x 1536          32           2.474
4096 x 3072          36           7.422
Estimated 144 calls, 52.107/55.458 TFLOP = 93.96% of projection FLOPs, 95.20% of Q8_0. Formula 2*M*N*K*calls. D:47-84, P:78-93, S:82-106. Not a time share measurement.

Kernel and offline checks
K:14-63,67-101: four wave64s per 128x64x16 workgroup. Each lane keeps 8x4 independent FP32 sums. Aligned A/W loads of 16/8 bytes feed transposed packed pairs at padded LDS pitches 132/68 words. Prefetch the next strip in registers while computing the current one; alternate two 6,400-byte panels with a block barrier. No split K or atomics. GDP's final 32 columns duplicate valid W rows for discarded lanes; no out-of-bounds loads and no early exit before barriers.
K:30-32,47-54,85-92: bounded 32-bit byte offsets, eight scheduled pairs in the steady loop, one rolled pair in the drain. In compile trials unrolling both loops without the scheduling barrier used 73 VGPR; forcing four waves there spilled 10 VGPR. The final combination fits without spills. Direct bit-casting of vector subscripts previously repeated operand zero in this compiler's ISA. K:42-45 materializes the word; B:48-66 checks 32 distinct 8x4 operand pairs per group.
Command from repo root: tools/hip/build_nc_dense_gfx906.sh
PASS (exit 0). B:8-39 uses ROCm 6.1.0 clang++, -O3, gfx906, GCC 15 and the pinned include path. It extracts the actual executable's .hip_fatbin; never starts the program.
Generated evidence prefix F = tools/hip/build-nc-dense-gfx906/nc_dense_gfx906 (ignored, reproducible).
F.ldd:2-3 resolves /home/srcds/rocm-gfx906-xnack/lib/librocblas.so.4 and /opt/rocm-6.1.0/lib/libamdhip64.so.6. Direct rocBLAS, no hipBLAS dependency.
F.notes:26-44: gfx906, wave64, 256 threads, LDS 12,800 B, 64 VGPR, 20 SGPR, zero private bytes and register spills. Estimated cap min(floor(65536/12800),floor(256/64)) = 4 workgroups/CU, 16 waves/CU or 4/SIMD, not measured occupancy. See journal/nemochonk_wider_mxfp4_implementation_plan_20261229.md:45-47. Do not equate 16 waves/CU with 16/SIMD or apply the external 55/86% FMA curve to this GEMM (journal/nemochonk_upstream_github_mining_20261229.md:180-192).
F.isa:124-443,455-496,515-564: 288 static v_dot2_f32_f16 (256 steady + 32 drain repeated eight times), no scalar/mix MACs, 27 ds_read_b128, two static barriers, eight global_store_dwordx4. 2 MAC per dot instruction, not per cycle or per all instructions; useful GDP rate 2*18528/18560 = 1.997 after padding. LDS latency, barriers, noncontiguous row fetches and clock limits may erase the advantage.

Conditional wall estimate, not a result
P:113-118 quotes card2 microbenchmarks 9.5703 vs 3.9696 TMAC/s (2.41x), not GEMM throughput. P:189-205's 3-6% / 110-114 tok/s is the library D-a estimate, not additive. S:40-68 records 106.6 tok/s at 120005 tokens and 76.85 s per equivalent chunk. D:13-20,307-315 estimates 13-19% dense wall.
If covered chains take their FLOP share of dense time and improve r times versus today's FP32 path, saved fraction f = (0.13 to 0.19)*0.9396*(1-1/r); rate = 106.6/(1-f). r=1.30: 2.8-4.1%, 109.7-111.2 tok/s. r=1.60: 4.6-6.7%, 111.7-114.2. r=1: zero. Tail fallback, overlap and conversion costs reduce coverage. A microbench win versus HSS alone does not establish r.

Future GPU window only, not run
Window owner must authorize the device, verify the Radeon VII mapping and attach per-leg memory/fault monitoring first. From the repo root, after the build above (environment: journal/start_dflash2_probe_window_20261227.sh:206-209):
    unset CUDA_VISIBLE_DEVICES
    export LD_LIBRARY_PATH=/home/srcds/rocm-gfx906-xnack/lib:/opt/rocm-6.1.0/lib
    export HSA_OVERRIDE_GFX_VERSION=9.0.6
    bin=tools/hip/build-nc-dense-gfx906/nc_dense_gfx906
    HIP_VISIBLE_DEVICES=0 "$bin" --check
    HIP_VISIBLE_DEVICES=1 "$bin" --check
Only after both checks pass and timing is approved:
    HIP_VISIBLE_DEVICES=0 "$bin" --compare
    HIP_VISIBLE_DEVICES=1 "$bin" --compare
K:136-202,231-258: identical seeded half inputs versus atomics-off rocblas_gemm_ex(T,N,N,M,K), FP32 compute/output; poison C, verify the guard, full-output finiteness and differences, and FP64 edge samples. Exact integer smoke cases M=128 N=96 K=16/32/48 exercise the half-tile and panel reuse. All six full shapes require relative L2 <=1e-4 and max absolute error <=1e-3*max(max_abs_ref,1e-3), as in tools/hip/tune_rocblas.cpp:143-160. Stop on any failure.
K:203-223: --compare repeats validation, then two warmups per arm and mirrored HSS/custom/custom/HSS batches of three via HIP events per full shape. Record both directions, weight by calls, and keep conversion costs separate. Max explicit buffers: 735.6 MiB device and 1314.6 MiB host on GDP, excluding runtime/workspace (K:139-154). Log RSS/HWM, min available, swap, per-card VRAM, clocks, resets and boot confounds. Do not use a server PID as this process's memory sample.

Integration and quality, proposed only
Keep E/nc_arch_policy.cuh:42-55 unchanged. Gate off by default, gfx906 + Q8_0 + fp32_pf only, these six shapes at M=8192, not decode, routers or odd tails. Check layout, alignment, capacity and dimensions before dispatch. Unsupported cases including M=5317 retain current routing (S:68-70). Treat actual launch or asynchronous errors as failures, not silent fallback.
In Q:1543-1585 and 1680-1717, preserve scratch checks. Reuse nc_dequant_to_f16 and k_kq_bf16_to_f16 (Q:999-1012,1435-1438) on the same stream. W then A then aligned FP32 C needs NK+MK+2MN half units; use k_kq_f32_to_bf16 (Q:1019-1022) or write directly to the existing float destination. No new persistent allocation; do not shrink shared WY scratch (E/nc_engine.cu:5998-6022). Verify dispatch counts and compare the entire chain against current FP32, not just HSS.
FP16 rounds dequantized weights (normal relative error up to 2^-11); BF16 values outside half's normal range can lose precision below 2^-14 or overflow above the finite range 65504. Dot pairing changes FP32 summation. No FP16 C limit or extra C rounding. Probe actual inputs before conversion and outputs for NaN/Inf, range and underflow, especially K=12288. Reject nonfinite or unsafe conversions; never clamp.
Rule 72 requires explicit operator waiver and before/after quality sign-off for this rounding change. Preserve warm same-arm reproducibility checks and investigate failures. Use the approved WikiText/full-vocabulary PPL, both KL directions, top-1 and functional gates with a repeated warm control (G:15-38,164-181,195-234; design thresholds are provisional). Prove hits: G:337-341 uses 4096 rows, so an 8192-only whitelist would silently test the control. Require an approved matching-size quality dispatch or matching corpus run. Only then consider the existing mirrored 8k/16k/120k protocol with identical residency and memory gates (D:322-348). No promotion or quality approval implied.
