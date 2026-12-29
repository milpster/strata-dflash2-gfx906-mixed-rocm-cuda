NemoChonk prefill compute-track design, 2026-12-29 (rev 2, Oracle defects 1-6 fixed)
Read-only design lane. No code edit, no build, no boot, no prod call. Repo /mnt/srcds/land-nemochonk/merge, HEAD 7c720a12aa.
Working tree carries uncommitted STRATA_NC_STREAM_STATS instrumentation in nc_engine.cu/nc_engine.hpp (+157/-12); nc_engine.cu line numbers below are the working tree, other files are HEAD.
Goal: raise NemoChonk prefill on 2x Radeon VII gfx906 from the measured 106.6 tok/s at 120k (l9a, chunk 8192) toward 400+ tok/s.
Every number is measured (source named), a code fact (file:line), or arithmetic labelled EST.

1. PER-STAGE COST RANKING AT 120k, CHUNK 8192

Anchor (measured, out/nemochonk_window_20261229_prefill_config_bundle_w1/legs_table.csv l9a_120k):
  pp 106.6 tok/s, 1134.8 s for 120005 tokens = 14.65 chunks, wall 77.4 s/chunk.
  read 243.6 GiB = 16.63 GiB/chunk, 2.08 MiB/token, 219.9 MiB/s wall-equiv, read share 10.5% of wall (parallel IO design 3.3).
  GPU busy (l9a_120k_gpu.csv, 2272 samples, 50% threshold): both >50% 1.3%, only card3 41.4%, only card2 16.8%, neither >50% 40.5% (920 samples, 31.3 s/chunk), both exactly 0 37.9%.
  Union-busy (at least one card >50%) 59.5% = 46.0 s/chunk. Mean-busy sum 42.7 + 18.1 = 60.8% (card3 42.7%, card2 18.1%); that sum is not a union.
  card2 is busy 18.1% = 14.0 s/chunk and idle 81.9% = 63.4 s/chunk; card3 busy 42.7% = 33.0 s/chunk. Cards run sequentially per chunk (nc_engine.cu:6582-6605, sync :6591-6596).

Model arithmetic (EST, GGUF metadata + nc_config defaults; H=3072, R=3, 40 blocks = 32 GDP + 8 DSA, 28 MoE + 4 Dense, 512 experts top-10, latent 768, inter 4096, dense hidden 12288):
  dense trunk (non-routed) ~3.58 GMAC/token = 7.2 GFLOP/token = 58.7 TFLOP/chunk
    GDP attn 1.96 GMAC/token (32 blocks), Dense FFN 0.30, MoE shared+latent 0.84, DSA attn 0.23, DSA indexer 0.25 (O(pos), avg pos 60k)
  routed MoE ~1.76 GMAC/token = 3.5 GFLOP/token = 28.8 TFLOP/chunk (28 layers x 10 experts x 2x768x4096)
  total ~10.7 GFLOP/token = 87.6 TFLOP/chunk; at 106.6 tok/s = 1.14 TFLOPS effective vs 2x13.4 TFLOPS FP32 peak = 4.3%.
  Sparse attention ~2.2 TFLOP/chunk (16 Q heads x 256 dim x topk 2048 x K,V x 8 DSA layers); GDP WY ~0.65 TFLOP/chunk.

Ranking (EST s/chunk unless marked MEASURED; shares of 77.4 s wall):

| rank | stage | s/chunk | share | basis |
|---|---|---|---|---|
| 1 | non-GPU wall: reads + router sync + CPU join + card handoff + card2 starvation | ~31.3 | 40.5% | MEASURED neither >50% 40.5% (920/2272); read share 10.5% MEASURED = 8.1 s; remainder ~23 s EST |
| 2 | MoE routed grouped MXFP4 (8-token cap, float nibble unpack, 128 thr) | 15-20 | 19-26% | EST from 28.8 TFLOP/chunk at ~1.5-2 TFLOPS; 8-token cap nc_grouped_tokens.hpp:28-30, kernel nc_kernels.cu:4008-4112 |
| 3 | dense trunk GEMMs (FP32 SGEMM + dequant, 393 KQ linears/chunk) | 10-15 | 13-19% | EST from 58.7 TFLOP/chunk at ~4-7 TFLOPS; fp32_pf path nc_kquant_kernels.cu:1535-1568 |
| 4 | DSA indexer score + topk (O(pos), 8 layers) | 5-8 | 6-10% | EST from ~4 TFLOP/chunk at ~1-2 TFLOPS + radix topk; nc_kernels.cu:2726, :2885, :3100 |
| 5 | sparse attention + GDP WY | 2-4 | 3-5% | EST from ~2.9 TFLOP/chunk; nc_kernels.cu:3560, :2803-2814 |
| 6 | expert reads (streamed + host-only) | 8.1 | 10.5% | MEASURED read share; 16.63 GiB/chunk, 219.9 MiB/s wall-equiv |
| 7 | card2 starvation (structural, inside rank 1) | gap ~19.0 | ~24.6% | MEASURED card2 busy 18.1% (14.0 s), idle 81.9% (63.4 s); gap to card3 share (42.7-18.1)% x 77.4 = 19.0 s |

Notes:
  - Ranks 2-5 sum to ~32-47 s/chunk, consistent with MEASURED union-busy 46.0 s/chunk. The split between them is EST until A1 stage timers exist.
  - promote=0 cuts read 21-24% but is 10-21% slower at chunk 8192 (l7a 78.8 vs l5a 87.7 at 8k; l7b 82.7 vs l5b 105.0 at 16k, legs_table.csv). Host-only rises 3549 -> 5205 (b9 vs b7 load lines) and on HIP use_pcie_cold requires nc_tc_ok (false, :3189), so host-resident cold experts always go to the CPU pool. This is the strongest evidence the wall is not read-bound.
  - 400 tok/s needs 3.75x. Read alone cannot give it (I/O ceiling 577 tok/s, read share 10.5% at 120k, parallel IO design 3.5). The compute track must carry 2-4x.

2. CANDIDATE CHANGES

| id | change | files:lines | expected gain | quality | effort | deps |
|---|---|---|---|---|---|---|
| a | layer-major super-chunk rev4 (S=4096, one expert visit per layer per super-chunk) | nc_engine.cu:6343 seam, new forward_superchunk ~250 lines, :6528 loop untouched; nc_engine.hpp opts; nc_kernels.cu queue_moe_router row_off; wide kernels row offset | 130-175 tok/s at S=4096, 170-240 at S=8192 (design 8.3 EST); cuts reads, 28 router syncs/chunk, card handoff by S/Tmax | neutral (same arithmetic; atomic re-association pre-existing, gate tokens+KL) | large | none; VRAM 247.9 MiB at S=4096 = 5.55 slot-sets = -78 experts/card |
| b | dense FP16-in/FP16-out (or f16-in/f32-out) prefill path; FP32 dense cache infeasible, BF16 cache skipped on gfx906 (:6008) | nc_kquant_kernels.cu:1535-1568 fp32_pf path; nc_kernels.cu:1060-1130, :1367-1440; precedent src/prefill/gemm.cu:589-610 prompt_f16() (STRATA_HIP_PROMPT_F16), docs/AMD_HIP.md:593 (+11-14% RX 6700 XT, IQ2_XS, 16 prompts of 2K; 8K not measured) | UNANCHORED EST 1.2-1.5x on dense stage; tuned-FP16 premise not established for the production xnack rocblas (see note) | ROUNDING CHANGE -> operator sign-off; precedent already in prod on gfx103x | medium | c rows for f16/f16_f32; KQ call sites |
| c | rocBLAS tuning table producer + gfx906 table (header committed inert e392473b83) | nc_rocblas_tuning.hpp:1-33 launch(); tools/hip/tune_rocblas.cpp dtype/stride extension; 6 call sites nc_kernels.cu:1072, :1090, :1110, :1147, :1164, :1181 (nc_bf16_linear/_f32 only) | ZERO on this model as written: dense is nc_kquant_linear/_f32 direct cublasGemmEx, nc_tuning::launch is not called there; needs KQ call sites hooked first, then unknown until measured | neutral (same math, last-bit differences possible) | medium | KQ hook; table generated on this box (gfx906 + ROCm 6.1.0 + xnack rocblas) |
| d | wider MXFP4 grouped groups (16/32 tokens) + faster nibble unpack | nc_kernels.cu:4008 k_mxfp4_w1_act_grouped (s_toks[8], float unpack :4040-4060), :4100 w2_accum (cnt<8), :4688-4695; nc_grouped_tokens.hpp:28-30 non_tc=8; nc_engine.cu:3160-3161 max_gpu_g | 1.3-1.8x on MoE stage (EST; weight re-reads ~20x/layer/chunk at ~160 tok/expert) | neutral if per-token accumulation order preserved | medium-large | none; better with a (more tokens/expert) |
| e | dp4a / integer dot for MXFP4 and Q8_0 dequant (gfx906 has no WMMA; V_DOT4_I32_I8 exists) | nc_kernels.cu:4040-4060, :2726 indexer; nc_kquant_kernels.cu:1453-1568 | 1.5-2x on MoE + dense dequant compute (EST) | neutral if E2M1 exact ints + per-32-block E8M0 scale; verify accumulation order | medium | none |
| f | cross-card pipelining / concurrent cards (card0 and card1 on different chunks or layers) | nc_engine.cu:6582-6605 sequential per-card blocks, sync :6591-6596 | at best ~1.40x if card2 busy rises 18.1% -> 42.7% (mean-busy sum 60.8 -> 85.4); 2x only if both cards run concurrently (union-busy -> ~100%) | neutral (independent layers; layer split needs cross-card activation copy) | large | a (carrier), VRAM |
| g | router sync removal / overlap router with previous layer | nc_engine.cu:2942 cudaEventSynchronize(ev_router) 28x/chunk | 2-5 s/chunk (EST, part of rank 1) | neutral | small-medium | none |
| h | CPU pool tuning / reduce host-only experts (7 workers + async + engine on 7-CPU cpuset; spin 2000 then yield 5 ms) | nc_cpu_mxfp4.cpp; nc_engine.cu:3189, :3490, :3596 cpu_join_ms | 2-5 s/chunk (EST; promote=0 shows host-only cost) | neutral | small-medium | A1 cpu_join_ms |

Notes:
  - (b) dense cache size re-derived: blocks' non-expert Q8_0 linears (the set the cache loop at nc_engine.cu:6018-6045 visits) = 2.943G params -> FP32 10.96 GiB, BF16 5.48 GiB. All non-expert Q8_0 incl. token_embd/output = 4.554G params -> FP32 16.96 GiB, BF16 8.48 GiB; excludes F32 tensors (43.3M params, 0.16 GiB). Headroom at b9 is 930/964 MiB, so a partial cache fits ~8.3% of the blocks' dense linears (930 MiB / 10.96 GiB), not 13%.
  - (b) tuned-FP16 premise: /opt/rocm-6.1.0/lib/rocblas/library has Type_HH (28 files) and Type_SS (16) tuned .co/.dat for gfx906, but the production library is /home/srcds/rocm-gfx906-xnack/lib/librocblas.so.4 whose library dir holds only TensileLibrary_gfx906.co/.dat; whether HH is tuned there is unconfirmed. The 1.2-1.5x estimate is therefore unanchored and must be measured, not assumed.
  - (c) nc_tuning::launch call sites are only in nc_bf16_linear (nc_kernels.cu:1072, :1090, :1110) and nc_bf16_linear_f32 (:1147, :1164, :1181). Dense Q8_0 linears go through nc_kquant_linear/_f32 direct cublasGemmEx (nc_kquant_kernels.cu:1453-1568), so the table cannot touch them until those call sites are hooked.

3. IMPLEMENTATION WAVES

Order (agreed): A1 stats -> layer-major super-chunk rev4 -> compute track -> conditional I/O pool.

Wave 1 - Qwen3.8-derived, first:
  (1) commit and measure A1 STRATA_NC_STREAM_STATS (zero speed change; first line of the order, not only a measure column).
  (2) a: layer-major super-chunk rev4 (approved).
  (3) c: rocBLAS table producer + KQ call-site hook (only after the hook lands; as written the table reaches no dense GEMM on this model).
  (4) b: dense FP16 path, only with operator sign-off.
  Measures: A1 stats on every leg; 8k/16k legs first, then 120k confirmation; same-boot pairs; pin --vram-experts-gb/--host-experts-gb to hold residency (design R11); rule 55 warm sha reproducibility; tokens+KL gate for a; operator sign-off before b becomes default.
  Expected after wave 1: 130-175 tok/s at 120k (a alone, design 8.3 EST); b/c gains unanchored until measured.

Wave 2 - upstream: (d) wider MXFP4 groups, (e) dp4a, plus the parallel expert I/O pool C1+C3 from journal/nemochonk_parallel_expert_io_prefetch_design_20261229.md (conditional on A1 s >= 0.3).
  Measures: same protocol; MoE stage time and cpu_join_ms before/after; dp4a parity vs float path on a fixed prompt; wider-group parity per token.

Wave 3 - own ideas: (f) cross-card pipelining, (g) router sync removal, (h) CPU pool tuning.
  Measures: card2/card3 busy shares from run_gpu_sampler.py (target union-busy rising from 59.5%, both>50% rising from 1.3%); router_sync_ms and cpu_join_ms from A1; 120k confirmation.

4. OPEN QUESTIONS FOR ORACLE

Q1  Is FP16-in/FP16-out dense prefill acceptable with operator sign-off given the STRATA_HIP_PROMPT_F16 precedent (src/prefill/gemm.cu:589-610), or must dense stay FP32-in/FP32-out with rocBLAS tuning only?
Q2  Does S=4096 at ctx 262144 fit with the dense path and table (247.9 MiB S-wide set, -78 experts/card, headroom 930/964 MiB at b9)?
Q3  Should wider MXFP4 groups (16/32) be gated on super-chunk (more tokens per expert) or built independently?
Q4  Is dp4a exact for MXFP4 E2M1 with per-32-block E8M0 scale, and does it change accumulation order vs the current float path?
Q5  Cross-card pipelining: layer split vs chunk split, and does it need a second d_streams carrier (VRAM)?
Q6  Measurement regime: same-boot pairs with pinned residency vs cross-boot; how many legs per wave?
Q7  Must the rocBLAS table cover f16/f16_f32 before the dense path lands, or can f32/bf16 land first?
Q8  Is the 8-token cap on non-TC GPU a hard correctness limit or a tuning choice (nc_grouped_tokens.hpp:28-30)?

A1 STRATA_NC_STREAM_STATS must measure (already implemented, nc_engine.cu:59, :2406-2417, printed once per chunk):
  chunk_tokens, req_tokens, chunk_wall_ms, batches, streamed_experts, cold_experts,
  read_bytes, rchar_delta (page-cache share), active_read_ms, wall_ms,
  volume_MiB_per_token, wall_equiv_MiBps, active_MiBps, read_share_pct,
  router_sync_ms, cold_read_ms, h2d_copy_ms, gpu_sync_ms, cpu_join_ms, promo_ms, promo_read_ms.
  Must show: s = read_share_pct (stall share, not just volume), active_MiBps vs wall_equiv_MiBps, read_bytes vs rchar_delta, and the split of the 40.5% neither-busy wall into router_sync_ms, cpu_join_ms, gpu_sync_ms, cold_read_ms, h2d_copy_ms, promo_ms.
  Missing for the compute track (A1 must add): per-stage GPU time (dense GEMM, MoE grouped, indexer, attention, WY), card0 vs card1 busy time, CPU pool busy vs join split.
  D(S) (distinct expert count per layer per super-chunk, design 8.1) is NOT an A1 chunk-loop field: it belongs to the layer-major super-chunk loop (pass C, one expert visit per layer per super-chunk) and is measured there.
