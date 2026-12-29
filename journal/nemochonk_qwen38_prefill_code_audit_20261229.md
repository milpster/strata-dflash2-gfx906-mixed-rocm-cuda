NemoChonk prefill: what the Qwen3.8-Flash-Next (Strata) prefill code does that NemoChonk does not
2026-12-29. Read-only code audit. Only file written: this one. No build, no boot, no GPU, no prod contact.
Sources: A = /mnt/srcds/Strata (Qwen3.8 lane, engine 0.1.57, branch window3/reference_arm_config_on_fresh_boot_20261216);
B = /mnt/srcds/land-nemochonk/merge/engine/src/nemochonk (NemoChonk, engine 0.1.74 tree).
Labels: MEASURED = a number from a recorded log/CSV; STATIC = read from source, not run.
The 513 tok/s reference leg ran binary candidate-pin-20261207-p8ab (bench/fault-va/out/speed-window-20261208/run/speed-spec4.env),
a 2026-12-07 pin of the same lane, not A's HEAD; where a print exists only in that pin it is marked (pin).

1. THE TWO TARGETS, IN NUMBERS
| | Qwen3.8 lane (A) | NemoChonk (B) |
| measured prefill | 80,066 tokens read in 156,071 ms = 513.0 tok/s, 6 chunks (16384 x5 + 14525) | 120,005 tokens, engine pp 106.6 tok/s (TTFB 1126.4 s, prefill span ~1125.8 s) at chunk 8192; whole-request wall 1134.8 s = 105.75 tok/s |
| measured source | A/bench/fault-va/out/speed-window-20261208/logs/speed-spec4.engine.log:287, :297 | merge/out/nemochonk_window_20261229_prefill_config_bundle_w1/legs_table.csv:19 |
| per-token cost | GPU timeline 116,570 ms = 1.456 ms/token (wall 156.1 s = 1.949 ms/token) | no GPU timeline on B: prefill span 9.38 ms/token, request wall 9.46 ms/token |
| model | Qwen3.8-Flash-Next UD-IQ3_XXS, 48 layers, K-quant experts | NemoChonk-Nano-95B-A7B UD-Q4_K_XL: 40 blocks = 32 GDP + 8 DSA, 28 MoE, 512 experts x top-10, latent 768, inter 4096 |
| expert format | IQ3_XXS / Q2_0 blobs, 2.0 GiB max | MXFP4 (52 tensors, 4096x768x512 + 768x4096x512) and Q8_0 dense (359 tensors) |
| cards | 2x Radeon VII gfx906 layer split 30/18 + RTX 3080 expert helper | 2x Radeon VII gfx906, split 20/20, peer=0 |

2. WHERE THE QWEN3.8 GPU TIME GOES (MEASURED, 80k, STRATA_PREFILL_TIMING, log:287)
all 26 named phases of log:287, as % of the 116,570 ms GPU timeline (phase ms sum to 116,572, 2 ms of print rounding):
gemm down 22.79, gemm gate/up 20.38, qsa attn 13.40, gdn 7.24, gdn recurrence 4.92, embed+steps 4.50, qsa select 3.96,
gdn out proj 2.95, dequant 2.78, qsa proj 2.75, hc read: down+silu 2.42, wait copy 1.85, hc read: up 1.79,
router+shared 1.70, host grouping 1.38, combine 1.35, ple 1.19, hc read: inject 0.79, hc write 0.63, hc read: mix 0.47,
gdn conv+gates 0.26, gather 0.24, qsa norm/rope/kv/q prep 0.13, qsa indexer gemms 0.10, hc read 0.02, qsa indexer 0.00.
At a 2,052-token first chunk the same instrument shows gather 33.6% and wait copy 1.0% (log:222) - the expert staging
cost is a small-chunk phenomenon there, not the steady state.
The 513 tok/s arm ran STRATA_PREFILL_MMQ=0 (bootcfg/speed-spec4.json): its prompt experts took the dequantize-to-FP16 +
rocBLAS FP16 GEMM path with a 2-entry dequant ring (A/src/prefill/prefill.cpp:456 DQ = 2, ring at :2193), one gemm.f16 per
expert, 16 experts per group (pin print "fp16 down config", log:255). MMQ (int8 tensor-core) was OFF for that record.
Card 1 (the layer-split second stage) spent 6.9-7.2 s of every 24 s chunk in "wait copy" (log:260, :267, :274), i.e. the
second stage is PCIe-bound while the first computes: the staging design, not the GEMM, is what caps a split at 2 cards.

3. MECHANISM TABLE - chunked prefill scheduling
| # | mechanism | A (file:line) | what it does | B status | transfer note |
| 1 | chunk-major outer loop with per-chunk plan | prefill.cpp:3712 | one chunk of C tokens at a time, C = --prefill | FULL nc_engine.cu:7087 | none needed |
| 2 | super-chunk (layer-major) pass: all sub-chunks of one S-wide carrier, experts of a layer once | prefill.cpp:7342 lm_prepare, :7505 lm_prepare_chain, :7597 lm_run, :7774 lm_experts | S tokens ride together; a layer's experts are staged once for all S rows, not once per sub-chunk | PARTIAL (committed 8c93e80d98, off by default; nc_engine.cu:7401-7647 forward_superchunk, class member finish_moe_routed_superchunk at :3635) | B's version exists and compiles; it is not the bottleneck lever (see 6) |
| 3 | stage pipeline across a layer split: stage s reads chunk c while s+1 reads c-1, on a worker thread | prefill.cpp:6999-7014 (next_run_/hand_in_/hand_ev_), :498 HandWorker, :2944 pipeline_chunk cost model, :3712 chunk loop | two cards overlap on different chunks; chunk sizes chosen from a measured b/a ratio | ABSENT (B serializes cards, 4.1) | highest value after expert I/O; A measured a wrong ratio as 22-36% slower, so B must calibrate |
| 4 | per-chunk expert stream plan decided before compute | prefill.cpp:228 STAGE_GRP=32, :271 stream_all_min (1024-token floor), :423 ring sizing | at >= 1024 tokens every non-resident expert streams in a fixed order so the copy engine works through the attention half | PARTIAL nc_engine.cu:3307-3310 use_pcie_cold (T >= cold_stage_min_t 512), :3149-3165 and :3358-3360 plan.cold_pcie | only PVC staging of HOST-RESIDENT experts is dead: use_pcie_cold needs nc_tc_ok(), false on HIP. Non-resident experts reach plan.cold_pcie unconditionally (:3158, :3358), and W1's 243.6 GiB reads through that path |
| 5 | request-scoped read-once window (LRU of blob images) | A/include/strata/core/read_once.hpp:1-37, STRATA_READONCE_MIB | adjacent chunks route to nearly the same experts; the window turns the next chunk's sweep into hits | ABSENT | B re-reads per chunk with no cross-chunk memory; direct fit for B's 243.6 GiB/120k |
| 6 | prompt-stage memo (512 MiB per request, filled by the stager thread) | prefill.cpp:676 PromptStageMemo, env STRATA_PROMPT_STAGE_MEMO | a staged blob's bytes are kept for the next chunk instead of re-read | ABSENT | cheaper variant of 5; A runs it in prod (prod-config-fastest-on-record-6e2b48f4-9d16742d.json:105) |
| 7 | page warmer thread (madvise WILLNEED per layer list) | prefill.cpp:1116 PrefillWarmer, env STRATA_PREFILL_WARM | deep queue at the drive for page-cache-resident packs; warms only | ABSENT | only useful with a page-cache arm; B reads with pread (4.4) |

4. MECHANISM TABLE - two-card distribution and overlap
| # | mechanism | A (file:line) | what it does | B status | transfer note |
| 4.1 | per-card block ranges computed at load, chunk loop per stage | not applicable the same way: A's stage s owns layers [LB,LE) and its own chunk loop | each card runs its own layers for the same chunk | FULL nc_engine.cu:5311-5357 placement_, :7141 loop | B has the split; it has no overlap |
| 4.2 | stage hand-off over pinned host rows with a recorded event | prefill.cpp:3776-3805 (hand_in_/hand_ev_, cudaMemcpyAsync), :6999 | rows D2H on the producer, H2D on the consumer, no host join | PARTIAL nc_engine.cu:7147-7160: cudaStreamSynchronize(gprev.stream) then memcpyPeerAsync | B's host join is the whole difference: one sync per card per chunk |
| 4.3 | compute/transfer streams + event rings, issued from a worker thread | prefill.cpp:4154-4215 issuer thread, copy_event_every, copy_wait_dedupe | one wait per gathered group instead of one per expert; issuer runs ahead of the consumer | PARTIAL nc_engine.cu:568 PROMO_RING=8, :598 pinned promo ring, copy_stream | B issues copies inline on the host thread |
| 4.4 | peer (third-card) expert share with its own stream and ring | prefill.cpp:976-980 STRATA_PF_PEER_STREAM, :2768 | a card that is not a stage computes a fraction of each layer's experts | FULL nc_engine.cu:3443-3470 peer ring, :3983 peer done_ev | same idea; B's peer is off in the measured leg (peer=0) |
| 4.5 | graph capture for repeated segments | A/src/core/graph.cpp:47 CapturedGraph::begin | capture once, replay | PARTIAL nc_engine.cu:1144-1165 run_segment, :7220 gate chunk<=6 and GDP only | prefill (chunk >= 16) never reaches it in B; capture is not a gfx906 prefill lever |

5. MECHANISM TABLE - router / top-k sync
| # | mechanism | A (file:line) | what it does | B status | transfer note |
| 5.1 | router enqueued, host sync deferred to one barrier per layer | A prefill.cpp:5011-5012 barrier comment (PfSpanMarks), router fused into queue | one GPU drain per layer, everything else enqueued behind it | FULL nc_engine.cu:2925 queue_moe_router, :3012 sync_and_dispatch_moe, :3024 cudaEventSynchronize(g.ev_router) | same pattern; 28 syncs per chunk is B's own cost, not a missing mechanism |
| 5.2 | router + shared FFN overlap with the barrier | nc_engine.cu:7172 pre_dispatch runs router, mixer, wide write, dense/shared FFN before the wait | 28 layers x one barrier amortized | FULL (B does this) | B's ordering is already A-like |
| 5.3 | fusing the routing read into the next layer's enqueue window | A prefill.cpp:4447-4595 (marks around hc read, qsa proj, indexer) | makes the wait visible in the phase table | FULL as instrument, PARTIAL as overlap | instrument parity is what B lacks most |

6. MECHANISM TABLE - expert weight storage, streaming, caching (the main gap)
| # | mechanism | A (file:line) | what it does | B status | transfer note |
| 6.1 | multi-threaded Stager: pinned ring, per-thread job batches, skip/pass for unrouted experts | prefill.cpp:723-949 (kRing 16 via STRATA_STAGER_RING, kMaxBatch 32, STRATA_STAGER_BATCH, STRATA_SWAPIN_DEPTH lifts to 512) | host staging runs ahead of the DMAs; a job the routing skipped is never read | ABSENT: B reads inside the dispatch, nc_engine.cu:3733 and :3935 read_expert_blob then cudaMemcpyAsync on copy_stream | largest single lever; B's cold stage is synchronous per batch |
| 6.2 | io_submit batch queue, sorted/merged windows, O_DIRECT | A/src/core/expert_source.cpp:3090 SYS_io_submit, :1797 comment, :828 open O_DIRECT, :795 comment | up to 64-128 blobs in flight; the drive sees a deep queue | ABSENT: nc_engine.cu:2464 gguf_read_one_expert -> nc_gguf.hpp:642 read_slice -> plain pread per tensor | measured effect on A: 142k prefill held at ~1.0 GiB/s with depth 8, lift with STRATA_SWAPIN_DEPTH (header comment) |
| 6.3 | read window size knob (run size = queue depth) | A/include/strata/core/swapin_depth.hpp:1-45, env STRATA_SWAPIN_DEPTH (prod 64) | 16 MiB in flight at default 8 | ABSENT | pairs with 6.2 |
| 6.4 | copy threads: 8 direct / 3 cached | A/src/core/expert_source.cpp:826, :877 | parallel copy_blobs | ABSENT | trivial to add once 6.2 exists |
| 6.5 | VRAM expert cache with layer slot ranges, queued/staged/parts fills, verify | A/src/core/expert_cache.cpp:737 layer_slot_range, :784 fill_slot, :839 queued, :860 staged, :878 parts, :903 sync_queued, :912 verify | asynchronous multi-part fill of a slot | PARTIAL nc_engine.cu:404-486 (SIZE_MAX slice sentinels, gpu_slot_base 485), promotion ring :568 | B has slots and promotion; it has no queued multi-part fill |
| 6.6 | async LRU promotion off the compute stream, committed by polling | A prefill.cpp (promotion via copy stream); B has the same idea | hot expert promoted without stalling g.stream | FULL nc_engine.cu:2905 commit_moe_promotions, :568 PROMO_RING 8, :4035 | B's promotion is already non-blocking |
| 6.7 | cold-fill at boot into the resident set | A prod STRATA_COLD_FILL=3 (prod json:110) | pre-loads ranked pairs before serving | ABSENT in B (no cold fill; expert_profile exists at A only) | needs A's expert-profile.bin equivalent; B has no profile file |
| 6.8 | host arena with 16-expert parallel disk fill | B only: nc_engine.cu:1938-1966 (BATCH 16, one thread per expert) | load time only | A has its own | not a prefill lever |

7. MECHANISM TABLE - quantized dequant + GEMM path on gfx906 (second main gap)
| # | mechanism | A (file:line) | what it does | B status | transfer note |
| 7.1 | dequantize-to-FP16 ring (2 experts) + rocBLAS FP16 GEMM per expert | prefill.cpp:456 DQ=2, :2193 ring alloc, :6508-6528 iq_dequant_gu_f16/iq_dequant_f16 then m.gemm.f16(...); gemm.cu:1172 Gemm::f16, :1329 f16_inplace, :589 prompt_f16 (STRATA_HIP_PROMPT_F16=1) | prompt GEMMs run FP16 in/out, rocBLAS FP32 compute | ABSENT on gfx906: B's route is dequantize-to-FP32 + SGEMM (see 7.3) | this is the exact route the 513 tok/s arm used with MMQ off |
| 7.2 | rocBLAS solution-index tables produced on this box, dispatched per shape | gemm.cu:534 try_rocblas_f16o, A/src/prefill/rocblas_tuning.hpp, tables A/tuning/gfx906-dense-v1.txt (92 rows), gfx906-moe-v1.txt (12 rows), producer A/tools/hip/tune_rocblas.cpp | per (type,N,K,T) solution index replaces rocBLAS's own guess | PARTIAL: B/engine/src/nemochonk/nc_rocblas_tuning.hpp exists with 11 call sites (nc_kquant_kernels.cu:1474..1713) but STRATA_NC_ROCBLAS_TUNING is unset by default (:363) and no Nemochonk table file exists on this box | measured on A: median 1.65x, max 3.86x per shape (dense table), median 1.60x (moe table); the doc's headline 10,240x2,560 T=256 case is 1.7265 -> 0.759517 ms |
| 7.3 | FP32-SIMT prefill route chosen for Vega20 | B only: nc_arch_policy.cuh:44-56 (bf16_tc=false, fp32_prefill=true) -> nc_kquant_kernels.cu:1541-1580 and nc_kernels.cu:1465+ | dequant to FP32, SGEMM | B's current gfx906 default | this is what 7.1/7.2 must replace (rounding change: operator sign-off, precedent already in prod on gfx103x per A/docs/AMD_HIP.md:515) |
| 7.4 | dense weight cache in spare VRAM, dequantized once | A gemm.cu:1416-1458 + include/strata/prefill/gemm.hpp:97-112 (STRATA_PF_W16_CACHE_MIB, up to 16 GiB, only VRAM nobody else holds) - but the whole block sits inside `#ifndef STRATA_USE_HIP` (gemm.cu:1408-1466), so A has NO such cache on gfx906 either | no per-chunk dequant of dense weights | PARTIAL: B nc_engine.cu:6538-6590 caches dense weights as BF16 but skips every card with !has_bf16_tc (:6540) -> nothing on gfx906 | NOT a port: both sides lack it on gfx906. New work, low risk, unmeasured; it is a smaller lever than 7.1 (359 Q8_0 tensors, dense only) |
| 7.5 | MMQ int8 tensor-core prompt experts, 16 experts per gathered group | A/include/strata/prefill/moe_mmq.hpp (kGatherGroupMax 16), prefill.cpp:1566 MMQ_GROUP, :1624 mmq_plan, :1659 STRATA_MMQ_DIRECT reads resident experts in place | weights stay quantized, activations to q8_1 | ABSENT (grep mmq in B: no hits) | needs int8 tensor cores; gfx906 has none usable here, and A's own record was set with MMQ OFF - not a transfer target |
| 7.6 | fused quantized MoE kernels (gate/up + SwiGLU + down in one layer pass) | A/include/strata/prefill/moe_fused.hpp (Batch kMaxBatch, WideBatch) | avoids the FP16 weight image entirely for types it covers | PARTIAL: B nc_kernels.cu:4008 k_mxfp4_w1_act_grouped, :4100 k_mxfp4_w2_accum_grouped, nc_kquant_kernels.cu:1798 grouped | B's non-TC grouped kernels cap at 8 token ids per launch (nc_grouped_tokens.hpp:20-27); with nc_tc_ok false on HIP (:4684) every group is <= 8 rows, so B pays one launch per 8 rows of an expert |
| 7.7 | gfx906 wave64-safe dequant kernels | A/src/prefill/gemm.cu:1-40 + kernels/dequant_f16 | plain CUDA-compatible | FULL: B nc_kquant_kernels.cu:1420 nc_quant_bf16_to_act_img and the kquant GEMV family cover Q8_0 | B's dequant is not the gap; the GEMM dtype is |
| 7.8 | padded-stride GEMM to dodge channel camping | A gemm.cu:1361-1398 STRATA_PF_PAD / STRATA_PF_GEMM (gfx11 build only) | +10 TFLOPS from stride alone | ABSENT, and A does not enable it on gfx906 (strata_pf_padded_gemm_available()) | static note only: unmeasured on gfx906 |

8. MECHANISM TABLE - attention / indexer / SSM kernels
| # | mechanism | A (file:line) | B status | transfer note |
| 8.1 | prompt attention batched over all chunk queries with gathered KV pools | A/src/kernels/cuda/qsa_prompt_attn.cu:2455 batch_gated, :2470 batch | B: nc_engine.cu:2770 a single chunk-wide nc_mqa_attention call, outside the t0/IDX_TILE loop (:2754-2763, which is the indexer top-k), HIP path only | B's DSA MQA is a decode-shaped kernel; A's is a prompt-batch kernel. Absent as a prompt kernel, present as a decode kernel |
| 8.2 | FP32 tiled scorer + opt-in SIMT2 tile | A qsa_select.cu:2215-2217 (STRATA_SELECT_SIMT=1/2) | B: nc_kernels.cu:2726 k_dsa_indexer_scores_vec (128 threads, vectorized) | A measured 2.69 -> 0.587 ms at 128k for the select alone (docs/AMD_HIP.md) |
| 8.3 | radix top-k (11+11+10 bit, deterministic) | A prefill has its own select; B nc_kernels.cu:2885-3040 k_dsa_radix_topk / hist11 / find_bin11 / emit11 | FULL in B for its own layout | none |
| 8.4 | cleanroom prefill accelerator library for DSA / GDP | B/engine/src/nemochonk/ncx/ncx_dsa_prefill.cuh:1-9, ncx_gdp_prefill.cuh | NOT in the engine: ncx is a separate executable (engine/src/nemochonk/CMakeLists.txt:270-273); nemochonk_core never links it (grep ncx in nc_engine.cu: no hits) | a whole prefill kernel library exists in B and is unreachable from the serving engine |
| 8.5 | GDN chunked scan (T tokens -> T/64 steps, 3 kernels, FP32) | A/src/prefill/gdn_chunk.cu:1-16, gate prefill.cpp:4555 STRATA_GDN_CHUNKED | B: nc_kernels.cu:2068 k_gdp_wy_seq persistent kernel (NCX_WY_SEQ, NCX_WY_PROF :2262) | B already merged the chunked WY into one persistent kernel; same class of fix, already done |
| 8.6 | per-layer phase marks on the GPU timeline | A prefill.cpp:3244-3337 PfTimer, :3338 PeTimer | B nc_engine.cu:100-128 NcStreamStats, HEAD :2436 print_stream_stats, gate :57 STRATA_NC_STREAM_STATS | B's counters are host-side microseconds folded per chunk; A's are GPU event deltas per phase. B cannot see gemm vs dequant vs copy apart |

9. MECHANISM TABLE - CPU threads and the third-card helper
| # | mechanism | A (file:line) | B status |
| 9.1 | adaptive CPU share of non-resident experts (measured per layer, g/(c+g)) | A prefill.cpp:276-300 (STRATA_PREFILL_CPU_SHARE auto, g_share_default), prod json:100 | PARTIAL: B nc_engine.cu:3566 start_groups_async + :3997 wait, nc_cpu_mxfp4.cpp pool; no measured share, no per-layer arbitration (whole groups are assigned by the router plan) |
| 9.2 | out-of-process expert helper with a PROMPT tier (second socket, Q8_K rows, own pinned buffer, batched claims) | A/src/core/expert_helper_socket.cpp:165 quantizer, :799 pinned rows, :837 build_beginp_payload, :1026 finish_prompt, :1155 finish_prompt_batch; claim sites prefill.cpp:2666, :3526 STRATA_PREFILL_HELPER_PIPE, :5242, :6633 | ABSENT: B has no helper socket (grep socket/helper in nc_main.cpp: no hits) |
| 9.3 | CPU core pinning for staging/issuer/warmer threads | A prefill.cpp:511 (HandWorker), :1128 (PrefillWarmer), :4185-4186 (issuer); strata::aux_cpus::pin_current_thread, STRATA_AUX_CPUS=3,5,7,9,11,13,15 in prod | ABSENT in B's prefill path |

10. MODEL-STRUCTURE DIFFERENCES THAT BLOCK A STRAIGHT COPY
| item | A assumes | B actually is | consequence |
| expert count | per-layer blobs, 24576 ranked pairs | 512 experts x top-10 x 28 MoE layers, expert latent 768 -> inter 4096 (nc_config.hpp:80-86, GGUF meta) | B's routed matrix per chunk is 10x wider; staging must be group-shaped, not expert-shaped |
| expert bytes | 1.4-2.0 MiB IQ3_XXS blob | MXFP4 at inter 4096: 2 x 768 x 4096 x 17/32 B = 3,342,336 B = 3.19 MiB per expert (1.67 MiB per matrix; blk.3 shapes from the GGUF) | a B expert costs ~1.6-2.3x an A expert; depth must scale with bytes, not count |
| dense linears | K-quant GGUF, dequant-to-FP16 | Q8_0 in 359 tensors | the FP16 route transfers; the MMQ route does not |
| mixer | QSA + GDN + hyper-connections | DSA (8 layers) + GDP (32 layers) with Hyper-Connection x3 | A's qsa kernels are not portable; B's own ncx DSA/GDP prefill kernels are the counterpart and are unreachable (8.4) |
| cards | 2 stages + 1 helper on different vendors | 2 stages, peer=0, no helper host | B has no third compute source, so overlap must come from within the two cards |
| T=1-6 specializations | A gates by chunk, B gates by nc_tc_ok | nc_tc_ok is always false under HIP (nc_engine.cu:43-50) | every TC branch in B is dead on gfx906; grouped expert launches fall back to the 8-row non-TC pair, and the cold PVC stage of host-resident experts is skipped (non-resident experts still use plan.cold_pcie) |

11. PRIORITIZED MISSING MECHANISMS (toward 400 tok/s), with the A evidence each would import
P1 expert I/O depth. B reads one expert at a time with a synchronous pread inside the layer dispatch
(nc_engine.cu:3733, :3935 -> read_expert_blob :2490 -> gguf_read_one_expert :2464 -> nc_gguf.hpp:642). Import A's Stager + io_submit + O_DIRECT + SWAPIN_DEPTH
(prefill.cpp:723, expert_source.cpp:3090, swapin_depth.hpp). MEASURED on B: 243.6 GiB read for 120,005 tokens at
106.6 tok/s (legs_table.csv:19); on A, read_once.hpp:1-9 records a 142k prefill held at ~1.0 GiB/s by a depth-8 queue
and lifting with depth.
P2 cross-chunk read-once window / prompt-stage memo (A read_once.hpp, prefill.cpp:676). Adjacent chunks overlap heavily;
B re-reads 243.6 GiB for 120k tokens with no cross-chunk memory. Cheapest large read reduction.
P3 FP16 prefill GEMM route + rocBLAS tables (A gemm.cu:589/1172/1329, tuning/gfx906-*.txt). B runs FP32-SIMT on gfx906
(nc_arch_policy.cuh:44-56). A's 513 tok/s record ran exactly this route with MMQ off. Rounding change: operator sign-off,
precedent on gfx103x. Expected gain is bounded by P1 unless reads are already cheap.
P4 dense FP16 weight cache on non-BF16 cards. Neither side has one on gfx906: A's w16 cache is inside `#ifndef
STRATA_USE_HIP` (gemm.cu:1408-1466) and B skips every card with !has_bf16_tc (nc_engine.cu:6540). Small, unmeasured edit
that removes the per-chunk dequant of 359 Q8_0 tensors; it is new work, not a port.
P5 card overlap: replace the per-card host join (nc_engine.cu:7147-7160) with the pinned hand-off + event + worker of
prefill.cpp:3776-3805 and :6999. A's own second stage still shows 30% wait-copy, so this alone will not reach 400.
P6 stage-level phase timing (A PfTimer :3244) so B can separate gemm / dequant / read / copy. B's NcStreamStats (:100) is
host-side only; without P6 no later claim about P1..P5 is measurable. Do this first.
P7 the cold PVC stage for HOST-RESIDENT experts on gfx906: nc_engine.cu:3307-3310 gates use_pcie_cold on nc_tc_ok() and
:3668 sizes groups from the TC plan, so both a dead gate and an 8-row cap. Non-resident experts are unaffected (they
already read through plan.cold_pcie). Re-gating on shape only is small; its value is unmeasured until P6 exists.
P8 the unlinked ncx DSA/GDP prefill kernels (ncx_dsa_prefill.cuh, ncx_gdp_prefill.cuh, ncx_expert_grouped_dp4a.inc).
A library B already owns; wiring cost unknown; dp4a is available on gfx906 even though wmma is not.

12. DO NOT TRANSFER
- MMQ (moe_mmq.hpp): needs int8 tensor cores; A's record was set with it off; B has no path and gfx906 gains none here.
- graph capture for prefill: A captures per chunk<=6 segments only; B's own gate is chunk<=6 and GDP (:7220).
- WMMA/TC grouped expert kernels: compiled out under HIP (nc_engine.cu:4684) and RDNA-only in ncx (ncx_hip_gemm.cuh).
- A's GDN/qsa kernels: model-specific, B uses GDP/DSA.
- padded GEMM (STRATA_PF_PAD): gfx11 only in A, unmeasured on gfx906.

13. EVIDENCE INDEX
A: src/prefill/prefill.cpp, src/prefill/gemm.cu, src/prefill/rocblas_tuning.hpp, include/strata/prefill/{moe_mmq,moe_fused,prefill}.hpp,
   src/core/{expert_source,expert_cache,graph,expert_helper_socket}.cpp, include/strata/core/{read_once,swapin_depth}.hpp,
   src/kernels/cuda/{qsa_prompt_attn,qsa_select}.cu, src/prefill/gdn_chunk.cu, tuning/gfx906-{dense,combined,moe}-v1.txt,
   tools/hip/tune_rocblas.cpp, docs/AMD_HIP.md:515, prod-config-fastest-on-record-6e2b48f4-9d16742d.json,
   bench/fault-va/out/speed-window-20261208/{bootcfg/speed-spec4.json,logs/speed-spec4.engine.log}.
B: engine/src/nemochonk/{nc_engine.cu,nc_kernels.cu,nc_kquant_kernels.cu,nc_config.hpp,nc_arch_policy.cuh,nc_grouped_tokens.hpp,
   nc_rocblas_tuning.hpp,nc_gguf.hpp}, ncx/{ncx_dsa_prefill.cuh,ncx_gdp_prefill.cuh,ncx_hip_experts_dedup.cuh},
   CMakeLists.txt:137-273, out/nemochonk_window_20261229_prefill_config_bundle_w1/legs_table.csv:19, b9_120k_engine.log.
Unconfirmed / limits: every A file:line is HEAD of branch window3/reference_arm_config_on_fresh_boot_20261216; the measured
513 tok/s leg ran the 2026-12-07 p8ab pin, so pin-only prints (fp16 down config, MMQ group counters) are attributed to the
pin, not to HEAD. No B line was executed for this audit. STRATA_COLD_FILL and STRATA_POOL_READ_WINDOW appear in A's prod env
but their source (pool_expert_store) is not in A's HEAD tree - only in build trees and v0240 directories - so no file:line is
claimed for them here. No measurement of any B change was made.
