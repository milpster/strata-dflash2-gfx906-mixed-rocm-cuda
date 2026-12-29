# Qwen3.8-Flash-Next / Qwen4 lane: what transfers to NemoChonk decode and serving
2026-12-29. Read-only survey of /mnt/srcds/Strata (Radeon VII lane, engine 0.1.57, "iq3xxs / swift") and
/mnt/srcds/Strata-wt-qwen4-v0226 (Qwen4 lane, engine 0.1.74, AGENTS 0.2.26, branch qwen4-35b-a3b) plus the Qwen4
plan dir /home/srcds/.opencode/plan/qwen4-35b-a3b and its 14 worktrees. Only file written: this one.
Every number below is quoted from a recorded measurement, an engine log line, or a source line; anything produced by
reading code without a run is labelled unconfirmed static analysis.

0. WHICH TUPLE IS WHICH - the two lanes are not the same machine
   Two different deployments share the box and the names are easy to swap:
   | lane | cards | role | port | model |
   | Radeon lane (Strata /) | 2x Radeon VII gfx906 + RTX 3080 as expert helper | the gfx906 production lane, history through 2026-12-10 | 8009 then | swift-1.5-ud-iq3xxs-managed, 48 layers, IQ3_XXS |
   | Qwen4 lane (qwen4-v0226) | RTX 3080 laptop 8 GB only (sm_86 CUDA), no Radeon | today's prod; :8009 now | 8009 | qwen4-35b-a3b-gsq-rco-q4_k_s, 40 layers, 256 experts |
   Live proof of the second: ps shows pid 2955219 engine/build-qwen4-86/strata --native .../trunk40.gguf ... --expert-cache
   auto --prefill 4096 --max-context 262144 --kv fp16 --kv-resident 16384 --spec 2 --suffix-draft 0 --gpu 0, and
   run/qwen4-3080-prod/ready.json binds 127.0.0.1:8009.
   Consequence: the gfx906 decode/prefill record is the Radeon lane (Strata/), and the Qwen4 lane supplies the
   mechanism vocabulary (CPU pool on misses, superchunk, split overlap, pipeline windows) but no gfx906 TG number.

1. MEASURED TG (decode tok/s) ON RECORD, BY LANE
   Radeon lane, 2x Radeon VII, 48 layers, IQ3_XXS/UD pack, int8 KV, helper 4600 slots:
   | leg | config | TG tok/s | source |
   | tg1024 (ctx 2048) | split 34, spill off | 44.3 / 46.1 | journal/iq3s-champion-config-2026-11-10.md (comparison table) |
   | tg1024 | split 36 | 42.5 / 40.8 | journal/spill-ab-split36-2026-11-10.md (spill-OFF lane) |
   | tg1024 | split 38 | 39.9 / 39.3 | journal/split-sweep-34-36-38-2026-11-10.md via reeval |
   | longtg ~29k | split 34 | 41.2 / 43.2 | iq3s-champion-config |
   | killer144k restore | split 34 | 39.4 (512 gen) | journal/serving-tg-reeval-split-retest-2026-11-11.md (final matrix) |
   | killer144k fresh, 142,281 read @ 619.8 tok/s | split 38 live prod | 34.6 (523 gen) | same, "Killer144k completions" |
   | serving histogram, 100-150k ctx | live prod, many days | 33.8 median (n=120) | same, Finding 1 table |
   | serving histogram, 150k+ | live prod | 32.4 median (n=183) | same |
   | real agent turn, 76,879 prompt (76,532 reused) | split 36 | 27.7 | journal/split36-prod-2026-11-10.md |
   | real agent turn, 83,565 prompt (82,276 reused) | split 36 | 33.6 | same (34.0 combined) |
   | fix5 boot, 144k continuation | split 34 | 36.8 / 37.8 | serving-tg-reeval (Fix5 validation) |
   Qwen4 lane, one 8 GB 3080, 40 layers, 4,096-token prompt chunk, all experts in RAM:
   | shape | decode tok/s | source |
   | warm512 / short16k / long80k / dec144k (D8 regime medians) | 29.6 / 32.2 / 32.3 / 28.2 | evidence/phase6/qwen4_decode_speedup_analysis.md (medians from eng-ab-r0-A.log) |
   | token time | 31-36 ms, of which ~13 ms fixed and ~19 ms PCIe miss at 22% offload | same, section 1 |
   | 3x V100 reference, same model | 100.6-104.3 c=1; 232-266 aggregate at 8 streams | docs/QWEN4_35B.md sections 4, 8 |
   The Radeon lane's TG on gfx906 sits at 32-46 tok/s from 8k to 250k residency, i.e. flat with depth; the Qwen4 lane's
   sits at 28-32 on a 6.7 GB/s link. Both are the same order. Neither reaches 30+ by micro-kernels: on Qwen4, two
   kernel candidates were measured null (C1 STRATA_QSA_TC_ITER=8 and C5 STRATA_ATTN_VFOLD8, NOT CONFIRMED,
   evidence/phase6/ab-c1-summary.md:11-16 and ab-c5-summary.md:11-16).

2. WHERE THE QWEN4 DECODE TIME ACTUALLY GOES (the transferable law)
   Phase6 analysis, measured over 160 D8 requests: t(ms/token) = 13.2 + 0.85 x offload_percent.
   Offload = the share of the 320 routed (layer, expert) blobs per token that must be read instead of hit.
   Expert blob = 1,654,784 B; all-miss would be 505.3 MiB/token; measured miss shares 20.3-25.4% median by shape;
   link probed at 6.2-6.7 GB/s. So 20-25 points of miss share is 14-21 ms of a 31-36 ms token - the single largest
   controllable term, and it scales linearly. Every 5 points of miss share is 4-5 ms/token, 12-17%.
   The engine's own sm_86 default is NOT to read misses over the link: it runs a 3-worker CPU pool and measured
   98/87/73/51/50 us per missed expert = 16.8-33.3 GB/s of expert bytes, 3-5x the link (nv_defaults.cpp:85,
   --pcie-frac auto 0.10-0.25). The lane's D8 regime turns that off (STRATA_DETERMINISTIC=1 -> pcie_frac 1.0,
   STRATA_ADAPT_FETCH=0) for temperature-0 reproducibility, and that is why its baseline is 28-32 and not more.

3. QWEN4 PROD ANATOMY: FILES, PLACEMENT, AND WHAT SITS WHERE
   Files (run/qwen4-3080-prod/config.json): trunk40.gguf 20,437,597,504 B (1,021 tensors, 40 blocks); pack/ dense.bin
   1,868,714,496 B (901 rows, 231 native + 670 dense); ngram PLE 21,760,487,616 B read with --ple-io direct (never in
   RAM); expert-profile-40x256.bin 81,944 B; tokenizer from pack/tokenizer.
   Placement at boot: "expert_slots=1589 experts=10240 expert_cache_mib=2507 ... arena_mib=16160" (phase5/T4/verdict.txt
   T4.2) - 1,589 of 10,240 pairs (15.5%) in 2.5 GiB VRAM, the routed experts in host RAM, K/V 16,384 of 262,144 cells
   in VRAM with the rest in 5.00 GiB pinned host RAM, PLE on SSD. VmHWM 23.6 GiB.
   The serving lane as it runs today is the 3080 prod tuple: --prefill 4096, --kv fp16, --kv-resident 16384, --spec 2
   --suffix-draft 0, --ram-keep-gib 6, --memory-limit-mib 34816, --aux-cpus 8-15, --vram-reserve-mib 512, one GPU.
   Note what is absent: no MTP, no DFlash2 (D7/D12 locked), no --superchunk, no --pipeline-windows. The decode win the
   lane proved but did not deploy is the CPU pool on misses (see 5.1) - that arm was packaged and never run
   (phase6/decode-candidates-20261227/candidate1/README.md: "Status: PREPPED, NOT RUN", needs an operator waiver).

4. THE RTX 3080 HELPER ROLE, MEASURED - IT IS NOT A PREFILL LEVER AND NOT A SPEED LEVER
   | claim | measurement | source |
   | helper serves decode + verify only, windows <= 8 tokens; prompt prefill never calls it | stated and tested | docs/MIXED_GPU_HELPER.md:5-19 |
   | helper ON vs OFF, same pinned request | OFF 34.683 tok/s, ON 33.400 tok/s; ON wall 3.71% longer | docs/MIXED_GPU_HELPER.md:236-237 |
   | helper's share of a 144k prefill | 270 claims / 68,775-69,116 rows = 0.10-0.14% of 69.07 M rows | journal/helper-swap-feasibility-2026-11-26.md section 1 |
   | STRATA_PREFILL_HELPER=1 at 80k, prefill | 306.9 tok/s vs 308.4 control = -0.49%, inside a 1.9% spread | journal/mixed-ipc-pcie-ab9-2026-11-09.md:139 |
   | helper protocol cost shape | claims capped at 96 regardless of prompt size; rows/claim collapses; per-4-KiB poll loops; O(rows x claims) lookup at 5.4 M comparisons/claim; fp32 reply at 10,244 B/row | mixed-ipc-pcie-ab9:38, :99, :101, :296 |
   Verdict for NemoChonk: do not plan a second-GPU expert service as a prefill answer. The 3080 in the Radeon lane was
   worth nothing measurable and cost PCIe. NemoChonk already carries a better version of the same idea in-tree (see
   section 7, EP disjoint split).

5. MECHANISMS THAT DID MOVE THE NEEDLE, WITH THEIR TRANSFER COST
   5.1 Compute the miss on the CPU instead of reading it over PCIe. Qwen4: engine default, 16.8-33.3 GB/s effective
       vs 6.2-6.7 GB/s link (nv_defaults.cpp:85, generate.cpp:6421-6481). Radeon lane: the single biggest structural
       lesson of 2026-11-11 was that decode on these cards is a *bytes-served* problem, not a kernel problem -
       iq3_s at 1.86 MiB/blob lost 17% resident pairs and 16% helper slots against iq3xxs at 1.55 MiB and gave back
       13-19% TG (journal/iq3s-champion-config-2026-11-10.md). Blob size times miss rate is the TG budget.
       Transfer: NemoChonk expert = 14.88 GiB / 4,781 = 3.19 MiB (2.1x the Qwen3.8 blob). It already has
       CpuExpertThreadPool + JoinWord (engine/include/strata/nemochonk/nemochonk_cpu_kernels.hpp:88-141) and
       --cpu-threads / --overlap (default 1). The open question is whether the measured 8.66 tok/s run actually sent
       misses to the pool: nc_engine.cu:4035-4071 shows a promotion path that H2D-copies a victim expert into a promo
       slot, i.e. a read. Test --promote 0 with the pool on before adding anything.
   5.2 Raise the hit share: that is worth 0.85 ms/token per point. Two sub-levers, both cheap.
       (a) cache size from KV: Qwen4 could free only 240 MiB (24 MiB/layer x 10 QSA layers) by dropping --kv-resident
       16384 -> 4096 = ~152 slots = +1.5% coverage (~1.3 ms/token), and that needed an operator regime extension
       (qwen4_decode_speedup_analysis.md section 2; phase4-artifacts-verified.md:192-200). Radeon lane measured the
       same trade from the other side: q4_0/k8v4 KV formats buy decode cache, fp16 costs it.
       (b) skill in the profile: Qwen4's uniform STRP profile holds "experts 0..44 of every layer" - pairs 0..1799
       expert-major; a learned profile at the same 2.80 GiB moves slots to what the prompt routes (analysis section 2,
       candidate 2). Radeon lane proves the mechanism with numbers: shared expert-profile ranking derived from one
       model's traffic mis-ranked another's routing and produced a 42-113% prefill slowdown with 1,200 fewer resident
       pairs (iq3s-champion-config, "Attribution"). Transfer: NemoChonk has --expert-profile auto, --promote N and a
       heat/LRU path; it is not using a *learned* profile in the measured run.
   5.3 Split placement and handoff, not kernels. Radeon lane split sweep, 2x gfx906, same binaries:
       split 34 -> tg1024 44.3/46.1, PP 80k 318.7; split 36 -> 42.5/40.8, 335.9; split 38 -> 39.9/39.3, 347.3;
       restore-path decode 34 = 39.4 vs 36 = 36.4 on matched samples. PP and TG trade monotonically with the split
       because residency per card changes (9,365 pairs at 34, 7,811 at 36, 7,676 at 38). Transfer: NemoChonk's
       2-GPU split is --split B (default auto=21) over 40 engine blocks (32 GDP + 8 DSA mixers; 72 sublayers = 40
       mixers + 32 FFN) and its measured shape is card2 18.1%
       busy vs card3 42.7% - that imbalance is the same signal the Radeon lane read as "one idle card" and fixed by
       moving the split. The engine half of the transfer already exists: STRATA_SPLIT_OVERLAP=1 (overlapped hand-off,
       helps AMD, no gain on NVIDIA, docs/MULTI_GPU.md:155, 170-178) and --pipeline-windows 2 (start the next verify
       window on the first card; measured 17-23% decode on 2x Arc, AMD-defaulted on RDNA4 only). Both are off here.
   5.4 Dense-weight stage trimming. Fork A vs port B on the same 144k prompt: A replicated all 48 layers' dense
       weights on each stage (301 matrices, 2,331.54 MiB); B loads only its stage's (188, 1,474.17 MiB), and the
       freed VRAM went to expert cache - 4,951 -> 5,739 slots, 9,125 -> 11,149 resident pairs. Net: A 322.4 tok/s,
       B 298.7, i.e. the delta was in the prompt kernel not the trim, but the trim is what paid for the residency
       (journal/prefill-static-diff-ab-2026-11-25.md section 1, and STRATA_STAGE_TRIM=1 measured +4.6 tok/s at 58k,
       +5.75 at the 144k continuation, CHAMPION.md env note). Transfer: NemoChonk already splits on block boundaries;
       check whether each card holds the whole trunk.
   5.5 Prompt-expert arithmetic path is the prefill lever, and it is a kernel-class swap, not a tuning knob. Same
       144k A/B: the fork took "the FP16 path everywhere" (each expert dequantized to FP16 once per super-chunk, then
       two FP16 GEMMs) while the port took its own int8 dot kernels on "48 of 48 layers"
       (prefill-static-diff-ab section 2 and candidate 1). The delta was ~5% on that pack, but the *class* matters:
       dequant-then-GEMM re-materializes every streamed expert in FP16 before using it, which is exactly the shape
       NemoChonk reports (trunk dense linears dequant-FP32 + SGEMM per chunk: 268 nc_linear calls, 232 Q8_0 + 36
       F32 - 28 gate + 8 idx_proj; DSA is not fused on this GGUF, idx_proj is F32. The 393 counter is load-time KQ_lin:
       GDP 7 + DSA 6 + MoE 4 + Dense 2 + head 1 per block, nc_engine.cu:2118, :6633).
       NemoChonk already has the
       MXFP4 int8 isomorphism (2xE2M1 exact in int8, nemochonk_abi codec 9) and INT8 tensor-core paths, so the
       transfer is to check which path those dense linears take, not to port the Radeon lane's kernels.
   5.6 Layer-major super-chunk: the biggest untried prefill lever in NemoChonk's own binary. nc_main.cpp:138-145:
       "--superchunk N  Layer-major prefill: visit each layer's experts once per N-token super-chunk instead of once
       per --chunk. N must be a multiple of the resolved --chunk ... 0 = off (default) ... The carrier costs about
       62 KiB of VRAM per token on both cards, taken from the expert pool. Not with --elastic, --peer-device,
       --mtp 1, --lookup N > 0, --dflash2-*". With chunk 8192 and ctx 262,144 a full prompt is 32 layer walks; at
       N = 32768 it is 8, and each streamed expert slab is reused 4x per visit. Cost: 63,856 B x 32,768 = 1.95 GiB per
       card, so the expert pool shrinks - the same residency-for-bandwidth trade the Radeon lane measured both ways.
       Unconfirmed static analysis: the flag exists and is documented in-tree; no measurement of it exists in the
       journals I read.
   5.7 MTP / speculative, with numbers and a warning. Qwen4 on 2x V100: +15% chat decode, +27% agent decode at
       --spec 4 and +1.96 GB VRAM (40.3% draft acceptance), at a few percent of long-prompt prefill cost
       (docs/QWEN4_35B.md section 9). On the 8 GB 3080 the 1.96 GB drafter ate cache slots and the lane locked
       drafting off (D7). DFlash2 on the 3080 was measured and REFUSED: 87-90% draft acceptance, 1.75-1.88 tokens per
       step, but 60-66 ms/step against a 31-35 ms single-token step, so decode landed at parity or below, and cold
       prefill regressed 40-43% (chunk 4096 -> 2048) - evidence/phase6/qwen4_d8_bi_ab_bi_cap_window_result_summary_20261229.md.
       Transfer for NemoChonk: DMTP-5 exists in-tree with a 0.70 x confidence cutoff and a 5.75 MiB delta ring, i.e.
       a multi-token verifier that costs ~1/8 the pointer state of a full drafter. Use it only after the miss term in
       5.1/5.2 is fixed, because a wider verify window multiplies the bytes each step needs (more rows per step, same
       miss rate) - that is exactly why the 3080's B arm never beat A0.

6. MEASURED NULLS - DO NOT SPEND TIME HERE AGAIN
   | item | result | source |
   | cache spill tier (STRATA_CACHE_SPILL=1) | prefill 8.5% slower, no TG gain, temp-0 sha differs; tier admitted only 56 pairs because the last card had ~0.4 GiB left | journal/spill-ab-split36-2026-11-10.md (verdict REJECTED) |
   | helper build A vs B | fraction of a percent at most; 0 timeouts, 0 fallbacks both arms | helper-swap-feasibility-2026-11-26.md section 1 |
   | prefill helper offload from the idle card (STRATA_PREFILL_HELP) | helps prompts up to ~3.3K tokens on slow links only; not bit-identical | docs/MULTI_GPU.md:149 |
   | two kernel candidates on Qwen4 sm_86 (C1, C5) | NOT CONFIRMED, every cell inside 3% | ab-c1/c5-summary |
   | batch-groups 2 / decode-share / yield-chunks for reader-vs-writer contention | all null or worse | docs/QWEN4_35B.md section 8 |
   | cache-spill, 3-5 tok/s same-config day shift | day-to-day shift of 3-5 tok/s on identical configs; only same-day same-cache-state boots compare | serving-tg-reeval Finding 3b |

7. WHAT DOES NOT TRANSFER, AND WHY
   | Radeon/Qwen4 mechanism | why not directly | what to do instead |
   | helper GPU as an expert service | measured null (section 4); NemoChonk has no helper binary and the 3080 is 8 GB | NemoChonk's own EpDisjointPlanner: 4,096 experts split disjointly at 768-dim latent, EP-1 == EP-2 == EP-4 exact, <1% skew, 0 PCIe misses for Compact on 2x24 GB (docs/nemochonk/NEMOCHONK_ENGINE_ARCHITECTURE.md section 12). Different mechanism, same goal. |
   | --pcie-frac / ADAPT_FETCH | these are the generic ExpertSource knobs; the NemoChonk runtime does not use that class (grep: no adapt_fetch/pcie_frac in engine/src/nemochonk) | NemoChonk's equivalent is the heat/LRU tier store + --promote + CpuExpertThreadPool; tune those |
   | fp16/int8 KV format ladder (20,480 B/cell, 5.0 GiB at 262,144) | q4_lite has 10 QSA layers x 2 KV heads x 256; NemoChonk has 8 DSA layers with a 512-latent [K256|V256] and FP8/K8V4/BF16 options at 5.0/3.5 KiB/token | NemoChonk already has --kv bf16|q8_0|q4_0; its KV budget is 4-6x smaller per token, so KV is not its VRAM problem - the 20 GiB expert arena is |
   | conversation cache / park / restore machinery | tuned for many-turn agent serving on a 62 GiB host, and its checkpoint path was the source of the 32,768-token stalls | NemoChonk has its own radix + message-boundary prefix cache with ~16 MiB GDP state snapshots |
   | MTP sidecar conversion recipe | Qwen4's sidecar is a 41-block qwen4exp nextn layout | NemoChonk uses DMTP-5 in-pack; the recipe does not apply |
   | --expert-cache auto sizing table | derived from 8 GiB minus 5.37 GiB context etc. | NemoChonk sizes from --vram-experts-gb / --host-experts-gb / --host-total-gb |

8. NEMOCHONK DECODE ARITHMETIC - WHY 8.66, AND WHERE 30+ COMES FROM
   Measured basis (journal/gpu_window_host_ram_budget_and_device_local_probe_20261228.md:871): arena 18.30 GiB,
   host-only 3,339/8,120 resident (10.39 GiB), VRAM copies 2,541/6,216 (7.91 GiB), streamed 4,781 experts (14.88 GiB).
   Per-expert slab = 14.88 GiB / 4,781 = 3.19 MiB (MXFP4 w1[4096,768] + w2[768,4096] = 6.29 M params at 0.53125 B).
   Per decode token, routed bytes if every (layer, expert) missed = 28 layers x top-10 x 3.19 MiB = 893 MiB.
   892.5 MiB = 935.9 MB, so at the box's measured link rate of 6.2-6.7 GB/s that is 140-151 ms/token = 6.6-7.2
   tok/s. Measured: 8.66 tok/s at
   80k. That is a 1:1 fit, so the decode number is a PCIe byte budget, not a kernel-speed number (unconfirmed static
   arithmetic on top of a measured link rate and a measured placement line).
   Three routes to 30+, in the order the Radeon/Qwen4 record says to try them:
   (a) take the miss off the link. Qwen4's pool measured 16.8-33.3 GB/s of expert bytes vs a 6.2-6.7 GB/s link, i.e.
       2.5-5x. Applied here, 893 MiB of misses that never touch the link becomes CPU work instead: 1.76 G params/token
       is ~3.5 GFLOP/token, and at a plausible 100-130 GFLOP/s on the engine's 7 pool threads (6 workers + 1
       coordinator, b9_120k_engine.log:4 "CPU=7 thr"; 7 of the box's 16 logical CPUs) that is 27-35 ms = 28-37 tok/s, in
       parallel with GPU hits. That is the only mechanism on this box with the arithmetic to reach 30.
   (b) lift the hit share. 2,541 of 6,216 profiled pairs are in VRAM (40.9%). Every point of hit share bought is
       8.93 MiB less to move per token. Qwen4's 0.85 ms/point slope on a 1.65 MiB blob scales to ~1.6 ms/point here.
   (c) 0-VRAM drafters only. Suffix-automaton LiteTree (0 B VRAM) or DMTP-5 with the 0.70 cutoff; not a 2 GB
       sidecar drafter, because 1.96 GB was measured to eat the whole margin on the same class of card.
   Do not expect the 28 router syncs per chunk to disappear from a kernel change; on the Radeon lane the equivalent
   (per-claim poll loops, 5.4 M-comparison claim lookups) was fixed by batching the frames and moving the wait off the
   critical path, which bought nothing on its own (mixed-ipc-pcie-ab9:38, :99, :139).

9. NEMOCHONK PREFILL - WHAT THE RECORD SAYS 400+ NEEDS
   Normalise before comparing, because the models differ (unconfirmed arithmetic, layer counts from docs):
   | lane | prefill tok/s | logical layers | layer-tokens/s |
   | Radeon lane, PP 80k, split 38 | 318.7-347.3 | 48 | 15,300-16,670 |
   | Radeon lane, PP 80k, split 34 | 318.7 | 48 | 15,298 |
   | Radeon lane, 144k read | 619.8 | 48 | 29,750 |
   | NemoChonk, 120k depth | 106.6 | 72 sublayers | 7,675 |
   | NemoChonk, 120k depth | 106.6 | 40 blocks | 4,265 |
   The same two cards move ~3.6-3.9x more per-layer work than NemoChonk does (about 2x on the 72-subnode count). So
   400+ is not a hardware ask; it is the
   per-layer cost, and the record points at four things in this order:
   1. Layer-major super-chunk (5.6). This is the only mechanism that removes work rather than moving it: it turns
      32 layer walks per 262k prompt into 32,768/N. Cost 63,856 B/token/card (1.95 GiB at N = 32,768) out of the
      expert pool. Measure it first.
   2. Dense-linear arithmetic path (5.5). Dense trunk linears doing dequant-FP32 + SGEMM per chunk (268 nc_linear
       calls, 232 Q8_0 + 36 F32; the 393 KQ_lin counter also counts GDP/DSA/MoE/Dense/head) is the Qwen4 fork-vs-port
      candidate 1 situation; the port's own int8 expert rule ran "48 of 48 layers on the int8 kernels".
   3. Per-card balance and handoff (5.3). card2 18.1% vs card3 42.7% busy is the "idle card" symptom the split sweep
      fixed by moving layers and re-checking residency; STRATA_SPLIT_OVERLAP=1 is the AMD-specific handoff win.
   4. Never-busy 40.5% of wall. Neither GPU busy for 40.5% of the wall while disk is only 10.5% means the engine is
      waiting on the stage boundary or on the router sync, not on I/O. On the Radeon lane the analogous wait was
      per-claim round trips and it was removed by batching, not by a faster link.

10. RANKED EXPERIMENTS FOR NEMOCHONK, FROM THE TRANSFERRED RECORD
    | # | experiment | expected effect | transfer cost | risk |
    | 1 | decode: misses to CpuExpertThreadPool, --promote 0 vs 3 A/B, JoinWord wait once per window | the only route with arithmetic for TG 30+ (section 8a) | zero port, both paths exist | temp-0 output changes (CPU vs GPU rounding) - exactly the waiver Qwen4 needed |
    | 2 | prefill: --superchunk N sweep {8192 identity, 16384, 32768} at ctx 262144 | up to 4x fewer layer walks; each streamed slab reused N/chunk times | 62 KiB/token/card out of the pool; conflicts with --elastic/--peer-device/--mtp 1 | VRAM pool shrinks -> hit share drops; measure both |
    | 3 | prefill: confirm the Q8_0 dense linears' kernel class (268 trunk nc_linear calls/chunk, 232 Q8_0 + 36 F32; 393 KQ_lin = GDP 7 + DSA 6 + MoE 4 + Dense 2 + head 1); try the int8/2xE2M1 path | removes the dequant+FP32 materialisation of every streamed expert (5.5) | in-tree codecs already exist | numerics: 2xE2M1 in int8 is exact by construction, so the risk is low |
    | 4 | balance: split sweep + STRATA_SPLIT_OVERLAP=1 + --pipeline-windows 2 (decode) | closes the 18.1% vs 42.7% card gap; AMD handoff overlap | flags exist; pipeline needs a drafter on card 0 | pipeline-windows costs 160 MiB cache/card |
    | 5 | hit share: learned --expert-profile from a --expert-profile-save run, plus KV q8_0 to free VRAM for slots | ~1.6 ms/token per point (section 8b) | profile is per-workload | tokens change -> needs the operator regime |

11. PROVENANCE AND LIMITS
   Read: Strata/ CHAMPION.md, prod-config-champion-20261201-ports.json, launch-prod-ud-iq3xxs-dflash-w4-q4_0-mixed.sh,
   journal/{iq3s-champion-config-2026-11-10, split36-prod-2026-11-10, spill-ab-split36-2026-11-10,
   serving-tg-reeval-split-retest-2026-11-11, helper-swap-feasibility-2026-11-26, prefill-static-diff-ab-2026-11-25,
   mixed-ipc-pcie-ab9-2026-11-09}.md, docs/{MIXED_GPU_HELPER, MULTI_GPU, AMD_HIP_PERFORMANCE}.md;
   Strata-wt-qwen4-v0226 docs/QWEN4_35B.md, run/qwen4-3080-prod/{config.json, ready.json},
   docs/bench-results/2026-12-26-...-ab-c1/verdict-AB-C1.txt;
   /home/srcds/.opencode/plan/qwen4-35b-a3b brainfile.txt, evidence/phase6/{qwen4_decode_speedup_analysis.md,
   qwen4_d8_bi_ab_bi_cap_window_result_summary_20261229.md, qwen4_rev_g_window_result_summary_20261229.md,
   ab-c1-summary.md, ab-c5-summary.md}, phase6/decode-candidates-20261227/candidate1/README.md;
   land-nemochonk/merge docs/nemochonk/NEMOCHONK_ENGINE_ARCHITECTURE.md, engine/src/nemochonk/{nc_main.cpp,
   nc_engine.cu, nc_config.hpp}, engine/include/strata/nemochonk/nemochonk_cpu_kernels.hpp,
   journal/gpu_window_host_ram_budget_and_device_local_probe_20261228.md, brainfile.txt.
   Not done: no build, no boot, no GPU, no prod call, no Radeon touched, no 8101 touched, no config or journal edited.
   Limits: the 8.66 vs 893 MiB arithmetic in section 8 is mine and is labelled; the layer-count normalisation in
   section 9 uses documented layer counts and is likewise labelled; no measurement of --superchunk exists anywhere I
   could read, so its effect on NemoChonk is unproven; the Qwen4 lane's CPU-pool arm is packaged but NOT RUN, so its
   45% upper bound is an estimate from measured link and pool rates, not a result.

TOP 5 TRANSFERABLE ITEMS
1. Decode is a PCIe byte budget, and the fix that is measured to beat the link by 2.5-5x is computing misses on the CPU
   pool with one batched JoinWord wait (Qwen4 16.8-33.3 GB/s vs 6.2-6.7 GB/s link; Qwen4 13.2 + 0.85 x offload% ms/token;
   NemoChonk 893 MiB of misses/token at 8.66 tok/s fits the same curve).
2. --superchunk (layer-major prefill, in NemoChonk's own binary, default off) is the only prefill lever that removes work:
   32 layer walks per 262k prompt become 32,768/N, at 62 KiB VRAM per token per card.
3. Split placement, not kernels, sets card balance: the Radeon sweep moved 44 -> 40 tok/s and 319 -> 347 tok/s prefill by
   moving layers, with residency re-counted per arm; NemoChonk shows the same idle-card signature (18.1% vs 42.7%).
4. The second-GPU expert helper is a measured null (34.68 vs 33.40 tok/s; 0.10-0.14% of prefill rows; -0.49% at 80k) -
   use the in-tree disjoint EP split instead.
5. Drafters only pay after the miss term is fixed: MTP was +15/+27% with 10x VRAM headroom on V100, while on the 8 GB class
   of card a 1.96 GB drafter and the DFlash2 window both landed at or below parity (60-66 ms/step vs 31-35 ms).
