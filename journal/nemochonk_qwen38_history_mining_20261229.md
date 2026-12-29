NemoChonk prefill speed: what the written Qwen3.8 / Qwen4 / Glimmer history on this box transfers
2026-12-29. Read-only mining lane. Only file written: this one. No build, no boot, no GPU, no prod 8009 call,
no staging, no commit, no contact with other lanes.

Target of the mining: NemoChonk-Nano-95B-A7B prefill on 2x Radeon VII gfx906, best measured 106.6 tok/s at
120k depth (l9a, chunk 8192, journal/nemochonk_parallel_expert_io_prefetch_design_20261229.md:155), goal 400+
tok/s with no quality loss and no context reduction, then decode TG >= 30 tok/s from 8.66 at 80k.

SOURCES MINED (all paths on this box, read-only)
  /mnt/srcds/Strata (Radeon lane, engine 0.1.57) journal/, docs/, brainfile.txt
  /mnt/srcds/Strata-audit/journal-parent.md (874 KB parent log, 2026-12-04..12-09)
  /mnt/srcds/Strata-wt-glimmer-* (63 worktrees incl. 32 glimmer-opt-*, the gfx906 Glimmer speed line,
     2026-12-24..12-28)
     docs/bench-results/2026-12-2[4-8]-gfx906-*/ (RESULTS, README, RUNBOOK, DESIGN notes)
     docs/GLIMMER_GFX906.md (the authoritative gfx906 build/flag/limit page)
  /mnt/srcds/Strata-wt-qwen4-v0226 (Qwen4 lane docs, engine 0.1.74)
  /mnt/srcds/land-nemochonk/merge journal/ (existing NemoChonk designs, for the mapping column)

HOW TO READ THE TABLE
  "kept" = shipped or adopted; "reverted" = measured and withdrawn; "blocked" = prepared, gate never ran;
  "static" = source/host-test only, unconfirmed static analysis, no device number.
  Bottleneck codes for the last column:
    P-attn  prefill attention at depth      P-dense ~348 Q8_0 trunk linears per chunk
    P-moe  MoE routed MXFP4 grouped kernels P-io    expert read/staging/host-RAM path
    P-util two-card starvation and handoff  D-decode TG per token
    PM     measurement method that any of the above needs to be proven on this box

1. THE ITEMS

| # | item | problem it attacked | mechanism | measured before -> after | hardware / config | verdict | applies |
|---|---|---|---|---|---|---|---|
| 1 | per-op timer at 145k depth | nobody knew the split at depth | hipEvent record-only scopes, 11 categories, harvested at end of run | attn 59.7 %, ffn_gu 20.8 %, ffn_dn 12.1 %, qkvg 4.6 %, wo 2.5 % of 3,665,784 ms device time | 2x Radeon VII, Glimmer 30B, chunk 2048, 145,797 tok | kept (instrument) | PM P-attn |
| 2 | same timer at pp512 | - | - | attn 1.4 % of prefill | same binary family | kept | PM P-attn |
| 3 | decode split at 145k | - | - | attn 45.9 % (819.9 us/call), ffn_gu 25.6 %, ffn_dn 12.3 %; 42.63 ms/token of attention | same | kept | PM D-decode |
| 4 | prefill attention scaling | is attention worth optimising | per-band breakdown | +24,000-27,000 ms per 16,384 tokens of context; cost per call 253.5 -> 4,438.6 ms (17.5x for 8x context); 13 global layers = 96 % of prefill attn; swa bands flat 9,500-10,200 ms | 145,797 tok, bands 0..8 | kept (finding) | P-attn |
| 5 | ffn_dn T=512 anomaly | suspected tiling defect | larger T per launch | ffn_dn 173.6 -> 59.1 us/token from T=512 to T=2048 (2.94x); ffn_gu 40.9 -> 33.8 (1.21x) | same | closed as under-fill, no fix | P-dense |
| 6 | chunk 2048 vs 4096 | does chunk size change quality/speed | two chunk sizes, 1,024-token outputs | prefill 77.29 (chunk 2048, contaminated) / 79.10 (chunk 4096) / 77.99 (chunk 2048) tok/s, i.e. 1.40 % with a 1.52 % clock confound against it; all three legs produced the SAME 1,024 ids (e9fa52fd...) | 145,797 tok, ctx 262144, temp 1 | neutral, not adopted | P-attn PM |
| 7 | --prefill chunk 8k/16k/32k | same question on the Qwen lane | - | throughput-neutral; read share dominated by staging not by chunk | 2x VII + 3080 helper, IQ3_XXS | neutral | P-io |
| 8 | layer-major prompt walk | each layer's streamed experts re-read once per chunk | read each layer's experts once per super-chunk instead of once per 8,192-token chunk | first word after 32K 141.8 s -> 27.7 s; 20K 98.8 -> 17.5 s; 8K 41.8 -> 15.2 s; decode 38.4 -> 38.6 tok/s; 12/12 needles, KL 0.0007-0.009 | 2x RTX A4000 16 GB, IQ3_XXS, streamed experts | kept as an option; the 0.2.7 default it describes was revoked later (item 9) | P-io P-moe PM |
| 9 | layer-major default now OFF everywhere | A6000 regressed | - | chunk-major reads a 32K prompt 37-55 % sooner on 2x A6000, level at 8K | engine/include/strata/core/sm120_series.hpp:192-199 | reverted to OFF; still env-selectable | P-io |
| 10 | small-card prompt path | small expert cache forces small chunks | unfused experts + layer-major from 2 chunks on | 20K/32K TTFT -44 %/-50 % at chunk 2048-5888; but +1..+25 % from chunk 8,192 on | 1 CUDA card, native IQ pack, sm120_series.hpp:206-238 | kept, gated | P-io P-util |
| 11 | --prefill-pipe ratio and STRATA_PIPELINE_CHUNKS=2 | overlap the two stages of a split | split the prompt into 2 chunks and overlap | PIPE=1.1 -> 29 chunks, 80k 48.17 -> 161.3 s (3.3x); CHUNKS=2 -> 80k 48.9 -> 58.7 (+20 %), 8k 8.36 -> 11.48 (+37 %); parity exact in both | 2x VII + 3080 helper, split 32 | REVERTED, "dead at every granularity" | P-util |
| 12 | split 32 -> 40 -> 44 -> 46 | the peer stage is the slow stage | move layers primary-ward | 8k 8.36 -> 7.08 -> 6.26 s; 80k 48.89 -> 41.42 -> 37.37 s (peak 44, -23.5 %); 46 regressed to 44.14 s because the chunk budget collapsed to 8 chunks/leg | same rig, layer_split only | kept (44 adopted) | P-util |
| 13 | L5 span decomposition | where does an 80k prompt go | per-stage spans, both GPUs | gpu0 17.7 s + gpu1 19.3 s + ~12 s handoff of a 49 s leg; peer attn 0.06 %; peer barrier 96-99 % = 5.3 GB/layer of expert blobs over PCIe | split 32, 8 GiB peer | kept (finding) | P-util P-io |
| 14 | cache-spill tier (STRATA_CACHE_SPILL) | later-stage card ~2.8 GiB idle | fill it with pairs no cache holds | 80k prefill 335.9 -> 307.4 tok/s (-8.5 %); TG 42.5/40.8 -> 40.7/40.8 (no gain); only 56 pairs admitted, 0.09 GiB | split 36, fp16 KV | REVERTED | P-io |
| 15 | STRATA_STAGE_TRIM carrier | decode cold path | trims stage weights to free cache | trim off: cold TG 29.4 -> 23.1 (-21.4 %), slots 5,739 -> 4,951, card-1 pairs 5,410 -> 4,174 (-22.8 %) | v0219, split 38 | kept ON (it is the carrier, not a bonus) | D-decode |
| 16 | VRAM reserve sweep 256/256, 128/128, 64/64 | free VRAM vs slot count | two reserves | 80k 344.7-349.6 (256) / 346.8-349.5 (128) / 347.8-351.6 (64); TG 44.3/40.5 / 42.0/38.8 / 39.0/38.7; free 404 / 278 / 37 MiB; 64/64 gate FAIL in the driver-paging zone | iq3xxs split 38 v0219 adaptive ON | 128/128 champion | P-io D-decode |
| 17 | promote=0 (no host->VRAM expert promotion) | avoid the promote read | pin residency | read volume -21 to -24 % but 10-21 % SLOWER (l7a 78.8 vs l5a 87.7 at 8k; l7b 82.7 vs l5b 105.0 at 16k); host-only experts 3,549 -> 5,205 | NemoChonk l5/l7 legs | measured, rejected | P-io |
| 18 | read-once request window | a prompt re-read within one request | request-scoped pinned window, refcounted over a split | build +999 LOC, hook before read_direct; no GPU number | commit c89d626480 (Strata) | static, unmeasured | P-io |
| 19 | disjoint helper/primary experts | 1,900-2,000 duplicate slots | keep helper-owned pairs out of primary promotion | 32K cached request 81.5 -> 94.1 gen tok/s, 12.997 -> 11.417 s (historical, that author's rig) | 2x RTX 3080 20 GB, SM86, IQ3_S | kept opt-in; not this box | P-io |
| 20 | disk cache park/restore | cross-boot continuation without a full re-read | stream the conversation to disk, restore on mount | 12,175 tokens restored in ~7.8-8.1 s at ~830 MB/s vs ~42 s full reread (~5x); 6.5 GB file; PP 605.1/603.1/602.8 tok/s flat, TG 41.2/41.2/41.6 flat, hashes identical | 2x VII, split 32, DFlash2 | kept, promoted to prod | P-io PM |
| 21 | restore wall, 3 streams -> 2 | restores were 15.5 s at 32K | kill the third copy stream | 32K 1.45x, 96K ~1.5x faster (10.0-11.2 s / 28-30 s); disk sustains ~250 MB/s either way | same | kept | P-io |
| 22 | staging path attribution | is prefill read-bound | cache-insensitive sweep | experts_host = 93-99.99 % of every chunk wall; 291.9-300.0 tok/s across a 7.6 GiB cached_start range | Qwen lane, dec144k | kept (finding) | P-io P-util |
| 23 | helper prompt tier (STRATA_PREFILL_HELPER) | offload expert rows to the 3080 | claim rows per chunk | 8k 192.25 -> 198.0 tok/s (+3.0 %); 80k 308.1 -> 305.7 (-0.8 %); claims capped at 96 so rows/claim collapses 2,330 -> 256 | 2x VII + 3080, v0210 | par, not promoted | P-io P-util |
| 24 | helper pipe (PREFILL_HELPER_PIPE) | hide the IPC cost | pipelined claim frames | 8k 196.4 (below plain helper 198.0), 80k 305.3 (below 308.1) | same | REVERTED, par/dead | P-util |
| 25 | helper binary swap | last unseparated axis | swap engine/helper builds, protocol v2 | prompt-tier claims 0.10-0.14 % of 69.07 M expert rows per 144k prefill; arm spread 1.1-4.5 % | 4 recorded legs | null-result design, never run | P-io |
| 26 | helper-window lock diet | a stalled peer froze the OTHER channel 90 s | release the device lock before the reply write | source fix only (d596de441c) | serve/helper | kept | P-util |
| 27 | IPC cost shape | is it bandwidth | per-claim accounting | per-claim memsets, O(rows x claims) lookup at 5.4 M comparisons/claim, per-4-KiB poll loops; reply 10,244 B/row; transfer 22.2 % of prompt wall at 8k, 0.7 % at 80k | AB9 window | kept (finding) | P-io |
| 27a | engine span decomposition (router vs expert) | where does a layer's time go | per-span counters STRATA_ENGINE_SPANS=1, 256 claimed MoE layers | router 64.6 % (52.6 ms/layer), expert 18.2 %, helper wait 9.1 % (mostly hidden), attn 4.0 %; spans cost 8.129 vs 8.126 s = zero | 2x VII + 3080, 8k prompt, split 32 | kept (finding) | P-util PM |
| 27b | router sub-span | is the router compute or a wait | sub-spans inside the router span | barrier drain 99.1 % of the router span, so the router is a WAIT, and the real gap sits outside the layers | same window, commit 9cebffd80 | kept (finding, corrects item 27a) | P-util |
| 28 | sdot4 / dp4a lowering | decode GEMV rate | v_dot4_i32_i8 instead of scalar | tg128 19.59 -> 25.31 (+29.2 %), tg256 19.48 -> 25.15 (+29.1 %), prefill +-0.1 %, bit-exact vs the temp-0 sha | 2x VII, Glimmer, ON build e9aeb5a4 | shipped then REVERTED to OFF 2026-12-25 (later NaN) | D-decode |
| 29 | wave64 GEMV decode variant | same | 64-lane GEMV | -14.1 % tg128, -14.5 % tg256 | same sdot4 build | dropped, never merged | D-decode |
| 30 | Step-0 dot-throughput microbench | is 400 tok/s reachable | three integer/fp dot paths | sdot4 2.0162e13 MAC/s (72.9 % of per-card ceiling), scalar 3.9696e12, fdot2 9.5703e12; 400 tok/s needs 10.07 TMAC/s = 50 % of one card; 2-card ceiling 4.032e13 only if both cards issue sdot4 in PARALLEL | card2 alone, gfx906 | kept (the arithmetic gate) | PM P-moe |
| 31 | packed FP16 GEMM, dot2 | prefill GEMM rate | v_dot2_f32_f16 packed f16 tiles | pp512 180.9, pp2048 207.8 tok/s (vs 53.7 / 91.0 baseline) but quality FAILED (KL 1.66e-3, top-1 98.02 %, greedy 3/8) | Glimmer, gfx906 | REJECTED for quality | P-dense |
| 32 | packed FP16, scalar-order rewrite | same, bit-exact | two ordered v_fma_f32 per k-pair | pp512 53.74 -> 83.18 (+54.8 %), pp2048 91.04 -> 107.31 (+17.9 %); 32k device gate byte-identical a2d113a9 | merged 8de4c56a stack | kept | P-dense |
| 33 | Lever A dense tiled GEMM | no WMMA on gfx906 | 128N x 128T tiles, 1/2/4-row variants, LDS swizzle | pp512 +46.7 %, pp2048 +18.1 %, 145k -6.82 %; bit-exact gate PASSED on both cards across 5 shapes | 2x VII | kept | P-dense |
| 34 | v2b long-context prefill attention | attention at depth | 4 query rows x 8 heads, KV tile 32, online softmax, ROWS=12 | pp512 -0.14 % (inside 0.78 % spread), 145k -1.69 % clock-matched | 2x VII | kept | P-attn |
| 35 | stack LeverA + v2b + ROWS12 | both | - | 145k 1885.0 s -> 1732.5/1735.3 s (-7.94 % raw), near-additive (+0.47 % off the multiplicative product) | 145,797 tok | kept | P-attn P-dense |
| 36 | merged 8de4c56a vs stack | add packed FP16 to the stack | - | +3.88 % paired (ABBA, two aggregation orders agree to 0.01 %); below the operator 10 % bar, so no speed claim; decode 11.4-11.5 both | 145,797 tok, engine 8de4c56a | orientation only | P-dense |
| 37 | sliding-window prefill attention | 39 of 52 layers are windowed | cap the KV span at sw_win 2048 | +0.52 % at 145k, i.e. speed-neutral | 145,797 tok | measured, no change | P-attn |
| 38 | KV tile 32 -> 64 | barrier count in the prefill attention | one 64-key LDS tile | barriers 2,048 -> 1,024 at 32k, 9,114 -> 4,558 at 145k; staged bytes unchanged | static probe, RUNBOOK only | not built | P-attn |
| 39 | split-KV wave64 DECODE attention | decode attn was the target | wave64-native kernel | quality FAIL (KL 1.69e-3 vs 5e-4, top-1 97.998 % vs 99.8 %) and 5.09 % SLOWER (23.475 -> 22.280 tok/s); drift uniform over all 8 prompts | Glimmer, 512-prompt regime, interleaved OFF ON ON OFF | REJECTED | D-decode |
| 40 | EXP1 packed softmax state | 8 expf + 8 max per lane per key | one m_max/l_sum per 4-lane group, xor-gathered | expf 8 -> 2, v_max 8 -> 2, insns 794 -> 784; 32k device output byte-identical, 3 of 3 repeats | gfx906, ROWS=12 | kept | P-attn |
| 41 | S1 slot-order accumulators | contraction freedom broke bit-exactness | state fmaf(o, alpha, p*v) per slot | v1 had v_fma_mix 16 (slot 0 absorbed v's convert); v2 77 VGPR, 0 spills, 12 v_fma_mix, 32k gate passed | gfx906 | kept (v2) | P-attn |
| 42 | EXP1 select-a branch-free head select | 3 s_and_saveexec + 6 s_cbranch + 34 v_cndmask per key loop | integer-mask select | host test bitwise-equal to the ternary chain, incl. -0.0 and NaN payloads; ISA delta NOT measured | host only | static | P-attn |
| 43 | packed tile config table | fill at M=512 | 5 tiles selectable by env | Auto reproduces the shipped 64x128/128x128 rule character for character; LDS 16,384/24,576/32,768 B; ffn_down M=512 N=768 -> 48 CTAs of 120 slots | host only | static, no speed | P-dense |
| 44 | W1 dot2 pair precision | did dot2 explain the quality loss | four arithmetic models vs fp64 on real GGUF weights | dot2 p50 1.47e-06 / rms 1.069e-4 at K=19968 vs two-round fmaf 2.035e-06 / 1.177e-4: dot2 is the MORE accurate path; shipped tiled kernel bit-identical to the one-dot2-per-pair probe (0 of 24,960 elements) | card2, real W tiles | kept (clears dot2, moves blame to tile_mib and launch geometry) | PM P-dense |
| 45 | QKV fuse (solo T=1 Q + stacked KV) | decode QKV launches | one fused GEMV | gate BLOCKED: pinned binary is sdot4-ON and cannot be graded | gfx906 | blocked | D-decode |
| 46 | Q6_K scale span loads | Q6_K unpack | planar scale loads | gate BLOCKED on the same sdot4 NaN, and the pinned baseline came from a different binary generation | gfx906 | blocked | P-dense |
| 47 | Q5_K/Q6_K three-plane repack | unpack cost | matrix-global planes, 16-byte aligned | CPU: every scale/weight bit-exact, scalar dot identical on 4 real shapes; device dot NOT run (DP4A order differs) | host only | static | P-dense |
| 48 | Q5_K decode super-block pipeline | decode weight fetch latency | prefetch the next super-block | decode 17.90 -> 12.75 tok/s (-28.5 %); VGPR 2,833 -> 3,272, spills 59 -> 328, decode GEMV 53 -> 67 VGPR (4 -> 3 waves = -25 % occupancy); prefill unaffected | gfx906, pp512/gen256 | REVERTED | D-decode |
| 49 | per-op timer on the merged binary | shares and speed from one binary | cherry-picked timer onto 6d0a0e622b | build only (9,064,968 B, sha 61906238); 32k device gate PASSED; 145k leg not run | merged stack | pending | PM |
| 50 | rocBLAS tuning table | library default solution per shape | enumerate solutions, pick per (shape, dtype) | 164 solutions/shape enumerated on the served FP16 down GEMM (N=2560 K=640); faster kernels at T=128-2048: T128 1.64x, T256 1.45x, T512 1.50x, T1024 1.69x, T2048 1.52x; the library default is already best at T >= 4096; the table was written but never wired into prod | gfx906, ROCm 6.1.0 + xnack rocBLAS | candidate table only (the NemoChonk hook and producer landed inert, ba6695123b) | P-dense |
| 51 | rocBLAS dispatch observer | no visibility into picks | JSONL per lookup and call | source only (81f878de10) | - | kept, opt-in | PM P-dense |
| 52 | STRATA_HIP_PROMPT_F16 | 16-bit prompt GEMMs ran FP32 | FP16 in and out | 2x RX 6900 XT IQ3_S: 9.4K/34.7K/105.8K prompts 439/466/461 -> 744/915/926 tok/s; RDNA2 268-395-token follow-up 1,851 -> 1,635 ms; gfx1030 fresh 745-1,569 tokens -3.3 %, 4,859-6,690 -1.0 %; NOT bit-identical; NOT measured on gfx906 | RDNA2 / RDNA3 | kept opt-in, unmeasured here | P-dense |
| 53 | prefill atomics pin | temp-0 drift, routing changed chunk 2 | hipblasSetAtomicsMode(NOT_ALLOWED) | 144k prefill ON 571.0 vs OFF 571.1 tok/s (-0.02 %, inside +-2.1); the drift class gone in that window | same binary 7908b992, 3 legs per arm | kept as a validity condition | PM P-dense |
| 54 | atomics root cause | who allows atomics | hipBLAS backend allows atomics by default, tree calls no setter | VERIFIED: no rocblas_set_atomics_mode anywhere in src/include; split-K solution wobble -> +-1 expert maxr-flat deltas | pinned tree 321023f602 | kept (finding) | PM P-moe |
| 55 | int8-native vs FP16-dequant expert GEMM | which expert kernel class is faster | own int8 dot kernels vs dequant+FP16 GEMM | 143,893-token cold prefill: FP16 path 322.4 tok/s vs int8 path 298.7; short shape the other way (pp2k ~84 vs ~72, pp8k ~182 vs ~161); TTFT carries a ~3.3 s fixed charge | 2x VII + 3080, 48 layers | open, arm effect at 144k inside spread | P-moe |
| 56 | CUDA graph capture per verify width | launch overhead per window | one graph per T, ~20-35 MiB each | first-use capture needs VRAM headroom at 404/504 MiB free (journal/split38-prod-2026-11-10.md:39); node-priority graphs +1.8 % decode with STRATA_QIL=1 | docs/DETAILS.md:1084-1091, :1609 | kept | D-decode |
| 57 | prompt-lookup windows --lookup-max-t | file rewrites and edit turns | up to 16-token lookup windows | rewrite/edit turns +11 to +14 % decode (RTX A6000 IQ3_S), +13 to +18 % (P100 IQ3_XXS); prose within 1 %; 16 costs 3-4 % on prose | CUDA one-GPU | kept default 12 where eligible | D-decode |
| 58 | MTP draft layer | decode per token | draft + verify | 2x V100: 116.8 vs 101.7 (+15 %) generation, agent turn 122.6 vs 96.7 (+27 %); prompt 2,443 vs 2,548 tok/s (no prefill gain); acceptance 40.3 % at --spec 4 | Qwen4-35B-A3B | kept | D-decode |
| 59 | DFlash2 q4_0 drafter | decode | q4_0 draft rows | one-shot decode 13.16 -> 25.35 tok/s (+93 %) short prompt; the long prompt failed at prefill chunk 2 in that build | 2x VII lane | kept, defect fixed later | D-decode |
| 60 | warm temp-0 determinism | a temp-0 repeat must be reproducible | freeze every engine-side mechanism | three legs of one frozen 154,734-token payload gave three mutually distinct token streams (1,503/894/940, then 1,653/1,040/1,096); every engine-side pin excluded by construction; helper boundary is the leading suspect | engine 638131f9, helper bd0e9971 | open bug, rule-55 gate suspended on that shape | PM D-decode |
| 61 | iq3s split sweep 32/34/36/38 | split point for TG vs PP | layer split | split-38 PP 326 vs split-34 318 tok/s, TG 33.8 vs 44.3: more primary layers = more PP, less TG | IQ3_S, spill off | kept (split 34-36 for TG) | D-decode P-util |
| 62 | --pipeline-windows 2 | two cards serial through the host | card 0 starts the next verify window while card 1 verifies | decode 49.2 -> 66.9 tok/s (+36 %), prompt 353 -> 353; + --trim-stage-weights prompt 371 | 2x MI50 16 GB, IQ3_XXS, spec 3 | kept opt-in, gfx906 default OFF | D-decode P-util |
| 63 | STRATA_SPLIT_OVERLAP | same | overlap the split stages | 30.7 -> 32.7 tok/s pooled (+6.5 %), inside the drift band | 2x VII + 3080 | inconclusive | P-util |
| 64 | helper L2 stream split | peer stream contention | split the L2 copy streams | no gain | 2x VII + 3080 | REVERTED | P-util |
| 65 | prefill seam wiring | one place for the chunk boundary | seam ahead of CLI and HTTP paths | wiring + tests only; chunker internals untouched | merge journal 2026-12-24 | static | PM P-io |
| 66 | concurrency read+decode (STRATA_PIPED_CONCURRENT) | a reader starves writers | concurrent piped slots | 3 writers + 45K read 9-33 -> 29-47 tok/s; reader 5,900 -> 4,442 tok/s | 3x V100, 256K | kept opt-in | P-util |
| 67 | q8_1 activation-image ring (STRATA_HELPER_XQ_RING) | the q8_1 image was staged and copied per claim | mapped ring, 2 slots x max_t(8) x 80 blocks x 36 B = 23,040 B/slot, ~90 KiB pinned for a 2-stage split, depth-2 indexed by step parity | CPU parity: the q8_1 triple identical; host lane only, no GPU number | helper socket path, commits 528b51ee1e..6f01d04d1f | static, unmeasured | P-io |
| 68 | gfx906 suffix drafter and verify width | speculative decode on this card | drafter off by default; verify width capped at 16 rows so a verify stays on the quantized small-batch path | wider than 16 rows would move to the tiled prefill GEMM, which re-unpacks weight tiles every step and costs more than the accepted tokens return; no speedup claimed or measured | gfx906, docs/GLIMMER_GFX906.md:141-146 | kept as a cap | D-decode |
| 69 | P4a expert-row fold | per-token Dm footprint and stream volume in the prompt loan | fold the expert rows into one group-sized buffer | claimed -18.8 % prefill wall (466.7 vs 575.0 s), then withdrawn: the gain tracks host staging throughput (~1.0 -> 1.2 GB/s) and the same window's no-fold arm read 315.8 tok/s, faster than the fold arm | Qwen lane, MMQ=1 helper off, 4 h and two builds apart | repair gates stand 9/9, the speed attribution REVERTED | P-io PM |
| 70 | DPM / clock regime on the two cards | decode rounds where the cards idle at 52-72 W against 300 W peaks | force the high performance level | the same window's host-feed-starvation reading was REFUTED on its own evidence (the leg was 88 % prefill, and card3 idles by construction because its structural duty is 18/48); the idle share does not track TG | 2x VII + 3080 | finding stands, attribution corrected | D-decode PM |

2. WHAT EACH THEME ACTUALLY SAYS

2.1 At 120k depth the prefill is not a GEMM problem
  The single most important number on this box is the 145k per-op split (item 1): attention 59.7 %, all three
  GEMM categories together 37.5 %. The identical binary family puts attention at 1.4 % on a 512-token prompt
  (item 2). Anything inferred from short-prompt benchmarks is the wrong operating point by a factor of 43.
  Attention cost per call rose 17.5x while context rose 8x, and the growth is +24,000 to +27,000 ms per 16,384
  tokens of added context (item 4). For NemoChonk that inverts the compute-track design's own ranking: the
  design puts sparse attention + GDP WY at only 3-5 % of the chunk and MoE/dense GEMM at 32-45 %
  (journal/nemochonk_prefill_compute_track_design_20261229.md, section 1). That may still be right for
  NemoChonk, because its attention is a 2048-token top-k sparse gather over 8 of 40 blocks rather than 13 dense
  global layers over 145k keys, but it is now an ASSUMPTION, not a measurement. The first thing the compute
  track needs is the per-stage timer on a real 120k leg, which is exactly item 1's instrument ported to
  nc_engine.cu. Until then the 40.5 % "neither card above 50 % busy" figure is the only measured statement
  about where the 76.85 s prefill budget per chunk goes (77.4 s is the whole leg and includes the decode tail;
  journal/nemochonk_prefill_compute_track_design_20261229.md rev 4 uses 76.85 and corrects the 77.4 in its own
  defect table).

2.2 Attention can be made cheaper only inside a hard quality bar
  Four attention attempts, four different outcomes, and the pattern is the useful part:
  - v2b (item 34), a pure retiling of query rows and KV tiles with no change to the reduction order, is
    quality-safe and worth 1.69 % at depth. Small.
  - EXP1/S1 (items 40, 41), moving the softmax state so one lane per 4-lane group owns a head, cut expf from 8
    to 2 per lane and 794 to 784 instructions with the 32k device output byte-identical. That is the shape of
    change that survives: no arithmetic reordered, only work removed.
  - split-KV wave64 DECODE attention (item 39) changed the reduction tree, failed the strict bars by 3.4x on
    KL, and was 5 % slower anyway.
  - sliding window (item 37) was neutral, because 39 of 52 layers were already capped.
  - KV tile 32 -> 64 (item 38) is the one cheap unbuilt idea: barriers halve at every depth (9,114 -> 4,558 at
    145k) with staged bytes unchanged.
  The transferable rule: on gfx906 an attention change is adoptable only if it removes instructions or barriers
  without touching the summation order, and it must pass a 32k device gate on the OUTPUT sha before any timed
  leg. Every failed attempt above failed that gate first.

2.3 Dense GEMM: 1.5-3x is available, and the bit-exact version already exists
  Lever A (item 33) is the largest single clean win in the corpus: +46.7 % pp512, +18.1 % pp2048, and it cost
  6.82 % at 145k (dense GEMM matters less there). Packed FP16 written in scalar order (item 32) added +54.8 %
  pp512 and +17.9 % pp2048 on top. The non-bit-exact dot2 version reached 180.9/207.8 tok/s (item 31) and was
  rejected on quality - and item 44 then proved dot2 arithmetic is not the reason (dot2 is more accurate than
  two-round fmaf; the packed tiled kernel is bit-identical to the one-dot2-per-pair probe). The quality loss
  lives in tile_mib 64 vs 32 or in the BM-64 launch geometry, neither excluded.
  For NemoChonk the analogous move is item 52: the ~348 Q8_0 trunk linears per chunk are dequantised to FP32
  and run SGEMM (nc_kquant_kernels.cu:1535-1568). Use the trunk call count, not the load line's KQ_lin=393,
  which counts every K-quant linear at load time including the token and output heads
  (journal/nemochonk_dense_prompt_gemm_gfx906_design_20261229.md, section 1.3). On the same engine family the same switch to FP16-in/FP16-out
  prompt GEMMs gave 439/466/461 -> 744/915/926 tok/s on 2x RX 6900 XT, i.e. 1.7-2.0x, and it is NOT
  bit-identical. That is a rounding change and needs the operator, but it is the single largest unmeasured
  lever in the NemoChonk design and the precedent is already a shipped switch.
  Item 50 is the free half of the same story: the rocBLAS default is 1.45-1.69x slower than the best solution
  at T=128-2048 and already optimal at T>=4096. NemoChonk chunks at 8192 mean T=8192,
  where the default is expected best, so the table will probably do nothing on the dense stage - but the
  producer and the hook now exist (ba6695123b) and cost one measurement to settle.

2.4 The expert path is the part everyone got wrong
  Five separate records agree that the prefill wall on this box is the expert read and staging path, not
  arithmetic: item 22 (experts_host 93-99.99 % of every chunk, cache-insensitive across a 7.6 GiB sweep),
  item 13 (the peer stage's cost is 96-99 % barrier = 5.3 GB/layer of blobs over PCIe, peer attn 0.06 %),
  item 17 (cutting reads 21-24 % made it 10-21 % slower), item 15 (turning the stage trim off loses 21.4 % of
  cold decode because cache capacity, not free speed, is the carrier), and item 20 (a conversation restore at
  830 MB/s is 5x faster than a reread).
  The levers that FAILED here are as informative: cache spill (item 14) only admitted 56 pairs and cost 8.5 %
  on prefill; the helper prompt tier (item 23) gave 3.0 % at 8k and nothing at 80k because claims cap at 96 and
  rows/claim collapses 2,330 -> 256; the helper pipe (item 24) gave back the small gain. A helper binary swap
  (item 25) could only ever move a fraction of a percent, because the prompt tier claims 0.10-0.14 % of the
  expert rows.
  The one structurally different idea in the corpus is layer-major (items 8, 9, 10): read each layer's experts
  once per super-chunk instead of once per chunk. It gave 32K first-word 141.8 -> 27.7 s on two A4000s with
  streamed experts and 12/12 needles, and it is OFF by default today because on a 3-residency A6000 the
  chunk-major path reads a 32K prompt 37-55 % sooner. Both facts are true; the difference is whether experts
  are streamed once per chunk (layer-major wins big) or already resident (layer-major loses). NemoChonk at 120k
  (W1, chunk 8192, promote 3) is 4,312 of 14,336 expert instances in VRAM, 3,549 host-only, 1,640 host duplicate
  copies and 6,475 streamed at 20.16 GiB (journal/nemochonk_gfx906_prefill_kernel_strategy_astra_20261229.md:49-55;
  b9_120k_engine.log:7-8), i.e. 45 % streamed - the layer-major case. The 2,541 / 3,339 / 4,781 figures are the
  earlier 80k 2026-12-28 probe (journal/gpu_window_host_ram_budget_and_device_local_probe_20261228.md:870-871)
  and must not be mixed with the 120k ones.
  NemoChonk's own engine now has that walk: commit 8c93e80d98 "[Engine] layer-major super-chunk prefill with A1
  stream stats (S=0 default off)" adds NcEngine::forward_superchunk (nc_engine.cu:7401 for the body, :7086 the
  switch) and the --superchunk N flag (nc_main.cpp:138 help, :918 parse), default 0 = off, so it needs a leg, not
  a build. Separately, two inherited prefill trees disagree on the layer-major flag:
  engine/src/prefill/prefill.cpp:10936 defaults layer-major ON for HIP, while src/prefill/prefill.cpp:7640 gates
  HIP off unless STRATA_LM_HIP=1, and docs/release-notes-0.2.7.md:20 agrees with src/ that Radeon keeps the old
  path. Read the tree before citing either default. The lever itself is the compute track's item (a).

2.5 Two-card utilisation: the split is serial, and that is the whole gap
  Item 13 is the measurement that names it: an 80k prompt is gpu0 17.7 s + gpu1 19.3 s + ~12 s handoff out of a
  49 s leg, because the layer-split stages run dependency-serial. Item 12 then shows the only lever that
  worked by config alone: moving layers from the slow peer to the fast primary (32 -> 44) took the same leg
  from 48.89 to 37.37 s (-23.5 %) with exact parity, and 46 regressed because the chunk budget collapsed.
  Every attempt to overlap the two stages failed on this rig: item 11 (2 chunks +20 %, 29 chunks +230 %),
  item 24 (helper pipe par), item 63 (overlap +6.5 %, inside drift), item 64 (stream split no gain). Item 62
  is the exception and it is a different mechanism - pipelining DECODE windows (not prefill chunks) between two
  cards gave +36 % decode on 2x MI50 with the prompt flat. So: overlap of verify windows pays, overlap of
  prompt chunks does not, because per-chunk fixed costs (claims, staging, handoff tails, PLE/KV) scale with the
  chunk count.
  For NemoChonk this is direct: its own sampler says both cards above 50 % busy in only 1.3 % of samples and
  neither above 50 % in 40.5 %, with card2 busy 18.1 % and card3 42.7 % (compute track design section 1).
  Concurrency is worth at most ~1.40x if card2 rises to card3's share, 2x only if they truly run together -
  and item 11 says this box will not give the second card work by chunking the prompt. The realistic
  version is item 62's shape: run the two cards on different WORK ITEMS (chunk n+1 on card 3 while chunk n
  finishes on card 2), not different halves of one chunk.
  One earlier attribution of the same gap is worth keeping because it was wrong in an instructive way. Item 27a
  measured the router at 64.6 % of layer time (52.6 ms/layer) and ranked the router path as the top lever; item
  27b then showed 99.1 % of that router span was barrier drain and the real gap sat outside the layers. The
  lesson transfers directly: NemoChonk records 2,212 router cudaEventSynchronize stalls per 80k prompt
  (journal/nemochonk_layer_major_superchunk_prefill_design_20261229.md), and those are waits on the expert
  path, not router arithmetic - do not optimise the router kernels for them.

2.6 Decode: the three things that actually moved TG
  Only three decode levers in the whole corpus moved TG without losing quality: sdot4 dp4a (+29.2 %/+29.1 %,
  item 28, later withdrawn when that build produced nondeterministic NaNs), MTP drafting (+15 % generation and +27 % on a
  real agent turn, item 58) and --pipeline-windows 2 (+36 %, item 62). Everything else was null or negative:
  wave64 GEMV (-14.5 %, item 29), split-KV attention (-5.1 %, item 39), the Q5_K super-block pipeline (-28.5 %,
  item 48, from VGPR pressure alone: 53 -> 67 VGPR drops waves per SIMD from 4 to 3), cache spill, helper pipe.
  The layer split trades the two directions against each other and nothing else (item 61): on IQ3_S, split-38
  gave 326 tok/s prefill against split-34's 318, while TG went 33.8 against 44.3, so every layer moved to the
  primary card buys prefill and pays decode.
  Item 48 deserves to be read twice by anyone touching NemoChonk kernels: a change that reduced memory waits
  made the kernel 28.5 % slower because register pressure cut occupancy, and the mechanism was visible in
  llvm-readobj metadata before the run. Item 41's discipline (pin VGPR, spills and priv bytes in the build
  script, fail the build over the ceiling) is how that class gets caught without a leg.
  The other decode lesson is item 15: cold decode lost 21.4 % to a trim knob that also changed cache capacity.
  Decode rate here is a cache-capacity function more than a kernel function.

2.7 Measurement method: this box will call a 1.4 % effect noise and it will call a temp-0 repeat broken
  Five separate rules came out of these windows, all of them earned:
  - One pair cannot resolve less than about 1.5-2 %. Item 6 measured a 1.40 % difference with a 1.52 % clock
    confound in the opposite direction and correctly refused the claim; the whole cluster swings 1.51-1.80 GHz
    (19 %) under load.
  - Interleave, and end where you started. Item 39's OFF ON ON OFF order is what let a 5 % decode loss be
    attributed after the first attempt was invalidated by running one arm inside the operator's game window.
  - The gate comes before the clock. Every attention/GEMM candidate passed a 32k device gate on the OUTPUT sha
    (a2d113a9) before any timed leg; item 44 is the model of a good precision probe (four arithmetic models,
    real weights, fp64 reference, an ISA census proving the compiler did not contract one arm into another).
  - Temp-0 reproducibility is an ENGINE property and it is broken on this box (item 60): three legs, one
    frozen payload, one engine, three distinct token streams, with every engine-side mechanism pinned. Item 53
    and 54 found the mechanism class - hipBLAS allows atomics by default and the tree calls no setter, so
    rocBLAS may pick a split-K solution and the routed expert set changes by +-1 between otherwise identical
    sends. A temp-0 sha gate on an unpinned binary is therefore not evidence; item 53's pin costs -0.02 %
    prefill and should be treated as mandatory for any NemoChonk A/B.
  - Attribution needs the second card's stream. Item 1's timer had to prove bands on dev=0 AND dev=1; item 13's
    peer walk was invisible to every earlier span because nested run_impl never claims.

3. WHAT THIS MEANS FOR NEMOCHONK, IN ORDER

| priority | action | source item | why this order |
|---:|---|---|---|
| 1 | port the per-op timer to nc_engine.cu and get one 120k leg with per-stage shares and per-card busy time | 1, 3, 13, 49 | the current 400 tok/s plan ranks attention at 3-5 % on an assumption; item 1 shows that assumption is false on the same silicon for a neighbouring model. One boot settles it |
| 2 | pin rocBLAS atomics on every A/B leg and keep the STRATA_NC_ROCBLAS_TUNING table as a set-once default (expected near-zero, cheap to settle) | 50, 53, 54 | without the pin, every sha gate and every +-1 expert count is unreadable on this box |
| 3 | layer-major super-chunk (compute-track item a) - the only lever with a proven 5x-class result and it matches NemoChonk's streamed-expert regime | 8, 9, 10 | 141.8 -> 27.7 s is what "read each layer's experts once" bought; NemoChonk's own walk landed off-by-default at 8c93e80d98 (--superchunk N), so this is a measurement now, not a build |
| 4 | dense FP16 prefill path, operator sign-off (compute-track item b) | 31, 32, 33, 52 | 1.5-2x on the dense stage, and the bit-exact variant (33+32) is a fallback if FP16 rounding is refused |
| 5 | widen the MXFP4 grouped cap past 8 tokens (compute-track item d) and expect register pressure, so gate VGPR/spill in the build | 41, 48 | item 48 is the exact failure mode: -28.5 % from occupancy loss alone, visible before the run |
| 6 | two cards on different chunks rather than two halves of one chunk | 11, 12, 13, 62 | chunk-pipelining died three times on this box; window-level pipelining paid +36 % on another pair of cards |
| 7 | MXFP4 integer dot (dp4a) as the compute-track item e, with the NaN class resolved first | 28, 30, 45 | +29 % decode is the measured dp4a value; sdot4's NaN is still open and gates three other lanes |
| 8 | for decode: MTP/lookup drafting and verify-window pipelining, not micro-kernels | 57, 58, 59, 62 | the only three decode levers with a measured win; every kernel-level attempt in the corpus lost |

4. NEGATIVE AND ABSENT RECORDS (so nobody re-derives them)
  - No record anywhere on this box of a "staging cap", "bi-cap" or "bicap" knob or measurement. Greps over
    /mnt/srcds/Strata journal/, docs/, brainfile.txt and the NemoChonk journal dir return nothing; the closest
    real things are the VRAM reserve sweep (item 16) and the helper fill/reserve pair (slots 4600, fill 6,796,
    reserve 300). Do not cite a staging cap as prior art.
  - No STAGING_CAP / BI_CAP commit in any branch or in git log --all.
  - Chunk geometry and staged-vs-direct expert reading were both ruled out as explanations of the FP16-vs-int8
    prefill gap (item 55), so neither is a lever.
  - "Fused" expert layouts and the CUDA-era int8 fused kernels do not exist on gfx906; the int8 path there is
    the own-int8 walk.
  - No gfx906 measurement exists for the WY path (gdp_p3_chunk64_wy_forward) or for a split-K GEMM. The Glimmer
    corpus explicitly excludes split-K GEMM on quality grounds (it changes the reduction order) and the depth
    timer's recommendation was the same for attention (RESULTS_depth_145k, section "WHAT TO DO WITH THIS").
    NemoChonk's WY route (nemochonk_kernels.hpp:972) therefore has no prior art on this box to copy.
  - The Qwen4 lane's brainfiles (/mnt/srcds/Strata-wt-qwen4-*, seven copies) are byte-identical
    (md5 e27633be07a87f75161fb32b7a6e994b) and contain only the rules block: no project facts to mine there.
  - /mnt/srcds/Strata/brainfile.txt chapters J..S describe the sdot4/packed-softmax line for Muse-Glimmer;
    they are the same work as items 28-41, not a separate Qwen4 record.
  - A sibling note covers the same corpus from the decode and serving side
    (journal/nemochonk_qwen38_decode_and_serving_transfer_20261229.md, 249 lines). This file is the prefill and
    mechanism side; where both quote a number they quote the same source, and neither adds to the other.

5. TOP FINDINGS
  1. Attention is 59.7 % of 145k prefill and 1.4 % of a 512-token prompt, growing +24,000-27,000 ms per
     16,384 tokens (item 1). NemoChonk's compute-track ranking puts attention at 3-5 %; that is an assumption
     and the first 120k timed leg should decide it.
  2. Two-card utilisation is serial by construction: gpu0 17.7 s + gpu1 19.3 s + ~12 s handoff in a 49 s 80k
     leg, peer attention 0.06 %, peer cost 96-99 % expert-blob staging (item 13). Chunk-level overlap failed
     three ways (items 11, 24, 64); window-level overlap paid +36 % (item 62). The matching NemoChonk symptom
     is 40.5 % of samples with neither card above 50 % busy. Item 27b adds the reading rule: a named span that
     is 64.6 % of layer time turned out to be 99.1 % barrier drain, so a wait must be attributed to its cause
     before it is optimised.
  3. The bit-exact dense-GEMM stack is real and additive: Lever A +46.7 % pp512, scalar-order packed FP16
     +54.8 % pp512, together -7.94 % at 145k (items 32, 33, 35). The faster non-bit-exact variant (180.9
     tok/s) was rejected on quality, and item 44 shows dot2 arithmetic was not why.
  4. Every expert-path shortcut that lowered the read volume without raising residency lost: promote=0 -10 to
     -21 % (item 17), cache spill -8.5 % (item 14), helper prompt tier +3 % at 8k and -0.8 % at 80k
     (item 23). The prefill wall is the staging path at 93-99.99 % of chunk time (item 22).
  5. The only 5x-class prefill result in the corpus is layer-major: 32K first word 141.8 -> 27.7 s, and it is
     OFF by default today for a residency reason that does not apply to NemoChonk (items 8, 9).
  6. Decode moved only three ways: dp4a +29 % (item 28), MTP +15 to +27 % (item 58), verify-window pipelining
     +36 % (item 62). A register-pressure regression cost -28.5 % on a change that reduced memory waits
     (item 48).
  7. Temp-0 reproducibility is broken on this box and the mechanism class is found: hipBLAS allows atomics by
     default and nothing in the tree disables them, so rocBLAS solution choice can change the routed expert set
     by +-1 (items 54, 60). The pin costs -0.02 % prefill (item 53) and is a precondition for every A/B.
  8. FP16-in/FP16-out prompt GEMMs are the largest unmeasured NemoChonk lever with a shipped precedent:
     439/466/461 -> 744/915/926 tok/s on 2x RX 6900 XT, not bit-identical, never measured on gfx906
     (item 52).

6. LIMITS OF THIS SURVEY
  - Nothing here was re-measured. Every number is quoted from a file whose path is given, in the window and on
    the hardware named beside it; cross-window comparisons are not made (the box swings 3-5 tok/s on identical
    configs; journal/serving-tg-reeval-split-retest-2026-11-11.md Finding 3b).
  - The Glimmer lane's numbers are a 30B Muse model on the same two cards, not NemoChonk. They transfer as
    MECHANISM and as silicon behaviour (dot rates, occupancy, barrier counts, staging shares), not as expected
    percentages for NemoChonk.
  - Card2 has been resetting under sustained 145k prefill (2026-12-26..12-28 windows), so depth legs are gated
    on the card's health; item 38 and item 49 both still wait on that.
  - Items marked static (18, 42, 43, 47, 65, 67) are source or host-test only and are unconfirmed static
    analysis. Items 45 and 46 are prepared gates that could not be graded, not results.
