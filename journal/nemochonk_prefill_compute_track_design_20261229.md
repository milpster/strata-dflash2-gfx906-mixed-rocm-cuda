NemoChonk prefill compute-track design, revision 5, 2026-12-29
Read-only design lane. Only file written: this one. No code edit, no build, no boot, no prod 8009 contact.
Repo /mnt/srcds/land-nemochonk/merge, HEAD 8c93e80d98. Both are COMMITTED: A1 STRATA_NC_STREAM_STATS (978ef768ae,
E:59, :2436) and the layer-major super-chunk (8c93e80d98, design rev 4 APPROVED, S=0 default off).
Goal 400+ tok/s at 120k. Baseline MEASURED 106.6 tok/s (W1/legs_table.csv:19).
Marks: MEASURED = recorded sample/log; CODE = file:line; EST = arithmetic, labelled.
Citation basis: E: = nc_engine.cu at HEAD 8c93e80d98 (working tree clean). Q: = nc_kquant_kernels.cu, K: = nc_kernels.cu,
G: = nc_grouped_tokens.hpp.
Wall basis: this document uses the 76.85 s/chunk prefill budget (AS:1.1). Other lanes (DSAD:2, WM:3) convert
gains with 77.4 s/chunk (whole-leg incl. decode tail); a gain quoted in seconds is comparable, a tok/s figure
must name its divisor.

SOURCES THIS REVISION FOLDS IN (read in full)
  AS   journal/nemochonk_gfx906_prefill_kernel_strategy_astra_20261229.md (581, roofline, CPU finding)
  WM   journal/nemochonk_wider_mxfp4_expert_groups_design_20261229.md (356, rev 2, bit-exact widths)
  DSAD journal/nemochonk_dsa_indexer_attention_gfx906_design_20261229.md (191, rev 1)
  HM   journal/nemochonk_qwen38_history_mining_20261229.md (317)
  CA   journal/nemochonk_qwen38_prefill_code_audit_20261229.md (146)
  DS   journal/nemochonk_qwen38_decode_and_serving_transfer_20261229.md (249, decode side)
  DG   journal/nemochonk_dense_prompt_gemm_gfx906_design_20261229.md (331)
  SI   journal/nemochonk_superchunk_implementation_20261229.md (233, committed 8c93e80d98)
  W2   journal/nemochonk_superchunk_window_w2_plan_20261229.md (rev 5, APPROVED)
  STILL MISSING on disk: nemochonk_decode_tg_30tps_design, nemochonk_cross_card_pipeline_design.
  Their subjects are covered here from AS:2.6/3.2 and HM item 62 only.

1. CORRECTIONS TO REVISION 3 AND 2

| earlier claim | rev 4 status |
|---|---|
| "uncommitted super-chunk and A1 work" (rev 3:3) | both are now committed: A1 978ef768ae, super-chunk 8c93e80d98 |
| wall 77.4 s/chunk | 76.85 s prefill budget (AS:1.1); 77.4 was whole-leg |
| useful work 92.66 TFLOP/chunk stated without basis | 92.66 TFLOP uses the WHOLE-PROMPT mean 60003 positions for the DSA score term, i.e. 4.027 TFLOP score (AS:1.2, :93). A LATE 8192 chunk averages 115909 positions, i.e. 7.78 TFLOP score and 96.4 TFLOP total (AS:110, DSAD:2). Both EST; use the late-chunk figure for the 120k operating point |
| rank 1 = "reads + router sync + handoff" | CPU-attributable idle, 26.0 s/chunk (AS:2.1) |
| CPU pool "7 workers + async" | 6 workers + 1 async coordinator (AS:2.1) |
| super-chunk S=4096, 130-175 tok/s | S=4096 refused; first doubling S=16384, ceiling ~3.79 s = 112 tok/s (AS:3.1) |
| rocBLAS table "needs KQ hook" | hook committed live Q:1474,:1567,:1616 (DG:3) |
| dense FP16 "1.2-1.5x" | DG:5 EST arithmetic 1.02-1.06x wall, not a measurement |
| dp4a "1.5-2x neutral if exact" | rounding-only lever, needs operator sign-off; no exact form for BF16 activations (AS:2.3, WM:5, DSAD:5) |
| expert read service 8.12 s "EST at 1 GiB/s" | AS:1.3 computes 8.12 s at 2098 MiB/s (four readers) and 12.84 s at 1326 MiB/s (one reader); at 1 GiB/s it would be ~16.63 s (243.6 GiB / 14.649 chunk-equivalents). Exposed stall still NOT measured |
| streamed pool 171/layer | 512 experts/layer, pool ~231/layer (AS:1.2) |
| wider groups "1.3-1.8x, neutral if order kept" | 1.14-1.21x at G=16 and 1.23-1.36x at G=32 on the MoE stream, 1.27-1.43x at G=64; BIT-EXACT at every width (WM:1,7); register-limited, not bandwidth-limited (WM:6) |
| attention 3-5% | assumption; Qwen3.8 on the same silicon was 59.7% at 145k (HM item 1) |
| dense param count | 3.385 G (AS:1.2 and DG:1.4 as corrected at DG:323: 3.3849 G fused). DG rev 1's 3.55 G double counted mode-0 shapes already fused into fused_in (nc_engine.cu:2191-2207, :2256-2272) and DG has since resolved to 3.385 G; 2.943 G was the blocks' Q8_0 sum only |

2. STAGE RANKING AT 120k, CHUNK 8192 (76.85 s budget)

| rank | item | s/chunk | basis |
|---|---|---|---|
| 1 | CPU-attributable GPU idle | 26.0 | MEASURED association 761/919 intervals (AS:2.1); ~270 CPU-s charged per 8192 tokens vs 143.4 available at 400 -> CPU ceiling ~212 tok/s |
| 2 | card skew: CPU arena front-loaded on card2 layers | inside 1 | 3549 host-only + 1640 dup = 10 full GPU0 layers + 69 of layer 11; GPU0 streamed 1323, GPU1 5152 (AS:2.1, E:5907-5919) |
| 3 | MoE grouped MXFP4, 8-token cap | 15-20 | EST, no timer (WM:14 Q1); stage runs 1.4-1.9 TFLOPS implied vs 6.9 s at 13.4 TFLOPS peak |
| 4 | dense trunk: 268 nc_linear calls/chunk (232 Q8_0 + 36 F32; DSA is NOT fused on this GGUF, idx_proj is F32), Q8_0 -> FP32 -> SGEMM | 10-15 or ~5.3 | EST; tuned SGEMM at 5-6 TFLOPS/card would be ~5.3 s; D0 settles it (DG:7). KQ_lin=393 is a load-time tensor count (GDP 7, DSA 6, MoE 4, Dense 2, head 1), not per-chunk GEMM calls |
| 5 | DSA indexer score | 4.5-7.5 | EST; late-chunk 7.78 TFLOP, 1.77 TiB key reads, 4.0 FLOP/B vs a 13.4 ridge, 950-983M workgroups (DSAD:2) |
| 6 | expert read service | 8.12 (4 readers) | EST 12.84 at one reader, ~16.63 at 1 GiB/s; exposed stall unmeasured (AS:1.3) |
| 7 | DSA MQA + radix topk + GDP WY | 1.5-2.5 + 0.1-0.3 + 0.8-1.5 | EST (DSAD:2); MQA 2.20 TFLOP with ~128 GiB selected K+V reads (AS:174), WY 2.11 TFLOP |

Reading rules: 40.5% neither-above-50%-busy is the only measured idle statement (920/2272); 60.8% is a per-card
busy SUM, union-busy 59.5%. Deleting the whole nominal idle wall gives ~180 tok/s (AS:3.1); deleting 8.12 s of
four-reader read service gives 119.2. Card stages are closer in elapsed service than busy % suggests: 39.68 s
before the card3 boundary, 36.43 s after (AS:3.2, MEASURED recompute). The DSA path in total is 2-7 s, i.e. a
110-117 tok/s ceiling on its own (DSAD:6).

3. CANDIDATES, IN THE OPERATOR ORDER

Wave 1 - Qwen3.8-derived, first

| id | change | where | gain | quality | effort |
|---|---|---|---|---|---|
| 1.1 | A1 boot (committed) plus GPU-event phase timers (section 5) | nc_engine.cu:59,:2406-2417 host-only today | none, decides everything | neutral | hours |
| 1.2 | layer-major super-chunk, committed 8c93e80d98, rev 4 APPROVED | SI:2-4, E:7401-7650, --superchunk | <=3.79 s (112 tok/s) at S=16384 if read fully exposed; may lose CPU overlap (AS:5.2) | neutral; identity arm S=8192 first | one W2 boot |
| 1.3 | rocBLAS f32 table producer + gfx906 table, hook live | Q:1474,:1567,:1616; tools/hip/tune_rocblas.cpp | 1.06-1.10x wall EST (DG:3); per-shape 1.45-1.69x only at T=128-2048, default best at T>=4096 (HM item 50) | exact-key, last-bit risk; --nc-check first | 2 h + 2 boots |
| 1.4 | dense FP16 operands, f16-in/f32-out | Q:1561-1585 toggle, D-b at Q:1625 | 1.02-1.06x wall EST (DG:5); +11-14% RX 6700 XT 2K (docs/AMD_HIP.md:593); gfx906 unmeasured | ROUNDING, sign-off before measuring | half a day |
| 1.5 | atomics pin on every A/B leg | hipblasSetAtomicsMode(NOT_ALLOWED) | -0.02% prefill, makes sha gates readable (HM 53,54) | neutral | small |

Wave 2 - upstream

| id | change | where | gain | quality | effort |
|---|---|---|---|---|---|
| 2.1 | dense stage timer D0, then fused Q8_0+int8 trunk GEMM | DG:7; Q:399-434 reuse | timer first; fused route 1.10-1.18x wall EST (DG:7) | ROUNDING (activation int8), sign-off | 2-3 d |
| 2.2 | grouped MXFP4 step 0: event pair around the two launches per layer | nc_engine.cu (working tree), WM:9 step 0 | denominator for every width claim; stage may be ~7 s, not 15-20 (WM:14 Q1) | neutral | small |
| 2.3 | A3 f32 activation image in the grouped kernels (drop bf16 widen) | K:4008-4013,:4100-4106,:4076,:4164; WM:9 step 1 | 1.6-1.9x on the per-token stream alone, compounds with 2.4 | BIT-EXACT (widen is exact) | small |
| 2.4 | width G=16 then G=32, launch bounds (128,2)/(128,1) | nc_grouped_tokens.hpp:17; K:4021-4023,:4032,:4120; WM:9 step 2 | 1.14-1.21x (2.1-3.4 s) at G=16, 1.23-1.36x (3.0-5.4 s) at G=32; G=64 1.27-1.43x but needs 1 CTA/SIMD, not worth it | BIT-EXACT; gate bit equality + warm sha (WM:10) | small-medium |
| 2.5 | variant B: LDS activation + R-row tile, frees acc[G] | WM:9 step 3, template ncx_expert_grouped_hip.inc:673-760 | 1.8-2.5x EST, and the enabler for G=64 | BIT-EXACT if per-token fmaf order kept | medium-large |
| 2.6 | parallel expert I/O pool C1+C3 | journal/nemochonk_parallel_expert_io_prefetch_design_20261229.md | conditional on A1 read stall >= 0.3 of wall | neutral | medium |
| 2.7 | CPU expert path: predecode row panel, full 8-token AVX2 groups, event parking | CPU:611-760, AVX2:19-200 | part of the 26 s, EST | neutral if FMA/reduction order kept | medium |
| 2.8 | host-resident experts to GPU staging, opt-in | E:3188-3191,:3235-3258 | unknown | NOT neutral by default (AVX hsum vs GPU trees, AS:2.1 D) | medium |

Wave 3 - own ideas

| id | change | where | gain | quality | effort |
|---|---|---|---|---|---|
| 3.1 | cross-card pipeline: card2 chunk i+1 blocks 0-19 while card3 runs chunk i blocks 20-39 | E:6582-6605, sync :6591-6596 | phase replay 192 tok/s unchanged work, 384 if both stages halve (AS:3.2); one extra 8192-row carrier 288 MiB | neutral if per-card ordered state and commit order preserved | large |
| 3.2 | DSA D1: 4-query x 32-key score tile (keys in LDS) | K:2724-2785,:3117-3118 | key reads /4, workgroups /16, intensity 4.0 -> 16.0 FLOP/B; target 1.6-2.6 s, saves 2-5 s (DSAD:3) | bit-exact if the 16-lane dot order and XOR 8/4/2/1 are kept | 1.5-2 d |
| 3.3 | DSA D3: MQA double-buffered K/V LDS tiles, index row in LDS, 2x8-head blocks | K:3172-3293,:3600-3611 | 0.4-0.7 s saved; KV reads x2 = 256 GiB/chunk = 0.27 s, still under the compute floor (DSAD:3; single-read figure is 128 GiB, AS:174) | bit-exact | 1 d |
| 3.4 | DSA D2: multi-block-per-row deterministic top-K | K:2885-2947,:3123-3137 | 0.05-0.15 s; lands with D1 and removes a per-call tail over 2048 calls | set identical, tie ORDER currently atomicAdd-nondeterministic (K:2933-2943, DSAD:9 Q3) | 1 d |
| 3.5 | link the existing ncx DSA/GDP prefill kernels into the serving engine | ncx/ncx_dsa_prefill.cuh, ncx_gdp_prefill.cuh; CMakeLists.txt:270-273 never links them (CA:8.4) | unknown, library already written | unconfirmed static | unknown |
| 3.6 | router sync removal | E:2942, 28 syncs/chunk | do NOT tune router kernels: a 64.6% "router" span was 99.1% barrier drain (HM item 27b) | - | - |
| 3.7 | FP32 dense weight cache | DG:2 | 0.07-0.11% of stage EST, reject | exact | - |

dp4a appears in this design in exactly one role: a ROUNDING-ONLY lever that needs operator sign-off, in the dense
trunk (2.1) and nowhere else. It is excluded from the expert path and the DSA path because both dot BF16
activations and a re-quantised operand changes the top-k set or the routed sum (AS:2.3, WM:5, DSAD:5). The
committed gfx906 dp4a branch (478a4f1358) has no demonstrated large-prefill gain (SK=0, KQ_exp=0, AS:2.3).

4. MILESTONES (76.85 s per 8192-token equivalent)

| milestone | s/8192 | s/120005 | saved | what has to be true |
|---|---|---|---|---|
| 150 | 54.61 | 800.0 | 22.2 | recover >22.2 s: the 26.0 s CPU-attributable idle, or overlap, or both |
| 250 | 32.77 | 480.0 | 44.1 | ~0.72/0.80 residual on both card stages plus measured overlap (254.8 replay) and CPU demand under 229.4 CPU-s/chunk |
| 400 | 20.48 | 300.0 | 56.4 | ~0.45/0.50 residual plus overlap, 5.7 s slack over the whole turn (AS:3.2); 4.52 TFLOP/s pairs with the 92.66 TFLOP whole-prompt total, the 96.4 TFLOP late-chunk total gives 4.71 |

Wave 2's bit-exact bundle is worth ~5-8 s EST (3.0-5.4 from width, plus A3 and variant B), i.e. 114-119 tok/s (DG:133);
~11 s would be needed for 125.
Upside per milestone as AS:4. A kernel microbenchmark is not a milestone pass; no milestone is claimed without a
120005-token leg at ctx 262144, cached_tokens 0, warm temp-0 sha on a pinned binary, and the W1 memory gates.

5. WHAT A1 PLUS PHASE TIMERS MUST MEASURE FIRST

Committed 978ef768ae, never booted. One line per forward call, accumulators reset per request (AS:3.3, E:2406-2417).

| A1 field | what it is | what it cannot tell you |
|---|---|---|
| read_bytes | logical streamed blob bytes | not /proc read_bytes, not distinct experts |
| rchar_delta | page-cache share proxy | - |
| active_read_ms / read_share_pct | host-call time over wall | NOT exposed storage stall |
| cold_read_ms | allocation + read + repack | which of the three |
| h2d_copy_ms | host submission | DMA completion |
| router_sync_ms | includes GPU work before ev_router | not necessarily idle |
| cpu_join_ms | remaining wait after concurrent work | not total CPU cost |
| promo_read_ms | inside promo_ms | - |

Must be added before any Wave 2 or 3 claim (AS:3.3, CA:P6, HM item 1, DSAD:7 Gate 0, WM:9 step 0):
  1. GPU event deltas per stage per chunk per card: dequant, activation convert, SGEMM, C cast, resident W1/W2, cold W1/W2, H2D, D2H, plus four pairs per DSA layer (idx_score, idx_topk, mqa, wy) and two around the grouped launches.
  2. Per-layer CPU monotonic start/end: route wait, grouping, pread/repack, CPU issue/completion/join, cold-buffer wait, promotion, handoff, drain.
  3. Per-layer distinct expert ids by residency, assigned rows, group-width histogram, cold batches, H2D bytes, promotions. D(S) is counted here, in super-chunk pass C, not in the A1 chunk loop.
  4. CPU useful time vs spin/yield vs TLS merge, task-clock total, per-card busy share from the sampler in the same leg.
  5. A timing-enabled vs disabled control leg: an intrusive trace is not a speed result.
  First question to answer: of the 26.0 s CPU-attributable idle, how much is CPU compute, how much join/park latency, how much contention with engine and HTTP threads on 7 allowed CPUs. Second: is the MoE stage 15-20 s or nearer 7 s (WM:14 Q1 says the two cannot both be right).

6. OPEN QUESTIONS FOR ORACLE

Q1  Does the operator accept any rounding change in this track (FP16 operands, int8 activation), given DG's 1.02-1.06x and 1.10-1.18x are EST arithmetic and both sit outside the exact path?
Q2  Is S=16384 worth a boot given its 112 tok/s ceiling and possible CPU-overlap loss, or does the super-chunk ship only as the identity/architecture enabler for the cross-card pipeline?
Q3  May the dense stage be re-ranked after D0, even below the DSA score pass, if D0 shows ~5.3 s?
Q4  For the expert-to-GPU move (2.8), is CPU-order emulation mandatory or may a signed-off GPU reference replace it?
Q5  Cross-card pipeline (3.1): two card-local carriers with a completion fence, or one extra 288 MiB carrier, and who owns the 7-CPU mask while both stages run?
Q6  Confirm G=32 as a FLAT cap with no S-gate (fill waste is zero, WM:4 F3), and that the 8-token cap is a hard array bound (K:4021-4023 clamp and s_toks[8]; case_grouped_token_plan, test_host_expert_budget.cpp:446-468) that 2.4 must move together with the tests.
Q7  Is 3.385 G the authoritative projection count for dense arithmetic and cache sizing (AS:1.2, mode-0 shapes already fused), with a per-tensor load print to confirm?
Q8  The decode-30-tok/s and cross-card-pipeline design lanes do not exist on disk yet: do they fold into this document when they land, or stay separate?
