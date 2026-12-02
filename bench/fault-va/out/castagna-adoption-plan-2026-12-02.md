# Castagna Veloce adoption plan — 2026-12-02 (the staged port ladder, measured)

Order: take the castagna-veloce (MIT, `benpeterson40/castagna-veloce`) techniques that still have headroom
*on our engine*, in value/risk order, behind a free measurement spine, with a falsifier that decides
keep-or-revert per item. Analysis and planning only: no builds, no boots, no `:8009` touches, no legs.
Evidence tags: [M] measured (cited), [S] static analysis (code read, file:line). Engine source cited from the
promoted tree `/mnt/srcds/Strata-wt-helper-ipc` (branch `helper-ipc-diet` @ `34b3dde9076f`), same convention as
`bench/fault-va/out/helper-pp-tg-viability-plan-2026-12-01.md`.

Authority inputs: `bench/fault-va/out/castagna-veloce-dspine-investigation-2026-12-02.md` (the committed
path (c), the DSpine gates, the cautions); the castagna repo README, `docs/BENCHMARKS.md`,
`docs/models/*.md`, `ggml/src/ggml-cuda/*.cu|cuh`, `tools/mi50/*`; issues #2/#3.

## 0. What this record could NOT verify (the confidence boundary — read this first)

| # | unverified thing | why | effect on the plan |
|---|---|---|---|
| U1 | castagna's **per-kernel** internals beyond signatures, env gates and the comment blocks | fetched over raw HTTPS; whole `.cu` bodies read only for `dsv4-comp-pool.cu` (12 KB) and `dspark_remap.py` (5.4 KB); the large kernels (`moe-vec.cu` 223 KB, `mmq.cuh` 79 KB, `dsv4-hc.cu` 81 KB) were read by signature/comment/env-grep, not line by line | every port brief names the file, the kernel and the env gate; the *algorithmic* detail of the kernel bodies is a porting task, not a copy. Confidence: file/function/gate = high; body = medium |
| U2 | whether their gains transfer to **Radeon VII 16 GB + ROCm 6.1.0** | their numbers are MI50 32 GB, ROCm 7.1, PCIe 4.0, full-BAR P2P ([M] `docs/BENCHMARKS.md` test system); our rig is 2× Radeon VII 16 GB + 3080 helper, ROCm 6.1.0 userspace, layer split | **no castagna percentage is a forecast for us.** Every item's gate is our own A/B, same day, on our engine |
| U3 | the *shape* of castagna's hyper-connection math vs ours | `dsv4-hc.cu` fuses HC post/mix/pre/rms_norm/scale as one op; our `fused_gr.cu` decomposes the hyper-connection read as down+up with an inject mixer. Same model geometry (n_embd 2560, hc 4, hc_lr 320 — [S] `include/strata/kernels/fused_gr.hpp:10`), **not proven the same decomposition** | the HC item is a *measured candidate*, never a drop-in |
| U4 | whether our kernel already beats theirs on the same shape | no cross-engine A/B has been run; the collision table (§1) is a static read | §3's stage order is by *our* hot path and risk, not by their published gain |
| U5 | issue #3 (the leak) root cause | the reporter resolved it by changing ROCm build ([M] issue #3: "I switched to ROCm 7.14 via the mixa3607/rocm-gfx906:7.14-complete docker image and the problems went away") | treated as a **monitor**, not a port (§6.2) |
| U6 | Radeon VII large-BAR / P2P on our two cards | unconfirmed on this box; rBAR unreliable on Radeon VII, MI50 P2P broken in ROCm ([S] investigation §CAUTIONS) | peer-write designs are OUT; host staging is the assumption (§6.3) |
| U7 | our F32 vision accumulate and KDA gated-norm fusion | greps on `src/dsv41/ds4_vision.cu` and `src/kernels/cuda/fused_gdn.cu` found the FP32/F32 tokens absent, but the vision header comment says FP32 throughout ([S] `ds4_vision.cu:5-12`) and `fused_gdn.cu` is the SSM state update, not a KDA norm | both items are OUT for **lack of a verified gap**, not for lack of interest |

Two **corrections to the committed investigation record** (found by the collision pass; the parent should fold
them into that record):

| the investigation said | the tree says | evidence |
|---|---|---|
| item 5 "`LLAMA_MTP_DRAFT_VOCAB` (~15 host lines; diff our `draft_vocab_test` first)" | we already have it, and more aggressively: a *rank-selected token list* (`data/draft_vocab_en.bin` 40,525 tokens, `_cyrillic.bin` 58,963) vs their *first-96K prefix*; `--mtp-draft-vocab FILE`, `df2_vocab_resolve`, `STRATA_MTP_FULL_HEAD` as the full-vocab reference arm | [S] `src/core/mtp.cpp:727-810`, `src/spec/draft_vocab_test.cpp:1-35`, `src/program/generate.cpp:1172,184-185` |
| item 6 "`tools/mi50/dspark_remap.py` (DSpark GGUF ingestion we lack)" | we **have** DSpark GGUF ingestion for the path we serve: `tools/dsv41/pack_gguf.py --dspark-gguf` maps a `dflash`-arch DSpark GGUF's `blk.N.*` into our pack's `mtp.0-2` and carries `--dspark-noise-token` / `--dspark-markov-rank`; `ista_intake.py` runs it on `dspark-DeepSeek-V4.1-Flash-1017-Q8_0.gguf` | [S] `tools/dsv41/pack_gguf.py:160-165,463,725`; `tools/dsv41/ista_intake.py:46-53,153-154`; `src/dsv41/ds4_model.hpp:56` |

The one real gap behind item 6 is narrower and stated as item P6 in §3.

## 1. The premise correction: what our engine already has

The castagna gains are measured against **stock llama.cpp** ([M] README "Against stock llama.cpp: on Qwen3.8 27B
… 23% faster and processes prompts 70–75% faster", BetterBench, 2× MI50, 2026-10-06). Our engine is not stock:
several of the same ideas were built here independently, sometimes further. The plan is therefore a
**differential adoption**, and every stage's first sub-step is a measured "do we already win on this shape".

| # | castagna item (README claim, 4×MI50) | their source | our counterpart in `Strata-wt-helper-ipc` | verdict |
|---|---|---|---|---|
| a | i-quant MoE decode kernels, IQ2_XXS/IQ2_XS/IQ3_XXS/IQ4_XS, ≤64 tok; GLM-5.3 41→62 tok/s | `ggml/src/ggml-cuda/moe-vec.cu` — `moe_coal_iq`, `moe_coal_iq_flat`, `moe_coal_kq_ls`, `moe_rowlane_q2k`, `moe_rowlane_iq2xxs` | `src/dsv41/ds4_iq.cu` `gate_up_kernel` / `down_kernel` (NE entries a pass, `kPersist<T>`, codebook in LDS); entry `src/dsv41/ds4_model.cu:14147` (T==1) and `:14200` (T>1 "each distinct expert read once for the window's tokens") | **PARTIAL** — the technique exists; five specific deltas are portable (P1) |
| b | small-batch matvecs 1–16 tok, K-quants/Q8_0/F16/F32 | `gcn-kq-matvec.cu`, `gcn-q8-matvec.cu`, `gcn-f16-matvec.cu` | `src/kernels/cuda/native_mmvq.cu`: `native_mmvq_multi_kernel` (NCOLS 2..8, 2..16 with `STRATA_VERIFY_MAX_T>8`), `native_mmvq` dispatch, `b6_mmvq_rows_kernel` + `STRATA_B6_MMVQ_ROWS` (lab, default 0) | **PARTIAL** — token-count-as-template exists; the LDS staging and the fused GLU/add variants are portable (P2) |
| c | router + top-k in one kernel (matvec, gating, top-k, norm) | `topk-moe.cu` `router1_topk_bf16` (DPP intrinsics), `topk_moe_sorted_gcn` | `src/kernels/cuda/native_router.cu` `route`/`route_multi`/`route_topk`/`native_router_topk` (512×10, 256×8); `src/dsv41/ds4_kernels.cu` `route()` takes **materialised logits** (`ds4_model.cu:14265`) | **GAP** — ours is top-k over a separate matvec's output (P3) |
| d | expert-grouped quantized MoE prefill GEMM, i-quants included; 682→960 tok/s | `mmq.cu` + `mmq-config-gcn.cuh` (per-type/J tile table) + `gcn-q8-gemm.cu` | `src/prefill/moe_mmq.cu` (`STRATA_MMQ_DIRECT`: llama.cpp's MMQ scheduler with a per-expert pointer table, reads cache slots in place), `supported()` includes `IQ3_XXS`; `moe_ws_gu_iq3.cu` `gu_iq3_xxs`; `moe_ws_down.cu` | **AT PARITY / AHEAD** — only the GCN tile table is borrowable (P4) |
| e | `LLAMA_MTP_DRAFT_VOCAB` (first 96K ids, split across cards) | `common/speculative.cpp` (per README) | `src/core/mtp.cpp` draft-head subset + `data/draft_vocab_*.bin` + `--mtp-draft-vocab` | **ALREADY PRESENT, stricter** — no port (§0) |
| f | `LLAMA_CKPT_LAST_VERIFY` (+1–2% pp, faster TTFT) | host code (per README) | none. `STRATA_CKPT_*` is **conversation** checkpoints (`src/core/conversation_state.cpp:192,221`) — a name collision, not the feature | **GAP** (P5) |
| g | DSpark→DFlash converter, 81 vs 64 tok/s | `tools/mi50/dspark_remap.py` | `tools/dsv41/pack_gguf.py --dspark-gguf` (native dsv41 path); the **standalone** loader refuses the DSpark extension (`src/core/dflash.cpp:393` rejects `markov`, `conf_proj`) | **PRESENT for the served path; gap only for the standalone DFlash artifact** (P6) |
| h | `DSV4_COMP_POOL` one kernel (gather+pool+norm), decode +8%, padding-skip +7% | `dsv4-comp-pool.cu` `dsv4cp_kernel` | `src/dsv41/ds4_kernels.cu` `compress_win` — already "softmax over the slots, per value, then rmsnorm(w)" in one kernel ([S] `ds4_kernels.cuh:112-115`) | **ALREADY PRESENT**; only the padding-block skip is portable (P7) |
| i | 64-head lightning indexer; verify call 118→15 µs | `lightning-indexer.cu` `lid1_decode_f16`, `lidp_prefill_f16` | `src/dsv41/ds4_kernels.cu` `index_score` — `sum_h relu(q·k) w`, 64 heads, T-parameterised, candidate-aware ([S] `ds4_kernels.cuh:139-146`) | **ALREADY PRESENT** — OUT (§4) |
| j | sparse attention for compressed layers, prefill +16% | `fattn-sparse-gcn.cu` | `sparse_attn` ([S] `ds4_kernels.cuh:161`), `src/kernels/cuda/qsa_select.cu`, `src/dsv41/ds4_attn_split.cuh` | **ALREADY PRESENT** — OUT |
| k | hyper-connection step in one kernel, decode +11% | `dsv4-hc.cu` `dsv4_hc_step_f32` | `src/kernels/cuda/fused_gr.cu` (2 kernels: down+up) + `STRATA_HC_PERSIST` (1 kernel, opt-in, generation barrier `:3335`) | **PARTIAL** — 2 launches vs 1 (P8) |
| l | split output head, plain decode +3% | `LLAMA_DSV4_OUTPUT_SPLIT` | none for the **target** head; `STRATA_DF2_HEAD=native` shares the **drafter's** head ([S] `src/core/dflash2.cpp:328`) | **GAP but topology-mismatched** — OUT (§4) |
| m | prefill GEMM split-K F16/F32, few-row long-K | `mmf.cu` (per README) | dense GEMM goes to rocBLAS/hipBLASLt (`src/prefill/gemm.cu` `try_rocblas_f16o`, `try_hipblaslt`); no hand-written split-K found | **GAP, low applicability** — OUT (§4) |
| n | grids reordered for memory channels (MoE reduction, HC mixing) | `moe-weighted-reduction.cu` | `src/kernels/cuda/native_moe.cu` `combine`, `combine_k10_vec4` | unverified rationale — OUT |
| o | KDA gated-norm fusion, Q8 act reuse, batched sibling matvecs, +4% GLM | per README | `STRATA_QFUSE` (`verify.cpp:184`), `native_mmvq_pair` (LFUSE PAIR) | Q8-reuse and pair-matvec **ALREADY PRESENT**; KDA norm unverified (U7) — OUT |
| p | MTP drafter graph reuse, catch-up merged (+4–8%, +5–9%) | per README | `STRATA_MTP_CATCHUP_ALL` ([S] `src/core/mtp.cpp:70-73`), graph exec cache (`src/core/dflash2.cpp:570-580`) | **ALREADY PRESENT** — OUT |
| q | TP pairs, PCIe all-reduce, peer writes, virtual devices | `allreduce.cu`, `hc-persist.cu` | layer split + 3080 helper; no TP, no peer writes | **OUT** — topology mismatch (and §6.3) |
| r | F32-accumulating vision encoders | per README | `src/dsv41/ds4_vision.cu` FP32 throughout ([S] `:5-12`) | **ALREADY PRESENT** — OUT |

The consequence for the operator: **five of the sixteen README items are already ours, four are already ours in
a stronger form, one is ours under a different tool name, and one is topology-mismatched.** The adoptable
surface is P1–P8, of which P3, P5 and P7 are new code and the rest are deltas to existing kernels.

## 2. The stage ladder

Ordered by value on our hot path, discounted by risk. "Ceiling" is the castagna measured delta — the headroom in
the *technique*, never our forecast (U2). Every stage is a work package on `helper-ipc-diet` in the worktree,
compiled default **OFF**, one `STRATA_*` gate, the default path byte-identical until a measurement promotes it.

| stage | item | ceiling (theirs) | our expected | risk | why here |
|---|---|---|---|---|---|
| **S0** | the measurement spine (free) | — | — | none | de-risks every stage and closes the DSpine gate at the same time (§5.1) |
| **S1** | P1 i-quant MoE decode deltas | 41→62 tok/s decode | unknown; the hot path | medium: kernel surgery in the serving expert path | our serving model is IQ3-XXS experts; this is the dominant per-token term |
| **S2** | P2 small-batch matvec deltas | 65.6→69.4 tok/s (27B MTP) | n4/n8 verify cost | low: shape-guarded, bitwise-checkable | feeds the DSpine gate's denominator and every verify batch |
| **S3** | P3 router + top-k single kernel | one launch saved a layer a token | small | low: exact-integer path | trivial, touches every MoE layer |
| **S4** | P4 GCN MMQ tile table (prefill) | 682→960 tok/s grouped GEMM | unknown | medium: tuning, bitwise-sensitive | prefill is our cold-wall term; only a *measured* A/B |
| **S5** | P5 `LAST_VERIFY` (host only) | +1–2% pp, faster TTFT | ~0–2% | very low: host scheduling | cheap, no kernel risk |
| **S6** | P6 DSpark artifact ingestion (host only) | 81 vs 64 tok/s (V4-Flash) | 0 unless a V4-Flash drafter is wanted | low | narrow: only the standalone DFlash path |
| **S7** | P7 `compress_win` padding skip | +7% decode (their compressor) | small | low | one guard in an existing kernel |
| **S8** | P8 HC step 2→1 launches | +11% decode (their HC) | small | **high**: the gfx906 persistent-kernel deadlock class (§6.1) | last, and only with §6.1 satisfied |
| **G** | the DSpine gate leg (rides S0/S2) | — | — | none | decides §5.2 |

Not in the ladder, by construction: the OUT list (§4) and the DSpine draft-path port (gated, §5.2).

## 3. Per-item port briefs

Common rules for every brief: (i) the gate is read at first use (`static const` lambda, our convention — e.g.
`src/kernels/cuda/native_mmvq.cu:1234`), (ii) default OFF, (iii) the default path's bytes do not move,
(iv) the guard is a `test-backend-ops`-shaped CPU-parity case **plus** the perplexity/acceptance re-check at the
affected batch size — castagna's own validation rule ([M] `docs/BENCHMARKS.md` "How changes are validated":
per-kernel CPU comparison, then perplexity at the batch sizes the change affects, exact changes bit-identical),
(v) the leg is same-day, sha-guarded, memory-tracked (§8).

### P1 — i-quant MoE decode deltas (S1)

| | |
|---|---|
| castagna source | `ggml/src/ggml-cuda/moe-vec.cu`: `moe_coal_iq<type,GLU,LPR,RG>` (coalesced, LPR lanes a row, RG row groups a block), `moe_coal_iq_flat<type,GLU,LPR>` (flat grid, 1–2 tokens), `moe_coal_kq_ls<G5,U5,GLU,LPR,RG>` (long-span, **the activation row in shared memory**), `moe_coal_kq_ls_dd` (dedup), `moe_rowlane_q2k<J,DENSE,KS>`, `moe_rowlane_iq2xxs<J>`. Gates: `GGML_CUDA_MOE_IQ_DEC` (default 1), `_IQ4_DEC`, `_IQ2XXS_DEC`, `_IQ_FLAT` (1), `_IQ_FLAT_WHICH` (1 = gate/up only), `_IQ_FLAT_MAX_TOK` (2), `_IQ_LPR`/`_IQ_LPR_GLU`, `_IQ_RG`, `_DEC_KS` (default 4, max 8), `_DEC_DIRECT`, `_DEC_DIRECT_MAX_TOKENS` (8), `_DEDUP` (0), `_LS_RG` (1), `_GLU_FUSED` (1), `_ROWLANE_Q8K` (0). Expert-grouped GEMM takes over above `_IQ_DEC_MAX` (64) |
| our target | `src/dsv41/ds4_iq.cu` `gate_up_kernel<T,NE,RW>` and `down_kernel<T,NE,RW>` (grid `(n_ff/(kWarps*RW), groups)`, NE entries a pass, codebook in `tab[]`, persistent loop), called from `src/dsv41/ds4_model.cu:14149` via `x3::moe_gate_up` / `x3::moe_down`; the T>1 branch at `:14200` |
| port surface | **kernel** (device), plus one dispatch site in `ds4_model.cu` |
| the deltas, in order of expected value | (1) **activation row in shared memory** — ours re-reads `a.xq` from global per entry per block (`const int4* xp = (const int4*)(a.xq + …)`, `ds4_iq.cu:654`); theirs stages it once per block (LS_RG). (2) **flat grid for T=1..2** (one block a row, no tile map). (3) **LPR/RG as tunables** — ours fixes `kGuRW=1, kDnRW=2`. (4) **dedup over unique experts in the window** — ours has none on this path (`STRATA_VERIFY_QDEDUP` is the q8_1-image dedup, `verify.cpp:183,2306`). (5) **`DEC_KS`** K-split warps per block for the small-token case |
| env gates (ours) | `STRATA_DS4_MOE_ACT_SMEM`, `STRATA_DS4_MOE_FLAT`, `STRATA_DS4_MOE_LPR`, `STRATA_DS4_MOE_RG`, `STRATA_DS4_MOE_DEDUP`, `STRATA_DS4_MOE_DEC_KS`. All default off/0 = today's values |
| guard | new `src/kernels/iq_moe_decode_parity.cpp` on the `native_expert_parity.cpp` pattern: the same `Args` fed to the old and the new kernel, every output finite and **bitwise equal** (the coalesced schedule keeps each lane's integer dot and the same summation order; if a variant cannot, it says so and is bounded 1e-4 relative like `hc_persist_parity.cpp`). Then perplexity at ubatch 1 and 4 on a fixed text, and the 20-prompt acceptance set |
| falsifier / leg | trial pin, prod tuple, `:8009`, TG on the campaign's thinking-on soak rows and one cold dec144k row; **keep if ≥ +2.0% TG at n≥3 same-day and the greedy 20-prompt sha is identical**; revert on any fault class or a sha divergence. If the act-in-smem delta alone is < +1%, it is dropped and only the flat grid ships |

### P2 — small-batch matvec deltas (S2)

| | |
|---|---|
| castagna source | `gcn-kq-matvec.cu`: `gcn_kq_mv<type,NT,LPR>` ("every weight item is decoded once for all NT tokens"), `gcn_kq_mv1<Q5,R,GLU,NT>` (1 token q4_K/q5_K, 4 lanes a super-block), `gcn_kq_mvs<TYPE,R,GLU,NT>` (2–4 tokens, **activations staged once**), `gcn_kq_matvec_glu`, `gcn_kq_matvec_add`; gates `GGML_CUDA_GCN_KQ_MV` (1), `_LPR`, `_RG`, `_MV1` (1), `_MV1_R`, `_MVS` (1), `_MVS_BPC` (2), `_MVS_IQ4`, `GGML_CUDA_KQMV_ADD`. `gcn-q8-matvec.cu`: `gcn_q8_mv` (5..16 tok default, `_LPR` 8), `gcn_q8_mvk` (multi-token Q8_0, `GGML_CUDA_GCN_Q8_MVK`), `gcn_q8_mv1`. `gcn-f16-matvec.cu`: `gcn_f16_mv<NT,R,KS,NW,MULTI>` (`_R` rows a wave, `_KS` waves a row group, `_NW`, LDS tile), `gcn_f32_mv`, the `multi` entry |
| our target | `src/kernels/cuda/native_mmvq.cu`: `native_mmvq_multi_kernel<F,NCOLS,NW,ROWS,TS,PAIR,INDEXED>` (`:1246`), `launch_multi` (`:1605`), `native_mmvq` dispatch (`:3632`), `native_mmvq_pair` (`:3529`), `b6_mmvq_rows_kernel` (`:1485`) behind `STRATA_B6_MMVQ_ROWS` (default 0). Call sites: `src/core/verify.cpp:1677,1721,1871,1960,2647`, `src/core/mtp.cpp:1060-1355`, `src/core/dflash2.cpp:529` |
| port surface | **kernel** + the shape guard in `native_mmvq` |
| the deltas | (1) **staged activations for 2–4 columns** — ours passes the q8_1 columns straight to the dot; theirs copies them to LDS once (`gcn_kq_mvs`). (2) **fused GLU pair** (`matvec_glu`: gate+up in one kernel with the SwiGLU applied) and **matvec+residual add** (`KQMV_ADD`) — ours has `native_mmvq_pair` (two matrices, one launch) but the GLU epilogue and the residual add are separate kernels. (3) **the Q8_0 multi-token split-K** (`gcn_q8_mvk`; their `LLAMA_CUDA_GCN_Q8_MVK=1` measured 79.1→81.3 tok/s on V4-Flash's 6-token verify). (4) **the F16 LDS tile + R/KS tuning** for the drafter's F16 projections |
| env gates (ours) | `STRATA_MV_STAGE_ACT`, `STRATA_MV_GLU_FUSED`, `STRATA_MV_ADD_FUSED`, `STRATA_MV_Q8_MULTI` (extends the existing `STRATA_B6_MMVQ_ROWS` lab knob rather than adding a second one), `STRATA_MV_F16_TILE` |
| guard | `src/kernels/mmvq_multi_parity.cpp` (exists) extended: every column bitwise the single-column call at ncols 1..16 (our existing contract — `native_mmvq` `:3634-3639`), plus the GLU/add variants against CPU. Then perplexity at ubatch 2/3/6 (the MTP verify batches — castagna's own example) |
| falsifier / leg | **keep if the n4 and n8 per-round cost falls ≥ 5%** (measured on the S0 spine, not on a microbench) **and TG does not regress**; the GLU/add fusions ship only if their launch saving is visible in the per-window stage profile (`STRATA_VERIFY_PROFILE`). Revert on any column mismatch |

### P3 — router + top-k single kernel (S3)

| | |
|---|---|
| castagna source | `topk-moe.cu`: `router1_topk_bf16<E,NI,XLDS,WEPW,F32W,SIGMOID,F16W,NT>` — the router matvec, gating, top-k and weight normalisation in one launch, with gfx906 DPP permutes (`router1_dpp<ctrl>`); `topk_moe_sorted_gcn<NE>` for the sorted form. Gates: `GGML_CUDA_ROUTER1_F16` (opt-in; DeepSeek V4 Flash's f16 256-expert router at 1 token), `_NT` (1), `_XLDS` (1), `_EPW` (4) |
| our target | `src/kernels/cuda/native_router.cu` `route` (`:45`), `route_multi` (`:100`), `route_topk` (`:156`), `native_router_topk` (`:237`, 512×10 and 256×8), `native_route_resident` (`:321`); the DeepSeek entry `src/dsv41/ds4_kernels.cu` `route()` (`:100-106`), called with a materialised `d.glog` at `ds4_model.cu:14265` and per image row at `:11670` |
| port surface | **new kernel** (fuse the router matvec into `route_topk`), plus the call-site change |
| why it is worth it here | one launch and one `n_exp`-float round trip saved a layer a token; on a 2-card layer split that is ~30 layers a card |
| env gate | `STRATA_ROUTER_FUSED` (default 0). Named `ROUTER_FUSED`, not `ROUTER1_*`, to keep our prefix convention and avoid implying castagna's kernel |
| guard | `src/kernels/router_top10.cu`'s parity pattern: fused vs two-launch, **ids and weights bitwise identical** (top-k over the same logits is exact; the weight normalisation order must match or the acceptance changes and the item is rejected, not bounded) |
| falsifier / leg | **keep if TG ≥ +1.0%** at n≥3 and the greedy sha is identical; revert otherwise. If bitwise equality cannot be held, the item is abandoned rather than approximated — a routing change silently moves acceptance |

### P4 — GCN MMQ tile table (S4)

| | |
|---|---|
| castagna source | `mmq-config-gcn.cuh`: `ggml_cuda_mmq_get_config_gcn(type, J, fallback)` — a per-(type, J) table of `(nwarps, 2, MMQ_Y, MMQ_X, sram_layout, iter, fallback)`; e.g. `Q8_0` J=8 → 512 warps, Y=128, X=8; Q4_0 J=8 → 256, Y=64, X=8. Plus `gcn-q8-gemm.cu` for the expert-grouped form above 64 tokens |
| our target | `src/prefill/moe_mmq.cu` (`supported()` covers `IQ3_XXS`, `:319-349`; `fits()` walks J=8..128 against `ggml_cuda_mmq_get_config`), `src/prefill/moe_mmq_tab.cuh` (`STRATA_MMQ_DIRECT`, per-expert pointer table), `src/prefill/moe_ws_gu_iq3.cu` `gu_iq3_xxs` |
| port surface | **host table** (`moe_mmq` config selection) — no kernel body change |
| the honest read | our grouped path is at parity or ahead (it reads resident experts **in their cache slots** through the pointer table instead of a gathered copy). What is genuinely portable is the **tile geometry** for the IQ types at the shapes we actually run, as a measured A/B, not a transplant |
| env gate | `STRATA_MMQ_GCN_TILE` (default 0 = today's selection) |
| guard | `tests/cuda/prefill_mmq_tab_test.cu` (exists — per type and J, bitwise vs the gathered form) extended with the new tiles |
| falsifier / leg | **keep if pp2048 ≥ +3%** and the 80k-infill sha holds; revert on any tile that is bitwise-different. If the first sweep is flat, the item closes — our config selection is already the upstream one for this card |

### P5 — verify-shaped last prompt chunk (S5, host only)

| | |
|---|---|
| castagna source | `LLAMA_CKPT_LAST_VERIFY` (README: "one graph rebuild fewer per request, +1–2% throughput and a faster first token"); the guide's justification: "Gives the last prompt chunk the shape of a verify batch, so the first speculative step reuses a ready graph" |
| our target | `src/prefill/prefill.cpp` (chunking; `:1859`, `:3056`, `:11156` in `generate.cpp` are the last-chunk rules), the graph capture/instantiate path in `src/core/verify.cpp` (`cudaGraphExec_t` cache `:721-724`) and `src/core/dflash2.cpp:570-580` |
| port surface | **host only** (chunk sizing + the graph bucket key) |
| env gate | `STRATA_PREFILL_LAST_VERIFY` (default 0). **Not** `STRATA_CKPT_*` — that prefix is taken by conversation checkpoints (`conversation_state.cpp:192,221`) |
| guard | the 80k-infill sha must be identical (this changes scheduling, never arithmetic); TTFT and pp rows |
| falsifier / leg | **keep if TTFT falls ≥ 1% and pp2048 is within −0.5%** on the cold row; the item is cheap enough to ship on a single clean window |

### P6 — DSpark artifact ingestion for the standalone DFlash path (S6, host only)

| | |
|---|---|
| castagna source | `tools/mi50/dspark_remap.py` (5.4 KB, read in full): `mtp.N.<block>` → `blk.N.<block>`, `mtp.0.main_proj/main_norm` → `fc`/`enc.output_norm`, `mtp.<last>.norm` → `output_norm`, `hc_head_*` → `output_hc_*`, `markov_head.*` → `markov_w1/w2`, `confidence_head.proj` → `conf_proj`; writes arch `dflash` and asserts the target is `deepseek4` |
| our target | **already covered for the served path**: `tools/dsv41/pack_gguf.py:463,725` (`--dspark-gguf`, `--dspark-noise-token`, `--dspark-markov-rank`) → the pack's `mtp.0-2`, loaded by `src/dsv41/ds4_model.hpp:56` with the markov head (`ds4_kernels.cu` `markov_kernel`, `markov_kernel_q8`). The **standalone** loader `src/core/dflash.cpp` refuses `markov`/`conf_proj` (`:393`) and requires arch `dflash` (`:194`) |
| the real gap | if anyone wants an antirez/smalinin DSpark GGUF as a **standalone DFlash artifact** for the general DFlash runtime, our loader must accept the DSpark extension or the converter must strip it |
| port surface | **host only**, two options, the operator's pick: (a) 20 lines in `dflash.cpp` to accept `markov_rank > 0` and run the markov head (it exists in `dsv41`), or (b) a `--strip-dspark-ext` flag on the pack tool that drops `markov_*`/`conf_proj`/`output_hc_*` and sets `markov_rank 0`. (b) is smaller and loses the markov head |
| env gate | none needed for (b); (a) needs `STRATA_DFLASH_MARKOV` (default 0) |
| falsifier / leg | **the converted artifact loads and the drafter's acceptance on the 20-prompt set is ≥ the current DFlash2 draft's**; otherwise the item is a tool, not a feature, and ships as a tool |
| note for the operator | **this item does not unlock DSpine.** It feeds our DFlash runtime with a *DSpark* drafter. The investigation's refusal of the MoE DSpine previews stands (§5.4) |

### P7 — `compress_win` padding-block skip (S7)

| | |
|---|---|
| castagna source | `dsv4-comp-pool.cu` `dsv4cp_kernel`, the `skip_dummy` branch: "a decode step that completes no block still pools one, every candidate the same state row, into the masked last cache slot … zeros instead"; gate `GGML_CUDA_DSV4CP_SKIP_DUMMY` (default on). README: "Skipping its padding blocks gave another +7%" |
| our target | `src/dsv41/ds4_kernels.cu` `compress_win` (`:2397`), called at `ds4_model.cu:11499` (prompt), `:13734`, `:14747` (window/decode), `:11364` (keep path) |
| port surface | **kernel** (one early-out) |
| env gate | `STRATA_DS4_COMP_SKIP_PAD` (default 0) |
| guard | `src/dsv41` has no `compress_win` parity test found; the guard is a new CPU reference in the `ds4_iq_cpu.cpp` pattern, over a synthetic state with a padding block (all candidates the same row) and a real block |
| falsifier / leg | **keep if TG ≥ +1.0%** and the greedy sha is identical (a padding block pools zeros under a mask; if any real block is misdetected the sha moves and the item is reverted) |

### P8 — hyper-connection step 2→1 launches (S8)

| | |
|---|---|
| castagna source | `dsv4-hc.cu` `dsv4_hc_step_f32` fuses HC_POST / HC_MIX / HC_PRE / RMS_NORM and the scale; gates `GGML_CUDA_HC_STEP_F16` (default on for V4-Flash's f16 hc_fn), `_HC_POST4`, `_HC_MIX_PREFILL` (`_MIN_NT` 65), `_HC_STEP_NOP` (measurement), `_HC_STEP_GB` (opt-in, measured *slower*), `_HC_STEP_TRACE` |
| our target | `src/kernels/cuda/fused_gr.cu` `fused_gr_down` + `fused_gr_up` (2 launches), `include/strata/kernels/fused_gr.hpp:1-20`; the opt-in one-kernel `STRATA_HC_PERSIST` read (`fused_gr.cu:3296+`) |
| port surface | **kernel** |
| env gate | `STRATA_HC_STEP_FUSED` (default 0) |
| **precondition** | §6.1 — the gfx906 persistent-kernel caution must be satisfied *before* this item starts, not after |
| guard | `src/kernels/hc_persist_parity.cpp` (exists) extended to the fused step: every output finite and within 1e-4 relative of the two-launch read (the summation order changes), two runs bitwise |
| falsifier / leg | **keep if TG ≥ +1.5%** and the parity bound holds. Given U3 (the decompositions are not proven identical) this is the **last** item and the most likely to be dropped |

## 4. The OUT list, with the reason each is out

| item | reason |
|---|---|
| `MTP_DRAFT_VOCAB` | already ours, and stricter: a rank-selected list (40,525 / 58,963 tokens) against their first-96K prefix; the "split across the cards" half needs tensor parallelism we do not run ([S] §0) |
| 64-head lightning indexer | ours is the same score (`index_score`, 64 heads, `sum_h relu(q·k) w`) with candidate awareness; no verified gap (U4). **Reopens only** if a measured per-window stage profile shows the indexer above 2% of a verify round |
| sparse attention for compressed layers | ours (`sparse_attn` + `qsa_select.cu`) is a much larger surface than their one file; no verified gap |
| split output head | their +3% is on a 4-card TP4 layout. Ours is a 2-card layer split with a 3080 helper: a row-split head adds a cross-card reduction **per token** and a second head copy (~2.4 GB at Q4_0) competing with the expert cache on 16 GB cards. The measured gain would have to beat the cache loss, and it cannot be measured without a TP build |
| prefill split-K F16/F32 | our few-row long-K dense shapes go to rocBLAS/hipBLASLt, which carry their own split-K heuristics ([S] `gemm.cu:397,535`); a hand-written split-K would replace a tuned vendor kernel |
| grid reordering for memory channels | unverifiable rationale on our card, no measurement, and the reduction kernels differ (`native_moe.cu` `combine_k10_vec4` is already a vectorised K=10 form) |
| KDA gated-norm fusion, F32 vision, Q8-act reuse, sibling matvecs, MTP graph reuse, catch-up merge | already present or no verified gap (U7, §1 o/p/r) |
| TP pairs, PCIe all-reduce, peer writes, virtual devices per card | topology mismatch, and peer writes are unverified on Radeon VII (§6.3) |
| the MoE DSpine previews | refused on two independent failures (§5.4) |

## 5. The DSpine thread

### 5.1 The gate: our n1/n4/n8 verify cost on gfx906 (S0, free)

The investigation's deciding number is the verify-cost curve; nobody has measured it on gfx906. **Our engine
already measures it, live, per width, per context bucket** — so the gate is a readout, not a harness.

| | |
|---|---|
| the mechanism | `src/spec/draft_policy.cpp` keeps `cost_[bucket][t]` / `cost_n_[bucket][t]` for t = 1..16, seeded from a table (`seed_costs`, `:81`; `STRATA_SPEC_COST_TABLE` at `generate.cpp:25512-25524`) and updated from every observed round (`observe_chain`, `:311`; `generate.cpp:23808,25975`). `cost_table_text()` (`:112`) prints it. `generate.cpp:26012` prints `spec cost table …`; `:26014-26016` prints **`window cost (ms/round) T1:… T8:…`** from `t_cycle_ms`/`t_cycle_n`; `STRATA_VERIFY_PROFILE` adds `profile_by_t_report()` = **`GPU stages per window width (ms)`** ([S] `generate.cpp:26012-26020`, `verify.cpp` `prof_on_` `:1146`) |
| the leg | one trial pin on `:8009`, the prod tuple, prod **down** (the parent's window). Three arms, same day: `--spec 1`, `--spec 4`, `--spec 8`, each with `--spec-min-p 0` (and `--draft-conf 0`) so the width is not truncated by the confidence rule, plus `STRATA_SPEC_COST=1 STRATA_VERIFY_PROFILE=1`. The campaign's 20-prompt set, `n ≥ 3` sessions an arm. Read the per-T ms from the end-of-run lines |
| the number | `n8/n1 = cost(T8)/cost(T1)` per context bucket (<6K, <24K, ≥24K), plus the stage split so a regression can be attributed |
| the gate (from the investigation, unchanged) | **≤ 1.5×** → DSpine viable if a MoE head ever reaches τ ≥ 3.0; **1.5–2.5×** → neutral-to-negative, stay DFlash2/MTP; **≥ 2.5×** → structurally impossible on gfx906, close permanently |
| the reference point | their SPEC.md CUDA verify curve: n1 5.43 ms, n4 7.70, n8 10.10 → **1.86×** ([M] investigation, from dspine-trainer SPEC.md). Their own production kernels are *not* inside 1.5×, which is why the gate is a gate |
| cost | no new code, no new harness; one prod-down window shared with S3's measurement (§7) |

### 5.2 The DSpine draft-path port — GATED, not scheduled

Only if the gate says ≤ 1.5×. Base: **`Ajay9o9/llama.cpp@dspine`** (the cleaner base, rebased on the merged
`ggml-org#32016` refactor), **not** `ggml-org#31941` (open, dirty — [M] investigation). MIT. The port is a
**drafter**, not a quant format, and lands beside `src/core/dflash.cpp` / `src/core/dflash2.cpp` as a third
draft source behind `src/spec/draft_source.cpp` (1.1 KB — the existing seam) with
`STRATA_SPEC_SOURCE=dspine` (default `dflash2`/`mtp` as today). Precondition: a head at τ ≥ 3.0 **and** the
gate. Both, not either ([M] investigation, "the falsifier that flips to path (b)").

### 5.3 The DSpark converter — unconditional but **smaller than the investigation thought**

See §3 P6 and §0: the served path already ingests a DSpark GGUF through `tools/dsv41/pack_gguf.py`. The
unconditional item is the standalone-loader decision (accept or strip the markov/confidence tensors), which is
20 lines and a tool flag.

### 5.4 The refusal, held firm

No work on the current MoE DSpine previews. The record: τ ≈ 1.87 tokens/round against a dense reference of
4.5–7.2, first-position accuracy 0.514 (near coin-flip), the authors' own structural fix missed their
pre-registered +0.05 rule, and a second independent MoE attempt (`0xSero/GLM-5.3-Flash-DSpine`, CC-BY-NC-ND,
weights withheld) also trails DFlash2 on prose ([M] investigation, "THE PREVIEW"). **Reopening falsifier: a MoE
DSpine head at τ ≥ 3.0 at b6 AND our gfx906 n8/n1 ≤ 1.5×. Both, not either.**

## 6. The cautions made plan items

### 6.1 The HC persistent-decode deadlock (their issue #2) — a precondition, not a port

Their bug: a cumulative 32-bit `g_hcp_bar` compared against `(old/NB + 1)*NB`; `2^32 % 60 == 16`, so after one
wrap arrivals stop aligning and some blocks wait for arrivals that never come. Observed at
`g_hcp_bar = 104` with `104 % 60 == 44` and `(2^32 + 104) % 60 == 0`, after ~60 h uptime, HTTP still healthy
([M] issue #2; `hc-persist.cu:58`, `grid_sync_all()` ~178-194, the duplicated barrier in `hc_persist_kernel`
~655-666).

Our position, verified by reading the code: **our persistent read does not have this class of bug and must not
adopt theirs.** `src/kernels/cuda/fused_gr.cu:3335` `grid_sync()` is a **generation barrier**: the arrival count
is reset to 0 every generation and waiters spin on the generation word, not on a cumulative counter, and there
is an abort word plus an `s_memrealtime` timeout that turns a non-resident card into a wrong-but-slow read
instead of a hang. There is no arithmetic on a wrapping counter to get wrong.

The plan item, therefore:

| | |
|---|---|
| item | keep our barrier; **do not port `hc-persist.cu`'s barrier** with the HC step (P8) |
| precondition for P8 | a written audit line in the P8 commit: the barrier used is `fused_gr.cu`'s generation barrier, the abort path is exercised by `hc_persist_parity.cpp --off`, and the 32-bit generation word's wrap (2^32 generations) is unreachable |
| the long-uptime leg | P8's soak runs ≥ 6 h with `STRATA_HC_PERSIST` and `STRATA_HC_STEP_FUSED` on and a health probe that asserts **progress**, not just HTTP 200 (their failure mode was exactly "health OK, no tokens") |
| if we ever adopt a cumulative-counter barrier | 64-bit counter **and both** scalar asm paths, per their tested patch — "with the feature or not at all" |

### 6.2 The leak report (their issue #3) — a monitor, not a port

+M13 GB/h with HIP graphs on, ~5 GB/h off, crash at token 16385; the reporter's own resolution was switching
to `mixa3607/rocm-gfx906:7.14-complete`, after which it ran 2 days and 3k requests stable ([M] issue #3). That
is a **ROCm build** signal, not a demonstrated engine leak, and it is on ROCm 7.14 — we link ROCm 6.1.0
(§8). Plan item: our legs already record `max_rss_mib` (VmHWM), `min_avail_mib`, `max_swap_used_mib` and
per-card `max_vram_mib` ([M] `bench/ab-v0210/rpcprof/ab9_driver.py`, AGENTS.md measurement discipline). No new
work; the S1/S2 soaks carry the trail, and a leak would show as monotone `max_rss_mib` across legs. **No code
change is planned against an unreproduced report.**

### 6.3 The Radeon VII BAR / P2P assumption

Castagna's fastest path writes directly into the peer card's VRAM and needs the full 32 GB BAR ("our cards have
it; on cards without peer access the engine stages the exchange through host memory instead" — [M] README
Hardware notes). On Radeon VII rBAR is unreliable and MI50 P2P is broken in ROCm ([S] investigation). Plan
position: **peer writes are treated as unavailable**; every item above is single-card or host-staged, and no
stage depends on a peer write. The one item that would (q in §1) is OUT. If the operator ever wants the
peer-write all-reduce, it starts with a BAR probe on this box, not with a port.

## 7. Queue integration with the live campaign

State of the live work (as of this record): the helper-viability plan's **stages 3–4 are mid-loop**
(`bench/fault-va/out/helper-stage3-window-20261202` exists with configs+logs), the flag-leg prod-down run is
queued (`bench/fault-va/run_measurement_queue.sh` — 4 windows: `ttft3-trace`, `tg-2048`, `noise-144k`,
`short-b`), the engine always serves on **:8009**, and **prod-down windows are the parent's**.

Proposed sequencing — the kernel work rides the swift slot behind stages 3–4; the measurement legs fold into
the same prod-down windows:

| when | lane | what | why it is safe here |
|---|---|---|---|
| now, in parallel with stages 3–4 | **swift** (code on prod, no boot) | S1 P1 (kernel + parity test), S2 P2 (kernel + parity test), S3 P3 (new kernel + parity test), S5 P5 (host only), S6 P6 (host only), S7 P7 (kernel) | code + tests only; no GPU work, no `:8009` touch; the parity tests are CPU-vs-GPU unit tests that run on any card in a test build |
| the next prod-down window | **the parent's window**, one command | **S0 + G**: the n1/n4/n8 gate leg (§5.1) folded into the queued flag-leg run — it is the same boot, the same 20-prompt set, and `STRATA_SPEC_COST=1 STRATA_VERIFY_PROFILE=1` are env-only | the queue already takes prod down once for 4 windows; the gate leg is a 5th arm on the same pin, and the gate's answer does not depend on the flag legs |
| the window after | **the parent's window** | S1's first A/B (gate on/off), S2's A/B, S3's A/B — one trial pin, three arms, `:8009`, the sha-guarded ledger | one variable an arm; the same memory trail |
| then | swift | S4 P4 tile sweep (offline `llama-bench`-shaped pp rows), S8 P8 last | P4 needs prefill legs, P8 needs the §6.1 soak |
| unscheduled | — | §5.2's DSpine port | gated on S0's number |

Rules the sequencing obeys: the engine serves on `:8009` for every arm (no trial ports); the parent takes prod
down and brings it back only before a subagent needs it; the queue script refuses to start if prod is serving
(`run_measurement_queue.sh:44-50`) and that refusal is not worked around; comparable legs are same-driver,
same-day, and the sha-guarded ledger (`bench/ab-v0210/rpcprof/records.py`, `records.json`) arbitrates; every leg
carries the memory trail.

## 8. Box constraints honoured (the checklist every stage runs)

| constraint | how the plan honours it |
|---|---|
| gfx906 links against the **ROCm 6.1.0** userspace, never `/opt/rocm` 7.x | every build uses the recorded configure: `PATH=/opt/rocm-6.1.0/bin:$PATH cmake -S . -B build-906 -G Ninja -DSTRATA_HIP_GFX906=ON -DCMAKE_HIP_ARCHITECTURES=gfx906 -DCMAKE_HIP_COMPILER=/opt/rocm-6.1.0/llvm/bin/clang++ -DCMAKE_PREFIX_PATH=/opt/rocm-6.1.0` (+ `-DSTRATA_ENABLE_DFLASH2=ON -DSTRATA_HAVE_DFLASH2=OFF` for the serve runtime). `ldd` must show `libhipblas.so.2`, `libamdhip64.so.6` → `/opt/rocm-6.1.0/lib` and `librocblas.so.4` → `/home/srcds/rocm-gfx906-xnack/lib`; anything else is a misbuild and the stage stops |
| runtime env | `LD_LIBRARY_PATH=/home/srcds/rocm-gfx906-xnack/lib:/opt/rocm-6.1.0/lib`, `HSA_OVERRIDE_GFX_VERSION=9.0.6` |
| every leg tracks memory | `max_rss_mib` (VmHWM via clear_refs reset), `min_avail_mib`, `max_swap_used_mib`, per-card `max_vram_mib` — a speed claim is never reported apart from its memory cost |
| same-driver, same-day comparisons | one arm a variable; the arms of a stage share a boot and a day; boot-state confounds (swap residue, page cache, a game) are named in every report |
| the ledger arbitrates | `bench/ab-v0210/rpcprof/records.py` + `records.json`; killer legs embed run-unique prompts and hash the reply, so tps is the comparable metric and walls are not |
| commit discipline | `[Benchmark]` area tag on measurement commits, `[Engine]` on kernel commits; pathspec-limited commits; one problem a commit; the branch is `helper-ipc-diet` in `/mnt/srcds/Strata-wt-helper-ipc`; the parent pushes, not the lane |
| no behaviour regression | compiled defaults OFF, one `STRATA_*` gate an item, the default path byte-identical; a promotion is the operator's word, never a lane's |
| the serving lane rules | one subagent at a time on the local engine; prod up only around subagent turns; kill logic in on-disk scripts only; core pinning `--stage-cpus 3,5,7,9,11,13,15` untouched |

## 9. Falsifiers, all in one place

| # | if this measures true | then |
|---|---|---|
| F1 | S0: **n8/n1 ≥ 2.5×** on gfx906 | DSpine is closed permanently; §5.2 never starts; the program is P1–P8 only |
| F2 | S0: n8/n1 ≤ 1.5× but no MoE head at τ ≥ 3.0 exists | §5.2 still does not start (both conditions, not either); the number is recorded for the day a head appears |
| F3 | P1: the act-in-smem delta alone is < +1% TG and the flat grid < +1% | P1 closes as "our expert decode is already at the technique's ceiling on this shape"; the finding is written down so the item is never re-opened |
| F4 | P3 (always) and any brief-declared bitwise contract (P1's smem/flat variants, P2's multi-column contract, P4's tiles): a mismatch that cannot be held | **abandoned, not bounded** — a rounding change in a routing or expert path moves acceptance silently. Where a brief itself declares a numeric bound (P1's K-split variants, P2's GLU/add, P8), the bound plus the greedy-sha and perplexity gates govern — the sha is the acceptance guard |
| F5 | P2: n4/n8 per-round cost does not fall ≥ 5% | P2 closes; the verify-batch geometry is not our bottleneck and the DSpine gate's denominator stands as measured |
| F6 | P4: the tile sweep is flat at the shapes we run | our MMQ config selection is already right for this card; P4 closes |
| F7 | P8: the fused HC step is < +1.5% or the 1e-4 parity bound fails | P8 closes; our 2-launch `fused_gr` stands; the §6.1 barrier is not touched |
| F8 | any stage: a fault class, an XDMA error, or a sha divergence on the greedy set | revert that stage's gate to off and record it; the default path never moved, so the revert is a config change |
| F9 | any soak: `max_rss_mib` monotone across legs | stop the program's soaks and open a leak lane (issue #3's class); no new stage starts until it is explained |

The whole-program falsifier: **if F3, F5, F6 and F7 all fire**, castagna has nothing left to give our engine on
this box, and the honest report is "our kernels are at parity with the best public gfx906 fork on the shapes we
serve" — which is itself the useful result, because it says the remaining decode gap is architecture (expert
supply, dispatch), not kernel arithmetic.

## 10. What runs first

S1 P1 (the i-quant MoE decode deltas, with its parity test) and S5 P5 (the host-only last-verify chunk) in one
swift lane, because P5 is hours and P1 is the highest-value item. S3 P3 drafted in parallel on paper. The gate
leg (§5.1) is armed as a 5th arm on the already-queued prod-down window and costs the campaign nothing but the
env vars. Nothing else starts until the gate's number and the flag legs' verdicts land.

## 11. Sources

Castagna Veloce (MIT), `https://github.com/benpeterson40/castagna-veloce` @ `main`:
`README.md` (features, the per-item gains, the hardware notes, the philosophy); `docs/BENCHMARKS.md` (test
system: 8× MI50 32 GB, ROCm 7.1, Ubuntu 26.04, measured 2026-10-05/06; the validation method);
`docs/models/qwen3.8-27b-benchmarks.md` (BetterBench, +23.4% decode / +70–75% pp, 2× MI50, 2026-10-06);
`docs/models/deepseek-v4-flash.md`, `docs/models/deepseek-v4.1-flash.md`, `docs/models/glm-5.3-flash.md`;
`ggml/src/ggml-cuda/{moe-vec.cu,moe-vec.cuh,gcn-kq-matvec.cu,gcn-q8-matvec.cu,gcn-f16-matvec.cu,gcn-q8-gemm.cu,mmq.cu,mmq.cuh,mmq-config-gcn.cuh,topk-moe.cu,dsv4-comp-pool.cu,lightning-indexer.cu,dsv4-hc.cu,hc-persist.cu,fattn-sparse-gcn.cu}`; `tools/mi50/dspark_remap.py`, `tools/mi50/srvbig.py`; issues #1 (a data point, 2× MI50),
#2 (HC persistent deadlock, uint32 barrier overflow), #3 (the leak report).

Our engine, `/mnt/srcds/Strata-wt-helper-ipc` @ `34b3dde9076f` (branch `helper-ipc-diet`):
`src/dsv41/ds4_iq.cu|.cuh`, `src/dsv41/ds4_model.cu` (`:14147`, `:14200`, `:11499`, `:13734`, `:14265`,
`:14747`), `src/dsv41/ds4_kernels.cu|.cuh` (`compress_win`, `index_score`, `sparse_attn`, `route`, `markov_kernel`),
`src/dsv41/ds4_attn_split.cuh`, `src/dsv41/ds4_vision.cu`, `src/kernels/cuda/{native_mmvq.cu,native_moe.cu,native_router.cu,router_top10.cu,fused_gr.cu,fuelled_gdn.cu,s2_expert_grouped.cu,iq_kernels.cu,qsa_select.cu}`,
`include/strata/kernels/{fused_gr.hpp,window_limits.hpp,native_mmvq.hpp,s2_expert_grouped.hpp}`,
`src/prefill/{moe_mmq.cu,moe_mmq_tab.cuh,moe_ws_gu_iq3.cu,moe_ws_down.cu,gemm.cu,prefill.cpp}`,
`src/core/{verify.cpp,dflash.cpp,dflash2.cpp,dflash_runtime.cpp,mtp.cpp,conversation_state.cpp,native_head.cpp}`,
`src/spec/{draft_policy.cpp,draft_vocab_test.cpp,draft_source.cpp}`,
`src/program/generate.cpp` (`:17514`, `:23808`, `:25512`, `:25975`, `:26012`), `tools/dsv41/{pack_gguf.py,ista_intake.py}`, `src/kernels/hc_persist_parity.cpp`, `tests/cuda/prefill_mmq_tab_test.cu`, `CMakeLists.txt:167`.

Campaign and ledger: `bench/fault-va/out/castagna-veloce-dspine-investigation-2026-12-02.md`;
`bench/fault-va/out/helper-pp-tg-viability-plan-2026-12-01.md` (the format);
`bench/fault-va/run_measurement_queue.sh`; `bench/ab-v0210/rpcprof/{records.py,records.json,ab9_driver.py,OPERATOR-DIRECTIVES.md}`; `AGENTS.md` (machine facts, serving lane rules, measurement discipline);
`JOURNAL.md` 2026-11-24 (leg records name the engine binary).
