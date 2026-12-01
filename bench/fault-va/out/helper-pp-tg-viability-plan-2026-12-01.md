# Helper PP + TG viability plan — 2026-12-01 (the staged architecture ladder)

Order: make the NVIDIA expert helper deliver a viable, measurable performance gain in BOTH PP and TG.
Architectural change authorized. This record is analysis + planning only: no builds, no boots, no :8009
touches, no legs. Evidence tags: [M] measured (cited), [S] static analysis (code read, file:line).
Engine source cited from the promoted tree /mnt/srcds/Strata-wt-helper-ipc (branch
fixer/upstream-ports-20261130 @ dcc35064f4), same convention as
bench/fault-va/out/prod-perf-analysis-2026-12-01.md.

## 0. The premise correction (read this first — it changes the whole problem)

The task brief's premise is half a year stale. The batched prefill path DOES call the helper today:

| claim in the brief | the truth | evidence |
|---|---|---|
| "batched prompt prefill ... NEVER calls the helper" | The M2 prompt tier is real, wired, ON in prod: STRATA_PREFILL_HELPER=1 + socket2 in the champion config env; the prefill claim block, the M6 async PIPE lane, ram-relief, Q8_K wire and the claim batch (kBeginPB) all exist in the promoted tree | [M] prod-config-champion-20261201-ports.json env; [S] prefill.cpp:5384-5469 (claim), :5608-5750 (send, M6 lane), generate.cpp:12858-12870 (arm), remote_experts.cpp:455-505 (channel B) |
| "helper is useless for PP" | The 2026-11-03 D/E attribution measured the prompt tier's own effect on the 80k infill as a COST: 444.9 with the tier ON (B) vs 483.0 with it OFF (D) — the tier costs ~38 tok/s there, ~0 on fresh-18233 (305.7 vs 306.7); the whole PP gap vs stock was dflash tap collection (~2/3, +97) + prompt tier (~1/3). The tier is nonetheless ON in prod — the V5 promotion (2026-11-04) armed it for the ram-relief interplay (the helper's held pairs drop from the arena, ~6.2 GiB RAM freed), not for speed | [M] JOURNAL.md 2026-11-03/04, bench/ab-v0210/out, V5 promotion lines |
| decode windows <= 8 tokens, socket-bound | True, but the two-channel split (window tier on A, prompt tier + drafter on B) removed the queueing cost; the measured decode deficit (34.68 off vs 33.40 on) predates the split | [M] MIXED_GPU_HELPER.md:3-20 (2026-10-28), [M] the -19.1% single-socket draft finding; [S] remote_experts.cpp:455+ |

Stale-doc callout: MIXED_GPU_HELPER.md:8 and :19 ("Prompt prefill is not offloaded and no prefill
offload is claimed" / "Batched prompt prefill uses a separate engine path and does not call it") are
the doc's 2026-10-28-era STATUS lines, superseded by the doc's OWN socket2 section (:129-137), which
documents the prompt tier riding channel B; the config + the code (generate.cpp:12858, prefill.cpp:5384)
settle it. The doc's own update is a separate docs lane, outside this plan.

So the honest problem is NOT "build a prefill offload and a TG architecture" — both exist. The problem
is that the helper's tiers are armed on a serving stack whose PP is bound by DISK SUPPLY (the pool miss
stream) and whose TG is bound by HOST DISPATCH, and the helper's rows replace cache hits (86-97%) or
ride a 44 ms/claim prefill exchange whose cost is the helper's own ksync/GEMM span [M perf-analysis §2-3,
JOURNAL 2026-11-09 sub-spans]. The plan below repositions the helper against those two bottlenecks.

## 1. Where PP stands and what the helper can do about it

### 1.1 The PP bottleneck (measured, from the approved analysis)

| term | value | source |
|---|---|---|
| cold read | 143,865 tok in 249.5 s = 576.5 tok/s; per-chunk wall ~27.7 s | [M] GATES.md G4/G5, perf-analysis §2 |
| per-chunk blob demand / miss stream | gpu0 22.5-25.9 GiB, gpu1 11.0-15.7 GiB; miss 404.6 GiB total -> 1.62 GiB/s aggregate | [M] engine elog prefill-timing lines |
| supply path | one whole-blob pread per miss, 8-deep ring (STRATA_POOL_READ_WINDOW=8, prod), 10-12 ms per ~2.5 MiB pread -> ~2 GiB/s ceiling | [S] pool_expert_store.cpp:96-136; [M/S] perf-analysis §2 |
| helper residency | 3,934 pairs helper-resident (fill 7500 MiB, slots 4600 asked); the pool's streamed set is 9,493 pairs; boot cold fill pins 7,879 = 83% of streamed | [M] elog 16019, boot lines; config slots 4600 |
| prompt tier effect (D/E arms, v0.2.10-era stack) | fresh-18233: 305.7 (tier on) vs 306.7 (off), ~0; 80k infill: 444.9 (on) vs 483.0 (off) = the tier COST ~38 tok/s there; the whole PP gap vs stock decomposed ~2/3 dflash tap + ~1/3 prompt tier; the tier is ON in prod for the ram-relief side-effect (~6.2 GiB), not speed | [M] JOURNAL 2026-11-03 D/E arms |

### 1.2 What the helper can be for PP — three roles, ranked by the numbers

| role | mechanism | why it can win here | why it might not | verdict |
|---|---|---|---|---|
| (a) Prefill compute offload (what runs today) | the M2 tier claims helper-held pairs per layer, computes grouped rows on the 3080, returns over socket B; capped by kMaxRowsPerLayer 8192 / deep-claim crossover at T<=2048 | the claim rides the M6 async lane so the primary's GPU keeps flowing [S prefill.cpp:5640+]; the tier's prod value today is the ram-relief side-effect (~6.2 GiB arena drop), not row speed | the tier's own speed effect measured NEGATIVE on the v0.2.10-era stack: -38 tok/s on 80k infill (444.9 on / 483.0 off) [M]; the tier's cost is 44 ms/claim with ksync (the helper's own GEMM + sync span) dominant [M JOURNAL 2026-11-09]; deep claims LOST at big chunks (-22.7% at 2443 tok, -30.7% at 10443 — the M4b crossover) [M], so at 16,384-token chunks the claim is shallow (64/256/256 caps) and mines a sliver | NOT VIABLE in today's shape: measured ~0 to -38 tok/s; the fix is not "more offload" but "a claim whose wire cost is cut" (stage 3) or "bytes, not rows" (stage 2) |
| (b) Expert BLOB PREFETCH TIER over socket B (the new architecture) | the helper's VRAM holds blobs the pool has NOT yet streamed; on a miss the engine asks the helper for BYTES (not rows), DMA D2H over PCIe (the paper's prompt path uses ~7 of 26 GB/s PCIe [S]) | the miss stream is 1.62 GiB/s from DISK (QD 8 NVMe/SATA) [M]; a 3,934-pair VRAM tier feeding misses at even 3-4 GiB/s DOUBLES the effective miss rate for the held share; the held set is exactly the profile's global rank order = the highest-demand pairs [S candidates] | it competes with the existing COLD_FILL (7,879 pairs already pinned in the RAM pool = 83% of the streamed set) [M]; the miss stream's held share is unmeasured (U-open); PCIe ~7 GB/s ceiling bounds the whole route | THE ARCHITECTURAL BET: the helper as a fast supply tier, not a compute peer. Sized right it attacks the 65%-of-cold-wall miss bytes directly |
| (c) KV/logits offload | not possible: the helper takes no KV, no activations beyond the claim window, no context [M/S MIXED_GPU_HELPER.md] | — | — | not on the table |

The honest PP answer: role (b) is the change that can produce a step gain on COLD prompts (the serving
workload's dominant walls: cold dec144k 249.5 s, per-turn re-reads 30-80 s [M §4]), because the
bottleneck is supply, not compute. Role (a) is already measured as a modest positive and should be
retuned, not rebuilt.

## 2. Where TG stands and what the helper can do about it

### 2.1 The TG bottleneck (measured)

| term | value | source |
|---|---|---|
| window cost | 100-184 ms/window, of which GPU-reachable 21-24 ms | [M] perf-analysis §3 decode-timing |
| host dispatch | per-layer jobs 19.5-79.0 ms + draft pass 12-33 ms + 10-24 swaps on the same thread | [M] same |
| cache hit | 86-97%; helper serves only +8.6-16.5% of routed experts | [M] same |
| pipeline-windows | REFUSED with the helper (generate.cpp:5297 "--pipeline-windows>=2 is excluded (two decode stages, one channel)"); upstream measured +36% decode on 2x MI50 WITHOUT helper | [M] JOURNAL 2026-10-23; [S] the refusal line |

### 2.2 The three TG options, ranked

| option | what it is | expected gain | risk |
|---|---|---|---|
| (A) The exclusion lift + helper coexistence (the opt program's lever 1 — the perf analysis's proposal #5 — ABSORBED here) | remove the --pipeline-windows>=2 refusal, make the window tier's async kBegin/kRows returns coexist with overlapped stage windows (double-buffer the tier's pinned q8/rows buffers, per-stage channel state) | upstream family evidence +36% decode (49.2->66.9, 2x MI50, no helper) [M]; even half of that is ~+5 tok/s | the window tier is currently one-deep by construction (the doc's own scope note); the helper's 20-100 ms begin/finish ride a window whose overlap is the whole point; XDMA/fault history on the mixed path |
| (B) The helper absorbs host dispatch (jobs offload) | the jobs issuer (19.5-79 ms/window, U6) runs on the helper host thread / a dedicated lane; or the grouped-expert issue itself moves to the 3080 as batched kBegin windows (window size > 8 needs a protocol lift: kMaxTok=8 is the CPU kernel contract [S protocol.hpp]) | unknown until U6 is instrumented (the program's 0b); the ceiling is the GPU-reach 21-24 ms of 100-184 ms — potentially the LARGEST TG lever if the host dispatch is removable | big surgery, no family evidence; window>8 changes the verify geometry and the acceptance economics |
| (C) Rows/cache role only (today) | keep as is | measured ~0 to -3.7% [M 2026-10-28] | already falsified once |

The honest TG answer: the helper's TG upside is INDIRECT — it comes from (A) letting the engine overlap
its windows (which the helper currently PREVENTS via the refusal), and from (B) only if U6 shows the
jobs issuer is the true serialization. The helper's rows themselves cannot beat a 96% cache hit.

## 3. The staged ladder

Swift (swift 1.5, local prod) builds these in order; each stage is a work package on the
helper-ipc-diet branch in the worktree, trial-pin + measurement legs per the measurement discipline
(same-day, sha-guarded, one variable, :8009, full memory trail). The engine-code program's levers are
positioned: 0a/0b = stage 1 here; the T-lane arena fix = stage 5 (independent of the helper, absorbed
as its own lane); #1/#2/#7 of the perf analysis are the flag/config legs that ride the same windows.

### Stage 1 — MEASURE: make the two deciders real (cheapest, de-risks everything)

| item | work | files | the number it produces |
|---|---|---|---|
| 1a | the prefill-timing host/MMQ counters (print 0 today) | prefill.cpp prefill-timing path (U1) | the 27.7 s chunk wall split: miss stream vs H2D vs MMQ vs host issue — DECIDES whether stage 2's supply tier has headroom to fill |
| 1b | the jobs decode-timing correlation (U6) | generate.cpp:23864+ pl decode loop | the driver of the 19.5-79 ms jobs variance — DECIDES stage 4's shape |
| 1c | the miss-by-hold split: log per-chunk miss bytes by source (pool stream vs helper-held) | pool miss accounting near prefill.cpp claim block / expert_source | the held share of the 404.6 GiB miss stream — DECIDES stage 2's ceiling (if held share < 10%, stage 2 dies at the gate) |
| 1d | the prompt-claim spans readout (the helper's own sub-span fields exist, gated on STRATA_RPC_PROFILE [M JOURNAL 2026-11-09]) | ab9_collect/claim_breakdown scripts exist | the 44 ms/claim breakdown (ksync share) — sizes stage 3's retune |

Gate: the numbers land in a record; no behavior change. Leg: cold dec144k row + a thinking-on soak row
on a trial pin, exactly the 0a/0b pattern. Expected: 1 swift lane, no promotion.

### Stage 2 — PP ARCHITECTURE: the helper as an expert-blob supply tier (the big change)

Design: a new frame pair kBlobReq/kBlobResp (or a mode bit on the existing fill protocol) where the
engine asks channel B for BYTES of helper-held pairs the pool has not yet streamed; the helper DMAs
the blob D2H into the pool's miss scratch through the SAME ring interface the pread path uses
(pool_expert_store.cpp:117-136 shape), so the supply path widens from "QD-8 disk" to "disk + PCIe".
The pread ring's contract (own buffer per in-flight read, reads outside the mutex) is reused verbatim
[S]. The in-tree precedent this builds on: STRATA_PREFILL_HELPER_SOURCE (generate.cpp:12010-12027,
default off — "the prompt path may take a blob a helper's VRAM cache already holds from that cache
instead of reading the files") is exactly the blob-from-helper-VRAM supply idea at the SOURCE layer;
the kBlob wire is the same seam moved onto the transport with the ring's concurrency, and 2b builds on
the same call boundary that knob already sits at [S]. Sizing: today fill 7500 MiB / 3,934 pairs; the paper's prompt path uses ~7 GB/s PCIe [S], so a
3,934-pair tier at ~2.5 MiB/pair moves ~9.6 GiB of miss bytes at 3-4x the disk rate — meaningful only
if 1c says the held share of misses is large.

| sub-step | work | files |
|---|---|---|
| 2a | the wire: a blob-fetch frame (feature bit, like kFeaturePromptRows) + helper-side D2H serving thread on channel B | expert_helper_protocol.hpp, expert_helper_socket.cpp, helper_main.cpp |
| 2b | the engine's miss path takes the helper tier as a source BEFORE pread (helper-held + not pool-streamed), with the pread as fallback | pool miss path (expert_source.cpp / pool_expert_store.cpp call seam), prefill staging |
| 2c | the fill policy: coordinate the helper's fill with the pool's cold fill (the pair sets should be DISJOINT: pool pins its 7,879 streamed pairs, helper pins the next rank tier) — the candidates code already excludes cache-owned pairs [S candidates] | expert_helper_candidates.cpp, the fill request at generate.cpp:10106 area |

Gain reasoning: miss stream 1.62 GiB/s [M] x held-share; if 1c shows e.g. 25% held, effective supply
-> ~2.0-2.2 GiB/s -> ~+15-20% cold read tps. Leg: fresh-boot cold dec144k row per arm (helper tier on
vs off), n>=2/arm, judge read tok/s + miss GiB by source + the memory trail.
Risk: PCIe contention with the prompt tier's own claim traffic (channel B is shared — the blob fetches
and kBeginP both ride it; schedule blob fetches in the claim gaps or arm socket2's queueing properly);
the helper's VRAM is ALSO the fill+reserve lane (12 GiB card, 3,934 pairs at ~7.5 GiB) — capacity
numbers bind. Gate: >= +8% cold read tps same-day vs the no-tier arm, byte-identical 80k sha, zero
faults. If 1c's held share is < 10% of miss bytes, stage 2 is PARKED before any code.

### Stage 3 — PP RETUNE: the claim tier shaped for 16,384-token chunks

The M4b crossover measured deep claims losing above T=2048 (the send-path staging scales with claim
depth: q8 image, per-row D2H, reply gather [M]). At the current chunk size 16,384 the claim is shallow
(64 rows/expert, 256/layer) and mines a sliver of the layer's work. The retune: drive the deep-claim
crossover UP by cutting the per-row wire cost — the Q8_K image (kFeatureQ8K, in the protocol, default
off [S]) and the M6 PIPE lane (in the tree, STRATA_PREFILL_HELPER_PIPE) cut exactly the staging cost
the crossover measured against. Work: STRATA_EXPERT_HELPER_Q8K + PIPE default-on behind a trial pin +
a DEEP_TOK sweep (2048 -> 8192/16384) on the serving tuple. Gain reasoning: the tier measured
-38 tok/s on 80k infill at the old stack, and the named costs (q8 image staging, per-row D2H, reply
gather — the M4b crossover's own mechanism) are exactly what Q8_K and PIPE cut; the first target is
to erase the negative, then let a cut-staging deep claim mine a real share of the layer. Leg: 80k
infill + fresh-18k rows, tier on/off x {Q8_K, PIPE} arms + the DEEP_TOK grid, the sha gate
(1c7d4a6d-era discipline: the 80k sha must hold). Gate (two-tier): first >= 0 net vs tier-off (kill
the -38), then >= +5% 80k infill tps vs the promoted tuple, sha identical, no fresh-18k regression
beyond noise; F4 governs — if the M4b losses reproduce at every DEEP_TOK, the claim tier is at its
architectural cap.

### Stage 4 — TG ARCHITECTURE: the pipeline-windows coexistence (the exclusion lift)

The opt program's lever #1 (generate.cpp:5297 refusal + the pl decode path), EXTENDED here with the
helper-specific design: the window tier's begin/finish must coexist with overlapped windows.
Design points: (i) double-buffer the tier's pinned q8 staging + rows buffers (two windows in flight);
(ii) the tier's begin is issued for window K+1 while stage 1 computes window K (the helper's own GEMM
span is the 44 ms class [M] — it must overlap the host dispatch, not serialize behind it);
(iii) the draft lane's B-channel independence (already split [S]) is preserved; (iv) the exclusion
list keeps --batch out (that is a serving-mode invariant, not a helper problem).
Gain reasoning: upstream +36% decode on 2x MI50 without helper [M]; the helper coexistence risk is
the unknown — the design target is "no loss vs pipeline-windows-without-helper", banking whatever
fraction of the 36% survives. Leg: the program's own ladder — offline parity + fault legs on a trial
pin first, then decode soaks (thinking-on rows, the decode-timing GPU-reach term is the judge).
Gate: decode soak >= +10% tps vs the promoted tuple, zero XDMA/fault classes, the 160 MiB
expert-cache cost per card named in the record.

### Stage 5 — TG CONDITIONAL: the jobs-issuer absorption (only if U6 names a removable driver)

If 1b shows the 19.5-79 ms jobs variance is a single structural driver (e.g. the per-layer job build
on the host thread), the helper-side absorption is: move the job issue for the helper-claimed entries
onto the helper's channel thread (the engine sends the window's routing ONCE per layer-group, not per
layer), or batch the kBegin windows across layers (protocol change: window>8 is NOT needed for
batching across layers — only the begin schedule changes). This is the largest TG ceiling (100-184 ms
windows with 21-24 ms GPU-reach) but the least-evidenced; it starts only on 1b's finding, and the
falsifier below applies hard.

## 4. The honest falsifiers (stated up front)

| # | if this measures true | then |
|---|---|---|
| F1 | Stage 1c: helper-held pairs are < 10% of the cold miss-stream bytes (the pool's cold fill + cache already cover what the helper holds) | Stage 2 (the supply tier) is dead — PP gain must come from stage 3's retune alone, and if that also gates under +5%, the PP goal is not reachable via the helper on this pack/geometry |
| F2 | Stage 1a: the 27.7 s chunk wall is NOT dominated by the miss stream (e.g. H2D or MMQ dominates) | The supply-tier ceiling shrinks proportionally; re-rank stages 2/3 against the actual dominant term |
| F3 | Stage 4 trial legs: the helper's async returns under overlapped windows produce fault classes (XDMA, verify timeouts) or the decode soak is flat vs the no-helper pipeline-windows arm | The exclusion was load-bearing; TG falls back to stage 5 (U6-dependent) and the honest answer to the operator is "the helper's TG upside is the overlap it no longer blocks, not rows" |
| F4 | Stage 3: the deep-claim sweep reproduces the M4b losses at every DEEP_TOK on the current tuple | The claim tier is at its architectural cap; PP-via-helper = stage 2 or nothing |
| F5 | Stage 2 leg: PCIe blob fetches measure < 2x the disk rate (shared channel B contention, or the mapped-host row path is the real cost) | The tier degenerates to a second disk; park and fold into the ram-budget lane (#7 of the perf analysis) instead |
| F6 | U6/1b: the jobs variance is NOT a removable structural driver (e.g. it is the draft pass itself, whose ceiling the DF sweep closed at the model) | Stage 5 dies; the TG goal rests entirely on stage 4's overlap |

The whole-goal falsifier: if F1 AND F4 both fire, the helper cannot move PP on this workload; if F3
AND F6 both fire, it cannot move TG; the operator's "viable in BOTH" then requires a different
architecture than any in this plan (e.g. draft-model replacement, which is engineering, not helper
work — the DF sweep's own closure).

## 5. What Swift builds first

Stage 1 (all four instrumentation items in one lane, the 0a/0b pattern from the opt program, plus the
1c miss-by-hold split and the 1d spans readout) — pure measurement, no behavior change, one trial pin,
the record lands, and the operator's verdict on 1c/1a's numbers gates stage 2 vs stage 3 first.
Stage 2's wire design (2a) can be drafted in parallel on paper only; no code until the 1c number.

## 6. Sources

Current-tuple evidence: bench/fault-va/out/prod-perf-analysis-2026-12-01.md (rev 3, oracle-approved);
bench/fault-va/out/engine-code-optimization-program-2026-12-01.md; docs/MIXED_GPU_HELPER.md;
prod-config-champion-20261201-ports.json (env: STRATA_PREFILL_HELPER=1, socket + socket2, slots 4600);
launch-prod-ud-iq3xxs-dflash-w4-q4_0-mixed.sh; JOURNAL.md 2026-11-03/04 (D/E attribution, D/E arms,
V4/V5 ram-relief + prompt-tier promotion, M4b crossover), 2026-11-09 (claim batch one-part flush,
44 ms/claim sub-spans, STRATA_RPC_PROFILE), 2026-10-23 (upstream MI50 +36%), 2026-10-28 (the 34.68 vs
33.40 helper A/B, MIXED_GPU_HELPER.md).
Engine source (promoted tree /mnt/srcds/Strata-wt-helper-ipc):
include/strata/core/expert_helper_protocol.hpp (kBeginP/kRowsP, kBeginPB/kRowsPB, kBeginQ8K, caps,
feature bits); src/core/expert_helper_socket.cpp:214 (select_prompt_rows), :42-49 (claim batch knob),
:751+ (batch path); src/core/remote_experts.cpp:455-505 (channel B), :530-670 (proxy begin/finish,
prompt tier calls); src/prefill/prefill.cpp:1341-1372 (M2/M6/W1 members), :5384-5469 (the prompt claim,
M4c size-adaptive caps, DEEP_TOK 2048), :5608-5750 (the send: pinned hp_rows/hp_stage, the M6 async
lane worker, L3 profile spans), :6848+ (the reply / same-layer CPU fallback);
src/program/generate.cpp:5297 (the pipeline-windows refusal), :12858-12870 + :24589-24592
(STRATA_PREFILL_HELPER arm), :12010-12027 (STRATA_PREFILL_HELPER_SOURCE); docs/MULTI_GPU.md:155,
:169-194, :292-293 (SPLIT_OVERLAP family data).
