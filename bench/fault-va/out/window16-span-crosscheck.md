# Window 16 — the span cross-check for the window-13 phase table

**Artefacts** (read-only analysis, 2026-11-27). Engine `20b86c87` (the staged sha; the elog prints no sha, only the
binary path at E:6), `STRATA_ENGINE_SPANS=1`, **guard off** (staged,
guard-off leg); 2 cold 58k reads, 0 reused, **0 faults**. The elog itself carries no fault marker: `grep -c Xid` = 0,
`grep -c 'illegal memory'` = 0, `grep -c assert` = 0, `grep -c mismatch` = 0, and the only case-sensitive
`FAULT` in the file is inside `STRATA_NV_KQ_DEFAULT` at E:7. The 0-fault count is the harness's (the guard-off leg
ran clean); what this file proves is that no fault was logged.
The engine was **not** run with `STRATA_PREFILL_TIMING` (`grep -c 'strata prefill timing'` = 0), so this window
carries the *other* instrument — which is exactly what makes it a cross-check.

- Engine log (cited **E:n**): `bench/fault-va/out/diag/logs/ptrguard-W8-A-pp-r0-20261127-215118.engine.log`
  (664 lines, 114.6 KB, 384 span lines).
- Judge lines: E:311 `58400 tokens = 0 reused + 58400 read in 232584 ms (251.1 tok/s)`;
  E:527 `58460 … 291681 ms (200.4 tok/s)`.
- Helper live this boot: 3655 experts / 6.83 GiB on the prompt channel (E:50), two channels (E:52), prompt tier
  closed after **240 prompt requests / 61,187 prompt rows** (E:530); the decode helper lines report
  `timeouts=0 fallbacks=0` (E:311, E:527).
- Source cited as `prefill.cpp:n` from the **deployed worktree** `/mnt/srcds/Strata-wt-helper-ipc` (HEAD
  `5f0ddfcd30`), the tree the running `build-906/strata` was built from (E:6).
- Comparison data: `bench/fault-va/out/window13-prefill-attribution.md` §1b/§1c (cited **W13:n**).

## 0. The structure of the 384 lines (verified, not assumed)

48 layers × 8 lines = **384**, 192 per read, 4 per layer per read. The 8-fold split is *not* "2 reads × 2 cards":
every line is `pipe=0`, and `gpu=` is the device the walk ran on (`es_gpu = cudaGetDevice()`,
`prefill.cpp:3484-3485`), so the card marker is **per layer half, not per read**:

| group | lines | composition | `claim=` |
| --- | ---: | --- | --- |
| `gpu=0` = layers 0-29 (CUDA0) | 240 = 120/read | 4 chunk passes × 30 layers | **1** on all 120/read |
| `gpu=1` = layers 30-47 (CUDA1) | 144 = 72/read | 4 chunk passes × 18 layers | **0** on all 72/read |

So: 2 reads × 4 chunks × 48 layers = 384. Chunk token sizes 16,384 ×3 + 9,243 (E:110/162/214/266,
E:346/398/450/502). Consequences that decide the rest of this note:

1. **The two halves are two separate walks that the pipeline overlaps.** Their `layer_us` sums cover the same
   wall: 181.77 + 171.87 = 353.6 s for a 232.6 s read (ratio 1.52; read 2: 442.6 / 291.7 = 1.52). Never add the two
   cards; every share below is **within one half's own layer-loop total**.
2. The span sum for a half equals that half's `rpcprofile: chunk … walk_us` to **3 ms over 182 s**
   (Σ walk_us read 1 gpu0 = 181,771,937 µs vs Σ span layer_us = 181,768,778 µs; the 0.8 ms/chunk gap is the
   loop tail between the last layer's end mark and `ck.walk_end`). The spans *are* the layer loop, nothing is missing from them.
3. **Only layers 0-29 claim the helper** in this boot (`claim=1` 120/120 on CUDA0, 0/72 on CUDA1). `wait_us`
   therefore only exists on CUDA0; the CUDA1 half has no helper round trip in its spans at all.

## 1. Mapping the span fields onto the window-13 phases (from the source, not by name)

The definitions are the comment block `prefill.cpp:3262-3295`; the arithmetic is `prefill.cpp:6870-6901`.
The segments are **host-clock** boundaries that do not overlap and sum to `layer_us`
(`rest_us = layer_us − attn − router − post − claim − expert − wait − apply`, `prefill.cpp:6896`).

| span field | what the engine says it is | window-13 phase it can be compared with |
| --- | --- | --- |
| `attn_us` | layer start → router mark: norm + attention block, "with their host syncs" (`:3266`) | **qsa attn / gdn, only loosely.** A GPU drain point absorbs most of this work (see `barrier`), so `attn_us` under-reports attention. Not comparable. |
| `router_us` | router mark → helper block entry; **"a GPU drain point, not the router's math"** (`:3281`) | no W13 equivalent (W13 has no host-drain phase) |
| ⤷ `barrier_us` | the compute-stream sync: "this layer's attention, gate and shared work plus the previous layer's queued tails drain HERE, on the host's clock" (`:3288-3289`) | none — this is host waiting for GPU, W13 measures GPU-side deltas |
| `claim_us` | pair positions, activation D2H + sync, frame build, socket write (`:3270-3273`) | none |
| `expert_us` | send complete → reply read begins: **the primary's own expert work (local, peer, CPU pool) and the combine** (`:3273-3274`) | **the expert block**: W13's `gemm down` + `gemm gate/up` + `dequant` + `combine` — comparable *as a sum*, never field by field |
| `wait_us` | the reply read: "the TRUE helper exposure on the critical path" (`:3275-3276`) | **not** W13's `wait copy`. `wait copy` is a *device* stall on host expert copies (`kPfWaitCopy`, marked at `prefill.cpp:5029, 6246, 6538, 6567, 7939`), which in the span partition sits inside `expert_us`. Different quantity. |
| `apply_us` | reply read end → block staged, H2D enqueued (`:3277-3279`) | none |
| `post_us` | a **non-claiming** layer's whole post-plan remainder: its expert compute, the combine, the half's write-back (`prefill.cpp:6885-6889`) | CUDA1's expert block — again a sum, no internal split |
| `gate/ids/group/sel_us` | the router span's own five parts, summing to `router_us` (`:3284-3293`) | none |

**The honest limit, stated once:** the span set splits the layer loop by *host* boundaries; the W13 table splits
it by *device* event deltas. The only quantity measured by both is the expert block, and only as an aggregate.
Everything the W13 table resolves inside the MoE (`gemm down` vs `gemm gate/up` vs `wait copy`) is one number
here. `attn_us` is the tell: 1.500 s in read 1 vs 0.064 s in read 2 on the same card (0.83 % → 0.03 % of the
loop) — the attention work did not vanish, its envelope moved into `barrier_us`. So `attn/barrier` is a
host-timing artifact and is quoted in this note only where it is needed, never against a W13 row.

## 2. The numbers (sums of each `*_us`, converted to seconds and to shares of that half's layer loop)

Reproduce (script: `bench/fault-va/out/span_crosscheck.py`, reads the elog and prints exactly these tables):

```sh
python3 bench/fault-va/out/span_crosscheck.py \
  bench/fault-va/out/diag/logs/ptrguard-W8-A-pp-r0-20261127-215118.engine.log --json /tmp/opencode/w16.json
```

### 2a. CUDA0, layers 0-29 (the claiming half — the w13 §1b comparison target)

| phase | read 1, loop 181.769 s | % | read 2, loop 236.727 s | % |
| --- | ---: | ---: | ---: | ---: |
| **expert** (own expert work + combine) | **137.296** | **75.53** | **195.424** | **82.55** |
| router (drain point) | 42.083 | 23.15 | 40.355 | 17.05 |
| ⤷ of which barrier (host waits for GPU) | 41.867 | 23.03 | 40.155 | 16.96 |
| attn | 1.500 | 0.83 | 0.064 | 0.03 |
| claim (D2H + frame + write) | 0.668 | 0.37 | 0.684 | 0.29 |
| **wait (true helper exposure)** | **0.163** | **0.09** | **0.144** | **0.06** |
| apply (stage + H2D enqueue) | 0.054 | 0.03 | 0.051 | 0.02 |
| post | 0.000 | 0 | 0.000 | 0 |
| rest (unaccounted) | 0.004 | 0.00 | 0.005 | 0.00 |

### 2b. CUDA1, layers 30-47 (non-claiming half)

| phase | read 1, loop 171.873 s | % | read 2, loop 205.920 s | % |
| --- | ---: | ---: | ---: | ---: |
| **post** (expert compute + combine + write-back) | **136.496** | **79.42** | **171.999** | **83.53** |
| router (drain point) | 33.879 | 19.71 | 33.880 | 16.45 |
| ⤷ of which barrier | 33.857 | 19.70 | 33.861 | 16.44 |
| attn | 1.498 | 0.87 | 0.041 | 0.02 |
| claim / expert / wait / apply | 0 | 0 | 0 | 0 |

### 2c. Per chunk pass (s) — the growth lives in the expert block

| | pass 1 | pass 2 | pass 3 | pass 4 (9,243 tok) |
| --- | ---: | ---: | ---: | ---: |
| CUDA0 loop, read 1 / 2 | 25.48 / 34.50 | 42.32 / 60.29 | 55.38 / 70.14 | 58.60 / 71.80 |
| CUDA0 expert, read 1 / 2 | 12.60 / 23.87 | 30.08 / 48.90 | 43.77 / 58.59 | 50.85 / 64.05 |
| CUDA0 router, read 1 / 2 | 11.18 / 10.36 | 12.00 / 11.14 | 11.38 / 11.30 | 7.53 / 7.56 |
| CUDA1 loop, read 1 / 2 | 42.38 / 54.32 | 48.68 / 59.68 | 53.87 / 61.28 | 26.94 / 30.63 |

CUDA0's expert block grows **×4.04** across read 1's four passes (12.60 → 50.85 s) while its router span *falls*
(11.18 → 7.53 s). All of the intra-read growth is in the expert block (see §4).

## 3. Does the span data corroborate window 13?

### 3a. The loop total itself agrees to under 1 %

| CUDA0 layer loop | window 13 (CUDA-event GPU timeline, W13:41) | window 16 (span `layer_us`) | diff |
| --- | ---: | ---: | ---: |
| read 1 | 183,405 ms | 181,769 ms | −0.9 % |
| read 2 | 235,319 ms | 236,727 ms | +0.6 % |

Two unrelated instruments (CUDA events in w13; host-clock spans in w16) put the same 30-layer, 4-chunk loop within
1 % of each other. Per chunk they also track: CUDA1's four pass walls w13 41,224 / 48,646 / 56,954 / 27,085 ms vs
w16 42,379 / 48,680 / 53,870 / 26,944 ms (0.1-5.5 %, pass 3 the widest).

### 3b. The expert block is 3/4 of CUDA0's loop — same number, two instruments

| CUDA0 | read 1 | read 2 |
| --- | ---: | ---: |
| W13: gemm down | 63.1 % | 71.5 % |
| W13: gemm gate/up | 10.0 % | 7.9 % |
| W13: dequant | 1.6 % | 1.2 % |
| W13: combine | 1.1 % | 0.8 % |
| **sum of the four W13 rows** | **75.8 %** | **81.4 %** |
| **w16 `expert_us` share** | **75.5 %** | **82.6 %** |
| difference | −0.3 pt | +1.2 pt |

This is the cross-check's strongest result: the phase table's expert-side rows and the span's single expert field
agree within **1.2 percentage points** on both reads, even though one is 4 device-event phases and the other is one
host-clock envelope. (If the hyper-connection read sub-phases belong inside the same envelope the W13 sum rises by
at most 1.8 pt — 3a's ±1 % is the honest tolerance, the definitions at `prefill.cpp:3273-3274` cannot settle that
boundary any finer.)

**Verdict on the down-GEMM dominance:** corroborated at the level the spans can see it. The expert block is
75.5 %/82.6 % of the producer's layer loop and it is the *only* segment that grows (×4.04 read 1, ×2.68 read 2),
which is what W13 §2 concluded from the per-chunk table. The spans cannot confirm the *internal* split
(down 63.1 % vs gate/up 10 %) — that remains a single-instrument result, labelled as such.

### 3c. Helper exposure: small on CUDA0, and *unmeasurable* on CUDA1

- `wait_us` (the engine's own "TRUE helper exposure on the critical path") = **0.163 s read 1, 0.144 s read 2**
  = 0.09 / 0.06 % of the CUDA0 loop, **0.07 / 0.05 % of the read wall**. Every helper round trip this boot
  overlapped the primary's own expert work and arrived for free — which is what the `expert` window is for
  (`:3273-3274`).
- **This is not W13's "wait copy" and does not agree or disagree with it.** W13's 2.7 %/2.5 % (W13:51, W13:81) is GPU
  idle waiting on host expert copies; those stalls are inside `expert_us` here and are not broken out. Both
  readings are consistent: the *copies* stall the device a little, the *RPC* stalls the critical path not at all.
- **CUDA1 has no helper exposure to report:** all 72 spans are `claim=0`, so `wait_us` is structurally 0 there.
  W13's finding that CUDA1 spends 23-28 % of a chunk's GPU timeline on "wait copy" can be neither confirmed nor
  refuted by spans; what spans do say is that CUDA1's whole post-plan remainder (compute + combine + write-back,
  copy waits included, undivided) is **79.4 %/83.5 %** of its loop — the same order as the W13 rows for that card
  (gemm down 37.5-52.9 % + wait copy 22.8-27.9 % + dequant + gate/up).

### 3d. The top-5 layers by expert time (and what "streams the most" can honestly mean)

Per-layer, summed over the read's 4 passes:

| rank | read 1 | `expert_us` | share of CUDA0 expert | | read 2 | `expert_us` | share |
| --- | --- | ---: | ---: | --- | --- | ---: | ---: |
| 1 | **L22** | 7.051 s | 5.14 % | | **L14** | 9.463 s | 4.84 % |
| 2 | **L14** | 6.740 s | 4.91 % | | **L22** | 9.397 s | 4.81 % |
| 3 | **L24** | 6.576 s | 4.79 % | | **L20** | 9.395 s | 4.81 % |
| 4 | **L18** | 6.505 s | 4.74 % | | **L16** | 9.192 s | 4.70 % |
| 5 | **L16** | 5.980 s | 4.36 % | | **L9** | 9.059 s | 4.64 % |

The hot band is **L9-L24** on the base model, each taking 84-91 % of its own layer wall in the expert block.
CUDA1's equivalents (by `post_us`) are L37/L38/L42 in read 1 and L42/L38/L41 in read 2, 85-92 % of their layer.
**Honest limit:** this ranks expert *time*, not bytes routed or streamed — the elog prints no per-layer
`experts_streamed` (the instrument W13:131 asked for is still missing), so "these layers stream the most" stays an
inference from cost, not a measurement.

## 4. Read 1 (251.1 tok/s) vs read 2 (200.4 tok/s): where the +59.1 s goes

Read wall 232.584 → 291.681 s = **+59.097 s**. The read is CUDA0's four chunks plus CUDA1's tail chunk (W13:37),
so attribute it the same way:

| segment | read 1 | read 2 | Δ |
| --- | ---: | ---: | ---: |
| CUDA0 four chunk walls (`chunk_us`, E:110/162/214/266 → E:346/398/450/502) | 184.533 | 238.055 | **+53.522** |
| CUDA1 tail chunk (`chunk_us`, E:286 → E:522) | 26.945 | 30.634 | **+3.689** |
| covered | | | **+57.211 (96.8 %)** |
| conversation-cache disk park (E:310 / E:526) | 1.714 | 1.718 | +0.004 |
| residual (intake, checkpoints, hand-offs, verify) | | | +1.886 (3.2 %) |

Inside CUDA0's +53.5 s of chunk wall, the span sums say (Δ on the half's `layer_us` = +54.958 s):

| span segment | Δ | share of the +54.958 s |
| --- | ---: | ---: |
| **expert** | **+58.127 s** | 105.8 % |
| router | −1.728 s | −3.1 % |
| attn | −1.436 s | −2.6 % |
| claim + wait + apply (net) | −0.005 s | 0.0 % |

And on CUDA1 the whole delta is the post-plan remainder: `post` **+35.502 s** (172.0 vs 136.5) with its router
span unchanged to 1 ms (33.880 vs 33.879) — but CUDA1 is overlapped for its first three chunks, so only its
**+3.689 s tail chunk** reaches the wall.

**The two facts that matter:**
1. **The extra time is the CUDA0 expert block, in full.** Its +58.1 s is **98.4 %** of the read's +59.1 s wall
delta; inside CUDA0 it exceeds the loop's own +54.96 s only because the router (−1.73 s) and attn (−1.44 s)
   envelopes *shrank*. The claim/wait/apply path is flat to 5 ms (net −0.005 s), so nothing on the helper side
   contributes.
2. **Read 2 is slow from its first chunk, not progressively.** CUDA0 pass 1 goes 25.48 → 34.50 s (+9.02 s) and its
   expert block 12.60 → 23.87 s (+11.27 s, ×1.89) — before any within-read growth could act. The observable
   correlate is card state: read 1 starts with 284 MiB free (E:78), read 2 with **71 MiB free** and the
   "driver can page GPU memory to system RAM" warning (E:313). This is the confound W13:119 (and the plan's W13:187) already named, and the
   spans localise it to the expert block, not to the host or the helper.

## 5. §10 marked slot — ready to paste (window 16, shares only)

> **Window 16 cross-check (span instrument, 2 reads, 58k, 0 faults).** Engine `20b86c87` with
> `STRATA_ENGINE_SPANS=1` and the phase timer *off*, so this window is an independent instrument rather than a
> repeat. It puts the 30-layer, 4-chunk CUDA0 loop at 181.8 s / 236.7 s, within 1 % of window 13's CUDA-event
> timeline (183.4 / 235.3 s). The expert block (the primary's own expert work plus the combine) is **75.5 % and
> 82.6 %** of that loop, against **75.8 % and 81.4 %** for the sum of window 13's down, gate/up, dequant and
> combine rows — a 1.2-point agreement between two unrelated instruments, and it is the only segment that grows
> across the four chunks (×4.04 read 1) while the router span falls. The helper's own exposure on the critical
> path is **0.09 % / 0.06 % of the loop** (0.16 s and 0.14 s per read): every round trip this boot arrived inside
> the primary's expert window, so the helper is not what the producer waits on. On the 18-layer CUDA1 half, which
> claims nothing, the undivided post-plan remainder — expert compute, combine and write-back, copy waits included —
> is **79.4 % and 83.5 %** of its loop; the spans cannot split copy-wait from GEMM there, so window 13's 23-50 %
> copy-wait figure stays a single-instrument result. Read 2's extra **59.1 s** is the CUDA0 expert block alone
> (**+58.1 s**, 98 % of the wall delta, with router and attention envelopes shrinking); read 2 is already
> slower in its first chunk (+11.3 s of expert time), consistent with it starting at 71 MiB free VRAM rather than
> with anything accumulating during the read.

## 6. What this cross-check does not say

- It does not re-derive `gemm down` 63.1 %/71.5 %. The spans have no field inside the expert block; the internal
  split is quoted from window 13 and is labelled there.
- It does not contradict or confirm window 13's `wait copy` 2.7 % (CUDA0) or 22.8-27.9 % (CUDA1 per chunk):
  `wait copy` is a device-side stall (`kPfWaitCopy`), `wait_us` is the helper RPC. They are different waits with
  the same word in them.
- `attn_us` and `barrier_us` are one host-clock envelope each; their split moves with where the stream sync lands
  (0.83 % vs 0.03 % attn for the same card in the two reads). No attention or barrier share from this note should
  be compared with a W13 row.
- One boot, two reads, instrumented; the unpinned window-to-window spread on read 1 for this sha is 220.9-320.3
  tok/s (W13:97). The shares above are within-read ratios and are not affected by that spread; the tok/s
  numbers are not a performance claim.
