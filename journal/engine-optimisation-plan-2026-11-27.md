# The engine optimisation plan — 2026-11-27

**Status:** consolidation of three research lanes into one ranked plan. **Nothing here is implemented.**
No build, no boot, no GPU work, no signal to a running process. Prod on `:8009` was not touched. The plan's
own writes are this file and nothing else.

**Scope.** Engine code only — `src/`, `include/`, `serve/` as noted per card. No model, pack, quant or
model-parameter change is proposed anywhere: every card either changes how existing bytes are scheduled,
launched, copied or accounted for, or changes an engine buffer's lifetime. Launch knobs are marked
**[config]** and are not code. Items that are server policy, or that change what the model is asked to do,
are named in §2 and not funded.

**Basis.** The measured attribution in `journal/optimisation-report-2026-11-25.md` §10 (window 13, two cold
58k reads, `STRATA_PREFILL_TIMING=1`, engine `20b86c87`) plus §10.5–§10.8, and the three lane notes:

| lane | note | cards used |
|---|---|---|
| A — prefill, from the engine log | `bench/fault-va/out/optimisation-research-prefill.md` | C1–C8 |
| B — decode, TG, short prefill, TTFT | `bench/fault-va/out/optimisation-research-decode.md` | D1–D7 |
| C — external technique survey | `bench/fault-va/out/optimisation-research-external.md` | §1.1–§4.1, the ceiling in §5 |

**Code sites.** Every `path:line` in this plan is from the deployed engine tree
`/mnt/srcds/Strata-wt-helper-ipc` at **`5f0ddfcd30`** (the tree `build-906/strata` was built from). Each
cited site was re-read at that commit for this note; the check is recorded in §5. Paths are relative to that
tree unless they start with `journal/`, `bench/` or `serve/`.

**Where the lanes disagree**, the card says so and picks. The convention: a claim that a log measures beats a
claim that a source suggests; a claim that two products are gridded by the same input beats a cost model that
says one of them must grow.

---

## 0. Three things this plan does **not** build on — they are falsified or mis-specified

These are carried forward explicitly because §10.4 and §10.8 named them, and because two other documents still
recommend them. None of them is funded below.

### 0.1 Falsified: "`max_rows` padding causes the down product's growth"

§10.4's mechanism was *the MMQ down product is gridded by `max_rows`, so every expert in a group pays for the
group's widest expert — super-linear in routing skew*. The skew part is real; **the growth is not caused by the
padding**, and the lane-A derivation settles it from the same log:

| CUDA1, equal 16,384-token chunks | chunk 1 | chunk 2 | chunk 3 |
|---|---:|---:|---:|
| gemm **gate/up** (ms) | 4,178 | 3,977 | 3,991 |
| gemm **down** (ms) | 14,930 | 21,597 | 29,398 |
| down cost per MAC vs gate/up | 7.1× | 10.9× | 14.7× |

Both products are launched from the **same** loop, with the **same** `max_rows` and the **same** 16-expert
groups: `MMQ_GROUP = 16` (`src/prefill/prefill.cpp:1564`), `maxr = max(cnt[order[i]])` computed once at
`prefill.cpp:6415-6416` and assigned to both products at `:6441-6443` (gate/up) and `:6457-6459` (down).
**Padding would raise both products equally.** Gate/up is flat across the three chunks to within 5 %; down
grows 2.0×. So padding cannot be the growth term, whatever else it costs. The candidate causes left are the
down product's own shape — K=640 is 4× shorter than gate/up's K=2560 and it has 20 N-tiles against 10; its
weight type is probably not IQ3_XXS, since 640 is not a multiple of a 256-value block; its FP32 destination has
`ld_dst = N = 2560` — all **UNCONFIRMED**. The instrument that decides is P2a's print (§1, P2); until it
exists, the mechanism is unproven and the packing work (P2c) waits.

**What survives.** Padding waste as a *level* term (not a growth term) is real and is measurable: the waste per
product is `maxr·ngx − Σcnt`, and one hot expert at 6,500 rows currently bills 16 × 6,500 rows to its group.
P2c keeps that target; it loses the claim that packing fixes the *slope*.

### 0.2 Falsified for this shape: `STRATA_PREFILL_ROUTED_STREAM=1`

§10.8 target 4 and lane C §2.1 proposed it against CUDA1's copy stall. The switch drops streamed entries that no
token of the chunk routes to (`include/strata/prefill/routed_stream.hpp:1-20`, wired at
`prefill.cpp:4076-4084`). Its own header records the drop rate measured on an RTX 3090: **47 % at 1,045
tokens, 35 % at 2K, 15 % at 8,192**. A 16,384-token chunk routes essentially every expert: `1 − (1 − 10/512)^16384
≈ 1`. **The drop rate at prod's chunk size is ~0.** Its second effect is worse than neutral: it holds the
issuer to depth 16 copies behind the link (header, bullet 1), which *reduces* the 128-slot run-ahead the walk
already has (`prefill.cpp:4170-4200`). Do not boot it for this stall. Its only residual value is the 9,243-token
tail at a few percent, which is not worth a window.

### 0.3 Named, and never to be used as a justification: the PCIe ceiling

The consumer Radeon VII is **PCIe 3.0 x16** (the 4.0 part is the Radeon **Pro** VII). Peak is **15.75 GB/s**,
80–90 % achievable, and the engine's own planner already assumes `h2d_gbps = 12.0`
(`include/strata/program/prefill_plan.hpp:36`). So:

* 49 GB per chunk has a **physics floor of 4.1 s** at 12 GB/s (3.1 s at the link peak).
* We spend 41–62 s per chunk, with 11–13 s of it visible stall per CUDA1 chunk.
* Implied end-to-end throughput is **0.8–1.2 GB/s per chunk** (§10.4) and **~1.55 GB/s** inside the stall
  windows (lane A §0.2, from the byte model). The gap to the link is **3–10×**, and it lives in the host read
  path (page cache holds 41 % of the experts) plus the helper round trip.

**"PCIe is full" must never justify anything in this plan.** The link has headroom; the bytes are the problem,
and residency (P4) is the only term that changes them.

---

## 1. The ranked cards

Rank order is (share of measured time attacked × strength of evidence). Each card names the lane card it comes
from, the metric it moves, the mechanism with its measured share, the code site, the change, the arithmetic, the
risk, and the A/B with its instrument and acceptance.

`diag` = the 58k diagnostic harness (`bench/fault-va/diag_validate.sh`, 2 cold 58k reads per boot, seeds
1730/1731, every leg records `min_avail_mib` / `max_swap_used_mib`). `practical` = the 240k harness
(`bench/fault-va/tg_ab.sh`, `max_tokens 1024`, two judge lines per read by construction — §10.5).

| # | card | from | metric it moves | measured prize | code cost | gated by |
|---:|---|---|---|---|---|---|
| **P1** | the continuation re-reads its own reply | B:D1 | inter-turn TTFT, every thinking/answer seam | **11.7 s → ~5.2 s** alone (~12.6 % of a 51.5 s leg); **→ ~0.9 s** with P5's **[config]** (~21 %) | small: one ladder print + one anchor | nothing |
| **P2** | the down product's per-FLOP rate | A:C1 + C:§1.1 | prefill, 63.1 / 71.5 % of the critical stage | loop 183 → ~77 s *if* the rate gap is fixable (**upper bound**) | print, then a per-product switch, then packing | P2a's counters |
| **P3** | the bytes CUDA1 waits on | A:C2 + C:§2.2 | 22.8–27.9 % of each CUDA1 chunk, 49.6 % of its tail | ≥ half of the stall reduction, once the bytes fall | read-ahead extension + a counter | P4 |
| **P4** | the loan's per-token footprint | A:C3 (+C4, C8) + C:§2.3 | residency 14.8 % → up; 49 GB per chunk | −1.6 GB of loan and −6.5 % of the stream from `Dm` alone | one fold kernel, one buffer move | P2a's print (P4c) |
| **P5** | the short-shape crossover and the 8-slot walk | B:D3 **[config]** + B:D2 | inter-turn at 94–150 tokens | 7.0 s → ~4.5 s; ≥ 30 % off the 94-token read | **[config]** + one line | nothing |
| **P6** | observability and the small fixes | A:C5, B:D4, B:D5, A:C6, C:§4.1 | read-2 rate, TG attribution, fault coverage, 2.2 % host | read 2's 20 % penalty; the missing TG budget | one print, three edits, one drain | P6b for P6e |

### P1 — The continuation must stop re-reading the reply it just generated
*Sources: B:D1 (with D7's seam). Rank 1: 11.7 s of a 51.5 s leg, on **every** thinking/answer seam and every
turn after a park. The only card whose waste is pure re-work.*

| | |
|---|---|
| **moves** | inter-turn TTFT and TTFT at turn ≥ 2; the thinking/answer seam |
| **measured** | `prompt 239,923 tokens = 239,388 reused + 535 read in 11,706 ms (45.7 tok/s)` — the second judge line of the 240k practical leg (`bench/fault-va/out/tg-ab/boots/20261127-193112-*/logs/ptrguard-*.engine.log`, judge line 2) |
| **arithmetic** | the first request's prompt was 239,393 and generated 514 tokens; the continuation's prompt is 530 longer. Reuse stops **5 tokens before the first prompt's end** (239,388 = 239,393 − 5) and **excludes the 514 generated tokens** |
| **site** | `src/program/generate.cpp:19586-19600` (the resume ladder), `:20009-20016` (`parked.tokens` restore), `:23060` (the anchor rule), `:23533` (`live.swap(consumed)`), `:20382` (RESUME prints a count only); `serve/server.py:6745-6777` (the seam issues a second native request with `prompt + seg + extra`) |
| **change** | (1) a diagnostic: when `starts_with(live)` fails while a parked snapshot exists, print the first differing index and **which rung** supplied `resume`. (2) Persist the **post-reply** anchor (prompt + generated) with the turn checkpoint, or keep the live token list across a park, so a parked conversation resumes at the reply's end instead of at the turn's start |
| **effect** | the 535-token read becomes ~20 tokens, and **the prize is mostly the fixed charge, not the token count**. A batched read costs `5,043 + 10.38 × t` ms (P5's fit), which reproduces the measured leg at t = 535 (10.6 s against 11.7 s measured), so a ~20-token **batched** read still costs **~5.25 s: 11.7 → ~5.2 s, ~6.5 s saved (~12.6 % of the 51.5 s leg)**. Through the **verify windows** (43.7 ms/token) the same read costs **~0.9 s: 11.7 → ~0.9 s (~21 %)** — and that needs P5's `--short-read 160` as well. **Which path it takes is printed on the judge line itself** (`read N tokens (windows|batched)`): a 20-token read is inside the default `--short-read 64` gate (`generate.cpp:20401`), but the measured seam's read ran batched, so the plan does not assume the windows are taken |
| **risk** | a wrong anchor silently feeds the sampler a different history. Guards: `STRATA_STATE_HASH` (`generate.cpp:23656-23757`) must equal a control boot, `starts_with` stays byte-for-byte, and the "at most n − 1" rule (`:19467`) is not touched |
| **why it is first** | it needs no counter and no VRAM; the engine already keeps the anchor it needs (`:23060`, `:23533`) — it is saved where the next request cannot find it after a park |

**A/B.** `practical`, same 240k corpus, `max_tokens 1024`, `STRATA_TRACE=1`, 2 reps. Acceptance: the second
judge line reads `reused 239,903 + ~20 read` instead of `239,388 + 535`, the answer's token ids identical to
the control, `STATE_HASH` equal. **The read's time depends on the path that line reports**: `≤ 1 s` when it
says `(windows)` (run the `--short-read 160` leg too), otherwise **~5.3 s** for a batched read. A `≤ 0.5 s`
target is unattainable on either path and is withdrawn. Two judge lines per read are expected (the cap forces
two — §10.5); the check compares line 2 only.

### P2 — Price and fix the down product's per-FLOP rate
*Sources: A:C1 + C:§1.1, merged and gated. Rank 2: the largest measured term (63.1 / 71.5 % of the critical
stage and 91.9 % of its growth), but the mechanism is **unproven** — so this card is three steps in a fixed
order, and step 3 is not allowed before step 1 reports.*

**Metric and mechanism.** Down is **half** the gate/up's multiply-accumulates per routed token and **6.3×** its
time; its cost per FLOP is **12.6× / 18.2×** worse on CUDA0's two reads and **7.1 / 10.9 / 14.7×** on CUDA1's
three full chunks (lane A §0.1, from the E:96/E:144/E:83/E:88/E:93 group lines). The shapes are declared at
`prefill.cpp:6441-6443` (gate/up 1280 × N) and `:6457-6459` (down N × 640, with `max_rows`/`dst` on `:6459`); the launch is built in
`src/prefill/moe_mmq.cu:472-500` (`Context::run` fills `mmq_args` and dispatches `mul_mat_q_case<type>`).
One plan flag covers **both** products (`prefill.cpp:4918`, `mmq_plan().layer[l]`), so "use a different
kernel for the down" is not a decision the engine can make today.

**Step 1 — P2a, the counters (must land first; one boot, no behaviour change).**

* Site: the chunk line at `prefill.cpp:6924` (add `maxr`, `ngx`), `++stats_.experts_streamed` at `:4056`,
  a new `stats_.bytes_streamed += bytes` at the two copy sites (`:4046` and `:4050`) with the blob bytes
  already in hand at `:4189`, the helper's share
  (`src/core/remote_experts.cpp:951-952`, accumulated and never printed), and the per-product MMQ config + tile
  count printed once per role at plan time.
* Acceptance is a **falsification test, not a speed test**: if the down product's growth is padding, `sum(maxr)`
  must grow with its time. If `sum(maxr)` is flat while down rises (the shape the equal-chunk table in §0.1
  predicts), padding is not the cause and P2c is not the lever. Reproduce E:96's phase table within the window
  spread as the sanity check.
* Everything here sits behind `STRATA_PREFILL_TIMING`, never the default path: instrumentation is not free and
  not neutral between builds (§5 item 3: A loses 22.6 % to spans, B 14.9 %).

**Step 2 — P2b, the FP16-down A/B (the cheapest available test of "is it the kernel").**

* Sketch: an `MmqPlan::down_f16` bit and a branch at `prefill.cpp:6455` that skips quantize+run(dn) and calls
  the FP16 GEMM instead. The down's input `H` is already FP32 in `m.H`; the destination is the same `m.Dm`
  with the same `ld_dst`; the dequant ring is one 3.2 MB buffer per DQ slot. **No new VRAM, no pack change** —
  the stored weights are untouched; only the compute path for the down differs.
* Control that bounds everything: `STRATA_PREFILL_MMQ=0` puts the **whole** prompt on the FP16 path.
* On gfx906 there are no matrix cores (MFMA is CDNA; GCN5.1 has V_DOT2/V_DOT4), so the FP16 path is SIMT +
  `v_dot2_f32_f16` at ~2× FP32. The measured 647 GFLOP/s for the down is ~5 % of FP32 peak, so the headroom is
  real but its cause is not established — **UNCONFIRMED**.
* Acceptance: per-chunk `gemm down` ms from the group lines. A down product below **60 % of baseline** in a
  read is the go/no-go. Never accept or reject on aggregate tok/s: the uninstrumented read-1 spread on this sha
  is 220.9–320.3 tok/s (45 %, §10.7).

**Step 3 — P2c, group composition (only after step 1 says padding is a term).**

* The sort already exists (`src/prefill/mmq_resident_sort.hpp`, called at `prefill.cpp:5394-5405`) and is
  **refused on exactly this workload**: `mmq_resident_sort_eligible` returns false when
  `stream_all && !layer_stream_empty` (`mmq_resident_sort.hpp:46-48`) — and under the loan 86 % of the pairs
  are not resident. The consumer's streamed walk also depends on ID order (`release_to(e)`, `seq[k].e == e`,
  `prefill.cpp:6553-6570`), which is the real reason the gate exists.
* Sketch: build an `entry_of[e]` index where `seq` is built (`prefill.cpp:3964-4025`) so `order` may be
  permuted without moving ring entries; then the existing row-count sort, and — if the counters show a single
  hot expert — **width-bucketed groups plus singletons for the outliers** (`Product.n = 1` per hot expert; the
  down's weight pointer already addresses one expert's slot at `:6457`).
* Expected effect, stated as a band: removing the padding term entirely is the ceiling, and lane C's external
  analogue for scheduling-only changes with identical maths is 2.7–4.4×; **on this shape the honest bound is
  "the padding term", not the growth**. The growth is what P2b prices.

**Card arithmetic (the upper bound, not a promise).** At the gate/up's own per-MAC rate the down product costs
`18,397 / 2 ≈ 9.2 s` instead of 115.7 s, so CUDA0's 183.4 s read-1 loop becomes **~77 s (2.4×)**. That is an
upper bound **conditional on the rate gap being kernel-fixable**, which P2a/P2b must first establish.

**Risk.** P2b changes the down product's bits (FP16 in/out against int8 MMQ): opt-in, oracle-checked, same
`STRATA_PREFILL_DUMP_R` path the tree already has (`prefill.cpp:6995-7010`). P2c permutes order, so partial
groups change bits (the header's own comment: full groups are bit-stable, singletons are not) and singletons add
launches, measurable in "host grouping" (1,148 ms today). No VRAM change in either.

### P3 — Cut the bytes CUDA1 waits on
*Sources: A:C2 + C:§2.1–2.2, with a disagreement resolved below. Rank 3: 22.8–27.9 % of each full CUDA1 chunk
and 49.6 % of the tail, and the tail sets the read's end.*

**Metric.** CUDA1's copy wait is **11,102 / 12,677 / 12,649 ms** per full chunk and **13,045 ms** on the tail —
49.6 % of the tail's 26,296 ms GPU timeline (`§10.3`, E:83/88/93/99). Summed over the four chunk lines it is
**≈49.5 s**. It is on the wall, not hidden: the two halves are balanced (CUDA1's four chunk walls sum to
173.9 s against CUDA0's 182.3 s) and CUDA1 **finishes last** — the pipeline starts it after CUDA0's chunk 1
(25.2 s), so 25.2 + 173.9 = 199.1 s against a measured read of 230.4 s.

**Mechanism.** The stage is at the edge of I/O-bound: 23,223 pairs × ~2.1 MB ≈ 49 GB at the ~1.55 GB/s effective
rate is ~33 s of copy against ~40 s of compute, so the copies that do not overlap are the stall. It is a
**throughput** problem, not a depth one: the wait is already taken once per 16-expert group
(`prefill.cpp:6246`, `kPfWaitCopy`) rather than once per expert, and the issuer already runs a ring ahead
(`prefill.cpp:4170-4200`; `ring_slots(T) = 128` at this chunk, 162 MiB).

**Where the lanes disagree.** Lane C (§2.2) reads the same stall as a *resourcing* bug and prescribes giving the
consumer stage the whole ring plus an explicit second copy stream. Lane A's log says the ring is already 128
slots and the stall is ~49 GB at 1.55 GB/s. **Pick A's diagnosis** — the second copy stream only helps if the
copies are *issued later* than the group needs them, which is what P3's `bytes_streamed` counter will show. Keep
C's idea as the fallback if it does.

**Change.** In order:
1. **Fewer bytes.** That is P4; this card's arithmetic follows P4's byte cut one-for-one.
2. **Better source/ordering.** Extend the layer look-ahead warmer — `prefill.cpp:6176-6190`,
   `m.warmer->submit(l + 1, …)`, today used only by the non-stream-all walk — to the streamed walk, so the
   tail's 13 s stall becomes read-ahead. **UNCONFIRMED**: the warmer's gate, and whether a read-ahead window can
   hold a 30 GB chunk.
3. **A counter.** `bytes_streamed` (P2a) turns the 1.55 GB/s derivation into a measurement.

**Risk.** Read-ahead competes for page cache (41 % coverage) and with the other stage's reads on the same disk;
on this box it can evict pages another chunk needs. Every leg reports `min_avail_mib` / `max_swap_used_mib`.

**A/B.** `diag`, 2 cold 58k reads: baseline against the best P4 variant. Instrument: the per-chunk wait-copy
column plus `bytes_streamed`. Acceptance: wait copy falls by **at least the byte cut** and the wall by at least
half of the stall reduction.

### P4 — Shrink the loan's per-token footprint so more pairs stay resident
*Sources: A:C3 + C:§2.3, plus A:C4 and A:C8 as the dependent tail of the same card. Rank 4: the only lever that
reduces the 49 GB per chunk, and P3's arithmetic is priced off it.*

**Metric.** The prompt path borrows **4,029 of CUDA0's slots and 3,743 of CUDA1's 4,174** for its own buffers —
**7.45 GiB per card** (E:61/E:62). Only **1,353 of 9,125 pairs (14.8 %)** stay resident, so each chunk streams
**~23,223 pairs ≈ 49 GB** — about 3 MB of expert bytes per token.

| buffer (T = 16,384) | bytes | share of the 7.45 GiB loan | reducible |
|---|---:|---:|---|
| `m.Dm` (T·K·N fp32, `prefill.cpp:2154`) | 1.68 GB | ~21 % | **yes — P4a** |
| `m.Xs` + `m.Hh` (FP16, `:2151-2153`) | 1.05 GB | ~13 % | **conditionally — P4c** |
| `m.GU` (T·K·1280 fp32) | 0.84 GB | ~11 % | already group-sized (`STRATA_PF_GROUP_SCRATCH`) |
| `m.Xq` (q8_1 activations) | ~0.45 GB | ~6 % | no (gate/up reads every row) |
| `m.H` (T·K·640 fp32) | 0.42 GB | ~5 % | same as GU |
| `m.taps` (drafter planes, `:2104`) | 419 MB | ~5 % | **yes — P4b** |
| `m.ring` / stage slots (128) | 0.16–0.34 GB | 2–4 % | no |

**Site.** `Prefill::bytes_needed` (`prefill.cpp:2993` → `:3041`), `lend_slots`
(`generate.cpp:11088`), the cap `kAutoLendPct` (`:11138-11143`) and floor `g_lend_keep = 128` (`:296`),
the carve (`:24278-24294`), `relayout` (`prefill.cpp:2249`), the buffers (`:2151-2154`, `:2104`), the
combine (`:6772`), the down's destination (`:6459`), and the group cap `group_cap_rows` (`:1708-1716`).

**P4a — fold the combine into the group loop so `Dm` holds one group, not one chunk.** `Dm` is written per
group (`dn.dst = m.Dm + r0*N`, `:6459`) and read once at the end by `moe_combine` (`:6772`). Combining each
group's rows into a T × N accumulator as they are produced (one memory-bound kernel per group; 32 groups × 48
layers = 1,536 launches, order of ms against 115 s) shrinks `Dm` to `group_cap_rows`, the cap GU/H already
use. **−1.6 GB ≈ 760 slots a card ≈ 1,520 pairs ≈ −6.5 % of a chunk's streamed pairs.**

**P4b — move the tap planes out of the loan.** They exist only to feed the drafter after each chunk
(`prefill.cpp:7033-7037`, `on_taps`). Pinned host memory or per-half storage removes 419 MB, ~200 slots.

**P4c — check whether `Xs`/`Hh` are needed at all.** They are allocated when
`fp16_bufs(mp) = mp.fallback || pf_wmma()` (`:1680`), and `fallback` is set when a layer's weight type has
no MMQ tile (`:1637`). On a UD pack with Q8_0 down projections on some layers this is legitimate: **P2a's
per-layer print decides it.** If no layer falls back, 1.05 GB (~500 slots, ~11 % of the loan) is held for
nothing. Verify; do not assume.

**P4d — geometry and the planner, only after the loan shrinks.** With a fixed `--prefill 16384` the chunk is
`request_chunk` (`generate.cpp:11093-11107`) and `prefill_plan::choose` runs only under `--prefill auto`
(`:24230-24258`). Two facts: evening the chunks out is **byte-neutral and tail-worse** (4 × 14,600 against
3 × 16,384 + 9,243 is 89,484 against 89,483 streamed pairs, while the exposed last chunk grows from 27.1 s to
~50 s — predicted +15 s), and the planner is missing two terms this window measures — no pipeline term (the wall
is fill + max(ΣCUDA0, ΣCUDA1), so a bigger last chunk is priced free) and no growth term (the per-chunk
critical loop rises 2.47× at equal size, `prefill_plan.hpp:82-99` with a constant `compute_tok_s`, `:38`).
Lane C's three defects are the same list: the stream term is additive with compute and false on CUDA1, the
compute term is constant, and `h2d_gbps` is one number for a path that delivers 0.8–1.2 GB/s. The planner is
pure and CPU-testable (`tests/program/prefill_plan_test.cpp`), so it is free to change — but it can only
recommend a bigger chunk once P4a/c have moved the VRAM line.

**P4e — the refill this card grows.** Recovering slots raises residency and grows the end-of-read refill by the
same ~1,500–2,000 slots (7,772 slots / 16.3 GB today, 1.7–11 s depending on source). `STRATA_REFILL_OVERLAP=1`
is refused on this box by its own gate (`stages.empty() && !peer.valid() && pf_parts.size() == 1`,
`generate.cpp:21842-21845` — exactly what a 2-GPU split is not). Extend that gate to a layer split with one
`refill_complete` per stage (each stage's `host_res` and cache are already independent, `:20636-20647`) and
time the refill in the trace. Acceptance: client TTFT down ≥ 1 s with the decode hit rate within 2 points.

**Why this is a pure win, not a trade.** `Xq`, `GU`, `H` and `Dm` are indexed by the chunk's whole T × K row
space, and every layer writes them in place — the bytes were never needed simultaneously across the chunk. So
only a **group**-lifetime buffer can be ringed, which is what P4a does for `Dm` and what
`STRATA_PF_GROUP_SCRATCH` already does for GU/H. Recovering them removes bytes streamed *and* adds no copy.

**Risk.** P4a changes fp32 accumulation order (opt-in, oracle-check with `STRATA_PREFILL_DUMP_R`,
`prefill.cpp:6995-7010`). P4c changes `bytes_needed`, and with it the auto chunk and the loan — i.e. the
prompt path's bits — so gate it behind its own switch for the first window.

**A/B.** `diag`, 2 cold 58k reads at `--prefill 16384`: (a) baseline, (b) P4c alone if P2a's print justifies
it, then (c) P4a on top. Instrument: the "prompt path borrows N cache slots" boot line
(`generate.cpp:24278-24294`), per-chunk wait copy, `bytes_streamed`. Acceptance: the borrow count falls by the
predicted slots, CUDA1's wait copy falls proportionally, the wall by at least half of that.

### P5 — Short prefill: the crossover, and the sub-floor walk
*Sources: B:D3 **[config]** + B:D2. Rank 5: two different fixed charges, named apart — A's absolute
short-prefill fit is **5,043 ms** per run (`5,043 + 10.38 × t`), and A's fixed-charge **delta** against B is
**3,294 ms** (5,043 against 1,749), which is what closes the 4.36 s turn-1 TTFT gap. The 99 % is the delta's
share of the *A−B* gap at 94 tokens, not of A's own 6,019 ms read (84 %).*

**Metric.** A's batched read fits `5,043 + 10.38 × tokens` ms; the verify-window path costs 43.7 ms/token with
no fixed charge (22.9 tok/s). They cross at **t ≈ 151 tokens** (`5,043 / (43.7 − 10.38)`). A 94-token
tool-result continuation is read batched today because `--short-read` defaults to **64**
(`generate.cpp:1115` default, parsed at `:4190`; the gate is `windows_ok`: `if (no_short || b - a > req_short_read) return false`,
`:20393-20401`), so it pays 6,162 ms where the window path would pay ~4.1 s.

**Mechanism of the charge.** A 94-token chunk routes ~84 % of a 512-expert layer's set; across 48 layers that is
~20,600 pairs ≈ 43 GB, and 43 GB in 5.0 s is **8.6 GB/s of aggregate copy** — the highest rate anything in this
record achieves, which is why the charge saturates near 100 tokens and cannot be amortised by reading more. Its pipeline depth is fixed at **8 blobs**:
`constexpr int STAGE = 8` (`prefill.cpp:223`), and `ring_slots(T)` returns `STAGE` for any chunk below
`stream_all_min()` **even when the operator sets a deeper ring** — `prefill.cpp:446-449` computes
`big = ring_cap(...)` from `STRATA_PREFILL_RING` and then discards it for small chunks. The same walk at
≥ 1,024 tokens runs 384–1,024 slots (`:442-449`). **The experiment that would price the ring at the short shape
cannot be run today.**

**Change.**
1. **[config]** `--short-read 160`. Keep the default 64 until bit-exactness is settled.
2. **One line** at `prefill.cpp:446-449`: after the existing `if (v && r == STAGE) return STAGE;` opt-in,
   return `big` when the ring was set explicitly, before the `T >= stream_all_min()` test. Plus
   `--prefill-ring N` wired to the same value so a boot's identity carries it (today only the env does).
3. The deeper ring buys ~50 ms of latency hiding at 8.6 GB/s and costs 540 MB of cache (8 → 256 slots is 17 MB →
   540 MB) — that is exactly what the A/B separates.

**Effect.** The 94-token step **7.0 s → ~4.5 s** with the [config] change. The ring fix targets **≥ 30 % off
the 94-token read** (6,162 → ≤ 4,300 ms) with the 2,052-token read unchanged (it is not sub-floor, so it is the
control).

**Risk.** The two paths are not numerically identical: below ~1,000 tokens "a smaller chunk takes other kernels"
and the output changed on Q2_0 (`prefill.cpp:262`), and `windows_ok` already refuses picture rows. This is an
output-affecting opt-in, not a free change. The deeper ring borrows from the expert cache and can make *decode*
slower.

**A/B.** One boot, `STRATA_TRACE=1`, three shapes (94 / 2,052 / 58k cold), `STRATA_PREFILL_RING` = 8 / 64 /
256. Instrument: the `read N tokens (batched|windows) in X ms` trace line (`generate.cpp:21790`). Acceptance:
the 94-token read ≥ 30 % lower, 2,052 unchanged, `STATE_HASH` identical. For `--short-read 160`: the 94-token
step ≤ 4.5 s and the answer text identical, or the card stays opt-in.

### P6 — Observability and the small fixes
*Sources: A:C5, B:D4, B:D5, A:C6, C:§4.1 (gated). Rank 6: individually small, but one of them (D4) is the
missing attribution for the second-largest metric in the report, and one (C5) is a 20 % per-token penalty on
every second read.*

| item | metric / evidence | site | change | acceptance |
|---|---|---|---|---|
| **P6a — the 71 MiB start of read 2** (A:C5) | read 2 began at **71 MiB free** against read 1's 284 MiB and was **20 % slower per token** (+59.1 s, **98.4 %** of it in CUDA0's expert block, and slower in its *first* chunk, +11.3 s) | `src/core/verify.cpp:2778-2790` (the free-VRAM print in `Verifier::capture`), `:1325` (the device-buffer line), `generate.cpp:9180-9188` (the cache is sized before the lazy captures) | **[config] first**: `--vram-reserve-mib 704` and `--vram-reserve-later-mib 600` (the engine's own advice). Then: capture every declared window size at boot, before the cache is sized — the log shows **five** sizes (4/1/5/3/2 tokens), ~70.2 MiB each (~351 MiB in all), and the primary card's free VRAM walks **284 → 71 MiB** across them (~213 MiB) | read 2's free VRAM ≥ 512 MiB and the read-2/read-1 per-token ratio within 5 % of 1.0 (today 0.80). Risk: doing that at boot costs ~100 slots at the primary card's observed 213 MiB (~166 at all 351 MiB), in *both* reads, so compare the ratio and report both borrow counts. **UNCONFIRMED**: that low free VRAM is the cause; the alternative is that read 1's refill is still in flight, which the same window can time |
| **P6b — the decode budget has never been measured on this box** (B:D4) | TG **22.9 tok/s = 43.7 ms/token** at 58k; drafts accepted 70.6 % there and 97.3 % after a cold 240k read, yet **40–44 ms/token across a 2× change in acceptance** — the verifier's marginal cost is not the whole story. The only recorded decomposition is another box: `57.0 ms = verify 53.8 (GPU-reach wait 12.0 + per-layer host 40.6) + draft 3.2 + commit 0.03`. **0 of the last 12 boots carried the knob** | `generate.cpp:21976-21988` (`STRATA_DECODE_TIMING`), `:23981-23993` (hit rate / PCIe rows), `:24165-24173` (the helper's own split) | none — set the knob | the line closes to 100 % and names the per-layer host share. Then, and only then, pick a lever: the pool's hit-admit fill, the helper's one-outstanding join (6.3 rows per request — tiny frames, many round trips), and the idle second channel (`remote_experts.cpp:485-513` carries the prompt tier only) |
| **P6c — the decode hit-admit fill still copies out of the pool** (B:D5) | the one decode fill copying **directly from a `PoolLease`** is the hit split's admission — the exact source class the gfx906 fault came from | `src/core/expert_source.cpp:5592-5606` → `ExpertCache::fill_slot` (`src/core/expert_cache.cpp:909-930`), against the refill path's pinned ring (`:584-660`, `:964-1005`) | add a `void* stream` to `fill_slot_queued` and call it at `expert_source.cpp:5599` with `cs`; keep `note_async_read` (`:5606`) | ~**0 tok/s by construction** (0 admissions observed): value is fault coverage. Acceptance: `cache_admitted > 0` with a deliberately small cache, 0 faults, hit-window time unchanged |
| **P6d — the per-chunk drain** (A:C6) | "after each chunk" is **1,440 / 1,424 / 1,422 / 789 ms** — **~5.1 s per read, ~2.2 %** — and it is preceded by `cudaStreamSynchronize(m.cs)` | `prefill.cpp:7038-7048` (the drain at `:7040`, `on_chunk` at `:7046`), `generate.cpp:15808-15834` (the drafter's K/V pass) | drop the unconditional drain: the drafter's kernels are queued on the same `m.cs`, so only the checkpoint path (which reads device state) needs the sync; optionally move `on_chunk` onto the existing hand-off worker (`prefill.cpp:6977-6990`) and join before the read returns | "host after" < 200 ms and chunk walls down ≥ 1 s each, with `drafts accepted` unchanged (the drafter must still be exact). Risk: ordering — a drain removed in the wrong place lets a later write clobber rows the drafter reads; needs review, not just a measurement |
| **P6e — the one decode lever, only after P6b** (C:§4.1) | the miss path is 3–7 % of routed experts plus the verify batch's serialisation; external 2.2–4.3× is over an *on-demand* baseline we already beat with a 96 % hit-rate cache | `expert_source.cpp:5265-5285` (`RemoteExperts::begin` issued from the pool half), `:5495-5515` (`finish` blocks before the combine) | coalesce draft-token expert requests by unique expert id, process the resident subset first, issue migrations only for experts that survive the accept mask — all scheduling, no new kernel | low-double-digit % on 22.9 tok/s at best; **UNCONFIRMED for a 512-expert/layer, 96 %-hit shape**. Fund only if P6b's host share is material |

---

## 2. Not funded, and why

| candidate | why not, from this evidence |
|---|---|
| **D6 — the int8 fused short-prefill kernels** | **unreachable on the deployed tuple**: `fused_l`/`fused_nat` require `no_peer = !peer_portable()` (`prefill.cpp:4932-4936`), and this box runs `--layer-split 30` with the peer ring, plus the pack's layers are Hadamard-folded and take MMQ instead (`:4924-4928`). The boot line `:4982` would not appear, so a boot proves nothing. The prize is 2–7 % at shapes production does not use (240k reads at 324 tok/s) for a multi-day change. If ever funded, the pass criterion is first that the boot line changes |
| **Split-K** | N/A on this shape. The prefill down product is not skinny (K = 640 with ~64 rows/expert), and `whole_tiles()` warns that stream-K splits the few-tile launches — the bits change for nothing. Lane C's 18–20 % is a decode/skinny result |
| **Column-major / L2-aware tile ordering** (C:§1.3) | the idea transfers but the ordering lives inside the vendored llama.cpp MMQ launch, so it is an upstream-kernel change, not an engine change. Rank last; not in this plan |
| **The `max_rows`-padding growth hypothesis** | §0.1 — falsified by two products sharing one `max_rows` and diverging. Padding survives only as a level term (P2c, gated on P2a) |
| **`STRATA_PREFILL_ROUTED_STREAM=1`** | §0.2 — drop rate → 0 at 16,384 tokens, and its depth cap reduces run-ahead |
| **A bigger device cache** | 284 / 71 MiB free (§10.4, E:125). The free-VRAM problem is P6a, not cache size |
| **`STRATA_IO_PREFETCH=1`** | the engine's own rule: it pays from 55 % page-cache coverage; this box is at 41 % (E:29) |
| **`STRATA_SWAPIN_DEPTH` beyond 64** | already 64 with a 128-slot ring (E:63), and the stall is at the consumer, not in the pool |
| **Evening the chunks out for speed** (`STRATA_PREFILL_EQUAL=1`) | byte-neutral (89,484 against 89,483 pairs) and grows the exposed tail from 27.1 s to ~50 s (P4d) |
| **PLE / chunk setup / host sync / host grouping** | measured: PLE 424 ms (0.2 %), chunk setup 24 ms, host sync 0 ms, host grouping 1,148 ms (0.6 %) — E:96/E:97. Nothing here |
| **Attention (qsa attn 6.1 %, gdn 3.2 %)** | flat across chunks (2,317 / 2,444 / 2,452 ms) and not the growth |
| **The router "barrier"** | CUDA0's GPU timeline is 183,405 of a 183,563 ms wall: the barrier is host time while the GPU is busy, not idle GPU time |
| **A bigger chunk as the first move** | it needs ~8.9 GiB of loan per card today against 7.45 available; it becomes available only after P4 |
| **D7 — the thinking-cap budget** | server policy, not engine, and it changes what the model is asked to do (output-affecting). Its latency half is P1; the cap itself is out of this plan's scope |

---

## 3. Sequencing

### 3.1 What is independent

| card | depends on | can run in parallel with |
|---|---|---|
| P1 | nothing | P2a, P5, P6a, P6b |
| P2a (counters) | nothing — it is the first boot | P1 |
| P2b (FP16 down) | P2a landed (to interpret), not its verdict | P3's baseline leg, P5 |
| P2c (packing) | **P2a's verdict** that padding is a term | P4 |
| P3 | **P4** (its byte cut is P4's) | P2b |
| P4a / P4b | nothing | P1, P2b, P5 |
| P4c | **P2a's per-layer print** | — |
| P4d (planner/geometry) | P4a and P4c (VRAM line must move first) | P6 |
| P4e (refill overlap) | P4a (it grows the refill) | P6 |
| P5 | nothing | P1, P2b |
| P6a **[config]** | nothing | P1, P5 |
| P6b | nothing — and it gates P6e | P1 |
| P6c, P6d | nothing | P6b |

### 3.2 Window order

Each window is one boot unless stated, on the staged engine, with its own `ENGINE-PIN` record. Prod stays up;
every window here is a boot on the trial port, not on `:8009`.

| # | window | cards | instrument | acceptance |
|---:|---|---|---|---|
| **W1** | counters and configuration print | P2a, plus P6b's knob on the same boot | `diag`, 2 cold 58k reads, `STRATA_PREFILL_TIMING=1` + `STRATA_DECODE_TIMING=1`; one `practical` 240k leg with `STRATA_TRACE=1` | E:96's phase table reproduced within the window spread; `maxr`/`ngx`/`bytes_streamed` printed per chunk; the decode budget line closes to 100 %; the refill timed |
| **W2** | the continuation anchor | P1, then P1 + P5's [config] | `practical`, 240k, `max_tokens 1024`, `TRACE`, 2 reps + control; a `--short-read 160` leg | judge line 2 reads `reused 239,903 + ~20` and takes **≤ 1 s with `--short-read 160`**, else **~5.3 s** (batched); answer ids and `STATE_HASH` equal to control |
| **W3** | VRAM reserve, then boot-time capture | P6a | `diag`, 2 cold 58k reads, same seeds; **[config]** first, code second | read-2 free ≥ 512 MiB, read-2/read-1 per-token ratio within 5 % of 1.0; borrow counts reported |
| **W4** | the FP16 down | P2b | `diag`, 4 cold 58k reads (seeds 1730/1731 ×2): baseline, `STRATA_PREFILL_MMQ=0`, per-product switch, best | per-chunk `gemm down` below 60 % of baseline = go/no-go; the phase table and `maxr` series beside it |
| **W5** | group composition | P2c (only if W1 says padding is a term) | `diag`, 58k, `STRATA_MMQ_GROUP_SORT=1` vs off, plus the `entry_of` change | down time and `sum(maxr)` move together; ≤ 1.4× claimed only if the counters support it |
| **W6** | the loan | P4c, then P4a, then P4e | `diag`, 2–3 cold 58k reads, independently switchable | borrow count falls by the predicted slots; CUDA1 wait copy falls proportionally; wall by ≥ half |
| **W7** | the bytes and the geometry | P3, then P4d | `diag`, 2 reads (baseline vs best P4 variant); then 3 reads for `--prefill auto:16384` **[config]** | wait copy down by ≥ the byte cut; predicted-vs-actual seconds within 10 % |
| **W8** | short prefill | P5 | `STRATA_TRACE=1`, 94 / 2,052 / 58k, ring 8 / 64 / 256; then `--short-read 160` | 94-token read ≥ 30 % lower; 2,052 unchanged; `STATE_HASH` identical; answer text identical |
| **W9** | the small fixes | P6c, P6d, then P6e if P6b's host share is material | `diag` with a small cache (P6c), 2 reads with `STRATA_PREFILL_TIMING` (P6d) | admitted > 0 and 0 faults; host-after < 200 ms; drafts accepted unchanged |

Every window: 2–4 cold reads in one boot, seeds recorded, `min_avail_mib` / `max_swap_used_mib` per leg, and
the per-chunk phase line — **never the aggregate tok/s alone** (§10.7: the uninstrumented read-1 spread on this
sha is 220.9–320.3 tok/s).

---

## 4. What this plan does not promise

1. **No speedup beyond the arithmetic.** The 183.4 → 77 s figure is an **upper bound** conditional on the
   down product's rate gap being kernel-fixable. P2a's counters must first show the mechanism; if `sum(maxr)`
   grows with the time, the cause is padding and P2c is the lever; if it does not, the cause is the shape or the
   weight type and P2b is. Until then, "the down product is the problem" is a measurement and "here is why" is
   not.
2. **The champion gap stays unattributed.** 239,663 tokens at **347.0 tok/s**
   (`journal/pool-admission-fix-2026-11-21.md`) against the practical legs' **324.1 / 325.5** is not explained;
   clocks, helper build and box state are the standing candidates and **no artefact records sclk/mclk** (§10.7).
   Nothing here closes it.
3. **Window 14's short-shape regime remains unmeasured.** No instrumented read below one 16,384-token chunk
   exists; the loan, the pipeline and stream-all change shape there (§10.7). P5 measures the ~100–2,050-token
   inter-turn shape, not an instrumented one-chunk prefill.
4. **Decode has no on-box attribution yet.** Every per-layer host share quoted for TG is from another box
   (2026-10-20). P6b is the measurement, not a result; P6e is explicitly gated on it.
5. **Shares are single-instrument in places.** CUDA1's copy-wait is window 13 only — window 16's spans cannot
   split copy-wait from GEMM on the non-claiming half (§10.6). The helper's byte share needs P2a's counter.
6. **Instrumentation changes the numbers.** Window 13 ran at 253.5 / 201.9 tok/s with the timing on; the knob's
   overhead is inside the window-to-window spread and is not resolvable from this data (§10.7). An in-boot A/B
   (2 with, 2 without) is the only clean test, and it is not in this plan's windows.
7. **Nothing here is a claim about the arm question.** The 144k arm delta is inside A's own spread (W5,
   −1.91 % against 2.07 %) and no card in this plan reopens it.
8. **No card promises bit-exactness.** P2b, P2c, P4a, P4c and P5's [config] all change bits or outputs on some
   path; each is an opt-in with its own gate, and the default path stays byte-identical to the last release.

---

## 5. Citation check (paths and lines re-read at `5f0ddfcd30`)

Every line below was read in `/mnt/srcds/Strata-wt-helper-ipc` at `5f0ddfcd30` while writing this note.
One lane citation is corrected: `mmq_resident_sort.hpp` lives at `src/prefill/`, not
`include/strata/prefill/`, and its gate is at **`:46-48`**.

| path:line | anchor read there |
|---|---|
| `src/prefill/prefill.cpp:1564` | `constexpr int MMQ_GROUP = 16;` |
| `src/prefill/prefill.cpp:6415-6416` | `maxr = std::max(maxr, m.cnt[order[i]])` over the group |
| `src/prefill/prefill.cpp:6441-6443` | `gu.w_rows = 1280; gu.w_cols = N; gu.max_rows = maxr; gu.dst = m.GU` |
| `src/prefill/prefill.cpp:6455-6459` | `quantize(m.H …)` at `:6455`; `dn.w_rows = N; dn.w_cols = 640` at `:6457`; `dn.max_rows = maxr; dn.dst = m.Dm + r0 * N` at `:6459` |
| `src/prefill/prefill.cpp:6772` | `moe_combine(m.Dm, m.slot_dev, …)` |
| `src/prefill/prefill.cpp:6246` | `pt.mark(kPfWaitCopy, cs); wait_copied(gg_ents[…], …)` (the group's single wait) |
| `src/prefill/prefill.cpp:6551-6570` | the streamed walk: `release_to(e)`, `seq[k].e == e` |
| `src/prefill/prefill.cpp:4170-4200` | the issuer's ring run-ahead and `cudaEventRecord(m.copied[…], m.copy)` |
| `src/prefill/prefill.cpp:4074-4086` | `STRATA_PREFILL_ROUTED_STREAM` wiring (`rs_depth`, `rs_on`) |
| `src/prefill/prefill.cpp:6174-6192` | `m.warmer->submit(l, …)` and `submit(l + 1, …)` |
| `src/prefill/prefill.cpp:6924` | the per-chunk timing line (`chunk %lld tokens %lld wall %.0f ms`) |
| `src/prefill/prefill.cpp:7038-7048` | `cudaStreamSynchronize(m.cs)` at `:7040`, `on_chunk` at `:7046` ("Do not drain the successor here" follows at `:7052`) |
| `src/prefill/prefill.cpp:6977-6990` | the hand-off worker (`hand_worker->submit`) |
| `src/prefill/prefill.cpp:7111` | the read-summary timing line |
| `src/prefill/prefill.cpp:2151-2154` | `m.Xs`, `m.Hh`, `m.GU`, `m.Dm` allocations |
| `src/prefill/prefill.cpp:2104` | `m.taps` (drafter planes) |
| `src/prefill/prefill.cpp:1708-1716` | `group_cap_rows` |
| `src/prefill/prefill.cpp:1680` | `fp16_bufs(mp) { return mp.fallback \|\| pf_wmma(); }` |
| `src/prefill/prefill.cpp:223` | `constexpr int STAGE = 8;` |
| `src/prefill/prefill.cpp:442-449` | `ring_slots`: `big = …` then `return T >= stream_all_min() ? big : STAGE` |
| `src/prefill/prefill.cpp:2993`, `:3041` | `bytes_needed` / `bytes_needed_impl` |
| `src/prefill/prefill.cpp:4916-4918` | `use_mmq = mmq_plan().any && mmq_plan().layer[l]` (one flag, both products) |
| `src/prefill/prefill.cpp:5394-5405` | the group-sort request and eligibility call |
| `src/prefill/prefill.cpp:4932-4936` | `no_peer = !peer_portable()`; `fused_nat`; `fused_l` |
| `src/prefill/moe_mmq.cu:472-500` | `Context::run` builds `mmq_args` (`p.max_rows, p.max_rows`) and dispatches |
| `src/prefill/mmq_resident_sort.hpp:46-48` | `if (stream_all && !layer_stream_empty) return false;` then the resident loop |
| `include/strata/prefill/routed_stream.hpp:1-20` | the switch's own 47 % / 35 % / 15 % drop-rate record and the depth cap |
| `include/strata/program/prefill_plan.hpp:36`, `:38`, `:82-99` | `h2d_gbps = 12.0`, `compute_tok_s = 1200`, `price()` |
| `src/program/generate.cpp:19586-19600` | the resume ladder (`live_ok && starts_with(live, …)`, then `for (const ConvCheckpoint& c : checks)`) |
| `src/program/generate.cpp:20009-20016` | the `parked.tokens` restore (`resume = parked.tokens`) |
| `src/program/generate.cpp:23060`, `:23533` | "the last emitted token remains the next request's unconsumed anchor"; `live.swap(consumed)` |
| `src/program/generate.cpp:23656-23757` | `STRATA_STATE_HASH` fingerprint block |
| `src/program/generate.cpp:20390-20401` | `req_short_read` and `windows_ok` |
| `src/program/generate.cpp:1115` | `int64_t short_read = 64;` (the default; the flag is parsed at `:4190`) |
| `src/program/generate.cpp:296` | `static int64_t g_lend_keep = 128;` |
| `src/program/generate.cpp:11088` | `lend_slots` → `Prefill::bytes_needed` |
| `src/program/generate.cpp:11138-11143` | `kAutoLendPct` 85/90 |
| `src/program/generate.cpp:24278-24294` | the carve (`first = slots() - k`, `lent.emplace_back`) and the borrow print |
| `src/program/generate.cpp:21842-21845` | `refill_deferred` gate (`stages.empty() && !peer.valid() && … pf_parts.size() == 1`) |
| `src/program/generate.cpp:20653-20660` | `refill_issue` / `refill start` |
| `src/program/generate.cpp:9180-9188` | `fit = (free_b - reserve) / nibble_max_slot_bytes()` |
| `src/program/generate.cpp:21976-21988` | `STRATA_DECODE_TIMING` and the `DecSnap` fields |
| `src/program/generate.cpp:23981-23993` | the decode hit-rate / PCIe line |
| `src/program/generate.cpp:15808-15834` | the per-chunk drafter K/V pass |
| `src/program/generate.cpp:11093-11107`, `:24230-24258` | `request_chunk`; the planner under `--prefill auto` |
| `src/core/verify.cpp:2778-2790`, `:1325` | `Verifier::capture` free-VRAM print; the device-buffer line |
| `src/core/expert_source.cpp:5592-5606` | `fill_slot(cand, b, cs, …)` from the pool, then `note_async_read` |
| `src/core/expert_source.cpp:5265-5285`, `:5495-5515` | the helper window-tier begin/finish |
| `src/core/expert_cache.cpp:909-930` | `fill_slot`: direct `cudaMemcpyAsync` from `host_blob` |
| `src/core/remote_experts.cpp:951-952` | `helper_blobs_` / `helper_bytes_` (accumulated, never printed) |
| `src/core/remote_experts.cpp:485-513` | the second channel's prompt-tier role |
| `serve/server.py:6745-6777` | `prompt = prompt + seg + extra; continue` (the second native request) |
| `serve/server.py:220-225`, `:6398-6415` | `ANSWER_RESERVE_MIN = 512`; `budget = max_new - min(max(512, max_new//4), max_new//2)` |
| `tests/program/prefill_plan_test.cpp` | exists (128 lines) — the planner is CPU-testable |

**Not re-derived here, and still single-source:** the 1.55 GB/s effective copy rate (byte model × chunk walls,
lane A §0.2), the 647 GFLOP/s down figure (E:96 arithmetic), and every external percentage in lane C's §6.
