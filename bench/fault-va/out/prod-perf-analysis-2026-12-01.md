# Prod performance analysis: PP / TG / inter-turn — 2026-12-01

Analysis-only pass on the promoted tuple (engine 6e2b48f4, pin run/candidate-pin-20261201-upstream-ports,
config prod-config-champion-20261201-ports.json, launcher launch-prod-ud-iq3xxs-dflash-w4-q4_0-mixed.sh).
No boots, no legs, no :8009 touches. Evidence: [M] measured (cited line), [S] static analysis (code read).
Engine source cited from the promoted engine's tree /mnt/srcds/Strata-wt-helper-ipc (branch
fixer/upstream-ports-20261130 @ dcc35064f4); the main checkout's src/ is on the bench branch and does not
carry the pool-window code. Scope per operator: findings and levers argue from code and architecture, not
from the model's own behavior (thinking length, context size, prompt content are workload, not levers).

## 1. Verdict table

| Area | Verdict | Confidence |
|---|---|---|
| PP (cold prefill 576 tok/s) | Expert-blob supply path: ~405 GiB of per-chunk misses stream at 1.62 GiB/s aggregate through an 8-deep pread window; the rest of the chunk wall is uninstrumented. Disk-queue-depth + issue-rate bound, NOT PCIe- or compute-bound. | [M] anatomy, [S] attribution |
| TG (decode ~30 tok/s) | Host-serialized decode windows: ~100-184 ms/window of which GPU-reachable work is only ~21-24 ms; the per-layer host dispatch (jobs) and the draft pass dominate. VRAM bandwidth is nowhere near the limit. The one structural overlap lever (--pipeline-windows 2) is refused with the expert helper. | [M] decode timing, [S] structure |
| Inter-turn (55-150 s walls) | The re-read vs reuse decision points, not the model: the conversation cache parks at 16,384-token granularity with park-gain 4096 skipping sub-gain parks, so each turn re-reads the unparked tail at 122-273 tok/s (half the cold rate); snapshots >512 MiB park to disk only; each idle park releases 69-73 GiB of page cache so next-turn misses hit physical disk. | [M] park/restore + prompt lines, [S] path |

## 2. PP — where the 576 tok/s sits

Measured anatomy (cold dec144k row, G4/G5, bench/fault-va/out/upstream-ports-window-20261201/GATES.md) [M]:

| term | value |
|---|---|
| cold read | 143,865 tok in 249,546 ms = 576.5 tok/s; 9 chunks x 16,384 tok per strand, 2 strands (gpu=0/gpu=1) |
| per-chunk wall | ~27.7 s |
| per-chunk blob demand | gpu0 22.5-25.9 GiB + gpu1 11.0-15.7 GiB (elog "prefill timing" chunk lines, logs/engine-prod-champion-20261129.log) |
| per-chunk pool hit/miss | gpu0 12.8-14.3 / 9.8-14.1 GiB; gpu1 3.8-4.1 / 7.6-12.0 GiB |
| row totals | hit 267.3 GiB, miss 404.6 GiB -> miss stream 1.62 GiB/s aggregate over the 249.5 s |
| boot cold fill | 7,879 pairs = 14.86 GiB in 11.7 s = 1.27 GiB/s; cap = usable 31.98 - lent 14.89 - ring 1.90 - blob_max (0) GiB |
| streamed set | 13,427 of 24,576 pairs eligible (~25.7 GiB); 11,149 held by VRAM caches -> pin covers ~58% of the streamed set |
| pool read geometry | blob_max 2,662,400 B, io_window 2,666,496, preads_per_blob=1, read_window=8 (boot line) |

Code anchors:
- The miss path: one whole-blob pread per miss into a pool scratch (src/core/pool_expert_store.cpp:96-110, wt tree);
  STRATA_POOL_READ_WINDOW (default 1) = N in-flight miss reads, each with its own ring buffer, reads outside the
  store mutex, clamped 1..32 (pool_expert_store.cpp:117-136). Prod runs 8, carried from the 2026-11-29 promotion,
  never swept on the fixed path (CHAMPION.md open follow-up #1) [M].
- The chunk's expert demand is the whole stage table, cyclic per chunk, LRU ~0 hits on the unpinned remainder —
  the reason the cold fill pins (generate.cpp:17121-17235, wt tree; arm 3 = evictable pins; the cap reserves the
  prompt path's own loans) [S].
- The prompt is read through two overlapped strands on a 2-stage split (read_windows_pl, generate.cpp:20073-20158;
  gating at 20162) — the two VIIs already overlap on the window level [S].
- The pack-file stager runs STRATA_SWAPIN_DEPTH=64 (src/prefill/prefill.cpp:1975-1989; read_once.hpp:9 expects
  PP ~600-700 from 482-534 at 64) — already wide [M env].

Where the ceiling is NOT [S + paper]: the paper's prompt-path model (finding 11) is bound by per-expert kernel
launches and half-precision dequant, using ~7 of 26 GB/s PCIe — i.e. issue-rate bound, not link bound. On this
tuple the added stage is the disk/page-cache miss stream: 404.6 GiB at 1.62 GiB/s occupies ~65% of the cold wall
if served serially with the rest. 8-deep x 2.54 MiB preads at ~10-12 ms latency each yields ~2 GiB/s — consistent
with the measured 1.62 GiB/s, i.e. the window width and the drive's queue behavior plausibly set the rate [S].
The remaining ~13 s/chunk (staging H2D, GPU MMQ, host issue) is NOT decomposed by any current instrument: the
"prefill timing" line's MMQ/host counters print 0 in every chunk line [M]. Named as unknown U1.

## 3. TG — where the ~30 tok/s sits

The instrument (generate.cpp:23864-23890, wt tree; labels: GPU-reach wait = ver.ms_wait, per-layer host =
plan/actq/jobs/CPU, draft, swaps) [S]. Representative request lines [M, elog]:

| request | windows | avg T | tok/win | ms/win | GPU-reach | per-layer host [plan actq jobs CPU] | draft | swaps/win | VRAM hits/layer-win |
|---|---|---|---|---|---|---|---|---|---|
| A | 600 | 3.69 | 2.70 | 102.97 | 20.62 | 23.08 [2.69 0.13 19.54 9.70] | 17.23 | 11.8 | 31.53 |
| B | 507 | 3.62 | 2.56 | 100.47 | 20.51 | 21.85 [2.54 0.11 19.27 8.69] | 16.27 | 11.7 | 30.99 |
| C | 52 | 4.85 | 4.15 | 183.81 | 23.84 | 93.60 [3.64 0.21 79.03 17.37] | 23.54 | 23.7 | 38.09 |
| D | 37 | 4.32 | 2.78 | 154.11 | 22.39 | 71.59 [2.54 0.15 59.69 12.65] | 22.91 | 22.3 | 35.28 |

Decode verdict: a verify window of ~4 tokens costs 100-184 ms, of which only ~21-24 ms is GPU-reachable work;
the host thread's per-layer expert dispatch (jobs alone 19.5-79.0 ms — the row-job issuer whose time exceeds
the CPU compute it schedules, 9.7-17.4 ms) and the draft pass (12-33 ms) carry the rest, plus 10-24 adaptive
swaps/window on the same thread. The two stages take turns per window (no decode-window overlap on this tuple:
--pipeline-windows>=2 is REFUSED with the expert helper — generate.cpp:1481-1484 help text "not with --batch,
--pipeline-windows>=2, --peer-device"; docs/MULTI_GPU.md:190) [S]. GPU utilization is ~20-25% of the window
[S from the table]. Expert cache 86.0-96.9% hit; +8.6-16.5% of routed experts served by the 3080 helper over
the sockets; pcie-frac is 0 so the PCIe column reads 0.00 (the helper path is counted separately) [M].

Against the floor [S]: HBM2 on two VIIs would stream a window's ~35-40 VRAM-hit expert reads per layer in
single-digit ms; the measured 21-24 ms GPU-reach already includes hand-off syncs. The paper (findings 9, 10, 12)
says the decode path's costs are dispatch-shaped: DMA-overlapped misses +16% (IQ3_XXS 56->65 tok/s, other rig),
adaptive refill waits removed, and the long-context penalty is cache-shrink + acceptance, not bandwidth. On this
tuple ~30 tok/s is a host-dispatch ceiling, not a memory-bandwidth ceiling. Draft acceptance measured 0.55-0.68
(drafts accepted 541/797, 990/1710, 1244/2270) with --spec 5 --spec-min-p 0.5 [M].

## 4. Inter-turn — the request-path architecture

Engine prompt lines (same elog) [M]:

| prompt tokens | reused | fresh read | read wall | read rate | gen |
|---|---|---|---|---|---|
| 58,512 | 43,299 | 15,213 | 56,482 ms | 269.3 tok/s | 831 in 27.9 s (29.8) |
| 64,281 | 59,683 | 4,598 | 31,153 ms | 147.6 tok/s | 1,533 in 48.3 s |
| 87,420 | 76,067 | 11,353 | 46,851 ms | 242.3 tok/s | 103 in 5.7 s (18.1) |

- The reused prefix advances in 16,384-token steps (43,299 -> 59,683 -> 76,067) [M]: parks land at chunk
  boundaries, and every token after the last park is re-read next turn at 122-273 tok/s — about half the cold
  rate, because the short-suffix path rides the verify windows ("a window costs ~16 ms a token", the batched
  path costs ~300 ms fixed + ~180 ms refills; the crossover is decided per part at generate.cpp:20715-20745,
  wt tree; STRATA_CKPT_REREAD forces batched) [S].
- park-gain 4096 SKIPS parks that advanced <4,064 tokens past the published one (elog: "disk park skipped
  (park-gain: advanced 0 of 4096 ...)"), lengthening the re-read tail; the default 0 parks every turn
  (docs/DETAILS.md:731) [M/S].
- Snapshots over the 512 MiB RAM ceiling park to disk ONLY (elog: "parked to disk only (103310 tokens,
  snapshot 2234 MiB over the 512 MiB RAM ceiling)"; --conversation-cache-ram-mib 512) [M]; a ~103k-token disk
  park costs 2,735-3,015 ms at idle [M]; DETAILS.md:732 documents exactly this disk-only behavior [S].
- Every idle park releases the page cache (elog: "pages-released=100 (70967 MiB released)",
  --conversation-cache-evict-page-cache) [M] — so next-turn fresh-read misses serve from physical disk at
  ~1.5-1.6 GiB/s rather than page cache [S inference, unconfirmed split = U3].
- After restore the drafter remounts cold ("draft miss: no pair at this checkpoint; mounting target-only with
  a cold drafter ... the refill costs acceptance, not the read") [M] — the first windows after a turn boundary
  draft less.
- The engine serves one request at a time (serial serve loop; the server writes the request line to the
  engine's stdin under wlock, server.py:1478-1480, pinned tree run/port0218-server; RESUME relayed at
  server.py:1597/2672; the engine prints it at generate.cpp:20726) [S].
- Server-side per-request overhead (Python tokenization, template build, HTTP) is uninstrumented in this pass
  (U2); the walls decompose as read + gen to within ~2-3 s (103 tok in 55 s = 46.9 read + 5.7 gen) [M].

## 5. Ranked optimization proposals

Ranked by expected wall-clock impact on the serving workload (agent turns), not by area. Every leg: same-day
window, sha-guarded, one variable, port 8009, memory trail beside the number (max_rss, min_avail, max_swap,
per-card VRAM), per the box's measurement discipline.

| # | Change (code/config) | Expected gain + reasoning | Cost / risk | A/B leg |
|---|---|---|---|---|
| 1 | Park every turn: --conversation-cache-park-gain 4096 -> 0 (config key, no rebuild) | Cuts each turn's fresh re-read from the whole unparked tail (3.5-19k tok at 122-273 tok/s = 15-80 s [M]) to the new message. The park itself runs at idle (2.7-3.0 s per ~103k tok, disk) and does not sit on the request path [M]. Net save ~10-60 s per mid/large-context turn. | +1 disk park per turn (24 GiB disk tier, idle-save already on); a request arriving mid-park waits for the restore. Draft remount penalty unchanged. | G6-style agent soak (>=40 turns), park-gain 0 vs 4096, same day: judge mean turn wall, fresh-read tokens, tps, memory. |
| 2 | Sweep STRATA_POOL_READ_WINDOW 8 -> {16, 32} (env, no rebuild; clamp 1..32 pool_expert_store.cpp:123-136) | The miss stream is 404.6 GiB at 1.62 GiB/s = ~65% of the cold wall's bytes [M]; 8-deep x 2.54 MiB preads at 10-12 ms implies ~2 GiB/s — the width plausibly sets the rate [S]. If QD16/32 lifts the stream to 2.4-3.2 GiB/s, cold read gains ~10-20% (249.5 -> ~205-220 s). CHAMPION's own open follow-up #1. | Ring cost trivial (32 x 2.66 MiB = 85 MiB pool). Risk: the window-8 duplicate-read signature (+1.08%/+0.89% disk, G5) may grow with width; RAM/swap confound must be named. | Fresh-boot cold dec144k row per arm (a second cold row in place is impossible — the corpus enters the conversation cache; run_leg3.sh pattern with the candidate pin), n>=2 per arm, judge read tok/s + disk-miss GiB. |
| 3 | --conversation-cache-ram-mib 512 -> 2048 (or 4096) (config) | Keeps snapshots <=2-4 GiB resident in RAM: a 103k-token snapshot (2.2 GiB [M]) parks/stays in RAM instead of disk-only, so restores skip disk streaming; pairs with #1 (parks every turn without a disk write each time). Expected: seconds off every restore-bearing turn; bigger contexts benefit more. | +1.5-3.5 GiB host RAM outside the 36,864 MiB pool budget; min_avail measured 9.2-12.7 GiB [M] — watch swap. Conflicts with #7 for the same RAM. | Soak leg with the memory sampler armed; judge restore walls (elog "restored N tokens" lines), min_avail, max_swap. |
| 4 | STRATA_SPLIT_OVERLAP=1 (env, no rebuild; docs/MULTI_GPU.md:169-172) | Gives the per-window stage hand-off a ready flag: one stream sync + one graph launch per window off the critical path. The serial hand-off sits inside the 20-24 ms GPU-reach wait and the verify wall [M/S]. Expected: single-digit % decode; cheap to test. NOT blocked by the helper (exclusion list: pipeline-windows, batch, peer-device) [S]. | Unmeasured on this tuple; timeout guard STRATA_SPLIT_WAIT_MS 30 s default. | Thinking-on soak rows A/B same day: tok/s band + decode timing GPU-reach term. |
| 5 | Engine work: lift the --pipeline-windows>=2 x expert-helper exclusion (generate.cpp:1481-1484 + the pl decode path) | Measured on other 2-card rigs: +16-23% decode (MULTI_GPU.md:176-194, 320-336; INTEL_ARC 17-23%) — overlapping stage 0's window K+1 with stage 1's window K attacks the exact structure that serializes decode here. If it transfers: ~30 -> ~34-37 tok/s. | Real engine change on the fault-sensitive mixed path (XDMA history); costs 160 MiB expert cache per card + 2x first-card recurrent state; the helper's async row returns interacting with speculative windows is the design risk. Needs its own gate ladder. | Offline first: parity + fault legs on a trial pin; only then a decode soak. |
| 6 | Spec sweep: --spec 5 -> 4 and/or --spec-min-p 0.5 -> 0.6 (config) | Acceptance measured 0.55-0.68 [M]; the draft pass is 12-33 ms/window and each window carries ~21 ms GPU-reach + fixed host cost, so more accepted tokens per window = fewer windows per token. Expected low single digits. | Changes the draft policy (answer-shape risk is the model's, gated by the acceptance metric); trivial to run. | Soak A/B: acceptance ratio, tok/s, same prompts. |
| 7 | STRATA_RAM_BUDGET_MIB 36,864 -> 40,960 (tuple-A precedent, 38 GiB pool) | Raises the cold-fill cap: pins ~14.9 -> ~19 GiB of the ~25.7 GiB streamed set (+~2,100 pairs), cutting per-chunk misses ~18% -> est. +8-12% cold read. Tuple A served agent load at 40,960 [M CHAMPION]. | min_avail drops ~9-12 GiB -> ~5-8 GiB; this box has swap-pressure days (4.0 GiB swap carried [M]); the 240k regression history at budget deltas is a warning. Operator call; conflicts with #3. | Fresh-boot cold row + soak with the full memory trail; abort floor on min_avail. |

Not proposed (workload, not Strata): reasoning length/effort settings, context sizes, prompt content. The
~15-30 tok/s thinking streams are the same decode path as section 3 — its ceiling is the code's, not the
model's.

## 6. What could NOT be determined without new measurements

| ID | Unknown | Why it matters / what leg would close it |
|---|---|---|
| U1 | The ~13 s/chunk of cold-read wall beyond the miss stream (H2D staging vs GPU MMQ vs host issue) — the prefill-timing line's host/MMQ counters print 0 [M] | Decides whether #2 alone can move PP or whether the issuer path also needs work. A STRATA_VERIFY_PROFILE / trace leg on one cold row. |
| U2 | Server-side per-request overhead (Python tokenize/template/HTTP before the engine line) | Bounds the floor of inter-turn beyond read+gen. A server timestamp leg around the request handler. |
| U3 | Miss-by-source split after a park (physical disk vs page cache) | Quantifies the evict-page-cache cost; a leg with --conversation-cache-evict-page-cache off vs on, judging fresh-read rate. |
| U4 | The SSD's queue-depth plateau (is 1.62 GiB/s the drive's QD8 limit or the window's?) | Directly decides #2's expected gain; measured only by the sweep itself. |
| U5 | Pipeline-windows x helper interaction on gfx906 (never run; the exclusion is documented, not measured here) | Decides #5's realizable gain. |
| U6 | Driver of the jobs variance (19.5-79 ms/window; CPU-expert entries vs context length) | Decides whether a jobs-issuer batching change (engine work) pays. A decode-timing correlation leg. |
| U7 | A stated floor for THIS mixed tuple (paper findings are other rigs; no 2x gfx906+helper model exists) | The honest ceiling estimate for TG; needs a paper-style model built from this box's own measurements. |

## 7. Sources

- CHAMPION.md (tuple, knobs, open follow-ups, failure classes); prod-config-champion-20261201-ports.json;
  launch-prod-ud-iq3xxs-dflash-w4-q4_0-mixed.sh (launcher semantics, stage pins).
- bench/fault-va/out/upstream-ports-window-20261201/GATES.md (G4/G5 rows, disk terms, memory trail);
  upstream-ports-g3-20261101/GATE.md (parity, not perf).
- logs/engine-prod-champion-20261129.log (boot identity, prefill-timing chunk lines, decode-timing lines,
  park/restore lines, per-request prompt lines; null bytes stripped). logs/prod-swift15-f16kv-dflash-
  w4-q4_0-mixed-20261201-180419-301660.log (done lines, expert cache hit).
- Engine source (promoted tree /mnt/srcds/Strata-wt-helper-ipc): src/core/pool_expert_store.cpp:96-136;
  src/program/generate.cpp:17121-17235 (cold fill), 20073-20215 (read windows), 20715-20745 (short-part
  decision), 20726 (RESUME), 23864-23890 (decode timing), 24243 (done line), 1481-1484 (helper exclusions),
  1141-1146 (pipeline windows). src/prefill/prefill.cpp:1975-1989; include/strata/core/read_once.hpp:9;
  include/strata/core/swapin_depth.hpp.
- Server tree run/port0218-server/serve/server.py:1597, 2672 (RESUME), 1478-1480 (stdin/wlock), 1782-1797
  (slot park). docs/DETAILS.md:729-732 (conversation cache), :349-350 (pcie-frac), :1075-1093 (adapt/pw);
  docs/MULTI_GPU.md:169-194, 320-336 (split overlap, pipeline windows, measured table);
  docs/paper/Strata-Paper.pdf findings 9-12 (DMA overlap, refill waits, prompt launch-bound, long-context
  decode penalty).
