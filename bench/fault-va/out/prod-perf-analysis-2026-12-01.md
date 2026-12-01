# Prod performance analysis: PP / TG / inter-turn — 2026-12-01 (revision 2)

Analysis-only pass on the promoted tuple (engine 6e2b48f4, pin run/candidate-pin-20261201-upstream-ports,
config prod-config-champion-20261201-ports.json, launcher launch-prod-ud-iq3xxs-dflash-w4-q4_0-mixed.sh).
No boots, no legs, no :8009 touches. Evidence: [M] measured (cited line), [S] static analysis (code read).
Engine source cited from the promoted engine's tree /mnt/srcds/Strata-wt-helper-ipc (branch
fixer/upstream-ports-20261130 @ dcc35064f4). Scope per operator: findings and levers argue from code and
architecture, not the model's own behavior (thinking length, context size, prompt content are workload).

Revision 2 (operator review: "half-done on the box's own measurement history"): the box's experiment log
(JOURNAL.md, whole file), CHAMPION.md (all tuple eras + knob tables) and bench/fault-va/out/ records were
swept; every prior result touching the proposals and unknowns is folded in. The v1 code/architecture
verdicts stand unchanged — this revision adds the history layer, retags every proposal
[ALREADY MEASURED] / [PARTIALLY MEASURED] / [NEVER MEASURED], and answers the U-items history settled.
Rev-2 addendum (parent review): log provenance of every park citation was verified line-by-line — see
section 4.0. The 11-29-era park lines belong to earlier generations of the SAME engine elog
(logs/engine-prod-champion-20261129.log is a multi-generation file; the current serving gen started
18:04:21 at line 15946), the launcher-side log holds ZERO park lines, and the current generation parks on
its own at idle (69 streamed + 69 parked-to-disk event pairs). Section 4 was corrected accordingly and proposal #1 reworked:
the dominant tail lever is the checkpoint frontier (16,384), not park-gain.
Rev 3 (oracle round-1 review, bench/fault-va/out/prod-perf-analysis-oracle-review-round1-2026-12-01.md):
the rev-2 era labels were INVERTED — every checked "era A" citation sits AFTER the current engine start
(18:04:21, line 15946 of the engine elog), i.e. inside the current boot. The substance (the reworked #1,
the history tags, the engine-elog-vs-launcher split, the GATES totals) survived review; this revision
fixes the provenance layer: eras are relabeled with the line boundary (§7), genuine pre-18:04 rows are
cited, the post-record park lines are attributed, six drifted citations are re-anchored to the promoted
tree, and four numeric ranges are corrected.

## 0. Prior measurements (the swept history, what each settles)

| source | result that binds this analysis |
|---|---|
| JOURNAL.md 2026-11-04/05 DF1-DF3 (dflash2 config sweep, closed) | DF1 q8_0 draft flat/worse (TG 37.3 vs 37.2, acceptance 61.6 vs 64.6%); DF2 --spec 7 WORSE (TG median 36.1 vs 37.2, -3%, acceptance diluted 59.3 from 64.6%); DF3 --dflash-block 3 flat (+0.4, in noise). Closure: "quant dead, width worse, block flat; spec 5 / q4_0 / block 5 stands; the ~60-65% acceptance ceiling is the dflash2 draft model itself; the only remaining lever is a different draft model". NOTE: that sweep ran on the Swift-1.5-era dflash2 draft; the current tuple's draft artifact (inco-dflash2-q4_0, --dflash-block 7) postdates it, so the transferable content is the direction (quant/width/block), not the literal block value. The --spec 4 / --spec-min-p grid the journal itself listed as a remaining option was never run (only spec 7, upward, lost) [M]. |
| JOURNAL.md 2026-11-05 T-lane (short-prompt PP / TG-PP turnaround) | T1 trace: batched read = ~3.6 s intercept (layer compute/staging, source) + ~11 ms/tok early marginal (185 tok at 23-33 tok/s vs 313 bulk); refill 0.5-5.8 s after prefill (1.27 ms/lent-slot); in-request TG<->PP seam <1 s; helper claims ~0.3 s/request. T2c short-read 256: chat 6.5->2.9 s (2.2x) but FATAL refill-from-files poison (TG128 14.2->57.8 s). T5 SPLIT_SMALL: -0.3 s but 1024-geometry destroys 2-4k prompts (23->37/171 s). T6c: poison gone but +2 s on S1k + a 127 s restaging catastrophe. T3 PIPE: clean null (as profiled). T4 STRATA_PREFILL_CPU_SHARE=auto: THE WINNER (S214 2.4x, S1k 1.8x, S4k 1.4x, TG128 -5.1 s, S18k unchanged, KL~0.004) — PROMOTED; it IS in the current prod env [M: config env "STRATA_PREFILL_CPU_SHARE": "auto"], so it is not a missed proposal, it is an applied one. Window-routing (2.2x for <=256 tok) "proven twice but needs source work: window reads must populate the arena". |
| JOURNAL.md 2026-11-05 S-lane + bench/ab-v0210 shortpp | The source fix for T2c's poison was implemented: STRATA_REFILL_OVERLAP=1 (c44c6d07) + STRATA_WINDOW_POPULATE=1 (03d40f8e), both OFF by default. First validation session ABORTED (host exhausted: MemAvailable ~9 GiB, 15 GiB swap; arms thrashed); "promising but not bankable: S2 (populate) short legs hit 2.59/2.91 s (T4-class) before the abort". Both knobs exist in the promoted engine's tree today (generate.cpp:20989-20994, expert_source.cpp:6987, prefill.cpp:686) [S] — an implemented, never-verdicted lever. |
| bench/fault-va/out/readknob-2026-11-29.md (+ oracle review) | The read-path knob window, engine 87d26778 (pre-poolfix, pre-read-window): K1 STRATA_SWAPIN_DEPTH=128 and K2 STRATA_STAGER_BATCH=128 both REGRESSED (CUDA0 binding strand +8.2/+9.7%, cold read -11%); K3 STRATA_IO_PREFETCH=1 RETRACTED (inert on the pool adapter — it arms FileExpertSource's prefetch, no reads issued). Oracle-corrected root cause: "every prompt expert byte goes through PoolExpertSourceAdapter::copy_blobs -> store_.acquire under one mutex, so exactly ONE read is in flight at every setting; the knob moved claim granularity only". Also: CUDA0 is the binding strand; per-chunk decay c1 698.1 -> c8 300.2 tok/s (page cache exhausting over the row); cold read 309.8 tok/s on that tuple. STRATA_POOL_READ_WINDOW itself was introduced with the R3 promotion AFTER this window and never swept [M]. |
| bench/fault-va/out/ramplus2-2026-11-29.md | The +2 GiB RAM budget probe (36,864 -> 38,912, engine 87d26778, n=1, pre-cold-fill): pool grew exactly +2 GiB (no clamp); cold gen 26.5 vs 29.4, cold read 293.6 vs 349.8 (no gain — "the pool is a decode-time warm-store capacity and starts empty"); warm gen 38.6 vs 33.4 (n=1, page-cache state differs); +2.0 GiB RSS, min_avail 12,254 -> 10,748, swap flat; 0 faults. Its own limit: "a decode-time A/B (a long warm run, filled store) would be the test, not a cold boot" — and this predates COLD_FILL, which now fills the pool at boot [M]. |
| bench/fault-va/out/memknob-window-2026-11-29.md (+ gate55) | STRATA_STAGE_TRIM carries the cold leg: off = cold 23.1 vs 29.4 (-21.4%), read 349.8 -> 282.4, expert cache 5,739 -> 4,951 slots / card-1 5,410 -> 4,174 — a cache-capacity knob, already promoted. Phase-0 table: the fast era (2026-11-22/23) already ran STRATA_RAM_BUDGET_MIB 36,864 — the budget's 43,008 era predates the tuple split. swappiness=1: NOT SUPPORTED as the fast-era carrier. POOL_NOHUGEPAGE: gate55 verdict "not the knob (N's 28.9 does not reproduce 32.9); mechanism UNKNOWN, not established as 'state'" — N ran 3.4 GiB LESS driver-start cache and 1.2 tok/s FASTER, the opposite sign of the run-order hypothesis; 32.9 is an unexplained outlier [M]. |
| CHAMPION.md budget eras | 43,008 (pool 38 GiB) = the 2026-11-21 managed-pool champion's table; 40,960 = tuple A (240k-proven, agent lane faults); 36,864 = tuple B (agent-proven, "fails every 240k prompt" THEN — later exonerated: the #879 window was the pool-admission suite, and the 0.2.18 port validated 240k clean at 36,864, 239,663 tok at 347.0 tok/s). The line to today runs through 36,864. The transition says: the box was walked DOWN ~6 GiB of pool budget across champions while stability improved, and every budget-up probe since (ramplus2) cost RSS without cold gain [M]. |
| JOURNAL.md 2026-10-23/24 | Upstream 2-card gfx906 tip (#3173): --pipeline-windows 2 = +36% decode (49.2 -> 66.9 tok/s, 2x MI50, engine 0.1.43.1-class, NO helper) — measured upstream, never here. Full-expert load rate measured here: "39.97 GiB experts at 2.2 GiB/s + cache refill" (2026-10-23 boot). DFlash-w4 stall class: conversation-cache parking under RAM squeeze (83k prompt, 0.1.48 era) — parking cost is a real, historical failure mode too [M]. |
| bench/fault-va/out/coldfill-{,round2-,round3-}2026-11-29.md | The COLD_FILL arms and the R3 tuple (COLD_FILL=3 + READ_WINDOW=8) that the current champion descends from; round-3 named and turned off the reasoning-budget continuation confound in the cold walls [M]. |

## 1. Verdict table (unchanged from v1; the citations below carry the history layer)

| Area | Verdict | Confidence |
|---|---|---|
| PP (cold prefill 576 tok/s) | Expert-blob supply path: ~405 GiB of per-chunk misses stream at 1.62 GiB/s aggregate through an 8-deep pread window; the rest of the chunk wall is uninstrumented on the current tuple, but the pre-history measured its shape: a fixed intercept (layer compute/staging) + refill cost + a serialized store acquire that the read window now bypasses. Disk-queue-depth + issue-rate bound, NOT PCIe- or compute-bound. | [M] anatomy, [S] attribution |
| TG (decode ~30 tok/s) | Host-serialized decode windows: ~100-184 ms/window of which GPU-reachable work is only ~21-24 ms; the per-layer host dispatch (jobs) and the draft pass dominate. The acceptance ceiling (~55-68% measured, ~60-65% per the closed DF sweep) is the draft model itself, per the box's own sweep. The one structural overlap lever (--pipeline-windows 2) is refused with the expert helper. | [M] decode timing + DF sweep, [S] structure |
| Inter-turn (55-150 s walls) | The re-read vs reuse decision points, not the model: the per-turn reuse frontier is the last MOUNTABLE checkpoint (prompt_cache_every 16384 + legal pair boundaries), so a live conversation re-reads the whole tail past it on EVERY turn — parks or no parks — at 120-271 tok/s (the batched path's measured intercept + marginal + refill costs, T1); parks/publishes are switch/idle-time publication serving restores, not the frontier. Current mix [M]: one growing conversation, reused pinned at 10,531 across 11 measured turns (14,248->28,293 tokens) while per-turn fresh re-reads grow 3,717->17,762 (up to 79.4 s of read). | [M] current + 11-29-era prompt lines + T-lane, [S] code |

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
| streamed set | 9,493 pairs eligible (the boot's own line, elog 16019 and every 12-01 boot: 11,149 VRAM-held + 3,934 helper-resident excluded of 24,576); the cold fill pins 7,879 = 83% of the streamed set (v1's 13,427 = 24,576 - 11,149 wrongly counted the 3,934 helper-resident pairs the pool never streams) |
| pool read geometry | blob_max 2,662,400 B, io_window 2,666,496, preads_per_blob=1, read_window=8 (boot line) |

Code anchors:
- The miss path: one whole-blob pread per miss into a pool scratch (src/core/pool_expert_store.cpp:96-110, wt
  tree); STRATA_POOL_READ_WINDOW (default 1) = N in-flight miss reads, each with its own ring buffer, reads
  outside the store mutex, clamped 1..32 (pool_expert_store.cpp:117-136). Prod runs 8 — introduced with the
  R3 promotion, never swept (CHAMPION open follow-up #1) [M].
- History that shapes the expectation: pre-R3 the read path was measured SERIALIZED — "exactly ONE read in
  flight at every setting" through store_.acquire under one mutex (readknob oracle review) — and the ring is
  the code's answer to exactly that; but the stager-side depth knobs (SWAPIN_DEPTH/STAGER_BATCH 128)
  REGRESSED when probed (+8.2-9.7% binding strand), and IO_PREFETCH is inert on the pool adapter (K3
  retracted; the gate also computes page-cache room at ~36% of the experts, under the 55% that arms it —
  ramplus2 boot line) [M]. So "deeper = faster" was falsified once on the wrong knob; the ring's width is the
  unswept mechanism.
- The chunk's expert demand is the whole stage table, cyclic per chunk, LRU ~0 hits on the unpinned remainder
  (generate.cpp:17121-17235, wt tree; arm 3 = evictable pins; the cap reserves the prompt path's own loans) [S].
- The two strands already overlap at window level on the 2-stage split (read_windows_pl, generate.cpp:20781;
  the 2-stage gate :20870) [S]; CUDA0 is the binding strand (readknob) [M].
- The pack-file stager runs STRATA_SWAPIN_DEPTH=64 (prefill.cpp:2074-2086; read_once.hpp:9 is a MAIN-tree
  cite — the file does not exist in the promoted wt tree) [S/M env].

Where the ceiling is NOT [S + paper + history]: the paper's prompt-path model (finding 11) is launch-bound,
~7 of 26 GB/s PCIe. The history measured the intercept (~3.6 s, layer compute/staging) and the refill cost
(1.27 ms/lent-slot) on the then-tuple (T1); the box's full-expert load rate was 2.2 GiB/s in the 2026-10-23
era, 1.27-1.62 GiB/s today [M]. 8-deep x 2.54 MiB preads at ~10-12 ms implies ~2 GiB/s — consistent with the
measured miss stream; the remaining ~13 s/chunk (staging H2D, GPU MMQ, host issue) is not decomposed by any
current instrument on THIS tuple (the prefill-timing host/MMQ counters print 0) — U1, now partially answered
by T1's intercept/refill shape on the older tuple.

## 3. TG — where the ~30 tok/s sits

The instrument (generate.cpp:23864-23890, wt tree) [S]. Representative request lines [M, elog]:

| request | windows | avg T | tok/win | ms/win | GPU-reach | per-layer host [plan actq jobs CPU] | draft | swaps/win | VRAM hits/layer-win |
|---|---|---|---|---|---|---|---|---|---|
| A | 600 | 3.69 | 2.70 | 102.97 | 20.62 | 23.08 [2.69 0.13 19.54 9.70] | 17.23 | 11.8 | 31.53 |
| B | 507 | 3.62 | 2.56 | 100.47 | 20.51 | 21.85 [2.54 0.11 19.27 8.69] | 16.27 | 11.7 | 30.99 |
| C | 52 | 4.85 | 4.15 | 183.81 | 23.84 | 93.60 [3.64 0.21 79.03 17.37] | 23.54 | 23.7 | 38.09 |
| D | 37 | 4.32 | 2.78 | 154.11 | 22.39 | 71.59 [2.54 0.15 59.69 12.65] | 22.91 | 22.3 | 35.28 |

Decode verdict: a ~4-token verify window costs 100-184 ms, of which only ~21-24 ms is GPU-reachable; the
host thread's per-layer expert dispatch (jobs alone 19.5-79.0 ms, exceeding the CPU compute it schedules,
9.7-17.4 ms) and the draft pass (12-33 ms) carry the rest, plus 10-24 adaptive swaps/window on the same
thread. The two stages take turns per window: --pipeline-windows>=2 is REFUSED with the expert helper
(generate.cpp:1481-1484; docs/MULTI_GPU.md:190) [S]. Expert cache 86.0-96.9% hit; +8.6-16.5% of routed
experts served by the 3080 helper over the sockets; pcie-frac 0 so the timing line's PCIe column reads 0.00
(helper traffic counted separately) [M].

Draft acceptance: measured 0.55-0.68 here (541/797, 990/1710, 1244/2270) [M] — inside the box's own closed
sweep: DF1 (q8_0 draft) flat at ~61.6%, DF2 (spec 7) diluted to ~59.3% and LOST 3% TG, DF3 (block 3) flat;
closure: the ~60-65% ceiling is the dflash2 draft model itself, "the only remaining lever is a different
draft model" [M JOURNAL]. Spec 5 / q4_0 stands; --spec 4 and --spec-min-p values were never run (the journal
listed the spec/min-p grid as a remaining option, then closed the sweep without it — the grid's downward
half is the named, unmeasured gap, but the closure logic attributes the ceiling to the model, not the
threshold) [M].

Against the floor [S]: two VIIs would stream a window's expert reads in single-digit ms; the paper's decode
costs are dispatch-shaped (findings 9, 10, 12: DMA-overlapped misses +16% elsewhere, adaptive refill waits
removed, long-context penalty = cache shrink + acceptance). ~30 tok/s is a host-dispatch ceiling. Applied
history on this path: STRATA_PREFILL_CPU_SHARE=auto (T4's winner) IS in the prod env [M config]; the
memknob window's STAGE_TRIM verdict (trim off = -21.4% cold) is already promoted [M].

## 4. Inter-turn — the request-path architecture

Engine prompt lines, era-labeled (all from logs/engine-prod-champion-20261129.log, null bytes
stripped) [M]. Era A = the file's pre-18:04 generations, lines 1-15,945 (the 2026-11-29/30-era serving
mix; its last rows are 26,845 -> 43,229 -> 59,613 reused, at lines 3421-4351, stepping by exactly 16,384).
Era B = the CURRENT serving generation, lines 15,946+ (boot 18:04:21; 18:04->21:01 at writing):

| era | prompt tokens | reused | fresh read | read wall | read rate | gen |
|---|---|---|---|---|---|---|
| A | 37,472 | 26,845 | 10,627 | 46,408 ms | 229.0 tok/s | 838 in 21.6 s (38.7) |
| A | 45,575 | 43,229 | 2,346 | 27,390 ms | 85.7 tok/s | 1,056 in 33.3 s (31.7) |
| A | 64,600 | 59,613 | 4,987 | 33,020 ms | 151.0 tok/s | 1,606 in 54.8 s (29.3) |
| A | 79,869 | 59,613 | 20,256 | 82,125 ms | 246.6 tok/s | 2,002 in 72.3 s (27.7) |
| B | 58,512 | 43,299 | 15,213 | 56,482 ms | 269.3 tok/s | 831 in 27.9 s (29.8) |
| B | 64,281 | 59,683 | 4,598 | 31,153 ms | 147.6 tok/s | 1,533 in 48.3 s |
| B | 87,420 | 76,067 | 11,353 | 46,851 ms | 242.3 tok/s | 103 in 5.7 s (18.1) |
| B | 14,248 | 10,531 | 3,717 | 30,925 ms | 120.2 tok/s | 232 in 6.8 s (33.9) |
| B | 25,042 | 10,531 | 14,511 | 55,852 ms | 259.8 tok/s | 536 in 18.5 s (29.0) |
| B | 143,865 (dec144k cold) | 0 | 143,865 | 254,205 ms | 565.9 tok/s | 817 in 27.6 s (29.6) |
| B | 143,865 (dec144k warm) | 143,858 | 7 | 327 ms | — | 666 in 20.4 s (32.7) |

### 4.0 Log provenance (rev-2 correction, parent review)

- The v1/v2 park citations ("parked to disk only (103310 tokens, snapshot 2234 MiB ...)", "disk park
  streamed 103310 tokens idle ... pages-released=100 (70967 MiB released)", "disk park skipped (park-gain:
  advanced 0 of 4096 ...)") sit at lines 17043-17048 of the engine elog — AFTER the current engine start
  (18:04:21, line 15946), i.e. they ARE current-boot lines (conv-425, an idle park at ~21:01 inside the
  18:04->21:01 window) [M, verified by line number]. Rev-2's "pre-18:04 era" claim was inverted; the
  pre-18:04 generations are lines 1-15,945.
- The launcher-side elog (logs/prod-swift15-...-180419-301660.log, since 18:04) carries only the server's
  [strata] relay lines: 0 park/prompt lines there (grep count 0) — the engine's raw lines go to the engine
  log [M].
- The CURRENT generation parks on its own: 69 "disk park streamed" + 69 "parked to disk only" event
  pairs (the 138 "park-event lines" counted in rev 2; the wider pattern parked|disk park|restored matches
  222 lines in the 18:04->21:01 window, including 69 "disk park skipped" and 12 "restored" lines), all idle
  parks of the conversations that cycled through (dec144k: "disk park streamed 144681 tokens idle ... in
  3492.8 ms"; the soak conversation: "disk park streamed 13486 tokens idle ... in 804.2 ms", snapshot 562
  MiB); the 58-token probe skipped parking (89 tokens < the 2048 minimum) [M]. Pages-released per idle park,
  by conversation [M, all current gen]: small conversations 2.7-12.7 GiB; conv-425/426 (~103-106k tokens)
  70,967 / 73,233 MiB; the in-window maximum is 123,490 MiB (~121 GiB). The 142,754 MiB value is line
  17581 — POST-record (file has grown past the 17,466-line window; conv-453, 147,658 tokens): excluded from
  the in-window numbers.

### 4.1 What the current mix actually does (the trigger path; [M] vs [S] labeled)

- Parking is a SWITCH-TIME or IDLE-TIME decision, not per-turn: park_source runs when a request arrives for a
  different conversation than the live one (generate.cpp:15290-15310: "Parking is a switch-time decision",
  skip below --conversation-cache-min-tokens 2048, disk tier streams first, park-gain gates re-parks), and
  --conversation-cache-disk-idle-save fires the idle parks observed above [S code + M idle lines].
  Publishes are PUBLICATION-ONLY: "within the gain the published file stays, and a restart re-prefills only
  the unpublished tail" (docs/DETAILS.md:731) [S] — they serve restores (restarts, switches, evictions),
  never the live conversation's per-turn reuse.
- The per-turn reuse frontier is the CHECKPOINT MOUNT: periodic checkpoints land every prompt_cache_every =
  16,384 FRESH tokens (generate.cpp:1114 default, :1349 "--prompt-cache-every N ... default 16384, 0 = off";
  the take decision :15917-15957, pp_next_check = resume + 16,384) and only at legal pair boundaries
  (current-gen lines: "checkpoint at 16384 is target-only (no legal pair boundary at 16384 ...)", 2-6
  checkpoints per request in the elog) [S code + M lines]. Measured consequence, current mix: the growing
  conversation's reused stays pinned at 10,531 across 11 measured turns (14,248->28,293 tokens) — no request's fresh
  read crossed 16,384 tokens until the last (17,762, past the 26,915 frontier), and the captured window ends
  before any later request could mount it — the last line still reuses 10,531 [M + S inference] — while each
  turn re-reads
  3,717->17,762 tokens at 120-271 tok/s (read walls 30.9->79.4 s) [M]. The next turn in the log mounts exactly
  the frontier: conv-393's first request reuses 26,915 (= 10,531 + 16,384), its tail reset 17,762 -> 4,041 —
  even though the published file covers 29,740 tokens (line 16400: "reused 26915 + 4041 read"; the park-skip
  line names 29,740) — the mount is the checkpoint, not the publish [M]. Both eras show the frontier
  stepping by 16,384 (era A: 26,845 -> 43,229 -> 59,613, lines 3421-4351; era B: 43,299 -> 59,683 -> 76,067
  and 10,531 -> 26,915), with the tail resetting to ~1.3-4.6k after each step [M]. So the tail cost exists
  EVERY turn regardless of parks — its average size is ~prompt_cache_every/2 (~8k tokens -> ~40 s at the
  measured 120-271 tok/s). v1's "parks land at chunk boundaries" was wrong: the 16,384 steps are the
  checkpoint boundaries, not parks [corrected].
- The re-read itself runs at the batched path's measured shape: ~3.6 s intercept (layer compute/staging, T1)
  + ~11 ms/tok early marginal + refills (1.27 ms/lent-slot; the loans are refilled BETWEEN windows during
  the read — generate.cpp:20989-21102, the refill/refill_issue block) [M T1 / S].
- Snapshots over the 512 MiB RAM ceiling park to disk ONLY (current gen: 144,681 tokens / 2796 MiB snapshot;
  --conversation-cache-ram-mib 512) [M]; DETAILS.md:732 documents the disk-only rule [S]. Every park
  releases page cache (--conversation-cache-evict-page-cache), scaled by conversation [M, all current gen]:
  2.7-12.7 GiB per small idle park, 70,967/73,233 MiB for the ~103-106k-token conv-425/426, in-window max
  123,490 MiB — next-turn fresh-read misses then serve
  from physical disk at ~1.5-1.6 GiB/s rather than page cache [S inference, U3].
- After restore the drafter remounts cold ("draft miss: no pair at this checkpoint; mounting target-only
  with a cold drafter ... the refill costs acceptance, not the read") [M, current-gen line (17,048);
  the same line class exists pre-18:04 (e.g. line 3406)]
- The short-suffix crossover (windows vs batched) is decided per part (windows_ok, generate.cpp:20744;
  STRATA_CKPT_REREAD forces batched, :20521/:20565) [S]. History: T2c/T5/T6c all failed to widen the window path safely
  (refill poison / geometry damage / restaging catastrophe), and the source fix (STRATA_WINDOW_POPULATE=1 +
  STRATA_REFILL_OVERLAP=1) was implemented but never verdicted — S2 hit T4-class short legs (2.59/2.91 s)
  before the aborted session [M JOURNAL]. Both knobs are in the promoted engine's tree today, off by
  default [S].
- The engine serves one request at a time; the server writes the request line to stdin under wlock
  (server.py:1478-1480, pinned tree run/port0218-server; RESUME relayed at 1597/2672; the engine prints it
  at generate.cpp:20726) [S]. T1b measured the in-request seams (<1 s) and helper claim (~0.3 s/request) [M];
  the Python layer itself is uninstrumented (U2 remainder).
- Walls decompose as read + gen to within ~2-3 s (103 tok in 55 s = 46.9 read + 5.7 gen) [M].

## 5. Ranked optimization proposals (history-tagged)

Ranked by expected wall-clock impact on the serving workload. Tags: [ALREADY MEASURED] = the box ran it, the
row cites what it settled; [PARTIALLY MEASURED] = what ran and the exact gap; [NEVER MEASURED] = no prior
leg. Every leg: same-day window, sha-guarded, one variable, port 8009, memory trail beside the number.

| # | tag | Change | Expected gain + reasoning | Cost / risk | A/B leg |
|---|---|---|---|---|---|
| 1 | [NEVER MEASURED] (prompt_cache_every sits at its default 16384 in every tuple found — config, JOURNAL, bench; no sweep exists) | --prompt-cache-every 16384 -> 4096 (config arg, no rebuild; generate.cpp:1349) | The per-turn re-read tail is governed by the CHECKPOINT frontier, not parks (section 4.1): the average tail is ~prompt_cache_every/2 tokens at 120-271 tok/s [M/S]. 4096 cuts the average tail ~8k -> ~2k tokens -> roughly 25-35 s saved per turn on growing conversations; the current mix's tail alone reached 17,762 tokens = 79.4 s of read on one 1,448-token turn [M]. | 4x the periodic checkpoint captures (each a running-state image; [S] bounds from the code's own comments — ~118 MB on Qwen3.8-Flash-Next (generate.cpp:404, :1283) and a fresh 118 MB vector costs ~40 ms of page faults at a save (:15256); the checkpoint pool's reuse machinery is generate.cpp:396-432, 15254-15257; still unmeasured on this tuple — U8): capture time lands inside the read (unmeasured), and the checkpoints ride every park/publish, growing the disk tier's bytes ~4x for the same coverage. Pair-boundary legality may quantize the frontier regardless ("target-only" lines [M]). | G6-style agent soak (>=40 turns), --prompt-cache-every 16384 vs 4096: fresh-read tokens per turn, mean turn wall, tps, checkpoints/request, park bytes, memory trail. |
| 1b | [NEVER MEASURED; RESTORE-PATH ONLY — demoted in rev 2] | --conversation-cache-park-gain 4096 -> 0 (config key) | v1's framing (parks gate the per-turn tail) was wrong: the current mix's tail exists while parks fire on their own at idle (section 4.0/4.1) [M]. Park-gain only affects publication cadence — "within the gain the published file stays, and a restart re-prefills only the unpublished tail" (DETAILS.md:731) — i.e. restart/switch/eviction restores, not live turns. Low priority; only worth it if restore-after-restart latency matters. | +1 idle publish per turn (0.8-3.5 s off-path [M current gen]); disk-tier churn. | A kill+restore leg judging the re-prefill wall at gain 0 vs 4096, if the operator wants faster cold restarts. |
| 2 | [PARTIALLY MEASURED — readknob swept the stager-side knobs (128 REGRESSED, IO_PREFETCH inert/retracted) and found the one-read-in-flight serialization; STRATA_POOL_READ_WINDOW itself (added after that window) never swept — CHAMPION open follow-up #1, G5] | STRATA_POOL_READ_WINDOW 8 -> {16, 32} (env; clamp 1..32 pool_expert_store.cpp:123-136) | Miss stream 404.6 GiB at 1.62 GiB/s = ~65% of the cold wall's bytes [M]; 8-deep x 2.54 MiB at 10-12 ms implies ~2 GiB/s [S]. If QD16/32 lifts the stream, +10-20% cold read. The readknob caution: depth-up already lost once on the stager knobs — the ring is the different (mutex-bypassing) mechanism, which is exactly why it needs its own sweep. | Ring cost trivial (32 x 2.66 MiB = 85 MiB pool). Risk: the window-8 duplicate-read signature (+1.08/+0.89% disk, G5) may grow; name the RAM/swap confound. | Fresh-boot cold dec144k row per arm (a second cold row in place is impossible — the corpus enters the conversation cache; run_leg3.sh pattern, candidate pin), n>=2/arm, judge read tok/s + disk-miss GiB. |
| 3 | [NEVER MEASURED as a sweep; upstream's auto-sizing evidence (#3493, 91% reuse vs 0%) is the only family data; the 512 value is inherited] | --conversation-cache-ram-mib 512 -> 2048 (or 4096) (config) | Keeps snapshots <=2-4 GiB resident: a 103k-token snapshot (2.2 GiB [M]) parks/stays in RAM instead of disk-only, so restores skip disk streaming; pairs with #1 (parks every turn without a disk write each time). Seconds off every restore-bearing turn. | +1.5-3.5 GiB host RAM outside the pool budget; min_avail measured 9.2-12.7 GiB [M] — watch swap. Conflicts with #7 for the same RAM. | Soak with the sampler armed; judge restore walls (elog "restored N tokens" lines), min_avail, max_swap. |
| 4 | [NEVER MEASURED on this box] (no SPLIT_OVERLAP leg found in JOURNAL or bench; the docs' family data is directly relevant — this box is AMD: "Helps AMD; no gain on NVIDIA" (MULTI_GPU.md:155); 2x RX 7900 XTX, Swift 1.5 IQ3_XXS, 128K, median of 8: code decode 53 -> 70.1 tok/s (one card ~70), prose 45 -> 55.9; 2x RTX A4000: +0.3/+2.1/-0.3%, in noise — MULTI_GPU.md:292-293) | STRATA_SPLIT_OVERLAP=1 (env) | Per-window stage hand-off gets a ready flag: one stream sync + one graph launch per window off the critical path (docs/MULTI_GPU.md:169-172); the serial hand-off sits inside the 20-24 ms GPU-reach term [M/S]. Expected single-digit % decode; the AMD family ceiling is larger (2x RX 7900 XTX: 53 -> 70.1 tok/s code, MULTI_GPU.md:292-293). NOT blocked by the helper (exclusion list: pipeline-windows, batch, peer-device) [S]. | Unmeasured here; STRATA_SPLIT_WAIT_MS 30 s guard default. | Thinking-on soak rows A/B same day: tok/s band + the decode-timing GPU-reach term. |
| 5 | [PARTIALLY MEASURED — upstream measured +36% decode on 2x MI50 WITHOUT the helper (JOURNAL 2026-10-23, #3173); the T-lane's PIPE arm was a clean null; never run with the helper on this box] | Engine work: lift the --pipeline-windows>=2 x expert-helper exclusion (generate.cpp:1481-1484 + the pl decode path) | Overlapping stage 0's window K+1 with stage 1's window K attacks the exact serialization in section 3. If the upstream MI50 number transfers: ~30 -> ~34-37 tok/s (their 49.2 -> 66.9 is +36%). | Real engine change on the fault-sensitive mixed path (XDMA history); 160 MiB less expert cache per card + 2x first-card recurrent state; the helper's async row returns interacting with speculative windows is the design risk. Needs its own gate ladder. | Offline parity + fault legs on a trial pin first; only then a decode soak. |
| 6 | [PARTIALLY MEASURED — the S-lane implemented and started but never verdicted: S2 hit T4-class 2.59/2.91 s short legs before the aborted session] | STRATA_WINDOW_POPULATE=1 + STRATA_REFILL_OVERLAP=1 (env, no rebuild; both in the promoted tree, off by default: generate.cpp:20989-20994, expert_source.cpp:6987) | The history's own unbanked win: T2c proved 2.2x short-read routing (6.5->2.9 s) but its refill poison needs exactly these knobs (window reads populate the arena; the final refill overlaps the first decode window). Validated, it widens the safe window-path crossover — the inter-turn tail reads (section 4) gain the T4-class path. The 2026-11-05 abort was host-state (MemAvailable 9 GiB, 15 GiB swap), not a code failure. | The T6c-class restaging catastrophe risk on the first big prompt after small traffic is the recorded failure mode to gate for; needs a big-prompt-after-small-traffic leg in the A/B. | Cold-boot sequence: small-prompt leg, then the big dec144k leg (the T6c trap), judge short-leg walls + big-leg non-regression + faults. |
| 7 | [PARTIALLY MEASURED — ramplus2 ran +2 GiB (n=1, pre-cold-fill): no cold gain, +2.0 GiB RSS, warm +5.2 n=1 confounded; 43,008/40,960 ran on older engines; the budget was walked DOWN 43,008 -> 36,864 across champions; never tested with COLD_FILL in] | STRATA_RAM_BUDGET_MIB 36,864 -> 40,960 (tuple-A precedent) | NEW mechanism vs all history: the cold fill (which postdates every budget leg) grows with the budget — the fill saturates the pool CAP today (7,879 pairs = 14.86 GiB = 83% of the 9,493-pair streamed set, elog 16019); +4 GiB grows the cap past the streamed set, pinning ~all 9,493 streamable pairs. The gain is bounded by the streamed set's share of the 404.6 GiB miss stream — that split is unmeasured, so the direction stands but v1's "+18% miss cut -> +8-12% cold read" over-counted (it treated the pre-port 13,427-pair set as streamable). ramplus2's warm-store hint (+5.2 warm, n=1) is the decode-side upside. The transition history says the gains must beat the walked-back budgets' stability record. | min_avail ~9-12 GiB -> ~5-8 GiB; swap-pressure days (4.0 GiB carried [M]); operator call; conflicts with #3. | Fresh-boot cold row + soak, full memory trail, abort floor on min_avail; the ramplus2 lesson: judge the FILLED store, not the empty-boot cold leg. |
| — | [ALREADY MEASURED — dropped as answered] | ~~--spec 4 / --spec-min-p 0.6~~ | DF2 settled the width direction (spec 7 lost 3% TG, acceptance diluted); the sweep's closure attributes the ~60-65% acceptance ceiling to the draft model, "the only remaining lever is a different draft model". The unmeasured downward grid (spec 4, min-p values) is a named gap with weak expected gain under that closure. The recorded real lever is a draft-model change (engineering), not a config leg. | — | — |

Also applied-and-verified from history (not proposals): STRATA_PREFILL_CPU_SHARE=auto (T4's 1.4-2.4x
short-prompt winner, KL~0.004) is in the prod env [M config]; STRATA_STAGE_TRIM=1 (memknob: off = -21.4%
cold) is promoted [M]; STRATA_SWAPIN_DEPTH=64 (readknob's control; 128 regressed) is the carried optimum [M].

## 6. Unknowns — after the history sweep

| ID | status | What history settled / what remains |
|---|---|---|
| U1 | PARTIALLY ANSWERED | T1 measured the batched path's shape: ~3.6 s intercept (layer compute/staging) + ~11 ms/tok early marginal + refill 1.27 ms/lent-slot [M JOURNAL]; readknob: CUDA0 binds, c1->c8 decay 698.1 -> 300.2 tok/s (page-cache exhaustion), the pre-ring one-read-in-flight serialization [M]. REMAINS: the split of the current 576-era chunk wall (27.7 s) between miss stream, H2D staging, GPU MMQ, host issue — the prefill-timing counters print 0 on this tuple; needs a profiling leg. |
| U2 | PARTIALLY ANSWERED | T1b: helper claims ~0.3 s/request; in-request TG<->PP seam <1 s [M]. REMAINS: the Python server layer (tokenize/template/HTTP) — uninstrumented; a server-timestamp leg. |
| U3 | PARTIALLY ANSWERED | Page-cache room measured ~36% of the experts at the ramplus2 boot (under the 55% prefetch gate); IO_PREFETCH inert on the pool adapter (K3 retracted) [M]. REMAINS: the miss-by-source split (disk vs page cache) after each park's ~70 GiB release — an evict-page-cache on/off leg. |
| U4 | PARTIALLY ANSWERED | Measured drive rates: 2.2 GiB/s full-expert load (2026-10-23 era), 1.27 GiB/s boot fill / 1.62 GiB/s miss stream today [M]; readknob shows depth-up alone regressed (not simply QD-starved) [M]. REMAINS: whether the RING's width lifts the effective rate — only the #2 sweep answers it. |
| U5 | PARTIALLY ANSWERED | Upstream: +36% decode on 2x MI50 without the helper [M JOURNAL]; T3 PIPE null on the then-tuple [M]. REMAINS: the helper interaction on gfx906 — never run. |
| U6 | OPEN | The jobs-issuer variance driver (19.5-79 ms/window). No prior instrument found; a decode-timing correlation leg. |
| U7 | OPEN | A stated floor for THIS mixed tuple (2x gfx906 + helper). The paper's models are other rigs; building one needs this box's own measurements. |
| U8 | OPEN (new, rev 2; [S] bounds added rev 3) | The inline cost and size of ONE periodic-checkpoint capture (a running-state image; the checkpoint pool's reuse machinery is generate.cpp:396-432, 15254-15257) — proposal #1 trades exactly on this; no measurement of either was found in the sweep (the elog counts checkpoints per request but does not time or size them). [S] bounds from the code's own comments: ~118 MB on Qwen3.8-Flash-Next (generate.cpp:404, :1283) and ~40 ms of page faults per fresh 118 MB vector at a save (:15256). A --prompt-cache-every leg with the read walls decomposed answers it. |

## 7. Sources

Current-tuple evidence: CHAMPION.md; prod-config-champion-20261201-ports.json;
launch-prod-ud-iq3xxs-dflash-w4-q4_0-mixed.sh; bench/fault-va/out/upstream-ports-window-20261201/GATES.md
(G4/G5); logs/engine-prod-champion-20261129.log — a MULTI-GENERATION engine elog (the config's "log" path):
era A = lines 1-15,945 (the 2026-11-29 15:21 boot through 12-01 18:04, the pre-port generations); era B =
lines 15,946-17,466 at writing (the current serving generation, from the 18:04:21 engine start — the last
engine start in the file; window 18:04-21:01): boot identity, prefill-timing chunk lines, decode-timing
lines, park/restore lines, per-request prompt lines; null bytes stripped. The file has since grown to
~17,950 lines; parks after line 17,570 (conv-453/454/455: 147,658/149,794/152,017 tokens, streams
5,184.6/5,556.1/~6,411 ms) are POST-RECORD and are cited nowhere as window evidence.
logs/prod-swift15-f16kv-dflash-w4-q4_0-mixed-20261201-180419-301660.log (the launcher/server elog since
18:04: [strata] done lines and expert cache hit; zero engine park/prompt lines — verified, grep count 0).

History layer (revision 2): JOURNAL.md 2026-11-04/05 (DF1-DF3 sweep, T-lane, S-lane, quality gates),
2026-10-23/24 (upstream survey: MI50 pipeline-windows +36%, 2.2 GiB/s load, dflash-w4 parking stall);
bench/fault-va/out/readknob-2026-11-29.md (+ review-tg-ab/review-readknob-window-2026-11-29.md);
bench/fault-va/out/ramplus2-2026-11-29.md; bench/fault-va/out/memknob-window-2026-11-29.md (+ gate55);
bench/fault-va/out/coldfill-2026-11-29.md, coldfill-round2/-round3-2026-11-29.md; CHAMPION.md budget eras
(43,008 / 40,960 / 36,864); bench/ab-v0210 shortpp artifacts (T-lane).

Engine source (promoted tree /mnt/srcds/Strata-wt-helper-ipc): src/core/pool_expert_store.cpp:96-136;
src/core/expert_source.cpp:6987 (STRATA_WINDOW_POPULATE); src/program/generate.cpp:1114, :1349
(prompt_cache_every), :396-432 and :15254-15257 (checkpoint pool, ~118 MB / ~40 ms bounds), 1481-1484
(helper exclusions), 15290-15310 (park_source), 15917-15957 (checkpoint take), 17121-17235 (cold fill),
20781 + :20870 (read_windows_pl, 2-stage gate), 20989-21102 (refill block, STRATA_REFILL_OVERLAP), 20726
(RESUME), 20744 + :20521/:20565 (windows_ok, STRATA_CKPT_REREAD), 23864-23890 (decode timing), 24243
(done line), 1141-1146 (pipeline windows). src/prefill/prefill.cpp:2074-2086 (SWAPIN_DEPTH), :686;
include/strata/core/swapin_depth.hpp. MAIN-tree-only cite (the file is absent from the wt tree):
include/strata/core/read_once.hpp:9.

Server tree run/port0218-server/serve/server.py:1597, 2672 (RESUME), 1478-1480 (stdin/wlock), 1782-1797
(slot park). docs/DETAILS.md:729-732, :349-350, :1075-1093; docs/MULTI_GPU.md:169-194, 320-336;
docs/paper/Strata-Paper.pdf findings 9-12.
