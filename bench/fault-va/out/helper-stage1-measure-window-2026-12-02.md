helper-stage1-measure-window-2026-12-02.md

The stage-1 MEASURE measurement window (a prod-down window, parent-run, 06:07-07:17).
Boot: the trial pin run/stage1-measure-pin-20261202 (engine sha16 b2569a319219597e,
runtime-env ldd identity exact: hipblas/amdhip64 -> /opt/rocm-6.1.0/lib, rocblas ->
rocm-gfx906-xnack; the champion helper VERBATIM). All four knobs live in /proc/environ:
STRATA_PREFILL_TIMING=1, STRATA_DECODE_TIMING=1, STRATA_DECODE_JOBS_TRACE=1,
STRATA_RPC_PROFILE=1. Helper filled 3934 slots (7.32 GiB). 80s to health (boot 06:55:07 -> identity 06:56:27).
INCIDENT (caught, no legs lost): the first boot came up helper-degraded - the staged
config carried the PROD socket paths; the boot-line identity rule caught it, stop-all
swept it, the config was patched to the trial sockets (the 2026-11-28 convention) and
the re-boot verified. Lesson: a derived trial config must be checked against the working
window configs field-by-field, not just the engine pin.

Legs (the engine always :8009):
1. dec144k cold prefill: wall 259.4s, response sha 290c008a..., memory: max_rss 36681
   MiB, min_avail 14393, swap 1786, card2 16338, card3 16234, nvidia0 7787. The 1a/1c
   chunk lines + the 1d serve spans captured in the elog/hlog slices.
2. thinking-on soak (tg, 3072 cap, the request template leaving enable_thinking to the
   server = the champion thinking-on): 2 requests, 363.0s + 56.7s, response shas
   ed9f6f25... / bf08cea3..., memory: max_rss 37305, min_avail 13325, swap 1785,
   nvidia0 7787. The 1b per-window jobs trace captured (1674 windows).

The verdicts (the plan's falsifiers, measured on this window):

F1 - HELD SHARE: helper-held = 1728 pairs, 3.20 GiB of the 406.9 GiB cold miss stream
  = 0.79% (pool hit 270.9 GiB). The gate is 10%. F1 FIRES: STAGE 2 (the supply tier) is
  DEAD - the pool's cold fill + cache already cover what the helper holds. PP-via-helper
  now rests on stage 3's retune alone; if F4 also fires, PP is unreachable via the helper
  on this pack (the whole-goal falsifier).

F2 - THE WALL SPLIT (the 18 MMQ chunk lines, 427.5s of chunk wall): wait-copy 55.1s
  (12.9%), gemm-gu 75.7s, gemm-dn 63.9s, dequant 15.8s, grouping 4.2s (the GPU phases
  214.8s = 50.2% of the wall; the host half the rest). The miss stream is NOT the
  dominant term - the GEMMs + the host side are. Consistent with F1: the supply lever
  was never the big term. Re-rank: stage 3 (the compute/staging retune) over stage 2.

1b - THE JOBS VARIANCE (the full soak trace, 1670 windows): jobs med 0.36 ms, p90 12.6,
  max 77.5; the window total shares: jobs 12.8%, wait 58.2%, pool 29.1%. Windows with
  jobs > 19.5 ms: 5.9% (98/1670), and THOSE windows' misses med 85.5 vs the all-window
  med 21. Two unrecorded same-prompt completions rode the window between the legs (a
  2-generation and a 67-generation request, 35 windows) - probes, not legs; they are
  included in the population (removing them moves nothing). VERDICT: the variance driver
  is the MISS/REFILL STREAM, not a per-layer job build on the host thread (the build
  itself is cheap: med 0.36 ms; the 19.5 ms class is the miss-correlated tail). The
  correlation is association, not a proven mechanism - but it holds on every
  population cut. Stage 5's absorption (moving the job issue to the helper for
  helper-claimed entries) targets a driver the data does not name - stage 5 does not
  start; the TG goal rests on stage 4's overlap (F3 governs it).

1d - THE CLAIM SPANS (270 spanned serve lines in the dec144k leg): quant 64.3% of the
  spans dominates; ksync (the GEMM drain) 16.7%; upload 5.0%; pack 9.0%. The lock
  invariant holds: sum(spans) vs lock_us delta 0.10% (2.1 ms of 2.17s). VERDICT: the
  claim cost is QUANT-bound, not ksync-bound - stage 3's retune should aim at the
  quant path (the Q8_K image staging is exactly that class), and the 44 ms/claim class
  is confirmed decomposable (the collector's invariant gives it an audit trail).

The leg-checks (the two flagged assumptions):
(i) 1c's held-vs-pool exclusion: the chunk lines read 'helper-held N pairs (X MiB, not
  pool-counted)' - the instrumentation's own wording says the held bytes are OUTSIDE
  pool_byte_counts, so the 0.79% share is against the full miss stream without double
  counting. Consistent; no discrepancy observed.
(ii) 1b's win_T: the trace's T column varies (1/5 observed) with mixed meaning across
  arms - the analysis above keys on window index only, as the record prescribed.

Prod restored 07:13-07:16: stop-all (quiet check PASS) -> the champion boot with
STRATA_PROD_CONFIG -> identity verified (engine sha16 6e2b48f45d26fa20, budget 60000)
-> the smoke: a real completion (11 tokens generated, 8 drafts accepted, 57/62 prompt tokens cached - the
keep cache live), sampler re-armed on the new generation (pid 3012916).
