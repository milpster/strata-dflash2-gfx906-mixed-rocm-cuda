# P8 fix brief - the fused_gr wave64 rewrite + the forced-abort test + the progress-asserting soak (2026-12-07; evidence pack parent-verified)

## The item (the operator's ORDER-2 P8: three preconditions)
1. the wave64 rewrite of fused_gr.cu's persistent read; 2. a forced-abort test; 3. a
progress-asserting soak on :8009. All behind the existing opt-in STRATA_HC_PERSIST knob
(getenv+atoi+static, default OFF; =3 = double reference at fused_gr.cu:3831-3835/:3851-3855);
STRATA_HC_STEP_FUSED stays the P8 feature gate above it.

## The verified facts (all parent-checked on-disk this session)
- THE REFUSAL IS RUNTIME, NOT STATIC: persist_read arms only when prop.warpSize == 32
  (fused_gr.cu:3867-3870: "the kernel is written for 32-lane waves (this card runs %d)").
  gfx906 reports 64 -> the persistent read is DEAD CODE on this box today.
- The kernel: persist_kernel<T,DP> (:3647), __launch_bounds__(256), grid 80x256 on one
  stream, 2 grid barriers on bar[0]/[32]/[48] clocked by s_memrealtime (2 s read /
  50 ms check; the abort consequence - partial output - documented at :3564).
- THE REWRITE SEAM: 7 wave32 assumptions - lane = tid & 31 (:3653); 32-thread-per-token
  phase A (:3667-3676); 16-lane groups (:3681-3700); thread-pair up (:3758-3782);
  warp_sum offsets <= 16 (:51-55); shfl_xor_persist (:3539-3546); 80-block residency (:3551).
- THE IN-FILE WAVE64 MODEL EXISTS: gr_down_split_kernel (:1908-1946) - GS_WAVES*64 = 512
  threads, lane = t & 63 (:1911), __shfl_xor(v, off, 64) (:1946), launched (DOWN_BLOCKS+1,
  GS_S) at :2953. The rewrite follows this template; no new idiom is needed.
- Static reading (UNCONFIRMED - no GPU run): the refusal is CONSERVATIVE, not a proven
  break - every butterfly offset is <= 16 or 1 (no XOR crosses a 32-lane boundary), and
  the default read with the same warp_sum already runs on gfx906. The REAL correctness
  question is the token mapping (ruling 1 below), not the shuffles.
- THE FORCED-ABORT GAP IS PROVABLE: the abort machinery exists (bar[48], the tick
  counter, the documented partial-output consequence :3564) but hc_persist_parity.cpp has
  ZERO abort/timeout/bar[48]/kTicks references - its --off arm only asserts the read
  never runs (:59-60, :126-131, :152).
- THE SECOND ABORT SEAM (engine-level): cancel_owned_requests (serve/server.py:5189),
  note_client_disconnect (:5138), per-request threading.Event (:5189-5194); the closest
  test precedent: parallel-cancel-v1 (tests/terminal/test_bench.py:687-716 - warmup/
  cancel_active/cancel_queued/recovery, asserts client_disconnect_delta == 1).
- THE BENCH GAP: fused_gr_bench.cpp is memcmp + FNV + timing of fast on/off only
  (:123-152, :276) - no PERSIST mode, no read-variant comparison, no warpSize line, no
  abort path, no occupancy on HIP, no uptime.
- THE SOAK GAP: the existing soaks (prod-soak-multiturn.sh) log tokens/wall/cached per
  turn but assert only "a turn returned" (the per-turn curl -m 600). P8's soak adds:
  an inter-token watchdog, a tps floor, cached_tokens growth, >= 6 h.

## THE TWO RULINGS THE ORACLE MUST MAKE (the pack's section 8)
- R1 - THE 64-LANE TOKEN MAPPING: one 64-lane wave carries TWO tokens (two 32-lane
  token phases per wave - the throughput-preserving reading) or ONE token (64 lanes
  collaborate on one token - the correctness-conservative reading)? This decides the
  rewrite's phase-A structure (:3667-3676), the up-pair shape (:3758-3782), and the perf
  claim's plausibility. The in-file wave64 model (:1908-1946) maps waves to ROWS - a
  precedent for the two-token reading, but gr_down_split is a different kernel shape.
- R2 - THE FORCED-ABORT SEAM: the kernel-level seam (bar[48] + the tick counter, the
  documented partial-output consequence :3564 - a test drives the abort and asserts the
  partial-output contract) or the engine-level seam (cancel_owned_requests/note_client_
  disconnect + the parallel-cancel-v1 precedent)? The operator's P8 wording ("forced-
  abort test") and the journal's mapping point at the KERNEL one; the engine seam has
  the existing test precedent. Rule which (or both, sequenced).

## Validation plan (existing regimes only - the operator defines regimes)
- CPU-side: the extended hc_persist_parity (abort coverage per R2); the warpSize line's
  behavior (a 64-lane card arms after the rewrite; the refusal's text stays for real
  non-32-multiples).
- The correctness gate: persist on/off + the =3 double-reference mode as the reference
  (the parity test's existing model), extended to drive the wave64 form.
- GPU window (parent-owned): fused_gr_bench extended (persist mode + read-variant
  comparison + uptime); the existing pp/dec leg shapes with STRATA_HC_PERSIST=1 vs
  unset, same-day A/B, the sha-guarded ledger discipline; default stays OFF.
- The soak (parent-owned, :8009): the progress-asserting watchdog per the above; the
  floor thresholds derived from MEASURED baselines (the existing soak logs), not invented.

## Risks
- A KERNEL BODY change (unlike P3/P4): correctness stakes are the parity gates; the
  grid-barrier semantics under 64-lane waves; the abort's partial-output contract; the
  persistent kernel's residency (80 blocks) vs the rest of the engine's occupancy on
  gfx906; the soak watchdog's floor must come from measured data.
- The rewrite must keep the CUDA path byte-identical in behavior (CUDA warpSize is 32 -
  the gate passes there unchanged; the kernel body change must be wave-agnostic or
  guarded so CUDA builds keep today's arithmetic).

## Constraints
- SERIALIZED on helper-ipc-diet behind the P2a fixer + the conv-copy guard lane (+ the
  P3 fixer if it fires first); [Engine] prefix; incremental commits; the parent pushes.
