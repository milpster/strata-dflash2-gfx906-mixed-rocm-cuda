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

## ROUND 1 RULING (oracle, 11:0x - CHANGES; all load-bearing claims parent-verified on-disk; THIS SECTION GOVERNS THE FIXER SPEC - it REVERSES the brief's central framing)

### THE THREE FACTS THAT MOVE THE RULING (all verified)
- F1: THE BODY NEEDS NO WAVE64 REWRITE AT ALL. The gfx906 build maps every
  __shfl_*_sync to width 32 unconditionally (strata_hip.h:227-232, STRATA_SHFL_W default
  32; the header's own contract comment :7-12: "every Strata kernel is written for a
  32-lane warp... wave64-native rewrites of the hot kernels are separate, measured
  changes"), and hip_compat goes FIRST on the include path (CMakeLists :310/:313). The
  "7 wave32 assumptions" are ALREADY SATISFIED - the refusal is conservative, exactly as
  the tree's own header says.
- F2: shfl_xor_persist is raw __shfl_xor (default width = warpSize = 64 on gfx906), but
  every offset used is <= 16 or 1 (:3672 16..1, :3694 8..1, :3782 1) - XOR with offset
  < 32 never crosses a 32-lane half, so each logical 32-lane group stays independent.
- F3 (THE BUG THE BRIEF MISSED - production-breaking): fused_gr_read_persist launches
  and returns true unconditionally, never reading bar[48] - the caller skips the fallback
  on true. After one abort bar[48] stays set (only persist_init clears it, :3946-3949;
  the code's own comment :3334: "the outputs are not written completely and bar[48] stays
  set until the host clears the words"), so EVERY later read aborts at once and returns
  true -> the verifier SILENTLY CONSUMES PARTIAL OUTPUT for the rest of the process. An
  honest forced-abort test FAILS TODAY.

### R1 - THE TOKEN MAPPING: TWO tokens per 64-lane wave (from the arithmetic, not a choice)
Phase A (:3658-3676): tid < T * (SL/4) with SL = D/NB = 10240/80 = 128 -> SL/4 = 32; k =
tid/32 - token k occupies threads [32k, 32k+32) = exactly one logical 32-lane warp. T=8:
8 logical warps = 4 physical waves = TWO tokens per wave. warp_sum is width-32 (F1) so
the halves reduce independently; lane==0 fires at tid 0 AND tid 32 (k=0, k=1); the
16-lane down dot's XOR-8 stays inside the 16-lane group; the up pair is XOR-1 (adjacent).
ONE token per wave would BREAK the contract (SL/4 = 64, a 6-level reduction tree, a
different summation order - kills the 1e-4/bitwise relation to the default read). The
gr_down_split precedent does NOT transfer (it reduces a K=2048 axis with genuine 64-lane
collaboration; persist_kernel reduces the 128-column slice already partitioned
32-per-token). PERF CONSEQUENCE (state plainly): two-tokens-per-wave preserves per-lane
work and the 80x256 geometry exactly - the wave64 gate adds NO throughput by itself; any
TG gain comes from the persistent-kernel-vs-3-launches structure that has never run on
these cards.

### R2 - THE ABORT SEAM: kernel-level, driven by a PRE-SET bar[48] via a 3-line test hook
No current input forces the abort deterministically (timeout_ticks is hcp::launch's
parameter in an anonymous namespace; kTicksRun is hardcoded; ticks=0 is a race on the
last-arriving block). THE DETERMINISTIC DRIVER: pre-set bar[48] = 1 on the host before
the launch - every block's threadIdx.x==0 path hits if (vb[48] != 0u) ab = 1 at the end
of the wait block (:3619-3622 area; :3368 verified) and aborts at the FIRST grid_sync.
No timing dependence, fires in microseconds. The hook (bar lives in hcp::g_dev, private):
  bool fused_gr_persist_force_abort();   // Test only (hc_persist_parity --abort)
The engine-level seam (cancel Event, parallel-cancel-v1) cancels REQUESTS, not a barrier
- it cannot reach bar[48]; sequence it AFTER P8 as its own item (one-problem-per-PR).

### R3 - THE SHAPE: GATE CHANGE ONLY. No body rewrite. Keep 256 threads.
  :3867 becomes: if (prop.warpSize != 32 && prop.warpSize != 64)
On CUDA warpSize is always 32 -> the gate never fires, the body is untouched ->
byte-identical BY CONSTRUCTION. On gfx906 the body is already width-32 (F1+F2). Do NOT
adopt the 512-thread model shape: static_assert pins THREADS = 256 (the model kernel is
a different reduction). Occupancy is NOT an open risk - the start-up check
(:3891-:3991 region) is the designed authority and fails SAFE (a timeout = not resident,
the read stays off, no hang). shfl_xor_persist gains an explicit width-32 (hardening,
behaviour-neutral).

### THE F3 FIX (mandatory, ships with the gate change)
fused_gr_read_persist: after hcp::launch, DETECT the abort and return FALSE so the
caller falls back; CLEAR bar[48] when it fires. Preferred vehicle: a cudaMemcpy of
bar+48 on the same stream (implicit sync) - MEASURE the cost; if the sync eats the gain,
that is the falsifier firing (P8 closes by its own rules), NOT a reason to ship the
broken contract.

### THE TEST SET (CMakeLists :2116-2120 region; both binaries build in the gfx906 build)
- hc_persist_parity (exists; currently SKIPs on gfx906 - :134/:153 verified): after the
  gate change it must RUN and PASS (finite + 1e-4 + two-runs-bitwise; a non-zero token
  count is the acceptance signal - the F1/F2 CONFIRMATION).
- --abort (NEW, mandatory): force the word, launch, assert (a) the read reports
  aborted, (b) bar[48] cleared afterwards, (c) the caller falls back and the outputs
  equal the default read. THIS TEST FAILS TODAY (F3) - that is the point.
- The wave-size line in both binaries (warpSize, armed/not, max_t).
- fused_gr_bench: persist mode, read-variant comparison, uptime (the existing
  memcmp + FNV contract stays).
- The soak (parent-owned, :8009): a NEW script under bench/fault-va/out/ with an
  inter-token watchdog (5 s - ~70x headroom over the measured 40-75 ms typical), a tps
  floor of 8 tok/s (0.6x the measured 13.3 minimum from the faithful-soak baseline),
  and cached_tokens MONOTONE NON-DECREASING + strictly greater at the end than at turn 1
  (the brief's "must grow turn over turn" was FALSIFIED by the measured baseline: turn 2
  == turn 1 at 6646). >= 6 h.

### THE FALSIFIER + ORDERING (plan F7 verbatim: keep iff TG >= +1.5% AND the 1e-4 bound holds; default OFF)
ORDER (no skipping): parity PASS (non-zero count) -> --abort PASS -> bench shows persist
timing -> the A/B legs (same-day, sha-guarded ledger, the memory trail) -> the 6 h soak.
The abort contract MUST pass before the soak: with F3, an abort during the soak produces
SILENT GARBAGE - the soak would report success on wrong output. If the commit-1 sync
costs more than the gain: P8 CLOSES by its own falsifier and the 2-launch read stands.
Reachability on this box is fine: g_qfuse_hc() is false outside STRATA_USE_HIP paths and
q8_down needs STRATA_HC_REQ8 (neither in the prod launcher).

### CORRECTIONS TO THE BRIEF'S OWN TEXT
- STRATA_HC_STEP_FUSED has ZERO source references (verified) - it is plan text only; the
  P8 gate rides the EXISTING STRATA_HC_PERSIST knob. Strike the STEP_FUSED sentence.
- "The rewrite" overstates the work and understates the safety: no body change, strictly
  safer than P3/P4, not riskier.

### THE FIXER SPEC (dispatch when the branch frees; code + builds + guards only - no boots, no GPU, nothing on :8009)
THREE commits: (1) [Engine] hc persist: arm on 64-lane waves (gate only) + honor the
abort word - fused_gr.cu + the fused_gr.hpp hook; (2) [Engine] hc persist parity: the
forced-abort contract and the wave-size line - hc_persist_parity.cpp + CMakeLists (the
--abort add_test beside :2119-2120); (3) [Benchmark] fused_gr_bench: persist mode,
read-variant comparison, wave size. Validation (compile only, the parent owns every GPU
leg): the gfx906 configure per AGENTS.md, cmake --build build-906 --target
hc_persist_parity fused_gr_bench, the canonical ldd shape. The GPU window order is the
falsifier ordering above.

## Line-base correction (2026-12-07 14:5x; parent-verified archaeology; read this BEFORE editing)
The ruling's fused_gr.cu anchors are MAIN-CHECKOUT coordinates. The WORKTREE (this lane's write scope) lacks the main checkout's 3 HC_Q8-tune commits (ea6b6aa903, 457a7e95d8, 81e023bfa0) - 230 lines - so every anchor shifts. Map (main -> worktree at d05009fd7a): the warpSize gate :3867-3870 -> :3637-3639; fused_gr_read_persist's definition -> :3769 (the file ends at :3790); the partial-output comment :3564 -> :3334; the bar[48] sites -> :3334-3397. gr_down_split_kernel :1908-1946 is UNCHANGED. RULE: do not trust ANY line number in this brief over the worktree's own file - locate every site by its content (the grep anchors in verify-p8-fixer-lane-20261207.sh are content-based and definition-anchored; use them). If the F1/F2 lane lands first, only prefill.cpp/helper_prompt_gate move - fused_gr.cu is untouched, but re-derive anyway.

## The engine-sha pin duty (added 15:7x; read before the rebuild)
The P8 rebuild moves build-906/strata's sha256 a THIRD time: f2d6d2369b8fb983 (the P2a/conv-copy lanes) -> 7acf5f248ea92819 (the F1/F2 reword lane, 2026-12-07) -> the P8 lane's own sha. FOUR armed artifacts name the current pin and must be updated in the SAME push as the P8 commits: p2a-gpu-confirm-window-runbook-20261207.md (:9 the window's pin check, :81 the restore re-assert), p2a-harness-env-fix-brief-20261207.md (:118), conv-copy-cpu-guard-fix-brief-20261207.md (:73), verify-p2a-fixer-lane-20261207.sh (gate 2's grep). The fixer RECORDS the new sha and never edits docs; the parent owns the four updates, with dated notes so the history stays true. The M3 protocol is sha-agnostic (zero references, audited 12:3x). The P8 window runbook's re-assert steps trip on a stale pin - this note exists so they cannot.

RECORDED (2026-12-07, the fixer's delivery + the parent's independent re-measure): the new engine pin is 37963ec2d85845600d77d81aad207d489d95ad0d61d449fd19057fb8a09ba968 (16-hex 37963ec2d8584560); disk-best count 1 (M3 holds); the pin artifacts were updated in the same push as the P8 commits.
