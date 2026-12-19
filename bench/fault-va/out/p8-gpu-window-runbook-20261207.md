# P8 GPU window runbook (parent-owned; 2026-12-07; from the round-1 ruling + the staged artifacts)

## Preconditions (ALL must hold before the window opens)
1. The serialized fixer queue has cleared this lane: P2a fixer -> conv-copy -> F1/F2 ->
   the P8 fixer (three commits: the gate line + the F3 fix; the --abort test; the bench).
2. verify-p8-fixer-lane-20261207.sh has been run in the worktree and ALL gates pass
   (including the canonical-env ldd shape; the engine sha moves BY DESIGN in this lane -
   record it, update the FOUR doc references per the same-push rule).
3. The P2a GPU confirm window has ALREADY run (the harness env must be confirmed first:
   every kernel-launching binary in this window rides the P2a fix).
4. A fresh worktree build at the settled branch; grep 'disk-best' >= 1 preserved.
5. The classifier subagent is NOT riding prod (one local-backend subagent at a time);
   the window takes :8009 down - it needs a quiet lane.
6. RESOLVED (2026-12-07 08:3x, was BLOCKED 17:5x): the "ISA defect" was ROOT-CAUSED AS
   DEVICE VISIBILITY, not an ISA/CO defect - with no visibility filter the HIP runtime
   enumerates every KFD node (incl. the renoir iGPU) and the first kernel launch fails
   ("invalid device function"); plain-gfx906 COs are spec-compatible with the suffixed
   agent name (a build-906 engine launched kernels while printing it - W2on log). FIXED in
   the test registration (commit d8c4832ef8, helper-ipc-diet: HIP_VISIBLE_DEVICES=set:0,1
   + CUDA_VISIBLE_DEVICES=set:0,1 on the 167 kernel-launching tests; probed live P1-P4:
   canonical + visibility -> PASS, minus visibility -> the exact failure). The P2a
   deferred legs ran green under the fix (mmvq_multi_parity PASS via ctest;
   iq_multi_parity --bench PASS 0 failures) and leg P8-0 PASSED (with P8-1, P8-2 and the
   N1 check - all green, journaled 83f45ea606). The remaining legs P8-3/4/5 are ready to
   fire in the prod-down window.

## The stop (on-disk scripts only - never inline pattern-kills)
- TERM the pair supervisor via its state file FIRST (run/prod-swift15-f16kv-mixed-
  supervisor.json), then stop-prod.sh / stop-all.sh; verify 20 s of quiet + 0 processes.
- Record GPU idle state before the first leg.

## The legs (ORDER IS FIXED - no skipping; the abort contract MUST pass before the soak)
Leg P8-0 - the parity gate (the F1/F2 confirmation; currently SKIPs on gfx906):
    env LD_LIBRARY_PATH=/home/srcds/rocm-gfx906-xnack/lib:/opt/rocm-6.1.0/lib \
    HSA_OVERRIDE_GFX_VERSION=9.0.6 ./build-906/hc_persist_parity
    ACCEPT: PASS with a NON-ZERO token count (finite + 1e-4 + two-runs-bitwise).
    A failure here stops the window: no perf number is meaningful.
Leg P8-1 - the off control (default-path integrity):
    ./build-906/hc_persist_parity --off    ACCEPT: PASS (the =0 behavior unchanged).
Leg P8-2 - the forced-abort contract (FAILS on any pre-fix build - that is the point):
    ./build-906/hc_persist_parity --abort
    ACCEPT: PASS - the read reports aborted, bar[48] cleared, the fallback outputs equal
    the default read. If this fails, the F3 fix is wrong: STOP, no soak.
    ORACLE N1 CHECK (approved round, 2026-12-07): after the abort, run ONE more
    persistent read and confirm it succeeds - the clear must leave no bar[0] residue
    (the timeout/completion race hole). If the residue appears, the cheap hardening is
    the full 64-word clear (memset(st.bar, 0, 64*sizeof(unsigned)), as :3754 already
    does) - land it before the soak.
Leg P8-3 - the bench (read-variant comparison + the wave-size line):
    ./build-906/fused_gr_bench    RECORD: per-variant times, warpSize, armed/not, max_t.
    ORACLE N4 CHECK: the bench sets fused_gr_set_fast(1) before its comparison
    (fused_gr_bench.cpp:171) - CONFIRM parity and bench time the SAME reference
    kernels (read the flag's default; if they differ, the A/B comparison is invalid).
Leg P8-4 - the A/B legs (same-day, comparable only; the sha-guarded ledger arbitrates;
    the memory trail on every leg - max_rss_mib, min_avail_mib, max_swap_used_mib,
    per-card max_vram_mib):
    arm A: the settled build, STRATA_HC_PERSIST=1, booted via the PROVEN TPS-LEG ROUTE
    (pinned 2026-12-07 19:8x from the 2*lent leg's own run): the candidate-pin + own-boot
    pattern - a fresh engine-pin dir (run/candidate-pin-<date>-<sha> class) holding the fresh
    build 37963ec2d8584560, own boot (not the prod launcher), identity asserted from /proc,
    ab9_driver protocol, response-sha exact match; arm B: the same boot with the knob unset;
    arm B: the same build, the knob unset. Same driver protocol as the 2*lent window
    (ab9_driver.py; killer legs embed run-unique prompts - tps is the comparable metric).
    MEASURE the commit-1 abort-check sync cost from leg P8-3's bench numbers: if the
    same-stream D2H check eats the gain, THE FALSIFIER FIRES - P8 closes by its own rules
    and the 2-launch read stands (journal the refutation; no relaxation).
    KEEP BAR (plan F7): TG >= +1.5% AND the 1e-4 bound holds. Below the bar: default OFF
    stays, journal the numbers, the knob remains for the operator.
Leg P8-5 - the >= 6 h soak (ONLY if leg P8-2 passed and leg P8-4 meets the bar):
    python3 bench/fault-va/out/p8-hc-persist-soak-20261207.py
    (the staged script: 5 s streaming watchdog, 8 tok/s floor, cached monotone per arc,
    strictly greater at each arc's end; PASS/FAIL verdict + violations).
    Run it detached (setsid) with the log visible; monitor actively - blocking waits or
    periodic checks, never rely on a notification.

## The restore (ALWAYS last)
- Boot through the prod launcher only (setsid; the boot text carries the launcher path -
  never run a pattern-kill concurrently); health 200, then a REAL completion probe before
  any subagent rides prod again.
- THE LAUNCHER IS NAMED, not guessed (incident 2026-12-07 17:5x): the correct restore
  is launch-prod-ud-iq3xxs-dflash-w4-q4_0-mixed-anchor-armed.sh (the anchor-armed
  champion launcher; engine 6e2b48f4 at run/candidate-pin-20261201-upstream-ports).
  NEVER launch-prod-swift15-f16kv-dflash-w4-q4_0-mixed.sh: its own header says STALE
  2026-11-21, its config pins v0219 (ee1f39cd) which crash-loops at weight-load
  (blk.0.attn_gate). Verify the fired launcher against the champion log's LAST
  'engine started' boot line BEFORE detaching it.
- If the armed boot is NOT promoted (the default stays), restore the CHAMPION pair
  (engine 6e2b48f4 / helper 9d16742d) with the anchor env - the operator decides every
  promotion; this window changes nothing by itself.

## Decision hooks (fold into the operator report)
- The abort-check sync cost (keep/close the F3 fix's vehicle).
- The A/B TG delta vs the +1.5% bar + the full memory trail.
- The soak verdict.
- Any boot-state confounds (swap residue, page cache, the game) - named in the report.
