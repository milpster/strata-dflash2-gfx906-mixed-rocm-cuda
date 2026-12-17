Live-window delegation brief, split-30 vs split-32 loop A/B
DO NOT EXECUTE UNTIL THE OPERATOR SENDS READY TO RUN.

Owner of the live lifecycle after READY: one Surplus DeepSeek V4.1 1017 subagent.
It owns the whole prod-down -> measurement -> prod-up sequence; this prep session
does not touch production. Dispatch only after READY and Oracle approval.

The agent must:
- Read COMMANDS.md verbatim and use these staged configs, run_arm.py and pins.
- Confirm the serving incumbent and the restore pin before stopping anything:
  engine 54af717a..., helper bd0e9971..., config prod-config-20261210-elide-devbuf.json.
- Stop on any unowned GPU workload; do not stop a workload it does not own.
- Run split-30 S-r1, S-r2 and split-32 S-r1, S-r2 with --legs S --solo-trace-mirror,
  distinct out dirs and fresh caches; read each run, then form the three
  comparisons (30-30, 32-32, 30-32) and require identical and terminal-identical.
  Gate the payload hash (the pinned replay request sha256); record the answer hash, do
  not gate it (no expected answer hash exists). Also gate token counts, audit marker and
  split marker.
- Only then run the A1 replay per split with --legs A1 --solo-parity <the three
  comparisons> and fresh cache; require the unchanged 154734-token payload hash
  before timing; record decode rate, prompt rate and expert-cache counters; make
  no total-request-time throughput claim.
- Stop on deterministic mismatch, wrong pin, fit failure, missing audit marker,
  helper fault or unsafe restore; never skip a safeguard to finish.
- On success, failure, rejected start or interruption, restore the same Swift
  serving instance and provide post-restore health/identity evidence. Keep
  ownership until restore is resolved; escalate urgently if it cannot be.
- Do not run the 12-hour benchmark, the original qualification, a helper patch,
  a promotion or any regime change.

Know gaps:
- run_arm.py scopes the arm config to prepare_window only; restore keeps prod CONFIG.
- leg.json has no IDs and the .sess holds prompt(75976)+gen0 only; the terminal
  id is not stored. Terminal-id parity comes from four traced S parity boots
  (--legs S --solo-trace-mirror) through a one-line btrace mirror; read them, form
  the three comparisons, and pass them to each A1 leg with --solo-parity. The A1
  preflight refuses before STEP 1 unless every comparison is identical,
  terminal-id identical and pin-matched. Runtime parity is proven only by the live
  comparisons; the .sess compare corroborates prompt+gen0 only.
- Staged engine/helper are regular byte copies under pins/, so the runner's
  realpath containment check passes. The adapter remains a symlink.
- Prior pinned looped-two-pass engine 800ab762... is not the requested build.

Safety evidence:
- Offline selftest: `python3 bench/conv-cache-window/selftest_safety.py` exited 0 and printed `SELFTEST PASS (0 failures)` (91 PASS lines).
- Live health, identity, audit and timing evidence do not exist yet.


Helper-wait diagnostic replay (2026-12-10, staged, never timed)
- One A1 replay on the v3 probe engine (5eea5359...) with the shipped helper
  (bd0e9971...) under the staged nsys shim and the fixed-T=2 adapter (021b46c8...),
  STRATA_HELPER_WAIT_TRACE scoped to that window boot by the adapter. Never a speed
  measurement, never parity evidence.
- run_arm.py --helper-wait-diagnostic <capture-staging> [--helper-wait-capture]; the
  mode refuses --legs, --solo-parity, --solo-trace-mirror, an exporting shell, any pin
  mismatch, a missing/wrong shim or helper, an nsys whose first line is not NVIDIA Nsight
  Systems version 2025.5.2.266-255236693005v0 (the pin pass adds nsys.version = the bare
  build string 2025.5.2.266-255236693005v0), leftovers, and a disk below the diagnostic budget
  (20 GiB floor + park + copy drift, the largest of the newest four .sess, + 6.6 GiB
  copy + 8.0 GiB reserve, computed at preflight). The clean six-run disk plan and every
  figure in this brief come from the settled model in COMMANDS.md, "disk, clean six runs"
  (section G): peak = 20 GiB floor + sum over runs of records + window cache + one park
  copy + one retry allowance. Measured there: S run 2.15 + 2.23 = 4.38 GiB; A1 run
  3.20 + 3.36 = 6.56 GiB; park today 10.35 GiB; free space 107.61 GiB. Planned 4 S + 2 A1
  = 60.99 GiB today; worst case all six A1 = 69.71 GiB; with one retry allowance the
  planned composition is about 78 GiB, and without the between-runs removal it is about
  121 GiB.
  The 146 GiB figure at a 13.55 GiB park is superseded. --campaign-precheck
  (run_phase0_window.py:2172) and the per-run disk gate are implemented, refuse before
  starting, and delete nothing; the between-runs removal is required operating procedure
  in COMMANDS.md B.
  All refusals are in preflight, before STEP 1.
- The live owner confirms production health, ownership, the staged layout (the probe
  engine must resolve under <stage>/bin), no nsys session strata-helper-hw, and the
  fallback below before the stop. Command and checks: COMMANDS.md G.
- Reports: run/loop-split-ab-20261210/evidence/helper-wait-diagnostic-<ts>/ with a
  manifest naming pins and the request hash. Expected 16 to 22 minutes (A1 replay 10.2 min).
- Shim-case manual restore: nsys shutdown --session=strata-helper-hw --kill=none, kill
  the recorded real helper child if it survives, then the normal manual fallback and
  verify 54af717a.../bd0e9971.../692deb81..., engine environ clean.
