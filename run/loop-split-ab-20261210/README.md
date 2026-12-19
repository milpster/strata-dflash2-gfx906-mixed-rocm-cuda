Offline split-30 vs split-32 loop A/B package, 2026-12-10
DO NOT RUN the live commands until the operator sends READY TO RUN after Oracle
approval and the Prod-model review. This package was staged offline only.

What is staged
  /mnt/srcds/Strata/run/loop-split-ab-20261210
    pins/loop-two-pass/rpcw-hip/strata (real byte copy of build-looped/strata)
    pins/loop-two-pass/rpcw-cuda/strata-expert-helper (real byte copy of the shipped helper)
    adapter/ckpt_final.safetensors -> loop-window adapter (021b46c8...)
    arms/split-30/config.json, arms/split-32/config.json (symlinks to the tracked fixtures)
    runs/ (empty; one distinct out and cache per run)
    evidence/ (sha256, split proof, audit proof, config diff, A1 identity, restore proof)
    PINS.json
  tracked fixtures in this worktree:
    bench/conv-cache-window/split-ab-20261210/{configs,run_arm.py,COMMANDS.md,README.md,PINS.json}
  The run-directory PINS.json (/mnt/srcds/Strata/run/loop-split-ab-20261210/PINS.json) is
  the file preflight reads (run_arm.py:67: PINS_FILE = PACKET / "PINS.json"); the worktree
  copy is documentation only, so a future copy cannot silently swap them.

One final artifact for both arms
  engine 5d3cfab21a8b68eb75ffbd98723eb8df80d279caa50a0c3c1d9d746ead9586ae
    (looped two-pass build, branch looped-two-pass, source tip 8d5e967d1b). The unrelated
    PIN-SHAS.txt entry describing restore engine 54af717a... and its helper is not this build.
  helper bd0e997180003f667977991aa6f65c7425c3693608b350e81955ffb58aff745b
  adapter 021b46c882468bd623b81a887ebd3ed2dcbc4c3a00a53e1ebb3b7c1d21230602
  Both configs use the same staged bin and adapter; only layer_split, log and the
  cache-dir placeholder differ. The runner replaces the placeholder with each run's
  own --out/window-cache.

Split and audit reach the engine
  layer_split 30/32 -> serve/server.py layer_split_value -> engine_args appends
  --layer-split 30/32. The args contain no --layer-split, no --split-skip-if-fits,
  no split_skip_if_fits and no --peer-device, so auto placement cannot override.
  STRATA_LOOP_PLAN_AUDIT=1 is in both config env blocks; serve/server.py child_env
  copies config env into the engine environment. No shell export is used.

Known gaps to keep visible
  - The reviewed runner has no --config flag. run_arm.py is the smallest adapter:
    it scopes the arm config to prepare_window() only, so the stop/restore path keeps
    the production CONFIG. No runner source was changed.
  - leg.json alone has no engine token IDs, and the final-park .sess holds
    prompt(75976)+gen0 only; the terminal id is not stored. Terminal-id parity now
    comes from the solo trace: four S parity boots run a project-owned mirror of
    the served work directory that differs by one btrace line in the solo T reader,
    and read_solo_trace.py gates the ids against the one finished S leg. Three
    comparisons (30-30, 32-32, 30-32) must be identical, terminal-id identical and
    carry matching engine/helper/adapter pins; each A1 leg then needs --solo-parity
    with those JSONs. Runtime parity is proven only by the live comparisons; the
    .sess compare corroborates prompt+gen0 only. Do not run A1 on stored IDs alone.
  - The prior looped-two-pass pin engine (800ab762...) differs from the requested final
    build; it is recorded as DO NOT USE in PINS.json.
  - No live health, identity, timing or audit evidence exists yet. The offline safety
    selftest is evidence for the stop/restore obligations, not a simulated live pass.

Not changed
  No production file, config, helper, launcher, serving route, speed gate or 12-hour
  benchmark is changed. No helper timing patch. No model/cache copy; the engine and
  helper are regular byte copies under pins/, the adapter is reused by symlink.
  The staged binaries sit inside pins/loop-two-pass, so the runner's realpath
  containment check passes without weakening it.


Helper-wait diagnostic replay (2026-12-10, staged, never timed)
  run_arm.py --helper-wait-diagnostic <capture-staging> [--helper-wait-capture] replays
  the A1 request once on the v3 probe engine (5eea5359...) with the shipped helper
  (bd0e9971...) under the staged nsys shim and the fixed-T=2 adapter (021b46c8...).
  STRATA_HELPER_WAIT_TRACE is set by the adapter for that window boot only; exporting
  it in the invoking shell is refused, as are --legs, --solo-parity and
  --solo-trace-mirror. The mode forces one repeat and is never a speed or parity source.
  Exact command, pre-stop checks, the disk rule (the adapter computes 20 GiB floor + park
  + copy drift, the largest of the newest four .sess, + 6.6 GiB copy + 8.0 GiB reserve
  at preflight; measure park and free space, commands in COMMANDS.md G), the report location
  under evidence/, and the shim-case manual restore fallback are in COMMANDS.md G.
  Accepted A1 replay source: run/loop-window-20261210/window-gate-4/records/A1/leg.json
  (sha256 0431e1937a70f2020cc159aebda9b5a1e90311aa085b5b28e122697ff3acf3d2; payload
  1f0707..., prompt 154734, completion 617); PINS.json carries this path and file hash in
  the later pin pass.
  Clean six runs: use the settled disk model in COMMANDS.md, "disk, clean six runs".
  Measured there: one S run's records 2.15 GiB and window cache 2.23 GiB (4.38 GiB); one
  A1 run's records 3.20 GiB and window cache 3.36 GiB (6.56 GiB); the four newest
  production .sess a new run copies as its park 10.35 GiB today (9.90 this morning is a
  lower bound, not a safe figure); free space 107.61 GiB.
  Planned composition 4 S + 2 A1:
    20 + 4 x 4.38 + 2 x 6.56 + 10.35 = 60.99 GiB today.
  Worst case all six A1: 20 + 6 x 6.56 + 10.35 = 69.71 GiB.
  With the between-runs removal and one retry allowance: 60.99 + 6.56 + 10.35 = 77.90,
  about 78 GiB. Without the removal (all six A1, six parks): the code computes 121.44 GiB
  from the unrounded bytes; the park-rounded-to-10.35 variant is 20 + 6 x 6.56 + 6 x 10.35
  = 121.46, about 121 GiB. Free space 107.61 GiB fits 78 but not 121.
  Both disk gates are implemented and delete nothing: --campaign-precheck refuses the
  campaign before the first run, and the per-run gate refuses on floor + park + copy drift +
  copy 6.6 (measured plus a copy-time margin) + capture reserve 8.0 (explicitly unmeasured)
  + the window caches actually present. The only built pruning is --max-captures
  (default 4). The between-runs safety-copy removal is required operating procedure
  (COMMANDS.md B and G), not an automatic prune step. Recompute every term at preflight;
  never copy these figures forward.
  Expected length 16 to 22 minutes (the A1 replay alone is 10.2 min). The capture controller
  starts before the request is sent; a missed marker ends at the leg or the stated timeout
  and the restore still follows.
