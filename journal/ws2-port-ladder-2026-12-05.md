# WS2 port validation ladder - the runbook (2026-12-05)

The v0.2.20 port (branch port-0220, merge 8acce7a252 + the follow-ups) is judged by this
ladder. Owner: the parent session alone (boots, GPU, :8009). Every rung: exact command,
the gate, the evidence path. Nothing runs before the fixer lane reports the build pair.

Inputs to be filled by the fixer's report: PORT_BIN (build dir), PORT_SHA (engine sha256),
PORT_HELPER_SHA (helper sha256).

## Rung 0 - the build record (the fixer's, verified by the parent)

- ldd trio EXACT: libhipblas.so.2 + libamdhip64.so.6 -> /opt/rocm-6.1.0/lib;
  librocblas.so.4 -> /home/srcds/rocm-gfx906-xnack/lib. Anything else = misbuild, stop.
- strings keep-set: dflash markers PRESENT, STRATA_PREFILL_ATOMICS ABSENT.
- The gemm.cu hipblaslt_ext guard (HIPBLASLT_VERSION_MAJOR >= 100500) must NOT activate on
  ROCm 6.1.0 (the fixer's PORT-NOTES verdict, re-checked by the parent on the source).

## Rung 1 - boot + READY + smoke (prod-down; :8009 only; the box rule, not the plan's 8019)

- stop-prod (its own invocation): bash stop-prod.sh, then check-quiet.sh.
- boot via the A/B harness (arm B, one shape - use pp8k for speed):
  PORT_BIN=... PORT_SHA=... PORT_HELPER_SHA=... \
    bench/ab-v0210/rpcprof/run-ws2-port-ab-window.sh boot pp8k B
  (diag_boot: PAIR RULE enforced, sha guards, health 200, fresh cache, trial sockets)
- smoke: the leg IS the smoke (one real 44 kB prefill + 512 gen through the port pair):
    .../run-ws2-port-ab-window.sh leg pp8k B
  The ARM IDENTITY GATE refuses unless the live trial pair matches the port shas.
- STOP on: boot fail, READY fail, smoke fail, or a non-clean health path. This rung is the
  FIRST EXECUTION of the never-run merges (PORT-NOTES:404 carried forward) - any failure
  here is a merge defect, not a measurement variance.
- stop-arm: .../run-ws2-port-ab-window.sh stop-arm pp8k-B, then restore-prod.

## Rung 2 - DFlash2 draft-acceptance (from rung 1's evidence)

- The per-request summary line "drafts accepted N of M, 6 checkpoints help...".
- Gate: the line PRESENT on every pass and the rate in the champion's band (65-76% on the
  WS0 shapes; the compare script flags < 20% or absent = COLLAPSED).
- Evidence: the window elogs + compare-ws2-port-ab.py's acceptance section.

## Rung 3 - the device-free suites (no GPU state needed; prod may stay down)

- PAIR=lane sh tools-port/lane-tests.sh <BUILD>   -> 47/47 (5 exit-77 device skips)
- default pair                                   -> 43/43 (2 skips)
- Run from the worktree; record the logs the script writes under its LOGS dir.

## Rung 4 - the server tests (the ported tree's terminal/serve)

- The pinned invocation (the committed CI runner, tools/check: step_pytest("py-serve",
  ["terminal/serve"], cwd=TERMINAL); the 0.2.18 port's PORT-NOTES 94/6 came from this):
  run from the worktree, .venv/bin/python -m pytest terminal/serve/
  (cwd = the worktree's terminal/ dir; the docstring form is python -m unittest
  serve.test_server -v, but the suite-level run is pytest, matching the CI matrix).
- Target 94 passed / 6 failed with THE SAME 6 (they fail on clean upstream -
  test_dflash_engine_args.py mocks a gone name). A NEW failure = a port regression, stop
  and inspect. CI timeout for the job: 1800 s (the local run should be far under).

## Rung 5 - the quality KL gate (both runs fresh, prod-down, :8009)

- REF (champion engine): .venv/bin/python tools/quant_quality.py run \
    --config bench/ab-v0210/rpcprof/out/ws2-quality-20261205/quality-ref-champion.json \
    --out bench/ab-v0210/rpcprof/out/ws2-quality-20261205/REF.tsv
- RUN (port engine): the same config with exe swapped to the port build -> RUN.tsv.
- Gate: quant_quality.py compare REF.tsv RUN.tsv -> top-1 100%, KL 0.00000 where bitwise;
  document intent-to-differ for own-MMQ paths (the port carries the same own-prompt-kernel
  stack, so expect bitwise on unchanged kernels).
- ids file: data/quant_quality/v1/set.ids.json (byte-identical to the merged tree's copy).

## Rung 6 - the two-arm A/B (the WS0 protocol, gates = the WS0 floor)

- Per shape (pp8k pp80k tg120k tg200k) per arm (A champion, B port): boot, leg, stop-arm -
  each its own invocation, fresh cache per boot, env -u SEVEN leak vars, cold gate
  machine-asserted (0 reused).
- BOOT ORDER (the oracle's WS0 ruling, adopted): ALTERNATING - A,B on the first two shapes,
  B,A on the last two (the WS0 window booted A first every shape, confounding arm with
  time-of-day; do not repeat that design). Concretely: pp8k A,B; pp80k A,B; tg120k B,A;
  tg200k B,A.
- THE RE-RUN RULE (the oracle's): the floor is an OBSERVED MAX on n=1 pair per shape, NOT a
  bound (per-shape: pp8k 1.10%, pp80k 0.22%, tg120k 0.22%, tg200k 0.08%; dTG <= 0.6%). Any
  cell whose |delta| lands inside 1.5x its own per-shape floor is NOT a win or a loss - re-run
  that cell (both arms, fresh boots) before calling it. Only cells outside 1.5x (or cells
  that repeat on re-run) are verdicts.
- Analyze: .venv/bin/python bench/ab-v0210/rpcprof/compare-ws2-port-ab.py
  (the A/B table vs the floor dPP >= -1.1% / dTG >= -0.6%, the promote rule: neither axis
  more than the floor BELOW baseline; DFlash2 acceptance; cross-arm shas REPORTED; memory
  beside speed).
- Confounds recorded before the window (the driver's confounds phase) + named per boot.
- restore-prod after every window; verify the champion pair shas (the harness asserts).
- REGIME DISCLOSURE (the oracle's B3, carried): the A/B protocol's requests are greedy but
  the server runs thinking anyway (the [OI] chat path, serve/server.py:5746-5749) - every
  report from this window labels the regime 'greedy, thinking on', not 'temp 0, thinking
  off'; the comparison is valid (both arms share the regime), the label must be honest.

## Verdicts and records

- Promote-only rule: the agent promotes NOTHING. The ladder produces evidence + this
  journal; the operator decides the adoption (their parked decision).
- The old pin + config stay (the frozen champion tuple) for one rollback window - already
  in place (CHAMPION.json records the rollback tuple, live-tested 12-05).
- Evidence root: bench/ab-v0210/rpcprof/out/ws2-port-ab/ + out/ws2-quality-20261205/;
  this journal is committed under journal/.
