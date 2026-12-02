Stage 3 guards, same-tree comparison - branch helper-ipc-diet, 2026-12-02

WHAT THIS FILE SETTLES
The lane first claimed zero new failures against /tmp/opencode/guards-terminal-2.log, measured in
the MAIN tree at 04:11 while the stage-3 run ran in this worktree: a cross-tree comparison. Its name
list was built with grep ^FAILED, which misses SUBFAILED lines. Redone same-tree: both logs parked
here, both flakes isolated, the subtest class included.

THE RUNS (both in /mnt/srcds/Strata-wt-helper-ipc; CPU-only - no boots, no GPU, nothing on :8009)
  command: python -m pytest tests/terminal -q --continue-on-collection-errors
  same-tree baseline  same-tree-baseline-tests-terminal-at-72094c94ca.log  886.21 s  sha256 4e0b07f25e51672d
    Worktree at HEAD 5d6540b0ac with the lane's 10 bench/ab-v0210/rpcprof files removed. All 10 are
    new since 72094c94ca (git cat-file -e 72094c94ca:<path> finds none), and the stage-3 commits
    touch nothing else: git diff --name-only 72094c94ca HEAD = the 9 tracked bench/ab-v0210/rpcprof
    paths (the 10th, validate-arms3.py, was untracked). So the suite saw 72094c94ca content. The
    files were restored byte-for-byte afterwards, all 10 sha256-checked against the pre-removal capture.
  stage-3 side        stage3-side-tests-terminal-at-5d6540b0ac.log        871.70 s  sha256 f49fcb3b012bc9b9
    HEAD 5d6540b0ac with the lane files present. The two logs are separate runs, not copies:
    different md5 (3d19eac3 vs 51e91cdf), 128 differing lines, different wall clocks.

RESULT
  counts, both runs: 72 failed, 2958 passed, 86 skipped, 16 errors, 219 subtests passed
  failure name sets: 72 entries each, byte-identical - failed-test-names-same-tree-baseline.txt and
    failed-test-names-stage3-side.txt share sha256 96e2afd2771deb75. comm both ways: 0 new, 0 gone.
  VERDICT: the stage-3 lane introduces no test failures. Same-tree, artifact-backed.

THE TWO SIGINT-TIMING ENTRIES THE REVIEW NAMED
  FAILED tests/terminal/test_bench_term_0213_qatui.py::TermEndsTheEngine::test_sigint_while_the_benchmark_runs_stops_the_engine
  SUBFAILED(signal='sigint', quiet=False) tests/terminal/test_runtime.py::RuntimeTests::test_foreground_jsonl_emits_ready_and_stop_without_human_stdout
  Both entries are also in the same-tree baseline (1 each in
  failed-test-names-same-tree-baseline.txt), and each run has exactly 1 SUBFAILED line. They are
  pre-existing flake-class in this worktree, NOT lane regressions. My first report was wrong twice:
  it counted them as new because it compared across trees, and it saw only one because it grepped
  ^FAILED. The subtest-count difference (219 vs 220) is that entry moving between pass and fail.
  isolation-retest-both-sigint-flakes.log, 3 runs each on a quiet machine, 6/6 green:
    qatui   1 passed in 0.29s / 0.32s / 0.29s
    runtime 1 passed, 3 subtests passed in 3.99s / 4.00s / 3.98s
  Flake-class confirmed: they appear only under full-suite load, never in isolation. Reported, kept.

WHAT THE CLAIM DOES NOT COVER (so nobody over-reads it)
  The 72 failures and 16 collection errors (no textual module installed) are pre-existing and this
  lane fixes none of them. apps/host npm test was not run in this round: no file under apps/ is
  touched by it. image_format per arm is a BOOT check the suite cannot make - see
  run/stage3-pin/README.md, per-arm boot expectation, for the window that does it.
