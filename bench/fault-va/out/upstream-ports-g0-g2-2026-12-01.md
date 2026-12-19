# upstream-ports G0-G2 gate record 2026-12-01

Campaign: upstream-ports-2026-11-30 (branch fixer/upstream-ports-20261130 @ dcc35064f4, base carrier 7f68dd9db7
= afb8a50553 + 5 poolfix commits; poolfix marker ptr_guard_in_pool present [M]).
CPU-only scope: no boots, no GPU work, no :8009 contact, no sampler touches, no live server.py/run/ touches.

## G0 — build + pin (done 2026-12-01 00:29) [M]

| item | value |
|---|---|
| engine sha256 | 6e2b48f45d26fa2095c61909dd7d6f574d058fe7cab9b3a9a7a5f951a9bca70c (build-ports/strata) |
| pin | run/candidate-pin-20261201-upstream-ports/ (README.md, SHA256SUMS, rpcw-hip/strata copy, rpcw-cuda/strata-expert-helper symlink -> champion-pin-20261128 helper 9d16742d..., NOT rebuilt) |
| sha256sum -c SHA256SUMS | both OK [M] |
| fork push | fork fixer/upstream-ports-20261130 = dcc35064f4d55e6e5b28b8b88056fd0be2f8bf50 [M git ls-remote] |
| configure | machine facts + -DSTRATA_ENABLE_DFLASH2=ON -DSTRATA_HAVE_DFLASH2=OFF [M]; DEVIATION (one -D, champion-identical): CMAKE_HIP_FLAGS=--gcc-install-dir=/usr/lib/gcc/x86_64-linux-gnu/15 -isystem /opt/rocm-6.1.0/include — without it clang picks GCC-16 libstdc++ (present since 2026-11-20) and CMake's HIP compiler-ID dies (stl_iterator.h incomplete type); the champion build-poolfix cache carries the same pin; all cache flag keys then IDENTICAL to the champion [M diff] |
| build | ninja strata 79/79 exit 0 [M]; ninja -k 0 over all 379 edges: exactly 2 FAILED — tests/core/dflash_head_bf16_test.cpp, dflash_tap_collect_test.cpp (raw <cuda_runtime.h> test targets; byte-identical to carrier, never compiled in build-poolfix either — their .dir holds no objects) |
| ldd identity | WITH runtime env (LD_LIBRARY_PATH=/home/srcds/rocm-gfx906-xnack/lib:/opt/rocm-6.1.0/lib): hipblas2 + amdhip64 -> /opt/rocm-6.1.0/lib, rocblas4 -> /home/srcds/rocm-gfx906-xnack/lib — exact machine facts, identical to the champion control [M]. Bare ldd: both binaries (candidate AND champion build-poolfix/strata) resolve to /opt/rocm-6.4.4 — no RPATH either, the env is the gate [M] |
| tree identity | src/ include/ metal/ sycl/ byte-identical to carrier; diff = serve/ + setup.py + tools/test_setup_amd.py only [M] |

## G1 — serve + setup unit gates (port branch, worktree) [M]

Invocation: files are unittest.main() shaped -> `python3 <file>` from the worktree root. Files importing the
`serve` package (abort_sync, connection_deadline, context_overflow) need the repo root on sys.path: first bare
run exits 1 with ModuleNotFoundError: No module named 'serve' (invocation artifact, not a test failure); with
PYTHONPATH=$PWD all green [M].

| gate | command | exit | pass/fail | notes |
|---|---|---|---|---|
| test_abort_sync.py | PYTHONPATH=$PWD python3 serve/test_abort_sync.py | 0 | Ran 6, OK | StopKeepDrain family (P0) |
| test_server.py | python3 serve/test_server.py | 0 | Ran 372, OK (117.9s) | full incl. ReasoningCloseRetry, ForcedToolChoice (5559 seam pin), stop-keep, AnswerRoomSeam (P0) |
| test_stop_closed_pipe.py | python3 serve/test_stop_closed_pipe.py | 0 | Ran 5, OK | P0 bundle + cb27's test_restart_does_not_stop_the_successor |
| test_connection_deadline.py | PYTHONPATH=$PWD python3 serve/test_connection_deadline.py | 0 | Ran 4, OK (15.7s) | 99b1b27b18 (#4759) new file |
| test_ready_deadline.py | python3 serve/test_ready_deadline.py | 0 | Ran 10, OK (5.9s) | 89ef8456aa (#7060) new file |
| test_context_overflow.py | PYTHONPATH=$PWD python3 serve/test_context_overflow.py | 0 | Ran 6, OK | incl. 33cfc83aa8's fits_never_shortens_below_room |
| test_setup_amd.py | python3 tools/test_setup_amd.py | 0 | Ran 53, OK | incl. 3b8355b4b4's amended test_rocm_index_per_family |

G1 verdict: PASS — 456 tests, 0 failures [M].

## G2 — pytest tests/terminal (port branch) + carrier control [M]

| gate | command | exit | counts | notes |
|---|---|---|---|---|
| G2 plain | python3 -m pytest tests/terminal -q | 2 | 16 collection errors, 0 run | 13x ModuleNotFoundError 'textual' (env: textual not installed in this python 3.11.9; the main-tree .venv lacks it too) + 3x NameError 'os' (see classes) |
| G2 continue | python3 -m pytest tests/terminal -q --continue-on-collection-errors | 1 | 70 failed, 2959 passed, 86 skipped, 16 errors, 220 subtests (794.6s) | run to surface the real signal (no code/env change) |
| G2 carrier control | same command, scratch detached worktree at carrier 7f68dd9db7, removed after | 1 | 70 failed, 2917 passed, 128 skipped, 16 errors (827.3s) | attribution control [M] |

**Attribution: the two FAILED-test sets are SET-IDENTICAL — 70 shared, 0 port-only, 0 carrier-only (comm over the
sorted id lists) [M]. Zero G2 failures are attributable to the port campaign.** The port branch even runs 42 more
tests green (skips 128->86) — artifact-gated tests that skip in the bare scratch tree run in the worktree [D].

Failure classes (identical on both trees) with one-line diagnoses:
- 31x ValueError "Production parity failed: [the engine's 100 ms per-request helper timeout ...]" (test_window_pair
  +2 neighbors): launcher/config parity expectations vs this box's prod artifacts — carrier-inherited on this host.
- 24x ModuleNotFoundError 'textual' at test call + 13 at collection: textual missing in the env — environmental.
- 10x FileNotFoundError '/mnt/srcds/Strata-wt-helper-ipc/b...': bench artifact path assumptions (test_mixed_gpu_review_performance) — environmental.
- 4x argparse.ArgumentError --drafter conflicting option string: setup.py defines ap.add_argument("--drafter")
  TWICE — PROVEN carrier-inherited: git-show'd carrier blob and worktree setup.py abort identically under
  `--kv bogus` (carrier lines 10224/10245, worktree 10234/10255 — same duplicate, shifted only by the
  3b8355 hunk3 line offset). Carries test_setup_failure_words' docker-kv test ('fp16' choices line never
  printed because the parser aborts first).
- 3x NameError 'os' (test_build_toolchain/test_finish_window/test_helper_ab): 'import os' sits INSIDE the module
  docstring (file defect) — files byte-identical to carrier and to the main tree — pre-existing.
- rest (dsv41_own_files 4, no_acquisition 3, mixed_gpu_dflash_numeric 2, drafting/lifecycle/... singles): identical
  both trees; no port surface.

G2 verdict: RED on this box, but NOT a port regression — every failing id reproduces at the carrier [M].
Parent decision items if G2 must go green on this host: install textual, fix the 3 docstring-swallowing test
files, fix setup.py's duplicate --drafter, and resolve the window_pair parity expectations vs this box's prod
tuple. None of these is in the port diff; none was touched or iterated (parent rule: failures are data).

## Not run (kept apart per CONTRIBUTING)

G3-G7 (logprob TSV, sanity row, cold-fill, sustained, memory trail): GPU/parent windows — not run.
npm test apps/host: not in this agent's scope — not run. tools/test_gfx906_build_files.py: G2-side gate for the
6520778870 verify-only leg — recorded as not run here; it is the parent's pick in the build window.
