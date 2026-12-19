# G2 failures investigation 2026-12-01 (swift subagent, read-only run)

Scope: the 70 G2 failures + 16 collection errors of tests/terminal on the port worktree
/mnt/srcds/Strata-wt-helper-ipc (dcc35064f4), carrier-identical set (parent-verified).
Method: full re-run (python3 -m pytest tests/terminal -q --continue-on-collection-errors
--tb=line -rf, 1032.57s, 70 failed / 2959 passed / 86 skipped / 16 errors / 220 subtests -
counts reproduced exactly [M]), per-class minimal repros, code reads, git blame.
No source edits made.

## Class 1 - Production parity failed (31 tests: test_window_pair 30 + test_performance_window::test_private_trim_and_control 1)

Root cause [M]: the checker tools/mixed_gpu/helper_ab.py:check_arm_pair hardcodes the engine's
per-request helper timeout to 100 ms in two rules:
- rule 5, tools/mixed_gpu/helper_ab.py:306-307: prod carries expert_helper_timeout AND
  on["expert_helper_timeout"] != 100 -> "the engine's 100 ms per-request helper timeout is not preserved"
- rule 5b, tools/mixed_gpu/helper_ab.py:313-316: on has expert_helper_socket AND
  on["expert_helper_timeout"] != 100 -> "ON configures a helper socket but expert_helper_timeout != 100
  (the engine would run its 20 ms default: the run-2 death)"
This box's live prod config /mnt/srcds/Strata/prod-config-swift15-dflash-w4-q4_0-mixed.json:79 carries
"expert_helper_timeout": 10000 (the "patient helper" retune, commit a843593fc1 2026-11-06; carrier
7f68dd9db7 line 79 identical [M]). window_pair.py:16 reads it via STRATA_PROD_TREE=/mnt/srcds/Strata,
prepare() -> derive_arms (faithful copy, arms stay == prod) -> check_arm_pair aborts -> window_pair.py:146
ValueError. 28 raise directly (27 window_pair + 1 performance_window); 3 are collateral:
pytest.raises(match="artifact"/"already set"/"approved L6 sweep set") caught the parity ValueError instead
(test_window_pair.py:140,165,187) [M]. Repro verbatim:
ValueError: Production parity failed: ["the engine's 100 ms per-request helper timeout is not preserved",
'ON configures a helper socket but expert_helper_timeout != 100 (the engine would run its 20 ms default: the run-2 death)']

Rule 5b's real purpose (run-2 death) is refusing a socket arm that runs the engine's 20 ms DEFAULT, i.e.
refuse timeout missing or 20 - not pinning 100; rule 5 (arms == prod value) already passes. The 100-pin
came with the harness itself (b56d88d44c 2026-11-02) and was never updated when prod moved to 10000.

Classification: CODE DEFECT (stale hardcoded expectation in the local harness checker, carrier-inherited;
not a port-branch regression, not an env gap).

Fix (patch sketch, tools/mixed_gpu/helper_ab.py):
- 306-307: drop the ==100 pin (rule 5 at 301-305 already keeps both arms == prod's value);
- 313-316: replace != 100 with: refuse only when the timeout is missing or <= 20 ms (the actual run-2 shape).
  Tests at test_helper_ab.py:357-360/384-393 (assert 100 + the 20ms-refusal) need the same update
  (they are in the collection-error class-5 file, currently never run).
Value: HIGH - 31/70 (44%) of all failures, restores the window_pair gate on this host.
Risk: LOW-MED - touches the run-2 safety gate; keep the missing/20ms refusal so the guard stays real.
Green: +31.

## Class 2 - textual missing (39 items: 13 collection errors + 11 direct call-time failures + 2 indirect lifecycle failures + the 13 collection-error files)

Root cause [M]: the pyenv python 3.11.9 that runs pytest (/home/srcds/.pyenv/shims/python3 -> /home/srcds/.pyenv/versions/3.11.9/bin/python3, pytest 9.0.2) has no textual; the main-tree .venv lacks it too (its bin/python3 is the same pyenv binary). The package IS a declared runtime dep: requirements-monitor.txt:2 pins textual==8.2.8 ("Optional terminal monitor only"); setup.py:3899 installs it with the Terminal. Import sites that abort: strata_cli/launch/screens.py:18, strata_cli/launch/app.py:17, strata_cli/monitor.py:13.
- 13 collection errors (module import): test_launch_monitor, test_launch_speed, test_launch_tui, test_launch_tui_walk, test_mixed_vendors, test_monitor_classic, test_monitor_help_0213_qafix, test_overview, test_tui_stress_screens, test_tuiqa_launch, test_tuiqa_monitor, test_tuiqa_wizard, test_update_notice.
- 11 call-time failures (runtime import of screens/app/monitor): dsv41_own_files 4, drafting_hardware 2, drafting_switch 1, launch 1, tui3 1, tuiqa_browser 1, monitor_bundle 1.
- 2 indirect: lifecycle_matrix test_monitor_quit ("the monitor did not stay up (is Textual installed here?)", message from tests/terminal/lifecycle_matrix.py:700) and test_monitor_killed (ProcessLookupError - the monitor child died at import).
The G2-record split "24 at call" counts tb-line occurrences, not ids [D].

Classification: ENVIRONMENT.
Fix: python3 -m pip install textual==8.2.8 (pip 26.0.1 in the same interpreter; version resolvable on PyPI). No source touched.
Value: MEDIUM-HIGH - unblocks 13 errored files (317 def-test entries) + 13 failed tests; the TUI/monitor logic they pin is otherwise untested on this host.
Risk: LOW - pinned pure-python dep into a user pyenv; does not touch the serving lane.
Green: +24 failed (11 direct + 2 lifecycle + the 11 that surface at collection... see table) and all 13 collection errors clear.

## Class 3 - build-artifact path assumptions (11 tests: review_performance 10 + switch_pair 1)

Root cause [M]: tools/mixed_gpu/performance_window.py:43 PROTECTED = runtime.WORK / "build-mixed-gpu/nmse-tooling1/parent-build1-protected-before.sha256" with runtime.WORK = tree root (recovery_window.py:26 parents[2]); pins() reads it unconditionally at performance_window.py:542. Every test that builds a (even fully synthetic) window calls perf.pins() (tests/terminal/test_mixed_gpu_review_performance.py:93) -> FileNotFoundError: .../Strata-wt-helper-ipc/build-mixed-gpu/nmse-tooling1/parent-build1-protected-before.sha256 (10 ids: clean + 9 corruptions). The artifact was captured ad hoc during the nmse-tooling1 window (only sha256sum -c consumers exist: build_p2_diagnostics.sh:24, build_quantizer_diagnostic.sh:26 - no writer in-tree) and exists NOWHERE on this box (find: no nmse-tooling1 dir; the main tree keeps binaries under v0210//v0215/, not in build-mixed-gpu/). The file's own neighbors already use the right pattern: skipif not runtime.EV/"ppc2-perf-status.json" (test lines 154,178) - the pins-dependent tests lack an equivalent guard.
test_switch_pair: same family - switch_pair.py:100 check_assets requires WORK/build-mixed-gpu/rpcw-cuda/strata-expert-helper (executable); the worktree tree has only CMakeCache.txt there, the live one is /mnt/srcds/Strata/v0210/build-mixed-gpu/rpcw-cuda/strata-expert-helper.

Classification: BOX-SPECIFIC artifact + missing skip-guard (test defect, same pattern as window_pair's local-fixture skips).
Fix (pick one, both small): (a) generate the pin artifact in each test tree before the run: mkdir -p build-mixed-gpu/nmse-tooling1 && (cd build-mixed-gpu && sha256sum rpcw-hip/strata rpcw-cuda/strata-expert-helper > nmse-tooling1/parent-build1-protected-before.sha256) - requires the two binaries present in that tree (worktree lacks them); (b) add @pytest.mark.skipif(not perf.PROTECTED.is_file(), reason="protected pins artifact unavailable") to the 11 sites -> honest skips, zero coverage lost on hosts that do have the artifact.
Value: LOW-MED - these gate the AB2 window provenance; they cannot be meaningful without the real artifacts anyway.
Risk: (b) LOW (test-only, mirrors existing guard pattern); (a) LOW but the pins would be self-referential (sha of whatever binaries are present).
Green: +11 (as skips with (b)).
\n\n## Classes 4-6: pending sections
