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

## Classes 2-6: pending sections
