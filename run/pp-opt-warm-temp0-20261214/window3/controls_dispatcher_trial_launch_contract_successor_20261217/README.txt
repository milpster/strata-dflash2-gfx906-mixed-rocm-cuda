Controls-only dispatcher revision — offline review, DO NOT RUN

The historical eight-arm route was not modified. The separate revision fixes the three literal control IDs and order, five graded legs, 15 sends total, zero retries, no substitutes, and no speed threshold. The mock suite exercises the pinned runner and grader with simulated operational callbacks. No live host adapter or CLI is installed.

The operator_local_record gate binds exact bytes and scope, not authorship. It requires authorship_proven: false and the exact risk_acknowledgement: "The operator accepted that a locally written record cannot prove who approved it." It carries this into preflight, initial-stop and final verdict evidence. unavailable refuses with ReleaseGateUnavailable. Signed, cryptographic, superseded operator_stopped and other kinds refuse with UnsupportedReleaseGateKind.

Preflight recovery binding receives only a separate output-path object with an inert stop member. Its hooks are returned by the owner binding, not installed on a module it can retain. The raw stop is resolved by path and digest, not by giving the adapter the baseline module. Calling either a retained preflight stop member or a stop in the wrong phase raises StopPhaseRefused. Completing the final checks does not unlock the stop: the unchanged guard must invoke its private standalone callback. That callback must successfully persist the preflight receipt, and a positive signal budget must remain. The signal gate permits the initial stop once; only after it begins may arm teardown run in the measurement phase and bounded recovery stops run inside the guard's single checked recovery. Checked restore and Swift completion are separate verdicts. Required evidence write faults leave the run unclosed.

The preserved uppercase ARM_03_PIN_APPROVAL.json is historical; it is not usable for the staged executable or this manifest. A new detached record needs an independently attributable approver_id and verifiable approval_source_ref for the exact approval text, staged engine path and frozen manifest. The atomics field records a requirement, not authority granted by the quote. No identity or verifier has been invented.

The frozen controls_manifest.json is kept byte-for-byte to preserve its manifest pin and the original offline review record. Its embedded offline_review dispatcher and mock_suite hashes describe the original 40-test revision, not the current files at those paths. Use this directory's SHA256SUMS for the current dispatcher, suite and logs. The historical pins and the current inventory are not release authority.

After saving the preflight receipt, the dispatcher uses one clock reading to check the budget and fix the absolute initial stop/drain deadline: the earlier of that reading plus the initial bound and the measurement deadline minus the first-arm bound. After validating the stop phase, it checks again at the raw signal boundary. The signal timeout must be positive with five seconds still reserved for drain sampling; it is never extended by a later clock read. An exhausted budget there raises StopPhaseRefused without signaling, starting recovery or writing an initial-stop receipt. The preflight receipt remains.

This package has release: false. The draft and all live actions remain held; this repair does not release anything. The repair needs independent review and integration with a fresh observed-generation fence before any live stop or restore. Do not use the old 54af717a tuple as a fallback. The controls adapter requires explicit restore hooks and rejects the historical engine digest; the test digest is a mock, not a fresh observation or an approved replacement. A live package still needs independent review, a designated owner and reviewed pinned host binding with enforceable bounds, exact released arm configs and prerequisite pins, the quiet same-build tuned comparator and table, a verified arm-pin record and a separate pinned local release record. The gate has to bind the final manifest, owner, literal order, operations, cutoff, reserve, 15 total requests, 5 per arm and zero retries. Chat, mocks and this checksum inventory do not release the block. Mocked evidence is not serving qualification. No evidence tap was built.

Previous focused result: exit 0, 40 tests in focused_controls_dispatcher.log. Initial 34-test failure and intermediate 39-test pass logs are also preserved. No live stop, boot, probe, request, GPU operation, build or Git index change.

Stop-phase repair command: set -o pipefail; /usr/bin/python3 -B ./test_controls_dispatcher.py 2>&1 | tee ./focused_controls_dispatcher_stop_phase_repair.log
Exit 0; 43 mocked tests in 29.090 s. All three early-stop regressions assert StopPhaseRefused, zero stop signals, no checked recovery, and no receipt write.

Final stop-phase repair command: set -o pipefail; /usr/bin/python3 -B ./test_controls_dispatcher.py 2>&1 | tee ./focused_controls_dispatcher_stop_phase_final.log
Exit 0; 45 mocked tests in 32.741 s. The final run also verifies refusal if writing the preflight receipt consumes the stop budget, and refusal of the historical restore engine digest.

Absolute stop deadline command: set -o pipefail; /usr/bin/python3 -B ./test_controls_dispatcher.py 2>&1 | tee ./focused_controls_dispatcher_absolute_stop_deadline.log
Exit 0; 46 mocked tests in 29.225 s. The new injected-clock case advances past cutoff after the post-receipt budget check and verifies StopPhaseRefused, zero stop signals, no checked recovery, a saved preflight receipt and no initial-stop receipt. All earlier logs are preserved.

Trial isolation successor — offline only, DO NOT RUN

Derived from accepted inventory f32a5e45a0ee012e445d04de4af4b4febfc5c6e7224b46426ba3f1bf4ea147d2.
Exact copy set, each checked against its accepted SHA256SUMS entry before any edit:
83bafc4904ab4987b16422289a82bc8f0ca2942cf477b04677e8aa1d12d3a09d  README.txt
4f1732bee4c91e8a0629488ce30a7ab77a6df0458ceb1832dbc22bdb659a5e78  controls_dispatcher.py
46b04db5bee3091dfd0879ed21e4146ce487a666bb94858cc9236eef0e5ef78f  first_mock_attempt.log
351978488c3bbfeca8493638d0ef0e5c1be92105db663599530568ceaa8499c9  focused_controls_dispatcher.log
0bf2c5d852164a699ffa18d651363fb8196457f50f8d8a35970d9221bdf36ca7  focused_controls_dispatcher_absolute_stop_deadline.log
60134d855eb663c75875093e89a9ca000e9a749847d1ef0e5726dc129a12fc54  focused_controls_dispatcher_stop_phase_final.log
524851eefa83fe0ab59f5da25bb3e87b5bfb17541df633b7954af1b51f895327  focused_controls_dispatcher_stop_phase_repair.log
58610e8343ca94e83ead659d4975af09eef6743bf401d6e5d2705e0b3ce847fa  previous_39_mock_run.log
dcfa99ae347bb8d59d5b27879694cf9f14bf3cc27d923010706b2076b5030bb4  private_controls_binding.py
66c4f3a7fa02a7ed627f867fe045d79cba405506361d4b7a0219624efd561626  test_controls_dispatcher.py

The unlisted acceptance_rerun_controls_dispatcher.log stays in the accepted revision. The observed tmpxgs1fpw5/ fixture was not copied; no unlisted files, directories, or caches were copied. The accepted SHA256SUMS was read, not copied. This successor has its own SHA256SUMS.

The accepted binding source line 84 is the frozen build_variant_config call. The trial socket overrides follow it immediately. The trial binding has explicit state and lock fields and no production launcher fallback. See ISOLATION_REQUIREMENTS.txt.

arm_configs/ contains the three re-pinned offline configs generated from the frozen manifest entries and pinned runner. Their SHA-256 pins are in this successor inventory. No released arm configs existed in the frozen manifest; these files do not release it, install a live adapter, or provide Arm 3 comparator evidence. The copied dispatcher and frozen manifest remain unchanged.

Successor validation: set -o pipefail; /usr/bin/python3 -B ./test_controls_dispatcher.py 2>&1 | tee ./focused_controls_dispatcher_trial_isolation.log
Pipeline, Python and tee exited 0; 50 mocked tests passed in 35.524 s. The suite ran only in this successor.
ISOLATION.diff compares the source, tests and notes with the accepted snapshot and each new arm config with the corresponding accepted transform. The test log and regenerated inventory are validation evidence, not source changes.

Trial launch contract successor — offline only, DO NOT RUN

This successor supersedes the accepted dispatcher inventory f32a5e45 and its
46-test offline acceptance. It changes controls_dispatcher.py, so it requires a
fresh independent acceptance rerun. The accepted revision and the prior trial
isolation successor (88cc03de) were not modified. All 16 listed files from the
prior successor were copied and verified before editing; no unlisted content or
source SHA256SUMS was copied. The frozen manifest is still 2b69494d, release false.
The earlier statements above that the dispatcher is unchanged describe the prior
successor, not this one. Nothing here enables a live window or authorizes an owner.

The restore-v3 validator's ruling is that these are different routes. The
controls route uses run/trial-spill40.lock. Restore v3's five-leg draft legitimately
uses run/trial-spill40-supervisor.lock; do not rename it or accept it here. Both
that name and five_leg_workload are explicitly refused as route confusion before
any arm launch, signal or POST. ISOLATION_REQUIREMENTS.txt is the binding contract.

The dispatcher pin-validates all three plans and requires a capture-only
capability handshake before the stop guard. Actual launch validates the effective
config and exact command again; each arm owns a single generation and tears down
only that generation. No production stop script or legacy stop-marker contract
is used. There is no host transport or installed signal worker. A disk change
cannot retrofit the running supervisor; missing accepted in-process participation
is SUPERVISOR_GENERATION_HOLD_UNAVAILABLE and refuses before initial delivery.

Initial delivery is one-shot. The original controller records prepared, possible
and result receipts in OUT/records, fsyncing the file and its containing directory
for each durable publication. It also syncs newly created output ancestors and
persists checked recovery entry. The worker invokes the deadline fence while
holding the captured generation. Its NOT_SENT refusal does not open recovery;
DELIVERED and DELIVERY_UNKNOWN open exactly one checked recovery in that guard.
A replacement process holds on existing output, even if a receipt is missing or
ambiguous, and cannot signal, recover or take ownership from a prior journal.

Recovery uses independently budgeted drain, optional second read-only drain,
launch, five individually capped health probes with measured spacing, verification,
completion and journal stages. No second signal or historical non-launch helper.
The worker must leave child signaling to the supervisor's native shutdown logic.
The caps include 1620 seconds for five probes and their four gaps, plus 60 for
completion, and reject an insufficient reserve before the guard. Tests exercise
only captured transport, an injected clock and mock signal/recovery workers.

Offline verification
First run: pipeline=1 python=1 tee=0; 64 tests in 33.051 s; 16 failures and one error. Corrected a recovery binding variable collision and preserved the existing preflight refusal class for dangling output.
Final run: pipeline=0 python=0 tee=0; 64 tests passed in 32.778 s. Command: set -o pipefail; /usr/bin/python3 -B ./test_controls_dispatcher.py 2>&1 | tee -a -- focused_controls_dispatcher_trial_launch_contract.log (log newly reserved).
DISPATCHER.diff projects only controls_dispatcher.py against the untouched accepted revision. The prior ISOLATION.diff is historical. The new trial modules and tests are inventoried separately.
