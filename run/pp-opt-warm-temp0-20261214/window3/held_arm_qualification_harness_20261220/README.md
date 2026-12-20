# Held-arm qualification harness (2026-12-20)

Self-contained offline-built operator harness for held qualification arms 03, 06, 07, 08, 09 and 10.
Nothing in this directory was executed against live production during the build. Live qualification,
production stop/restore, receipt minting and the graded ten-arm window are separate operator-approved steps.

## Files

| File | Purpose |
| --- | --- |
| hq_common.py | Shared frozen paths, pins, key loading, frozen package verification |
| hq_evidence.py | Fail-closed semantic verification of observations and arm-specific proof evidence |
| hq_prepare.py | Offline preparation of arm authorization and the two restore-approval templates/envelopes |
| hq_qualify.py | Approved qualification-window runner: restore approval use, arm boot, identity, probe, evidence, 20 s drain, restore |
| hq_mint.py | Post-review minting of signed qualification receipt envelopes after evidence/key/review verification |
| test_harness_offline.py | Offline mocked tests; no live access |
| README.md | This runbook |
| SHA256SUMS | Digests of the harness files above |

## Boundaries and invariants

- Frozen packages are read-only: combined_window_nine_arm_integrated_20261218 (admission.py, window_runner.py,
  trial-launcher.sh, SHA256SUMS) and combined_window_seven_arm_bindings_20261217 plus query_swizzle_extension_bindings_20261218.
- Frozen qualification configs stay byte-identical. Arm 06's runtime trial config derives from the frozen
  qualification config by adding literal STRATA_ROCBLAS_VERBOSE=1 and removing it from env_unset, relocating
  the engine log into the qualification output; the frozen source config digest remains the receipt hashes.config.
- The six independent pins (argv_env, assets, runtime_devices, observer, payload_scope, host_window_owner) are
  computed from static/local facts at prepare time and must be identical in authorization and receipt.
- Proposed qualification window ID: 20261220a1b2c3d4e5f60718293a4b5c ->
  /mnt/srcds/Strata/run/pp-opt-warm-temp0-20261214/window3/held_arm_qualification_20261220
- Proposed graded window ID: 20261220f1e2d3c4b5a69788796a5b4d ->
  /mnt/srcds/Strata/run/pp-opt-warm-temp0-20261214/window3/graded_ten_arm_window_20261220
- Key: STRATA_QUALIFICATION_KEY_HEX or owner-only file run/window3_operator_hmac_key_20261219.hex (0600, 64 hex).
  Never print or store the key. Every signing step verifies SHA-256(raw key bytes) against the root-owned
  commitment /etc/strata/production-window-hmac.sha256 before use.
- Restore approvals are separate for the qualification and graded windows, each bound to its own 32-hex window ID,
  output path and live production generation, and each one-use under run/.combined-window-approvals/<window_id>.
  The graded approval must use the production generation that exists after the qualification window's verified restore.
- Arm 07 device-gate bundle and arm 06 strict verbose per-dispatch witness require separately approved GPU/diagnostic
  runs and Oracle review before receipt minting. The operator delegated C3 human evidence review (arm 06 per-dispatch
  witness, arm 07 serving evidence, arm 08/09 request-1 semantic review) to Oracle/assistant on 2026-12-20; Oracle
  still reviews all evidence before any receipt is signed.

## Offline checks

Run from the harness directory with bytecode disabled. All tests are mocked/offline.

    PYTHONDONTWRITEBYTECODE=1 python3 -B test_harness_offline.py -v

Last offline run: 16 tests passed, exit 0. Tests cover frozen manifest/package verification and missing
binary refusal, 65-token probe count, all six qualification configs and arm 06 verbose derivation, frozen tuning
table, arm 06 witness/parity/log replay and refusal paths, arm 07 OFF/ON dispatch matrix/capture/runtime
validation and refusals, exact-mode and emitted-symbol proof validation and tamper refusals (OFF 78/ON 81 plus
hip_q2_zero symbol coverage, missing/unproved/wrong-count proofs, copied collector integrity sampling/executable),
the 81-symbol emitted mangled-kernel inventory and symbol-to-route mapping, raw
ShaderName slice/symbol-to-object/dispatch-id linkage refusals (including demangled symbol and id mismatch),
external input preflight refusals, authorization/pin recomputation, arm 03 observation
and probe-result refusals, response_ok checks, mint plan/execute atomic cleanup/commitment/review/key refusals,
graded restore early-signing refusal, README runbook updates, and engagement witness refusals.

## Ordered proposed live runbook

All commands below are proposed; each live phase requires explicit operator approval. Replace angle-bracket
placeholders with operator values. Never echo the key.

0. Operator confirms harness review (Oracle) and that prod is serving and no other window owns the lane.
   Check key commitment without printing the key:

       PYTHONDONTWRITEBYTECODE=1 python3 -B hq_prepare.py --check-key --print-plan \
         --qualification-opens <OPEN_EPOCH> --qualification-closes <CLOSE_EPOCH> \
         --expires-unix <EXPIRY_EPOCH> --generation <LIVE_GEN> --supervisor-pid <LIVE_SUP_PID> \
         --supervisor-start-ticks <LIVE_SUP_START> --out-dir <AUTH_OUT_DIR>

1. Prepare authorization and unsigned restore templates offline into a fresh directory under run/:

       PYTHONDONTWRITEBYTECODE=1 python3 -B hq_prepare.py --execute \
         --qualification-opens <OPEN_EPOCH> --qualification-closes <CLOSE_EPOCH> \
         --expires-unix <EXPIRY_EPOCH> --generation <LIVE_GEN> --supervisor-pid <LIVE_SUP_PID> \
         --supervisor-start-ticks <LIVE_SUP_START> --out-dir <AUTH_OUT_DIR>

   Review arm-authorization.json and qualification-restore-approval.template.json. The authorization does not
   release production; release=false and arm entries are limited to the qualification window.

2. Operator approves the qualification restore approval separately. Sign only the qualification restore template,
   with STRATA_WINDOW_APPROVAL_KEY_HEX set in the environment from the owner-only key file (or pass env securely)
   into a fresh directory, preserving the exact same authorization arguments and live production facts:

       PYTHONDONTWRITEBYTECODE=1 python3 -B hq_prepare.py --execute --sign-qualification-restore \
         --qualification-opens <OPEN_EPOCH> --qualification-closes <CLOSE_EPOCH> \
         --expires-unix <EXPIRY_EPOCH> --generation <LIVE_GEN> --supervisor-pid <LIVE_SUP_PID> \
         --supervisor-start-ticks <LIVE_SUP_START> --out-dir <QUAL_APPROVAL_DIR>

   Then set STRATA_WINDOW_APPROVAL_KEY_HEX in the execution environment only for the runner and confirm
   qualification-restore-approval.json is owner-only (0600), <=8192 bytes, bound to the qualification window ID/path.

3. Run the qualification window plan (no stops, no launches), arm order 03,06,07,08,09,10 as authorized:

       PYTHONDONTWRITEBYTECODE=1 python3 -B hq_qualify.py --plan \
         --host GUAM --expected-live-config /mnt/srcds/Strata/run/prod-config-fastest-on-record-6e2b48f4-9d16742d.json \
         --out /mnt/srcds/Strata/run/pp-opt-warm-temp0-20261214/window3/held_arm_qualification_20261220 \
         --graded-out /mnt/srcds/Strata/run/pp-opt-warm-temp0-20261214/window3/graded_ten_arm_window_20261220 \
         --window-id 20261220a1b2c3d4e5f60718293a4b5c \
         --restore-disposition <QUAL_APPROVAL_DIR>/qualification-restore-approval.json \
         --arm-authorization <AUTH_OUT_DIR>/arm-authorization.json \
         --arm /path/03_down_projection_default_control.qualification.config.json <AC44_SHA> \
         --arm /path/06_down_projection_table_on.qualification.config.json <AC44_SHA> \
         --arm /path/07_wave64.qualification.config.json <A0FE_SHA> \
         --arm /path/08_query_swizzle.qualification.config.json <D995_SHA> \
         --arm /path/09_query_swizzle_reduce12.qualification.config.json <D995_SHA> \
         --arm /path/10_lane_cell_on.qualification.config.json <D995_SHA> \
         --arm06-witness <APPROVED_WITNESS_JSONL> --arm06-parity <APPROVED_PARITY_JSON> \
         --arm07-evidence <APPROVED_GATE_BUNDLE_DIR>

   Before any stop, separately approved GPU/diagnostic runs must produce the arm 06 strict verbose witness/parity
   and arm 07 OFF/ON gate bundle in directories referenced above.

   Arm 06 witness/parity bundle (approved diagnostic run output, owner-only regular files tied to the same
   day/driver protocol and reviewed before use):

       --arm06-witness <APPROVED_WITNESS_JSONL>   # one JSON row per observed lookup/dispatch, request-1 bound
       --arm06-parity <APPROVED_PARITY_JSON>      # reviewed down parity record with offset/length evidence ref

   Arm 07 gate bundle (owner-controlled directory, no symlinks, files <=64 MiB each):

       <APPROVED_GATE_BUNDLE_DIR>/verdict.json
       <APPROVED_GATE_BUNDLE_DIR>/off_dispatch.json
       <APPROVED_GATE_BUNDLE_DIR>/on_dispatch.json
       <APPROVED_GATE_BUNDLE_DIR>/parity.json
       <APPROVED_GATE_BUNDLE_DIR>/serving_evidence.json
       plus iq_parity.raw.log, hip_q2_zero.raw.log and their collector/integrity records (same directory or
       one subdirectory level, referenced by path/sha/byte-range from the dispatch files). Each dispatch must
       carry proved exact-mode and emitted-symbol proof records (OFF 78/ON 81 plus hip_q2_zero coverage);
       verdict proof statuses and copied collector integrity sampling/executable fields are also validated.

   The runner validates these inputs and their owner/schema/digests before reserve_output or any stop.

4. Execute the qualification window only after operator approval of the window and restore approval:

       PYTHONDONTWRITEBYTECODE=1 python3 -B hq_qualify.py --execute \
         ...same arguments as step 3...

   The runner consumes the qualification restore approval once, stops production through the frozen stop script,
   boots each arm on the trial lane/port 8009, probes request 1, captures identity/log/env/trace evidence, drains
   20 seconds, restores production, and writes qualification-window-result.json. It never mints receipts.
   If any arm fails, do not mint that arm; use --continue-on-arm-failure only after operator approval and
   verifying full teardown: failed arm peers stopped, trial lane artifacts absent, 20 s quiet verified, and
   production restored and serving before any further work.

5. Evidence review (Oracle plus operator-delegated C3 review) before minting:
   - Confirm qualification-window-result.json has no errors and restore completed/verified.
   - Review each observation under <qual_out>/<index>-<arm>/records/qualification-observation.json and its
     identity/log/source bindings: process PIDs/start ticks, four distinct logs, fresh boot marker, 20 s drain.
   - Arm 03: prompt and loop atomics pin-took lines present; no pin FAILED/OFF; no tuned-handle pin line;
     live env atomics=not_allowed with tuning and SIMT absent; default profile has absent table/SIMT paths.
   - Arm 06: literal STRATA_ROCBLAS_VERBOSE=1 in derived probe config and effective engine child env; frozen
     source config digest retained; request 1 is 65 tokens read with 0 reuse; complete per-dispatch witness bound to
     request 1; at least one accepted exact down dispatch (N=2560 K=640 ldy=2560); zero refusals/default hits/misses/
     unobservable; shutdown summaries reconcile; down parity solution 605556491 bucket 128; matched arm 03 control.
   - Arm 07: reviewed OFF/ON device gate bundle complete for all 16 cases with pinned diagnostics and runtime env;
     comparator parity pass; serving evidence for pinned a0fe engine; live serving probe pass.
   - Arm 08: request-1 per-query engagement witness (swizzle active=1 nq>0 cap>0 kv_mode=1 lane_cell=0; served
     per_query, declined batched_slots), parity/serving evidence for D995, matched swizzle-off arm 01 control.
   - Arm 09: as arm 08 plus reduce12 selected=1 query_swizzle=1 kv_mode=1 nq>0 cap>0 observed in request 1.
   - Arm 10: lane_cell=1 and swizzle/reduce12 env off; swizzle-off evidence pass; parity/serving evidence for D995.
   - Write a review attestation JSON (owner-only, <=131072 bytes) with schema held-arm-qualification-review-v1,
     reviewer, and a reviewed_observations object mapping the full arm name (for example
     03_down_projection_default_control) to the lowercase SHA-256 string of the reviewed
     records/qualification-observation.json. Do not include unreviewed arms or unknown keys.

6. Mint signed qualification receipts after review, one envelope per arm into <graded_out>/qualification/<arm>.identity.json:

       PYTHONDONTWRITEBYTECODE=1 python3 -B hq_mint.py --plan ...   # verify everything, write nothing
       PYTHONDONTWRITEBYTECODE=1 python3 -B hq_mint.py --execute \
         --qualification-out <QUAL_OUT> --graded-out <GRADED_OUT> \
         --arm-authorization <AUTH_OUT_DIR>/arm-authorization.json \
         --review-attestation <REVIEW_JSON> --arms all

   Optional --commitment <PATH> override is refused unless --test-only-commitment is also given (offline tests
   only); production runs use the default root-owned commitment /etc/strata/production-window-hmac.sha256.
   Mint verifies frozen packages, authorization/pins, review digests, semantic evidence and key commitment for
   every selected arm before creating the graded output or writing any envelope. Each receipt is written via
   temp file plus atomic hard link after check_authorization/signature_ok/check_receipt pass, then re-verified
   through frozen admission.admit; on refusal the partial target is removed and an output created by that mint
   is cleaned up. It refuses any missing/unreviewed/invalid evidence.

7. Prepare and sign the separate graded restore approval against the current (post-qualification) production
   generation, in a fresh directory, using the same window IDs/paths and intervals:

       PYTHONDONTWRITEBYTECODE=1 python3 -B hq_prepare.py --execute --sign-graded-restore \
         --qualification-opens <OPEN_EPOCH> --qualification-closes <CLOSE_EPOCH> \
         --expires-unix <EXPIRY_EPOCH> --generation <POST_QUAL_LIVE_GEN> --supervisor-pid <POST_QUAL_SUP_PID> \
         --supervisor-start-ticks <POST_QUAL_SUP_START> --out-dir <GRADED_APPROVAL_DIR>

   This signing requires the qualification window result (errors empty, restore_verified true) and the admitted
   qualification receipts for all authorized arms under <GRADED_OUT>/qualification/; it refuses with
   REFUSE_GRADED_RESTORE_EARLY otherwise. Frozen admission.check_receipt applies the authorization's
   qualification_opens and qualification_closes (the --qualification-closes value) to graded admission time as well,
   so choose qualification_closes to extend past the planned graded mint/admission time (not merely the qualification
   window end); both windows share the authorization interval.

8. Operator approves and runs the graded ten-arm window with frozen window_runner.py, using the pre-seeded
   <GRADED_OUT> (0700 directory holding only 0700 qualification/ with signed receipts), the arm authorization
   whose window is <GRADED_OUT>, the graded restore approval, and STRATA_QUALIFICATION_KEY_HEX plus
   STRATA_WINDOW_APPROVAL_KEY_HEX in the execution environment only. Plan first, then --execute after approval.
   The graded window is not part of this offline build.

## Refusal map (selected)

| Code | Meaning |
| --- | --- |
| REFUSE_PACKAGE_DRIFT / REFUSE_BINDING_DRIFT | Frozen package, config, table, record or launcher digest differs |
| REFUSE_QUALIFICATION_UNSIGNED | Missing/weak key, bad key format, or key commitment mismatch |
| REFUSE_RELEASE_NOT_AUTHORIZED | Authorization missing, wrong host/window/owner/arm, expired, or pins differ |
| REFUSE_QUALIFICATION_STALE | Observation/authorization interval or drain does not satisfy bounds |
| REFUSE_HOST / REFUSE_ARM_ORDER / REFUSE_ARM_DEPENDENCY_ORDER | Wrong host, duplicate/unknown arm, or 06 before 03 / 09 before 08 |
| REFUSE_QUALIFICATION_OUTPUT(_EXISTS) / REFUSE_ARM_LOG | Unsafe output/log path or stale output |
| REFUSE_QUALIFICATION_PROBE / REFUSE_PRESTART | Probe token count != 65 or runtime prerequisites missing |
| REFUSE_ARM_IDENTITY / REFUSE_DRAIN | Live process/config/argv/env/log identity mismatch or failed 20 s drain |
| REFUSE_CANCELLED | STOP file or cancellation signal observed |
| REFUSE_RESTORE_DISPOSITION* | Frozen restore approval invalid, expired, wrong generation/window, or already consumed |
| REFUSE_OBSERVATION / REFUSE_REVIEW_MISSING | Observation incomplete/tampered or not in the review attestation |
| REFUSE_ARM03_EVIDENCE / REFUSE_ARM06_EVIDENCE / REFUSE_ARM07_GATE | Arm-specific evidence incomplete or failing |
| REFUSE_ENGAGEMENT_WITNESS / REFUSE_ARM08_EVIDENCE / REFUSE_ARM09_EVIDENCE / REFUSE_ARM10_EVIDENCE | Swizzle/lane-cell evidence or witness missing, late-only, ambiguous or wrong mode |
| REFUSE_MINT_OUTPUT / REFUSE_MINT_RECEIPT | Unsafe graded output shape, existing receipt, or minted envelope refused by frozen admission |
| REFUSE_GRADED_RESTORE_EARLY | Graded restore signing attempted before qualification result/receipt admission exists |
