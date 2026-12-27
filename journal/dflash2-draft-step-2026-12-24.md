fixed 15-slot DFlash2 draft step, host orchestration (S3), 2026-12-24

SCOPE
  Two new host files, nothing else:
    engine/include/strata/nemochonk/nc_dflash2_draft_step.hpp   1174 lines  d14b93aaf83fb43d
    engine/tests/nemochonk/test_dflash2_draft_step.cpp          2111 lines  8f3d19ee76f881b9
  No edit to engine/nc_engine.*, any CMake, brainfile, staging, GPU/prod/network, the
  journal of another lane, or any existing header or test. No CUDA/HIP include. Nothing
  committed: in this tree the DFlash2 headers/tests are untracked and the index holds
  other-lane entries, so a scoped commit is not possible from this lane.

WHAT IT IS
  One draft block per call: the fixed 16-row block (embed prelude + five layers) plus the
  head, the M=15 hidden projection and the linear selector, started from a ring a finished
  prompt prefill left behind, ending with 15 validated ids/probs and exactly one
  ring completion. It owns order, bounds and failure semantics; every device action arrives
  as a callback. It is the seam that stops a caller from starting a block the ring will not
  accept, completing one twice, or handing out ids from a stream that never drained.

ORDER PER STEP
  validate everything (nothing called, nothing changed) -> stage_embed (host gather, before
  the ring is touched) -> ring_begin_draft -> upload -> compose -> head -> hproj ->
  publish_seq0 -> selector -> sync -> acquire -> validate the 15 slots and seq[0] ->
  ring_complete_draft once. Head and hproj both read x row 1 (byte 6144); the selector runs
  on the declared device seq/probs buffers.

VALIDATION (rerun after the freeze; log out/nc_dflash2_draft_step_20261224/checks.log)
  11 configurations, all PASS, exit 0, gcc 15.2.0 and clang 21.1.8, -Wall -Wextra -Werror:
  gcc -O2 / -O0 / -std=c++17 header; clang -O2 header; double-include; gcc -O2 test;
  gcc -std=c++17 test; gcc ASan+UBSan; clang -O2 test; clang -fsanitize=undefined,integer;
  clang ASan+UBSan. Test binary: 28/28 cases.
  Freeze order proven by mtime: header 15:29:25, test 15:30:07, checks.log 15:31:37.

CONTRACTS FOR INTEGRATION
  - Start predicate: dflash2_draft_step_ring_ready() accepts phase Committed with no
    residue, or DraftDirty holding a verify absorb's residue; requires no fresh taps, no
    launched/recorded absorb, and anchor == cur_pos == ring.end with floor <= end.
  - Bound: N in 1..15 and N <= max_chunk - 1; verify_slots stays at the legacy cap of 5.
  - Callbacks: one shared Dflash2DraftStepCall (stage tag, stream, cublas, device, plan,
    views, staging, mapped, compose_state, pending_token). compose_state is null only for
    stage_embed. dev.ctx is mandatory and refused when null.
  - Drain: sync(ctx, call, err) is the only place a stream error is observable. A false
    return or throw on the success-path drain, or on the abort drain, means uncertain and
    triggers park; it is never reported as a plain failure and is never retried.
  - Failure: past ring_begin_draft there is no rollback. Abort drains once, poisons the ring
    with StreamFailure, poisons the compose state once the compose request was made, and
    parks when the drain is uncertain. A prepare-time refusal or a staging failure poisons
    nothing and leaves the ring startable.
  - Mapped coherence: Dflash2DraftStepMappedMode selects host_mapped_alias (flush before the
    walk, invalidate after the drain) or device_local_copy_back (publish reaches the device
    buffer, acquire copies the whole 16 u32 seq range and 15 f32 probs range back). The
    declared mode is checked against the two address pairs.
  - Output: seq[0] must still hold the pending token after the acquire, otherwise the block
    is abandoned. All 15 ids must be in [0, vocab) and not 0xFFFFFFFF, all 15 probs finite
    in [0, 1]. A violation is a failed block, never a partial result.
  - Result: outcome Drafted, verified == false, accepted_drafts == committed_rows == -1, so
    "not verified yet" can never read as "verified and accepted nothing".
  - Allocation: no device allocation and no caller-visible buffer; the two plan adapters do
    allocate transient host vectors internally (dflash2_weight_plan_build).

RESIDUALS AND BOUNDARIES
  - No lookup, no draft-vocabulary remap, no engine wiring, no CLI flag: the probe path
    belongs to a later lane.
  - The staged row policy (row 0 pending, rows 1..15 mask 999) is the staging callback's
    contract; this header checks the table view, the scratch policy, the extent and the
    mask id, and never reads the staged bytes.
  - A coherent-but-wrong base row written by both publish and walk is not detectable here.
  - The declared mode is a stated fact, not a measurement: a host and a device address are
    only comparable inside the alias case.
  - No numerical or bit parity with pinned TensorFold is claimed.

ORACLE RE-REVIEW ROUND (B1-B9, snapshot 9192c005 / 2ff6dcc0)
  B1 stale evidence   fixed: files frozen, 11/11 PASS, checks.log 15:33:46 after both
                      sources (15:29:25, 15:30:07)
  B2 truncated test   fixed by verification only: 1 main(), 1 namespace, 28 cases,
                      -fsyntax-only clean; cause was paginated read truncating writes
  B3 allocation       fixed in wording: narrow transient host-plan exception named
                      (dflash2_weight_plan_build via hproj/selector adapters)
  B4 dead field       fixed by consuming: constexpr dflash2_draft_step_device_stage_count
                      tied to the enum by two static_asserts, asserted in plan and in the
                      observed callback count
  B5 residue rewrite  fixed: full step from DraftDirty + draft_residue, 28th case set
  B6 row-1 offsets    fixed: hproj input_byte_offset 6144 asserted inside the callback off
                      the validated plan, head chunk[0] offset equal to it
  B7 post-sync order  fixed: out-of-vocab id and bad probability both rejected only after
                      drain + acquire, neither parks
  B8 seq[0]           fixed by enforcement, and widened so it has teeth in both mapped
                      modes: copy-back returns the whole 16-entry seq range
  B9 staging claim    fixed in wording: the row policy is the callback's contract, the
                      header never reads the staged bytes
  non-blocking        PASS labels 1/28..28/28; no double-negative CHECK remains

DIFF ARTEFACTS (against the exact snapshots Oracle reviewed)
  out/nc_dflash2_draft_step_20261224/diff_hpp_vs_9192c005.diff   137 changed lines
  out/nc_dflash2_draft_step_20261224/diff_test_vs_reviewed.diff  353 changed lines
  Source snapshots kept read-only in out/nc_dflash2_draft_step_audit_20261224/
  (snapshot_* = a59a9d12 mapping review, final_* = 9192c005 / eb3e87f8 Oracle re-review)

ORACLE ROUND 3 (frozen 58541094 / 2f07c25d)
  Blocker: mapped_layout_ok() exempted every equal-begin pair, accepting cross-role
  overlap: seq_host==probs_host (caught nowhere else), seq_host==probs_device,
  probs_host==seq_device, and the device-device equal case.
  Fix: exemption narrowed to the two same-role pairs (0,2) and (1,3); ranges_overlap()
  now runs for every other pair even when begins match. mapped_mode_ok() already
  requires both pairs aliased or both copied.
  Proof the tests bite: restoring the old blanket skip makes all four new reject_mapped
  cases fail, one of them only after a complete 9-callback run to acquire; with the fix
  28/28 pass.
  Non-blocking: copy-back seq[0] case now uses same_result(gresult, sentinel_result())
  plus gring poisoned and not complete.
  Validation: run_checks.sh 11/11 PASS exit 0, checks.log 15:50:16 after both sources
  (15:48:13, 15:48:45). Test binary 28/28.
  hashes 585410949d35d2a4434a1576f6bd9ff4f85f0286a8fafe30965c0b1b1e0a97d1 (hpp, 1189)
         2f07c25d002d5416e1712994b806ebd642f926b8d7437ffeba1fb89ae39e92cb (test, 2139)
  diffs   diff_hpp_vs_9192c005.diff 152 lines, diff_test_vs_reviewed.diff 381 lines

ORACLE ROUND 4 (callback-contract adjudication, no blockers, 3 cleanups)
  1 embed_table_ok overlap parity: added the gather's three checks (staged vs accessed
    table rows, staged vs F32 scratch, scratch vs accessed table rows) with the same
    ranges_overlap and accessed-row arithmetic; pending_token threaded in. Four rejection
    cases added; each check proven load-bearing by neutering it individually.
  2 forward-mode plan-ownership gap documented in the header: DeviceLocalCopyBack runs
    against a plan that still declares seq/probs DraftHostMapped because
    dflash2_selector_launch_args() requires it. No behaviour change; copy-back tests keep
    the published plan.
  3 same_result compares mapped_mode, with a non-equality test.
  Validation: 11/11 PASS exit 0, checks.log 16:40:41 after both sources (16:36:37,
  16:38:43); test binary 28/28.
  hashes b33cb5e3151628bdfb747a48dbdbfbb99757135dab422cf65e43ce0adedbf953 (hpp, 1251)
         6da2b0311ffb3983a93dbb138d093dab120c83b428b83c7ff2ff50124f5e01c4 (test, 2235)
  diffs  hpp 220 changed lines, test 479 changed lines
