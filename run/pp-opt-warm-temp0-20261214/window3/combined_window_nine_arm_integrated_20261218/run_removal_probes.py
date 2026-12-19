"""Offline check-removal probes. Mutants exist only in memory."""
import ast
import io
import inspect
import textwrap
import unittest
from unittest.mock import patch

import admission as a
import prompt_identity as p
import leg_only as leg
import stop_supervisor as supervisor
import window_runner as w
import test_window_runner as t


CASES = [
    (a.check_authorization, 'no operator arm authorization supplied', t.SevenArmAdmissionTests,
     'test_receipt_without_authorization_refuses'),
    (a.check_authorization, 'authorization does not release', t.SevenArmAdmissionTests,
     'test_authorization_must_name_the_arm_and_engine'),
    (a.signature_ok, 'signature does not match the canonical receipt', t.SevenArmAdmissionTests,
     'test_forged_receipt_refuses'),
    (a.key_commitment, 'untrusted qualification key commitment', t.SevenArmAdmissionTests,
     'test_commitment_requires_a_root_owned_file'),
    (a.check_receipt, 'no qualification receipt for', t.SevenArmAdmissionTests,
     'test_check_receipt_requires_a_receipt_object'),
    (a.check_receipt, 'receipt binds another bindings package', t.SevenArmAdmissionTests,
     'test_wrong_bindings_receipt_refuses'),
    (a.check_receipt, 'receipt belongs to another window', t.SevenArmAdmissionTests,
     'test_receipt_from_another_window_refuses'),
    (a.check_receipt, 'outside the authorized qualification interval', t.SevenArmAdmissionTests,
     'test_stale_receipt_refuses'),
    (a.check_receipt, 'receipt is not a first attached generation', t.SevenArmAdmissionTests,
     'test_receipt_generation_must_be_first_boot'),
    (a.check_receipt, 'did not finish with a verified', t.SevenArmAdmissionTests,
     'test_short_drain_refuses'),
    (a.check_receipt, 'receipt artifact hashes differ from the accepted bindings',
     t.SevenArmAdmissionTests, 'test_hash_mismatched_receipt_refuses'),
    (a.check_receipt, 'qualification proof is incomplete', t.SevenArmAdmissionTests,
     'test_incomplete_qualification_proof_refuses'),
    (a.verify_manifest, 'manifest digest differs from the accepted package',
     t.SevenArmAdmissionTests, 'test_altered_bindings_file_refuses'),
    (a.verify_bindings, 'binding plan claims release or execution', t.SevenArmAdmissionTests,
     'test_binding_plan_must_stay_held'),
    (w.load_binding_arm, 'is not a held qualification-required projection',
     t.SevenArmAdmissionTests, 'test_held_arm_loader_refuses_an_unheld_record'),
    (w.admit_bound_arms, 'refusals.append', t.SevenArmAdmissionTests,
     'test_held_arm_refusal_keeps_proven_arms_admitted'),
    (w.execute_window, 'REFUSE_ALL_REQUESTED_ARMS_HELD', t.SevenArmAdmissionTests,
     'test_only_held_arms_request_refuses_the_window'),
    (w.reserve_output, 'output must be either absent', t.SevenArmAdmissionTests,
     'test_pre_seeded_output_with_any_extra_entry_is_refused_without_a_stop'),
    (w.reserve_output, 'output must be a real directory with mode 0o700', t.SevenArmAdmissionTests,
     'test_seeded_output_must_be_0700_and_hold_a_regular_receipt'),
    (w.reserve_output, 'qualification must be a real directory with mode 0o700', t.SevenArmAdmissionTests,
     'test_seeded_output_must_be_0700_and_hold_a_regular_receipt'),
    (w.require_arm_order, 'REFUSE_ARM_DEPENDENCY_ORDER', t.SevenArmAdmissionTests,
     'test_dependent_arms_are_refused_before_any_stop'),
    (w.require_trial_sockets, 'unapproved launcher', t.WindowTests, 'test_socket_gate_precedes_stop'),
    (w.require_trial_sockets, 'supervisor/helper socket', t.WindowTests, 'test_changed_launcher_wiring_refused'),
    (w.require_trial_sockets, 'engine config socket keys', t.WindowTests, 'test_changed_config_socket_refused'),
    (w.require_trial_sockets, 'effective engine socket argv', t.WindowTests, 'test_changed_argv_socket_refused'),
    (w.require_trial_sockets, 'HTTP must stay', t.WindowTests, 'test_wrong_port_refused'),
    (w.Host.preboot_quiet, 'REFUSE_PREBOOT_PORT_BUSY', t.WindowTests, 'test_busy_port_after_stop_restores'),
    (w.Host.preboot_quiet, 'REFUSE_PREBOOT_QUIET_INSPECTION', t.WindowTests, 'test_unverified_inspection_restores'),
    (w.Host.preboot_quiet, 'REFUSE_PREBOOT_STACK_LIVE', t.WindowTests, 'test_orphan_stack_restores'),
    (w.Host.accept_cleanup_receipt, 'require_quiet_receipt(path, quiet)', t.WindowTests, 'test_mismatched_quiet_receipt_restores'),
    (w.require_quiet_receipt, "receipt.get('stack_clear') is True", t.WindowTests, 'test_quiet_receipt_requires_stack_clear'),
    (w.require_quiet_receipt, "all(item.get('drained') is True for item in receipt['legacy_socket_observations'].values())", t.WindowTests, 'test_quiet_receipt_requires_legacy_drain'),
    (w.Host.identity, 'live engine digest mismatch', t.WindowTests, 'test_wrong_live_engine_digest_refuses_before_any_leg'),
    (w.Host.identity, 'live engine digest mismatch', t.WindowTests, 'test_wrong_restore_binary_refuses_identity'),
    (w.execute_window, "require_identity_receipt(output / 'arm-identity.json'", t.WindowTests, 'test_missing_arm_receipt_refuses_before_leg'),
    (w.require_identity_receipt, 'incomplete or changed evidence', t.WindowTests, 'test_wrong_restore_receipt_refuses'),
    (w.arm_id, 'UNPROVEN_ARM_BOOT_BINDING', t.SevenArmAdmissionTests,
     'test_held_arm_path_must_be_the_accepted_graded_config'),
    (w.load_arm, 'missing arm config', t.WindowTests, 'test_missing_config_refuses_before_stop'),
    (w.Host.stop_once, 'second production stop refused', t.WindowTests, 'test_a_second_stop_is_impossible'),
    (w.Host.live_production, 'production precondition refused', t.WindowTests, 'test_live_production_precondition_refuses_bad_health'),
    (w.Host.live_production, 'does not match approved pre-stop', t.WindowTests, 'test_live_production_precondition_refuses_wrong_owner'),
    (w.Host.trial_lane_absence, 'REFUSE_STALE_TRIAL_ARTIFACT', t.WindowTests, 'test_dangling_socket_refuses_before_stop'),
    (w.Host.trial_lane_absence, 'REFUSE_STALE_TRIAL_ARTIFACT', t.WindowTests, 'test_leftover_state_and_lock_refuse_before_stop'),
    (w.Host.production_drain, 'original PID/start still live', t.WindowTests, 'test_recorded_supervisor_live_refuses'),
    (w.Host.production_drain, 'REFUSE_PREBOOT_PEER_LIVE', t.WindowTests, 'test_recorded_peer_live_refuses'),
    (w.Host.production_drain, 'residual production state has a live owner', t.WindowTests, 'test_residual_state_live_owner_refuses'),
    (w.Host.production_drain, 'REFUSE_PRODUCTION_STATE_CHANGED', t.WindowTests, 'test_residual_state_changed_owner_refuses'),
    (w.Host.production_drain, 'REFUSE_PRODUCTION_SOCKET_LIVE', t.WindowTests, 'test_production_residuals_and_live_bindings'),
    (w.require_restore_paths, 'RESTORE_SOCKET_PATH_BLOCKED', t.WindowTests, 'test_restore_cannot_bind_residual_socket'),
    (w.Host.stop_once, 'production supervisor changed before stop', t.WindowTests, 'test_changed_prestop_owner_never_invokes_stop'),
    (w.Host.quiet, 'live serving process', t.WindowTests, 'test_surviving_fastest_launcher_breaks_quiet'),
    (w.Host.accept_cleanup_receipt, 'quiet = self.preboot_quiet(before)', t.WindowTests, 'test_stateful_window'),
    (w.fresh_peer, 'peer PID/start', t.WindowTests, 'test_peer_start_must_be_fresh'),
    (w.bound_log, 'inode does not match', t.WindowTests, 'test_boot_log_must_be_owned_by_peer'),
    (w.Host.ready, "require_not_cancelled('during readiness')", t.WindowTests,
     'test_trial_readiness_stops_on_marker_during_poll'),
    (w.Host.ready, "require_not_cancelled('before accepting trial readiness')", t.WindowTests,
     'test_trial_readiness_checks_stop_before_accepting_attached_state'),
    (w.Host.grade, 'REFUSE_TRIAL_CANCELLED', t.WindowTests,
     'test_final_send_refuses_stop_or_cancel_flag_after_token_count'),
    (leg.claim_leg, 'REFUSE_LEG_REPEAT', t.LegDriverTests, 'test_duplicate_dispatch_refused'),
    (leg.claim_leg, 'REFUSE_LEG_TEMPERATURE', t.LegDriverTests, 'test_non_speed_dispatch_refused'),
    (leg.drive_legs, 'REFUSE_LEG_RECORD', t.LegDriverTests, 'test_wrong_archived_leg_record_refused'),
    (leg.drive_legs, 'REFUSE_LEG_SET', t.LegDriverTests, 'test_incomplete_leg_set_refused'),
    (leg.drive_legs, 'grade_one(name)', t.LegDriverTests, 'test_driver_owns_five_legs_and_grades_warmup_first'),
    *[(w.require_live_lane, 'live ' + part.replace('_', ' ') + ' socket', t.WindowTests, f'test_live_{part}_socket_{ep}')
      for part in ('supervisor', 'helper', 'engine', 'config') for ep in (1, 2)],
    (w.require_live_lane, 'live server argv port', t.WindowTests, 'test_live_server_port'),
    (w.require_live_lane, 'live config HTTP coordinate', t.WindowTests, 'test_live_config_address'),
    (w.require_live_lane, 'live HTTP listener/owner', t.WindowTests, 'test_live_listener_owner'),
    (w.execute_window, 'host.prepare_benchmark(', t.WindowTests, 'test_benchmark_initialization_failure_precedes_stop'),
    (w.Host.live_production, 'REFUSE_PRESTOP_PEER_CHANGED', t.WindowTests, 'test_prestop_peer_change_refuses'),
    (w.execute_window, 'host.prepare_restore(args, before)', t.WindowTests, 'test_restore_authorization_required_before_stop'),
    (w.read_restore_disposition, 'authorization must match the owner', t.WindowTests, 'test_restore_authorization_names_exact_paths'),
    (w.Host.production_drain, 'lock_drain(path,', t.WindowTests, 'test_restore_refuses_held_production_lock'),
    (w.Host.apply_restore_disposition, 'original path untouched', t.WindowTests, 'test_restore_refuses_replaced_residual'),
    (w.Host.restore, 'self.apply_restore_disposition(before)', t.WindowTests, 'test_stateful_restore_with_both_residual_sockets'),
    (w.require_live_lane, 'live config HTTP coordinate', t.WindowTests, 'test_live_config_port_wins_over_digest'),
    (w.Host.identity, 'selected HTTP owner did not answer loaded /health', t.WindowTests, 'test_live_health_path_wins_over_digest'),
    (w.bound_log, 'stale or replaced boot log', t.WindowTests, 'test_stale_renamed_or_hardlinked_log_refused'),
    (w.require_identity_receipt, 'live process file identity changed', t.WindowTests, 'test_receipt_refuses_changed_process_inode'),
    (w.Host.require_restore_owner, 'RESTORE_OWNER_CHANGED', t.WindowTests, 'test_restore_refuses_changed_owner'),
    (w.Host.restore, 'RESTORE_HEALTH_UNVERIFIED', t.WindowTests, 'test_restore_health_precedes_completion'),
    (w.Host.restore, "require_identity_receipt(self.out / 'restore-identity.json'", t.WindowTests, 'test_restore_rereads_written_receipt'),
    (w.Host.restore, 'generation history lost or not advanced', t.WindowTests, 'test_restore_requires_history_prefix'),
    (w.Host.restore, 'restore invocation failed; no second launch', t.WindowTests, 'test_restore_does_not_launch_twice'),
    (w.Host.restore, 'second recovery completion refused', t.WindowTests, 'test_restore_does_not_send_twice'),
    (w.Host.restore, 'single restore completion did not succeed', t.WindowTests, 'test_restore_requires_successful_completion'),
    (w.Host.restore, 'BYPASS_RECOVERY_RECEIPT', t.WindowTests, 'test_recovery_without_accepted_receipt_preserves_nodes'),
    (w.Host.accept_cleanup_receipt, 'require_quiet_receipt(path, quiet)', t.WindowTests, 'test_recovery_without_accepted_receipt_preserves_nodes'),
    (w.Host.apply_restore_disposition, 'exchange captured an unidentified replacement', t.WindowTests,
     'test_capture_race_returns_unidentified_inode_to_original_path'),
    (w.Host.apply_restore_disposition, 'SKIP_EXCHANGE_BACK', t.WindowTests,
     'test_capture_race_returns_unidentified_inode_to_original_path'),
    (w.Host.stop_once, 'consume_restore_approval(approval,', t.WindowTests, 'test_approval_replay_refuses_before_second_stop'),
    (w.require_approval_current, 'REFUSE_RESTORE_DISPOSITION_EXPIRED', t.WindowTests, 'test_expired_approval_refuses'),
    (w.read_restore_disposition, 'approval is not for this window ID', t.WindowTests, 'test_other_window_approval_refuses'),
    (w.require_approval_current, 'REFUSE_RESTORE_DISPOSITION_GENERATION', t.WindowTests, 'test_stale_generation_approval_refuses'),
    (w.verify_approval_issuance, 'HMAC does not match the canonical approval', t.WindowTests, 'test_self_issued_approval_cannot_stop'),
    (w.verify_approval_issuance, 'key does not match the operator-controlled commitment', t.WindowTests,
     'test_caller_selected_key_cannot_stop'),
    (w.directory_control, 'directory group has another writer', t.WindowTests, 'test_group_primary_member_refuses_without_capture'),
    (w.directory_control, 'other-writable directory', t.WindowTests, 'test_other_writable_directory_refuses_without_capture'),
    (w.restore_directory_control, 'unexpected quarantine entries', t.WindowTests, 'test_occupied_quarantine_refuses_without_capture'),
    *[(w.lock_drain, 'REFUSE_PRODUCTION_LOCK_UNVERIFIED', t.WindowTests, f'test_lock_{kind}_error_unverified')
      for kind in ('open', 'stat', 'flock')],
    (p.require_messages_pin, 'REFUSE_PROMPT_MESSAGES_DIGEST', t.PromptTests, 'test_first_leg_messages_refused'),
    (p.require_messages_pin, 'REFUSE_PROMPT_MESSAGES_DIGEST', t.PromptTests, 'test_second_leg_messages_refused'),
    (p.dispatch, 'REFUSE_SPEED_BODY_DIGEST', t.PromptTests, 'test_speed_body_digest_refused'),
    (p.dispatch, 'REFUSE_RENDERED_TOKEN_COUNT', t.PromptTests, 'test_wrong_rendered_count_refused_separately'),
]


def deletion(original, marker):
    source = textwrap.dedent(inspect.getsource(original))
    if marker == 'BYPASS_RECOVERY_RECEIPT':
        line = '                    self.apply_restore_disposition(before)'
        assert source.count(line.lstrip()) == 1
        source = source.replace(line[4:], '\n'.join((
            '                self.accept_cleanup_receipt = self.preboot_quiet',
            line[4:],
        )), 1)
        namespace = {}
        exec(compile(source, '<offline mutation>', 'exec'), original.__globals__, namespace)
        return namespace[original.__name__]
    if marker == 'SKIP_EXCHANGE_BACK':
        reversal = ('                            rename_socket_entry(source, path.name, private, path.name, RENAME_EXCHANGE)\n'
                    "                            action['exchanges'].append('exchanged_back')")
        reversal = '\n'.join(line[4:] for line in reversal.splitlines())
        assert source.count(reversal) == 1
        source = source.replace(reversal, ' ' * 24 + 'pass', 1)
        namespace = {}
        exec(compile(source, '<offline mutation>', 'exec'), original.__globals__, namespace)
        return namespace[original.__name__]
    tree = ast.parse(source)
    matches = [n for n in ast.walk(tree) if isinstance(n, (ast.Expr, ast.Raise, ast.Assign))
               and marker in ast.get_source_segment(source, n)]
    assert len(matches) == 1, (marker, len(matches))
    target = matches[0]
    if marker.startswith(("receipt.get('stack_clear')", "all(item.get('drained')")):
        source = source.replace(marker + ' and', 'True and', 1)
        namespace = {}
        exec(compile(source, '<offline mutation>', 'exec'), original.__globals__, namespace)
        return namespace[original.__name__]
    if marker in ('quiet = self.preboot_quiet(before)', 'host.prepare_restore(args, before)'):
        lines = source.splitlines(keepends=True)
        replacement = 'quiet' if marker == 'quiet = self.preboot_quiet(before)' else 'restore_plan'
        lines[target.lineno-1:target.end_lineno] = [' '*target.col_offset + replacement + ' = {}\n']
        namespace = {}
        exec(compile(''.join(lines), '<offline mutation>', 'exec'), original.__globals__, namespace)
        return namespace[original.__name__]
    if isinstance(target, ast.Raise):
        parents = [n for n in ast.walk(tree) if isinstance(n, ast.If) and n.body == [target]]
        if parents:
            target = parents[0]
        elif marker == 'REFUSE_PRODUCTION_LOCK_UNVERIFIED':
            lines = source.splitlines(keepends=True)
            lines[target.lineno-1:target.end_lineno] = [' '*target.col_offset + 'raise\n']
            namespace = {}
            exec(compile(''.join(lines), '<offline mutation>', 'exec'), original.__globals__, namespace)
            return namespace[original.__name__]
    lines = source.splitlines(keepends=True)
    lines[target.lineno-1:target.end_lineno] = [' '*target.col_offset + 'pass\n']
    namespace = {}
    exec(compile(''.join(lines), '<offline mutation>', 'exec'), original.__globals__, namespace)
    return namespace[original.__name__]


def main():
    escaped = []
    for fn, marker, cls, name in CASES:
        clean = unittest.TextTestRunner(stream=io.StringIO()).run(cls(name))
        assert clean.wasSuccessful(), (name, clean.failures, clean.errors)
        module = inspect.getmodule(fn)
        container = getattr(module, 'Host') if fn.__qualname__.startswith('Host.') else module
        mutant = deletion(fn, marker)
        with patch.object(container, fn.__name__, mutant):
            changed = unittest.TextTestRunner(stream=io.StringIO()).run(cls(name))
        rejected = not changed.wasSuccessful()
        print(f'{"KILLED" if rejected else "SURVIVED"} {name}: {marker}', flush=True)
        if not rejected:
            escaped.append(name)
    print(f'{len(CASES)-len(escaped)}/{len(CASES)} removal probes rejected', flush=True)
    return bool(escaped)


if __name__ == '__main__':
    raise SystemExit(main())
